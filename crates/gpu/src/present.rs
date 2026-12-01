//! The swap chain: the set of images our window shows in turn. We copy the
//! captured frame into the back buffer (the image being prepared) and
//! present it; with vsync, the image goes on screen at the next monitor
//! refresh ("vblank").
//!
//! **Frame pacing.** The swap chain is "waitable" with a maximum frame
//! latency of 1: at most one of our frames waits in the queue for a vblank.
//! [`Presenter::wait_for_slot`] blocks until there is room, so the caller
//! picks up the newest captured frame just before presenting, instead of
//! queueing up frames that are already old by the time they are shown.
//!
//! **Latency.** Each present remembers its frame's WGC timestamp. DXGI's
//! frame statistics later report which present reached the screen and at
//! which vblank, so [`Presenter::displayed_latency`] gives the difference.
//! Measured on Windows 10 (#12): WGC's timestamp is the vblank at which DWM
//! (the desktop compositor) shows that game frame, not the moment we receive
//! it (it can be ~13 ms in the future). So the difference is the delay
//! XRender **adds** over the game showing on its own, in whole refreshes.
//! All times are on the QPC clock (see `clock.rs`).
//!
//! **Running indicator** (#49): a thin green frame is painted over the edges
//! of every presented image, so the player can see at a glance that XRender
//! is capturing and showing the game. [`Presenter::set_border`] turns it off.

use std::time::Duration;

use windows::Win32::Foundation::{CloseHandle, HANDLE, RECT, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BOX, ID3D11DeviceContext1, ID3D11RenderTargetView, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    DXGI_FRAME_STATISTICS, DXGI_PRESENT, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
    DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT, DXGI_SWAP_EFFECT_FLIP_DISCARD,
    DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIDevice, IDXGIFactory2, IDXGISwapChain2,
};
use windows::Win32::System::Threading::WaitForSingleObject;
use windows::core::Interface;

use crate::clock::ticks_to_100ns;
use crate::{CapturedFrame, Gpu, OutputWindow, Result};

/// The flags the swap chain is created with. ResizeBuffers must get the
/// same ones.
const FLAGS: i32 = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0;

/// The running indicator's colour (RGBA, 0-1): a clear green.
const BORDER_COLOR: [f32; 4] = [0.0, 0.85, 0.3, 1.0];
/// Border thickness as it appears on screen, in pixels.
const BORDER_SCREEN_PX: u32 = 6;

/// Four rectangles along the edges of a `width` x `height` image, each
/// `thickness` pixels deep: top, bottom, left, right.
fn border_rects(width: u32, height: u32, thickness: u32) -> [RECT; 4] {
    let (w, h) = (width as i32, height as i32);
    let t = thickness.min(width / 2).min(height / 2) as i32;
    let rect = |left, top, right, bottom| RECT {
        left,
        top,
        right,
        bottom,
    };
    [
        rect(0, 0, w, t),
        rect(0, h - t, w, h),
        rect(0, t, t, h - t),
        rect(w - t, t, w, h - t),
    ]
}

/// Thickness in buffer pixels so the border is about `BORDER_SCREEN_PX` on
/// screen after DXGI stretches the buffer to the window.
fn border_thickness(buffer_width: u32, window_width: u32) -> u32 {
    (BORDER_SCREEN_PX * buffer_width)
        .div_ceil(window_width.max(1))
        .max(1)
}

/// Presents remembered for the latency readout. A fixed array, so the frame
/// loop doesn't allocate. Presents older than this are simply not measured.
const IN_FLIGHT: usize = 8;

/// When a present happened and when its frame was captured.
#[derive(Clone, Copy, Default)]
struct InFlight {
    /// DXGI's present ID (GetLastPresentCount). 0 = empty slot.
    present_id: u32,
    /// WGC capture time, 100 ns units on the QPC clock.
    captured: i64,
}

pub struct Presenter {
    swap_chain: IDXGISwapChain2,
    /// Signaled when the queue has room for another frame. We own it.
    waitable: HANDLE,
    width: u32,
    height: u32,
    in_flight: [InFlight; IN_FLIGHT],
    next: usize,
    /// For ClearView, which paints the border.
    context1: ID3D11DeviceContext1,
    /// A view of the back buffer to paint into. Made once and after each
    /// resize (D3D11 keeps it pointing at the current back buffer).
    target: Option<ID3D11RenderTargetView>,
    window_width: u32,
    border: bool,
}

impl Presenter {
    /// A swap chain for `window` whose buffers are `width` x `height`. If
    /// the window is a different size, DXGI stretches the image to fit (a
    /// plain bilinear scale; the real upscaler replaces it in #13/#14).
    pub fn new(gpu: &Gpu, window: &OutputWindow, width: u32, height: u32) -> Result<Self> {
        let dxgi: IDXGIDevice = gpu.device.cast()?;
        // SAFETY: plain COM getters on live interfaces.
        let factory: IDXGIFactory2 = unsafe { dxgi.GetAdapter()?.GetParent()? };
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: width,
            Height: height,
            // Same format as the captured frames, so a plain copy works.
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: 2,
            Scaling: DXGI_SCALING_STRETCH,
            // Flip model: the modern, lowest-latency way to present.
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_UNSPECIFIED,
            Flags: FLAGS as u32,
            Stereo: false.into(),
        };
        // SAFETY: `window.hwnd` is our live window, `desc` is fully set.
        let swap_chain: IDXGISwapChain2 =
            unsafe { factory.CreateSwapChainForHwnd(&gpu.device, window.hwnd, &desc, None, None)? }
                .cast()?;
        // SAFETY: the swap chain was created with the waitable flag, which
        // both calls require. We own the returned handle (closed on drop).
        let waitable = unsafe {
            swap_chain.SetMaximumFrameLatency(1)?;
            swap_chain.GetFrameLatencyWaitableObject()
        };
        let mut presenter = Self {
            swap_chain,
            waitable,
            width,
            height,
            in_flight: [InFlight::default(); IN_FLIGHT],
            next: 0,
            context1: gpu.context.cast()?,
            target: None,
            window_width: window.size().0,
            border: true,
        };
        presenter.target = Some(presenter.make_target(gpu)?);
        Ok(presenter)
    }

    /// A render-target view of the back buffer, for painting the border.
    fn make_target(&self, gpu: &Gpu) -> Result<ID3D11RenderTargetView> {
        let mut view = None;
        // SAFETY: the back buffer is a live texture of our swap chain; the
        // out-pointer is a live local of the right type.
        unsafe {
            let back: ID3D11Texture2D = self.swap_chain.GetBuffer(0)?;
            gpu.device
                .CreateRenderTargetView(&back, None, Some(&mut view))?;
        }
        Ok(view.expect("CreateRenderTargetView succeeded without a view"))
    }

    /// Shows or hides the green running indicator (on by default).
    pub fn set_border(&mut self, on: bool) {
        self.border = on;
    }

    /// Blocks until the queue has room for a frame, or `timeout` passes.
    /// Returns true if there is room. Call once before each present.
    pub fn wait_for_slot(&self, timeout: Duration) -> bool {
        let ms = u32::try_from(timeout.as_millis()).unwrap_or(u32::MAX);
        // SAFETY: `self.waitable` is a live handle we own.
        unsafe { WaitForSingleObject(self.waitable, ms) == WAIT_OBJECT_0 }
    }

    /// Copies `frame` into the back buffer and presents it with vsync. If the
    /// frame's size changed, the buffers are resized first (not per frame).
    pub fn present(&mut self, gpu: &Gpu, frame: &CapturedFrame) -> Result<()> {
        if (frame.width, frame.height) != (self.width, self.height)
            && frame.width > 0
            && frame.height > 0
        {
            // ResizeBuffers fails while any view of the old buffers exists.
            self.target = None;
            // SAFETY: no back-buffer references are alive here (the view was
            // dropped above, and we only hold the buffer itself inside this
            // function, below), as ResizeBuffers requires. The flags match
            // the ones the swap chain was created with.
            unsafe {
                self.swap_chain.ResizeBuffers(
                    0,
                    frame.width,
                    frame.height,
                    DXGI_FORMAT_UNKNOWN,
                    windows::Win32::Graphics::Dxgi::DXGI_SWAP_CHAIN_FLAG(FLAGS),
                )?;
            }
            self.width = frame.width;
            self.height = frame.height;
            self.target = Some(self.make_target(gpu)?);
        }
        // The frame is exactly width x height (capture crops it), and the
        // buffers were resized above, so this copies the whole frame. The
        // min() only guards a zero-size frame that skipped the resize.
        let src_box = D3D11_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: frame.width.min(self.width),
            bottom: frame.height.min(self.height),
            back: 1,
        };
        // SAFETY: both textures are B8G8R8A8 on the same device and the box
        // lies inside both; the back buffer is released at the end of scope.
        unsafe {
            let back: ID3D11Texture2D = self.swap_chain.GetBuffer(0)?;
            gpu.context
                .CopySubresourceRegion(&back, 0, 0, 0, 0, &frame.texture, 0, Some(&src_box));
        }
        if let (true, Some(target)) = (self.border, &self.target) {
            let t = border_thickness(self.width, self.window_width);
            let rects = border_rects(self.width, self.height, t);
            // SAFETY: `target` views our current back buffer and the rects
            // lie inside it (border_rects clamps them).
            unsafe { self.context1.ClearView(target, &BORDER_COLOR, Some(&rects)) };
        }
        // SAFETY: plain call on our live swap chain.
        unsafe { self.swap_chain.Present(1, DXGI_PRESENT(0)).ok()? };
        let Some(captured) = frame.captured else {
            return Ok(());
        };
        // SAFETY: plain getter on our live swap chain.
        if let Ok(id) = unsafe { self.swap_chain.GetLastPresentCount() } {
            self.in_flight[self.next] = InFlight {
                present_id: id,
                captured,
            };
            self.next = (self.next + 1) % IN_FLIGHT;
        }
        Ok(())
    }

    /// Added latency (see the module docs) for the present that DXGI most
    /// recently reported as shown, if we remember it and haven't reported it yet. Call once
    /// per loop; each present is reported at most once.
    pub fn displayed_latency(&mut self) -> Option<Duration> {
        let mut stats = DXGI_FRAME_STATISTICS::default();
        // SAFETY: `stats` is a writable struct of the right type. It fails
        // (e.g. "disjoint") until the first frame is shown, or after a mode
        // change; we just skip those times.
        unsafe { self.swap_chain.GetFrameStatistics(&mut stats) }.ok()?;
        let slot = self
            .in_flight
            .iter_mut()
            .find(|s| s.present_id != 0 && s.present_id == stats.PresentCount)?;
        let shown = ticks_to_100ns(stats.SyncQPCTime);
        let latency = from_100ns(shown - slot.captured);
        *slot = InFlight::default();
        latency
    }
}

/// A non-negative 100 ns count as a Duration. None for negative or absurd
/// (over 1 s) values, which would mean the clocks didn't line up.
fn from_100ns(units: i64) -> Option<Duration> {
    (0..=10_000_000)
        .contains(&units)
        .then(|| Duration::from_nanos(units as u64 * 100))
}

impl Drop for Presenter {
    fn drop(&mut self) {
        // SAFETY: we own the handle and close it exactly once.
        let _ = unsafe { CloseHandle(self.waitable) };
    }
}

#[cfg(test)]
mod tests {
    use super::{border_rects, border_thickness, from_100ns};
    use std::time::Duration;

    #[test]
    fn border_covers_the_edges_without_overlap() {
        let r = border_rects(960, 540, 3);
        let sides: Vec<_> = r
            .iter()
            .map(|r| (r.left, r.top, r.right, r.bottom))
            .collect();
        assert_eq!(
            sides,
            [
                (0, 0, 960, 3),
                (0, 537, 960, 540),
                (0, 3, 3, 537),
                (957, 3, 960, 537)
            ]
        );
    }

    #[test]
    fn border_never_exceeds_half_the_image() {
        let r = border_rects(4, 4, 10);
        assert!(r.iter().all(|r| r.left <= r.right && r.top <= r.bottom));
    }

    #[test]
    fn thickness_scales_with_the_stretch() {
        // 960 wide buffer stretched to 1920: 3 buffer px = 6 screen px.
        assert_eq!(border_thickness(960, 1920), 3);
        // Same size: 6 px. Tiny windows still get at least 1 px.
        assert_eq!(border_thickness(1920, 1920), 6);
        assert_eq!(border_thickness(100, 0), 600);
        assert_eq!(border_thickness(1, 1920), 1);
    }

    #[test]
    fn converts_100ns_units() {
        assert_eq!(from_100ns(0), Some(Duration::ZERO));
        assert_eq!(from_100ns(166_667), Some(Duration::from_nanos(16_666_700)));
        assert_eq!(from_100ns(-1), None);
        assert_eq!(from_100ns(10_000_001), None);
    }
}
