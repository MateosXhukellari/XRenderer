//! Windows Graphics Capture (WGC): the OS hands us each new frame of another
//! program's window as a D3D11 texture, without a CPU copy and without
//! touching the game process.
//!
//! WGC's textures belong to its frame pool and are reused as soon as we hand
//! a frame back. So each new frame is copied (on the GPU) into a texture we
//! own, [`CapturedFrame`], which stays valid until the next frame. Only the
//! window's client area is copied: in windowed mode WGC also sends the title
//! bar and borders, which must not reach the upscaler. The copy is
//! preallocated and recreated only when the client area changes size, so the
//! per-frame path creates no GPU resources.

use std::time::Duration;

use windows::Foundation::TypedEventHandler;
use windows::Graphics::Capture::{
    Direct3D11CaptureFramePool, GraphicsCaptureItem, GraphicsCaptureSession,
};
use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Graphics::SizeInt32;
use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND, POINT, RECT, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_SHADER_RESOURCE, D3D11_BOX, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, ID3D11Device,
    ID3D11DeviceContext, ID3D11ShaderResourceView, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dwm::{DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::IDXGIDevice;
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::System::Threading::{CreateEventW, SetEvent, WaitForSingleObject};
use windows::Win32::System::WinRT::Direct3D11::{
    CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess,
};
use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
use windows::Win32::System::WinRT::{RO_INIT_MULTITHREADED, RoInitialize};
use windows::Win32::UI::WindowsAndMessaging::{
    FindWindowW, GetClassNameW, GetClientRect, GetForegroundWindow, GetWindowTextW,
    GetWindowThreadProcessId, IsIconic, IsWindow, IsWindowVisible, SetForegroundWindow,
};
use windows::core::{HSTRING, Interface, PCWSTR};

use crate::clock::now_100ns;
use crate::{Gpu, Result};

/// Two buffers: one the OS writes into while we read the other.
const POOL_BUFFERS: i32 = 2;
const FORMAT: DirectXPixelFormat = DirectXPixelFormat::B8G8R8A8UIntNormalized;

/// A top-level window of another program, found by its exact title.
/// Two values are equal when they are the same window (the same handle).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TargetWindow(pub(crate) HWND);

impl TargetWindow {
    pub fn find(title: &str) -> Option<Self> {
        let title = HSTRING::from(title);
        // SAFETY: `title` is a valid NUL-terminated wide string for the call.
        let hwnd = unsafe { FindWindowW(PCWSTR::null(), &title) }.ok()?;
        Some(Self(hwnd))
    }

    /// False once the window has been closed.
    pub fn is_alive(&self) -> bool {
        // SAFETY: IsWindow accepts any handle value, including stale ones.
        unsafe { IsWindow(Some(self.0)) }.as_bool()
    }

    /// Brings the window to the front and gives it keyboard focus (#68).
    /// Windows only lets a process do this in some cases (e.g. it was
    /// started from the foreground window), so this can be refused: returns
    /// whether the window is in the foreground afterwards.
    pub fn bring_to_front(&self) -> bool {
        // SAFETY: both calls accept any handle value, including stale ones.
        unsafe {
            let _ = SetForegroundWindow(self.0);
            GetForegroundWindow() == self.0
        }
    }

    pub fn is_minimized(&self) -> bool {
        // SAFETY: IsIconic accepts any handle value.
        unsafe { IsIconic(self.0) }.as_bool()
    }

    /// The window that has the keyboard now, whichever program owns it.
    /// None while no window has it (e.g. during a switch). For #72's log.
    pub fn foreground() -> Option<Self> {
        // SAFETY: no arguments; returns a null handle when there is none.
        let hwnd = unsafe { GetForegroundWindow() };
        (!hwnd.is_invalid()).then_some(Self(hwnd))
    }

    /// The handle's value, to tell windows apart in logs.
    pub fn id(&self) -> usize {
        self.0.0 as usize
    }

    /// The title bar text (empty if none or if the window is gone).
    pub fn title(&self) -> String {
        let mut buf = [0u16; 256];
        // SAFETY: `buf` is a writable buffer; the length is passed with it.
        let n = unsafe { GetWindowTextW(self.0, &mut buf) };
        String::from_utf16_lossy(&buf[..n.max(0) as usize])
    }

    /// The window class name, which names the kind of window (a game's
    /// main window, a console, a menu...). Empty if the window is gone.
    pub fn class_name(&self) -> String {
        let mut buf = [0u16; 256];
        // SAFETY: as in `title`.
        let n = unsafe { GetClassNameW(self.0, &mut buf) };
        String::from_utf16_lossy(&buf[..n.max(0) as usize])
    }

    /// The id of the process that owns the window (0 if it is gone).
    pub fn process_id(&self) -> u32 {
        let mut pid = 0;
        // SAFETY: `pid` is a writable u32; stale handles just return 0.
        unsafe { GetWindowThreadProcessId(self.0, Some(&mut pid)) };
        pid
    }

    pub fn is_visible(&self) -> bool {
        // SAFETY: IsWindowVisible accepts any handle value.
        unsafe { IsWindowVisible(self.0) }.as_bool()
    }

    /// The client area's position and size on screen, in pixels (#85).
    /// None if the window is gone.
    pub fn client_on_screen(&self) -> Option<crate::ScreenRect> {
        crate::cursor::client_on_screen(self.0)
    }

    /// The client area's size in pixels, or None if the window is gone.
    pub fn client_size(&self) -> Option<(u32, u32)> {
        let mut r = RECT::default();
        // SAFETY: `r` is a writable RECT; stale handles just fail.
        unsafe { GetClientRect(self.0, &mut r) }.ok()?;
        Some((
            (r.right - r.left).max(0) as u32,
            (r.bottom - r.top).max(0) as u32,
        ))
    }

    /// Where the client area sits inside the image WGC captures, in pixels.
    ///
    /// WGC captures the window's visible frame (DWM's "extended frame
    /// bounds", which excludes the invisible resize border). The client area
    /// is the part the game draws into. None if the window is gone.
    fn client_in_frame(&self) -> Option<Rect> {
        let mut frame = RECT::default();
        // SAFETY: `frame` is a writable RECT and the size matches it. A stale
        // handle makes the call fail; it doesn't cause undefined behaviour.
        unsafe {
            DwmGetWindowAttribute(
                self.0,
                DWMWA_EXTENDED_FRAME_BOUNDS,
                (&raw mut frame).cast(),
                size_of::<RECT>() as u32,
            )
        }
        .ok()?;
        let mut client = RECT::default();
        // SAFETY: `client` is a writable RECT; stale handles just fail.
        unsafe { GetClientRect(self.0, &mut client) }.ok()?;
        let mut origin = POINT::default();
        // SAFETY: `origin` is a writable POINT; stale handles just fail.
        if !unsafe { ClientToScreen(self.0, &mut origin) }.as_bool() {
            return None;
        }
        Some(Rect {
            x: origin.x - frame.left,
            y: origin.y - frame.top,
            width: client.right - client.left,
            height: client.bottom - client.top,
        })
    }
}

/// A rectangle in pixels. Signed, because Win32 coordinates can be negative.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rect {
    x: i32,
    y: i32,
    width: i32,
    height: i32,
}

/// While a window resizes, WGC can deliver a frame or two whose surface lags
/// behind the new client area. Skip up to this many such frames in a row
/// (about 1/6 s at 60 fps) before showing a clipped one, so a resize doesn't
/// recreate our texture once per in-between size.
const SETTLE_FRAMES: u32 = 10;

/// The part of a captured surface to copy.
struct Crop {
    region: D3D11_BOX,
    /// False if the client area didn't fit and was clipped.
    complete: bool,
}

/// The client area, clipped to the content WGC reported and to the surface
/// itself (they can disagree while the window is resizing). None if nothing
/// is left, e.g. while the window is minimized.
fn copy_box(client: Option<Rect>, content: (i32, i32), surface: (u32, u32)) -> Option<Crop> {
    let (cw, ch) = content;
    // Without client information, take the whole content.
    let r = client.unwrap_or(Rect {
        x: 0,
        y: 0,
        width: cw,
        height: ch,
    });
    let clamp = |v: i32, max: u32| v.clamp(0, i32::try_from(max).unwrap_or(i32::MAX)) as u32;
    let limit_w = surface.0.min(cw.max(0) as u32);
    let limit_h = surface.1.min(ch.max(0) as u32);
    let left = clamp(r.x, limit_w);
    let top = clamp(r.y, limit_h);
    let right = clamp(r.x.saturating_add(r.width), limit_w);
    let bottom = clamp(r.y.saturating_add(r.height), limit_h);
    let complete = client.is_none()
        || (
            i64::from(left),
            i64::from(top),
            i64::from(right),
            i64::from(bottom),
        ) == (
            i64::from(r.x),
            i64::from(r.y),
            i64::from(r.x) + i64::from(r.width),
            i64::from(r.y) + i64::from(r.height),
        );
    (right > left && bottom > top).then_some(Crop {
        region: D3D11_BOX {
            left,
            top,
            front: 0,
            right,
            bottom,
            back: 1,
        },
        complete,
    })
}

/// The latest captured frame: the target's client area, in a texture we own.
/// It is reused for every frame of the same size, so read it before the next
/// call to [`WindowCapture::latest_frame`].
pub struct CapturedFrame {
    pub(crate) texture: ID3D11Texture2D,
    /// How the upscale shader reads `texture`. Made with the texture.
    pub(crate) view: ID3D11ShaderResourceView,
    pub width: u32,
    pub height: u32,
    /// When WGC captured it: 100 ns units on the QPC clock. None if this
    /// Windows build doesn't provide it (older than Windows 10 2004).
    pub(crate) captured: Option<i64>,
}

impl CapturedFrame {
    /// Milliseconds from WGC's timestamp to now. Normally small or negative
    /// (the timestamp is the vblank DWM will show the frame at, which can be
    /// ahead); a large value means the frame reached us late (#72). None
    /// without a timestamp.
    pub fn age_ms(&self) -> Option<f64> {
        self.captured.map(|t| (now_100ns() - t) as f64 / 10_000.0)
    }

    /// WGC's timestamp: 100 ns units on the QPC clock. The gaps between
    /// frames give the game's frame rate (#61). None as for `age_ms`.
    pub fn captured(&self) -> Option<i64> {
        self.captured
    }

    pub(crate) fn new(device: &ID3D11Device, width: u32, height: u32) -> Result<Self> {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            // Same format as WGC's frames, so a plain copy works.
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            // The upscale shaders (#13, #14) read it as their input.
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut texture = None;
        // SAFETY: `desc` is fully initialized, no initial data is passed, and
        // the out-pointer is a live local of the right type.
        unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture))? };
        let texture = texture.expect("CreateTexture2D succeeded without a texture");
        let mut view = None;
        // SAFETY: `texture` is live and has the shader-resource bind flag;
        // the out-pointer is a live local of the right type.
        unsafe { device.CreateShaderResourceView(&texture, None, Some(&mut view))? };
        Ok(Self {
            texture,
            view: view.expect("CreateShaderResourceView succeeded without a view"),
            width,
            height,
            captured: None,
        })
    }
}

pub struct WindowCapture {
    pool: Direct3D11CaptureFramePool,
    session: GraphicsCaptureSession,
    device: IDirect3DDevice,
    d3d: ID3D11Device,
    context: ID3D11DeviceContext,
    target: TargetWindow,
    /// Size of WGC's pool buffers; they are recreated when the window resizes.
    size: SizeInt32,
    /// Our copy of the client area. Created on the first frame, recreated
    /// only when the client area changes size.
    frame: Option<CapturedFrame>,
    resizes: u32,
    /// Clipped frames skipped in a row (see [`SETTLE_FRAMES`]).
    clipped_streak: u32,
    /// Auto-reset event that WGC's FrameArrived sets, so the render loop
    /// can sleep until a frame comes instead of polling. We own it.
    pub(crate) arrived: HANDLE,
    arrived_token: i64,
}

impl WindowCapture {
    pub fn new(gpu: &Gpu, target: TargetWindow) -> Result<Self> {
        // WinRT (the API family WGC belongs to) needs a COM apartment on
        // this thread. "Already initialized" is fine, so ignore the result.
        // SAFETY: plain initialization call with a valid flag.
        let _ = unsafe { RoInitialize(RO_INIT_MULTITHREADED) };

        // WGC speaks WinRT's IDirect3DDevice, so wrap our D3D11 device.
        let dxgi: IDXGIDevice = gpu.device.cast()?;
        // SAFETY: `dxgi` is a valid DXGI device for our live D3D11 device.
        let device: IDirect3DDevice =
            unsafe { CreateDirect3D11DeviceFromDXGIDevice(&dxgi)? }.cast()?;

        let interop = windows::core::factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()?;
        // SAFETY: `target.0` came from FindWindowW. A stale handle makes the
        // call fail with an error; it doesn't cause undefined behaviour.
        let item: GraphicsCaptureItem = unsafe { interop.CreateForWindow(target.0)? };
        let size = item.Size()?;

        // Free-threaded: frames can be pulled from any thread without a
        // dispatcher queue (we poll from the render loop).
        let pool =
            Direct3D11CaptureFramePool::CreateFreeThreaded(&device, FORMAT, POOL_BUFFERS, size)?;
        let session = pool.CreateCaptureSession(&item)?;
        // Not supported on every Windows 10 build; failing is harmless.
        let _ = session.SetIsCursorCaptureEnabled(false);
        let _ = session.SetIsBorderRequired(false);
        // SAFETY: no security attributes, auto-reset, not signalled, no
        // name. We own the handle; it is closed on drop.
        let arrived = unsafe { CreateEventW(None, false, false, PCWSTR::null())? };
        // HANDLE isn't Send; the handler runs on a WGC thread, so pass the
        // value. The event outlives the handler: Drop removes the handler
        // before closing it.
        let raw = arrived.0 as usize;
        let arrived_token = pool.FrameArrived(&TypedEventHandler::new(move |_, _| {
            // SAFETY: `raw` is our live event handle (see above).
            unsafe { SetEvent(HANDLE(raw as *mut _))? };
            Ok(())
        }))?;
        session.StartCapture()?;
        Ok(Self {
            pool,
            session,
            device,
            d3d: gpu.device.clone(),
            context: gpu.context.clone(),
            target,
            size,
            frame: None,
            resizes: 0,
            clipped_streak: 0,
            arrived,
            arrived_token,
        })
    }

    /// The newest frame since the last call, or None if nothing changed (or
    /// the window is minimized). Older queued frames are skipped, so we
    /// always show the latest one.
    pub fn latest_frame(&mut self) -> Result<Option<&CapturedFrame>> {
        let mut latest = None;
        // TryGetNextFrame fails (rather than returning null) when the queue
        // is empty, so treat any error as "no more frames".
        while let Ok(frame) = self.pool.TryGetNextFrame() {
            latest = Some(frame);
        }
        let Some(frame) = latest else { return Ok(None) };

        let content = frame.ContentSize()?;
        if content.Width != self.size.Width || content.Height != self.size.Height {
            // The window changed size (e.g. the game switched resolution).
            // Recreate the pool's buffers at the new size; the frame we hold
            // is still valid until it is dropped at the end of this call.
            self.size = content;
            self.pool
                .Recreate(&self.device, FORMAT, POOL_BUFFERS, content)?;
        }

        let access: IDirect3DDxgiInterfaceAccess = frame.Surface()?.cast()?;
        // SAFETY: WGC surfaces are backed by D3D11 textures on our device.
        let source: ID3D11Texture2D = unsafe { access.GetInterface()? };
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        // SAFETY: `desc` is a writable descriptor of the matching type.
        unsafe { source.GetDesc(&mut desc) };

        let Some(crop) = copy_box(
            self.target.client_in_frame(),
            (content.Width, content.Height),
            (desc.Width, desc.Height),
        ) else {
            return Ok(None);
        };
        if crop.complete {
            self.clipped_streak = 0;
        } else if self.clipped_streak < SETTLE_FRAMES {
            // Mid-resize: wait for a frame that holds the whole client area.
            self.clipped_streak += 1;
            return Ok(None);
        }
        let src_box = crop.region;
        let (width, height) = (src_box.right - src_box.left, src_box.bottom - src_box.top);
        if self
            .frame
            .as_ref()
            .is_none_or(|f| (f.width, f.height) != (width, height))
        {
            // Drop the old texture before creating the new one, so VRAM
            // doesn't briefly hold both.
            self.frame = None;
            self.frame = Some(CapturedFrame::new(&self.d3d, width, height)?);
            self.resizes += 1;
        }
        let captured = frame.SystemRelativeTime().ok().map(|t| t.Duration);
        let dest = self.frame.as_mut().expect("frame was created above");
        dest.captured = captured;
        // SAFETY: both textures are B8G8R8A8 on the same device, `src_box`
        // lies inside `source` (clipped by copy_box), and its size equals
        // `dest`'s, so the copy stays inside both.
        unsafe {
            self.context.CopySubresourceRegion(
                &dest.texture,
                0,
                0,
                0,
                0,
                &source,
                0,
                Some(&src_box),
            );
        }
        // `frame` (and `source`) drop here, handing the buffer back to WGC.
        // Our copy was queued on the GPU before that, so it reads the right
        // contents: the GPU runs commands in order.
        Ok(Some(&*dest))
    }

    /// Sleeps until WGC has a new frame queued (or `timeout`); true if one
    /// came. A frame that came since the last wait counts at once.
    pub fn wait_for_frame(&self, timeout: Duration) -> bool {
        let ms = u32::try_from(timeout.as_millis()).unwrap_or(u32::MAX);
        // SAFETY: `self.arrived` is a live event handle we own.
        unsafe { WaitForSingleObject(self.arrived, ms) == WAIT_OBJECT_0 }
    }

    /// Sets the timestamp of the frame held in [`WindowCapture::frame`].
    /// For a repeated picture that replaced the newer original before it
    /// was shown: the picture is the original's, so its timestamp is too.
    pub fn restamp(&mut self, captured: Option<i64>) {
        if let Some(f) = &mut self.frame {
            f.captured = captured;
        }
    }

    /// The last frame returned by [`WindowCapture::latest_frame`], if any.
    pub fn frame(&self) -> Option<&CapturedFrame> {
        self.frame.as_ref()
    }

    /// How many times our frame texture was (re)created. 1 after the first
    /// frame; it grows only when the client area changes size.
    pub fn resizes(&self) -> u32 {
        self.resizes
    }
}

impl Drop for WindowCapture {
    fn drop(&mut self) {
        let _ = self.pool.RemoveFrameArrived(self.arrived_token);
        let _ = self.session.Close();
        let _ = self.pool.Close();
        // SAFETY: we own the handle and the handler that used it is gone.
        let _ = unsafe { CloseHandle(self.arrived) };
    }
}

/// The capture in use: the monitor with Desktop Duplication (default, #102)
/// or the game's window with WGC (`--capture window`). Same calls for both.
pub enum Capture {
    Screen(crate::ScreenCapture),
    Window(WindowCapture),
}

impl Capture {
    /// See [`WindowCapture::latest_frame`].
    pub fn latest_frame(&mut self) -> Result<Option<&CapturedFrame>> {
        match self {
            Self::Screen(c) => c.latest_frame(),
            Self::Window(c) => c.latest_frame(),
        }
    }

    /// See [`WindowCapture::wait_for_frame`].
    pub fn wait_for_frame(&self, timeout: Duration) -> bool {
        match self {
            Self::Screen(c) => c.wait_for_frame(timeout),
            Self::Window(c) => c.wait_for_frame(timeout),
        }
    }

    /// See [`WindowCapture::restamp`].
    pub fn restamp(&mut self, captured: Option<i64>) {
        match self {
            Self::Screen(c) => c.restamp(captured),
            Self::Window(c) => c.restamp(captured),
        }
    }

    /// See [`WindowCapture::frame`].
    pub fn frame(&self) -> Option<&CapturedFrame> {
        match self {
            Self::Screen(c) => c.frame(),
            Self::Window(c) => c.frame(),
        }
    }

    /// See [`WindowCapture::resizes`].
    pub fn resizes(&self) -> u32 {
        match self {
            Self::Screen(c) => c.resizes(),
            Self::Window(c) => c.resizes(),
        }
    }

    /// Why no frames come, if the capture knows (screen capture only).
    pub fn last_error(&self) -> Option<String> {
        match self {
            Self::Screen(c) => c.last_error(),
            Self::Window(_) => None,
        }
    }

    /// The event set when a frame arrives.
    pub(crate) fn arrived(&self) -> HANDLE {
        match self {
            Self::Screen(c) => c.arrived,
            Self::Window(c) => c.arrived,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Rect, copy_box};

    fn rect(x: i32, y: i32, width: i32, height: i32) -> Option<Rect> {
        Some(Rect {
            x,
            y,
            width,
            height,
        })
    }

    /// The crop as [left, top, right, bottom], plus whether it is complete.
    fn sides(c: Option<super::Crop>) -> Option<([u32; 4], bool)> {
        c.map(|c| {
            let b = c.region;
            ([b.left, b.top, b.right, b.bottom], c.complete)
        })
    }

    #[test]
    fn borderless_takes_everything() {
        let b = copy_box(rect(0, 0, 1920, 1080), (1920, 1080), (1920, 1080));
        assert_eq!(sides(b), Some(([0, 0, 1920, 1080], true)));
    }

    #[test]
    fn windowed_drops_title_bar_and_borders() {
        // A 960x540 client area under a 31 px title bar, 1 px borders.
        let b = copy_box(rect(1, 31, 960, 540), (962, 572), (962, 572));
        assert_eq!(sides(b), Some(([1, 31, 961, 571], true)));
    }

    #[test]
    fn clipped_to_the_smaller_surface_while_resizing() {
        // The window grew; this frame's surface is still the old size.
        let b = copy_box(rect(0, 0, 1920, 1080), (1920, 1080), (960, 540));
        assert_eq!(sides(b), Some(([0, 0, 960, 540], false)));
    }

    #[test]
    fn without_client_info_takes_the_content() {
        let b = copy_box(None, (800, 600), (832, 608));
        assert_eq!(sides(b), Some(([0, 0, 800, 600], true)));
    }

    #[test]
    fn empty_when_minimized_or_off_surface() {
        assert_eq!(sides(copy_box(rect(0, 0, 0, 0), (1, 1), (1, 1))), None);
        assert_eq!(sides(copy_box(rect(0, 0, 10, 10), (0, 0), (0, 0))), None);
        assert_eq!(
            sides(copy_box(rect(50, 50, 10, 10), (40, 40), (40, 40))),
            None
        );
    }
}
