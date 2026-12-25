//! The swap chain: the set of images our window shows in turn. The upscale
//! pass (#13) writes the captured frame, scaled to the window's size, into
//! the back buffer (the image being prepared), and we present it; with
//! vsync, the image goes on screen at the next monitor refresh ("vblank").
//! The buffers are the window's size, so DXGI never stretches the image.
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
//!
//! **Side-by-side view** (#83): with [`Presenter::set_compare`], frames that
//! go through the network show bicubic on the left half, the model on the
//! right, and a white line between them (`compare.rs`).
//!
//! **Frame generation** (#61): with [`Presenter::set_framegen`], upscaled
//! frames go into a two-frame history first. [`Presenter::present_generated`]
//! shows a frame between the previous and the new one, and
//! [`Presenter::present_held`] shows the new one a refresh later
//! (`framegen.rs`).

use std::time::Duration;

use windows::Win32::Foundation::{CloseHandle, HANDLE, RECT, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D11::{
    ID3D11DeviceContext1, ID3D11RenderTargetView, ID3D11Texture2D, ID3D11UnorderedAccessView,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    DXGI_FRAME_STATISTICS, DXGI_PRESENT, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
    DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT, DXGI_SWAP_EFFECT_FLIP_DISCARD,
    DXGI_USAGE_RENDER_TARGET_OUTPUT, DXGI_USAGE_UNORDERED_ACCESS, IDXGIDevice, IDXGIFactory2,
    IDXGISwapChain2,
};
use windows::Win32::System::Threading::{WaitForMultipleObjects, WaitForSingleObject};
use windows::core::Interface;

use crate::clock::{now_100ns, ticks_to_100ns};
use crate::compare::{DIVIDER_COLOR, SplitView, divider_rect};
use crate::cursor::CursorDraw;
use crate::framegen::{FrameGenMode, FrameHistory, Pick, STEADY_SLOTS};
use crate::fsr::Fsr;
use crate::timing::GpuTimer;
use crate::upscale::Upscaler;
use crate::{Capture, CapturedFrame, Gpu, Network, OutputWindow, Result, SystemCursor};

/// The flags the swap chain is created with.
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
    /// Views of the back buffer: `target` to paint the border into, `output`
    /// for the upscale shader to write. Made once; D3D11 keeps them pointing
    /// at whichever buffer is the current back buffer.
    target: ID3D11RenderTargetView,
    output: ID3D11UnorderedAccessView,
    /// The back buffer itself, for the side-by-side copy. Like the views,
    /// it always refers to the current back buffer.
    back: ID3D11Texture2D,
    /// Bicubic for the left half when comparing (#83); None = off.
    split: Option<SplitView>,
    upscaler: Upscaler,
    /// The trained network (#14), if a pack was loaded. Used whenever the
    /// frame size fits it; otherwise frames fall back to `upscaler`.
    network: Option<Network>,
    /// Whether the last frame went through the network.
    used_network: bool,
    /// FSR 1 (#122), if turned on: used instead of bicubic, also as the
    /// network's fallback when the frame size doesn't fit it.
    fsr: Option<Fsr>,
    /// GPU time of the upscale pass (#15).
    timer: GpuTimer,
    border: bool,
    /// The mouse cursor drawn over the image in overlay mode (#85).
    cursor: CursorDraw,
    /// Whether the last upscale drew the side-by-side view.
    comparing: bool,
    /// The last two upscaled frames, with frame generation on (#61).
    history: Option<FrameHistory>,
    /// A real frame held back behind a generated one: its WGC time (None
    /// if it has none). Shown by `present_held`.
    held: Option<Option<i64>>,
    /// DXGI's (presents shown, refreshes passed) at the last look, and the
    /// refreshes without a new picture counted since (#109).
    shown: Option<(u32, u32)>,
    missed: u32,
    /// Steady timing (#109): the game time of the last picture shown.
    shown_time: Option<i64>,
}

/// What [`Presenter::present_steady`] put on screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Steady {
    /// A real game frame.
    Game,
    /// A frame made between two game frames.
    Generated,
    /// Nothing: the picture due is already on screen (the game's next frame
    /// is late). The slot is still free.
    Nothing,
}

/// When the next present reaches the screen: `ahead` refreshes after the last
/// one shown (`sync`), but not in the past. 100 ns units.
fn next_vblank(sync: i64, ahead: u32, refresh: i64, now: i64) -> i64 {
    let v = sync + i64::from(ahead.clamp(1, 4)) * refresh;
    if v > now {
        v
    } else {
        v + ((now - v) / refresh + 1) * refresh
    }
}

/// Refreshes that went by without a new picture between two readings of
/// (presents shown, refresh of the last one). The counters wrap. Before the
/// first present DXGI gives refresh 0, not the real count: nothing to
/// compare with yet.
fn missed_refreshes(before: (u32, u32), now: (u32, u32)) -> u32 {
    if before.1 == 0 {
        return 0;
    }
    let presents = now.0.wrapping_sub(before.0);
    let refreshes = now.1.wrapping_sub(before.1);
    refreshes.saturating_sub(presents)
}

impl Presenter {
    /// A swap chain for `window` with buffers the window's size. Captured
    /// frames of any size are upscaled to it (bicubic for now, #13).
    pub fn new(gpu: &Gpu, window: &OutputWindow) -> Result<Self> {
        let (width, height) = window.size();
        let dxgi: IDXGIDevice = gpu.device.cast()?;
        // SAFETY: plain COM getters on live interfaces.
        let factory: IDXGIFactory2 = unsafe { dxgi.GetAdapter()?.GetParent()? };
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: width,
            Height: height,
            // RGBA rather than the captured frames' BGRA: compute shaders
            // can write R8G8B8A8 on every D3D11 GPU. The shader reads the
            // frame as RGBA either way, so the colours come out right.
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            // Unordered access lets the compute shader write the buffer.
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT | DXGI_USAGE_UNORDERED_ACCESS,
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
        let (mut target, mut output) = (None, None);
        // SAFETY: the back buffer is a live texture of our swap chain, made
        // with render-target and unordered-access usage; the out-pointers
        // are live locals of the right types.
        let back: ID3D11Texture2D = unsafe {
            let back: ID3D11Texture2D = swap_chain.GetBuffer(0)?;
            gpu.device
                .CreateRenderTargetView(&back, None, Some(&mut target))?;
            gpu.device
                .CreateUnorderedAccessView(&back, None, Some(&mut output))?;
            back
        };
        Ok(Self {
            swap_chain,
            waitable,
            width,
            height,
            in_flight: [InFlight::default(); IN_FLIGHT],
            next: 0,
            context1: gpu.context.cast()?,
            target: target.expect("CreateRenderTargetView succeeded without a view"),
            output: output.expect("CreateUnorderedAccessView succeeded without a view"),
            back,
            split: None,
            upscaler: Upscaler::new(gpu)?,
            network: None,
            used_network: false,
            fsr: None,
            timer: GpuTimer::new(&gpu.device)?,
            border: true,
            cursor: CursorDraw::new(gpu)?,
            comparing: false,
            history: None,
            held: None,
            shown: None,
            missed: 0,
            shown_time: None,
        })
    }

    /// Upscale with this network from now on (None: bicubic only).
    pub fn set_network(&mut self, network: Option<Network>) {
        self.network = network;
    }

    /// Whether the last presented frame went through the network (false:
    /// FSR or bicubic, because no pack is loaded or the frame size doesn't
    /// fit).
    pub fn using_network(&self) -> bool {
        self.used_network
    }

    /// Upscale with FSR 1 (#122) instead of bicubic from now on, sharpened
    /// by `sharpness` stops (0 = strongest; None = no sharpening).
    pub fn use_fsr(&mut self, gpu: &Gpu, sharpness: Option<f32>) -> Result<()> {
        self.fsr = Some(Fsr::new(gpu, sharpness)?);
        Ok(())
    }

    /// What upscaled the last frame: "model", "FSR 1" or "bicubic".
    pub fn upscaler_name(&self) -> &'static str {
        match (self.used_network, self.fsr.is_some()) {
            (true, _) => "model",
            (false, true) => "FSR 1",
            (false, false) => "bicubic",
        }
    }

    /// Side-by-side view on or off (#83): when the network or FSR runs,
    /// the left half shows bicubic instead. Makes one output-sized texture when on.
    pub fn set_compare(&mut self, gpu: &Gpu, on: bool) -> Result<()> {
        self.split = if on {
            Some(SplitView::new(gpu, (self.width, self.height))?)
        } else {
            None
        };
        Ok(())
    }

    /// Shows or hides the green running indicator (on by default).
    pub fn set_border(&mut self, on: bool) {
        self.border = on;
    }

    /// Draws `cursor`'s shape with its hotspot at output pixel `at` on the
    /// next frames (#85); None draws no cursor.
    pub fn set_cursor(&mut self, gpu: &Gpu, cursor: Option<(SystemCursor, (i32, i32))>) {
        self.cursor.set(gpu, cursor);
    }

    /// Blocks until the queue has room for a frame, or `timeout` passes.
    /// Returns true if there is room. Call once before each present.
    pub fn wait_for_slot(&self, timeout: Duration) -> bool {
        let ms = u32::try_from(timeout.as_millis()).unwrap_or(u32::MAX);
        // SAFETY: `self.waitable` is a live handle we own.
        unsafe { WaitForSingleObject(self.waitable, ms) == WAIT_OBJECT_0 }
    }

    /// Like [`Presenter::wait_for_slot`], but also wakes when `capture`
    /// gets a new frame, so work on it can start before the slot opens.
    /// True only if there is room for a frame; an arrival returns false.
    pub fn wait_for_slot_or_frame(&self, capture: &Capture, timeout: Duration) -> bool {
        let ms = u32::try_from(timeout.as_millis()).unwrap_or(u32::MAX);
        // When both are set, the first handle wins and the event stays
        // set, so the arrival is not lost.
        // SAFETY: both are live handles, owned by us and by `capture`.
        unsafe {
            WaitForMultipleObjects(&[self.waitable, capture.arrived()], false, ms) == WAIT_OBJECT_0
        }
    }

    /// Frame generation on (`Some(mode)`) or off (#61, `framegen.rs`): keeps
    /// the last two upscaled frames (two output-sized textures, made when
    /// turned on, plus the motion search's buffers), so
    /// [`Presenter::present_generated`] can show a frame between them.
    /// `steady` keeps more frames, for [`Presenter::present_steady`].
    /// Returns whether in-between frames follow the motion.
    pub fn set_framegen(
        &mut self,
        gpu: &Gpu,
        mode: Option<FrameGenMode>,
        steady: bool,
    ) -> Result<bool> {
        let slots = if steady { STEADY_SLOTS } else { 2 };
        let size = (self.width, self.height);
        self.history = match mode {
            Some(m) => Some(FrameHistory::new(gpu, size, m, slots)?),
            None => None,
        };
        self.held = None;
        Ok(self
            .history
            .as_ref()
            .is_some_and(FrameHistory::follows_motion))
    }

    /// Whether a real frame is waiting for [`Presenter::present_held`].
    pub fn holding(&self) -> bool {
        self.held.is_some()
    }

    /// Forget the previous frame, so the next one is not mixed with it
    /// (after a pause, or when the game was not generating), and drop a
    /// held-back real frame, which would be stale by then.
    pub fn forget_previous(&mut self) {
        self.held = None;
        self.shown = None;
        self.shown_time = None;
        if let Some(h) = &mut self.history {
            h.reset();
        }
    }

    /// Upscales `frame` into the back buffer and presents it with vsync.
    /// Frames of any size work; nothing is created per frame. With frame
    /// generation on, the frame is also kept as the newest in the history.
    pub fn present(&mut self, gpu: &Gpu, frame: &CapturedFrame) -> Result<()> {
        self.held = None;
        self.timer.begin(&gpu.context);
        match self.history_targets() {
            Some((uav, tex)) => {
                self.upscale(gpu, frame, &uav, &tex)?;
                let h = self.history.as_mut().expect("history_targets checked it");
                h.push(frame.captured.unwrap_or(0));
                h.copy_latest(gpu, &self.back);
                self.shown_time = frame.captured;
            }
            None => {
                let (uav, back) = (self.output.clone(), self.back.clone());
                self.upscale(gpu, frame, &uav, &back)?;
            }
        }
        self.timer.end(&gpu.context);
        self.finish(gpu, frame, frame.captured)
    }

    /// Frame generation (#61): upscales `frame` into the history and, if
    /// there is a previous frame, presents the in-between frame (a 50/50
    /// mix in step 1) and holds `frame` back for the next refresh
    /// ([`Presenter::present_held`]). Returns whether it generated; if not
    /// (no previous frame, or frame generation is off), `frame` itself was
    /// presented.
    pub fn present_generated(&mut self, gpu: &Gpu, frame: &CapturedFrame) -> Result<bool> {
        let Some((uav, tex)) = self.history_targets() else {
            self.present(gpu, frame)?;
            return Ok(false);
        };
        self.timer.begin(&gpu.context);
        self.upscale(gpu, frame, &uav, &tex)?;
        let h = self.history.as_mut().expect("history_targets checked it");
        h.push(frame.captured.unwrap_or(0));
        let generated = h.has_pair();
        if generated {
            h.middle(gpu, &self.output);
        } else {
            h.copy_latest(gpu, &self.back);
        }
        self.timer.end(&gpu.context);
        if generated {
            // Its latency is not measured: only real frames are, so the
            // readout shows what generation costs the game's own frames.
            self.held = Some(frame.captured);
            self.finish(gpu, frame, None)?;
        } else {
            self.finish(gpu, frame, frame.captured)?;
        }
        Ok(generated)
    }

    /// Presents the real frame held back by
    /// [`Presenter::present_generated`]. `frame` is the same captured frame
    /// (still the newest; only the cursor reads it). Returns false, doing
    /// nothing, if no frame is held.
    pub fn present_held(&mut self, gpu: &Gpu, frame: &CapturedFrame) -> Result<bool> {
        let (Some(captured), Some(h)) = (self.held.take(), &self.history) else {
            return Ok(false);
        };
        h.copy_latest(gpu, &self.back);
        self.finish(gpu, frame, captured)?;
        Ok(true)
    }

    /// Steady timing (#109): upscales the new game frame `frame` into the
    /// history without showing it; [`Presenter::present_steady`] decides
    /// when. Does nothing with frame generation off.
    pub fn add_frame(&mut self, gpu: &Gpu, frame: &CapturedFrame) -> Result<()> {
        let Some((uav, tex)) = self.history_targets() else {
            return Ok(());
        };
        self.timer.begin(&gpu.context);
        self.upscale(gpu, frame, &uav, &tex)?;
        self.timer.end(&gpu.context);
        if let Some(h) = &mut self.history {
            h.push(frame.captured.unwrap_or(0));
        }
        Ok(())
    }

    /// Steady timing (#109): presents the game as it was `delay` before the
    /// next refresh, a real frame if one falls there, else one made between
    /// its neighbours. So motion moves in equal steps even when the game's
    /// frames come unevenly, as long as none is later than the delay allows.
    /// `frame` is only read for the cursor.
    pub fn present_steady(
        &mut self,
        gpu: &Gpu,
        frame: &CapturedFrame,
        delay: Duration,
        refresh: Duration,
    ) -> Result<Steady> {
        let refresh = (refresh.as_nanos() / 100) as i64;
        let mut at = self.next_shown(refresh) - (delay.as_nanos() / 100) as i64;
        // Never backwards, e.g. just after the delay grew.
        if let Some(last) = self.shown_time {
            at = at.max(last);
        }
        let Some(h) = &mut self.history else {
            return Ok(Steady::Nothing);
        };
        let Some((pick, time)) = h.pick_at(at, refresh / 4) else {
            return Ok(Steady::Nothing);
        };
        if self.shown_time.is_some_and(|last| time <= last) {
            return Ok(Steady::Nothing);
        }
        let shown = match pick {
            Pick::Frame(back) => {
                h.copy(gpu, back, &self.back);
                Steady::Game
            }
            Pick::Between { prev, phase } => {
                self.timer.begin(&gpu.context);
                h.between(gpu, &self.output, prev, phase);
                self.timer.end(&gpu.context);
                Steady::Generated
            }
        };
        self.shown_time = Some(time);
        // As in `present_generated`, only real frames have a latency.
        self.finish(gpu, frame, (shown == Steady::Game).then_some(time))?;
        Ok(shown)
    }

    /// When a frame presented now reaches the screen (100 ns units).
    fn next_shown(&self, refresh: i64) -> i64 {
        let now = now_100ns();
        let mut stats = DXGI_FRAME_STATISTICS::default();
        // SAFETY: `stats` is a writable struct of the right type; both are
        // plain getters on our live swap chain.
        let (known, last) = unsafe {
            (
                self.swap_chain.GetFrameStatistics(&mut stats).is_ok(),
                self.swap_chain.GetLastPresentCount(),
            )
        };
        match last {
            Ok(id) if known && stats.SyncQPCTime != 0 => next_vblank(
                ticks_to_100ns(stats.SyncQPCTime),
                id.wrapping_add(1).wrapping_sub(stats.PresentCount),
                refresh,
                now,
            ),
            // Before the first picture: within a refresh is close enough.
            _ => now + refresh / 2,
        }
    }

    /// The history slot the next frame goes into, if frame generation is on
    /// and the history is the output's size. Cloned COM pointers (a
    /// reference-count bump, no allocation), so `self` stays free to borrow.
    fn history_targets(&self) -> Option<(ID3D11UnorderedAccessView, ID3D11Texture2D)> {
        let h = self.history.as_ref()?;
        (h.size() == (self.width, self.height)).then(|| {
            let (uav, tex) = h.incoming();
            (uav.clone(), tex.clone())
        })
    }

    /// Upscales `frame` into `dst` (an output-sized RGBA texture and its
    /// writable view): the network if it fits, else FSR if on, else
    /// bicubic, plus the side-by-side left half when comparing.
    fn upscale(
        &mut self,
        gpu: &Gpu,
        frame: &CapturedFrame,
        dst: &ID3D11UnorderedAccessView,
        dst_texture: &ID3D11Texture2D,
    ) -> Result<()> {
        let input = (frame.width, frame.height);
        let output = (self.width, self.height);
        self.used_network = match &mut self.network {
            Some(net) => net.run(gpu, &frame.view, input, dst, output)?,
            None => false,
        };
        let used_fsr = !self.used_network && self.fsr.is_some();
        if let (false, Some(fsr)) = (self.used_network, &mut self.fsr) {
            fsr.run(gpu, &frame.view, input, dst, output)?;
        } else if !self.used_network {
            self.upscaler.run(gpu, &frame.view, input, dst, output);
        }
        self.comparing = match &self.split {
            Some(split) if (self.used_network || used_fsr) && split.size() == output => {
                self.upscaler
                    .run(gpu, &frame.view, input, split.uav(), output);
                split.paste_left(gpu, dst_texture);
                true
            }
            _ => false,
        };
        Ok(())
    }

    /// Draws the cursor, divider and border over the back buffer and
    /// presents it with vsync. `captured` (the WGC time of the frame shown)
    /// is remembered for the latency readout; None skips that.
    fn finish(&mut self, gpu: &Gpu, frame: &CapturedFrame, captured: Option<i64>) -> Result<()> {
        let input = (frame.width, frame.height);
        let output = (self.width, self.height);
        self.cursor
            .draw(gpu, &frame.view, input, &self.output, output);
        if self.comparing {
            let rect = divider_rect(self.width, self.height);
            // SAFETY: `target` views our current back buffer and the rect
            // lies inside it (divider_rect clamps it).
            unsafe {
                self.context1
                    .ClearView(&self.target, &DIVIDER_COLOR, Some(&[rect]))
            };
        }
        if self.border {
            // The buffer is the window's size, so screen pixels = buffer pixels.
            let t = border_thickness(self.width, self.width);
            let rects = border_rects(self.width, self.height, t);
            // SAFETY: `target` views our current back buffer and the rects
            // lie inside it (border_rects clamps them).
            unsafe {
                self.context1
                    .ClearView(&self.target, &BORDER_COLOR, Some(&rects))
            };
        }
        // SAFETY: plain call on our live swap chain.
        unsafe { self.swap_chain.Present(1, DXGI_PRESENT(0)).ok()? };
        let Some(captured) = captured else {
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

    /// Refreshes since the last call on which the screen kept the picture
    /// before (#109). With frame generation every refresh should get a new
    /// one, so each of these is a visible hitch. Counted by
    /// [`Presenter::displayed_latency`].
    pub fn take_missed(&mut self) -> u32 {
        std::mem::take(&mut self.missed)
    }

    /// GPU time of an upscale pass that finished since the last call, if
    /// its result has arrived (usually a frame or two late). Never waits.
    pub fn upscale_gpu_time(&mut self, gpu: &Gpu) -> Option<Duration> {
        self.timer.poll(&gpu.context)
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
        let now = (stats.PresentCount, stats.PresentRefreshCount);
        if let Some(before) = self.shown.replace(now) {
            self.missed += missed_refreshes(before, now);
        }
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
    use super::{border_rects, border_thickness, from_100ns, missed_refreshes, next_vblank};
    use std::time::Duration;

    #[test]
    fn next_vblank_is_never_past() {
        assert_eq!(next_vblank(1000, 1, 100, 1010), 1100);
        // One present is still waiting for its refresh.
        assert_eq!(next_vblank(1000, 2, 100, 1010), 1200);
        // Nothing presented for a while.
        assert_eq!(next_vblank(1000, 1, 100, 1100), 1200);
        assert_eq!(next_vblank(1000, 1, 100, 1950), 2000);
        // A nonsense count after a mode change stays close.
        assert!(next_vblank(1000, u32::MAX, 100, 1010) <= 1400);
    }

    #[test]
    fn counts_refreshes_without_a_new_picture() {
        assert_eq!(missed_refreshes((10, 500), (13, 503)), 0);
        assert_eq!(missed_refreshes((10, 500), (13, 505)), 2);
        assert_eq!(missed_refreshes((10, 500), (10, 500)), 0);
        // Nothing shown yet at the first look.
        assert_eq!(missed_refreshes((0, 0), (1, 1_258_292)), 0);
        // The counters wrap around.
        assert_eq!(missed_refreshes((u32::MAX, u32::MAX), (1, 2)), 1);
    }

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
