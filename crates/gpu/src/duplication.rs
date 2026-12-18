//! DXGI Desktop Duplication (#102): captures the monitor the game is on and
//! crops the game's client area out of it, instead of capturing the game's
//! window with Windows Graphics Capture (WGC). On Windows 10, WGC always
//! draws a yellow border around the window it captures, and it stopped
//! sending frames after minimize/restore (#96).
//!
//! Desktop Duplication sees the whole screen, so it would also see our own
//! overlay on top of the game: the overlay asks Windows to leave it out
//! ([`crate::OutputWindow::exclude_from_capture`]).
//!
//! **Threading.** A capture thread polls `AcquireNextFrame` (zero timeout,
//! then a 1 ms sleep: waiting inside it holds the device's lock and stalled
//! the render thread by ~20 ms). For each new desktop image it copies the
//! game's client area into a texture of its own and sets the same "frame
//! arrived" event as WGC, so the render loop sleeps on it the same way
//! (#104). The render thread copies that texture into the
//! [`CapturedFrame`] it hands out. Both threads use the one immediate
//! context, so the device is made multithread-protected: D3D11 then locks
//! around each call. Only copies run on the capture thread, and copies
//! don't change the shader or pipeline state the render thread sets up.
//!
//! **Timestamps.** `LastPresentTime` (QPC ticks) is when the desktop image
//! was last updated. Converted to 100 ns units, it feeds the same cadence
//! and latency code as WGC's timestamps.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Duration;

use windows::Win32::Foundation::{CloseHandle, E_FAIL, HANDLE, HWND, RECT, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BOX, D3D11_TEXTURE2D_DESC, ID3D11Device, ID3D11DeviceContext, ID3D11Multithread,
    ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_MODE_ROTATION_IDENTITY, DXGI_MODE_ROTATION_UNSPECIFIED,
};
use windows::Win32::Graphics::Dxgi::{
    DXGI_ERROR_ACCESS_LOST, DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO, IDXGIDevice,
    IDXGIOutput1, IDXGIOutputDuplication, IDXGIResource,
};
use windows::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
use windows::Win32::System::Threading::{CreateEventW, SetEvent, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::IsIconic;
use windows::core::{Error, Interface, PCWSTR};

use crate::capture::CapturedFrame;
use crate::clock::ticks_to_100ns;
use crate::cursor::client_on_screen;
use crate::{Gpu, Result, ScreenRect, TargetWindow};

/// Pause between polls when the desktop has not changed. AcquireNextFrame
/// holds the device's lock while it waits, which stalled every D3D11 call
/// of the render thread by ~20 ms (measured, `live_screen_capture`), so it
/// is called with a zero timeout and the thread sleeps between polls.
const POLL: Duration = Duration::from_millis(1);
/// Pause before trying again when the duplication can't be made (for
/// example while a UAC prompt is on the secure desktop).
const RETRY: Duration = Duration::from_millis(250);

/// The newest crop from the capture thread.
#[derive(Default)]
struct Latest {
    /// Counts crops, so the render thread can tell a new one.
    seq: u64,
    frame: Option<CapturedFrame>,
    /// Why there are no frames, while there are none.
    error: Option<String>,
}

// SAFETY: D3D11 devices and resources are free-threaded; the immediate
// context is shared only after `SetMultithreadProtected(true)`. `Latest` is
// only reached through the mutex below.
unsafe impl Send for Latest {}

struct Shared {
    stop: AtomicBool,
    latest: Mutex<Latest>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Latest> {
        // A panic on the other thread leaves plain data behind; keep going.
        self.latest.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// What the capture thread needs, moved into it.
struct ThreadParts {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    target: HWND,
    arrived: HANDLE,
}

// SAFETY: as for `Latest`: the device is free-threaded and the context is
// multithread-protected. HWND and the event handle are plain values usable
// from any thread; the event outlives the thread (Drop joins it first).
unsafe impl Send for ThreadParts {}

/// Desktop Duplication of the game's monitor, cropped to the game's client
/// area. Same use as [`crate::WindowCapture`].
pub struct ScreenCapture {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    context: ID3D11DeviceContext,
    device: ID3D11Device,
    /// Auto-reset event the capture thread sets for each new crop. We own it.
    pub(crate) arrived: HANDLE,
    frame: Option<CapturedFrame>,
    seen: u64,
    resizes: u32,
}

impl ScreenCapture {
    pub fn new(gpu: &Gpu, target: TargetWindow) -> Result<Self> {
        let mt: ID3D11Multithread = gpu.context.cast()?;
        // SAFETY: plain setter on a live interface; from now on D3D11 locks
        // around every call on the immediate context.
        let _ = unsafe { mt.SetMultithreadProtected(true) };
        // SAFETY: no security attributes, auto-reset, not signalled, no
        // name. We own the handle; it is closed on drop.
        let arrived = unsafe { CreateEventW(None, false, false, PCWSTR::null())? };
        let shared = Arc::new(Shared {
            stop: AtomicBool::new(false),
            latest: Mutex::new(Latest::default()),
        });
        let parts = ThreadParts {
            device: gpu.device.clone(),
            context: gpu.context.clone(),
            target: target.0,
            arrived,
        };
        let s = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("xrender-capture".into())
            .spawn(move || capture_thread(&s, parts));
        let thread = match thread {
            Ok(t) => t,
            Err(e) => {
                // SAFETY: we own the handle and no thread uses it.
                let _ = unsafe { CloseHandle(arrived) };
                return Err(Error::new(E_FAIL, format!("capture thread: {e}")));
            }
        };
        Ok(Self {
            shared,
            thread: Some(thread),
            context: gpu.context.clone(),
            device: gpu.device.clone(),
            arrived,
            frame: None,
            seen: 0,
            resizes: 0,
        })
    }

    /// The newest crop since the last call, or None if the desktop did not
    /// change (or the game is minimized).
    pub fn latest_frame(&mut self) -> Result<Option<&CapturedFrame>> {
        let latest = self.shared.lock();
        if latest.seq == self.seen {
            return Ok(None);
        }
        self.seen = latest.seq;
        let Some(src) = &latest.frame else {
            return Ok(None);
        };
        if self
            .frame
            .as_ref()
            .is_none_or(|f| (f.width, f.height) != (src.width, src.height))
        {
            self.frame = None;
            self.frame = Some(CapturedFrame::new(&self.device, src.width, src.height)?);
            self.resizes += 1;
        }
        let dest = self.frame.as_mut().expect("frame was created above");
        dest.captured = src.captured;
        // SAFETY: same size and format (both made by CapturedFrame::new),
        // both on our device. The lock keeps the capture thread from
        // queueing a copy into `src` until this copy is queued.
        unsafe { self.context.CopyResource(&dest.texture, &src.texture) };
        drop(latest);
        Ok(self.frame.as_ref())
    }

    /// Sleeps until a new crop is ready (or `timeout`); true if one is.
    pub fn wait_for_frame(&self, timeout: Duration) -> bool {
        let ms = u32::try_from(timeout.as_millis()).unwrap_or(u32::MAX);
        // SAFETY: `self.arrived` is a live event handle we own.
        unsafe { WaitForSingleObject(self.arrived, ms) == WAIT_OBJECT_0 }
    }

    /// Sets the timestamp of the frame held in [`ScreenCapture::frame`]
    /// (see [`crate::WindowCapture::restamp`]).
    pub fn restamp(&mut self, captured: Option<i64>) {
        if let Some(f) = &mut self.frame {
            f.captured = captured;
        }
    }

    /// The last frame returned by [`ScreenCapture::latest_frame`], if any.
    pub fn frame(&self) -> Option<&CapturedFrame> {
        self.frame.as_ref()
    }

    /// How many times the frame texture was created (once per size).
    pub fn resizes(&self) -> u32 {
        self.resizes
    }

    /// Why no frames come, while none do (for example "the game's monitor
    /// is not on this GPU").
    pub fn last_error(&self) -> Option<String> {
        self.shared.lock().error.clone()
    }
}

impl Drop for ScreenCapture {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            // It checks `stop` at least every POLL.
            let _ = t.join();
        }
        // SAFETY: we own the handle and the thread that set it has ended.
        let _ = unsafe { CloseHandle(self.arrived) };
    }
}

/// An open duplication of one monitor.
struct Duplication {
    dup: IDXGIOutputDuplication,
    /// The monitor's top-left corner in desktop coordinates.
    origin: (i32, i32),
}

/// Duplicates the monitor `target` is on. It must be connected to `device`'s
/// GPU: on laptops with two GPUs the screen is often on the integrated one.
fn open(device: &ID3D11Device, target: HWND) -> Result<Duplication> {
    // SAFETY: MonitorFromWindow accepts any handle; NEAREST always returns
    // a monitor.
    let monitor = unsafe { MonitorFromWindow(target, MONITOR_DEFAULTTONEAREST) };
    let dxgi: IDXGIDevice = device.cast()?;
    // SAFETY: plain getters on live interfaces; EnumOutputs fails with
    // DXGI_ERROR_NOT_FOUND past the last output.
    unsafe {
        let adapter = dxgi.GetAdapter()?;
        let mut i = 0;
        while let Ok(output) = adapter.EnumOutputs(i) {
            i += 1;
            let desc = output.GetDesc()?;
            if desc.Monitor != monitor {
                continue;
            }
            if desc.Rotation != DXGI_MODE_ROTATION_IDENTITY
                && desc.Rotation != DXGI_MODE_ROTATION_UNSPECIFIED
            {
                return Err(Error::new(
                    E_FAIL,
                    "the game's monitor is rotated; screen capture supports landscape only (try --capture window)",
                ));
            }
            let output: IDXGIOutput1 = output.cast()?;
            let dup = output.DuplicateOutput(device)?;
            let r: RECT = desc.DesktopCoordinates;
            return Ok(Duplication {
                dup,
                origin: (r.left, r.top),
            });
        }
    }
    Err(Error::new(
        E_FAIL,
        "the game's monitor is not connected to this GPU, so it can't be duplicated (try --capture window)",
    ))
}

fn capture_thread(shared: &Shared, parts: ThreadParts) {
    let mut dup: Option<Duplication> = None;
    while !shared.stop.load(Ordering::Relaxed) {
        let d = match &dup {
            Some(d) => d,
            None => match open(&parts.device, parts.target) {
                Ok(d) => {
                    shared.lock().error = None;
                    dup.insert(d)
                }
                Err(e) => {
                    shared.lock().error = Some(format!("Desktop Duplication: {}", e.message()));
                    std::thread::sleep(RETRY);
                    continue;
                }
            },
        };
        let mut info = DXGI_OUTDUPL_FRAME_INFO::default();
        let mut resource: Option<IDXGIResource> = None;
        // SAFETY: live out-pointers of the right types; a frame acquired
        // here is released below before the next acquire.
        let acquired = unsafe { d.dup.AcquireNextFrame(0, &mut info, &mut resource) };
        match acquired {
            Ok(()) => {}
            Err(e) if e.code() == DXGI_ERROR_WAIT_TIMEOUT => {
                std::thread::sleep(POLL);
                continue;
            }
            Err(e) => {
                // ACCESS_LOST: a mode change, fullscreen switch or the
                // secure desktop. Make a new duplication.
                if e.code() != DXGI_ERROR_ACCESS_LOST {
                    shared.lock().error = Some(format!("Desktop Duplication: {}", e.message()));
                }
                dup = None;
                continue;
            }
        }
        let took = take(shared, &parts, d, &info, resource);
        // SAFETY: a frame was acquired above. Our copy was queued before
        // this, and the GPU runs commands in order, so it reads the right
        // image.
        let released = unsafe { d.dup.ReleaseFrame() };
        match took {
            Ok(true) => {
                // SAFETY: the event is live until this thread has ended.
                let _ = unsafe { SetEvent(parts.arrived) };
            }
            Ok(false) => {}
            Err(e) => shared.lock().error = Some(format!("screen capture: {}", e.message())),
        }
        if released.is_err() {
            dup = None;
        }
    }
}

/// Copies the game's client area out of an acquired desktop image. False
/// when there is nothing to show: only the mouse moved, or the game is
/// minimized or off this monitor.
fn take(
    shared: &Shared,
    parts: &ThreadParts,
    d: &Duplication,
    info: &DXGI_OUTDUPL_FRAME_INFO,
    resource: Option<IDXGIResource>,
) -> Result<bool> {
    // Zero: the image did not change (a mouse move only).
    if info.LastPresentTime == 0 {
        return Ok(false);
    }
    // SAFETY: IsIconic accepts any handle value.
    if unsafe { IsIconic(parts.target) }.as_bool() {
        return Ok(false);
    }
    let Some(resource) = resource else {
        return Ok(false);
    };
    let desktop: ID3D11Texture2D = resource.cast()?;
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    // SAFETY: `desc` is a writable descriptor of the matching type.
    unsafe { desktop.GetDesc(&mut desc) };
    if desc.Format != DXGI_FORMAT_B8G8R8A8_UNORM {
        return Err(Error::new(
            E_FAIL,
            format!(
                "the desktop is in format {} (HDR?); only 8-bit BGRA is supported (try --capture window)",
                desc.Format.0
            ),
        ));
    }
    let Some(client) = client_on_screen(parts.target) else {
        return Ok(false);
    };
    let Some(b) = screen_box(client, d.origin, (desc.Width, desc.Height)) else {
        return Ok(false);
    };
    let size = (b.right - b.left, b.bottom - b.top);
    let mut latest = shared.lock();
    if latest
        .frame
        .as_ref()
        .is_none_or(|f| (f.width, f.height) != size)
    {
        latest.frame = None;
        latest.frame = Some(CapturedFrame::new(&parts.device, size.0, size.1)?);
    }
    let f = latest.frame.as_mut().expect("frame was created above");
    f.captured = Some(ticks_to_100ns(info.LastPresentTime));
    // SAFETY: both textures are B8G8R8A8 on the same device (format checked
    // above); `b` lies inside the desktop image (screen_box clips it) and
    // has `f`'s size, so the copy stays inside both.
    unsafe {
        parts
            .context
            .CopySubresourceRegion(&f.texture, 0, 0, 0, 0, &desktop, 0, Some(&b));
    }
    latest.seq += 1;
    Ok(true)
}

/// The game's client area as a box in the desktop image of a monitor whose
/// top-left corner is at `origin`, clipped to the image. None if no part of
/// it is on this monitor.
fn screen_box(client: ScreenRect, origin: (i32, i32), image: (u32, u32)) -> Option<D3D11_BOX> {
    let left = i64::from(client.x) - i64::from(origin.0);
    let top = i64::from(client.y) - i64::from(origin.1);
    let right = left + i64::from(client.width);
    let bottom = top + i64::from(client.height);
    let clip = |v: i64, max: u32| v.clamp(0, i64::from(max)) as u32;
    let (l, r) = (clip(left, image.0), clip(right, image.0));
    let (t, b) = (clip(top, image.1), clip(bottom, image.1));
    (r > l && b > t).then_some(D3D11_BOX {
        left: l,
        top: t,
        front: 0,
        right: r,
        bottom: b,
        back: 1,
    })
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use windows::Win32::UI::WindowsAndMessaging::GetDesktopWindow;

    use super::{ScreenCapture, screen_box};
    use crate::{Gpu, ScreenRect, TargetWindow};

    /// Control for `live_screen_capture`: the same render-thread calls
    /// with no capture thread.
    #[test]
    #[ignore = "timing baseline for live_screen_capture"]
    fn live_flush_baseline() {
        let gpu = Gpu::new(false).unwrap();
        let (mut worst, mut total, mut calls) = (Duration::ZERO, Duration::ZERO, 0u32);
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(2) {
            let t = Instant::now();
            // SAFETY: plain call on the live immediate context.
            unsafe { gpu.context.Flush() };
            let d = t.elapsed();
            total += d;
            worst = worst.max(d);
            calls += 1;
            std::thread::sleep(Duration::from_millis(1));
        }
        println!(
            "baseline: {calls} flushes, total {:.0} ms, slowest {:.2} ms",
            total.as_secs_f64() * 1000.0,
            worst.as_secs_f64() * 1000.0
        );
    }

    /// Live, on the real screen (`cargo test -p xrender-gpu --release
    /// live_screen -- --ignored --nocapture`): frames arrive, and the render
    /// thread's D3D11 calls are not held up while the capture thread waits
    /// in AcquireNextFrame (the device is multithread-protected).
    #[test]
    #[ignore = "needs a real monitor on this GPU"]
    fn live_screen_capture() {
        let gpu = Gpu::new(false).unwrap();
        // SAFETY: no arguments; the desktop window always exists.
        let desktop = TargetWindow(unsafe { GetDesktopWindow() });
        let mut cap = ScreenCapture::new(&gpu, desktop).unwrap();
        let start = Instant::now();
        let (w, h) = loop {
            if let Some(f) = cap.latest_frame().unwrap() {
                break (f.width, f.height);
            }
            assert!(
                start.elapsed() < Duration::from_secs(3),
                "no frame: {:?}",
                cap.last_error()
            );
            cap.wait_for_frame(Duration::from_millis(50));
        };
        let (mut frames, mut calls, mut worst) = (0u32, 0u32, Duration::ZERO);
        let (mut flush, mut take, mut nap) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(2) {
            let t = Instant::now();
            // SAFETY: plain call on the live immediate context.
            unsafe { gpu.context.Flush() };
            let d = t.elapsed();
            flush += d;
            worst = worst.max(d);
            calls += 1;
            let t = Instant::now();
            if cap.latest_frame().unwrap().is_some() {
                frames += 1;
            }
            take += t.elapsed();
            let t = Instant::now();
            std::thread::sleep(Duration::from_millis(1));
            nap += t.elapsed();
        }
        println!(
            "totals: flush {:.0} ms, latest_frame {:.0} ms, sleep {:.0} ms",
            flush.as_secs_f64() * 1000.0,
            take.as_secs_f64() * 1000.0,
            nap.as_secs_f64() * 1000.0
        );
        println!(
            "screen {w}x{h}: {frames} new frames in 2 s; {calls} render-thread calls, slowest {:.2} ms; error {:?}",
            worst.as_secs_f64() * 1000.0,
            cap.last_error()
        );
        assert!(worst < Duration::from_millis(20), "render thread blocked");
    }

    fn rect(x: i32, y: i32, width: u32, height: u32) -> ScreenRect {
        ScreenRect {
            x,
            y,
            width,
            height,
        }
    }

    fn sides(b: Option<windows::Win32::Graphics::Direct3D11::D3D11_BOX>) -> Option<[u32; 4]> {
        b.map(|b| [b.left, b.top, b.right, b.bottom])
    }

    /// Borderless fullscreen on the main monitor: the whole image.
    #[test]
    fn fullscreen() {
        let b = screen_box(rect(0, 0, 1920, 1080), (0, 0), (1920, 1080));
        assert_eq!(sides(b), Some([0, 0, 1920, 1080]));
    }

    /// A window on a second monitor to the left (negative desktop x).
    #[test]
    fn second_monitor() {
        let b = screen_box(rect(-1700, 100, 1280, 720), (-1920, 0), (1920, 1080));
        assert_eq!(sides(b), Some([220, 100, 1500, 820]));
    }

    /// Partly off the monitor: clipped. Entirely off: None.
    #[test]
    fn clipped_and_off() {
        let b = screen_box(rect(1600, 900, 640, 360), (0, 0), (1920, 1080));
        assert_eq!(sides(b), Some([1600, 900, 1920, 1080]));
        assert_eq!(
            sides(screen_box(rect(2000, 0, 640, 360), (0, 0), (1920, 1080))),
            None
        );
        assert_eq!(
            sides(screen_box(rect(10, 10, 0, 360), (0, 0), (1920, 1080))),
            None
        );
    }
}
