//! Our own output window (a plain Win32 window) and the message pump.

use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AdjustWindowRectEx, CS_HREDRAW, CS_VREDRAW, CW_USEDEFAULT, CreateWindowExW, DefWindowProcW,
    DestroyWindow, DispatchMessageW, GW_HWNDPREV, GetWindow, HWND_TOPMOST, IDC_ARROW, LWA_ALPHA,
    LoadCursorW, MSG, PM_REMOVE, PeekMessageW, PostQuitMessage, RegisterClassExW, SW_HIDE,
    SW_SHOWNOACTIVATE, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SetLayeredWindowAttributes,
    SetWindowDisplayAffinity, SetWindowPos, ShowWindow, TranslateMessage, WDA_EXCLUDEFROMCAPTURE,
    WINDOW_EX_STYLE, WINDOW_STYLE, WM_DESTROY, WM_QUIT, WNDCLASSEXW, WS_EX_LAYERED,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_OVERLAPPEDWINDOW,
    WS_POPUP,
};
use windows::core::{HSTRING, PCWSTR, w};

use crate::{Result, TargetWindow};

/// Report real pixel sizes instead of DPI-scaled ones (the test laptop runs
/// at 125%, where an unaware process sees 1536x864 instead of 1920x1080).
/// Call once at startup, before creating any window.
pub fn set_dpi_aware() {
    // SAFETY: plain call with a predefined context constant. Failing (e.g.
    // already set by a manifest) is harmless.
    let _ = unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
}

pub struct OutputWindow {
    pub(crate) hwnd: HWND,
    width: u32,
    height: u32,
}

impl OutputWindow {
    /// A window with a title bar whose client area is `width` x `height`.
    /// Like the overlay it stays on top, never takes focus and lets clicks
    /// through to the game below (#68), so the player can play while it is
    /// open. Handy for testing with a desktop app.
    pub fn new(title: &str, width: u32, height: u32) -> Result<Self> {
        let style = WS_OVERLAPPEDWINDOW;
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        // SAFETY: `rect` is a valid, writable RECT.
        unsafe { AdjustWindowRectEx(&mut rect, style, false, WINDOW_EX_STYLE(0))? };
        let hwnd = create(
            title,
            CLICK_THROUGH,
            style,
            RECT {
                left: CW_USEDEFAULT,
                top: CW_USEDEFAULT,
                right: rect.right - rect.left,
                bottom: rect.bottom - rect.top,
            },
        )?;
        make_opaque(hwnd)?;
        show(hwnd);
        Ok(Self {
            hwnd,
            width,
            height,
        })
    }

    /// The overlay the player sees: a borderless window covering the whole
    /// monitor the game is on, always on top, and **click-through**: mouse
    /// and keyboard go to the game underneath, and our window never takes
    /// focus. Closing it is done from the console (Ctrl+C) for now; hotkeys
    /// come with #17. With `hidden_from_capture` it is left out of screen
    /// captures from before it first shows (see
    /// [`OutputWindow::exclude_from_capture`]).
    pub fn overlay(title: &str, over: TargetWindow, hidden_from_capture: bool) -> Result<Self> {
        // SAFETY: MonitorFromWindow accepts any handle; NEAREST always
        // returns a monitor.
        let monitor = unsafe { MonitorFromWindow(over.0, MONITOR_DEFAULTTONEAREST) };
        let mut info = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        // SAFETY: `info` is writable and its cbSize is set as required.
        if !unsafe { GetMonitorInfoW(monitor, &mut info) }.as_bool() {
            return Err(windows::core::Error::from_thread());
        }
        let m = info.rcMonitor;
        // TOOLWINDOW keeps us off the taskbar and Alt-Tab.
        let hwnd = create(
            title,
            CLICK_THROUGH | WS_EX_TOOLWINDOW,
            WS_POPUP,
            RECT {
                left: m.left,
                top: m.top,
                right: m.right - m.left,
                bottom: m.bottom - m.top,
            },
        )?;
        let window = Self {
            hwnd,
            width: (m.right - m.left).max(0) as u32,
            height: (m.bottom - m.top).max(0) as u32,
        };
        make_opaque(hwnd)?;
        // After make_opaque: before it, a layered window has no surface yet
        // and Windows refuses with "not enough memory" (0x80070008).
        if hidden_from_capture && !window.exclude_from_capture() {
            return Err(windows::core::Error::from_thread());
        }
        show(hwnd);
        Ok(window)
    }

    /// Asks Windows to leave this window out of screen captures (Desktop
    /// Duplication, screenshots, recordings) while still showing it on the
    /// monitor, so screen capture (#102) sees the game under the overlay
    /// and not our own output. Needs Windows 10 2004 or newer; false if
    /// refused.
    pub fn exclude_from_capture(&self) -> bool {
        // SAFETY: our own live window handle.
        unsafe { SetWindowDisplayAffinity(self.hwnd, WDA_EXCLUDEFROMCAPTURE) }.is_ok()
    }

    /// The client area size in pixels, as created.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Hides or shows the window (#96, #115: the overlay hides while the
    /// game is minimized or another program has the keyboard, instead of
    /// covering the screen with a stale picture). Showing never takes the
    /// keyboard.
    pub fn set_visible(&self, visible: bool) {
        // SAFETY: `hwnd` is our window, alive as long as `self`. The return
        // value is the previous visibility.
        let _ = unsafe { ShowWindow(self.hwnd, if visible { SW_SHOWNOACTIVATE } else { SW_HIDE }) };
    }

    /// Puts our window back on top if `game` got above it. Being "always on
    /// top" isn't enough: some games (Cyberpunk 2077) make their own window
    /// always-on-top each time they get the keyboard, and among such windows
    /// the last one raised wins. Cheap when nothing is wrong: it only looks
    /// at the few windows above ours. Never takes the keyboard. Returns
    /// whether it had to raise our window.
    pub fn raise_above(&self, game: TargetWindow) -> bool {
        let mut above = self.hwnd;
        // Bounded: the order can change while we walk it.
        for _ in 0..256 {
            // SAFETY: GetWindow accepts any handle value; it fails at the
            // top of the order or if the window is gone.
            match unsafe { GetWindow(above, GW_HWNDPREV) } {
                Ok(w) if w == game.0 => {
                    // SAFETY: our own live window; only its place in the
                    // order changes.
                    return unsafe {
                        SetWindowPos(
                            self.hwnd,
                            Some(HWND_TOPMOST),
                            0,
                            0,
                            0,
                            0,
                            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
                        )
                    }
                    .is_ok();
                }
                Ok(w) => above = w,
                Err(_) => return false,
            }
        }
        false
    }

    /// Handles pending window messages. Returns false once the window was
    /// closed. Never blocks.
    pub fn pump(&self) -> bool {
        let mut msg = MSG::default();
        // SAFETY: `msg` is a valid, writable MSG for each call.
        unsafe {
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                if msg.message == WM_QUIT {
                    return false;
                }
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        true
    }
}

/// Always on top; LAYERED + TRANSPARENT makes Windows skip us when it
/// decides which window gets a mouse click; NOACTIVATE means we never take
/// keyboard focus.
const CLICK_THROUGH: WINDOW_EX_STYLE =
    WINDOW_EX_STYLE(WS_EX_TOPMOST.0 | WS_EX_LAYERED.0 | WS_EX_TRANSPARENT.0 | WS_EX_NOACTIVATE.0);

/// A layered window is invisible until it gets attributes: fully opaque,
/// we only want the click-through, not see-through.
fn make_opaque(hwnd: HWND) -> Result<()> {
    // SAFETY: `hwnd` is a window this thread just created.
    unsafe { SetLayeredWindowAttributes(hwnd, COLORREF(0), 255, LWA_ALPHA) }
}

/// Shows the window without activating it.
fn show(hwnd: HWND) {
    // SAFETY: `hwnd` is a window this thread just created. The return value is the previous visibility.
    let _ = unsafe { ShowWindow(hwnd, SW_SHOWNOACTIVATE) };
}

/// Registers our window class (once) and creates a window. `r` holds x, y,
/// width and height (not right/bottom).
fn create(title: &str, ex: WINDOW_EX_STYLE, style: WINDOW_STYLE, r: RECT) -> Result<HWND> {
    let class = w!("XRenderOutput");
    // SAFETY: GetModuleHandleW(None) returns this executable's handle.
    let instance = unsafe { GetModuleHandleW(PCWSTR::null())? };
    let wc = WNDCLASSEXW {
        cbSize: size_of::<WNDCLASSEXW>() as u32,
        style: CS_HREDRAW | CS_VREDRAW,
        lpfnWndProc: Some(wndproc),
        hInstance: instance.into(),
        // SAFETY: loading a predefined system cursor.
        hCursor: unsafe { LoadCursorW(None, IDC_ARROW)? },
        lpszClassName: class,
        ..Default::default()
    };
    // SAFETY: `wc` is fully initialized and `class` is a static string.
    // Registering twice fails with "class already exists", which is fine.
    unsafe { RegisterClassExW(&wc) };
    // SAFETY: the class is registered above, all strings outlive the call.
    let hwnd = unsafe {
        CreateWindowExW(
            ex,
            class,
            &HSTRING::from(title),
            style,
            r.left,
            r.top,
            r.right,
            r.bottom,
            None,
            None,
            Some(instance.into()),
            None,
        )?
    };
    Ok(hwnd)
}

impl Drop for OutputWindow {
    fn drop(&mut self) {
        // SAFETY: destroying our own window; a stale handle just fails.
        let _ = unsafe { DestroyWindow(self.hwnd) };
    }
}

extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if msg == WM_DESTROY {
        // SAFETY: posts WM_QUIT to this thread's queue; `pump` sees it.
        unsafe { PostQuitMessage(0) };
        return LRESULT(0);
    }
    // SAFETY: forwarding the unchanged arguments Windows passed to us.
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

#[cfg(test)]
mod tests {
    use super::OutputWindow;
    use crate::capture::TargetWindow;
    use windows::Win32::UI::WindowsAndMessaging::GetDesktopWindow;

    /// A game that makes itself always-on-top after us must not stay above
    /// our picture. Opens two small windows, and needs a desktop session:
    /// `cargo test -p xrender-gpu raised_above -- --ignored`
    #[test]
    #[ignore = "opens windows"]
    fn raised_above_an_always_on_top_game() {
        let ours = OutputWindow::new("XRender test", 320, 180).unwrap();
        // Created later and also always-on-top, so it starts above ours.
        let game = OutputWindow::new("XRender test game", 320, 180).unwrap();
        let (ours_as_target, target) = (TargetWindow(ours.hwnd), TargetWindow(game.hwnd));
        assert!(ours.raise_above(target), "the game was above us");
        assert!(!ours.raise_above(target), "already on top: nothing to do");
        // The game grabs the top again, as it does on every focus.
        assert!(game.raise_above(ours_as_target));
        assert!(ours.raise_above(target));
    }

    /// The screen-capture overlay can be created hidden from capture
    /// (#108: it failed with 0x80070008 when asked before the window was
    /// made opaque). Flashes a black full-screen window, and needs a
    /// desktop session: `cargo test -p xrender-gpu overlay_hidden --
    /// --ignored`
    #[test]
    #[ignore = "opens a full-screen window"]
    fn overlay_hidden_from_capture() {
        // SAFETY: plain call, no arguments.
        let desktop = TargetWindow(unsafe { GetDesktopWindow() });
        let w = OutputWindow::overlay("XRender test", desktop, true);
        assert!(w.is_ok(), "{:?}", w.err());
    }
}
