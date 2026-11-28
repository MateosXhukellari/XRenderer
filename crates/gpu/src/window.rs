//! Our own output window (a plain Win32 window) and the message pump.

use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AdjustWindowRectEx, CS_HREDRAW, CS_VREDRAW, CW_USEDEFAULT, CreateWindowExW, DefWindowProcW,
    DestroyWindow, DispatchMessageW, IDC_ARROW, LoadCursorW, MSG, PM_REMOVE, PeekMessageW,
    PostQuitMessage, RegisterClassExW, TranslateMessage, WINDOW_EX_STYLE, WM_DESTROY, WM_QUIT,
    WNDCLASSEXW, WS_OVERLAPPEDWINDOW, WS_VISIBLE,
};
use windows::core::{HSTRING, w};

use crate::Result;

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
}

impl OutputWindow {
    /// A normal, resizable window whose client area is `width` x `height`.
    pub fn new(title: &str, width: u32, height: u32) -> Result<Self> {
        let class = w!("XRenderOutput");
        // SAFETY: GetModuleHandleW(None) returns this executable's handle.
        let instance = unsafe { GetModuleHandleW(None)? };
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

        let style = WS_OVERLAPPEDWINDOW | WS_VISIBLE;
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        // SAFETY: `rect` is a valid, writable RECT.
        unsafe { AdjustWindowRectEx(&mut rect, style, false, WINDOW_EX_STYLE(0))? };
        // SAFETY: the class is registered above, all strings outlive the call.
        let hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                class,
                &HSTRING::from(title),
                style,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                rect.right - rect.left,
                rect.bottom - rect.top,
                None,
                None,
                Some(instance.into()),
                None,
            )?
        };
        Ok(Self { hwnd })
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
