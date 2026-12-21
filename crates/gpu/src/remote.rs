//! What other programs (the settings app, #24, or a second terminal) need
//! from the runtime: is one running, stop it, and which windows are open.
//!
//! A running runtime owns a named Windows event, an on/off flag any program
//! of the same user can open by name. That it exists means "running";
//! setting it means "stop". Windows deletes it when the runtime ends, even
//! after a crash, so there is nothing to clean up.

use windows::Win32::Foundation::{
    CloseHandle, E_ACCESSDENIED, ERROR_FILE_NOT_FOUND, HANDLE, HWND, LPARAM, WAIT_OBJECT_0,
};
use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute};
use windows::Win32::System::Threading::{
    CreateEventW, EVENT_MODIFY_STATE, INFINITE, OpenEventW, SYNCHRONIZATION_ACCESS_RIGHTS,
    SYNCHRONIZATION_SYNCHRONIZE, SetEvent, WaitForSingleObject,
};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GWL_EXSTYLE, GetWindowLongPtrW, WS_EX_TOOLWINDOW,
};
use windows::core::{BOOL, HRESULT, HSTRING};

use crate::{Result, TargetWindow};

/// `Local\`: one per logged-in user session.
const EVENT: &str = "Local\\XRender.Stop";

/// What came of [`stop_running`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopResult {
    /// It was told to stop; it ends after its current frame.
    Asked,
    NotRunning,
    /// It runs as administrator and this program doesn't.
    Denied,
}

/// Lets [`stop_running`], called in any other process, end this one's loop
/// (through [`crate::stop_requested`]). Call once, at the start.
pub fn listen_for_stop() -> Result<()> {
    listen(EVENT, crate::cursor::request_stop)
}

/// Whether a runtime is running in this user session.
pub fn is_running() -> bool {
    match open(EVENT, SYNCHRONIZATION_SYNCHRONIZE) {
        Ok(event) => event.is_some(),
        // It exists, but we may not touch it.
        Err(e) => e.code() == E_ACCESSDENIED,
    }
}

/// Asks the running runtime to stop.
pub fn stop_running() -> Result<StopResult> {
    signal(EVENT)
}

struct Event(HANDLE);

// SAFETY: a handle is only a number valid in the whole process, and Windows
// lets any thread wait on, set and close an event.
unsafe impl Send for Event {}

impl Event {
    fn wait(&self) -> bool {
        // SAFETY: we own the handle until drop.
        unsafe { WaitForSingleObject(self.0, INFINITE) == WAIT_OBJECT_0 }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: we own the handle and close it once.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

fn listen(name: &str, on_stop: fn()) -> Result<()> {
    // Auto-reset (false): one stop ends one run and can't leak into the next.
    // SAFETY: the name is a valid wide string for the call; no security
    // attributes. We own the returned handle.
    let event = Event(unsafe { CreateEventW(None, false, false, &HSTRING::from(name)) }?);
    // Sleeps until the event is set, so it costs the frame loop nothing. It
    // ends with the process.
    std::thread::spawn(move || {
        if event.wait() {
            on_stop();
        }
        // Keep the event alive while the loop finishes: still "running".
        std::mem::forget(event);
    });
    Ok(())
}

/// None if no event has this name.
fn open(name: &str, access: SYNCHRONIZATION_ACCESS_RIGHTS) -> Result<Option<Event>> {
    // SAFETY: the name is a valid wide string for the call.
    match unsafe { OpenEventW(access, false, &HSTRING::from(name)) } {
        Ok(handle) => Ok(Some(Event(handle))),
        Err(e) if e.code() == HRESULT::from_win32(ERROR_FILE_NOT_FOUND.0) => Ok(None),
        Err(e) => Err(e),
    }
}

fn signal(name: &str) -> Result<StopResult> {
    match open(name, EVENT_MODIFY_STATE) {
        Ok(Some(event)) => {
            // SAFETY: we own the handle, opened with the right to set it.
            unsafe { SetEvent(event.0) }?;
            Ok(StopResult::Asked)
        }
        Ok(None) => Ok(StopResult::NotRunning),
        Err(e) if e.code() == E_ACCESSDENIED => Ok(StopResult::Denied),
        Err(e) => Err(e),
    }
}

/// The titles of the windows a player could pick, front to back, each once:
/// visible (or minimized) windows with a title, without tool palettes and
/// "cloaked" ones (suspended Store apps, windows on other virtual desktops).
pub fn window_titles() -> Result<Vec<String>> {
    let mut titles: Vec<String> = Vec::new();
    // SAFETY: EnumWindows calls `add_title` only during this call, on this
    // thread, with the pointer to `titles`, which nothing else uses meanwhile.
    unsafe { EnumWindows(Some(add_title), LPARAM(&raw mut titles as isize)) }?;
    Ok(titles)
}

unsafe extern "system" fn add_title(hwnd: HWND, titles: LPARAM) -> BOOL {
    // SAFETY: `window_titles` passes a pointer to its Vec, alive for the call.
    let titles = unsafe { &mut *(titles.0 as *mut Vec<String>) };
    let window = TargetWindow(hwnd);
    // SAFETY: accepts any handle; returns 0 for a stale one.
    let style = unsafe { GetWindowLongPtrW(hwnd, GWL_EXSTYLE) } as u32;
    if window.is_visible() && style & WS_EX_TOOLWINDOW.0 == 0 && !is_cloaked(hwnd) {
        let title = window.title();
        if !title.trim().is_empty() && !titles.contains(&title) {
            titles.push(title);
        }
    }
    true.into() // go on to the next window
}

fn is_cloaked(hwnd: HWND) -> bool {
    let mut cloaked = 0u32;
    // SAFETY: `cloaked` is a writable u32 and its size is passed with it.
    let ok = unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_CLOAKED,
            (&raw mut cloaked).cast(),
            size_of::<u32>() as u32,
        )
    };
    ok.is_ok() && cloaked != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    static STOPPED: AtomicBool = AtomicBool::new(false);

    #[test]
    fn stop_reaches_the_listener() {
        // Its own name: a runtime may really be running on this PC.
        let name = format!("Local\\XRender.Test.{}", std::process::id());
        assert_eq!(signal(&name).unwrap(), StopResult::NotRunning);

        listen(&name, || STOPPED.store(true, Ordering::SeqCst)).unwrap();
        assert!(open(&name, SYNCHRONIZATION_SYNCHRONIZE).unwrap().is_some());
        assert!(!STOPPED.load(Ordering::SeqCst));

        assert_eq!(signal(&name).unwrap(), StopResult::Asked);
        let start = Instant::now();
        while !STOPPED.load(Ordering::SeqCst) {
            assert!(start.elapsed() < Duration::from_secs(5), "never stopped");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn window_titles_are_unique_and_not_empty() {
        let titles = window_titles().unwrap();
        for (i, t) in titles.iter().enumerate() {
            assert!(!t.trim().is_empty());
            assert!(!titles[..i].contains(t));
        }
    }
}
