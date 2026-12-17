//! The console the runtime prints to (#98).
//!
//! A Windows console in QuickEdit mode starts selecting text when it is
//! clicked, and while a selection is open, any program that prints to it is
//! paused at its next line. For the runtime that froze the overlay. While a
//! [`QuickEditOff`] lives, clicks in the console do nothing.

use windows::Win32::System::Console::{
    CONSOLE_MODE, ENABLE_EXTENDED_FLAGS, ENABLE_QUICK_EDIT_MODE, GetConsoleMode, GetStdHandle,
    STD_INPUT_HANDLE, SetConsoleMode,
};

/// Turns QuickEdit off for the console this process runs in, and restores
/// the previous mode on drop. Does nothing without a console (stdin
/// redirected, or started without one).
pub struct QuickEditOff {
    restore: Option<CONSOLE_MODE>,
}

impl QuickEditOff {
    pub fn new() -> Self {
        Self {
            restore: set_quick_edit(false),
        }
    }

    /// Whether QuickEdit was on and is now off.
    pub fn changed(&self) -> bool {
        self.restore.is_some()
    }
}

impl Default for QuickEditOff {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for QuickEditOff {
    fn drop(&mut self) {
        if let Some(mode) = self.restore {
            set_mode(mode);
        }
    }
}

/// Switches QuickEdit to `on`. Returns the mode before, if it changed.
fn set_quick_edit(on: bool) -> Option<CONSOLE_MODE> {
    let mut mode = CONSOLE_MODE::default();
    // SAFETY: GetStdHandle takes a constant and returns a handle we don't
    // own (nothing to close); GetConsoleMode writes into `mode`, a local of
    // the right type, and fails (no console) without touching anything else.
    let handle = unsafe { GetStdHandle(STD_INPUT_HANDLE) }.ok()?;
    // SAFETY: as above.
    unsafe { GetConsoleMode(handle, &mut mode) }.ok()?;
    if (mode & ENABLE_QUICK_EDIT_MODE == ENABLE_QUICK_EDIT_MODE) == on {
        return None;
    }
    // ENABLE_EXTENDED_FLAGS must be set for the QuickEdit bit to count.
    let new = if on {
        mode | ENABLE_QUICK_EDIT_MODE | ENABLE_EXTENDED_FLAGS
    } else {
        (mode & !ENABLE_QUICK_EDIT_MODE) | ENABLE_EXTENDED_FLAGS
    };
    set_mode(new).then_some(mode)
}

fn set_mode(mode: CONSOLE_MODE) -> bool {
    // SAFETY: as in set_quick_edit; SetConsoleMode only reads `mode`.
    let Ok(handle) = (unsafe { GetStdHandle(STD_INPUT_HANDLE) }) else {
        return false;
    };
    // SAFETY: `handle` is this process's console input handle (or invalid,
    // in which case the call fails harmlessly).
    unsafe { SetConsoleMode(handle, mode) }.is_ok()
}
