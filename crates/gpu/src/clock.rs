//! The performance counter (QPC), Windows' high-resolution clock. WGC frame
//! timestamps (100 ns units) and DXGI's vblank times (QPC ticks) are both on
//! its timeline, so latency is one minus the other once the units match.

use std::sync::OnceLock;

use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};

/// Ticks per second. Fixed at boot, so it's read once.
fn frequency() -> i64 {
    static FREQ: OnceLock<i64> = OnceLock::new();
    *FREQ.get_or_init(|| {
        let mut f = 0;
        // SAFETY: `f` is a writable i64. Never fails on Windows XP or later.
        let _ = unsafe { QueryPerformanceFrequency(&mut f) };
        f.max(1)
    })
}

/// Converts QPC ticks to 100-nanosecond units (WinRT's `TimeSpan` unit).
pub(crate) fn ticks_to_100ns(ticks: i64) -> i64 {
    (i128::from(ticks) * 10_000_000 / i128::from(frequency())) as i64
}

/// The QPC clock now, in 100 ns units: the timeline of frame timestamps.
pub fn now_100ns() -> i64 {
    let mut t = 0;
    // SAFETY: `t` is a writable i64. Never fails on Windows XP or later.
    let _ = unsafe { QueryPerformanceCounter(&mut t) };
    ticks_to_100ns(t)
}
