//! Timestamped event log for freezes and lost keyboard focus (#72).
//!
//! The per-second stats line shows *that* a second went wrong (e.g. one
//! 566 ms latency spike), not *where*. This prints one line per unusual
//! event, with the time since start, so a repeat shows where the time went:
//!
//! - **frame gap**: no new game frame for a while. Its `age` says when WGC
//!   handed the frame to us relative to its own timestamp: small means the
//!   game (or DWM) simply sent no frames, e.g. it paused; large means the
//!   frame reached us late.
//! - **loop stall**: one pass of our own loop took long, split into its
//!   steps. No stalls during a gap means XRender was waiting, not stuck.
//! - **latency spike**: a frame went on screen long after the game's vblank.
//! - **keyboard**: which window has the keyboard, whenever that changes.
//! - **game window**: its size, minimized or visible state changed, or a
//!   different window now has its title (the game re-created its window,
//!   while XRender still captures the old one).

use std::fmt::Arguments;
use std::time::{Duration, Instant};

use xrender_gpu::TargetWindow;

/// Anything slower than this is logged: six refreshes at 60 Hz, well above
/// normal jitter (the overlay adds 17-33 ms) and well below the 566 ms
/// freeze.
pub const SLOW: Duration = Duration::from_millis(100);

/// Durations of one loop pass's steps, for the stall line.
#[derive(Default)]
pub struct Pass {
    pub pump: Duration,
    pub wait: Duration,
    pub capture: Duration,
    pub present: Duration,
}

/// What we last saw of the game window.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct WindowState {
    size: Option<(u32, u32)>,
    minimized: bool,
    visible: bool,
}

pub struct Watch {
    start: Instant,
    last_frame: Option<Instant>,
    /// Who had the keyboard at the last check (`None` = nobody).
    keyboard: Option<Option<TargetWindow>>,
    window: Option<WindowState>,
    /// The window that had the game's title at the last check.
    titled: Option<TargetWindow>,
}

impl Watch {
    pub fn new(start: Instant) -> Self {
        Self {
            start,
            last_frame: None,
            keyboard: None,
            window: None,
            titled: None,
        }
    }

    fn log(&self, now: Instant, what: Arguments) {
        let t = now.saturating_duration_since(self.start).as_secs_f64();
        println!("[{t:>8.3} s] {what}");
    }

    /// A new game frame arrived at `now`.
    pub fn frame(&mut self, now: Instant, age_ms: Option<f64>) {
        if let Some(gap) = slow_gap(self.last_frame, now) {
            match age_ms {
                Some(age) => self.log(
                    now,
                    format_args!(
                        "frame gap: no new game frame for {} ms (this one's age: {age:.1} ms)",
                        gap.as_millis()
                    ),
                ),
                None => self.log(
                    now,
                    format_args!("frame gap: no new game frame for {} ms", gap.as_millis()),
                ),
            }
        }
        self.last_frame = Some(now);
    }

    /// One loop pass ended at `now`; log it if it was slow.
    pub fn pass(&self, now: Instant, total: Duration, p: &Pass) {
        if total >= SLOW {
            let ms = |d: Duration| d.as_secs_f64() * 1000.0;
            self.log(
                now,
                format_args!(
                    "loop stall: {:.1} ms (messages {:.1}, wait {:.1}, capture {:.1}, upscale+Present {:.1})",
                    ms(total),
                    ms(p.pump),
                    ms(p.wait),
                    ms(p.capture),
                    ms(p.present)
                ),
            );
        }
    }

    /// A presented frame reached the screen `added` after the game's vblank.
    pub fn latency(&self, now: Instant, added: Duration) {
        if added >= SLOW {
            self.log(
                now,
                format_args!("latency spike: {} ms added", added.as_millis()),
            );
        }
    }

    /// Checks who has the keyboard and the game window's state. Cheap
    /// (a few user32 calls); allocates only when something changed.
    pub fn windows(&mut self, now: Instant, game: TargetWindow) {
        let fg = TargetWindow::foreground();
        if self.keyboard != Some(fg) {
            self.keyboard = Some(fg);
            match fg {
                None => self.log(now, format_args!("keyboard: no window has it")),
                Some(w) => {
                    let whose = if w == game {
                        "the game"
                    } else if w.process_id() == std::process::id() {
                        "XRender itself"
                    } else {
                        "NOT the game"
                    };
                    self.log(
                        now,
                        format_args!(
                            "keyboard: {whose}: window {:#x}, process {}, {:?} (class {:?})",
                            w.id(),
                            w.process_id(),
                            w.title(),
                            w.class_name()
                        ),
                    );
                }
            }
        }

        let state = WindowState {
            size: game.client_size(),
            minimized: game.is_minimized(),
            visible: game.is_visible(),
        };
        if self.window != Some(state) {
            self.window = Some(state);
            self.log(
                now,
                format_args!(
                    "game window: client {}, {}, {}",
                    Size(state.size),
                    if state.minimized {
                        "minimized"
                    } else {
                        "not minimized"
                    },
                    if state.visible { "visible" } else { "hidden" }
                ),
            );
        }
    }

    /// Checks which window has the game's title. Calls FindWindow, so run
    /// it about once a second, not every pass.
    pub fn title(&mut self, now: Instant, title: &str, game: TargetWindow) {
        let found = TargetWindow::find(title);
        if found != self.titled {
            self.titled = found;
            match found {
                Some(w) if w == game => {}
                Some(w) => self.log(
                    now,
                    format_args!(
                        "game window: a different window ({:#x}) now has the title {title:?}; still capturing {:#x}",
                        w.id(),
                        game.id()
                    ),
                ),
                None => self.log(now, format_args!("game window: no window has the title {title:?}")),
            }
        }
    }
}

/// The time since the last frame, if it was at least [`SLOW`].
fn slow_gap(last: Option<Instant>, now: Instant) -> Option<Duration> {
    let gap = now.saturating_duration_since(last?);
    (gap >= SLOW).then_some(gap)
}

/// "1280x720", or "gone" without a size. Formats without allocating.
struct Size(Option<(u32, u32)>);

impl std::fmt::Display for Size {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some((w, h)) => write!(f, "{w}x{h}"),
            None => f.write_str("gone"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{SLOW, Size, slow_gap};
    use std::time::{Duration, Instant};

    #[test]
    fn gaps() {
        let t = Instant::now();
        assert_eq!(slow_gap(None, t), None);
        assert_eq!(slow_gap(Some(t), t + Duration::from_millis(17)), None);
        assert_eq!(slow_gap(Some(t), t + SLOW), Some(SLOW));
        let long = Duration::from_millis(566);
        assert_eq!(slow_gap(Some(t), t + long), Some(long));
        // A clock that went backwards is no gap.
        assert_eq!(slow_gap(Some(t + long), t), None);
    }

    #[test]
    fn sizes() {
        assert_eq!(Size(Some((1280, 720))).to_string(), "1280x720");
        assert_eq!(Size(None).to_string(), "gone");
    }
}
