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
//! - **latency spike**: a frame went on screen long after the game's vblank,
//!   split into where the time went (#97): capture -> our pickup, pickup ->
//!   Present (upscaling, or a real frame held behind a generated one),
//!   inside Present, Present -> on screen (GPU work and the display queue).
//!   The end summary counts spikes by their biggest part.
//! - **keyboard**: which window has the keyboard, whenever that changes.
//! - **game window**: its size, minimized or visible state changed, or a
//!   different window now has its title (the game re-created its window,
//!   while XRender still captures the old one).

use std::fmt::Arguments;
use std::time::{Duration, Instant};

use xrender_gpu::{ShownLatency, TargetWindow};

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
    /// Latency spikes by their biggest part (see [`PARTS`]), and how many
    /// of them were real frames held behind a generated one.
    spikes: [u32; 4],
    held_spikes: u32,
}

/// Names of [`ShownLatency`]'s parts, in [`parts`] order.
pub const PARTS: [&str; 4] = [
    "capture->pickup",
    "pickup->Present",
    "in Present",
    "Present->screen",
];

fn parts(l: &ShownLatency) -> [Duration; 4] {
    [l.pickup, l.before_present, l.in_present, l.to_screen]
}

/// Index of the biggest part (the first one on a tie).
fn biggest(l: &ShownLatency) -> usize {
    let p = parts(l);
    (0..4).fold(0, |best, i| if p[i] > p[best] { i } else { best })
}

impl Watch {
    pub fn new(start: Instant) -> Self {
        Self {
            start,
            last_frame: None,
            keyboard: None,
            window: None,
            titled: None,
            spikes: [0; 4],
            held_spikes: 0,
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
    pub fn latency(&mut self, now: Instant, l: &ShownLatency) {
        if l.total < SLOW {
            return;
        }
        self.spikes[biggest(l)] += 1;
        self.held_spikes += u32::from(l.held);
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        self.log(
            now,
            format_args!(
                "latency spike: {} ms added = capture->pickup {:.1} + pickup->Present {:.1} + in Present {:.1} + Present->screen {:.1} ms{}",
                l.total.as_millis(),
                ms(l.pickup),
                ms(l.before_present),
                ms(l.in_present),
                ms(l.to_screen),
                if l.held { " (real frame held behind a generated one)" } else { "" }
            ),
        );
    }

    /// For the end of the run: how many latency spikes, by biggest part.
    pub fn spike_summary(&self) -> SpikeSummary {
        SpikeSummary {
            by_part: self.spikes,
            held: self.held_spikes,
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

/// Latency spikes counted by their biggest part, printed at the end.
pub struct SpikeSummary {
    by_part: [u32; 4],
    held: u32,
}

impl std::fmt::Display for SpikeSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let total: u32 = self.by_part.iter().sum();
        write!(f, "latency spikes (>= {} ms): {total}", SLOW.as_millis())?;
        if total > 0 {
            f.write_str("; biggest part:")?;
            for (name, n) in PARTS.iter().zip(self.by_part) {
                write!(f, " {name} {n},")?;
            }
            write!(f, " held behind a generated frame: {}", self.held)?;
        }
        Ok(())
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
    use super::{SLOW, Size, SpikeSummary, Watch, biggest, slow_gap};
    use std::time::{Duration, Instant};
    use xrender_gpu::ShownLatency;

    fn latency(parts: [u64; 4], held: bool) -> ShownLatency {
        let d = Duration::from_millis;
        ShownLatency {
            total: d(parts.iter().sum()),
            pickup: d(parts[0]),
            before_present: d(parts[1]),
            in_present: d(parts[2]),
            to_screen: d(parts[3]),
            held,
        }
    }

    #[test]
    fn spikes_are_counted_by_their_biggest_part() {
        let t = Instant::now();
        let mut w = Watch::new(t);
        w.latency(t, &latency([10, 17, 1, 20], false)); // 48 ms: no spike
        w.latency(t, &latency([10, 17, 1, 90], true)); // 118 ms, on screen
        w.latency(t, &latency([80, 17, 1, 20], false)); // 118 ms, pickup
        assert_eq!(w.spikes, [1, 0, 0, 1]);
        assert_eq!(w.held_spikes, 1);
        assert_eq!(biggest(&latency([5, 5, 5, 5], false)), 0);
        let text = w.spike_summary().to_string();
        assert!(
            text.starts_with("latency spikes (>= 100 ms): 2; biggest part: capture->pickup 1,"),
            "{text}"
        );
        assert!(
            text.ends_with("Present->screen 1, held behind a generated frame: 1"),
            "{text}"
        );
        let none = SpikeSummary {
            by_part: [0; 4],
            held: 0,
        }
        .to_string();
        assert_eq!(none, "latency spikes (>= 100 ms): 0");
    }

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
