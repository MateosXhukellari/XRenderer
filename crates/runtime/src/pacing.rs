//! When to generate frames (#61): the game's frame rate, measured from WGC
//! timestamps, against the monitor's refresh.
//!
//! A game that keeps up with the monitor (60 fps on 60 Hz) has nothing to
//! fill in. A game at half the refresh rate (30 fps on 60 Hz) leaves every
//! other refresh empty: there we show a generated frame, then the real one.
//! Plain numbers, no Windows calls, so it is tested on every platform.

use std::time::Duration;

/// Intervals remembered for the median: about half a second at 30 fps.
const WINDOW: usize = 16;
/// Intervals needed before the rate is trusted.
const MIN_SAMPLES: usize = 4;

/// The game's frame interval: the median of the last [`WINDOW`] gaps
/// between WGC timestamps (100 ns units). The median ignores the odd late
/// or doubled frame that an average would smear in.
pub struct Cadence {
    last: Option<i64>,
    intervals: [i64; WINDOW],
    len: usize,
    pos: usize,
}

impl Default for Cadence {
    fn default() -> Self {
        Self::new()
    }
}

impl Cadence {
    pub fn new() -> Self {
        Self {
            last: None,
            intervals: [0; WINDOW],
            len: 0,
            pos: 0,
        }
    }

    /// Records a new game frame captured at `t` (100 ns units). Returns
    /// false when it follows a gap: more than three frame intervals (or
    /// over 100 ms before the rate is known) since the last one, e.g. after
    /// a pause or a loading screen. Mixing it with the frame before that
    /// gap would show something stale.
    pub fn push(&mut self, t: i64) -> bool {
        let Some(last) = self.last.replace(t) else {
            return false;
        };
        let gap = t - last;
        if gap <= 0 {
            return true; // same or reordered timestamp: nothing to learn
        }
        let limit = self.interval().map_or(1_000_000, |i| 3 * i);
        let continuous = gap <= limit;
        if continuous {
            self.intervals[self.pos] = gap;
            self.pos = (self.pos + 1) % WINDOW;
            self.len = (self.len + 1).min(WINDOW);
        }
        continuous
    }

    /// The median interval in 100 ns units, once enough frames came in.
    pub fn interval(&self) -> Option<i64> {
        if self.len < MIN_SAMPLES {
            return None;
        }
        // A copy on the stack, so the frame loop does not allocate.
        let mut v = self.intervals;
        let v = &mut v[..self.len];
        v.sort_unstable();
        Some(v[self.len / 2])
    }

    /// Frames per second for `interval`.
    pub fn fps(&self) -> Option<f64> {
        self.interval().map(|i| 10_000_000.0 / i as f64)
    }
}

/// Whether to show a generated frame before each real one: the game's
/// frames come at least 1.5 refreshes apart (e.g. 30 fps on 60 Hz, 33.3 vs
/// 16.7 ms). Below that every refresh already gets a real frame, or nearly.
pub fn should_generate(game_interval: Option<i64>, refresh: Duration) -> bool {
    let refresh = refresh.as_nanos() as i64 / 100;
    game_interval.is_some_and(|i| refresh > 0 && 2 * i >= 3 * refresh)
}

/// Lateness samples kept for [`Timeline::delay`]: about a second at 30 fps.
const LATE_WINDOW: usize = 32;
/// Samples needed before the measured delay is used.
const LATE_MIN: usize = 8;
/// Added to the measured delay: 2 ms, for the time from a frame's arrival
/// to the next refresh we can show it at.
const LATE_MARGIN: i64 = 20_000;

/// Which picture each refresh shows while generating (#109).
///
/// Each refresh shows the game as it was at `now - delay`: a time between
/// the two newest game frames (by their timestamps), so `t` (0 = previous
/// frame, 1 = newest) moves on evenly even when the game's frames don't
/// come evenly. At 30 fps on 60 Hz `t` alternates between two values half
/// a frame apart, as before; at 27 fps it drifts, instead of a frame being
/// held for three refreshes whenever one is late.
///
/// The delay is how late a frame arrives after the time of the frame before
/// it (the moment it is first needed): a high percentile of the last
/// [`LATE_WINDOW`], so the next frame is nearly always in by then. One
/// that is later still shows the newest frame (`t` = 1) until it comes.
/// Times are 100 ns units on one clock: WGC's (or Desktop Duplication's)
/// timestamps and the QPC "now".
pub struct Timeline {
    prev: Option<i64>,
    latest: Option<i64>,
    /// A new frame that came in but is not in the history yet.
    pending: Option<i64>,
    late: [i64; LATE_WINDOW],
    len: usize,
    pos: usize,
    /// The newest frame was already shown whole (`t` = 1).
    shown_latest: bool,
}

impl Default for Timeline {
    fn default() -> Self {
        Self::new()
    }
}

impl Timeline {
    pub fn new() -> Self {
        Self {
            prev: None,
            latest: None,
            pending: None,
            late: [0; LATE_WINDOW],
            len: 0,
            pos: 0,
            shown_latest: false,
        }
    }

    /// A new game frame with timestamp `t` came in at `now`. It replaces a
    /// pending one that was never put in the history (the capture holds
    /// only the newest).
    pub fn arrive(&mut self, t: i64, now: i64) {
        if let Some(before) = self.pending.or(self.latest) {
            let late = now - before;
            if late > 0 && t > before {
                self.late[self.pos] = late;
                self.pos = (self.pos + 1) % LATE_WINDOW;
                self.len = (self.len + 1).min(LATE_WINDOW);
            }
        }
        self.pending = Some(t);
    }

    /// How far behind the game's timeline the refreshes show it: the
    /// second-largest recent lateness (so one hitch doesn't raise it) plus
    /// [`LATE_MARGIN`]; `fallback` until enough frames were measured.
    pub fn delay(&self, fallback: i64) -> i64 {
        if self.len < LATE_MIN {
            return fallback;
        }
        // A copy on the stack, so the frame loop does not allocate.
        let mut v = self.late;
        let v = &mut v[..self.len];
        v.sort_unstable();
        v[self.len - 2] + LATE_MARGIN
    }

    /// Whether the pending frame must go into the history before showing
    /// game time `g`: it is the next frame and `g` has reached the newest.
    pub fn should_push(&self, g: i64) -> bool {
        self.pending.is_some() && self.latest.is_none_or(|l| g >= l)
    }

    /// The pending frame went into the history: it is the newest now.
    pub fn push(&mut self) {
        if let Some(p) = self.pending.take() {
            self.prev = self.latest;
            self.latest = Some(p);
            self.shown_latest = false;
        }
    }

    /// The frame before the newest must not be mixed with it (after a pause
    /// or a resize).
    pub fn forget_previous(&mut self) {
        self.prev = None;
    }

    /// Where game time `g` falls between the two newest frames: `t` (0 =
    /// previous, 1 = newest; clamped) and the game time that picture
    /// stands for. None before the first frame.
    pub fn position(&self, g: i64) -> Option<(f32, i64)> {
        let latest = self.latest?;
        let Some(prev) = self.prev.filter(|&p| p < latest) else {
            return Some((1.0, latest));
        };
        let t = ((g - prev) as f64 / (latest - prev) as f64).clamp(0.0, 1.0);
        let shown = prev + (t * (latest - prev) as f64).round() as i64;
        Some((t as f32, shown))
    }

    /// A refresh showed `t`; once the newest frame was shown whole there is
    /// nothing new until the next frame ([`Timeline::idle`]).
    pub fn shown(&mut self, t: f32) {
        if t >= 1.0 {
            self.shown_latest = true;
        }
    }

    /// Nothing new to show: the newest frame was shown whole and no frame
    /// is pending. The refresh can be skipped (the screen keeps it).
    pub fn idle(&self) -> bool {
        self.shown_latest && self.pending.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::{Cadence, Timeline, should_generate};
    use std::time::Duration;

    const MS: i64 = 10_000; // 100 ns units per millisecond

    fn feed(c: &mut Cadence, start: i64, step: i64, n: usize) -> i64 {
        let mut t = start;
        for _ in 0..n {
            c.push(t);
            t += step;
        }
        t
    }

    #[test]
    fn learns_the_rate_after_a_few_frames() {
        let mut c = Cadence::new();
        assert_eq!(c.interval(), None);
        feed(&mut c, 0, 333_333, 4);
        assert_eq!(c.interval(), None); // 3 intervals only
        feed(&mut c, 4 * 333_333, 333_333, 1);
        assert_eq!(c.interval(), Some(333_333));
        assert!((c.fps().unwrap() - 30.0).abs() < 0.01);
    }

    #[test]
    fn median_ignores_outliers() {
        let mut c = Cadence::new();
        let t = feed(&mut c, 0, 33 * MS, 10);
        c.push(t + 60 * MS); // one late frame
        c.push(t + 61 * MS); // and its doubled neighbour
        assert_eq!(c.interval(), Some(33 * MS));
    }

    #[test]
    fn a_long_gap_breaks_continuity() {
        let mut c = Cadence::new();
        assert!(!c.push(0)); // first frame: nothing to mix with
        let t = feed(&mut c, 33 * MS, 33 * MS, 8);
        assert!(c.push(t + 50 * MS)); // late, under 3 intervals
        assert!(!c.push(t + 50 * MS + 500 * MS)); // a pause
        assert_eq!(c.interval(), Some(33 * MS)); // not learned from
        assert!(c.push(t + 550 * MS)); // same timestamp again
    }

    #[test]
    fn generates_only_well_below_the_refresh_rate() {
        let hz60 = Duration::from_nanos(16_666_667);
        assert!(should_generate(Some(333_333), hz60)); // 30 fps
        assert!(should_generate(Some(25 * MS), hz60)); // 40 fps: 1.5 refreshes
        assert!(!should_generate(Some(24 * MS), hz60)); // 41.7 fps
        assert!(!should_generate(Some(166_667), hz60)); // 60 fps
        assert!(!should_generate(None, hz60));
        assert!(!should_generate(Some(333_333), Duration::ZERO));
    }

    /// Plays a game whose frames have timestamps `frames`, each arriving
    /// `arrive_after` after its timestamp, on a 60 Hz display with the
    /// given delay. Returns the `t` shown at each refresh (or None when it
    /// was skipped as idle) and how often a refresh had to hold the newest
    /// frame because the next was not in yet.
    fn play(frames: &[i64], arrive_after: i64, delay: i64, refreshes: usize) -> (Vec<f32>, u32) {
        let refresh = 166_667;
        let mut tl = Timeline::new();
        let mut next = 0;
        let mut shown = Vec::new();
        let mut held = 0;
        for r in 0..refreshes {
            let now = r as i64 * refresh;
            while next < frames.len() && frames[next] + arrive_after <= now {
                tl.arrive(frames[next], frames[next] + arrive_after);
                next += 1;
            }
            let g = now - delay;
            if tl.should_push(g) {
                tl.push();
            }
            if tl.idle() {
                continue;
            }
            let Some((t, _)) = tl.position(g) else {
                continue;
            };
            if t >= 1.0 && next < frames.len() && frames[next] > 0 && g > tl.latest.unwrap() {
                held += 1;
            }
            tl.shown(t);
            shown.push(t);
        }
        (shown, held)
    }

    /// 30 fps on 60 Hz: two refreshes per frame, `t` half a frame apart,
    /// as the old fixed pattern did.
    #[test]
    fn thirty_fps_alternates() {
        let frames: Vec<i64> = (0..40).map(|i| i * 333_333).collect();
        let (shown, held) = play(&frames, 5 * MS, 45 * MS, 60);
        assert_eq!(held, 0);
        let tail = &shown[20..40];
        for pair in tail.windows(2) {
            let step = (pair[1] - pair[0]).rem_euclid(1.0);
            assert!((step - 0.5).abs() < 0.02, "{tail:?}");
        }
    }

    /// 27 fps on 60 Hz: no refresh holds a frame; `t` keeps moving.
    #[test]
    fn late_frames_are_not_held() {
        let frames: Vec<i64> = (0..60).map(|i| i * 370_370).collect();
        let (shown, held) = play(&frames, 5 * MS, 45 * MS, 100);
        assert_eq!(held, 0, "{shown:?}");
        // Each refresh moves on by 16.7 / 37 = 0.45 of a frame.
        for pair in shown[30..80].windows(2) {
            let step = (pair[1] - pair[0]).rem_euclid(1.0);
            assert!((step - 0.45).abs() < 0.03, "{:?}", &shown[30..80]);
        }
    }

    /// The delay follows how late frames arrive, ignoring the single worst.
    #[test]
    fn delay_from_lateness() {
        let mut tl = Timeline::new();
        assert_eq!(tl.delay(99), 99);
        for i in 0..20 {
            let t = i * 333_333;
            // Arrives 5 ms after its own time = 38.3 ms after the previous.
            let extra = if i == 10 { 50 * MS } else { 0 };
            tl.arrive(t, t + 5 * MS + extra);
            tl.push();
        }
        assert_eq!(tl.delay(99), 333_333 + 5 * MS + 20_000);
    }

    /// Once the newest frame was shown whole, refreshes are idle until the
    /// next frame; with one frame only, `t` is 1.
    #[test]
    fn idle_and_single_frame() {
        let mut tl = Timeline::new();
        assert_eq!(tl.position(0), None);
        tl.arrive(1000, 1000);
        assert!(tl.should_push(0));
        tl.push();
        assert_eq!(tl.position(-5), Some((1.0, 1000)));
        assert!(!tl.idle());
        tl.shown(1.0);
        assert!(tl.idle());
        tl.arrive(2000, 2100);
        assert!(!tl.idle());
        assert!(!tl.should_push(999));
        assert!(tl.should_push(1000));
        tl.push();
        assert_eq!(tl.position(1500), Some((0.5, 1500)));
        tl.forget_previous();
        assert_eq!(tl.position(1500), Some((1.0, 2000)));
    }
}
