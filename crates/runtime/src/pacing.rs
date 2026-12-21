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

    /// Whether a game frame captured at `t` comes off the beat: more than
    /// half a refresh earlier or later than the usual interval after the
    /// one before (#109). Ask before [`Cadence::push`]. False until the
    /// rate is known.
    pub fn off_beat(&self, t: i64, refresh: Duration) -> bool {
        let half = refresh.as_nanos() as i64 / 200;
        self.last
            .zip(self.interval())
            .is_some_and(|(last, usual)| ((t - last) - usual).abs() > half)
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

#[cfg(test)]
mod tests {
    use super::{Cadence, should_generate};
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
    fn off_beat_frames() {
        let refresh = Duration::from_nanos(16_666_667);
        let mut c = Cadence::new();
        assert!(!c.off_beat(0, refresh)); // rate unknown
        let last = feed(&mut c, 0, 333_333, 10) - 333_333;
        assert!(!c.off_beat(last + 333_333, refresh));
        assert!(!c.off_beat(last + 340_000, refresh)); // timer noise
        assert!(c.off_beat(last + 500_000, refresh)); // a refresh late
        assert!(c.off_beat(last + 166_667, refresh)); // a refresh early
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
}
