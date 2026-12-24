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

    /// The average interval in 100 ns units, once enough frames came in.
    /// Unlike the median it moves smoothly when gaps of 1 and 2 refreshes
    /// mix (#125).
    pub fn average(&self) -> Option<i64> {
        (self.len >= MIN_SAMPLES)
            .then(|| self.intervals[..self.len].iter().sum::<i64>() / self.len as i64)
    }

    /// Frames per second for `average`.
    pub fn fps(&self) -> Option<f64> {
        self.average().map(|i| 10_000_000.0 / i as f64)
    }
}

/// Frame generation starts when game frames come at least this many
/// refreshes apart on average (40 fps on 60 Hz) ...
const START_AT: f64 = 1.5;
/// ... and stops when they come closer than this (about 46 fps on 60 Hz).
/// In between it stays as it is, so a game near 40 fps doesn't toggle it.
const STOP_BELOW: f64 = 1.3;
/// Game frames in a row past the limit before it starts: about 1 s.
const START_AFTER: u32 = 30;
/// And before it stops: about a third of a second. Shorter, because with a
/// fast game generated frames take the place of real ones.
const STOP_AFTER: u32 = 15;

/// Whether to show generated frames. Above about 46 fps on 60 Hz nearly
/// every refresh already gets a real frame. Every change is visible (the
/// delay jumps), so it needs the [`Cadence::average`] to stay past the
/// limit for a while. Not the median: at 45 fps the gaps are a mix of 1 and
/// 2 refreshes, the median jumps between those two, and frame generation
/// went on and off 765 times in 45 minutes (Cyberpunk 2077, 2026-12-24).
#[derive(Default)]
pub struct GenerateSwitch {
    on: bool,
    against: u32,
}

impl GenerateSwitch {
    /// Call once per game frame; returns whether to generate. An unknown
    /// rate or refresh is never a reason to start.
    pub fn update(&mut self, game_interval: Option<i64>, refresh: Option<Duration>) -> bool {
        let refresh = refresh.map_or(0.0, |r| r.as_nanos() as f64 / 100.0);
        let apart = match game_interval {
            Some(i) if refresh > 0.0 => i as f64 / refresh,
            _ => 0.0,
        };
        // A hair of tolerance: exactly 40 fps on 60 Hz counts as slow.
        let (change, after) = if self.on {
            (apart < STOP_BELOW, STOP_AFTER)
        } else {
            (apart >= START_AT - 0.001, START_AFTER)
        };
        self.against = if change { self.against + 1 } else { 0 };
        if self.against >= after {
            self.on = !self.on;
            self.against = 0;
        }
        self.on
    }
}

#[cfg(test)]
mod tests {
    use super::{Cadence, GenerateSwitch, START_AFTER, STOP_AFTER};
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

    const HZ60: Duration = Duration::from_nanos(16_666_667);

    /// The answer after a long time at `interval`, from off.
    fn settled(interval: Option<i64>, refresh: Option<Duration>) -> bool {
        let mut s = GenerateSwitch::default();
        (0..200)
            .map(|_| s.update(interval, refresh))
            .last()
            .unwrap()
    }

    #[test]
    fn generates_only_well_below_the_refresh_rate() {
        assert!(settled(Some(333_333), Some(HZ60))); // 30 fps
        assert!(settled(Some(25 * MS), Some(HZ60))); // 40 fps: 1.5 refreshes
        assert!(!settled(Some(24 * MS), Some(HZ60))); // 41.7 fps
        assert!(!settled(Some(166_667), Some(HZ60))); // 60 fps
        assert!(!settled(None, Some(HZ60)));
        assert!(!settled(Some(333_333), None));
        assert!(!settled(Some(333_333), Some(Duration::ZERO)));
    }

    #[test]
    fn switches_only_after_the_rate_settled() {
        let mut s = GenerateSwitch::default();
        let (slow, middle, fast) = (Some(333_333), Some(23 * MS), Some(166_667));
        for _ in 1..START_AFTER {
            assert!(!s.update(slow, Some(HZ60)));
        }
        assert!(!s.update(fast, Some(HZ60))); // one fast reading starts over
        for _ in 1..START_AFTER {
            assert!(!s.update(slow, Some(HZ60)));
        }
        assert!(s.update(slow, Some(HZ60)));
        for _ in 0..500 {
            assert!(s.update(middle, Some(HZ60))); // 43 fps: stays on
        }
        for _ in 1..STOP_AFTER {
            assert!(s.update(fast, Some(HZ60)));
        }
        assert!(!s.update(fast, Some(HZ60)));
        for _ in 0..500 {
            assert!(!s.update(middle, Some(HZ60))); // and stays off
        }
    }

    /// 45 fps on 60 Hz: gaps of 1 and 2 refreshes in uneven runs. The
    /// median jumps between the two; the switch must not.
    #[test]
    fn mixed_gaps_do_not_toggle_it() {
        let mut c = Cadence::new();
        let mut s = GenerateSwitch::default();
        let (mut t, mut on, mut changes, mut medians) = (0, false, 0, 0);
        let mut median = None;
        for i in 0..2000 {
            let two = [1, 1, 1, 2, 2, 2, 1, 2, 1, 1, 2][i % 11];
            t += 166_667 * if (i / 9) % 5 == 0 { 2 } else { two };
            c.push(t);
            medians += u32::from(median != c.interval());
            median = c.interval();
            let now = s.update(c.average(), Some(HZ60));
            changes += u32::from(now != on);
            on = now;
        }
        assert!(medians > 20, "the median should jump here: {medians}");
        assert!(changes <= 1, "{changes} changes");
    }
}
