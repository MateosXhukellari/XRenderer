//! Memory soak check (#20): does RAM or VRAM keep growing over a long run?
//!
//! Once a second the runtime hands in this process's private RAM and its
//! VRAM use. The first minute is skipped (buffers, shaders and the driver
//! settle there). The median of the second minute is the baseline; the
//! median of the last minute is compared with it. A leak of even 100 bytes
//! per frame adds about 20 MB an hour at 60 fps, so growth over
//! [`allowed_growth`] fails the check. Medians, so one busy second (a
//! resize, the driver trimming memory) doesn't decide it.
//!
//! Fixed-size arrays only: nothing is allocated while the loop runs.

/// Seconds skipped at the start, then seconds per window.
const WARMUP: u64 = 60;
const WINDOW: usize = 60;

/// One window of per-second readings: RAM and VRAM in bytes.
#[derive(Clone, Copy)]
struct Window {
    ram: [u64; WINDOW],
    vram: [u64; WINDOW],
    len: usize,
    pos: usize,
}

impl Window {
    const fn new() -> Self {
        Self {
            ram: [0; WINDOW],
            vram: [0; WINDOW],
            len: 0,
            pos: 0,
        }
    }

    /// Adds a reading, overwriting the oldest once full.
    fn push(&mut self, ram: u64, vram: u64) {
        self.ram[self.pos] = ram;
        self.vram[self.pos] = vram;
        self.pos = (self.pos + 1) % WINDOW;
        self.len = (self.len + 1).min(WINDOW);
    }

    fn full(&self) -> bool {
        self.len == WINDOW
    }

    fn medians(&self) -> (u64, u64) {
        (median(self.ram, self.len), median(self.vram, self.len))
    }
}

fn median(mut v: [u64; WINDOW], len: usize) -> u64 {
    let v = &mut v[..len];
    v.sort_unstable();
    v[len / 2]
}

/// How much a reading may grow over the run and still count as flat:
/// 2% of the baseline, at least 4 MB (allocators and drivers round up).
pub fn allowed_growth(baseline: u64) -> u64 {
    (baseline / 50).max(4 << 20)
}

/// The verdict at the end of a run.
#[derive(Debug, PartialEq)]
pub enum Verdict {
    /// Too short: needs [`Soak::MIN_SECONDS`] of readings.
    TooShort,
    /// Baseline and last-minute medians (RAM, VRAM) in bytes, and whether
    /// each stayed within [`allowed_growth`].
    Done {
        ram: (u64, u64),
        vram: (u64, u64),
        ram_flat: bool,
        vram_flat: bool,
    },
}

impl Verdict {
    pub fn flat(&self) -> bool {
        matches!(
            self,
            Verdict::Done {
                ram_flat: true,
                vram_flat: true,
                ..
            }
        )
    }
}

pub struct Soak {
    seconds: u64,
    baseline: Window,
    last: Window,
    peak_ram: u64,
}

impl Default for Soak {
    fn default() -> Self {
        Self::new()
    }
}

impl Soak {
    /// Warm-up, a baseline minute, and a last minute that doesn't overlap it.
    pub const MIN_SECONDS: u64 = WARMUP + 2 * WINDOW as u64;

    pub fn new() -> Self {
        Self {
            seconds: 0,
            baseline: Window::new(),
            last: Window::new(),
            peak_ram: 0,
        }
    }

    /// One reading per second: private RAM and VRAM used, in bytes.
    pub fn second(&mut self, ram: u64, vram: u64) {
        self.seconds += 1;
        self.peak_ram = self.peak_ram.max(ram);
        if self.seconds <= WARMUP {
            return;
        }
        if !self.baseline.full() {
            self.baseline.push(ram, vram);
        } else {
            self.last.push(ram, vram);
        }
    }

    pub fn peak_ram(&self) -> u64 {
        self.peak_ram
    }

    pub fn verdict(&self) -> Verdict {
        if !(self.baseline.full() && self.last.full()) {
            return Verdict::TooShort;
        }
        let (r0, v0) = self.baseline.medians();
        let (r1, v1) = self.last.medians();
        Verdict::Done {
            ram: (r0, r1),
            vram: (v0, v1),
            ram_flat: r1 <= r0 + allowed_growth(r0),
            vram_flat: v1 <= v0 + allowed_growth(v0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Soak, Verdict, allowed_growth};

    const MB: u64 = 1 << 20;

    #[test]
    fn needs_three_minutes() {
        let mut s = Soak::new();
        for _ in 0..Soak::MIN_SECONDS - 1 {
            s.second(100 * MB, 50 * MB);
        }
        assert_eq!(s.verdict(), Verdict::TooShort);
        s.second(100 * MB, 50 * MB);
        assert!(s.verdict().flat());
    }

    #[test]
    fn warmup_growth_does_not_count() {
        let mut s = Soak::new();
        for t in 0..600u64 {
            // Grows for the first minute (loading), then stays flat.
            let ram = 60 * MB + t.min(60) * MB;
            s.second(ram, 40 * MB);
        }
        assert!(s.verdict().flat(), "{:?}", s.verdict());
        assert_eq!(s.peak_ram(), 120 * MB);
    }

    #[test]
    fn steady_growth_fails() {
        let mut s = Soak::new();
        // 100 bytes a frame at 60 fps: 6 kB a second, for an hour.
        for t in 0..3600u64 {
            s.second(100 * MB + t * 6000, 40 * MB);
        }
        match s.verdict() {
            Verdict::Done {
                ram_flat,
                vram_flat,
                ..
            } => assert!(!ram_flat && vram_flat),
            v => panic!("{v:?}"),
        }
    }

    #[test]
    fn vram_growth_fails_and_spikes_do_not() {
        let mut s = Soak::new();
        for t in 0..900u64 {
            let spike = if t % 97 == 0 { 300 * MB } else { 0 };
            s.second(100 * MB + spike, 40 * MB + t * 20_000);
        }
        match s.verdict() {
            Verdict::Done {
                ram_flat,
                vram_flat,
                ..
            } => assert!(ram_flat && !vram_flat),
            v => panic!("{v:?}"),
        }
    }

    #[test]
    fn growth_allowance() {
        assert_eq!(allowed_growth(0), 4 * MB);
        assert_eq!(allowed_growth(1000 * MB), 20 * MB);
    }
}
