//! Reads the runtime's log file as it grows: the once-a-second stats line
//! becomes numbers, the other lines are kept to show.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use serde::Serialize;

/// The numbers of one stats line. None where the runtime printed "n/a" or
/// nothing (the game's own rate is only known with frame generation).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Stats {
    pub fps: u32,
    pub latency_ms: Option<f32>,
    pub gpu_ms: Option<f32>,
    pub vram_mb: Option<f32>,
    pub ram_mb: Option<f32>,
    pub game_fps: Option<u32>,
}

/// Parses the stats line printed by `spike.rs` in `xrender-runtime`.
/// None for any other line.
pub fn parse_stats(line: &str) -> Option<Stats> {
    let (_, rest) = line.strip_prefix('[')?.split_once(" s]")?;
    let mut parts = rest.split(" | ").map(str::trim);
    let fps = parts.next()?.strip_suffix(" fps")?.trim().parse().ok()?;
    let mut stats = Stats {
        fps,
        ..Default::default()
    };
    for part in parts {
        if let Some(game) = part.strip_prefix("game ") {
            stats.game_fps = first_number(game).map(|n| n as u32);
        } else if let Some((name, value)) = part.split_once(": ") {
            let value = first_number(value.trim_start_matches("avg "));
            match name {
                "added latency" => stats.latency_ms = value,
                "upscale GPU" => stats.gpu_ms = value,
                "VRAM" => stats.vram_mb = value,
                "RAM" => stats.ram_mb = value,
                _ => {}
            }
        }
    }
    Some(stats)
}

fn first_number(s: &str) -> Option<f32> {
    s.split_whitespace().next()?.parse().ok()
}

/// Lines kept to show.
const KEEP: usize = 100;

/// Follows one log file.
#[derive(Default)]
pub struct LogTail {
    offset: u64,
    /// Bytes after the last newline: a line still being written.
    partial: Vec<u8>,
    pub stats: Option<Stats>,
    pub lines: VecDeque<String>,
}

impl LogTail {
    /// Reads what was added since the last call; returns whether anything
    /// was. A missing file counts as nothing added.
    pub fn update(&mut self, path: &Path) -> bool {
        let mut new = Vec::new();
        let read = File::open(path).and_then(|mut f| {
            if f.metadata()?.len() < self.offset {
                // A new run emptied the file.
                *self = Self::default();
            }
            f.seek(SeekFrom::Start(self.offset))?;
            f.read_to_end(&mut new)
        });
        if !matches!(read, Ok(n) if n > 0) {
            return false;
        }
        self.offset += new.len() as u64;
        self.partial.extend(new);
        while let Some(end) = self.partial.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.partial.drain(..=end).collect();
            let line = String::from_utf8_lossy(&line).trim_end().to_string();
            if let Some(stats) = parse_stats(&line) {
                self.stats = Some(stats);
            } else if !line.is_empty() {
                self.lines.push_back(line);
                if self.lines.len() > KEEP {
                    self.lines.pop_front();
                }
            }
        }
        true
    }

    /// Why the runtime gave up, from its last `xrender-runtime: ...` line.
    pub fn error(&self) -> Option<&str> {
        self.lines
            .iter()
            .rev()
            .find_map(|l| l.strip_prefix("xrender-runtime: "))
    }

    /// Whether the overlay is hidden because the game is minimized or
    /// another window is in front.
    pub fn away(&self) -> bool {
        self.lines
            .iter()
            .rev()
            .find_map(|l| l.split_once(" s] game ").map(|(_, what)| what))
            .is_some_and(|what| what.starts_with("away"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    // Copied from real runs: if the runtime's format changes, change these.
    const FRAMEGEN: &str = "[  54.525 s]  62 fps | upscale GPU: avg 3.17 ms, max 3.69 ms | upscale+Present CPU: avg 0.18 ms, max 0.48 ms | added latency: avg 16.65 ms, max 17.22 ms | VRAM: 74 / 5198 MB | RAM: 97.2 MB | game 31 fps, generated 50%, repeats 30 (check avg 1.08 ms, max 4.71 ms)";
    const PLAIN: &str = "[   1.048 s]   0 fps | upscale GPU: n/a | upscale+Present CPU: n/a | added latency: n/a | VRAM: n/a | RAM: 96.5 MB";

    #[test]
    fn stats_line() {
        assert_eq!(
            parse_stats(FRAMEGEN),
            Some(Stats {
                fps: 62,
                latency_ms: Some(16.65),
                gpu_ms: Some(3.17),
                vram_mb: Some(74.0),
                ram_mb: Some(97.2),
                game_fps: Some(31),
            })
        );
        assert_eq!(
            parse_stats(PLAIN),
            Some(Stats {
                ram_mb: Some(96.5),
                ..Default::default()
            })
        );
    }

    #[test]
    fn other_lines_are_not_stats() {
        assert_eq!(parse_stats("D3D11 device created"), None);
        assert_eq!(parse_stats("[  70.767 s] frame gap: no new frame"), None);
    }

    #[test]
    fn follows_a_growing_file() {
        let path = std::env::temp_dir().join(format!("xrender-gui-{}.log", std::process::id()));
        let mut f = File::create(&path).unwrap();
        let mut tail = LogTail::default();
        assert!(!tail.update(&path));

        // A line cut in the middle waits for its end.
        write!(f, "capturing\n{}", &FRAMEGEN[..40]).unwrap();
        assert!(tail.update(&path));
        assert_eq!(tail.lines, ["capturing"]);
        assert_eq!(tail.stats, None);
        writeln!(f, "{}", &FRAMEGEN[40..]).unwrap();
        tail.update(&path);
        assert_eq!(tail.stats.as_ref().unwrap().fps, 62);
        assert!(!tail.update(&path));

        writeln!(f, "xrender-runtime: no window").unwrap();
        tail.update(&path);
        assert_eq!(tail.error(), Some("no window"));

        // A new run starts the file over.
        File::create(&path).unwrap().write_all(b"new\n").unwrap();
        tail.update(&path);
        assert_eq!(tail.lines, ["new"]);
        assert_eq!(tail.stats, None);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn away_and_back() {
        let mut tail = LogTail::default();
        assert!(!tail.away());
        tail.lines.push_back(
            "[  72.401 s] game away (another window has the keyboard): overlay hidden until it is back"
                .into(),
        );
        assert!(tail.away());
        tail.lines.push_back("[  80.000 s] game back".into());
        assert!(!tail.away());
    }
}
