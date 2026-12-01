//! Issue 10 spike: capture a window and present it unchanged.

use std::error::Error;
use std::time::{Duration, Instant};

use xrender_gpu::{Gpu, OutputWindow, Presenter, TargetWindow, WindowCapture, set_dpi_aware};

pub const USAGE: &str =
    "usage: xrender-runtime [--window TITLE] [--seconds N] [--debug | --no-debug]

  --window TITLE   exact title of the window to capture (default: Sekiro)
  --seconds N      stop after N seconds (default: run until the window is closed)
  --debug          force the D3D debug layer on (default: on in debug builds)
  --no-debug       force it off";

#[derive(Debug, PartialEq)]
pub struct Args {
    pub window: String,
    pub seconds: Option<u64>,
    pub debug: bool,
}

impl Args {
    pub fn parse(mut it: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut args = Args {
            window: "Sekiro".into(),
            seconds: None,
            debug: cfg!(debug_assertions),
        };
        while let Some(a) = it.next() {
            match a.as_str() {
                "--window" => args.window = it.next().ok_or("--window needs a title")?,
                "--seconds" => {
                    let n = it.next().ok_or("--seconds needs a number")?;
                    args.seconds = Some(
                        n.parse()
                            .map_err(|_| format!("--seconds: {n:?} is not a number"))?,
                    );
                }
                "--debug" => args.debug = true,
                "--no-debug" => args.debug = false,
                "-h" | "--help" => return Err("help".into()),
                other => return Err(format!("unknown argument {other:?}")),
            }
        }
        Ok(args)
    }
}

/// Per-second counters, printed and reset once a second. Plain integers, so
/// the frame loop does no heap allocation.
#[derive(Default)]
struct Stats {
    captured: u32,
    present_time: Duration,
    present_max: Duration,
}

pub fn run(args: &Args) -> Result<(), Box<dyn Error>> {
    set_dpi_aware();
    let target = TargetWindow::find(&args.window).ok_or_else(|| {
        format!(
            "no window titled {:?}. Is it open? The title must match exactly.",
            args.window
        )
    })?;
    if target.is_minimized() {
        return Err("the target window is minimized; restore it first".into());
    }

    let gpu = Gpu::new(args.debug)?;
    println!("D3D11 device created (debug layer: {})", gpu.debug_layer());
    let mut capture = WindowCapture::new(&gpu, target)?;

    // Wait for the first frame to learn the size before opening our window.
    let started = Instant::now();
    let (width, height) = loop {
        if let Some(f) = capture.latest_frame()? {
            break (f.width, f.height);
        }
        if started.elapsed() > Duration::from_secs(3) {
            return Err("no frame from Windows Graphics Capture in 3 s".into());
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    println!("capturing {:?}: client area {width}x{height}", args.window);

    let window = OutputWindow::new("XRender (spike: capture -> present)", width, height)?;
    let mut presenter = Presenter::new(&gpu, &window, width, height)?;
    if let Some(first) = capture.frame() {
        presenter.present(&gpu, first)?;
    }
    let mut size = (width, height);

    let deadline = args.seconds.map(|s| started + Duration::from_secs(s));
    let mut stats = Stats::default();
    let mut second = Instant::now();
    let (mut total_frames, mut total_seconds) = (0u64, 0u64);

    while window.pump() && target.is_alive() && deadline.is_none_or(|d| Instant::now() < d) {
        match capture.latest_frame()? {
            Some(frame) => {
                if (frame.width, frame.height) != size {
                    size = (frame.width, frame.height);
                    println!("resized: {}x{}", size.0, size.1);
                }
                let t = Instant::now();
                // CPU time of copy + Present. Flip-model Present only queues
                // the frame (it blocks once the queue is full), so this is not
                // GPU cost; GPU timestamps come with issue 15.
                presenter.present(&gpu, frame)?;
                let dt = t.elapsed();
                stats.captured += 1;
                stats.present_time += dt;
                stats.present_max = stats.present_max.max(dt);
            }
            // Nothing new (a static window sends no frames). Don't spin.
            None => std::thread::sleep(Duration::from_millis(1)),
        }
        if second.elapsed() >= Duration::from_secs(1) {
            let avg = stats.present_time.as_secs_f64() * 1000.0 / f64::from(stats.captured.max(1));
            println!(
                "{:>3} fps captured+presented | CPU time in copy+Present: avg {avg:.2} ms, max {:.2} ms",
                stats.captured,
                stats.present_max.as_secs_f64() * 1000.0
            );
            total_frames += u64::from(stats.captured);
            total_seconds += 1;
            stats = Stats::default();
            second = Instant::now();
        }
    }
    println!(
        "done: {total_frames} frames in {total_seconds} s, frame texture created {} time(s)",
        capture.resizes()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Args;

    fn parse(a: &[&str]) -> Result<Args, String> {
        Args::parse(a.iter().map(|s| s.to_string()))
    }

    #[test]
    fn defaults() {
        let a = parse(&[]).unwrap();
        assert_eq!(a.window, "Sekiro");
        assert_eq!(a.seconds, None);
        assert_eq!(a.debug, cfg!(debug_assertions));
    }

    #[test]
    fn flags() {
        let a = parse(&[
            "--window",
            "Untitled - Notepad",
            "--seconds",
            "5",
            "--no-debug",
        ])
        .unwrap();
        assert_eq!(
            a,
            Args {
                window: "Untitled - Notepad".into(),
                seconds: Some(5),
                debug: false
            }
        );
    }

    #[test]
    fn errors() {
        assert!(parse(&["--seconds", "x"]).is_err());
        assert!(parse(&["--window"]).is_err());
        assert!(parse(&["--bogus"]).is_err());
    }
}
