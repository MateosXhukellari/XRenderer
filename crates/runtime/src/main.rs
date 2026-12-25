//! Player-side upscaler process: capture -> upscale -> present.
//!
//! Today: capture a window with Windows Graphics Capture, upscale it with a
//! bicubic compute shader (#13) and show it in our own window. The trained
//! network replaces bicubic in #14.
//!
//!     cargo run -p xrender-runtime -- --window "Untitled - Notepad" --seconds 10
//!
//! The runtime is Windows-only (D3D11, DXGI, Windows Graphics Capture), but
//! the workspace must still build on Linux. Windows code sits behind
//! `#[cfg(windows)]`, and Windows-only dependencies (`xrender-gpu`) under
//! `[target.'cfg(windows)'.dependencies]`.
#![forbid(unsafe_code)]

// Every line the runtime prints also goes to the `--log` file (#98). These
// shadow the standard macros for the whole crate (macros defined before the
// `mod` lines are visible in those modules), so call sites stay plain
// `println!`. See log.rs.
#[allow(unused_macros)]
macro_rules! println {
    ($($arg:tt)*) => {
        $crate::log::line(false, format_args!($($arg)*))
    };
}
#[allow(unused_macros)]
macro_rules! eprintln {
    ($($arg:tt)*) => {
        $crate::log::line(true, format_args!($($arg)*))
    };
}

#[cfg_attr(not(windows), allow(dead_code))]
mod log;
// Plain logic, no Windows calls: built and tested everywhere.
#[cfg_attr(not(windows), allow(dead_code))]
mod pacing;
#[cfg_attr(not(windows), allow(dead_code))]
mod soak;
#[cfg(windows)]
mod spike;
#[cfg(windows)]
mod watch;

/// Most full rebuilds (new device, capture and window) in one run (#96).
#[cfg(windows)]
const MAX_REBUILDS: u32 = 20;

/// The one-word commands for the settings app (#24) and scripts: they
/// answer and exit. None if `arg` isn't one of them, else the exit code.
#[cfg(windows)]
fn command(arg: &str) -> Option<i32> {
    use xrender_gpu::{StopResult, is_running, stop_running, window_titles};
    let fail = |why: &str| {
        eprintln!("xrender-runtime: {why}");
        Some(1)
    };
    match arg {
        "--list-windows" => match window_titles() {
            Ok(titles) => {
                for title in titles {
                    println!("{title}");
                }
                Some(0)
            }
            Err(e) => fail(&format!("can't list the windows: {e}")),
        },
        "--status" => {
            let running = is_running();
            println!("{}", if running { "running" } else { "not running" });
            Some(i32::from(!running))
        }
        "--stop" => match stop_running() {
            Ok(StopResult::Asked) => {
                println!("stopping");
                Some(0)
            }
            Ok(StopResult::NotRunning) => fail("XRender isn't running"),
            Ok(StopResult::Denied) => {
                fail("XRender runs as administrator: stop it from an administrator program")
            }
            Err(e) => fail(&format!("can't stop XRender: {e}")),
        },
        _ => None,
    }
}

#[cfg(windows)]
fn main() {
    let mut first = std::env::args().skip(1);
    if let (Some(arg), None) = (first.next(), first.next())
        && let Some(code) = command(&arg)
    {
        std::process::exit(code);
    }
    let args = match spike::Args::parse(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(msg) => {
            eprintln!("{msg}\n\n{}", spike::USAGE);
            std::process::exit(2);
        }
    };
    if let Some(path) = &args.log
        && let Err(e) = log::open(std::path::Path::new(path))
    {
        eprintln!("--log {path:?}: {e}");
        std::process::exit(2);
    }
    if let Err(e) = xrender_gpu::listen_for_stop() {
        eprintln!("note: --stop and the settings app can't stop this run: {e}");
    }
    // A rebuild starts the whole run again with a new device (#96); the
    // summary above it covers the part before. Limited, so a game that
    // never sends frames again doesn't loop forever.
    let mut rebuilds = 0;
    loop {
        match spike::run(&args) {
            Ok(spike::Outcome::Rebuild) if rebuilds < MAX_REBUILDS => {
                rebuilds += 1;
                println!("--- rebuild {rebuilds} of at most {MAX_REBUILDS}: starting again ---");
            }
            Ok(spike::Outcome::Rebuild) => {
                eprintln!(
                    "xrender-runtime: still no frames after {MAX_REBUILDS} rebuilds; giving up"
                );
                std::process::exit(1);
            }
            Ok(spike::Outcome::Done(true)) => break,
            // --soak and memory grew (#20).
            Ok(spike::Outcome::Done(false)) => std::process::exit(3),
            Err(e) => {
                eprintln!("xrender-runtime: {e}");
                std::process::exit(1);
            }
        }
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("xrender-runtime only runs on Windows (D3D11 + Windows Graphics Capture).");
    std::process::exit(1);
}
