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

#[cfg(windows)]
fn main() {
    let args = match spike::Args::parse(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(msg) => {
            eprintln!("{msg}\n\n{}", spike::USAGE);
            std::process::exit(2);
        }
    };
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
