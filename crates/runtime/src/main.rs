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

#[cfg(windows)]
fn main() {
    let args = match spike::Args::parse(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(msg) => {
            eprintln!("{msg}\n\n{}", spike::USAGE);
            std::process::exit(2);
        }
    };
    match spike::run(&args) {
        Ok(true) => {}
        // --soak and memory grew (#20).
        Ok(false) => std::process::exit(3),
        Err(e) => {
            eprintln!("xrender-runtime: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("xrender-runtime only runs on Windows (D3D11 + Windows Graphics Capture).");
    std::process::exit(1);
}
