//! Player-side upscaler process: capture -> upscale -> present.
//!
//! Placeholder. The capture/present spike (issue 10) lands here first.
//!
//! The runtime is Windows-only (D3D11, DXGI, Windows Graphics Capture), but
//! the workspace must still build on Linux. Put Windows code behind
//! `#[cfg(windows)]` and Windows-only dependencies (the `windows` crate,
//! `xrender-gpu`) under `[target.'cfg(windows)'.dependencies]`.
#![forbid(unsafe_code)]

#[cfg(windows)]
fn main() {
    println!("xrender-runtime: not implemented yet");
}

#[cfg(not(windows))]
fn main() {
    eprintln!("xrender-runtime only runs on Windows (D3D11 + Windows Graphics Capture).");
    std::process::exit(1);
}
