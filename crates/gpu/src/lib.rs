//! Direct3D 11 / DXGI / Windows Graphics Capture wrappers.
//!
//! This is the ONLY crate allowed to contain `unsafe` code. Every `unsafe`
//! block must carry a `// SAFETY:` comment (enforced by
//! `clippy::undocumented_unsafe_blocks`), and every D3D resource must be
//! wrapped in an RAII type so it is released on drop. The `windows` crate's
//! COM interface types already are RAII: dropping one calls `Release`.
//!
//! Pieces (issue 10, the capture/present spike):
//! - [`Gpu`]: the D3D11 device, optionally with the debug layer.
//! - [`TargetWindow`] + [`ScreenCapture`] / [`WindowCapture`] (both behind
//!   [`Capture`]): DXGI Desktop Duplication of the game's monitor, cropped
//!   to the game (#102), or Windows Graphics Capture of the game's window,
//!   into GPU textures.
//! - [`OutputWindow`] + [`Presenter`]: our own window (a click-through
//!   overlay over the game, #12) and its paced swap chain. The presenter
//!   upscales each frame to the window's size with a compute shader (#13,
//!   `upscale.rs`; shaders are compiled by `build.rs` with FXC).
//!   With [`Presenter::set_compare`] the left half is bicubic and the right
//!   half the model (#83, `compare.rs`).
//! - [`CursorLock`] + [`SystemCursor`]: in overlay mode the real cursor is
//!   kept in the game and hidden, and drawn at its scaled position (#85).
//! - [`EdgeProbe`]: how hard the captured frame's edges are, as a histogram
//!   of numbers (#75), to match the training data to the game.
//! - [`QuickEditOff`]: clicks in the console can't pause the runtime (#98).
//! - Frame generation (#61, `framegen.rs`): [`Presenter::set_framegen`]
//!   keeps the last two upscaled frames and shows a frame between them;
//!   [`refresh_period`] says how long one monitor refresh is.
//! - `remote.rs` (#24): is a runtime running, stop it, list open windows.
//!
//! Windows-only: on other platforms this crate compiles to nothing, so
//! `cargo check --workspace` still works on Linux.
#![cfg(windows)]

mod capture;
mod clock;
mod compare;
mod console;
mod cursor;
mod device;
mod duplication;
mod framegen;
mod fsr;
mod motion;
mod network;
mod present;
mod probe;
mod remote;
mod repeat;
#[cfg(test)]
mod testutil;
mod timing;
mod upscale;
mod window;

pub use capture::{Capture, CapturedFrame, TargetWindow, WindowCapture};
pub use console::QuickEditOff;
pub use cursor::{
    CursorLock, ScreenRect, SystemCursor, catch_ctrl_c, scaled_position, stop_requested,
};
pub use device::{Gpu, process_memory};
pub use duplication::ScreenCapture;
pub use framegen::{FrameGenMode, refresh_period};
pub use fsr::DEFAULT_SHARPNESS as FSR_DEFAULT_SHARPNESS;
pub use network::Network;
pub use present::{Presenter, Steady};
pub use probe::{BINS as EDGE_BINS, EdgeProbe, EdgeStats};
pub use remote::{StopResult, is_running, listen_for_stop, stop_running, window_titles};
pub use repeat::{Checked, RepeatCheck};
pub use window::{OutputWindow, set_dpi_aware};

/// Errors from Windows APIs (an HRESULT plus a message).
pub type Error = windows::core::Error;
pub type Result<T> = windows::core::Result<T>;
