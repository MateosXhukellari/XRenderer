//! Direct3D 11 / DXGI / Windows Graphics Capture wrappers.
//!
//! This is the ONLY crate allowed to contain `unsafe` code. Every `unsafe`
//! block must carry a `// SAFETY:` comment (enforced by
//! `clippy::undocumented_unsafe_blocks`), and every D3D resource must be
//! wrapped in an RAII type so it is released on drop.
//!
//! Empty for now: filled in by the capture/present spike (issue 10).
