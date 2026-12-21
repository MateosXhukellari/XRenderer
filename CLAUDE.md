# CLAUDE.md — XRender

Guidance for Claude Code (and humans) working in this repo.

## What this is

A Windows-first, third-party game upscaler for low-spec GPUs. The player runs a
game at a lower render resolution/settings. A tiny neural network, trained on
open images (not game screenshots), then restores sharpness, so the GPU does less work (steadier fps, lower heat)
with little visible quality loss.

- Test games: Sekiro: Shadows Die Twice (DX11, 60 fps cap) and Onimusha.
  Games are only for live tests of upscaling and frame generation: no
  screenshots or captures of any game, and none in the repo.
- Test machine: GTX 1660 Ti 6 GB (Turing, **no tensor cores**), Windows 10/11.
- Windows first; Linux/Vulkan later.

## Working with the owner

- The owner is a backend/infra engineer, comfortable with Rust, **new to
  graphics**. Explain graphics concepts briefly as you go (one or two sentences,
  not lectures).
- Keep changes small. Make small commits.
- Ask before choosing anything that the docs here don't already decide (new
  dependencies, formats, licenses, architecture changes).

## Non-goals

- No generative relighting or invented detail (no "AI faces"). The network only
  learns a **correction on top of a bicubic upscale** (residual learning).
- No per-frame cloud rendering. A server only trains models and serves packs.
- No modifying game files. External window capture first; a DX11 hook mode
  much later.

## Architecture

- **Offline** (dev machine or server): build paired frames from open
  (CC0) images -> train a CNN (PyTorch) -> quantize -> signed model packs -> registry.
- **Player PC, every frame**: ingest (window capture) -> upscaler (HLSL compute
  shaders, tiered models) -> present (borderless output window, frame pacing).
- A **governor** watches frame time and VRAM and picks the quality tier.
- The upscaler is its own process. A Tauri settings app (`apps/gui`)
  talks to it over local IPC and is **never in the render path**.

See `docs/ARCHITECTURE.md`.

## Budgets (hypotheses to measure, not promises)

- Upscaler cost about 2-4 ms/frame at 720p input on a GTX 1660 Ti.
- Extra VRAM <= ~0.5 GB. RAM and VRAM stay flat over a 1-hour session.
- Degrade gracefully: if over budget, fall back to a cheaper tier instead of
  stuttering.

## Repo layout

```
crates/gpu       D3D11/DXGI/WGC wrappers. The ONLY crate with unsafe code.
crates/runtime   Player-side upscaler process (binary).
crates/pack      Model pack parsing (manifest.json + weights.bin).
crates/registry  Pack registry server (axum, binary).
training/        Python 3.12 + PyTorch: data tools, training, export.
shaders/         HLSL compute shaders (FXC, Shader Model 5.0).
docs/            ARCHITECTURE, ROADMAP, DECISIONS, PACK_FORMAT.
scripts/         Dev scripts (PowerShell first).
data/            Training data (open images, built pairs). GITIGNORED.
packs/           Model packs. GITIGNORED (except .gitkeep).
apps/gui         Tauri settings app: starts and stops the runtime (#24).
```

## Tech choices

- Rust cargo workspace. Crate packages are named `xrender-*`. The toolchain is
  pinned in `rust-toolchain.toml` (1.96.0); bump it deliberately.
- Use the `windows` crate for Direct3D 11 / DXGI / Windows Graphics Capture.
- Shaders are HLSL compiled with **FXC, Shader Model 5.0** (`cs_5_0`), the
  newest D3D11 runs. `crates/gpu/build.rs` compiles them at build time. SM 6.x
  (DXC) would need D3D12; decided 2026-12-08 in `docs/DECISIONS.md`.
- Issue 10 is a one-day Rust spike (capture a window and present it). If Rust
  becomes painful, the runtime switches to C++20/CMake/MSVC. **The pack format
  and shaders must not depend on the runtime language.**
- Python 3.12 + PyTorch (CUDA) for training and data tools only. **Train in
  fp32**, because GTX 16xx cards have known fp16 problems in PyTorch.
- Model pack = `manifest.json` + `weights.bin` (fp16 little-endian, layers
  with offsets, sha256), documented in `docs/PACK_FORMAT.md`. The Rust
  `xrender-pack` crate parses it. A conformance test checks that a pack
  exported by Python loads in Rust.

## Memory and safety rules

- **No heap allocation in the per-frame loop.** Preallocate texture and buffer
  pools. Recreate them only on resize.
- **All unsafe code lives in `crates/gpu`**, with a `// SAFETY:` comment on
  every block (enforced by `clippy::undocumented_unsafe_blocks`). Every other
  crate has `#![forbid(unsafe_code)]` at its root.
- **RAII wrappers for every D3D resource.** Nothing is released by hand.
- **Debug builds** enable the D3D debug layer and report live objects
  (`ReportLiveDeviceObjects`) on shutdown. Treat leaks it reports as bugs.
- **Soak test:** logs RAM and VRAM for an hour and fails on growth.

## Hygiene

- `cargo clippy --workspace --all-targets -- -D warnings` must pass (warnings
  are errors). So must `cargo fmt --all -- --check` and
  `cargo test --workspace`. `scripts/check.ps1` runs all three.
- Measure before optimizing. Profile numbers go in the PR/commit message.
- **Never commit game frames or model packs.** `data/` and `packs/` are
  gitignored; keep it that way. Frames are copyrighted game output.
- Keep `docs/PACK_FORMAT.md` in sync with `crates/pack` and the Python
  exporter in the same commit.
- Small commits with clear messages.
