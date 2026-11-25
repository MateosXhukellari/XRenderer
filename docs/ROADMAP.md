# Roadmap

Draft milestones. The issue list will be attached per milestone later.

## M0 — Bootstrap
Repo layout, cargo workspace, CLAUDE.md, docs, GPU check script.
**Done when:** `cargo clippy`/`cargo test` pass and `gpu_check.py` reports the
1660 Ti with CUDA.

## M1 — Capture and present spike (Rust)
Capture the Sekiro window with WGC and present it 1:1 in a borderless window
(no upscaling yet). Use RAII D3D wrappers and the debug layer.
**Done when:** passthrough runs at 60 fps with flat memory. Rust vs C++ is
decided (issue 10).

## M2 — Baseline upscale and measurement
Bicubic upscale compute shader, GPU timestamp queries, frame-time and VRAM
logging, and the soak-test harness.
**Done when:** the bicubic baseline cost is measured on the 1660 Ti and the
1-hour soak test passes.

## M3 — Data and training
Paired-frame capture tool, dataset tooling, fp32 training of a residual CNN,
and a pack exporter plus `PACK_FORMAT.md` v1. The Rust `pack` crate parses
packs, with a Python -> Rust conformance test.
**Done when:** a trained pack beats bicubic on held-out frames (PSNR/SSIM plus
eyeballing).

## M4 — Neural upscaler in the runtime
HLSL inference (FP16, then INT8 on SM 6.4), model tiers, and a governor that
picks the tier.
**Done when:** the upscaler costs about 2-4 ms per frame at 720p input with
<= 0.5 GB extra VRAM, and tier fallback works under load.

## M5 — Distribution
Pack signing, the axum registry, and the Tauri settings app over IPC. Legal
review is done before any packs are distributed.
**Done when:** a player can download a signed pack and enable it from the
settings app.
