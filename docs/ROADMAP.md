# Roadmap

Mirrors the GitHub milestones and issues in `MateosXhukellari/XRenderer`.
Issue numbers here match GitHub. Keep this file in sync when issues change.

## M0 Setup

- [x] #1 Bootstrap repo and docs. Done when: the bootstrap commit is pushed.
- [x] #2 Verify the Windows dev environment. Done when: check.ps1 passes and gpu_check.py shows the GTX 1660 Ti with CUDA on Windows.
- [x] #29 One-command setup scripts. Done when: on a clean Windows machine, one command installs and verifies everything needed for XRender.

## M1 Prove the model

- [x] #3 Data sampling with synthetic data. Done when: it produces paired crops and a unit test passes.
- [x] #4 Tiny residual upscaler and training loop. Done when: it reports PSNR against bicubic and beats it on synthetic data.
- [x] #5 Pack format v1. Done when: Python exports a pack, the xrender-pack crate parses and verifies it, a conformance test passes, and docs/PACK_FORMAT.md is complete.
- [x] #6 Compute budget report. Done when: it prints MACs per frame at 720p input and the PyTorch timing on the 1660 Ti.
- [x] #7 Dataset capture tool and guide (on Windows). Done when: it saves paired screenshots of Sekiro at two resolutions from static scenes.
- [x] #8 Legal check on training from game frames and distributing packs. Done when: findings and a decision are in docs/DECISIONS.md.
- [ ] #9 Train on real Sekiro frames. Done when: a gate report compares the result with bicubic and FSR 1, and the decision to continue or stop is recorded.

## M2 Windows runtime

- [x] #10 Rust spike: capture a window and present it. Done when: it builds on Windows with cargo, a window is captured into a GPU texture and shown, and we record whether to keep Rust or switch to C++.
- [ ] #11 Capture hardening. Done when: a borderless Sekiro window is captured with a preallocated texture pool, handles resize, and does no per-frame allocation.
- [x] #12 Present pass-through. Done when: the output window runs with VSync and frame pacing, and the added latency is measured.
- [x] #13 Baseline upscale shader. Done when: an HLSL bicubic/Lanczos compute pass runs in the pipeline.
- [ ] #14 Run the network in HLSL. Done when: it loads a pack, runs in FP16, and matches the Python output on a golden test.
- [ ] #15 GPU timing and VRAM readout. Done when: it shows GPU timestamps per pass and the VRAM budget from DXGI.

## M3 Control and stability

- [ ] #16 Governor v1. Done when: it drops to a cheaper tier when the frame-time budget is exceeded and recovers afterwards.
- [ ] #17 Hotkeys and a small stats overlay. Done when: it can toggle the upscaler, change the ratio and show live stats.
- [ ] #18 Scale ratios. Done when: the 1.5x versus 2x decision from DECISIONS.md is implemented.
- [ ] #19 Benchmark harness. Done when: it logs GPU time, VRAM, temperature and power to CSV and compares configurations.
- [ ] #20 Memory soak test. Done when: a 1-hour run shows flat RAM and VRAM and a clean live-object report.
- [ ] #61 Frame generation (after #14). Done when: a `--framegen` flag doubles the presented frame rate of a 30 fps game on a 60 Hz monitor, with GPU cost and added latency measured and recorded in DECISIONS, and interpolation vs. extrapolation decided.

## M4 Distribution

- [ ] #21 Registry service with tests and Docker compose. Done when: it lists and serves packs and tests pass.
- [ ] #22 Pack download and verification in the client. Done when: it downloads, checks sha256 and caches packs.
- [x] #23 CI. (Pulled forward from M4.) Done when: cargo fmt/clippy/test run for Rust, pytest for training, and the runtime builds on a Windows runner.
- [x] #36 CI: bump GitHub Actions off Node.js 20. Done when: the workflow uses the Node 24 action majors, CI passes, and the deprecation warning is gone.
- [ ] #24 Tauri settings app. Done when: it toggles the upscaler, picks a pack, shows live stats, and closing it does not affect the running upscaler.

## M5 Beta

- [ ] #25 Release packaging and docs. Done when: there is a zip or installer, a README with known issues, a license, and a note that it is for single-player use only.
- [ ] #26 Beta test on at least three different GPUs. Done when: feedback and logs are collected.
- [ ] #27 Tag v0.1.0-beta. Done when: the release notes are published.
