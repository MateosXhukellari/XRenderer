# XRender

A third-party game upscaler for low-spec GPUs, Windows first. You run the game
at a lower resolution, and a tiny game-specific neural network restores
sharpness on top of a bicubic upscale. The GPU does less work, so you get
steadier fps and less heat.

> **Status: M0 bootstrap.** Nothing renders yet. See `docs/ROADMAP.md`.

First target: Sekiro: Shadows Die Twice (DX11) on a GTX 1660 Ti.

## Windows quickstart

### 1. Prerequisites

| Tool | Notes |
|---|---|
| Windows 10/11, NVIDIA driver | A recent driver that supports CUDA 13.2. `nvidia-smi` shows the max CUDA version (top right). |
| Git | `winget install Git.Git` |
| Visual Studio 2022 Build Tools | The "Desktop development with C++" workload. Rust's MSVC target needs the linker and the Windows SDK. |
| Rust (rustup) | `winget install Rustlang.Rustup`. The repo pins 1.96.0 in `rust-toolchain.toml`; rustup installs it automatically. |
| Python 3.12 | `winget install Python.Python.3.12` |
| DXC (later, M2) | _Placeholder: the shader compiler setup comes with the first shader._ |

### 2. Rust workspace

```powershell
git clone <repo-url> XRender   # placeholder
cd XRender
.\scripts\check.ps1            # fmt check + clippy (-D warnings) + tests (CI runs the same, see .github/workflows/ci.yml)
```

### 3. Python training environment

PyTorch on Windows is installed from PyTorch's own index. The plain PyPI wheel
is CPU-only. These commands were checked against pytorch.org on 2026-11-25:
the current stable release is 2.15.0, the Windows CUDA builds are `cu132` and
`cu134`, and Python must be 3.11 or newer.
We use **cu132**. PyTorch's release notes list Turing (sm_75, which includes
the GTX 1660 Ti) as supported in that build.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r training\requirements.txt
python training\gpu_check.py
```

Expected output: `CUDA available: True`, the name `NVIDIA GeForce GTX 1660 Ti`,
`compute cap.: 7.5`, about 6 GiB VRAM, and `fp32 matmul on GPU: ok`.

Training tests (they also pass on CPU):

```powershell
cd training
python -m pytest
python -m xrender_train.train                             # synthetic data, prints PSNR vs bicubic
python -m xrender_train.train --export ..\packs\synthetic-2x   # also writes a model pack
python -m xrender_train.budget                            # MACs + forward time per 720p frame (#6)
python -m xrender_train.train --data ..\data\sekiro --save runs\m.pt  # real pairs + gate report (#9, docs/DATASET.md)
```

> We train in **fp32**: GTX 16xx cards have known fp16 problems in PyTorch.

### 4. Run (placeholder)

```powershell
cargo run -p xrender-runtime    # prints "not implemented yet"
```

## Layout

See `CLAUDE.md` for the layout and the rules. See `docs/` for the architecture,
roadmap, decisions, and pack format.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or
[MIT](LICENSE-MIT), at your option.

Game frames and trained model packs are **not** part of this repository and are
not covered by this license (see `docs/DECISIONS.md`, item 5).
