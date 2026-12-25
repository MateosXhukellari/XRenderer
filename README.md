# XRender

A third-party game upscaler for low-spec GPUs, Windows first. You run the game
at a lower resolution and XRender shows it upscaled over the whole screen. The
GPU does less work, so you get steadier fps and less heat.

- **Upscaling:** FSR 1, or a tiny neural network trained on open images (still
  too slow for most games, #67).
- **Frame generation:** shows a 30 fps game at 60 fps on a 60 Hz monitor.

> **Status: before the first beta.** It runs, but has only been tested on one
> PC (GTX 1660 Ti, Windows 10). **For single-player games only.**

To play with it, read the [user guide](docs/USER_GUIDE.md): setup, known issues
and how to report a problem. The rest of this file is for working on the code.

## Windows quickstart

One command installs what is missing and verifies everything. It is safe to
re-run.

```powershell
git clone https://github.com/MateosXhukellari/XRenderer.git
cd XRenderer
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

`-ExecutionPolicy Bypass` is needed because Windows blocks scripts by default.
It applies to this one run only.

What `scripts\setup.ps1` does:

1. **Prerequisites via winget** (skipped if already installed): Git, Visual
   Studio 2022 Build Tools with the C++ workload (Rust's MSVC linker and the
   Windows SDK), rustup plus the toolchain pinned in `rust-toolchain.toml`,
   and Python 3.12.
   Build Tools need an **Administrator** PowerShell. The script never elevates
   by itself. If the shell isn't elevated, it prints what to run.
2. **`.venv`** (Python 3.12), then torch from `training\requirements-torch.txt`,
   then `training\requirements.txt`.
3. **Verify:** `training\gpu_check.py`, the training tests (pytest), and
   `scripts\check.ps1` (fmt, clippy with warnings as errors, cargo tests).
4. A **PASS/FAIL summary** with the fix for each failed step. The exit code is
   0 only if nothing failed.

Flags:

| Flag | Effect |
|---|---|
| `-CheckOnly` | Verify only. Installs nothing. |
| `-SkipTorch` | Leave torch alone (it is a ~3 GB download). |

Not installed by the script: the **NVIDIA driver**. CUDA 13.x needs driver 580
or newer (`nvidia-smi` shows it). DXC, the shader compiler, comes later (M2).

### Torch version

PyTorch on Windows is installed from PyTorch's own index, because the plain
PyPI wheel is CPU-only. The version and index are pinned in **one place**,
`training/requirements-torch.txt` (currently 2.15.0, `cu132`). The setup
scripts read that file, and the manual install is:

```powershell
.\.venv\Scripts\python -m pip install -r training\requirements-torch.txt
.\.venv\Scripts\python -m pip install -r training\requirements.txt
```

PyTorch's release notes list Turing (sm_75, which includes the GTX 1660 Ti) as
supported in the cu132 build.

> We train in **fp32**: GTX 16xx cards have known fp16 problems in PyTorch.

### Everyday commands

```powershell
.\scripts\check.ps1                 # fmt check + clippy (-D warnings) + tests (CI runs the same)
.\.venv\Scripts\Activate.ps1        # optional; needs: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
cd training
python -m pytest
python -m xrender_train.train                             # synthetic data, prints PSNR vs bicubic
python -m xrender_train.train --export ..\packs\synthetic-2x   # also writes a model pack
python -m xrender_train.budget                            # MACs + forward time per 720p frame (#6)
python -m xrender_train.train --data ..\data\sekiro --save runs\m.pt  # real pairs + gate report (#9, docs/DATASET.md)
python -m xrender_train.capture --out ..\data\sekiro --slug my-scene  # Windows: F9 capture session for LR/HR pairs (#7)
```

### Running XRender

```powershell
.\scripts\package.ps1        # builds dist\XRender\
```

Then double-click `dist\XRender\XRender.exe`. The folder holds everything the
app needs and can be moved; keep its files together. Run the script again
after pulling changes.

`.\scripts\package.ps1 -Zip` also makes `dist\XRender-<version>-win64.zip` to
give to testers: the app, the user guide and the licenses, without model packs.

Pick the game's window, choose the options and press Start. Closing the
settings app leaves the upscaler running; open it again to stop it. If the
game runs as administrator, start the settings app as administrator too.

The app only runs `xrender-runtime.exe` for you. The same from a terminal
(`--help` lists every option):

```powershell
.\target\release\xrender-runtime.exe --window "Exact window title" --framegen
```

## Linux (optional)

Linux is for the training tools and the platform-neutral crates (`xrender-pack`,
`xrender-registry`). The runtime is Windows-only. On Linux it only
compile-checks, and it exits with a message if you run it.

```bash
scripts/setup.sh               # or --check-only, --skip-torch
```

It never uses sudo. If Python 3.12 or a C linker is missing, it prints the
`apt` command. It installs the CUDA torch build when an NVIDIA driver 580 or
newer is present, and otherwise the CPU build of the same version.

## Layout

Start with `docs/CODE_GUIDE.md`: what every part of the code does and why,
with a glossary of the graphics terms. See `CLAUDE.md` for the rules, and
`docs/` for the architecture, roadmap, decisions and pack format.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or
[MIT](LICENSE-MIT), at your option.

Game frames and trained model packs are **not** part of this repository and are
not covered by this license (see `docs/DECISIONS.md`, item 5).
