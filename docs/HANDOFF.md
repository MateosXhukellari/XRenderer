# HANDOFF — continuing XRender on Windows

Written 2026-11-28 when development moved from the Linux dual-boot to
Windows only. **Claude Code on Windows: read this file and `CLAUDE.md` first.**
Check `gh pr list` / `gh issue list` before acting, because this may be stale.

## Why Windows only

The laptop dual-boots Pop!_OS and Windows with the same GPU (GTX 1660 Ti
Mobile, 6 GB, Turing, no tensor cores). Rebooting to test was too slow.
Everything this project needs right now runs on Windows: Sekiro, Direct3D 11,
Windows Graphics Capture, HLSL/DXC, and PyTorch with CUDA (setup verified).

- Repo: `C:\Users\Mateos\XRenderer`. GitHub: `MateosXhukellari/XRenderer` (private).
- Python 3.12 at `C:\Users\Mateos\AppData\Local\Python\pythoncore-3.12-64\python.exe`.
  The venv is `.venv\` in the repo root (made by `scripts\setup.ps1`).
- Display: 1920x1080 panel at **125% Windows scaling**. Non-DPI-aware
  processes see 1536x864, which is what `capture --list` printed.
- Linux/Vulkan is still the "later" target. Don't do Linux work now.

## How the owner wants to work

- Backend/infra engineer, comfortable with Rust, **new to graphics**. Explain
  graphics concepts in a sentence or two as they come up.
- Small changes, small commits, **one branch + PR per issue**. No direct
  commits to `main`.
- **Merge a PR only when the owner says "merge #N".** Rebase-merge, after
  green CI.
- **Each new problem gets its own new GitHub issue.**
- Ask before choosing anything the docs don't already decide (new deps,
  formats, licenses, architecture). They answer quick multiple-choice
  questions fast, so offer a recommended option.
- **No `Co-Authored-By: Claude` trailer in commits and no "Generated with
  Claude Code" line in PRs.** (Asked 2026-11-25.) Older commits keep theirs.
- Closing issues that are fully finished via "Closes #N" is fine.
- Don't change the issue/roadmap wording without asking. It's the owner's.
- Keep `docs/CODE_GUIDE.md` (on #30) in sync with code changes.

## Choices already approved

- License MIT OR Apache-2.0. Crates are named `xrender-*`. Rust 1.96.0 is pinned.
- Deps: serde, serde_json, sha2 (xrender-pack); pytest; Pillow; dxcam==0.0.5
  (newer releases changed their PyPI provenance; it pulls in comtypes and
  opencv-python).
- PyTorch 2.15.0 with the cu132 wheel (pin in `training/requirements-torch.txt`
  on #30). Train in fp32.
- Prototype scale is 2x. Resolution pair is 960x540 -> 1920x1080. DECISIONS #1
  (1.5x vs 2x) stays open until #18.
- Dataset layout is one folder per scene: `data/<game>/NNNN-slug/{lr.png,hr.png,scene.json}`
  (see `docs/DATASET.md`).
- CI (GitHub Actions): Rust fmt/clippy/test on Ubuntu + Windows, plus pytest
  with CPU torch.

## Key finding (the central M1 question)

Model size vs the 2-4 ms budget, from `docs/DECISIONS.md` 3b. Timings are fp32
eager PyTorch per 720p->1440p frame on the 1660 Ti (upper bounds; fp16 was
slower): bicubic 6.60 ms, 16ch x 3 layers 15.45 ms, 32ch x 5 layers 35.30 ms.
On synthetic data 16x3 gains only +0.35 dB over bicubic and 32x5 gains
+2.73 dB. Only 16x3 plausibly fits 2-4 ms once it is a fused HLSL shader.
Real Sekiro frames (#9) will show whether the small model is good enough.

## Status (2026-11-28)

On `main`: bootstrap, Windows env, synthetic data, tiny residual upscaler,
pack format v1 (#1-#5), budget report + table (#6), CI (#23, #36), real pairs
loader + gate report (`training/xrender_train/pairs.py`, `gate.py`,
`train --data`) for #9.

Open PRs:

| PR | Branch | State |
|----|--------|-------|
| #30 | `issue-29-setup-scripts` | **Tested on Windows: all 10 checks PASS, "Setup OK".** Ready to merge when the owner says so. |
| #33 | `issue-7-capture` | `capture.py` (dxcam). Deps install and `--list` works, but a real capture with Sekiro **failed**. See below. |
| #34 | `issue-8-legal-findings` (draft) | Legal findings, options A-D in DECISIONS 5. Suggested A (keep private) through M3. **Waiting on the owner's decision.** |

Other open issues: #38 (test more games, e.g. Phantom Blade Zero, compare
against built-in FSR/XeSS; needs a per-game legal check; not in ROADMAP yet),
then the M2-M5 issues #10-#27.

## The capture problem (#33) — do this first

The owner couldn't run the tool while Sekiro was open and got errors from
`capture.py`. **The error text was never captured: reproduce it first.**
Likely causes:

1. The flow needs alt-tabbing to the terminal and pressing Enter between the
   two shots, which works badly with a fullscreen game.
2. In Windowed mode a 1920x1080 window plus its title bar can't fit on a
   1920x1080 screen, so the HR region goes off-screen. Use **Fullscreen**.
3. Changing the fullscreen resolution changes the display mode, which can
   break DXGI Desktop Duplication (`ACCESS_LOST`). The dxcam camera may need
   to be recreated after each mode change.

Proposed fix (not approved yet, so ask first and open a new issue): a **hotkey
mode**. Start `capture.py` once, play, press **F9** at 960x540 (beep, LR
saved), switch to 1920x1080 in the game menu without moving the camera,
press **F9** again (beep, pair checked and saved). No alt-tab. Use only the
stdlib (`ctypes` `GetAsyncKeyState`/`RegisterHotKey`, `winsound`), so no new deps.

Sekiro setup for captures: HDR off, overlays closed (Steam, Discord, GeForce).
Current command:

```powershell
cd C:\Users\Mateos\XRenderer\training
..\.venv\Scripts\python -m xrender_train.capture --out ..\data\sekiro --slug test-1 --settings "High, motion blur off" --note "first test"
```

## Next steps

1. Reproduce and fix the capture failure on #33 (hotkey mode if approved).
2. Merge #30 and then #33 when the owner says so. After #30 is in, add a
   `capture.py` section to `docs/CODE_GUIDE.md`. Rebase the other PRs on main.
3. Get the owner's A-D decision on #8, move it to "Decided" in DECISIONS 5,
   and close #8.
4. #9: capture a few dozen varied scenes, run
   `python -m xrender_train.train --data ..\data\sekiro`, and read the gate
   report. An FSR 1 comparison isn't built yet, so ask whether to port it.
5. Then M2: #10, the one-day Rust spike (WGC capture + borderless present).

## Useful commands

```powershell
scripts\check.ps1                                  # fmt + clippy -D warnings + tests
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
.venv\Scripts\python -m pytest training
gh pr list; gh issue list
```

Never commit `data/` (game frames are copyrighted) or `packs/`.
