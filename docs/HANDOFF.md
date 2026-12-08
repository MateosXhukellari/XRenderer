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
- Keep `docs/CODE_GUIDE.md` in sync with code changes.

## Choices already approved

- License MIT OR Apache-2.0. Crates are named `xrender-*`. Rust 1.96.0 is pinned.
- Deps: serde, serde_json, sha2 (xrender-pack); pytest; Pillow; dxcam==0.0.5
  (newer releases changed their PyPI provenance; it pulls in comtypes and
  opencv-python).
- PyTorch 2.15.0 with the cu132 wheel (pin in `training/requirements-torch.txt`). Train in fp32.
- Capture pairs: Phantom Blade Zero 1280x720 -> 1920x1080 (1.5x; the game has
  nothing below 720p), Sekiro 960x540 -> 1920x1080 (2x). Training still takes
  only whole-number scales; how the model does 1.5x is DECISIONS #1, now
  issue #55.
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
pack format v1 (#1-#5), setup scripts `scripts\setup.ps1`/`setup.sh` +
`docs/CODE_GUIDE.md` (#29/#30, all 10 checks PASS on Windows), budget report + table (#6), CI (#23, #36), real pairs
loader + gate report (`training/xrender_train/pairs.py`, `gate.py`,
`train --data`) for #9.

Also on `main`: the capture tool (#7, PR #33), fixed after the first real
run failed (#40). It saved an aligned 960x540 -> 1920x1080 Sekiro pair.

Also on `main`: the #10 Rust spike (PR #43). `xrender-runtime` captures a
window with WGC and presents it in a flip-model window; Notepad ran at a
steady 60 fps. DECISIONS 4: **keep Rust** for the runtime (owner's choice).
Not yet tried on Sekiro.

## Status (2026-12-01)

- **First game is now Phantom Blade Zero** (#45). The owner plays it and
  can't replay Sekiro. Legal check done: option A, private only (#46).
- PBZ captures are **1280x720 -> 1920x1080, scale 1.5** (#53, PR #54).
  scene.json, the alignment check and the capture tool accept 1.5;
  `RealPairs` refuses 1.5x scenes until #55 (DECISIONS #1) is decided.
- PBZ also runs as administrator: capture from an admin PowerShell.
- First PBZ capture: `data/phantom-blade-zero/0001-scene` (usable but noisy:
  idle animation, falling leaves). A second scene with water and clouds was
  deleted. Lesson: moving things in frame are the main problem; the capture
  tool only catches camera movement.
- Shot list for the next sessions (about 40 scenes in 9 groups, slug per
  group, e.g. `.\capture texture`): a private checklist page the owner has.
- Runtime: #11 groundwork (PR #47: owns the frame, client-area crop, resize
  settling), #12 (PR #48: click-through overlay by default, `--windowed`,
  waitable swap chain, added-latency readout: windowed 33 ms, overlay 16.5
  or 33 ms) and #49 (PR #50: green running border, `--no-border`) are merged.
  The owner still has to check the border and click-through on PBZ.

No open PRs. Open issues: #9 and #42 (still worded for Sekiro; reword only
with the owner's OK), #45 (PBZ switch), #11 (needs a borderless game run),
#55 (1.5x model), #38, then the M2-M5 issues.

## Status (2026-12-08)

- Merged: #56 (HANDOFF 2026-12-01), #58 (closes #57): CC0 test data.
  `python -m xrender_train.textures --out ../data/polyhaven` fetches 40
  Poly Haven textures (CC0) as 2x scenes, so training can be tested without
  captures. The owner found capturing ~40 game scenes too slow for now.
- Model-size sweep on those scenes (DECISIONS 3b): 16x3 +0.30 dB, 32x4
  +0.37 dB, 64x6 +0.47 dB over bicubic. Bigger barely helps on this data.
- **Decided: shaders use FXC, Shader Model 5.0, and the runtime stays on
  D3D11** (DECISIONS "Decided", CLAUDE.md). D3D11 can't run SM 6.x.
- PR #59 (#13): the runtime upscales with a bicubic compute shader to the
  overlay's size (any ratio, so PBZ 720p -> 1080p works). Matches PyTorch's
  bicubic to 1/255 in tests (on WARP, so CI needs no GPU). Notepad: 60 fps,
  ~0.2 ms CPU. Not yet run on a game. Waiting for "merge #59".

Next:
1. The owner runs the runtime on PBZ (borderless, 1280x720, admin
   PowerShell): `cargo run --release -p xrender-runtime -- --window "<PBZ
   title>" --seconds 30`. Check the image, the green border, click-through
   and fps. A clean borderless run closes #11.
2. #14 (the network in HLSL). For PBZ it needs #55 first (how the model does
   1.5x); a 2x model can be tested on a 960x540 window (e.g. Sekiro or
   Notepad).
3. #15 GPU timestamps, to measure the bicubic pass and later the network.

## Status (2026-12-08, later)

- Merged: #59 (#13 bicubic compute shader; ROADMAP ticked here), #60 (docs),
  #62 (#55 study).
- **The owner finished Phantom Blade Zero and uninstalled it.** Games on the
  machine now: **Sekiro and Onimusha**, used only to test the runtime live.
- **New direction (owner, 2026-12-08): no screenshots or captures from any
  game.** Training uses open data (CC0 textures, `data/polyhaven*`); games
  are only for live tests of upscaling and frame generation. Still to
  reword, **only with the owner's OK**: CLAUDE.md ("a tiny game-specific
  neural network", "First game"), #9 and #42 (train on captured frames),
  #45/#38 (per-game captures and legal checks).
- **Decided: 1.5x uses the "block" model, 32x3** (DECISIONS #1): each 2x2 LR
  block -> one 3x3 HR block. +1.98 dB over bicubic on CC0 textures at
  1280x720 -> 1920x1080, about half the cost of the alternatives.
- **Frame generation** is #61, milestone M3, after #14 (ROADMAP line added).

Open PRs, waiting for "merge #N":
- **#63** (closes #55): 1.5x in model/training, pack format v2
  (`unshuffle`/`shuffle`), fixtures `tiny` + `tiny-1.5`, `textures.py
  --scale 1.5 --from`. Choices made while the owner was away are listed in
  the PR (v2 bump; trainer defaults unchanged, recommended 1.5x flags
  `--channels 32 --lr-crop 48 --learning-rate 5e-4`).
- **#64** (closes #15): GPU time of the upscale pass + VRAM readout. Notepad
  -> 1080p: bicubic pass 0.62 ms GPU, 31 MB VRAM.

Next:
1. The owner runs the runtime on Sekiro or Onimusha (borderless/windowed,
   1280x720, admin PowerShell; exact title from
   `(Get-Process | ? MainWindowTitle -like "*Sekiro*").MainWindowTitle`):
   `cargo run --release -p xrender-runtime -- --window "<title>" --seconds 30`.
   Check image, colours, green border, click-through, fps, GPU ms, VRAM.
   A clean borderless run closes #11.
2. #14: run the block model in HLSL (FXC SM 5.0) from a v2 pack, golden
   test against PyTorch. Starts after #63 merges (needs pack v2).
3. #61 frame generation after #14.

## Capturing on this machine (solved in #40)

Capture works: start the session once, stay in the game, press F9 at 960x540,
then F9 at 1920x1080, and the scene is saved. The full guide is in
`docs/DATASET.md`. Machine quirks found the hard way:

- **sekiro.exe runs as administrator** (it has the `RUNASADMIN`
  compatibility flag). Windows hides key input aimed at an elevated window
  from normal programs, so the owner starts the capture tool from an **admin
  PowerShell**. Claude's shell isn't elevated, so it can't run captures
  itself. The owner chose this over removing the flag. The M2 runtime will
  hit the same thing if it reads hotkeys.
- **960x540 is a custom NVIDIA resolution.** The panel has no exact 2x pair
  by itself. Sekiro lists it only after a restart.
- Exclusive fullscreen minimizes on focus loss, so don't alt-tab mid-scene.
- `gh` is installed but not on the PATH of older shells; use
  `C:\Program Files\GitHub CLI\gh.exe`.
- Setup for captures: HDR off, overlays closed (Steam, Discord, GeForce).

Session command (admin PowerShell, from the repo root). `capture.cmd` wraps
`scripts\capture.ps1`, which fills in the game's folder, window title and
settings and logs to the gitignored `data\capture-session.log`:

```powershell
.\capture forest                       # Phantom Blade Zero, scenes 0001-forest, ...
.\capture -Game sekiro ashina          # Sekiro
```

The long form it runs:

```powershell
cd C:\Users\Mateos\XRenderer\training
..\.venv\Scripts\python.exe -u -m xrender_train.capture --out ..\data\sekiro --slug ashina --settings "High, motion blur off" --note "Ashina, mixed views" 2>&1 | Tee-Object -Append C:\Users\Mateos\XRenderer\data\capture-session.log
```

Legal (#8) is decided: **option A, private only** (DECISIONS, "Decided").
The owner may release XRender later; choose between B, C and D before M4.

## Next steps

1. The owner captures about 40 PBZ scenes from the shot list (check for a
   photo mode first: it freezes time). Claude checks each batch: alignment,
   difference map, and anything that moved.
2. #55: decide how the model does 1.5x (measure quality and ms/frame on the
   1660 Ti with real PBZ scenes), then train with
   `python -m xrender_train.train --data ..\data\phantom-blade-zero` and read
   the gate report. An FSR 1 comparison isn't built yet, so ask whether to
   port it.
3. The owner runs the runtime on PBZ from an admin PowerShell:
   `cargo run --release -p xrender-runtime -- --window "Phantom Blade" --seconds 15`.
   Check the green border and click-through. A borderless run closes #11.
4. #45: propose new wording for #9, #11, #42 and ROADMAP (Sekiro -> PBZ),
   only with the owner's OK.
5. Maybe: a capture-tool warning when much of the frame moved between the
   shots; `data\capture-session.log` is UTF-16 (PowerShell 5.1 Tee-Object).
6. Optional: install the Windows "Graphics Tools" feature. Without it the
   D3D debug layer is missing (device creation with DEBUG fails with
   0x887A002D and the code falls back).

## Useful commands

```powershell
scripts\check.ps1                                  # fmt + clippy -D warnings + tests
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
.venv\Scripts\python -m pytest training
gh pr list; gh issue list
```

Never commit `data/` (game frames are copyrighted) or `packs/`.
