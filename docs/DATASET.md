# Dataset format (real paired frames)

Training on real frames (#9) needs pairs: the same view rendered by the game
at a low resolution (LR, the network's input) and at exactly `scale` times
that (HR, the target). Both are real renders, so LR has the game's own
aliasing and loss of detail, which a computed downscale would not have.

`data/` is gitignored. **Never commit frames**, because they are copyrighted
game output (see DECISIONS #5).

## Layout

One folder per scene:

```
data/sekiro/
  0001-ashina-castle/
    lr.png       960x540
    hr.png       1920x1080
    scene.json
  0002-.../
```

- The folder name is the scene's ID. Use a 4-digit number plus a short slug.
- `lr.png` and `hr.png` are 8-bit RGB PNGs (an alpha channel is ignored).
  Pixel values are the sRGB values the game wrote to the screen.
- HR is always **1920x1080**, the laptop's native screen size, so no DSR is
  needed. The LR size depends on the game:
  - **Phantom Blade Zero: 1280x720 -> 1920x1080 (`scale` 1.5).** The game
    has nothing below 1280x720. 720p is also the real target input. Training
    trains on 1.5x scenes with the 2x2 -> 3x3 block model (DECISIONS #1), so
    LR sizes must be even.
  - **Sekiro: 960x540 -> 1920x1080 (`scale` 2).**
- `scale` is 2 or 1.5 (3 and 4 are also accepted). `hr_size` must be exactly
  `lr_size` times `scale`.

## scene.json

```json
{
  "version": 1,
  "game": "sekiro",
  "scale": 2,
  "lr_size": [960, 540],
  "hr_size": [1920, 1080],
  "settings": "High preset, motion blur off, HUD off",
  "note": "Ashina castle gate, overcast",
  "captured": "2026-11-28T14:02:11Z"
}
```

| Field | Type | Meaning |
|---|---|---|
| `version` | int | Always `1`. Readers reject other versions. |
| `game` | string | Game ID, matches the folder above the scenes. |
| `scale` | number | HR size / LR size: 2, 3, 4 or 1.5. |
| `lr_size`, `hr_size` | `[width, height]` | Pixel sizes. `hr_size` must equal `lr_size * scale`, and the PNGs must match. |
| `settings` | string | Graphics settings used for both shots (free text). |
| `note` | string | What the scene shows (free text). |
| `captured` | string | ISO 8601 time, informational. |

Unknown fields are rejected, so typos are caught early.

## Checks when loading

`xrender_train.pairs` and `xrender_train.gate.load_checked`:

- validate `scene.json` and the PNG sizes, and
- run an **alignment check**: HR is box-downscaled to LR size and compared
  with LR at shifts of up to 2 LR pixels in every direction. If the best match
  is not at (0, 0), the camera moved between the two shots, and the scene is
  skipped with a message.

Validation scenes are held out by **whole scene** (`--val-fraction`, 20% by
default), so the model is never scored on a view it trained on.

## Capturing a scene (Windows, #7)

Short form, from the repo root: `.\capture <scene-name>` (see
`scripts\capture.ps1` for `-Game`, `-Settings`, `-Note`, `-Window`).

`python -m xrender_train.capture` runs a capture session: you stay in the game
and press **F9** for each shot. It uses DXGI Desktop Duplication through
`dxcam` (pinned to 0.0.5, see `training/requirements.txt`). The GPU hands over
a copy of the finished desktop image, so windowed, borderless and exclusive
fullscreen all work. Only the game window's client area is kept.

Before the first session:

1. In Windows, turn **HDR off** and close overlays that draw over the game
   (Steam, GeForce Experience, Discord), so they don't end up in the shots.
2. **Make sure the game offers the LR size.** Phantom Blade Zero lists
   1280x720 already. For Sekiro's 960x540: a game in exclusive fullscreen
   only lists the display modes the screen reports, and many 1080p laptop
   panels have no 960x540 (the test laptop had no exact 2x pair at all). Add it
   in NVIDIA Control Panel: *Display > Change resolution > Customize >
   Enable resolutions not exposed by the display > Create Custom
   Resolution*, 960 x 540, 60 Hz. Then restart the game; it reads the list at
   startup.
3. Use **Fullscreen**. In Windowed mode a 1920x1080 window plus its title bar
   doesn't fit on a 1920x1080 screen, and borderless modes often lock the
   resolution to the desktop size.
4. **If the game runs as administrator, run the capture tool as
   administrator too.** Windows hides keyboard input aimed at an elevated
   window from non-elevated programs, so F9 does nothing. On the test machine
   `sekiro.exe` has the "Run this program as an administrator" compatibility
   flag, so the tool is started from an admin PowerShell.
5. Run `python -m xrender_train.capture --list` from `training\`. It lists GPUs
   and monitors. On a laptop with two GPUs, the built-in screen may belong to
   the integrated GPU. If capture fails or returns black, pick the device that
   shows your monitor with `--device N`.
6. In Sekiro, pick the graphics settings you'll use for every scene (for
   example the High preset) and **turn off motion blur and the HUD** if the
   game's options allow it. Write them down; they go in `--settings`.

Start a session (from an admin PowerShell if the game is elevated):

```
cd training
..\.venv\Scripts\python -m xrender_train.capture --out ..\data\sekiro --slug ashina `
    --settings "High, motion blur off, HUD off" --note "Ashina castle area"
```

Then, for each scene, without leaving the game:

1. Set the game to the LR size (**1280x720** for Phantom Blade Zero,
   **960x540** for Sekiro), frame a still view, close the menu, and press
   **F9**. One high beep means the LR shot was taken.
2. Set the game to **1920x1080** in the menu **without touching the camera**,
   close the menu, and press **F9**. The tool checks the sizes and the
   alignment, saves the scene, and beeps once (high).
3. Two low beeps mean nothing was taken: the window was minimized, still at
   the wrong size, or the camera moved. The console says which. Fix it and
   press F9 again. A moved camera restarts the scene at step 1.
4. **F10** throws away the LR shot and starts the scene over.

Press Ctrl+C in the console when you're done (or pass `--scenes N`). Don't
alt-tab during a scene: exclusive fullscreen minimizes the game when it loses
focus.

Pick still scenes: no moving enemies, little wind or water, and **no falling
snow, rain or other particles**. Anything that moves between the two shots
is noise the model can't learn. Scenes are numbered automatically
(`0001-ashina`, `0002-ashina`, ...). Aim for variety (indoor/outdoor, foliage,
stone, characters, night/day) over many near-identical views.

## Test scenes from CC0 textures (#57)

To test the pipeline without capturing, fetch textures from Poly Haven
(CC0: any use, no attribution required) as scenes in the same format:

```
cd training
python -m xrender_train.textures --out ../data/polyhaven --count 40
```

Each scene is a texture's 2k colour map, center-cropped to 1920x1080 for HR.
LR is HR box-downscaled 2x to 960x540, so `settings` says "computed LR".
For 1.5x, rebuild them with LR area-averaged to 1280x720 (no new download):
`python -m xrender_train.textures --scale 1.5 --from ../data/polyhaven --out ../data/polyhaven-1.5x`.
Files are checked against Poly Haven's md5. A run can be restarted, and
existing scenes are kept.

`--degrade point|bilinear|blur-area` makes LR another way (default `area`;
`training/xrender_train/degrade.py`), and `settings` records which. To
train on a mix, keep one dataset and pass `train --degrade point=3,area=1`
instead: it remakes LR from `hr.png` on the fly.

**This is not game data.** A computed downscale doesn't alias the way a game
rendering at low resolution does. A model trained on these is a generic
baseline for testing the loader, gate report and export. It doesn't replace
real captures (#9, #55).

## Training and the gate report

```
cd training
python -m xrender_train.train --data ../data/sekiro --save runs/m.pt
python -m xrender_train.gate  --data ../data/sekiro --weights runs/m.pt   # re-score later
python -m xrender_train.gate  --data ../data/polyhaven-1.5x --weights runs/m.pt --channels 32 --degrade all   # gate rule (#79)
```

Both print a Markdown table of per-scene PSNR (bicubic vs model) on the
validation scenes. FSR 1 is not in the table yet; #9 still needs it.

Keep this file in sync with `training/xrender_train/pairs.py`.
