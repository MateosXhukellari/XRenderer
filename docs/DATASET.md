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
- The prototype pair is **960x540 -> 1920x1080** (2x). HR is the laptop's
  native screen size, so no DSR is needed. The real target is 720p input;
  the 2x relationship is what matters for training.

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
| `scale` | int >= 2 | HR size / LR size. |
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

## Training and the gate report

```
cd training
python -m xrender_train.train --data ../data/sekiro --save runs/m.pt
python -m xrender_train.gate  --data ../data/sekiro --weights runs/m.pt   # re-score later
```

Both print a Markdown table of per-scene PSNR (bicubic vs model) on the
validation scenes. FSR 1 is not in the table yet; #9 still needs it.

Keep this file in sync with `training/xrender_train/pairs.py`.
