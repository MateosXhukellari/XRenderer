# Code guide

What the code does today, file by file, and why it is built that way. Read
this first if you are new to the repo or to graphics. Each graphics term is
explained the first time it appears and collected in the glossary at the end.

Related docs: `ARCHITECTURE.md` (the target design), `PACK_FORMAT.md` (the
model file spec), `DECISIONS.md` (open questions and measurements),
`ROADMAP.md` (issues). Keep this guide in sync when code changes.

## 1. The idea in one paragraph

A game renders fewer pixels (for example 1280x720 instead of 2560x1440), so
the GPU does less work. We then upscale the frame in two steps. First a
**bicubic** upscale: a fixed formula that blends each output pixel from a 4x4
neighbourhood of input pixels. It is cheap but blurry. Then a tiny neural
network predicts a **residual**: a small per-pixel correction added on top of
the bicubic image to restore sharp edges. The network is trained per game, on
pairs of low-res and high-res frames of the same scene. Because it only
corrects bicubic, it can't invent new content.

```
LR frame (what the game renders)
  │
  ├──── bicubic x2 ─────────────────────────────┐
  │                                             + ──> HR estimate (what the player sees)
  └── conv ─ReLU─ conv ─ReLU─ conv ─ pixel shuffle ┘
      (the tiny network: learns only the correction)
```

**LR** is low resolution (the input). **HR** is high resolution (the target).

## 2. What exists today and what is a placeholder

| Area | Status |
|---|---|
| `training/`: synthetic data, model, training, export, budget report | Working, tested |
| `crates/pack`: model pack reader and validator | Working, tested |
| `scripts/`: check and setup scripts | Working (`setup.ps1` pending a Windows run, #29) |
| `crates/runtime`: capture, upscale, present | Captures a window, upscales it with the model (`--pack`, #14) or bicubic (#13), presents it |
| `crates/gpu`: D3D11, WGC and swap-chain wrappers | Spike-quality (#10); hardened in #11/#12 |
| `apps/gui`: settings app | Starts, stops and shows the runtime (#24) |
| `crates/registry`: pack server | Placeholder (#21) |
| `shaders/`: HLSL | `bicubic.hlsl` (#13), `conv.hlsl` + `compose.hlsl` (#14) |
| `training/xrender_train/capture.py`: paired Sekiro screenshots | Working on Windows (#7, #40) |
| Real Sekiro frames | Capturing (#9) |

The work so far answers one question before any runtime exists: **can a
network small enough for the frame budget beat bicubic by enough to be worth
it?** Everything under `training/` serves that question.

## 3. Training pipeline (`training/xrender_train/`)

Python 3.12 + PyTorch. Offline only: none of it runs on the player's PC.
Always run it from `training/` (`python -m xrender_train.<module>`).

### 3.1 `synthetic.py`: fake game frames

`synthetic_image(size, gen)` draws a "game-like" test image: a colour
gradient with random rectangles, discs, striped discs and thin lines on top.
These are exactly the features upscalers get wrong (hard edges, fine
repeating patterns, 1-pixel lines).

- **Supersampling (SSAA):** shapes are drawn at 4x the size and averaged
  down, which gives soft, correct edges like a well anti-aliased game frame.
  **Anti-aliasing** means smoothing the jagged "staircase" edges you get
  when a shape doesn't line up with the pixel grid.
- A little random noise is added so the network can't overfit to perfectly
  flat colours.
- It is deterministic. The same `torch.Generator` seed gives the same image,
  so training runs are reproducible.

This exists so we could build and test the whole pipeline before capturing
real frames (#7, #9).

### 3.2 `data.py`: LR/HR pairs and crops

- `make_lr(hr, scale)` makes the low-res version by averaging each `2x2`
  block of pixels (a **box filter**; for 1.5x, area averaging down to 2/3). This is an assumption: a game rendering
  at low resolution is usually sharper and more aliased than that.
- `degrade.py` (#77) has the other ways to make LR from HR: `area` (same as
  `make_lr`), `point` (one HR pixel per LR pixel: hard, aliased edges, like
  a game at 720p without anti-aliasing), `bilinear` (no prefilter) and
  `blur-area` (soft, like temporal anti-aliasing). `parse_mix("point=3,area=1")`
  reads a weighted mix; `Mixer` draws one degradation per training sample.
  A model only helps on the degradation it was trained on: the area-trained
  1.5x pack is 5.7 dB worse than bicubic on point-sampled LR.
- `random_pair_crop(lr, hr, lr_crop, scale, gen)` cuts the **same region**
  out of both images: a `32x32` LR patch and the matching `64x64` HR patch.
  If the crops weren't aligned, the network would learn to shift the image.
  For 1.5x the LR crop and its offsets are even, so 2x2 LR blocks line up
  with 3x3 HR blocks.
- `SyntheticPairs` generates a pool of images once, then serves random batches
  of crops: LR `(B, 3, 32, 32)` and HR `(B, 3, 64, 64)`.

Shapes are PyTorch's `(batch, channels, height, width)`. "3 channels" means
R, G and B.

### 3.3 `model.py`: the network

`ResidualUpscaler(scale=2, channels=16, depth=3)`:

1. `base = bicubic(lr)`: PyTorch's bicubic, `a = -0.75`, `align_corners=False`.
   The HLSL shader must reproduce this exactly (spelled out in
   `PACK_FORMAT.md`).
2. `depth` **3x3 convolutions** run at LR resolution. A convolution computes
   each output pixel as a weighted sum of a 3x3 neighbourhood across all
   input channels. The weights are what training learns. **Channels** here
   are feature maps: 16 channels means 16 numbers per pixel, not 16 colours.
   **ReLU** (`max(x, 0)`) between layers makes the network non-linear.
3. The last conv outputs `3 * 2 * 2 = 12` channels per LR pixel. **Pixel
   shuffle** rearranges those 12 numbers into a 2x2 block of RGB output
   pixels. That is how the network "upscales" while doing all its work at
   the cheap low resolution.
4. `output = base + residual`.

**1.5x (720p -> 1080p, DECISIONS #1, #55):** `ResidualUpscaler(1.5, 32, 3)`.
1.5 = 3/2, so each 2x2 block of LR pixels becomes one 3x3 block of HR
pixels. **Pixel unshuffle** (the reverse of pixel shuffle) first stacks
each 2x2 block into 12 channels, the convs run at a quarter of the LR
pixels, and the last conv's 27 channels are shuffled into a 3x3 block. It
beat "bicubic to 1080p then correct" and "2x then downscale" on quality and
cost (`scale_study.py`). Recommended training command:
`train --data ../data/polyhaven-1.5x --channels 32 --lr-crop 48 --learning-rate 5e-4`.

Design details that matter later:

- The **last conv starts at zero**, so an untrained model is exactly bicubic
  (a test checks this). The network starts from a safe baseline and can
  only learn corrections.
- **Replicate padding:** at the image border, the 3x3 window reads the
  nearest edge pixel. In HLSL that's just clamping coordinates, so it's
  easy to match.
- `macs_per_lr_pixel()` counts the multiply-accumulates (MACs) per input
  pixel: `9 * in * out` summed over the convs. Cost grows with
  `channels²`, which is why width is expensive.

### 3.4 `metrics.py`: PSNR

`psnr(pred, target, border)` returns `10 * log10(1 / MSE)` in dB, where MSE is
the mean squared pixel error, for images in `[0, 1]`. Higher is better. About
+0.5 dB is visible on edges. A few border pixels are ignored because the
edges of an image are always handled worse. PSNR is a crude proxy, so always
look at the images too.

### 3.5 `train.py`: the training loop

`python -m xrender_train.train [--channels 16 --depth 3 --steps 2000 ...]`.
Every field of `TrainConfig` is a command-line flag.

One step:

1. Take a batch of 32 LR/HR crop pairs from the training pool.
2. `loss = L1(model(lr), hr)`, the mean absolute error. L1 keeps edges
   sharper than squared error (L2), which averages them into blur.
3. Backpropagate, then take one **Adam** optimizer step. The learning rate
   follows a **cosine schedule**: it starts high and decays smoothly to zero
   by the last step.
4. Every `log_every` steps, evaluate PSNR on a separate validation set (a
   different seed range, never trained on): bicubic vs model.

It ends with a `RESULT` line (bicubic dB, model dB, gain), and the exit code
is non-zero if the model didn't beat bicubic. `--save` writes the PyTorch
weights; `--export DIR` writes a model pack.

`--data ../data/sekiro` trains on **real** captured pairs instead (section
3.9). Validation then uses whole held-out scenes, and the run ends with the
gate report from `gate.py` (section 3.10).

`--degrade MIX` (with `--data`, #77) ignores the scenes' `lr.png`: each
sample's LR is made from its HR crop by a degradation drawn from the mix,
then rounded to 8 bits like a real frame. Validation scores every
degradation in the mix, and the run prints one gate report each. On the
Poly Haven 1.5x scenes (32x3, 6000 steps, lr 5e-4, `--lr-crop 64`):
`--degrade point` gains +0.77 dB on point-sampled LR, and an even mix of
all four gains -0.00 (point) to +1.04 dB (blur-area).

It always trains in **fp32** (32-bit floats). GTX 16xx cards have known fp16
problems in PyTorch training.

### 3.6 `export.py`: writing a model pack

`export_pack(model, out_dir, name, game)` writes `manifest.json` +
`weights.bin`, the format the runtime will load (spec: `PACK_FORMAT.md`).

- Weights are stored as **fp16** (16-bit floats): half the size, and Turing
  GPUs compute fp16 at double rate. The export fails if a value overflows
  fp16.
- Each tensor starts on a 16-byte boundary, so GPU buffer reads stay aligned.
- The manifest records each layer's shape, activation and `{offset, count}`
  into the weights file, plus the sha256 of the weights file.
- `fixture_model()` builds a tiny model with formula-generated weights. Its
  pack is committed as the cross-language test fixture (section 4.2). It is
  not a trained model, so the "never commit packs" rule doesn't apply.

### 3.7 `budget.py`: the compute budget report (#6)

`python -m xrender_train.budget` answers whether a model is cheap enough. For
each model size (`16x3` means 16 channels, depth 3) it prints:

- MACs per LR pixel, and GMAC (billions of MACs) per 720p frame.
- The median PyTorch forward time in fp32, plus fp16 on CUDA. A bicubic-only
  row shows the baseline cost.
- TMAC/s, the achieved throughput. The 1660 Ti's fp32 peak is about
  2.7 TMAC/s, so this shows how far PyTorch is from the hardware limit.

Treat these times as an **upper bound** for the final shaders: PyTorch runs
one GPU kernel per layer and writes every intermediate result to VRAM, which
a fused HLSL shader can avoid. The target is 2-4 ms per frame.

### 3.8 `gpu_check.py`

It prints the Python, torch and CUDA versions and the GPU name, compute
capability and VRAM, then runs a real fp32 matrix multiply on the GPU. That
catches the "no kernel image" error a wheel gives when it wasn't built for
your GPU. Exit code 0 means CUDA works. **Compute capability** 7.5 is Turing,
the GTX 16xx/RTX 20xx generation.

### 3.9 `pairs.py`: real paired frames on disk (#9)

One folder per scene: `lr.png` (the game rendered at 960x540), `hr.png` (the
same view at 1920x1080) and `scene.json` (sizes, settings, notes). The format
is in `DATASET.md`.

- Unlike synthetic data, LR is a real render, not computed from HR, so it has
  the game's own aliasing.
- `check_alignment` box-downscales HR and compares it with LR at shifts of up
  to 2 pixels. If the best match isn't at (0, 0), the camera moved between the
  shots and the scene is skipped.
- `split_scenes` holds out whole scenes for validation, so no validation view
  is ever trained on.
- Images stay in memory as uint8 and become floats only for each batch's
  crops (4x less RAM).

### 3.10 `gate.py`: the go/no-go report (#9)

It scores the model and bicubic against the real HR image on every
validation scene and prints a Markdown table (per-scene PSNR, gain, mean, and
how many scenes the model wins). `python -m xrender_train.gate --weights
runs/m.pt` re-scores a saved model; use the same `--seed` as training so the
split matches. Each table also has an **FSR 1** column (section 3.13).

`--degrade all` (#79) remakes LR from `hr.png` with each degradation in
`degrade.py` and prints a summary row per degradation, then the per-scene
tables. **The gate rule:** the model's mean may trail bicubic by at most
`MAX_LOSS_DB` (0.1 dB) on every degradation, and `gate` exits 1 if not. We
don't know exactly how each game's frames are degraded, so a model must not
make any likely kind look worse than bicubic. The area-trained 1.5x pack
fails it: +1.98 dB on area, -5.73 on point, -2.73 on bilinear.
`train --degrade` ends with this gate over all four degradations.

### 3.11 `capture.py`: taking the pairs (Windows, #7)

A session tool: start it once, stay in the game, press F9 for the LR shot
and F9 again for the HR shot. It checks the pair with `save_pair` (sizes plus
`check_alignment`) and writes a scene folder via `pairs.write_scene`. The
steps for the user are in `DATASET.md`.

- **Testable core:** `run_session` takes plain `wait_key`, `grab` and `beep`
  functions, so the state machine (LR -> HR -> save, retry on failure, F10
  reset, Ctrl+C) is tested on Linux with fakes. Only `WindowsGrabber` and
  `Hotkeys` touch Windows.
- **Screenshots:** DXGI Desktop Duplication through `dxcam`, which copies the
  finished desktop image on the GPU. `WindowsGrabber` finds the game window
  (an exact title match beats a substring one, because a terminal's title can
  contain `..\data\sekiro`), waits until it is restored at the expected size,
  and cuts out its client area (the part inside the borders).
- **A new dxcam camera for every shot.** dxcam checks the region against the
  display mode it saw at creation, before grabbing. After the game switches
  to a larger fullscreen mode, an old camera rejects every grab and never
  notices the change (#40).
- **Keys:** F9/F10 are read by polling `GetAsyncKeyState`, not with
  `RegisterHotKey`, because games can switch global hotkeys off while they are
  in front. If the game runs as administrator, the tool must too: Windows
  hides input aimed at elevated windows from normal programs.
- **DPI:** `_set_dpi_aware` runs before dxcam is imported. Otherwise, at 125%
  display scaling, Windows reports scaled sizes (1536x864 instead of
  1920x1080) and the region would be wrong.

### 3.12 `edges.py`: how hard the edges are (#75)

`python -m xrender_train.edges [--data DIR]` measures **edge steepness**,
the same measure as the runtime's `--probe`, so the game's numbers and the
training data's compare directly. At each strong edge (luma rises by at
least 0.2 over 3 pixels), it takes the steepest 1-pixel step divided by
that 3-pixel rise, into a 20-bin histogram. **Anti-aliasing** (AA) smooths
the jagged edges a renderer draws; this measure shows how much was done.
On rendered shapes: no AA gives a median of 0.97 (87% hard steps), 4x
supersampling 0.70 (7.5%), a post-process blur like FXAA or TAA 0.48 (0%).
The Poly Haven set reads 0.66 (8.5%): photos have no perfectly sharp
edges. Must match `shaders/edge_probe.hlsl` exactly (luma weights,
threshold, peak rule, bins); the tests in both languages use the same
cases.

### 3.13 `fsr.py`: AMD FSR 1, the second baseline (#81)

FSR 1 is the free upscaler many games ship. It is two passes. **EASU**
reads 12 LR pixels around each output pixel, estimates the edge direction
from luma, and filters with a Lanczos-like kernel stretched along the edge,
clamped to the 4 nearest LR pixels so it can't ring (overshoot halos).
**RCAS** then sharpens with a 5-pixel cross, as much as it can without
clipping. `fsr1(lr, scale, sharpness)` runs both; `sharpness=None` skips
RCAS.

It is a port of the 32-bit path of AMD's `ffx_fsr1.h` (MIT; the notice is
in the file), including its bit-trick reciprocals such as `rcp_lo`, so
flat areas behave as on the GPU. Tests check flat images stay flat, no
ringing past the 4 nearest pixels, a smooth ramp is followed, and a
diagonal edge comes out closer to the truth than bilinear. Nothing yet
compares it with the real shader; that comes if FSR 1 goes into the runtime.

The gate scores **EASU only**: RCAS lowers PSNR on every degradation but
the blurred one (1.5x Poly Haven: point -3.6 dB, area -0.6). Numbers on 8
validation scenes, 1.5x:

| LR | Bicubic | FSR 1 | 32x3, area-trained | 32x3, even mix |
|---|---|---|---|---|
| area | 33.77 dB | 33.44 dB | 35.76 dB | 34.73 dB |
| point | 33.01 dB | 33.11 dB | 27.28 dB | 33.13 dB |
| bilinear | 35.03 dB | 34.52 dB | 32.30 dB | 34.99 dB |
| blur-area | 32.40 dB | 32.14 dB | 33.58 dB | 33.58 dB |

### 3.14 `render.py`: rendered pairs with hard edges (#86)

Sekiro without anti-aliasing measures 0.78 / 31% hard steps (#75); photo
textures stay near 0.66-0.70 / under 20% however they are downscaled.
`render.py` draws one random 2D scene (rectangles, discs, triangles, thin
lines, fences) filled with the training scenes' textures, **twice**: at LR
size with one sample per pixel (no AA: hard 1-pixel steps, thin lines break
up) and at HR size, either the same way (`--shapes-ssaa 1`) or with 4x4
samples per pixel (`--shapes-ssaa 4`, smooth edges). Textures are
prefiltered when shrunk, like mipmaps. LR is a render, not a downscale of
HR, like a game at two resolutions. `train --shapes SHARE` takes that share
of each batch from rendered pairs (textures from train scenes only) and
adds a "rendered shapes" row to the gate (textures from validation scenes).
`python -m xrender_train.render --data DIR [--out DIR]` prints the rendered
LR's edge numbers (0.96 / 65%) and can write pairs to look at.

## 4. Model packs in Rust (`crates/pack`)

### 4.1 `xrender_pack::Pack`

`Pack::load_dir(dir)` (or `Pack::parse(json, bytes)`) returns a pack that has
been **fully validated**, so any `Pack` value you hold is safe to upload to
the GPU. Validation:

- The JSON has no unknown fields (`serde(deny_unknown_fields)`), and
  `format`/`format_version` match. Unknown versions are rejected rather than
  guessed.
- The architecture, padding and bicubic settings are the ones the runtime
  implements.
- The weights file size and sha256 match the manifest.
- Every tensor has the right element count for its shape, a 16-byte-aligned
  offset, and lies inside the file. The arithmetic is overflow-checked, so a
  malicious manifest can't wrap around.
- The layer chain is consistent: each layer's `in_channels` equals the
  previous layer's `out`, the last layer outputs `3*S*S`, and its activation
  is `none`.
- No two tensors overlap, `weights.file` must be a plain file name (no `../`
  escape), and file sizes are capped before reading.

These packs will eventually be downloaded from a server (M4), which is why
the parser treats them as untrusted input.

`tensor_bytes` gives the raw fp16 bytes (what the runtime uploads), and
`tensor_f32` decodes them for tests and tools. `f16_to_f32` is a hand-written
IEEE half-to-float conversion, so there is no extra dependency.

### 4.2 The Python ↔ Rust conformance loop

Python writes packs and Rust reads them, so the two must not drift apart.
Two tests together catch any drift:

1. `training/tests/test_export.py` re-exports `fixture_model()` and requires
   the result to match `crates/pack/tests/fixtures/tiny/` **byte for byte**.
   If the exporter changes, this fails until the fixture is regenerated.
2. `crates/pack/tests/conformance.rs` loads that fixture, recomputes every
   weight from the same formula, and checks the values. It then tampers with
   the fixture in a dozen ways (a flipped byte, a bad offset, overlapping
   tensors, an unknown field, a `../` path) and checks that each one is
   rejected with the right error.

When the format changes, update `export.py`, `crates/pack`, the fixture and
`PACK_FORMAT.md` in the same commit.

## 5. Rust workspace

| Crate | Package | What it is |
|---|---|---|
| `crates/pack` | `xrender-pack` | The pack reader (above). Shared by the runtime and the registry. |
| `crates/gpu` | `xrender-gpu` | D3D11/DXGI/capture wrappers (section 5.1). The only crate with `unsafe`. |
| `crates/runtime` | `xrender-runtime` | The player-side process. Today: capture -> bicubic upscale -> present. |
| `crates/registry` | `xrender-registry` | The pack server. Placeholder. |

Rules the build enforces:

- **`unsafe` only in `crates/gpu`.** Every other crate has
  `#![forbid(unsafe_code)]`. In `gpu`, every `unsafe` block needs a
  `// SAFETY:` comment (`clippy::undocumented_unsafe_blocks = deny`).
  Talking to Direct3D means calling COM APIs, which is unavoidably unsafe,
  so the unsafe code is kept in one small, reviewable place.
- **Windows-only code is behind `#[cfg(windows)]`.** `xrender-gpu` compiles
  to nothing on other platforms. On Linux the runtime's `main` prints
  "Windows only" and exits 1. Windows-only dependencies go under
  `[target.'cfg(windows)'.dependencies]`. This keeps `cargo check
  --workspace` working on Linux.
- The toolchain is pinned in `rust-toolchain.toml` (1.96.0, with rustfmt and
  clippy). rustup installs it automatically inside the repo.
- Warnings are errors in clippy (`-D warnings`).

### 5.1 The capture -> upscale -> present loop (#10-#13)

`cargo run -p xrender-runtime -- --window "Untitled - Notepad" --seconds 10`
finds a window by its exact title, captures it, upscales it (bicubic) to
the size of a **click-through overlay** covering that window's monitor, and
shows it there. `--windowed` shows it in a window with a title bar instead,
at the captured size times `--scale` (default 1.5). Both are always on top,
click-through and never take focus; at start XRender brings the captured
window to the front so the game has the keyboard (#68; if Windows refuses,
it prints "click the game"). A thin **green frame** around the image shows that XRender is
running (#49); `--no-border` hides it. Once a second it prints frames per second, the CPU time of upscale +
Present, the upscale pass's GPU time and VRAM use (#15), and the added
latency (below). Stop it with Ctrl+C or
`--seconds`; hotkeys come with #17.

**Game away** (#96, #115): the overlay is topmost and covers the whole
monitor. When the game was minimized it kept showing the last frame,
frozen; when the player Alt+Tabbed to another window in borderless mode it
stayed in front of that window. Now the game is "away" while it is
minimized or while a window of another process has the keyboard
(`game_away` in `spike.rs`; the game's own popups count as the game, and
the moment of a switch with no foreground window changes nothing). While
away, the overlay is hidden (`OutputWindow::set_visible`), the cursor is
let go, nothing is presented, and the loop keeps pulling frames so WGC's
queue can't stall. When the game is back the overlay stays hidden until
the first new frame is shown, so it never shows a stale picture, and
`forget_previous` makes sure frame generation doesn't mix a frame from
before the gap with one after (it also drops a held-back frame). After one
restore in Sekiro WGC sent no frames at all, so with none for 1 s the
capture is restarted (a new session, once a second until frames come).
That was not enough: fresh sessions on the same device stayed empty for
minutes while a new XRender process captured the game at once. So with
still no frame 3 s after the game came back, `run` returns
`Outcome::Rebuild` (after printing the summary so far and whether
`Gpu::removed_reason` reports the device as removed) and `main` starts the
run again: new device, capture, window and presenter. At most 20 rebuilds
per run. The log says `game away (...)`, `game back`, `capture restarted`
and `first frame ... overlay shown`. `--windowed` is a normal window, so
only minimizing counts there, and it stays visible.

**Console and log file** (`runtime/src/log.rs`, `gpu::QuickEditOff`, #98):
`--log FILE` writes every line the runtime prints to FILE as well (UTF-8,
flushed line by line), so the end summary and the `soak:` verdict survive
Ctrl+C. Use it instead of `| Tee-Object`: PowerShell's Ctrl+C stops
Tee-Object too, and the standard `println!` then panics on the closed pipe.
The crate's `println!`/`eprintln!` are its own macros (main.rs) that call
`log::line`, so call sites stay plain and a broken console never stops the
loop. While running, the runtime turns the console's QuickEdit off: in
QuickEdit a click starts a text selection, which pauses any program at its
next printed line (the overlay froze that way on 2026-12-17); the old mode
comes back on exit.

**Event log** (`runtime/src/watch.rs`, #72): each line starts with the
seconds since start (`[  12.345 s]`), and so does the stats line. Unusual
events get their own line: a **frame gap** (no new game frame for 100 ms or
more, with the new frame's age: how long after WGC's timestamp it reached
us), a **loop stall** (one pass of the loop took 100 ms or more, split into
messages / wait / capture / upscale+Present), a **latency spike** (100 ms
or more added), every change of the window with the **keyboard** (marked
the game, NOT the game, or XRender itself, with process id, title and
class), and changes to the **game window** (client size, minimized,
visible, or another window taking its title). So a freeze reads as: a gap
with no stall means the game sent no frames; a stall names our slow step.
The checks are a few user32 calls per pass and allocate only when they log.

**Edge probe** (`--probe`, `probe.rs`, `shaders/edge_probe.hlsl`, #75):
a compute pass adds each frame's edge-steepness histogram (section 3.12)
into a 20-number GPU buffer. Once a second the buffer is copied to a
staging buffer (one the CPU can read) and cleared, and the copy is read
when the GPU has finished it, without waiting. Only the 20 counts reach
the CPU: no pixels are copied or saved. It prints the median steepness and
the share of hard steps each second and for the whole run.

**Side-by-side view** (`--pack DIR --compare` or `--fsr --compare`,
`compare.rs`, #83): the left half of the output is bicubic, the right
half the model (or FSR 1, #122), from the
same frame, with a 2-pixel white line between them. The model writes the
whole back buffer as usual; bicubic writes a second output-sized texture
(made once) and a `CopySubresourceRegion` puts its left half over the
model's. No shader changes. The "upscale GPU" readout then includes the
extra bicubic pass and copy. Frames that fall back to bicubic (size
doesn't fit the model) are shown whole, with no line.
**Cursor in overlay mode** (`cursor.rs`, `shaders/cursor.hlsl`, #85): the
overlay shows the game larger than its window (1280x720 drawn as
1920x1080), so Windows' cursor does not sit on what it clicks. While the
game has the keyboard, `CursorLock` keeps the real cursor inside the game's
client area (`ClipCursor`) and hides Windows' cursor (Magnification API);
each pass reads the real cursor (`SystemCursor`), and the presenter draws
its shape at the scaled position (`scaled_position`), which is where the
click lands. The shape is converted from the Windows cursor bitmap only
when it changes, into buffers allocated once; the shader blends it with the
bicubic value under it (a compute shader can't read the back buffer). When
the game hides the cursor (mouse-look), nothing is drawn. Alt+Tab or
another focused window lets the cursor go. Ctrl+C now ends the loop instead
of the process (`catch_ctrl_c`), so the cursor is always given back and the
summary prints. `--no-cursor` turns it off; `--windowed` never does this.

The pieces, all in `crates/gpu`:

- **`Gpu`** (`device.rs`): the D3D11 device (creates GPU resources) and its
  immediate context (records GPU work). Debug builds ask for the **D3D debug
  layer**, which checks every call and lists leaked objects when the `Gpu`
  is dropped (in the debugger output, e.g. Sysinternals DebugView). The layer
  is the optional Windows feature *Graphics Tools*; without it we fall back
  to a normal device.
- **`TargetWindow` + `WindowCapture`** (`capture.rs`): Windows Graphics
  Capture. The OS hands us each new frame of the window as a texture (an
  image in GPU memory), with no CPU copy and nothing injected into the game.
  `latest_frame` drains the queue and keeps only the newest frame. WGC
  reuses its textures once a frame is handed back, so the frame's **client
  area** (the game image, without title bar and borders in windowed mode) is
  copied on the GPU into a `CapturedFrame` texture we own. That texture is
  created on the first frame and recreated only when the client area
  changes size, so the per-frame path creates no GPU resources (#11). While
  a window resizes, WGC can send a frame or two that lag behind the new size;
  up to 10 such frames in a row are skipped so each resize recreates the
  texture once. The crop math (`copy_box`) has unit tests. When the window
  changes size, WGC's frame pool is recreated too. WGC's `FrameArrived`
  sets an event, so the loop can sleep until a frame comes
  (`wait_for_frame`) instead of polling.
- **`ScreenCapture`** (`duplication.rs`, #102, opt-in with `--capture
  screen`; WGC is the default): DXGI Desktop Duplication of the monitor the game is
  on, cropped to the game's client area (`screen_box`, unit tests), so
  there is no WGC border on Windows 10. Our overlay hides itself from
  screen captures (`SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`,
  Windows 10 2004+) before it first shows, or we would capture our own
  output. It must be made opaque first (`SetLayeredWindowAttributes`):
  before that a layered window has no surface and the call fails with
  0x80070008, "not enough memory" (`overlay_hidden_from_capture`, ignored
  test: it opens a full-screen window). A capture thread polls `AcquireNextFrame` with a zero timeout
  and a 1 ms sleep: waiting inside it holds the device's lock, and the
  render thread's calls stalled ~20 ms each (`live_screen_capture`,
  ignored test, vs 0.04 ms without capture; with polling the slowest was
  1.6 ms). The device is multithread-protected so both threads can use
  the immediate context; the capture thread only copies. Each new image's
  crop goes into a texture of the thread's own, then `latest_frame`
  copies it into the `CapturedFrame`, under one mutex. `LastPresentTime`
  (QPC) is the timestamp. Frames are skipped while the game is minimized;
  `DXGI_ERROR_ACCESS_LOST` (mode change, fullscreen switch, UAC) makes a
  new duplication. Needs the monitor on our GPU and an 8-bit desktop;
  otherwise `last_error` says why and the runtime suggests `--capture
  window`. `Capture` wraps both captures for the render loop.
- **`OutputWindow`** (`window.rs`): our window and a non-blocking message
  pump. `OutputWindow::overlay` makes a borderless window over the whole
  monitor, always on top, that **mouse clicks pass through**
  (`WS_EX_LAYERED | WS_EX_TRANSPARENT`) and that never takes focus
  (`WS_EX_NOACTIVATE`), so the game underneath keeps the mouse and keyboard.
  It needs the game in windowed or borderless mode: exclusive fullscreen
  minimizes when anything else is on top.
- **`Presenter`** (`present.rs`): a flip-model swap chain, the small set of
  images our window shows in turn. Its buffers are the window's size and
  RGBA (compute shaders can write RGBA on every D3D11 GPU). Each frame is
  upscaled into the back buffer (below) and presented with vsync. Frames of
  any size work without recreating anything. Flip-model Present only queues the frame, so the printed CPU time
  is not GPU cost (GPU timestamps are #15).
  - **Frame pacing:** the swap chain is *waitable* with a maximum frame
    latency of 1. The loop waits until there is room for one frame
    (`wait_for_slot`), then takes the newest captured frame and presents
    it. So at most one frame waits for the screen, and it is the freshest.
    With the repeat check (below), `wait_for_slot_or_frame` also wakes
    when a frame arrives, so the frame is pulled and its check started
    before the slot opens.
  - **Added latency** (`displayed_latency`): WGC stamps each frame with the
    vblank (screen refresh) at which DWM, the desktop compositor, shows the
    game frame. DXGI's frame statistics say at which vblank our copy was
    shown. The difference is what XRender adds. Measured with Notepad at
    60 Hz: windowed 33 ms (2 refreshes); overlay 16.5 ms or 33 ms
    (1 or 2 refreshes) depending on the run, likely whether Windows lets
    the full-screen overlay skip composition.
  - **Green border** (#49): after the upscale, `ClearView` paints four thin
    rectangles along the back buffer's edges, 6 pixels deep. The back-buffer
    views are made once, so nothing is created per frame.
- **`Upscaler`** (`upscale.rs`, `shaders/bicubic.hlsl`, #13): a compute
  shader, one GPU thread per output pixel, that reads the captured frame and
  writes the bicubic upscale into the back buffer. It is the same bicubic
  as training's baseline (PyTorch, a = -0.75, half-pixel centres, clamped
  edges), at any ratio (1.5x for 720p -> 1080p). `build.rs` compiles the
  shader with FXC (Shader Model 5.0, the newest D3D11 runs) and the crate
  embeds the bytecode, so a shader error fails the build. Tests run it on
  WARP (Windows' software GPU, so CI needs no graphics card) and compare
  with PyTorch's output to within 1/255, plus a colour-order check (the
  capture is BGRA, the output RGBA). On Notepad: steady 60 fps,
  upscale + Present CPU time about 0.2 ms.
- **`Fsr`** (`fsr.rs`, `shaders/fsr_easu.hlsl`, `fsr_rcas.hlsl`,
  `fsr_common.hlsli`, `--fsr`, #122): AMD's FSR 1 (MIT), the 32-bit path of
  `ffx_fsr1.h`, line for line with the Python port of section 3.13. **EASU**
  upscales along the edges into an output-sized half-float texture (made
  once per output size); **RCAS** sharpens that into the back buffer,
  `--sharpness` stops (0 strongest, default 0.2, `off` = a plain copy:
  RCAS at strength 0 still scales by 0.997 because of AMD's fast
  reciprocal). Used instead of bicubic, and as the model's fallback with
  `--pack`; `--compare` shows bicubic left, FSR right. Golden tests on WARP
  match `fsr.py` to within 1/255. GTX 1660 Ti, 1280x720 -> 1920x1080: both
  passes **0.40 ms** (bicubic 0.21 ms; the 32x3 model about 4 ms alone, and
  in MHW its readout was about 12 ms against 1 ms, 60 fps down to 45).
- **`GpuTimer`** (`timing.rs`, #15): the CPU only queues GPU work, so the
  GPU time of a pass is measured with D3D11 **timestamp queries** (the GPU
  writes its own clock before and after the pass). A *disjoint* query says
  the clock's frequency and drops samples where it jumped. Results arrive a
  frame or two late, so 4 sets of queries are kept in flight and read
  without stalling. The runtime prints the upscale pass's GPU time each
  second, plus **VRAM** used by XRender against the budget Windows gives it
  (`Gpu::vram`, DXGI `QueryVideoMemoryInfo`). Notepad, 1422x676 -> 1920x1080
  on the GTX 1660 Ti: bicubic pass **0.62 ms** GPU on average (eager
  PyTorch: 6.6 ms), 31 MB VRAM of a 5.2 GB budget. The timestamps measure
  wall time on the GPU, so other programs' GPU work in between (the game,
  the desktop compositor) is counted too: under load it overstates the
  pass's cost (#67); `bench_passes` below is the real cost.

- **`Network`** (`network.rs`, `shaders/conv.hlsl`, `shaders/compose.hlsl`,
  #14): the trained model from a pack (`--pack DIR`). Each conv layer is one
  compute dispatch; the first reads the captured frame with pixel unshuffle
  (for 1.5x, each 2x2 block as 12 channels), the others read the previous
  layer's output from a GPU buffer (two buffers, used in turn). `compose`
  then writes `clamp(bicubic + pixel-shuffled residual, 0, 1)` into the
  back buffer. Each conv thread computes 16 output channels for 2x2
  positions, from an 18x18 input tile its 8x8 group shares in on-chip
  memory (4 input channels at a time); the weights are reordered at load so
  those 16 channels' weights are four float4 loads, each used for all 4
  positions. `conv_common.hlsli` holds the layer constants and input
  reads. The presenter uses the network whenever the output
  size is exactly the frame size times the model's scale (1280x720 ->
  1920x1080 for 1.5x), else bicubic. `bicubic_common.hlsli` holds the
  bicubic shared by both shaders. **Golden test** (WARP):
  `python -m xrender_train.golden` writes 2x and 1.5x packs with an input
  image and PyTorch's output (`crates/gpu/tests/golden`); the GPU matches
  within 1/255. **Speed** (#67): `cargo test --release -p xrender-gpu
  bench_passes -- --ignored --nocapture` times each pass on the real GPU
  (1280x720 -> 1920x1080, a local pack, after a 3 s warm-up so the GPU is at
  full clock). Block 32x3: 4.1 ms on the 1660 Ti (was 12.3), at the top of
  the 2-4 ms budget. Constant-buffer weights were tried and were slower;
  unrolling much more (32 channels per thread, 8 input channels per wait)
  takes FXC over 10 minutes.

- **Frame generation, step 1** (`framegen.rs`, `shaders/blend.hlsl`,
  `runtime/src/pacing.rs`, #61): `--framegen`. When the game runs well
  below the monitor's refresh (on average its frames 1.5 refreshes or more
  apart for about a second; it stops only below 1.3, so it doesn't toggle; e.g.
  capped at 30 fps on 60 Hz), each new game frame is shown one refresh
  late, and the refresh before it shows a frame between it and the previous
  one (**interpolation**: costs one refresh of latency, never guesses).
  The upscaler writes into a two-frame history (`FrameHistory`, two
  output-sized textures) instead of the back buffer; a real frame is then a
  copy, a generated one a blend of the two (step 1: a plain 50/50 mix, which
  ghosts on motion, to prove the timing; motion-compensated frames come in
  later steps). So the model runs on real frames only. `Cadence` takes the
  game's frame interval as the median of the last 16 gaps between WGC
  timestamps; `refresh_period` asks DWM for the refresh. A gap of more
  than three intervals (a pause) drops the older frame, so nothing stale is
  mixed in. Only real frames go into the added-latency readout; the stats
  line adds game fps and the share of generated frames. Tests: the mix and
  copy on WARP, and the cadence/decision logic (plain Rust).

- **Frame generation, step 3: frames that follow the motion** (`motion.rs`,
  `shaders/fg_*.hlsl`, #61): `--framegen` now makes the in-between frame
  from the motion between the two frames; `--framegen-mix` keeps step 1's
  50/50 mix to compare. It is the `global_full` prototype of section 3.15
  (`framegen.py`, measured there: +3.8 dB over plain block matching, +14 dB
  on fast pans) ported to compute shaders with the same settings:
  grey copies at full size and 1/2..1/16 (`fg_luma`, `fg_down`; made once
  per frame and kept while it is in the history); one camera motion scored
  by the whole image on 1/16 (radius 6 = 96 px at full size) and refined on
  1/8 and 1/4 (`fg_global` sums one candidate per group, `fg_pick` keeps the
  lowest); symmetric block matching per 8x8 block (`fg_search`) at 1/4 size
  +-8 plus +-2 around the camera guess, then +-1 at 1/2 and full size, then
  quarter-pixel steps with a parabola, each level followed by a 3x3 vector
  median (`fg_median`); then `fg_warp` mixes frame 0 at p - v and frame 1
  at p + v, so there are no holes. Below 128x128 px it falls back to the
  mix. The search spreads (candidate, block row) pairs over the group's 64
  threads, and reads pixels directly for whole-pixel motions; `[loop]`
  keeps FXC from unrolling. GPU time on the 1660 Ti (`cargo test -p
  xrender-gpu --release bench_motion -- --ignored --nocapture`): **1.46 ms
  at 1280x720, 3.1 ms at 1920x1080** (median; grey copies 0.15, camera
  0.13, 1/4 search 1.1, 1/2 0.15, full 0.55, quarter steps 1.0 ms at
  1080p). One search shader sized for all levels took 7.7 ms: its 11 KB of
  shared memory per group let few groups run at once, so the +-1 and
  quarter-step levels use a variant with room for 5x5 candidates only
  (`fg_search_narrow`, vs `fg_search_wide` for 1/4 size).
  **Half-size search** (#112): outputs 1600 px wide or more search on a
  half-size grey copy (`fg_luma` averages 2x2 pixels, `mul` = 2), and
  `fg_warp` looks the vectors up at p / 2 and doubles them; the in-between
  frame is still made at full size. 1920x1080: **1.00 ms** (was 3.13 ms;
  `bench_motion`), so blocks are 16x16 output pixels and the finest step
  half an output pixel. 1280x720 is unchanged (1.45 ms). The bicubic pass
  at 1080p costs 0.21 ms (`bench_bicubic`). Test: the pan at twice the
  size, searched at half size, still lands the in-between frame.
  **Still pixels** (#110): a HUD shares its 8x8 blocks with the world
  behind it, so the block vector dragged it along with a pan and it
  flickered between the real frames. `fg_warp` now keeps a pixel where it
  is when it is the same in both frames (summed RGB difference under
  6/255) and at least 3 of its 8 neighbours are too (so a moving pixel
  that matches by chance doesn't become a lone dot). A moving pixel whose
  sample in one frame lands on such a still pixel uses only the other
  frame's sample, because the HUD is in front of the world there. Cost:
  1920x1080 1.09 ms (was 1.01), 1280x720 1.50 ms (was 1.47;
  `bench_motion`). Test: a text-like still HUD on the 120 x 32 px pan.
  Before, 2840 of its 3200 pixels came out wrong; now none do, and the
  world away from it is over 40 dB. Still open: the world showing through
  the gaps in dense text, since the HUD pulls those blocks' vectors to 0.
  **Sharp sampling** (#110): motion rarely lands on whole pixels, and the
  bilinear filter blurs what it reads between them. Real frames aren't
  blurred, so in a camera move fine texture switched between sharp and
  soft on every refresh. `sharp_at` in `fg_warp` reads with a bicubic
  filter (strength -1, 9 reads), clamped to the 2x2 pixels around the
  spot so hard edges get no halos. With exact motion on 20 Poly Haven
  textures it keeps 57% of the finest detail (bilinear 32%) and is 1.1 dB
  closer to the true frame. Cost: 1920x1080 1.36 ms (was 1.08), 1280x720
  1.63 ms (was 1.49; `bench_motion`). Test: a fine pattern moved by half
  pixels keeps its detail (62% before, 107% now).
  Tests on WARP: a 120 x 32 px pan (past the 1/4-size window, so only the
  camera guess finds it) gives the right vectors on 95% of inner blocks and
  a middle frame over 40 dB and 15 dB above the mix; still frames give zero
  vectors.
  At start the runtime prints a tip to turn off the game's motion blur
  (`MOTION_BLUR_HINT` in `spike.rs`): blurred edges are hard to match, so
  in-between frames come out smeared. XRender never changes game settings,
  so it only asks.

- **Repeated captures** (`repeat.rs`, `shaders/fg_repeat.hlsl`, #61): with
  frame generation on, each captured frame is compared with the previous
  one on a grid of every 4th pixel; an exact repeat is skipped (not
  counted by `Cadence`, not shown; the slot waits for the next new frame).
  Monster Hunter World capped at 30 fps reached the capture as 60 updates a
  second, so the cadence said 60 fps and nothing was generated. The check
  is asynchronous: `submit` queues it as the frame arrives (up to 4 in
  flight, each with its own readback buffer) and `next` returns the
  answers in order, waiting only when a slot opens before the GPU got to
  it. A sync readback had waited 2.5 ms on average, max 55 ms. A repeat
  pulled after a new frame that was not shown yet replaces it in the
  capture texture with the same picture, so the loop gives it back the new
  frame's timestamp (`restamp`). The stats line shows `repeats N
  (check ...)` with the CPU wait, and the summary the totals.

- **Memory soak check** (`runtime/src/soak.rs`, `gpu::process_memory`,
  #20): once a second the runtime reads its private RAM
  (`GetProcessMemoryInfo`, "private bytes") and its VRAM use; the stats
  line shows both. The first minute is skipped (buffers, shaders and the
  driver settle there); the median of minute 2 is the baseline and the
  median of the last minute is compared with it. Growth over
  `max(4 MB, 2%)` fails, since a 100-byte-per-frame leak adds about 20 MB an
  hour at 60 fps. Medians, so one busy second doesn't decide it. The run
  ends with a `soak:` line; `--soak` makes the runtime exit with code 3 on
  growth. Fixed-size arrays, so the check itself allocates nothing per
  frame. Runs shorter than 3 minutes get no verdict.


The `windows` crate's COM types release themselves on drop, so they are the
RAII wrappers CLAUDE.md asks for. `runtime/src/spike.rs` is safe code only.
Not done yet: the network in fp16 (#14, #67).

### 5.2 The settings app (`apps/gui`, #24)

A small Tauri window (a Rust program whose page is HTML, shown by Windows'
own WebView2) that does what the command line does. The page is plain HTML,
CSS and JavaScript in `ui/`, built into the exe: no npm, no dev server.

The runtime stays a separate process. The two meet in three places:

- **Start** (`app.rs`): runs `xrender-runtime.exe` from the app's own folder
  with the arguments `settings.rs` makes. Its output goes to
  `%LOCALAPPDATA%\io.github.mateosxhukellari.xrender\run.log`, next to
  `settings.json`. A file and not a pipe: a pipe breaks when the app closes,
  and the runtime must outlive it.
- **Stats** (`log.rs`): reads what the log gained, twice a second, and turns
  the once-a-second stats line into numbers. `parse_stats` must match the
  line printed in `spike.rs`.
- **Stop** (`gpu/src/remote.rs`): the runtime owns a named Windows event, a
  flag other programs can open by name. That it exists means "running";
  setting it ends the loop like Ctrl+C. The app has no unsafe code, so it
  asks through the runtime's one-word commands: `--stop`, `--status` and
  `--list-windows` (they also work from a terminal). So an app opened again
  finds and stops a runtime it didn't start.

Tauri is a Windows-only dependency here, so Linux still builds the workspace
without WebKitGTK; the plain logic is tested on both.

### 5.3 Pacing counters (#109)

With `--framegen` the stats line ends with two counters that tell a laggy
feel apart. **Uneven game frames**: the game's own frames came a refresh or
more early or late (`Cadence::off_beat`), so its motion jumps even if we
show every frame on time. **Missed refreshes**: the screen kept the old
picture although a new one was due (DXGI's refresh count against its
present count, `missed_refreshes`): the game paused, or we were late.

### 5.4 Steady timing (#109)

Plain `--framegen` gives every game frame two refreshes: the in-between
frame, then the real one. When a 30 fps game's frames come 1 and 3 refreshes
apart instead of 2 and 2, the screen still moves on by half a game frame per
refresh, so the motion runs slow, then fast.

`--steady` picks by time instead. Each refresh shows the game as it was a
fixed delay ago (`SteadyDelay`: the average game interval in whole refreshes, 33 ms
at 30 fps on 60 Hz). `Presenter::next_shown` works out when the next present
reaches the screen, and `framegen::pick` finds that moment among the last
four frames: a real frame if one falls there (within a quarter refresh), else
a frame made at the right point between its neighbours (`phase` in
`fg_warp`). A second picture from the same pair reuses its motion vectors.

- It absorbs a frame one refresh late. A later one holds the picture (a
  missed refresh), then motion continues at the right time.
- Cost: one refresh more latency than plain `--framegen` at its best (which
  itself drops to that after a late frame), and two more output-sized frames
  of VRAM.
- It assumes the game moves its world by the real time between frames. A
  game that moves in equal steps but hands its frames over unevenly looks
  better without it.
- The "upscale GPU" stat counts the upscale and the in-between frame as
  separate samples here.

## 6. Scripts and environment

### CI (`.github/workflows/ci.yml`, #23)

Runs on every PR and every push to `main`: the `check.ps1` steps (fmt, clippy
with `-D warnings`, cargo test) on Linux **and** Windows runners, plus pytest
with CPU torch on Linux. GitHub runners have no GPU, so GPU timing and
capture stay manual.

### `capture.cmd` + `scripts/capture.ps1`

One short command for a capture session: `.\capture [scene-name]` from the
repo root. The `.cmd` file only exists so the `.ps1` runs without changing
PowerShell's execution policy. The script picks the game's data folder,
window title and default settings (`-Game phantom-blade-zero` by default, or
`sekiro`), warns if the shell isn't admin (an elevated game ignores F9 from
normal programs), and tees the output to `data\capture-session.log`. Two
Windows PowerShell 5.1 traps it avoids: empty arguments are dropped when
calling a program (so `--note` is passed only when set), and Python's
stderr lines become errors under `$ErrorActionPreference = "Stop"`.

### `scripts/check.ps1`

Runs `cargo fmt --check`, `cargo clippy --workspace --all-targets -D
warnings` and `cargo test --workspace`, and stops at the first failure.
Passing it is the bar for every change.

### `scripts/package.ps1`

Builds the runtime and the settings app and copies them, with the model
packs, into `dist/XRender/` (gitignored). `XRender.exe` there is the app
(`xrender-gui.exe` renamed); it looks for `xrender-runtime.exe` and
`packs/` next to itself, so the folder works from anywhere. `-SkipBuild`
packages the last release build.

The runtime is built with `+crt-static`: Microsoft's C runtime goes into the
exe. Otherwise it needs `vcruntime140.dll`, which a clean Windows doesn't
have. The script stops if the exe still asks for it. (Tauri's build does the
same for the settings app.)

`-Zip` also makes `dist/XRender-<version>-win64.zip` for testers (#25): both
programs, `docs/USER_GUIDE.md` as `README.md`, and the licenses of XRender, FSR
1, every crate in the two programs, and Rust's standard library. It has **no
model packs**, because DECISIONS keeps those private; FSR 1 needs none. The
programs aren't signed, so Windows may warn about them.

### `training/requirements-torch.txt`

**The one place** the torch version (2.15.0) and wheel index (`cu132`, the
CUDA 13.2 build) are pinned. PyPI's Windows torch is CPU-only, so we install
from PyTorch's own index. The setup scripts, the README and `gpu_check.py`
all point here. `requirements.txt` holds everything else (numpy, pytest).

### `scripts/setup.ps1` (Windows)

`powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 [-CheckOnly] [-SkipTorch]`

1. **Tools:** each step checks first and installs via winget only if
   missing: Git; VS 2022 Build Tools with the C++ workload, found with
   `vswhere` (Rust's MSVC linker and the Windows SDK); rustup plus the pinned
   toolchain (`rustup toolchain install` reads `rust-toolchain.toml`); and
   Python 3.12, found with `py -3.12`.
   - It never elevates by itself. Build Tools need admin, so in a normal
     shell that step fails and prints the command to run as Administrator.
   - rustup is installed only once Build Tools exist. Otherwise its
     installer tries to install Visual Studio by itself.
   - After each install it reloads PATH from the registry, so later steps
     in the same run can see the new tools.
2. **Python env:** creates `.venv` with 3.12. It never deletes an existing
   venv; a wrong-version or broken one is a FAIL with "delete it and
   re-run". It then installs torch and checks the **full** version string
   (`2.15.0+cu132`), because a CPU build also satisfies "torch==2.15.0".
   Finally it installs `requirements.txt`.
3. **Verify:** `gpu_check.py`, pytest and `check.ps1`.
4. **Summary:** PASS/FAIL/SKIP per step, each with a fix. The exit code is 1
   if anything failed. It is safe to re-run.

`-CheckOnly` installs nothing (no winget, venv or pip). `-SkipTorch` leaves
torch alone. The script is ASCII-only and avoids PowerShell 7-only syntax,
so it runs in the Windows PowerShell 5.1 that ships with Windows.

### `scripts/setup.sh` (Linux, optional)

The same flow, smaller, and it never uses sudo (it prints `apt` commands
instead). It installs torch's CUDA build if `nvidia-smi` reports driver 580
or newer (CUDA 13.x needs it), and otherwise the CPU build of the same
version. It installs rustup with the official installer if missing. On the
Rust side it checks formatting, compiles the whole workspace (proving the
cfg gating) and runs clippy and tests for `xrender-pack` and
`xrender-registry` only.

## 7. Tests: what each one proves

| Test | Proves |
|---|---|
| `test_data.py` | Synthetic images are deterministic and in range, `make_lr` is a block mean, crops are pixel-aligned, and bad sizes are rejected. |
| `test_model.py` | Output shape is right, an untrained model is exactly bicubic, the MAC formula is right, PSNR is right, and a short CPU training run beats bicubic. |
| `test_export.py` | Pack offsets, alignment and values round-trip, and the exporter still produces the committed fixture byte for byte. |
| `test_budget.py` | Config parsing, the GMAC numbers in DECISIONS 3b, and a CPU smoke run. |
| `test_pairs.py` | Scene folders round-trip, `scene.json` is strict, a moved camera is detected and skipped, the split is by scene, and a short training run on real-format data prints a gate report. |
| `test_degrade.py` | Each degradation's shapes, `area` equals `make_lr`, `point` takes the pixel under each LR center, crops on the block grid degrade like the whole image, mixes parse and draw by weight, `RealPairs` makes LR from the HR crop, `train --degrade` gates all four degradations, and the gate rule fails a mean loss over 0.1 dB (exit code 1). |
| `test_fsr.py` | The fast reciprocals are close and finite at 0, flat images stay flat, EASU doesn't ring and follows ramps and diagonal edges, RCAS sharpens only where it can't clip, and reports get an FSR 1 column. |

| `test_degrade.py` | Each degradation's shapes, `area` equals `make_lr`, `point` takes the pixel under each LR center, crops on the block grid degrade like the whole image, mixes parse and draw by weight, `RealPairs` makes LR from the HR crop, and `train --degrade` prints one gate report per degradation. |
| `test_render.py` | Rendered pairs have the right sizes and are deterministic per seed, masks are 0/1 per pixel and cover the same share at both sizes, rendered LR edges are hard, supersampled HR is softer with the same LR, and `train --shapes` adds a rendered-shapes gate section and checks its options. |
| `test_capture.py` | Scene numbering and slugs, `save_pair` writes loadable scenes and refuses a moved camera or a wrong size, and the F9 session saves scenes, keeps the step after a failed grab, resets on F10, stops after `--scenes`, and stops cleanly on Ctrl+C. |
| `gpu/src/framegen.rs` unit tests | On WARP the history mixes its two frames by `t`, copies the newest, replaces the oldest on the third push, and after `reset` the next frame has nothing to be mixed with. |
| `gpu/src/duplication.rs` unit tests | `screen_box` crops fullscreen, a window on a monitor left of the main one, clips a window partly off the monitor and gives None off it or at zero size. |
| `gpu/src/repeat.rs` unit test | On WARP the same picture twice is a repeat, one changed pixel on the grid is not, and a new size starts over. |
| `gpu/src/repeat.rs` unit test | On WARP, seven submits before any answer is read come back in order with their timestamps (past the 4 readback buffers). |
| `gpu/src/motion.rs` unit tests | On WARP a fast pan gives the right block vectors and a middle frame far closer to the truth than the mix; still frames stay still; fine texture moved by half pixels stays sharp; level sizes; too small gives none. `bench_motion` (ignored) times it on the GPU. |
| `runtime/src/pacing.rs` unit tests | The game's frame interval is the median of recent WGC gaps (outliers ignored), a pause breaks continuity and isn't learned from, and frames are generated only at 1.5 refreshes or more apart. |
| `gpu/src/remote.rs` unit tests | A stop signal reaches the listener by name, there is nothing to stop before it listens, and listed window titles are unique and not empty. |
| `apps/gui` unit tests | Settings become the right runtime arguments (and old settings files load), real stats lines parse, and the log reader follows a growing file, a cut line and a new run. |
| `runtime/src/log.rs` unit tests | Lines go to the `--log` file as UTF-8 and can be read before it is closed; nothing more is written after `close`. |
| `runtime/src/soak.rs` unit tests | No verdict before 3 minutes, growth during the warm-up minute doesn't count, steady RAM or VRAM growth fails while single spikes don't, and the growth allowance is max(4 MB, 2%). |
| `gpu/src/cursor.rs` unit tests | The cursor position scales into the output (first/last pixel, 1.5x), positions outside the game draw nothing, and on WARP the Windows arrow cursor is converted and drawn inside its box and nowhere else. |
| `pack/src/lib.rs` unit tests | fp16 decoding and sha256. |
| `pack/tests/conformance.rs` | The Python fixture loads in Rust with exact values, and a dozen malformed variants are rejected. |

## 8. Where to change what

| I want to... | Change |
|---|---|
| Try a different model size | `--channels/--depth` flags; cost via `budget.py` |
| Change the architecture | `model.py`, then the pack format (4 places, section 4.2), then later the shaders |
| Bump torch | `training/requirements-torch.txt` only |
| Add a Rust dependency | Ask first (CLAUDE.md). Windows-only ones go under `cfg(windows)` |
| Add Windows/D3D code | `crates/gpu` (unsafe, RAII, `// SAFETY:`), used from `crates/runtime` |
| Record a measurement or decision | `docs/DECISIONS.md` |

## 9. What comes next

- **M1:** the 1660 Ti timings are in (#6, DECISIONS 3b). Next: real Sekiro
  frames (capture tool #7, legal check #8), then training and the go/no-go
  gate on them (#9).
- **M2:** the Windows runtime. Capture the game window into a GPU texture
  (WGC), run bicubic and then the network as HLSL compute shaders, and
  present in our own window. See `ARCHITECTURE.md` and `ROADMAP.md`.

## Glossary

| Term | Meaning |
|---|---|
| LR / HR | Low resolution (the network's input) / high resolution (the target). |
| Scale | HR size / LR size: 2x, or 1.5x for 720p -> 1080p (DECISIONS #1). |
| Bicubic | A fixed upscale formula: each output pixel is a weighted blend of a 4x4 input neighbourhood. |
| Residual | The correction the network adds on top of bicubic. |
| Convolution (conv) | Each output pixel is a learned weighted sum of a small neighbourhood (3x3) across all input channels. |
| Channel | One number per pixel. RGB has 3; hidden layers have 16-32 "feature" channels. |
| ReLU | `max(x, 0)`, the non-linearity between convs. |
| Pixel shuffle | Turns `3*S*S` channels at LR into an SxS block of RGB pixels at HR. |
| MAC | Multiply-accumulate (`a += w*x`), the unit of conv cost. GMAC = 10⁹, TMAC = 10¹². |
| PSNR | Peak signal-to-noise ratio, in dB. Higher means closer to the target. |
| fp32 / fp16 | 32-bit / 16-bit floats. fp16 is half the memory and twice as fast on Turing, but less precise. |
| Anti-aliasing / SSAA | Smoothing jagged edges. SSAA renders bigger and averages down. |
| Box filter | Downscale by plain averaging of each block. |
| Compute capability | NVIDIA's GPU generation number. 7.5 is Turing (GTX 1660 Ti). |
| VRAM | The GPU's own memory. |
| HLSL / compute shader | Microsoft's GPU language / a GPU program that runs over a grid of threads (no triangles). |
| WGC | Windows Graphics Capture: hands us a window's contents as a GPU texture. |
| D3D11 / DXGI | Direct3D 11 (the GPU API Sekiro uses) / the Windows layer for GPUs, swap chains and VRAM info. |
