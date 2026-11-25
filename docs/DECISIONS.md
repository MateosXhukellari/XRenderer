# Decisions

Open questions first. When one is decided, move it to "Decided" with the date,
the choice, and the reason (the measurements, if any).

## Open

### 1. Non-integer scale: 720p -> 1080p is 1.5x
A simple network (for example one ending in a pixel-shuffle layer) upscales by
an integer factor, like 2x. Options:
- Upscale 2x to 1440p, then downsample to 1080p. Simple, but wastes about 1.8x
  the pixels.
- Bicubic to 1080p first, then a same-resolution "sharpen/correct" network.
  This fits the residual-over-bicubic design and is the cheapest option, but
  the network sees blurrier input.
- Render at 540p and upscale 2x to 1080p. Integer scale, but a much lower
  input quality.
- A scale-aware network that takes the fractional sub-pixel offset as input.
  More complex.
To measure: quality (PSNR/SSIM plus eyeballing) and ms/frame for each option on
the 1660 Ti.

### 2. Capture vs hook
- **External capture (WGC)**: no game modification and lower anti-cheat and
  ToS risk. Costs about one extra frame of latency plus a copy, and
  exclusive-fullscreen games need borderless mode.
- **DX11 hook** (swap-chain Present hook): lower latency, and could upscale
  before the UI is drawn. But it injects into the game process, is fragile
  across game versions, and carries anti-cheat risk.
Current plan: capture first, hook "much later". Still to decide: whether the
hook is ever in scope.

### 3. INT8 vs FP16 on Turing (GTX 1660 Ti)
The 16xx cards have no tensor cores. Turing has fast FP16 (double rate) on the
shader cores, and SM 6.4 adds packed INT8 dot products (`dot4add_i8packed`).
To decide: which is actually faster for our layer shapes, and how much quality
INT8 quantization costs. Measure both. Do not assume.

### 3b. Model size vs compute budget (input for #6)
First data on synthetic 2x data (CPU, 4000 steps, `python -m xrender_train.train`).
Bicubic scores 29.43 dB on the validation set:

| Model | MACs per LR pixel | GMAC per 720p frame | Val PSNR | Gain |
|---|---|---|---|---|
| 16 ch, depth 3 (default) | 4,464 | 4.1 | 29.79 dB | +0.35 dB |
| 32 ch, depth 5 | 31,968 | 29.5 | 32.16 dB | +2.73 dB |

Rough ceiling: the GTX 1660 Ti does about 5.4 TFLOPS fp32, i.e. about 2.7
TMAC/s, so 29.5 GMAC is at least 11 ms in fp32. That is far over the 2-4 ms
budget. We need something in between (for example, depth helps more than
width), plus FP16 or INT8. #6 measures the real timings; synthetic gains
won't transfer 1:1 to Sekiro (#9).

### 4. Rust vs C++20 runtime
The decision comes after the one-day spike (issue 10). Criteria: how painful
the `windows` crate COM ergonomics are, how D3D debug-layer output and
debugging work, iteration speed, and how hard the borderless window and frame
pacing turn out to be. The pack format and shaders stay language-neutral
either way.

### 5. Legal: distributing packs trained on game frames
The weights are derived from copyrighted game output. Questions: whether
distributing them is permitted, and what the game EULA/ToS says about
third-party overlays and capture. Until this is answered, packs stay private
and nothing is published from `data/` or `packs/`.

## Decided

- 2026-11-25: The license is **MIT OR Apache-2.0** (dual).
- 2026-11-25: Crates are named `xrender-*`. The toolchain is pinned to Rust
  1.96.0.
- 2026-11-25: Training uses PyTorch 2.15 with CUDA 13.2 wheels (`cu132`).
  PyTorch's RELEASE.md lists Turing (sm_75) as supported in the cu132 builds.
