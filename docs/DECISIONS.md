# Decisions

Open questions first. When one is decided, move it to "Decided" with the date,
the choice, and the reason (the measurements, if any).

## Open

### 1. Non-integer scale: 720p -> 1080p is 1.5x
Decided 2026-12-08: the 2x2 -> 3x3 "block" model, 32x3. See "Decided".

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
shader cores. SM 6.4's packed INT8 dot products (`dot4add_i8packed`) are not
available, because the runtime stays on D3D11 with SM 5.0 (2026-12-08 below):
INT8 would mean unpacking bytes by hand, and FP16 means `min16float`, which
the driver may or may not run at half precision.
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

**Measured (#6), 2026-11-28, GTX 1660 Ti Mobile, Linux** (driver 580.173,
torch 2.15.0+cu132). `python -m xrender_train.budget`: 1280x720 input, 2x
to 2560x1440, eager PyTorch, median of 30 runs:

| Model | GMAC per 720p frame | fp32 ms | fp16 ms | fp32 TMAC/s |
|---|---|---|---|---|
| bicubic only | 0.0 | 6.60 | 6.69 | - |
| 16x3 (default) | 4.1 | 15.45 | 20.80 | 0.27 |
| 16x4 | 6.2 | 18.89 | 26.53 | 0.33 |
| 16x5 | 8.4 | 22.84 | 32.97 | 0.37 |
| 24x4 | 12.5 | 24.04 | 25.42 | 0.52 |
| 32x3 | 12.5 | 21.95 | 38.76 | 0.57 |
| 32x5 | 29.5 | 35.30 | 77.30 | 0.83 |

Same GPU as the Windows test machine (the laptop dual-boots), so the numbers
carry over apart from driver differences.

What this tells us:
- These are upper bounds, not runtime estimates. Bicubic alone costs 6.6 ms
  here, so most of each number is PyTorch overhead: one kernel per layer and
  full-resolution fp32 tensors written to memory between layers.
- The GPU reaches only 10-30% of its fp32 peak, so the small models are
  limited by memory traffic, not math. Fused HLSL shaders that keep
  intermediate data on-chip (#13, #14) should be much faster than this.
- fp16 is slower than fp32 for every model, which matches the known PyTorch
  fp16 problems on GTX 16xx. That says nothing yet about fp16 in our own
  shaders.
- Cost grows with MACs as expected: 32x5 is about 7x the work of 16x3.

Still open: the real per-frame cost. That needs the HLSL version (#14) and
GPU timestamps (#15). Until then, pick the model size from MACs. To fit
2-4 ms, 16x3 (4.1 GMAC) needs 1-2 TMAC/s from the shader, about 40-75% of
the fp32 peak. 16x5 (8.4 GMAC) needs at least 2.1 TMAC/s even for 4 ms.
Anything bigger needs packed fp16 or INT8 (`dot4add_i8packed`) in HLSL.
(2026-12-08: `dot4add_i8packed` is out, because shaders stay on SM 5.0; see
"Decided".)

**Model size on real images (#57), 2026-12-08, GTX 1660 Ti, Windows.** 40 CC0
Poly Haven textures (`python -m xrender_train.textures`), HR 1920x1080, LR a
2x box downscale; 32 train / 8 validation, 6000 steps, seed 0. Bicubic
scores 32.94 dB:

| Model | Params | MACs per LR pixel | Val PSNR | Gain | Train time |
|---|---|---|---|---|---|
| 16x3 (default) | 4.5k | 4,464 | 33.24 dB | +0.30 dB | 42 s |
| 32x4 | 23k | 22,752 | 33.31 dB | +0.37 dB | 39 s |
| 64x6 | 156k | 156,096 | 33.40 dB | +0.47 dB | 77 s |

Every model beat bicubic on all 8 validation scenes. 35x the compute buys
+0.17 dB, so on this data size gives little. Caveats: these are photographed
surfaces with a computed LR (no game aliasing), and fine random detail
(fabric, gravel) is gone after a downscale whatever the model. Real game
frames (#9, #55) are still the test that counts; this mainly says not to
expect a bigger model to rescue a weak result.

## Decided

- 2026-11-25: The license is **MIT OR Apache-2.0** (dual).
- 2026-11-25: Crates are named `xrender-*`. The toolchain is pinned to Rust
  1.96.0.
- 2026-11-25: Training uses PyTorch 2.15 with CUDA 13.2 wheels (`cu132`).
  PyTorch's RELEASE.md lists Turing (sm_75) as supported in the cu132 builds.
- 2026-11-27: **Docker is only for the registry and server-side training.**
  The runtime is not dockerized: it needs native D3D11, Windows Graphics
  Capture, the player's GPU and their desktop session, and containers can't
  provide those. Dev setup on Windows is `scripts/setup.ps1` (winget + venv),
  and on Linux `scripts/setup.sh`.
- 2026-11-27: The torch version and wheel index are pinned in one file,
  `training/requirements-torch.txt`. The setup scripts, the README and
  `gpu_check.py` all point to it. `requirements.txt` no longer lists torch.
- 2026-11-28: **Legal (#8): option A, private only.** Frames are captured
  and packs are trained and used on the owner's own machines. Nothing from
  `data/` or `packs/` is published, and no game logos or art are used. Reason:
  capturing and training privately fits the license's personal-use grant,
  and nothing before M4 needs distribution. The owner may release XRender
  later: before any public release (M4 registry #21/#22, M5 beta) choose
  between B, C and D below. Each new game needs its own license check (#38).
- 2026-11-28: **Runtime language (#10): keep Rust.** The spike captured a
  window with WGC and presented it at a steady 60 fps. The `windows` crate's
  COM ergonomics are good (RAII interfaces, `Result` errors), the unsafe code
  stays contained in `crates/gpu`, and rebuilds take about 13 s. Findings are
  below. A C++ runtime stays possible because the pack format and shaders are
  language-neutral. Re-check if the borderless window or frame pacing (#12)
  turn out painful.
- 2026-12-01: **First game: Phantom Blade Zero, option A (private only)**
  (#45). The owner is playing it and can't replay Sekiro. Its EULA (Art.
  2.2) bars reproducing game content and derivative works without consent,
  even non-profit; the owner accepts private screenshots as a low practical
  risk. Frames stay in `data/`, packs in `packs/`, nothing is published, no
  PARAWULIN/S-GAME names or art in the app. Packs for this game can't be
  shared later without PARAWULIN's consent (option B). Findings are in
  "Legal findings: Phantom Blade Zero" above.
- 2026-12-08: **1.5x (720p -> 1080p): the "block" model, 32x3** (#55,
  DECISIONS #1). 1.5 = 3/2, so each 2x2 block of LR pixels becomes one 3x3
  block of HR pixels: `pixel_unshuffle(2)` -> 3x3 convs at a quarter of the
  LR pixels -> `pixel_shuffle(3)`, residual over bicubic. Pack format v2
  (`unshuffle`/`shuffle`) carries it. Options considered: 2x then downscale
  to 1080p (1.8x the pixels), bicubic to 1080p then a same-size correction
  (net runs at 1080p on blurry input), rendering at 540p (low input
  quality), a scale-aware net (complex). Measured with `scale_study.py` on
  40 CC0 textures (LR = area downscale to 1280x720, 32 train / 8 val, 4000
  steps, GTX 1660 Ti; bicubic 33.77 dB; lr 5e-4):

  | Candidate | MACs / LR px | Gain | PyTorch ms (eager, 720p -> 1080p) |
  |---|---|---|---|
  | bicubic to 1080p + correct (12x3) | 4,374 | +0.60 dB | 19.9 |
  | 2x then downscale (16x3) | 4,464 | +1.18 dB | 19.6 |
  | **block 32x3** | 5,112 | **+1.98 dB** | **9.8** |
  | block 56x4 | 19,026 | +2.00 dB | 17.4 |

  At about the same MACs, block beats the others by 0.8-1.4 dB at half the
  time; 4x the MACs adds only +0.02 dB. Through the normal trainer
  (`--channels 32 --lr-crop 48 --learning-rate 5e-4`) it also gets +1.98 dB;
  with the default 32-pixel crops only +1.44 dB. Caveat: textures with a
  computed LR, not game frames (no game captures, owner's choice).
- 2026-12-08: **Shaders: FXC, Shader Model 5.0, runtime stays on D3D11**
  (#13). D3D11 only runs SM 5.0 bytecode (DXBC); SM 6.x (DXIL, from DXC)
  needs D3D12. Moving to D3D12 would mean rewriting the capture/present code
  that works today, so the owner chose FXC + SM 5.0. `crates/gpu/build.rs`
  compiles `shaders/*.hlsl` with FXC from the Windows SDK at build time.
  Cost: no `dot4add_i8packed` and no explicit 16-bit types (see #3 above).
  Revisit only if #14 shows the network can't fit the budget without them.
- 2026-12-17: **Frame generation (#61): interpolation, motion-compensated,
  at output size.** A new game frame is shown one refresh late, after a
  frame halfway between it and the previous one (interpolation; never
  guesses, unlike extrapolation, which wobbles when motion changes). The
  in-between frame follows the motion (the `global_full` method from
  `framegen.py`, ported to compute shaders; CODE_GUIDE 3.15 and the GPU
  section). It is made from the upscaled frames, so the upscaler runs only
  on real frames. On by itself when the game runs at 2/3 of the refresh or
  less (e.g. 30 fps on 60 Hz). Exact repeats from the capture are skipped:
  Monster Hunter World hands Windows some frames twice. Measured on the GTX
  1660 Ti: motion pass 1.46 ms at 1280x720, 3.13 ms at 1920x1080
  (`bench_motion`); live, MHW capped at 30 fps, 1799 s: 60 fps shown, 50%
  generated, added latency avg 42.5 ms (17 ms without frame generation),
  one spike >= 100 ms, RAM and VRAM flat. The owner's verdict: "felt
  incredible"; in-game motion blur hurts it (blurred edges are harder to
  match), so the hint is to turn motion blur off. Not done: generating at
  other points than halfway (45 -> 60 fps, or 3x), which uneven frame
  rates would need.
- 2026-12-18: **Frame generation picks each refresh's picture by the
  clock (#109).** The owner chose this first after a Rathalos hunt where
  MHW ran at 26-29 fps and motion stuttered: the fixed two-refreshes-per-frame
  pattern held a frame for three refreshes whenever one was late. Each
  refresh now shows the game at "now minus a measured delay", interpolated
  between the two newest frames at that time (still interpolation, never
  extrapolation). The motion search still runs once per game frame; only
  the warp runs per refresh. Flicker in generated frames is #110.

### Rust vs C++20 runtime: spike findings (#10)
The decision comes after the one-day spike (issue 10). Criteria: how painful
the `windows` crate COM ergonomics are, how D3D debug-layer output and
debugging work, iteration speed, and how hard the borderless window and frame
pacing turn out to be. The pack format and shaders stay language-neutral
either way.

**Spike findings (#10), 2026-11-28, GTX 1660 Ti, Windows 10 19045:**

- It works: WGC capture of a window into a D3D11 texture, shown in our own
  window through a flip-model swap chain. Notepad (1424x740) ran at a steady
  60 fps for 7 s. CPU time in copy+Present was 0.12-0.19 ms avg and 0.82 ms
  max (not GPU cost; GPU timestamps come with #15).
- COM ergonomics in the `windows` crate (0.62.2): good. Interfaces are RAII
  (`Release` on drop), `.cast()` replaces QueryInterface, and errors are
  `Result`s with the HRESULT and its message. The whole spike is about 690
  lines with comments and tests, and compiled on the first try. WinRT (WGC)
  and Win32 (D3D11, DXGI) mix without glue code.
- Unsafe stays contained: every `unsafe` block is in `crates/gpu` with a
  `// SAFETY:` comment, and the runtime is `#![forbid(unsafe_code)]`.
- Iteration speed: an incremental debug build of gpu + runtime takes about
  13 s; check.ps1 (fmt, clippy -D warnings, tests) passes.
- Debug layer: not installed on this machine (`0x887A002D`, the *Graphics
  Tools* optional feature). The code falls back to a normal device. With
  the layer installed, live objects are reported at shutdown, in the
  debugger output.
- Not covered by the spike: a borderless output window and frame pacing
  (#12), and capturing Sekiro itself. Sekiro runs elevated, so the runtime
  likely has to run as admin too (as the capture tool does, #40).

### Legal findings (#8)

The weights are derived from copyrighted game output. Questions: whether
distributing them is permitted, and what the game EULA/ToS says about
third-party overlays and capture. Until this is answered, packs stay private
and nothing is published from `data/` or `packs/`.

**Findings (draft for #8, 2026-11-28. Not legal advice. The decision is the
owner's.)**

Source: Activision's *Software License and Service Agreement*, version of
September 2, 2025 (activision.com/legal/software-terms-of-use). Activision
publishes Sekiro outside Japan. Gap: Sekiro's own EULA page on Steam
(app 814380) failed to load, so check that the agreement shown at first
launch (or on the Steam store page) is this one.

What the agreement says:

- **§2 License:** one copy, "solely for your personal use". All rights not
  granted are reserved.
- **§3.A(1):** you may not "exploit the Program commercially".
- **§3.A(7):** no reverse engineering, modifying, decompiling, or "create
  derivative works of the software and other proprietary technology in the
  Program". XRender doesn't touch game files or memory (a non-goal), so the
  capture tool and the external-capture runtime are outside this clause. The
  **later DX11 hook mode** (not on the roadmap yet) would run code inside
  the game process, which is much closer to "modify". Re-check before
  building it.
- **§3.A(8):** no "unauthorized software programs to gain advantage in any
  offline, online or multiplayer game modes, including ... cheats, automation
  software (bots), ... hacks, mods". An upscaler gives no gameplay advantage,
  and Sekiro is single-player, but "mods" is in the list and the wording is
  broad. **§3.G** lets the game watch for such programs. Low risk for an
  external capture tool, but not zero.
- **§4 Ownership:** all rights in the Program belong to Activision or its
  licensors (FromSoftware). Rendered frames show their copyrighted art.
- **Not mentioned anywhere:** screenshots, video capture, streaming, data
  mining, scraping, machine learning or AI training. The agreement neither
  allows nor forbids them, so copyright law decides.

What this means for XRender:

1. **Capturing frames and training on them privately** (what #7 and #9 do)
   fits personal use. Frames stay in `data/`, never committed or shared.
   Risk: low.
2. **Distributing packs trained on Sekiro frames** (M4 registry, M5 beta) is
   the open question. The weights are a small set of numbers learned from
   copyrighted images. Whether that makes them a copy or a derivative work is
   unsettled law and depends on the country (US fair use is decided case by
   case; the EU has a text-and-data-mining exception that rightsholders can
   opt out of). §3.A(1) adds risk if the project is ever commercial.
3. **Branding:** don't use Sekiro/Activision/FromSoftware logos or art in packs
   or the app. Naming the game a pack is for is a separate question from
   using their artwork.

Options:

- **A. Private only (current rule).** Packs are trained and used on our own
  machines and never distributed. No risk added. Blocks public Sekiro packs.
- **B. Distribute weights, non-commercially**, never frames, with a notice
  and a takedown process. Get advice from a lawyer first.
- **C. Ask the rightsholders** (Activision / FromSoftware) for permission.
- **D. Players train their own packs**: ship the capture and training tools,
  not Sekiro weights. Avoids distributing anything derived from the game, but
  changes the server-trains-packs model in ARCHITECTURE.

Decided 2026-11-28: **A** (see the entry above). Choose between B, C and D
before any public release (M4, #21, #22).

### Legal findings: Phantom Blade Zero (#45)

The owner switched the first game to Phantom Blade Zero (2026-12-01). #38
requires a license check per game before any frames are captured.
Decided 2026-12-01: **A, private only** (see "Decided").

**Findings (draft for #45, 2026-12-01. Not legal advice. The decision is the
owner's.)**

Source: the *Phantom Blade Zero EULA* on Steam
(store.steampowered.com/eula/4115450_eula_0, app 4115450), "Updated on:
November 6, 2025", English text. The licensor is **PARAWULIN PRODUCTION
LIMITED**, not S-GAME (S-GAME is listed as developer and publisher on
Steam). Gaps: Art. 14.2 says the Chinese original prevails and it wasn't
read; the separate Denuvo terms and privacy policy weren't read.

What the agreement says:

- **Art. 1.4 / 2.1 License:** "non-commercial, revocable, ... non-exclusive,
  non-transferable" right to use the game; one copy on a personal device.
- **Art. 2.2:** without PARAWULIN's prior consent, "(whether for profit or
  otherwise)", no: (1) reverse engineering; (2) "Reproducing, distributing,
  transmitting, or displaying the Game or any of its content"; (3) publicly
  broadcasting the game; (4) "Creating derivative works based on the Game";
  (5) commercial gain. This is **broader than Activision's §3.A(7)**, which
  covered derivative works of the *software*; here it is the Game and "any
  of its content", and non-profit use is not exempt.
- **Art. 3.1 Ownership:** all rights in "artwork, ... audio-visual elements"
  ("Game Content") stay with PARAWULIN. Art. 3.3 bars using their names or
  trademarks without written consent.
- **Art. 8.1 / 8.2:** no "unauthorized third-party software", "unauthorized
  plug-ins, bots, or automation tools", or "modifying data". XRender's
  external capture runs outside the game and changes nothing in it, but the
  wording is broad, as with Sekiro.
- **DRM:** the PC version uses Denuvo anti-tamper (Steam store page). No
  anti-cheat is listed. Window capture (DXGI Desktop Duplication / WGC)
  doesn't touch the game's process or files. The later in-game hook mode
  would, and must not be built for this game without re-checking.
- **Art. 11:** Hong Kong law, HKIAC arbitration.
- **Not mentioned anywhere:** screenshots, recording, machine learning, AI
  training, data mining. There is no text-and-data-mining clause or opt-out.

What this means for XRender:

1. **Capturing frames and training privately.** Higher risk than Sekiro.
   Read literally, saving screenshots to `data/` is "reproducing" game
   content, and Art. 2.2 doesn't exempt private or non-profit use. In
   practice private screenshots are what every player does (Steam's own F12
   key) and no one enforces against them; the frames never leave this PC
   under option A. Risk: low in practice, but the text doesn't support it the
   way Activision's personal-use grant did.
2. **Distributing packs trained on its frames.** Weights trained on its
   frames could be argued to be a "derivative work based on the Game"
   (Art. 2.2(4)), which is expressly barred. Much weaker ground than
   Sekiro's: in effect blocked without PARAWULIN's consent.
3. **Baseline:** the game ships TSR, DLSS, FSR and XeSS (Unreal Engine 5), so
   per #38 its gate report must beat the built-in FSR/XeSS at the same render
   resolution, not just bicubic. That's a much harder bar than Sekiro's.

Options:

- **A. Private only, as for Sekiro.** Capture and train on the owner's PC;
  never publish frames or packs. Accepts the literal Art. 2.2(2) reading as
  a low practical risk.
- **B. Ask PARAWULIN for consent first** (cs@parawulin.com, Art. 13.2). Art.
  2.2 allows everything "with prior consent". Slow, may get no answer.
- **C. Keep Sekiro as the first game** and capture when the owner has an
  hour, using a save with areas unlocked. Phantom Blade Zero stays a later
  game (#38).
- **D. Another game with friendlier terms** for the first prototype.
