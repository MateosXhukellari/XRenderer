# Architecture

Short overview. The details live in the code and in `DECISIONS.md`.

## Offline pipeline (dev machine or server)

```
paired frame capture ──> training (PyTorch, fp32) ──> quantize ──> pack + sign ──> registry
 (low-res + high-res        per-game CNN that learns     FP16/INT8    manifest.json     axum server
  of the same frame)        a residual over bicubic                   + weights.bin
```

- **Paired frames**: the same game frame captured at the low input
  resolution and at the target resolution. The network learns to map one to
  the other.
- **Residual over bicubic**: the shader first does a cheap bicubic upscale
  (smooth interpolation from a 4x4 neighbourhood of pixels). The network
  only predicts a small correction that is added on top. This keeps it tiny
  and stops it from inventing content.

## Player PC, every frame

```
game window ─> ingest ─> upscaler ─> present ─> borderless output window
               (WGC)     (HLSL         (swap chain,
                          compute,      frame pacing)
                          tier N)
                   ^                       |
                   └──── governor <────────┘
                   (frame time, VRAM -> pick tier)
```

- **Ingest**: Windows Graphics Capture (WGC) hands us the game window as a
  GPU texture. No CPU copy, no game modification.
- **Upscaler**: HLSL compute shaders. A compute shader is a GPU program that
  runs over a grid of threads, with no triangles involved. Several model
  tiers trade quality for cost.
- **Present**: draws to our own borderless window through a DXGI swap chain
  and paces frames to the game's 60 fps.
- **Governor**: if the frame time or VRAM goes over budget, it drops to a
  cheaper tier instead of stuttering.

## Processes and crates

| Piece | Where | Notes |
|---|---|---|
| Upscaler process | `crates/runtime` | The render path. |
| GPU wrappers | `crates/gpu` | The only crate with `unsafe`. Uses RAII for D3D objects. |
| Pack parsing | `crates/pack` | Shared by the runtime and the registry. |
| Registry | `crates/registry` | axum. Serves signed packs. |
| Settings app | `apps/gui` | Tauri. Starts the runtime as its own process, stops it through a named Windows event and reads its stats from a log file. Never in the render path. |
| Training | `training/` | Python. Offline only. |

The pack format (`docs/PACK_FORMAT.md`) and the shaders (`shaders/`) must not
depend on the runtime language, because a C++ runtime is still possible
(see DECISIONS).
