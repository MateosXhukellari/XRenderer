# Model pack format (v1)

A model pack is everything the runtime needs to run one upscaler model.
Keep this file in sync with:

- `training/xrender_train/export.py`: the writer (Python).
- `crates/pack`: the reader and validator (Rust).
- `crates/pack/tests/fixtures/tiny`: the conformance fixture.

Change all four in the same commit. Any change that an old reader would
misread requires bumping `format_version`. The format must not depend on the
runtime language (Rust or C++).

## Files

A pack is a directory containing:

| File | Contents |
|---|---|
| `manifest.json` | UTF-8 JSON, described below. At most 1 MiB. |
| `weights.bin` | All tensors as **fp16, little-endian**, at the offsets the manifest gives. At most 64 MiB. |

Signing is **not** part of v1. v1 only checks integrity (the sha256 of
`weights.bin`). Signatures come with distribution (M4).

## manifest.json

Example (the conformance fixture, abridged):

```json
{
  "format": "xrender-pack",
  "format_version": 1,
  "name": "conformance-tiny",
  "game": "test",
  "tier": 0,
  "model": {
    "arch": "residual_pixel_shuffle",
    "scale": 2,
    "in_channels": 3,
    "padding": "replicate",
    "upsample": { "kind": "bicubic", "a": -0.75, "align_corners": false }
  },
  "weights": {
    "file": "weights.bin",
    "dtype": "f16",
    "byte_order": "little",
    "bytes": 1432,
    "sha256": "c08e5134…075b"
  },
  "layers": [
    {
      "name": "conv0", "op": "conv2d",
      "in_channels": 3, "out_channels": 4, "kernel": 3,
      "activation": "relu",
      "weight": { "offset": 0, "count": 108 },
      "bias": { "offset": 224, "count": 4 }
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `format` | Always `"xrender-pack"`. |
| `format_version` | `1`. Readers reject versions they don't know. |
| `name`, `game` | Free text identifiers. |
| `tier` | Quality tier, `0` = the cheapest. The governor uses it later (#16). |
| `model.arch` | `"residual_pixel_shuffle"`, the only architecture in v1 (see "Forward pass" below). |
| `model.scale` | The integer upscale factor `S`, from 2 to 4. |
| `model.in_channels` | `3` (RGB). |
| `model.padding` | `"replicate"`: reads outside the image clamp to the nearest edge pixel. |
| `model.upsample` | The base upsampler: `bicubic`, `a = -0.75`, `align_corners = false` (PyTorch's bicubic). |
| `weights.file` | A plain file name next to the manifest (no `/`, `\` or `..`). |
| `weights.dtype`, `byte_order` | `"f16"`, `"little"`. |
| `weights.bytes` | The exact size of the weights file. |
| `weights.sha256` | Hex sha256 of the weights file. |
| `layers[]` | The convolutions, in execution order. |
| `layers[].op` | `"conv2d"` (stride 1, "same" padding). |
| `layers[].kernel` | An odd square kernel size `K` from 1 to 7 (currently 3). |
| `layers[].activation` | `"relu"` or `"none"`. The last layer is `"none"`. |
| `layers[].weight` / `bias` | `{offset, count}`: a byte offset into the weights file and the number of fp16 elements. |

Unknown fields are an error (the Rust reader uses `deny_unknown_fields`).

## weights.bin layout

- Every tensor starts at a byte offset that is a multiple of **16**. Gaps
  between tensors are zero-filled.
- A conv weight has `out * in * K * K` elements in `[out][in][ky][kx]`
  row-major order (PyTorch's OIHW layout). Element `(o, i, y, x)` is at index
  `((o*in + i)*K + y)*K + x`.
- A bias has `out` elements.
- Tensors never overlap, and all of them lie inside the file.

## Forward pass (`residual_pixel_shuffle`)

What the runtime must compute. `x` is the input frame, HxW, 3 channels. Each
value is the stored 8-bit colour divided by 255, i.e. display-encoded sRGB in
[0, 1], **not** linearised. The model was trained on these values.

```
base = bicubic_upscale(x, S)                  # (3, H*S, W*S)
h = x
for each layer L:
    h = conv2d(h, L.weight, L.bias, padding = replicate)   # computed at H x W
    if L.activation == relu: h = max(h, 0)
# the last layer has 3*S*S output channels
residual[c, y*S + i, x*S + j] = h[c*S*S + i*S + j, y, x]   # pixel shuffle
out = clamp(base + residual, 0, 1)
```

Bicubic is PyTorch's `F.interpolate(mode="bicubic", align_corners=False)`:

- For output pixel `d`, the source coordinate is `s = (d + 0.5) / S - 0.5`.
- It takes 4 taps at `floor(s) - 1 … floor(s) + 2`, with indices clamped to
  `[0, size-1]`.
- It uses the cubic convolution kernel with `a = -0.75`, applied separably
  (first along x, then along y).

The result is *not* clamped before the residual is added.

Constraints the reader checks:

- The first layer's `in_channels` is `model.in_channels`.
- Each layer's `in_channels` equals the previous layer's `out_channels`.
- The last layer's `out_channels` is `3 * S * S`.

## Validation

`xrender_pack::Pack::load_dir` / `Pack::parse` accept a pack only if all of
these hold:

1. The JSON is valid and has no unknown fields.
2. `format` and `format_version` match.
3. The arch, padding, upsample and channel values are the ones this document
   allows.
4. `weights.bytes` equals the file size, and the sha256 matches.
5. For every tensor: the count matches its shape, the offset is 16-byte
   aligned, and the tensor is in bounds (using overflow-checked arithmetic).
6. The layer chain is consistent, and the last activation is `none`.
7. No two tensors overlap.

## Conformance

- `crates/pack/tests/fixtures/tiny` is written by
  `python -m xrender_train.export --fixture ../crates/pack/tests/fixtures/tiny`
  (run from `training/`). Its weights follow a known formula, which the Rust
  test recomputes.
- `training/tests/test_export.py` fails if the exporter's output no longer
  matches the committed fixture byte for byte.
- `crates/pack/tests/conformance.rs` loads the fixture, checks every value,
  and checks that tampered or malformed variants are rejected.

The fixture contains made-up weights. It is not a trained model pack, so
committing it does not break the "never commit model packs" rule.
