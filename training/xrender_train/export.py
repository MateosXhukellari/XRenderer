"""Export a ResidualUpscaler as a model pack (manifest.json + weights.bin).

The format is specified in docs/PACK_FORMAT.md. Keep the two in sync, along
with crates/pack (the Rust parser).

Regenerate the Rust conformance fixtures (from training/):
    python -m xrender_train.export --fixture ../crates/pack/tests/fixtures/tiny
    python -m xrender_train.export --fixture ../crates/pack/tests/fixtures/tiny-1.5 --scale 1.5
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .model import ResidualUpscaler

FORMAT = "xrender-pack"
FORMAT_VERSION = 2  # v2: model.unshuffle/shuffle replace model.scale (1.5x, #55)
ALIGN = 16  # every tensor starts at a multiple of 16 bytes in weights.bin


def _f16_bytes(t: torch.Tensor) -> bytes:
    a = t.detach().cpu().to(torch.float32).numpy()
    h = a.astype("<f2")  # fp16, little-endian
    if not np.isfinite(h).all():
        raise ValueError("tensor does not fit in fp16 (overflow/NaN)")
    return h.tobytes(order="C")


def build_pack(model: ResidualUpscaler, name: str, game: str, tier: int = 0) -> tuple[dict, bytes]:
    """Return (manifest dict, weights.bin bytes) without touching the disk."""
    blob = bytearray()

    def put(t: torch.Tensor) -> dict:
        while len(blob) % ALIGN:
            blob.append(0)
        ref = {"offset": len(blob), "count": t.numel()}
        blob.extend(_f16_bytes(t))
        return ref

    layers = []
    last = len(model.convs) - 1
    for i, conv in enumerate(model.convs):
        layers.append({
            "name": f"conv{i}",
            "op": "conv2d",
            "in_channels": conv.in_channels,
            "out_channels": conv.out_channels,
            "kernel": conv.kernel_size[0],
            "activation": "none" if i == last else "relu",
            "weight": put(conv.weight),  # layout [out][in][ky][kx]
            "bias": put(conv.bias),
        })

    weights = bytes(blob)
    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "name": name,
        "game": game,
        "tier": tier,
        "model": {
            "arch": "residual_pixel_shuffle",
            "unshuffle": model.unshuffle,  # scale = shuffle / unshuffle
            "shuffle": model.shuffle,
            "in_channels": 3,
            "padding": "replicate",
            "upsample": {"kind": "bicubic", "a": -0.75, "align_corners": False},
        },
        "weights": {
            "file": "weights.bin",
            "dtype": "f16",
            "byte_order": "little",
            "bytes": len(weights),
            "sha256": hashlib.sha256(weights).hexdigest(),
        },
        "layers": layers,
    }
    return manifest, weights


def write_pack(out_dir: Path, manifest: dict, weights: bytes) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "weights.bin").write_bytes(weights)
    # newline="\n" keeps the bytes identical on Windows.
    with open(out_dir / "manifest.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(manifest, indent=2) + "\n")


def export_pack(model: ResidualUpscaler, out_dir: Path, name: str, game: str, tier: int = 0) -> dict:
    manifest, weights = build_pack(model, name, game, tier)
    write_pack(out_dir, manifest, weights)
    return manifest


def fixture_model(scale: int | float = 2) -> ResidualUpscaler:
    """A tiny model with deterministic weights that are exactly representable in fp16.

    Element k of each tensor (in flattened order) is ((k + 7*layer) % 17 - 8) / 16,
    plus 1/64 for biases. The Rust conformance test recomputes these values.
    """
    m = ResidualUpscaler(scale=scale, channels=4, depth=3)
    with torch.no_grad():
        for li, conv in enumerate(m.convs):
            for t, extra in ((conv.weight, 0.0), (conv.bias, 1 / 64)):
                k = torch.arange(t.numel(), dtype=torch.float32)
                vals = (torch.remainder(k + 7 * li, 17) - 8) / 16 + extra
                t.copy_(vals.view_as(t))
    return m


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fixture", type=Path, required=True, help="write the conformance fixture pack here")
    p.add_argument("--scale", type=float, default=2.0, help="2 (fixtures/tiny) or 1.5 (fixtures/tiny-1.5)")
    args = p.parse_args(argv)
    m = fixture_model(args.scale)
    name = "conformance-tiny" if m.scale == 2 else f"conformance-tiny-{m.scale}x"
    export_pack(m, args.fixture, name=name, game="test")
    print(f"wrote {args.fixture}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
