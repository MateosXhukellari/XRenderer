"""Golden data for the HLSL network (#14): small packs plus an input image and
PyTorch's output, which the Rust/GPU test must reproduce to within 1/255.

Regenerate (from training/):
    python -m xrender_train.golden --out ../crates/gpu/tests/golden

Writes `<out>/2x/` and `<out>/1.5x/`, each a pack (manifest.json +
weights.bin) and `golden.json`:
    {"width": w, "height": h, "out_width": W, "out_height": H,
     "input": [r, g, b, r, g, b, ...],    # uint8, row by row
     "output": [...]}                      # uint8, the same at W x H

The weights are random but small (so few pixels clamp) and rounded to fp16
before computing the output, because packs store fp16. These are made-up
weights, not a trained model, so committing them is fine.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from .export import export_pack
from .model import ResidualUpscaler

CASES = {"2x": 2, "1.5x": 1.5}
SIZE = (16, 12)  # input width, height (even, so 1.5x works)


def golden_model(scale: int | float) -> ResidualUpscaler:
    torch.manual_seed(0)
    m = ResidualUpscaler(scale, channels=8, depth=3)
    with torch.no_grad():
        for conv in m.convs:
            conv.weight.normal_(0.0, 0.1)
            conv.bias.normal_(0.0, 0.05)
            for p in (conv.weight, conv.bias):
                p.copy_(p.half().float())  # what the pack will hold
    return m


def golden_io(model: ResidualUpscaler) -> dict:
    w, h = SIZE
    gen = torch.Generator().manual_seed(1)
    img = torch.randint(0, 256, (3, h, w), generator=gen, dtype=torch.uint8)
    with torch.no_grad():
        out = model(img.float().unsqueeze(0) / 255.0)[0].clamp(0, 1)
    out8 = (out * 255.0).round().to(torch.uint8)
    return {
        "width": w,
        "height": h,
        "out_width": out8.shape[-1],
        "out_height": out8.shape[-2],
        "input": img.permute(1, 2, 0).reshape(-1).tolist(),
        "output": out8.permute(1, 2, 0).reshape(-1).tolist(),
    }


def write(out: Path) -> None:
    for name, scale in CASES.items():
        m = golden_model(scale)
        export_pack(m, out / name, name=f"golden-{name}", game="test")
        with open(out / name / "golden.json", "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(golden_io(m)) + "\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    write(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
