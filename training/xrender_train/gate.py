"""Gate report for #9: does the model beat bicubic on real frames?

For each validation scene, upscale the full LR frame with bicubic and with
the model, and score both against the real HR render (PSNR, higher is
better). The report is Markdown, ready to paste into docs/DECISIONS.md.

Usage (from training/), on a state_dict saved by `train --save`:
    python -m xrender_train.gate --data ../data/sekiro --weights runs/m.pt --channels 16 --depth 3

FSR 1 is not in the table yet. Comparing against it is part of #9's "done
when" and is still to do.
"""

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from .metrics import psnr
from .model import ResidualUpscaler, bicubic
from .pairs import Scene, check_alignment, load_scene, scene_dirs, split_scenes, to_float


@dataclass
class SceneScore:
    name: str
    psnr_bicubic: float
    psnr_model: float

    @property
    def gain(self) -> float:
        return self.psnr_model - self.psnr_bicubic


@torch.no_grad()
def score_scenes(model: ResidualUpscaler, scenes: list[Scene], device: torch.device) -> list[SceneScore]:
    was_training = model.training
    model.eval()
    border = math.ceil(model.scale * 2)
    out = []
    for s in scenes:
        lr = to_float(s.lr).unsqueeze(0).to(device)
        hr = to_float(s.hr).unsqueeze(0).to(device)
        out.append(SceneScore(s.name, psnr(bicubic(lr, model.scale), hr, border), psnr(model(lr), hr, border)))
    model.train(was_training)
    return out


def report(scores: list[SceneScore], title: str) -> str:
    lines = [
        f"#### {title}",
        "",
        "| Scene | Bicubic | Model | Gain |",
        "|---|---|---|---|",
    ]
    for s in scores:
        lines.append(f"| {s.name} | {s.psnr_bicubic:.2f} dB | {s.psnr_model:.2f} dB | {s.gain:+.2f} dB |")
    n = len(scores)
    mb = sum(s.psnr_bicubic for s in scores) / n
    mm = sum(s.psnr_model for s in scores) / n
    wins = sum(s.gain > 0 for s in scores)
    lines += [
        f"| **mean** | {mb:.2f} dB | {mm:.2f} dB | {mm - mb:+.2f} dB |",
        "",
        f"The model beats bicubic on {wins} of {n} validation scenes. FSR 1 not compared yet.",
    ]
    return "\n".join(lines) + "\n"


def load_checked(root: Path, max_shift: int = 2, log=print) -> list[Scene]:
    """Load every scene under `root`, skipping (and reporting) misaligned ones."""
    good = []
    for d in scene_dirs(root):
        s = load_scene(d)
        dy, dx, err = check_alignment(s.lr, s.hr, s.meta.scale, max_shift)
        if (dy, dx) != (0, 0):
            log(f"skip {s.name}: HR is shifted by ({dy}, {dx}) LR pixels; the camera moved between shots")
            continue
        log(f"ok   {s.name}: aligned, mean abs diff {err:.4f}")
        good.append(s)
    if not good:
        raise ValueError(f"no usable scenes under {root}")
    return good


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="folder of scene folders")
    p.add_argument("--weights", type=Path, required=True, help="state_dict from `train --save`")
    p.add_argument("--channels", type=int, default=16)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0, help="must match the training run, so the split matches")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    scenes = load_checked(args.data)
    _, val = split_scenes(scenes, args.val_fraction, args.seed)
    model = ResidualUpscaler(val[0].meta.scale, args.channels, args.depth)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    scores = score_scenes(model.to(args.device), val, torch.device(args.device))
    print()
    print(report(scores, f"{args.channels}x{args.depth} on {args.data.name}, {len(val)} validation scenes"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
