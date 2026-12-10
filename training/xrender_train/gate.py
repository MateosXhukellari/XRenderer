"""Gate report for #9: does the model beat bicubic?

For each validation scene, upscale the full LR frame with bicubic and with
the model, and score both against HR (PSNR, higher is better). The report is
Markdown, ready to paste into docs/DECISIONS.md.

With --degrade, LR is remade from hr.png by each named degradation
(degrade.py), and the report has one row per degradation. The gate rule
(#79): the model's mean must not be more than MAX_LOSS_DB below bicubic on
any of them, because we don't know exactly how each game's frames look and a
model must never make a game look worse than bicubic. The exit code is 1
when the gate fails.

Usage (from training/), on a state_dict saved by `train --save`:
    python -m xrender_train.gate --data ../data/polyhaven-1.5x --weights runs/m.pt --channels 32 --degrade all

FSR 1 (fsr.py, #81) is the second baseline: its EASU upscale without the
RCAS sharpening pass, because RCAS lowers PSNR on all but the blurred LR
(8 Poly Haven scenes, 1.5x: point -3.6 dB, area -0.6). The gate rule is
against bicubic only; the FSR 1 column shows where the model stands.
"""

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from .degrade import DEGRADATIONS, DESCRIPTIONS
from .fsr import fsr1
from .metrics import psnr
from .model import ResidualUpscaler, bicubic
from .pairs import Scene, check_alignment, degrade_scenes, load_scene, scene_dirs, split_scenes, to_float

MAX_LOSS_DB = 0.1  # the model may trail bicubic by at most this, on every degradation


@dataclass
class SceneScore:
    name: str
    psnr_bicubic: float
    psnr_model: float
    psnr_fsr: float | None = None  # FSR 1 EASU; None when not scored

    @property
    def gain(self) -> float:
        return self.psnr_model - self.psnr_bicubic


@torch.no_grad()
def score_scenes(
    model: ResidualUpscaler, scenes: list[Scene], device: torch.device, fsr: bool = True
) -> list[SceneScore]:
    """PSNR of bicubic, the model and (if `fsr`) FSR 1 EASU against HR, per scene."""
    was_training = model.training
    model.eval()
    border = math.ceil(model.scale * 2)
    out = []
    for s in scenes:
        lr = to_float(s.lr).unsqueeze(0).to(device)
        hr = to_float(s.hr).unsqueeze(0).to(device)
        out.append(SceneScore(
            s.name,
            psnr(bicubic(lr, model.scale), hr, border),
            psnr(model(lr), hr, border),
            psnr(fsr1(lr, model.scale, sharpness=None), hr, border) if fsr else None,
        ))
    model.train(was_training)
    return out


def _mean(values: list[float | None]) -> float | None:
    return None if any(v is None for v in values) else sum(values) / len(values)  # type: ignore[arg-type]


def report(scores: list[SceneScore], title: str) -> str:
    has_fsr = all(s.psnr_fsr is not None for s in scores)
    fsr_head = " FSR 1 |" if has_fsr else ""
    lines = [
        f"#### {title}",
        "",
        f"| Scene | Bicubic |{fsr_head} Model | Gain |",
        "|---|---|---|---|" + ("---|" if has_fsr else ""),
    ]
    for s in scores:
        fsr = f" {s.psnr_fsr:.2f} dB |" if has_fsr else ""
        lines.append(f"| {s.name} | {s.psnr_bicubic:.2f} dB |{fsr} {s.psnr_model:.2f} dB | {s.gain:+.2f} dB |")
    n = len(scores)
    mb = sum(s.psnr_bicubic for s in scores) / n
    mm = sum(s.psnr_model for s in scores) / n
    mf = _mean([s.psnr_fsr for s in scores])
    wins = sum(s.gain > 0 for s in scores)
    fsr = f" {mf:.2f} dB |" if has_fsr else ""
    lines += [
        f"| **mean** | {mb:.2f} dB |{fsr} {mm:.2f} dB | {mm - mb:+.2f} dB |",
        "",
        f"The model beats bicubic on {wins} of {n} validation scenes"
        + (f" and FSR 1 on {sum(s.psnr_model > s.psnr_fsr for s in scores)}." if has_fsr else "."),  # type: ignore[operator]
    ]
    return "\n".join(lines) + "\n"


@dataclass
class DegradationScore:
    name: str  # a degrade.py name, "" for the scenes' own lr.png, or "shapes" (render.py, #86)
    scores: list[SceneScore]

    @property
    def label(self) -> str:
        if self.name == "shapes":
            return "rendered shapes (no-AA LR, #86)"
        return DESCRIPTIONS[self.name] if self.name else "lr.png as stored"

    @property
    def psnr_bicubic(self) -> float:
        return sum(s.psnr_bicubic for s in self.scores) / len(self.scores)

    @property
    def psnr_model(self) -> float:
        return sum(s.psnr_model for s in self.scores) / len(self.scores)

    @property
    def psnr_fsr(self) -> float | None:
        return _mean([s.psnr_fsr for s in self.scores])

    @property
    def gain(self) -> float:
        return self.psnr_model - self.psnr_bicubic

    @property
    def passed(self) -> bool:
        return self.gain >= -MAX_LOSS_DB


def parse_names(spec: str) -> list[str]:
    """`all` -> every degradation; `point,area` -> those; empty -> [""] (lr.png as stored)."""
    if spec.strip() == "all":
        return list(DEGRADATIONS)
    names = [n.strip() for n in spec.split(",") if n.strip()]
    for n in names:
        if n not in DEGRADATIONS:
            raise ValueError(f"unknown degradation {n!r}; known: {', '.join(DEGRADATIONS)}, or all")
    return names or [""]


def score_degradations(
    model: ResidualUpscaler, scenes: list[Scene], device: torch.device, names: list[str]
) -> list[DegradationScore]:
    return [
        DegradationScore(n, score_scenes(model, degrade_scenes(scenes, n) if n else scenes, device))
        for n in names
    ]


def gate_passed(results: list[DegradationScore]) -> bool:
    return all(r.passed for r in results)


def gate_report(results: list[DegradationScore], title: str) -> str:
    """A summary row per degradation with the gate verdict, then each per-scene table."""
    lines = [
        f"### {title}",
        "",
        "| LR | Bicubic | FSR 1 | Model | Gain | vs FSR 1 | Gate |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        verdict = "pass" if r.passed else "**FAIL**"
        f = r.psnr_fsr
        fsr, vs = (f"{f:.2f} dB", f"{r.psnr_model - f:+.2f} dB") if f is not None else ("-", "-")
        lines.append(
            f"| {r.label} | {r.psnr_bicubic:.2f} dB | {fsr} | {r.psnr_model:.2f} dB | {r.gain:+.2f} dB | {vs} | {verdict} |"
        )
    ok = gate_passed(results)
    lines += [
        "",
        f"Gate {'PASSED' if ok else 'FAILED'}: the model may trail bicubic by at most "
        f"{MAX_LOSS_DB} dB on each LR above (mean over {len(results[0].scores)} validation scenes).",
        "",
    ]
    parts = ["\n".join(lines)]
    parts += [report(r.scores, f"{title}, LR {r.label}") for r in results]
    return "\n".join(parts)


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
    p.add_argument("--degrade", default="", help="all, or names like point,area; empty = lr.png as stored")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    scenes = load_checked(args.data)
    _, val = split_scenes(scenes, args.val_fraction, args.seed)
    model = ResidualUpscaler(val[0].meta.scale, args.channels, args.depth)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    results = score_degradations(model.to(args.device), val, torch.device(args.device), parse_names(args.degrade))
    print()
    print(gate_report(results, f"{args.channels}x{args.depth} on {args.data.name}, {len(val)} validation scenes"))
    return 0 if gate_passed(results) else 1


if __name__ == "__main__":
    sys.exit(main())
