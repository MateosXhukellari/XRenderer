"""Train the tiny residual upscaler and report PSNR vs bicubic.

Usage (from training/):
    python -m xrender_train.train                   # synthetic data, CUDA if available
    python -m xrender_train.train --steps 300 --device cpu
    python -m xrender_train.train --data ../data/polyhaven --save runs/m.pt   # scenes on disk
    # LR made from hr.png on the fly, drawn per sample from a weighted mix (#77):
    python -m xrender_train.train --data ../data/polyhaven-1.5x --channels 32 --degrade point=3,area=1
    # plus rendered no-AA shape pairs with hard edges, 40% of each batch (#86):
    python -m xrender_train.train --data ../data/polyhaven-1.5x --channels 32 --degrade point=3,area=1 --shapes 0.4

With --data, scenes are split into train and validation by whole scene, and a
gate report (per-scene PSNR vs bicubic) is printed at the end. With --degrade,
the PSNR logged during training is the unweighted mean over the degradations
in the mix, and the final gate report scores all of degrade.py's
degradations, not only the trained ones (gate.py has the rule).
With --shapes, that share of each batch is rendered pairs (render.py)
textured from the training scenes, and a "rendered shapes" row (textured
from the validation scenes) is added to validation and to the gate.

Always trains in fp32: GTX 16xx cards have known fp16 problems in PyTorch.
"""

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import SyntheticPairs
from .gate import DegradationScore, gate_passed, gate_report, load_checked, score_degradations, score_scenes
from .metrics import psnr
from .degrade import DEGRADATIONS, Mixer, format_mix, parse_mix
from .pairs import RealPairs, degrade_scenes, split_scenes
from .render import render_scenes
from .model import ResidualUpscaler, bicubic, norm_scale


@dataclass
class TrainConfig:
    scale: float = 2.0  # synthetic data only; real scenes carry their own (2 or 1.5)
    channels: int = 16  # 1.5x: use 32 (DECISIONS #1: block 32x3)
    depth: int = 3
    steps: int = 2000
    batch: int = 32
    lr_crop: int = 32
    learning_rate: float = 2e-3
    train_images: int = 256
    val_images: int = 16
    hr_size: int = 128
    seed: int = 0
    device: str = "auto"
    log_every: int = 200
    data: str = ""  # folder of real scene folders; empty = synthetic data
    val_fraction: float = 0.2  # share of real scenes held out for validation
    degrade: str = ""  # with data: LR from hr.png, e.g. "point=3,area=1"; empty = the scenes' lr.png
    shapes: float = 0.0  # with data: share of each batch from rendered no-AA shape pairs (#86)
    shapes_count: int = 128  # rendered pairs for training (validation gets a quarter)
    shapes_size: int = 256  # LR size of each rendered pair
    shapes_ssaa: int = 1  # HR samples per pixel per axis: 1 = no-AA HR, 4 = supersampled (smooth) HR


@dataclass
class TrainResult:
    model: ResidualUpscaler
    psnr_bicubic: float
    psnr_model: float
    seconds: float
    report: str = ""  # gate report (Markdown), real data only
    gate_passed: bool | None = None  # real data only


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def evaluate(model: ResidualUpscaler, val: SyntheticPairs, device: torch.device) -> tuple[float, float]:
    """Return (bicubic PSNR, model PSNR) on the full validation images."""
    model.eval()
    lr, hr = val.lr.to(device), val.hr.to(device)
    border = math.ceil(model.scale * 2)
    out = (
        psnr(bicubic(lr, model.scale), hr, border),
        psnr(model(lr), hr, border),
    )
    model.train()
    return out


def train(cfg: TrainConfig, log=print) -> TrainResult:
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    if cfg.degrade and not cfg.data:
        raise ValueError("--degrade needs --data (synthetic data is always area-downscaled)")
    if not 0.0 <= cfg.shapes < 1.0:
        raise ValueError(f"--shapes {cfg.shapes}: a share of the batch, from 0 up to (not including) 1")
    if cfg.shapes and not cfg.data:
        raise ValueError("--shapes needs --data (its hr.png are the shapes' textures)")
    shape_set = None
    if cfg.data:
        train_scenes, val_scenes = split_scenes(load_checked(Path(cfg.data), log=log), cfg.val_fraction, cfg.seed)
        mix = parse_mix(cfg.degrade) if cfg.degrade else []
        train_set = RealPairs(train_scenes, seed=cfg.seed, mixer=Mixer(mix, cfg.seed) if mix else None)
        scale = train_set.scale
        log(f"real data: {len(train_scenes)} train scenes, {len(val_scenes)} validation scenes, scale {scale}")
        if mix:
            log(f"LR made from hr.png, mix {format_mix(mix)}")
            val_sets = {n: degrade_scenes(val_scenes, n) for n, _ in mix}
        else:
            val_sets = {"": val_scenes}
        if cfg.shapes:
            # Textures split like the scenes, so validation shapes show unseen textures.
            train_shapes = render_scenes([s.hr for s in train_scenes], cfg.shapes_count, cfg.shapes_size, scale, cfg.seed, cfg.shapes_ssaa)
            val_shapes = render_scenes(
                [s.hr for s in val_scenes], max(1, cfg.shapes_count // 4), cfg.shapes_size, scale, cfg.seed + 10_000, cfg.shapes_ssaa
            )
            shape_set = RealPairs(train_shapes, seed=cfg.seed + 1)
            val_sets["shapes"] = val_shapes
            log(f"rendered shapes: {len(train_shapes)} train, {len(val_shapes)} validation, {cfg.shapes:.0%} of each batch")

        def validate(m: ResidualUpscaler) -> tuple[float, float]:
            scores = [x for v in val_sets.values() for x in score_scenes(m, v, device, fsr=False)]
            n = len(scores)
            return sum(x.psnr_bicubic for x in scores) / n, sum(x.psnr_model for x in scores) / n
    else:
        scale = norm_scale(cfg.scale)
        train_set = SyntheticPairs(cfg.train_images, cfg.hr_size, scale, seed=cfg.seed)
        # Different seed range, so the validation images are never trained on.
        val_set = SyntheticPairs(cfg.val_images, cfg.hr_size, scale, seed=cfg.seed + 10_000)

        def validate(m: ResidualUpscaler) -> tuple[float, float]:
            return evaluate(m, val_set, device)

    model = ResidualUpscaler(scale, cfg.channels, cfg.depth).to(device, torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps)

    log(f"device={device} params={sum(p.numel() for p in model.parameters())} "
        f"macs/lr_px={model.macs_per_lr_pixel()}")
    t0 = time.perf_counter()
    for step in range(1, cfg.steps + 1):
        n_shapes = round(cfg.batch * cfg.shapes) if shape_set else 0
        lr, hr = train_set.batch(cfg.batch - n_shapes, cfg.lr_crop)
        if n_shapes:
            slr, shr = shape_set.batch(n_shapes, cfg.lr_crop)
            lr, hr = torch.cat([lr, slr]), torch.cat([hr, shr])
        lr, hr = lr.to(device), hr.to(device)
        loss = F.l1_loss(model(lr), hr)  # L1 keeps edges sharper than L2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % cfg.log_every == 0 or step == cfg.steps:
            pb, pm = validate(model)
            log(f"step {step:5d}  loss {loss.item():.4f}  val PSNR bicubic {pb:.2f} dB  model {pm:.2f} dB")

    pb, pm = validate(model)
    seconds = time.perf_counter() - t0
    gate, passed = "", None
    if cfg.data:
        title = f"{cfg.channels}x{cfg.depth}, {cfg.steps} steps, {len(val_scenes)} validation scenes"
        if mix:
            title += f", trained on {format_mix(mix)}"
        results = score_degradations(model, val_scenes, device, list(DEGRADATIONS) if mix else [""])
        if "shapes" in val_sets:
            results.append(DegradationScore("shapes", score_scenes(model, val_sets["shapes"], device)))
        gate, passed = gate_report(results, title), gate_passed(results)
    return TrainResult(model.cpu(), pb, pm, seconds, gate, passed)


def main(argv: list[str] | None = None) -> int:
    defaults = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, value in vars(defaults).items():
        p.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    p.add_argument("--save", type=Path, help="save the trained state_dict (.pt) here")
    p.add_argument("--export", type=Path, help="export a model pack to this directory")
    args = p.parse_args(argv)
    cfg = TrainConfig(**{k: getattr(args, k) for k in vars(defaults)})

    r = train(cfg)
    gain = r.psnr_model - r.psnr_bicubic
    print(f"\nRESULT  bicubic {r.psnr_bicubic:.2f} dB  model {r.psnr_model:.2f} dB  "
          f"gain {gain:+.2f} dB  ({r.seconds:.0f} s)")
    if r.report:
        print("\n" + r.report)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(r.model.state_dict(), args.save)
        print(f"saved {args.save}")
    if args.export:
        from .export import export_pack

        game = Path(cfg.data).name if cfg.data else "synthetic"
        export_pack(r.model, args.export, name=f"{game}-{r.model.scale}x", game=game)
        print(f"exported pack to {args.export}")
    return 0 if gain > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
