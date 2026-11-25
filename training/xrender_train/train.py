"""Train the tiny residual upscaler on synthetic data and report PSNR vs bicubic.

Usage (from training/):
    python -m xrender_train.train                   # defaults, runs on CUDA if available
    python -m xrender_train.train --steps 300 --device cpu

Always trains in fp32: GTX 16xx cards have known fp16 problems in PyTorch.
"""

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import SyntheticPairs
from .metrics import psnr
from .model import ResidualUpscaler, bicubic


@dataclass
class TrainConfig:
    scale: int = 2
    channels: int = 16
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


@dataclass
class TrainResult:
    model: ResidualUpscaler
    psnr_bicubic: float
    psnr_model: float
    seconds: float


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def evaluate(model: ResidualUpscaler, val: SyntheticPairs, device: torch.device) -> tuple[float, float]:
    """Return (bicubic PSNR, model PSNR) on the full validation images."""
    model.eval()
    lr, hr = val.lr.to(device), val.hr.to(device)
    border = model.scale * 2
    out = (
        psnr(bicubic(lr, model.scale), hr, border),
        psnr(model(lr), hr, border),
    )
    model.train()
    return out


def train(cfg: TrainConfig, log=print) -> TrainResult:
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    train_set = SyntheticPairs(cfg.train_images, cfg.hr_size, cfg.scale, seed=cfg.seed)
    # Different seed range, so the validation images are never trained on.
    val_set = SyntheticPairs(cfg.val_images, cfg.hr_size, cfg.scale, seed=cfg.seed + 10_000)

    model = ResidualUpscaler(cfg.scale, cfg.channels, cfg.depth).to(device, torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps)

    log(f"device={device} params={sum(p.numel() for p in model.parameters())} "
        f"macs/lr_px={model.macs_per_lr_pixel()}")
    t0 = time.perf_counter()
    for step in range(1, cfg.steps + 1):
        lr, hr = train_set.batch(cfg.batch, cfg.lr_crop)
        lr, hr = lr.to(device), hr.to(device)
        loss = F.l1_loss(model(lr), hr)  # L1 keeps edges sharper than L2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % cfg.log_every == 0 or step == cfg.steps:
            pb, pm = evaluate(model, val_set, device)
            log(f"step {step:5d}  loss {loss.item():.4f}  val PSNR bicubic {pb:.2f} dB  model {pm:.2f} dB")

    pb, pm = evaluate(model, val_set, device)
    return TrainResult(model.cpu(), pb, pm, time.perf_counter() - t0)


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
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(r.model.state_dict(), args.save)
        print(f"saved {args.save}")
    if args.export:
        from .export import export_pack

        export_pack(r.model, args.export, name="synthetic-2x", game="synthetic")
        print(f"exported pack to {args.export}")
    return 0 if gain > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
