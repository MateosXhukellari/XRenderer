"""#55 / DECISIONS #1: how should the model upscale 1.5x (720p -> 1080p)?

Trains each candidate on the same scenes and prints quality (PSNR vs
bicubic on held-out scenes) and cost (MACs per input pixel, and eager
PyTorch ms for a 1280x720 -> 1920x1080 frame, an upper bound like #6).

Usage (from training/):
    python -m xrender_train.scale_study --data ../data/polyhaven

The scenes' HR images (1920x1080) are used as targets. LR is made here by
area-averaging HR down to 2/3 size (1280x720), so any 2x scene folder works
and no 1.5x dataset is needed. Every candidate is residual over bicubic:
untrained, it outputs exactly bicubic (or, for up2down, bicubic 2x then
downscaled).

Candidates (DECISIONS #1 lists the first two; "block" is new):
- post     bicubic to 1080p, then a same-size correction net at 1080p.
- up2down  the current 2x model to 1440p, then downscale to 1080p.
- block    1.5 = 3/2: each 2x2 block of LR pixels becomes one 3x3 block of
           HR pixels. pixel_unshuffle(2) stacks each 2x2 block into 12
           channels, the convs run at a quarter of the LR pixels, and
           pixel_shuffle(3) spreads 27 channels into a 3x3 RGB block.
"""

import argparse
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .metrics import psnr
from .model import ResidualUpscaler
from .pairs import load_scene, scene_dirs, to_float

LR_SIZE = (720, 1280)  # (height, width)
HR_SIZE = (1080, 1920)


def bicubic_to(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="bicubic", align_corners=False)


def make_lr15(hr: torch.Tensor) -> torch.Tensor:
    """(N, 3, H, W) -> (N, 3, 2H/3, 2W/3) by area averaging."""
    h, w = hr.shape[-2:]
    return F.interpolate(hr, size=(h * 2 // 3, w * 2 // 3), mode="area")


def convs(dims: list[int]) -> nn.ModuleList:
    layers = nn.ModuleList(
        nn.Conv2d(i, o, 3, padding=1, padding_mode="replicate") for i, o in zip(dims[:-1], dims[1:])
    )
    nn.init.zeros_(layers[-1].weight)  # untrained = the base image
    nn.init.zeros_(layers[-1].bias)
    return layers


def run_convs(layers: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
    for conv in layers[:-1]:
        x = F.relu(conv(x))
    return layers[-1](x)


def conv_macs(layers: nn.ModuleList) -> int:
    return sum(c.in_channels * c.out_channels * 9 for c in layers)


class Post(nn.Module):
    """Bicubic to HR size, then a correction at HR resolution."""

    def __init__(self, channels: int, depth: int) -> None:
        super().__init__()
        self.layers = convs([3] + [channels] * (depth - 1) + [3])

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        h, w = lr.shape[-2:]
        base = bicubic_to(lr, (h * 3 // 2, w * 3 // 2))
        return base + run_convs(self.layers, base)

    def macs_per_lr_pixel(self) -> float:
        return conv_macs(self.layers) * 2.25  # runs on 2.25x as many pixels


class Up2Down(nn.Module):
    """The integer 2x model, then downscale 2x -> 1.5x (bicubic, antialiased)."""

    def __init__(self, channels: int, depth: int) -> None:
        super().__init__()
        self.net = ResidualUpscaler(2, channels, depth)

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        h, w = lr.shape[-2:]
        up = self.net(lr)
        return F.interpolate(up, size=(h * 3 // 2, w * 3 // 2), mode="bicubic", align_corners=False, antialias=True)

    def macs_per_lr_pixel(self) -> float:
        return float(self.net.macs_per_lr_pixel())


class Block(nn.Module):
    """2x2 LR block -> 3x3 HR block, convs at a quarter of the LR pixels."""

    def __init__(self, channels: int, depth: int) -> None:
        super().__init__()
        self.layers = convs([12] + [channels] * (depth - 1) + [27])

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        h, w = lr.shape[-2:]
        if h % 2 or w % 2:
            raise ValueError(f"block needs even LR sizes, got {w}x{h}")
        base = bicubic_to(lr, (h * 3 // 2, w * 3 // 2))
        res = F.pixel_shuffle(run_convs(self.layers, F.pixel_unshuffle(lr, 2)), 3)
        return base + res

    def macs_per_lr_pixel(self) -> float:
        return conv_macs(self.layers) / 4  # runs on 1/4 of the LR pixels


KINDS = {"post": Post, "up2down": Up2Down, "block": Block}

# Two cost tiers: about the 16x3 default (~4.5k MACs per LR pixel) and ~20k.
DEFAULT_CONFIGS = "post:12x3,up2down:16x3,block:32x3,post:20x4,up2down:32x4,block:56x4"


def parse_configs(text: str) -> list[tuple[str, int, int]]:
    out = []
    for item in text.split(","):
        kind, size = item.split(":")
        c, d = size.lower().split("x")
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}; one of {sorted(KINDS)}")
        out.append((kind, int(c), int(d)))
    return out


def random_crops(
    lrs: list[torch.Tensor], hrs: list[torch.Tensor], batch: int, lr_crop: int, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aligned crops. LR offsets are even, so HR offsets (x1.5) are whole pixels
    and 2x2 LR blocks line up with 3x3 HR blocks."""
    if lr_crop % 2:
        raise ValueError("lr_crop must be even")
    lb, hb = [], []
    for i in torch.randint(0, len(lrs), (batch,), generator=gen).tolist():
        lr, hr = lrs[i], hrs[i]
        h, w = lr.shape[-2:]
        y = 2 * int(torch.randint(0, (h - lr_crop) // 2 + 1, (1,), generator=gen))
        x = 2 * int(torch.randint(0, (w - lr_crop) // 2 + 1, (1,), generator=gen))
        lb.append(lr[:, y : y + lr_crop, x : x + lr_crop])
        hy, hx, hc = y * 3 // 2, x * 3 // 2, lr_crop * 3 // 2
        hb.append(hr[:, hy : hy + hc, hx : hx + hc])
    return to_float(torch.stack(lb)), to_float(torch.stack(hb))


@torch.no_grad()
def score(model: nn.Module, lrs, hrs, device) -> float:
    model.eval()
    vals = [
        psnr(model(to_float(lr).unsqueeze(0).to(device)), to_float(hr).unsqueeze(0).to(device), 3)
        for lr, hr in zip(lrs, hrs)
    ]
    model.train()
    return sum(vals) / len(vals)


@torch.no_grad()
def time_ms(model: nn.Module, device: torch.device, iters: int = 20) -> float:
    if device.type != "cuda":
        return float("nan")
    model.eval()
    x = torch.rand(1, 3, *LR_SIZE, device=device)
    for _ in range(3):
        model(x)
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t = time.perf_counter()
        model(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    model.train()
    return statistics.median(times)


@dataclass
class Row:
    name: str
    macs: float
    psnr: float
    gain: float
    ms: float


def study(
    data: Path, configs: list[tuple[str, int, int]], steps: int, batch: int, lr_crop: int,
    val_fraction: float, seed: int, device: torch.device, log=print, learning_rate: float = 2e-3,
) -> tuple[float, list[Row]]:
    hrs = [load_scene(d).hr for d in scene_dirs(data)]
    if len(hrs) < 2:
        raise ValueError(f"need at least 2 scenes under {data}")
    lrs = [(make_lr15(to_float(h).unsqueeze(0))[0] * 255).round().to(torch.uint8) for h in hrs]
    order = torch.randperm(len(hrs), generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = max(1, round(len(hrs) * val_fraction))
    val = order[:n_val]
    train = order[n_val:]
    tl, th = [lrs[i] for i in train], [hrs[i] for i in train]
    vl, vh = [lrs[i] for i in val], [hrs[i] for i in val]
    log(f"{len(train)} train / {len(val)} validation scenes, LR {LR_SIZE[1]}x{LR_SIZE[0]} -> HR {HR_SIZE[1]}x{HR_SIZE[0]}")

    base = score(Post(4, 2).to(device), vl, vh, device)  # untrained Post = plain bicubic
    log(f"bicubic: {base:.2f} dB")
    rows = [Row("bicubic", 0.0, base, 0.0, time_ms(Post(4, 2).to(device), device))]
    for kind, c, d in configs:
        torch.manual_seed(seed)
        model = KINDS[kind](c, d).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=learning_rate)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        gen = torch.Generator().manual_seed(seed)
        t0 = time.perf_counter()
        for _ in range(steps):
            x, y = random_crops(tl, th, batch, lr_crop, gen)
            loss = F.l1_loss(model(x.to(device)), y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        p = score(model, vl, vh, device)
        row = Row(f"{kind} {c}x{d}", model.macs_per_lr_pixel(), p, p - base, time_ms(model, device))
        log(f"{row.name}: {p:.2f} dB ({row.gain:+.2f}), {row.macs:,.0f} MACs/LR px, "
            f"{row.ms:.2f} ms, trained in {time.perf_counter() - t0:.0f} s")
        rows.append(row)
    return base, rows


def table(rows: list[Row]) -> str:
    lines = [
        "| Candidate | MACs per LR pixel | GMAC per 720p frame | Val PSNR | Gain | PyTorch ms (720p -> 1080p) |",
        "|---|---|---|---|---|---|",
    ]
    px = LR_SIZE[0] * LR_SIZE[1]
    for r in rows:
        lines.append(f"| {r.name} | {r.macs:,.0f} | {r.macs * px / 1e9:.1f} | {r.psnr:.2f} dB | "
                     f"{r.gain:+.2f} dB | {r.ms:.2f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="scene folders with 1920x1080 hr.png")
    p.add_argument("--configs", default=DEFAULT_CONFIGS, help="kind:CxD,... (kinds: post, up2down, block)")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr-crop", type=int, default=48, help="even")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--learning-rate", type=float, default=2e-3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    _, rows = study(args.data, parse_configs(args.configs), args.steps, args.batch, args.lr_crop,
                    args.val_fraction, args.seed, torch.device(args.device), learning_rate=args.learning_rate)
    print("\n" + table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
