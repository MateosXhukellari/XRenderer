"""Ways to make an LR image from an HR one (#77, plan step 2).

A model only helps on the kind of LR it was trained on: the 1.5x pack trained on area-averaged LR is 5.7 dB
worse than bicubic on point-sampled LR (8 Poly Haven validation scenes). A game rendering at 720p draws each pixel from one point,
so training must see LR made the way the game's frames are.

Degradations (all take float (B, 3, H, W) HR and return (B, 3, h, w) LR):

- `area`: average each LR pixel's box of HR pixels. Soft, no aliasing.
  Same as `data.make_lr`, what every dataset so far used.
- `point`: one HR pixel per LR pixel, the one under the LR pixel's center.
  Like a game drawing at low resolution without anti-aliasing: hard,
  aliased edges.
- `bilinear`: blend the 4 HR pixels around the LR pixel's center, no
  prefilter. Between point and area.
- `blur-area`: a 3x3 binomial blur, then area. Softer than area, like a
  frame smoothed by temporal anti-aliasing (TAA).

A mix is written `point=3,area=1` (weights, any positive numbers) or just
`point` (weight 1). Each training sample draws one degradation from it.

H and W must be multiples of s, where scale = s/u (BLOCKS in model.py), so
crops cut on that grid degrade exactly like the whole image (blur-area
differs only within 1 HR pixel of the crop edge).
"""

import random
from collections.abc import Callable

import torch
import torch.nn.functional as F

from .model import BLOCKS, norm_scale

Degrade = Callable[[torch.Tensor, int | float], torch.Tensor]


def lr_size(h: int, w: int, scale: int | float) -> tuple[int, int]:
    u, s = BLOCKS[norm_scale(scale)]
    if h % s or w % s:
        raise ValueError(f"HR size {h}x{w} is not divisible by {s} (scale {scale})")
    return h // s * u, w // s * u


def area(hr: torch.Tensor, scale: int | float) -> torch.Tensor:
    return F.interpolate(hr, size=lr_size(*hr.shape[-2:], scale), mode="area")


def point(hr: torch.Tensor, scale: int | float) -> torch.Tensor:
    h, w = lr_size(*hr.shape[-2:], scale)
    s = float(norm_scale(scale))
    ys = ((torch.arange(h, dtype=torch.float64) + 0.5) * s).floor().long().to(hr.device)
    xs = ((torch.arange(w, dtype=torch.float64) + 0.5) * s).floor().long().to(hr.device)
    return hr[..., ys[:, None], xs[None, :]]


def bilinear(hr: torch.Tensor, scale: int | float) -> torch.Tensor:
    size = lr_size(*hr.shape[-2:], scale)
    return F.interpolate(hr, size=size, mode="bilinear", align_corners=False, antialias=False)


def blur_area(hr: torch.Tensor, scale: int | float) -> torch.Tensor:
    k = torch.tensor([1.0, 2.0, 1.0], dtype=hr.dtype, device=hr.device)
    k = (k[:, None] * k[None, :] / 16).expand(hr.shape[1], 1, 3, 3)
    blurred = F.conv2d(F.pad(hr, (1, 1, 1, 1), mode="replicate"), k, groups=hr.shape[1])
    return area(blurred, scale)


DEGRADATIONS: dict[str, Degrade] = {
    "area": area,
    "point": point,
    "bilinear": bilinear,
    "blur-area": blur_area,
}

DESCRIPTIONS = {
    "area": "area downscale",
    "point": "point-sampled (no anti-aliasing)",
    "bilinear": "bilinear, no prefilter",
    "blur-area": "3x3 binomial blur, then area downscale",
}


def degrade(hr: torch.Tensor, scale: int | float, name: str) -> torch.Tensor:
    """Make LR from float HR, (3, H, W) or (B, 3, H, W)."""
    if name not in DEGRADATIONS:
        raise ValueError(f"unknown degradation {name!r}; known: {', '.join(DEGRADATIONS)}")
    batched = hr.dim() == 4
    x = hr if batched else hr.unsqueeze(0)
    lr = DEGRADATIONS[name](x, scale)
    return lr if batched else lr.squeeze(0)


def parse_mix(spec: str) -> list[tuple[str, float]]:
    """`point=3,area=1` -> [("point", 3.0), ("area", 1.0)]. A bare name has weight 1."""
    mix: list[tuple[str, float]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        name, _, weight = part.partition("=")
        name = name.strip()
        if name not in DEGRADATIONS:
            raise ValueError(f"unknown degradation {name!r}; known: {', '.join(DEGRADATIONS)}")
        if any(n == name for n, _ in mix):
            raise ValueError(f"{name!r} is listed twice in {spec!r}")
        try:
            w = float(weight) if weight else 1.0
        except ValueError:
            raise ValueError(f"weight of {name!r} is not a number: {weight!r}") from None
        if not w > 0:
            raise ValueError(f"weight of {name!r} must be positive, got {w}")
        mix.append((name, w))
    if not mix:
        raise ValueError(f"no degradation in {spec!r}")
    return mix


def format_mix(mix: list[tuple[str, float]]) -> str:
    return ",".join(n if w == 1 else f"{n}={w:g}" for n, w in mix)


class Mixer:
    """Draws one degradation per sample from a weighted mix, reproducibly."""

    def __init__(self, mix: list[tuple[str, float]], seed: int) -> None:
        self.names = [n for n, _ in mix]
        self.weights = [w for _, w in mix]
        self._rng = random.Random(seed)

    def pick(self) -> str:
        return self._rng.choices(self.names, self.weights)[0]
