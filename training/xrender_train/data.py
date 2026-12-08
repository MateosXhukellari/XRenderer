"""Paired low-res / high-res crops for training.

Terms:
- HR (high resolution): the target image, what the player should see.
- LR (low resolution): what the game renders when we turn the resolution
  down. The network's input.
- `scale`: HR size / LR size: 2, 3, 4, or 1.5 (DECISIONS #1: each 2x2 LR
  block maps to a 3x3 HR block).

For synthetic data we make LR by averaging HR pixels over each LR pixel's
area (a box filter; for 2x, each 2x2 block). This is an assumption: a game rendering natively at
low resolution is usually sharper and more aliased than that. Real paired
Sekiro frames (issues #7 and #9) replace this.
"""

import torch
import torch.nn.functional as F

from .model import BLOCKS, norm_scale
from .synthetic import synthetic_image


def make_lr(hr: torch.Tensor, scale: int | float) -> torch.Tensor:
    """Downscale a (..., C, H, W) image by `scale` with a box (area) filter.

    H and W must be divisible by s, where scale = s/u (BLOCKS in model.py).
    """
    if float(scale).is_integer() and scale == 1:
        return hr
    u, s = BLOCKS[norm_scale(scale)]
    h, w = hr.shape[-2:]
    if h % s or w % s:
        raise ValueError(f"HR size {h}x{w} is not divisible by {s} (scale {scale})")
    batched = hr.dim() == 4
    x = hr if batched else hr.unsqueeze(0)
    if u == 1:
        lr = F.avg_pool2d(x, s)
    else:
        lr = F.interpolate(x, size=(h // s * u, w // s * u), mode="area")
    return lr if batched else lr.squeeze(0)


def random_pair_crop(
    lr: torch.Tensor,
    hr: torch.Tensor,
    lr_crop: int,
    scale: int | float,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cut aligned crops from a (C, h, w) LR image and its (C, h*scale, w*scale) HR image.

    The LR crop is `lr_crop` pixels square and the HR crop is
    `lr_crop * scale`. Both cover exactly the same region of the scene. For
    1.5x, LR offsets and `lr_crop` are even, so 2x2 LR blocks line up with
    3x3 HR blocks.
    """
    u, s = BLOCKS[norm_scale(scale)]
    c, h, w = lr.shape
    if hr.shape != (c, h // u * s, w // u * s) or h % u or w % u:
        raise ValueError(f"HR shape {tuple(hr.shape)} does not match LR {tuple(lr.shape)} x{scale}")
    if lr_crop <= 0 or lr_crop > min(h, w) or lr_crop % u:
        raise ValueError(f"lr_crop {lr_crop} does not fit in LR image {h}x{w} (must be a multiple of {u})")
    y = u * int(torch.randint(0, (h - lr_crop) // u + 1, (1,), generator=gen))
    x = u * int(torch.randint(0, (w - lr_crop) // u + 1, (1,), generator=gen))
    lr_patch = lr[:, y : y + lr_crop, x : x + lr_crop]
    hy, hx, hc = y // u * s, x // u * s, lr_crop // u * s
    hr_patch = hr[:, hy : hy + hc, hx : hx + hc]
    return lr_patch, hr_patch


class SyntheticPairs:
    """A fixed pool of synthetic HR images (and their LR versions) to crop batches from.

    The pool is generated once, so later batches are cheap.
    """

    def __init__(self, n_images: int, hr_size: int, scale: int | float, seed: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        self.scale = norm_scale(scale)  # make_lr below checks hr_size fits
        self.hr = torch.stack([synthetic_image(hr_size, gen) for _ in range(n_images)])
        self.lr = make_lr(self.hr, scale)
        self._gen = torch.Generator().manual_seed(seed + 1)

    def __len__(self) -> int:
        return self.hr.shape[0]

    def batch(self, batch_size: int, lr_crop: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (LR, HR) batches of shape (B, 3, c, c) and (B, 3, c*s, c*s)."""
        idx = torch.randint(0, len(self), (batch_size,), generator=self._gen)
        pairs = [
            random_pair_crop(self.lr[i], self.hr[i], lr_crop, self.scale, self._gen)
            for i in idx.tolist()
        ]
        lr = torch.stack([p[0] for p in pairs])
        hr = torch.stack([p[1] for p in pairs])
        return lr, hr
