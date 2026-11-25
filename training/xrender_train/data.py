"""Paired low-res / high-res crops for training.

Terms:
- HR (high resolution): the target image, what the player should see.
- LR (low resolution): what the game renders when we turn the resolution
  down. The network's input.
- `scale`: HR size / LR size. It is an integer here (2x for the prototype;
  see docs/DECISIONS.md #1).

For synthetic data we make LR by averaging each `scale x scale` block of HR
pixels (a box filter). This is an assumption: a game rendering natively at
low resolution is usually sharper and more aliased than that. Real paired
Sekiro frames (issues #7 and #9) replace this.
"""

import torch
import torch.nn.functional as F

from .synthetic import synthetic_image


def make_lr(hr: torch.Tensor, scale: int) -> torch.Tensor:
    """Downscale a (..., C, H, W) image by `scale` with a box filter.

    H and W must be divisible by `scale`.
    """
    if scale < 1:
        raise ValueError("scale must be >= 1")
    h, w = hr.shape[-2:]
    if h % scale or w % scale:
        raise ValueError(f"HR size {h}x{w} is not divisible by scale {scale}")
    batched = hr.dim() == 4
    x = hr if batched else hr.unsqueeze(0)
    lr = F.avg_pool2d(x, scale)
    return lr if batched else lr.squeeze(0)


def random_pair_crop(
    lr: torch.Tensor,
    hr: torch.Tensor,
    lr_crop: int,
    scale: int,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cut aligned crops from a (C, h, w) LR image and its (C, h*s, w*s) HR image.

    The LR crop is `lr_crop` pixels square and the HR crop is
    `lr_crop * scale`. Both cover exactly the same region of the scene.
    """
    c, h, w = lr.shape
    if hr.shape != (c, h * scale, w * scale):
        raise ValueError(f"HR shape {tuple(hr.shape)} does not match LR {tuple(lr.shape)} x{scale}")
    if lr_crop <= 0 or lr_crop > min(h, w):
        raise ValueError(f"lr_crop {lr_crop} does not fit in LR image {h}x{w}")
    y = int(torch.randint(0, h - lr_crop + 1, (1,), generator=gen))
    x = int(torch.randint(0, w - lr_crop + 1, (1,), generator=gen))
    lr_patch = lr[:, y : y + lr_crop, x : x + lr_crop]
    hy, hx, hc = y * scale, x * scale, lr_crop * scale
    hr_patch = hr[:, hy : hy + hc, hx : hx + hc]
    return lr_patch, hr_patch


class SyntheticPairs:
    """A fixed pool of synthetic HR images (and their LR versions) to crop batches from.

    The pool is generated once, so later batches are cheap.
    """

    def __init__(self, n_images: int, hr_size: int, scale: int, seed: int) -> None:
        if hr_size % scale:
            raise ValueError("hr_size must be divisible by scale")
        gen = torch.Generator().manual_seed(seed)
        self.scale = scale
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
