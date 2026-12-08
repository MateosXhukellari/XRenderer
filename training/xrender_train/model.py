"""Tiny residual upscaler: bicubic upscale + a small learned correction.

    LR ──┬───────────────── bicubic x(s/u) ──────────────────┐
         │                                                   + ──> HR estimate
         └─ pixel_unshuffle(u) ─ conv3x3 ─ReLU─ ... ─ conv3x3 ─ pixel_shuffle(s)

The scale is s/u: each u x u block of LR pixels becomes one s x s block of
HR pixels (DECISIONS #1, #55).
- Integer scales (2, 3, 4): u = 1, s = scale. The convs run at LR resolution.
- 1.5x (720p -> 1080p): u = 2, s = 3. `pixel_unshuffle(2)` stacks each 2x2
  LR block into 12 channels, so the convs run at a quarter of the LR pixels.
  LR width and height must be even.
- The last conv outputs 3*s*s channels. `pixel_shuffle(s)` rearranges each
  position's s*s groups of 3 channels into an s x s block of RGB pixels.
- The last conv is zero-initialised, so an untrained model is exactly
  bicubic. The network can only learn a correction on top of it; it cannot
  invent a new image (see the non-goals).
- Padding is "replicate" (clamp to edge). In HLSL this is the same as reading
  with clamped coordinates, which is easy to match.

The runtime (#14) must reproduce this exactly, including PyTorch's bicubic
(a = -0.75, align_corners=False, edge-clamped). See docs/PACK_FORMAT.md.
"""

import torch
import torch.nn.functional as F
from torch import nn


# scale -> (unshuffle u, shuffle s), scale = s / u
BLOCKS: dict[int | float, tuple[int, int]] = {2: (1, 2), 3: (1, 3), 4: (1, 4), 1.5: (2, 3)}


def norm_scale(scale: int | float) -> int | float:
    """2.0 -> 2, 1.5 -> 1.5. Raises for scales the model can't do."""
    v = int(scale) if float(scale).is_integer() else float(scale)
    if v not in BLOCKS:
        raise ValueError(f"scale must be one of {sorted(BLOCKS)}, got {scale}")
    return v


def out_size(h: int, w: int, scale: int | float) -> tuple[int, int]:
    return round(h * scale), round(w * scale)


class ResidualUpscaler(nn.Module):
    def __init__(self, scale: int | float = 2, channels: int = 16, depth: int = 3) -> None:
        super().__init__()
        if depth < 2 or channels < 1:
            raise ValueError("need depth >= 2, channels >= 1")
        self.scale = norm_scale(scale)
        self.unshuffle, self.shuffle = BLOCKS[self.scale]
        u, s = self.unshuffle, self.shuffle
        dims = [3 * u * u] + [channels] * (depth - 1) + [3 * s * s]
        self.convs = nn.ModuleList(
            nn.Conv2d(i, o, 3, padding=1, padding_mode="replicate")
            for i, o in zip(dims[:-1], dims[1:])
        )
        nn.init.zeros_(self.convs[-1].weight)
        nn.init.zeros_(self.convs[-1].bias)

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        h, w = lr.shape[-2:]
        u = self.unshuffle
        if h % u or w % u:
            raise ValueError(f"{self.scale}x needs LR sizes divisible by {u}, got {w}x{h}")
        base = bicubic(lr, self.scale)
        x = F.pixel_unshuffle(lr, u) if u > 1 else lr
        for conv in self.convs[:-1]:
            x = F.relu(conv(x))
        residual = F.pixel_shuffle(self.convs[-1](x), self.shuffle)
        return base + residual

    def macs_per_lr_pixel(self) -> float:
        """Multiply-accumulates per input pixel (convolutions only)."""
        per_position = sum(c.in_channels * c.out_channels * 9 for c in self.convs)
        return per_position / (self.unshuffle * self.unshuffle)


def bicubic(lr: torch.Tensor, scale: int | float) -> torch.Tensor:
    """The baseline the model must beat (and the base it adds its correction to).

    Given by output size, so the source coordinate is (d + 0.5) * in/out - 0.5,
    the same as the HLSL shader. For integer scales this equals scale_factor.
    """
    return F.interpolate(lr, size=out_size(*lr.shape[-2:], scale), mode="bicubic", align_corners=False)
