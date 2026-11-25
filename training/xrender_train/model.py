"""Tiny residual upscaler: bicubic upscale + a small learned correction.

    LR ──┬────────── bicubic xS ─────────────┐
         │                                   + ──> HR estimate
         └─ conv3x3 ─ReLU─ ... ─ conv3x3 ─ pixel_shuffle(S)

- All convolutions run at LR resolution, so the cost scales with input
  pixels, not output pixels.
- The last conv outputs 3*S*S channels. `pixel_shuffle` rearranges each
  pixel's S*S groups of 3 channels into an SxS block of RGB output pixels.
  This is how an integer-scale network "upscales".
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


class ResidualUpscaler(nn.Module):
    def __init__(self, scale: int = 2, channels: int = 16, depth: int = 3) -> None:
        super().__init__()
        if scale < 2 or depth < 2 or channels < 1:
            raise ValueError("need scale >= 2, depth >= 2, channels >= 1")
        self.scale = scale
        dims = [3] + [channels] * (depth - 1) + [3 * scale * scale]
        self.convs = nn.ModuleList(
            nn.Conv2d(i, o, 3, padding=1, padding_mode="replicate")
            for i, o in zip(dims[:-1], dims[1:])
        )
        nn.init.zeros_(self.convs[-1].weight)
        nn.init.zeros_(self.convs[-1].bias)

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(lr, scale_factor=self.scale, mode="bicubic", align_corners=False)
        x = lr
        for conv in self.convs[:-1]:
            x = F.relu(conv(x))
        residual = F.pixel_shuffle(self.convs[-1](x), self.scale)
        return base + residual

    def macs_per_lr_pixel(self) -> int:
        """Multiply-accumulates per input pixel (convolutions only)."""
        return sum(c.in_channels * c.out_channels * 9 for c in self.convs)


def bicubic(lr: torch.Tensor, scale: int) -> torch.Tensor:
    """The baseline the model must beat (and the base it adds its correction to)."""
    return F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False)
