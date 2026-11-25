"""Procedural "game-like" images for proving the model before real frames exist.

Each image has a gradient background with random hard-edged shapes,
stripes, and thin lines on top. Upscalers struggle with exactly these
features: edges, high-frequency patterns, and thin geometry.

Graphics note: shapes are drawn at `supersample` times the size and then
averaged down. This is supersampling anti-aliasing (SSAA). It gives the
"ground truth" image soft, correct edges, like a well-anti-aliased
high-resolution game frame.
"""

import math

import torch
import torch.nn.functional as F


def synthetic_image(
    size: int, gen: torch.Generator, supersample: int = 4
) -> torch.Tensor:
    """Return a (3, size, size) float32 RGB image with values in [0, 1].

    The output is deterministic for a given generator state.
    """
    if size <= 0 or supersample <= 0:
        raise ValueError("size and supersample must be positive")
    n = size * supersample
    coords = (torch.arange(n, dtype=torch.float32) + 0.5) / n
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=gen)

    # Background: a linear gradient between two random colours.
    c0, c1 = rand(3, 1, 1), rand(3, 1, 1)
    angle = rand(1).item() * 2 * math.pi
    t = (xx * math.cos(angle) + yy * math.sin(angle)).clamp(0, 1)
    img = c0 + (c1 - c0) * t

    n_shapes = 4 + int(rand(1).item() * 8)
    for _ in range(n_shapes):
        kind = int(rand(1).item() * 4)
        color = rand(3, 1, 1)
        cx, cy = rand(1).item(), rand(1).item()
        rot = rand(1).item() * math.pi
        # Rotated local coordinates centred on (cx, cy).
        u = (xx - cx) * math.cos(rot) + (yy - cy) * math.sin(rot)
        v = -(xx - cx) * math.sin(rot) + (yy - cy) * math.cos(rot)
        if kind == 0:  # rotated rectangle
            hw, hh = 0.03 + rand(1).item() * 0.25, 0.03 + rand(1).item() * 0.25
            mask = (u.abs() < hw) & (v.abs() < hh)
        elif kind == 1:  # disc
            r = 0.02 + rand(1).item() * 0.2
            mask = u * u + v * v < r * r
        elif kind == 2:  # stripes clipped to a disc (high-frequency texture)
            r = 0.1 + rand(1).item() * 0.3
            freq = 4 + rand(1).item() * 16
            mask = (u * u + v * v < r * r) & (torch.sin(2 * math.pi * freq * u) > 0)
        else:  # thin line (about 0.5-2 HR pixels wide at 128 px)
            width = 0.004 + rand(1).item() * 0.012
            mask = v.abs() < width
        img = torch.where(mask, color, img)

    img = F.avg_pool2d(img.unsqueeze(0), supersample).squeeze(0)
    # Mild sensor-like noise so the network doesn't overfit to perfectly flat colour.
    img = img + 0.01 * torch.randn(img.shape, generator=gen)
    return img.clamp(0, 1).contiguous()
