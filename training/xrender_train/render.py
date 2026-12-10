"""Rendered training pairs with hard, game-like edges (#86).

Usage (from training/):
    python -m xrender_train.render --data ../data/polyhaven-1.5x          # edge stats of rendered LR
    python -m xrender_train.render --data ../data/polyhaven-1.5x --out ../data/shapes-preview

Why: the #75 probe measured Sekiro (no anti-aliasing) at median edge
steepness 0.78 with 31% hard steps. Photo textures, however they are
downscaled, stay near 0.66-0.70 and under 20%: photos have no perfectly
sharp edges. A game does, wherever one polygon ends and another begins.

So this module draws one random 2D scene (polygons, discs, thin lines,
fences) filled with photo textures, twice: at LR size and at HR size.

Graphics note: each pixel is one sample at its centre, as a GPU rasterizes
without anti-aliasing. An edge is therefore a hard 1-pixel step, and a line
thinner than a pixel breaks up into dashes, at both sizes, but in different
places. Textures are filtered (bilinear with a prefilter when shrinking),
the way mipmaps keep textures smooth in a game. LR is a render, not
computed from HR, the same as the game at 720p next to the game at 1080p.

The HR target is either the no-AA render at HR size (`hr_ssaa=1`: what
the game shows at native resolution, jaggies included) or a supersampled
render (`hr_ssaa=4`: each HR pixel the average of 4x4 samples, smooth
edges). Where a no-AA HR image's stair steps fall can't be predicted from
the LR image, so that target teaches the model little; the supersampled one
asks it to upscale and smooth the jaggies, which it can learn.
"""

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import BLOCKS, norm_scale
from .pairs import Scene, SceneMeta, to_float, write_scene

# Shape kinds, drawn in random order on a textured background.
RECT, DISC, TRIANGLE, LINE, FENCE = range(5)


def _grid(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pixel-centre coordinates in [0, 1] of an n x n canvas, as (y, x)."""
    c = (torch.arange(n, dtype=torch.float32) + 0.5) / n
    return torch.meshgrid(c, c, indexing="ij")


def _fill(tex: torch.Tensor, n: int, crop: tuple[int, int, int], tint: torch.Tensor) -> torch.Tensor:
    """The texture region `crop` (y, x, size) resampled to n x n, tinted.

    Bilinear with antialias=True prefilters when shrinking, like a mipmap.
    """
    y, x, c = crop
    region = to_float(tex[:, y : y + c, x : x + c]).unsqueeze(0)
    out = F.interpolate(region, size=(n, n), mode="bilinear", antialias=True, align_corners=False)
    return (out[0] * tint).clamp(0, 1)


class _Shape:
    """One shape in normalized scene coordinates; `mask(yy, xx)` at any size."""

    def __init__(self, gen: torch.Generator) -> None:
        def r() -> float:
            return float(torch.rand(1, generator=gen))

        self.kind = int(r() * 5)
        self.cx, self.cy, self.rot = r(), r(), r() * math.pi
        if self.kind == RECT:
            self.hw, self.hh = 0.03 + r() * 0.3, 0.03 + r() * 0.3
        elif self.kind == DISC:
            self.rad = 0.03 + r() * 0.25
        elif self.kind == TRIANGLE:
            self.pts = [(self.cx + (r() - 0.5) * 0.7, self.cy + (r() - 0.5) * 0.7) for _ in range(3)]
        elif self.kind == LINE:
            # 0.2 .. 3 LR pixels wide at 256 px: thin wires and branches break up.
            self.width = (0.2 + r() * 2.8) / 256
        else:  # FENCE: parallel bars clipped to a rectangle
            self.hw, self.hh = 0.1 + r() * 0.3, 0.1 + r() * 0.3
            self.period = (3 + r() * 13) / 256
            self.duty = 0.2 + r() * 0.5

    def mask(self, yy: torch.Tensor, xx: torch.Tensor) -> torch.Tensor:
        cos, sin = math.cos(self.rot), math.sin(self.rot)
        u = (xx - self.cx) * cos + (yy - self.cy) * sin
        v = -(xx - self.cx) * sin + (yy - self.cy) * cos
        if self.kind == RECT:
            return (u.abs() < self.hw) & (v.abs() < self.hh)
        if self.kind == DISC:
            return u * u + v * v < self.rad * self.rad
        if self.kind == TRIANGLE:
            (x0, y0), (x1, y1), (x2, y2) = self.pts
            e = [
                (x1 - x0) * (yy - y0) - (y1 - y0) * (xx - x0),
                (x2 - x1) * (yy - y1) - (y2 - y1) * (xx - x1),
                (x0 - x2) * (yy - y2) - (y0 - y2) * (xx - x2),
            ]
            return ((e[0] >= 0) & (e[1] >= 0) & (e[2] >= 0)) | ((e[0] <= 0) & (e[1] <= 0) & (e[2] <= 0))
        if self.kind == LINE:
            return v.abs() < self.width / 2
        inside = (u.abs() < self.hw) & (v.abs() < self.hh)
        return inside & (torch.remainder(u, self.period) < self.period * self.duty)


def render_pair(
    textures: list[torch.Tensor], lr_size: int, scale: int | float, gen: torch.Generator, hr_ssaa: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """One scene rendered at LR size without anti-aliasing, and at HR size
    with `hr_ssaa` x `hr_ssaa` samples per pixel (1 = no anti-aliasing).

    `textures` are (3, H, W) uint8 images. Returns (lr, hr) uint8 of shape
    (3, lr_size, lr_size) and (3, hr_size, hr_size).
    """
    u, s = BLOCKS[norm_scale(scale)]
    if lr_size <= 0 or lr_size % u:
        raise ValueError(f"lr_size {lr_size} must be a positive multiple of {u} for scale {scale}")
    if not textures:
        raise ValueError("no textures")
    if hr_ssaa < 1:
        raise ValueError(f"hr_ssaa {hr_ssaa} must be at least 1")
    hr_size = lr_size // u * s
    sizes = (lr_size, hr_size * hr_ssaa)

    def r() -> float:
        return float(torch.rand(1, generator=gen))

    def pick_fill() -> tuple[torch.Tensor, tuple[int, int, int], torch.Tensor]:
        tex = textures[int(r() * len(textures))]
        h, w = tex.shape[-2:]
        # Texture density: a region from half the HR size up to the whole texture.
        c = int(min(h, w) * (0.25 + 0.75 * r()))
        c = max(8, min(c, h, w))
        crop = (int(r() * (h - c + 1)), int(r() * (w - c + 1)), c)
        tint = 0.35 + 0.9 * torch.rand(3, 1, 1, generator=gen)
        if r() < 0.25:  # flat colour (sky, UI, painted surfaces)
            tint = torch.rand(3, 1, 1, generator=gen) * 2
            return tex, (0, 0, 1), tint
        return tex, crop, tint

    bg = pick_fill()
    imgs = [_fill(bg[0], n, bg[1], bg[2]) for n in sizes]
    grids = [_grid(n) for n in sizes]
    for _ in range(6 + int(r() * 14)):
        shape = _Shape(gen)
        tex, crop, tint = pick_fill()
        for i, n in enumerate(sizes):
            m = shape.mask(*grids[i])
            imgs[i] = torch.where(m, _fill(tex, n, crop, tint), imgs[i])
    if hr_ssaa > 1:
        imgs[1] = F.avg_pool2d(imgs[1].unsqueeze(0), hr_ssaa)[0]
    lr, hr = ((img * 255).round().clamp(0, 255).to(torch.uint8) for img in imgs)
    return lr, hr


def render_scenes(
    textures: list[torch.Tensor], count: int, lr_size: int, scale: int | float, seed: int, hr_ssaa: int = 1
) -> list[Scene]:
    """`count` rendered pairs as Scenes (game "shapes"), deterministic for `seed`."""
    gen = torch.Generator().manual_seed(seed)
    out = []
    for i in range(count):
        lr, hr = render_pair(textures, lr_size, scale, gen, hr_ssaa)
        meta = SceneMeta(
            game="shapes",
            scale=norm_scale(scale),
            lr_size=(lr.shape[-1], lr.shape[-2]),
            hr_size=(hr.shape[-1], hr.shape[-2]),
            settings=f"rendered by render.py: LR no anti-aliasing, HR {hr_ssaa}x{hr_ssaa} samples per pixel",
            note="textures from the training data's hr.png",
        )
        out.append(Scene(f"{i + 1:04d}-shapes", meta, lr, hr))
    return out


def main(argv: list[str] | None = None) -> int:
    from .edges import BINS, EdgeStats, describe, edge_stats
    from .gate import load_checked

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="scene folders whose hr.png are the textures")
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--lr-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hr-ssaa", type=int, default=1, help="HR samples per pixel per axis (1 = no AA)")
    p.add_argument("--out", type=Path, help="also write the pairs as scene folders here (to look at)")
    args = p.parse_args(argv)

    scenes = load_checked(args.data)
    scenes_out = render_scenes([s.hr for s in scenes], args.count, args.lr_size, scenes[0].meta.scale, args.seed, args.hr_ssaa)
    total = EdgeStats([0] * BINS)
    for sc in scenes_out:
        total += edge_stats(to_float(sc.lr))
        if args.out:
            write_scene(args.out / sc.name, sc.meta, sc.lr, sc.hr)
    print(describe(f"rendered LR ({args.count})", total))
    if args.out:
        print(f"wrote {args.count} scenes to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
