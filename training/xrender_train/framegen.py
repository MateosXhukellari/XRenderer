"""Frame generation prototype (#61 step 2): which way of making the frame
between two game frames is worth porting to HLSL?

Usage (from training/):
    python -m xrender_train.framegen --data ../data/polyhaven
    python -m xrender_train.framegen --data ../data/polyhaven --count 8 --size 1024 --out ../data/framegen-preview

How it is measured: from one still image (a Poly Haven texture, or a
rendered no-AA "shapes" scene with hard edges like a game), make three frames
of a known motion, at t = 0, 0.5 and 1. The method sees frames 0 and 1 and
guesses the middle one; PSNR against the true middle frame says how close it
got. Motions: none, slow / medium / fast pans, a rotation, a zoom, an object
crossing a moving background (things appear and get covered), and a pan
under a fixed HUD.

Methods:
- `repeat`: show frame 0 again (what the player sees without frame
  generation). The floor.
- `blend`: the 50/50 mix from step 1 (PR #92). Ghosts on motion.
- `block`: symmetric block matching on a 1/4-size grey (luma) copy. For each
  8x8 block of the middle frame, try every motion v within a radius and keep
  the one where frame 0 at p - v and frame 1 at p + v agree best (sum of
  absolute differences, "SAD"). Then the middle frame is the mix of those two
  samples, everywhere, so no holes appear. One level, so its radius limits
  how fast a motion it can follow.
- `block_full`: `block`, then refined by +-1 pixel on a 1/2-size and the
  full-size copy, then by +-0.5 px in quarter-pixel steps, ending with a
  parabola through the SAD of the best motion and its neighbours.
- `pyr8_full`: like `block_full` but starting on a 1/8-size copy with the
  same radius, so it follows motions twice as fast (coarse to fine: large
  motions are small on a small copy).
- `pyr16_full`: starting on a 1/16-size copy. On fine detail that copy is
  nearly flat, so expect it to guess wrong.
- `global_full`: `block_full` plus a few camera-motion guesses for the whole
  frame (`estimate_global`: every pixel votes, on 1/16 then 1/8 and 1/4
  copies). Each first-level block also searches a small window around each
  guess and keeps whichever window matches best, so a fast camera pan is
  followed while objects that move on their own still get their own vector.

Graphics note: "symmetric" means the motion is searched from the middle
frame's point of view, half forwards into frame 1 and half backwards into
frame 0. That fills every pixel of the middle frame, which searching from
frame 0 into frame 1 and pushing pixels along would not.

`cost` is SAD evaluations per output frame (blocks x candidates), a guide
to GPU cost; the PyTorch time printed is not a GPU shader's.
"""

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .metrics import psnr

# The motions, in output pixels between frame 0 and frame 1 (1080p-sized
# frames; a 30 fps camera turn in a game moves about 50-150 px a frame).
CASES = ("static", "pan_slow", "pan_medium", "pan_fast", "rotate", "zoom", "object", "hud")
METHODS = ("repeat", "blend", "block", "block_full", "pyr8_full", "pyr16_full", "global_full")
BORDER = 32  # pixels left out of PSNR at each side: content enters there


def luma(img: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) RGB in [0, 1] -> (B, 1, H, W) Rec.601 luma."""
    w = torch.tensor([0.299, 0.587, 0.114], device=img.device).view(1, 3, 1, 1)
    return (img * w).sum(1, keepdim=True)


def _pixel_grid(h: int, w: int, device) -> torch.Tensor:
    """(H, W, 2) pixel-centre coordinates (x, y)."""
    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack([xs, ys], -1)


def sample(img: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Bilinear samples of (B, C, H, W) `img` at pixel coordinates
    (B, H', W', 2) (x, y); outside the image repeats the edge pixels."""
    h, w = img.shape[-2:]
    norm = torch.empty_like(coords)
    norm[..., 0] = (coords[..., 0] + 0.5) * (2 / w) - 1
    norm[..., 1] = (coords[..., 1] + 0.5) * (2 / h) - 1
    return F.grid_sample(img, norm, mode="bilinear", padding_mode="border", align_corners=False)


def warp(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """`img` sampled at p + flow, flow (B, 2, H, W) in pixels (x, y)."""
    b, _, h, w = img.shape
    grid = _pixel_grid(h, w, img.device).unsqueeze(0) + flow.permute(0, 2, 3, 1)
    return sample(img, grid)


# ---------------------------------------------------------------- sequences


@dataclass
class Motion:
    """A frame at time t shows the base image at
    c + R(-angle t) (p - c) / (1 + zoom t) - shift t, so content moves by
    `shift` px, turns by `angle` rad and grows by `zoom` from t=0 to t=1."""

    shift: tuple[float, float] = (0.0, 0.0)
    angle: float = 0.0
    zoom: float = 0.0

    def coords(self, h: int, w: int, t: float, device, centre: tuple[float, float] | None = None) -> torch.Tensor:
        p = _pixel_grid(h, w, device)
        cx, cy = centre if centre else ((w - 1) / 2, (h - 1) / 2)
        x, y = p[..., 0] - cx, p[..., 1] - cy
        a, s = -self.angle * t, 1 / (1 + self.zoom * t)
        u = (math.cos(a) * x - math.sin(a) * y) * s + cx - self.shift[0] * t
        v = (math.sin(a) * x + math.cos(a) * y) * s + cy - self.shift[1] * t
        return torch.stack([u, v], -1).unsqueeze(0)


CASE_MOTION = {
    "static": Motion(),
    "pan_slow": Motion(shift=(6.0, 3.0)),
    "pan_medium": Motion(shift=(40.0, -16.0)),
    "pan_fast": Motion(shift=(120.0, 30.0)),
    "rotate": Motion(angle=math.radians(4)),
    "zoom": Motion(zoom=0.08),
    "object": Motion(shift=(20.0, 0.0)),
    "hud": Motion(shift=(40.0, -16.0)),
}
OBJECT_MOTION = (-80.0, 40.0)  # the crossing object's own motion


def _hud(h: int, w: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """A fixed HUD: a dark bar with bright stripes (like text), bottom left.
    Returns (colour (1, 3, H, W), mask (1, 1, H, W))."""
    mask = torch.zeros(1, 1, h, w, device=device)
    y0, y1, x0, x1 = int(h * 0.82), int(h * 0.92), int(w * 0.05), int(w * 0.45)
    mask[..., y0:y1, x0:x1] = 1
    colour = torch.full((1, 3, h, w), 0.08, device=device)
    xs = torch.arange(w, device=device)
    stripes = ((xs // 3) % 4 == 0).float().view(1, 1, 1, w)
    rows = torch.zeros(1, 1, h, 1, device=device)
    rows[..., y0 + 4 : y1 - 4, :] = 1
    colour = colour + 0.85 * stripes * rows
    return colour.clamp(0, 1), mask


def make_sequence(base: torch.Tensor, case: str, size: int, other: torch.Tensor | None = None) -> torch.Tensor:
    """Frames at t = 0, 0.5, 1 of `case` over `base` ((1, 3, H, W) float in
    [0, 1], at least `size` square). Returns (3, 3, size, size)."""
    if case not in CASE_MOTION:
        raise ValueError(f"unknown case {case!r}; known: {', '.join(CASES)}")
    dev = base.device
    bh, bw = base.shape[-2:]
    if min(bh, bw) < size:
        raise ValueError(f"base {bw}x{bh} is smaller than {size}")
    # Frame pixel p looks at base pixel p + offset (the base's centre).
    off = torch.tensor([(bw - size) / 2, (bh - size) / 2], device=dev)
    frames = []
    for t in (0.0, 0.5, 1.0):
        f = sample(base, CASE_MOTION[case].coords(size, size, t, dev) + off)
        if case == "object":
            src = other if other is not None else base.flip(-1)
            om = Motion(shift=OBJECT_MOTION)
            c = om.coords(size, size, t, dev)
            side = size * 0.25
            centre = torch.tensor([size * 0.55, size * 0.4], device=dev)
            inside = ((c - centre).abs() < side / 2).all(-1).unsqueeze(1).float()
            obj = sample(src, c + off)
            f = f * (1 - inside) + obj * inside
        if case == "hud":
            colour, mask = _hud(size, size, dev)
            f = f * (1 - mask) + colour * mask
        frames.append(f[0])
    return torch.stack(frames)


# ---------------------------------------------------------------- methods


@dataclass
class Search:
    """One level of symmetric block matching: `factor` = downscale of the
    luma copy, `radius` = candidates either side, in that level's pixels."""

    factor: int
    radius: int
    step: float = 1.0  # candidate spacing in that level's pixels


BLOCK = 8
# SAD penalty per level pixel of change from the starting guess (mean
# absolute luma difference, 0-1). Flat areas match any motion equally well;
# this sends those ties to the smallest change instead of the corner of
# the search window.
PENALTY = 1e-4
# The same, relative: each level pixel of change multiplies the SAD by
# (1 + REL_PENALTY), so a far match must be clearly better, not just as good
# (repeating textures match one tile away as well as at the right place).
REL_PENALTY = 0.05
# Replace each block's vector by the median of its 3x3 neighbourhood, per
# axis, after each level: removes lone wrong vectors.
MEDIAN = True
_FINE = [Search(2, 1), Search(1, 1), Search(1, 2, 0.25)]
SEARCHES = {
    "block": [Search(4, 8)],
    "block_full": [Search(4, 8)] + _FINE,
    "pyr8_full": [Search(8, 8), Search(4, 1)] + _FINE,
    "pyr16_full": [Search(16, 4), Search(8, 1), Search(4, 1)] + _FINE,
}
# Methods whose last level adds the sub-pixel parabola step.
SUBPIXEL = {"block_full", "pyr8_full", "pyr16_full", "global_full"}
# Methods that add the camera-motion window to their first level.
GLOBAL = {"global_full": "block_full"}
# Camera-motion search: radius on the 1/16 copy (6 -> half-motion up to
# 96 px, so a 192 px full motion), then +-1 on the 1/8 and 1/4 copies.
GLOBAL_RADIUS = 6
# Window around the camera guess for each first-level block, in its pixels.
GLOBAL_WINDOW = 2
# Tie-break only: a whole-frame mean is not fooled by flat blocks the way
# one 8x8 block is, and on the 1/16 copy one step is 16 px of motion.
GLOBAL_REL_PENALTY = 0.005
# How many camera guesses (separate minima) each first-level block tries a
# window around. Measured 2026-12-17, 4+4 bases: 1 -> moving mean 39.97 dB,
# 3 -> 39.26, 5 -> 39.18: with more windows, flat blocks find an equally
# good wrong match far away. Requiring a camera window to beat the local one
# by 10% or 25% was worse too (39.63, 39.30).
GLOBAL_CANDIDATES = 1


def _search_level(a: torch.Tensor, b: torch.Tensor, init: torch.Tensor, radius: int, subpixel: bool, step: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric search on luma `a`, `b` (1, 1, h, w): per BLOCK x BLOCK
    block, the half-motion v (2, hb, wb) in this level's pixels that
    minimises SAD(a(p - v), b(p + v)), searched within `radius` of `init`.
    Returns (v, its penalised cost (hb, wb)); no median yet."""
    _, _, h, w = a.shape
    hb, wb = h // BLOCK, w // BLOCK
    grid = _pixel_grid(h, w, a.device).unsqueeze(0)
    k = 2 * radius + 1
    costs = torch.empty(k, k, hb, wb, device=a.device)
    for iy, dy in enumerate(range(-radius, radius + 1)):
        for ix, dx in enumerate(range(-radius, radius + 1)):
            v = init + step * torch.tensor([dx, dy], device=a.device, dtype=torch.float32).view(2, 1, 1)
            vp = v.repeat_interleave(BLOCK, 1).repeat_interleave(BLOCK, 2).permute(1, 2, 0).unsqueeze(0)
            diff = (sample(a, grid - vp) - sample(b, grid + vp)).abs()
            steps = step * (abs(dx) + abs(dy))
            costs[iy, ix] = F.avg_pool2d(diff, BLOCK)[0, 0] * (1 + REL_PENALTY * steps) + PENALTY * steps
    flat = costs.view(k * k, hb, wb)
    best = flat.argmin(0)
    by, bx = best // k, best % k
    v = init + step * torch.stack([bx - radius, by - radius]).float()
    if subpixel:
        # Parabola through the best cost and its neighbours, per axis.
        def axis_offset(c_minus, c0, c_plus):
            den = c_minus - 2 * c0 + c_plus
            off = torch.where(den > 1e-6, 0.5 * (c_minus - c_plus) / den.clamp_min(1e-6), torch.zeros_like(den))
            return off.clamp(-0.5, 0.5)

        def cost_at(yy, xx):
            yy, xx = yy.clamp(0, k - 1), xx.clamp(0, k - 1)
            return costs.view(k * k, hb, wb).gather(0, (yy * k + xx).unsqueeze(0))[0]

        c0 = cost_at(by, bx)
        ox = axis_offset(cost_at(by, bx - 1), c0, cost_at(by, bx + 1))
        oy = axis_offset(cost_at(by - 1, bx), c0, cost_at(by + 1, bx))
        # At the edge of the search window there is no neighbour outside.
        ox = torch.where((bx > 0) & (bx < k - 1), ox, torch.zeros_like(ox))
        oy = torch.where((by > 0) & (by < k - 1), oy, torch.zeros_like(oy))
        v = v + step * torch.stack([ox, oy])
    return v, flat.gather(0, best.unsqueeze(0))[0]


def median3(v: torch.Tensor) -> torch.Tensor:
    """3x3 median per channel of a (C, h, w) field (edges repeated)."""
    c, h, w = v.shape
    padded = F.pad(v.unsqueeze(0), (1, 1, 1, 1), mode="replicate")
    patches = F.unfold(padded, 3).view(c, 9, h, w)
    return patches.median(1).values


def _frame_cost(a: torch.Tensor, b: torch.Tensor, v: torch.Tensor, margin: int) -> torch.Tensor:
    """Mean |a(p - v) - b(p + v)| over the frame less `margin` at each side."""
    h, w = a.shape[-2:]
    grid = _pixel_grid(h, w, a.device).unsqueeze(0)
    diff = (sample(a, grid - v) - sample(b, grid + v)).abs()
    return diff[..., margin : h - margin, margin : w - margin].mean()


def estimate_global(a0: torch.Tensor, a1: torch.Tensor, count: int | None = None) -> list[torch.Tensor]:
    """Up to `count` camera half-motion guesses (2,) in full-size pixels for
    luma frames (1, 1, H, W), best first. Whole-frame cost
    mean |a0(p - v) - a1(p + v)| (less a margin where content enters) for
    every v within GLOBAL_RADIUS on the 1/16 copy; its separate local minima
    are each refined by +-1 on the 1/8 and 1/4 copies. Several, because one
    frame can hold two big motions (camera and a fixed HUD, camera and a
    large object) and a repeating texture has several equally good ones.
    A few hundred whole-frame sums in all, not one search per block.
    Frames too small to keep pixels inside the margin on the 1/16 copy
    (under about 640 px) get no guesses."""
    count = count or GLOBAL_CANDIDATES
    r = GLOBAL_RADIUS
    k = 2 * r + 1
    a, b = F.avg_pool2d(a0, 16), F.avg_pool2d(a1, 16)
    if min(a.shape[-2:]) <= 4 * (r + 2):
        return []
    costs = torch.empty(k, k, device=a0.device)
    for iy in range(k):
        for ix in range(k):
            v = torch.tensor([ix - r, iy - r], device=a0.device, dtype=torch.float32)
            costs[iy, ix] = _frame_cost(a, b, v, r + 2) * (1 + GLOBAL_REL_PENALTY * (abs(ix - r) + abs(iy - r)))
    # Local minima: no lower cost among the 8 neighbours.
    padded = F.pad(costs.view(1, 1, k, k), (1, 1, 1, 1), value=float("inf"))
    lowest = -F.max_pool2d(-padded, 3, stride=1)[0, 0]
    minima = [(costs[y, x].item(), x, y) for y in range(k) for x in range(k) if costs[y, x] <= lowest[y, x]]
    minima.sort()
    out = []
    for _, x, y in minima[:count]:
        g = torch.tensor([x - r, y - r], device=a0.device, dtype=torch.float32)
        for factor in (8, 4):
            g = g * 2
            a, b = F.avg_pool2d(a0, factor), F.avg_pool2d(a1, factor)
            m = r * 16 // factor + 2
            tries = [g + torch.tensor([dx, dy], device=a0.device, dtype=torch.float32) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
            g = min(tries, key=lambda v: _frame_cost(a, b, v, m).item())
        out.append(g * 4)
    return out


def estimate_motion(f0: torch.Tensor, f1: torch.Tensor, searches: list[Search], subpixel: bool = False, camera: bool = False) -> torch.Tensor:
    """Half-motion field (1, 2, H, W) in full-size pixels, coarse to fine
    over `searches` (each finer level starts from the coarser answer). With
    `camera`, the first level also searches GLOBAL_WINDOW around each camera
    guess and each block keeps the window that matched best."""
    a0, a1 = luma(f0), luma(f1)
    guesses = estimate_global(a0, a1) if camera else []
    h, w = f0.shape[-2:]
    v = None
    prev = None
    for i, s in enumerate(searches):
        if h % (s.factor * BLOCK) or w % (s.factor * BLOCK):
            raise ValueError(f"frame {w}x{h} must be a multiple of {s.factor * BLOCK} for a 1/{s.factor} level")
        a, b = F.avg_pool2d(a0, s.factor), F.avg_pool2d(a1, s.factor)
        hb, wb = a.shape[-2] // BLOCK, a.shape[-1] // BLOCK
        if v is None:
            init = torch.zeros(2, hb, wb, device=f0.device)
        else:
            # Coarser vectors scaled to this level, block grid resampled.
            scale = prev.factor / s.factor
            init = F.interpolate(v.unsqueeze(0), size=(hb, wb), mode="nearest")[0] * scale
            if s.step >= 1:
                init = init.round()
        last = i == len(searches) - 1
        v, c = _search_level(a, b, init, s.radius, subpixel and last, s.step)
        for g in guesses if i == 0 else []:
            gi = (g / s.factor).round().view(2, 1, 1).expand(2, hb, wb)
            gv, gc = _search_level(a, b, gi, GLOBAL_WINDOW, subpixel and last, s.step)
            take = gc < c
            v = torch.where(take.unsqueeze(0), gv, v)
            c = torch.where(take, gc, c)
        if MEDIAN:
            v = median3(v)
        prev = s
    # Block vectors -> a smooth per-pixel field at full size.
    field = F.interpolate(v.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False)
    return field * prev.factor


def interpolate(f0: torch.Tensor, f1: torch.Tensor, method: str) -> torch.Tensor:
    """The middle frame from (1, 3, H, W) frames 0 and 1 by `method`."""
    if method == "repeat":
        return f0.clone()
    if method == "blend":
        return 0.5 * (f0 + f1)
    if method in SEARCHES or method in GLOBAL:
        searches = SEARCHES[GLOBAL.get(method, method)]
        v = estimate_motion(f0, f1, searches, subpixel=method in SUBPIXEL, camera=method in GLOBAL)
        return 0.5 * (warp(f0, -v) + warp(f1, v))
    raise ValueError(f"unknown method {method!r}; known: {', '.join(METHODS)}")


def cost(method: str, size: tuple[int, int]) -> int:
    """SAD evaluations (block x candidate) per output frame of `size` (h, w)."""
    if method in ("repeat", "blend"):
        return 0
    total = 0
    for i, s in enumerate(SEARCHES[GLOBAL.get(method, method)]):
        blocks = (size[0] // s.factor // BLOCK) * (size[1] // s.factor // BLOCK)
        total += blocks * (2 * s.radius + 1) ** 2
        if method in GLOBAL and i == 0:
            total += GLOBAL_CANDIDATES * blocks * (2 * GLOBAL_WINDOW + 1) ** 2
    if method in GLOBAL:
        # The camera search, counted in 8x8-block equivalents of its sums.
        for factor, tries in ((16, (2 * GLOBAL_RADIUS + 1) ** 2), (8, 9 * GLOBAL_CANDIDATES), (4, 9 * GLOBAL_CANDIDATES)):
            total += (size[0] // factor // BLOCK) * (size[1] // factor // BLOCK) * tries
    return total


# ---------------------------------------------------------------- report


def bases(data: Path, count: int, size: int, seed: int) -> list[tuple[str, torch.Tensor]]:
    """`count` Poly Haven images and `count` rendered shapes scenes, each
    (1, 3, H, W) float, at least `size` square."""
    from .pairs import load_scene, scene_dirs, to_float
    from .render import render_pair

    dirs = scene_dirs(data)
    if not dirs:
        raise ValueError(f"no scene folders in {data}")
    gen = torch.Generator().manual_seed(seed)
    picks = torch.randperm(len(dirs), generator=gen)[:count].tolist()
    photos = [load_scene(dirs[i]).hr for i in picks]
    out = [(dirs[i].name, to_float(img).unsqueeze(0)) for i, img in zip(picks, photos)]
    for n in range(count):
        # No anti-aliasing at output size: hard 1-px edges, like the game.
        _, hr = render_pair(photos, size // 2, 2, gen, hr_ssaa=1)
        out.append((f"shapes-{n + 1}", to_float(hr).unsqueeze(0)))
    return out


def run(data: Path, count: int, size: int, seed: int, device: str, out: Path | None = None) -> dict:
    results: dict[str, dict[str, list[float]]] = {c: {m: [] for m in METHODS} for c in CASES}
    seconds = {m: 0.0 for m in METHODS}
    items = bases(data, count, size, seed)
    for idx, (name, base) in enumerate(items):
        base = base.to(device)
        other = items[(idx + 1) % len(items)][1].to(device)
        for case in CASES:
            f0, mid, f1 = make_sequence(base, case, size, other).unsqueeze(1)
            for m in METHODS:
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                t = time.perf_counter()
                guess = interpolate(f0, f1, m)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                seconds[m] += time.perf_counter() - t
                results[case][m].append(min(psnr(guess, mid, border=BORDER), 99.0))
                if out and idx == 0:
                    from .pairs import write_png

                    folder = out / case
                    folder.mkdir(parents=True, exist_ok=True)
                    for label, img in (("0-frame0", f0), ("1-truth", mid), ("2-frame1", f1), (f"guess-{m}", guess)):
                        write_png(folder / f"{label}.png", (img[0].clamp(0, 1) * 255).round().byte().cpu())
    return {"psnr": results, "seconds": seconds, "frames": len(items) * len(CASES)}


def report(r: dict, size: int) -> str:
    def mean(v: list[float]) -> float:
        return sum(v) / len(v)

    lines = [f"middle-frame PSNR in dB (higher is better), {size}x{size} frames, {r['frames']} sequences per method"]
    lines.append(f"{'case':<12}" + "".join(f"{m:>13}" for m in METHODS))
    for case, by_m in r["psnr"].items():
        lines.append(f"{case:<12}" + "".join(f"{mean(by_m[m]):>13.2f}" for m in METHODS))
    moving = [c for c in r["psnr"] if c != "static"]
    lines.append(f"{'moving mean':<12}" + "".join(f"{mean([mean(r['psnr'][c][m]) for c in moving]):>13.2f}" for m in METHODS))
    lines.append(f"{'SAD/frame':<12}" + "".join(f"{cost(m, (1080, 1920)):>13,}" for m in METHODS) + "   (at 1920x1080)")
    lines.append(f"{'torch ms':<12}" + "".join(f"{1000 * r['seconds'][m] / r['frames']:>13.1f}" for m in METHODS) + "   (PyTorch, not a shader)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="scene folders whose hr.png are the base images")
    p.add_argument("--count", type=int, default=4, help="photos and as many rendered scenes")
    p.add_argument("--size", type=int, default=1024, help="frame size (square, a multiple of 128)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, help="write the first base's frames and guesses as PNGs here")
    args = p.parse_args(argv)
    if args.size % 128:
        p.error("--size must be a multiple of 128 (8x8 blocks on a 1/16 copy)")
    r = run(args.data, args.count, args.size, args.seed, args.device, args.out)
    print(report(r, args.size))
    return 0


if __name__ == "__main__":
    sys.exit(main())
