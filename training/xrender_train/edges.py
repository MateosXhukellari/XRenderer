"""Edge steepness: how hard an image's edges are (#75).

Usage (from training/):
    python -m xrender_train.edges                         # reference: rendered shapes
    python -m xrender_train.edges --data ../data/polyhaven-1.5x   # a dataset's LR images

Compare the output with the runtime's `--probe` line on the game. At each
strong edge (luma rises by at least RISE_MIN over 3 pixels), the steepest
1-pixel step divided by that 3-pixel rise. Rendered geometry gives:

- no anti-aliasing (each pixel one point sample): median about 1.0
- supersampling (SSAA, an average over the pixel): about 0.7
- a post-process blur after rendering (FXAA/TAA-like): about 0.5

Photos have no perfectly sharp edges, so photo textures land near 0.65
whatever their degradation. If the game reads near 1.0, the training images
need hard edges too, not only photo textures.

Must match `shaders/edge_probe.hlsl` (luma, threshold, peak rule, bins).
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .pairs import load_scene, scene_dirs, to_float
from .synthetic import synthetic_image

BINS = 20
RISE_MIN = 0.2


@dataclass
class EdgeStats:
    counts: list[int]  # BINS counts, bin i = steepness in [i/BINS, (i+1)/BINS)

    @property
    def edges(self) -> int:
        return sum(self.counts)

    def median(self) -> float | None:
        """Median, interpolated inside its bin (same rule as the runtime)."""
        total = self.edges
        if total == 0:
            return None
        half, below = total / 2, 0.0
        for i, c in enumerate(self.counts):
            if c > 0 and below + c >= half:
                return (i + (half - below) / c) / BINS
            below += c
        return 1.0

    def hard_share(self) -> float:
        """Share of edges with steepness >= 0.95 (hard 1-pixel steps)."""
        return self.counts[-1] / self.edges if self.edges else 0.0

    def __add__(self, other: "EdgeStats") -> "EdgeStats":
        return EdgeStats([a + b for a, b in zip(self.counts, other.counts)])


def luma(img: torch.Tensor) -> torch.Tensor:
    """(3, H, W) or (1, 3, H, W) RGB in [0, 1] -> (H, W) Rec. 601 luma."""
    x = img.reshape(-1, *img.shape[-3:])[0]
    return 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]


def edge_stats(img: torch.Tensor) -> EdgeStats:
    """Histogram of edge steepness, along rows and along columns."""
    y = luma(img.float())
    counts = torch.zeros(BINS, dtype=torch.long, device=y.device)
    for t in (y, y.T):
        if t.shape[1] < 4:
            continue
        d = (t[:, 1:] - t[:, :-1]).abs()  # d[x] = |y[x+1] - y[x]|
        step = d[:, 1:-1]  # at x = 1 .. W-3
        before, after = d[:, :-2], d[:, 2:]
        rise = (t[:, 3:] - t[:, :-3]).abs()  # |y[x+2] - y[x-1]|
        m = (rise >= RISE_MIN) & (step >= before) & (step > after)
        s = (step[m] / rise[m]).clamp(max=1.0)
        bins = (s * BINS).long().clamp(max=BINS - 1)
        counts += torch.bincount(bins, minlength=BINS)
    return EdgeStats(counts.tolist())


def describe(name: str, s: EdgeStats) -> str:
    med = s.median()
    med_txt = f"{med:.2f}" if med is not None else "n/a"
    return f"{name:28s} median {med_txt}  hard steps {100 * s.hard_share():5.1f}%  ({s.edges} edges)"


def reference(n: int = 20, size: int = 512, seed: int = 0) -> dict[str, EdgeStats]:
    """Rendered-shape references: the same scenes without anti-aliasing,
    with 4x supersampling, and without AA plus a 3x3 blur."""
    g = torch.Generator().manual_seed(seed)
    k = torch.tensor([1.0, 2.0, 1.0])
    k = ((k[:, None] * k[None, :]) / 16).expand(3, 1, 3, 3)
    out = {"no AA": EdgeStats([0] * BINS), "SSAA 4x": EdgeStats([0] * BINS),
           "no AA + blur (post AA)": EdgeStats([0] * BINS)}
    for _ in range(n):
        state = g.get_state()
        no_aa = synthetic_image(size, g, supersample=1)
        g.set_state(state)
        ssaa = synthetic_image(size, g, supersample=4)
        blurred = F.conv2d(F.pad(no_aa[None], (1, 1, 1, 1), mode="replicate"), k, groups=3)
        out["no AA"] += edge_stats(no_aa)
        out["SSAA 4x"] += edge_stats(ssaa)
        out["no AA + blur (post AA)"] += edge_stats(blurred)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, help="folder of scene folders: measure their LR images")
    args = p.parse_args(argv)

    print("Reference, rendered shapes (20 images, 512x512):")
    for name, s in reference().items():
        print("  " + describe(name, s))
    if args.data:
        total = EdgeStats([0] * BINS)
        for folder in scene_dirs(args.data):
            total += edge_stats(to_float(load_scene(folder).lr))
        print(f"\nLR images in {args.data}:")
        print("  " + describe("all scenes", total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
