"""Real paired frames on disk: one folder per scene (format in docs/DATASET.md).

    data/sekiro/0001-ashina-castle/
        lr.png       the game rendered at the low resolution (e.g. 960x540)
        hr.png       the same view rendered at scale x that (e.g. 1920x1080)

        scene.json   sizes, settings and notes

`scale` is 2 or 1.5 (1280x720 -> 1920x1080). For 1.5x the model maps each
2x2 LR block to a 3x3 HR block (DECISIONS #1), so LR sizes must be even.

Unlike the synthetic pairs, LR is not computed from HR here. Both images are
real renders, so they differ in aliasing and detail the way the player's
frames will. The two shots must show the same view: the camera must not move
between them. `check_alignment` catches shots where it did.

Images are kept in memory as uint8 (4x smaller than float32) and converted to
float in [0, 1] only for the crops in each batch. Pixel values are the sRGB
values the game wrote, same as what the display shows.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import make_lr, random_pair_crop
from .degrade import Mixer, degrade
from .model import norm_scale

SCENE_VERSION = 1
SCENE_FILE = "scene.json"


@dataclass
class SceneMeta:
    """Contents of scene.json. Sizes are [width, height] in pixels."""

    game: str
    scale: int | float  # 2, or 1.5 for a 720p -> 1080p pair
    lr_size: tuple[int, int]
    hr_size: tuple[int, int]
    settings: str = ""
    note: str = ""
    captured: str = ""  # ISO 8601 timestamp, informational
    version: int = SCENE_VERSION

    def to_json(self) -> str:
        d = {
            "version": self.version,
            "game": self.game,
            "scale": self.scale,
            "lr_size": list(self.lr_size),
            "hr_size": list(self.hr_size),
            "settings": self.settings,
            "note": self.note,
            "captured": self.captured,
        }
        return json.dumps(d, indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "SceneMeta":
        d = json.loads(text)
        if d.get("version") != SCENE_VERSION:
            raise ValueError(f"unsupported scene.json version {d.get('version')!r}")
        known = {"version", "game", "scale", "lr_size", "hr_size", "settings", "note", "captured"}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown fields in scene.json: {sorted(unknown)}")
        meta = cls(
            game=str(d["game"]),
            scale=_scale(d["scale"]),
            lr_size=_size(d["lr_size"], "lr_size"),
            hr_size=_size(d["hr_size"], "hr_size"),
            settings=str(d.get("settings", "")),
            note=str(d.get("note", "")),
            captured=str(d.get("captured", "")),
        )
        meta.validate()
        return meta

    def validate(self) -> None:
        if self.scale not in ALLOWED_SCALES:
            raise ValueError(f"scale must be one of {ALLOWED_SCALES}, got {self.scale}")
        lw, lh = self.lr_size
        if self.hr_size != (lw * self.scale, lh * self.scale):
            raise ValueError(f"hr_size {self.hr_size} is not lr_size {self.lr_size} x{self.scale}")


# 1.5 is exact in binary floating point, so lw * 1.5 compares exactly.
ALLOWED_SCALES = (1.5, 2, 3, 4)


def _scale(v) -> int | float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"scale must be a number, got {v!r}")
    return int(v) if float(v).is_integer() else float(v)


def _size(v, name: str) -> tuple[int, int]:
    if not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, int) and x > 0 for x in v)):
        raise ValueError(f"{name} must be [width, height] with positive integers, got {v!r}")
    return (v[0], v[1])


def read_png(path: Path) -> torch.Tensor:
    """Load an image as a (3, H, W) uint8 tensor. Alpha is dropped."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous()


def write_png(path: Path, img: torch.Tensor) -> None:
    """Save a (3, H, W) uint8 tensor as PNG."""
    if img.dtype != torch.uint8 or img.dim() != 3 or img.shape[0] != 3:
        raise ValueError(f"expected a (3, H, W) uint8 tensor, got {tuple(img.shape)} {img.dtype}")
    Image.fromarray(img.permute(1, 2, 0).numpy()).save(path)


def to_float(img: torch.Tensor) -> torch.Tensor:
    return img.to(torch.float32) / 255.0


@dataclass
class Scene:
    name: str
    meta: SceneMeta
    lr: torch.Tensor  # (3, h, w) uint8
    hr: torch.Tensor  # (3, h*s, w*s) uint8


def write_scene(folder: Path, meta: SceneMeta, lr: torch.Tensor, hr: torch.Tensor) -> None:
    """Write one scene folder. Refuses to overwrite an existing scene."""
    meta.validate()
    _check_sizes(meta, lr, hr, folder.name)
    folder.mkdir(parents=True, exist_ok=False)
    write_png(folder / "lr.png", lr)
    write_png(folder / "hr.png", hr)
    (folder / SCENE_FILE).write_text(meta.to_json(), encoding="utf-8")


def load_scene(folder: Path) -> Scene:
    meta = SceneMeta.from_json((folder / SCENE_FILE).read_text(encoding="utf-8"))
    lr = read_png(folder / "lr.png")
    hr = read_png(folder / "hr.png")
    _check_sizes(meta, lr, hr, folder.name)
    return Scene(folder.name, meta, lr, hr)


def _check_sizes(meta: SceneMeta, lr: torch.Tensor, hr: torch.Tensor, name: str) -> None:
    for label, img, (w, h) in (("lr", lr, meta.lr_size), ("hr", hr, meta.hr_size)):
        if tuple(img.shape[-2:]) != (h, w):
            raise ValueError(f"{name}: {label}.png is {img.shape[-1]}x{img.shape[-2]}, scene.json says {w}x{h}")


def scene_dirs(root: Path) -> list[Path]:
    """Every folder under `root` that has a scene.json, sorted by name."""
    return sorted(p.parent for p in root.glob(f"*/{SCENE_FILE}"))


def check_alignment(lr: torch.Tensor, hr: torch.Tensor, scale: int | float, max_shift: int = 2) -> tuple[int, int, float]:
    """Find the LR-pixel shift (dy, dx) that best lines HR up with LR.

    HR is box-downscaled to LR size and compared with LR at every shift up
    to `max_shift` pixels. A well-paired scene has its best match at (0, 0).
    Returns (dy, dx, mean absolute error in [0, 1] at that shift).
    A 1.5x pair uses area averaging over the uneven pixel boxes instead.
    """
    if float(scale).is_integer():
        small = make_lr(to_float(hr).unsqueeze(0), int(scale))[0]
    else:
        small = F.adaptive_avg_pool2d(to_float(hr).unsqueeze(0), tuple(lr.shape[-2:]))[0]
    ref = to_float(lr)
    m = max_shift
    core = ref[:, m:-m, m:-m]
    best = (0, 0, float("inf"))
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            h, w = core.shape[-2:]
            cand = small[:, m + dy : m + dy + h, m + dx : m + dx + w]
            err = float((cand - core).abs().mean())
            if err < best[2]:
                best = (dy, dx, err)
    return best


class RealPairs:
    """Real scenes to crop training batches from. Same `batch` API as SyntheticPairs.

    With a `mixer`, each sample's LR is made from its HR crop by a degradation
    the mixer draws (degrade.py), and the scenes' lr.png is not used.
    """

    def __init__(self, scenes: list[Scene], seed: int, mixer: Mixer | None = None) -> None:
        if not scenes:
            raise ValueError("no scenes")
        scales = {s.meta.scale for s in scenes}
        if len(scales) != 1:
            raise ValueError(f"scenes mix scales {sorted(scales)}")
        self.scale = norm_scale(scales.pop())
        self.scenes = scenes
        self.mixer = mixer
        self._gen = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self.scenes)

    def batch(self, batch_size: int, lr_crop: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return float (LR, HR) batches of shape (B, 3, c, c) and (B, 3, c*s, c*s)."""
        idx = torch.randint(0, len(self), (batch_size,), generator=self._gen)
        pairs = [
            random_pair_crop(self.scenes[i].lr, self.scenes[i].hr, lr_crop, self.scale, self._gen)
            for i in idx.tolist()
        ]
        hr = to_float(torch.stack([p[1] for p in pairs]))
        if self.mixer is None:
            lr = to_float(torch.stack([p[0] for p in pairs]))
        else:
            lr = torch.stack([degrade(h, self.scale, self.mixer.pick()) for h in hr])
            lr = (lr * 255.0).round() / 255.0  # 8 bits, like lr.png and the game's frame
        return lr, hr


def degrade_scenes(scenes: list[Scene], name: str) -> list[Scene]:
    """The same scenes with lr.png replaced by `name` applied to hr.png (for scoring)."""
    out = []
    for s in scenes:
        lr = degrade(to_float(s.hr), s.meta.scale, name)
        out.append(Scene(s.name, s.meta, (lr * 255.0).round().clamp(0, 255).to(torch.uint8), s.hr))
    return out


def split_scenes(scenes: list[Scene], val_fraction: float, seed: int) -> tuple[list[Scene], list[Scene]]:
    """Split by whole scenes, so no validation view is ever trained on."""
    if len(scenes) < 2:
        raise ValueError("need at least 2 scenes to split into train and validation")
    order = torch.randperm(len(scenes), generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = min(len(scenes) - 1, max(1, round(len(scenes) * val_fraction)))
    val = sorted((scenes[i] for i in order[:n_val]), key=lambda s: s.name)
    train = sorted((scenes[i] for i in order[n_val:]), key=lambda s: s.name)
    return train, val

