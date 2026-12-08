"""Fetch CC0 textures from Poly Haven and save them as test scenes (#57).

Usage (from training/):
    python -m xrender_train.textures --out ../data/polyhaven            # 40 scenes
    python -m xrender_train.train --data ../data/polyhaven

Each scene is one texture's 2k diffuse (colour) map, center-cropped to
1920x1080. LR is that image box-downscaled 2x to 960x540, the same way the
synthetic data is made. So the scenes have the same sizes as a Sekiro pair
and load with the normal scene loader (docs/DATASET.md).

This is for testing the pipeline without game captures. A computed LR does
not alias the way a game rendering at low resolution does, so a model trained
here is a generic baseline, not a game model.

Poly Haven assets are CC0 (https://polyhaven.com/license): any use, no
attribution required. The author is still noted in scene.json. Files are
checked against the md5 the API lists. Scenes that already exist are kept,
so a run that stopped can be restarted.
"""

import argparse
import hashlib
import io
import json
import random
import sys
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import make_lr
from .pairs import SceneMeta, scene_dirs, write_scene

API = "https://api.polyhaven.com"
USER_AGENT = "xrender-texture-fetch/0.1"
GAME = "polyhaven"
HR_SIZE = (1920, 1080)  # (width, height), same as a game's HR frame
SCALE = 2

# Categories to draw from in turn, so the set mixes surfaces instead of being
# mostly floors and walls (the two biggest categories).
CATEGORIES = (
    "rock", "wood", "brick", "terrain", "fabric", "metal", "bark",
    "cobblestone", "plaster-concrete", "sand", "roofing", "asphalt",
)

Fetch = Callable[[str], bytes]


def http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def pick_assets(assets: dict, count: int, seed: int) -> list[str]:
    """Pick `count` texture ids, taking one category at a time in turn."""
    rng = random.Random(seed)
    pools = []
    for cat in CATEGORIES:
        ids = sorted(k for k, v in assets.items() if cat in v.get("categories", []))
        rng.shuffle(ids)
        pools.append(ids)
    picked: list[str] = []
    seen: set[str] = set()
    while len(picked) < count and any(pools):
        for pool in pools:
            while pool and pool[-1] in seen:
                pool.pop()
            if pool and len(picked) < count:
                seen.add(pool[-1])
                picked.append(pool.pop())
    return picked


def center_crop(img: torch.Tensor, w: int, h: int) -> torch.Tensor:
    _, ih, iw = img.shape
    if iw < w or ih < h:
        raise ValueError(f"image is {iw}x{ih}, smaller than {w}x{h}")
    y, x = (ih - h) // 2, (iw - w) // 2
    return img[:, y : y + h, x : x + w]


def decode_png(data: bytes) -> torch.Tensor:
    """PNG bytes -> (3, H, W) uint8. 16-bit PNGs are reduced to 8 bits."""
    with Image.open(io.BytesIO(data)) as im:
        a = np.asarray(im)
        if a.dtype == np.uint16:
            a = (a.astype(np.float32) / 257.0).round().astype(np.uint8)
            if a.ndim == 2:
                a = np.stack([a] * 3, axis=-1)
            a = a[..., :3]
        else:
            a = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous()


def make_scene_images(hr_full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop to HR_SIZE and box-downscale. Returns uint8 (LR, HR)."""
    hr = center_crop(hr_full, *HR_SIZE)
    lr = make_lr(hr.to(torch.float32) / 255.0, SCALE)
    return (lr * 255.0).round().clamp(0, 255).to(torch.uint8), hr.contiguous()


def fetch(out: Path, count: int, seed: int, get: Fetch = http_get, log=print) -> int:
    """Write up to `count` scenes under `out`. Returns the number of new scenes."""
    out.mkdir(parents=True, exist_ok=True)
    existing = {d.name.split("-", 1)[1]: d for d in scene_dirs(out)}
    assets = json.loads(get(f"{API}/assets?t=textures").decode("utf-8"))
    ids = pick_assets(assets, count, seed)
    next_num = max((int(d.name[:4]) for d in existing.values()), default=0) + 1
    written = 0
    for asset_id in ids:
        if asset_id in existing:
            log(f"have {existing[asset_id].name}")
            continue
        files = json.loads(get(f"{API}/files/{asset_id}").decode("utf-8"))
        entry = files.get("Diffuse", {}).get("2k", {}).get("png")
        if not entry:
            log(f"skip {asset_id}: no 2k PNG diffuse map")
            continue
        data = get(entry["url"])
        if hashlib.md5(data).hexdigest() != entry["md5"]:
            log(f"skip {asset_id}: md5 mismatch")
            continue
        try:
            lr, hr = make_scene_images(decode_png(data))
        except ValueError as e:
            log(f"skip {asset_id}: {e}")
            continue
        authors = ", ".join(assets[asset_id].get("authors", {})) or "unknown"
        meta = SceneMeta(
            game=GAME,
            scale=SCALE,
            lr_size=(HR_SIZE[0] // SCALE, HR_SIZE[1] // SCALE),
            hr_size=HR_SIZE,
            settings="computed LR: 2x box downscale of HR",
            note=f"Poly Haven texture {asset_id} by {authors}, CC0 ({entry['url']})",
            captured=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        name = f"{next_num:04d}-{asset_id}"
        write_scene(out / name, meta, lr, hr)
        log(f"new  {name}")
        next_num += 1
        written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("../data") / GAME)
    p.add_argument("--count", type=int, default=40)
    p.add_argument("--seed", type=int, default=0, help="which textures get picked")
    args = p.parse_args(argv)
    n = fetch(args.out, args.count, args.seed)
    print(f"{n} new scenes in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
