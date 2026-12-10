"""Fetch CC0 textures from Poly Haven and save them as test scenes (#57).

Usage (from training/):
    python -m xrender_train.textures --out ../data/polyhaven            # 40 scenes
    python -m xrender_train.train --data ../data/polyhaven
    # 1.5x (1280x720 -> 1920x1080) from those scenes, without downloading again:
    python -m xrender_train.textures --scale 1.5 --from ../data/polyhaven --out ../data/polyhaven-1.5x
    # point-sampled LR, like a game at 720p without anti-aliasing (#77):
    python -m xrender_train.textures --scale 1.5 --degrade point --from ../data/polyhaven --out ../data/polyhaven-1.5x-point

Each scene is one texture's 2k diffuse (colour) map, center-cropped to
1920x1080. LR is that image box-downscaled 2x to 960x540 (or area-averaged
to 1280x720 with --scale 1.5), the same way the synthetic data is made. So the scenes have the same sizes as a game's
frames and load with the normal scene loader (docs/DATASET.md).

--degrade picks another way to make LR (degrade.py): `point` aliases the way
a game rendering at low resolution without anti-aliasing does. scene.json's
`settings` records which one. To train on a mix, keep one dataset and use
`train --degrade` instead, which remakes LR from hr.png on the fly.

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

from .degrade import DEGRADATIONS, DESCRIPTIONS, degrade
from .model import norm_scale
from .pairs import SceneMeta, load_scene, scene_dirs, write_scene

API = "https://api.polyhaven.com"
USER_AGENT = "xrender-texture-fetch/0.1"
GAME = "polyhaven"
HR_SIZE = (1920, 1080)  # (width, height), same as a game's HR frame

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


def make_scene_images(
    hr_full: torch.Tensor, scale: int | float = 2, how: str = "area"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop to HR_SIZE and downscale with degradation `how`. Returns uint8 (LR, HR)."""
    hr = center_crop(hr_full, *HR_SIZE)
    lr = degrade(hr.to(torch.float32) / 255.0, scale, how)
    return (lr * 255.0).round().clamp(0, 255).to(torch.uint8), hr.contiguous()


def scene_meta(lr: torch.Tensor, scale: int | float, note: str, how: str = "area") -> SceneMeta:
    if how == "area":
        method = "2x box downscale" if scale == 2 else f"area downscale to {lr.shape[-1]}x{lr.shape[-2]}"
    else:
        method = f"{DESCRIPTIONS[how]} to {lr.shape[-1]}x{lr.shape[-2]}"
    return SceneMeta(
        game=GAME,
        scale=scale,
        lr_size=(lr.shape[-1], lr.shape[-2]),
        hr_size=HR_SIZE,
        settings=f"computed LR: {method} of HR",
        note=note,
        captured=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def rescale(src: Path, out: Path, scale: int | float, log=print, how: str = "area") -> int:
    """Rebuild every scene under `src` at another scale or degradation from its hr.png.
    Existing scenes in `out` are kept. Returns the number of new scenes."""
    scale = norm_scale(scale)
    written = 0
    for d in scene_dirs(src):
        if (out / d.name).exists():
            log(f"have {d.name}")
            continue
        s = load_scene(d)
        lr, hr = make_scene_images(s.hr, scale, how)
        write_scene(out / d.name, scene_meta(lr, scale, s.meta.note, how), lr, hr)
        log(f"new  {d.name}")
        written += 1
    return written


def fetch(
    out: Path, count: int, seed: int, get: Fetch = http_get, log=print, scale: int | float = 2, how: str = "area"
) -> int:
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
            lr, hr = make_scene_images(decode_png(data), scale, how)
        except ValueError as e:
            log(f"skip {asset_id}: {e}")
            continue
        authors = ", ".join(assets[asset_id].get("authors", {})) or "unknown"
        meta = scene_meta(lr, scale, f"Poly Haven texture {asset_id} by {authors}, CC0 ({entry['url']})", how)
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
    p.add_argument("--scale", type=float, default=2.0, help="2 (960x540 LR) or 1.5 (1280x720 LR)")
    p.add_argument("--from", dest="src", type=Path, help="rebuild these scenes' hr.png instead of downloading")
    p.add_argument("--degrade", default="area", choices=list(DEGRADATIONS), help="how LR is made from HR")
    args = p.parse_args(argv)
    if args.src:
        n = rescale(args.src, args.out, args.scale, how=args.degrade)
    else:
        n = fetch(args.out, args.count, args.seed, scale=norm_scale(args.scale), how=args.degrade)
    print(f"{n} new scenes in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
