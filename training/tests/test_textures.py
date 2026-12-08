import hashlib
import io
import json

import numpy as np
import pytest
import torch
from PIL import Image

from xrender_train import textures
from xrender_train.gate import load_checked
from xrender_train.pairs import scene_dirs


def png_bytes(w: int, h: int, seed: int, bits: int = 8) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    if bits == 16:
        a = rng.integers(0, 65536, (h, w), dtype=np.uint16)
        Image.fromarray(a).save(buf, format="PNG")
    else:
        a = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        Image.fromarray(a).save(buf, format="PNG")
    return buf.getvalue()


def fake_api(n: int = 6, size: tuple[int, int] = (2048, 2048), bad_md5: str = ""):
    """A fake `get` serving n textures across two categories, plus a request log."""
    cats = ["rock", "wood"]
    assets = {f"tex_{i:02d}": {"categories": [cats[i % 2]], "authors": {"Someone": "All"}} for i in range(n)}
    pngs = {k: png_bytes(*size, seed=i) for i, k in enumerate(assets)}
    calls: list[str] = []

    def get(url: str) -> bytes:
        calls.append(url)
        if url.endswith("/assets?t=textures"):
            return json.dumps(assets).encode()
        if "/files/" in url:
            k = url.rsplit("/", 1)[1]
            md5 = "0" * 32 if k == bad_md5 else hashlib.md5(pngs[k]).hexdigest()
            return json.dumps({"Diffuse": {"2k": {"png": {"url": f"https://dl/{k}.png", "md5": md5}}}}).encode()
        return pngs[url.rsplit("/", 1)[1].removesuffix(".png")]

    return get, calls


def test_pick_assets_alternates_categories_and_has_no_duplicates():
    assets = {f"r{i}": {"categories": ["rock", "wood"]} for i in range(3)}
    assets |= {f"w{i}": {"categories": ["wood"]} for i in range(3)}
    ids = textures.pick_assets(assets, 6, seed=0)
    assert len(ids) == len(set(ids)) == 6
    assert textures.pick_assets(assets, 6, seed=0) == ids  # deterministic
    assert len(textures.pick_assets(assets, 100, seed=0)) == 6  # runs out cleanly


def test_fetch_writes_loadable_scenes(tmp_path):
    get, _ = fake_api(n=4)
    assert textures.fetch(tmp_path, count=4, seed=0, get=get, log=lambda _: None) == 4
    scenes = load_checked(tmp_path, log=lambda _: None)  # sizes + alignment pass
    assert len(scenes) == 4
    s = scenes[0]
    assert s.meta.game == "polyhaven" and s.meta.scale == 2
    assert tuple(s.hr.shape) == (3, 1080, 1920) and tuple(s.lr.shape) == (3, 540, 960)
    assert "CC0" in s.meta.note and "Someone" in s.meta.note


def test_fetch_resumes_without_refetching(tmp_path):
    get, _ = fake_api(n=4)
    textures.fetch(tmp_path, count=2, seed=0, get=get, log=lambda _: None)
    get2, calls = fake_api(n=4)
    assert textures.fetch(tmp_path, count=4, seed=0, get=get2, log=lambda _: None) == 2
    assert sum("/files/" in c for c in calls) == 2  # only the 2 new ones
    names = [d.name for d in scene_dirs(tmp_path)]
    assert [n[:4] for n in names] == ["0001", "0002", "0003", "0004"]


def test_fetch_skips_bad_md5_and_small_images(tmp_path):
    get, _ = fake_api(n=2, bad_md5="tex_00")
    assert textures.fetch(tmp_path, count=2, seed=0, get=get, log=lambda _: None) == 1
    get_small, _ = fake_api(n=1, size=(1024, 1024))
    assert textures.fetch(tmp_path / "small", count=1, seed=0, get=get_small, log=lambda _: None) == 0


def test_decode_png_16bit_grey_becomes_8bit_rgb():
    img = textures.decode_png(png_bytes(8, 4, seed=1, bits=16))
    assert img.dtype == torch.uint8 and tuple(img.shape) == (3, 4, 8)


def test_center_crop_rejects_small():
    with pytest.raises(ValueError):
        textures.center_crop(torch.zeros(3, 10, 10, dtype=torch.uint8), 20, 5)


def test_rescale_to_one_and_a_half(tmp_path):
    get, _ = fake_api(n=2)
    textures.fetch(tmp_path / "2x", count=2, seed=0, get=get, log=lambda _: None)
    assert textures.rescale(tmp_path / "2x", tmp_path / "15", 1.5, log=lambda _: None) == 2
    scenes = load_checked(tmp_path / "15", log=lambda _: None)
    s = scenes[0]
    assert s.meta.scale == 1.5 and tuple(s.lr.shape) == (3, 720, 1280)
    assert "CC0" in s.meta.note and "1280x720" in s.meta.settings
    assert textures.rescale(tmp_path / "2x", tmp_path / "15", 1.5, log=lambda _: None) == 0  # resumes
