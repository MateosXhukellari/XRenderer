import json

import pytest
import torch

from xrender_train.data import make_lr
from xrender_train.gate import SceneScore, load_checked, report
from xrender_train.pairs import (
    RealPairs,
    SceneMeta,
    check_alignment,
    load_scene,
    read_png,
    scene_dirs,
    split_scenes,
    write_png,
    write_scene,
)
from xrender_train.synthetic import synthetic_image
from xrender_train.train import TrainConfig, train


def fake_pair(seed: int, lr_w: int = 48, lr_h: int = 32, scale: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """A uint8 (LR, HR) pair. HR is a synthetic image; LR is its box downscale."""
    gen = torch.Generator().manual_seed(seed)
    side = max(lr_w, lr_h) * scale
    hr = synthetic_image(side, gen)[:, : lr_h * scale, : lr_w * scale]
    lr = make_lr(hr, scale)
    return (lr * 255).round().to(torch.uint8), (hr * 255).round().to(torch.uint8)


def meta(lr_w: int = 48, lr_h: int = 32, scale: int = 2) -> SceneMeta:
    return SceneMeta(game="test", scale=scale, lr_size=(lr_w, lr_h), hr_size=(lr_w * scale, lr_h * scale))


def make_dataset(root, n: int) -> None:
    for i in range(n):
        lr, hr = fake_pair(i)
        write_scene(root / f"{i:04d}-scene", meta(), lr, hr)


def test_png_roundtrip(tmp_path):
    img = torch.randint(0, 256, (3, 5, 7), dtype=torch.uint8)
    write_png(tmp_path / "a.png", img)
    assert torch.equal(read_png(tmp_path / "a.png"), img)


def test_scene_roundtrip(tmp_path):
    lr, hr = fake_pair(0)
    m = meta()
    m.note = "bridge, dusk"
    write_scene(tmp_path / "0001-bridge", m, lr, hr)
    s = load_scene(tmp_path / "0001-bridge")
    assert s.name == "0001-bridge" and s.meta == m
    assert torch.equal(s.lr, lr) and torch.equal(s.hr, hr)
    with pytest.raises(FileExistsError):
        write_scene(tmp_path / "0001-bridge", m, lr, hr)


def test_scene_json_is_strict():
    good = json.loads(meta().to_json())
    assert SceneMeta.from_json(json.dumps(good)) == meta()
    for bad in (
        {**good, "version": 2},
        {**good, "extra": 1},
        {**good, "hr_size": [96, 66]},
        {**good, "lr_size": [48]},
        {**good, "scale": 1, "hr_size": [48, 32]},
    ):
        with pytest.raises(ValueError):
            SceneMeta.from_json(json.dumps(bad))


def test_load_rejects_wrong_png_size(tmp_path):
    lr, hr = fake_pair(0)
    write_scene(tmp_path / "s", meta(), lr, hr)
    write_png(tmp_path / "s" / "hr.png", hr[:, :-2, :])
    with pytest.raises(ValueError, match="hr.png"):
        load_scene(tmp_path / "s")


def test_alignment_check_finds_camera_shift():
    lr, hr = fake_pair(3, lr_w=64, lr_h=48)
    dy, dx, err = check_alignment(lr, hr, 2)
    assert (dy, dx) == (0, 0) and err < 0.01
    # Move the HR view down by 2 HR pixels (1 LR pixel) and right by 4 (2 LR).
    moved = torch.roll(hr, shifts=(2, 4), dims=(1, 2))
    dy, dx, _ = check_alignment(lr, moved, 2)
    assert (dy, dx) == (1, 2)


def fake_pair_15(seed: int, lr_w: int = 64, lr_h: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
    """A uint8 1.5x pair: LR is HR area-averaged down to 2/3 the size."""
    hr_w, hr_h = lr_w * 3 // 2, lr_h * 3 // 2
    hr = synthetic_image(max(hr_w, hr_h), torch.Generator().manual_seed(seed))[:, :hr_h, :hr_w]
    lr = torch.nn.functional.adaptive_avg_pool2d(hr.unsqueeze(0), (lr_h, lr_w))[0]
    return (lr * 255).round().to(torch.uint8), (hr * 255).round().to(torch.uint8)


def test_scene_json_accepts_one_and_a_half(tmp_path):
    m = SceneMeta(game="pbz", scale=1.5, lr_size=(1280, 720), hr_size=(1920, 1080))
    assert SceneMeta.from_json(m.to_json()) == m
    assert json.loads(m.to_json())["scale"] == 1.5
    # An odd LR width has no whole-pixel 1.5x size.
    with pytest.raises(ValueError):
        SceneMeta(game="pbz", scale=1.5, lr_size=(1281, 720), hr_size=(1921, 1080)).validate()
    with pytest.raises(ValueError):
        SceneMeta(game="pbz", scale=1.25, lr_size=(1280, 720), hr_size=(1600, 900)).validate()
    lr, hr = fake_pair_15(1, lr_w=32, lr_h=16)
    small = SceneMeta(game="pbz", scale=1.5, lr_size=(32, 16), hr_size=(48, 24))
    write_scene(tmp_path / "0001-x", small, lr, hr)
    assert load_scene(tmp_path / "0001-x").meta.scale == 1.5


def test_alignment_check_at_one_and_a_half():
    lr, hr = fake_pair_15(3)
    dy, dx, err = check_alignment(lr, hr, 1.5)
    assert (dy, dx) == (0, 0) and err < 0.01
    # 3 HR pixels = 2 LR pixels at 1.5x.
    dy, dx, _ = check_alignment(lr, torch.roll(hr, shifts=(3, 0), dims=(1, 2)), 1.5)
    assert (dy, dx) == (2, 0)


def test_real_pairs_one_and_a_half_crops_line_up(tmp_path):
    lr, hr = fake_pair_15(0, lr_w=32, lr_h=16)
    write_scene(tmp_path / "s", SceneMeta(game="t", scale=1.5, lr_size=(32, 16), hr_size=(48, 24)), lr, hr)
    pairs = RealPairs([load_scene(tmp_path / "s")], seed=0)
    assert pairs.scale == 1.5
    x, y = pairs.batch(4, 8)
    assert x.shape == (4, 3, 8, 8) and y.shape == (4, 3, 12, 12)
    # Each LR crop is the area downscale of its HR crop (even offsets).
    small = torch.nn.functional.adaptive_avg_pool2d(y, (8, 8))
    assert (small - x).abs().max() <= 1 / 255 + 1e-6
    with pytest.raises(ValueError, match="multiple of 2"):
        pairs.batch(1, 7)


def test_train_on_one_and_a_half_scenes(tmp_path):
    for i in range(4):
        lr, hr = fake_pair_15(i, lr_w=32, lr_h=24)
        write_scene(tmp_path / f"{i:04d}-s", SceneMeta(game="t", scale=1.5, lr_size=(32, 24), hr_size=(48, 36)), lr, hr)
    cfg = TrainConfig(data=str(tmp_path), channels=8, steps=20, batch=4, lr_crop=8, device="cpu", log_every=1000)
    r = train(cfg, log=lambda *_: None)
    assert r.model.scale == 1.5
    assert "| **mean** |" in r.report


def test_load_checked_skips_misaligned(tmp_path):
    make_dataset(tmp_path, 3)
    lr, hr = fake_pair(9)
    write_scene(tmp_path / "0009-moved", meta(), lr, torch.roll(hr, shifts=2, dims=2))
    logs = []
    scenes = load_checked(tmp_path, log=logs.append)
    assert [s.name for s in scenes] == ["0000-scene", "0001-scene", "0002-scene"]
    assert any(line.startswith("skip 0009-moved") for line in logs)


def test_split_is_by_scene_and_deterministic(tmp_path):
    make_dataset(tmp_path, 10)
    scenes = [load_scene(d) for d in scene_dirs(tmp_path)]
    tr, va = split_scenes(scenes, 0.2, seed=0)
    assert len(va) == 2 and len(tr) == 8
    assert not {s.name for s in tr} & {s.name for s in va}
    tr2, va2 = split_scenes(scenes, 0.2, seed=0)
    assert [s.name for s in va2] == [s.name for s in va]
    with pytest.raises(ValueError):
        split_scenes(scenes[:1], 0.2, seed=0)


def test_real_pairs_batch(tmp_path):
    make_dataset(tmp_path, 2)
    ds = RealPairs([load_scene(d) for d in scene_dirs(tmp_path)], seed=0)
    lr, hr = ds.batch(4, lr_crop=16)
    assert lr.shape == (4, 3, 16, 16) and hr.shape == (4, 3, 32, 32)
    assert lr.dtype == torch.float32 and 0 <= lr.min() and lr.max() <= 1
    # LR was made from HR, so the crops must still line up (up to uint8 rounding).
    assert (make_lr(hr, 2) - lr).abs().max() < 2 / 255


def test_report_markdown():
    text = report([SceneScore("a", 30.0, 31.0), SceneScore("b", 28.0, 27.5)], "t")
    assert "| a | 30.00 dB | 31.00 dB | +1.00 dB |" in text
    assert "| **mean** | 29.00 dB | 29.25 dB | +0.25 dB |" in text
    assert "1 of 2" in text


def test_train_on_real_scenes(tmp_path):
    make_dataset(tmp_path, 5)
    cfg = TrainConfig(data=str(tmp_path), steps=30, batch=8, lr_crop=16, device="cpu", log_every=1000)
    r = train(cfg, log=lambda *_: None)
    assert r.model.scale == 2
    assert "| **mean** |" in r.report and "1 validation scenes" in r.report
