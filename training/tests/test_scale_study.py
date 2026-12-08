import pytest
import torch

from xrender_train import scale_study as ss
from xrender_train.pairs import SceneMeta, write_scene


@pytest.mark.parametrize("kind", ["post", "block"])
def test_untrained_is_exactly_bicubic(kind):
    lr = torch.rand(1, 3, 8, 12)
    out = ss.KINDS[kind](8, 3)(lr)
    assert out.shape == (1, 3, 12, 18)
    assert torch.allclose(out, ss.bicubic_to(lr, (12, 18)), atol=1e-6)


def test_up2down_shape():
    assert ss.Up2Down(8, 2)(torch.rand(1, 3, 8, 12)).shape == (1, 3, 12, 18)


def test_block_rejects_odd_sizes():
    with pytest.raises(ValueError):
        ss.Block(8, 2)(torch.rand(1, 3, 7, 12))


def test_macs_per_lr_pixel():
    # Block runs on 1/4 of the LR pixels, Post on 2.25x as many.
    assert ss.Block(32, 3).macs_per_lr_pixel() == (12 * 32 + 32 * 32 + 32 * 27) * 9 / 4
    assert ss.Post(12, 3).macs_per_lr_pixel() == (3 * 12 + 12 * 12 + 12 * 3) * 9 * 2.25


def test_crops_are_aligned():
    hr = (torch.rand(3, 30, 36) * 255).to(torch.uint8)
    lr = (ss.make_lr15(hr.float().unsqueeze(0) / 255)[0] * 255).round().to(torch.uint8)
    x, y = ss.random_crops([lr], [hr], 4, 8, torch.Generator().manual_seed(0))
    assert x.shape == (4, 3, 8, 8) and y.shape == (4, 3, 12, 12)
    # Each LR crop is the area downscale of its HR crop (up to uint8 rounding).
    assert (ss.make_lr15(y) - x).abs().max() <= 1 / 255 + 1e-6


def test_parse_configs():
    assert ss.parse_configs("post:12x3,block:32x4") == [("post", 12, 3), ("block", 32, 4)]
    with pytest.raises(ValueError):
        ss.parse_configs("nope:4x2")


def test_study_runs(tmp_path):
    for i in range(3):
        hr = (torch.rand(3, 48, 48) * 255).to(torch.uint8)
        lr = hr[:, ::2, ::2].contiguous()
        meta = SceneMeta(game="t", scale=2, lr_size=(24, 24), hr_size=(48, 48))
        write_scene(tmp_path / f"{i:04d}-s", meta, lr, hr)
    base, rows = ss.study(tmp_path, [("block", 8, 2), ("post", 4, 2)], steps=3, batch=2, lr_crop=8,
                          val_fraction=0.34, seed=0, device=torch.device("cpu"), log=lambda _: None)
    assert [r.name for r in rows] == ["bicubic", "block 8x2", "post 4x2"]
