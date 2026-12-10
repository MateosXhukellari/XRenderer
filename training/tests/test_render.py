import pytest
import torch

from xrender_train.edges import edge_stats
from xrender_train.pairs import RealPairs, to_float
from xrender_train.render import _Shape, _grid, render_pair, render_scenes
from xrender_train.train import TrainConfig, train

from test_degrade import write_15


def textures(n: int = 2) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(1)
    return [(torch.rand(3, 60, 80, generator=gen) * 255).to(torch.uint8) for _ in range(n)]


@pytest.mark.parametrize("scale,lr_size,hr_size", [(1.5, 32, 48), (2, 32, 64)])
def test_sizes_and_types(scale, lr_size, hr_size):
    lr, hr = render_pair(textures(), lr_size, scale, torch.Generator().manual_seed(0))
    assert lr.shape == (3, lr_size, lr_size) and hr.shape == (3, hr_size, hr_size)
    assert lr.dtype == hr.dtype == torch.uint8


def test_deterministic_for_a_seed():
    a = render_pair(textures(), 32, 1.5, torch.Generator().manual_seed(3))
    b = render_pair(textures(), 32, 1.5, torch.Generator().manual_seed(3))
    c = render_pair(textures(), 32, 1.5, torch.Generator().manual_seed(4))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.equal(a[1], c[1])


def test_masks_are_point_sampled_at_both_sizes():
    # A shape's mask is 0 or 1 per pixel (no partial coverage) and covers
    # about the same share of the scene at both sizes.
    gen = torch.Generator().manual_seed(0)
    for _ in range(20):
        s = _Shape(gen)
        small, big = s.mask(*_grid(64)), s.mask(*_grid(96))
        assert small.dtype == big.dtype == torch.bool
        if s.kind != 3:  # thin lines may vanish at one size
            assert abs(small.float().mean() - big.float().mean()) < 0.05


def test_lr_is_rendered_not_downscaled_and_edges_are_hard():
    flat = [torch.full((3, 60, 80), v, dtype=torch.uint8) for v in (20, 230)]
    lrs = [render_pair(flat, 64, 1.5, torch.Generator().manual_seed(i))[0] for i in range(6)]
    stats = edge_stats(to_float(lrs[0]))
    for lr in lrs[1:]:
        stats += edge_stats(to_float(lr))
    assert stats.edges > 0
    assert stats.median() > 0.9  # no AA: edges are 1-pixel steps


def test_rejects_bad_sizes():
    with pytest.raises(ValueError, match="multiple of 2"):
        render_pair(textures(), 33, 1.5, torch.Generator())
    with pytest.raises(ValueError, match="no textures"):
        render_pair([], 32, 1.5, torch.Generator())


def test_render_scenes_crop_like_real_pairs():
    scenes = render_scenes(textures(), 3, 32, 1.5, seed=0)
    assert [s.name for s in scenes] == ["0001-shapes", "0002-shapes", "0003-shapes"]
    lr, hr = RealPairs(scenes, seed=0).batch(4, 8)
    assert lr.shape == (4, 3, 8, 8) and hr.shape == (4, 3, 12, 12)


def test_train_with_shapes_reports_a_shapes_section(tmp_path):
    write_15(tmp_path, 4)
    cfg = TrainConfig(data=str(tmp_path), channels=8, steps=10, batch=4, lr_crop=8, device="cpu",
                      log_every=1000, degrade="point", shapes=0.5, shapes_count=4, shapes_size=16)
    r = train(cfg, log=lambda *_: None)
    # One per-scene table for each of the 4 degradations (gate.py scores
    # them all) plus the rendered shapes, and a summary row for the shapes.
    assert r.report.count("| **mean** |") == 5
    assert "| rendered shapes (no-AA LR, #86) |" in r.report and "LR point-sampled" in r.report


@pytest.mark.parametrize("cfg", [
    TrainConfig(steps=1, shapes=0.5, device="cpu"),
    TrainConfig(steps=1, shapes=1.0, data="x", device="cpu"),
])
def test_train_shapes_checks(cfg):
    with pytest.raises(ValueError, match="--shapes"):
        train(cfg, log=lambda *_: None)


def test_supersampled_hr_has_soft_edges_and_same_lr():
    flat = [torch.full((3, 60, 80), v, dtype=torch.uint8) for v in (20, 230)]
    a = render_pair(flat, 32, 1.5, torch.Generator().manual_seed(2), hr_ssaa=1)
    b = render_pair(flat, 32, 1.5, torch.Generator().manual_seed(2), hr_ssaa=4)
    assert torch.equal(a[0], b[0])  # LR is the same no-AA render
    assert b[1].shape == a[1].shape
    hard = edge_stats(to_float(a[1])).median()
    soft = edge_stats(to_float(b[1])).median()
    assert soft < hard
