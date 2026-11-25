import pytest
import torch

from xrender_train.data import SyntheticPairs, make_lr, random_pair_crop
from xrender_train.synthetic import synthetic_image


def test_synthetic_image_shape_range_and_determinism():
    a = synthetic_image(64, torch.Generator().manual_seed(7))
    b = synthetic_image(64, torch.Generator().manual_seed(7))
    c = synthetic_image(64, torch.Generator().manual_seed(8))
    assert a.shape == (3, 64, 64) and a.dtype == torch.float32
    assert a.min() >= 0 and a.max() <= 1
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
    assert a.std() > 0.05  # not a flat image


def test_make_lr_is_block_mean():
    hr = torch.rand(3, 8, 6)
    lr = make_lr(hr, 2)
    assert lr.shape == (3, 4, 3)
    assert torch.allclose(lr[:, 1, 2], hr[:, 2:4, 4:6].mean(dim=(1, 2)))
    with pytest.raises(ValueError):
        make_lr(torch.rand(3, 7, 6), 2)


def test_pair_crop_is_aligned():
    # Encode each HR pixel's position in its value. An aligned LR crop must
    # then equal the downscaled HR crop exactly.
    scale, h, w = 2, 24, 32
    ys = torch.arange(h * scale, dtype=torch.float32).view(-1, 1).expand(-1, w * scale)
    xs = torch.arange(w * scale, dtype=torch.float32).view(1, -1).expand(h * scale, -1)
    hr = torch.stack([ys, xs, ys * 1000 + xs])
    lr = make_lr(hr, scale)
    gen = torch.Generator().manual_seed(0)
    for _ in range(20):
        lr_p, hr_p = random_pair_crop(lr, hr, 8, scale, gen)
        assert lr_p.shape == (3, 8, 8) and hr_p.shape == (3, 16, 16)
        assert torch.equal(make_lr(hr_p, scale), lr_p)


def test_pair_crop_rejects_bad_sizes():
    lr, hr = torch.rand(3, 8, 8), torch.rand(3, 16, 16)
    gen = torch.Generator()
    with pytest.raises(ValueError):
        random_pair_crop(lr, hr, 9, 2, gen)
    with pytest.raises(ValueError):
        random_pair_crop(lr, torch.rand(3, 15, 16), 4, 2, gen)


def test_synthetic_pairs_batch():
    ds = SyntheticPairs(n_images=4, hr_size=64, scale=2, seed=1)
    lr, hr = ds.batch(5, lr_crop=16)
    assert lr.shape == (5, 3, 16, 16) and hr.shape == (5, 3, 32, 32)
    assert torch.allclose(make_lr(hr, 2), lr)
