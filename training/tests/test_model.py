import torch

from xrender_train.metrics import psnr
from xrender_train.model import ResidualUpscaler, bicubic
from xrender_train.train import TrainConfig, train


def test_output_shape():
    m = ResidualUpscaler(scale=2, channels=8, depth=3)
    assert m(torch.rand(2, 3, 10, 12)).shape == (2, 3, 20, 24)


def test_untrained_model_is_exactly_bicubic():
    m = ResidualUpscaler()
    lr = torch.rand(1, 3, 16, 16)
    assert torch.equal(m(lr), bicubic(lr, 2))


def test_macs_per_lr_pixel():
    # 3->16, 16->16, 16->12 convs, all 3x3.
    assert ResidualUpscaler(2, 16, 3).macs_per_lr_pixel() == 9 * (3 * 16 + 16 * 16 + 16 * 12)


def test_psnr_identical_and_known_value():
    x = torch.rand(1, 3, 8, 8)
    assert psnr(x, x) > 100
    assert abs(psnr(torch.zeros(1, 1, 4, 4), torch.full((1, 1, 4, 4), 0.1)) - 20.0) < 1e-4


def test_short_training_beats_bicubic():
    # Small and CPU-friendly. The full run (`python -m xrender_train.train`)
    # gives a bigger gain.
    cfg = TrainConfig(steps=500, batch=16, lr_crop=24, train_images=32, val_images=4,
                      hr_size=96, device="cpu", log_every=10_000)
    r = train(cfg, log=lambda *_: None)
    assert r.psnr_model > r.psnr_bicubic + 0.1, (r.psnr_bicubic, r.psnr_model)


def test_one_and_a_half_untrained_is_bicubic_and_shapes():
    m = ResidualUpscaler(1.5, 32, 3)
    assert (m.unshuffle, m.shuffle) == (2, 3)
    assert m.convs[0].in_channels == 12 and m.convs[-1].out_channels == 27
    lr = torch.rand(1, 3, 8, 12)
    out = m(lr)
    assert out.shape == (1, 3, 12, 18)
    assert torch.allclose(out, bicubic(lr, 1.5), atol=1e-6)
    # Convs run at a quarter of the LR pixels.
    assert m.macs_per_lr_pixel() == 9 * (12 * 32 + 32 * 32 + 32 * 27) / 4


def test_one_and_a_half_rejects_odd_sizes_and_unknown_scales():
    import pytest

    with pytest.raises(ValueError):
        ResidualUpscaler(1.5, 8, 2)(torch.rand(1, 3, 7, 12))
    with pytest.raises(ValueError):
        ResidualUpscaler(2.5)


def test_bicubic_by_size_equals_scale_factor_for_integers():
    lr = torch.rand(1, 3, 6, 10)
    ref = torch.nn.functional.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False)
    assert torch.allclose(bicubic(lr, 2), ref, atol=1e-6)
