import pytest
import torch

from xrender_train.fsr import DEFAULT_SHARPNESS, easu, fsr1, rcas, rcp_lo, rcp_med, rsq_lo
from xrender_train.gate import SceneScore, report


def test_fast_reciprocals_are_close_and_finite_at_zero():
    a = torch.tensor([0.01, 0.3, 1.0, 7.5, 300.0])
    assert torch.allclose(rcp_lo(a), 1 / a, rtol=0.07)
    assert torch.allclose(rcp_med(a), 1 / a, rtol=0.005)
    assert torch.allclose(rsq_lo(a), a.rsqrt(), rtol=0.05)  # the 'Lo' versions are rough by design
    z = rcp_lo(torch.zeros(1))
    assert torch.isfinite(z).all() and float(z) > 1e37  # 0 * rcp_lo(0) stays 0, as on the GPU


@pytest.mark.parametrize("scale", [1.5, 2])
def test_flat_image_stays_flat(scale):
    x = torch.full((1, 3, 8, 10), 0.4)
    y = easu(x, (int(8 * scale), int(10 * scale)))
    assert y.shape == (1, 3, int(8 * scale), int(10 * scale))
    assert torch.allclose(y, x.mean().expand_as(y), atol=1e-6)


def test_shapes_and_unbatched():
    x = torch.rand(3, 12, 16, generator=torch.Generator().manual_seed(0))
    assert fsr1(x, 1.5).shape == (3, 18, 24)
    assert fsr1(x.unsqueeze(0), 2, sharpness=None).shape == (1, 3, 24, 32)


def test_easu_never_rings_past_its_four_nearest_pixels():
    x = torch.zeros(1, 3, 12, 12)
    x[..., 6:] = 1.0  # a hard vertical edge
    y = easu(x, (24, 24))
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0
    assert torch.equal(y[..., :10], torch.zeros_like(y[..., :10]))  # far left stays black
    assert torch.equal(y[..., 14:], torch.ones_like(y[..., 14:]))  # far right stays white


def test_easu_follows_a_smooth_ramp():
    ramp = torch.linspace(0.2, 0.8, 32).expand(1, 3, 32, 32).contiguous()
    y = easu(ramp, (64, 64))
    want = torch.linspace(0.2, 0.8, 32)
    # interior output column x maps to LR position (x + 0.5) / 2 - 0.5
    pos = (torch.arange(64) + 0.5) / 2 - 0.5
    expect = 0.2 + 0.6 * pos / 31
    assert torch.allclose(y[0, 0, 32, 4:-4], expect[4:-4], atol=2e-3), (want, y[0, 0, 32])


def test_easu_keeps_a_diagonal_edge_sharper_than_bilinear():
    n = 24
    yy, xx = torch.meshgrid(torch.arange(2 * n), torch.arange(2 * n), indexing="ij")
    hr = ((xx + yy) > 2 * n).float().expand(1, 3, 2 * n, 2 * n)
    lr = torch.nn.functional.avg_pool2d(hr, 2)
    up_e = easu(lr, (2 * n, 2 * n))
    up_b = torch.nn.functional.interpolate(lr, scale_factor=2, mode="bilinear", align_corners=False)
    inner = (slice(None), slice(None), slice(4, -4), slice(4, -4))
    assert float((up_e - hr)[inner].abs().mean()) < float((up_b - hr)[inner].abs().mean())


def test_rcas_sharpens_without_leaving_the_range():
    x = torch.full((1, 3, 16, 16), 0.25)
    x[..., 8:] = 0.75  # mid-grey: next to pure black or white RCAS can't sharpen without clipping
    soft = torch.nn.functional.avg_pool2d(torch.nn.functional.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    sharp = rcas(soft, 0.0)
    row = soft[0, 0, 8]
    # the ramp 6..9 keeps its middle; its corners get darker / brighter
    assert float(sharp[0, 0, 8, 6]) < float(row[6]) - 0.05 and float(sharp[0, 0, 8, 9]) > float(row[9]) + 0.05
    assert float(sharp.min()) >= 0.0 and float(sharp.max()) <= 1.0
    flat = torch.zeros(1, 3, 8, 8)
    flat[..., 4:] = 1.0
    assert torch.allclose(rcas(flat, 0.0), flat * rcp_med(torch.ones(())), atol=1e-6)  # touches 0 and 1: no sharpening
    weaker = rcas(soft, 2.0)  # two stops = a quarter of the strength
    assert row[9] < float(weaker[0, 0, 8, 9]) < float(sharp[0, 0, 8, 9])
    assert DEFAULT_SHARPNESS == 0.2


def test_report_has_an_fsr_column_when_scored():
    text = report([SceneScore("a", 30.0, 31.0, 30.5), SceneScore("b", 28.0, 27.5, 28.2)], "t")
    assert "| Scene | Bicubic | FSR 1 | Model | Gain |" in text
    assert "| **mean** | 29.00 dB | 29.35 dB | 29.25 dB | +0.25 dB |" in text
    assert "FSR 1 on 1." in text
