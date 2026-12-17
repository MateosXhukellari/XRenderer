"""Frame generation prototype (#61 step 2): sequences, motion search, report."""

import math

import torch
import torch.nn.functional as F

from xrender_train import framegen as fg
from xrender_train.metrics import psnr
from xrender_train.pairs import SceneMeta, write_scene


def smooth_noise(size: int, seed: int = 0) -> torch.Tensor:
    """(1, 3, size, size) noise with features a few pixels wide: matchable
    at every level, with no repeating pattern."""
    g = torch.Generator().manual_seed(seed)
    small = torch.rand(1, 3, size // 4, size // 4, generator=g)
    return F.interpolate(small, size=(size, size), mode="bilinear", align_corners=False)


def test_static_sequence_is_three_equal_frames():
    base = smooth_noise(160)
    seq = fg.make_sequence(base, "static", 128)
    assert seq.shape == (3, 3, 128, 128)
    assert torch.allclose(seq[0], seq[1], atol=1e-6) and torch.allclose(seq[1], seq[2], atol=1e-6)


def test_pan_middle_frame_sits_halfway():
    base = smooth_noise(256)
    m = fg.Motion(shift=(8.0, -4.0))
    fg.CASE_MOTION["_test"] = m
    try:
        f0, mid, f1 = fg.make_sequence(base, "_test", 128)
    finally:
        del fg.CASE_MOTION["_test"]
    # Content moves by +shift: the middle frame is frame 0 moved by half.
    inner = (slice(None), slice(16, -16), slice(16, -16))
    moved = torch.roll(f0, shifts=(-2, 4), dims=(1, 2))
    assert torch.allclose(mid[inner], moved[inner], atol=1e-5)
    assert torch.allclose(f1[inner], torch.roll(f0, shifts=(-4, 8), dims=(1, 2))[inner], atol=1e-5)


def test_rotation_keeps_the_centre():
    base = smooth_noise(160)
    f0, mid, f1 = fg.make_sequence(base, "rotate", 128)
    c = 64
    assert torch.allclose(f0[:, c - 1 : c + 1, c - 1 : c + 1], f1[:, c - 1 : c + 1, c - 1 : c + 1], atol=0.05)
    assert math.isclose(fg.CASE_MOTION["rotate"].angle, math.radians(4))


def test_unknown_names_are_rejected():
    base = smooth_noise(160)
    for bad in (lambda: fg.make_sequence(base, "nope", 128), lambda: fg.interpolate(base, base, "nope")):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_static_frames_come_out_exact():
    base = smooth_noise(160)
    f0, mid, f1 = fg.make_sequence(base, "static", 128).unsqueeze(1)
    for m in fg.METHODS:
        assert psnr(fg.interpolate(f0, f1, m), mid) > 60, m


def test_motion_search_follows_a_pan_that_blend_ghosts():
    base = smooth_noise(320, seed=1)
    f0, mid, f1 = fg.make_sequence(base, "pan_medium", 256).unsqueeze(1)
    blend = psnr(fg.interpolate(f0, f1, "blend"), mid, border=fg.BORDER)
    found = psnr(fg.interpolate(f0, f1, "block_full"), mid, border=fg.BORDER)
    assert found > blend + 10, (found, blend)
    v = fg.estimate_motion(f0, f1, fg.SEARCHES["block_full"], subpixel=True)
    centre = v[0, :, 96:160, 96:160]
    assert torch.allclose(centre[0].median(), torch.tensor(20.0), atol=0.3)
    assert torch.allclose(centre[1].median(), torch.tensor(-8.0), atol=0.3)


def test_camera_guess_follows_a_pan_past_the_block_radius():
    # Half-motion (60, 15) px = 15 px on the 1/4 copy, past block radius 8.
    base = smooth_noise(768, seed=2)
    f0, mid, f1 = fg.make_sequence(base, "pan_fast", 640).unsqueeze(1)
    (g,) = fg.estimate_global(fg.luma(f0), fg.luma(f1))
    assert torch.allclose(g, torch.tensor([60.0, 16.0]), atol=4.0), g
    local = psnr(fg.interpolate(f0, f1, "block_full"), mid, border=fg.BORDER)
    camera = psnr(fg.interpolate(f0, f1, "global_full"), mid, border=fg.BORDER)
    assert camera > local + 5, (camera, local)
    # Too small for the camera search: no guess, same as block_full.
    small = fg.make_sequence(base, "pan_fast", 256)
    assert fg.estimate_global(fg.luma(small[:1]), fg.luma(small[2:])) == []


def test_median_removes_a_lone_wrong_vector():
    v = torch.zeros(2, 5, 5)
    v[:, 2, 2] = 30.0
    assert fg.median3(v).abs().max() == 0
    ramp = torch.arange(5.0).repeat(2, 5, 1)
    assert torch.equal(fg.median3(ramp)[:, 1:-1, 1:-1], ramp[:, 1:-1, 1:-1])


def test_frame_size_must_fit_the_blocks():
    f = torch.zeros(1, 3, 100, 100)
    try:
        fg.estimate_motion(f, f, fg.SEARCHES["block"])
    except ValueError as e:
        assert "multiple of 32" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_cost_counts_blocks_times_candidates():
    assert fg.cost("blend", (1080, 1920)) == 0
    # 1/4 of 1920x1080 in 8x8 blocks: 60 x 33 blocks, 17 x 17 candidates.
    assert fg.cost("block", (1080, 1920)) == 60 * 33 * 289
    assert fg.cost("block_full", (1080, 1920)) > fg.cost("block", (1080, 1920))
    assert fg.cost("global_full", (1080, 1920)) > fg.cost("block_full", (1080, 1920))


def test_cli_prints_a_table(tmp_path, capsys):
    g = torch.Generator().manual_seed(0)
    for i in range(2):
        hr = (torch.rand(3, 160, 160, generator=g) * 255).byte()
        lr = hr[:, ::2, ::2].contiguous()
        meta = SceneMeta(game="test", scale=2, lr_size=(80, 80), hr_size=(160, 160), settings="", note="")
        write_scene(tmp_path / f"{i + 1:04d}-noise", meta, lr, hr)
    out = tmp_path / "preview"
    assert fg.main(["--data", str(tmp_path), "--count", "1", "--size", "128", "--device", "cpu", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    for word in ("moving mean", "SAD/frame", *fg.METHODS, *fg.CASES):
        assert word in text, word
    assert (out / "pan_medium" / "1-truth.png").is_file()
