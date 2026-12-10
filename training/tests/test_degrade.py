import pytest
import torch

from xrender_train import textures
from xrender_train.data import make_lr
from xrender_train.degrade import DEGRADATIONS, Mixer, degrade, format_mix, parse_mix
from xrender_train import gate
from xrender_train.gate import DegradationScore, SceneScore, gate_passed, gate_report, load_checked, parse_names
from xrender_train.pairs import RealPairs, SceneMeta, degrade_scenes, load_scene, to_float, write_scene
from xrender_train.synthetic import synthetic_image
from xrender_train.train import TrainConfig, train

from test_textures import fake_api


def hr_image(h: int, w: int, seed: int = 0) -> torch.Tensor:
    return synthetic_image(max(h, w), torch.Generator().manual_seed(seed))[:, :h, :w]


@pytest.mark.parametrize("scale", [2, 1.5, 3, 4])
@pytest.mark.parametrize("name", list(DEGRADATIONS))
def test_shapes(name, scale):
    hr = hr_image(36, 48)
    lr = degrade(hr, scale, name)
    assert lr.shape == (3, int(36 / scale), int(48 / scale))
    assert degrade(hr.unsqueeze(0), scale, name).shape == (1, *lr.shape)
    assert 0.0 <= float(lr.min()) and float(lr.max()) <= 1.0


@pytest.mark.parametrize("scale", [2, 1.5])
def test_area_is_make_lr(scale):
    hr = hr_image(36, 48)
    assert torch.allclose(degrade(hr, scale, "area"), make_lr(hr, scale), atol=1e-6)


def test_point_takes_the_pixel_under_each_center():
    hr = torch.arange(6 * 6, dtype=torch.float32).reshape(1, 6, 6).expand(3, 6, 6)
    # 2x: centers at 1.0, 3.0, 5.0 -> pixels 1, 3, 5
    assert degrade(hr, 2, "point")[0].tolist() == hr[0][[1, 3, 5]][:, [1, 3, 5]].tolist()
    # 1.5x: centers at 0.75, 2.25, 3.75, 5.25 -> pixels 0, 2, 3, 5
    assert degrade(hr, 1.5, "point")[0].tolist() == hr[0][[0, 2, 3, 5]][:, [0, 2, 3, 5]].tolist()


@pytest.mark.parametrize("name", ["area", "point", "bilinear"])
def test_crop_on_the_block_grid_degrades_like_the_whole_image(name):
    hr = hr_image(36, 48)
    whole = degrade(hr, 1.5, name)
    crop = degrade(hr[:, 6:24, 9:33], 1.5, name)  # HR offsets 6, 9 -> LR 4, 6
    assert torch.allclose(crop, whole[:, 4:16, 6:22], atol=1e-6)


def test_point_is_sharper_than_area():
    hr = torch.zeros(3, 36, 36)
    hr[:, :, 17:] = 1.0  # a vertical edge between HR pixels 16 and 17
    for name, mixed in (("point", False), ("area", True)):
        row = degrade(hr, 1.5, name)[0, 0]
        assert any(0.0 < float(v) < 1.0 for v in row) == mixed


def test_rejects_bad_sizes_and_names():
    with pytest.raises(ValueError, match="divisible"):
        degrade(hr_image(35, 48), 1.5, "point")
    with pytest.raises(ValueError, match="unknown degradation"):
        degrade(hr_image(36, 48), 1.5, "lanczos")


def test_parse_mix():
    assert parse_mix("point") == [("point", 1.0)]
    assert parse_mix(" point=3, area=1 ,") == [("point", 3.0), ("area", 1.0)]
    assert format_mix(parse_mix("point=3,area=1,blur-area=0.5")) == "point=3,area,blur-area=0.5"
    for bad, msg in (("", "no degradation"), ("lanczos", "unknown"), ("point=0", "positive"),
                     ("point=x", "not a number"), ("point,point=2", "twice")):
        with pytest.raises(ValueError, match=msg):
            parse_mix(bad)


def test_mixer_is_reproducible_and_follows_weights():
    mix = parse_mix("point=3,area=1")
    a, b = Mixer(mix, 7), Mixer(mix, 7)
    assert [a.pick() for _ in range(50)] == [b.pick() for _ in range(50)]
    m = Mixer(mix, 0)
    draws = [m.pick() for _ in range(4000)]
    assert 0.7 < draws.count("point") / len(draws) < 0.8


def write_15(root, n: int) -> None:
    for i in range(n):
        hr = (hr_image(36, 48, seed=i) * 255).round().to(torch.uint8)
        lr = (degrade(to_float(hr), 1.5, "area") * 255).round().to(torch.uint8)
        write_scene(root / f"{i:04d}-s", SceneMeta(game="t", scale=1.5, lr_size=(32, 24), hr_size=(48, 36)), lr, hr)


def test_real_pairs_make_lr_from_the_hr_crop(tmp_path):
    write_15(tmp_path, 2)
    scenes = [load_scene(d) for d in sorted(tmp_path.iterdir())]
    pairs = RealPairs(scenes, seed=0, mixer=Mixer(parse_mix("point"), 0))
    lr, hr = pairs.batch(6, 8)
    assert lr.shape == (6, 3, 8, 8) and hr.shape == (6, 3, 12, 12)
    expected = (degrade(hr, 1.5, "point") * 255).round() / 255
    assert torch.equal(lr, expected)


def test_degrade_scenes_replaces_only_lr(tmp_path):
    write_15(tmp_path, 1)
    s = load_scene(next(tmp_path.iterdir()))
    (d,) = degrade_scenes([s], "point")
    assert torch.equal(d.hr, s.hr) and d.lr.dtype == torch.uint8 and d.lr.shape == s.lr.shape
    assert not torch.equal(d.lr, s.lr)


def test_train_with_a_mix_reports_each_degradation(tmp_path):
    write_15(tmp_path, 4)
    cfg = TrainConfig(data=str(tmp_path), channels=8, steps=10, batch=4, lr_crop=8, device="cpu",
                      log_every=1000, degrade="point=3,area")
    r = train(cfg, log=lambda *_: None)
    # the gate scores all four degradations, not only the two trained on
    assert r.report.count("| **mean** |") == 4
    assert "LR point-sampled" in r.report and "LR 3x3 binomial blur" in r.report
    assert "trained on point=3,area" in r.report and r.gate_passed is not None


def test_train_degrade_needs_data():
    with pytest.raises(ValueError, match="needs --data"):
        train(TrainConfig(steps=1, degrade="point", device="cpu"), log=lambda *_: None)


def test_textures_degrade_point(tmp_path):
    get, _ = fake_api(n=2)
    textures.fetch(tmp_path / "2x", count=2, seed=0, get=get, log=lambda _: None)
    assert textures.rescale(tmp_path / "2x", tmp_path / "p", 1.5, log=lambda _: None, how="point") == 2
    s = load_checked(tmp_path / "p", log=lambda _: None)[0]
    assert "point-sampled" in s.meta.settings and "1280x720" in s.meta.settings
    assert torch.equal(s.lr, (degrade(to_float(s.hr), 1.5, "point") * 255).round().to(torch.uint8))


def test_parse_names():
    assert parse_names("all") == list(DEGRADATIONS)
    assert parse_names(" point, area ") == ["point", "area"]
    assert parse_names("") == [""]
    with pytest.raises(ValueError, match="unknown degradation"):
        parse_names("lanczos")


def test_gate_rule_allows_at_most_a_tenth_of_a_db_loss():
    ok = DegradationScore("area", [SceneScore("a", 30.0, 30.95), SceneScore("b", 30.0, 30.95)])
    edge = DegradationScore("bilinear", [SceneScore("a", 30.0, 29.95)])
    bad = DegradationScore("point", [SceneScore("a", 30.0, 30.5), SceneScore("b", 30.0, 29.0)])
    assert ok.passed and edge.passed and not bad.passed  # bad: mean -0.25 dB
    assert gate_passed([ok, edge]) and not gate_passed([ok, bad])
    text = gate_report([ok, bad], "t")
    assert "| point-sampled (no anti-aliasing) | 30.00 dB | - | 29.75 dB | -0.25 dB | - | **FAIL** |" in text
    assert "Gate FAILED" in text and text.count("| **mean** |") == 2


def test_gate_cli_exit_code(tmp_path):
    write_15(tmp_path / "data", 4)
    cfg = TrainConfig(data=str(tmp_path / "data"), channels=8, steps=5, batch=4, lr_crop=8, device="cpu", log_every=1000)
    r = train(cfg, log=lambda *_: None)
    torch.save(r.model.state_dict(), tmp_path / "m.pt")
    args = ["--data", str(tmp_path / "data"), "--weights", str(tmp_path / "m.pt"), "--channels", "8", "--device", "cpu"]
    code = gate.main(args + ["--degrade", "all"])
    assert code in (0, 1)
    results = gate.score_degradations(r.model, gate.split_scenes(load_checked(tmp_path / "data", log=lambda _: None), 0.2, 0)[1],
                                      torch.device("cpu"), list(DEGRADATIONS))
    assert code == (0 if gate_passed(results) else 1)
