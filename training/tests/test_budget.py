from xrender_train.budget import gmac_per_frame, main, parse_configs
from xrender_train.model import ResidualUpscaler


def test_parse_configs():
    assert parse_configs("16x3, 32X5") == [(16, 3), (32, 5)]


def test_gmac_matches_docs_table():
    # docs/DECISIONS.md 3b: 4.1 and 29.5 GMAC per 720p frame.
    assert round(gmac_per_frame(ResidualUpscaler(2, 16, 3), 1280, 720), 1) == 4.1
    assert round(gmac_per_frame(ResidualUpscaler(2, 32, 5), 1280, 720), 1) == 29.5


def test_report_runs_on_cpu(capsys):
    assert main(["--configs", "8x3", "--width", "32", "--height", "24",
                 "--device", "cpu", "--warmup", "1", "--iters", "2"]) == 0
    out = capsys.readouterr().out
    assert "8x3" in out and "bicub." in out
