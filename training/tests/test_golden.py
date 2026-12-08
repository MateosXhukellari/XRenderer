import json
from pathlib import Path

import pytest

from xrender_train import golden

GOLDEN = Path(__file__).resolve().parents[2] / "crates" / "gpu" / "tests" / "golden"


@pytest.mark.parametrize("name", list(golden.CASES))
def test_committed_golden_matches_generator(tmp_path, name):
    # If this fails, regenerate: python -m xrender_train.golden --out ../crates/gpu/tests/golden
    golden.write(tmp_path)
    for f in ("manifest.json", "weights.bin"):
        assert (tmp_path / name / f).read_bytes() == (GOLDEN / name / f).read_bytes(), f
    new = json.loads((tmp_path / name / "golden.json").read_text())
    old = json.loads((GOLDEN / name / "golden.json").read_text())
    assert new["input"] == old["input"]
    # Float rounding can differ by one step between torch builds.
    assert max(abs(a - b) for a, b in zip(new["output"], old["output"])) <= 1
    w, h = golden.SIZE
    scale = golden.CASES[name]
    assert (old["out_width"], old["out_height"]) == (round(w * scale), round(h * scale))


def test_golden_output_is_not_mostly_clamped():
    io = golden.golden_io(golden.golden_model(1.5))
    clamped = sum(v in (0, 255) for v in io["output"]) / len(io["output"])
    assert clamped < 0.2
