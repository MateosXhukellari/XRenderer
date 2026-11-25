import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from xrender_train.export import ALIGN, build_pack, fixture_model, write_pack
from xrender_train.model import ResidualUpscaler

FIXTURE = Path(__file__).resolve().parents[2] / "crates" / "pack" / "tests" / "fixtures" / "tiny"


def test_roundtrip_offsets_and_values():
    torch.manual_seed(0)
    m = ResidualUpscaler(scale=2, channels=8, depth=3)
    torch.nn.init.normal_(m.convs[-1].weight, std=0.1)
    manifest, blob = build_pack(m, "t", "test")
    assert manifest["weights"]["bytes"] == len(blob)
    assert manifest["weights"]["sha256"] == hashlib.sha256(blob).hexdigest()
    for layer, conv in zip(manifest["layers"], m.convs):
        for key, t in (("weight", conv.weight), ("bias", conv.bias)):
            ref = layer[key]
            assert ref["offset"] % ALIGN == 0
            got = np.frombuffer(blob, dtype="<f2", count=ref["count"], offset=ref["offset"])
            want = t.detach().numpy().astype("<f2").ravel()
            assert np.array_equal(got, want)
    assert manifest["layers"][-1]["out_channels"] == 3 * 2 * 2


def test_committed_fixture_matches_exporter(tmp_path):
    # If this fails, the exporter changed: regenerate the fixture
    # (see export.py) and update docs/PACK_FORMAT.md in the same commit.
    manifest, blob = build_pack(fixture_model(), "conformance-tiny", "test")
    write_pack(tmp_path, manifest, blob)
    for name in ("manifest.json", "weights.bin"):
        assert (tmp_path / name).read_bytes() == (FIXTURE / name).read_bytes(), name
    assert json.loads((FIXTURE / "manifest.json").read_text())["format_version"] == 1
