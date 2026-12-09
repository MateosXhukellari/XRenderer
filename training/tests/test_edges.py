"""Edge steepness (#75). The same cases as the runtime's probe tests in
crates/gpu/src/probe.rs, so Python and HLSL agree."""

import torch

from xrender_train.edges import BINS, EdgeStats, edge_stats, reference


def rows(values: list[int], height: int = 4) -> torch.Tensor:
    """A grey (3, height, len) image whose rows are all `values` (0-255)."""
    row = torch.tensor(values, dtype=torch.float32) / 255
    return row.expand(3, height, len(values)).clone()


def test_hard_edge_is_one_sample_per_row_in_last_bin():
    s = edge_stats(rows([0, 0, 0, 255, 255, 255]))
    assert s.counts[BINS - 1] == 4
    assert s.edges == 4
    assert s.hard_share() == 1.0


def test_two_pixel_ramp_is_half():
    s = edge_stats(rows([0, 0, 0, 128, 255, 255]))
    assert s.edges == 4
    assert s.counts[10] == 4


def test_flat_image_has_no_edges():
    s = edge_stats(rows([100] * 6))
    assert s.edges == 0
    assert s.median() is None
    assert s.hard_share() == 0.0


def test_median_rule_matches_runtime():
    counts = [0] * BINS
    counts[BINS - 1] = 10
    assert abs(EdgeStats(counts).median() - 0.975) < 1e-9
    counts = [0] * BINS
    counts[9], counts[13] = 4, 4
    assert abs(EdgeStats(counts).median() - 0.5) < 1e-9


def test_reference_orders_no_aa_ssaa_blur():
    ref = reference(n=3, size=128)
    no_aa, ssaa, blur = (ref[k].median() for k in ("no AA", "SSAA 4x", "no AA + blur (post AA)"))
    assert no_aa > 0.9 > ssaa > 0.6 > blur
