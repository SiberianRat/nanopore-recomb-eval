import math
from types import SimpleNamespace

import pytest

from recomb_eval import bp_lattice
from recomb_eval.panel_geometry import (
    derive_panel_geometry,
    exact_normalized_gap,
    geometry_to_dict,
    to_provenance_entries,
)


def _uniform_refs():
    slots = tuple((i, i + 50) for i in range(0, 750, 50))
    return [SimpleNamespace(construct_id="U0", full_seq=b"A" * 750, split_coords=slots)]


def _mixed_refs():
    widths = [48, 49, 50, 51, 48, 49, 50, 51, 48, 49, 50, 51, 49, 50, 51]
    coords = []
    cur = 0
    for w in widths:
        coords.append((cur, cur + w))
        cur += w
    return [SimpleNamespace(construct_id="M0", full_seq=b"A" * cur, split_coords=tuple(coords))]


def test_derive_panel_geometry_uniform_and_mixed():
    ug = derive_panel_geometry(_uniform_refs(), r_indel=0.02)
    assert ug.slot_len_min == 50 and ug.slot_len_max == 50
    assert ug.max_cumulative_norm_bias_bp == 0.0
    assert ug.span_75pct_redundant is True
    assert ug.return_gap_threshold == -25.0
    assert ug.skip_gap_threshold == 25.0

    mg = derive_panel_geometry(_mixed_refs(), r_indel=0.02)
    assert mg.slot_len_min == 48 and mg.slot_len_median == 50.0 and mg.slot_len_max == 51
    assert mg.max_cumulative_norm_bias_bp > 0.0
    assert mg.span_75pct_redundant is True
    assert mg.return_gap_threshold == -24.0
    assert mg.skip_gap_threshold == 24.0
    assert mg.strong_return_gap < -24.0
    assert len(geometry_to_dict(mg)) > 0
    prov = to_provenance_entries(mg, "sample_digest")
    assert prov["path_fusion.slot_min_span_frac"]["tier"] == "redundant_deprecated"


def test_exact_normalized_gap_invariance():
    # Two donors with 48 bp vs 50 bp slots: transitioning 1 slot forward with exact slot read length
    s_left = tuple((i * 48, (i + 1) * 48) for i in range(15))
    s_right = tuple((i * 50, (i + 1) * 50) for i in range(15))
    # Right slot 5 start (250) minus left slot 4 end (192) across 0 read bases = 1 slot = +49 bp normalized
    gap = exact_normalized_gap(s_left, 192, s_right, 250, 0, slot_len_median=49.0)
    assert math.isclose(gap, 49.0, rel_tol=1e-9)

    # Reading 49 bases across that exact 1-slot jump gives ~0 gap
    gap_zero = exact_normalized_gap(s_left, 192, s_right, 250, 49, slot_len_median=49.0)
    assert abs(gap_zero) < 1e-9


def test_bp_lattice_validation():
    refs = {"A": SimpleNamespace(full_seq=b"AAA", split_coords=((0, 3),))}
    with pytest.raises(ValueError):
        bp_lattice.solve(b"AAA", b"III", refs, ["A"], 3.0, open_gap=-1.0)
    with pytest.raises(ValueError):
        bp_lattice.solve(b"AAA", b"III", refs, ["A"], 3.0, mismatch_min=5.0, mismatch_max=2.0)
