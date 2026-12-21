import copy
import math
import random
from unittest.mock import patch

import pytest

from recomb_eval import bp_terminal as terminal


def toy(end):
    rng = random.Random(17)
    intact = bytes(rng.choice(b"ACGT") for _ in range(220))
    altered = bytearray(intact)
    for i in (9, 17, 25):
        altered[i] = b"ACGT"[(b"ACGT".index(intact[i])+1) % 4]
    changed = bytes(altered)
    if end == "5p":
        p, q, cut, seq = changed, intact, 32, changed
    else:
        p, q, cut, seq = intact[::-1], changed[::-1], 188, changed[::-1]
    row = dict(decision={"source": "cross"}, final=dict(parents=["p", "q"],
               ranges=[[cut, cut, cut, cut]]))
    return seq, b"I"*len(seq), {"p": p, "q": q}, row


def run(seq, qual, parents, row):
    with patch.object(terminal, "score_single_parent_hmm", return_value=(-2., 0)):
        return terminal.assess(seq, qual, parents, row, None)


@pytest.mark.parametrize("end", ["5p", "3p"])
def test_supported_and_unchanged(end):
    args = toy(end)
    before = copy.deepcopy(args[3])
    result = run(*args)
    assert args[3] == before
    assert result["end"] == end
    assert result["status"] == "switch_supported"
    assert result["high_matches"] == ([9, 17, 25] if end == "5p" else [194, 202, 210])
    assert result["spread"] == 16
    assert min(result["stress_gains"].values()) >= 3


def test_error_prone():
    _, qual, parents, row = toy("5p")
    result = run(parents["q"], qual, parents, row)
    assert result["status"] == "error_prone"
    assert result["high_contradictions"] == [9, 17, 25]


def test_two_noisy_markers_are_inconclusive():
    seq, qual, parents, row = toy("5p")
    # Restore the third site in both the template and read to the intact allele.
    seq = seq[:25] + parents["q"][25:]
    parents["p"] = seq
    qual = bytearray(qual)
    qual[9], qual[17] = 33+16, 33+18
    result = run(seq, bytes(qual), parents, row)
    assert result["high_matches"] == [9, 17]
    assert result["high_contradictions"] == []
    assert result["spread"] == 8
    assert result["ed_gain"] == 2
    assert not result["support_checks"]["three_high_matches"]
    assert not result["support_checks"]["global_gain_ge_3"]
    assert not result["support_checks"]["stress_gains_ge_3"]
    assert result["status"] == "inconclusive"


@pytest.mark.parametrize("reverse", [False, True])
def test_query_target_gap_indices(reverse):
    assert terminal._mapping(b"ACGTA", b"ACTA", reverse) == [0, 1, None, 2, 3]
    assert terminal._mapping(b"ACTA", b"ACGTA", reverse) == [0, 1, 3, 4]


def test_unstable_site_excluded():
    maps = [[0, 1], [None, 1], [0, 1], [0, None]]
    with patch.object(terminal, "_mapping", side_effect=maps):
        assert terminal._sites(b"AA", b"II", b"AA", b"CC", 2, "5p") == []


def test_missing_parents():
    seq, qual, parents, row = toy("5p")
    del row["final"]["parents"]
    assert run(seq, qual, parents, row)["status"] == "unresolved_path"


@pytest.mark.parametrize("pair", [
    None, [], ["p"], ["p", "q", "p"], ["p", "p"], ["p", "unknown"],
    "pq", ("p", "q"), [["p"], ["q"]], ["p", 1],
])
def test_invalid_parents(pair):
    seq, qual, parents, row = toy("5p")
    row["final"]["parents"] = pair
    assert run(seq, qual, parents, row)["status"] == "unresolved_path"


def test_disjoint_equivalent_cuts():
    seq, qual, parents, row = toy("5p")
    row["final"]["ranges"] = [[40, 40, 40, 40], [32, 32, 32, 32]]
    result = run(seq, qual, parents, row)
    assert result["coordinates"] == [[32, 32], [40, 40]]
    assert result["score_gap"] is None
    assert result["baseline_point"] == [40, 40]
    assert result["suggested_point"] == [32, 32]


@pytest.mark.parametrize("variant,layout,guard", [
    (True, "same_slot", True),
    (True, "different_slots", False),
    (True, "missing", True),
    (False, "same_slot", False),
    (False, "missing", False),
])
def test_junction_variant_guard(variant, layout, guard):
    seq, qual, parents, row = toy("5p")
    row["final"]["ranges"] = [[40]*4, [32]*4]
    row["final"]["possible"] = ["junction+variant"] if variant else []
    p, q = parents["p"], parents["q"]
    fragments = {"p": (p[:40], p[40:80], p[80:]),
                 "q": (q[:40], q[40:80], q[80:])}
    if layout == "different_slots":
        fragments["q"] = (q[:20], q[20:40], q[40:])
    elif layout == "missing":
        fragments = None
    before = copy.deepcopy(row)
    with patch.object(terminal, "score_single_parent_hmm", return_value=(-2., 0)):
        result = terminal.assess(seq, qual, parents, row, None, fragments)
    assert row == before
    assert result["junction_variant_guard"] is guard
    assert result["score_gap"] is None
    assert result["suggested_point"] == result["unprotected_point"] == [32, 32]
    assert result["selected_point"] == ([40, 40] if guard else [32, 32])
    assert result["high_matches"] == [9, 17, 25]


@pytest.mark.parametrize("gap,retain", [(0., True), (1., True), (math.log(4), False)])
def test_rerank_margin(gap, retain):
    seq, qual, parents, row = toy("5p")
    row["final"]["ranges"] = [[5, 5, 5, 5], [32, 32, 32, 32]]
    with patch.object(terminal, "score_single_parent_hmm", side_effect=[(-gap, 0), (0., 0)]):
        result = terminal.assess(seq, qual, parents, row, None)
    assert result["suggested_point"] == [32, 32]
    assert result["selected_point"] == ([5, 5] if retain else [32, 32])


@pytest.mark.parametrize("spans,status", [
    ([], "unresolved_path"), ([[10, 13, 10, 12]], "unresolved_geometry"),
    ([[20, 200, 20, 200]], "unresolved_geometry"), ([[100]*4], "non_terminal"),
])
def test_geometry(spans, status):
    seq, qual, parents, row = toy("5p")
    row["final"]["ranges"] = spans
    assert run(seq, qual, parents, row)["status"] == status
