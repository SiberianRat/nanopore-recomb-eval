import random

import pytest

pytest.importorskip("edlib")

from recomb_eval import bp_tiny as tiny


def _dna(seed):
    rng = random.Random(seed)
    return bytes(rng.choice(b"ACGT") for _ in range(610))


def _run(refs, seq, strand="+", source="uncertain", stage=2, **changes):
    if strand == "-":
        seq = tiny.io_preprocess.revcomp(seq)
    raw = dict(id="r", blocks=[dict(donor="L")], core_span=[0, len(seq)], strand=strand)
    old = dict(id="r", source=source, effective_failed=0, L=0, path=[],
               rescue_stage=0)
    old.update(changes)
    return tiny._review((seq, b"I" * len(seq), raw, old), tiny._panel(refs), stage)


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("right", [False, True])
def test_unique_cut_in_oriented_coordinates(strand, right):
    long, short = _dna(41), _dna(42)
    refs = {"L": long, "S": short}
    if right:
        seq = long[:-79] + short[-35:]
    else:
        seq = short[:35] + long[79:]
    row = _run(refs, seq, strand, L=int(right))
    assert row["coordinate_system"] == "oriented_read"
    assert row["path"] == (["L", "S"] if right else ["S", "L"])
    assert row["stage_changed"] == 2
    cut = len(seq) - 35 if right else 35
    intervals = row["candidate_read_ranges"][0]["ranges"]
    assert any(a <= cut <= b for a, b in intervals)
    assert sum(b - a + 1 for a, b in intervals) <= 18


def test_single_gap_with_snv_rival():
    long = _dna(51)
    short = bytearray(long[:37] + _dna(52)[37:])
    for i in (12, 23, 31):
        short[i] = next(base for base in b"ACGT" if base != short[i])
    refs = {"L": long, "S": bytes(short)}
    seq = bytes(short[:37]) + long[91:]
    assert _run(refs, seq)["source"] == "uncertain"
    # Two rival-matching substitutions fall within the withdrawal tolerance.
    seq = seq[:31] + long[31:32] + seq[32:]
    row = _run(refs, seq, source="cross", path=["S", "L"])
    assert (row["stage_changed"], row["path"], row["candidate_read_ranges"]) == (1, [], [])


def test_ambiguous_short_donors():
    long, short = _dna(61), _dna(62)
    refs = {"L": long, "A": short, "B": short[:115] + _dna(63)[115:]}
    row = _run(refs, short[:40] + long[86:])
    assert row["source"] == "cross"
    assert sorted(row["candidate_paths"]) == [["A", "L"], ["B", "L"]]
    assert row["path"] == row["candidate_read_ranges"] == []


@pytest.mark.parametrize("changes", [dict(effective_failed=1), dict(rescue_stage=2)])
def test_preserve(changes):
    long = _dna(71)
    row = _run({"L": long}, long[:40] + long[95:], source="cross",
               path=["old", "L"], **changes)
    assert row["source"] == "cross" and row["stage_changed"] == 0
    assert row["path"] == ["old", "L"]
    assert row["qc_failed"] == changes.get("effective_failed", 0)


def test_disjoint_cut_union():
    assert tiny._ranges([22, 19, 18, 22, 24, 23]) == [[18, 19], [22, 24]]


@pytest.mark.parametrize("changes", [
    {"source": "other"}, {"effective_failed": 2}, {"effective_failed": -1},
    {"effective_failed": "0"}, {"effective_failed": True},
])
def test_invalid_prior(changes):
    ref = _dna(81)
    with pytest.raises(ValueError, match="source|effective_failed"):
        _run({"L": ref}, ref, **changes)


def test_reference_origin_cannot_anchor():
    ref = _dna(82)
    # The three coherent hits span 65 bases, but all query-eligible late
    # hits with entries in this index can be excluded by the query bound.
    seq = b"N" * 254 + ref
    index = {ref[:13]: 0, ref[26:39]: 26, ref[52:65]: 52}
    assert tiny._anchor(seq, 0, len(seq), "L", {"L": ref}, index) is None
    assert tiny._align(b"ACGT", b"", "SHW")["locations"] == []


def test_none_locations(monkeypatch):
    monkeypatch.setattr(tiny.edlib, "align", lambda *args, **kw: {
        "editDistance": 1, "locations": [(None, 3), (0, None), (0, 3)]})
    assert tiny._align(b"ACGT", b"ACGA", "HW")["locations"] == [(0, 3)]


def test_n_in_otherwise_supported_arm():
    arm = b"ACGTACGTACTNACGTACGTACT"
    h = dict(start=0, k=len(arm), u=len(arm), left_ed=1, gap=20)
    assert not tiny._short_ok(h, arm, b"I" * len(arm), b"G" * 100, arm)


def test_cluster_window_uses_reference_positions():
    assert tiny._cluster_size("2X9=1X1=2X") == 3
    assert tiny._cluster_size("2X12D2X") == 2
    assert tiny._cluster_size("2X12I2X") == 4
    assert tiny._cluster_size("10=4I2D10=") == 0


def test_burst_competes_in_both_stages():
    # Each C replaces an A in a homopolymer. Shifting cannot explain the
    # five substitutions more cheaply, and the flanks constrain the split.
    long = _dna(83)[:19] + b"A" * 12 + _dna(84)[31:]
    short = long[:21] + b"C" * 5 + long[26:60] + _dna(85)[60:]
    seq = short[:48] + long[102:]
    refs = {"L": long, "S": short}
    reviewed = _run(refs, seq, source="cross", stage=1, path=["S", "L"])
    left = reviewed["details"][0]
    assert reviewed["stage_changed"] == 1 and reviewed["path"] == []
    assert left["withdraw_reason"] == "single_deletion_cluster"
    assert left["robust_single"]["score"] - left["robust_single"]["robust_score"] == 3
    promoted = _run(refs, seq)
    assert promoted["source"] == "uncertain"
    assert promoted["details"][0]["cross_reason"] == "cluster_single_margin"


def test_diffuse_withdrawal_requires_large_gain_and_no_cross():
    h = dict(u=40, gap=20, aligned=100, left_ed=9, right_ed=9, score=18)
    assert tiny._viable_single(h) and not tiny._plausible(h)
    assert tiny._withdraw_reason(28, None, None, None, h) == "single_deletion_diffuse"
    assert tiny._withdraw_reason(27, None, None, None, h) is None
    assert tiny._withdraw_reason(28, {"score": 25}, None, None, h) is None
    assert not tiny._viable_single(dict(h, left_ed=13, right_ed=5))


def test_full_score_alternatives_and_raw_ties():
    winners = [dict(donor="A", score=2), dict(donor="B", score=4.5),
               dict(donor="C", score=8)]
    raw = {"A": 1, "B": 4, "C": 1, "D": 1, "L": 8}
    candidates, margin, unique = tiny._donor_support(winners, raw, "L")
    assert candidates == ["A", "B", "C", "D"]
    assert margin == 0 and not unique


@pytest.mark.parametrize("runner,unique", [(1, False), (2, True)])
def test_unique_requires_two_raw_edits(runner, unique):
    winners = [dict(donor="A", score=2), dict(donor="B", score=7)]
    candidates, margin, explicit = tiny._donor_support(
        winners, {"A": 0, "B": runner, "L": 9}, "L")
    assert explicit is unique and margin == runner
    assert candidates == (["A"] if unique else ["A", "B"])


def test_two_independent_markers():
    first, second = b"ACGTACGTA", b"TGCATGCAT"
    arm = first + second
    assert tiny._two_markers(arm, arm, b"G" * 40)
    # Only the first word remains eligible in each of these comparisons.
    assert not tiny._two_markers(arm, first, b"G" * 40)
    assert not tiny._two_markers(arm, arm, second)


def test_repeated_marker_is_one_word():
    word = b"ACGTACGTA"
    assert not tiny._two_markers(word + word, word, b"G" * 40)


def test_overlapping_distinct_markers():
    arm = b"ACGTACGTATGCATGCA"
    assert len(arm) == 17 and arm[:9] != arm[-9:]
    assert not tiny._two_markers(arm, arm, b"G" * 40)


def test_marker_only_promotion():
    # Four separated substitutions in an otherwise exact donor prefix.
    # Skipping the first substitution costs more than one edit in start penalty.
    long = b"A" * 80 + _dna(91)[80:]
    prefix = bytearray(long[:62])
    for i in (15, 28, 41, 54):
        prefix[i] = ord("C")
    short = bytes(prefix) + _dna(92)[62:]
    row = _run({"L": long, "S": short}, short[:62] + long[112:])
    left = row["details"][0]
    assert left["single_margin"] == pytest.approx(4)
    assert left["tier"] == "marker_only"
    assert row["source"] == "cross" and row["stage_changed"] == 2
    assert row["candidate_paths"] == [["S", "L"]]
    assert row["path"] == row["candidate_read_ranges"] == []


def test_marker_only_opposite_end_allows_withdrawal(monkeypatch):
    def end(seq, qual, lo, hi, donor, panel, side):
        if side == "left":
            return dict(side=side, withdraw=True)
        return dict(side=side, candidates=["S"], tier="marker_only", unique=False)

    monkeypatch.setattr(tiny, "_end", end)
    row = _run({"L": _dna(93)}, _dna(94), source="cross", stage=1, path=["L", "S"])
    assert row["source"] == "uncertain" and row["stage_changed"] == 1
    assert row["path"] == row["candidate_read_ranges"] == []
