from copy import deepcopy
from math import log

import pytest

from recomb_eval import bp_burst as burst
from recomb_eval import bp_evidence_cli as cli
from recomb_eval.bp_joint_arms import _native_soft, _soft_markers


def example():
    ref = b"ACGTCAGTACCGTAGCGATG"
    seq = ref[:7] + b"CG" + ref[9:]
    return seq, b"I" * len(seq), {"alpha": ref}


@pytest.mark.parametrize("resolved", [True, False])
def test_competition(monkeypatch, resolved):
    seq, qual, parents = example()
    parents["beta"] = seq[:9] + b"A" * (len(seq) - 9)
    final = dict(source="cross", call="ambiguous", possible=["switch"],
                 parents=["beta", "alpha"] if resolved else [],
                 ranges=[[9, 9, 9, 9]] if resolved else [], cross_placements=int(resolved))
    final.update(offset_point=[9, 9], offset_gain=3, offset_evidence={"status": "unchanged"})
    prior = deepcopy(final)

    def raw_fit(seq, qual, template, profile, drift):
        assert drift == 8
        return -2, 0

    monkeypatch.setattr(burst, "score_single_parent_hmm", raw_fit)
    result = burst.compete(seq, qual, parents, dict(best_score=-8, best_ed=0), final, {})
    assert final == prior
    assert result["source"] == "uncertain"
    assert not {"offset_point", "offset_gain", "offset_evidence"}.intersection(result)
    assert result["parents"] == result["ranges"] == []
    assert result["cross_placements"] == 0
    audit = result["burst"]
    assert audit["baseline"] == prior
    assert audit["ref_span"] == audit["read_span"] == [7, 9]
    assert audit["ed"] == 0 and audit["tested"] == 1
    assert audit["score_delta"] == pytest.approx(6 - log(5) - 2 * log(3))


def test_rank_distance_follows_likelihood_winner():
    raw = dict(best_score=-8, best_ed=1, ranks=[
        dict(best=-10, ed=1), dict(best=-8, ed=5), dict(best=-8, ed=3)])
    assert burst._metrics(raw, {}) == (-8, 3, "raw")
    raw["ranks"] = [dict(best=-8, ed=None), dict(best=-9, ed=2)]
    assert burst._metrics(raw, {}) == (-8, 1, "raw")


def test_balanced_shift_with_matching_path_interior():
    assert (0, 6, 0, 6) in set(burst._windows(b"CGTACA", b"ACGTAC"))


def test_length_drift_on_longer_read(monkeypatch):
    seq, _, parents = example()
    parents["alpha"] += b"T" * 300
    seq += b"T" * 300 + b"AAAA"
    monkeypatch.setattr(burst, "score_single_parent_hmm", lambda *a, **kw: (-2, 0))
    result = burst.compete(seq, b"I" * len(seq), parents, dict(best_score=-12, best_ed=4),
                           dict(source="cross", call="ambiguous"), {})
    assert result["burst"]["length_limit"] == 4
    assert result["burst"]["status"] == "competitive"
    assert result["burst"]["ed"] == 4


@pytest.mark.parametrize("cut, expected", [(9, "competitive"), (1, "unchanged")])
def test_no_mapped_support_requires_nearby_arm(monkeypatch, cut, expected):
    seq, _, parents = example()
    prefix = b"G" * 20
    seq = prefix + seq + b"T" * 40
    ref = prefix + parents["alpha"] + b"T" * 40
    # Identical switch sequence at either cut; no informative switch bases.
    # The 9-base cut below is placed after the shared prefix.
    boundary = len(prefix) + cut if cut == 9 else cut
    parents = dict(alpha=ref, beta=ref[:boundary] + b"C" * (len(ref) - boundary))
    final = dict(source="cross", call="ambiguous", parents=["beta", "alpha"],
                 ranges=[[boundary] * 4])
    monkeypatch.setattr(burst, "score_single_parent_hmm", lambda *a, **kw: (-2, 0))
    result = burst.compete(seq, b"I" * len(seq), parents, dict(best_score=-12, best_ed=0),
                           final, {})
    audit = result["burst"]
    assert audit["status"] == expected
    if expected == "competitive":
        assert audit["location_guard"] == "short_arm"
        assert audit["mapped_support_count"] == 0
    else:
        assert audit["arm_vetoes"] > 0
        assert audit["tested"] == 0


def test_residual_donor_support_veto():
    seq, qual, parents = example()
    seq = seq[:-2] + b"A" + seq[-1:]
    parents["beta"] = seq + b"AAAAAA"
    final = dict(source="cross", call="ambiguous", parents=["beta", "alpha"],
                 ranges=[[len(seq), len(seq), len(seq), len(seq)]])
    result = burst.compete(seq, qual, parents, dict(best_score=-20, best_ed=1), final, {})
    assert result["source"] == "cross"
    assert result["burst"]["tested"] == 0


def test_likelihood_and_junction_protection(monkeypatch):
    seq, qual, parents = example()
    raw = dict(best_score=-20, best_ed=0)
    final = dict(source="cross", call="ambiguous", joint=dict(status="accepted", ll=-1, ed=0))
    monkeypatch.setattr(burst, "score_single_parent_hmm", lambda *a, **kw: (-1, 0))
    result = burst.compete(seq, qual, parents, raw, final, {})
    assert result["burst"]["reason"] == "switch_preferred"
    final["possible"] = ["junction-compatible"]
    assert burst.compete(seq, qual, parents, raw, final, {})["burst"]["reason"] == "prior_junction"


def site(pos, q=10, read="C"):
    return dict(position=pos, q=q, read=read, template="C", major="A")


def test_soft_distribution_and_contradictions():
    assert _soft_markers([site(2), site(9)])["passes"]
    clustered = _soft_markers([site(2), site(4), site(6)])
    assert not clustered["passes"]
    assert clustered["score"] == pytest.approx(log(30))
    assert not _soft_markers([site(2), site(9), site(17, 20, "A")])["passes"]
    assert not _soft_markers([site(2, 6), site(9)])["passes"]


@pytest.mark.parametrize("end", ["5p", "3p"])
def test_native_soft_uses_outer_coordinates_and_own_thresholds(end):
    winner = b"ACGTCAGTACCGTAGCGATG"
    major = bytearray(winner)
    for pos in (1, 4, 9, 17):
        major[pos] = ord("A") if winner[pos] != ord("A") else ord("T")
    major = bytes(major) + b"GGA"
    if end == "3p":
        winner, major = winner[::-1], major[::-1]
    cut = 12 if end == "5p" else len(winner) - 12
    qual = bytes([43]) * len(winner)
    native = _native_soft(winner, qual, winner, major, end, cut, 3)
    assert native["eligible"] and native["support_count"] == 3
    assert len(native["clusters"]) == 2
    assert not _native_soft(winner, qual, winner, major, end, cut, 2)["eligible"]
    middle = 4 if end == "5p" else len(winner) - 5
    low = bytearray(qual)
    low[middle] = 39
    two = _native_soft(winner, low, winner, major, end, cut, 3)
    assert two["passes"] and not two["eligible"]
    against = bytearray(winner)
    offset = 0 if end == "5p" else len(major) - len(winner)
    against[middle] = major[middle + offset]
    high = bytearray(qual)
    high[middle] = 48
    veto = _native_soft(bytes(against), bytes(high), winner, major, end, cut, 3)
    assert veto["strong_against"] and not veto["eligible"]


@pytest.mark.parametrize("flag", ["--burst-competition", "--soft-arms"])
@pytest.mark.parametrize("invalid", [["--no-offset"], ["--predictions", "cached"]])
def test_cli_requires_direct_offset(flag, invalid, capsys):
    with pytest.raises(SystemExit) as err:
        cli.main(["--manifest", "m", "--fastq", "r", "--out-dir", "out",
                  "--oriented-core", flag, *invalid])
    assert err.value.code == 2
    assert "requires offset review and direct predictions" in capsys.readouterr().err
