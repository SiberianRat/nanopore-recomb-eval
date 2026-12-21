from copy import deepcopy
import gzip
import json
from types import SimpleNamespace

import pytest

from recomb_eval import bp_fragment_reconcile as review


def decision(path, reason="prior", ranges=()):
    return dict(source="cross" if path else "uncertain", path=list(path),
                candidate_read_ranges=list(ranges), reason=reason)


def interval(event, *pairs):
    return dict(event=event, ranges=[list(pair) for pair in pairs])


def make_row(labels, baseline, final=None):
    slots = [dict(donor=d, candidates=[d] if d else [], ed=1, margin=4,
                  start=i * 10, stop=(i + 1) * 10, reason="match")
             for i, d in enumerate(labels)]
    return dict(id="r", qc_failed=0, slots=slots, baseline=baseline,
                ordered=baseline, final=baseline if final is None else final,
                diagnostics={})


FRAGMENTS = {d: (base * 10,) * 15
             for d, base in zip("ABX", (b"A", b"C", b"G"))}
SEQ = b"A" * 70 + b"C" * 80
QUAL = b"I" * len(SEQ)


def check(row, strand="+", fragments=FRAGMENTS):
    before = deepcopy(row)
    result = review.reconcile(row, {"strand": strand}, SEQ, QUAL, fragments)
    assert row == before
    assert result["pre_review"] == before["final"]
    return result


@pytest.mark.parametrize("labels,incoming,expected", [
    ("AAA" + "." * 12, [(22, 24), (25, 28), (31, 32)], [(26, 28), (31, 32)]),
    ("." * 12 + "BBB", [(117, 119), (123, 127), (128, 130)],
     [(117, 119), (123, 124)]),
    ("AAA" + "." * 12, [(11, 25)], []),
    ("." * 12 + "BBB", [(125, 140)], []),
])
def test_terminal_gap(labels, incoming, expected):
    gap = decision("AB", "terminal_gap", [interval(0, *incoming)])
    row = make_row([None if d == "." else d for d in labels], decision(""), gap)
    row["diagnostics"] = dict(reason="terminal_gap", cross=12)
    final = check(row)["final"]
    if expected:
        assert final["candidate_read_ranges"] == [interval(0, *expected)]
    else:
        assert final == row["baseline"]


@pytest.mark.parametrize("side,expected", [
    ("left", [(26, 29), (120, 135)]),
    ("right", [(20, 29), (120, 124)]),
    ("unknown", [(26, 29), (120, 124)]),
])
def test_gap_clips_only_the_identified_short_arm(side, expected):
    ranges = [interval(0, (20, 29), (120, 135))]
    gap = decision("AB", "terminal_gap", ranges)
    row = make_row(["A"] * 3 + [None] * 9 + ["B"] * 3, decision(""), gap)
    row["diagnostics"] = dict(reason="terminal_gap", side=side, cross=12)
    reviewed = check(row)
    assert reviewed["final"]["candidate_read_ranges"] == [interval(0, *expected)]
    assert reviewed["pre_review"]["candidate_read_ranges"] == ranges
    row["diagnostics"]["cross"] = 13
    assert check(row)["final"] == row["baseline"]


def test_residual_and_competing_complete_path(monkeypatch):
    gap = decision("AX", "terminal_gap", [interval(0, (60, 85))])
    row = make_row("A" * 7 + "B" * 8, decision(""), gap)
    row["diagnostics"] = dict(reason="terminal_gap", cross=13)
    assert check(row)["review_reason"] == "gap_residual"
    monkeypatch.setattr(review.fp, "_ordered",
                        lambda *args: decision("AB", "ordered_full"))
    row["diagnostics"]["cross"] = 12
    assert check(row)["final"] == row["baseline"]


def test_terminal_ambiguity():
    row = make_row("A" * 15, decision(""))
    row["slots"][3].update(donor=None, candidates=["A", "B"])
    result = check(row)
    for i in (0, 14):
        assert result["slots"][i] == dict(row["slots"][i], donor=None,
                                          match_donor="A", reason="unverified_terminal")
    assert result["slots"][3] == row["slots"][3]
    row["slots"][0]["ed"] = 0
    assert check(row)["slots"][0] == row["slots"][0]
    row["slots"][8]["donor"] = "B"
    assert check(row)["slots"] == row["slots"]


@pytest.mark.parametrize("case", ["uncertain", "single", "cross_veto", "path_veto",
                                  "changed", "strand", "qc"])
def test_ineligible(monkeypatch, case):
    row = make_row("A" * 7 + "B" * 8, decision("AX"))
    if case in {"single", "uncertain"}:
        row["baseline"]["source"] = case
    elif case in {"cross_veto", "path_veto"}:
        row["diagnostics"]["reason"] = case
    elif case == "changed":
        row["final"] = decision("BX")
    elif case == "qc":
        row["qc_failed"] = 1
    monkeypatch.setattr(review.fp, "_ordered", lambda *args: pytest.fail("ineligible"))
    result = check(row, "?" if case == "strand" else "+")
    assert result["final"] == row["final"]
    assert result["slots"] == row["slots"]


def test_replace_and_runner_equivalence(monkeypatch):
    proposal = decision("AB", "ordered_full", [interval(0, (69, 71))])
    row = make_row("A" * 7 + "B" * 8, decision("AX", ranges=[interval(0, (3, 4))]))

    def ordered(dummy, slots, fragments, seq, qual):
        assert dummy == decision("", "check")
        assert seq == SEQ
        return proposal

    monkeypatch.setattr(review.fp, "_ordered", ordered)
    assert check(row)["final"] == dict(proposal, reason="reconciled_ordered")
    alternatives = list(FRAGMENTS["X"])
    alternatives[-1] = b"CCCGCCGCCC"
    assert check(row, fragments=dict(FRAGMENTS, X=alternatives))["final"] == row["final"]


def test_duplicate_event_mapping_and_localized_interval(monkeypatch):
    row = make_row("A" * 5 + "B" * 5 + "X" * 5,
                   decision("AABBX", ranges=[interval(1, (40, 42)), interval(3)]))
    proposal = decision("ABX", "ordered_full", [interval(0, (45, 48)),
                                               interval(1, (97, 98), (102, 105))])
    monkeypatch.setattr(review.fp, "_ordered", lambda *args: proposal)
    assert check(row)["final"] == decision(
        "AABBX", "filled_interval", [interval(1, (40, 42)),
                                     interval(3, (97, 98), (102, 105))])


@pytest.mark.parametrize("case", ["slot_ed", "total_ed", "margin", "single_ed", "missing"])
def test_weak_ordered_evidence(monkeypatch, case):
    row = make_row("A" * 7 + "X" + "B" * 7, decision("AB"))
    if case == "slot_ed":
        row["slots"][0]["ed"] = 5
    elif case == "total_ed":
        for slot in row["slots"]:
            slot["ed"] = 2
    elif case == "margin":
        row["slots"][7]["margin"] = 3
    elif case == "single_ed":
        row["slots"][7]["ed"] = 3
    else:
        row["slots"][1]["donor"] = None
    monkeypatch.setattr(review.fp, "_ordered", lambda *args: pytest.fail("weak evidence"))
    assert check(row)["final"] == row["final"]


def test_minus_strand_and_inserted_donor(monkeypatch):
    row = make_row("A" * 7 + "X" + "B" * 7, decision("AB"))
    quality = bytes(range(len(SEQ)))
    proposal = decision("AXB", "ordered_full",
                        [interval(0, (67, 72)), interval(1, (77, 82))])

    def ordered(dummy, slots, fragments, seq, qual):
        assert seq == review.fp.revcomp(SEQ)
        assert qual == quality[::-1]
        return proposal

    monkeypatch.setattr(review.fp, "_ordered", ordered)
    result = review.reconcile(row, {"strand": "-"}, SEQ, quality, FRAGMENTS)
    assert result["final"] == dict(proposal, reason="reconciled_ordered")


def singleton_case(side, repeated=False):
    donor = ("B" if side == "left" else "A") if repeated else "X"
    labels = ["A"] * 7 + ["B"] * 7
    index = 0 if side == "left" else 14
    labels.insert(index, donor)
    row = make_row(labels, decision("AB", ranges=[interval(0, (68, 72))]))
    row["slots"][index].update(ed=0, margin=2)
    fragments = {name: list(parts) for name, parts in FRAGMENTS.items()}
    neighbor, far = ("A", "B") if side == "left" else ("B", "A")
    fragments[neighbor][index] = b"GGGTTTGGGG"
    if far != donor:
        fragments[far][index] = b"GGGGTTGGGG"
    fragments[donor][index] = b"G" * 10
    body = b"A" * 70 + b"C" * 70
    seq = b"G" * 10 + body if side == "left" else body + b"G" * 10
    return row, fragments, seq


@pytest.mark.parametrize("side,labels,indices", [
    ("left", "XAB", [1, 8]),
    ("right", "ABX", [7, 14]),
])
@pytest.mark.parametrize("repeated", [False, True])
def test_singleton_repair(monkeypatch, side, labels, indices, repeated):
    row, fragments, seq = singleton_case(side, repeated)
    if repeated:
        labels = "BAB" if side == "left" else "ABA"
    seen = []

    def boundary(oriented, slots, design, i):
        assert oriented == seq
        seen.append(i)
        return [[10 * i - 2, 10 * i], [10 * i + 2, 10 * i + 3]]

    monkeypatch.setattr(review.fp, "_ordered_boundary", boundary)
    before = deepcopy(row)
    result = review.reconcile(row, {"strand": "+"}, seq, QUAL, fragments)
    assert seen == indices
    assert row == before
    assert result["pre_review"] == before["final"]
    assert result["final"]["path"] == list(labels)
    assert result["final"]["reason"] == "reconciled_ordered"
    assert result["final"]["candidate_read_ranges"] == [
        interval(event, (10 * i - 2, 10 * i), (10 * i + 2, 10 * i + 3))
        for event, i in enumerate(indices)]
    assert result["unsupported_parents"] == []


@pytest.mark.parametrize("case", [
    "neighbor_close", "far_close", "ambiguous", "noncross", "diffuse",
    "failed_boundary", "weak_run", "weak_terminal", "terminal_ed", "slot_ed",
    "total_ed", "quality", "gap", "flank",
])
def test_singleton_abstention(monkeypatch, case):
    row, fragments, seq = singleton_case("left")
    qual = QUAL
    if case == "neighbor_close":
        fragments["A"][0] = b"GGGGTTGGGG"
    elif case == "far_close":
        fragments["B"][0] = b"GGGGTGGGGG"
    elif case == "ambiguous":
        row["slots"][0].update(donor=None, candidates=["X", "A"])
    elif case == "noncross":
        row["baseline"] = row["final"] = decision("")
    elif case == "weak_run":
        for slot in row["slots"][1:8]:
            slot["margin"] = 2
    elif case == "weak_terminal":
        row["slots"][0]["margin"] = 1
    elif case == "terminal_ed":
        row["slots"][0]["ed"] = 2
    elif case == "slot_ed":
        row["slots"][3]["ed"] = 4
    elif case == "total_ed":
        for slot in row["slots"][1:]:
            slot["ed"] = 2
    elif case == "quality":
        qual = b"!" * len(seq)
    elif case == "gap":
        row["slots"][1]["start"] += 4
    elif case == "flank":
        seq += b"A" * 61
        qual = b"I" * len(seq)
    second = {"diffuse": [], "failed_boundary": None}.get(case, [[80, 81]])
    monkeypatch.setattr(review.fp, "_ordered_boundary",
                        lambda seq, slots, fragments, i: [[10, 11]] if i == 1 else second)
    result = review.reconcile(row, {"strand": "+"}, seq, qual, fragments)
    assert result["final"] == row["baseline"]


def test_unsupported_parents_preserve_path_order_and_ignore_candidate_votes():
    row = make_row(["A"] * 15, decision("XBAXB"))
    row["slots"][0].update(donor=None, candidates=["B", "X"])
    result = check(row)
    assert result["unsupported_parents"] == ["X", "B"]
    assert result["final"] == row["baseline"]
    assert result["slots"] == row["slots"]


def test_output_ownership(tmp_path, monkeypatch):
    calls, prior, out = [tmp_path / name for name in ("calls.gz", "prior.gz", "out.gz")]
    for path in (calls, prior):
        with gzip.open(path, "wb"):
            pass
    row = make_row("A" * 15, decision(""))
    item = (SEQ, QUAL, {"strand": "+"}, row)
    monkeypatch.setattr(review.fp, "load_design", lambda _: SimpleNamespace(constructs=[]))
    monkeypatch.setattr(review.fp, "iter_fastq", lambda _: iter(()))
    monkeypatch.setattr(review.fp, "_items", lambda *args: iter([item]))
    review.run(None, None, calls, prior, out)
    with gzip.open(out, "rt") as stream:
        assert json.load(stream) == check(row)
    original = out.read_bytes()
    with pytest.raises(FileExistsError):
        review.run(None, None, calls, prior, out)
    assert out.read_bytes() == original

    def interrupted(*args):
        yield item
        raise ValueError("unaligned input")

    monkeypatch.setattr(review.fp, "_items", interrupted)
    partial = tmp_path / "partial.gz"
    with pytest.raises(ValueError, match="unaligned input"):
        review.run(None, None, calls, prior, partial)
    assert not partial.exists()
