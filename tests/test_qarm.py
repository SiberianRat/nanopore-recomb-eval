"""Synthetic-only tests."""

from types import SimpleNamespace

import pytest

from recomb_eval import bp_qarm as qa


def test_equivalents():
    core = b"AACC"
    refs = {"D": b"AATTT", "L": b"GGGCC"}
    assert qa._equivalents(core, refs, ["D", "L"]) == ([["D", "L"]], 1)
    refs["S"] = b"AATCC"
    pairs, cuts = qa._equivalents(core, refs, ["D", "L"])
    assert cuts == 1
    assert sorted(pairs) == [["D", "L"], ["D", "S"], ["S", "L"], ["S", "S"]]
    assert qa._equivalents(b"AAAA", {"S": b"AAAAA"}, ["S", "S"]) == ([["S", "S"]], 3)


def test_quality_weights():
    arm = b"AAAATAAA"
    def margin(p):
        probs = [.001] * len(arm)
        probs[4] = p
        return (qa._trace(arm, b"AAAAAAAA", probs, "SHW")[0]
                - qa._trace(arm, arm, probs, "NW")[0])
    assert margin(.001) > margin(.25) > 0


def _fixture(right=False):
    refs = {"D": b"A" * 120, "L": b"C" * 120}
    seq = b"A" * 22 + b"C" * 78
    qual = b"5" * 22 + b"I" * 78
    if right:
        seq, qual = qa.revcomp(seq[::-1]), qual[::-1][::-1]
    read = SimpleNamespace(read_id="r", sequence=seq, quality=qual)
    raw = dict(id="r", length=100, cluster_size=1, member_ids=["r"],
               is_consensus=False, strand="-" if right else "+",
               core_span=[3, 99] if right else [1, 97], blocks=[{"donor": "L"}])
    h = dict(donor="D", start=0, k=22, u=22, gap=20, left_ed=0, right_ed=0,
             score=2, aligned=70)
    detail = dict(side="right" if right else "left", anchor=[70, 90], cross=h,
                  single={}, single_margin=2, robust_margin=None, intact_cost=8,
                  donor_scores={"D": 2})
    prior = dict(id="r", source="uncertain", action="review_keep", path=["L"],
                 candidate_read_ranges=[], qc_failed=0, details=[detail])
    reverse = {k: v[::-1] for k, v in refs.items()}
    return read, raw, prior, [(refs, qa._index(refs)), (reverse, qa._index(reverse))]


@pytest.mark.parametrize("right", [False, True])
def test_orientation(monkeypatch, right):
    def ranges(seq, lo, q, y, short, long, h, flipped):
        assert seq.startswith(b"A" * 22) and lo == 1 and flipped == right
        return [[78, 78]] if right else [[22, 22]]
    monkeypatch.setattr(qa, "_ranges", ranges)
    row = qa._row(*_fixture(right))
    opt, = row["options"]
    assert row["base"] == "uncertain" and opt["valid"] and opt["unique"]
    assert opt["pair"] == (["L", "D"] if right else ["D", "L"])
    assert opt["f"]["arm_err"] == pytest.approx(.01)
    assert opt["ranges"] == ([[78, 78]] if right else [[22, 22]])


def test_ranked_cut_union(monkeypatch):
    monkeypatch.setattr(qa.edlib, "align", lambda *a, **kw: {
        "editDistance": 1, "locations": [(0, 30), (0, 32)]})
    seen = []
    def local(seq, lo, short, rights, limit):
        seen.append(rights[22][1])
        return {22} if len(seen) == 1 else {25}
    monkeypatch.setattr(qa.tiny, "_local_cuts", local)
    args = (b"A" * 100, 0, 70, 90, b"A" * 120, b"C" * 120)
    assert qa._ranges(*args, {"score": 3, "k": 22}, True) == [[75, 75], [78, 78]]
    assert sorted(seen) == [57, 59]
    monkeypatch.setattr(qa.tiny, "_local_cuts", lambda *a: {25})
    assert qa._ranges(*args, {"score": 3, "k": 22}, False) == []
    monkeypatch.setattr(qa.tiny, "_local_cuts", lambda *a: set(range(12, 32)))
    assert qa._ranges(*args, {"score": 3, "k": 22}, False) == []


@pytest.mark.parametrize("change", [
    {"action": "withdraw_cross"}, {"action": "preserve"}, {"qc_failed": 1},
    {"details": []},
])
def test_ineligible(change):
    read, raw, prior, panels = _fixture()
    prior.update(change)
    assert qa._row(read, raw, prior, panels)["options"] == []


def test_omission_and_bounds():
    read, raw, prior, panels = _fixture()
    h = prior["details"][0]["cross"]
    for key, val in [("u", 18), ("u", 61), ("gap", 14), ("k", 71),
                     ("start", -1), ("donor", "unknown")]:
        orig = h[key]
        h[key] = val
        assert qa._row(read, raw, prior, panels)["options"] == []
        h[key] = orig
    prior["details"][0]["single_margin"] = None
    assert qa._row(read, raw, prior, panels)["options"] == []
    raw["member_ids"] = ["other"]
    with pytest.raises(ValueError, match="singleton"):
        qa._row(read, raw, prior, panels)


def test_alternate_single_comparison():
    read, raw, prior, panels = _fixture()
    detail = prior["details"][0]
    detail.update(single=None, alternate={"donor": "L"}, single_margin=0)
    option, = qa._row(read, raw, prior, panels)["options"]
    assert option["pair"] == ["D", "L"]
    detail["alternate"] = None
    assert qa._row(read, raw, prior, panels)["options"] == []


@pytest.mark.parametrize("change", [{"qc_failed": 1}, {"action": "preserve"}])
def test_preserved_row_without_orientation(change):
    read, raw, prior, panels = _fixture()
    prior.update(change)
    del raw["strand"], raw["core_span"]
    assert qa._row(read, raw, prior, panels) == dict(
        id="r", base=prior["source"], path=prior["path"],
        candidate_read_ranges=prior["candidate_read_ranges"],
        action=prior["action"], qc_failed=prior["qc_failed"], options=[])


@pytest.mark.parametrize("change", [{"strand": "?"}, {"core_span": [0, 101]}])
def test_reviewed_row_validates_orientation(change):
    read, raw, prior, panels = _fixture()
    raw.update(change)
    with pytest.raises(ValueError, match="invalid coordinates or strand"):
        qa._row(read, raw, prior, panels)
