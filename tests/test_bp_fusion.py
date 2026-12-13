"""Synthetic fusion regression cases. Run with pytest after applying the patch."""

from copy import deepcopy
from random import Random
from types import SimpleNamespace as NS

import pytest

from recomb_eval import bp_fusion as fusion


GENES = ["A", "B", "C"]
RANK = dict(version=fusion.review.VERSION, n=1, weights=[0.] * fusion.review.NF)


def matrix(path):
    return [[0 if g == p else 8 for g in GENES] for p in path]


def test_slot_path():
    assert fusion.slot_path(None, GENES) == ([], [], 0)
    assert fusion.slot_path([[4] * 3 for _ in range(15)], GENES) == (["A"], [], 0)
    m = matrix("AAAAABBBBBCCCCC")
    assert fusion.slot_path(m, GENES) == (GENES, [5, 10], 60)
    # Staying at B ties switching from A after the first slot.
    assert fusion.slot_path([[0, 10]] + [[8, 0]] * 14, GENES[:2]) == (["B"], [], 0)
    assert fusion.slot_path(matrix("AAAAABBBBBAAAAA"), GENES) == (["A", "B", "A"], [5, 10], 20)


@pytest.fixture
def case(monkeypatch):
    rng = Random(4537)
    slots = [(i, i + 50) for i in range(0, 750, 50)]
    refs = {g: NS(full_seq=bytes(rng.choice(b"ACGT") for _ in range(750)), split_coords=slots)
            for g in GENES}
    markers = {}
    for g, ref in refs.items():
        for i in range(742):
            k = ref.full_seq[i:i + 9]
            markers[k] = None if k in markers else (g, i, None)
    panel = NS(unique={k: v for k, v in markers.items() if v is not None})
    monkeypatch.setattr(fusion.old, "_walk", NS(refs=refs, panel=panel))
    seq = b"NNNNNNN" + refs["A"].full_seq[:350] + refs["B"].full_seq[350:] + b"NNN"
    read = NS(read_id=b"r", sequence=seq, quality=b"I" * len(seq))
    row = dict(id="r", strand=None, selection=dict(base_state="U", source="baseline", donors=[],
                                                   events=[], strand_conflict=False, confidence=None))
    x = dict(id="r", length=len(seq), reason="qc", base_strand=None, recovered=row,
             recovery_reason="ineligible_reason", path_confidence=.9)
    t = dict(id="r", length=len(seq), genes=list(GENES), matrix=matrix("AAAAAAABBBBBBBB"),
             strand="+", status="full_length", chimeric=True, improvement=24, geneA="A", geneB="B",
             profile=[["A", "B", abs(i - 7)] for i in range(1, 15)])
    return x, t, read


def run(case):
    return fusion.process(*case, RANK)


@pytest.mark.parametrize("reverse", [False, True])
def test_ranked_crossing(case, reverse):
    x, t, read = case
    if reverse:
        t["strand"] = "-"
        read.sequence = read.sequence.translate(fusion.old._RC)[::-1]
        read.quality = read.quality[::-1]
    saved = deepcopy((x, t))
    out = run(case)
    assert (out["official"], out["evidence"], out["fused"]) == (False, True, True)
    assert out["route"] == "joint_ordered"
    sel = out["integrated"]["selection"]
    assert sel["topology"] == "ordered_fusion" and sel["donors"] == ["A", "B"]
    assert out["marker_counts"][0] >= 2 and sum(out["marker_counts"]) >= 10
    assert sel["confidence"] is None
    event, = sel["events"]
    assert event["call"] == "U" and event["point_confidence"] is None
    if event["status"] == "ok":
        p = event["point"]
        assert event["raw_point"] == (len(read.sequence) - p if reverse else p)
        assert any(a <= event["raw_point"] <= b for a, b in event["raw_ranges"])
        assert isinstance(event["native_junction"], bool)
    else:
        assert event["point"] is event["raw_point"] is None
    ctx, = out["event_context"]
    assert (ctx["best_split"], ctx["split_margin"], ctx["professor_pair"]) == (7, 1, True)
    assert ctx["left_reliable_slots"] == 7 and ctx["right_reliable_slots"] == 8
    assert (x, t) == saved


def test_multi_switch_ignores_single_split_teacher(case):
    x, t, read = case
    refs = fusion.old._walk.refs
    read.sequence = refs["A"].full_seq[:250] + refs["B"].full_seq[250:500] + refs["C"].full_seq[500:]
    t.update(matrix=matrix("AAAAABBBBBCCCCC"), length=750, geneA="B", geneB="A")
    x["length"] = 750
    read.quality = b"I" * 750
    out = run(case)
    assert out["route"] == "joint_ordered"
    assert out["integrated"]["selection"]["donors"] == GENES
    assert [e["call"] for e in out["integrated"]["selection"]["events"]] == ["U", "U"]


@pytest.mark.parametrize("failure", ["order", "pair", "tail", "quality", "foreign_lead",
                                     "short_run", "gapped", "strand", "native", "conflict"])
def test_veto(case, monkeypatch, failure):
    x, t, read = case
    if failure == "order":
        refs = fusion.old._walk.refs
        read.sequence = refs["B"].full_seq[350:] + refs["A"].full_seq[:350] + b"N" * 10
    elif failure == "pair":
        t["geneB"] = "C"
    elif failure == "tail":
        read.sequence += b"N" * 70
        read.quality += b"I" * 70
        x["length"] = t["length"] = len(read.sequence)
    elif failure == "quality":
        read.quality = b"(" * len(read.sequence)
    elif failure == "foreign_lead":
        t["matrix"][2] = [4, 4, 0]
    elif failure == "short_run":
        t["matrix"] = [[0, 30, 30]] + [[30, 0, 30]] * 14
    elif failure == "gapped":
        t["status"] = "gapped_chimera"
    elif failure == "strand":
        t["strand"] = "-"
    else:
        locate = fusion.old._events

        def inconsistent(*args):
            events = locate(*args)
            if failure == "native":
                events[0].update(native=[350, 416])
            else:
                events[0]["status"] = "conflict"
            return events

        monkeypatch.setattr(fusion.old, "_events", inconsistent)
    out = run(case)
    assert out["evidence"] == (failure in {"order", "pair", "tail", "native", "conflict"})
    assert not out["fused"] and out["fused_state"] == "U"
    assert out["integrated"] == x["recovered"]
    if out["evidence"]:
        assert out["rejection"]


def existing(x, donors):
    row = x["recovered"]
    row["strand"] = "+"
    row["selection"].update(source="walk_candidate", donors=donors, events=[
        dict(left=a, right=b, kind="return", status="ok", gap=-32, call="J", point=70)
        for a, b in zip(donors, donors[1:])])


@pytest.mark.parametrize("structural", [False, True])
def test_existing_return_and_independent_copies(case, structural):
    x, t, _ = case
    existing(x, ["A", "B"])
    if structural:
        t.update(status="concatemer", matrix=None, profile=[], chimeric=False)
    out = run(case)
    assert out["route"] == ("structural_walk" if structural else "tile_walk")
    assert out["evidence"] and out["fused"]
    if structural:
        assert out["teacher_agreement"] is None and out["tile_path"] == []
        assert out["event_context"][0]["left_reliable_slots"] is None
    out["integrated"]["selection"]["events"][0]["call"] = "changed"
    out["recovered"]["selection"]["donors"].clear()
    assert out["recovered"]["selection"]["events"][0]["call"] == "J"
    assert x["recovered"]["selection"]["donors"] == ["A", "B"]
    assert x["recovered"]["selection"]["events"][0]["call"] == "J"


@pytest.mark.parametrize("state,donors,gap", [
    ("N", ["A", "B"], -40), ("D", ["A", "A"], -40), ("U", ["A", "A"], -40),
    ("U", ["A", "B"], -31), ("U", ["A"], -40)])
def test_protected_selection(case, state, donors, gap):
    x, _, _ = case
    existing(x, donors)
    sel = x["recovered"]["selection"]
    sel["base_state"] = state
    for event in sel["events"]:
        event["gap"] = gap
    out = run(case)
    assert out["official"] == out["fused"] == (state == "D")
    assert out["integrated"] == x["recovered"] and out["fused_state"] == state


@pytest.mark.parametrize("field,value", [
    ("id", "other"), ("length", True), ("genes", ["B", "A", "C"]), ("strand", "?"),
    ("matrix", [[0, 1, 2]] * 14), ("matrix", [[0, -1, 2]] * 15),
    ("matrix", [[0, 2]] * 15), ("leads", [["A", 0, 2]] * 15)])
def test_invalid_alignment(case, field, value):
    case[1][field] = value
    with pytest.raises(ValueError):
        run(case)


def test_stream_counts_and_duplicates(case):
    x, t, r = case
    with pytest.raises(ValueError, match="counts"):
        list(fusion.records([x], [], [r]))
    with pytest.raises(ValueError, match="duplicate"):
        list(fusion.records([x, x], [t, t], [r, r]))


def test_unresolved_ordered_switch(case, monkeypatch):
    def unresolved(seq, qual, blocks, strand, lo, hi):
        return [dict(left="A", right="B", kind="ordered", status="diffuse", point=None,
                     native=None, ranges=[], raw_ranges=[], gap=0)]

    monkeypatch.setattr(fusion.old, "_events", unresolved)
    out = run(case)
    assert out["fused"]
    event, = out["integrated"]["selection"]["events"]
    assert event["call"] == "U" and event["native_junction"] is None
    assert event["raw_point"] is event["point"] is None and event["raw_ranges"] == []
