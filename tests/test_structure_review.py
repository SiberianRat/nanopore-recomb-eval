import random
from types import SimpleNamespace

import pytest

from recomb_eval import bp_structure_review as review


def fixture(labels, kind="skip", reverse=False):
    rng = random.Random(13)
    refs = tuple(bytes(rng.choices(b"ACGT", k=240)) for _ in "ABC")
    blocks, events = [], []
    seq = b""
    for i, label in enumerate(labels):
        if i:
            cut = len(seq)
            seq += b"GGG"
            events.append(dict(left=labels[i-1], right=label, kind=kind, status="ok",
                               ranges=[[cut, cut], [cut+2, cut+3]]))
        start = len(seq)
        seq += refs["ABC".index(label)]
        blocks.append(dict(start=start, end=len(seq), donor=label))
    strand = "-" if reverse else "+"
    read = SimpleNamespace(read_id="r", sequence=review.revcomp(seq) if reverse else seq,
                           quality=b"I"*len(seq))
    raw = dict(blocks=blocks, events=events, strand=strand, core_span=[0, len(seq)])
    flags = dict(U=1, C=0, X=0, END=0, L=1, T=0, failed=0, eligible=1)
    return read, raw, flags, refs


@pytest.mark.parametrize("labels,kind,reverse,stage", [
    ("AC", "skip", False, 1), ("ABA", "return", True, 2), ("ACB", "skip", False, 2)])
def test_staged_path(labels, kind, reverse, stage):
    pytest.importorskip("edlib")
    read, raw, flags, refs = fixture(labels, kind, reverse)
    args = read, raw, {}, flags, raw["strand"], tuple("ABC"), refs
    r = review._review(*args, stage)
    assert (r["source"], r["path"], r["stage"]) == ("cross", list(labels), stage)
    assert r["position"] == "partial"
    assert r["candidate_read_ranges"] == [
        {"event": i, "ranges": e["ranges"]} for i, e in enumerate(raw["events"])]
    raw["truncation_5p"] = 1
    assert review._review(*args, 2)["reason"] == "stage_disabled"
    promoted = review._review(*args, 3)
    assert (promoted["stage"], promoted["projected"], promoted["terminal"]) == (3, True, False)
    assert promoted["structure"] == kind


def test_ambiguous_and_missing_blocks():
    blocks = [{"donor": n} for n in "ABC"]
    r = review._score(blocks, [[[0, 0, 6]]*3, [], [[6, 6, 0]]*3], "ABC")
    assert r[:3] == ("rescued", [], [["A", "B"], [], ["C"]])
    assert review._score(blocks, [[[0, 0, 0]]*2]*3, "ABC")[0] == "weak_single_margin"


def test_single_explanation_and_quality():
    pytest.importorskip("edlib")
    read, raw, flags, refs = fixture("AB")
    read.sequence = refs[0] + b"GGG" + refs[0]
    args = read, raw, {}, flags, "+", tuple("ABC"), refs, 3
    assert review._review(*args)["reason"] == "weak_single_margin"
    read.quality = b"!"*len(read.sequence)
    assert review._review(*args)["reason"] == "insufficient_windows"


def test_failed_orientation_and_original_point():
    read, raw, flags, refs = fixture("AB")
    args = read, raw, {"selected_point": [14, 27], "ranges": [[12, 29]]}, flags
    assert review._review(*args, "-", "ABC", refs, 3)["structure"] == "unknown"
    flags.update(X=1, U=0)
    r = review._review(*args, "+", "ABC", refs, 3)
    assert (r["position"], r["selected_point"], r["ranges"]) == ("point", [14, 27], [[12, 29]])
    flags["failed"] = 1
    r = review._review(*args, "+", "ABC", refs, 3)
    assert r["old"] == "U"
    assert (r["source"], r["structure"], r["position"]) == ("uncertain", "unknown", "unknown")


@pytest.mark.parametrize("exact", [0, 1])
def test_preserved_single_and_small_projection(exact):
    read, raw, flags, refs = fixture("A")
    raw["truncation_3p"] = 1
    flags.update(U=0, C=exact, L=0)
    joint = {}
    args = read, raw, joint, flags, "+", "ABC", refs, 3
    r = review._review(*args)
    assert (r["old"], r["source"], r["structure"], r["stage"]) == ("S", "single", "no_flag", 0)
    assert r["projected"] and not r["terminal"]
    flags.update(C=0, L=1)
    joint["call"] = "D"
    r = review._review(*args)
    assert (r["old"], r["source"], r["structure"]) == ("S", "single", "other_internal_deletion")
    flags.update(U=1, C_bg=1, eligible=0)
    r = review._review(*args)
    assert (r["old"], r["source"], r["structure"]) == ("U", "uncertain", "unknown")


@pytest.mark.parametrize("ranges", [None, [], [[7, 5]], [[0, 1], [1, 3]],
                                    [[3, 4], [0, 1]], [[False, 1]], [[0, 9999]]])
def test_invalid_event_ranges(ranges):
    read, raw, _, _ = fixture("AB")
    raw["events"][0]["ranges"] = ranges
    assert review._candidate_ranges(raw, [["A"], ["B"]], len(read.sequence)) == []


def test_event_requires_unique_matching_neighbors():
    read, raw, _, _ = fixture("AB")
    length = len(read.sequence)
    assert review._candidate_ranges(raw, [["A", "C"], ["B"]], length) == []
    raw["events"][0]["status"] = "unknown"
    assert review._candidate_ranges(raw, [["A"], ["B"]], length) == []
    raw["events"][0].update(status="ok", right="C")
    assert review._candidate_ranges(raw, [["A"], ["B"]], length) == []


def test_reverse_quality_tracks_oriented_blocks():
    pytest.importorskip("edlib")
    read, raw, _, refs = fixture("ABA", kind="return", reverse=True)
    # The last 240 sequenced bases correspond to the first oriented block.
    read.quality = b"I" * (len(read.sequence) - 240) + b"!" * 240
    windows = review._windows(raw, read.sequence, read.quality, refs)
    assert list(map(len, windows)) == [0, 4, 4]
    assert all(row.index(min(row)) == 1 for row in windows[1])
    assert all(row.index(min(row)) == 0 for row in windows[2])
