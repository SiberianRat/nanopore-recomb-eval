import pytest

from recomb_eval import report_data as rd


def test_partial_evidence_export(tmp_path):
    import csv
    import gzip
    from contextlib import ExitStack
    from recomb_eval.report_data import complete_path_ranges, partial_table, validate_model

    panel = ["A", "B"]
    model = {
        "source": "cross", "path": [],
        "candidate_read_ranges": [
            {"event": 7, "ranges": [[12, 14]]},
            {"event": 2, "ranges": [[8, 9], [2, 4]]},
            {"event": 2, "ranges": [[3, 5]]},
        ],
    }
    ranges = validate_model(model, panel, 20)
    summary = {"partial_reads": 0, "partial_intervals": 0}
    complete = dict(model, path=panel, candidate_read_ranges=[
        {"event": 0, "ranges": [[2, 5]]},
    ])
    full_ranges = validate_model(complete, panel, 20)
    with ExitStack() as stack:
        tables = [None] * 4 + [partial_table(stack, tmp_path)]
        assert complete_path_ranges(summary, "r1", [], ranges, True, tables) == {}
        assert complete_path_ranges(summary, "r2", [], ranges, False, tables) == {}
        assert complete_path_ranges(summary, "r3", [], {}, True, tables) == {}
        assert complete_path_ranges(summary, "r4", panel, full_ranges, True, tables) == full_ranges

    assert summary == {"partial_reads": 1, "partial_intervals": 2}
    with gzip.open(tmp_path / "partial.tsv.gz", "rt", encoding="utf-8", newline="") as stream:
        assert list(csv.reader(stream, delimiter="\t")) == [
            ["读段标识", "原始片段转移序号", "定向读段闭区间并集", "说明"],
            ["r1", "3", "[2,5],[8,9]", "亲本路径未定的局部证据"],
            ["r1", "8", "[12,14]", "亲本路径未定的局部证据"],
        ]


@pytest.mark.parametrize(("source", "path", "event", "interval"), [
    ("cross", [], -1, [2, 5]),
    ("cross", [], True, [2, 5]),
    ("cross", [], 7, [-1, 5]),
    ("cross", [], 7, [2, 21]),
    ("cross", ["A", "B"], 1, [2, 5]),
    ("cross", ["A", "B"], 0, [2, 21]),
    ("cross", ["A"], 0, [2, 5]),
    ("single", [], 0, [2, 5]),
    ("uncertain", [], 0, [2, 5]),
])
def test_partial_evidence_validation(source, path, event, interval):
    from recomb_eval.report_data import validate_model

    model = {"source": source, "path": path,
             "candidate_read_ranges": [{"event": event, "ranges": [interval]}]}
    with pytest.raises(ValueError):
        validate_model(model, ["A", "B"], 20)


def test_alignment_errors():
    def rows(ids):
        return [{"id": i} for i in ids]
    for left, right in [("ab", "ac"), ("aa", "aa"), ("ab", "a")]:
        with pytest.raises(ValueError):
            list(rd.aligned([rows(left), rows(right)]))


def fixture_slots():
    return [dict(start=i*10, stop=(i+1)*10, donor="A" if i == 0 else "B",
                 margin=2, reason="resolved", ed=0, candidates=[]) for i in range(15)]


def test_previous_counts_use_report_flags():
    before = dict(exact=2, cross=3)
    counts = dict(C=2, X=3, exact=5, cross=7)
    rd.check_previous_counts(counts, before)
    with pytest.raises(ValueError, match="previous count mismatch: X"):
        rd.check_previous_counts({**counts, "X": 4}, before)


def test_disjoint_candidates_keep_hole_and_mass():
    slots = fixture_slots()
    report = rd.axis([10]*15)
    geometry = rd.slot_geometry(slots, 150, {"A", "B"})
    raw = dict(id="r", length=150, blocks=[], events=[])
    s = rd.make_summary(dict(name="s", batch="b", manifest_sha256="fixture"),
                        ["A"], ["A", "B"], [10]*15)
    counts = rd.blank(rd.COUNTS)
    details = []
    rd.breakpoints(s, raw, {"path": ["A", "B"]}, {0: [[8, 8], [10, 11]]},
                   True, [], geometry, dict(A=report, B=report), report, counts,
                   lambda *cells: details.append(cells))
    assert details[0][-2] == [8, 10, 11]
    assert s["kinds"]["两者皆可能"] == 1
    assert counts["located"] == counts["events"] == 1
    assert s["density"] == {x: 1/3 for x in (8, 10, 11)}
    assert s["junctions"][0] == dict(eligible=1, possible=1, definite=0)
    assert s["width"] == {3: 1}


def test_gap_is_ineligible_and_partial_projection_fails():
    slots = fixture_slots()
    slots[1]["start"] = 11
    ordered, eligible, anchors = rd.slot_geometry(slots, 150, {"A", "B"})
    assert 0 not in eligible
    cuts = rd.axis([10]*15)
    assert not rd.projected([[8, 8], [10, 10]],
                            lambda x: rd.read_cut(x, ("A", "B"), ordered, anchors, cuts))
    junctions = [rd.blank(("eligible", "definite", "possible")) for _ in range(14)]
    rd.record_junctions(junctions, eligible, {0, 1}, {0})
    assert junctions[0] == dict(eligible=0, possible=0, definite=0)
    assert junctions[1] == dict(eligible=1, possible=1, definite=0)


def test_raw_path_mismatch_rejects_all_raw_edges():
    cuts = rd.axis([10]*15)
    raw = dict(blocks=[dict(donor=d, start=0, end=10) for d in ("A", "B", "A")],
               events=[dict(left="A", right="B", status="ok", ranges=[[9, 10]])])
    assert rd.raw_edges(raw, ["A", "B"], [("A", "B")], dict(A=cuts, B=cuts), 150) == []


def test_failed_reads_have_exclusive_category():
    counts = rd.blank(rd.COUNTS)
    counts.update(failed=1, unresolved=1, cross=1, loss=1)
    assert rd.category(counts) == "质量检查失败"


def test_single_without_path_retains_previous_target_assignments():
    model = dict(source="single", path=[])
    old = dict(exact=1, compatible=1)
    row = dict(exact_id="A", relaxed_id="A")
    assert rd.single_matches(model, True, 0, row, old, {"A"}) == old
    assert rd.single_matches(model, True, 1, row, old, {"A"}) == dict(exact=0, compatible=0)
    with pytest.raises(ValueError, match="assignment mismatch"):
        rd.single_matches(dict(source="single", path=["B"]), True, 0, row, old, {"A"})


def test_raw_coordinates_are_oriented_read_cuts():
    native = {d: rd.axis([2]*15) for d in ("A", "B")}
    pair = ("A", "B")
    event = dict(left="A", right="B", status="ok", ranges=[[81, 81], [90, 92]],
                 native=[[1, 2]])
    raw = dict(blocks=[dict(donor="A", start=10, end=82),
                       dict(donor="B", start=86, end=140)], events=[event])

    def evidence():
        return rd.raw_edges(raw, list(pair), [pair], native, 150)

    assert evidence() == [[[81, 81], [90, 92]]]
    event["ranges"] = None
    assert evidence() == [[]]
    event["ranges"] = [[81, 81]]
    event["status"] = "bounded"
    assert evidence() == [[]]
    event["status"] = "ok"
    event["left"] = None
    assert evidence() == []


@pytest.mark.parametrize("kind,source,reason,expected", [
    ("truncation_5p", "single", "", (0, 1, set(), 0)),
    ("intra_deletion", "uncertain", "", (1, 0, {0, 1}, 1)),
    (None, "cross", "terminal_gap", (1, 0, set(), 0)),
    (None, "uncertain", "terminal_gap", (0, 0, set(), 0)),
])
def test_loss_evidence(kind, source, reason, expected):
    s = rd.make_summary(dict(name="s", batch="b", manifest_sha256="fixture"),
                        ["A"], ["A"], [10]*15)
    raw = dict(id="r", deletions=[])
    if kind:
        raw["deletions"].append(dict(kind=kind, donor="A", start=8, end=12,
                                     length=4, slots=[1, 2]))
    result = rd.losses(raw, dict(source=source, reason=reason), True,
                       {"A": rd.axis([10]*15)}, dict(loss=0, end=0), 0,
                       s, lambda *cells: None)
    assert result == expected
    internal = kind == "intra_deletion"
    assert s["gaps"] == ({(8, 12): 1} if internal else {})
    assert s["gap_lengths"] == ({4: 1} if internal else {})
    if internal:
        slots = fixture_slots()
        geometry = rd.slot_geometry(slots, 150, {"A", "B"})
        rd.slot_counts(s, "r", slots, geometry, result[2], lambda *cells: None)
        assert s["positions"][0] == dict(resolved=1, other=1, missing=1,
                                         unknown=0, repeat=None)
    if source == "cross":
        assert s["losses"][rd.LOSS["terminal_gap"]] == 1


def test_conditional_partial_confidence_uses_per_indicator_observations():
    s = dict(confidence={k: [0]*10 for k in ("cross", "path", "cover")}, confidence_n=0)
    row = dict(scored=1, final=dict(source="single", path=[]),
               confidence=dict(cross=1.0, path=0.25))
    rd.confidence(s, row, {"A"}, 100)
    row["confidence"] = {"cross": None}
    rd.confidence(s, row, {"A"}, 100)
    assert s["confidence_n"] == 2
    assert s["confidence"]["cross"][9] == s["confidence"]["path"][2] == 1
    assert sum(s["confidence"]["cross"]) == sum(s["confidence"]["path"]) == 1
    assert sum(s["confidence"]["cover"]) == 0
