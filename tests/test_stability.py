from copy import deepcopy
from itertools import islice, product
from math import log

import pytest

from recomb_eval import bp_evidence_cli as cli
from recomb_eval import bp_stability as st


def record(ranges=None):
    return dict(source="cross", call="ambiguous", parents=["a", "b"],
                ranges=ranges or [[25, 25, 25, 25]],
                offset_status="insufficient_gain",
                path_review=dict(path_status="unique", confirmed_parents=["a", "b"],
                                 ranked_parents=["a", "b"],
                                 candidate_pairs=[["a", "b"]]))


@pytest.mark.parametrize("historical", [False, True])
def test_offset_conflict_survives_template_uniqueness(historical):
    final = record()
    candidate = deepcopy(final) if historical else final
    candidate.update(offset_status="alternative_donors", offset_candidates=[
        dict(parents=["a", "b"], range=[25, 25, 25, 25]),
        dict(parents=["c", "b"], range=[26, 26, 25, 25])])
    if historical:
        final["path_review"]["baseline"] = candidate
    result = st.stabilize(b"", b"", {}, {}, final, None, "propagate")
    assert result["path_review"] == final["path_review"]
    assert result["stability"]["path_confidence"] == "competing_offset"
    assert result["stability"]["robust_parents"] == []
    assert result["stability"]["offset_paths"][1]["range"] == [26, 26, 25, 25]


@pytest.mark.parametrize("incomplete", [False, True])
def test_list_offset_candidates_and_historical_duplicates(incomplete):
    final = record()
    final.update(offset_candidates=[["c", "b"], ["a", "b"], ["c", "b"]])
    if incomplete:
        final["path_review"]["budget_exception"] = "local_hmm_budget"
    final["path_review"]["baseline"] = dict(offset_candidates=[
        {"parents": ["c", "b"]}, {"parents": ["a", "b"], "range": [1, 2, 3, 4]}])
    for mode in ("propagate", "stable"):
        audit = st.stabilize(b"", b"", {}, {}, final, None, mode)["stability"]
        assert audit["path_confidence"] == "competing_offset"
        assert audit["offset_paths"] == [
            {"parents": ["c", "b"]}, {"parents": ["a", "b"], "range": [1, 2, 3, 4]}]
        assert audit["robust_parents"] == []
        assert audit["incomplete"] is incomplete


@pytest.mark.parametrize("old,new,allowed", [
    ([[2, 3, 8, 9]], [[3, 4, 9, 10]], True),
    ([[2, 2, 8, 8]], [[2, 3, 8, 9]], False),
    ([[2, 2, 8, 8], [4, 4, 10, 10]], [[2, 3, 8, 9]], False),
    ([[2, 3, 8, 9]], [[1, 1, 7, 7], [4, 4, 10, 10]], False),
])
def test_width(old, new, allowed):
    assert st._fits(st._points(old), st._points(new)) == allowed


@pytest.mark.parametrize("q,gain,wide,action", [
    (12, log(5), False, "restored_baseline"),
    (12, 6.8, False, "restored_baseline"),
    (12, log(5), True, "retained_width_guard"),
    (20, log(5), False, "retained"),
    (12, 20, False, "retained"),
])
def test_raw_small_risk(monkeypatch, q, gain, wide, action):
    parents = dict(a=b"A" * 200, b=b"C" * 200)
    prior = record([[25, 26 if wide else 25, 25, 26 if wide else 25]])
    final = record([[25, 25, 26, 26]])
    final["path_review"].update(baseline=prior, local=dict(
        applied=True, method="raw_small", point=[25, 26], ll=-50 + gain))
    monkeypatch.setattr(st._Scores, "winner", lambda self, groups: (
        -50, 3, next(iter(groups))))
    monkeypatch.setattr(st.path, "review", lambda *a, **kw: deepcopy(prior))
    monkeypatch.setattr(st.path.burst, "_metrics", lambda *a: (-50, 3, "raw"))
    monkeypatch.setattr(st, "_inspect", lambda *a: None)
    out = st.stabilize(b"A" * 200, bytes([33 + q]) * 200, parents, {},
                       final, object(), "stable")
    assert out["stability"]["action"] == action
    expected = prior if action == "restored_baseline" else final
    assert out["ranges"] == expected["ranges"]
    assert out["stability"]["unstable_cut"] == (q < 14 and gain < 20)
    assert out["stability"]["width_blocked"] is (action == "retained_width_guard")
    if action == "retained_width_guard":
        assert out["stability"]["prior_ranges"] == prior["ranges"]
        assert out["ranges"] != out["stability"]["prior_ranges"]


def test_neighbor_requires_competitive_distinct_donor(monkeypatch):
    pair = ["a", "b"]
    parents = {n: n.upper().encode() for n in "abc"}
    placements = {(("c", 0), ("b", 0), 12, 17, "5p")}
    monkeypatch.setattr(st.joint, "_search", lambda *a: ({b"AC": placements}, 7))
    monkeypatch.setattr(st.path, "_ed", lambda *a, **kw: 2)
    monkeypatch.setattr(st.path, "_aliases", lambda *a: [
        dict(parents=[n, "b"], range=[12, 12, 17, 17]) for n in ("a", "c")])
    scores = st._Scores(b"A", b"I", None)
    for ll, expected in [(-12, True), (-14, False)]:
        scores.cache[b"AC"] = ll
        audit = {}
        st._neighbors(b"A", parents, pair, "5p", (-10, 2, b"A"), scores, audit)
        assert bool(audit["neighbor_paths"]) == expected
        if expected:
            assert audit["robust_parents"] == []


@pytest.mark.parametrize("end", ["5p", "3p"])
@pytest.mark.parametrize("delta", [-2, -1, 1, 2])
def test_small_gap_orientation_and_exact_aliases(monkeypatch, end, delta):
    orient = slice(None, None, 1 if end == "5p" else -1)
    major = b"C" * 120
    donor = b"A" * 120
    template = (donor[:20] + major[20 - delta:])[orient]
    parents = {"a": donor, "b": major, "c": donor}
    pair = ["a", "b"][orient]
    monkeypatch.setattr(st.joint, "_search", lambda *args: ({}, 5))
    scores = st._Scores(template, b"I" * len(template), None)
    monkeypatch.setattr(scores, "fit", lambda t, ed: -13.5 if t == template else -100)
    audit = {}
    st._neighbors(template, parents, pair, end, (-10, 1, b""), scores, audit, 20)
    assert audit["path_confidence"] == "competing_neighbor"
    assert any(row["parents"] == ["c", "b"][orient] and row["ed"] == 0
               for row in audit["neighbor_paths"])


@pytest.mark.parametrize("split_complete", [True, False])
def test_small_gap_after_256_distinct_rejections(monkeypatch, split_complete):
    parents = {"a": b"A" * 60, "b": b"C" * 60, "c": b"A" * 60}
    read = b"A" * 12 + b"C" * 49
    rejected = [b"GGGG" + bytes(word) + b"C" * 52
                for word in islice(product(b"ACGT", repeat=5), 300)]
    generated = [*rejected, rejected[0], read, read]
    monkeypatch.setattr(st, "_small_gaps", lambda *args: iter(generated))
    monkeypatch.setattr(st.joint, "_search", lambda *args: ({} if split_complete else None, 0))
    distance = st.path._ed
    evaluated = []
    aliases = st.path._aliases
    examined = []

    def bounded_distance(seq, template, *, k):
        assert k == 1
        evaluated.append(template)
        return distance(seq, template, k=k)

    def exact_aliases(template, panel, reverse):
        examined.append(template)
        return aliases(template, panel, reverse)

    monkeypatch.setattr(st.path, "_ed", bounded_distance)
    monkeypatch.setattr(st.path, "_aliases", exact_aliases)
    monkeypatch.setattr(st.path, "_fit", lambda *args: -10)
    scores = st._Scores(read, b"I" * len(read), None)
    audit = {}
    args = (read, parents, ["a", "b"], "5p", (-10, 0, read), scores, audit, 12)
    if split_complete:
        st._neighbors(*args)
    else:
        with pytest.raises(st.path._Incomplete, match="stability_split_budget"):
            st._neighbors(*args)
    assert len(evaluated) == len(set(generated))
    assert set(evaluated) == set(generated)
    assert examined == [read]
    assert scores.count == 1
    assert audit["path_confidence"] == "competing_neighbor"
    assert audit["robust_parents"] == []
    assert any(row["parents"] == ["c", "b"] for row in audit["neighbor_paths"])


@pytest.mark.parametrize("count", [127, 128])
def test_shared_fit_limit_preserves_detected_conflict(monkeypatch, count):
    parents = {"a": b"A" * 200, "b": b"C" * 200, "c": b"G" * 200}
    read = parents["a"][:25] + parents["b"][25:]
    candidates = [bytes(word) + b"C" * 196
                  for word in islice(product(b"ACGT", repeat=4), count)]
    monkeypatch.setattr(st.path.burst, "_metrics", lambda *args: (-10, 1, "raw"))
    monkeypatch.setattr(st.joint, "_search", lambda *args: ({}, 1))
    monkeypatch.setattr(st, "_small_gaps", lambda *args: iter(candidates))
    monkeypatch.setattr(st.path, "_ed", lambda *args, **kwargs: 1)
    monkeypatch.setattr(st.path, "_aliases", lambda *args: [
        dict(parents=[n, "b"], range=[25, 25, 25, 25]) for n in ("a", "c")])
    monkeypatch.setattr(st.path, "_fit", lambda *args: -10)
    audit = st.stabilize(read, bytes([45]) * len(read), parents, {}, record(),
                         object(), "propagate")["stability"]
    # Ranking uses one slot before the distinct neighbor templates are fitted.
    assert audit["fits"] == 128
    assert audit["tested"] is (count == 127)
    assert audit["incomplete"] is (count == 128)
    assert audit["search_reason"] == ("completed" if count == 127 else "stability_hmm_budget")
    assert audit["path_confidence"] == "competing_neighbor"
    assert audit["robust_parents"] == []
    assert len(audit["neighbor_paths"]) == 2


@pytest.mark.parametrize("q,drift,ed,checked", [
    (15, 0, 2, True), (18, 4, 4, True), (18, 3, 4, False), (18, 4, 3, False)])
def test_possible_junction_neighbor_gate(monkeypatch, q, drift, ed, checked):
    parents = {"a": b"A" * 200, "b": b"C" * 200}
    final = dict(record(), possible=["junction"])
    read = b"A" * (200 + drift)
    monkeypatch.setattr(st.path.burst, "_metrics", lambda *a: (-10, ed, "raw"))
    monkeypatch.setattr(st._Scores, "winner",
                        lambda self, groups: (-10, ed, next(iter(groups))))
    arms = []
    monkeypatch.setattr(st, "_neighbors", lambda *args: arms.append(args[-1]))
    for mode in ("propagate", "stable"):
        result = st.stabilize(read, bytes([33 + q]) * len(read), parents, {},
                              final, object(), mode)
        assert result["stability"]["tested"] is checked
        assert result["ranges"] == final["ranges"]
    assert arms == ([25 if q < 16 else None] * 2 if checked else [])


def test_coordinate_exhaustion_keeps_path_decision(monkeypatch):
    final = record()
    def inspect(seq, qual, parents, refs, active, profile, raw, mode, scores, audit):
        if mode == "stable":
            raise st.path._Incomplete("stability_hmm_budget")
        audit.update(search_reason="completed", tested=True)

    monkeypatch.setattr(st, "_inspect", inspect)
    a, b = [st.stabilize(b"", b"", {}, {}, final, None, mode)
            for mode in ("propagate", "stable")]
    for key in ("path_confidence", "robust_parents", "tested", "search_reason", "incomplete"):
        assert a["stability"][key] == b["stability"][key]
    assert b["stability"]["position_incomplete"]
    assert b["ranges"] == final["ranges"]
    assert b["stability"]["robust_parents"] == ["a", "b"]


def test_local_budget_clears_confidence(monkeypatch):
    final = record()
    final["path_review"]["budget_exception"] = "local_hmm_budget"
    monkeypatch.setattr(st, "_inspect", lambda *args: None)
    for mode in ("propagate", "stable"):
        audit = st.stabilize(b"", b"", {}, {}, final, None, mode)["stability"]
        assert audit["incomplete"]
        assert audit["path_confidence"] == "incomplete"
        assert audit["robust_parents"] == []


@pytest.mark.parametrize("accepted", [False, True])
def test_cli_freezes_local_call_and_checks_new_ranges(monkeypatch, accepted):
    from recomb_eval import bp_burst, bp_evidence_checks, bp_joint_arms, bp_path_review

    local = record()
    local.update(joint=dict(status="accepted" if accepted else "unchanged"),
                 burst=dict(status="unchanged"))
    prior = dict(local, ranges=[[24, 24, 25, 25]])
    local["path_review"].update(local=dict(applied=True), baseline=prior)
    monkeypatch.setattr(cli, "_path_review", "stable")
    for key in ("_joint_arms", "_burst", "_soft"):
        monkeypatch.setattr(cli, key, True, raising=False)
    monkeypatch.setattr(cli, "_profile", None, raising=False)
    monkeypatch.setattr(cli, "_resolve", lambda *a: local, raising=False)
    monkeypatch.setattr(cli, "review", lambda *a: {})
    monkeypatch.setattr(bp_joint_arms, "refine", lambda *a, **kw: local)
    monkeypatch.setattr(bp_burst, "compete", lambda *a: local)

    def local_review(*args, **kwargs):
        assert args[6] == "local"
        return local

    monkeypatch.setattr(bp_path_review, "review", local_review)
    moved = dict(local, ranges=[[26, 26, 25, 25]],
                 stability=dict(path_confidence="no_conflict_found",
                                robust_parents=["a", "b"]))
    monkeypatch.setattr(st, "stabilize", lambda *a, **kw: moved)
    monkeypatch.setattr(bp_evidence_checks, "sensitivity", lambda *a: dict(
        strict_call=str(a[-1]["ranges"][0][0])))
    out = cli._evaluate((({"id": "test"}, b"A", b"I", None), {}), {}, {}, True)
    assert out["checks"]["strict_call"] == "26"
    assert out["decision"]["call"] == ("ambiguous" if accepted else "24")
