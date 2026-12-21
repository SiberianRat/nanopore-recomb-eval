from copy import deepcopy
from inspect import signature

import pytest

from recomb_eval import bp_adaptive_q as aq
from recomb_eval import bp_evidence_cli as cli
from recomb_eval import bp_joint_arms as joint
from recomb_eval import bp_qcal as qc


def row(i=0):
    return dict(id=str(i), final={}, decision=dict(call="ambiguous", source="cross",
                confirmed_parents=[]), terminal={}, adaptive=dict(eligible=True,
                formal_eligible=True, ambiguous=False, parents=["a", "b"], ranked_point=[9, 15],
                ranges=[[9, 9, 15, 15]], reason="candidate"))


def label(i=0):
    return dict(id=str(i), parents=["a", "b"], x=9, y=15)


def test_opt_in(monkeypatch):
    monkeypatch.setattr(cli, "_evaluate", lambda *a: dict(final={}, decision={}))
    for key in ("_refs", "_parents", "_structure_only", "_counter_refs", "_terminal_profile"):
        monkeypatch.setattr(cli, key, None, raising=False)
    item = (({"scope_flags": []}, b"", b"", None), None)
    assert signature(joint._search).parameters["slack"].default == 1
    assert signature(joint._search).parameters["min_arm"].default == 12
    assert "adaptive" in cli._DONOR_MODES
    monkeypatch.setattr(cli, "_path_review", "coupled")
    original = cli._process(item)
    monkeypatch.setattr(cli, "_path_review", "adaptive")
    monkeypatch.setattr(aq, "assess", lambda *a: {"eligible": False})
    assert cli._process(item) == dict(original, adaptive={"eligible": False})


@pytest.mark.parametrize("ids,labels", [([0, 0], [0, 0]), ([0], []), ([], [0]), ([0], [1])])
def test_strict_ids(ids, labels):
    with pytest.raises(ValueError):
        qc.fit(map(row, ids), map(label, labels))
    with pytest.raises(ValueError):
        qc.fit([dict(row(), id=None)], [dict(label(), id=None)])


def test_calibration_and_width():
    reports = [row(i) for i in range(40)]
    truth = [label(i) for i in range(40)]
    truth[-1]["parents"].reverse()
    truth[-2]["x"] += 1
    model = qc.fit(reports, truth)
    test = row()
    snapshot = deepcopy(test)
    call = qc.apply(test, model)
    assert test == snapshot
    assert call["status"] == "rescued" and call["selected_point"] == [9, 15]
    assert call["call"] == "ambiguous"
    assert 0.60 < call["exact_probability"] < call["path_probability"] < 1
    assert qc.apply(test)["parents"] == []
    small = qc.apply(test, qc.fit(reports[:29], truth[:29]))
    assert small["status"] == "withheld" and small["candidate"]["parents"] == ["a", "b"]
    test["adaptive"]["ranges"] = [[9, 10, 15, 16]]
    wide = qc.apply(test, model)
    assert wide["exact_support"] == 0 and wide["selected_point"] is None


def test_existing_points():
    test = row()
    test["decision"].update(path_status="unique", confirmed_parents=["a", "b"])
    test["final"].update(ranges=[[9, 9, 15, 15]], stability=dict(robust_parents=True,
                         tested=True, unstable_cut=False, incomplete=False, position_incomplete=False),
                         donor_joint=dict(changed=True, conflict=False, incomplete=False,
                                          after={"ll": -20}, before={"ll": -25}))
    test["terminal"]["ranked_point"] = [9, 15]
    test["adaptive"] = aq.assess(b"A" * 240, b"I" * 240, {}, test, None, [])
    assert test["adaptive"]["formal_eligible"]
    model = qc.fit([dict(test, id=str(i)) for i in range(35)], map(label, range(35)))
    assert qc.apply(test, model)["status"] == "promoted_point"
    test["final"]["donor_joint"]["conflict"] = True
    assert qc.apply(test, model)["selected_point"] is None
    test["terminal"]["selected_point"] = [9, 15]
    assert qc.apply(test, qc.fit([], []))["selected_point"] == [9, 15]


@pytest.mark.parametrize("block,reason", [
    ("null", "null_gain"), ("alias", "identical_pair_alternative"), ("clear", "candidate")
])
def test_rescue_gates(monkeypatch, block, reason):
    monkeypatch.delenv("RECOMB_FIXED_BAND", raising=False)
    seq = b"A" * 250
    refs = {"a": b"C" * 260, "b": b"G" * 260}
    winner = refs["b"][:9] + refs["a"][15:]
    def distance(read, ref, mode=None):
        if mode == "HW":
            return 0 if ref == refs["a"] else 10
        return 2 if ref == winner else 12

    def search(read, panel, key, ceiling, *, slack, min_arm):
        assert key == ("a", 0) and (ceiling, slack, min_arm) == (14, 2, 9)
        placements = {(("b", 0), key, 9, 15, "5p")}
        return {winner: placements}, 3 if block == "null" else 8

    monkeypatch.setattr(aq, "_ed", distance)
    monkeypatch.setattr(joint, "_search", search)
    monkeypatch.setattr(aq.path, "_fit", lambda *args: -10.)
    monkeypatch.setattr(joint, "_alternative",
                        lambda *args: "identical_pair_alternative" if block == "alias" else None)
    test = row()
    result = aq.assess(seq, b"0" * 75 + b"I" * 175, refs, test, None, [])
    assert result["reason"] == reason
    assert result["eligible"] == (block == "clear")
    assert result["parents"] == ["b", "a"] and result["winner_q"] == 15


def test_alias_outside_candidate_placements():
    left, right = b"A" * 20, b"C" * 20
    panel = {("a", 0): left, ("b", 0): right, ("c", 0): left}
    assert joint._alternative(left[:9] + right[12:], panel, ("a", "b")) == "identical_pair_alternative"


def test_discontinuous_support():
    assert aq.coordinates([[1, 2, 9, 10], [4, 4, 12, 12]]) == {(1, 9), (2, 10), (4, 12)}


def test_full_panel_paired_band(monkeypatch):
    refs = {str(i): b"A" * (260 + i) for i in range(52)}
    seq = b"A" * 250
    # Four Q0 bases give >3.5 expected errors while the end median is Q40.
    qual = b"!!!!" + b"I" * 246
    calls = []

    def search(read, panel, key, ceiling, *, slack, min_arm):
        assert panel == {(name, 0): ref for name, ref in refs.items()}
        calls.append((slack, min_arm))
        return {}, 12

    def distance(read, ref, mode=None):
        return (0 if ref == refs["0"] else 5) if mode == "HW" else 12

    monkeypatch.setattr(aq, "_ed", distance)
    monkeypatch.setattr(joint, "_search", search)
    monkeypatch.delenv("RECOMB_FIXED_BAND", raising=False)
    adaptive = aq.assess(seq, qual, refs, row(), None, [])
    monkeypatch.setenv("RECOMB_FIXED_BAND", "1")
    fixed = aq.assess(seq, qual, refs, row(), None, [])
    assert calls == [(2, 9), (1, 12)]
    assert adaptive["band_mode"] == "adaptive" and fixed["band_mode"] == "fixed"
    assert adaptive["quality"] == fixed["quality"]
    assert adaptive["high_expected_errors"] and not adaptive["low_median"]


def test_changed_singleton_proposal_review():
    r = row()
    r["decision"].update(confirmed_parents=["a", "b"], path_status="unique")
    stable = dict(robust_parents=True, tested=False, search_reason="not_checked",
                  unstable_cut=False, incomplete=False, position_incomplete=False)
    proposal = dict(tested=True, conflict=False)
    donor = dict(changed=True, conflict=False, incomplete=False, proposal_donor=proposal,
                 before={"ll": -8}, after={"ll": -4})
    r["final"].update(stability=stable, donor_joint=donor, ranges=[[9, 9, 15, 15]])
    r["terminal"]["ranked_point"] = [9, 15]
    r["adaptive"] = aq.assess(b"A" * 240, b"I" * 240, {}, r, None, [])
    assert r["adaptive"]["formal_eligible"]
    model = qc.fit([dict(r, id=str(i)) for i in range(35)], map(label, range(35)))
    assert qc.apply(r, model)["status"] == "promoted_point"
    for obj, key, value in (
        (proposal, "tested", False), (proposal, "conflict", True),
        (stable, "search_reason", "incomplete"), (stable, "unstable_cut", True),
        (donor, "possible_junction", True), (r["terminal"], "junction_variant_guard", True),
        (r["terminal"], "status", "error_prone"),
    ):
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(obj, key, value)
            assert qc.apply(r, model)["selected_point"] is None


def test_explicit_empty_confirmation():
    r = row()
    r["decision"]["path_status"] = "unique"
    r["terminal"].update(selected_point=[9, 15], parents=["a", "b"])
    assert aq.confirmed(r) == []
    assert qc.apply(r)["candidate_status"] == "blocked"
    assert qc.apply(r)["parents"] == []
    assert qc.apply(r)["selected_point"] == [9, 15]
    del r["decision"]["confirmed_parents"]
    assert aq.confirmed(r) == ["a", "b"]


@pytest.mark.parametrize("change", [
    {"ambiguous": True}, {"reason": "identical_pair_alternative"}, {"eligible": False},
])
def test_blocked_candidates(change):
    model = qc.fit(map(row, range(40)), map(label, range(40)))
    r = row()
    r["adaptive"].update(change)
    assert qc.fit([r], [label()])["path"] == {}
    result = qc.apply(r, model)
    assert result["candidate_status"] == "blocked"
    assert result["candidate"]["parents"] == ["a", "b"] and result["parents"] == []


def test_competing_paths():
    r = row()
    r["final"]["path_review"] = {"mixed": {"reason": "competitive"}}
    assert qc.apply(r)["reason"] == "mixed_competitor"
    r["final"]["path_review"] = {"path_status": "multiple"}
    assert qc.apply(r)["reason"] == "path_ambiguity"


@pytest.mark.parametrize("damage", ["missing", "empty", "parents", "ranges", "eligible"])
def test_require_adaptive_structure(damage):
    r = row()
    if damage == "missing":
        del r["adaptive"]
    elif damage == "empty":
        r["adaptive"] = {}
    else:
        r["adaptive"][damage] = "invalid"
    for operation in (lambda: qc.fit([r], [label()]), lambda: qc.apply(r)):
        with pytest.raises(ValueError, match="adaptive"):
            operation()


def test_missing_model_support():
    r = row()
    model = qc.fit(map(row, range(40)), map(label, range(40)))
    model["exact"].clear()
    result = qc.apply(r, model)
    assert result["candidate_status"] == "accepted"
    assert result["exact_probability"] is None and result["exact_support"] == 0
    assert result["ranked_point"] == [9, 15] and result["selected_point"] is None
    model["path"]["rescue"] = {"total": [0, 0], "detail": {}}
    result = qc.apply(r, model)
    assert result["candidate_status"] == "withheld" and result["parents"] == []
    assert result["candidate"]["path_probability"] is None
    assert qc.apply(r)["candidate_status"] == "proposed"


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("size,null_gain,intact_gain,margin,reason", [
    (192, 1, 12, None, "candidate"),
    (193, 1, 12, None, "hmm_cap"),
    (2, 1, 12, 6.01, "candidate"),
    (2, 1, 12, 6.0, "null_gain"),
    (2, 0, 12, None, "null_gain"),
    (2, 1, 11, None, "null_gain"),
])
def test_weak_null_search(monkeypatch, fixed, size, null_gain, intact_gain, margin, reason):
    monkeypatch.setenv("RECOMB_FIXED_BAND", "1" if fixed else "0")
    refs = {"a": b"C" * 260, "b": b"G" * 260}
    major, donor = ("a", 0), ("b", 0)
    winner = refs["b"][:12] + refs["a"][18:]
    placements = {(donor, major, 12, 18, "5p")}
    # Distinct template keys exercise the cap after ED banding and deduplication.
    templates = {winner: placements}
    for i in range(1, size):
        templates[bytes([i]) + winner[1:] + b"A"] = placements
    if margin is not None:
        templates[next(reversed(templates))] = {(major, donor, 12, 18, "3p")}
    fitted = []

    def distance(read, ref, mode=None):
        if mode == "HW":
            return 0 if ref == refs["a"] else 5
        return 2 if ref in templates else 2 + intact_gain

    def search(read, panel, key, ceiling, *, slack, min_arm):
        assert (slack, min_arm) == ((1, 12) if fixed else (2, 9))
        return templates, 2 + null_gain

    def score(read, qual, template, profile, cost):
        fitted.append(template)
        return 0.0 if template == winner else -(margin if margin is not None else 10)

    monkeypatch.setattr(aq, "_ed", distance)
    monkeypatch.setattr(joint, "_search", search)
    monkeypatch.setattr(aq.path, "_fit", score)
    monkeypatch.setattr(joint, "_alternative", lambda *args: None)
    audit = aq.assess(b"A" * 250, b"0" * 250, refs, row(), None, [])
    assert audit["fits_requested"] == size
    assert fitted == ([] if size > 192 else list(templates))
    assert audit["reason"] == reason
    assert audit["eligible"] == (reason == "candidate")
    assert audit.get("weak_null", False) == (reason == "candidate")


def weak_row(i=0):
    r = row(i)
    r["adaptive"].update(weak_null=True, null_gain=1, intact_gain=12, pair_margin=None)
    return r


@pytest.mark.parametrize("count,path_errors,point_errors,singletons,reason", [
    (59, 0, 0, 59, "path_support"),
    (80, 3, 0, 80, "path_probability"),
    (80, 0, 17, 80, "point_support_or_probability"),
    (80, 0, 0, 29, "point_support_or_probability"),
    (80, 0, 0, 80, "calibrated_singleton"),
])
def test_weak_null_calibration(count, path_errors, point_errors, singletons, reason):
    reports = [weak_row(i) for i in range(count)]
    truth = [label(i) for i in range(count)]
    for r in reports[singletons:]:
        r["adaptive"].update(ranges=[[9, 10, 15, 16]], formal_eligible=False)
    for target in truth[:path_errors]:
        target["parents"].reverse()
    for target in truth[:point_errors]:
        target["x"] += 1
    # Perfect ordinary examples must contribute to neither weak endpoint.
    ordinary = range(count, count + 80)
    model = qc.fit(reports + list(map(row, ordinary)), truth + list(map(label, ordinary)))
    result = qc.apply(weak_row(), model)
    assert result["path_support"] == count and result["exact_support"] == singletons
    assert result["candidate"]["weak_null"] is True
    assert result["reason"] == reason
    assert result["selected_point"] == ([9, 15] if reason == "calibrated_singleton" else None)
    accepted = reason in {"calibrated_singleton", "point_support_or_probability"}
    assert result["parents"] == (["a", "b"] if accepted else [])
    assert qc.apply(row(), model)["path_support"] == 80


def test_weak_null_fail_closed():
    ordinary_model = qc.fit(map(row, range(80)), map(label, range(80)))
    result = qc.apply(weak_row(), ordinary_model)
    assert result["parents"] == [] and result["path_support"] == result["exact_support"] == 0
    assert result["candidate"]["path_probability"] is None
    with pytest.raises(ValueError, match="incompatible"):
        qc.apply(weak_row(), dict(ordinary_model, version="adaptive-q/1"))
    r = weak_row()
    del r["adaptive"]["weak_null"]
    with pytest.raises(ValueError, match="null gain"):
        qc.apply(r, ordinary_model)
    r = weak_row()
    r["adaptive"]["ambiguous"] = True
    assert qc.fit([r], [label()])["path"] == {}
    assert qc.apply(r, ordinary_model)["candidate_status"] == "blocked"
