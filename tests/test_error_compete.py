import random

import pytest

from recomb_eval import bp_error_compete as ec


def reference():
    rng = random.Random(142)
    return bytes(rng.choice(b"ACGT") for _ in range(250))


@pytest.mark.parametrize("step", [1, -1])
@pytest.mark.parametrize("snv", [False, True])
def test_gap_and_read_supported_variant(step, snv):
    major = reference()
    major_oriented = major[::step]
    gapped = major_oriented[:31] + major_oriented[39:]
    alt = b"A" if gapped[34:35] != b"A" else b"C"
    read = gapped[:34] + alt + gapped[35:] if snv else gapped
    candidates = ec._deletions(read, major_oriented, 8, 1)
    placement = (31, 8, 34, alt.decode()) if snv else (31, 8, None, None)
    assert placement in candidates[read]
    assert candidates == ec._deletions(read, major_oriented, 8, 1)


def test_equivalent_deletions_keep_all_starts():
    major = b"C" + b"A" * 15 + b"G" + reference()
    read = major[:3] + major[8:]
    rows = ec._deletions(read, major, 5, 0)[read]
    assert {s for s, d, j, _ in rows if d == 5 and j is None} == set(range(1, 12))


def test_localized_marker_quality():
    cross = reference()
    alt = b"T" if cross[12:13] != b"T" else b"G"
    gap = cross[:12] + alt + cross[13:]
    qual = bytearray(b"I" * len(cross))
    assert not ec._markers(cross, qual, cross, gap)["localized_low_q"]
    qual[12] = 42
    markers = ec._markers(cross, qual, cross, gap)
    assert markers["positions"] == [12] and markers["localized_low_q"]
    assert not ec._markers(cross, qual, cross, cross)["localized_low_q"]


def test_donor_comparison_uses_best_of_each_metric():
    delta = ec._lead(dict(ed=0, native=20, robust=10),
                     [dict(ed=3, native=17, robust=2), dict(ed=1, native=9, robust=9)])
    assert delta == dict(native=3, robust=1, saved=1)
    assert not ec._passes(delta, ec.L30, ec.L10)


def test_single_marker_veto(monkeypatch):
    old = dict(parents=["P", "M"])
    parents = dict(P=b"AA", R=b"CA", M=b"TG")
    ranked, rival = b"AG", b"CG"
    local = dict(risk="strong_rival", rivals=[
        dict(aliases=[dict(parents=["R", "M"], range=[1, 1, 1, 1])])])
    monkeypatch.setattr(ec, "_groups", lambda *args: ({ranked: {(1, 1)}}, "5p", ranked))
    monkeypatch.setattr(ec.dj, "_independent", lambda *args, **kwargs: [])
    fits = ec.Fits(rival, b"II", None)
    fits.cache.update({ranked: dict(ed=1, native=-20, robust=-10),
                       rival: dict(ed=0, native=0, robust=0)})
    audit = {}
    with pytest.raises(ec.path._Incomplete, match="insufficient_edit_support"):
        ec._donor(old, local, parents, {}, fits, audit)
    assert audit["versus_ranked"]["saved"] == 1


@pytest.mark.parametrize("count", [3, 512, 513])
def test_donor_requires_two_ed_against_reoptimized_parent(monkeypatch, count):
    old = dict(parents=["P", "M"])
    parents = dict(P=b"TT", R=b"CA", M=b"TG")
    ranked, rival, active = b"TTG", b"CG", b"TG"
    local = dict(risk="strong_rival", rivals=[
        dict(aliases=[dict(parents=["R", "M"], range=[1, 1, 1, 1])])])
    # Distinct stand-ins for additional independent placements at the budget boundary.
    extra = [i.to_bytes(4, "big") for i in range(count - 3)]
    independent = [(s, 1, (1, 1)) for s in [active, *extra]]
    monkeypatch.setattr(ec, "_groups", lambda *args: ({ranked: {(2, 1)}}, "5p", ranked))
    monkeypatch.setattr(ec.dj, "_independent", lambda *args, **kwargs: independent)
    fits = ec.Fits(rival, b"II", None)
    fits.cache[ranked] = dict(ed=2, native=-20, robust=-15)
    fits.cache[rival] = dict(ed=0, native=0, robust=0)
    for t, _, _ in independent:
        fits.cache[t] = dict(ed=1, native=-12, robust=-8)
    audit = {}
    reason = "donor_hmm_budget" if count > 512 else "insufficient_edit_support"
    with pytest.raises(ec.path._Incomplete, match=reason):
        ec._donor(old, local, parents, {}, fits, audit)
    assert audit["template_count"] == count
    assert audit["template_budget"] == 512
    assert audit["versus_ranked"]["saved"] == 2
    if count <= 512:
        assert audit["versus_same_donor"]["saved"] == 1
        assert ec._passes(audit["versus_same_donor"], ec.L30, ec.L10)
    else:
        assert "versus_same_donor" not in audit


def test_full_span_width_guard(monkeypatch):
    old = dict(ranges=[[11, 11, 11, 11]])
    parents = dict(A=b"A" * 250, B=b"C" * 250)
    monkeypatch.setattr(ec.path, "_span", lambda *args: [10, 12, 10, 12])
    with pytest.raises(ec.path._Incomplete, match="width_or_gap"):
        ec._placement(old, parents, {}, ("A", "B"), (10, 10), "5p",
                      parents["A"][:10] + parents["B"][10:])


def test_alias_guard():
    left, right = b"A" * 250, b"C" * 250
    parents = dict(A=left, B=right, C=left)
    old = dict(ranges=[[10, 10, 10, 10]])
    with pytest.raises(ec.path._Incomplete, match="panel_alias"):
        ec._placement(old, parents, {n: [s] for n, s in parents.items()},
                      ("A", "B"), (10, 10), "5p", left[:10] + right[10:])


def test_ranked_only_move_and_probability_invalidation():
    old = dict(parents=["P", "M"], selected_point=None, exact_probability=.6,
               path_probability=.9, call="ambiguous")
    row = ec._placed(old, ("R", "M"), [2, 3, 9, 10], [2, 9], False)
    assert row["selected_point"] is None
    assert row["path_probability"] is row["exact_probability"] is None
    assert row["status"] == "donor_reassigned"
    assert old["exact_probability"] == .6


def test_exclusive_end_and_ordered_ids():
    assert ec._side((24, 230), reference()) is None
    assert ec._side((120, 230), reference()) == "3p"
    with pytest.raises(ValueError):
        list(ec._items([dict(id="a")], [(dict(id="b"), b"A", b"I", None)]))


def test_g_run_hypothesis_without_alignment_mismatch(monkeypatch):
    major = reference()[:28] + b"G" * 16 + reference()[44:]
    gapped = major[:31] + major[39:]
    candidate = gapped[:32] + b"A" + gapped[33:]
    read = candidate[:33] + b"G" + candidate[33:]
    # The generator must recover this hypothesis even with no X columns.
    monkeypatch.setattr(ec, "_columns", lambda *args: iter(()))
    variants = ec._deletions(read, major, 8, 2)
    assert (31, 8, 32, "A") in variants[candidate]
    monkeypatch.setattr(ec, "MAX_VARIANT_TRIALS", 2)
    with pytest.raises(ec.path._Incomplete, match="gap_variant_budget"):
        ec._deletions(read, major, 8, 2)


@pytest.mark.parametrize("nested", ["base", "fallback"])
def test_nested_ids_checked_before_dispatch(nested):
    score = dict(id="a", base=dict(id="a"), fallback=dict(id="a"))
    score[nested] = dict(id="b")
    with pytest.raises(ValueError, match="nested ID"):
        list(ec._items([score], [(dict(id="a"), b"A", b"I", None)]))


@pytest.mark.parametrize("count", [1, 2])
def test_withdrawal_requires_one_distinct_cross(monkeypatch, count):
    major = reference()
    control = major[:20] + major[26:]
    crosses = [base + control[1:] for base in (b"A", b"T", b"C")
               if base != control[:1]][:count]
    parents = dict(P=major, M=major)
    call = dict(parents=["P", "M"], source="cross")
    groups = {t: {(20, 26)} for t in crosses}
    monkeypatch.setattr(ec, "_groups", lambda *args: (groups, "5p", crosses[0]))
    monkeypatch.setattr(ec, "_deletions", lambda *args, **kwargs: {
        control: {(20, 6, None, None)}})
    fits = ec.Fits(control, b"I" * len(control), None)
    fits.cache[control] = dict(native=0, robust=0, ed=0)
    for t in crosses:
        fits.cache[t] = dict(native=-5, robust=-5, ed=1)
    audit = {}
    result = ec._gap(call, parents, fits, audit)
    assert len(audit["comparisons"]) == count
    assert all(c["controls"][0]["outcome"] == "decisive" for c in audit["comparisons"])
    if count == 1:
        assert result["status"] == result["source"] == "uncertain"
        assert result["parents"] == []
    else:
        assert result is call
        assert audit["reason"] == "multiple_cross_templates_retained"


@pytest.mark.parametrize("qualities,native,robust,saved,upper,checked,outcome", [
    ([3], -2, -3, -1, -2, True, "ambiguous_low_q"),
    ([6], -2, -ec.L30, -1, -3, True, "retain_cross"),
    ([7], -2, -3, -1, -2, False, "retain_cross"),
    ([3, 4], -2, -3, -1, -2, False, "retain_cross"),
    ([3], -2, -3.5, -1, -2, False, "retain_cross"),
    ([3], -2, 3, -1, -2, False, "retain_cross"),
    ([3], -2.5, -3, -1, -2, False, "retain_cross"),
    ([3], -2, -3, -2, -2, False, "retain_cross"),
    ([3], -2, -2, -1, -3, False, "ambiguous_low_q"),
    ([3], 3, 3, 1, -3, False, "decisive"),
])
def test_gap_quality_floor_sensitivity(monkeypatch, qualities, native, robust, saved,
                                       upper, checked, outcome):
    major = reference()
    control = major[:20] + major[26:]
    # Use 3p to exercise conversion back to read order for both extra fits.
    site = len(control) - 12
    other = bytes([next(b for b in b"ACGT" if b != control[site])])
    cross = control[:site] + other + control[site + 1:]
    qual = bytearray(b"I" * len(cross))
    for offset, value in enumerate(qualities):
        qual[site + offset] = 33 + value
    fits = ec.Fits(cross, bytes(qual), None)
    fits.cache[cross] = dict(native=0, robust=0, ed=2)
    fits.cache[control] = dict(native=native, robust=robust, ed=2 - saved)
    parents = dict(P=major, M=major)
    groups = {cross: {(20, 26)}}
    monkeypatch.setattr(ec, "_groups", lambda *args: (groups, "3p", cross))
    monkeypatch.setattr(ec, "_deletions", lambda *args, **kwargs: {
        control[::-1]: {(20, 6, None, None)}})
    monkeypatch.setattr(ec, "_markers", lambda *args: dict(
        localized_low_q=True, qualities=qualities,
        positions=[len(cross) - 1 - site - i for i in range(len(qualities))]))
    scored = []

    def fit(seq, q, t, profile, ed):
        assert seq == cross
        assert q == bytes(min(51, b) for b in qual)
        assert ed == fits.cache[t]["ed"]
        scored.append(t)
        return upper if t == control else 0

    monkeypatch.setattr(ec.path, "_fit", fit)
    audit = {}
    result = ec._gap(dict(parents=["P", "M"], source="cross"), parents, fits, audit)
    row = audit["comparisons"][0]["controls"][0]
    assert row["outcome"] == outcome
    assert result["source"] == ("cross" if outcome == "retain_cross" else "uncertain")
    if checked:
        assert scored == [cross, control]
        assert row["upper_only"] == dict(cross=0, control=upper, delta=upper,
                                         close=outcome == "ambiguous_low_q")
    else:
        assert not scored and "upper_only" not in row


def test_upper_only_nonfinite_fit_fails_closed(monkeypatch):
    fits = ec.Fits(b"AG", bytes([36, 73]), None)
    fits.cache[b"AC"] = dict(ed=1, native=-1, robust=-2)
    monkeypatch.setattr(ec.path, "_fit", lambda *args: float("nan"))
    with pytest.raises(ec.path._Incomplete, match="nonfinite_upper_fit"):
        fits.upper_score(b"AC")
    assert not fits.upper_cache


def review_item(monkeypatch):
    ref = reference()
    parents = dict(P=ref, M=ref)
    base = dict(id="r", parents=["P", "M"], call="ambiguous", source="cross",
                status="existing", ranked_point=[20, 26], selected_point=None,
                ranges=[[20, 20, 26, 26]], path_probability=.8, exact_probability=.4)
    score = dict(id="r", base=base, fallback=dict(base), local=dict(risk="separated"))
    monkeypatch.setattr(ec, "STATE", (parents, {}, {}, object()))
    monkeypatch.setattr(ec.ld, "apply", lambda score, model: score["base"])
    return score, dict(id="r", scope_flags=[]), ref, b"I" * len(ref)


def test_missing_rank_is_distinct(monkeypatch):
    item = review_item(monkeypatch)
    item[0]["base"]["ranked_point"] = None
    result = ec._review(item)
    assert result["audit"]["eligibility"]["reason"] == "missing_rank"
    assert result["joint"] == result["old"]


@pytest.mark.parametrize("reason", ["intact_alternative", "single_parent_gap",
                                    "identical_pair_alternative", "donor_hmm_budget"])
def test_donor_veto_dispatch(monkeypatch, reason):
    item = review_item(monkeypatch)
    visited = []
    def donor(*args):
        raise ec.path._Incomplete(reason)
    def gap(old, parents, fits, audit):
        visited.append("gap")
        audit["reason"] = "retain_cross"
        return old
    def joint(old, *args):
        visited.append("joint")
        return old
    monkeypatch.setattr(ec, "_donor", donor)
    monkeypatch.setattr(ec, "_gap", gap)
    monkeypatch.setattr(ec, "_joint", joint)
    result = ec._review(item)
    assert result["audit"]["donor"]["reason"] == reason
    assert visited == ([] if reason == "donor_hmm_budget" else ["gap", "joint"])


@pytest.mark.parametrize("failure", ["budget", "error", "skipped"])
def test_unchecked_swap_stays_out_of_later_calls(monkeypatch, failure):
    item = review_item(monkeypatch)
    monkeypatch.setattr(ec, "_donor", lambda old, *args: dict(
        old, parents=["R", "M"], status="donor_reassigned"))
    def gap(old, parents, fits, audit):
        if failure == "budget":
            raise ec.path._Incomplete("gap_variant_budget")
        if failure == "error":
            raise ValueError("invalid fit")
        audit["reason"] = "incomplete"
        return old
    monkeypatch.setattr(ec, "_gap", gap)
    result = ec._review(item)
    assert result["donor"]["parents"] == ["R", "M"]
    assert result["gap"] == result["joint"] == result["old"]
    assert result["audit"]["stopped_at"] == "gap"


@pytest.mark.parametrize("junction,saved,local_risk,expected", [
    (True, 1, "separated", "insufficient_coordinate_gain"),
    (True, 2, "separated", "promoted_point"),
    (False, 1, "separated", "promoted_point"),
    (False, 1, "strong_rival", "coordinates_revised"),
    (False, 1, "incomplete", "local_recheck_incomplete"),
])
def test_ranked_move_guards(monkeypatch, junction, saved, local_risk, expected):
    major = reference()
    left = b"T" * len(major)
    parents = dict(P=left, M=major)
    refs = dict(P=[left[:20], left[20:]], M=[major[:26], major[26:]]) if junction else {
        "P": [left], "M": [major]}
    old = dict(parents=["P", "M"], ranges=[[20, 20, 26, 26]], ranked_point=[20, 26],
               selected_point=None, status="existing", exact_probability=.5)
    ranked = left[:20] + major[26:]
    winner = left[:19] + major[27:]
    fits = ec.Fits(winner, b"I" * len(winner), None)
    fits.cache.update({ranked: dict(native=-12, robust=-10, ed=saved),
                       winner: dict(native=0, robust=0, ed=0)})
    monkeypatch.setattr(ec, "_groups", lambda *args: ({ranked: {(20, 26)}}, "5p", ranked))
    monkeypatch.setattr(ec.dj, "_independent", lambda *args, **kw: [(winner, 0, (19, 27))])
    monkeypatch.setattr(ec, "_placement", lambda *args: ([19, 19, 27, 27], [19, 27]))
    checked = []
    def review(candidate, *args):
        checked.append(candidate["selected_point"])
        return dict(risk=local_risk)
    def gap(candidate, parents, fits, audit):
        assert candidate["selected_point"] is None
        audit["reason"] = "retain_cross"
        return dict(candidate, source="cross")
    monkeypatch.setattr(ec, "_local_check", review)
    monkeypatch.setattr(ec, "_gap", gap)
    audit = {}
    args = old, dict(risk="separated"), parents, refs, fits, audit
    if expected in {"insufficient_coordinate_gain", "local_recheck_incomplete"}:
        with pytest.raises(ec.path._Incomplete, match=expected):
            ec._joint(*args)
    else:
        result = ec._joint(*args)
        assert result["status"] == expected
        assert result["selected_point"] == ([19, 27] if expected == "promoted_point" else None)
    assert checked == ([] if expected == "insufficient_coordinate_gain" else [None])
    assert audit["required_ed_saved"] == (2 if junction else 1)
    assert audit["template_count"] == 2
    assert audit["template_budget"] == 512
    assert old["selected_point"] is None
