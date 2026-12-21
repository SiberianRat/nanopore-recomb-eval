import copy

import pytest

from recomb_eval import bp_local_donor as local


def scored(ident="a", risk="fragile", status="rescued"):
    base = dict(id=ident, source="cross", status=status, call="ambiguous",
                parents=["p", "m"], ranges=[[4, 4, 4, 4]], selected_point=None,
                ranked_point=[4, 4], path_probability=0.98, exact_probability=0.9)
    fallback = dict(base, status="withheld", source="original", call="original",
                    ranked_point=None, parents=[], ranges=[], path_probability=None,
                    exact_probability=None)
    return dict(id=ident, base=base, local=dict(risk=risk), fallback=fallback)


def truth(ident="a", parents=None):
    return dict(id=ident, parents=["p", "m"] if parents is None else parents, x=4, y=4)


@pytest.mark.parametrize("gap,risk", [(4, "crowded"), (5, "fragile")])
def test_substitution_and_quality(monkeypatch, gap, risk):
    parents = dict(p=b"ACGT", m=b"GGGGAAAA", d=b"ATGT", e=b"ATGT")
    seq = b"ACGTAAAA"
    monkeypatch.setattr(local.path, "_fit", lambda s, q, t, profile, cost:
                        0 if t == seq else -gap if t == b"ATGTAAAA" else -20)
    row = local.review(scored()["base"], "5p", seq, b"I!IIIIII", parents, None)
    assert row["risk"] == risk
    assert row["near_rivals"] == 1
    rival, = row["rivals"]
    assert rival["winner_span"] == rival["read_span"] == [1, 2]
    assert rival["minQ"] == 0 and rival["margin"] == gap
    assert rival["distance_to_winner"] == 1
    assert row["rival_log_support"] == -gap
    assert row["fragile_block"] == rival
    monkeypatch.setattr(local, "DISPLAY", 0)
    hidden = local.review(scored()["base"], "5p", seq, b"I!IIIIII", parents, None)
    assert hidden["truncated"] and hidden["rivals"] == []
    assert hidden["risk"] == risk and hidden["fragile_block"] == rival


def test_shifted_aliases_and_indel_window(monkeypatch):
    parents = dict(p=b"ACGTAA", d=b"ACGTAC", e=b"ACGTAG", m=b"TTTTAAAA")
    seq = b"ACGAAAA"  # one deletion from the proposed template
    monkeypatch.setattr(local.path, "_fit", lambda s, q, t, profile, cost: -float(cost))
    args = (scored()["base"], "5p", seq, b"I" * len(seq))
    audit = local.review(*args, parents, None)
    assert audit == local.review(*args, dict(reversed(list(parents.items()))), None)
    assert audit["risk"] == "equivalent"
    assert {a["parents"][0] for a in audit["winner_aliases"]} == {"p", "d", "e"}
    assert any(a["range"][1] > a["range"][0] for a in audit["winner_aliases"])
    assert audit["near_rivals"] == audit["distinct_rivals"]
    assert len(audit["rivals"]) == min(local.DISPLAY, audit["near_rivals"])
    align = local._alignment(b"ACT", b"ACGT")
    assert local._quality_window(align, b"I!I", 2, 3)["read_span"] == [2, 2]
    align = local._alignment(b"ACGT", b"ACT")
    assert local._quality_window(align, b"II!I", 2, 2)["minQ"] == 0


def test_cap_before_fit(monkeypatch):
    monkeypatch.setattr(local, "LIMIT", 0)
    monkeypatch.setattr(local.path, "_fit", lambda *args: pytest.fail("partial fit"))
    row = local.review(scored()["base"], "5p", b"ACGTAAAA", b"I" * 8,
                       dict(p=b"ACGT", d=b"ATGT", m=b"GGGGAAAA", z=b"ACGT"), None)
    assert row["risk"] == "incomplete" and "rivals" not in row
    assert {a["parents"][0] for a in row["winner_aliases"]} == {"p", "z"}
    assert row["distinct_rivals_at_least"] == 1


def test_aligned_training_and_ordered_exact():
    scores = [scored(str(i)) for i in range(3)]
    labels = [truth("0"), dict(truth("1"), x=3), truth("2", ["m", "p"])]
    model = local.fit([(scores, labels)])
    assert model["path"]["rescue/fragile"]["4"] == [3, 2]
    assert model["exact"]["rescue/fragile/single"]["4"] == [3, 1]
    result = local.apply(scores[0], model)
    assert 0 <= result["exact_probability"] <= result["path_probability"] < 1
    assert result["local_calibration"]["path"]["warning"] == "limited_support"
    for pairs in [ [(scores, labels[:-1])], [(scores, labels[::-1])],
                   [(scores, labels), (scores[:1], labels[:1])] ]:
        with pytest.raises(ValueError):
            local.fit(pairs)


@pytest.mark.parametrize("risk", sorted(local.AMBIGUOUS))
def test_engine_default_and_strict(risk):
    model = local.fit([])
    score = scored(risk=risk)
    before = copy.deepcopy(score)
    default = local.apply(score, model)
    assert all(default[k] == v for k, v in score["base"].items())
    assert default["local_flagged"] and not default["strict_demoted"]
    strict = local.apply(score, model, strict=True)
    assert strict["strict_demoted"]
    assert strict["reviewed_proposal"]["call"]["parents"] == ["p", "m"]
    assert all(strict[k] == v for k, v in score["fallback"].items())
    assert score == before
    existing = scored(status="existing", risk=risk)
    assert local.apply(existing, model, strict=True)["status"] == "existing"


def test_other_end_and_no_upgrades():
    model = local.fit([])
    for status in ("rescued", "withheld", "existing"):
        score = scored(status=status)
        score["local"] = local.review(score["base"], "3p", b"", b"", {}, None)
        assert score["local"]["risk"] == "unreviewed"
        result = local.apply(score, model, strict=True)
        assert all(result[k] == v for k, v in score["base"].items())


def test_score_join_rejects_mismatch_duplicate_and_trailing_input():
    job = ({"id": "a"}, b"A", b"I", None)
    for reports, jobs in [([{"id": "b"}], [job]), ([{"id": "a"}] * 2, [job] * 2),
                          ([{"id": "a"}], [job] * 2)]:
        with pytest.raises(ValueError):
            list(local._items(reports, jobs))


@pytest.mark.parametrize("seq,qual,flags,risk,reason", [
    (None, None, ["orientation"], "unreviewed", "scope_flags"),
    (None, None, None, "incomplete", "missing_scope_flags"),
    (None, b"", [], "incomplete", "read_sequence"),
    (b"ACGN", b"IIII", [], "incomplete", "read_sequence"),
    (b"ACGT", None, [], "incomplete", "read_quality"),
    (b"ACGT", b"II", [], "incomplete", "read_quality"),
    (b"ACGT", b"III\x00", [], "incomplete", "read_quality"),
])
def test_job_scope_and_missing_data(seq, qual, flags, risk, reason):
    job = ({"id": "a", "scope_flags": flags}, seq, qual, None)
    _, s, q, f = next(local._items([{"id": "a"}], [job]))
    base = scored()["base"]
    parents = dict(p=b"ACGT", m=b"GGGGAAAA")
    assert local.review(base, "5p", s, q, parents, None, f) == dict(risk=risk, reason=reason)
    assert local.review(base, "3p", s, q, parents, None, f)["reason"] == "other_end"


def gate_model(risk, path_counts, exact_counts):
    model = local.fit([])
    if path_counts:
        model["path"][f"rescue/{risk}"] = {"4": list(path_counts)}
    if exact_counts:
        model["exact"][f"rescue/{risk}/single"] = {"4": list(exact_counts)}
    return local.validate(model)


@pytest.mark.parametrize("risk", ["crowded", "fragile"])
@pytest.mark.parametrize("pc,ec,path_down,point_down", [
    (None, None, True, False),
    ((19, 19), (19, 19), True, False),
    ((20, 18), (20, 18), True, False),
    ((20, 20), None, False, True),
    ((20, 20), (19, 19), False, True),
    ((20, 20), (20, 10), False, True),
    ((20, 20), (20, 20), False, False),
])
def test_gate_decisions(risk, pc, ec, path_down, point_down):
    score = scored(risk=risk)
    base = score["base"]
    base["selected_point"] = list(base["ranked_point"])
    result = local.apply(score, gate_model(risk, pc, ec), gate=True)
    assert (result["path_demoted"], result["point_demoted"]) == (path_down, point_down)
    assert not result["strict_demoted"]
    if pc is None:
        assert "path:no_support" in result["local_warnings"]
    if ec is None:
        assert "exact:no_support" in result["local_warnings"]
    if path_down or point_down:
        assert result["reviewed_proposal"]["call"]["selected_point"] == [4, 4]
    else:
        assert result["reviewed_proposal"] is None
    if path_down:
        assert all(result[k] == v for k, v in score["fallback"].items())
    else:
        assert result["parents"] == base["parents"] and result["ranges"] == base["ranges"]
        assert result["ranked_point"] == base["ranked_point"]
        assert result["selected_point"] == (None if point_down else [4, 4])
        assert result["exact_probability"] <= result["path_probability"]
    assert base["selected_point"] == [4, 4]


@pytest.mark.parametrize("risk", sorted(local.HARD_GATE))
def test_gate_hard_flags_and_legacy(risk):
    model = local.fit([]) if risk == "incomplete" else gate_model(risk, (50, 50), (50, 50))
    score = scored(risk=risk)
    assert local.apply(score, model, gate=True)["path_demoted"]
    score["base"].update(status="promoted_point", selected_point=[4, 4])
    result = local.apply(score, model, gate=True)
    assert result["selected_point"] == [4, 4] and not result["path_demoted"]


@pytest.mark.parametrize("risk", sorted(local.REVIEWED - {"separated"}))
def test_supported_flagged_estimates_never_increase(risk):
    score = scored(risk=risk)
    result = local.apply(score, gate_model(risk, (100, 100), (100, 100)))
    assert result["path_probability"] == score["base"]["path_probability"]
    assert result["exact_probability"] == score["base"]["exact_probability"]


def test_gate_unflagged_and_no_point_promotion():
    model = local.fit([])
    for risk in ("unreviewed", "separated"):
        score = scored(risk=risk)
        assert local.apply(score, model, gate=True) == local.apply(score, model)
    score = scored(risk="crowded")
    result = local.apply(score, gate_model("crowded", (20, 20), None), gate=True)
    assert result["selected_point"] is None and not result["point_demoted"]
    with pytest.raises(ValueError, match="mutually exclusive"):
        local.apply(score, model, strict=True, gate=True)
    with pytest.raises(ValueError, match="incompatible"):
        local.validate(dict(model, version="local-donor/1"))
