import random
from math import log
from unittest.mock import patch

import pytest

from recomb_eval import bp_donor_joint as dj
from recomb_eval import bp_evidence_cli as cli


def dna(seed, n):
    rng = random.Random(seed)
    return bytes(rng.choice(b"ACGT") for _ in range(n))


def alter(s, i):
    return s[:i] + bytes([next(c for c in b"ACGT" if c != s[i])]) + s[i + 1:]


@pytest.mark.parametrize("end", ["5p", "3p"])
def test_neutral_distant_alias(end):
    m = dna(2, 320)
    d = alter(alter(alter(m, 4), 17), 67)
    other = alter(d, 77)
    step = 1 if end == "5p" else -1
    panel = {n: t[::step] for n, t in {"d": d, "m": m, "e": other}.items()}
    pair = ("d", "m")[::step]
    old = (d[:80] + m[80:])[::step]
    reverse = {n: t[::-1] for n, t in panel.items()}
    scores = dj._Scores(old, b"I" * len(old), None, [(0., 0, old)])
    audit = {}
    with patch.object(dj.path, "_fit", side_effect=lambda s, q, t, p, ed: -float(ed)):
        dj._donors(old, panel, pair, end, (0., 0, old), scores, reverse, False, audit)
    assert audit["conflict"]
    assert any({tuple(a["parents"]) for a in r["paths"]} >=
               {pair, ("e", "m")[::step]} for r in audit["alternatives"])
    for r in audit["alternatives"]:
        for a in r["paths"]:
            assert a["parents"][0] != a["parents"][1]
            x, hi, y, last = a["range"]
            assert hi - x == last - y


def test_single_parent_alias_is_not_second_cross():
    m = dna(3, 320)
    d = alter(m, 5)
    parents = {"d": d, "m": m}
    winner = (0., 0, d)
    scores = dj._Scores(d, b"I" * len(d), None, [winner])
    with patch.object(dj.path, "_aliases", return_value=[
            dict(parents=["d", "m"], range=[11, 14, 11, 14]),
            dict(parents=["d", "d"], range=[1, 10, 1, 10])]):
        audit = {}
        dj._donors(d, parents, ("d", "m"), "5p", winner, scores,
                   {n: t[::-1] for n, t in parents.items()}, False, audit)
    assert not audit["conflict"]
    assert audit["scored"] == 0


@pytest.mark.parametrize("end", ["5p", "3p"])
def test_independent_noisy_split(end):
    m, d = dna(8, 320), dna(11, 325)
    true = d[:63] + m[49:]
    step = 1 if end == "5p" else -1
    seq = alter(true, 141)[::step]
    parents = {"m": m[::step], "d": d[::step]}
    pair = ("d", "m")[::step]
    candidates = dj._independent(seq, parents, pair, end, 7)
    t, ed, (x, y) = next(r for r in candidates if r[0] == true[::step])
    assert ed == 1
    assert parents[pair[0]][:x] + parents[pair[1]][y:] == t


def test_coupled_guards_full_span_and_competitor():
    m, d = dna(8, 320), dna(11, 325)
    # Force at least two equivalent cuts on the new diagonal.
    d = d[:63] + m[49:54] + d[68:]
    seq = alter(d[:63] + m[49:], 155)
    parents = {"m": m, "d": d}
    pair = ("d", "m")
    refs = {n: [s] for n, s in parents.items()}
    old = d[:52] + m[52:]
    old_ed = dj.path._ed(seq, old)
    ranked = [(-100., old_ed, old)]
    scores = dj._Scores(seq, b"-" * len(seq), None, ranked)
    final = dict(parents=list(pair), ranges=[[52, 52, 52, 52]])
    args = (seq, scores.qual, parents, refs, final, None, {}, "5p", ranked, scores,
            {n: t[::-1] for n, t in parents.items()})
    new = d[:63] + m[49:]
    candidates = [(new, 1, (63, 49))]
    with patch.object(dj, "_independent", return_value=candidates), \
            patch.object(dj.path, "_fit", return_value=-1.):
        assert dj._couple(*args, {}) == (final, "width_guard")
        with patch.object(dj.joint, "_alternative", return_value="single_parent_gap"):
            assert dj._couple(*args, {}) == (final, "panel_alternative")
        with patch.object(dj, "COUPLED_FITS", 0):
            with pytest.raises(dj.path._Incomplete, match="coupled_hmm_budget"):
                dj._couple(*args, {})


def test_credible_old_template_blocks_move():
    m, d = dna(8, 320), dna(11, 325)
    new = d[:40] + m[33:]
    parents = {"d": d, "m": m}
    final = dict(parents=["d", "m"], ranges=[[38, 38, 33, 33]])
    ranked = [(-log(2), 2, d[:38] + m[33:]), (-100., 5, d[:35] + m[33:])]
    scores = dj._Scores(new, b"-" * len(new), None, ranked)
    with patch.object(dj, "_independent", return_value=[(new, 0, (40, 33))]), \
            patch.object(dj.path, "_fit", return_value=0.):
        result, reason = dj._couple(new, scores.qual, parents, {}, final, None, {}, "5p",
                                    ranked, scores, {}, {})
    assert result is final
    assert reason == "active_fit_guard"


@pytest.mark.parametrize("mode", ["donor", "coupled"])
def test_cli_inherits_validation(mode, tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["--manifest", "m", "--fastq", "q", "--out-dir", str(tmp_path / "o"),
                  "--oriented-core", "--path-review", mode, "--no-offset"])
    assert "requires offset review and direct predictions" in capsys.readouterr().err


def test_synchronized_membership():
    spans = [[2, 4, 8, 10]]
    assert dj.point_in_ranges([3, 9], spans)
    assert not dj.point_in_ranges([3, 8], spans)


@pytest.mark.parametrize("leading_delta,other_delta", [(-1, 0), (5, -1), (5, 1)])
@pytest.mark.parametrize("new_ed,new_ll,reason", [
    (2, -1., "active_ed_guard"),
    (1, -5., "active_fit_guard"),
])
def test_neutral_gate_checks_every_active_length(leading_delta, other_delta,
                                                  new_ed, new_ll, reason):
    m, d = dna(6, 320), dna(7, 320)
    parents = {"d": d, "m": m}
    new = d[:40] + m[32:]
    ranked = [(-10., 5, d[:40] + m[40 - leading_delta:]),
              (-11., 4, d[:40] + m[40 - other_delta:])]
    qual = b"-" * len(new)
    scores = dj._Scores(new, qual, None, ranked)
    final = dict(parents=["d", "m"])
    audit = {}
    with patch.object(dj, "_independent", return_value=[(new, new_ed, (40, 32))]), \
            patch.object(dj.path, "_fit", return_value=new_ll):
        result, why = dj._couple(new, qual, parents, {}, final, None, {}, "5p",
                                 ranked, scores, {}, audit)
    assert result is final
    assert why == reason
    assert audit["required_gain"] == log(1000)


@pytest.mark.parametrize("end", ["5p", "3p"])
def test_same_pair_recovers_best_plus_two_alias(end):
    step = 1 if end == "5p" else -1
    m = b"A" * 320
    d = b"C" * 100 + b"G" * 220
    parents = {n: t[::step] for n, t in {"d": d, "e": alter(d, 99), "m": m}.items()}
    pair = ("d", "m")[::step]
    seq = (d[:30] + m[25:])[::step]
    target = (d[:30] + m[27:])[::step]
    old = (d[:30] + m[21:])[::step]
    winner = (-10., 4, old)
    usual = dj._independent(seq, parents, pair, end, 4)
    assert target not in {t for t, _, _ in usual}
    reverse = {n: t[::-1] for n, t in parents.items()}
    scores = dj._Scores(seq, b"-" * len(seq), None, [winner])

    def fit(read, qual, template, profile, ed):
        return 0. if template == target else -30.

    with patch.object(dj.joint, "_search", return_value=({}, 0)), \
            patch.object(dj.path, "_fit", side_effect=fit):
        original = {}
        dj._donors(seq, parents, pair, end, winner, scores, reverse, True, original)
        assert not original["conflict"]
        audit = {}
        dj._donors(seq, parents, pair, end, winner, scores, reverse, True, audit,
                   supplement=True)
    assert audit["conflict"]
    row, = audit["alternatives"]
    assert (row["ed"], row["ll_delta"]) == (2, 10.)
    paths = {tuple(a["parents"]) for a in row["paths"]}
    assert {pair, ("e", "m")[::step]} <= paths
    for a in row["paths"]:
        p, q = (parents[n] for n in a["parents"])
        lo, hi, y, _ = a["range"]
        assert all(p[:x] + q[y + x - lo:] == target for x in range(lo, hi + 1))


@pytest.mark.parametrize("status,enabled", [
    ("gapped_single_rival", True), ("candidate_limit", True),
    ("alternative_donors", False), ("insufficient_gain", False),
])
def test_only_named_offset_fallbacks_supplement(status, enabled):
    m = dna(3, 320)
    parents = {"d": alter(m, 4), "m": m}
    final = dict(source="cross", parents=["d", "m"], ranges=[[20, 20, 20, 20]],
                 path_review=dict(path_status="unique", baseline=dict(
                     joint=dict(baseline=dict(offset_status=status)))))
    with patch.object(dj.path, "_rank", return_value=[(-1., 2, m)]), \
            patch.object(dj.joint, "_search", return_value=({}, 2)), \
            patch.object(dj, "_independent", return_value=[]) as supplemental:
        dj.assess(m, b"I" * len(m), parents, {}, final, None, "donor", {})
    assert supplemental.call_count == int(enabled)
    if enabled:
        assert supplemental.call_args.kwargs == dict(slack=2, max_drift=2)


@pytest.mark.parametrize("cap,expected", [(6, 3), (5, 2), (1, 0)])
def test_alias_output_budget_retains_ranked_whole_templates(cap, expected):
    m = b"A" * 320
    parents = {"d": alter(m, 2), "e": alter(m, 5), "m": m}
    final = dict(source="cross", parents=["d", "m"], ranges=[[20, 20, 20, 20]],
                 path_review=dict(path_status="unique"))
    templates = [alter(m, i) for i in (2, 5, 8)]
    # Assign the best likelihood to the last template in byte order.
    ordered = sorted(templates, reverse=True)
    likelihood = {t: -float(i) for i, t in enumerate(ordered)}
    aliases = [dict(parents=[n, "m"], range=[12, 13, 12, 13]) for n in ("e", "d")]
    with patch.object(dj, "MAX_ALIAS_ROWS", cap), \
            patch.object(dj, "_neutral", return_value=templates), \
            patch.object(dj.path, "_rank", return_value=[(-2., 0, m)]), \
            patch.object(dj.path, "_aliases", return_value=aliases), \
            patch.object(dj.path, "_fit", side_effect=lambda s, q, t, p, ed: likelihood[t]), \
            patch.object(dj, "_couple") as coupled:
        result = dj.assess(m, b"I" * len(m), parents, {}, final, None, "coupled", {})
    coupled.assert_not_called()
    audit = result["donor_joint"]
    assert audit["tested"] and audit["conflict"]
    assert audit["total_alternatives"] == 3
    assert audit["retained_alias_rows"] == 2 * expected
    assert [r["ll"] for r in audit["alternatives"]] == [
        likelihood[t] for t in ordered[:expected]]
    for r in audit["alternatives"]:
        assert r["paths"] == sorted(aliases, key=lambda a: a["parents"])
    assert audit["incomplete"] == (expected < 3)
    assert audit["reason"] == ("donor_alias_output_budget" if expected < 3
                               else "donor_competition")
    assert result["ranges"] == final["ranges"]


def test_alias_fit_cap_precedes_output_ranking():
    m = b"A" * 320
    parents = {"d": alter(m, 2), "e": alter(m, 5), "m": m}
    winner = (-2., 0, m)
    scores = dj._Scores(m, b"I" * len(m), None, [winner])
    aliases = [dict(parents=[n, "m"], range=[12, 13, 12, 13]) for n in ("e", "d")]
    with patch.object(dj, "ALIAS_FITS", 1), \
            patch.object(dj, "_neutral", return_value=[parents["d"], parents["e"]]), \
            patch.object(dj.path, "_aliases", return_value=aliases), \
            patch.object(dj.path, "_fit") as fit:
        with pytest.raises(dj.path._Incomplete, match="donor_hmm_budget"):
            dj._donors(m, parents, ("d", "m"), "5p", winner, scores, {}, False, {})
    fit.assert_not_called()
