from copy import deepcopy
from itertools import product
from math import log

import pytest

from recomb_eval import bp_evidence_cli as cli
from recomb_eval import bp_path_review as pr


def test_exact_aliases_match_exhaustive_positive_arm_cuts():
    panel = {"A": b"ACACA", "B": b"CACAC", "C": b"ACACT"}
    reverse = {n: s[::-1] for n, s in panel.items()}
    for template in (b"ACAC", b"ACACT", b"CAT", b"A"):
        expected = {(a, b, x, y) for a, b in product(panel, repeat=2)
                    for x in range(1, len(panel[a]) + 1)
                    for y in range(len(panel[b]))
                    if panel[a][:x] + panel[b][y:] == template}
        observed = set()
        for path in pr._aliases(template, panel, reverse):
            a, b, c, d = path["range"]
            assert b - a == d - c
            observed.update((*path["parents"], x, c + x - a) for x in range(a, b + 1))
        assert observed == expected


def test_one_edit_donor_alias_kept_separate(monkeypatch):
    panel = {"A": b"ACGT" + b"T"*180, "B": b"G"*185,
             "C": b"ATGT" + b"C"*180, "D": b"ATGT" + b"A"*180}
    winner = panel["A"][:4] + panel["B"][5:]
    monkeypatch.setattr(pr, "_fit", lambda *args, **kwargs: -log(2))
    audit = pr._near(winner, b"I"*len(winner), panel,
                     {n: s[::-1] for n, s in panel.items()}, ["A", "B"], "5p",
                     (0, 0, winner), object(), {(4, 5)})
    assert audit["sensitive"]
    assert len(audit["best"]["paths"]) >= 2
    assert audit["best"]["ed"] == 1
    assert audit["best"] in audit["alternatives"]
    assert all(r["ll_delta"] >= -log(1000) for r in audit["alternatives"])


@pytest.mark.parametrize("ref,read", [
    (b"ACGTGCA", b"ACGAAATGCA"),
    (b"ACGAAATGCA", b"ACGTGCA"),
    (b"ACGTTTGCA", b"ACGAGCA"),
])
def test_mixed_windows_reconstruct_read(ref, read):
    assert any(ref[:b] + read[a:c] + ref[d:] == read
               for a, c, b, d in pr._windows(read, ref))


def test_distributed_balanced_errors_cannot_form_one_mixed_event():
    ref = b"ACTG"*65
    seq = b"GGG" + ref[0:190] + ref[193:]
    assert len(seq) == len(ref)
    assert all(ref[:b] + seq[a:c] + ref[d:] != seq
               for a, c, b, d in pr._windows(seq, ref))


def test_local_span_guards_both_axes_and_gaps():
    ranges = [[2, 4, 10, 12], [6, 8, 13, 15]]
    assert pr._safe_span([3, 4, 11, 12], ranges[0], ranges)
    assert not pr._safe_span([4, 6, 12, 14], ranges[0], ranges)
    assert not pr._safe_span([3, 4, 15, 16], ranges[0], ranges)
    assert not pr._safe_span([2, 4, 10, 12], [3, 3, 11, 11], ranges)


def test_translated_full_interval_preserves_cardinality():
    ranges = [[2, 4, 10, 12]]
    points = {(2, 10), (3, 11), (4, 12)}
    assert pr._replacement_ok([5, 7, 9, 11], points, ranges)
    assert not pr._replacement_ok([5, 8, 9, 12], points, ranges)
    assert not pr._replacement_ok([5, 7, 9, 11], points, ranges + [[8, 8, 14, 14]])


def test_translation_checks_both_projections_with_retained_points():
    old = {(2, 10), (3, 11)}
    retained = {(4, 12), (5, 13)}
    assert pr._translation_ok([5, 6, 13, 14], old, retained)
    assert not pr._translation_ok([8, 9, 13, 14], old, retained)
    assert not pr._translation_ok([5, 6, 16, 17], old, retained)
    # Retained cuts already cover both old x values. One extra x grows
    # cardinality even though the projected envelope is unchanged.
    assert not pr._translation_ok([3, 4, 12, 13], old,
                                  {(2, 12), (3, 13), (5, 14)})
    # Moving into a pre-existing internal hole would join separate runs.
    assert not pr._translation_ok([4, 5, 12, 13], old, {(6, 14)})


@pytest.mark.parametrize("size,demote", [(3, True), (4, False), (8, False)])
@pytest.mark.parametrize("deletion", [False, True])
def test_mixed_net_event_size_at_zero_residual(monkeypatch, size, demote, deletion):
    intact = b"A"*30 + b"G"*30
    edited = intact[:30] + b"C"*size + intact[30:]
    ref, seq = (edited, intact) if deletion else (intact, edited)
    monkeypatch.setattr(pr, "_fit", lambda *args, **kwargs: 0.0)
    row = pr._mixed(seq, b"I"*len(seq), {"P": ref}, {}, None, (-100, 4, "raw"), None)
    assert row["reason"] == "competitive"
    assert row["residual_drift"] == 0
    assert row["net_event_size"] == size
    assert row["competitive_long_event"] == (size > 3)
    assert row["demote"] is demote


def test_raw_small_cut_with_one_edit_gain(monkeypatch):
    p, q = b"A"*180, b"C"*180
    old = p[:20] + q[20:]
    seq = p[:21] + q[20:]
    panel = {"P": p, "Q": q}
    pair = ["P", "Q"]
    span = [20, 20, 20, 20]
    aliases = {old: [dict(parents=pair, range=span)],
               seq: [dict(parents=pair, range=[21, 21, 20, 20])]}
    monkeypatch.setattr(pr, "_small_cuts", lambda *args: [(seq, 21, 20)])
    monkeypatch.setattr(pr, "_fit", lambda *args: -1.0)
    monkeypatch.setattr(pr, "_sites", lambda *args: [])
    monkeypatch.setattr(pr, "_native_soft", lambda *args: dict(
        passes=args[-1] == 0, eligible=False, strong_against=False))
    move = pr._local(seq, b"+"*len(seq), panel, {k: [v] for k, v in panel.items()},
                     pair, "5p", {old: {(20, 20)}}, [(-5, 1, old)], None,
                     dict(ranges=[span]), aliases, (-5, 1, "raw"))
    assert move["method"] == "raw_small"
    assert move["ed"] == 0 and move["ranges"] == [[21, 21, 20, 20]]


def test_partial_large_insertion_is_rejected():
    ref = b"A"*30 + b"G"*30
    read = ref[:30] + b"C"*14 + ref[30:]
    # A 12-base substring would pass even the tighter residual gate.
    assert list(pr._windows(read, ref)) == []


def test_terminal_nonunique_keeps_ranked_point(monkeypatch):
    from recomb_eval import bp_terminal

    row = dict(decision=dict(path_status="ambiguous"))
    for name, value in dict(_path_review="aliases", _refs={}, _parents={},
                            _structure_only=True, _counter_refs=None,
                            _terminal_profile=object(), _arm_blocks=False).items():
        monkeypatch.setattr(cli, name, value, raising=False)
    monkeypatch.setattr(cli, "_evaluate", lambda *args: row)
    monkeypatch.setattr(bp_terminal, "assess", lambda *args: dict(
        status="switch_supported", selected_point=[3, 7], confirmed_point=[3, 7]))
    term = cli._process(((None, b"A", b"I", None), None))["terminal"]
    assert term["ranked_point"] == [3, 7]
    assert term["status"] == "inconclusive"
    assert "selected_point" not in term and "confirmed_point" not in term


def test_internal_ambiguous_path_preserves_ranked_hypothesis():
    p, q = b"A"*240, b"C"*240
    parents = {"P": p, "Q": q, "copy": p}
    final = dict(source="cross", parents=["P", "Q"], ranges=[[120, 120, 120, 120]])
    original = deepcopy(final)
    row = pr.review(p[:120]+q[120:], b"I"*240, parents,
                    {n: [s] for n, s in parents.items()}, final, object(), "aliases")
    assert final == original
    assert row["parents"] == final["parents"]
    assert row["path_review"]["path_status"] == "ambiguous"
    assert row["path_review"]["confirmed_parents"] == []


@pytest.mark.parametrize("extra", [["--no-offset"], ["--predictions", "cached"]])
def test_cli_path_requires_direct_offset(tmp_path, extra, capsys):
    with pytest.raises(SystemExit):
        cli.main(["--manifest", "m", "--fastq", "q", "--out-dir", str(tmp_path/"new"),
                  "--oriented-core", "--path-review", "mixed", *extra])
    assert "requires offset review and direct predictions" in capsys.readouterr().err


def test_cli_propagates_mode_and_prerequisites(tmp_path, monkeypatch):
    observed = {}
    monkeypatch.setattr(cli, "_run", lambda args, dest: observed.update(vars(args)))
    cli.main(["--manifest", "m", "--fastq", "q", "--out-dir", str(tmp_path/"new"),
              "--oriented-core", "--path-review", "local"])
    assert observed["path_review"] == "local"
    assert observed["soft_arms"] and observed["burst_competition"] and observed["joint_arms"]
