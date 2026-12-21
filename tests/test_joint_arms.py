import math
import random
from copy import deepcopy

import pytest

from recomb_eval import bp_evidence_cli as cli
from recomb_eval import bp_joint_arms as joint
from recomb_eval.bp_arm_blocks import analyze, native_markers


def bases(n, seed):
    rng = random.Random(seed)
    return bytes(rng.choice(b"ACGT") for _ in range(n))


def test_deletion_touching_cut_and_low_quality():
    major = b"GCTAGCTACGTGCTACGAT"
    cut = 9
    template = major[:cut] + major[cut + 1:]
    qual = b"I" * len(template)
    for end in ("5p", "3p"):
        result = analyze(template, qual, template, major, end, cut)
        assert result["indel_support"] == 1
        block, = result["blocks"]
        assert block["template_span"] == [cut, cut]
        assert block["ref"] == "G" and block["alt"] == ""
        low = qual[:cut] + b"!" + qual[cut + 1:]
        assert analyze(template, low, template, major, end, cut)["low"] == 1


def test_homopolymer_and_cluster():
    major = b"CGTCGAAAAAAGCTACGTC"
    template = major[:7] + major[8:]
    r = analyze(template, b"I" * len(template), template, major, "5p", len(template))
    assert r["blocks"][0]["repetitive"]
    assert r["independent_support"] == 0
    major = b"ACTGACTTACGTAGCATCT"
    template = major[:7] + b"CG" + major[9:]
    r = analyze(template, b"I" * len(template), template, major, "5p", 15)
    assert r["support"] == r["independent_support"] == 1


def fixture(reverse=False):
    major = bases(330, 817)
    start = bytearray(major[:57])
    for i in (6, 13, 20, 28, 40, 49):
        start[i] = b"ACGT"[(b"ACGT".index(start[i]) + 1) % 4]
    arm = bytes(start[:33]) + b"GTTCAGTAC" + bytes(start[33:])
    donor = arm + bases(280, 173)
    read = arm + major[57:]
    orient = lambda s: s[::-1] if reverse else s
    major, donor = orient(major), orient(donor)
    refs = {"long": (major[:50], major[50:100], major[100:]),
            "short": (donor[:70], donor[70:110], donor[110:])}
    raw = dict(scope_flags=[], best_ed=12, best_score=None, best_single_ed=None)
    final = dict(source="single", call="N", parents=["long"], ranges=[],
                 possible=[], reasons=[], alternatives=[], offset_status=None)
    return orient(read), refs, raw, final


def mock_fit(monkeypatch):
    def fit(seq, qual, template, profile, drift):
        return -10.0 * joint._ed(seq, template), 0.0
    monkeypatch.setattr(joint, "score_single_parent_hmm", fit)


@pytest.mark.parametrize("reverse", [False, True])
def test_joint_native_coordinates(reverse, monkeypatch):
    mock_fit(monkeypatch)
    seq, refs, raw, final = fixture(reverse)
    before = deepcopy(final)
    panel = {(name, 0): b"".join(parts) for name, parts in refs.items()}
    expected = ("long", "short") if reverse else ("short", "long")
    assert joint._alternative(seq, panel, expected) is None
    result = joint.refine(seq, b"I" * len(seq), refs, raw, final, {})
    assert final == before
    assert result["joint"]["status"] == "accepted", result["joint"]
    assert result["call"] == "ambiguous"
    assert result["parents"] == list(expected)
    assert result["cross_placements"] == len(result["ranges"])
    p, q = (b"".join(refs[name]) for name in expected)
    x, y = result["joint"]["placements"][0]["point"]
    assert p[:x] + q[y:] == seq
    a, b, c, d = result["ranges"][0]
    assert b - a == d - c
    assert p[:a] + q[c:] == seq
    assert p[:b] + q[d:] == seq


def test_duplicate_donor_and_missing_fit(monkeypatch):
    mock_fit(monkeypatch)
    seq, refs, raw, final = fixture()
    qual = b"I" * len(seq)
    donor = b"".join(refs["short"])
    duplicate = dict(refs, other=(donor[:17], donor[17:]))
    r = joint.refine(seq, qual, duplicate, raw, final, {})
    assert r["joint"]["reason"] == "ordered_pair_tie"
    monkeypatch.setattr(joint, "score_single_parent_hmm",
                        lambda *a, **kw: (math.nan, None))
    r = joint.refine(seq, qual, refs, raw, final, {})
    assert r["joint"]["reason"] == "invalid_fit"
    assert r["source"] == final["source"]


def test_pure_deletion_and_identical_insertion(monkeypatch):
    mock_fit(monkeypatch)
    _, refs, raw, final = fixture()
    major = b"".join(refs["long"])
    seq = major[:35] + major[48:]
    refs["short"] = (major[:35] + bases(280, 763),)
    result = joint.refine(seq, b"I" * len(seq), refs, raw, final, {})
    assert result["source"] == "single"
    assert result["joint"]["null_ed"] == 0
    inserted = major[:31] + b"GAGTTC" + major[31:]
    assert joint._alternative(inserted, {("long", 0): major},
                              ("short", "long")) == "single_parent_gap"


def test_unchanged_boundary():
    seq, refs, raw, final = fixture()
    raw["scope_flags"] = ["outside"]
    r = joint.refine(seq, b"I" * len(seq), refs, raw, final, {})
    assert r.pop("joint")["reason"] == "scope_flags"
    assert r == final


@pytest.mark.parametrize("parents,possible,reason", [
    ([], [], "prior_cross"),
    (["short", "long"], ["junction"], "prior_junction"),
])
def test_prior_cross_short_circuit(monkeypatch, parents, possible, reason):
    seq, refs, raw, final = fixture()
    final.update(source="cross", parents=parents, possible=possible, ranges=[[1, 1, 2, 2]])
    monkeypatch.setattr(joint, "_search", lambda *args: pytest.fail("entered joint search"))
    r = joint.refine(seq, b"I" * len(seq), refs, raw, final, {})
    audit = r.pop("joint")
    assert r == final
    assert not audit["eligible"] and audit["reason"] == reason


@pytest.mark.parametrize("positions,against,independent,expected", [
    ([10, 12, 15], False, 0, "insufficient_markers"),
    ([10, 11, 15], False, 0, "accepted"),
    ([10, 11, 15], True, 2, "contradicting_markers"),
])
def test_stable_marker_gate(monkeypatch, positions, against, independent, expected):
    mock_fit(monkeypatch)
    seq, refs, raw, final = fixture()
    sites = [dict(position=i, q=15, read="A", template="A", major="C") for i in positions]
    if against:
        sites.append(dict(position=30, q=15, read="C", template="A", major="C"))
    monkeypatch.setattr(joint, "_sites", lambda *args: sites)
    monkeypatch.setattr(joint, "analyze", lambda *args: dict(
        independent_support=independent, contradict=0))
    r = joint.refine(seq, b"I" * len(seq), refs, raw, final, {})
    audit = r["joint"]
    assert audit["eligible"]
    assert audit.get("reason", audit["status"]) == expected


@pytest.mark.parametrize("reverse", [False, True])
def test_native_end_markers(reverse):
    major = bases(80, 451)
    arm = bytearray(major[:24])
    changed = [5, 9, 17]
    for i in changed:
        arm[i] = b"ACGT"[(b"ACGT".index(arm[i]) + 1) % 4]
    template = bytes(arm) + major[29:]
    cut, end = len(arm), "5p"
    if reverse:
        template, major = template[::-1], major[::-1]
        cut, end = len(template) - cut, "3p"
        changed = sorted(len(template) - 1 - i for i in changed)
    qual = b"0" * len(template)  # Phred 15
    expected = dict(positions=changed, against=[], strong=True)
    assert analyze(template, qual, template, major, end, cut)["native"] == expected
    i = changed[1]
    low = qual[:i] + b"/" + qual[i + 1:]
    remaining = [changed[0], changed[2]]
    assert native_markers(template, low, template, major, end, cut) == dict(
        positions=remaining, against=[], strong=False)
    major_i = i if not reverse else len(major) - len(template) + i
    wrong = template[:i] + major[major_i:major_i + 1] + template[i + 1:]
    assert native_markers(wrong, qual, template, major, end, cut) == dict(
        positions=remaining, against=[i], strong=False)


@pytest.mark.parametrize("reverse", [False, True])
def test_arbitrary_insertion_null(reverse, monkeypatch):
    mock_fit(monkeypatch)
    _, _, raw, final = fixture()
    major = bases(330, 808)
    seq = major[:34] + bases(17, 902) + major[34:]
    donor = seq[:64] + bases(270, 734)
    if reverse:
        seq, major, donor = seq[::-1], major[::-1], donor[::-1]
    refs = {"long": (major[:50], major[50:]), "short": (donor[:70], donor[70:])}
    r = joint.refine(seq, b"I" * len(seq), refs, raw, final, {})
    assert r["joint"]["null_ed"] == 0
    assert r["joint"]["reason"] == "insufficient_ed_gain"
    assert r["source"] == final["source"]


@pytest.mark.parametrize("margin,expected", [(3, "insufficient_markers"), (4, "accepted")])
def test_native_only_null_margin(margin, expected, monkeypatch):
    mock_fit(monkeypatch)
    seq, refs, raw, final = fixture()
    search = joint._search

    def controlled_null(*args):
        templates, _ = search(*args)
        assert seq in templates
        return templates, margin

    monkeypatch.setattr(joint, "_search", controlled_null)
    monkeypatch.setattr(joint, "_sites", lambda *args: [])
    monkeypatch.setattr(joint, "analyze", lambda *args: dict(
        contradict=0, independent_support=0, native={"strong": True}))
    audit = joint.refine(seq, b"I" * len(seq), refs, raw, final, {})["joint"]
    assert audit.get("reason", audit["status"]) == expected


@pytest.mark.parametrize("status", ["switch_supported", "error_prone", "inconclusive"])
@pytest.mark.parametrize("reverse", [False, True])
def test_cli_reports_blocks_for_terminal_point(monkeypatch, status, reverse):
    from recomb_eval import bp_terminal

    seq, refs, _, _ = fixture(reverse)
    parents = {name: b"".join(parts) for name, parts in refs.items()}
    pair, end, x, y = ["short", "long"], "5p", 66, 57
    if reverse:
        pair, end = ["long", "short"], "3p"
        x, y = len(parents["long"]) - 57, len(parents["short"]) - 66
    term = dict(status=status, parents=pair, end=end, suggested_point=[x, y])
    monkeypatch.setattr(bp_terminal, "assess", lambda *args: term)
    monkeypatch.setattr(cli, "_evaluate", lambda *args: {})
    for name, value in dict(_parents=parents, _refs=refs, _structure_only=True,
                            _counter_refs=None, _terminal_profile={}, _arm_blocks=True).items():
        monkeypatch.setattr(cli, name, value, raising=False)
    qual = b"I" * len(seq)
    row = cli._process((({}, seq, qual, None), None))
    assert row["arm_blocks"] == analyze(seq, qual, seq, parents["long"], end, x)
