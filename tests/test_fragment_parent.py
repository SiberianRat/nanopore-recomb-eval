import random

import pytest

from recomb_eval import bp_fragment_parent as fp


def test_full_fragment_beats_shared_marker_and_abstains_on_ties():
    a = b"ACGTAGCTACGATGCTACCA"
    b = a[:9] + b"TTTCCCGGTTT"
    read = b"GGG" + a + b"CCC"
    slot = fp._slot(read, fp._groups({"a": a, "b": b}))
    assert (slot["donor"], slot["start"], slot["stop"]) == ("a", 3, 23)
    tied = fp._slot(read, fp._groups({"a": a, "b": a}))
    assert tied["candidates"] == ["a", "b"]
    assert tied["donor"] is None and tied["margin"] == 0
    repeated = fp._slot(read * 2, fp._groups({"a": a}))
    assert repeated["reason"] == "placement_tie"


def test_disjoint_inclusive_ranges():
    assert fp._segments([41, 39, 41, 40, 49]) == [[39, 41], [49, 49]]


@pytest.fixture
def design():
    rng = random.Random(710)
    fragments = {d: tuple(bytes(rng.choices(b"ACGT", k=30)) for _ in range(15))
                 for d in ("a", "b")}
    refs = {d: b"".join(fs) for d, fs in fragments.items()}
    fp._init(fragments, refs)
    return fragments, refs


def call(seq, strand="+", source="uncertain", path=(), qc=0, quality=None):
    prior = dict(source=source, path=list(path), reason="prior",
                 candidate_read_ranges=[], retained=41)
    quality = b"I" * len(seq) if quality is None else quality
    if strand == "-":
        seq, quality = fp.revcomp(seq), quality[::-1]
    return fp._row((seq, quality, dict(id="r", strand=strand),
                    dict(final=prior, qc_failed=qc)))


@pytest.mark.parametrize("strand", ["+", "-"])
def test_complete_ordered_in_design_coordinates(design, strand):
    _, refs = design
    seq = refs["a"][:90] + refs["b"][90:]
    row = call(seq, strand)
    assert row["final"] == row["ordered"]
    assert row["final"]["path"] == ["a", "b"]
    event, = row["final"]["candidate_read_ranges"]
    assert event["event"] == 0
    assert any(a <= 90 <= b for a, b in event["ranges"])
    assert row["baseline"]["path"] == []
    assert row["final"]["retained"] == 41


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("tail_length", [3, 4], ids=["internal_cut", "placement_tie"])
def test_switch_inside_fragment(design, strand, tail_length):
    fragments, _ = design
    for donor, base in [("a", b"A"), ("b", b"C")]:
        fs = list(fragments[donor])
        fs[2] = fs[2][:-tail_length] + base * tail_length
        fragments[donor] = tuple(fs)
    refs = {d: b"".join(fs) for d, fs in fragments.items()}
    fp._init(fragments, refs)
    first_cut = 90 - tail_length
    seq = refs["a"][:first_cut] + refs["b"][first_cut:180] + refs["a"][180:]
    row = call(seq, strand)
    if tail_length == 4:
        assert row["slots"][2]["reason"] == "placement_tie"
        assert row["slots"][2]["donor"] is None
        assert row["ordered"] == row["final"] == row["baseline"]
        return

    assert row["ordered"]["path"] == ["a", "b", "a"]
    events = row["ordered"]["candidate_read_ranges"]
    assert [event["event"] for event in events] == [0, 1]
    for event, cut in zip(events, (87, 180)):
        assert any(lo <= cut <= hi for lo, hi in event["ranges"])


def test_omitted_interval_keeps_ordinal():
    result = fp._decision({}, ["a", "b", "a"], [[], [[97, 99]]], "ordered_full")
    assert result["candidate_read_ranges"] == [dict(event=1, ranges=[[97, 99]])]


@pytest.mark.parametrize("reason", ["cross_veto", "path_veto"])
@pytest.mark.parametrize("source", ["uncertain", "cross"])
def test_previous_veto_blocks_full_path(design, reason, source):
    _, refs = design
    seq = refs["a"][:90] + refs["b"][90:]
    prior = dict(source=source, reason=reason, path=[], candidate_read_ranges=[])
    row = fp._row((seq, b"I" * len(seq), dict(id="r", strand="+"),
                   dict(qc_failed=0, final=prior)))
    assert row["slots"][2]["donor"] == "a" and row["slots"][3]["donor"] == "b"
    assert row["ordered"] == row["final"] == prior


def test_ordered_boundary_requires_two_edit_improvement():
    fragments = {"a": (b"A" * 30, b"C" * 30),
                 "b": (b"G" * 30, b"C" * 29 + b"T")}
    seq = fragments["a"][0] + fragments["b"][1]
    slots = [dict(donor="a", start=0, stop=30), dict(donor="b", start=30, stop=60)]
    assert fp._ordered_boundary(seq, slots, fragments, 1) is None


def test_fixed_gap_checks_tied_cuts_and_start_shifts(design):
    _, refs = design
    parent = refs["a"]
    seq = b"TT" + parent[:30] + parent[90:150]
    templates = {(31, 29, 91), (32, 30, 90)}
    score, _ = fp._fixed_gap_scores(seq, 0, len(seq), 150, parent, templates)
    assert score == 0


def test_dense_prefix_alone_vetoes_terminal_gap(design, monkeypatch):
    fragments, _ = design
    parent = fragments["b"][0]
    # Three neighboring substitutions provide three edits of apparent support.
    change = bytes.maketrans(b"ACGT", b"CGTA")
    prefix = parent[:14] + parent[14:17].translate(change) + parent[17:]
    fragments["a"] = (prefix,) + fragments["a"][1:]
    refs = {d: b"".join(fs) for d, fs in fragments.items()}
    fp._init(fragments, refs)
    seq = prefix + refs["b"][90:]
    monkeypatch.setattr(fp.bp_tiny, "_anchor", lambda *args: (120, 180))
    row = call(seq)
    assert row["final"] == row["baseline"]
    assert row["diagnostics"]["reason"] == "clustered_prefix"
    assert row["diagnostics"]["clustered_gap"] <= row["diagnostics"]["cross"]


def test_single_and_explicit_paths_preserved(design):
    _, refs = design
    row = call(refs["a"])
    assert row["baseline"] == row["ordered"] == row["final"]
    seq = refs["a"][:90] + refs["b"][90:]
    for source, path in [("single", ["b"]), ("cross", ["b", "a"])]:
        row = call(seq, source=source, path=path)
        assert row["final"] == row["baseline"]
    row = call(seq, quality=b"!" * len(seq))
    assert row["final"] == row["baseline"]


@pytest.mark.parametrize("strand,qc,n", [("?", 0, 450), ("+", 1, 450), ("+", 0, 4)])
def test_gated_reads_have_unknown_slots(design, strand, qc, n):
    row = call(design[1]["a"][:n], strand, qc=qc)
    assert row["final"] == row["baseline"]
    assert len(row["slots"]) == 15
    assert all(s["donor"] is None for s in row["slots"])


@pytest.mark.parametrize("right", [False, True])
def test_terminal_gap_projection(design, monkeypatch, right):
    _, refs = design
    if right:
        seq = refs["b"][:-90] + refs["a"][-30:]
    else:
        seq = refs["a"][:30] + refs["b"][90:]
    monkeypatch.setattr(fp.bp_tiny, "_anchor", lambda *args: (120, 180))
    monkeypatch.setattr(fp, "_equivalents", lambda fitted, refs, pair: ([pair], 1))
    row = call(seq, "-")
    assert row["ordered"] == row["baseline"]
    assert row["final"]["reason"] == "terminal_gap"
    assert row["final"]["path"] == (["b", "a"] if right else ["a", "b"])
    cut = len(seq) - 30 if right else 30
    assert any(a <= cut <= b for a, b in row["diagnostics"]["cuts"])
