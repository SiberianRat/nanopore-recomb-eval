import gzip
import json
import random
from types import SimpleNamespace

import pytest

pytest.importorskip("edlib")

from recomb_eval import bp_short_structure as bp


@pytest.fixture
def design():
    rng = random.Random(519)
    fragments = tuple(bytes(rng.choices(b"ACGT", k=50)) for _ in range(15))
    return fragments, bp._index([fragments])


@pytest.mark.parametrize("case,label", [
    ("paired", "paired_with_inner"), ("reverse", "paired_with_inner"),
    ("short", "paired_short_gap"), ("empty_gap", "paired_short_gap"),
    ("long", "paired_no_inner"), ("swapped", "discordant"),
    ("single", "one_end"), ("single_inner", "one_end_with_inner"),
    ("inner", "inner_only"), ("partial", "terminal_markers_only"),
    ("marker", "other_markers"), ("empty", "no_markers"),
])
def test_structure(design, case, label):
    f, panel = design
    paired = f[0] + f[6] + f[14]
    reads = {"paired": paired, "reverse": bp.revcomp(paired),
             "short": f[0] + b"N" * 39 + f[14], "empty_gap": f[0] + f[14],
             "long": f[0] + b"N" * 40 + f[14], "swapped": f[14] + f[0],
             "single": f[0], "single_inner": f[0] + f[6], "inner": f[6],
             "partial": f[0][:20] + f[14][-20:], "marker": f[6][:15],
             "empty": b"N" * 20}
    for row in bp._classify(reads[case], panel).values():
        assert row["class"] == label
        assert not row["orientation_tie"]
        if case in ("paired", "reverse"):
            assert row["orientation"] == ("reverse" if case == "reverse" else "forward")
            assert row["gap"] == 50
            assert row["internal"][7]["start"] == 50
            assert row["last"]["stop"] == 150


def test_thresholds_and_endpoint_positions(design):
    f, panel = design
    mutated = bytearray(f[0])
    for i in (5, 11, 17, 23, 29, 35):
        mutated[i] = ord("N")
    rows = bp._classify(bytes(mutated) + f[14], panel)
    assert rows["0.10"]["class"] == "one_end"
    assert rows["1/7"]["first"]["errors"] == 6
    row = bp._classify(f[0] * 2 + f[14] * 2, panel)["0.20"]
    assert (row["first"]["start"], row["last"]["start"]) == (0, 150)


def test_ties_preserve_both_orientations(design):
    f, panel = design
    for seq, label in [(f[0], "uncertain"),
                       (f[0][:15] + f[14][:15], "terminal_markers_only")]:
        row = bp._classify(seq + bp.revcomp(seq), panel)["0.10"]
        assert row["orientation_tie"] and row["orientation"] is None
        assert row["class"] == label
        assert set(row["alternatives"]) == {"forward", "reverse"}


@pytest.mark.parametrize("ids,prior_ids", [
    (["a"], []), ([], ["a"]), (["a"], ["b"]), (["a", "a"], ["a", "a"]),
])
def test_invalid_streams(monkeypatch, tmp_path, ids, prior_ids):
    monkeypatch.setattr(bp, "iter_fastq", lambda path: (
        SimpleNamespace(read_id=i, sequence=b"ACGT") for i in ids))
    prior = tmp_path / "reads.jsonl.gz"
    with gzip.open(prior, "wt", encoding="utf-8") as dst:
        for i in prior_ids:
            dst.write(json.dumps(dict(id=i, source="single", qc_reason="",
                                      effective_failed=0)) + "\n")
    with pytest.raises(ValueError):
        list(bp._inputs(tmp_path / "reads.fastq", prior))


def test_subset_union():
    row = dict(qc_reason="no_panel_support", raw_length=399, source="uncertain")
    assert list(bp._subsets(row)) == list(bp.SUBSETS)
    row["raw_length"] = 400
    assert list(bp._subsets(row)) == ["all", "no_panel", "short_or_no_panel"]
