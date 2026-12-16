"""Integration tests for bundled and explicitly configured native kernels."""
import ctypes
from dataclasses import fields, replace
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import pytest

from recomb_eval import (
    bp_browser_export as browser,
    bp_cluster_polish as cluster,
    bp_cut_hmm as hmm,
    bp_fusion as fusion,
    bp_fusion_v2 as v2,
    bp_lattice as lattice,
    bp_walk_cut as cut,
    error_profile as ep,
    params,
)
from recomb_eval.bp_walk import Walk
from recomb_eval.panel_geometry import exact_normalized_gap


BASE = params.LEGACY_V041
native = pytest.mark.skipif(not lattice.has_hmm_accel(), reason="optional native Pair-HMM unavailable")


@pytest.fixture(scope="module")
def profile():
    # Distinct rows, asymmetric emissions and nonzero extensions expose index swaps.
    def table(fn):
        return tuple(tuple(fn(h, q) for q in range(94)) for h in range(5))

    sub = table(lambda h, q: (h + 1) / (100 + 5 * q))
    ins = table(lambda h, q: (h + 1) / (150 + 3 * q))
    return ep.ErrorProfileV3(
        ep.FORMAT_V3, "test", None, None, 10, 1000, 4, *((1,) * 5,) * 4,
        ((0., .2, .3, .5), (.6, 0., .2, .2), (.4, .3, 0., .3), (.5, .1, .4, 0.)),
        (.1, .4, .2, .3), table(lambda h, q: 1 - sub[h][q] - ins[h][q]), sub, ins,
        (.01, .1, .2, .25, .4), (.003, .005, .008, .01, .03), (.05, .12, .16, .3, .45),
        .02, table(lambda h, q: .03 + h / 50 + q / 1000), table(lambda h, q: .1 + h / 30 + q / 900),
    )


def panel(widths=(36, 45, 39, 42, 37, 41)):
    rng = random.Random(713)
    coords = []
    n = 0
    for w in widths:
        coords.append((n, n + w))
        n += w
    return [NS(construct_id=d, full_seq=bytes(rng.choices(b"ACGT", k=n)), split_coords=coords)
            for d in ("A", "B")]


@native
def test_native_prefixes_and_scores(profile):
    rng = random.Random(110)
    cases = [(b"", b"AA", 2), (b"A", b"", 1), (b"ACGT", b"A" * 8, 2),
             (b"AAAA", b"C" * 30, 2), (b"CCCC" * 10, b"CG", 3),
             (b"AAaaaNNnnRRtACCCCGGGGG", b"aAaaaNNnnnRtACCCGgggg", 4)]
    for n in (1, 3, 9, 17, 65, 201, 750):
        for drift in (1, 7, 24):
            parent = bytes(rng.choices(b"AAACGTTN", k=n))
            cases.append((parent[:n//2] + b"ttc" + parent[n//2 + 1:], parent, drift))
    for seq, parent, drift in cases:
        qual = bytes(rng.choices(range(33, 127), k=len(seq)))
        args = seq, qual, parent, profile
        expected = list(hmm._arm_hmm_affine(*args, drift, use_cpp=False))
        actual = lattice.hmm_arm_affine_cpp(*args, drift)
        assert len(expected) == len(actual) == len(seq) + 1
        for (scale, row), (c_scale, c_row) in zip(expected, actual):
            assert abs(scale - c_scale) < 1e-10
            assert row.keys() == c_row.keys()
            assert all(abs(row[j] - c_row[j]) < 1e-10 for j in row)
        if seq:
            py = hmm.score_single_parent_hmm(*args, drift=drift, use_cpp=False)
            cpp = lattice.hmm_single_parent_score_cpp(*args, drift)
            assert all(abs(a - b) < 1e-10 for a, b in zip(py, cpp))
            assert hmm.score_single_parent_hmm(*args, drift=drift) == cpp


@native
def test_native_validation_and_empty_row(profile):
    (arm, _), args = lattice._hmm_args(b"", b"", b"AAA", profile, 2)
    scale = ctypes.c_double()
    lo, hi = ctypes.c_int(), ctypes.c_int()
    weights = (ctypes.c_double * 5)()
    out = ctypes.byref(scale), ctypes.byref(lo), ctypes.byref(hi), weights
    assert arm(*args[:-2], *out, 4) < 0
    assert arm(None, *args[1:-2], *out, 5) < 0
    assert arm(*args[:-2], *out, 5) == 0
    assert (scale.value, lo.value, hi.value) == (0., 0, 2)
    assert weights[:3] == [1., profile.p_del_open[2], profile.p_del_open[2] * profile.p_del_ext[2]]
    for qual in (b" ", b"\x7f", b""):
        with pytest.raises(ValueError):
            lattice.hmm_single_parent_score_cpp(b"T", qual, b"A", profile, 2)


def test_optional_dispatch_and_old_library(monkeypatch, profile):
    args = b"ACCT", b"IIII", b"ACCT", profile
    expected = hmm.score_single_parent_hmm(*args, use_cpp=False)
    monkeypatch.delenv("BP_LATTICE_LIB", raising=False)
    if lattice._bundled_lib_path().is_file():
        assert lattice._resolve_lib_path() == str(lattice._bundled_lib_path())
        assert lattice.has_hmm_accel() and lattice.has_lattice_accel()
        assert lattice._library(None)
    monkeypatch.setenv("BP_LATTICE_LIB", "")
    assert lattice._resolve_lib_path() is None
    assert not lattice.has_lattice_accel()
    assert not lattice.has_hmm_window_accel() and not lattice.has_poa_accel()
    with pytest.raises(RuntimeError, match="BP_LATTICE_LIB"):
        lattice._library(None)
    assert not lattice.has_hmm_accel()
    assert hmm.score_single_parent_hmm(*args) == expected
    monkeypatch.setenv("BP_LATTICE_LIB", str(Path.cwd() / "old-test-lib.so"))
    monkeypatch.setattr(ctypes, "CDLL", lambda path: NS(bp_hmm_arm_affine=object()))
    assert not lattice.has_hmm_accel()
    assert hmm.score_single_parent_hmm(*args, use_cpp=True) == expected
    monkeypatch.setattr(lattice, "has_hmm_accel", lambda: True)
    monkeypatch.setattr(lattice, "hmm_single_parent_score_cpp", lambda *a: (11., 12.))
    assert hmm.score_single_parent_hmm(*args) == (11., 12.)
    assert hmm.score_single_parent_hmm(*args, use_cpp=False) == expected


def test_costs_and_solve_precedence(profile, monkeypatch):
    costs = lattice.derive_lattice_costs(profile)
    assert set(costs) == {"open_gap", "extend_gap", "open_loss", "extend_loss", "mismatch_min", "mismatch_max"}
    assert all(math.isfinite(v) and v > 0 for v in costs.values())
    assert costs["mismatch_max"] >= costs["mismatch_min"]
    more_del = replace(profile, p_del_open=(.1,) * 5)
    assert lattice.derive_lattice_costs(more_del)["open_gap"] < costs["open_gap"]
    seen = []

    def bind(path, extended=False):
        def call(*args):
            seen.append(args[13:] if extended else ())
            return 0
        return call

    monkeypatch.setattr(lattice, "_library", bind)
    args = (b"A", b"I", {"A": NS(full_seq=b"A", split_coords=[(0, 1)])}, ["A"], 3.)
    lattice.solve(*args)
    lattice.solve(*args, profile=profile, open_gap=4.5)
    assert seen == [(), tuple(dict(costs, open_gap=4.5).values())]
    with pytest.raises(ValueError):
        lattice.solve(*args, profile=profile, open_gap=0)


def test_walk_and_cut_geometry(profile):
    refs = panel((32,) * 5)
    walk = Walk(refs)
    assert walk.n_slots == 5 and walk.geometry.slot_len_median == 32
    assert Walk(panel((50, 50))).n_slots == 2
    for bad in ([], panel((40,)), [refs[0], panel()[1]]):
        with pytest.raises(ValueError):
            Walk(bad)
    seq = refs[0].full_seq[:80] + refs[1].full_seq[80:]
    qual = b"I" * len(seq)
    high = replace(BASE, anchors=replace(BASE.anchors, walk_min_q=50))
    assert Walk(refs, high).propose(seq, qual, 0, len(seq))["blocks"] == []
    assert Walk(refs, high).propose(seq, qual, 0, len(seq), BASE)["status"] == "ok"
    a = dict(donor="A", start=42, end=75, x=42, y=75, count=3)
    b = dict(donor="B", start=86, end=120, x=86, y=120, count=3)
    args = walk.refs, seq, qual, a, b
    event = cut.locate(*args)
    assert event["status"] == "ok" and event["gap"] == 0
    assert cut.locate(*args, slot_len_median=32) == event
    with pytest.raises(ValueError):
        cut.locate(*args, slot_len_median=0)
    for fn, inputs in [(hmm.localize_hmm, (*args, profile)),
                       (hmm.localize_around_cut, (walk.refs, seq, qual, "A", "B", 80, [80, 80], None, profile))]:
        py = fn(*inputs, use_cpp=False)
        assert py["status"] == "ok"
        assert fn(*inputs, use_cpp=True) == py
    ls, rs = panel()[0].split_coords, refs[1].split_coords
    assert cut._gap(ls, 22, rs, 93, 17) == exact_normalized_gap(ls, 22, rs, 93, 17)


def test_variable_slot_fusion_and_spaced_seeds(monkeypatch, profile):
    walk = Walk(panel())
    monkeypatch.setattr(fusion.old, "_walk", walk)
    a, b = walk.refs.values()
    seq = a.full_seq
    read = NS(read_id=b"r", sequence=seq, quality=b"I" * len(seq))
    sel = dict(base_state="U", source="baseline", donors=[], events=[], strand_conflict=False)
    x = dict(id="r", length=len(seq), reason="qc", base_strand="+",
             recovered=dict(id="r", strand="+", selection=sel))
    tile = dict(id="r", length=len(seq), genes=["A", "B"], status="full_length", geneA="A",
                geneB="A", best_gene="A", chimeric=False, strand="+", improvement=0,
                matrix=[[0, 14]] * 6, profile=[["A", "B", 1]] * 5)
    rank = dict(version=fusion.review.VERSION, n=1, weights=[0.] * fusion.review.NF)
    result = v2.process_v2(x, tile, read, rank, profile)
    assert result["route"] == "single_parent_glrt"
    for invalid in (dict(matrix=tile["matrix"][:-1]), dict(profile=tile["profile"][:-1])):
        with pytest.raises(ValueError):
            fusion.process(x, dict(tile, **invalid), read, rank)
    with pytest.raises(ValueError):
        fusion.slot_path([[1, 2]], tile["genes"])
    matrix = [[0, 14]] * 3 + [[14, 0]] * 3
    assert fusion.slot_path(matrix, tile["genes"]) == (["A", "B"], [3], 32)
    seed = v2.SpacedSeedIndex(walk.refs)
    args = (seq, read.quality, walk.refs, ["A"], [("A", 0, len(seq))], seed)
    assert v2._blocks_from_spaced_hits(*args)[2] is None
    high = replace(BASE, anchors=replace(BASE.anchors, v2_spaced_min_q=80))
    assert v2._blocks_from_spaced_hits(*args, params=high)[2] == "missing_anchors"
    assert v2._blocks_from_spaced_hits(*args, params=high, min_q=36)[2] is None
    gap_seq = seq[:81] + b.full_seq[162:]
    gap_read = NS(read_id=b"r", sequence=gap_seq, quality=b"I" * len(gap_seq))
    gap_tile = dict(tile, length=len(gap_seq), matrix=matrix, status="gapped_chimera", missing=[3, 4])
    out = v2.process_v2(dict(x, length=len(gap_seq)), gap_tile, gap_read, rank, profile)
    assert out["route"] == "joint_gapped"


def test_variable_bed_and_explicit_coordinates():
    refs = panel((35, 42, 48))
    records = [dict(id="one", seq=b"A" * 100), dict(id="two", seq=b"G" * 61, slot_coords=[(0, 25), (25, 61)])]
    with TemporaryDirectory() as tmp:
        paths = browser.export_read_view(records, Path(tmp), constructs=refs)
        lines = paths["slot_grid.bed"].read_text().splitlines()[1:]
        assert [tuple(line.split()[1:3]) for line in lines] == [
            ("0", "35"), ("35", "77"), ("77", "100"), ("0", "25"), ("25", "61")]


def test_registry_migration_and_validation():
    expected = {f"{section}.{f.name}" for section in ("qc", "anchors", "path_fusion", "cut_model",
                "calibration", "clustering") for f in fields(getattr(BASE, section))}
    assert expected == BASE.provenance.keys()
    data = json.loads(json.dumps(params.to_dict(BASE)))
    del data["clustering"], data["anchors"]["walk_pair_max_span"], data["path_fusion"]["v2_neg_drift"]
    data["provenance"] = {"anchors.k": dict(BASE.provenance["anchors.k"], basis="user setting")}
    restored = params.from_dict(data)
    assert restored.clustering == params.ClusterParams()
    assert restored.anchors == BASE.anchors and restored.path_fusion == BASE.path_fusion
    assert restored.provenance.keys() == expected
    assert restored.provenance["anchors.k"]["basis"] == "user setting"
    for section in ("anchors", "clustering"):
        for f in fields(getattr(BASE, section)):
            payload = params.to_dict(BASE)
            payload[section][f.name] = -1
            with pytest.raises(ValueError):
                params.from_dict(payload)
    with pytest.raises(ValueError):
        params.from_dict(dict(data, clustering={"unknown": 0}))
    changed = replace(BASE, clustering=replace(BASE.clustering, max_len_diff=0))
    assert params.from_dict(params.to_dict(changed)) == changed


def test_cluster_guard_override():
    s = panel()[0].full_seq
    other = s[:100] + (b"A" if s[100] != 65 else b"G") + s[101:]
    q = b"I" * len(s)
    cfg = replace(BASE, clustering=replace(BASE.clustering, max_window_hq_diffs=1))
    assert not cluster._passes_anti_merge_guard(s, q, other, q, params=cfg)[0]
    assert cluster._passes_anti_merge_guard(s, q, other, q, params=cfg, max_window_hq_diffs=3)[0]


@native
def test_profiled_lattice_native(profile):
    refs = {"A": NS(full_seq=b"AA", split_coords=((0, 1), (1, 2)))}
    args = b"AC", b"I!", refs, ["A"], 10.
    costs = lattice.derive_lattice_costs(profile)
    assert lattice.solve(*args, profile=profile) == lattice.solve(*args, **costs)
    assert lattice.solve(*args, profile=profile, mismatch_min=1.)["cost"] == 1.
    assert lattice.solve(*args)["cost"] == 2.


def test_cluster_and_browser_custom_manifest():
    refs = panel((40,) * 6)
    seq = refs[0].full_seq
    reads = [NS(read_id=b"r1", sequence=seq, quality=b"I" * len(seq)),
             NS(read_id=b"r2", sequence=seq[:-1], quality=b"I" * (len(seq) - 1))]
    cfg = replace(BASE, clustering=replace(BASE.clustering, max_len_diff=0))
    assert len(cluster.cluster_reads(reads, refs, params=cfg)) == 2
    assert len(cluster.cluster_reads(reads, refs, params=cfg, max_len_diff=2)) == 1
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest = root / "panel.tsv"
        manifest.write_text("construct_id\tfull_seq\n" + "".join(
            f"{r.construct_id}\t{r.full_seq.decode()}\n" for r in refs), encoding="ascii")
        fastq = root / "reads.fastq"
        fastq.write_text(f"@r\n{seq.decode()}\n+\n{'I' * len(seq)}\n", encoding="ascii")
        shared = ["--manifest", str(manifest), "--num-fragments", "6"]
        clusters = str(root / "clusters.jsonl")
        cluster.main([*shared, "--fastq", str(fastq), "--out-fastq", str(root / "out.fastq"),
                      "--out-clusters", clusters])
        browser.main([*shared, "--clusters", clusters, "--out-dir", str(root)])
        assert len((root / "slot_grid.bed").read_text().splitlines()) == 7
