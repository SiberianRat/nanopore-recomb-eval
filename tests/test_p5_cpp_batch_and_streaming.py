"""Numeric, traceback, streaming and deterministic-output regressions."""

import ctypes
import gzip
import json
from pathlib import Path
import random
import tempfile
from time import perf_counter
from types import SimpleNamespace

import pytest

from recomb_eval import bp_cluster_polish as cp
from recomb_eval import bp_cut_hmm as hmm
from recomb_eval import bp_lattice as lattice
from recomb_eval import bp_pipeline_v3 as pipeline
from recomb_eval import bp_fusion_v2 as fusion
from recomb_eval.io_preprocess import FastqRead, iter_fastq, revcomp
from recomb_eval.params import ADAPTIVE_V05
from recomb_eval.reference import load_design_manifest


def _events():
    rng = random.Random(3310)
    profile = pipeline.default_phred_profile_v3()
    for i in range(48):
        width = 50 if i % 2 else 39
        length = width * 15
        slots = tuple((j, j+width) for j in range(0, length, width))
        lp, rp = (bytes(rng.choices(b"ACGT", k=length)) for _ in range(2))
        lv = width * 7 + (0 if i % 4 == 0 else rng.randrange(-14, 15))
        rv = lv + (0, -2*width, 2*width)[i % 3]
        before, after = rng.randrange(8, 21), rng.randrange(8, 21)
        opts = dict(anchor_relax_bp=i % 7, gof_z_max=None, junction_hpd_mass=(.9, .95, .99)[i % 3])
        if i % 8 == 0:
            before = after = 0
            lp = lp[:lv-1] + b"AA" + lp[lv+1:]
            rp = rp[:rv-1] + b"GG" + rp[rv+1:]
        if i % 8 in (1, 2):
            rp = rp[:rv-6] + lp[lv-6:lv+6] + rp[rv+6:]
        if i % 8 == 3:
            lp = rp = b"A" * length
            opts.update(max_hpd_width=2)
        y, x = lv-before, rv+after
        gap = lp[y:lv] + rp[rv:x]
        if i % 8 == 4:
            gap = b"N" * len(gap)
            opts["gof_z_max"] = 6
        if i % 8 in (5, 6):
            gap = gap[:5] + b"TTA" + gap[6:]
        seq = lp[y-18:y] + gap + rp[x:x+18]
        qual = bytes(rng.choices(range(45, 74), k=len(seq)))
        refs = {d: SimpleNamespace(full_seq=s, split_coords=slots) for d, s in zip("AB", (lp, rp))}
        a = dict(donor="A", start=0, end=18, x=y-18, y=y, count=3)
        b = dict(donor="B", start=18+len(gap), end=len(seq), x=x, y=x+18, count=3)
        yield (refs, seq, qual, a, b, profile), opts


def _run(events, native):
    start = perf_counter()
    results = [hmm.localize_hmm(*args, use_cpp=native, **opts) for args, opts in events]
    return results, perf_counter() - start


@pytest.mark.skipif(not lattice.has_hmm_window_accel(), reason="optional full-window kernel unavailable")
def test_window_parity_and_speed():
    events = list(_events())
    _run(events[:2], True)
    batch = (events * 5)[:200]
    py, slow = _run(batch, False)
    cpp, fast = _run(batch, True)
    assert {r["kind"] for r in py} == {"return", "ordered", "skip"}
    assert {"ok", "high_cost", "diffuse"} <= {r["status"] for r in py}
    assert {r["equiv_width"] == 1 for r in py if r["status"] == "ok"} == {True, False}
    errors = dict(posterior=0., gof_z=0., junction_mass=0., log_mass=0., pure_j_frac=0.)
    for ref, actual in zip(py, cpp, strict=True):
        for key in ("status", "point", "native", "hpd_width", "hpd_has_junction",
                    "hpd_has_internal", "ranges", "equiv_width", "native_junction"):
            assert ref[key] == actual[key]
        assert fusion.classify_junction_call(ref) == fusion.classify_junction_call(actual)
        for key in ("gof_z", "junction_mass"):
            if ref[key] is None:
                assert actual[key] is None
            else:
                errors[key] = max(errors[key], abs(ref[key] - actual[key]))
        assert ref["posterior"].keys() == actual["posterior"].keys()
        for p, prob in ref["posterior"].items():
            errors["posterior"] = max(errors["posterior"], abs(prob - actual["posterior"][p]))
            l, r = (event["candidates_detail"][p] for event in (ref, actual))
            for key in ("native", "coherent", "boundary", "discrepancy"):
                assert l[key] == r[key]
            for key in ("log_mass", "pure_j_frac"):
                errors[key] = max(errors[key], abs(l[key] - r[key]))
    print(f"200 windows: Python {slow:.6f}s native {fast:.6f}s {slow/fast:.3f}x, maxima {errors}")
    assert max(errors.values()) < 1e-10
    assert slow >= 3 * fast


@pytest.mark.skipif(not lattice.has_hmm_window_accel(), reason="optional full-window kernel unavailable")
def test_empty_window_and_zero_mass():
    profile = pipeline.default_phred_profile_v3()
    slots = ((0, 50), (50, 100))
    for kind in ("ordered", "return"):
        args = (b"A"*100, slots, b"C"*100, slots, "A", "B", b"", b"", 0, 0, 50, 50,
                0, 0, profile, kind, 0)
        assert hmm._score_window(*args, use_cpp=True) == hmm._score_window(*args, use_cpp=False)


def test_legacy_library_symbols_are_independent(monkeypatch):
    fake = SimpleNamespace(bp_hmm_arm_affine=SimpleNamespace(), bp_hmm_single_parent_score=SimpleNamespace())
    monkeypatch.setattr(ctypes, "CDLL", lambda path: fake)
    monkeypatch.setenv("BP_LATTICE_LIB", str(Path.cwd() / "old-arm-only.dll"))
    assert lattice.has_hmm_accel()
    assert not lattice.has_hmm_window_accel() and not lattice.has_poa_accel()
    calls = []

    def arm(seq, qual, parent, profile, drift):
        calls.append(parent)
        return hmm._arm_hmm_affine(seq, qual, parent, profile, drift, use_cpp=False)

    monkeypatch.setattr(lattice, "hmm_arm_affine_cpp", arm)
    args, opts = next(_events())
    assert hmm.localize_hmm(*args, use_cpp=True, **opts) == hmm.localize_hmm(*args, use_cpp=False, **opts)
    assert len(calls) == 2


@pytest.mark.skipif(not lattice.has_poa_accel(), reason="optional POA kernel unavailable")
def test_poa_dag_mapping_and_speed(monkeypatch):
    rng = random.Random(109)
    backbone = bytes(rng.choices(b"ACGT", k=380))
    graph = cp._POAGraph(backbone, 1.)
    queries = [backbone, backbone[7:], backbone[:-10], b"GG"+backbone]
    for _ in range(18):
        a, b, c = sorted(rng.sample(range(20, 350, 12), 3))
        queries.append(backbone[:a] + b"AAA" + backbone[a:b] + backbone[b+4:c] + b"T" + backbone[c+1:])
    slow = fast = 0.
    for seq in queries:
        with monkeypatch.context() as m:
            m.setattr(lattice, "has_poa_accel", lambda: False)
            t = perf_counter()
            expected = graph.align(seq)
            slow += perf_counter()-t
        t = perf_counter()
        mapping = graph.align(seq)
        fast += perf_counter()-t
        assert mapping == expected
        graph.add(seq, 1., mapping)
    print(f"{len(queries)} DAG alignments: Python {slow:.6f}s native {fast:.6f}s {slow/fast:.3f}x")
    assert fast < slow


def _inputs(root):
    rng = random.Random(27)
    a, b, c = (bytes(rng.choices(b"ACGT", k=750)) for _ in range(3))
    manifest = root / "design.tsv"
    manifest.write_text("construct_id\tfull_seq\n" + "".join(
        f"{d}\t{s.decode()}\n" for d, s in zip("ABC", (a, b, c))), encoding="ascii")
    chim = a[:300] + b[300:]
    seqs = [c, chim, b"N"*250, b, revcomp(chim), a, revcomp(c)] * 3
    fastq = root / "reads.fastq"
    fastq.write_bytes(b"".join(b"@r%d\n%s\n+\n%s\n" % (i, s, b"I"*len(s)) for i, s in enumerate(seqs)))
    return dict(manifest_path=manifest, fastq_path=fastq)


@pytest.mark.parametrize("cluster", [False, True])
def test_streaming_determinism(cluster, monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        args = _inputs(root)
        files = ["calls.jsonl.gz", "pipeline_summary.json"]
        if cluster:
            files.append("clusters.jsonl.gz")
        spills = []
        original = pipeline._spill

        def trace(scratch, groups, count):
            spills.append((scratch.root, count))
            return original(scratch, groups, count)

        monkeypatch.setattr(pipeline, "_spill", trace)
        baseline = None
        for workers, size in [(1, 5000), (2, 5000), (1, 8), (2, 3)]:
            out = root / f"out-{workers}-{size}"
            summary = pipeline.run_pipeline(**args, out_dir=out, cluster=cluster,
                                            workers=workers, chunk_size=size)
            assert summary["n_reads"] == 21
            outputs = [(out / name).read_bytes() for name in files]
            if baseline is None:
                baseline = outputs
                if cluster:
                    design = load_design_manifest(args["manifest_path"], num_fragments=15, split_points=None)
                    expected = cp.cluster_reads(iter_fastq(args["fastq_path"]), design.constructs,
                                                profile=pipeline.default_phred_profile_v3(), params=ADAPTIVE_V05)
                    assert [json.loads(line) for line in gzip.decompress(outputs[2]).splitlines()] == [
                        cp.cluster_to_json_dict(record) for record in expected]
                    assert summary["clustering"]["n_consensus"] >= 3
            assert outputs == baseline
            assert bool(spills) == (cluster and size < 21)
            assert all(not directory.exists() and count == 16 for directory, count in spills)
            spills.clear()


def test_invalid_sizes_and_cross_chunk_duplicate():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        args = _inputs(root)
        out = root / "out"
        for options in (dict(workers=0), dict(chunk_size=-1)):
            with pytest.raises(ValueError):
                pipeline.run_pipeline(**args, out_dir=out, **options)
        path = args["fastq_path"]
        path.write_bytes(path.read_bytes().replace(b"@r20\n", b"@r0\n"))
        for cluster in (False, True):
            with pytest.raises(ValueError, match="Duplicate FASTQ"):
                pipeline.run_pipeline(**args, out_dir=out, cluster=cluster, chunk_size=5)
            assert not list(out.iterdir())


def test_self_calibration_bounded_iterator():
    with tempfile.TemporaryDirectory() as tmp:
        args = _inputs(Path(tmp))
        design = load_design_manifest(args["manifest_path"], num_fragments=15, split_points=None)

        def reads():
            for i in range(2000):
                yield FastqRead(str(i), b"N", b"I", 40)
            pytest.fail("read beyond calibration sample")

        _, source, count = pipeline.self_calibrate_profile(reads(), design)
        assert (source, count) == ("default_phred_fallback", 0)
