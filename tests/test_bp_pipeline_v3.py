import gzip
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import pytest

from recomb_eval import bp_cal_v2 as cal
from recomb_eval import bp_cluster_polish, bp_lattice, bp_pipeline_v3 as pipeline, bp_walk_review as review
from recomb_eval import error_profile, params
from recomb_eval.io_preprocess import FastqRead, revcomp
from recomb_eval.reference import construct
from tests.test_bp_cal_v2 import COORDS, _synth_row
from tests.test_bp_fusion_v2 import _fake_tile, _panel_refs_and_profile


def _fit(mode="exact"):
    predictions, truths = zip(*[_synth_row(i, 4, False) for i in range(12)])
    for truth in truths:
        truth["events"][0]["equiv"] = [19, 22]
    return cal.fit_cal_v2(predictions, truths, COORDS, l2_grid=(1.0,), label_mode=mode)


def test_equiv_fit_and_legacy_validation():
    exact, equiv = _fit(), _fit("equiv")
    predictions, truths = zip(*[_synth_row(i, 4, False) for i in range(12)])
    assert cal.fit_cal_v2(predictions, truths, COORDS, l2_grid=(1.0,)) == exact
    assert exact["label_mode"] == "exact" and equiv["label_mode"] == "equiv"
    assert exact["models"]["points"]["bias"] < 0 < equiv["models"]["points"]["bias"]
    for task in ("cross", "path"):
        assert exact["models"][task] == equiv["models"][task]
    legacy = exact.copy()
    del legacy["label_mode"]
    assert cal.validate_cal_v2(legacy) == legacy
    with pytest.raises(ValueError, match="label_mode"):
        cal.validate_cal_v2(dict(legacy, label_mode=None))
    with pytest.raises(ValueError, match="label_mode"):
        _fit("approximate")


def test_truth_equivalence_precedence_and_native_bounds():
    refs = [construct("A", [b"A" * 20, b"T" * 20]),
            construct("B", [b"C" * 18 + b"AA", b"T" + b"G" * 19])]
    predictions, truths = zip(*[_synth_row(i, 20, False) for i in range(6)])
    for i, (row, truth) in enumerate(zip(predictions, truths)):
        row["integrated"]["selection"]["events"][0]["point"] = 17 + i
        truth["events"][0]["ranges"] = [[17, 22]]
    for constructs in (refs, {c.construct_id: c for c in refs}):
        _, data = cal._collect_task_data(predictions, truths, COORDS, constructs=constructs,
                                         label_mode="equiv")
        assert data["points"][1].tolist() == [0, 1, 1, 1, 1, 0]
    _, exact = cal._collect_task_data(predictions, truths, COORDS, constructs=refs)
    assert exact["points"][1].tolist() == [0, 0, 0, 1, 0, 0]
    truth = truths[0]["events"][0]
    truth["equiv"] = [17, 18]
    assert cal._truth_point_hit({"point": 17}, truth, "equiv", constructs)
    assert not cal._truth_point_hit({"point": 20}, truth, "equiv", constructs)
    assert cal._truth_point_hit({"point": 18}, {"equiv": [17, 18]}, "equiv", None)
    assert not cal._truth_point_hit({"point": None}, {}, "exact", None)
    spans = dict(cut=20, ranges=[[18, 19], [22, 24]])
    assert cal._truth_point_hit({"point": 22}, spans, "equiv", None)
    assert not cal._truth_point_hit({"point": 21}, spans, "equiv", None)
    assert not cal._truth_point_hit({"point": 22}, dict(spans, cut=5), "equiv", None)


def _fastq(path, reads):
    with path.open("w", encoding="ascii") as handle:
        for rid, seq, q in reads:
            handle.write(f"@{rid}\n{seq.decode()}\n+\n{q * len(seq)}\n")


def _inputs(d, parents, reads):
    manifest = d / "design.tsv"
    manifest.write_text("construct_id\tfull_seq\n" + "".join(
        f"{name}\t{seq.decode()}\n" for name, seq in parents.items()), encoding="ascii")
    _fastq(d / "reads.fastq", reads)
    return ["--manifest", str(manifest), "--fastq", str(d / "reads.fastq"), "--out-dir", str(d / "out")]


def _results(d):
    summary = json.loads((d / "out/pipeline_summary.json").read_text())
    with gzip.open(d / "out/calls.jsonl.gz", "rt") as handle:
        return summary, [json.loads(line) for line in handle]


@pytest.mark.parametrize("n,cluster", [(15, True), (8, True), (8, False)])
def test_cli_walk_negative_unknown_and_dual_views(n, cluster, monkeypatch):
    rng = random.Random(32)
    widths = [50] * n if n == 15 else [41, 58, 47, 54, 62, 39, 52, 47]
    length, cut = sum(widths), sum(widths[:4])
    parents = {d: bytes(rng.choices(b"ACGT", k=length)) for d in "ABC"}
    for name, base in zip("AB", (b"A", b"C")):
        parents[name] = parents[name][:cut-1] + base * 2 + parents[name][cut+1:]
    chim = parents["A"][:cut] + parents["B"][cut:]
    reads = [("sw", chim, "I"), ("rev", revcomp(chim), "I"),
             ("neg", parents["C"], "I"), ("unknown", b"N" * length, "I")]
    native_calls = set()

    def trace(name, fn):
        def wrapper(*args, **kwargs):
            native_calls.add(name)
            return fn(*args, **kwargs)
        return wrapper

    cut_kernel = "hmm_cut_window_affine_cpp" if bp_lattice.has_hmm_window_accel() else "hmm_arm_affine_cpp"
    for name in (cut_kernel, "hmm_single_parent_score_cpp"):
        monkeypatch.setattr(bp_lattice, name, trace(name, getattr(bp_lattice, name)))

    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        args = _inputs(d, parents, reads)
        if n == 8:
            lines = ["construct_id\tfragment_index\tfragment_seq"]
            for donor, seq in parents.items():
                start = 0
                for idx, width in enumerate(widths, 1):
                    lines.append(f"{donor}\t{idx}\t{seq[start:start + width].decode()}")
                    start += width
            (d / "design.tsv").write_text("\n".join(lines), encoding="ascii")
        igv = d / "igv"
        cal.save_cal_v2(_fit(), d / "cal.json")
        pipeline.main(args + ["--cluster" if cluster else "--no-cluster", "--export-igv", str(igv),
                              "--cal-model", str(d / "cal.json")])
        summary, rows = _results(d)
        assert summary["n_reads"] == 4
        assert summary["params_sha256"] == params.params_sha256(params.ADAPTIVE_V05)
        assert summary["panel_geometry"]["n_slots"] == n
        assert summary["panel_geometry"]["slot_len_min"] == min(widths)
        assert summary["profile_source"] == "default_phred"
        assert summary["fused_state"] == {"D": 1 if cluster else 2, "N": 1, "U": 1}
        assert summary["route"]["single_parent_glrt"] == 1
        assert summary["call"]["J"] == (1 if cluster else 2)
        assert summary["calibration_skipped"] == len(rows)
        assert all(row["calibration_skipped_reason"] for row in rows)
        assert (d / "out/clusters.jsonl.gz").is_file() == cluster
        if summary["hmm_accelerated"]:
            assert native_calls == {cut_kernel, "hmm_single_parent_score_cpp"}
        for row in rows:
            if row["fused_state"] == "D":
                assert row["route"] == ("clustered_walk" if cluster else "walk_hmm")
                event, = row["events"]
                assert event["native"] == [cut, cut] and event["point"] == cut
                assert sum(event["posterior"].values()) == pytest.approx(1)
            if row["fused_state"] == "N":
                assert row["single_parent_donor"] == "C"
        if cluster:
            assert summary["clustering"]["n_consensus"] == 1
            assert "XS:A:-" in (igv / "cluster_reads.sam").read_text()
        else:
            assert rows[1]["strand"] == "-"
        for file in ("igv_session.xml", "igv_panel_session.xml", "reads.fa.fai", "panel_52.fa.fai"):
            assert (igv / file).stat().st_size > 0
        assert "A->B|J|ordered|n=2" in (igv / "recomb_links.bedpe").read_text()
        assert len((igv / "slot_grid.bed").read_text().splitlines()) == 1 + n * len(rows)
        assert len((igv / "posterior.bedGraph").read_text().splitlines()) > 1


def test_tile_rescue_and_review_calibration():
    _, refs, prof = _panel_refs_and_profile()
    parents = {d: r.full_seq for d, r in refs.items()}
    genes = sorted(refs)
    fuzzy = bytearray(parents["Parent0"][:300] + parents["Parent1"][300:])
    for i in range(4, len(fuzzy), 9):
        fuzzy[i] = next(b for b in b"ACGT" if b != fuzzy[i])
    gap = parents["Parent0"][:300] + parents["Parent1"][400:]
    reads = [("fz", bytes(fuzzy), "0"), ("gap", gap, "I"), ("neg", parents["Parent2"], "I")]
    tiles = [
        _fake_tile(genes, [[4, 15, 15]] * 6 + [[15, 4, 15]] * 9, "Parent0", improvement=20),
        _fake_tile(genes, [[0, 14, 14]] * 6 + [[16] * 3] * 2 + [[14, 0, 14]] * 7, "Parent1",
                   status="gapped_chimera", chimeric=True, geneB="Parent1", missing=[7, 8], improvement=30),
        _fake_tile(genes, [[12, 12, 0]] * 15, "Parent2"),
    ]
    reviews = []
    for tile, (rid, seq, _) in zip(tiles, reads):
        tile.update(id=rid, length=len(seq))
        sel = dict(base_state="U", source="baseline", donors=[], events=[])
        reviews.append(dict(id=rid, length=len(seq), reason="ok", base_strand="+",
                            recovered=dict(id=rid, strand="+", selection=sel)))
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        args = _inputs(d, parents, reads)
        with gzip.open(d / "tiles.jsonl.gz", "wt") as handle:
            for tile in reversed(tiles):
                handle.write(json.dumps(tile) + "\n")
        (d / "reviews.jsonl").write_text("\n".join(map(json.dumps, reviews)))
        rank = dict(version=review.VERSION, n=1, weights=[0.0] * review.NF)
        (d / "rank.json").write_text(json.dumps(rank))
        error_profile.save_error_profile(prof, d / "profile.json")
        cal.save_cal_v2(_fit("equiv"), d / "cal.json")
        params.save_json(params.LEGACY_V041, d / "params.json")
        args += ["--tiles", str(d / "tiles.jsonl.gz"), "--cal-model", str(d / "cal.json"),
                 "--error-profile", str(d / "profile.json"), "--params", str(d / "params.json")]
        reviewed = args + ["--reviews", str(d / "reviews.jsonl"), "--rank", str(d / "rank.json")]
        pipeline.main(reviewed)
        summary, rows = _results(d)
        assert not summary["clustering"]["enabled"]
        assert summary["profile_source"] == "error_profile"
        assert summary["calibration_label_mode"] == "equiv"
        assert [r["route"] for r in rows] == ["joint_ordered_fuzzy", "joint_gapped", "single_parent_glrt"]
        assert all(0 < r["fusion_confidence_v2"]["cross"]["probability"] < 1 for r in rows)
        assert rows[0]["fusion_confidence_v2"]["points"][0]["probability"] > 0
        baseline = (d / "out/calls.jsonl.gz").read_bytes()
        pipeline.main(reviewed + ["--workers", "2", "--chunk-size", "1"])
        assert (d / "out/calls.jsonl.gz").read_bytes() == baseline
        assert _results(d) == (summary, rows)
        pipeline.main(args + ["--cluster"])
        _, rows = _results(d)
        by_read = {row["tile_read_id"]: row for row in rows}
        assert by_read["fz"]["route"] == "joint_ordered_fuzzy"
        assert by_read["neg"]["route"] == "single_parent_glrt"
        assert all("fusion_confidence_v2" in row for row in rows)


def test_consensus_uses_representative_tile_and_checks_all_member_ids():
    constructs, refs, profile = _panel_refs_and_profile()
    seq = refs["Parent2"].full_seq
    reads = [FastqRead(rid, raw, b"I" * len(raw), 40)
             for rid, raw in (("first", seq), ("r_1", revcomp(seq)))]
    tile = _fake_tile(sorted(refs), [[12, 12, 0]] * 15, "Parent2")
    tile.update(id="first", length=len(seq))
    tiles = {"first": tile, "r_1": dict(tile, id="r_1", strand="-")}
    clusters = bp_cluster_polish.cluster_reads(reads, constructs, profile=profile, tiles_by_id=tiles)
    assert len(clusters) == 1 and clusters[0].is_consensus
    row, = pipeline.score_clusters_or_reads(clusters, constructs, profile, tiles_by_id=tiles)
    assert row["route"] == "single_parent_glrt" and row["tile_read_id"] == "first"
    assert row["id"] == clusters[0].cluster_id
    with pytest.raises(ValueError, match="development read reused"):
        list(pipeline.score_clusters_or_reads(clusters, constructs, profile, tiles_by_id=tiles,
                                             cal_model=_fit()))


def test_negative_rejects_tied_donors_and_poor_fit(monkeypatch):
    _, refs, profile = _panel_refs_and_profile()
    seq = refs["Parent0"].full_seq
    pf = params.LEGACY_V041.path_fusion
    row = dict(fused_state="U", status="ok", strand="+", mean_error=0.01, blocks=[])
    monkeypatch.setattr(pipeline.hmm, "score_single_parent_hmm", lambda *a, **kw: (-23., 1.))
    pipeline._negative(row, ["Parent0", "Parent1"], seq, b"I" * len(seq), refs, profile, pf)
    assert row["fused_state"] == "U"
    monkeypatch.setattr(pipeline.hmm, "score_single_parent_hmm", lambda *a, **kw: (-23., 50.))
    pipeline._negative(row, ["Parent0"], seq, b"I" * len(seq), refs, profile, pf)
    assert row["fused_state"] == "U"


@pytest.mark.parametrize("suffix", ["tsv", "json"])
def test_control_labels_and_explicit_slot_count(suffix):
    rng = random.Random(1)
    parents = {d: bytes(rng.choices(b"ACGT", k=400)) for d in "AB"}
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        args = _inputs(d, parents, [("neg", parents["A"], "I")])
        labels = d / f"labels.{suffix}"
        labels.write_text('{"neg":"A"}' if suffix == "json" else "id\tparent\nneg\tA\n")
        pipeline.main(args + ["--control-fastq", str(d / "reads.fastq"), "--control-labels", str(labels),
                              "--num-fragments", "8", "--no-cluster"])
        summary, rows = _results(d)
        assert summary["profile_source"] == "controls"
        assert summary["panel_geometry"]["n_slots"] == 8
        assert rows[0]["fused_state"] == "N"
