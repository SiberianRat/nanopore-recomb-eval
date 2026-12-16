"""Extraction, weighted summaries, IGV sessions and offline figures."""

import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path
from random import Random
import re
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import pytest

from recomb_eval import bp_browser_export as browser
from recomb_eval import bp_cluster_polish as cp
from recomb_eval import bp_deletions as de
from recomb_eval import bp_pipeline_v3 as pipeline
from recomb_eval import bp_stats_viz as viz
from recomb_eval.adaptive_thresholds import derive_min_struct_del_len
from recomb_eval.io_preprocess import FastqRead, revcomp
from recomb_eval.panel_geometry import derive_panel_geometry
from recomb_eval.params import LEGACY_V041 as CFG
from recomb_eval.reference import construct


def _panel():
    rng = Random(7)
    refs = {k: construct(k, [bytes(rng.choices(b"ACGT", k=50)) for _ in range(5)]) for k in "AB"}
    return refs, pipeline.default_phred_profile_v3(), derive_panel_geometry(refs)


def _read(seq):
    return FastqRead("r", seq, b"I" * len(seq), 0)


def _event(a, b, call="J", kind="skip", mass=.75):
    return dict(status="ok", kind=kind, call=call, point=a, native=[a, b],
                left="A", right="B", junction_mass=mass, gap=b-a)


def _rows():
    refs, profile, geom = _panel()
    ev = _event(50, 100)
    row = dict(id="r", seq=b"A"*200, length=200, cluster_size=3, events=[ev],
               blocks=[dict(donor="A", start=0, end=50), dict(donor="B", start=50, end=200)],
               truncation_5p=12, truncation_3p=18)
    row["deletions"] = de.extract_deletions(row, None, refs, profile, geom, CFG)
    other = dict(id="s", seq=b"C"*250, events=[_event(150, 90, "I", "return", .1),
                                               _event(51, 51, "B", "ordered", .25),
                                               dict(status="masked_deletion", call="U", junction_mass=1)])
    return [row, other]


def test_skip_validity_truncation_and_missing_slots():
    refs, profile, geom = _panel()
    skip = _event(50, 100)
    row = dict(length=190, events=[skip, dict(skip, status="high_cost"), dict(skip, right="X"),
                                  dict(skip, native=None), _event(90, 50), _event(50, 55, kind="ordered")],
               blocks=[dict(donor="A"), dict(donor="B")], truncation_5p=11, truncation_3p=12,
               tile=dict(missing=[2, 4]), tile_path=["A", "B"], slot_ends=[2])
    result = de.extract_deletions(row, None, refs, profile, geom, CFG)
    assert result[0] == dict(kind="recomb_skip", donor="A", start=50, end=100, length=50,
                             hp_bin=None, slots=[2], read_start=50, read_end=50)
    assert result[1] == dict(kind="truncation_3p", donor="B", start=238, end=250, length=12,
                             hp_bin=None, slots=[5], read_start=190, read_end=190)
    assert len(result) == 3 and result[2]["donor"] == "B" and result[2]["slots"] == [4]
    row.update(truncation_5p=12, truncation_3p=11, events=[_event(50, 100, kind="ordered")])
    result = de.extract_deletions(row, None, refs, profile, geom, CFG)
    assert result[1] == dict(kind="truncation_5p", donor="A", start=0, end=12, length=12,
                             hp_bin=None, slots=[1], read_start=0, read_end=0)
    cfg = replace(CFG, path_fusion=replace(CFG.path_fusion, neg_end_proj_slack=8))
    assert not any(d["kind"].startswith("truncation") for d in de.extract_deletions(
        row, None, refs, profile, geom, cfg))


def test_block_net_gap_and_homopolymer_threshold():
    refs, profile, geom = _panel()
    refs["A"] = construct("A", [b"C"*50] * 5)
    profile = replace(profile, p_del_ext=(.05, .05, .05, .05, .6))
    mins = derive_min_struct_del_len(profile, geom.total_len_median, CFG.clustering.min_del_alpha)
    assert mins[4] > mins[0]
    left = dict(donor="A", start=0, end=60, x=0, y=60)
    right = dict(donor="A", start=63, end=100, x=63 + mins[4], y=100 + mins[4])
    row = dict(blocks=[left, right])
    assert de.extract_deletions(row, None, refs, profile, geom, CFG) == [
        dict(kind="intra_deletion", donor="A", start=60, end=63+mins[4], length=mins[4],
             hp_bin=4, slots=[2], read_start=60, read_end=63)]
    right["x"] -= 1
    assert not de.extract_deletions(row, None, refs, profile, geom, CFG)


@pytest.mark.parametrize("strand,negative", [("+", False), ("-", True)])
def test_internal_alignment_and_read_mapping(strand, negative):
    refs, profile, geom = _panel()
    a = refs["A"].full_seq
    seq = b"G"*12 + a[10:70] + a[88:-10] + b"T"*6
    row = dict(strand=strand, fused_state="N" if negative else "D", core_span=[12, len(seq)-6],
               blocks=[dict(donor="A", x=10, y=240, start=12, end=len(seq)-6)])
    read = _read(seq if strand == "+" else revcomp(seq))
    assert de.extract_deletions(row, read, refs, profile, geom, CFG) == [
        dict(kind="intra_deletion", donor="A", start=70, end=88, length=18,
             hp_bin=2, slots=[2], read_start=72, read_end=72)]
    jitter = a[:70] + a[71:]
    assert not de.extract_deletions(dict(fused_state="N", blocks=[dict(donor="A")]),
                                    _read(jitter), refs, profile, geom, CFG)


def test_stage6_projection_survives_scoring():
    refs, profile, _ = _panel()
    seq = refs["A"].full_seq
    cl = cp.polish_cluster("cl", (), "+", [dict(id="m", seq=seq, qual=b"I"*len(seq))])
    cl = replace(cl, core_span=(3, 247), truncation_5p=14, truncation_3p=17)
    row, raw = pipeline.score_clusters_or_reads([cl, _read(seq)], list(refs.values()), profile)
    assert row["core_span"] == [3, 247]
    assert (row["truncation_5p"], row["truncation_3p"]) == (14, 17)
    assert {d["kind"] for d in row["deletions"]} == set(de.KINDS[2:])
    assert raw["deletions"] == [] and raw["core_span"] == [0, len(seq)]


def test_tile_alignment_uses_native_cut_and_maps_prior_insertion():
    refs, profile, geom = _panel()
    a, b = refs["A"].full_seq, refs["B"].full_seq
    seq = a[:20] + b"TTT" + a[20:70] + a[88:150] + b[150:]
    row = dict(blocks=[dict(donor="A", start=0, end=135), dict(donor="B", start=135, end=len(seq))],
               events=[dict(_event(150, 150, kind="ordered"), point=135)])
    deletion, = de.extract_deletions(row, _read(seq), refs, profile, geom, CFG)
    assert (deletion["start"], deletion["end"], deletion["read_start"], deletion["read_end"]) == (70, 88, 73, 73)


def test_weighting_tables_and_determinism():
    refs, profile, geom = _panel()
    stats = de.compute_distribution_stats(iter(_rows()), list(refs.values()), profile, geom)
    assert (stats["total_reads"], stats["total_calls"]) == (4, 2)
    assert stats["expected_j_count"] == pytest.approx(2.6)
    for mode, weight, denom in zip(de.MODES, (3, 1), (4, 2)):
        bp, dels = stats["breakpoints"][mode], stats["deletions"][mode]
        assert bp["by_call"] == dict(J=weight, I=1, B=1, U=1)
        assert sum(d["total"] for d in bp["by_slot"]) == weight + 2
        assert len(bp["by_slot"]) == len(dels["by_slot"]) == geom.n_slots
        assert [d["pos"] for d in bp["density_1bp"]] == [50, 51, 150]
        assert bp["boundary_offset_hist"][25]["count"] == weight + 1
        assert bp["donor_transitions"][0]["count"] == weight + 2
        assert [d["gap"] for d in bp["gap_hist"]["bins"]] == [-60, 0, 50]
        assert dels["by_kind"] == dict(recomb_skip=weight, intra_deletion=0,
                                       truncation_5p=weight, truncation_3p=weight)
        assert dels["recomb_return_count"] == 1
        assert dels["by_slot"][1]["coverage_rate"] == dels["deletion_rate"] == weight/denom
        assert all(d["coverage_rate"] == weight/denom for d in dels["density_1bp"])
        assert dels["truncation_3p_hist"] == [dict(length=18, count=weight)]
        assert len(dels["density_1bp"]) == 80
    with TemporaryDirectory() as tmp:
        paths = de.write_distribution_tables(stats, Path(tmp))
        assert json.loads(paths["distribution_stats.json"].read_text()) == stats
        before = {k: p.read_bytes() for k, p in paths.items()}
        de.write_distribution_tables(stats, Path(tmp))
        assert before == {k: p.read_bytes() for k, p in paths.items()}
        for filename, fields in [
            ("breakpoint_distribution.tsv", "weight_mode slot pos_bp total J I B U top_donor_pair"),
            ("deletion_distribution.tsv", "weight_mode kind donor start end length slots read_count cluster_count"),
        ]:
            with paths[filename].open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                assert reader.fieldnames == fields.split()
                rows = list(reader)
                assert len(rows) == 6 and {r["weight_mode"] for r in rows} == set(de.MODES)
                if filename.startswith("deletion"):
                    assert all((r["read_count"], r["cluster_count"]) == ("3", "1") for r in rows)


def test_mixed_width_normalization_and_overlapping_coverage():
    _, profile, _ = _panel()
    refs = [construct("A", [b"A"*30, b"C"*70]), construct("B", [b"G"*60, b"T"*40])]
    geom = derive_panel_geometry(refs)
    d = dict(kind="intra_deletion", donor="A", start=0, end=30, length=30)
    row = dict(events=[_event(30, 60, kind="ordered")], deletions=[d, dict(d, kind="truncation_5p")])
    stats = de.compute_distribution_stats([row], refs, profile, geom)
    assert stats["breakpoints"]["read_weighted"]["density_1bp"][0]["pos"] == 50
    dels = stats["deletions"]["read_weighted"]
    assert len(dels["density_1bp"]) == 50 and dels["by_slot"][0]["total"] == 2
    assert all(p["total"] == p["coverage_rate"] == 1 for p in dels["density_1bp"])


def test_native_igv_track_coordinates_and_sessions():
    refs, _, _ = _panel()
    rows = _rows()
    rows[0]["deletions"].append(dict(rows[0]["deletions"][0], kind="intra_deletion", read_start=-1))
    with TemporaryDirectory() as tmp:
        paths = browser.export_panel_view(rows, list(refs.values()), Path(tmp))
        xml = ET.parse(paths["igv_panel_session.xml"])
        for name in ["deletions.bed", "deletion_density.bedGraph",
                     *(f"breakpoint_density_{c}.bedGraph" for c in "JIB")]:
            assert xml.find(f".//Resource[@path='{name}']") is not None
            track = xml.find(f".//Track[@id='{name}']")
            data = paths[name].read_text().splitlines()[1:]
            assert data
            if name.endswith(".bed"):
                assert track.get("displayMode") == "EXPANDED"
                assert all(len(line.split("\t")) == 9 for line in data)
                assert {line.split("\t")[-1] for line in data} == set(browser.DELETION_RGB.values())
            else:
                assert track.get("renderer") == "BAR_CHART"
                if name == "deletion_density.bedGraph":
                    assert len(data) == 80 and "A\t50\t51\t3" in data
                if "_J." in name:
                    assert data == ["A\t50\t51\t3", "B\t100\t101\t3"]
        read = browser.export_read_view(rows, Path(tmp))
        xml = ET.parse(read["igv_session.xml"])
        assert xml.find(".//Track[@id='read_deletions.bed']") is not None
        bed = read["read_deletions.bed"].read_text().splitlines()[1:]
        assert [line.split("\t")[1:3] for line in bed] == [["50","51"], ["0","1"], ["199","200"]]
        assert "read_deletions.bed" not in browser.export_read_view(rows[1:], Path(tmp)/"empty")


@pytest.mark.parametrize("empty", [True, False])
def test_offline_svg_html_without_matplotlib(empty, monkeypatch):
    refs, profile, geom = _panel()
    rows = [] if empty else _rows()
    if rows:
        rows[1]["events"][0]["right"] = "</script><script>https://example.invalid</script>"
    stats = de.compute_distribution_stats(rows, refs, profile, geom)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with TemporaryDirectory() as tmp:
        paths = viz.export_stats_visualizations(stats, geom, Path(tmp))
        assert len(paths) == 4
        for name in viz.NAMES:
            root = ET.fromstring(paths[name + ".svg"].read_bytes())
            assert root.tag.endswith("}svg") and len(root) > 15
        html = paths["recomb_stats_report.html"].read_text(encoding="utf-8")
        assert not re.search(r"https?://", html)
        data = re.search(r'<script type="application/json" id="stats">(.*?)</script>', html).group(1)
        assert json.loads(data) == stats
        assert all(label in html for label in ["Read-weighted", "Cluster-weighted", "pointermove",
                                               'id="call"', 'id="kind"', "bpSearch", "delSearch", "<svg"])


def test_pipeline_dual_exports_and_cli():
    rng = Random(32)
    parents = {k: bytes(rng.choices(b"ACGT", k=750)) for k in "ABC"}
    chim = parents["A"][:300] + parents["B"][350:]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest, fastq = root/"design.tsv", root/"reads.fastq"
        manifest.write_text("construct_id\tfull_seq\n" + "".join(
            f"{k}\t{v.decode()}\n" for k,v in parents.items()), encoding="ascii")
        fastq.write_text("".join(f"@r{i}\n{seq.decode()}\n+\n{'I'*len(seq)}\n"
                                 for i,seq in enumerate([chim, revcomp(chim), parents["C"][16:-23]])),
                         encoding="ascii")
        out, igv, stats_dir = root/"out", root/"igv", root/"stats"
        summary = pipeline.run_pipeline(manifest_path=manifest, fastq_path=fastq, out_dir=out,
                                        export_igv_dir=igv, export_stats_dir=stats_dir)
        with gzip.open(out/"calls.jsonl.gz", "rt") as stream:
            calls = [json.loads(line) for line in stream]
        assert all("deletions" in row for row in calls)
        assert json.loads((out/"pipeline_summary.json").read_text()) == summary
        stats = json.loads((stats_dir/"distribution_stats.json").read_text())
        assert stats["total_reads"] == 3 and stats["total_calls"] == len(calls)
        assert stats["expected_j_count"] == summary["expected_j_count"]
        assert stats["breakpoints"]["read_weighted"]["by_call"] == summary["call_read_weighted"]
        assert stats["deletions"]["read_weighted"]["by_kind"] == summary["deletions_by_kind"]
        assert summary["deletions_by_kind"]["recomb_skip"] == 2
        assert summary["deletions_by_kind"]["truncation_3p"] == 1
        assert (igv/"read_deletions.bed").is_file() and (igv/"deletions.bed").is_file()
        assert (stats_dir/"recomb_stats_report.html").is_file()
        pipeline.main(["--manifest", str(manifest), "--fastq", str(fastq), "--out-dir", str(root/"single"),
                       "--no-cluster", "--export-stats", str(root/"cli")])
        assert json.loads((root/"cli/distribution_stats.json").read_text())["total_calls"] == 3

