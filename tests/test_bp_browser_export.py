from collections import defaultdict
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree as ET

from recomb_eval import (
    bp_browser_export as be,
    bp_cluster_polish as cp,
    error_profile as ep,
)
from recomb_eval.io_preprocess import FastqRead
from recomb_eval.reference import load_design_manifest


def _make_panel(seed=404):
    rng = random.Random(seed)
    slots = [(i, i + 50) for i in range(0, 750, 50)]
    constructs = []
    for idx in range(4):
        seq = bytearray(rng.choice(b"ACGT") for _ in range(750))
        if idx == 0:
            seq[280:330] = (b"ACGT" * 13)[:50]
        elif idx == 1:
            seq[280:330] = (b"TGCA" * 13)[:50]
        constructs.append(SimpleNamespace(construct_id=f"Parent{idx}", full_seq=bytes(seq), split_coords=slots))
    return constructs


def _cigar_ref_qry_lens(cigar: str) -> tuple[int, int]:
    rl = ql = 0
    for ln, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar):
        v = int(ln)
        if op in ("M", "=", "X"):
            rl += v
            ql += v
        elif op in ("I", "S"):
            ql += v
        elif op in ("D", "N"):
            rl += v
    return rl, ql


def test_fasta_and_fai_byte_offsets():
    records = [
        ("R_LONG", b"ACGT" * 41 + b"A"),  # 165 bp (2 full 80-bp lines + 5 bp)
        ("R_EXACT", b"GATTACA" * 11 + b"GAT"),  # 80 bp exact line
        ("R_SHORT", b"TTCCA" * 11),  # 55 bp
    ]
    with TemporaryDirectory() as tmp:
        fa = Path(tmp) / "reads.fa"
        fai = be.write_fasta_and_fai(records, fa, line_width=80)
        assert fai.exists()
        raw_fa = fa.read_bytes()
        fai_lines = [l for l in fai.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(fai_lines) == 3

        for (exp_name, exp_seq), line in zip(records, fai_lines):
            name, length_s, offset_s, lb_s, lbytes_s = line.split("\t")
            length = int(length_s)
            offset = int(offset_s)
            lb = int(lb_s)
            lbytes = int(lbytes_s)
            assert name == exp_name
            assert length == len(exp_seq)
            assert lbytes == lb + 1

            # Reconstruct exact sequence bytes via binary seek using .fai offsets
            rebuilt = bytearray()
            pos = offset
            rem = length
            while rem > 0:
                take = min(rem, lb)
                rebuilt.extend(raw_fa[pos:pos + take])
                pos += lbytes
                rem -= take
            assert bytes(rebuilt) == exp_seq


def test_read_view_bed_bedgraph_sam_and_xml():
    constructs = _make_panel()
    seq_a = constructs[0].full_seq[:300] + constructs[1].full_seq[300:]
    # Member 1 matches consensus, Member 2 has a 1-bp insertion and mismatch
    m1_seq = seq_a
    m1_qual = b"I" * len(m1_seq)
    m2_seq = seq_a[:120] + b"G" + seq_a[120:450] + (b"T" if seq_a[450:451] != b"T" else b"A") + seq_a[451:]
    m2_qual = b"H" * len(m2_seq)

    records = [
        {
            "id": "CL_00001",
            "seq": seq_a,
            "strand": "+",
            "cluster_size": 3,
            "blocks": [
                {"donor": "Parent0", "start": 0, "end": 295, "x": 0, "y": 295, "count": 12},
                {"donor": "Parent1", "start": 304, "end": 750, "x": 304, "y": 750, "count": 14},
            ],
            "events": [
                {
                    "left": "Parent0",
                    "right": "Parent1",
                    "status": "ok",
                    "call": "B",
                    "kind": "joint",
                    "point": 300,
                    "ranges": [[296, 297], [300, 302]],
                    "hpd_width": 5,
                    "junction_mass": 0.62,
                    "posterior": {296: 0.15, 297: 0.10, 300: 0.55, 301: 0.12, 302: 0.08},
                }
            ],
            "member_alignments": [
                cp.MemberAlignment("read_pos", "+", f"{len(seq_a)}M", 0, m1_seq, m1_qual),
                cp.MemberAlignment("read_ins", "-", f"120M1I{len(seq_a) - 120}M", 2, m2_seq, m2_qual),
            ],
        },
        {
            "id": "CL_00002",
            "seq": constructs[2].full_seq,
            "strand": "-",
            "cluster_size": 1,
            "blocks": [{"donor": "Parent2", "start": 0, "end": 750, "x": 0, "y": 750, "count": 20}],
            "events": [],
            "member_alignments": [],
        },
    ]

    with TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "view_a"
        paths = be.export_read_view(records, out_dir)
        for key in ("reads.fa", "reads.fa.fai", "segments.bed", "breakpoints.bed", "posterior.bedGraph", "slot_grid.bed", "cluster_reads.sam", "igv_session.xml"):
            assert paths[key].exists()

        # BED9 segments
        seg_rows = [l.split("\t") for l in paths["segments.bed"].read_text(encoding="utf-8").splitlines() if not l.startswith("track")]
        assert len(seg_rows) == 3
        assert seg_rows[0][8] == be.donor_rgb("Parent0")
        assert seg_rows[1][8] == be.donor_rgb("Parent1")
        for row in seg_rows:
            assert len(row) == 9
            assert 0 <= int(row[1]) < int(row[2]) <= 750

        # BED12 breakpoints (2 disjoint HPD blocks [296,298) and [300,303))
        bp_rows = [l.split("\t") for l in paths["breakpoints.bed"].read_text(encoding="utf-8").splitlines() if not l.startswith("track")]
        assert len(bp_rows) == 1
        bp = bp_rows[0]
        assert len(bp) == 12
        cs, ce, ts, te = int(bp[1]), int(bp[2]), int(bp[6]), int(bp[7])
        cnt = int(bp[9])
        sizes = [int(v) for v in bp[10].split(",")]
        starts = [int(v) for v in bp[11].split(",")]
        assert cs == 296 and ce == 303
        assert cs <= ts < te <= ce
        assert ts == 300 and te == 301
        assert bp[8] == be.CALL_RGB["B"]
        assert cnt == 2
        assert sizes == [2, 3]
        assert starts == [0, 4]
        assert starts[0] == 0 and starts[-1] + sizes[-1] == ce - cs

        # bedGraph sorted non-overlapping per contig
        bg_rows = [l.split("\t") for l in paths["posterior.bedGraph"].read_text(encoding="utf-8").splitlines() if not l.startswith("track")]
        assert len(bg_rows) == 5
        last_end_by_chr = defaultdict(lambda: -1)
        for chrom, s_s, e_s, val_s in bg_rows:
            s, e, val = int(s_s), int(e_s), float(val_s)
            assert s >= last_end_by_chr[chrom]
            assert e > s
            assert 0.0 < val <= 1.0
            last_end_by_chr[chrom] = e

        # SAM validation
        sam_lines = paths["cluster_reads.sam"].read_text(encoding="utf-8").splitlines()
        sq = {ln.split("\t")[1].split(":", 1)[1]: int(ln.split("\t")[2].split(":", 1)[1]) for ln in sam_lines if ln.startswith("@SQ")}
        assert sq == {"CL_00001": 750}
        alns = [ln.split("\t") for ln in sam_lines if not ln.startswith("@")]
        assert len(alns) == 2
        for a in alns:
            flag = int(a[1])
            assert flag == 0
            rname = a[2]
            cigar = a[5]
            seq_s = a[9]
            qual_s = a[10]
            assert len(seq_s) == len(qual_s)
            rl, ql = _cigar_ref_qry_lens(cigar)
            assert rl == sq[rname]
            assert ql == len(seq_s)
            assert any(tag.startswith("NM:i:") for tag in a[11:])
            assert any(tag.startswith("XS:A:") for tag in a[11:])

        # XML validation & relative resource existence
        root = ET.fromstring(paths["igv_session.xml"].read_text(encoding="utf-8"))
        assert root.attrib["genome"] == "reads.fa"
        res_paths = [el.attrib["path"] for el in root.findall("./Resources/Resource")]
        assert "cluster_reads.sam" in res_paths
        for rp in res_paths:
            assert (out_dir / rp).exists()


def test_panel_view_tracks_and_xml():
    constructs = _make_panel()
    records = [
        {
            "id": "CL_00001",
            "seq": constructs[0].full_seq[:300] + constructs[1].full_seq[300:],
            "strand": "+",
            "cluster_size": 5,
            "blocks": [],
            "events": [{"left": "Parent0", "right": "Parent1", "status": "ok", "call": "J", "kind": "joint", "native": [300, 300], "point": 300}],
        },
        {
            "id": "CL_00002",
            "seq": constructs[0].full_seq[:300] + constructs[1].full_seq[300:],
            "strand": "-",
            "cluster_size": 2,
            "blocks": [],
            "events": [{"left": "Parent0", "right": "Parent1", "status": "ok", "call": "J", "kind": "joint", "native": [300, 300], "point": 300}],
        },
    ]

    with TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "view_b"
        paths = be.export_panel_view(records, constructs, out_dir)
        slot_rows = [l.split("\t") for l in paths["panel_slots.bed"].read_text(encoding="utf-8").splitlines() if not l.startswith("track")]
        assert len(slot_rows) == 15 * len(constructs)

        bedpe_rows = [l.split("\t") for l in paths["recomb_links.bedpe"].read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
        assert len(bedpe_rows) == 1
        assert len(bedpe_rows[0]) == 10
        assert bedpe_rows[0][0] == "Parent0" and bedpe_rows[0][3] == "Parent1"
        assert int(bedpe_rows[0][7]) == 7  # aggregated score 5 + 2

        dens_rows = [l.split("\t") for l in paths["breakpoint_density.bedGraph"].read_text(encoding="utf-8").splitlines() if not l.startswith("track")]
        assert len(dens_rows) == 2
        assert all(int(r[3]) == 7 for r in dens_rows)

        root = ET.fromstring(paths["igv_panel_session.xml"].read_text(encoding="utf-8"))
        assert root.attrib["genome"] == "panel_52.fa"
        for el in root.findall("./Resources/Resource"):
            assert (out_dir / el.attrib["path"]).exists()


def test_browser_export_cli_both_modes():
    constructs = _make_panel()
    chim = constructs[0].full_seq[:300] + constructs[1].full_seq[300:]

    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        manifest = d / "manifest.tsv"
        manifest.write_text(
            "construct_id\tfull_seq\n" + "\n".join(f"{c.construct_id}\t{c.full_seq.decode()}" for c in constructs) + "\n",
            encoding="utf-8",
        )
        refs_obj = load_design_manifest(manifest, num_fragments=15, split_points=None)
        ctrl = [FastqRead(f"k_{i}", constructs[i % 4].full_seq, b"I" * 750, 40.0) for i in range(12)]
        prof3 = ep.fit_from_controls_v3(ctrl, refs_obj, labels={f"k_{i}": f"Parent{i % 4}" for i in range(12)}, use_edlib=False)
        prof_path = d / "prof3.json"
        ep.save_error_profile(prof3, prof_path)

        # 1. Clustered mode CLI
        cl_rec = cp.ClusterRecord(
            cluster_id="CL_00001",
            topology_sig=("walk", "Parent0", "Parent1"),
            strand="+",
            cluster_size=2,
            is_consensus=True,
            consensus_seq=chim,
            consensus_qual=b"I" * len(chim),
            member_ids=("r1", "r2"),
            member_alignments=(
                cp.MemberAlignment("r1", "+", f"{len(chim)}M", 0, chim, b"I" * len(chim)),
                cp.MemberAlignment("r2", "-", f"{len(chim)}M", 0, chim, b"I" * len(chim)),
            ),
            mean_raw_error=0.01,
            mean_consensus_error=0.001,
            split_vetoes=0,
        )
        cl_path = d / "clusters.jsonl.gz"
        cp.save_clusters_jsonl([cl_rec], cl_path)

        out_cl = d / "igv_cl"
        be.main(["--manifest", str(manifest), "--clusters", str(cl_path), "--error-profile", str(prof_path), "--out-dir", str(out_cl)])
        assert (out_cl / "igv_session.xml").exists()
        assert (out_cl / "igv_panel_session.xml").exists()
        assert (out_cl / "cluster_reads.sam").exists()
        bg_cl = [l for l in (out_cl / "posterior.bedGraph").read_text(encoding="utf-8").splitlines() if not l.startswith("track")]
        assert len(bg_cl) >= 1

        # 2. Fusion + FASTQ mode CLI
        fq_path = d / "reads.fastq"
        fq_path.write_text(f"@read_1\n{chim.decode()}\n+\n{'I' * len(chim)}\n", encoding="utf-8")
        fusion_path = d / "fusion.jsonl"
        fusion_row = {
            "id": "read_1",
            "strand": "+",
            "integrated": {
                "selection": {
                    "donors": ["Parent0", "Parent1"],
                    "blocks": [
                        {"donor": "Parent0", "start": 0, "end": 280, "x": 0, "y": 280, "count": 15},
                        {"donor": "Parent1", "start": 320, "end": 750, "x": 320, "y": 750, "count": 15},
                    ],
                    "events": [
                        {"left": "Parent0", "right": "Parent1", "point": 300, "ranges": [[300, 300]], "native": [300, 300], "kind": "joint", "hpd_width": 1}
                    ],
                }
            },
        }
        fusion_path.write_text(json.dumps(fusion_row) + "\n", encoding="utf-8")

        out_fus = d / "igv_fus"
        be.main([
            "--manifest", str(manifest),
            "--fusion", str(fusion_path),
            "--fastq", str(fq_path),
            "--error-profile", str(prof_path),
            "--out-dir", str(out_fus),
        ])
        assert (out_fus / "igv_session.xml").exists()
        assert (out_fus / "igv_panel_session.xml").exists()
        assert not (out_fus / "cluster_reads.sam").exists()
        bg_fus = [l for l in (out_fus / "posterior.bedGraph").read_text(encoding="utf-8").splitlines() if not l.startswith("track")]
        assert len(bg_fus) >= 1
