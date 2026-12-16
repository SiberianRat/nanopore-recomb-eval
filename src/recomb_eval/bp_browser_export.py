"""Standard Genome Browser export (IGV View A: Read/Consensus + View B: Panel) for recombination calls."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from . import bp_cluster_polish as cp
from . import bp_cut_hmm as hmm
from . import bp_fusion_v2 as fv2
from . import bp_walk_cli as old
from .error_profile import ErrorProfileV2, ErrorProfileV3, as_v3, load_error_profile
from .io_preprocess import iter_fastq
from .panel_geometry import derive_panel_geometry
from .reference import load_design_manifest


# Okabe-Ito + Tableau high-contrast colorblind-friendly RGB palette
_DONOR_PALETTE: tuple[str, ...] = (
    "31,119,180",
    "255,127,14",
    "44,160,44",
    "214,39,40",
    "148,103,189",
    "140,86,75",
    "227,119,194",
    "23,190,207",
    "188,189,34",
    "0,114,178",
    "230,159,0",
    "86,180,233",
    "0,158,115",
    "204,121,167",
    "213,94,0",
    "68,170,153",
    "51,34,136",
    "170,68,153",
)

CALL_RGB: dict[str, str] = {
    "J": "44,160,44",     # Green: formal junction-localized
    "I": "214,39,40",     # Red: internal template switch
    "B": "255,127,14",    # Orange: ambiguous boundary / internal
    "U": "127,127,127",   # Gray: unresolved
}

DELETION_RGB = {
    "recomb_skip": "230,159,0",
    "intra_deletion": "213,94,0",
    "truncation_5p": "86,180,233",
    "truncation_3p": "204,121,167",
}


def _deletion_bed(chrom, start, end, deletion, strand, rid):
    kind = deletion["kind"]
    label = f"{kind}|{deletion['donor']}|{deletion['length']}bp|{rid}"
    return f"{chrom}\t{start}\t{end}\t{label}\t0\t{strand}\t{start}\t{end}\t{DELETION_RGB[kind]}"


def donor_rgb(donor_id: str) -> str:
    """Deterministic high-contrast RGB string 'R,G,B' for any donor ID."""
    digest = hashlib.sha256(donor_id.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "little") % len(_DONOR_PALETTE)
    return _DONOR_PALETTE[idx]


def write_fasta_and_fai(
    records: list[tuple[str, bytes | str]],
    fa_path: Path,
    *,
    line_width: int = 80,
) -> Path:
    """Write FASTA using '\n' endings and matching samtools-compatible .fai index."""
    fa_path.parent.mkdir(parents=True, exist_ok=True)
    fai_path = Path(f"{fa_path}.fai")
    fai_lines: list[str] = []

    with open(fa_path, "wb") as fa_f:
        offset = 0
        for name, raw_seq in records:
            seq = raw_seq.encode("ascii") if isinstance(raw_seq, str) else bytes(raw_seq)
            header = f">{name}\n".encode("ascii")
            fa_f.write(header)
            offset += len(header)

            seq_len = len(seq)
            if seq_len == 0:
                fai_lines.append(f"{name}\t0\t{offset}\t0\t1\n")
                continue

            line_bases = min(line_width, seq_len) if line_width > 0 else seq_len
            line_bytes = line_bases + 1
            fai_lines.append(f"{name}\t{seq_len}\t{offset}\t{line_bases}\t{line_bytes}\n")

            for pos in range(0, seq_len, line_width):
                chunk = seq[pos:pos + line_width] + b"\n"
                fa_f.write(chunk)
                offset += len(chunk)

    with open(fai_path, "wb") as fai_f:
        fai_f.write("".join(fai_lines).encode("ascii"))

    return fai_path


def _xml_indent(elem: ET.Element, level: int = 0) -> None:
    indent = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = indent + "  "
        for sub in elem:
            _xml_indent(sub, level + 1)
        if not sub.tail or not sub.tail.strip():
            sub.tail = indent
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = indent


def _write_igv_session_xml(
    xml_path: Path,
    genome_rel: str,
    tracks: list[dict[str, str]],
    *,
    locus: str | None = None,
) -> Path:
    """Write a valid relative-path IGV Session XML document."""
    root = ET.Element("Session", genome=genome_rel, version="8")
    if locus:
        root.set("locus", locus)

    resources = ET.SubElement(root, "Resources")
    for tr in tracks:
        ET.SubElement(resources, "Resource", path=tr["path"])

    panel = ET.SubElement(root, "Panel", name="DataPanel")
    for tr in tracks:
        attrib = {
            "id": tr["path"],
            "name": tr["name"],
            "visible": "true",
            "displayMode": tr.get("displayMode", "EXPANDED"),
        }
        if "height" in tr:
            attrib["height"] = tr["height"]
        if "renderer" in tr:
            attrib["renderer"] = tr["renderer"]
        ET.SubElement(panel, "Track", attrib)

    seq_panel = ET.SubElement(root, "Panel", name="SequencePanel")
    ET.SubElement(seq_panel, "Track", id="Reference sequence", name="Reference sequence", visible="true")

    _xml_indent(root)
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    xml_path.write_bytes(xml_bytes + b"\n")
    return xml_path


def _merge_half_open_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted((s, e) for s, e in spans if e > s)
    merged: list[tuple[int, int]] = []
    for s, e in ordered:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _spans_to_bed12(ranges: list[list[int]] | list[tuple[int, int]], point: int | None, seq_len: int) -> tuple[int, int, int, int, int, list[int], list[int]]:
    """Convert inclusive breakpoint ranges + MAP point into valid UCSC/IGV BED12 geometry."""
    if seq_len <= 0:
        return 0, 1, 0, 1, 1, [1], [0]
    raw_spans: list[tuple[int, int]] = []
    for rg in ranges or []:
        lo, hi = int(rg[0]), int(rg[1])
        if lo > hi:
            lo, hi = hi, lo
        s = min(seq_len - 1, max(0, lo))
        e = min(seq_len, max(s + 1, hi + 1))
        raw_spans.append((s, e))
    if not raw_spans:
        p = 0 if point is None else min(seq_len - 1, max(0, int(point)))
        raw_spans = [(p, min(seq_len, p + 1))]

    merged = _merge_half_open_spans(raw_spans)
    chrom_start = merged[0][0]
    chrom_end = merged[-1][1]

    if point is not None:
        t_start = min(chrom_end - 1, max(chrom_start, int(point)))
        t_end = min(chrom_end, t_start + 1)
    else:
        t_start, t_end = chrom_start, min(chrom_end, chrom_start + 1)

    sizes = [e - s for s, e in merged]
    starts = [s - chrom_start for s, _ in merged]
    return chrom_start, chrom_end, t_start, t_end, len(merged), sizes, starts


def _grid_coords(record, refs, fallback):
    """Prefer explicit read coordinates, then native slots in the inferred path."""
    coords = record.get("slot_coords")
    if coords is not None:
        return coords
    if not refs:
        return fallback
    donors = record.get("tile_path") or record.get("donors") or []
    ends = record.get("slot_ends") or []
    first = next(iter(refs.values())).split_coords
    if donors and len(donors) == len(ends) + 1 and all(d in refs for d in donors):
        bounds = [0, *ends, len(first)]
        if all(0 <= a < b <= len(first) for a, b in zip(bounds, bounds[1:])):
            spans = []
            pos = 0
            for donor, a, b in zip(donors, bounds, bounds[1:]):
                for lo, hi in refs[donor].split_coords[a:b]:
                    spans.append((pos, pos + hi - lo))
                    pos += hi - lo
            return spans
    blocks = record.get("blocks") or []
    donor = record.get("construct_id") or record.get("donor") or record.get("best_gene")
    if donor is None:
        donor = blocks[0].get("donor") if blocks else donors[0] if donors else None
    return refs[donor].split_coords if donor in refs else first


def export_read_view(
    records: list[dict[str, Any]],
    out_dir: Path,
    *,
    slot_width: int = 50,
    num_slots: int = 15,
    constructs=None,
    slot_coords=None,
) -> dict[str, Path]:
    """Export View A (Read/Consensus-centric) IGV files into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if constructs is not None:
        constructs = getattr(constructs, "constructs", constructs)
        constructs = list(constructs.values() if isinstance(constructs, dict) else constructs)
    refs = {c.construct_id: c for c in constructs or []}
    if refs:
        num_slots = derive_panel_geometry(refs).n_slots
    if slot_width <= 0 or num_slots <= 0:
        raise ValueError("slot_width and num_slots must be positive")
    fallback = [(i * slot_width, (i + 1) * slot_width) for i in range(num_slots)]
    custom = refs or slot_coords is not None or any(r.get("slot_coords") is not None for r in records)
    grid_name = "Slot Grid" if custom else f"Slot Grid ({slot_width}bp)"
    fa_records: list[tuple[str, bytes]] = []
    seg_lines: list[str] = ['track name="Donor Segments" description="Donor origin segments" itemRgb="On"']
    bp_lines: list[str] = ['track name="Breakpoint Posteriors" description="MAP point & HPD spans" itemRgb="On"']
    grid_lines: list[str] = [f'track name="{grid_name}" description="Reference slot coordinates" itemRgb="On"']
    bg_lines: list[str] = ['track type=bedGraph name="Cut Posterior" description="Pair-HMM P(cut=p)" visibility=full autoScale=off viewLimits=0.0:1.0']

    sam_refs: list[tuple[str, int]] = []
    sam_rgs: list[str] = []
    sam_alns: list[str] = []
    read_dels = []

    for rec in records:
        rid = str(rec["id"])
        seq = rec["seq"].encode("ascii") if isinstance(rec["seq"], str) else bytes(rec["seq"])
        seq_len = len(seq)
        if seq_len == 0:
            continue
        strand = rec.get("strand") or "+"
        if strand not in ("+", "-"):
            strand = "+"
        fa_records.append((rid, seq))
        for deletion in rec.get("deletions") or []:
            a, b = deletion.get("read_start"), deletion.get("read_end")
            if (deletion.get("kind") in DELETION_RGB and a is not None and b is not None
                    and 0 <= a <= b <= seq_len):
                # A cut, including a 3' end at seq_len, needs one visible BED base.
                start = min(a, seq_len - 1)
                read_dels.append(_deletion_bed(rid, start, max(start + 1, b), deletion, strand, rid))

        # 1. Half-open slot grid, clipped to the oriented read.
        coords = rec.get("slot_coords")
        if coords is None:
            coords = slot_coords if slot_coords is not None else _grid_coords(rec, refs, fallback)
        previous = 0
        for s_idx, (gs, ge) in enumerate(coords):
            if type(gs) is not int or type(ge) is not int or not previous <= gs < ge:
                raise ValueError(f"Invalid slot coordinates for {rid}")
            previous = ge
            if gs >= seq_len:
                break
            ge = min(seq_len, ge)
            rgb = "220,220,220" if (s_idx % 2 == 0) else "185,185,185"
            grid_lines.append(f"{rid}\t{gs}\t{ge}\tS{s_idx + 1}\t0\t+\t{gs}\t{ge}\t{rgb}")

        # 2. Donor segment BED9
        for b_idx, blk in enumerate(rec.get("blocks") or []):
            bs = max(0, min(seq_len - 1, int(blk["start"])))
            be = max(bs + 1, min(seq_len, int(blk["end"])))
            donor = str(blk["donor"])
            score = min(1000, max(100, int(blk.get("count", 10)) * 40))
            seg_lines.append(
                f"{rid}\t{bs}\t{be}\t{donor}_B{b_idx + 1}\t{score}\t{strand}\t{bs}\t{be}\t{donor_rgb(donor)}"
            )

        # 3. Breakpoints BED12 + merged posterior.bedGraph
        post_by_pos: dict[int, float] = {}
        for ev_idx, ev in enumerate(rec.get("events") or []):
            if ev.get("status") not in (None, "ok"):
                continue
            call = str(ev.get("call") or "U")
            left_d = ev.get("left", "?")
            right_d = ev.get("right", "?")
            kind = ev.get("kind", "unk")
            point = ev.get("point")
            ranges = ev.get("ranges") or ([] if point is None else [[int(point), int(point)]])
            cs, ce, ts, te, cnt, sizes, starts = _spans_to_bed12(ranges, point, seq_len)
            label = f"{left_d}->{right_d}|{call}|{kind}|w={ev.get('hpd_width', ce - cs)}"
            score = min(1000, max(0, int(round(1000.0 * float(ev.get("junction_mass") or 0.5)))))
            bp_lines.append(
                f"{rid}\t{cs}\t{ce}\t{label}\t{score}\t{strand}\t{ts}\t{te}\t"
                f"{CALL_RGB.get(call, CALL_RGB['U'])}\t{cnt}\t"
                f"{','.join(str(x) for x in sizes)}\t{','.join(str(x) for x in starts)}"
            )
            post = ev.get("posterior") or {}
            for k_pos, prob in post.items():
                p = int(k_pos)
                if 0 <= p < seq_len and float(prob) > 0.0:
                    post_by_pos[p] = min(1.0, max(post_by_pos.get(p, 0.0), float(prob)))

        for p in sorted(post_by_pos):
            val = post_by_pos[p]
            if val >= 1e-4:
                bg_lines.append(f"{rid}\t{p}\t{p + 1}\t{val:.6f}")

        # 4. Member SAM alignments (already consensus-oriented -> FLAG 0, XS tag for original strand)
        alns = rec.get("member_alignments") or []
        if alns:
            sam_refs.append((rid, seq_len))
            sam_rgs.append(f"@RG\tID:{rid}\tSM:{rid}")
            for aln in alns:
                a_seq = aln.seq if hasattr(aln, "seq") else aln["seq"]
                a_qual = aln.qual if hasattr(aln, "qual") else aln["qual"]
                a_seq_s = a_seq.decode("ascii") if isinstance(a_seq, bytes) else str(a_seq)
                a_qual_s = a_qual.decode("ascii") if isinstance(a_qual, bytes) else str(a_qual)
                a_rid = aln.read_id if hasattr(aln, "read_id") else aln["read_id"]
                a_str = aln.strand if hasattr(aln, "strand") else aln["strand"]
                a_cig = aln.cigar if hasattr(aln, "cigar") else aln["cigar"]
                a_ed = aln.edit_distance if hasattr(aln, "edit_distance") else aln["edit_distance"]
                if len(a_qual_s) != len(a_seq_s):
                    a_qual_s = "*"
                sam_alns.append(
                    f"{a_rid}\t0\t{rid}\t1\t60\t{a_cig}\t*\t0\t0\t{a_seq_s}\t{a_qual_s}\t"
                    f"NM:i:{int(a_ed)}\tXS:A:{a_str}\tRG:Z:{rid}"
                )

    fa_path = out_dir / "reads.fa"
    fai_path = write_fasta_and_fai(fa_records, fa_path)

    seg_path = out_dir / "segments.bed"
    seg_path.write_text("\n".join(seg_lines) + "\n", encoding="utf-8", newline="\n")

    bp_path = out_dir / "breakpoints.bed"
    bp_path.write_text("\n".join(bp_lines) + "\n", encoding="utf-8", newline="\n")

    grid_path = out_dir / "slot_grid.bed"
    grid_path.write_text("\n".join(grid_lines) + "\n", encoding="utf-8", newline="\n")

    bg_path = out_dir / "posterior.bedGraph"
    bg_path.write_text("\n".join(bg_lines) + "\n", encoding="utf-8", newline="\n")

    paths: dict[str, Path] = {
        "reads.fa": fa_path,
        "reads.fa.fai": fai_path,
        "segments.bed": seg_path,
        "breakpoints.bed": bp_path,
        "slot_grid.bed": grid_path,
        "posterior.bedGraph": bg_path,
    }

    tracks: list[dict[str, str]] = [
        {"path": "breakpoints.bed", "name": "Breakpoint HPD & MAP", "displayMode": "EXPANDED", "height": "80"},
        {"path": "posterior.bedGraph", "name": "Cut Posterior", "displayMode": "COLLAPSED", "height": "70", "renderer": "BAR_CHART"},
        {"path": "segments.bed", "name": "Donor Segments", "displayMode": "EXPANDED", "height": "60"},
        {"path": "slot_grid.bed", "name": grid_name, "displayMode": "COLLAPSED", "height": "30"},
    ]

    if read_dels:
        name = "read_deletions.bed"
        paths[name] = out_dir / name
        paths[name].write_text('track name="Read Deletions" itemRgb="On"\n' + "\n".join(read_dels) + "\n",
                               encoding="utf-8", newline="\n")
        tracks.append({"path": name, "name": "Read Deletions", "displayMode": "EXPANDED", "height": "60"})

    if sam_alns:
        sam_path = out_dir / "cluster_reads.sam"
        sam_header = ["@HD\tVN:1.6\tSO:unsorted"]
        sam_header.extend(f"@SQ\tSN:{sn}\tLN:{ln}" for sn, ln in sam_refs)
        sam_header.extend(sam_rgs)
        sam_path.write_text("\n".join([*sam_header, *sam_alns]) + "\n", encoding="utf-8", newline="\n")
        paths["cluster_reads.sam"] = sam_path
        tracks.append({"path": "cluster_reads.sam", "name": "Cluster Member Reads", "displayMode": "EXPANDED", "height": "180"})

    locus = f"{fa_records[0][0]}:1-{len(fa_records[0][1])}" if fa_records else None
    xml_path = _write_igv_session_xml(out_dir / "igv_session.xml", "reads.fa", tracks, locus=locus)
    paths["igv_session.xml"] = xml_path
    return paths


def export_panel_view(
    records: list[dict[str, Any]],
    constructs,
    out_dir: Path,
) -> dict[str, Path]:
    """Export View B (52-parent panel-axis) IGV files into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_records: list[tuple[str, bytes]] = []
    slots_lines: list[str] = ['track name="Panel Slots" description="Native fragments per construct" itemRgb="On"']
    construct_lens: dict[str, int] = {}

    for c in constructs:
        cid = c.construct_id
        c_seq = c.full_seq
        c_len = len(c_seq)
        construct_lens[cid] = c_len
        panel_records.append((cid, c_seq))
        base_rgb = donor_rgb(cid)
        for s_idx, (ss, se) in enumerate(c.split_coords):
            rgb = base_rgb if (s_idx % 2 == 0) else "160,160,160"
            slots_lines.append(f"{cid}\t{ss}\t{se}\t{cid}_S{s_idx + 1}\t0\t+\t{ss}\t{se}\t{rgb}")

    # Aggregate junctions -> BEDPE & 1-bp density -> bedGraph
    link_agg: dict[tuple[str, str, int, int, str, str], int] = defaultdict(int)
    density: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    by_call = {call: defaultdict(lambda: defaultdict(int)) for call in "JIB"}
    del_density = defaultdict(lambda: defaultdict(int))
    del_rows = []

    for rec in records:
        weight = int(rec.get("cluster_size", 1))
        spans = defaultdict(list)
        for deletion in rec.get("deletions") or []:
            donor = deletion.get("donor")
            if donor not in construct_lens or deletion.get("kind") not in DELETION_RGB:
                continue
            a, b = max(0, deletion["start"]), min(construct_lens[donor], deletion["end"])
            if a < b:
                spans[donor].append((a, b))
                line = _deletion_bed(donor, a, b, deletion, "+", rec.get("id", "."))
                del_rows.append((donor, a, b, line))
        for donor, intervals in spans.items():
            for a, b in _merge_half_open_spans(intervals):
                for p in range(a, b):
                    del_density[donor][p] += weight
        for ev in rec.get("events") or []:
            if ev.get("status") not in (None, "ok"):
                continue
            ld = ev.get("left")
            rd = ev.get("right")
            if ld not in construct_lens or rd not in construct_lens:
                continue
            native = ev.get("native")
            if native and len(native) >= 2 and native[0] is not None and native[1] is not None:
                l_pos, r_pos = int(native[0]), int(native[1])
            elif ev.get("point") is not None:
                l_pos = r_pos = int(ev["point"])
            else:
                continue
            l_pos = max(0, min(construct_lens[ld] - 1, l_pos))
            r_pos = max(0, min(construct_lens[rd] - 1, r_pos))
            call = str(ev.get("call") or "U")
            kind = str(ev.get("kind") or "unk")
            link_agg[(ld, rd, l_pos, r_pos, call, kind)] += weight
            density[ld][l_pos] += weight
            density[rd][r_pos] += weight
            if call in by_call:
                by_call[call][ld][l_pos] += weight
                by_call[call][rd][r_pos] += weight

    bedpe_lines: list[str] = [
        "#chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tname\tscore\tstrand1\tstrand2"
    ]
    for (ld, rd, lp, rp, call, kind), cnt in sorted(
        link_agg.items(), key=lambda kv: (-kv[1], kv[0])
    ):
        name = f"{ld}->{rd}|{call}|{kind}|n={cnt}"
        bedpe_lines.append(
            f"{ld}\t{lp}\t{lp + 1}\t{rd}\t{rp}\t{rp + 1}\t{name}\t{cnt}\t+\t+"
        )

    fa_path = out_dir / "panel_52.fa"
    fai_path = write_fasta_and_fai(panel_records, fa_path)

    slots_path = out_dir / "panel_slots.bed"
    slots_path.write_text("\n".join(slots_lines) + "\n", encoding="utf-8", newline="\n")

    bedpe_path = out_dir / "recomb_links.bedpe"
    bedpe_path.write_text("\n".join(bedpe_lines) + "\n", encoding="utf-8", newline="\n")

    paths = {}
    graphs = []

    def add_graph(filename, name, data, header):
        paths[filename] = out_dir / filename
        with paths[filename].open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(f"track type=bedGraph {header}\n")
            for cid in sorted(data):
                for p, count in sorted(data[cid].items()):
                    handle.write(f"{cid}\t{p}\t{p + 1}\t{count}\n")
        graphs.append(dict(path=filename, name=name, displayMode="COLLAPSED", height="80", renderer="BAR_CHART"))

    add_graph("breakpoint_density.bedGraph", "Breakpoint Density", density,
              'name="Panel Breakpoint Density" description="Weighted switch counts across panel"')
    for call, data in by_call.items():
        name = f"Breakpoint Density {call}"
        add_graph(f"breakpoint_density_{call}.bedGraph", name, data, f'name="{name}" color={CALL_RGB[call]}')
    add_graph("deletion_density.bedGraph", "Deletion Density", del_density, 'name="Deletion Density"')
    paths["deletions.bed"] = out_dir / "deletions.bed"
    with paths["deletions.bed"].open("w", encoding="utf-8", newline="\n") as handle:
        handle.write('track name="Structural Deletions" itemRgb="On"\n')
        for _, _, _, line in sorted(del_rows):
            handle.write(line + "\n")

    locus = f"{panel_records[0][0]}:1-{len(panel_records[0][1])}" if panel_records else None
    xml_path = _write_igv_session_xml(
        out_dir / "igv_panel_session.xml",
        "panel_52.fa",
        [
            *graphs,
            {"path": "deletions.bed", "name": "Structural Deletions", "displayMode": "EXPANDED", "height": "80"},
            {"path": "recomb_links.bedpe", "name": "Recombination Junctions", "displayMode": "EXPANDED", "height": "120"},
            {"path": "panel_slots.bed", "name": "Reference Slots", "displayMode": "COLLAPSED", "height": "50"},
        ],
        locus=locus,
    )

    return {
        "panel_52.fa": fa_path,
        "panel_52.fa.fai": fai_path,
        "panel_slots.bed": slots_path,
        "recomb_links.bedpe": bedpe_path,
        **paths,
        "igv_panel_session.xml": xml_path,
    }


def records_from_clustered_hmm(hmm_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert run_clustered_hmm output dicts to browser-export records."""
    out: list[dict[str, Any]] = []
    for row in hmm_rows:
        cl: cp.ClusterRecord = row["cluster"]
        out.append({
            "id": cl.cluster_id,
            "seq": cl.consensus_seq,
            "strand": row.get("strand") or cl.strand or "+",
            "cluster_size": cl.cluster_size,
            "blocks": row.get("blocks") or [],
            "events": row.get("events") or [],
            "deletions": row.get("deletions") or [],
            "member_alignments": list(cl.member_alignments),
        })
    return out


def _blocks_from_fusion_row(row: dict[str, Any], seq_len: int, slot_coords=None) -> list[dict[str, Any]]:
    integrated = row.get("integrated") or {}
    sel = integrated.get("selection") or {}
    blks = sel.get("blocks") or []
    if blks and all("start" in b and "end" in b and "donor" in b for b in blks):
        return blks
    donors = sel.get("donors") or row.get("tile_path") or []
    events = sel.get("events") or row.get("selected_events") or []
    if donors and len(donors) == len(events) + 1 and all(e.get("point") is not None for e in events):
        pts = [int(e["point"]) for e in events]
        if all(0 < p < seq_len for p in pts) and all(a < b for a, b in zip(pts, pts[1:])):
            bounds = [0, *pts, seq_len]
            return [
                {"donor": d, "start": bounds[i], "end": bounds[i + 1], "count": 10}
                for i, d in enumerate(donors)
            ]
    slot_ends = row.get("slot_ends") or []
    bounds = [0, *slot_ends, len(slot_coords or ())]
    if (donors and len(donors) == len(bounds) - 1
            and all(a < b for a, b in zip(bounds, bounds[1:]))):
        out = []
        for d, sa, sb in zip(donors, bounds, bounds[1:]):
            out.append({
                "donor": d,
                "start": min(seq_len - 1, slot_coords[sa][0]),
                "end": min(seq_len, slot_coords[sb - 1][1]),
                "count": (sb - sa) * 2,
            })
        return out
    if donors:
        step = max(1, seq_len // len(donors))
        return [
            {"donor": d, "start": i * step, "end": seq_len if i == len(donors) - 1 else (i + 1) * step, "count": 5}
            for i, d in enumerate(donors)
        ]
    return []


def _uniform_fallback_posterior(ev: dict[str, Any], seq_len: int) -> dict[int, float]:
    pts: list[int] = []
    for rg in (ev.get("ranges") or []):
        lo, hi = int(rg[0]), int(rg[1])
        if lo > hi:
            lo, hi = hi, lo
        for p in range(max(0, lo), min(seq_len, hi + 1)):
            pts.append(p)
    if not pts and ev.get("point") is not None:
        p = int(ev["point"])
        if 0 <= p < seq_len:
            pts = [p]
    if not pts:
        return {}
    w = 1.0 / len(pts)
    return {p: w for p in pts}


def records_from_fusion_rows(
    fusion_rows: list[dict[str, Any]],
    fastq_by_id: dict[str, Any],
    constructs,
    *,
    profile: ErrorProfileV2 | ErrorProfileV3 | None = None,
) -> list[dict[str, Any]]:
    """Convert v1/v2 fusion JSONL rows + FASTQ reads (+ optional profile for HMM posteriors) to browser records."""
    old._init(constructs, False)
    refs = old._walk.refs
    prof3 = as_v3(profile) if profile is not None else None
    out: list[dict[str, Any]] = []

    for row in fusion_rows:
        rid = str(row["id"])
        fq = fastq_by_id.get(rid)
        if fq is None:
            continue
        seq_u = fq.sequence.upper()
        qual = fq.quality
        strand = row.get("strand")
        ori = old._orient(seq_u, qual, None)
        if ori is not None and (strand not in ("+", "-") or ori[4] == strand):
            oseq, oqual, _, _, chosen_strand = ori
        elif strand == "-":
            from .io_preprocess import revcomp
            oseq, oqual, chosen_strand = revcomp(seq_u), qual[::-1], "-"
        else:
            oseq, oqual, chosen_strand = seq_u, qual, "+"

        slot_coords = _grid_coords(row, refs, None)
        blocks = _blocks_from_fusion_row(row, len(oseq), slot_coords)
        integrated = row.get("integrated") or {}
        sel = integrated.get("selection") or {}
        raw_events = sel.get("events") or row.get("selected_events") or []

        walk_pairs: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
        if prof3 is not None and any(
            not (isinstance(ev.get("posterior"), dict) and ev["posterior"])
            for ev in raw_events
        ):
            if len(blocks) >= 2 and all("x" in b and "y" in b and "start" in b and "end" in b for b in blocks):
                cand_blocks = blocks
            else:
                prop = old._walk.propose(oseq, oqual, 0, len(oseq))
                cand_blocks = prop.get("blocks") or []
            for ba, bb in zip(cand_blocks, cand_blocks[1:]):
                pair = (str(ba.get("donor")), str(bb.get("donor")))
                if pair not in walk_pairs and all(k in ba and k in bb for k in ("x", "y", "start", "end")):
                    walk_pairs[pair] = (ba, bb)

        events_out: list[dict[str, Any]] = []
        for ev in raw_events:
            ev_c = dict(ev)
            if "status" not in ev_c:
                ev_c["status"] = "ok"
            if "call" not in ev_c or ev_c["call"] is None:
                ev_c["call"] = row.get("junction_call") or "U"
            has_post = isinstance(ev_c.get("posterior"), dict) and len(ev_c["posterior"]) > 0
            if not has_post and prof3 is not None and ev_c.get("status") == "ok":
                pair = (str(ev_c.get("left")), str(ev_c.get("right")))
                if pair in walk_pairs:
                    ba, bb = walk_pairs[pair]
                    h_res = hmm.localize_hmm(refs, oseq, oqual, ba, bb, prof3, affine=True)
                    if h_res.get("status") == "ok" and h_res.get("posterior"):
                        ev_c["posterior"] = h_res["posterior"]
                        if ev_c["call"] == "U":
                            ev_c["call"] = fv2.classify_junction_call(h_res)
                if not ev_c.get("posterior"):
                    ev_c["posterior"] = _uniform_fallback_posterior(ev_c, len(oseq))
            events_out.append(ev_c)

        out.append({
            "id": rid,
            "seq": oseq,
            "slot_coords": slot_coords,
            "strand": chosen_strand,
            "cluster_size": 1,
            "blocks": blocks,
            "events": events_out,
            "deletions": row.get("deletions") or [],
            "member_alignments": [],
        })
    return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--clusters", type=Path, default=None, help="Clustered JSONL/JSONL.gz from bp_cluster_polish")
    parser.add_argument("--fusion", type=Path, default=None, help="Per-read fusion JSONL/JSONL.gz")
    parser.add_argument("--fastq", type=Path, default=None, help="FASTQ/FASTQ.gz matching --fusion")
    parser.add_argument("--error-profile", type=Path, default=None, help="ErrorProfile JSON for Pair-HMM posterior track")
    parser.add_argument("--max-reads", type=int, default=0)
    parser.add_argument("--read-ids", type=str, default=None, help="Comma-separated IDs or path to ID list file")
    parser.add_argument("--view", choices=("both", "read", "panel"), default="both")
    parser.add_argument("--num-fragments", type=int, default=15)
    args = parser.parse_args(argv)

    if not args.clusters and not (args.fusion and args.fastq):
        parser.error("Provide either --clusters or both --fusion and --fastq")

    design = load_design_manifest(args.manifest, num_fragments=args.num_fragments, split_points=None)
    constructs = design.constructs
    prof = load_error_profile(args.error_profile) if args.error_profile else None

    keep_ids: set[str] | None = None
    if args.read_ids:
        p = Path(args.read_ids)
        if p.exists():
            keep_ids = {line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()}
        else:
            keep_ids = {tok.strip() for tok in args.read_ids.split(",") if tok.strip()}

    if args.clusters:
        clusters = cp.load_clusters_jsonl(args.clusters)
        if keep_ids is not None:
            clusters = [c for c in clusters if c.cluster_id in keep_ids or any(m in keep_ids for m in c.member_ids)]
        if args.max_reads > 0:
            clusters = clusters[:args.max_reads]
        if prof is not None:
            hmm_rows = cp.run_clustered_hmm(clusters, constructs, prof)
            records = records_from_clustered_hmm(hmm_rows)
        else:
            # Export blocks via walk without HMM posterior
            old._init(constructs, False)
            records = []
            for cl in clusters:
                prop = old._walk.propose(cl.consensus_seq, cl.consensus_qual, 0, len(cl.consensus_seq))
                records.append({
                    "id": cl.cluster_id,
                    "seq": cl.consensus_seq,
                    "strand": cl.strand or "+",
                    "cluster_size": cl.cluster_size,
                    "blocks": prop.get("blocks") or [],
                    "events": [],
                    "member_alignments": list(cl.member_alignments),
                })
    else:
        f_rows = _read_jsonl(args.fusion)
        if keep_ids is not None:
            f_rows = [r for r in f_rows if str(r.get("id")) in keep_ids]
        if args.max_reads > 0:
            f_rows = f_rows[:args.max_reads]
        target_ids = {str(r["id"]) for r in f_rows}
        fq_map = {}
        for fq in iter_fastq(args.fastq):
            rid = fq.read_id.decode("utf-8") if isinstance(fq.read_id, bytes) else str(fq.read_id)
            if rid in target_ids:
                fq_map[rid] = fq
        records = records_from_fusion_rows(f_rows, fq_map, constructs, profile=prof)

    if args.view in ("both", "read"):
        export_read_view(records, args.out_dir, constructs=constructs)
    if args.view in ("both", "panel"):
        export_panel_view(records, constructs, args.out_dir)


if __name__ == "__main__":
    main()
