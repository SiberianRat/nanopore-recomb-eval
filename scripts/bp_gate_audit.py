"""Audit positive disagreements between updated and Professor calls."""

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path


FIELDS = (
    "barcode id updated prof relation teacher_status reason mosaic_strand unsafe_flags conflicting_slots "
    "repeated_slots evidence_recomputed E_single E_split improvement junction rel_improve divergence "
    "professor_gate first_gate professor_marker_counts"
).split()


def compact(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def audit_evidence(row, diag):
    qc, teacher, ev = (diag.get(k) or {} for k in ("qc", "teacher", "evidence"))
    conflicting = ev.get("conflicting_slots") or []
    repeated = ev.get("repeated_slots") or []
    flags = []
    if row["reason"] == "conflicting_evidence":
        opposite = {"+": "-", "-": "+"}.get(row["strand"])
        conditions = (
            ("global_poor", qc.get("global_poor")),
            ("conflicting_slots", conflicting),
            ("repeated_slots", repeated),
            ("opposite_strand", opposite is not None and opposite in
             (qc.get("strand"), teacher.get("strand"), row.get("mosaic_strand"))),
            ("terminal_basis", row["chain_basis"] in
             ("incompatible_terminal_evidence", "global_quality_incompatible_switch_path")),
        )
        flags = [name for name, active in conditions if active]
        if not flags:
            raise ValueError(f"{row['id']}: conflicting_evidence has no unsafe flags")
    markers = teacher.get("slot_dists")
    counts = "" if markers is None else compact(Counter(
        gene for _, gene, best, second in markers if best <= 12 and second - best >= 2
    ))
    return dict(unsafe_flags="|".join(flags), conflicting_slots=compact(conflicting),
                repeated_slots=compact(repeated), professor_marker_counts=counts)


def audit_read_evidence(row, diag, read, parents, window_for, new_chain):
    recomputed = 0
    if row["reason"] == "conflicting_evidence" and not (diag.get("evidence") or {}).get("votes"):
        if read is None:
            raise ValueError(f"{row['id']}: missing shard read for evidence replay")
        window = window_for(read, diag, parents)
        if window is not None:
            strand, lo, hi, _ = window
            if strand != row["strand"]:
                raise ValueError(f"{row['id']}: window strand {strand} != paired strand {row['strand']}")
            evidence = new_chain().assess(read, strand, lo, hi)
            diag = dict(diag, evidence=evidence)
            recomputed = 1
    return dict(audit_evidence(row, diag), evidence_recomputed=recomputed)


def make_detector(ref, fragments):
    from scfvrecomb.detect import Detector

    class Capture(Detector):
        def _intact(self, insert, strand, slot_dist):
            self.distances[strand] = slot_dist
            return super()._intact(insert, strand, slot_dist)

    detector = Capture(str(ref), str(fragments))
    detector.distances = {}
    return detector


def replay(detector, sequence, row):
    detector.distances.clear()
    call = detector.classify(sequence)
    if call.status != "full_length" or call.chimeric:
        raise ValueError(f"{row['id']}: Professor intact call did not reproduce")
    expected = row.get("teacher_improvement")
    if expected not in (None, "") and not math.isclose(float(expected), call.improvement):
        raise ValueError(f"{row['id']}: replay improvement {call.improvement} != {expected}")
    out = {k: getattr(call, k) for k in ("E_single", "E_split", "improvement", "junction")}
    j = call.junction
    if not j:
        return dict(out, professor_gate="no_split", first_gate="no_split")
    if not isinstance(j, int) or not 1 <= j <= 14:
        raise ValueError(f"{row['id']}: invalid junction {j}")
    distances = detector.distances
    slots = next(iter(distances.values())) if len(distances) == 1 else distances[call.strand]
    if len(slots) != 15:
        raise ValueError(f"{row['id']}: expected 15 distance rows, found {len(slots)}")
    indices = range(j) if j <= 7 else range(j, 15)
    parent = call.geneA if j <= 7 else call.geneB
    best_col = detector.genes.index(call.best_gene)
    parent_col = detector.genes.index(parent)
    short_dist = sum(slots[i][parent_col] for i in indices)
    rel = sum(slots[i][best_col] for i in indices) - short_dist
    divergence = short_dist / sum(len(detector.gene_slots[parent][i]) for i in indices)
    failed = [name for name, active in (
        ("switch_margin", call.improvement < detector.switch_margin),
        ("short_improve_min", rel < detector.short_improve_min),
        ("short_div_max", divergence > detector.short_div_max),
    ) if active]
    if not failed:
        raise ValueError(f"{row['id']}: intact call with junction {j} failed no gate")
    return dict(out, rel_improve=rel, divergence=divergence,
                professor_gate="|".join(failed), first_gate=failed[0])


def mark(seen, rid, source):
    if rid in seen:
        raise ValueError(f"{source}: duplicate target ID {rid}")
    seen.add(rid)


def audit(root, barcode, ref, fragments, out, manifest):
    from types import SimpleNamespace

    from recomb_eval.bp_joint import SlotChain, _window
    from recomb_eval.io_preprocess import iter_fastq
    from recomb_eval.reference import load_design_manifest

    design = load_design_manifest(manifest, num_fragments=15, split_points=None)
    parents = {p.construct_id: p for p in design.constructs}

    def new_chain():
        return SlotChain(SimpleNamespace(constructs=list(parents.values())))

    rows = {}
    with gzip.open(root / "stats" / barcode / "paired.tsv.gz", "rt", encoding="utf-8") as src:
        for row in csv.DictReader(src, delimiter="\t"):
            if row["updated"] != row["prof"] and "D" in (row["updated"], row["prof"]):
                rid = row["id"]
                if rid in rows:
                    raise ValueError(f"paired.tsv.gz: duplicate target ID {rid}")
                rows[rid] = {k: row[k] for k in (
                    "id", "updated", "prof", "teacher_status", "reason", "strand",
                    "chain_basis", "relation")}
                rows[rid].update(barcode=barcode, teacher_improvement=row.get("teacher_improvement"))
    reads, hypotheses, base_reads = set(), set(), set()
    detector = None
    for path in sorted((root / "shards").glob(f"{barcode}_*.fastq")):
        needed_reads = {}
        for read in iter_fastq(str(path)):
            rid = read.read_id
            if rid not in rows:
                continue
            mark(reads, rid, path)
            row = rows[rid]
            if row["reason"] == "conflicting_evidence":
                needed_reads[rid] = read
            if (row["updated"], row["prof"], row["teacher_status"]) == ("D", "N", "full_length"):
                if detector is None:
                    detector = make_detector(ref, fragments)
                row.update(replay(detector, read.sequence.decode("ascii"), row))
        base = root / "base" / path.stem
        tsv_path = base / "reads.tsv"
        with tsv_path.open(encoding="utf-8", newline="") as src:
            for base_row in csv.DictReader(src, delimiter="\t"):
                rid = base_row["id"]
                if rid in rows:
                    mark(base_reads, rid, tsv_path)
                    rows[rid]["mosaic_strand"] = base_row["mosaic_strand"]
        json_path = base / "hypotheses.jsonl"
        with json_path.open(encoding="utf-8") as src:
            for line in src:
                hypothesis = json.loads(line)
                rid = hypothesis["id"]
                if rid in rows:
                    mark(hypotheses, rid, json_path)
                    if rid not in base_reads:
                        raise ValueError(f"{tsv_path}: missing target ID {rid}")
                    row = rows[rid]
                    diag = hypothesis.get("diagnostics") or {}
                    row.update(audit_read_evidence(row, diag, needed_reads.get(rid),
                                                   parents, _window, new_chain))
    for label, seen in (("FASTQ", reads), ("reads.tsv", base_reads), ("hypotheses", hypotheses)):
        missing = rows.keys() - seen
        if missing:
            raise ValueError(f"{label}: missing {len(missing)} target IDs, including {min(missing)}")
    with gzip.open(out, "xt", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=FIELDS, delimiter="\t",
                                lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--barcode", required=True)
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--fragments", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
