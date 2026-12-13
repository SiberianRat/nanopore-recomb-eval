"""Calibrate called-base error probabilities on pre-trimmed single-parent controls."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np


_RAW = np.clip(10.0 ** (-np.arange(94) / 10.0), 1e-6, 0.75)
_FORMAT = "recomb_eval.qc_profile.1"
_CAVEAT = (
    "Pre-trimmed single-parent controls only. Nearest-parent selection can underestimate error. "
    "Equal-cost alignment paths can move indels. Context 1 means an A/C/G/T run of at least two "
    "in the call (insertion) or reference (deletion). Brier scores are in-sample; the outcome "
    "is X or I per called base. Deletions have no called quality."
)


def _hp(seq):
    bases = np.frombuffer(seq, np.uint8)
    same = (bases[1:] == bases[:-1]) & (bases[1:] != ord("N"))
    return (np.r_[False, same] | np.r_[same, False]).astype(np.intp)


def _features(seq, quality):
    if not isinstance(seq, bytes) or not seq or seq.strip(b"ACGTN"):
        raise ValueError("Expected a nonempty uppercase DNA sequence")
    if not isinstance(quality, bytes) or len(seq) != len(quality):
        raise ValueError("Expected one Phred+33 byte per base")
    q = np.frombuffer(quality, np.uint8)
    if q.min() < 33 or q.max() > 126:
        raise ValueError("Invalid Phred+33 quality")
    return _hp(seq), q - 33


def error_probs(seq, quality, profile=None):
    """Return one probability per call using raw Phred or a fitted/loaded profile."""
    hp, q = _features(seq, quality)
    if profile is None:
        return _RAW[q]
    return np.asarray(profile["probabilities"], dtype=float)[hp, q]


def _calibrate(total, wrong):
    """Pool five adjacent Q levels, shrink toward Phred, then enforce decreasing risk."""
    table = np.empty_like(total, dtype=float)
    for h in range(2):
        weights = np.empty(94)
        values = np.empty(94)
        for lo in range(0, 94, 5):
            window = slice(lo, min(lo + 5, 94))
            n = int(total[h, window].sum())
            e = int(wrong[h, window].sum())
            weights[window] = (n + 32) / (window.stop - lo)
            values[window] = (e + 32 * _RAW[window]) / (window.stop - lo)
        blocks = []
        for j, (w, v) in enumerate(zip(weights, values)):
            blocks.append((j, j + 1, w, v))
            while len(blocks) >= 2:
                a, b = blocks[-2:]
                if a[3] / a[2] >= b[3] / b[2]:
                    break
                blocks[-2:] = [(a[0], b[1], a[2] + b[2], a[3] + b[3])]
        for start, stop, weight, mass in blocks:
            table[h, start:stop] = np.clip(mass / weight, 1e-6, 0.75)
    return table


def _labels(path, named):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        if next(reader, None) != ["id", "parent"]:
            raise ValueError("Labels require an id,parent TSV header")
        rows = {}
        for row in reader:
            if len(row) != 2 or not row[0] or row[0] in rows or row[1] not in named:
                raise ValueError("Invalid or duplicate control label")
            rows[row[0]] = named[row[1]]
    return rows


def _parent(align, seq, parents, label):
    from .io_preprocess import revcomp
    strands = (seq, revcomp(seq))
    best = float("inf")
    hits = {}
    for parent in parents:
        distance, flip = min(
            (align(s, parent, mode="NW", task="distance")["editDistance"], i)
            for i, s in enumerate(strands)
        )
        if distance < best:
            best, hits = distance, {}
        if distance == best:
            hits[parent] = flip
    if label is not None:
        if label not in hits:
            raise ValueError("Control label disagrees with nearest parent")
        parent = label
    elif len(hits) == 1:
        parent = next(iter(hits))
    else:
        return None
    return strands[hits[parent]], parent, hits[parent]


def _events(cigar, seq, parent):
    wrong = np.zeros(len(seq), dtype=bool)
    inserted = np.zeros_like(wrong)
    deleted = np.zeros(2, dtype=np.int64)
    parent_hp = _hp(parent)
    i = j = 0
    for size, op in re.findall(r"(\d+)([=XID])", cigar):
        n = int(size)
        if op in "XI":
            wrong[i:i + n] = True
            inserted[i:i + n] = op == "I"
        if op == "D":
            deleted += np.bincount(parent_hp[j:j + n], minlength=2)
        if op != "D":
            i += n
        if op != "I":
            j += n
    if (i, j) != (len(seq), len(parent)):
        raise ValueError("Incomplete global alignment")
    return wrong, inserted, deleted


def _brier(p, total, wrong):
    return float(((total - wrong) * p**2 + wrong * (1 - p)**2).sum() / total.sum())


def fit_profile(controls, design, labels=None):
    import edlib
    from .io_preprocess import iter_fastq
    from .reference import load_design_manifest

    refs = load_design_manifest(design, num_fragments=15)
    named = {c.construct_id: c.full_seq for c in refs.constructs}
    parents = tuple(dict.fromkeys(named.values()))
    assignments = _labels(labels, named) if labels is not None else None
    digest = hashlib.sha256()
    seen = set()
    total = np.zeros((2, 94), dtype=np.int64)
    wrong = np.zeros_like(total)
    ins = np.zeros(2, dtype=np.int64)
    dels = np.zeros_like(ins)
    skipped = 0
    for r in iter_fastq(controls):
        if r.read_id in seen:
            raise ValueError("Duplicate control read ID")
        seen.add(r.read_id)
        for field in (r.read_id.encode(), r.sequence, r.quality):
            digest.update(len(field).to_bytes(8, "big"))
            digest.update(field)
        if assignments is not None and r.read_id not in assignments:
            raise ValueError("Missing control label")
        label = assignments[r.read_id] if assignments is not None else None
        pick = _parent(edlib.align, r.sequence, parents, label)
        if pick is None:
            skipped += 1
            continue
        seq, parent, flip = pick
        hp, q = _features(seq, r.quality[::-1] if flip else r.quality)
        cigar = edlib.align(seq, parent, mode="NW", task="path")["cigar"]
        bad, inserted, deleted = _events(cigar, seq, parent)
        np.add.at(total, (hp, q), 1)
        np.add.at(wrong, (hp[bad], q[bad]), 1)
        ins += np.bincount(hp[inserted], minlength=2)
        dels += deleted
    if assignments is not None and len(assignments) != len(seen):
        raise ValueError("Labels include unknown control IDs")
    if not total.any():
        raise ValueError("No assessable single-parent controls")
    table = _calibrate(total, wrong)
    return dict(
        format=_FORMAT, caveat=_CAVEAT,
        selection="nearest" if labels is None else "label_checked",
        controls_sha256=digest.hexdigest(),
        design_sha256=hashlib.sha256(Path(design).read_bytes()).hexdigest(),
        labels_sha256=None if labels is None else hashlib.sha256(Path(labels).read_bytes()).hexdigest(),
        reads_seen=len(seen), reads_used=len(seen) - skipped, skipped_ties=skipped,
        query_bases=int(total.sum()), substitutions=int(wrong.sum() - ins.sum()),
        insertions_by_context=ins.tolist(), deletions_by_context=dels.tolist(),
        brier_before=_brier(_RAW, total, wrong), brier_after=_brier(table, total, wrong),
        probabilities=table.tolist(),
    )


def _validate(p):
    if not isinstance(p, dict) or p.get("format") != _FORMAT or p.get("caveat") != _CAVEAT:
        raise ValueError("Invalid QC profile format")
    selection = p.get("selection")
    if selection not in ("nearest", "label_checked"):
        raise ValueError("Invalid control selection")
    for name in ("reads_seen", "reads_used", "skipped_ties", "query_bases", "substitutions"):
        if type(p.get(name)) is not int or p[name] < 0:
            raise ValueError("Invalid profile count")
    if not 0 < p["reads_used"] <= p["query_bases"] or p["reads_used"] + p["skipped_ties"] != p["reads_seen"]:
        raise ValueError("Inconsistent profile sample size")
    for name in ("insertions_by_context", "deletions_by_context"):
        counts = p.get(name)
        if not isinstance(counts, list) or len(counts) != 2 or any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("Invalid indel counts")
    if p["substitutions"] + sum(p["insertions_by_context"]) > p["query_bases"]:
        raise ValueError("Inconsistent called-base error count")
    for name in ("brier_before", "brier_after"):
        value = p.get(name)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("Invalid profile score")
    for name in ("controls_sha256", "design_sha256", "labels_sha256"):
        value = p.get(name)
        if name == "labels_sha256" and selection == "nearest":
            if name in p and value is None:
                continue
            raise ValueError("Unexpected label provenance")
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError("Invalid profile digest")
    table = p.get("probabilities")
    if not isinstance(table, list) or len(table) != 2:
        raise ValueError("Invalid profile contexts")
    for row in table:
        if not isinstance(row, list) or len(row) != 94:
            raise ValueError("Invalid profile quality levels")
        if any(type(v) not in (int, float) or not 1e-6 <= v <= 0.75 for v in row):
            raise ValueError("Invalid profile probability")
        if any(a < b for a, b in zip(row, row[1:])):
            raise ValueError("Nonmonotonic profile probabilities")
    return p


def load_profile(path):
    if path is None:
        return None
    with open(path, encoding="utf-8") as handle:
        return _validate(json.load(handle))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--controls", "--design", "--out"):
        parser.add_argument(flag, required=True)
    parser.add_argument("--labels")
    args = parser.parse_args(argv)
    try:
        profile = fit_profile(args.controls, args.design, args.labels)
        data = json.dumps(_validate(profile), allow_nan=False, indent=2)
        with open(args.out, "x", encoding="utf-8") as handle:
            handle.write(data + "\n")
    except FileExistsError:
        parser.exit(1, "Output already exists.\n")
    except (ValueError, OSError, csv.Error, ImportError):
        parser.exit(1, "Calibration failed. Check controls, design, labels, edlib and output access.\n")


if __name__ == "__main__":
    main()
