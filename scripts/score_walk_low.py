"""Score four frozen walk-QC selections against a separate order holdout."""

import argparse
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from recomb_eval.bp_calibrate import match
from recomb_eval.reference import load_design_manifest

STAGES = ("baseline", "structural", "local", "extended")
COMPLEX = {"backjump", "mixed", "repeat", "reorder"}
COUNTS = (
    "n_reads", "n_names", "n_path", "n_truth", "n_matched", "n_localized", "n_exact",
    "n_covered", "n_covered_with_kind", "n_all_emitted", "n_extra", "n_complete",
    "n_walk_candidates", "n_cross_parent_calls", "n_cross_parent_events",
)
WIDTHS = ("n_with_ranges", "width_median", "width_mean")


def coord(value, length):
    if type(value) is not int or not 0 <= value <= length:
        raise ValueError(f"invalid interbase coordinate {value!r} for length {length}")
    return value


def slot(coords, point):
    if type(point) is not int:
        raise ValueError(f"invalid native boundary {point!r}")
    for index, (lo, hi) in enumerate(coords):
        if lo <= point <= hi:
            return index + Fraction(point - lo, hi - lo)
    raise ValueError(f"native boundary {point} outside manifest slots")


def truth_kinds(truth, coords):
    kinds = []
    for event in truth["events"]:
        left, right = event["native"]
        delta = (slot(coords[event["right"]], right)
                 - slot(coords[event["left"]], left))
        kinds.append("return" if 2 * delta <= -1 else "skip" if 2 * delta >= 1 else "ordered")
        coord(event["cut"], truth["length"])
    return kinds


def width(event, length):
    point = event["point"]
    if point is not None:
        coord(point, length)
    ranges = event["ranges"]
    if not isinstance(ranges, list):
        raise ValueError(f"expected a list of ranges, got {ranges!r}")
    total = 0
    previous = -1
    for lo, hi in sorted(ranges):
        if coord(lo, length) <= previous or coord(hi, length) < lo:
            raise ValueError(f"overlapping or reversed ranges {ranges!r}")
        total += hi - lo + 1
        previous = hi
    return total


def score_stage(stage, truth, kinds):
    selection = stage["selection"]
    donors, events = selection["donors"], selection["events"]
    source = selection["source"]
    if source not in ("baseline", "walk_candidate") or not isinstance(donors, list) or not isinstance(events, list):
        raise ValueError(f"invalid selection on {truth['id']!r}")
    strand = stage.get("strand")
    mapping = match({"strand": strand, "events": events}, truth)
    names = strand in ("+", "-") and strand == truth["strand"] and donors == [b["donor"] for b in truth["blocks"]]
    types = [e.get("kind", "ordered") for e in events]
    if any(kind not in ("ordered", "skip", "return", "unknown") for kind in types):
        raise ValueError(f"unrecognized event kind on {truth['id']!r}")
    path = names and types == kinds and len(mapping) == len(kinds)
    counts = Counter(n_reads=1, n_names=int(names), n_path=int(path), n_truth=len(kinds),
                     n_matched=len(mapping), n_all_emitted=len(events), n_extra=len(events) - len(mapping),
                     n_walk_candidates=int(source == "walk_candidate"),
                     n_cross_parent_calls=int(len(set(donors)) > 1),
                     n_cross_parent_events=sum(e["left"] != e["right"] for e in events))
    widths = Counter()
    for i, event in enumerate(events):
        size = width(event, truth["length"])
        if size:
            widths[size] += 1
        if i not in mapping:
            continue
        j = mapping[i]
        cut = truth["events"][j]["cut"]
        counts["n_localized"] += event["point"] is not None
        counts["n_exact"] += event["point"] == cut
        covered = any(lo <= cut <= hi for lo, hi in event["ranges"])
        counts["n_covered"] += covered
        counts["n_covered_with_kind"] += covered and types[i] == kinds[j]
    counts["n_complete"] = int(path and counts["n_covered"] == len(kinds))
    return counts, widths


def summarize(counts, widths):
    result = {key: counts[key] for key in COUNTS}
    n = sum(widths.values())
    result.update(n_with_ranges=n, width_median="", width_mean="")
    if n:
        cumulative = 0
        middle = 0
        for size, frequency in sorted(widths.items()):
            for rank in ((n - 1) // 2, n // 2):
                if cumulative <= rank < cumulative + frequency:
                    middle += size
            cumulative += frequency
        result["width_median"] = middle / 2
        result["width_mean"] = sum(size * frequency for size, frequency in widths.items()) / n
    return result


def writer(stream, fields):
    table = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
    table.writeheader()
    return table


def check_length(row, length):
    if "length" in row and (type(row["length"]) is not int or row["length"] != length):
        raise ValueError(f"length mismatch for {row['id']!r}")


def tables(coords, truth_stream, pred_stream, reads, metrics):
    per_read = writer(reads, ("id", "stage", "kind", "quality", "reason", "source", *COUNTS, *WIDTHS))
    summary = writer(metrics, ("stage", "kind", "quality", *COUNTS, *WIDTHS))
    groups = defaultdict(lambda: (Counter(), Counter()))
    seen = set()
    for number, (t, p) in enumerate(zip_longest(truth_stream, pred_stream), 1):
        if t is None or p is None:
            raise ValueError(f"input record counts differ at line {number}")
        truth, pred = json.loads(t), json.loads(p)
        identifier = truth["id"]
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError(f"invalid or duplicate truth ID {identifier!r} at line {number}")
        if pred["id"] != identifier:
            raise ValueError(f"truth and prediction IDs differ at line {number}")
        seen.add(identifier)
        length = truth["length"]
        if type(length) is not int or length < 0:
            raise ValueError(f"invalid truth length for {identifier!r}")
        check_length(pred, length)
        kinds = truth_kinds(truth, coords)
        kind, quality = truth["kind"], truth["quality"]
        strata = [kind, "all", "complex" if kind in COMPLEX else "ordinary"]
        reason = pred.get("reason")
        if reason == "globally_poor_core":
            strata.append(reason)
        for name in STAGES:
            stage = pred[name]
            if stage["id"] != identifier:
                raise ValueError(f"{name} ID differs from {identifier!r} at line {number}")
            check_length(stage, length)
            if stage["selection"]["source"] == "baseline" and "base_strand" in pred:
                stage = dict(stage, strand=pred["base_strand"])
            counts, widths = score_stage(stage, truth, kinds)
            per_read.writerow(dict(id=identifier, stage=name, kind=kind, quality=quality,
                                   reason=reason, source=stage["selection"]["source"],
                                   **summarize(counts, widths)))
            for group in strata:
                for q in (quality, "all"):
                    totals, histogram = groups[name, group, q]
                    totals.update(counts)
                    histogram.update(widths)
    if not seen:
        raise ValueError("empty benchmark")
    for (stage, kind, quality), (counts, widths) in sorted(groups.items()):
        summary.writerow(dict(stage=stage, kind=kind, quality=quality, **summarize(counts, widths)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "truth", "pred", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("--out must be a new directory")
    design = load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    coords = {construct.construct_id: construct.split_coords for construct in design.constructs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        dest = Path(tmp) / "results"
        dest.mkdir()
        with (args.truth.open(encoding="utf-8") as truth,
              gzip.open(args.pred, "rt", encoding="utf-8") as pred,
              (dest / "per_read.tsv").open("x", encoding="utf-8", newline="") as reads,
              (dest / "metrics.tsv").open("x", encoding="utf-8", newline="") as metrics):
            tables(coords, truth, pred, reads, metrics)
        dest.rename(args.out)


if __name__ == "__main__":
    main()
