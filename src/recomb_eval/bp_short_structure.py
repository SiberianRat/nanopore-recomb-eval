"""Describe fragment evidence in sequenced reads independently of prior calls."""

import argparse
import gzip
import json
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import edlib

from . import synthesis_report as sr
from .io_preprocess import iter_fastq, revcomp


THRESHOLDS = (("0.10", 10), ("1/7", 7), ("0.20", 5))
SUBSETS = ("all", "no_panel", "short", "short_U", "short_or_no_panel")
_panel = None


def _kmers(seq):
    for i in range(len(seq) - 14):
        yield seq[i:i + 15]


def _index(designs):
    slots = defaultdict(set)
    owners = defaultdict(set)
    for fragments in designs:
        if len(fragments) != 15 or not all(fragments):
            raise ValueError("expected 15 nonempty fragments per design")
        for slot, fragment in enumerate(fragments, 1):
            slots[fragment].add(slot)
    for fragment, positions in slots.items():
        for marker in _kmers(fragment):
            owners[marker].update(positions)
    markers = {m: next(iter(s)) for m, s in owners.items() if len(s) == 1}
    return slots, markers


def _scan(read, panel):
    slots, markers = panel
    counts = Counter(markers[m] for m in _kmers(read) if m in markers)
    best = {}
    ranks = {}
    for fragment, positions in slots.items():
        size = len(fragment)
        limit = size // 5
        if len(read) < size - limit:
            continue
        result = edlib.align(fragment, read, mode="HW", task="locations", k=limit)
        errors = result["editDistance"]
        if errors < 0:
            continue
        rate = errors / size
        for slot in positions:
            # edlib reports inclusive end coordinates. Use half-open intervals.
            choose = max if slot == 15 else min
            start, end = choose(result["locations"])
            direction = -1 if slot == 15 else 1
            rank = (rate, direction * start, direction * end, fragment)
            if slot not in ranks or rank < ranks[slot]:
                ranks[slot] = rank
                best[slot] = dict(errors=errors, query_length=size, rate=rate,
                                  start=start, stop=end + 1)
    return best, counts


def _evidence(scan, denominator):
    best, counts = scan
    hits = {slot: h for slot, h in best.items()
            if h["errors"] * denominator <= h["query_length"]}
    first, last = hits.get(1), hits.get(15)
    inner = {s: h for s, h in hits.items() if 1 < s < 15}
    gap = None
    if first and last:
        gap = last["start"] - first["stop"]
        if gap < 0:
            label = "discordant"
        elif gap < 40:
            label = "paired_short_gap"
        elif any(first["stop"] <= h["start"] and h["stop"] <= last["start"]
                 for h in inner.values()):
            label = "paired_with_inner"
        else:
            label = "paired_no_inner"
    elif first or last:
        label = "one_end_with_inner" if inner else "one_end"
    elif inner:
        label = "inner_only"
    elif 1 in counts and 15 in counts:
        label = "terminal_markers_only"
    else:
        label = "other_markers" if counts else "no_markers"
    score = (int(first is not None) + int(last is not None), len(inner),
             sum(counts.values()))
    evidence = {"class": label, "gap": gap, "first": first, "last": last,
                "internal": inner, "marker_slots": sorted(counts),
                "marker_hits": score[2]}
    return score, evidence


def _classify(read, panel):
    scans = (_scan(read, panel), _scan(revcomp(read), panel))
    result = {}
    for name, denominator in THRESHOLDS:
        (a, forward), (b, reverse) = [_evidence(s, denominator) for s in scans]
        if a != b:
            orientation, evidence = (("forward", forward) if a > b
                                     else ("reverse", reverse))
            row = dict(evidence, orientation=orientation, orientation_tie=False)
        elif a == (0, 0, 0):
            row = dict(forward, orientation=None, orientation_tie=False)
        else:
            label = "uncertain"
            if forward["class"] == reverse["class"] == "terminal_markers_only":
                label = "terminal_markers_only"
            row = {"class": label, "orientation": None, "orientation_tie": True,
                   "gap": None, "alternatives": {"forward": forward, "reverse": reverse}}
        result[name] = row
    return result


def _init(designs):
    global _panel
    _panel = _index(designs)


def _worker(sequence):
    return _classify(sequence, _panel)


def _inputs(fastq, prior):
    seen = set()
    with gzip.open(prior, "rt", encoding="utf-8") as stream:
        for read, line in zip(iter_fastq(fastq), stream, strict=True):
            p = json.loads(line)
            rid = read.read_id
            if rid != p["id"]:
                raise ValueError(f"FASTQ/prior ID mismatch at {rid!r}")
            if rid in seen:
                raise ValueError(f"duplicate read ID {rid!r}")
            seen.add(rid)
            yield ({"id": rid, "source": p["source"], "qc_reason": p["qc_reason"],
                    "failed": p["effective_failed"], "raw_length": len(read.sequence)},
                   read.sequence)


def _rows(inputs, pool, capacity):
    pending = deque()
    for metadata, sequence in inputs:
        pending.append((metadata, pool.submit(_worker, sequence)))
        if len(pending) == capacity:
            row, future = pending.popleft()
            yield dict(row, thresholds=future.result())
    for row, future in pending:
        yield dict(row, thresholds=future.result())


def _subsets(row):
    yield "all"
    short = row["raw_length"] < 400
    no_panel = row["qc_reason"] == "no_panel_support"
    if no_panel:
        yield "no_panel"
    if short:
        yield "short"
        if row["source"] == "uncertain":
            yield "short_U"
    if short or no_panel:
        yield "short_or_no_panel"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fastq", "manifest", "prior", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    designs = tuple(c.fragments for c in sr.load_design(args.manifest).constructs)
    summary = {name: {s: {"n": 0, "classes": Counter()} for s in SUBSETS}
               for name, _ in THRESHOLDS}
    with sr.new_directory(args.out) as d:
        with ProcessPoolExecutor(args.workers, initializer=_init,
                                 initargs=(designs,)) as pool:
            inputs = _inputs(args.fastq, args.prior)
            with gzip.open(d / "reads.jsonl.gz", "wt", encoding="utf-8") as dst:
                for row in _rows(inputs, pool, 2 * args.workers):
                    dst.write(json.dumps(row, separators=(",", ":")) + "\n")
                    for subset in _subsets(row):
                        for name, evidence in row["thresholds"].items():
                            group = summary[name][subset]
                            group["n"] += 1
                            group["classes"][evidence["class"]] += 1
        (d / "sample.json").write_text(json.dumps(summary, indent=2) + "\n",
                                       encoding="utf-8")


if __name__ == "__main__":
    main()
