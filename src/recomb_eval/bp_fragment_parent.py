"""Full-fragment donor evidence and conservative path recovery."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import groupby, islice, zip_longest
import json
import math
import re

import edlib

from . import bp_tiny
from .bp_qarm import _equivalents
from .io_preprocess import iter_fastq, revcomp
from .synthesis_report import load_design


def _distance(a, b):
    return edlib.align(a, b, mode="NW")["editDistance"]


def _error(quality):
    return (sum(10 ** ((33 - x) / 10) for x in quality) / len(quality)
            if quality else math.inf)


def _unknown(reason):
    return dict(donor=None, candidates=[], ed=None, margin=None,
                start=None, stop=None, reason=reason)


def _groups(fragments):
    groups = {}
    for donor, seq in fragments.items():
        groups.setdefault(seq, []).append(donor)
    return groups


def _slot(read, groups):
    scores = []
    for fragment, donors in groups.items():
        ed = edlib.align(fragment, read, mode="HW", k=8)["editDistance"]
        if ed >= 0:
            scores.append((ed, fragment, donors))
    if not scores:
        return _unknown("outside_search")
    best = min(row[0] for row in scores)
    winners = [row for row in scores if row[0] == best]
    candidates = sorted(d for _, _, donors in winners for d in donors)
    runner = min((ed for ed, _, _ in scores if ed > best), default=9)
    margin = runner - best if len(candidates) == 1 else 0
    places = set()
    for _, fragment, _ in winners:
        result = edlib.align(fragment, read, mode="HW", k=best, task="locations")
        places.update((a, b + 1) for a, b in result["locations"])
    nearby = (max(a for a, _ in places) - min(a for a, _ in places) <= 3
              and max(b for _, b in places) - min(b for _, b in places) <= 3)
    start, stop = min(places) if nearby else (None, None)
    reason = "resolved"
    if len(candidates) != 1:
        reason = "donor_tie"
    elif not nearby:
        reason = "placement_tie"
    elif best > 5 or margin < (2 if best > 2 else 1):
        reason = "weak_distance"
    return dict(donor=candidates[0] if reason == "resolved" else None,
                candidates=candidates, ed=best, margin=margin,
                start=start, stop=stop, reason=reason)


def _eligible(prior):
    return (prior["source"] in ("uncertain", "cross") and not prior["path"]
            and prior["reason"] not in ("cross_veto", "path_veto"))


def _decision(prior, path, ranges, reason):
    events = [dict(event=i, ranges=r) for i, r in enumerate(ranges) if r]
    return dict(prior, source="cross", path=path, candidate_read_ranges=events,
                reason=reason)


def _ordered_boundary(seq, slots, fragments, i):
    """Return None for a failed comparison, [] for a supported but diffuse switch."""
    a, b = slots[i - 1], slots[i]
    lo, hi = a["start"], b["stop"]
    middle = (a["stop"] + b["start"]) // 2
    left = fragments[a["donor"]]
    right = fragments[b["donor"]]
    left_ref = left[i - 1] + left[i][:30]
    right_ref = (right[i - 1][-30:] + right[i])[::-1]
    scores = {}
    for k in range(max(lo + 10, middle - 26), min(hi - 10, middle + 26) + 1):
        left_ed = edlib.align(seq[lo:k], left_ref, mode="SHW")["editDistance"]
        right_ed = edlib.align(seq[k:hi][::-1], right_ref, mode="SHW")["editDistance"]
        scores[k] = left_ed + right_ed
    if not scores:
        return None
    best = min(scores.values())
    intact = min(_distance(seq[lo:hi], parent[i - 1] + parent[i])
                 for parent in (left, right))
    if best > 12 or best + 2 > intact:
        return None
    cuts = [k for k, score in scores.items() if score <= best + 1]
    return _segments(cuts) if len(cuts) <= 18 else []


def _ordered(prior, slots, fragments, seq, qual):
    labels = [s["donor"] for s in slots]
    if not _eligible(prior) or None in labels or len(set(labels)) < 2:
        return prior
    if slots[0]["start"] > 60 or len(qual) - slots[-1]["stop"] > 60:
        return prior
    for a, b in zip(slots, slots[1:]):
        if (abs(b["start"] - a["stop"]) > 3 or b["start"] <= a["start"]
                or b["stop"] <= a["stop"]):
            return prior
    aligned = b"".join(qual[s["start"]:s["stop"]] for s in slots)
    if _error(aligned) > .035:
        return prior
    path, ranges = [], []
    for donor, group in groupby(range(15), key=labels.__getitem__):
        indices = list(group)
        first, last = indices[0], indices[-1]
        if max(slots[i]["margin"] for i in indices) < 3:
            return prior
        for j in (first - 1, last + 1):
            if 0 <= j < 15 and sum(_distance(fragments[donor][i],
                                               fragments[labels[j]][i])
                                    for i in indices) < 6:
                return prior
        if first:
            interval = _ordered_boundary(seq, slots, fragments, first)
            if interval is None:
                return prior
            ranges.append(interval)
        path.append(donor)
    return _decision(prior, path, ranges, "ordered_full")


def _segments(cuts):
    segments = []
    for cut in sorted(set(cuts)):
        if segments and cut == segments[-1][1] + 1:
            segments[-1][1] = cut
        else:
            segments.append([cut, cut])
    return segments


def _prefix(query, target):
    result = edlib.align(query, target, mode="SHW", task="locations")
    return result["editDistance"], {b + 1 for _, b in result["locations"]}


def _fit(seq, lo, q, y, donor, parent, minimum, terminal, cross):
    """Retain tied endpoint lengths. A constrained single fit also supplies a competitor."""
    fits = []
    right = {}
    for start in range(max(0, lo - 2), min(q, lo + 3)):
        first = terminal - 4 if cross else 8
        for k in range(start + max(1, first), min(start + 115, q - 35) + 1):
            if k not in right:
                ed, lengths = _prefix(seq[k:q][::-1], parent[:y][::-1])
                right[k] = ed, {y - length for length in lengths}
            red, vs = right[k]
            left = seq[start:k]
            for v in vs:
                low, high = max(minimum, v - 170), min(len(donor), v - 15)
                if low > high:
                    continue
                led, us = _prefix(left, donor[:high])
                viable = [u for u in us if u >= low]
                if not viable:
                    # The unconstrained optimum precedes the permitted prefix.
                    costs = [(_distance(left, donor[:u]), u)
                             for u in range(low, high + 1)]
                    led = min(cost for cost, _ in costs)
                    viable = [u for cost, u in costs if cost == led]
                fits.extend((led + red, k, u, v) for u in viable)
    return fits


def _cluster_discount(cigar):
    """Largest group of substitutions within eight alignment columns."""
    recent = deque()
    column = largest = 0
    for length, op in re.findall(r"(\d+)([=XID])", cigar):
        stop = column + int(length)
        if op == "X":
            for pos in range(column, stop):
                while recent and pos - recent[0] >= 8:
                    recent.popleft()
                recent.append(pos)
                largest = max(largest, len(recent))
        column = stop
    return largest if largest >= 2 else 0


def _fixed_gap_scores(seq, lo, q, y, parent, templates):
    """Score the long parent at every winning cross cut and template gap."""
    exact = clustered = math.inf
    for k, u, v in templates:
        right_ed = _distance(seq[k:q], parent[v:y])
        for start in range(max(0, lo - 2), min(k, lo + 3)):
            result = edlib.align(seq[start:k], parent[:u], mode="NW", task="path")
            score = result["editDistance"] + right_ed
            exact = min(exact, score)
            if k - start == u:
                # A tied gapped traceback can hide a cluster of substitutions.
                mismatches = [i for i in range(u) if seq[start + i] != parent[i]]
                first = 0
                largest = 0
                for last, pos in enumerate(mismatches):
                    while pos - mismatches[first] >= 8:
                        first += 1
                    largest = max(largest, last - first + 1)
                if largest >= 2:
                    ungapped_cost = len(mismatches) - largest + right_ed
                    clustered = min(clustered, ungapped_cost)

            # Discount only substitutions on the putative short arm. The gap,
            # right-arm alignment, and all other prefix edits keep their cost.
            discount = _cluster_discount(result["cigar"])
            if discount:
                clustered = min(clustered, score - discount)
    return exact, clustered


def _arm(seq, qual, slots, fragments, refs, parent, reverse):
    s = slots[-1 if reverse else 0]
    donor = s["donor"]
    diag = dict(side="right" if reverse else "left", cuts=[])
    if donor in (None, parent) or s["ed"] > 3 or s["margin"] < 1:
        return None, dict(diag, reason="terminal_vote")
    if _error(qual[s["start"]:s["stop"]]) > .035:
        return None, dict(diag, reason="terminal_quality")
    i = -1 if reverse else 0
    opposing = edlib.align(fragments[parent][i], seq, mode="HW")["editDistance"]
    if opposing - s["ed"] < 2:
        return None, dict(diag, reason="weak_parent_gap")
    lo = s["start"]
    oriented = refs
    if reverse:
        lo = len(seq) - s["stop"]
        seq = seq[::-1]
        oriented = {d: ref[::-1] for d, ref in refs.items()}
    anchor = bp_tiny._anchor(seq, lo, len(seq), parent, oriented,
                             bp_tiny._index(oriented[parent]))
    if not anchor:
        return None, dict(diag, reason="no_anchor")
    q, y = anchor
    long = oriented[parent]
    short = oriented[donor]
    terminal = len(fragments[donor][i])
    if not lo < q <= len(seq) or not 0 < y <= len(long):
        return None, dict(diag, reason="invalid_anchor")
    cross = _fit(seq, lo, q, y, short, long, terminal, terminal, True)
    single = _fit(seq, lo, q, y, long, long, 12, terminal, False)
    if not cross or not single:
        return None, dict(diag, reason="missing_fit", cross_fits=len(cross),
                          single_fits=len(single))
    best = min(row[0] for row in cross)
    templates = {(k, u, v) for cost, k, u, v in cross if cost == best}
    fixed, clustered = _fixed_gap_scores(seq, lo, q, y, long, templates)
    competitor = min(fixed, min(row[0] for row in single))
    intact, dense = math.inf, math.inf
    for start in range(max(0, lo - 2), min(q, lo + 3)):
        result = edlib.align(seq[start:q], long[:y], task="path", mode="NW")
        intact = min(intact, result["editDistance"])
        costs = re.findall(r"(\d+)([=XID])", result["cigar"])
        dense = min(dense, sum(1 if op == "X" else int(n)
                               for n, op in costs if op != "="))
    cuts = {len(seq) - k if reverse else k for cost, k, _, _ in cross
            if cost <= best + 1}
    diag.update(cross=best, single_gap=competitor, intact=intact,
                dense=dense, cuts=_segments(cuts), fixed_gap=fixed,
                clustered_gap=None if clustered == math.inf else clustered)
    if clustered <= best:
        return None, dict(diag, reason="clustered_prefix")
    if intact - best < 8 or dense <= best + 1 or competitor - best < 3:
        return None, dict(diag, reason="score_gate")
    pair = [parent, donor] if reverse else [donor, parent]
    candidates = set()
    ambiguous = False
    for u, v in {(u, v) for _, u, v in templates}:
        fitted = short[:u] + long[v:]
        pairs, count = _equivalents(fitted[::-1] if reverse else fitted, refs, pair)
        observed = {tuple(p) for p in pairs}
        candidates.update(observed)
        ambiguous |= observed != {tuple(pair)} or not count
    if ambiguous:
        return None, dict(diag, reason="equivalent_templates", candidates=sorted(candidates))
    if len(cuts) > 18:
        return None, dict(diag, reason="diffuse_junction")
    return (pair, [diag["cuts"]]), dict(diag, reason="terminal_gap")


def _recover(seq, qual, slots, prior, fragments, refs):
    ordered = _ordered(prior, slots, fragments, seq, qual)
    if ordered is not prior or not _eligible(prior):
        return ordered, ordered, dict(reason=ordered["reason"])
    votes = [s["donor"] for s in slots]
    parents = [d for d, count in Counter(votes).items() if d and count >= 8]
    if len(parents) != 1:
        return prior, prior, dict(reason="no_dominant_parent")
    parent = parents[0]
    interior = votes[3:-3]
    if (any(d not in (None, parent) for d in interior) or
            not any(interior[i:i + 3] == [parent] * 3 for i in range(len(interior) - 2))):
        return prior, prior, dict(reason="interior_votes")
    ends = [r for r in (False, True) if votes[-1 if r else 0] not in (None, parent)]
    if len(ends) != 1:
        return prior, prior, dict(reason="both_ends" if ends else "no_terminal_arm")
    reverse = ends[0]
    terminal_votes = votes[::-1] if reverse else votes
    if (any(d not in (None, parent) for d in terminal_votes[3:]) or
            any(d not in (None, parent, terminal_votes[0]) for d in terminal_votes[:3])):
        return prior, prior, dict(reason="opposing_votes")
    hit, diag = _arm(seq, qual, slots, fragments, refs, parent, reverse)
    return ordered, _decision(prior, *hit, "terminal_gap") if hit else prior, diag


def _init(fragments, refs):
    global _design
    groups = [_groups({d: fs[i] for d, fs in fragments.items()}) for i in range(15)]
    _design = fragments, refs, groups


def _row(item):
    seq, qual, raw, prior = item
    fragments, refs, groups = _design
    baseline = prior["final"]
    strand = raw.get("strand")
    reason = ("qc_failed" if prior["qc_failed"] else "invalid_strand"
              if strand not in ("+", "-") else "short_read"
              if len(seq) < min(map(len, groups[0])) else None)
    if reason:
        slots = [_unknown(reason) for _ in groups]
        ordered = final = baseline
        diag = dict(reason=reason)
    else:
        if strand == "-":
            seq, qual = revcomp(seq), qual[::-1]
        slots = [_slot(seq, group) for group in groups]
        ordered, final, diag = _recover(seq, qual, slots, baseline, fragments, refs)
    return dict(id=raw["id"], qc_failed=prior["qc_failed"], slots=slots,
                baseline=baseline, ordered=ordered, final=final, diagnostics=diag)


def _items(reads, calls, priors):
    seen = set()
    for read, call, prior in zip_longest(reads, calls, priors):
        if read is None or call is None or prior is None:
            raise ValueError("input count mismatch")
        raw, previous = json.loads(call), json.loads(prior)
        ident = read.read_id
        if (ident in seen or ident != raw["id"] or ident != previous["id"] or
                raw["member_ids"] != [ident] or type(raw["cluster_size"]) is not int or
                raw["cluster_size"] != 1 or raw["is_consensus"] is not False or
                len(read.sequence) != raw["length"] or len(read.quality) != len(read.sequence)):
            raise ValueError(f"unaligned or non-singleton input at {ident!r}")
        seen.add(ident)
        yield read.sequence, read.quality, raw, previous


def _batch(items):
    return [_row(item) for item in items]


def _results(items, workers, design):
    if workers == 1:
        _init(*design)
        yield from map(_row, items)
        return
    with ProcessPoolExecutor(workers, initializer=_init, initargs=design) as pool:
        pending = deque()
        while batch := list(islice(items, 32)):
            pending.append(pool.submit(_batch, batch))
            if len(pending) >= workers * 2:
                yield from pending.popleft().result()
        while pending:
            yield from pending.popleft().result()


def main():
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "fastq", "calls", "prior", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    constructs = list(load_design(args.manifest).constructs)
    fragments = {c.construct_id: c.fragments for c in constructs}
    refs = {c.construct_id: c.full_seq for c in constructs}
    if not constructs or len(refs) != len(constructs) or any(len(fs) != 15 for fs in fragments.values()):
        raise ValueError("expected unique constructs with 15 fragments each")
    with gzip.open(args.calls, "rb") as calls, gzip.open(args.prior, "rb") as priors:
        items = _items(iter_fastq(args.fastq), calls, priors)
        stream = args.out.open("xb")
        try:
            with stream, gzip.GzipFile(fileobj=stream, mode="wb") as out:
                for row in _results(items, args.workers, (fragments, refs)):
                    out.write(json.dumps(row, separators=(",", ":")).encode() + b"\n")
        except BaseException:
            args.out.unlink()
            raise


if __name__ == "__main__":
    main()
