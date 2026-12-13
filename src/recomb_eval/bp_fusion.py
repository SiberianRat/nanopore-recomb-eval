"""Combine Professor slot distances with frozen walk selections for read-level QC."""

import argparse
import json
import math
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from itertools import zip_longest
from pathlib import Path
from statistics import median

from . import bp_walk as walk
from . import bp_walk_cli as old
from . import bp_walk_review as review


def slot_path(matrix, genes, penalty=10):
    """Return donor runs, exclusive slot ends and gain over the best single donor."""
    if matrix is None:
        return [], [], 0
    if (len(matrix) != 15 or len(genes) < 2 or len(set(genes)) != len(genes)
            or not math.isfinite(penalty) or penalty < 0):
        raise ValueError("invalid slot panel or switch penalty")
    cols = range(len(genes))
    cost = [0] * len(genes)
    totals = cost.copy()
    parents = []
    for row in matrix:
        if len(row) != len(cols) or any(type(d) is not int or d < 0 for d in row):
            raise ValueError("invalid slot distances")
        best = min(cols, key=cost.__getitem__)
        switch = cost[best] + penalty
        prev = [best if switch < cost[j] else j for j in cols]
        parents.append(prev)
        cost = [row[j] + min(cost[j], switch) for j in cols]
        totals = [v + d for v, d in zip(totals, row)]
    j = min(cols, key=cost.__getitem__)
    gain = min(totals) - cost[j]
    path = []
    for prev in reversed(parents):
        path.append(genes[j])
        j = prev[j]
    path.reverse()
    ends = [i for i in range(1, len(path)) if path[i] != path[i - 1]]
    return [path[i] for i in [0, *ends]], ends, gain


def _winners(t):
    genes, matrix = t["genes"], t["matrix"]
    if matrix is None:
        if t.get("leads") or t.get("profile") or t["status"] not in ("concatemer", "truncated"):
            raise ValueError("inconsistent missing matrix")
        return []
    if t["status"] in ("concatemer", "truncated"):
        raise ValueError("unexpected matrix")
    leads = []
    for row in matrix:
        best = min(range(len(genes)), key=row.__getitem__)
        second = min(d for i, d in enumerate(row) if i != best)
        leads.append([genes[best], row[best], second])
    if "leads" in t and t["leads"] != leads:
        raise ValueError("leads disagree with matrix")
    return [g if a <= 12 and b - a >= 2 else None for g, a, b in leads]


def _split(profile, pair=None):
    splits = sorted((cost, i) for i, (a, b, cost) in enumerate(profile, 1)
                    if pair is None or (a, b) == pair)
    if not splits:
        return None, None
    return splits[0][1], splits[1][0] - splits[0][0] if len(splits) > 1 else None


def _validate(x, t, read):
    rid = read.read_id.decode() if isinstance(read.read_id, bytes) else read.read_id
    row = x["recovered"]
    seq, qual = read.sequence.upper(), read.quality
    if (not isinstance(rid, str) or not rid or any(r["id"] != rid for r in (x, t, row))
            or any(type(r["length"]) is not int or r["length"] != len(seq) for r in (x, t))
            or not seq or len(qual) != len(seq) or any(q < 33 or q > 126 for q in qual)
            or seq.translate(None, b"ACGTRYSWKMBDHVN")):
        raise ValueError(f"invalid aligned read {rid!r}")
    if (t["genes"] != sorted(old._walk.refs) or row["selection"]["base_state"] not in ("D", "N", "U")
            or any(s not in (None, "+", "-") for s in (row["strand"], x["base_strand"], t["strand"]))):
        raise ValueError(f"invalid panel, state or strand on {rid!r}")
    profile = t.get("profile", [])
    if profile and (len(profile) != 14 or any(
            a == b or a not in old._walk.refs or b not in old._walk.refs or type(v) is not int or v < 0
            for a, b, v in profile)):
        raise ValueError(f"invalid split profile on {rid!r}")
    if t["chimeric"] not in (False, True) or not isinstance(t["status"], str):
        raise ValueError(f"invalid Professor call on {rid!r}")


def _blocks(ori, path, bounds):
    seq, qual = ori[:2]
    hits = [[] for _ in path]
    intervals = []
    for donor, start, end in zip(path, bounds, bounds[1:]):
        slots = old._walk.refs[donor].split_coords
        intervals.append((slots[start][0], slots[end - 1][1]))
    for r, donor, native, q in review._markers(seq, qual):
        if q < 39:
            continue
        for i, (lo, hi) in enumerate(intervals):
            if donor == path[i] and lo <= native and native + 9 <= hi:
                hits[i].append((r, donor, native))
    if not hits[0]:
        return [], [0] * len(path), "missing_first_anchor"
    leader = median(r - x for r, _, x in hits[0])
    blocks, counts = [], []
    for donor, group in zip(path, hits):
        centered = (h for h in group if abs(h[0] - h[2] - leader) <= 30)
        chains = (walk._retain(c) for _, c in walk._chains(centered, 6, 125))
        points = max(chains, key=len, default=[])
        counts.append(len(points))
        if points:
            blocks.append(walk._block(donor, points))
    if min(counts) < 2 or sum(counts) < 10:
        return blocks, counts, "insufficient_markers"
    if any(a["end"] > b["start"] for a, b in zip(blocks, blocks[1:])):
        return blocks, counts, "marker_order"
    tail = old._walk.refs[path[-1]]
    projected_end = len(tail.full_seq) + leader
    if leader < -40 or abs(len(seq) - projected_end) > 40:
        return blocks, counts, "end_projection"
    return blocks, counts, None


def _near(events, ends):
    for e, end in zip(events, ends, strict=True):
        if e.get("native") is not None:
            left = old._walk.refs[e["left"]].split_coords[end - 1][1]
            right = old._walk.refs[e["right"]].split_coords[end][0]
            a, b = e["native"]
            if abs(a - left) > 65 or abs(b - right) > 65:
                return False
    return True


def _ordered(out, x, t, read, rank, ori, bounds):
    path, ends = out["tile_path"], out["slot_ends"]
    if len(path) == 2 and out["professor"] and (t["geneA"], t["geneB"]) != tuple(path):
        return "professor_pair"
    blocks, out["marker_counts"], rejection = _blocks(ori, path, bounds)
    if rejection:
        return rejection
    seq, qual, lo, hi, strand = ori
    events = old._events(seq, qual, blocks, strand, lo, hi)
    if any(e["kind"] != "ordered" or e["status"] == "conflict" for e in events):
        return "event_geometry"
    if not _near(events, ends):
        return "native_region"
    for event in events:
        event["call"] = "U"
    row = dict(id=x["id"], strand=strand, status="ok", blocks=blocks, events=events, decision="candidate")
    row["selection"] = old.select_path(row, dict(state="U", strand=None, events=[]))
    row["selection"]["topology"] = "ordered_fusion"
    pred = dict(id=x["id"], length=len(seq), base_strand=x["base_strand"], reason=x["reason"], complete=row)
    # Review runs pts.process on this exact candidate before ranking its point choices.
    ranked = review.process(pred, read, old._walk.refs, rank, model=None)["ranked"]
    if not _near(ranked["selection"]["events"], ends):
        return "native_region"
    out.update(integrated=ranked, fused=True, fused_state="D", route="joint_ordered")
    return None


def process(x, t, read, rank):
    _validate(x, t, read)
    row = x["recovered"]
    sel = row["selection"]
    state, donors, events = sel["base_state"], sel["donors"], sel["events"]
    path, ends, gain = slot_path(t["matrix"], t["genes"])
    leads = _winners(t)
    counts = Counter(g for g in leads if g is not None)
    error = sum(old._ERROR[q] for q in read.quality) / len(read.quality)
    official = state == "D"
    out = dict(id=x["id"], length=x["length"], reason=x["reason"], base_state=state,
               official=official, professor=bool(t["chimeric"]), evidence=official, fused=official,
               fused_state=state, route="official" if official else "none", recovered=deepcopy(row),
               integrated=deepcopy(row), tile_path=path, slot_ends=ends, advantage=gain, marker_counts=[],
               status=t["status"], improvement=t["improvement"], teacher_agreement=None,
               low_quality=error > .03, mean_error=error, reliable_slots=dict(counts), rejection=None)
    out["baseline_metadata"] = {k: deepcopy(x[k]) for k in (
        "path_confidence", "path_group", "path_n", "path_calibration_key", "rank_audit", "recovery_reason"
    ) if k in x}
    strand = t["strand"]
    conflict = (sel.get("strand_conflict") or x.get("recovery_reason") == "strand_conflict"
                or any(e.get("status") == "conflict" for e in events)
                or any(s is not None and s != strand for s in (row["strand"], x["base_strand"])))
    if state == "U" and conflict:
        out["rejection"] = "strand_or_event_conflict"
    elif state == "U" and len(set(donors)) >= 2 and strand and row["strand"] == strand:
        aligned = (len(events) + 1 == len(donors) and all(
            (e.get("left"), e.get("right")) == (a, b) for e, a, b in zip(events, donors, donors[1:])))
        has_return = any(e.get("kind") == "return" and e.get("gap") is not None
                         and e["gap"] <= -32 for e in events)
        if aligned and has_return:
            if len(set(donors).intersection(counts)) >= 2:
                out.update(evidence=True, fused=True, fused_state="D", route="tile_walk")
            elif t["status"] == "concatemer" and t["matrix"] is None:
                out.update(evidence=True, fused=True, fused_state="D", route="structural_walk")
    elif state == "U" and not donors and not events and t["status"] == "full_length" and error <= .15:
        bounds = [0, *ends, 15]
        eligible = (2 <= len(path) <= 4 and gain >= 4 and counts.keys() <= set(path)
                    and all(b - a >= 2 and g in leads[a:b] for g, a, b in zip(path, bounds, bounds[1:])))
        if eligible:
            ori = old._orient(read.sequence.upper(), read.quality, None)
            if ori is None or ori[4] != strand:
                out["rejection"] = "orientation"
            else:
                out.update(evidence=True, route="tile_only")
                out["rejection"] = _ordered(out, x, t, read, rank, ori, bounds)
    profile = t.get("profile", [])
    best, margin = _split(profile)
    out.update(best_split=best, split_margin=margin, event_context=[])
    chosen = out["integrated"]["selection"]
    teacher = (t["geneA"], t["geneB"])
    named = out["professor"] and t["matrix"] is not None and all(g in old._walk.refs for g in teacher)
    if named and chosen["donors"]:
        out["teacher_agreement"] = teacher == (chosen["donors"][0], chosen["donors"][-1])
    for e in chosen["events"]:
        pair = e["left"], e["right"]
        pair_split, pair_margin = _split(profile, pair)
        out["event_context"].append(dict(left=pair[0], right=pair[1],
            left_reliable_slots=counts[pair[0]] if leads else None,
            right_reliable_slots=counts[pair[1]] if leads else None,
            professor_pair=(set(pair) == set(teacher)) if named else None,
            best_split=best, split_margin=margin, pair_split=pair_split, pair_margin=pair_margin))
    return out


def records(reviews, tiles, reads):
    seen = set()
    for x, t, read in zip_longest(reviews, tiles, reads):
        if x is None or t is None or read is None:
            raise ValueError("review, tile and FASTQ counts differ")
        rid = x["id"]
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ValueError(f"empty or duplicate read ID {rid!r}")
        seen.add(rid)
        yield x, t, read


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "fastq", "review", "tiles", "rank", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    inputs = (args.manifest, args.fastq, args.review, args.tiles, args.rank)
    if args.out.exists() and any(args.out.samefile(p) for p in inputs):
        parser.error("--out must be separate from all inputs")
    rank = review.validate(json.loads(args.rank.read_text(encoding="utf-8")))
    design = old.load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    old._init(design.constructs, False)
    if isinstance(old._walk, Exception):
        raise old._walk
    with ExitStack() as stack:
        reviews, tiles = (old.cli._rows(stack.enter_context(old.cli._open(p, "rt")))
                          for p in (args.review, args.tiles))
        write = stack.enter_context(old.cli._out(args.out))
        for x, t, read in records(reviews, tiles, old.iter_fastq(args.fastq)):
            write(process(x, t, read, rank))


if __name__ == "__main__":
    main()
