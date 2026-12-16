"""Experimental point localization on a frozen quality-stage walk.

Each output row uses `quality` as its primary stage. Read `guarded` by key to
opt in, or select `anchor` or `coherent` to compare their event calls. Coherent
favors matching signed offsets from the nearest fragment boundaries on both
parents. Guarded can adopt that proposal. Off-phase fragments can therefore
mislead either stage. Moved points have uncalibrated point confidence (null).
Events retained from quality keep their original calibration metadata.
"""

import argparse
import json
import math
import multiprocessing
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from statistics import median

from . import bp_walk_points as pts
from . import bp_walk_cut as cut
from .params import resolve_params


def _points(ranges, a, b):
    internal = set()
    last = -1
    for lo, hi in ranges:
        if not (type(lo) is type(hi) is int and last < lo
                and a["start"] <= lo <= hi <= b["end"]):
            raise ValueError("invalid support ranges")
        internal.update(range(lo, hi + 1))
        last = hi
    first, last = min(internal), max(internal)
    lo = max(a["start"], a["end"] - 6)
    hi = min(b["end"], b["start"] + 6)
    extra = set(range(max(lo, first - 3), min(hi + 1, first)))
    extra.update(range(max(lo, last + 1), min(hi, last + 3) + 1))
    return internal, sorted(internal | extra)


def _coordinates(slots, positions):
    boundaries = [lo for lo, _ in slots[1:]]
    radius = min(24, median(hi - lo for lo, hi in slots) / 2)
    result = {}
    for v in positions:
        # The lower boundary wins at the exact midpoint.
        offset = v - min(boundaries, key=lambda x: (abs(v - x), x))
        result[v] = cut._axis(slots, v), offset if abs(offset) <= radius else None
    return result


def _joint(left, right, kind, cut_params=None, pf=None):
    cp = cut_params if cut_params is not None else resolve_params(None).cut_model
    pf = pf if pf is not None else resolve_params(None).path_fusion
    mult = cp.coherent_offset_mult
    raw = weighted = best = weighted_best = 0.
    pair = weighted_pair = None
    coherent_best = False
    for l, (la, ld), lw in left:
        for r, (ra, rd), rw in right:
            if pts._kind(ra - la, pf) != kind:
                continue
            joint = lw * rw
            coherent = ld is not None and ld == rd
            term = joint * (mult if coherent else 1)
            raw += joint
            weighted += term
            if joint > best:
                best, pair = joint, [l, r]
            if term > weighted_best:
                weighted_best, weighted_pair, coherent_best = term, [l, r], coherent
    return raw, weighted, pair, weighted_pair, coherent_best


def _fits(refs, seq, qual, a, b, event, params=None):
    cfg = resolve_params(params)
    cp, pf = cfg.cut_model, cfg.path_fusion
    lp, ls = cut._anchor(refs, seq, a)
    rp, rs = cut._anchor(refs, seq, b)
    _, _, l, r = pts._native(refs, event)
    start, end = a["end"], b["start"]
    if ((a["donor"], b["donor"]) != (event["left"], event["right"])
            or not 0 <= end - start <= cp.max_unanchored_len
            or pts._kind(cut._axis(rs, r) - cut._axis(ls, l), pf) != event["kind"]):
        return {}, set()
    internal, candidates = _points(event["ranges"], a, b)
    if event["point"] not in internal:
        return {}, internal
    lo, hi = min(start - 8, min(internal)), max(end + 8, max(internal))
    origin, limit = a["y"] + lo - start, b["x"] + hi - end
    if (origin < a["x"] or limit > b["y"] or seq[lo:start] != lp[origin:a["y"]]
            or seq[end:hi] != rp[b["x"]:limit]):
        return {}, internal
    window, q, span = seq[lo:hi], qual[lo:hi], hi - lo + cp.drift
    left = list(pts._arm(window, q, lp[origin:origin + span], cp))
    right = list(pts._arm(window[::-1], q[::-1], rp[max(0, limit - span):limit][::-1], cp))
    lc = _coordinates(ls, range(origin, min(len(lp), origin + span) + 1))
    rc = _coordinates(rs, range(max(0, limit - span), limit + 1))
    fits = {}
    for p in candidates:
        sl, wl = left[p - lo]
        sr, wr = right[hi - p]
        lhs = [(origin + j, lc[origin + j], w) for j, w in wl.items()]
        rhs = [(limit - j, rc[limit - j], w) for j, w in wr.items()]
        raw, weighted, pair, wp, coherent = _joint(lhs, rhs, event["kind"], cp, pf)
        if raw:
            fits[p] = sl + sr + math.log(raw), sl + sr + math.log(weighted), pair, wp, coherent
    return fits, internal


def _apply(event, fits, internal, column, bounds, refs, result, strand, reason, params=None):
    audit = dict(reason=reason, scored_ranges=cut._runs(fits), proposal_point=None,
                 proposal_native=None, log_advantage=None, veto=False, moved=False)
    old = event.get("point")
    if old not in fits:
        return audit
    p = max(fits, key=lambda x: fits[x][column])
    score = fits[p][column]
    pair = fits[p][2 + column]
    gain = score - fits[old][column]
    audit.update(proposal_point=p, proposal_native=list(pair), log_advantage=gain)
    if sum(row[column] == score for row in fits.values()) > 1:
        reason = "tie"
    elif p == old:
        reason = "original_best"
    elif gain <= math.log(1.10 if column else 1.02):
        reason = "within_margin"
    elif p not in internal and score - max(fits[x][column] for x in internal if x in fits) < math.log(2):
        reason = "outside_margin"
    elif column and fits[p][0] - max(row[0] for row in fits.values()) < math.log(.12):
        reason = "weak_unweighted_mass"
    elif column and not fits[p][4]:
        reason = "unequal_or_distant_offsets"
    else:
        junction = all(any(v == x for x, _ in refs[event[side]].split_coords[1:])
                       for side, v in zip(("left", "right"), pair))
        if junction != event["native_junction"] or (junction and list(event["native"]) != pair):
            reason = "junction_veto"
        elif not bounds[0] < p < bounds[1]:
            reason = "neighbor_veto"
        else:
            n = result["length"]
            if p not in internal:
                ranges = cut._runs(internal | {p})
                event["ranges"] = ranges
                event["raw_ranges"] = (deepcopy(ranges) if strand == "+" else
                                       [[n - hi, n - lo] for lo, hi in reversed(ranges)])
            event.update(point=p, native=list(pair))
            pts._annotate(event, refs, n, strand, "walk_candidate", result["path_group"],
                          pts._support(fits, p, column), None, "point", event["prior_used"], params=params)
            event["point_calibration_status"] = "uncalibrated"
            if column:
                event["offset_prior_used"] = True
            reason = "adopted"
    audit.update(reason=reason, veto=reason in ("junction_veto", "neighbor_veto"),
                 moved=reason == "adopted")
    return audit


def _bounds(events, current, i, n):
    lower = max((e["point"] for e in events[:i] + current[:i]
                 if e.get("point") is not None), default=-1)
    upper = min((e["point"] for e in events[i + 1:] if e.get("point") is not None),
                default=n + 1)
    return lower, upper


def _guard(result, i, bounds):
    diagnostics = result["anchor_diagnostics"]
    quality = result["quality"]["selection"]["events"][i]
    coherent = result["coherent"]["selection"]["events"][i]
    anchor = result["anchor"]["selection"]["events"][i]
    ca, aa = (diagnostics[name][i] for name in ("coherent", "anchor"))
    unique = quality["identifiability"] == "local_unique"
    audit = dict(source_stage="quality", proposal_stage=None, proposal_point=None,
                 proposal_native=None, scored_ranges=deepcopy(ca["scored_ranges"]),
                 moved=False, veto=False)
    if ca["moved"] and (unique or abs(coherent["point"] - quality["point"]) != 1):
        stage, winner = "coherent", coherent
    else:
        audit["coherent_reason"] = "ambiguous_one_base_move" if ca["moved"] else ca["reason"]
        if not aa["moved"]:
            audit["reason"] = "no_anchor_move"
            audit["anchor_reason"] = aa["reason"]
            return audit
        if not unique or anchor["identifiability"] != "local_unique":
            audit["reason"] = "anchor_requires_two_unique_points"
            return audit
        stage, winner = "anchor", anchor

    p = winner["point"]
    audit.update(proposal_stage=stage, proposal_point=p, proposal_native=list(winner["native"]))
    if not bounds[0] < p < bounds[1]:
        audit.update(reason="neighbor_veto", veto=True)
        return audit
    result["guarded"]["selection"]["events"][i] = deepcopy(winner)
    audit.update(reason="adopted", source_stage=stage, moved=True)
    return audit


def process(pred, read, refs, model=None, params=None):
    cfg = resolve_params(params)
    result = pts.process(pred, read, refs, model, params=cfg)
    quality = result["quality"]
    strand = quality["strand"]
    selection = quality["selection"]
    events = selection["events"]
    row = pred["complete"]
    blocks = row.get("blocks") or []
    aligned = (selection["source"] == "walk_candidate" and len(blocks) == len(events) + 1
               and [b.get("donor") for b in blocks] == selection["donors"]
               and row.get("events") == row["selection"]["events"])
    seq, qual = read.sequence.upper(), read.quality
    if strand == "-":
        seq, qual = seq.translate(pts.old._RC)[::-1], qual[::-1]
    stages = ("anchor", "coherent")
    result["primary"] = "quality"
    result["experimental_stages"] = [*stages, "guarded"]
    audit = result["anchor_diagnostics"] = {stage: [] for stage in result["experimental_stages"]}
    for stage in audit:
        result[stage] = deepcopy(quality)
    for i, event in enumerate(events):
        fits, internal = {}, set()
        reason = "ineligible"
        support = event.get("raw_support")
        if (aligned and event.get("status") == "ok" and type(event.get("point")) is int
                and type(support) in (int, float) and 0 < support <= 1):
            reason = "no_fit_at_original"
            try:
                fits, internal = _fits(refs, seq, qual, blocks[i], blocks[i + 1], event, cfg)
            except (KeyError, ValueError, IndexError, TypeError, AttributeError):
                reason = "invalid_candidate"
        for column, stage in enumerate(stages):
            current = result[stage]["selection"]["events"]
            bounds = _bounds(events, current, i, len(seq))
            audit[stage].append(_apply(current[i], fits, internal, column, bounds,
                                       refs, result, strand, reason, params=cfg))
        guarded = result["guarded"]["selection"]["events"]
        audit["guarded"].append(_guard(result, i, _bounds(events, guarded, i, len(seq))))
    return result


def _work(record):
    walk = pts.old._walk
    if isinstance(walk, Exception):
        raise walk
    return process(*record, walk.refs, pts.MODEL)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "fastq", "pred", "out", "model"):
        parser.add_argument("--" + key, type=Path, required=key != "model")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    model = pts.validate(json.loads(args.model.read_text(encoding="utf-8"))) if args.model else None
    design = pts.old.load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    with pts.old.cli._out(args.out) as write, ExitStack() as stack:
        stream = stack.enter_context(pts.old.cli._open(args.pred, "rt"))
        inputs = pts.records(pts.old.cli._rows(stream), pts.old.iter_fastq(args.fastq))
        if args.workers == 1:
            pts._init(design.constructs, model)
            rows = map(_work, inputs)
        else:
            pool = stack.enter_context(multiprocessing.Pool(
                args.workers, initializer=pts._init, initargs=(design.constructs, model)))
            rows = pool.imap(_work, inputs, chunksize=8)
        for row in rows:
            write(row)


if __name__ == "__main__":
    main()
