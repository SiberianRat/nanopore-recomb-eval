"""Retrospective walk review. Quality remains the primary selection."""

import argparse
import json
import math
import multiprocessing
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

from . import bp_walk as walk
from . import bp_walk_anchors as anchors
from . import bp_walk_candidates as candidates
from . import bp_walk_points as pts
from .params import resolve_params

old = pts.old
VERSION = "walk-review-rank-1"
NF = 8
MOVE_RATIO = 4.0  # A unique winner must strictly exceed this multiple of the original mass.
RANK = None
_REV_PARAMS = None
_REV_CUT_MODEL = "legacy"
_REV_ERROR_PROFILE = None
REASONS = {"globally_poor_core", "uncertain_panel_end", "ordered_panel_structure",
           "repeated_panel_structure", "local_quality_dropout"}


def validate(rank):
    if (not isinstance(rank, dict) or rank.get("version") != VERSION
            or type(rank.get("n")) is not int or rank["n"] < 1
            or not isinstance(rank.get("weights"), list) or len(rank["weights"]) != NF
            or any(type(w) not in (int, float) or not math.isfinite(w) for w in rank["weights"])):
        raise ValueError("invalid walk review rank model")
    return rank


def features(refs, seq, qual, a, b, ev, params=None):
    cfg = resolve_params(params)
    fits, internal = anchors._fits(refs, seq, qual, a, b, ev, params=cfg)
    if ev["point"] not in internal or ev["point"] not in fits:
        return {}
    mean = sum(old._ERROR[q] for q in qual) / len(qual)
    q = min(range(33, 127), key=lambda v: abs(old._ERROR[v] - mean))
    flat, _ = anchors._fits(refs, seq, bytes([q]) * len(seq), a, b, ev, params=cfg)
    points = sorted(internal.intersection(fits, flat))
    if ev["point"] not in points:
        return {}
    peak = max(fits[p][0] for p in points)
    flat_peak = max(flat[p][0] for p in points)
    result = {}
    for p in points:
        raw, coherent, pair = fits[p][:3]
        _, lo, hi = pts.shifts(refs, dict(ev, native=pair))
        l, r = pair
        discrepancy = abs((l - a["y"]) - (p - a["end"])) + abs((b["x"] - r) - (b["start"] - p))
        flank = min(qual[p-1], qual[p]) - 33 if 0 < p < len(seq) else 0
        vector = [max(-12., raw - peak), coherent - raw, max(-12., flat[p][0] - flat_peak),
                  int(p == ev["point"]), math.log1p(hi - lo), -min(4, abs(p - ev["point"])),
                  flank / 30., -min(5, discrepancy)]
        result[p] = vector, pair
    return result


def choices(pred, read, refs, row, params=None):
    seq, qual = read.sequence.upper(), read.quality
    if row["strand"] == "-":
        seq, qual = seq.translate(old._RC)[::-1], qual[::-1]
    blocks = pred["complete"].get("blocks") or []
    for i, e in enumerate(row["selection"]["events"]):
        # pts.process supplies positive raw_support only for an aligned, fitted event.
        if (row["selection"]["source"] == "walk_candidate" and e.get("status") == "ok"
                and e.get("raw_support") and type(e.get("point")) is int):
            try:
                yield features(refs, seq, qual, blocks[i], blocks[i + 1], e, params=params)
            except (KeyError, ValueError, TypeError, IndexError, AttributeError):
                yield {}
        else:
            yield {}


def posterior(options, weights):
    scores = {p: math.fsum(x * w for x, w in zip(v, weights)) for p, (v, _) in options.items()}
    peak = max(scores.values())
    mass = {p: math.exp(s - peak) for p, s in scores.items()}
    total = math.fsum(mass.values())
    return {p: m / total for p, m in mass.items()}


def _rank(options, weights, event, bounds, refs, result, params=None):
    cfg = resolve_params(params)
    move_ratio = cfg.cut_model.rank_move_ratio
    original = event.get("point")
    audit = dict(old=original, proposal=None, candidates=[], reason="ineligible")
    if original not in options:
        return audit
    prob = posterior(options, weights)
    p = max(prob, key=prob.get)
    audit.update(proposal=p, candidates=[dict(point=k, probability=prob[k]) for k in sorted(prob)])
    if sum(v == prob[p] for v in prob.values()) != 1:
        reason = "tie"
    elif p == original:
        reason = "original_best"
    elif prob[p] <= move_ratio * prob[original]:
        reason = "within_margin"
    elif not bounds[0] < p < bounds[1]:
        reason = "neighbor_veto"
    else:
        moved = dict(event, point=p, native=list(options[p][1]))
        pts._annotate(moved, refs, result["length"], result["quality"]["strand"], "walk_candidate",
                      result["path_group"], None, None, "point", params=cfg)
        if event.get("native_junction") is not False or moved["native_junction"] is not False:
            reason = "junction_veto"
        else:
            event.update(moved, point_calibration_status="uncalibrated")
            reason = "adopted"
    return dict(audit, reason=reason)


def _markers(seq, qual, min_q=37, k=9):
    unique = old._walk.panel.unique
    for i in range(len(seq) - k + 1):
        hit = unique.get(seq[i:i + k])
        if hit is not None:
            q = min(qual[i:i + k])
            if q >= min_q:
                yield i, hit[0], hit[1], q


def _directional_counts(seq, qual):
    counts, last = Counter(), {}
    for i, donor, _, q in _markers(seq, qual):
        if q >= 39 and i >= last.get(donor, -9) + 9:
            counts[donor] += 1
            last[donor] = i
    return counts


def _directional_orientation(read):
    seq, qual = read.sequence.upper(), read.quality
    if (not 350 <= len(seq) <= 1300 or len(qual) != len(seq) or seq.translate(None, b"ACGT")
            or any(q < 33 or q > 126 for q in qual)
            or sum(old._ERROR[q] for q in qual) > .15 * len(seq)
            or not getattr(getattr(old._walk, "panel", None), "unique", None)):
        return None
    ori = old._orient(seq, qual, None)
    if ori is None:
        return None
    forward, quality = ori[:2]
    winner = _directional_counts(forward, quality)
    reverse = _directional_counts(forward.translate(old._RC)[::-1], quality[::-1])
    strongest = max(winner.values(), default=0)
    if (strongest >= 6 and strongest >= 3 * max(1, max(reverse.values(), default=0))
            and sum(winner.values()) > sum(reverse.values())):
        return ori
    return None


def _alternative(base, seed, ori, hits):
    support, last = Counter(), {}
    for i, donor, _, _ in hits:
        if i >= last.get(donor, -9) + 9:
            support[donor] += 1
            last[donor] = i
    chains = walk._chains((h[:3] for h in hits), 6, 125)
    blocks, covers = walk._candidates([(d, walk._retain(chain)) for d, chain in chains])
    path = walk._finish(walk._schedule(blocks), support, covers)
    if 2 <= len(path) <= 6:
        return candidates._candidate(base, seed, path, ori)


def _evidence(row, refs, hits, n):
    if not row or row["selection"]["source"] != "walk_candidate":
        return None
    blocks, events = row["blocks"], row["events"]
    if not 2 <= len(blocks) <= 6 or len(events) + 1 != len(blocks):
        return None
    counts = []
    for b in blocks:
        start, end, x, y = (b[k] for k in ("start", "end", "x", "y"))
        if not (0 <= start < end <= n and 0 <= x < y <= len(refs[b["donor"]].full_seq)):
            return None
        # Q4/5 markers may join the alternative chain but cannot satisfy its evidence floor.
        points = [(i, v) for i, d, v, q in hits if q >= 39 and d == b["donor"]
                  and start <= i <= end - 9 and x <= v <= y - 9 and abs(v - i - (x - start)) <= 9]
        counts.append(len(walk._retain(points)))
    for i in range(1, len(blocks) - 1):
        left, center, right = blocks[i - 1:i + 2]
        if center["donor"] in (left["donor"], right["donor"]):
            continue
        if left["donor"] == right["donor"] and (
                counts[i] < 5 or center["end"] - center["start"] < 55):
            return None
        if counts[i] < 3 and events[i - 1]["kind"] == events[i]["kind"] == "ordered":
            return None

    first, last = blocks[0], blocks[-1]
    head, tail = refs[first["donor"]], refs[last["donor"]]
    if (min(counts) < 2 or sum(counts) < 12 or max(first["start"], n - last["end"]) > 150
            or abs(first["x"] - first["start"]) > 22
            or abs(len(tail.full_seq) - last["y"] - (n - last["end"])) > 22):
        return None
    previous, width, supported_return = -1, 0, False
    for i, e in enumerate(events):
        a, b = blocks[i:i + 2]
        ranges = e.get("ranges")
        if (e.get("status") != "ok" or type(e.get("point")) is not int or not ranges
                or (e["left"], e["right"]) != (a["donor"], b["donor"]) or a["end"] > b["start"]
                or not any(lo <= e["point"] <= hi for lo, hi in ranges)):
            return None
        for lo, hi in ranges:
            if not (type(lo) is type(hi) is int and previous < lo and a["start"] <= lo <= hi <= b["end"]):
                return None
            previous = hi
            width += hi - lo + 1
        supported_return |= e["kind"] == "return" and e["gap"] <= -35 and min(counts[i:i + 2]) >= 3
    size = (len(head.full_seq) if all(b["donor"] == first["donor"] for b in blocks) else
            pts.cut._axis(tail.split_coords, len(tail.full_seq)) - pts.cut._axis(head.split_coords, 0))
    if supported_return and size > 0 and abs(n + sum(e["gap"] for e in events) - size) <= .07 * size:
        return sum(counts), -width


def corroborates(a, b):
    left, right = a["selection"], b["selection"]
    return (a["strand"] == b["strand"] and left["donors"] == right["donors"]
            and len(left["events"]) == len(right["events"]) == len(left["donors"]) - 1
            and all((u["left"], u["right"], u["kind"]) == (v["left"], v["right"], v["kind"])
                    and abs(u["point"] - v["point"]) <= 10 for u, v in zip(left["events"], right["events"])))


def _recover(pred, read, refs, result, params=None):
    cfg = resolve_params(params)
    ap = cfg.anchors
    stage = result["recovered"]
    sel = stage["selection"]
    if sel.get("base_state") != "U" or sel["donors"] or sel["events"] or sel.get("strand_conflict"):
        return "protected_selection"
    if pred.get("reason") not in REASONS:
        return "ineligible_reason"
    ori = candidates.low._orientation(read, None, 350, 1300)
    if ori is None:
        ori = _directional_orientation(read)
    if ori is None or ori[0].translate(None, b"ACGT") or ori[2:4] != (0, result["length"]):
        return "whole_read_qc"
    if any(s is not None and s != ori[4] for s in (pred["base_strand"], pred["complete"]["strand"])):
        return "strand_conflict"
    base = dict(state="U", strand=None, events=[])
    seed = old._work((base, read, None))
    hits = list(_markers(*ori[:2], min_q=33 + ap.review_alt_min_q, k=ap.k))
    strength = _evidence(seed, refs, hits, result["length"])
    if strength is None or seed["strand"] != ori[4]:
        return "unsupported_original_walk"
    alt = _alternative(base, seed, ori, hits)
    alternate = _evidence(alt, refs, hits, result["length"])
    if alternate is None:
        return "unsupported_alternative"
    if not corroborates(seed, alt):
        return "path_disagreement"
    use_alt = alternate > strength
    patched = dict(pred, complete=alt if use_alt else seed, audit={})
    result["recovered"] = pts.process(patched, read, refs, model=None, params=cfg)["quality"]
    result["recovered"].update(path_confidence=None, review_only=True)
    result["recovered"]["selection"].update(confidence=None, official_change=False)
    return "accepted_alternative" if use_alt else "accepted_original_walk"


def process(pred, read, refs, rank, model=None, params=None):
    cfg = resolve_params(params)
    weights = validate(rank)["weights"]
    result = pts.process(pred, read, refs, model, params=cfg)
    quality = result["quality"]
    ranked = result["ranked"] = deepcopy(quality)
    events = quality["selection"]["events"]
    current = ranked["selection"]["events"]
    audit = result["rank_audit"] = []
    for i, opts in enumerate(choices(pred, read, refs, quality, params=cfg)):
        bounds = anchors._bounds(events, current, i, result["length"])
        audit.append(_rank(opts, weights, current[i], bounds, refs, result, params=cfg))
    result["rank_probability_scope"] = "approximate_given_correct_path_and_truth_in_candidate_set"
    result["recovered"] = deepcopy(ranked)
    result["recovery_reason"] = _recover(pred, read, refs, result, params=cfg)
    return result


def _init(constructs, rank, model, params=None, cut_model="legacy", error_profile=None):
    global RANK, _REV_PARAMS, _REV_CUT_MODEL, _REV_ERROR_PROFILE
    pts._init(constructs, model)
    RANK = rank
    _REV_PARAMS = params
    _REV_CUT_MODEL = cut_model
    _REV_ERROR_PROFILE = error_profile


def _work(record):
    if isinstance(old._walk, Exception):
        raise old._walk
    pred, read = record
    res = process(pred, read, old._walk.refs, RANK, pts.MODEL, params=_REV_PARAMS)
    if _REV_CUT_MODEL == "hmm" and _REV_ERROR_PROFILE is not None:
        from . import bp_fusion_v2 as fv2
        cfg = resolve_params(_REV_PARAMS)
        sel = res["recovered"]["selection"]
        if sel["source"] == "walk_candidate" and sel["events"]:
            pseudo_out = dict(
                id=res["id"], length=res["length"], fused_state="D",
                integrated=res["recovered"],
            )
            blocks = pred["complete"].get("blocks")
            fv2.relocalize_events_v2(pseudo_out, read, old._walk.refs, _REV_ERROR_PROFILE, walk_blocks=blocks, params=cfg)
    return res


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "fastq", "pred", "rank", "out", "model"):
        parser.add_argument("--" + key, type=Path, required=key != "model")
    parser.add_argument("--params", type=Path, default=None, help="optional PipelineParams JSON")
    parser.add_argument("--error-profile", type=Path, default=None, help="optional ErrorProfileV2/V3 JSON")
    parser.add_argument("--cut-model", choices=("legacy", "hmm"), default="legacy")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.cut_model == "hmm" and args.error_profile is None:
        parser.error("--cut-model hmm requires --error-profile")
    from .error_profile import load_error_profile
    from .params import load_json
    cfg = load_json(args.params) if args.params else None
    prof = load_error_profile(args.error_profile) if args.error_profile else None
    rank = validate(json.loads(args.rank.read_text(encoding="utf-8")))
    model = pts.validate(json.loads(args.model.read_text(encoding="utf-8"))) if args.model else None
    design = old.load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    initargs = design.constructs, rank, model, cfg, args.cut_model, prof
    with old.cli._out(args.out) as write, ExitStack() as stack:
        stream = stack.enter_context(old.cli._open(args.pred, "rt"))
        inputs = pts.records(old.cli._rows(stream), old.iter_fastq(args.fastq))
        if args.workers == 1:
            _init(*initargs)
            rows = map(_work, inputs)
        else:
            pool = stack.enter_context(multiprocessing.Pool(args.workers, initializer=_init, initargs=initargs))
            rows = pool.imap(_work, inputs, chunksize=8)
        for row in rows:
            write(row)


if __name__ == "__main__":
    main()
