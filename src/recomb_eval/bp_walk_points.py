"""Retrospective point localization conditional on a frozen walk selection."""

import argparse
import json
import math
import multiprocessing
from contextlib import ExitStack
from copy import deepcopy
from itertools import zip_longest
from pathlib import Path

from . import bp_walk_cli as old
from . import bp_walk_cut as cut
from .params import resolve_params


MODEL = None
VERSION = "walk-points-2"
MIN_COUNT = 12
ERROR = tuple(min(.33, max(.0003, e)) for e in old._ERROR)


def _error_table(cp):
    if cp.prob_e_min == 0.0003 and cp.prob_e_max == 0.33:
        return ERROR
    return tuple(min(cp.prob_e_max, max(cp.prob_e_min, e)) for e in old._ERROR)


def _arm(seq, qual, parent, cut_params=None):
    """Forward endpoint weights, scaled by a common log factor per row."""
    if len(seq) != len(qual):
        raise ValueError("arm sequence and quality lengths differ")
    if not seq:
        yield 0., {0: 1.}
        return
    cp = cut_params if cut_params is not None else resolve_params(None).cut_model
    err = _error_table(cp)
    drift = cp.drift
    sub_div = cp.prob_sub_div
    ins_div = cp.prob_ins_div
    del_div = cp.prob_del_div
    deletion = err[qual[0]] / del_div
    row = {j: deletion ** j for j in range(min(drift, len(parent)) + 1)}
    scale = 0.
    yield scale, row
    for i, (base, q) in enumerate(zip(seq, qual), 1):
        e = err[q]
        prev, row = row, {}
        for j in range(max(0, i - drift), min(len(parent), i + drift) + 1):
            value = prev.get(j, 0.) * (e / ins_div)
            if j:
                sub = 1 - e if base == parent[j - 1] else e / sub_div
                value += prev.get(j - 1, 0.) * sub + row.get(j - 1, 0.) * (e / del_div)
            row[j] = value
        peak = max(row.values(), default=0.)
        if peak:
            row = {j: v / peak for j, v in row.items()}
            scale += math.log(peak)
        else:
            row = {}
        yield scale, row


def _native(refs, event):
    lp, rp = (refs[event[key]].full_seq for key in ("left", "right"))
    l, r = event["native"]
    if not (type(l) is type(r) is int and 0 <= l <= len(lp) and 0 <= r <= len(rp)):
        raise ValueError("invalid native coordinates")
    return lp, rp, l, r


def shifts(refs, event):
    try:
        lp, rp, l, r = _native(refs, event)
    except (ValueError, KeyError, TypeError, AttributeError):
        return "unknown", None, None
    lo = hi = 0
    while l + lo > 0 and r + lo > 0 and lp[l + lo - 1] == rp[r + lo - 1]:
        lo -= 1
    while l + hi < len(lp) and r + hi < len(rp) and lp[l + hi] == rp[r + hi]:
        hi += 1
    return ("equivalent" if hi != lo else "local_unique"), lo, hi


def _kind(delta, pf=None):
    pf = pf if pf is not None else resolve_params(None).path_fusion
    return "return" if delta <= pf.return_gap_threshold else "skip" if delta >= pf.skip_gap_threshold else "ordered"


def _joint(left, right, kind, cut_params=None, pf=None):
    """Sum compatible endpoint pairs and their boundary-only subset."""
    cp = cut_params if cut_params is not None else resolve_params(None).cut_model
    pf = pf if pf is not None else resolve_params(None).path_fusion
    mult = cp.boundary_prior_mult
    mass = boundary_mass = best = weighted_best = 0.
    pair = weighted_pair = None
    for l, la, lb, lw in left:
        compatible = [(r, rb, rw) for r, ra, rb, rw in right if _kind(ra - la, pf) == kind]
        mass += lw * sum(rw for _, _, rw in compatible)
        if lb:
            boundary_mass += lw * sum(rw for _, rb, rw in compatible if rb)
        for r, rb, rw in compatible:
            joint = lw * rw
            if joint > best:
                best, pair = joint, [l, r]
            weighted = joint * (mult if lb and rb else 1)
            if weighted > weighted_best:
                weighted_best, weighted_pair = weighted, [l, r]
    return mass, mass + (mult - 1) * boundary_mass, pair, weighted_pair


def _fits(refs, seq, qual, a, b, event, params=None):
    cfg = resolve_params(params)
    cp, pf = cfg.cut_model, cfg.path_fusion
    lp, ls = cut._anchor(refs, seq, a)
    rp, rs = cut._anchor(refs, seq, b)
    if (a["donor"], b["donor"]) != (event["left"], event["right"]):
        return {}
    _, _, l, r = _native(refs, event)
    kind = event["kind"]
    start, end = a["end"], b["start"]
    if not 0 <= end - start <= cp.max_unanchored_len or _kind(cut._axis(rs, r) - cut._axis(ls, l), pf) != kind:
        return {}
    points = []
    for lo, hi in event["ranges"]:
        if not (type(lo) is type(hi) is int and a["start"] <= lo <= hi <= b["end"]):
            return {}
        if points and lo <= points[-1]:
            return {}
        points.extend(range(lo, hi + 1))
    if event["point"] not in points:
        return {}
    lo, hi = min(start - 8, points[0]), max(end + 8, points[-1])
    origin, limit = a["y"] - (start - lo), b["x"] + (hi - end)
    if (origin < a["x"] or limit > b["y"] or seq[lo:start] != lp[origin:a["y"]]
            or seq[end:hi] != rp[b["x"]:limit]):
        return {}
    window, q, span = seq[lo:hi], qual[lo:hi], hi - lo + cp.drift
    left = list(_arm(window, q, lp[origin:origin + span], cp))
    right = list(_arm(window[::-1], q[::-1], rp[max(0, limit - span):limit][::-1], cp))
    lb, rb = ({x for x, _ in slots[1:]} for slots in (ls, rs))
    fits = {}
    for p in points:
        sl, wl = left[p - lo]
        sr, wr = right[hi - p]
        lhs = [(v, cut._axis(ls, v), v in lb, w) for j, w in wl.items() for v in (origin + j,)]
        rhs = [(v, cut._axis(rs, v), v in rb, w) for j, w in wr.items() for v in (limit - j,)]
        mass, weighted, pair, wp = _joint(lhs, rhs, kind, cp, pf)
        if mass:
            fits[p] = sl + sr + math.log(mass), sl + sr + math.log(weighted), pair, wp
    return fits


def _support(fits, point, column):
    peak = max(row[column] for row in fits.values())
    return math.exp(fits[point][column] - peak) / sum(math.exp(row[column] - peak) for row in fits.values())


def choose(fits, original, cut_params=None):
    if original not in fits:
        return None
    cp = cut_params if cut_params is not None else resolve_params(None).cut_model
    best = max(fits, key=lambda p: fits[p][0])
    quality = best if fits[best][0] - fits[original][0] > math.log(cp.quality_move_ratio) else original
    eligible = [p for p in fits if fits[p][0] >= fits[best][0] + math.log(cp.prior_eligible_ratio)]
    winner = max(eligible, key=lambda p: fits[p][1])
    refined = winner if fits[winner][1] - fits[quality][1] >= math.log(cp.quality_move_ratio) else quality
    return quality, refined, _support(fits, refined, 1)


def validate(model):
    if (not isinstance(model, dict) or set(model) != {"version", "path", "point", "prior_point"}
            or model["version"] != VERSION):
        raise ValueError("unsupported calibration model")
    for table in (model["path"], model["point"], model["prior_point"]):
        if not isinstance(table, dict):
            raise ValueError("invalid calibration table")
        for key, cell in table.items():
            if not isinstance(key, str) or not isinstance(cell, list) or len(cell) != 2:
                raise ValueError("invalid calibration group")
            n, probability = cell
            if (type(n) is not int or n < 1 or type(probability) not in (float, int)
                    or not 0 < probability < 1):
                raise ValueError("invalid calibration frequency")
    return model


def fit(counts):
    model = {"version": VERSION}
    for name in ("path", "point", "prior_point"):
        table = counts.get(name, {}) if name == "prior_point" else counts[name]
        model[name] = {k: [n, (correct + .5) / (n + 1)] for k, (n, correct) in table.items()}
    return validate(model)


def _lookup(model, table, keys, min_count=MIN_COUNT):
    for key in keys:
        cell = (model or {}).get(table, {}).get(key)
        if cell and cell[0] >= min_count:
            return cell[1], cell[0], key
    return None, 0, None


def confidence(model, table, keys, min_count=MIN_COUNT):
    return _lookup(model, table, keys, min_count=min_count)[:2]


def point_keys(group):
    source, _, _, support, _ = group.split("|")
    return group, f"{source}|{support}", source


def _annotate(event, refs, n, strand, source, group, support, model, table, prior_used=False, params=None):
    min_count = resolve_params(params).calibration.walk_points_min_count
    p = event.get("point")
    info, lo, hi = ("unknown", None, None) if p is None else shifts(refs, event)
    junction = None
    if info != "unknown":
        try:
            junction = all(any(x == position for x, _ in refs[event[side]].split_coords[1:])
                           for side, position in zip(("left", "right"), event["native"]))
        except (AttributeError, KeyError, TypeError, ValueError):
            junction = None
    pg = raw = None
    keys = ()
    if p is not None:
        raw = p if strand == "+" else n - p
        bucket = "missing" if support is None else str(min(9, int(10 * support)))
        pg = f"{group}|{bucket}|{info}"
        if source == "baseline" or support is not None:
            keys = point_keys(pg)
    prob, count, key = _lookup(model, table, keys, min_count=min_count)
    event.update(raw_point=raw, raw_support=support, prior_used=prior_used, native_junction=junction,
                 identifiability=info, shift_min=lo, shift_max=hi, point_group=pg,
                 point_confidence=prob, point_n=count, point_calibration_key=key)


def process(pred, read, refs, model=None, params=None):
    cfg = resolve_params(params)
    row = pred["complete"]
    identifier = pred["id"]
    source = row["selection"]["source"]
    strand = pred["base_strand"] if source == "baseline" else row["strand"]
    base = dict(id=identifier, strand=strand, selection=deepcopy(row["selection"]))
    sel = base["selection"]
    seq, qual = read.sequence.upper(), read.quality
    n = len(seq)
    rid = read.read_id.decode() if isinstance(read.read_id, bytes) else read.read_id
    if (rid != identifier or row["id"] != rid or type(pred["length"]) is not int or pred["length"] != n
            or ("length" in row and (type(row["length"]) is not int or row["length"] != n))
            or len(qual) != n or any(q < 33 or q > 126 for q in qual)
            or seq.translate(None, b"ACGTRYSWKMBDHVN")):
        raise ValueError(f"invalid aligned read {identifier!r}")
    needs_strand = source == "walk_candidate" or sel["donors"] or sel["events"]
    if strand not in ("+", "-") and (strand is not None or needs_strand):
        raise ValueError(f"invalid strand on {identifier!r}")
    if source == "walk_candidate" and pred["base_strand"] in ("+", "-") and pred["base_strand"] != strand:
        raise ValueError(f"invalid strand on {identifier!r}")
    if strand == "-":
        seq, qual = seq.translate(old._RC)[::-1], qual[::-1]
    quality, refined = deepcopy(base), deepcopy(base)
    events = sel["events"]
    band = "high" if n and sum(old._ERROR[q] for q in qual) <= cfg.path_fusion.fusion_low_q_error * n else "low"
    integrity = (pred.get("audit") or {}).get("integrity")
    clean = integrity in ("consistent", "protected_state") and all(e.get("status") == "ok" for e in events)
    risk = "inherited" if source == "baseline" else "clean" if clean else "flagged"
    group = f"{source}|{risk}|{band}"
    pc, pn, path_key = _lookup(model, "path", [group] if sel["donors"] else [],
                               min_count=cfg.calibration.walk_points_min_count)
    blocks = row.get("blocks") or []
    aligned = (source == "walk_candidate" and len(blocks) == len(events) + 1
               and [b.get("donor") for b in blocks] == sel["donors"] and row.get("events") == events)
    for i, event in enumerate(refined["selection"]["events"]):
        qevent = quality["selection"]["events"][i]
        p = event.get("point")
        if p is not None and (type(p) is not int or not 0 <= p <= n):
            raise ValueError(f"invalid point on {identifier!r}")
        qsupport = rsupport = None
        changed = False
        if p is not None and aligned and event.get("status") == "ok":
            try:
                fits = _fits(refs, seq, qual, blocks[i], blocks[i + 1], event, cfg)
            except (KeyError, ValueError, IndexError, TypeError, AttributeError):
                fits = {}
            choice = choose(fits, p, cfg.cut_model)
            if choice:
                qp, rp, rsupport = choice
                qsupport = _support(fits, qp, 0)
                qevent.update(point=qp, native=fits[qp][2])
                event.update(point=rp, native=fits[rp][3])
                changed = qp != rp or qevent["native"] != event["native"]
        _annotate(qevent, refs, n, strand, source, group, qsupport, model, "point", params=cfg)
        _annotate(event, refs, n, strand, source, group, rsupport, model, "prior_point", changed, params=cfg)
    return dict(id=identifier, reason=pred.get("reason"), length=n, base_strand=pred["base_strand"],
                baseline=base, quality=quality, refined=refined, path_group=group,
                path_confidence=pc, path_n=pn, path_calibration_key=path_key,
                primary="quality", refined_role="exploratory_junction_prior")


def _init(constructs, model):
    global MODEL
    old._init(constructs, False)
    MODEL = model


def _work(record):
    if isinstance(old._walk, Exception):
        raise old._walk
    return process(*record, old._walk.refs, MODEL)


def records(predictions, reads):
    seen = set()
    for pred, read in zip_longest(predictions, reads):
        if pred is None or read is None:
            raise ValueError("prediction and FASTQ counts differ")
        rid = pred["id"]
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ValueError(f"empty or duplicate ID {rid!r}")
        seen.add(rid)
        yield pred, read


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "fastq", "pred", "out", "model"):
        parser.add_argument("--" + key, type=Path, required=key != "model")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    model = validate(json.loads(args.model.read_text(encoding="utf-8"))) if args.model else None
    design = old.load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    with old.cli._out(args.out) as write, ExitStack() as stack:
        stream = stack.enter_context(old.cli._open(args.pred, "rt"))
        inputs = records(old.cli._rows(stream), old.iter_fastq(args.fastq))
        if args.workers == 1:
            _init(design.constructs, model)
            rows = map(_work, inputs)
        else:
            pool = stack.enter_context(multiprocessing.Pool(
                args.workers, initializer=_init, initargs=(design.constructs, model)))
            rows = pool.imap(_work, inputs, chunksize=8)
        for row in rows:
            write(row)


if __name__ == "__main__":
    main()
