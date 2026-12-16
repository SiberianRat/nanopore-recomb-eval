"""Conditional breakpoint localization between two oriented marker blocks."""

import math
from statistics import median

from .params import LEGACY_V041, resolve_params


_DRIFT = 7
_EDIT = 4
_WIDTH = 45
_SPACED_MASKS = (
    (0, 1, 2, 4, 5, 7, 8, 9, 10),
    (0, 1, 3, 4, 5, 6, 8, 9, 10),
)
_SEED_SPAN = 11


def _anchor(refs, seq, block, *, spaced=False):
    ref = refs[block["donor"]]
    s, e, x, y, count = (block[k] for k in ("start", "end", "x", "y", "count"))
    if not all(type(v) is int for v in (s, e, x, y, count)):
        raise ValueError
    parent, slots = ref.full_seq, ref.split_coords
    if not (0 <= s < e <= len(seq) and 0 <= x < y <= len(parent)):
        raise ValueError
    if not 2 <= count <= min(e - s, y - x) - 8:
        raise ValueError
    if spaced:
        # Each terminal seed must match all nine solid positions of one mask.
        if min(e - s, y - x) < _SEED_SPAN:
            raise ValueError
        for r, p in ((s, x), (e - _SEED_SPAN, y - _SEED_SPAN)):
            if not any(all(seq[r + i] == parent[p + i] for i in mask) for mask in _SPACED_MASKS):
                raise ValueError
    elif seq[s:s + 9] != parent[x:x + 9] or seq[e - 9:e] != parent[y - 9:y]:
        raise ValueError
    if len(slots) < 2:
        raise ValueError
    prev = slots[0][0]
    for lo, hi in slots:
        if not (type(lo) is int and type(hi) is int and prev == lo and 0 <= lo < hi <= len(parent)):
            raise ValueError
        prev = hi
    return parent, slots


# panel_geometry.exact_normalized_gap consumes this canonical 50-unit axis.
_AXIS_UNIT = 50
_LEGACY_SLOTS = 15


def _axis(slots, p):
    if p < slots[0][0]:
        return p - slots[0][0]
    for i, (lo, hi) in enumerate(slots):
        if p <= hi:
            return _AXIS_UNIT * (i + (p - lo) / (hi - lo))
    return _AXIS_UNIT * len(slots) + p - slots[-1][1]


def _slot_unit(ls, rs, slot_len_median=None):
    if slot_len_median is None:
        if len(ls) == len(rs) == _LEGACY_SLOTS:
            return None  # Preserve the historical mixed-width 15-slot calculation.
        slot_len_median = median(hi - lo for slots in (ls, rs) for lo, hi in slots)
    if type(slot_len_median) not in (int, float) or not math.isfinite(slot_len_median) or slot_len_median <= 0:
        raise ValueError("slot_len_median must be positive and finite")
    return slot_len_median


def _gap(ls, y, rs, x, n, slot_len_median=None):
    unit = _slot_unit(ls, rs, slot_len_median)
    if unit is None:
        return _axis(rs, x) - _axis(ls, y) - n
    # Lazy import: panel_geometry itself imports _axis and adaptive_drift.
    from .panel_geometry import exact_normalized_gap
    return exact_normalized_gap(ls, y, rs, x, n, unit)


def _thresholds(ls, rs, pf, slot_len_median=None):
    ret, skip = pf.return_gap_threshold, pf.skip_gap_threshold
    if _slot_unit(ls, rs, slot_len_median) is not None:
        half = min(hi - lo for slots in (ls, rs) for lo, hi in slots) / 2
        if ret == LEGACY_V041.path_fusion.return_gap_threshold:
            ret = -half
        if skip == LEGACY_V041.path_fusion.skip_gap_threshold:
            skip = half
    return ret, skip


def _arm(read, qual, parent, cut_params=None):
    """Best anchored alignment per read prefix, plus every final-row endpoint."""
    cp = cut_params if cut_params is not None else resolve_params(None).cut_model
    drift = cp.drift
    ins_pen = cp.ins_penalty
    del_pen = cp.del_penalty
    cap = cp.mismatch_cap
    q_step = cp.mismatch_q_step
    row = {j: j * del_pen for j in range(min(len(parent), drift) + 1)}
    best = [(0, 0)]
    inf = 10**6
    for i, (base, q) in enumerate(zip(read, qual), 1):
        prev, row = row, {}
        penalty = min(cap, 1 + (q - 33) // q_step)
        for j in range(max(0, i - drift), min(len(parent), i + drift) + 1):
            v = prev.get(j, inf) + ins_pen
            if j:
                sub = 0 if base == parent[j - 1] else penalty
                v = min(v, prev.get(j - 1, inf) + sub, row.get(j - 1, inf) + del_pen)
            row[j] = v
        j = min(row, key=lambda k: (row[k], abs(k - i), k), default=None)
        best.append((row[j], j) if j is not None else (inf, 0))
    return best, row


def _runs(points):
    runs = []
    for p in sorted(points):
        if runs and p == runs[-1][1] + 1:
            runs[-1][1] = p
        else:
            runs.append([p, p])
    return runs


def locate(refs, seq, qual, a, b, params=None, *, slot_len_median=None):
    """Return inclusive oriented interbase ranges conditional on the given anchors."""
    cfg = resolve_params(params)
    pf = cfg.path_fusion
    cp = cfg.cut_model
    names = [v.get("donor") if isinstance(v, dict) else None for v in (a, b)]
    out = dict(left=names[0], right=names[1], point=None, ranges=[], native=None,
               kind="unknown", status="invalid_anchors", gap=None)
    try:
        lp, ls = _anchor(refs, seq, a)
        rp, rs = _anchor(refs, seq, b)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return out
    start, end, y, x = a["end"], b["start"], a["y"], b["x"]
    n = end - start
    if n < 0 or len(ls) != len(rs):
        return out
    gap = round(_gap(ls, y, rs, x, n, slot_len_median), 6)
    ret, skip = _thresholds(ls, rs, pf, slot_len_median)
    out["gap"] = gap
    if gap <= ret:
        out["kind"] = "return"
    elif gap >= skip:
        out["kind"] = "skip"
    elif names[0] != names[1]:
        out["kind"] = "ordered"
    else:
        out["status"] = "collinear"
        return out
    if n > cp.max_unanchored_len:
        out["status"] = "long_gap"
        return out
    if not isinstance(qual, (bytes, bytearray, str)) or len(qual) != len(seq):
        out["status"] = "invalid_quality"
        return out
    read, q = seq[start:end], qual[start:end]
    q = list(map(ord, q)) if isinstance(q, str) else q
    if any(v < 33 or v > 126 for v in q):
        out["status"] = "invalid_quality"
        return out
    span = n + cp.drift
    left, lrow = _arm(read, q, lp[y:y + span], cp)
    right, rrow = _arm(read[::-1], q[::-1], rp[max(0, x - span):x][::-1], cp)
    fits = {}
    for i in range(n + 1):
        lc, lj = left[i]
        rc, rj = right[n - i]
        fits[start + i] = (lc + rc, y + lj, x - rj)
    optimum = min(v[0] for v in fits.values())
    if optimum > cp.segment_reject_scale * max(cp.segment_reject_min_units, n / cp.segment_reject_len_divisor):
        out["status"] = "high_cost"
        return out
    limit = optimum + cp.candidate_tolerance
    fits = {p: v for p, v in fits.items() if v[0] <= limit}

    # At a marker edge one arm is empty. Project each admissible opposite
    # endpoint through exact shared bases so the anchor cannot clip a tie.
    for step, edge, row in ((-1, start, rrow), (1, end, lrow)):
        for j, cost in row.items():
            if cost > limit:
                continue
            p = edge
            l, r = (y, x - j) if step < 0 else (y + j, x)
            while True:
                d = -1 if step < 0 else 0
                u, v, t = l + d, r + d, p + d
                if not (0 <= u < len(lp) and 0 <= v < len(rp) and 0 <= t < len(seq)):
                    break
                if lp[u] != rp[v]:
                    break
                if not a["start"] <= t < b["end"] or seq[t] != lp[u]:
                    out["status"] = "uncertain_edge"
                    return out
                p, l, r = p + step, l + step, r + step
                if p not in fits or cost < fits[p][0]:
                    fits[p] = (cost, l, r)
                if len(fits) > cp.max_candidate_width:
                    out["status"] = "diffuse"
                    return out
    if len(fits) > cp.max_candidate_width:
        out["status"] = "diffuse"
        return out
    modes = _runs(p for p, v in fits.items() if v[0] == optimum)
    lo, hi = max(modes, key=lambda run: run[1] - run[0])
    point = (lo + hi) // 2
    return dict(out, status="ok", point=point, ranges=_runs(fits), native=list(fits[point][1:]))
