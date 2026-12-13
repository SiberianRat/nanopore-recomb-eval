"""Conditional breakpoint localization between two oriented marker blocks."""


_DRIFT = 7
_EDIT = 4
_WIDTH = 45


def _anchor(refs, seq, block):
    ref = refs[block["donor"]]
    s, e, x, y, count = (block[k] for k in ("start", "end", "x", "y", "count"))
    if not all(type(v) is int for v in (s, e, x, y, count)):
        raise ValueError
    parent, slots = ref.full_seq, ref.split_coords
    if not (0 <= s < e <= len(seq) and 0 <= x < y <= len(parent)):
        raise ValueError
    if not 2 <= count <= min(e - s, y - x) - 8:
        raise ValueError
    if seq[s:s + 9] != parent[x:x + 9] or seq[e - 9:e] != parent[y - 9:y]:
        raise ValueError
    if len(slots) != 15:
        raise ValueError
    prev = slots[0][0]
    for lo, hi in slots:
        if not (type(lo) is int and type(hi) is int and prev == lo and 0 <= lo < hi <= len(parent)):
            raise ValueError
        prev = hi
    return parent, slots


def _axis(slots, p):
    if p < slots[0][0]:
        return p - slots[0][0]
    for i, (lo, hi) in enumerate(slots):
        if p <= hi:
            return 50 * (i + (p - lo) / (hi - lo))
    return 50 * len(slots) + p - slots[-1][1]


def _arm(read, qual, parent):
    """Best anchored alignment per read prefix, plus every final-row endpoint."""
    row = {j: j * _EDIT for j in range(min(len(parent), _DRIFT) + 1)}
    best = [(0, 0)]
    inf = 10**6
    for i, (base, q) in enumerate(zip(read, qual), 1):
        prev, row = row, {}
        penalty = min(_EDIT, 1 + (q - 33) // 8)
        for j in range(max(0, i - _DRIFT), min(len(parent), i + _DRIFT) + 1):
            v = prev.get(j, inf) + _EDIT
            if j:
                sub = 0 if base == parent[j - 1] else penalty
                v = min(v, prev.get(j - 1, inf) + sub, row.get(j - 1, inf) + _EDIT)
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


def locate(refs, seq, qual, a, b):
    """Return inclusive oriented interbase ranges conditional on the given anchors."""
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
    if n < 0:
        return out
    gap = round(_axis(rs, x) - _axis(ls, y) - n, 6)
    out["gap"] = gap
    if gap <= -25:
        out["kind"] = "return"
    elif gap >= 25:
        out["kind"] = "skip"
    elif names[0] != names[1]:
        out["kind"] = "ordered"
    else:
        out["status"] = "collinear"
        return out
    if n > 155:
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
    span = n + _DRIFT
    left, lrow = _arm(read, q, lp[y:y + span])
    right, rrow = _arm(read[::-1], q[::-1], rp[max(0, x - span):x][::-1])
    fits = {}
    for i in range(n + 1):
        lc, lj = left[i]
        rc, rj = right[n - i]
        fits[start + i] = (lc + rc, y + lj, x - rj)
    optimum = min(v[0] for v in fits.values())
    if optimum > _EDIT * max(2, n / 5):
        out["status"] = "high_cost"
        return out
    limit = optimum + _EDIT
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
                if len(fits) > _WIDTH:
                    out["status"] = "diffuse"
                    return out
    if len(fits) > _WIDTH:
        out["status"] = "diffuse"
        return out
    modes = _runs(p for p, v in fits.items() if v[0] == optimum)
    lo, hi = max(modes, key=lambda run: run[1] - run[0])
    point = (lo + hi) // 2
    return dict(out, status="ok", point=point, ranges=_runs(fits), native=list(fits[point][1:]))
