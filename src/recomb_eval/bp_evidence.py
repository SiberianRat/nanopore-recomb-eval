"""Neutral, quality-aware breakpoint evidence between two oriented anchors."""

from bisect import bisect_left

import numpy as np

from . import bp_junction, bp_local, bp_recover


def _candidates(left, right, u, v):
    ls, rs = left.split_coords, right.split_coords
    if len(ls) != len(rs):
        return []
    slots = []
    for i, ((la, le), (ra, re)) in enumerate(zip(ls, rs)):
        if not (0 <= la <= le <= len(left.full_seq) and 0 <= ra <= re <= len(right.full_seq)):
            return []
        if le >= u and ra <= v:
            slots.append(i)
        if i + 1 < len(ls) and le + 10 >= u and re - 10 <= v:
            slots.extend((i, i + 1))
    if not slots:
        return []
    lo, hi = min(slots), max(slots)
    work = sum(b - a + d - c + 24 for (a, b), (c, d) in zip(ls[lo:hi + 1], rs[lo:hi + 1]))
    if work > 8192:
        return []
    return [(x, y) for x, y in bp_recover._pairs(ls, rs, lo, hi)
            if u <= x <= len(left.full_seq) and 0 <= y <= v]


def _anchor_ok(obs, q, ref):
    return sum(c == d and c in b"ACGT" and score >= 38
               for c, d, score in zip(obs[:4], ref[:4], q[:4])) >= 3


def _interval(prob, point):
    for width in range(1, min(5, len(prob)) + 1):
        starts = range(max(0, point - width + 1), min(point, len(prob) - width) + 1)
        mass, neg_start = max((float(prob[i:i + width].sum()), -i) for i in starts)
        if mass >= 0.975:
            return -neg_start, -neg_start + width - 1, min(mass, 1.0)
    return None


def _trace(obs, left, right, u, v, pair):
    x, y = pair
    return list(bp_local._path(obs, left[u:x] + right[y:v]))


def _near_gap(trace, lo, hi):
    # A minimum-edit trace can split one loss across short intervening matches.
    return sum(n for i, _, n, op in trace
               if op == "D" and lo - 8 <= i <= hi + 8) >= 8


def _projected_gap(obs, qual, native, lo, hi):
    """Could a best placement of the arm's net deletion fall within [lo, hi]?"""
    loss = len(native) - len(obs)
    if loss < 8:
        return False
    # Start with the deletion at zero. Moving it past one read base swaps
    # that base's right-end projection for its left-end projection.
    score = best = 0
    near = 0 if lo <= 0 <= hi else float("-inf")
    bases = zip(obs, qual, native, native[loss:])
    for join, (base, q, before, after) in enumerate(bases, 1):
        if q >= 38 and base in b"ACGT" and before in b"ACGT" and after in b"ACGT":
            score += (q - 33) * ((base == before) - (base == after))
        best = max(best, score)
        if lo <= join <= hi:
            near = max(near, score)
    return near == best


def _diagnostic(trace, obs, q, point, left, right, u, pair):
    """Require an observed donor-discriminating match on each side of the cut."""
    x, y = pair
    sides = set()
    for i, j, n, op in trace:
        if op != "=":
            continue
        for k in range(max(i, point - 8), min(i + n, point + 8)):
            offset = j + k - i - (x - u)
            if (k < point) != (offset < 0) or q[k] < 38 or obs[k] not in b"ACGT":
                continue
            donor, pos = (right, y + offset) if offset < 0 else (left, x + offset)
            if 0 <= pos < len(donor) and donor[pos] in b"ACGT" and donor[pos] != obs[k]:
                sides.add(offset < 0)
    return len(sides) == 2


def infer(seq, qual, refs, hit, joins):
    """Return a localized split in oriented interbase coordinates, or abstain."""
    if not isinstance(seq, bytes) or not isinstance(qual, bytes) or len(seq) != len(qual):
        return None
    a, b, u, v = (hit.get(k) for k in ("a", "b", "u", "v"))
    if not all(isinstance(i, int) for i in (a, b, u, v)):
        return None
    lref, rref = refs.get(hit.get("left")), refs.get(hit.get("right"))
    if lref is None or rref is None or hit["left"] == hit["right"]:
        return None
    left, right = lref.full_seq, rref.full_seq
    if not (0 <= a < b <= len(seq) and 8 <= b - a <= 512
            and 0 <= u < len(left) and 0 < v <= len(right)):
        return None
    obs, q = seq[a:b], qual[a:b]
    if not (_anchor_ok(obs, q, left[u:u + 4])
            and _anchor_ok(obs[::-1], q[::-1], right[max(0, v - 4):v][::-1])):
        return None
    pairs = _candidates(lref, rref, u, v)
    if not pairs:
        return None
    xs, ys = np.asarray(pairs, dtype=np.intp).T
    # Let pure paths continue past the last cut and choose their own endpoint.
    lend = min(len(left), u + max(len(obs), int(xs.max()) - u) + 8)
    rstart = max(0, v - max(len(obs), v - int(ys.min())) - 8)
    if (len(obs) + 1) * (lend - u + v - rstart + 2 * len(pairs) + 2) > bp_local._CELL_LIMIT:
        return None
    f = bp_local._forward(obs, q, left[u:lend])
    back = bp_local._forward(obs[::-1], q[::-1], right[rstart:v][::-1])
    pure = max(f[-1].max(), back[-1].max())
    joint = f[:, xs - u] + back[::-1, v - ys]
    del f, back
    _, member, _, _ = bp_junction._classes(left, right, pairs, ())
    weights = bp_junction._evidence(joint, member)
    # Recover each hybrid class's mean likelihood before sharing it among aliases.
    class_scores = weights + np.log(np.bincount(member))[member]
    best = int(class_scores.argmax())
    if class_scores[best] - pure < 3.0:
        return None
    joint *= np.exp(weights - weights.max())
    prob = joint.sum(axis=1)
    prob /= prob.sum()
    point = int(prob.argmax())
    interval = _interval(prob, point)
    if interval is None:
        return None
    lo, hi, mass = interval
    if lo < 3 or len(obs) - hi < 3:
        return None
    j = bisect_left(joins, a + lo - 4)
    if j < len(joins) and joins[j] <= a + hi + 4:
        return None
    pair = pairs[int(joint[point].argmax())]
    x, y = pair
    if (_projected_gap(obs[:point], q[:point], left[u:x], lo - 4, hi + 4)
            or _projected_gap(obs[point:], q[point:], right[y:v],
                              lo - point - 4, hi - point + 4)):
        return None
    trace = _trace(obs, left, right, u, v, pair)
    if _near_gap(trace, lo, hi) or not _diagnostic(trace, obs, q, point, left, right, u, pair):
        return None
    if pairs[best] != pair and _near_gap(_trace(obs, left, right, u, v, pairs[best]), lo, hi):
        return None
    return dict(point=a + point, ranges=[[a + lo, a + hi]], native=list(pair),
                mass=mass, reason="localized_split")
