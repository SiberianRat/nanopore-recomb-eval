"""Retrospective comparison of neutral and junction-weighted breakpoint fits."""

from collections import defaultdict
from operator import index

import numpy as np

from . import bp_local as local


def equivalent(left_bytes, right_bytes, x, y):
    """Return inclusive left cuts giving the same complete hybrid as (x, y)."""
    x, y = index(x), index(y)
    if not (0 <= x <= len(left_bytes) and 0 <= y <= len(right_bytes)):
        raise ValueError("cut_out_of_bounds")
    lo = hi = x
    delta = y - x
    while lo > 0 and lo + delta > 0 and left_bytes[lo - 1] == right_bytes[lo + delta - 1]:
        lo -= 1
    while hi < len(left_bytes) and hi + delta < len(right_bytes) and left_bytes[hi] == right_bytes[hi + delta]:
        hi += 1
    return lo, hi


def _pairs(lref, rref, first, last, lw, rw, lp, rp):
    """Union alignment cuts with paired design boundaries and slot interiors."""
    try:
        xs, ys = local._homology(lref, rref, lw, rw, lp, rp)
    except ValueError as exc:
        if str(exc) != "no_homologous_cuts_between_anchors":
            raise
        pairs = set()
    else:
        pairs = set(zip(xs.tolist(), ys.tolist()))

    def add(x, y):
        if max(lw[0], lp) <= x <= lw[1] and rw[0] <= y <= min(rw[1], rp):
            pairs.add((int(x), int(y)))

    for i in range(first - 1, last):
        la, le = lref.split_coords[i]
        ra, re = rref.split_coords[i]
        if i < last - 1:
            for shift in range(-5, 6):
                add(le + shift, re + shift)
        llen, rlen = le - la, re - ra
        if rlen < 2:
            continue
        for x in range(max(lp, la + 1), le):
            dy, remainder = divmod((x - la) * rlen, llen)
            for offset in (dy, dy + bool(remainder)):
                add(x, ra + min(rlen - 1, max(1, offset)))
    if not pairs:
        raise ValueError("no_candidate_cuts_between_anchors")
    return sorted(pairs)


def _classes(left, right, pairs, boundaries):
    """Group sorted cuts by full hybrid and classify even unenumerated aliases."""
    by_delta = defaultdict(list)
    for x, y in boundaries:
        by_delta[y - x].append(x)
    last_group = {}
    spans = []
    member = []
    has_j = []
    has_i = []
    for x, y in pairs:
        delta = y - x
        group = last_group.get(delta)
        if group is None or x > spans[group][1]:
            lo, hi = equivalent(left, right, x, y)
            group = len(spans)
            spans.append((lo, hi))
            last_group[delta] = group
            nj = sum(lo <= cut <= hi for cut in by_delta[delta])
            has_j.append(nj > 0)
            has_i.append(nj < hi - lo + 1)
        member.append(group)
    return spans, np.asarray(member), np.asarray(has_j), np.asarray(has_i)


def _evidence(joint, member):
    """Return neutral log weights and condition each column on its native cut."""
    column = np.logaddexp.reduce(joint, axis=0)
    finite = np.isfinite(column)
    if not finite.any():
        raise ValueError("no_finite_path")
    np.subtract(joint, column, out=joint, where=finite)
    np.exp(joint, out=joint)
    size = np.bincount(member)
    group = np.full(len(size), -np.inf)
    np.logaddexp.at(group, member, column)
    # Divide once for the class mean and once to share that mean among members.
    return (group - 2 * np.log(size))[member]


def _summary(log_mass, conditional, start, pairs, boundaries, is_j, spans, member, has_j, has_i):
    mass = np.exp(log_mass - log_mass.max())
    mass /= mass.sum()
    read = conditional @ mass
    read /= read.sum()
    best = int(mass.argmax())
    group = member[best]
    x, y = pairs[best]
    support = np.zeros(len(pairs), dtype=bool)
    for lo, hi in local._hpd(mass, 0.95):
        support[lo:hi + 1] = True
    raw_j = is_j[support].any()
    raw_i = (~is_j[support]).any()
    supported = member[support]
    def call(j, i):
        return "B" if j and i else "J" if j else "I"

    return dict(
        point=start + int(read.argmax()),
        ranges=[[start + a, start + b] for a, b in local._hpd(read, 0.95)],
        native=[x, y], equiv=list(spans[group]), delta=y - x,
        map_j=bool(is_j[best]), raw_call=call(raw_j, raw_i),
        call=call(has_j[supported].any(), has_i[supported].any()),
        junctions=sorted({boundaries[pairs[i]]
                          for i in np.flatnonzero(support & is_j)}),
        j_mass=float(np.clip(mass[is_j].sum(), 0, 1))), bool(has_j[group] and has_i[group])


def _review(seq, qual, parents, vl, vr, odds):
    lref, rref = parents[vl["parent"]], parents[vr["parent"]]
    first, last = vl["slot"], vr["slot"]
    if not 1 <= first < last or vl["parent"] == vr["parent"]:
        raise ValueError("invalid_transition")
    lw, rw = local._window(lref, first, last), local._window(rref, first, last)
    a, lp = local._anchor(seq, vl, lref, True)
    b, rp = local._anchor(seq, vr, rref, False)
    if a >= b:
        raise ValueError("crossed_anchors")
    pairs = _pairs(lref, rref, first, last, lw, rw, lp, rp)
    xs, ys = np.asarray(pairs, dtype=np.intp).T
    ls = lref.full_seq[lp:int(xs.max())]
    rs = rref.full_seq[int(ys.min()):rp]
    obs, q = seq[a:b], qual[a:b]
    if (len(obs) + 1) * (len(ls) + len(rs) + 2 * len(pairs) + 2) > local._CELL_LIMIT:
        raise ValueError("window_too_large")
    f = local._forward(obs, q, ls)
    back = local._forward(obs[::-1], q[::-1], rs[::-1])
    joint = f[:, xs - lp]
    joint += back[::-1, rp - ys]
    del f, back
    boundaries = {(le, re): slot
                  for slot, ((_, le), (_, re)) in enumerate(
                      zip(lref.split_coords[:-1], rref.split_coords[:-1]), 1)}
    is_j = np.array([p in boundaries for p in pairs])
    spans, member, has_j, has_i = _classes(lref.full_seq, rref.full_seq, pairs, boundaries)
    weights = _evidence(joint, member)

    def summarize(log_mass):
        return _summary(log_mass, joint, a, pairs, boundaries, is_j,
                        spans, member, has_j, has_i)

    neutral, _ = summarize(weights)
    prior, mixed = summarize(weights + is_j * np.log(odds))
    wants_j = prior["raw_call"] == "J" and neutral["call"] != "J"
    reverted = mixed or wants_j or (prior["map_j"] and not neutral["map_j"])
    guarded = dict(neutral if reverted else prior)
    guarded["call"] = "B" if wants_j else prior["call"]
    return dict(odds=odds, neutral=neutral, prior=prior, guarded=guarded, reverted=reverted)


def review(seq, qual, parents, vl, vr, odds):
    """Review one visible event using the already oriented read and qualities."""
    odds = float(odds)
    if not 1 < odds <= 100:
        raise ValueError("junction odds must satisfy 1 < K <= 100")
    try:
        return _review(seq, qual, parents, vl, vr, odds)
    except ValueError as exc:
        if str(exc) not in {
                "no_alignment", "unsupported_vote_center", "crossed_anchors",
                "missing_reference_slot", "no_candidate_cuts_between_anchors",
                "window_too_large", "no_finite_path"}:
            raise
        return {"unavailable": str(exc)}
