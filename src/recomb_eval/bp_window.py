"""Conditional read-coordinate intervals on an already called donor path."""

from itertools import combinations

import numpy as np

from . import bp_evidence as ev
from . import bp_junction as junction
from . import bp_local as local
from .bp_bridge import _solve
from .bp_dual import DualLocal


def _anchors(seq, qual, parent, p, cut, side, room):
    hits = []
    for d in range(10, min(45, room) + 1):
        a = p - d if side < 0 else p + d - 6
        word = seq[a:a + 6]
        if min(qual[a:a + 6]) < 39 or any(c not in b"ACGT" for c in word):
            continue
        guess = cut + a - p
        lo, end = max(0, guess - 5), min(len(parent), guess + 11)
        pos = parent.find(word, lo, end)
        if pos >= 0 and parent.find(word, pos + 1, end) < 0:
            off = 0 if side < 0 else 6
            hits.append((d, a + off, pos + off))
    return [min(hits, key=lambda hit: abs(hit[0] - d))[1:] for d in (15, 28, 42)] if hits else []


def _ranges(points):
    ranges = []
    for p in sorted(points):
        if ranges and ranges[-1][1] + 1 == p:
            ranges[-1][1] = p
        else:
            ranges.append([p, p])
    return ranges


def _window(seq, qual, refs, edge, lhs, rhs):
    (a, u), (b, v) = lhs, rhs
    lref, rref = refs[edge["left"]], refs[edge["right"]]
    left, right = lref.full_seq, rref.full_seq
    obs, q = seq[a:b], qual[a:b]
    pairs = sorted({(int(x), int(y)) for x, y in ev._candidates(lref, rref, u, v)})
    if not pairs:
        return dict(status="no_pairs")
    xs, ys = np.asarray(pairs, dtype=np.intp).T
    lend = min(len(left), u + max(len(obs), int(xs.max()) - u) + 8)
    start = max(0, v - max(len(obs), v - int(ys.min())) - 8)
    if (len(obs) + 1) * (lend - u + v - start + 2 * len(pairs) + 2) > local._CELL_LIMIT:
        return dict(status="window_too_large")
    f = local._forward(obs, q, left[u:lend])
    back = local._forward(obs[::-1], q[::-1], right[start:v][::-1])
    pure = max(f[-1].max(), back[-1].max())
    joint = f[:, xs - u] + back[::-1, v - ys]
    spans, member, _, _ = junction._classes(left, right, pairs, ())
    try:
        weights = junction._evidence(joint, member)
    except ValueError as exc:
        if str(exc) != "no_finite_path":
            raise
        return dict(status="no_finite_path")
    scores = weights + np.log(np.bincount(member))[member]
    best = int(scores.argmax())
    gain = float(scores[best] - pure)
    if not np.isfinite(gain):
        return dict(status="nonfinite_gain")
    if gain < 3:
        return dict(status="weak_gain", gain=gain)
    joint *= np.exp(weights - weights.max())
    prob = joint.sum(axis=1)
    prob /= prob.sum()
    k = int(prob.argmax())
    ranked = np.sort(prob)[::-1]
    threshold = ranked[np.searchsorted(ranked.cumsum(), 0.95)]
    selected = set(map(int, np.flatnonzero(prob >= threshold * (1 - 1e-12))))
    group = member[best]
    col = int(np.where(member == group, joint[k], -1).argmax())
    x, y = pairs[col]
    lo, hi = spans[group]
    if lo < u or y + hi - x > v:
        return dict(status="alias_outside_window", gain=gain, width=hi - lo + 1)
    trace = ev._trace(obs, left, right, u, v, (x, y))
    projected = set()
    for i, j, n, op in trace:
        first, last = max(j, lo - u), min(j + n, hi - u)
        if op == "I":
            if lo - u <= j <= hi - u:
                return dict(status="alias_gap", gain=gain)
        elif first <= last:
            if op == "D":
                return dict(status="alias_gap", gain=gain)
            projected.update(range(i + first - j, i + last - j + 1))
    if len(projected) != hi - lo + 1 or min(abs(k - p) for p in projected) > 2:
        return dict(status="projection_mismatch", gain=gain)
    selected.update(projected)
    s, t = min(selected), max(selected)
    detail = dict(gain=gain, width=len(selected), span=t - s + 1)
    if len(selected) > 25 or t - s + 1 > 32:
        return dict(detail, status="diffuse")
    if s < 3 or len(obs) - t < 3:
        return dict(detail, status="window_end")
    if (ev._near_gap(trace, s, t)
            or ev._projected_gap(obs[:k], q[:k], left[u:x], s - 4, t + 4)
            or ev._projected_gap(obs[k:], q[k:], right[y:v], s - k - 4, t - k + 4)):
        return dict(detail, status="local_gap")
    return dict(detail, status="supported", point=a + k, positions={a + n for n in selected},
                projection=(a + min(projected), a + max(projected)), native=[x, y], alias=[lo, hi],
                peak=float(prob[k]), mass=min(1.0, float(prob[sorted(selected)].sum())))


def _trace_note(trace, penalty, i, offset, parents):
    note = dict(penalty=penalty, donors=list(trace["donors"]), joins=[offset + j for j in trace["joins"]])
    if i < len(trace["events"]):
        e = trace["events"][i]
        l, r = e["left"], e["right"]
        x, y = e["native"]
        note.update(left=l, right=r, point=offset + e["point"], native=[x, y],
                    alias=list(junction.equivalent(parents[l], parents[r], x, y)))
    return note


class WindowReview(DualLocal):
    def _edge(self, item, seq, qual, strand, edge, other, joins, limits, strict_limits, starts, offset, size):
        p, (x, y) = edge["point"], edge["native"]
        strict = self._consensus(seq, qual, strand, edge, other, joins, *strict_limits, starts)
        if strict:
            e = strict[0]
            item["strict"] = dict(point=e["point"] + offset, native=list(e["native"]),
                                  ranges=[[a + offset, b + offset] for a, b in e["ranges"]])
        gap = min((abs(j - k) for j in joins for k in (p, other)), default=9999)
        item["gap"] = gap
        if gap <= 7:
            return "near_gap"
        lo = max([limits[0]] + [j + 1 for j in joins if j < p])
        hi = min([limits[1]] + [j - 1 for j in joins if j > p])
        l, r = edge["left"], edge["right"]
        lhs = _anchors(seq, qual, self.seq[l], p, x, -1, p - lo)
        rhs = _anchors(seq, qual, self.seq[r], p, y, 1, hi - p)
        windows = list(dict.fromkeys(zip(lhs, rhs)))
        item["windows"] = []
        hits = []
        for left, right in windows:
            hit = _window(seq, qual, self.refs, edge, left, right)
            note = {k: hit[k] for k in ("status", "gain", "width", "span") if k in hit}
            item["windows"].append(dict(note, bounds=[left[0] + offset, right[0] + offset]))
            if hit["status"] == "supported":
                hits.append(hit)
        if any(w["status"] in ("alias_gap", "local_gap") for w in item["windows"]):
            return "alignment_gap"
        if len(hits) < 2:
            return "insufficient_anchors" if len(windows) < 2 else "insufficient_support"
        for h in hits:
            a, b = h["projection"]
            if not all(a - 5 <= k <= b + 5 for k in (p, other)):
                return "rough_disagreement"
            s, t = min(h["positions"]), max(h["positions"])
            if s <= lo or t >= hi or min(s, len(seq) - t) < 8:
                return "cut_or_end"
            if any(s - 7 <= j <= t + 7 for j in joins):
                return "near_gap"
            if any(s - 8 <= k <= t - 1 for donor, positions in starts.items()
                   if donor not in (l, r) for k in positions):
                return "third_donor"
        for h, g in combinations(hits, 2):
            same = (h["alias"] == g["alias"] and
                    h["native"][0] - h["native"][1] == g["native"][0] - g["native"][1])
            overlap = len(h["positions"] & g["positions"])
            if (not same and abs(h["point"] - g["point"]) > 2) or 2 * overlap < max(h["width"], g["width"]):
                return "window_disagreement"
        h = max(hits, key=lambda hit: (hit["gain"], hit["mass"]))
        k = h["point"]
        ranges = _ranges({pos + offset for pos in h["positions"]})
        raw = [[size - b, size - a] for a, b in reversed(ranges)] if strand == "-" else [v[:] for v in ranges]
        item.update({key: h[key] for key in ("gain", "mass", "native", "alias", "peak")})
        item.update(point=k + offset, ranges=ranges, raw_ranges=raw, votes=len(hits),
                    gap=min((abs(k - j) for j in joins), default=9999), q=sum(qual[k - 8:k + 8]) / 16 - 33)
        return "candidate"

    def review(self, base, read, qc):
        old = base["events"]
        items = [dict(index=i, status="existing_event", strict=None) for i in range(len(old))]
        row = dict(id=base["id"], events=items)
        pending = [i for i, e in enumerate(old) if e["call"] == "U" and
                   e["point"] is None and e["native"] is None and e["ranges"] == []]
        if not pending:
            return row

        def veto(reason):
            for i in pending:
                items[i]["status"] = reason
            return row

        if base["state"] != "D" or not old:
            return veto("ineligible_state")
        rid = read.read_id.decode() if isinstance(read.read_id, bytes) else read.read_id
        if rid != row["id"] or not qc or qc.get("id") != rid:
            return veto("id_mismatch")
        allowed = str(qc.get("allow_location")).strip().lower() in ("1", "true", "yes")
        if str(qc.get("route", "")).strip().lower().startswith("exclu") or not allowed:
            return veto("qc_excluded")
        strand = base["strand"]
        if strand not in ("+", "-") or qc.get("strand") != strand:
            return veto("strand_mismatch")
        seq, qual = read.sequence.upper(), read.quality
        size = len(seq)
        if len(qual) != size or any(c < 33 or c > 126 for c in qual):
            return veto("invalid_quality")
        try:
            lo, hi = qc.get("lo"), qc.get("hi")
            if lo in (None, "") and hi in (None, ""):
                lo, hi = 0, size
            lo, hi = int(lo), int(hi)
            if int(qc["read_length"]) != size or not 0 <= lo < hi <= size or max(lo, size - hi) > 160:
                return veto("invalid_bounds")
        except (KeyError, ValueError, TypeError):
            return veto("invalid_bounds")
        if strand == "-":
            seq = seq.translate(bytes.maketrans(b"ACGTRYMKBDHV", b"TGCAYRKMVHDB"))[::-1]
            qual = qual[::-1]
        chain = [old[0]["left"], *(e["right"] for e in old)]
        panel = list(dict.fromkeys(chain))
        if len(panel) > 9 or any(n not in self.refs for n in panel) or any(
                l != e["left"] or l == e["right"] for l, e in zip(chain, old)):
            return veto("invalid_path")
        traces = None
        for name, a, b in (("raw_trace", 0, size), ("core_trace", lo, hi)):
            if name == "raw_trace" or (a, b) != (0, size):
                traces = [_solve(seq[a:b], qual[a:b], self.refs, panel, cost) for cost in (6, 9)]
            valid = [self._trace_ok(t, panel, b - a) for t in traces]
            for i, item in enumerate(items):
                item[name] = [_trace_note(t, cost, i, a, self.seq) if ok else dict(penalty=cost, invalid=True)
                              for t, cost, ok in zip(traces, (6, 9), valid)]
        if not all(valid):
            return veto("invalid_core_trace")
        if any(list(t["donors"]) != chain for t in traces):
            return veto("path_mismatch")
        seq, qual = seq[lo:hi], qual[lo:hi]
        cuts = [[e["point"] for e in t["events"]] for t in traces]
        if any(abs(p - q) > 5 for p, q in zip(*cuts)):
            return veto("unstable")
        extents = []
        for e, (p, q) in zip(old, zip(*cuts)):
            anchor = e["point"]
            if anchor is not None and max(abs(anchor - lo - k) for k in (p, q)) > 5:
                return veto("located_conflict")
            coords = [p, q] + [k - lo for pair in e["ranges"] for k in pair]
            if anchor is not None:
                coords.append(anchor - lo)
            extents.append((min(coords), max(coords)))
        bounds = [(0, 0), *extents, (len(seq), len(seq))]
        if any(a[1] >= b[0] for a, b in zip(bounds, bounds[1:])):
            return veto("conflicting_order")
        joins = sorted({j for t in traces for j in t["joins"]})
        starts = self._markers(seq, qual)
        for i in pending:
            limits = bounds[i][1], bounds[i + 2][0]
            legacy = (max(c[i - 1] for c in cuts) if i else 0,
                      min(c[i + 1] for c in cuts) if i + 1 < len(old) else len(seq))
            items[i]["status"] = self._edge(items[i], seq, qual, strand, traces[0]["events"][i],
                                            cuts[1][i], joins, limits, legacy, starts, lo, size)
        accepted = [e for e in items if e["status"] == "candidate"]
        conflicts = set()
        for left, right in zip(accepted, accepted[1:]):
            if left["ranges"][-1][1] >= right["ranges"][0][0]:
                conflicts.update((left["index"], right["index"]))
        for i in conflicts:
            for key in ("point", "ranges", "raw_ranges", "native", "alias", "peak", "mass", "gain", "votes", "q"):
                del items[i][key]
            items[i]["status"] = "interval_conflict"
        return row
