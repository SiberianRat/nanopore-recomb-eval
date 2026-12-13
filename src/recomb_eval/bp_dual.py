"""Localize empty transitions on a fixed donor path using independent windows."""

from bisect import bisect_left, bisect_right
from collections import Counter

from .bp_bridge import BreakpointBridge, _infer, _solve
from .bp_path import _event, _fills, _pair


def _anchors(seq, qual, parent, p, cut, side, room):
    """Find exact six-base anchors with a unique placement near the projection."""
    choices = []
    for distance in range(6, min(room, 26) + 1):
        start = p - distance if side < 0 else p + distance - 6
        word = seq[start:start + 6]
        if min(qual[start:start + 6]) < 39 or any(c not in b"ACGT" for c in word):
            continue
        guess = cut + start - p
        lo, hi = max(0, guess - 8), min(len(parent), guess + 8 + 6)
        pos = parent.find(word, lo, hi)
        if pos < 0 or abs(pos - guess) > 3 or parent.find(word, pos + 1, hi) >= 0:
            continue
        offset = 0 if side < 0 else 6
        choices.append((distance, start + offset, pos + offset))
    if not choices:
        return []
    return [min(choices, key=lambda c: (abs(c[0] - target), -c[0]))[1:] for target in (10, 16, 23)]


class DualLocal(BreakpointBridge):
    def _consensus(self, seq, qual, strand, edge, other, joins, lo, hi, starts):
        p = edge["point"]
        if any(min(abs(j - p), abs(j - other)) < 7 for j in joins):
            return None
        lo = max([lo] + [j + 1 for j in joins if j < p])
        hi = min([hi] + [j - 1 for j in joins if j > p])
        left, right = _pair(edge)
        x, y = edge["native"]
        lhs = _anchors(seq, qual, self.seq[left], p, x, -1, p - lo)
        rhs = _anchors(seq, qual, self.seq[right], p, y, 1, hi - p)
        votes = []
        for (a, u), (b, v) in dict.fromkeys(zip(lhs, rhs)):
            hit = dict(left=left, right=right, a=a, b=b, u=u, v=v)
            proof = _infer(seq, qual, self.refs, hit, joins)
            if not proof or not 0.95 <= proof.get("mass", 0) <= 1:
                continue
            event = _event(proof, hit, self.seq, len(seq), strand, "dual")
            if event is None or len(event["ranges"]) != 1:
                continue
            q = event["point"]
            first, last = event["ranges"][0]
            if (max(abs(q - p), abs(q - other)) > 5 or not lo < first <= last < hi
                    or min(q, len(seq) - q) < 8 or any(first - 6 <= j <= last + 6 for j in joins)):
                return None
            if any(event["native"] == [l[1], r[1]] for l, r in zip(self.refs[left].split_coords, self.refs[right].split_coords)):
                return None
            if any(bisect_left(pos, q - 8) < bisect_right(pos, q + 8 - 9)
                   for donor, pos in starts.items() if donor not in (left, right)):
                return None
            votes.append(event)
        if len(votes) < 2:
            return None
        counts = Counter(e["point"] for e in votes)
        if max(counts) - min(counts) > 1:
            return None
        point, n = counts.most_common(1)[0]
        if n < 2 or sum(count == n for count in counts.values()) != 1:
            return None
        supporters = [e for e in votes if e["point"] == point]
        best = max(supporters, key=lambda e: e["mass"])
        return best, [e["mass"] for e in supporters]

    def localize(self, base, read):
        rid = read.read_id.decode() if isinstance(read.read_id, bytes) else read.read_id
        if not rid or rid != base["id"]:
            raise ValueError(f"FASTQ/base ID mismatch: {rid!r}, {base['id']!r}")
        seq, qual = read.sequence.upper(), read.quality
        size = len(seq)
        if len(qual) != size or any(q < 33 or q > 126 for q in qual):
            raise ValueError(f"invalid FASTQ quality for {rid!r}")
        diag = dict(status="ineligible", joins=[], rough_points=[], localized=[], supporting_masses=[])
        row = dict(base, dual=diag)
        if base["state"] != "D":
            return row
        strand = base["strand"]
        if strand not in ("+", "-"):
            raise ValueError(f"invalid D strand for {rid!r}: {strand!r}")
        if strand == "-":
            seq = seq.translate(bytes.maketrans(b"ACGTRYMKBDHV", b"TGCAYRKMVHDB"))[::-1]
            qual = qual[::-1]
        old = base["events"]
        eligible = [i for i, e in enumerate(old) if e["call"] == "U" and e["point"] is None
                    and e["native"] is None and not e["ranges"]]
        if not eligible:
            return row
        chain = [old[0]["left"], *(e["right"] for e in old)]
        panel = list(dict.fromkeys(chain))
        if (any(_pair(e) != (l, r) or l == r for e, l, r in zip(old, chain, chain[1:]))
                or len(panel) > 9 or any(name not in self.refs for name in panel)):
            diag["status"] = "invalid_path"
            return row
        traces = [_solve(seq, qual, self.refs, panel, penalty) for penalty in (6, 9)]
        if not all(self._trace_ok(t, panel, size) for t in traces):
            diag["status"] = "invalid_trace"
            return row
        diag["joins"] = [list(t["joins"]) for t in traces]
        if any(list(t["donors"]) != chain for t in traces):
            diag["status"] = "path_mismatch"
            return row
        joins = sorted(set(diag["joins"][0]).union(diag["joins"][1]))
        if len(old) == 1 and not all(diag["joins"]):
            diag["status"] = "no_confirmed_deletion"
            return row
        cuts = [[e["point"] for e in t["events"]] for t in traces]
        diag["rough_points"] = cuts
        if any(abs(p - q) > 5 for p, q in zip(*cuts)):
            diag["status"] = "unstable"
            return row
        for points in cuts:
            effective = [p if e["point"] is None else e["point"] for e, p in zip(old, points)]
            if (any(abs(p - q) > 5 for p, q in zip(points, effective))
                    or any(p >= q for p, q in zip([0, *effective], [*effective, size]))):
                diag["status"] = "located_conflict"
                return row
        starts = self._markers(seq, qual)
        candidates, masses = {}, {}
        for i in eligible:
            lo = max(c[i - 1] for c in cuts) if i else 0
            hi = min(c[i + 1] for c in cuts) if i + 1 < len(old) else size
            result = self._consensus(seq, qual, strand, traces[0]["events"][i],
                                     cuts[1][i], joins, lo, hi, starts)
            if result:
                event, masses[i] = result
                candidates[i] = dict(old[i], **event)
        extents = []
        for i, prior in enumerate(old):
            event = candidates.get(i, prior)
            coords = [v for interval in event["ranges"] for v in interval]
            if event["point"] is not None:
                coords.append(event["point"])
            extents.append((min(coords), max(coords)) if coords else None)
        safe = {i: e for i, e in candidates.items()
                if all(bound is None or k == i or
                       (bound[1] < extents[i][0] if k < i else bound[0] > extents[i][1])
                       for k, bound in enumerate(extents))}
        row["events"] = _fills(old, safe)
        filled = [i for i in safe if row["events"][i] is safe[i]]
        diag.update(status="filled" if filled else "no_consensus", localized=filled,
                    supporting_masses=[masses[i] for i in filled])
        return row
