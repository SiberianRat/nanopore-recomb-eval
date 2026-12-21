import re
from bisect import bisect_left, bisect_right
from itertools import accumulate

import edlib
from Bio.Align import PairwiseAligner



def _exact_gap(parent, read, deficit):
    """Find an internal cut consistent with both unchanged flanks."""
    prefix = 0
    while prefix < len(read) and parent[prefix] == read[prefix]:
        prefix += 1
    suffix = 0
    while suffix < len(read) and parent[-1-suffix] == read[-1-suffix]:
        suffix += 1
    left = max(1, len(read) - suffix)
    if left <= min(prefix, len(read) - 1):
        return left, left + deficit
    return None


def _affine_gaps(aligner, parent, read):
    coordinates = aligner.align(parent.decode("ascii"), read.decode("ascii"))[0].coordinates
    for i in range(1, coordinates.shape[1]):
        left, right = map(int, coordinates[0, i-1:i+1])
        if (0 < left < right < len(parent) and right - left >= 10
                and coordinates[1, i] == coordinates[1, i-1]):
            yield left, right


def _slot_gaps(boundaries, deficit, slack):
    # Keep enumeration bounded on unusually large panels. Sample starts across
    # the whole parent and visit the closest matching ends for each start.
    large = len(boundaries) > 100
    starts = boundaries
    if large:
        starts = [boundaries[i * (len(boundaries)-1) // 99] for i in range(100)]
    for left in starts:
        target = left + deficit
        lo = bisect_left(boundaries, max(left + 1, target - slack))
        hi = bisect_right(boundaries, target + slack)
        if large:
            mid = bisect_left(boundaries, target, lo, hi)
            lo, hi = max(lo, mid - 2), min(hi, mid + 2)
        for right in boundaries[lo:hi]:
            yield left, right


def generate(seq: bytes, refs: dict[str, tuple[bytes, ...]],
             hints: tuple[str, ...] = ()) -> list[dict]:
    """Generate hypotheses on an oriented core read. Coordinates are interbase."""
    if not isinstance(seq, bytes) or not isinstance(refs, dict):
        raise TypeError("expected a bytes read and a dictionary of references")
    if not isinstance(hints, tuple) or not all(isinstance(h, str) for h in hints):
        raise TypeError("hints must be a tuple of names")
    full, edges = {}, {}
    slot_count = None
    for name, slots in refs.items():
        if not isinstance(name, str) or not isinstance(slots, tuple):
            raise TypeError("expected named tuples of slots")
        if not all(isinstance(s, bytes) for s in slots):
            raise TypeError("slots must be bytes")
        if not slots or (slot_count is not None and len(slots) != slot_count):
            raise ValueError("references must have the same positive slot count")
        slot_count = len(slots)
        full[name] = b"".join(slots)
        if not full[name]:
            raise ValueError("empty parent")
        edges[name] = tuple(accumulate(map(len, slots), initial=0))
    if not seq or not refs:
        return []

    def distance(template, target=seq, mode="NW"):
        return edlib.align(template, target, mode=mode, task="distance")["editDistance"]

    names = sorted(refs)
    scores = {t: distance(t) for t in set(full.values())}
    singles = sorted(scores, key=lambda t: (scores[t], t))
    cutoff = scores[singles[min(2, len(singles) - 1)]]
    single_set = {t for t in singles if scores[t] <= cutoff}
    pools = {k: set() for k in ("deletion", "junction", "internal")}
    profiles = {}

    def profile(name):
        parent = full[name]
        if parent in profiles:
            return profiles[parent]
        cigar = edlib.align(parent, seq, mode="NW", task="path")["cigar"]
        pos, cost, insertions = [0], [0], []
        i = j = err = 0
        for count, op in re.findall(r"(\d+)([=XID])", cigar):
            n = int(count)
            if op == "D":
                j += n
                err += n
                pos[-1], cost[-1] = j, err
                continue
            if op == "I":
                insertions.append((i, i + n, j))
            for _ in range(n):
                i += 1
                j += op != "I"
                err += op != "="
                pos.append(j)
                cost.append(err)
        profiles[parent] = pos, cost, insertions
        return profiles[parent]

    def evaluate(kind, template):
        if template not in scores:
            scores[template] = distance(template)
        pools[kind].add(template)

    aligner = PairwiseAligner(mode="global", match_score=1, mismatch_score=-1.5,
                              open_gap_score=-5, extend_gap_score=-0.15)
    affine_done = set()
    for name in names:
        parent = full[name]
        if parent not in single_set:
            continue
        pos, cost, runs = profile(name)
        deficit = len(parent) - len(seq)
        cuts = set()
        for index, (a, b, read_pos) in enumerate(runs):
            width = b - a
            if width >= 10:
                cuts.add((a, b))
            for c, d, next_pos in runs[index + 1:]:
                if next_pos - read_pos > 6 or c - b > 6:
                    break
                width += d - c
                if width >= 10:
                    cuts.update(((a, d), (a, a + width), (d - width, d)))
                b, read_pos = d, next_pos
        boundaries = edges[name][1:-1]
        slack = min(12, scores[parent])
        direct = set(_slot_gaps(boundaries, deficit, slack))
        if deficit >= 8 and parent not in affine_done:
            affine_done.add(parent)
            direct.update(_affine_gaps(aligner, parent, seq))
            gap = _exact_gap(parent, seq, deficit)
            if gap is not None:
                direct.add(gap)
        for a, b in sorted(direct):
            if 0 < a < b < len(parent):
                evaluate("deletion", parent[:a] + parent[b:])
        ranked = sorted((cost[a] + cost[-1] - cost[b] + pos[b] - pos[a], a, b)
                        for a, b in cuts if 0 < a < b < len(parent))
        seen = set()
        for _, a, b in ranked:
            template = parent[:a] + parent[b:]
            if template not in seen:
                seen.add(template)
                evaluate("deletion", template)
                if len(seen) == 12:
                    break

    arm = max(1, min(len(seq), min(map(len, full.values()))) // 2)

    def shortlist(reverse):
        target = seq[::-1] if reverse else seq
        selected = {n for n in hints if n in full}
        for width in sorted({arm, min(arm, 38), min(arm, 84)}):
            pieces = {n: full[n][-width:][::-1] if reverse else full[n][:width]
                      for n in names}
            ranks = {p: distance(p, target, "SHW") for p in set(pieces.values())}
            best = sorted(names, key=lambda n: (ranks[pieces[n]], scores[full[n]], n))
            selected.update(best[:3 if width == arm else 1])
        return sorted(selected)

    lefts, rights = shortlist(False), shortlist(True)
    for x in lefts:
        for y in rights:
            if x == y:
                continue
            p, q = full[x], full[y]
            ex, ey = edges[x], edges[y]
            xp, xc, _ = profile(x)
            yp, yc, _ = profile(y)

            def proxy(a, b):
                return xc[a] + yc[-1] - yc[b] + abs(xp[a] - yp[b])

            junctions = []
            for i in range(1, slot_count):
                a, b = ex[i], ey[i]
                if a and b < len(q):
                    template = p[:a] + q[b:]
                    evaluate("junction", template)
                    junctions.append((scores[template], i))
            near = min(junctions)[1] if junctions else None
            choices = []
            for i in range(slot_count):
                a0, a1 = ex[i:i + 2]
                b0, b1 = ey[i:i + 2]
                for delta in sorted({b0 - a0, b1 - a1}):
                    lo, hi = max(a0, b0 - delta) + 1, min(a1, b1 - delta)
                    best = None
                    for a in range(lo, hi):
                        b = a + delta
                        item = (proxy(a, b), a, b)
                        if best is None or p[a - 1] != q[b - 1]:
                            if best is not None:
                                choices.append(best)
                            best = item
                        elif item < best:
                            best = item
                        if (i == near and a == lo) or (i + 1 == near and a == hi - 1):
                            evaluate("internal", p[:a] + q[b:])
                    if best is not None:
                        choices.append(best)
            seen = set()
            for _, a, b in sorted(choices):
                template = p[:a] + q[b:]
                if template not in seen:
                    seen.add(template)
                    evaluate("internal", template)
                    if len(seen) == 12:
                        break

    # Reconstruct the read itself against the complete panel. It contributes
    # nothing unless an allowed parent assignment reproduces it exactly.
    scores[seq] = 0
    winners = single_set | {seq}
    for pool in pools.values():
        winners.update(sorted(pool, key=lambda t: (scores[t], t))[:4])

    def common(p, t):
        lo, hi = 0, min(len(p), len(t))
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if p[:mid] == t[:mid]:
                lo = mid
            else:
                hi = mid - 1
        return lo

    result = []
    reversed_full = {n: full[n][::-1] for n in names}
    for t in sorted(winners, key=lambda s: (scores[s], s)):
        found = {}

        def add(kind, parents, a=None, b=None):
            found.setdefault((kind, parents), dict(kind=kind, template=t, parents=parents,
                                                   left=a, right=b))

        rt = t[::-1]
        prefix = {n: common(full[n], t) for n in names}
        suffix = {n: common(reversed_full[n], rt) for n in names}
        shift = {n: len(t) - len(full[n]) for n in names}
        for n in names:
            if full[n] == t:
                add("single", (n,))
            gap = -shift[n]
            lo, hi = max(1, len(t) - suffix[n]), min(prefix[n], len(t) - 1)
            if gap >= 10 and lo <= hi:
                add("deletion", (n,), lo, lo + gap)
            elif gap > 0:
                bounds = set(edges[n][1:-1])
                for a in sorted(bounds):
                    if lo <= a <= hi and a + gap in bounds:
                        add("deletion", (n,), a, a + gap)
                        break
        for i in range(slot_count):
            for kind, edge in (("junction", i), ("internal", i), ("internal", i + 1)):
                if kind == "junction" and i == 0:
                    continue
                donors = {}
                for y in names:
                    anchor = edges[y][edge] + shift[y]
                    lo = max(len(t) - suffix[y], edges[y][i] + shift[y] + 1)
                    hi = min(len(t) - 1, edges[y][i + 1] + shift[y] - 1)
                    if kind == "junction":
                        lo = hi = anchor
                        if not len(t) - suffix[y] <= anchor < len(t):
                            continue
                    if lo <= hi:
                        donors.setdefault(anchor, []).append((y, lo, hi))
                for x in names:
                    anchor = edges[x][edge]
                    for y, lo, hi in donors.get(anchor, ()):
                        if x == y:
                            continue
                        a = max(lo, 1 if kind == "junction" else edges[x][i] + 1)
                        limit = prefix[x] if kind == "junction" else min(prefix[x], edges[x][i + 1] - 1)
                        if a <= min(limit, hi):
                            add(kind, (x, y), a, a - shift[y])
        result.extend(found.values())
    return result
