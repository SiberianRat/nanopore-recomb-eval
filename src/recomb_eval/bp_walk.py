"""Infer donor blocks in oriented read order from panel-unique markers."""

from bisect import bisect_left
from collections import defaultdict

from .bp_order_review import MarkerPanel


_K = 9


def _chains(hits, drift, gap):
    chains = []
    active = {}
    for read, donor, native in hits:
        diag = native - read
        best = None
        for delta in range(-drift, drift + 1):
            key = donor, diag + delta
            chain = active.get(key)
            if chain is None:
                continue
            r, x = chain[-1]
            if read - r > gap or native <= x:
                continue
            if delta and min(read - r, native - x) < _K:
                continue
            rank = abs(delta), read - r, key
            if best is None or rank < best:
                best = rank
        if best is None:
            chain = []
            chains.append((donor, chain))
        else:
            if not drift and read - active[best[2]][-1][0] < _K:
                continue
            chain = active.pop(best[2])
        chain.append((read, native))
        active[donor, diag] = chain
    return chains


def _retain(chain):
    kept = []
    for r, x in chain:
        if not kept or min(r - kept[-1][0], x - kept[-1][1]) >= _K:
            kept.append((r, x))
    return kept


def _block(donor, points):
    r, x = points[0]
    s, y = points[-1]
    return dict(donor=donor, start=r, end=s + _K, x=x, y=y + _K, count=len(points))


def _candidates(chains):
    # A gap contains competing support if it fully encloses a retained marker pair.
    pairs = sorted((a[0], b[0] + _K) for _, points in chains for a, b in zip(points, points[1:])
                   if len(points) >= 3 or b[0] - a[0] <= 45)
    starts = [a for a, _ in pairs]
    ends = [b for _, b in pairs]
    for i in range(len(ends) - 2, -1, -1):
        ends[i] = min(ends[i], ends[i + 1])

    def supported(lo, hi):
        i = bisect_left(starts, lo)
        return i < len(ends) and ends[i] <= hi

    blocks = []
    for donor, points in chains:
        first = 0
        for j in range(1, len(points) + 1):
            if j < len(points) and not supported(points[j - 1][0] + _K, points[j][0]):
                continue
            part = points[first:j]
            if len(part) >= 3 or len(part) == 2 and part[1][0] - part[0][0] <= 45:
                # Let the scheduler discard a boundary anchor shared across a junction.
                for left, right in ((0, len(part)), (1, len(part)), (0, len(part)-1), (1, len(part)-1)):
                    if right - left >= 2:
                        blocks.append(_block(donor, part[left:right]))
            first = j
    return blocks, supported


def _schedule(blocks):
    """Score read-disjoint paths, tracking the best completed path per exit diagonal."""
    events = sorted((b[key], phase, i) for i, b in enumerate(blocks)
                    for phase, key in enumerate(("end", "start")))
    best = -1
    aligned = {}
    score = [0] * len(blocks)
    prev = [-1] * len(blocks)
    for _, phase, i in events:
        b = blocks[i]
        donor = b["donor"]
        if phase == 0:
            key = donor, b["y"] - b["end"]
            old = aligned.get(key, -1)
            if old < 0 or score[i] > score[old]:
                aligned[key] = i
            if best < 0 or score[i] > score[best]:
                best = i
            continue
        value = 0
        if best >= 0 and score[best] > 3:
            value, prev[i] = score[best] - 3, best
        diag = b["x"] - b["start"]
        for d in range(diag - 5, diag + 6):
            j = aligned.get((donor, d), -1)
            if j >= 0 and score[j] > value:
                value, prev[i] = score[j], j
        score[i] = value + _K * b["count"] - 11
    path = []
    while best >= 0:
        path.append(blocks[best])
        best = prev[best]
    return path[::-1]


def _finish(path, support, supported):
    merged = []
    for b in path:
        if merged:
            a = merged[-1]
            gap = b["start"] - a["end"]
            skip = b["x"] - a["y"]
            if (a["donor"] == b["donor"] and b["x"] > a["x"] and b["y"] > a["y"]
                    and abs(gap - skip) <= 12 and not supported(a["end"], b["start"])):
                span = min(b["end"] - a["start"], b["y"] - a["x"])
                count = min(a["count"] + b["count"] - int(skip < 0), span // _K)
                if count >= 2:
                    a.update(end=b["end"], y=b["y"], count=count)
                    continue
        merged.append(b.copy())

    kept = []
    for i, b in enumerate(merged):
        if 0 < i < len(merged) - 1 and b["count"] == 2 and support[b["donor"]] <= 2:
            left, right = merged[i - 1], merged[i + 1]
            if (left["donor"] == right["donor"] != b["donor"]
                    and min(left["count"], right["count"]) >= 3):
                continue
        kept.append(b)
    return kept


class Walk:
    def __init__(self, constructs):
        constructs = tuple(constructs)
        self.panel = MarkerPanel(constructs)
        self.refs = {r.construct_id: r for r in constructs}
        if any(len(r.split_coords) != 15 for r in constructs):
            raise ValueError("expected 15 native slots per donor")

    def propose(self, seq, qual, lo, hi):
        result = dict(stage1=[], blocks=[], status="invalid_input", panel=[])
        if (not isinstance(seq, bytes) or not isinstance(qual, bytes) or len(seq) != len(qual)
                or type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= len(seq)
                or any(q < 33 or q > 126 for q in qual)):
            return result
        seq = seq.upper()
        hits = []
        support = defaultdict(int)
        last = {}
        for r in range(lo, hi - _K + 1):
            hit = self.panel.unique.get(seq[r:r + _K])
            if hit is None or min(qual[r:r + _K]) < 39:
                continue
            donor, x, _ = hit
            hits.append((r, donor, x))
            if r >= last.get(donor, -_K) + _K:
                support[donor] += 1
                last[donor] = r
        result["panel"] = sorted(support, key=lambda d: (-support[d], d))[:9]
        result["status"] = "insufficient_markers"
        for donor, chain in _chains(hits, 0, 85):
            points = _retain(chain)
            if len(points) >= 3:
                result["stage1"].append(_block(donor, points))
        result["stage1"].sort(key=lambda b: (b["start"], b["donor"], b["x"]))
        chains = [(donor, _retain(chain)) for donor, chain in _chains(hits, 5, 100)]
        candidates, supported = _candidates(chains)
        merged = _finish(_schedule(candidates), support, supported)
        if len(merged) > 12:
            result["status"] = "too_many_blocks"
        elif any(b["donor"] not in result["panel"] for b in merged):
            result["status"] = "panel_overflow"
        elif merged:
            result.update(status="ok", blocks=merged)
        return result
