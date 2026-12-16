"""Infer donor blocks in oriented read order from panel-unique markers."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import replace

from .adaptive_thresholds import derive_walk_thresholds
from .bp_order_review import MarkerPanel
from .panel_geometry import derive_panel_geometry
from .params import LEGACY_V041, resolve_params


_K = LEGACY_V041.anchors.k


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


def _candidates(chains, ap=LEGACY_V041.anchors):
    # A gap contains competing support if it fully encloses a retained marker pair.
    pairs = sorted((a[0], b[0] + _K) for _, points in chains for a, b in zip(points, points[1:])
                   if len(points) >= 3 or b[0] - a[0] <= ap.walk_pair_max_span)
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
            if len(part) >= 3 or len(part) == 2 and part[1][0] - part[0][0] <= ap.walk_pair_max_span:
                # Let the scheduler discard a boundary anchor shared across a junction.
                for left, right in ((0, len(part)), (1, len(part)), (0, len(part)-1), (1, len(part)-1)):
                    if right - left >= 2:
                        blocks.append(_block(donor, part[left:right]))
            first = j
    return blocks, supported


def _schedule(blocks, ap=LEGACY_V041.anchors):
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
        if best >= 0 and score[best] > ap.walk_switch_penalty:
            value, prev[i] = score[best] - ap.walk_switch_penalty, best
        diag = b["x"] - b["start"]
        for d in range(diag - ap.walk_diag_tol, diag + ap.walk_diag_tol + 1):
            j = aligned.get((donor, d), -1)
            if j >= 0 and score[j] > value:
                value, prev[i] = score[j], j
        score[i] = value + _K * b["count"] - ap.walk_block_overhead
    path = []
    while best >= 0:
        path.append(blocks[best])
        best = prev[best]
    return path[::-1]


def _finish(path, support, supported, ap=LEGACY_V041.anchors):
    merged = []
    for b in path:
        if merged:
            a = merged[-1]
            gap = b["start"] - a["end"]
            skip = b["x"] - a["y"]
            if (a["donor"] == b["donor"] and b["x"] > a["x"] and b["y"] > a["y"]
                    and abs(gap - skip) <= ap.walk_merge_tol and not supported(a["end"], b["start"])):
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
                    and min(left["count"], right["count"]) >= ap.walk_island_flank_min):
                continue
        kept.append(b)
    return kept


class Walk:
    # Also support previously constructed walks with just panel and refs.
    params = LEGACY_V041

    def __init__(self, constructs, params=None):
        constructs = tuple(constructs)
        counts = {len(r.split_coords) for r in constructs}
        if len(counts) != 1 or min(counts) < 2:
            raise ValueError("expected a uniform panel with at least two slots per donor")
        self.params = resolve_params(params)
        self.panel = MarkerPanel(constructs)
        self.refs = {r.construct_id: r for r in constructs}
        self.geometry = derive_panel_geometry(constructs)
        self.n_slots = self.geometry.n_slots

    def effective_anchors(self, ap, profile):
        if not ap.use_adaptive_walk_thresholds:
            return ap
        values = derive_walk_thresholds(self.geometry, self.refs, profile, ap, len(self.panel.unique))
        del values["adaptive"]
        return replace(ap, **values)

    def propose(self, seq, qual, lo, hi, params=None, profile=None):
        cfg = resolve_params(params) if params is not None else self.params
        ap = self.effective_anchors(cfg.anchors, profile)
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
            if hit is None or min(qual[r:r + _K]) < 33 + ap.walk_min_q:
                continue
            donor, x, _ = hit
            hits.append((r, donor, x))
            if r >= last.get(donor, -_K) + _K:
                support[donor] += 1
                last[donor] = r
        result["panel"] = sorted(support, key=lambda d: (-support[d], d))[:ap.walk_panel_limit]
        result["status"] = "insufficient_markers"
        for donor, chain in _chains(hits, 0, ap.walk_stage1_gap):
            points = _retain(chain)
            if len(points) >= 3:
                result["stage1"].append(_block(donor, points))
        result["stage1"].sort(key=lambda b: (b["start"], b["donor"], b["x"]))
        chains = [(donor, _retain(chain)) for donor, chain in _chains(hits, ap.walk_chain_drift, ap.walk_chain_gap)]
        candidates, supported = _candidates(chains, ap)
        merged = _finish(_schedule(candidates, ap), support, supported, ap)
        if len(merged) > ap.walk_max_blocks:
            result["status"] = "too_many_blocks"
        elif any(b["donor"] not in result["panel"] for b in merged):
            result["status"] = "panel_overflow"
        elif merged:
            result.update(status="ok", blocks=merged)
        return result
