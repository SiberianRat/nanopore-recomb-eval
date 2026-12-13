"""End-anchored mosaic inference. Costs are edit units, not probabilities.

The finite graph admits switches between homologous interbases of corresponding
slots, substitutions, unit short indels and affine native losses. Each donor
must emit an aligned base. The fixed-parent reconstruction helper intentionally
has no homology filter. Exact end-anchored single switches admit different
offsets within a corresponding slot. Noisy localization requires two locally
exact diagnostic arms. A bounded loss search can certify detection from a
feasible upper bound and the exact single-parent optimum. Nominated histories
alone cannot certify a location. A negative call concerns observable changes;
parental histories that reproduce an intact sequence invisibly remain possible.
Partial-end reads abstain. Loss equivalence checks allow multiple excisions
within a single parent of the observed or reconstructed sequence. Runtime and
blind-panel accuracy require measurement. Defaults are prototype parameters.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from functools import cached_property, lru_cache
from itertools import groupby
import hashlib
from heapq import heappop, heappush
from itertools import count
import math

import numpy as np

from .io_preprocess import revcomp
from .reference import ConstructRef
from .structure import CIGAR, _Ends, _homologous_cuts
from .switch_reporting import equivalent_offsets, native_location


# Inclusive ranges except for the strictly positive switch and opening costs.
# gap_open + k * gap_extend competes with k ordinary deletions.
PARAMETERS = {
    "switch_cost": (4., 0., 100.),
    "delta_positive": (2., 0., 100.),
    "delta_negative": (-1., -100., 0.),
    "tolerance": (0.25, 0., 20.),
    "gap_open": (3., 0., 100.),
    "gap_extend": (0.08, 0., 1.),
    "quality_scale": (1., 0., 1.),
}
EPS = 1e-8
STATE_LIMIT = 160_000
EDGE_LIMIT = 500_000
TRACE_LIMIT = 200_000
HISTORY_LIMIT = 4096


def _config(config):
    values = {k: spec[0] for k, spec in PARAMETERS.items()}
    for k, v in (config or {}).items():
        if k not in PARAMETERS:
            raise ValueError(f"Unknown mosaic parameter {k}")
        _, lo, hi = PARAMETERS[k]
        v = float(v)
        if not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f"{k} must be finite and in [{lo}, {hi}]")
        values[k] = v
    if min(values["switch_cost"], values["gap_open"]) <= 0:
        raise ValueError("switch_cost and gap_open must be positive")
    if values["delta_negative"] >= values["delta_positive"]:
        raise ValueError("Detection thresholds must be ordered")
    return values


def _prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                min(len(a), len(b)))


def _cuts(n, left_len, right_len, head, tail):
    # Both donors contribute at least one base. The end anchors force x=q
    # and y=len(right)-(n-q), even for parents with different lengths.
    for q in range(max(1, n - tail), min(n - 1, head, left_len) + 1):
        yield q, q, right_len - n + q


def fixed_splits(core: bytes, left: ConstructRef, right: ConstructRef):
    """All exact prefix/suffix reconstructions in core and native interbases."""
    a, b = left.full_seq, right.full_seq
    return list(_cuts(len(core), len(a), len(b), _prefix(core, a),
                      _prefix(core[::-1], b[::-1])))


def _ranges(sites):
    out = []
    for q in sorted(set(sites)):
        if out and q == out[-1][1] + 1:
            out[-1][1] = q
        else:
            out.append([q, q])
    return out


@lru_cache(maxsize=4096)
def _allele_map(a, b):
    rows = [[] for _ in range(len(a) + 1)]
    for x, y in _homologous_cuts(a, b):
        rows[x].append(y)
    return tuple(map(tuple, rows))


class _Panel:
    def __init__(self, refs):
        self.parents = tuple(refs.constructs)
        self.seqs = tuple(p.full_seq for p in self.parents)
        self.names = tuple(p.construct_id for p in self.parents)
        self.starts = [tuple(x for x, _ in p.split_coords) for p in self.parents]
        self.word = min(9, min(map(len, self.seqs)))
        words = defaultdict(list)
        for i, seq in enumerate(self.seqs):
            for w in {seq[j:j+self.word] for j in range(len(seq)-self.word+1)}:
                words[w].append(i)
        self.words = dict(words)
        self.destinations = lru_cache(maxsize=8192)(self._destinations)
        self.pair_targets = lru_cache(maxsize=32768)(self._pair_targets)
        self.single_template = lru_cache(maxsize=256)(lambda seq: _simple_single(self, seq))
        groups = defaultdict(list)
        for i, seq in enumerate(self.seqs):
            groups[len(seq)].append(i)
        self.matrices = [(ids, np.stack([np.frombuffer(self.seqs[i], np.uint8)
                                        for i in ids])) for ids in groups.values()]

    @cached_property
    def reference_context_mix(self):
        from .qc_profile import _hp

        counts = sum(np.bincount(_hp(seq), minlength=2) for seq in self.seqs)
        return counts / counts.sum()

    def slots_at(self, p, x):
        starts = self.starts[p]
        j = bisect_right(starts, x) - 1
        return (j-1, j) if j > 0 and x == starts[j] else (j,)

    @cached_property
    def max_jump(self):
        """Bound the change in remaining native length on any graph switch."""
        from edlib import align

        limit = 0
        for j in range(len(self.starts[0])):
            tails = defaultdict(list)
            for p in self.parents:
                tails[p.fragments[j]].append(len(p.full_seq) - p.split_coords[j][1])
            for a, u in tails.items():
                for b, v in tails.items():
                    # Prefix and suffix length discrepancies together cannot
                    # exceed the optimal allele edit distance at an allowed cut.
                    d = 0 if a == b else align(a, b)["editDistance"]
                    limit = max(limit, max(u)-min(v) + (d+len(a)-len(b))//2)
        return limit

    @cached_property
    def slot_words(self):
        hits = defaultdict(list)
        for p, parent in enumerate(self.parents):
            for j, seq in enumerate(parent.fragments):
                for word in {seq[i:i+self.word] for i in range(len(seq)-self.word+1)}:
                    hits[word].append((j, p))
        return {w: v for w, v in hits.items() if v[0][0] == v[-1][0]
                and all(j == v[0][0] for j, _ in v)}

    def seed_paths(self, core, s, t):
        names = {name: i for i, name in enumerate(self.names)}
        paths = []
        def add(path):
            path = tuple(p for p, _ in groupby(path))
            if len(path) > 1 and path not in paths:
                paths.append(path)
        for hint in (getattr(s, "parents", ()) or (),
                     (getattr(t, "geneA", None), getattr(t, "geneB", None))):
            if hint and all(name in names for name in hint):
                add(names[name] for name in hint)
        counts = np.zeros((len(self.starts[0]), len(names)), dtype=int)
        hits = [hit for i in range(0, len(core)-self.word+1, 3)
                for hit in self.slot_words.get(core[i:i+self.word], ())]
        if hits:
            slots, donors = zip(*hits)
            np.add.at(counts, (slots, donors), 1)
        for penalty in (2, 6):
            score = counts[0].copy()
            back = []
            for row in counts[1:]:
                best = int(score.argmax())
                back.append(np.where(score >= score[best]-penalty, np.arange(len(names)), best))
                score = row + np.maximum(score, score[best]-penalty)
            path = [int(score.argmax())]
            for prev in reversed(back):
                path.append(int(prev[path[-1]]))
            add(reversed(path))
        for path in tuple(paths):
            for i in range(len(path)-1):
                add(path[i:i+2])
        return paths[:12]

    def _destinations(self, p, x):
        parent = self.parents[p]
        if not 0 < x < len(parent.full_seq):
            return ()
        return tuple((k, y) for k in range(len(self.parents)) if k != p
                     for y in self.pair_targets(p, x, k))

    def _pair_targets(self, p, x, k):
        if not 0 < x < len(self.seqs[p]):
            return ()
        sites = set()
        for slot in self.slots_at(p, x):
            a, b = self.parents[p].fragments[slot], self.parents[k].fragments[slot]
            i = x-self.starts[p][slot]
            offsets = (i,) if a == b else _allele_map(a, b)[i]
            sites.update(self.starts[k][slot]+y for y in offsets)
        return tuple(sorted(y for y in sites if 0 < y < len(self.seqs[k])))

    def lower_bounds(self, core, weights, cost, native_price=0.):
        """Admissible suffix cost from disjoint read words, including disrupted words.

        A tile absent from its current donor requires an edit, a gap opening
        inside the tile, or a switch. A switch spoils a whole tile for free
        once its penalty is paid. Taking the maximum over skipping/using a
        tile only combines lower bounds, never independent evidence scores.
        """
        n, k = len(core), self.word
        switch = cost["switch_cost"]
        if native_price:
            switch = max(0., switch - native_price*self.max_jump)
        lb = np.zeros((n+1, len(self.parents)))
        for q in range(n-k, -1, -1):
            following = lb[q+k]
            unit = min(1.-native_price, cost["gap_open"], float(weights[q:q+k].min()))
            tile = following + unit
            members = self.words.get(core[q:q+k], ())
            if members:
                tile[members] = following[members]
            tile = np.minimum(tile, switch + following.min())
            skip = lb[q+1]
            lb[q] = np.maximum(tile, np.minimum(skip, switch + skip.min()))
        return lb

    def exact_pairs(self, core):
        n = len(core)
        heads = [_prefix(core, seq) for seq in self.seqs]
        tails = [_prefix(core[::-1], seq[::-1]) for seq in self.seqs]
        for a, head in enumerate(heads):
            for b, tail in enumerate(tails):
                if a == b or head + tail < n:
                    continue
                for q, x, y in _cuts(n, len(self.seqs[a]), len(self.seqs[b]), head, tail):
                    if (0 < x < len(self.seqs[a]) and 0 < y < len(self.seqs[b])
                            and set(self.slots_at(a, x)).intersection(self.slots_at(b, y))):
                        yield a, b, q, x, y


def _single_gaps(seq, core):
    """All exact placements of one positive internal loss, in native coordinates."""
    d = len(seq)-len(core)
    if d <= 0:
        return range(0)
    return range(max(1, len(core)-_prefix(seq[::-1], core[::-1])),
                 min(len(core)-1, _prefix(seq, core))+1)


def _singles(panel, core, weights, cost):
    """Compete every parent with any number of internal affine losses.

    Two prefix minima optimize the short and affine deletion split points
    across the native axis. Scores within the competitive band are exact.
    """
    from edlib import align

    n = len(core)
    edit = np.array([align(core, seq)["editDistance"] for seq in panel.seqs])
    excess = np.array([len(seq)-n for seq in panel.seqs])
    opening, ext = cost["gap_open"], cost["gap_extend"]
    unit = float(weights.min())
    # E >= edlib distance and E - excess = substitutions + 2*insertions.
    # Reserve ext per net deleted base before pricing the residual edits.
    residual = min(unit, (1.+ext)/2)
    lower = np.minimum(unit*edit, opening + ext*excess + residual*(edit-excess))
    feasible = edit.astype(float)
    for i, seq in enumerate(panel.seqs):
        if _single_gaps(seq, core):
            feasible[i] = min(feasible[i], opening + ext*excess[i])
    # Reprice feasible ordinary traceback paths. A noisy long deletion can
    # otherwise leave the entire panel with an unnecessarily wide band.
    for i in np.argsort(feasible, kind="stable")[:4]:
        if feasible[i] <= lower[i]+EPS:
            continue
        cigar = align(core, panel.seqs[i], task="path")["cigar"]
        q, price = 0, 0.
        for count_, op in CIGAR.findall(cigar):
            k = int(count_)
            if op == "D":
                price += min(k, opening+ext*k) if 0 < q < n else k
            else:
                if op == "X":
                    price += float(weights[q:q+k].sum())
                elif op == "I":
                    price += k
                q += k
        if q == n:
            feasible[i] = min(feasible[i], price)
    upper = float(feasible.min())
    scores = np.full(len(panel.seqs), math.inf)
    proved = np.abs(feasible-lower) <= EPS
    scores[proved] = feasible[proved]
    pending = ~proved & (lower <= upper + cost["tolerance"] + EPS)
    band = math.ceil(upper + cost["tolerance"] + EPS)
    for group, matrix in panel.matrices:
        selected = np.flatnonzero(pending[group])
        if not len(selected):
            continue
        ids = np.asarray(group)[selected]
        bases = matrix[selected]
        m = bases.shape[1]
        if n-m > band:
            continue
        # A path ahead of the read by h needs >= h-(m-n) later insertions.
        # A path behind the read by h has already paid for >= h insertions.
        # These bounds even hold across arbitrarily cheap native losses.
        stop = min(m, m-n+band)
        previous = np.broadcast_to(np.arange(stop+1, dtype=float), (len(ids), stop+1))
        start = 0
        for q, base in enumerate(core, 1):
            lo, hi = max(0, q-band), min(m, q+m-n+band)
            x = np.arange(lo, hi+1, dtype=float)
            row = np.full((len(ids), len(x)), math.inf)
            end = min(hi, stop)
            if lo <= end:
                row[:, :end-lo+1] = previous[:, lo-start:end-start+1] + 1.
            left, right = max(lo, start+1), min(hi, stop+1)
            if left <= right:
                diag = previous[:, left-1-start:right-start]
                sub = diag + weights[q-1] * (bases[:, left-1:right] != base)
                block = row[:, left-lo:right-lo+1]
                np.minimum(block, sub, out=block)
            short = np.minimum.accumulate(row - x, axis=1) + x
            if q < n:
                extended = cost["gap_extend"] * x
                gap = np.minimum.accumulate(row - extended, axis=1) + extended
                previous = np.minimum(short, gap + cost["gap_open"])
            else:
                previous = short
            start, stop = lo, hi
        scores[ids] = previous[:, -1]
    return scores


def _steps(panel, core, weights, cost, node, switches, eligible=None):
    # q, donor, native interbase, has switched, this donor has emitted, in loss
    q, p, x, used, emitted, gap = node
    seq = panel.seqs[p]
    if q < len(core):
        if x < len(seq):
            price = float(weights[q]) if core[q] != seq[x] else 0.
            yield (q+1, p, x+1, used, True, False), price
        yield (q+1, p, x, used, emitted, False), 1.
    if x < len(seq):
        if not gap:
            yield (q, p, x+1, used, emitted, False), 1.
        if 0 < q < len(core):
            price = cost["gap_extend"] + (0. if gap else cost["gap_open"])
            yield (q, p, x+1, used, emitted, True), price
    if switches and emitted and 0 < q < len(core):
        targets = (panel.destinations(p, x) if eligible is None else
                   ((int(k), y) for k in eligible if k != p for y in panel.pair_targets(p, x, int(k))))
        for k, y in targets:
            yield (q, k, y, True, False, False), cost["switch_cost"]


def _length_bounds(d, jump, cfg, required, opened, switches):
    """Minimize over future switch counts and the remaining net indel."""
    first = required
    def price(k):
        left = np.maximum(0, np.abs(d)-k*jump)
        loss = np.minimum(left, (0. if opened else cfg["gap_open"]) + cfg["gap_extend"]*left)
        return k*cfg["switch_cost"] + np.where(d > 0, loss, left)
    best = price(first)
    if switches and jump:
        # Each branch is linear up to the corner. Its minimum is at an end.
        corner = np.maximum(first, np.abs(d)//jump)
        best = np.minimum(best, np.minimum(price(corner), price(corner+1)))
    return best


def _search(panel, core, weights, cfg, bounds, order, switches, ceiling, state_limit=None, one_only=False):
    """A* with reopening and predecessor slack. Trace complete joint histories.

    A state retains all incoming edges within tolerance of its minimum. The
    traceback checks total path cost, so local tolerances never accumulate.
    """
    tol = cfg["tolerance"]
    heap, distance, incoming, goals = [], {}, {}, []
    serial = count()
    best = math.inf
    edges = 0
    cheapest_suffix = bounds.min(axis=1)
    n = len(core)
    sizes = tuple(map(len, panel.seqs))
    jump = panel.max_jump if switches else 0
    d = np.arange(-n, max(sizes)+1)
    length_lb = {(used, gap): _length_bounds(d, jump, cfg, int(switches and not used), gap, switches)
                 for used in (False, True) for gap in (False, True)}
    tilt = min(cfg["gap_extend"], cfg["switch_cost"]/max(1, jump))
    tilted = panel.lower_bounds(core, weights, cfg, tilt) if tilt and min(sizes)-n >= 10 else None
    fixed = None
    if one_only:
        fixed = np.zeros_like(bounds)
        k = panel.word
        for q in range(n-k, -1, -1):
            unit = min(1., cfg["gap_open"], float(weights[q:q+k].min()))
            row = fixed[q+k] + unit
            members = panel.words.get(core[q:q+k])
            if members:
                row[members] = fixed[q+k, members]
            fixed[q] = np.maximum(fixed[q+1], row)
        for gap in (False, True):
            length_lb[True, gap] = _length_bounds(d, 0, cfg, 0, gap, False)
    limit = STATE_LIMIT if state_limit is None else min(STATE_LIMIT, state_limit)

    @lru_cache(maxsize=32768)
    def estimate(node):
        q, p, x, used, _, gap = node
        excess = sizes[p]-x-(n-q)
        value = max(bounds[q, p], length_lb[used, gap][excess+n])
        if tilted is not None:
            value = max(value, tilt*excess + tilted[q, p])
        if fixed is not None and used:
            value = max(value, fixed[q, p])
        return value

    for p in order:
        start = (0, p, 0, False, False, False)
        distance[start] = 0.
        heappush(heap, (estimate(start), 0, next(serial), 0., start))
    status = "complete"
    while heap:
        f, _, _, g, node = heappop(heap)
        if f > min(ceiling, best + tol) + EPS:
            break
        if g > distance[node] + EPS:
            continue
        q, p, x, used, emitted, _ = node
        if q == len(core) and x == len(panel.seqs[p]) and used == switches and emitted:
            best = min(best, g)
            goals.append(node)
            continue
        frontier_floor = f
        if len(distance) > limit:
            status = "state_or_edge_limit"
            break
        switch_bound = g + cfg["switch_cost"] + cheapest_suffix[q]
        can_switch = switches and switch_bound <= min(ceiling, best + tol) + EPS
        can_switch = can_switch and emitted and not (one_only and used)
        eligible = None
        if can_switch and len(sizes) > 8:
            after = fixed[q] if fixed is not None else bounds[q]
            eligible = np.flatnonzero(after <= min(ceiling, best+tol)-g-cfg["switch_cost"]+EPS)
        for child, step in _steps(panel, core, weights, cfg, node, can_switch, eligible):
            value = g + step
            f = value + estimate(child)
            if f > min(ceiling, best + tol) + EPS:
                continue
            old = distance.get(child, math.inf)
            if value > old + tol + EPS:
                continue
            parents = incoming.get(child)
            new_edge = parents is None or node not in parents
            if new_edge and edges >= EDGE_LIMIT:
                status = "state_or_edge_limit"
                break
            if value < old - EPS:
                distance[child] = value
                heappush(heap, (f, -child[0], next(serial), value, child))
            if parents is None:
                parents = incoming[child] = {}
            if new_edge:
                edges += 1
            parents[node] = step
        if status != "complete":
            break
    stats = dict(states=len(distance), edges=edges, ceiling=ceiling, status=status,
                 bound_cache_hits=estimate.cache_info().hits)
    if status != "complete":
        stats["limit_resource"] = "states" if len(distance) > limit else "edges"
        stats["graph_lower_bound"] = float(min(frontier_floor, best))
        goals = [v for v in distance if v[0] == n and v[2] == sizes[v[1]]
                 and v[3] == switches and v[4]]
    if not goals:
        return None, [], stats
    best = min(distance[v] for v in goals)
    stats["goal_upper_bound"] = float(best)

    # Persistent linked tails avoid copying an entire alignment for each edge.
    stack = [(goal, 0., None) for goal in set(goals)]
    histories = {}
    visited = 0
    while stack:
        node, tail_cost, tail = stack.pop()
        visited += 1
        if visited > TRACE_LIMIT or len(histories) > HISTORY_LIMIT:
            stats["trace_incomplete"] = True
            if status == "complete":
                stats["status"] = "joint_trace_limit"
            break
        if distance[node] + tail_cost > best + tol + EPS:
            continue
        chain = (node, tail)
        if node not in incoming:
            history = _decode(chain, panel, core)
            histories[history] = min(tail_cost, histories.get(history, math.inf))
            continue
        for prev, step in incoming[node].items():
            stack.append((prev, tail_cost + step, chain))
    stats["trace_nodes"] = visited
    return best, list(histories.items()), stats


def _decode(chain, panel, core):
    node, rest = chain
    first = node[1]
    cuts, losses, errors = [], [], []
    while rest is not None:
        nxt, rest = rest
        q, p, x, _, _, gap = node
        if p != nxt[1]:
            cuts.append((q, p, x, nxt[1], nxt[2]))
        elif nxt[-1]:
            if gap:
                losses[-1] = (*losses[-1][:3], nxt[2])
            else:
                losses.append((q, p, x, nxt[2]))
        elif nxt[0] == q or nxt[2] == x or core[q] != panel.seqs[p][x]:
            errors.append(q)
        node = nxt
    hist = first, tuple(cuts), tuple(losses)
    if errors:
        return (*hist, tuple(any(abs(e-q) <= 24 for e in errors) for q, *_ in cuts))
    return hist


def _simple_single(panel, retained):
    """A zero-substitution single-parent explanation may skip several tracts."""
    for seq in panel.seqs:
        if seq == retained:
            return True
        if len(seq) > len(retained):
            native = iter(seq)
            if all(base in native for base in retained):
                return True
    return False


def _local_arms(panel, core, q, a, x, b, y):
    width = 24
    left, right = panel.seqs[a], panel.seqs[b]
    before, after = core[max(0, q-width):q], core[q:q+width]
    if (x < len(before) or left[x-len(before):x] != before
            or right[y:y+len(after)] != after):
        return False
    k = panel.word
    if not all(any(arm[i:i+k] not in rival for i in range(len(arm)-k+1))
               for arm, rival in ((before, right), (after, left))):
        return False
    # A movable seam omitted by the noisy graph cannot certify a location.
    lo, hi = equivalent_offsets(left, x, right, y)
    return all(y+j in panel.pair_targets(a, x+j, b) for j in range(lo, hi+1))


def _history(panel, core, cfg, history, score, offset, strand):
    first, cuts, losses = history[:3]
    order = [first] + [b for _, _, _, b, _ in cuts]
    spans = list(zip((0, *(y for _, _, _, _, y in cuts)),
                     (*(x for _, _, x, _, _ in cuts), len(panel.seqs[order[-1]]))))
    intervals = list(zip((0, *(q for q, *_ in cuts)), (*(q for q, *_ in cuts), len(core))))
    parts = []
    remaining = list(losses)
    used_losses = []
    # Assign by path order as well as donor and native position (return paths).
    for segment, (p, (a, b), (lo, hi)) in enumerate(zip(order, spans, intervals)):
        seq = panel.seqs[p]
        pos = a
        while remaining:
            q, k, start, stop = remaining[0]
            if k != p or not lo <= q <= hi or not pos <= start < stop <= b:
                break
            parts.append(seq[pos:start])
            pos = stop
            used_losses.append(dict(segment=segment+1, parent=panel.names[p],
                                    read_cut=offset+q, native_start=start, native_end=stop))
            remaining.pop(0)
        parts.append(seq[pos:b])
    if remaining:
        raise RuntimeError("Loss outside its donor segment")
    retained = b"".join(parts)
    err = score - len(cuts)*cfg["switch_cost"] - sum(
        cfg["gap_open"] + (b-a)*cfg["gap_extend"] for _, _, a, b in losses)
    events = []
    for i, (q, a, x, b, y) in enumerate(cuts, 1):
        left = native_location(panel.parents[a], x)
        right = native_location(panel.parents[b], y)
        kind = left[0] if left and left == right else "unknown"
        near_loss = any(lo == q for lo, *_ in losses)
        source = "exact_native_reconstruction"
        if near_loss:
            kind, source = "unknown", "loss_at_switch"
        elif abs(err) > EPS:
            isolated = (len(history) == 4 and not history[3][i-1]
                        and all(abs(q-pos) > 24 for pos, *_ in losses)
                        and all(abs(q-cut[0]) > 24 for j, cut in enumerate(cuts, 1) if j != i))
            if isolated and _local_arms(panel, core, q, a, x, b, y):
                source = "exact_local_diagnostic_arms"
            else:
                kind, source = "unknown", "noisy_joint_alignment"
        events.append(dict(index=i, left_parent=panel.names[a], right_parent=panel.names[b],
                           read_cut=q+offset, native_left=x, native_right=y,
                           left_slot=left[1]+1 if left else None,
                           right_slot=right[1]+1 if right else None,
                           read_cut_role="loss_join_only" if near_loss else "candidate_switch",
                           kind=kind, position_source=source))
    marked = True
    for i, (lo, hi) in enumerate(intervals):
        arm = core[lo:hi]
        k = min(panel.word, len(arm))
        for j in (i-1, i+1):
            if 0 <= j < len(order):
                rival = panel.seqs[order[j]]
                if not k or not any(arm[z:z+k] in panel.seqs[order[i]] and arm[z:z+k] not in rival
                                    for z in range(len(arm)-k+1)):
                    marked = False
    return dict(parents=[panel.names[p] for p in order], events=events, losses=used_losses,
                strand=strand, score=float(score), observation_cost=max(0., float(err)),
                segment_markers=marked, template_sha256=hashlib.sha256(retained).hexdigest()), retained


def _events(hypotheses, strand):
    out = []
    for index, column in enumerate(zip(*(h["events"] for h in hypotheses)), 1):
        pairs = {(e["left_parent"], e["right_parent"]) for e in column}
        kinds = {e["kind"] for e in column}
        left, right = next(iter(pairs)) if len(pairs) == 1 else ("", "")
        classes = {frozenset(["junction"]): "junction_only",
                   frozenset(["interior"]): "interior_only",
                   frozenset(["junction", "interior"]): "junction_or_interior"}
        location = classes.get(frozenset(kinds), "insufficient_evidence")
        if len(pairs) != 1:
            location = "insufficient_evidence"
        sources = sorted({e["position_source"] for e in column})
        if len(pairs) != 1:
            sources = ["censored_ambiguous_donor_pairs"]
        elif all(e.get("read_cut_role") == "loss_join_only" for e in column):
            sources = ["censored_loss_at_switch"]
        out.append(dict(index=index, counted=1, position_strand=strand,
                        left_parent=left, right_parent=right, location_class=location,
                        candidate_read_cut_ranges=_ranges(e["read_cut"] for e in column
                                                          if e.get("read_cut_role") != "loss_join_only"),
                        candidate_junction_ranges=_ranges(e["read_cut"] for e in column
                                                          if e["kind"] == "junction"),
                        candidate_interior_ranges=_ranges(e["read_cut"] for e in column
                                                          if e["kind"] == "interior"),
                        position_source="+".join(sources)))
    return out


def _front(panel, core, path, reverse):
    """Exact donor tracts ending at each possible loss join, on a nominated path."""
    n = len(core)
    i = len(path)-1 if reverse else 0
    step = -1 if reverse else 1
    active = [(i, len(panel.seqs[path[i]]) if reverse else 0, ())]
    rows = {}
    visited = 0
    for q in (range(n, -1, -1) if reverse else range(n+1)):
        if not active or visited >= 24000:
            break
        frontier = list(active)
        for i, x, cuts in active:
            j = i+step
            if 0 < q < n and 0 <= j < len(path):
                for y in panel.pair_targets(path[i], x, path[j]):
                    if reverse:
                        history = ((q, path[j], y, path[i], x),) + cuts
                    else:
                        history = cuts + ((q, path[i], x, path[j], y),)
                    frontier.append((j, y, history))
        rows[q] = frontier
        visited += len(frontier)
        if q == (0 if reverse else n):
            break
        active = []
        copies = defaultdict(int)
        for i, x, cuts in frontier:
            pos = x-1 if reverse else x
            seq = panel.seqs[path[i]]
            if (0 <= pos < len(seq) and seq[pos] == core[q-1 if reverse else q]
                    and copies[i, x] < 12):
                active.append((i, x+step, cuts))
                copies[i, x] += 1
    return rows


def _witnesses(panel, core, paths, cfg, ceiling):
    """Join exact prefix and suffix tracts around one native gap.

    Nominations and tract multiplicity are bounded. Every emitted history is
    a feasible upper bound. Completeness is established separately by search.
    """
    found = {}
    for path in paths:
        price = (len(path)-1)*cfg["switch_cost"]
        if price > ceiling + EPS:
            continue
        heads = _front(panel, core, path, False)
        tails = _front(panel, core, path, True)
        tried = 0
        for q in sorted(heads.keys() & tails.keys()):
            if not 0 < q < len(core) or tried >= 24000:
                continue
            suffix = defaultdict(list)
            for j, y, after in tails[q]:
                suffix[j].append((y, after))
            for i, x, before in heads[q]:
                for y, after in suffix[i]:
                    tried += 1
                    if y < x or (y == x and q != len(core)//2):
                        continue
                    if before and after and before[-1][0] >= after[0][0]:
                        continue
                    gap = ((q, path[i], x, y),) if y > x else ()
                    score = price + (cfg["gap_open"]+(y-x)*cfg["gap_extend"] if gap else 0.)
                    hist = path[0], before+after, gap
                    if score <= ceiling + EPS:
                        if score + cfg["tolerance"] < ceiling:
                            ceiling = score + cfg["tolerance"]
                            found = {h: v for h, v in found.items() if v <= ceiling+EPS}
                        if len(found) < 512 or score < min(found.values()):
                            found[hist] = score
    return list(found.items())


def _count_bounds(panel, n, cfg, upper):
    """Counts consistent with the incumbent and a relaxed native-length model."""
    budget = upper + cfg["tolerance"] + EPS
    largest = n-1 if budget >= (n-1)*cfg["switch_cost"] else int(budget/cfg["switch_cost"])
    if largest > 128:
        return (1, largest), False
    d = min(map(len, panel.seqs))-n
    counts = []
    loss_required = True
    for k in range(largest+1):
        excess = max(0, d-k*panel.max_jump)
        base = k*cfg["switch_cost"]
        blocks, tail = divmod(excess, 19)
        small = blocks*min(19., cfg["gap_open"]+19*cfg["gap_extend"])
        small += min(tail, cfg["gap_open"]+tail*cfg["gap_extend"])
        if base+small <= budget:
            loss_required = False
        if k and base+min(excess, cfg["gap_open"]+cfg["gap_extend"]*excess) <= budget:
            counts.append(k)
    return (min(counts), max(counts)) if counts else (None, None), loss_required


def _annotate(row, size, strand):
    for item in row["events"] + row["losses"]:
        q = item["read_cut"]
        item["raw_read_cut"] = q if strand == "+" else size-q
    return row


def _profile(core, template, loss=()):
    """One global edit script. Reinsert a nominated excision before scoring."""
    from edlib import align

    target = template[:loss[0]] + template[loss[1]:] if loss else template
    cigar = align(core, target, mode="NW", task="path")["cigar"]
    ops = b"".join(op.encode()*int(k) for k, op in CIGAR.findall(cigar))
    if loss:
        pos = np.searchsorted(np.r_[0, np.cumsum(np.frombuffer(ops, "u1") != ord("I"))], loss[0])
        ops = ops[:pos] + b"D"*(loss[1]-loss[0]) + ops[pos:]
    codes = np.frombuffer(ops, "u1")
    return ops, np.r_[0, np.cumsum(codes != ord("D"))], np.r_[0, np.cumsum(codes != ord("I"))]


def _hint_cuts(panel, core, path, s):
    slots = tuple(getattr(s, "switch_slots", ()) or (getattr(s, "switch_slot", None),))
    if len(slots) == len(path)-1 and all(isinstance(j, (int, np.integer)) and 1 < j <= len(panel.starts[0])
                                          for j in slots):
        # StructureCall records the one-based slot AFTER each design edge.
        yield tuple((panel.starts[a][j-1], panel.starts[b][j-1])
                    for a, b, j in zip(path, path[1:], slots))
    elif len(path) == 2 and slots == (None,):
        ranges = getattr(s, "switch_core_ranges", ()) or (getattr(s, "switch_core_range", ()),)
        points = sorted({q for span in ranges if len(span) == 2
                         for q in (span[0], sum(span)//2, span[1]) if 0 < q < len(core)})
        if not points:
            return
        left, right = path
        _, qa, xa = _profile(core, panel.seqs[left])
        _, qb, xb = _profile(core, panel.seqs[right])
        for q in points[:12]:
            guess = int(xb[np.searchsorted(qb, q)])
            for x in sorted({q, int(xa[qa.searchsorted(q)]), int(xa[qa.searchsorted(q, "right")-1])}):
                for y in sorted(panel.pair_targets(left, x, right), key=lambda y: abs(y-guess))[:3]:
                    yield ((x, y),)


def _qc_scoring(panel, seq, quality, lo, hi, profile, cfg):
    from .qc_profile import _hp, error_probs

    risk = error_probs(seq, quality, profile)[lo:hi]
    # Map effective Phred to the original mismatch cost range in edit units.
    reliability = np.clip(-np.log10(risk) / 3., .35, 1.)
    weights = 1. - cfg["quality_scale"] * (1. - reliability)
    n = len(risk)
    expected_xi = float(risk.sum())
    expected_d = None
    if profile is not None:
        # Profiles store D counts by reference context but only total query
        # exposure. Approximate the control mix with panel base frequencies
        # and the retained reference context with the observed core context.
        counts = np.asarray(profile["deletions_by_context"], dtype=float)
        exposure = profile["query_bases"] * panel.reference_context_mix
        rates = np.divide(counts, exposure, where=exposure > 0,
                          out=np.full(2, counts.sum() / profile["query_bases"]))
        opportunities = np.bincount(_hp(seq[lo:hi]), minlength=2)
        expected_d = float(opportunities @ rates)

    # X and I share a calibrated endpoint. Counting each as one bounds its
    # edit cost from above even when a mismatch receives a smaller weight.
    mean = expected_xi + (expected_d or 0.)
    # Heuristic count allowance: extra-Poisson variation with 50% relative
    # scatter, plus sqrt(n)/2 slack even for overconfident reported qualities.
    allowance = 2. * math.sqrt(mean + (.5 * mean)**2 + n / 16.)
    limit = max(2., mean + allowance)
    return weights, dict(effective_length=n, expected_xi=expected_xi,
                         expected_d=expected_d, allowance=allowance, limit=limit)


def _fit_limit(core, cfg):
    return cfg.get("qc_fit_limit", max(2., .08 * len(core)))


def _aligned_hint(panel, core, weights, cfg, path, cuts, loss, lo, strand, size):
    if len(cuts) != len(path)-1 or any(a == b or y not in panel.pair_targets(a, x, b)
                                      for a, b, (x, y) in zip(path, path[1:], cuts)):
        return None
    starts = [0] + [y for _, y in cuts]
    ends = [x for x, _ in cuts] + [len(panel.seqs[path[-1]])]
    if any(a >= b for a, b in zip(starts, ends)):
        return None
    parts = [panel.seqs[p][a:b] for p, a, b in zip(path, starts, ends)]
    template = b"".join(parts)
    if loss and not 0 < loss[0] < loss[1] < len(template):
        return None
    ops, qmap, native = _profile(core, template, loss)
    if qmap[-1] != len(core) or native[-1] != len(template):
        raise RuntimeError("Global mosaic alignment consumption mismatch")
    edges = np.r_[0, np.cumsum(list(map(len, parts)))]
    columns = np.searchsorted(native, edges)
    columns[-1] = len(ops)
    losses, events, joins = [], [], []
    score = len(cuts)*cfg["switch_cost"]
    for i, p in enumerate(path):
        col, stop = map(int, columns[i:i+2])
        rivals = {path[j] for j in (i-1, i+1) if 0 <= j < len(path)}
        if i:
            q = int(qmap[col])
            if not 0 < q < len(core) or (events and events[-1][0] >= q):
                return None
            x, y = cuts[i-1]
            events.append((q, path[i-1], x, p, y))
            joins.append(b"D" in ops[col-1:col+1])
        for op, run in groupby(ops[col:stop]):
            k = sum(1 for _ in run)
            q = int(qmap[col])
            if op == ord("="):
                arm = core[q:q+k]
                rivals = {r for r in rivals if not any(arm[j:j+panel.word] not in panel.seqs[r]
                          for j in range(k-panel.word+1))}
            elif op == ord("D"):
                affine = cfg["gap_open"] + k*cfg["gap_extend"]
                if affine < k and 0 < q < len(core):
                    x = int(starts[i] + native[col] - edges[i])
                    losses.append((q, p, x, x+k))
                    score += affine
                else:
                    score += k
            elif op == ord("I"):
                score += k
            else:
                score += float(weights[q:q+k].sum())
            col += k
        if rivals:  # Includes erased donors and donors supported only by mismatches.
            return None
    hist = path[0], tuple(events), tuple(losses)
    row, retained = _history(panel, core, cfg, hist, score, lo, strand)
    if row["observation_cost"] > _fit_limit(core, cfg):
        return None
    if panel.single_template(retained):
        return None
    for e, join in zip(row["events"], joins):
        e.update(kind="unknown", read_cut_role="loss_join_only" if join else "alignment_projection",
                 position_source="censored_loss_at_switch" if join else "censored_feasible_alignment")
    row["evidence"] = "globally_aligned_switch_template"
    row["alignment_cigar_on_full_template"] = "".join(f"{sum(1 for _ in run)}{chr(op)}" for op, run in groupby(ops))
    return _annotate(row, size, strand)


def _hint_rows(panel, core, weights, cfg, s, lo, strand, size):
    names = getattr(s, "parents", ()) or ()
    if (len(names) < 2 or any(p not in panel.names for p in names)
            or any(a == b for a, b in zip(names, names[1:]))):
        return []
    path = tuple(panel.names.index(p) for p in names)
    a, b = getattr(s, "deletion_start", None), getattr(s, "deletion_end", None)
    gaps = ((), (a, b)) if isinstance(a, int) and isinstance(b, int) else ((),)
    rows = []
    for cuts in dict.fromkeys(_hint_cuts(panel, core, path, s)):
        for gap in gaps:
            row = _aligned_hint(panel, core, weights, cfg, path, cuts, gap, lo, strand, size)
            if row is not None and row not in rows:
                rows.append(row)
    return rows


def _censored(result, panel, core, cfg, candidates, c0, lo, strand, size, aligned=()):
    rows = result["hypotheses"]
    for hist, score in candidates:
        row, retained = _history(panel, core, cfg, hist, score, lo, strand)
        if not hist[1]:
            row["evidence"] = "single_loss"
        elif retained == core and row["observation_cost"] <= EPS:
            row["evidence"] = "exact_switch_template"
        else:
            row["evidence"] = "partial_graph_trace"
        row["single_template_equivalent"] = panel.single_template(retained)
        rows.append(_annotate(row, size, strand))
    rows.extend(aligned)
    joint = [r for r in rows if r["events"]]
    upper = min((r["score"] for r in joint), default=None)
    goal = result.get("search", {}).get("switch", {}).get("goal_upper_bound")
    if goal is not None:
        upper = goal if upper is None else min(upper, goal)
    result.update(c1=None, delta=None, c1_upper_bound=upper,
                  delta_lower_bound=None if upper is None else c0-upper)
    # Length bounds apply to the homology graph. A relaxed, exact single
    # switch costs exactly sw and is enumerated separately by infer().
    counts, requires_loss = _count_bounds(panel, len(core), cfg, min(c0, upper or math.inf))
    if any(len(r["events"]) == 1 and r["score"] <= cfg["switch_cost"]+EPS for r in joint):
        # Exact same-slot pairs may use offsets outside the homology graph.
        counts = (1, max(1, counts[1] or 1))
        requires_loss = False
    if requires_loss:
        result["loss_status"] = "present"
    if any(not r["events"] for r in rows):
        result["loss_evidence"] = "single_loss"
        result["single_loss_bp"] = rows[0]["losses"][0]["native_end"] - rows[0]["losses"][0]["native_start"]
        result["switch_basis"] = "exact_single_loss_competing_switches_unresolved"
        return result
    if upper is None:
        result["switch_basis"] = "no_feasible_switch_witness"
        return result
    if c0-upper < cfg["delta_positive"] or c0-upper <= cfg["tolerance"]+EPS:
        result["switch_basis"] = "witness_gain_below_threshold"
        return result
    kept = [r for r in joint if r["score"] <= upper+cfg["tolerance"]+EPS]
    if panel.single_template(core):
        result["switch_basis"] = "single_parent_subsequence"
        return result
    if any(r.get("single_template_equivalent") for r in kept):
        result["switch_basis"] = "indistinguishable_retained_template"
        return result
    if not any(r["score"] <= upper+EPS for r in kept):
        result["switch_basis"] = "best_witness_trace_unavailable"
        return result
    noisy = any(r["evidence"] != "exact_switch_template" for r in kept)
    if any(r["observation_cost"] > _fit_limit(core, cfg) for r in kept):
        result["switch_basis"] = "absolute_fit_bound_unresolved"
        return result
    if not all(r["segment_markers"] for r in kept):
        result["switch_basis"] = "weak_witness_markers"
        return result
    low, high = counts
    if low is None or any(not low <= len(r["events"]) <= high for r in kept):
        return result
    reason = result["search_status"].removeprefix("censored_")
    result.update(switch_detection="detected", search_status="censored_"+reason, hypotheses=kept,
                  switch_basis="aligned_witness_vs_certified_single" if noisy else "exact_witness_vs_certified_single",
                  event_count_min=low, event_count_max=high)
    if low == high:
        for i in range(low):
            result["events"].append(dict(index=i+1, counted=1, position_strand=strand,
                left_parent="", right_parent="", location_class="insufficient_evidence",
                candidate_read_cut_ranges=[], candidate_junction_ranges=[],
                candidate_interior_ranges=[], position_source="censored_incomplete_joint_search"))
    return result


def _bounded_negative(result, panel, core, scores, cfg, lo, strand):
    c0, sw, tol = result["c0"], cfg["switch_cost"], cfg["tolerance"]
    ids = np.flatnonzero(scores <= c0+tol+EPS)
    if (len(ids) != 1 or len(panel.parents) < 2 or c0-sw > cfg["delta_negative"]
            or sw-c0 <= tol+EPS or c0 > _fit_limit(core, cfg)
            or c0+tol+EPS >= cfg["gap_open"]+cfg["gap_extend"]):
        return False
    p = int(ids[0])
    k = panel.word
    # Count separated observations on the read; repeated native copies of
    # one observed marker cannot supply a second observation.
    first = None
    for i in range(len(core)-k+1):
        if panel.words.get(core[i:i+k]) != [p]:
            continue
        if first is None:
            first = i
        elif i >= first+k:
            break
    else:
        return False
    row, _ = _history(panel, core, cfg, (p, (), ()), c0, lo, strand)
    result.update(switch_detection="not_detected", switch_basis="single_vs_switch_cost_lower_bound",
                  c1=None, delta=None, c1_lower_bound=sw, delta_upper_bound=c0-sw,
                  parents=row["parents"], hypotheses=[row], loss_status="absent",
                  event_count_min=0, event_count_max=0)
    return True


def _result(reason):
    return dict(switch_detection="insufficient_evidence", switch_basis=reason,
                strand="", parents=[], event_count_min=None, event_count_max=None,
                c0=None, c1=None, delta=None, loss_status="uncertain",
                search_status="not_started", hypotheses=[], events=[])


class MosaicCaller:
    """Compile a manifest panel once. infer() accepts a raw FastqRead.

    Legacy calls nominate donors and seams. A capped search can return a
    globally rescored witness with c1_upper_bound and delta_lower_bound.
    Approximate clipped calls are conditional on the shared oriented_core.
    """

    def __init__(self, refs, config=None):
        from edlib import align

        self.cfg = _config(config)
        self.panel = _Panel(refs)
        seqs = self.panel.seqs
        self.ends = _Ends(seqs, align) if min(map(len, seqs)) >= 24 else None
        self.anchor = min(27, max(1, min(map(len, seqs)) // 2))
        self.heads = {seq[:self.anchor] for seq in seqs}
        self.tails = {seq[-self.anchor:] for seq in seqs}

    def _window(self, raw, s=None):
        # Exact handles take precedence. Multiple exact bounding intervals
        # (including repeats and opposite orientations) cannot choose a crop.
        windows = []
        for strand, seq in (("+", raw), ("-", revcomp(raw))):
            left = {seq.find(w) for w in self.heads}
            right = {seq.rfind(w) for w in self.tails}
            left.discard(-1)
            right.discard(-1)
            if left and right:
                repeated = any(seq.find(w) != seq.rfind(w)
                               for w in self.heads | self.tails)
                if repeated:
                    return None, "repeated_end"
                windows.extend((strand, a, b+self.anchor) for a in left for b in right
                               if a+self.anchor <= b)
        if len(windows) == 1:
            return windows[0], ""
        if windows or not self.ends:
            return None, "ambiguous_or_missing_ends"
        ends, reason = self.ends.locate(raw)
        if not ends:
            return None, reason
        strand, lo, hi = ends
        clipped = lo != 0 or hi != len(raw)
        if clipped and (ends != (getattr(s, "strand", ""), getattr(s, "core_start", None),
                                 getattr(s, "core_end", None))
                        or getattr(s, "reason", "") in {"repeated_end", "panel_sequence_in_overhang"}):
            return None, "approximate_clipped_ends"
        if strand == "-":
            lo, hi = len(raw)-hi, len(raw)-lo
        # All scores are conditional on this one shared observation window.
        return (strand, lo, hi), "shared_approximate_clipped_ends" if clipped else ""

    def _window_alternatives(self, raw, s, reason):
        """Diagnostic windows in oriented coordinates, with unit terminal insertions."""
        size = len(raw)
        windows = {}

        def add(strand, lo, hi, source):
            if strand in ("+", "-") and all(isinstance(x, (int, np.integer)) for x in (lo, hi)):
                lo, hi = int(lo), int(hi)
                if 0 <= lo < hi <= size:
                    windows.setdefault((strand, lo, hi), []).append(source)

        if reason in {"ambiguous_or_missing_ends", "repeated_end"}:
            for strand, seq in (("+", raw), ("-", revcomp(raw))):
                left = sorted({x for w in self.heads for x in (seq.find(w), seq.rfind(w)) if x >= 0})
                right = sorted({x+self.anchor for w in self.tails
                                for x in (seq.find(w), seq.rfind(w)) if x >= 0})
                for lo in sorted(set(left[:2]+left[-2:])):
                    for hi in sorted(set(right[:2]+right[-2:])):
                        if lo+2*self.anchor <= hi:
                            add(strand, lo, hi, "exact_handles")
        if reason == "approximate_clipped_ends":
            ends, _ = self.ends.locate(raw)
            for span, source in ((ends, "panel_ends"), ((getattr(s, "strand", None),
                    getattr(s, "core_start", None), getattr(s, "core_end", None)), "structure")):
                if span:
                    strand, lo, hi = span
                    if strand == "-" and all(isinstance(x, (int, np.integer)) for x in (lo, hi)):
                        lo, hi = size-hi, size-lo
                    add(strand, lo, hi, source)
        return [dict(strand=d, oriented_core=[a, b], terminal_cost=a+size-b, sources=sources)
                for (d, a, b), sources in windows.items()]

    def infer(self, read, t=None, s=None):
        panel, cfg = self.panel, self.cfg
        raw = read.sequence.upper()
        if not raw or raw.strip(b"ACGTN"):
            return _result("invalid_read")
        window, reason = self._window(raw, s)
        if window is None:
            result = _result(reason)
            result["window_alternatives"] = self._window_alternatives(raw, s, reason)
            return result
        strand, lo, hi = window
        seq = raw if strand == "+" else revcomp(raw)
        result = _result("model_competition")
        result.update(strand=strand, oriented_core=[lo, hi], window_basis=reason or "panel_ends")
        for flank in (seq[:lo], seq[hi:]):
            for part in (flank, revcomp(flank)):
                if any(part[i:i+18] in donor for i in range(0, len(part)-17, 6)
                       for donor in panel.seqs):
                    result["switch_basis"] = "panel_sequence_in_overhang"
                    return result
        core = seq[lo:hi]
        quality = getattr(read, "quality", None)
        weights = np.ones(len(core))
        if hasattr(self, "qc_profile"):
            if (not isinstance(quality, bytes) or len(quality) != len(seq)
                    or min(quality) < 33 or max(quality) > 126):
                result.update(quality_source="invalid_quality", switch_basis="invalid_quality")
                return result
            oriented = quality if strand == "+" else quality[::-1]
            weights, fit = _qc_scoring(panel, seq, oriented, lo, hi, self.qc_profile, cfg)
            result["qc_fit"] = fit
            result["quality_source"] = "calibrated" if self.qc_profile is not None else "phred"
            cfg = dict(cfg, qc_fit_limit=fit["limit"])
        elif quality and len(quality) == len(seq) and min(quality) >= 33 and max(quality) <= 126:
            result["quality_source"] = "phred"
            oriented = quality if strand == "+" else quality[::-1]
            phred = np.frombuffer(oriented[lo:hi], np.uint8).astype(float) - 33.
            weights -= cfg["quality_scale"] * (1. - np.clip(phred / 30., .35, 1.))
        else:
            result["quality_source"] = "unit_cost_fallback"
        tol, sw = cfg["tolerance"], cfg["switch_cost"]
        unit = min(float(weights.min()), cfg["gap_open"] + cfg["gap_extend"], 1.)
        exact_singles = [i for i, donor in enumerate(panel.seqs) if core == donor]
        if exact_singles and tol + EPS < unit:
            scores = np.full(len(panel.seqs), math.inf)
            scores[exact_singles] = 0.
        else:
            scores = _singles(panel, core, weights, cfg)
        c0 = float(scores.min())
        result["c0"] = c0
        result["best_single_parents"] = [panel.names[i] for i in range(len(scores))
                                         if scores[i] <= c0 + EPS]
        seeds = (*tuple(getattr(s, "parents", ()) or ()), getattr(t, "best_gene", None),
                 getattr(t, "geneA", None), getattr(t, "geneB", None))
        order = sorted(range(len(panel.seqs)), key=lambda p: (panel.names[p] not in seeds, scores[p], p))
        stats = result["search"] = dict(state_limit=STATE_LIMIT, edge_limit=EDGE_LIMIT,
                                        trace_limit=TRACE_LIMIT, history_limit=HISTORY_LIMIT)
        bounds = None

        def search(switches, indices, ceiling, limit=None, one_only=False):
            nonlocal bounds
            if bounds is None:
                bounds = panel.lower_bounds(core, weights, cfg)
            return _search(panel, core, weights, cfg, bounds, indices, switches, ceiling, limit, one_only)

        exact, hidden = [], 0
        sample = None
        for a, b, q, x, y in panel.exact_pairs(core):
            hist = (a, ((q, a, x, b, y),), ())
            if exact_singles:
                invisible = a in exact_singles or b in exact_singles
                if not invisible:
                    row, _ = _history(panel, core, cfg, hist, sw, lo, strand)
                    invisible = not row["segment_markers"]
                if invisible:
                    hidden += 1
                    sample = (hist, sw)
                    continue
            exact.append((hist, sw))
            if len(exact) > HISTORY_LIMIT:
                result.update(c1_upper_bound=sw, delta_lower_bound=c0-sw, search_status="censored_joint_trace_limit",
                              switch_basis="exact_pair_history_limit")
                return result
        if sample:
            exact.append(sample)
            stats["unobservable_exact_one_switch_histories"] = hidden
        if exact and tol + EPS < min(sw, unit):
            c1, switched = sw, exact
            stats["switch"] = dict(status="complete", method="all_exact_one_switch",
                                   histories=len(exact)-int(bool(sample))+hidden)
        else:
            ceiling = c0 + max(sw, -cfg["delta_negative"]) + tol
            witnesses, limit, one_only = [], None, False
            if exact:
                ceiling = min(ceiling, sw+tol)
            elif min(map(len, panel.seqs))-len(core) >= 10:
                single_losses = []
                for p in order:
                    d = len(panel.seqs[p])-len(core)
                    price = cfg["gap_open"] + d*cfg["gap_extend"]
                    if abs(price-c0) <= EPS:
                        for q in _single_gaps(panel.seqs[p], core):
                            single_losses.append(((p, (), ((q, p, q, q+d),)), price))
                            if len(single_losses) == 64:
                                break
                    if len(single_losses) == 64:
                        break
                if single_losses:
                    result["search_status"] = "censored_exact_single_loss_switch_unresolved"
                    return _censored(result, panel, core, cfg, single_losses, c0, lo, strand, len(raw))
            aligned = []
            if not exact and len(panel.parents) > 1:
                from .mosaic_candidates import propose

                aligned, result["proposals"] = propose(panel, core, weights, cfg, s, t, lo, strand, len(raw))
                if aligned:
                    ceiling = min(ceiling, min(r["score"] for r in aligned)+tol)
            if not exact and min(map(len, panel.seqs))-len(core) >= 10:
                paths = panel.seed_paths(core, s, t)
                witnesses = _witnesses(panel, core, paths, cfg, ceiling)
                stats["witness_scope"] = "bounded_exact_tracts_on_nominated_paths"
                stats["nominated_paths"] = len(paths)
                stats["exact_witnesses"] = len(witnesses)
                if witnesses:
                    upper = min(price for _, price in witnesses)
                    ceiling = min(ceiling, upper+tol)
                    counts, _ = _count_bounds(panel, len(core), cfg, upper)
                    one_only = counts == (1, 1)
                    limit = 16000
                    stats["witness_search_state_limit"] = limit
            c1, switched, stats["switch"] = search(True, order, ceiling, limit, one_only)
            if stats["switch"]["status"] != "complete":
                result.update(search_status="censored_"+stats["switch"]["status"],
                              switch_basis="incomplete_switch_search")
                candidates = dict(witnesses + exact)
                for hist, score in switched:
                    candidates[hist] = min(score, candidates.get(hist, math.inf))
                _censored(result, panel, core, cfg, candidates.items(), c0, lo, strand, len(raw), aligned)
                if not exact and _bounded_negative(result, panel, core, scores, cfg, lo, strand):
                    return result
                return result
            if exact:
                c1 = sw
                switched = list(dict(exact + [(h, v) for h, v in switched if v <= sw+tol+EPS]).items())
            feasible = [v for _, v in witnesses] + [r["score"] for r in aligned]
            if feasible and min(feasible) <= ceiling+EPS and (c1 is None or c1 > min(feasible)+EPS):
                result.update(search_status="censored_witness_search_disagreement", switch_basis="unverified_search")
                return _censored(result, panel, core, cfg, witnesses, c0, lo, strand, len(raw), aligned)
        delta = None if c1 is None else c0-c1
        result.update(c1=c1, delta=delta,
                      search_status="complete" if switched else "switch_above_ceiling")
        singles = []
        if c1 is None or c0 <= c1 + tol + EPS:
            if exact_singles and tol + EPS < unit:
                singles = [((i, (), ()), 0.) for i in exact_singles]
            else:
                ids = [p for p in order if scores[p] <= c0 + tol + EPS]
                best, singles, stats["single"] = search(False, ids, c0 + tol)
                if stats["single"]["status"] != "complete" or best is None or abs(c0-best) > EPS:
                    limit_reason = stats["single"]["status"]
                    result.update(search_status="incomplete_single_trace" if limit_reason == "complete"
                                  else "censored_"+limit_reason, switch_basis="single_score_or_history_unverified")
                    if limit_reason != "complete":
                        result.update(c1=None, delta=None, c1_upper_bound=c1, delta_lower_bound=delta)
                        if not exact:
                            _bounded_negative(result, panel, core, scores, cfg, lo, strand)
                    return result
        rows = result["hypotheses"]
        same_single = {}
        single_templates = set()
        for hist, price in singles + switched:
            row, retained = _history(panel, core, cfg, hist, price, lo, strand)
            _annotate(row, len(raw), strand)
            if hist[1]:
                if retained not in same_single:
                    same_single[retained] = panel.single_template(retained)
                row["single_template_equivalent"] = same_single[retained] or retained in single_templates
                row["unobservable_switch"] = row["single_template_equivalent"] and not row["segment_markers"]
            else:
                single_templates.add(retained)
            row["score_above_best"] = price - min(c0, c1 if c1 is not None else math.inf)
            rows.append(row)
        rows.sort(key=lambda h: (h["score"], h["parents"],
                                 tuple(e["read_cut"] for e in h["events"])))
        joint = [h for h in rows if h["events"]]
        credible = [h for h in rows if h["score_above_best"] <= tol + EPS]
        states = {("present" if any(e["native_end"]-e["native_start"] >= 20 for e in h["losses"])
                   else "uncertain" if h["losses"] else "absent") for h in credible}
        result["loss_status"] = states.pop() if len(states) == 1 else "uncertain"
        fit_limit = _fit_limit(core, cfg)
        if not credible or any(h["observation_cost"] > fit_limit for h in credible):
            result["switch_basis"] = "poor_absolute_fit"
        elif len(set(panel.seqs)) < 2:
            result["switch_basis"] = "indistinguishable_panel"
        elif any(h["single_template_equivalent"] and not h["unobservable_switch"] for h in joint):
            result["switch_basis"] = "indistinguishable_retained_template"
        elif delta is not None and delta >= cfg["delta_positive"] and delta > tol + EPS:
            if panel.single_template(core):
                result["switch_basis"] = "single_parent_subsequence"
                return result
            if not all(h["segment_markers"] for h in credible):
                result["switch_basis"] = "weak_donor_markers"
                return result
            counts = [len(h["events"]) for h in credible]
            paths = {tuple(h["parents"]) for h in credible}
            result.update(switch_detection="detected", switch_basis="joint_switch_gain", hypotheses=credible,
                          event_count_min=min(counts), event_count_max=max(counts),
                          parents=list(next(iter(paths))) if len(paths) == 1 else [])
            if min(counts) == max(counts):
                result["events"] = _events(credible, strand)
        elif delta is None or (delta <= cfg["delta_negative"] and delta < -tol-EPS):
            # Negative calls require retained sequence that discriminates
            # at least two panel ancestries in separated read windows.
            def informative(part):
                return any(0 < len(panel.words.get(part[j:j+panel.word], ())) < len(panel.seqs)
                           for j in range(len(part)-panel.word+1))
            mid = len(core)//2
            disjoint = sum(informative(core[i:i+panel.word])
                           for i in range(0, len(core)-panel.word+1, panel.word))
            if not ((informative(core[:mid]) and informative(core[mid:]))
                    or (exact_singles and disjoint >= 2)):
                result["switch_basis"] = "low_information_single"
                return result
            paths = {tuple(h["parents"]) for h in credible}
            basis = "no_observable_switch" if any(h["unobservable_switch"] for h in joint) else "single_parent_gain"
            result.update(switch_detection="not_detected", switch_basis=basis,
                          parents=list(next(iter(paths))) if len(paths) == 1 else [],
                          event_count_min=0, event_count_max=0)
        else:
            result["switch_basis"] = "score_indifference_band"
        return result
