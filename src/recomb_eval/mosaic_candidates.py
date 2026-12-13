"""Nominate and align mosaic histories on the existing native switch graph."""

from collections import Counter, defaultdict
from functools import lru_cache
from heapq import nsmallest
from itertools import accumulate, combinations, groupby
from numbers import Integral, Real
from types import SimpleNamespace


def _items(value):
    return value if isinstance(value, (tuple, list)) else ()


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _ordered(slots):
    labels = sorted((j, next(iter(ps))) for j, ps in slots.items() if len(ps) == 1)
    runs = [(p, next(group)[0]) for p, group in groupby(labels, key=lambda item: item[1])]
    return tuple(p for p, _ in runs), tuple(j for _, j in runs[1:])


def _votes(t, ids, n):
    slots = defaultdict(set)
    for item in _items(getattr(t, "slot_dists", None)):
        if len(_items(item)) != 4:
            continue
        j, name, d, d2 = item
        if (_integer(j) and 1 <= j <= n and isinstance(name, str) and name in ids
                and all(isinstance(v, Real) and not isinstance(v, bool) for v in (d, d2))
                and 0 <= d <= 12 and float(d2) - float(d) >= 2):
            slots[int(j)].add(ids[name])
    return _ordered(slots)


def _markers(panel, core):
    """Use separated, slot-specific private words to nominate a donor."""
    k = panel.word
    counts, last = Counter(), {}
    for q in range(len(core)-k+1):
        word = core[q:q+k]
        owners = panel.slot_words.get(word, ())
        if len(owners) != 1 or len(panel.words.get(word, ())) != 1:
            continue
        hit = owners[0]
        if q - last.get(hit, -k) >= k:
            counts[hit] += 1
            last[hit] = q
    slots = defaultdict(set)
    for (j, p), hits in counts.items():
        if hits >= 2:
            slots[j+1].add(p)
    return _ordered(slots)


def _ranked(path, slots, edges, cost, reasons, width=4):
    """Keep the cheapest compatible prefixes per endpoint using an ordered sweep."""
    states = [(0, 0, ())]
    for a, b, slot in zip(path, path[1:], slots):
        previous, states = sorted(states), []
        leaders, i = [], 0
        for x, y in edges(a, b, slot):
            while i < len(previous) and previous[i][0] < x:
                _, price, prefix = previous[i]
                leaders = nsmallest(width, leaders + [(price, prefix)])
                i += 1
            step = cost(a, b, x, y)
            states.extend((y, price+step, prefix+((x, y),)) for price, prefix in leaders)
        if not states:
            return []
    best = nsmallest(width, ((price, cuts) for _, price, cuts in states))
    reasons["final_beam_pruned"] += len(states)-len(best)
    return [cuts for _, cuts in best]


def propose(panel, core, weights, cfg, s, t, lo, strand, size):
    """Return feasible aligned rows and per-path nomination/scoring diagnostics."""
    from edlib import align
    from .mosaic import _aligned_hint, _hint_cuts

    reasons = Counter()
    rows, reports = [], []
    diag = {"paths": reports, "reasons": reasons}
    if not core or not panel.names:
        reasons["empty_input"] += 1
        return rows, diag
    n = len(panel.starts[0])
    ids = {name: i for i, name in enumerate(panel.names)}
    sources, guides = {}, defaultdict(set)

    def add(path, source, guide=()):
        if len(path) < 2:
            return
        if (any(not _integer(p) or not 0 <= p < len(ids) for p in path)
                or any(a == b for a, b in zip(path, path[1:]))):
            reasons["invalid_path"] += 1
            return
        path = tuple(map(int, path))
        labels = sources.setdefault(path, [])
        if source not in labels:
            labels.append(source)
        if guide:
            guides[path].add(guide)

    names = _items(getattr(s, "parents", None))
    structure = tuple(ids.get(p, -1) if isinstance(p, str) else -1 for p in names)
    add(structure, "structure")
    for path in panel.seed_paths(core, s, t):
        add(path, "seed")
    for label, (path, guide) in (("votes", _votes(t, ids, n)), ("marker", _markers(panel, core))):
        add(path, label, guide)
    if not sources:
        reasons["no_nominations"] += 1
        return rows, diag

    start, stop = getattr(s, "deletion_start", None), getattr(s, "deletion_end", None)
    gap = (int(start), int(stop)) if _integer(start) and _integer(stop) and 0 < start < stop else ()
    k = panel.word
    observed = {core[i:i+k] for i in range(len(core)-k+1)}

    @lru_cache(None)
    def support(p):
        seq = panel.seqs[p]
        return tuple(accumulate((seq[i:i+k] in observed for i in range(len(seq))), initial=0))

    def cost(a, b, x, y):
        # Prefix differences rank paths by observed words inside their donor tracts.
        return support(b)[y] - support(a)[max(0, x-k+1)]

    @lru_cache(None)
    def edges(a, b, slot):
        if slot is not None:
            if not _integer(slot) or not 2 <= slot <= n:
                return ()
            x, y = panel.starts[a][slot-1], panel.starts[b][slot-1]
            return ((x, y),) if y in panel.pair_targets(a, x, b) else ()
        starts = (*panel.starts[a], len(panel.seqs[a]))
        probes = set(gap)
        for left, right in zip(starts, starts[1:]):
            probes.update(left+(right-left)*j//8 for j in range(8))
        def legal(xs):
            return {(x, y) for x in xs if 0 < x < starts[-1] for y in panel.pair_targets(a, x, b)}
        pairs = legal(probes)
        priority = lambda xy: (cost(a, b, *xy), xy)
        for x, _ in nsmallest(6, pairs, key=priority):
            pairs.update(legal(range(x-6, x+7)))
        return sorted(pairs)

    def boundaries(path, js):
        return tuple((panel.starts[a][j-1], panel.starts[b][j-1])
                     for a, b, j in zip(path, path[1:], js))

    @lru_cache(maxsize=96)
    def distance(seq):
        return align(core, seq)["editDistance"]

    def refine(path, slots, ranked):
        if not ranked or None not in slots:
            return ()
        def estimate(seams):
            origins = (0, *(y for _, y in seams))
            ends = (*(x for x, _ in seams), len(panel.seqs[path[-1]]))
            if any(a >= b for a, b in zip(origins, ends)):
                return float("inf")
            template = b"".join(panel.seqs[p][a:b] for p, a, b in zip(path, origins, ends))
            score = distance(template)
            if gap and gap[1] < len(template):
                shorter = template[:gap[0]] + template[gap[1]:]
                score = min(score, distance(shorter) + cfg["gap_open"] + (gap[1]-gap[0])*cfg["gap_extend"])
            return score

        pool = list(ranked)
        if len(path) == 2:
            pairs = edges(*path, None)
            stride = max(1, (len(pairs)+23)//24)
            pool.extend((pair,) for pair in pairs[::stride])
        best = min(pool, key=estimate)
        for i in [j for j, slot in enumerate(slots) if slot is None][:6]:
            a, b = path[i:i+2]
            x, y = best[i]
            xs = {x+d for d in (-8, -4, -2, -1, 1, 2, 4, 8)}
            origins = (0, *(v for _, v in best))
            prefix = sum(u-o for (u, _), o in zip(best[:i], origins))
            xs.update(origins[i]+g-prefix for g in gap)
            pool = [best]
            for u in sorted(xs):
                if not origins[i] < u < len(panel.seqs[a]):
                    continue
                targets = panel.pair_targets(a, u, b)
                for v in nsmallest(2, targets, key=lambda v: abs((v-y)-(u-x))):
                    pool.append(best[:i]+((u, v),)+best[i+1:])
            best = min(pool, key=estimate)
        return (best,)

    for path, labels in sources.items():
        report = dict(parents=[panel.names[p] for p in path], sources=labels,
                      tried=0, feasible=0, best=None)
        reports.append(report)
        count = len(path)-1
        slots = (None,)*count
        cuts = {}
        if path == structure:
            given = tuple(_items(getattr(s, "switch_slots", None)))
            if not given and count == 1:
                given = (getattr(s, "switch_slot", None),)
            if given and (len(given) != count or any(
                    j is not None and not (_integer(j) and 2 <= j <= n) for j in given)):
                reasons["invalid_slots"] += 1
            else:
                slots = given or slots
            spans = _items(getattr(s, "switch_core_ranges", None)) or (getattr(s, "switch_core_range", ()),)
            spans = [tuple(map(int, v)) for v in spans if len(_items(v)) == 2 and all(_integer(x) for x in v)]
            hint = SimpleNamespace(switch_slots=slots, switch_core_ranges=spans)
            cuts.update(dict.fromkeys(_hint_cuts(panel, core, path, hint)))
            if count <= 2 and n <= 15:
                for js in combinations(range(2, n+1), count):
                    if all(j is None or j == v for j, v in zip(slots, js)):
                        cuts[boundaries(path, js)] = None
        for js in sorted(guides[path]):
            if all(j is None or j == v for j, v in zip(slots, js)):
                cuts[boundaries(path, js)] = None
        ranked = _ranked(path, slots, edges, cost, reasons)
        cuts.update(dict.fromkeys(ranked))
        cuts.update(dict.fromkeys(refine(path, slots, ranked)))
        accepted = []
        for seams in cuts:
            origins = (0, *(y for _, y in seams))
            if any(left >= x or y not in panel.pair_targets(a, x, b)
                   for left, (x, y), a, b in zip(origins, seams, path, path[1:])):
                reasons["illegal_cut"] += 1
                continue
            for loss in (((), gap) if gap else ((),)):
                report["tried"] += 1
                row = _aligned_hint(panel, core, weights, cfg, path, seams, loss, lo, strand, size)
                if row is None:
                    reasons["alignment_rejected"] += 1
                    continue
                report["feasible"] += 1
                score = float(row["score"])
                if report["best"] is None or score < report["best"]:
                    report["best"] = score
                if row not in accepted:
                    accepted.append(row)
        rows.extend(accepted)
        if not report["tried"]:
            reasons["no_legal_cuts"] += 1
        elif not accepted:
            reasons["no_feasible_alignment"] += 1
    return rows, diag
