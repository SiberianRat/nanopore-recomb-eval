"""Ordered donor evidence from localized fragment alignments."""

from collections import Counter, deque
from dataclasses import dataclass, replace
from itertools import groupby
from math import ceil

from .io_preprocess import revcomp
from .params import resolve_params


_CAP = 10
_SWITCH = 2
_EDGE = 8


def _fits_losses(reference, query, budget):
    """NW edit budget with up to two contiguous reference deletions at zero cost."""
    n = len(reference)
    prev = [list(range(n + 1)), [0] * (n + 1), [0] * (n + 1)]
    for i, base in enumerate(query, 1):
        rows = []
        for k, above in enumerate(prev):
            row = [i]
            cheapest = i
            for j, ref_base in enumerate(reference, 1):
                cost = min(above[j] + 1, row[-1] + 1,
                           above[j - 1] + (base != ref_base))
                if k:
                    cheapest = min(cheapest, rows[k - 1][j - 1])
                    cost = min(cost, cheapest)
                row.append(cost)
            rows.append(row)
        prev = rows
    return prev[-1][-1] <= budget


def _hole(reference, query, rate, boundary, align):
    loss = max(0, len(reference) - len(query))
    budget = boundary + ceil(rate * min(len(reference), len(query)))
    d = (align(query, reference, mode="NW")["editDistance"]
         if reference and query else max(len(reference), len(query)))
    ok = 0 <= d <= loss + budget
    if ok and d > budget and query:
        ok = _fits_losses(reference, query, budget)
    return {"reference_bp": len(reference), "read_bp": len(query), "loss": loss,
            "d": d, "budget": budget, "ok": ok}


@dataclass
class _Vote:
    slot: int
    parent: str
    lo: int
    hi: int
    d: int
    second: int
    allele: bytes
    distances: dict

    def regret(self, parent, cap=_CAP):
        return 0 if parent == self.parent else min(cap, self.distances[parent] - self.d)

    def public(self):
        return {k: getattr(self, k) for k in ("slot", "parent", "lo", "hi", "d", "second")}


def _coordinates(parent):
    seq, frags = parent.full_seq, parent.fragments
    coords = parent.split_coords
    if (len(coords) == len(frags)
            and all(0 <= s < e <= len(seq) and seq[s:e] == frag
                    for (s, e), frag in zip(coords, frags))
            and all(a[1] <= b[0] for a, b in zip(coords, coords[1:]))):
        return coords
    found = []
    cursor = 0
    for frag in frags:
        start = seq.find(frag, cursor)
        if start < 0 or not frag:
            return ()
        cursor = start + len(frag)
        found.append((start, cursor))
    return found


def _coverage(chain, parent, oriented, lo, hi, result, align):
    coords = _coordinates(parent)
    if len(chain) < 7 or not coords:
        return False
    rate = sum(v.d for v in chain) / sum(len(v.allele) for v in chain)
    boundary = max(2, ceil(sum(v.d for v in chain) / (2 * len(chain))))
    holes = []
    result.update(holes=holes, anchor_edit_rate=rate)
    first, last = chain[0], chain[-1]
    left = coords[first.slot - 1][0]
    right = coords[last.slot - 1][1]
    # Include native flanks only as far as the assessed read extends.
    start = max(0, min(coords[0][0], left - (first.lo - lo)))
    end = min(len(parent.full_seq), max(coords[-1][1], right + hi - last.hi))
    spans = [(0, first.slot, start, left, lo, first.lo)]
    for a, b in zip(chain, chain[1:]):
        spans.append((a.slot, b.slot, coords[a.slot - 1][1],
                      coords[b.slot - 1][0], a.hi, b.lo))
    spans.append((last.slot, len(coords) + 1, right, end, last.hi, hi))
    for a, b, rl, rh, ql, qh in spans:
        hole = _hole(parent.full_seq[rl:rh], oriented[ql:qh],
                     rate, boundary, align)
        holes.append(dict(left_slot=a, right_slot=b, **hole))
    missing = all(h["loss"] > h["budget"] for h in (holes[0], holes[-1]))
    result["missing_both_ends"] = missing
    return not missing and all(h["ok"] for h in holes)


def _confirm_coverage(chain, edges, parent, oriented, lo, hi, result, align):
    pending = deque([frozenset()])
    seen = set(pending)
    while pending:
        excluded = pending.popleft()
        anchors = [v for v in chain if v.slot not in excluded]
        trial = {} if excluded else result
        if _coverage(anchors, parent, oriented, lo, hi, trial, align):
            if excluded:
                result.update(trial)
                result["votes"] = [v.public() for v in anchors]
                result["coverage_excluded_slots"] = sorted(excluded)
            return True
        if len(anchors) <= 7 or trial.get("missing_both_ends"):
            continue
        hole = next((h for h in trial.get("holes", ()) if not h["ok"]), None)
        if hole is None:
            continue
        for slot in (hole["left_slot"], hole["right_slot"]):
            choice = excluded | {slot}
            if slot in edges and choice not in seen:
                seen.add(choice)
                pending.append(choice)
    return False


def _strong(d, second, span, size, pf=None):
    pf = pf if pf is not None else resolve_params(None).path_fusion
    ed_frac = size // 4 if pf.slot_max_ed_frac == 0.25 else int(size * pf.slot_max_ed_frac)
    min_span = (3 * size + 3) // 4 if pf.slot_min_span_frac == 0.75 else ceil(pf.slot_min_span_frac * size)
    return (
        0 <= d <= min(pf.slot_max_ed, max(2, ed_frac))
        and second - d >= pf.slot_min_margin
        and span >= max(1, min_span)
    )


def _locate(slot, alleles, core, offset, align, repeated, pf=None):
    pf = pf if pf is not None else resolve_params(None).path_fusion
    if len(alleles) < 2 or not all(alleles.values()):
        return None
    matches = {a: align(a, core, mode="HW", task="locations")
               for a in set(alleles.values())}
    distances = {p: matches[a]["editDistance"] for p, a in alleles.items()}
    parent, runner = sorted(distances, key=distances.get)[:2]
    allele = alleles[parent]
    d, second = distances[parent], distances[runner]
    if second - d < pf.slot_min_margin or d > pf.slot_max_ed:
        return None
    locations = matches[allele]["locations"]
    if not locations:
        return None
    lo, last = min(locations, key=lambda x: (abs(x[1] - x[0] + 1 - len(allele)), x))
    slack = min(4, max(1, len(allele) // 8))
    if any(abs(start - lo) > slack or abs(end - last) > slack
           for start, end in locations):
        spans = [(s, e) for s, e in locations
                 if s >= 0 and _strong(d, second, e + 1 - s, len(allele), pf)]
        if spans and min(e for s, e in spans) < max(s for s, e in spans):
            repeated.append(slot)
        return None
    span = last + 1 - lo
    if lo < 0 or not _strong(d, second, span, len(allele), pf):
        return None
    return _Vote(slot, parent, offset + lo, offset + last + 1, d, second,
                 allele, distances)


def _ordered(a, b, edge=_EDGE):
    overlap = a.hi - b.lo
    limit = min(edge, (a.hi - a.lo) // 3, (b.hi - b.lo) // 3)
    return a.lo < b.lo and a.hi < b.hi and overlap <= limit


def _overlaps(a, b):
    return a.lo < b.hi and b.lo < a.hi


def _placement(v, votes, kept, edge=_EDGE):
    large = False
    overhang = False
    for other in votes:
        if other is v:
            continue
        a, b = (other, v) if other.slot < v.slot else (v, other)
        if _ordered(a, b, edge):
            continue
        if not _overlaps(a, b):
            return "conflict"
        starts, ends = b.lo - a.lo, b.hi - a.hi
        if min(starts, ends) <= 0:
            weak = v.d > 0 or v.second - v.d < 5
            if (overhang or other.slot not in kept or b.slot != a.slot + 1
                    or min(starts, ends) < -min(edge, max(2, v.d))
                    or starts + ends <= edge or not weak):
                return "conflict"
            overhang = True
        large = True
    return "boundary" if large else "minor"


def _chain(votes, oriented, align, pf=None):
    """Best chain ending at each slot. Left trimming preserves its right endpoint."""
    pf = pf if pf is not None else resolve_params(None).path_fusion
    cap = pf.slot_cap
    edge = pf.slot_edge_overlap
    paths = []
    for vote in votes:
        weight = min(cap, vote.second - vote.d)
        best = (weight, [vote])
        trims = {0: vote}
        for score, path in paths:
            overlap = max(0, path[-1].hi - vote.lo)
            if not _ordered(path[-1], vote, edge):
                continue
            if overlap not in trims:
                start = vote.lo + overlap
                d = align(vote.allele, oriented[start:vote.hi],
                          mode="NW", task="distance")["editDistance"]
                trims[overlap] = replace(vote, lo=start, d=d)
            item = trims[overlap]
            if not _strong(item.d, item.second, item.hi - item.lo, len(item.allele), pf):
                continue
            candidate = score + min(cap, item.second - item.d)
            if (candidate, len(path) + 1) > (best[0], len(best[1])):
                best = (candidate, path + [item])
        paths.append(best)
    return max(paths, key=lambda x: (x[0], len(x[1])), default=(0, []))[1]


def _path_costs(votes, ids, switch=_SWITCH, cap=_CAP):
    previous = dict.fromkeys(ids, 0)
    rows = []
    for v in votes:
        change = min(previous.values()) + switch
        previous = {p: min(previous[p], change) + v.regret(p, cap)
                    for p in ids}
        rows.append(previous)
    return rows


def _singleton_ok(v, rivals, dropped, oriented, align, pf=None):
    lo, hi = v.lo, v.hi
    for other in dropped:
        if other.parent == v.parent or not _overlaps(v, other):
            continue
        if other.slot < v.slot:
            lo = max(lo, other.hi)
        else:
            hi = min(hi, other.lo)
    if hi <= lo:
        return False
    d = v.d
    if (lo, hi) != (v.lo, v.hi):
        d = align(v.allele, oriented[lo:hi], mode="NW")["editDistance"]
    return (_strong(d, v.second, hi - lo, len(v.allele), pf)
            and v.second - d >= 5 and all(v.distances[p] - d >= 6 for p in rivals))


def _assess_model(chain, constructs, oriented, lo, hi, result, align, dropped, edges, pf=None):
    pf = pf if pf is not None else resolve_params(None).path_fusion
    cap = pf.slot_cap
    switch = pf.slot_switch_penalty
    ids = tuple(constructs)
    counts = Counter(v.parent for v in chain)
    costs = {p: sum(v.regret(p, cap) for v in chain) for p in ids}
    best = min(ids, key=costs.get)
    result.update(best_single=best, best_single_cost=costs[best], gain=0)
    if len(counts) == 1:
        if any(v.parent != best for v in dropped):
            result["reason"] = "contrary_overlap_vote"
        elif _confirm_coverage(chain, edges, constructs[best], oriented, lo, hi, result, align):
            result.update(state="single", parents=[best], reason="concordant_core")
        else:
            result["reason"] = "insufficient_core_coverage"
        return

    weak = set()
    for v in chain:
        if counts[v.parent] == 1:
            rivals = (set(counts) | {best}) - {v.parent}
            if not _singleton_ok(v, rivals, dropped, oriented, align, pf):
                weak.add(v.parent)
    replicated = sum(n >= 2 for n in counts.values())
    if weak and replicated < 2:
        result["reason"] = "weak_singleton_donor"
        return
    retained = [v for v in chain if v.parent not in weak]
    if weak:
        costs = {p: sum(v.regret(p, cap) for v in retained) for p in ids}
        best = min(ids, key=costs.get)
    forward = _path_costs(retained, ids, switch=switch, cap=cap)
    optimum = min(forward[-1].values())
    gain = costs[best] - optimum
    result.update(best_single=best, best_single_cost=costs[best], gain=gain)
    if gain < 2:
        result["reason"] = "weak_switch_gain"
        return
    backward = _path_costs(reversed(retained), ids, switch=switch, cap=cap)
    stable = []
    unstable = {v.slot for v in chain if v.parent in weak}
    for v, prefix, suffix in zip(retained, forward, reversed(backward)):
        possible = [p for p in ids
                    if prefix[p] + suffix[p] - v.regret(p, cap) == optimum]
        if possible == [v.parent]:
            stable.append(v.parent)
        else:
            unstable.add(v.slot)
    result["unstable_slots"] = sorted(unstable)
    if unstable and replicated < 2:
        result["reason"] = "competing_donor_path"
        return
    parents = [p for p, _ in groupby(stable)]
    result["votes"] = [v.public() for v in chain if v.slot not in unstable]
    result.update(state="switch", parents=parents if len(parents) >= 2 else [],
                  reason="ambiguous_donor_path" if unstable else "ordered_donor_support")


class SlotChain:
    def __init__(self, refs, params=None):
        self._constructs = refs.constructs
        self.params = resolve_params(params)

    def assess(self, read, strand, lo, hi):
        pf = self.params.path_fusion
        result = {
            "state": "unknown", "parents": [], "votes": [], "reason": "invalid_extent",
            "best_single": None, "best_single_cost": None, "gain": None,
            "omitted_slots": [], "conflicting_slots": [],
            "minor_overlap_slots": [], "repeated_slots": [], "unstable_slots": [],
            "boundary_overlap_slots": [], "coverage_excluded_slots": [],
        }
        seq = read.sequence
        if (strand not in ("+", "-") or type(lo) is not int
                or type(hi) is not int or not 0 <= lo < hi <= len(seq)):
            return result
        ids = [c.construct_id for c in self._constructs]
        if len(ids) < 2 or len(ids) != len(set(ids)):
            result["reason"] = "insufficient_distinct_donors"
            return result
        import edlib

        oriented = seq if strand == "+" else revcomp(seq)
        core = oriented[lo:hi]
        votes = []
        omitted = []
        repeated = []
        for slot, column in enumerate(zip(*(c.fragments for c in self._constructs)), 1):
            alleles = dict(zip(ids, column))
            v = _locate(slot, alleles, core, lo, edlib.align, repeated, pf)
            if v is None:
                omitted.append(slot)
            else:
                votes.append(v)
        chain = _chain(votes, oriented, edlib.align, pf)
        kept = {v.slot for v in chain}
        dropped = [v for v in votes if v.slot not in kept]
        conflicts = []
        minor = []
        boundary = []
        for v in dropped:
            placement = _placement(v, votes, kept, pf.slot_edge_overlap)
            if placement == "minor":
                minor.append(v.slot)
            elif placement == "boundary":
                boundary.append(v.slot)
            else:
                conflicts.append(v.slot)
        result.update(votes=[v.public() for v in chain], omitted_slots=omitted,
                      conflicting_slots=conflicts, minor_overlap_slots=minor,
                      boundary_overlap_slots=boundary, repeated_slots=repeated)
        if conflicts:
            result["reason"] = "conflicting_slot_order"
        elif repeated:
            result["reason"] = "repeated_slot_placement"
        elif len(chain) < 5:
            result["reason"] = "too_few_votes"
        else:
            constructs = {c.construct_id: c for c in self._constructs}
            edges = {v.slot for v in votes if v.slot in kept
                     and any(w.slot != v.slot and _overlaps(v, w) for w in votes)}
            _assess_model(chain, constructs, oriented, lo, hi, result,
                          edlib.align, dropped, edges, pf)
        return result
