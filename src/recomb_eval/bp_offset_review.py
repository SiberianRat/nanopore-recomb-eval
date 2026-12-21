"""Optional offset review for oriented FASTQ reads. Coordinates are interbase."""

from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate
from math import isfinite, log
from statistics import median

import edlib

from .bp_cut_hmm import score_single_parent_hmm
from .bp_pipeline_v3 import default_phred_profile_v3


def _ed(a, b, mode="NW", k=-1):
    return edlib.align(a, b, mode=mode, k=k)["editDistance"]


def _common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                min(len(a), len(b)))


def _span(p, q, left, right):
    back = _common(p[:left][::-1], q[:right][::-1])
    ahead = _common(p[left:], q[right:])
    return [left - back, left + ahead, right - back, right + ahead]


def _geometry(a, b, left, right):
    slot = bisect_right(a, left) - 1
    if slot < 0 or slot + 1 >= min(len(a), len(b)):
        return False
    if not (a[slot] < left < a[slot + 1] and b[slot] < right < b[slot + 1]):
        return False
    delta = (left - a[slot]) - (right - b[slot])
    return 0 < abs(delta) <= 80 and a[slot + 1] - left != b[slot + 1] - right


def _exact_pairs(template, parents, bounds):
    rev = template[::-1]
    prefixes = {p: _common(template, s) for p, s in parents.items()}
    suffixes = {p: _common(rev, s[::-1]) for p, s in parents.items()}
    for p, prefix in prefixes.items():
        for q, suffix in suffixes.items():
            lo = max(16, len(template) - suffix)
            hi = min(prefix, len(template) - 16)
            if p == q or lo > hi:
                continue
            shift = len(parents[q]) - len(template)
            a, b = bounds[p], bounds[q]
            for slot in range(min(len(a), len(b)) - 1):
                # An exact shared junction can use different native coordinates.
                if slot and lo <= a[slot] <= hi and a[slot] + shift == b[slot]:
                    yield p, q
                    break
                # Intersect compatible cuts with the open slot on both parents.
                first = max(lo, a[slot] + 1, b[slot] + 1 - shift)
                last = min(hi, a[slot + 1] - 1, b[slot + 1] - 1 - shift)
                if first > last:
                    continue
                right = first + shift
                # Each offset difference is constant over this intersection.
                straight = (first - a[slot] == right - b[slot]
                            or a[slot + 1] - first == b[slot + 1] - right)
                if straight or _geometry(a, b, first, right):
                    yield p, q
                    break


def resolve(seq: bytes, qual: bytes, refs: dict[str, tuple[bytes, ...]],
            raw: dict, base: dict) -> dict:
    out = dict(base, ranges=raw.get("ranges", []), offset_status="invalid_input")
    if raw.get("scope_flags"):
        return dict(out, offset_status="scope_flags")
    old = raw.get("best_ed")
    old_ll = (raw.get("best_score")
              if raw.get("score_units", "relative log likelihood") == "relative log likelihood"
              else None)
    if (not isinstance(seq, bytes) or not isinstance(qual, bytes)
            or len(seq) != len(qual) or not seq or not refs
            or not isinstance(old, int) or isinstance(old, bool) or old < 0
            or (old_ll is not None and
                (not isinstance(old_ll, (int, float)) or not isfinite(old_ll)))
            or any(not isinstance(name, str) or not parts
                   or not isinstance(parts, (list, tuple))
                   or any(not isinstance(s, bytes) or not s for s in parts)
                   for name, parts in refs.items())):
        return out
    n = len(seq)
    if min(qual) < 33 or max(qual) > 126:
        return out
    if n < 48 or median(qual) < 43 or old < 2 or len(refs) < 2:
        return dict(out, offset_status="prefilter")
    parents = {p: b"".join(refs[p]) for p in sorted(refs)}
    reverse = {p: s[::-1] for p, s in parents.items()}
    bounds = {p: tuple(accumulate(map(len, slots), initial=0))
              for p, slots in refs.items()}
    pair = base.get("parents") or []
    rev = seq[::-1]

    def donors(read, panel, side):
        chosen = []
        for width, count in ((min(170, n // 3), 2), (min(80, n // 3), 1)):
            ranked = sorted(panel, key=lambda p: (_ed(read[:width], panel[p], "SHW"), p))
            chosen.extend(ranked[:count])
        if len(pair) == 2 and pair[side] in panel:
            chosen.append(pair[side])
        return list(dict.fromkeys(chosen))

    lefts, rights = donors(seq, parents, 0), donors(rev, reverse, 1)
    pairs = [(p, q) for p in lefts for q in rights if p != q]
    budget = min(old - 2, int(n * 0.12))
    full = {p: _ed(seq, s) for p, s in parents.items()}
    budget = min(budget, min(full.values()) - 6)
    if budget < 0 or not pairs:
        return dict(out, offset_status="insufficient_gain")

    @lru_cache(None)
    def arm(p, j, right):
        query, target = (rev[:n-j], reverse[p]) if right else (seq[:j], parents[p])
        result = edlib.align(query, target, mode="SHW", task="locations")
        return result["editDistance"], tuple(end + 1 for _, end in result["locations"])

    def cost(j, p, q):
        return arm(p, j, False)[0] + arm(q, j, True)[0]

    grid = sorted(set(range(18, n - 17, 12)) | {n - 18})
    ranked = sorted(grid, key=lambda j: (min(cost(j, *pq) for pq in pairs), j))
    centers = []
    for j in ranked:
        if all(abs(j - c) > 18 for c in centers):
            centers.append(j)
            if len(centers) == 3:
                break
    centers.append(min(grid, key=lambda j: cost(j, *pairs[0])))
    cuts = set(grid)
    for j in centers:
        cuts.update(range(max(18, j - 18), min(n - 18, j + 18) + 1))

    splits = sorted((cost(j, p, q), j, p, q) for j in cuts for p, q in pairs)
    best_split = splits[0][0]
    pool = {}
    for score, j, p, q in splits:
        if score > min(best_split + 3, budget + 2):
            break
        for x in arm(p, j, False)[1]:
            for end in arm(q, j, True)[1]:
                y = len(parents[q]) - end
                steps = (-1, 0, 1) if score == best_split else (0,)
                for dx in steps:
                    for dy in steps:
                        l, r = x + dx, y + dy
                        if min(l, len(parents[q]) - r) < 16:
                            continue
                        if not _geometry(bounds[p], bounds[q], l, r):
                            continue
                        t = parents[p][:l] + parents[q][r:]
                        priority = (score + abs(dx) + abs(dy), score, p, q, l, r)
                        if t not in pool or priority < pool[t]:
                            pool[t] = priority
                        if len(pool) > 512:
                            return dict(out, offset_status="candidate_limit")
    if not pool:
        return dict(out, offset_status="no_offset")

    ranked_templates = []
    for t, priority in pool.items():
        ed = _ed(seq, t, k=budget + 2)
        if ed >= 0:
            ranked_templates.append((ed, priority, t))
    ranked_templates.sort()
    if not ranked_templates or ranked_templates[0][0] > budget:
        return dict(out, offset_status="insufficient_gain")
    threshold = ranked_templates[0][0] + 2
    retained = [entry for entry in ranked_templates if entry[0] <= threshold]
    if len(retained) > 48:
        return dict(out, offset_status="candidate_limit")
    fits = []
    profile = default_phred_profile_v3()
    for ed, _, t in retained:
        drift = max(12, abs(n - len(t)) + 8, min(36, ed + 4))
        ll, z = score_single_parent_hmm(seq, qual, t, profile, drift=drift)
        if not (isfinite(ll) and isfinite(z)) or ll <= -1e8:
            return dict(out, offset_status="unusable_fit")
        fits.append((ll, ed, t, z))
    fits.sort(key=lambda f: (-f[0], f[1], pool[f[2]], f[2]))
    ll, ed, _, z = fits[0]
    if ed > budget:
        return dict(out, offset_status="insufficient_gain")
    if z > 6:
        return dict(out, offset_status="poor_fit")
    if old_ll is not None and ll - old_ll < log(20):
        return dict(out, offset_status="baseline_competitive")
    credible = [f for f in fits if ll - f[0] <= log(20)]
    spans, alternatives = [], set()
    for _, _, t, _ in credible:
        _, _, p, q, l, r = pool[t]
        alternatives.update(_exact_pairs(t, parents, bounds))
        for s in parents.values():
            if _ed(t, s, k=1) >= 0:
                return dict(out, offset_status="single_rival")
            if len(t) <= len(s) and _common(t, s) + _common(t[::-1], s[::-1]) >= len(t):
                return dict(out, offset_status="deletion_rival")
        for x, y in zip(bounds[p][1:-1], bounds[q][1:-1]):
            junction = parents[p][:x] + parents[q][y:]
            if abs(len(junction) - len(t)) <= 1 and _ed(t, junction, k=1) >= 0:
                return dict(out, offset_status="junction_rival")
        span = _span(parents[p], parents[q], l, r)
        if span not in spans:
            spans.append(span)
    if len(alternatives) != 1:
        return dict(out, offset_status="alternative_donors",
                    offset_candidates=[list(pq) for pq in sorted(alternatives)])
    p, q = next(iter(alternatives))

    # Independent optimal arm endpoints lower-bound the cost of a deletion.
    # A prefix of either query arm also lower-bounds that arm's SHW cost.
    k = max(f[1] for f in credible) + 5

    def bounded_arm(read, length, target, limit):
        if length == 0:
            return 0
        distance = _ed(read[:length], target, "SHW", limit)
        return distance if distance >= 0 else limit + 1

    width = min(64, n)
    for name in sorted(parents, key=lambda a: (full[a], a)):
        s, rs = parents[name], reverse[name]
        left_probe = bounded_arm(seq, width, s, k)
        right_probe = bounded_arm(rev, width, rs, k)
        interior_excluded = left_probe + right_probe > k
        for j in range(n + 1):
            tail = n - j
            if j >= width and tail >= width and interior_excluded:
                continue
            left = left_probe if j >= width else 0
            right = right_probe if tail >= width else 0
            if left + right > k:
                continue
            # Short arms are their own probes. Use their exact score again
            # below. Empty terminal arms have zero cost.
            if j < width and j <= tail:
                left = bounded_arm(seq, j, s, k - right)
            if tail < width and left + right <= k:
                right = bounded_arm(rev, tail, rs, k - left)
            if j < width and j > tail and left + right <= k:
                left = bounded_arm(seq, j, s, k - right)
            if left + right > k:
                continue
            if j <= tail:
                if j > width:
                    left = bounded_arm(seq, j, s, k - right)
                if left + right <= k and tail > width:
                    right = bounded_arm(rev, tail, rs, k - left)
            else:
                if tail > width:
                    right = bounded_arm(rev, tail, rs, k - left)
                if left + right <= k and j > width:
                    left = bounded_arm(seq, j, s, k - right)
            if left + right <= k:
                return dict(out, offset_status="gapped_single_rival")

    def internal(span):
        a, b, c, d = span
        return (_geometry(bounds[p], bounds[q], a, c)
                and _geometry(bounds[p], bounds[q], b, d)
                and bisect_right(bounds[p], a) == bisect_right(bounds[p], b))

    a, b, c, _ = spans[0]
    step = (b - a) // 2
    call = "internal" if all(map(internal, spans)) else "ambiguous"
    possible = ["internal", "offset_switch"]
    if call == "ambiguous":
        possible.append("boundary_uncertain")
    evidence = dict(ed=ed, split_ed=best_split, ll=ll, gof_z=z,
                    credible_templates=len(credible), best_single_ed=min(full.values()))
    return dict(out, source="cross", call=call, possible=possible,
                cross_placements=len(spans), offset_evidence=evidence,
                parents=[p, q], ranges=spans, offset_status="accepted",
                offset_point=[a + step, c + step], offset_gain=old - ed,
                reasons=[], alternatives=[], variant_candidate=False,
                molecular_origin="unresolved")
