"""Bounded post-sequencing review of ranked switch hypotheses."""

from bisect import bisect_right
from copy import deepcopy
from itertools import accumulate
from math import log
from statistics import median

from . import bp_burst as burst
from .bp_cut_hmm import score_single_parent_hmm
from .bp_joint_arms import _native_soft, _search, _soft_markers
from .bp_offset_review import _common, _ed, _span
from .bp_terminal import _candidates, _sites


class _Incomplete(Exception):
    pass


def _require(condition, reason):
    if not condition:
        raise _Incomplete(reason)


def _groups(left, right, ranges):
    """Also collect internal templates when terminal geometry is inapplicable."""
    _require(isinstance(ranges, (list, tuple)) and ranges, "missing_ranges")
    _require(len(ranges) <= 48, "range_budget")
    total = 0
    for span in ranges:
        _require(isinstance(span, (tuple, list)) and len(span) == 4
                 and all(type(n) is int for n in span), "invalid_range")
        a, b, c, d = span
        _require(0 <= a <= b <= len(left) and 0 <= c <= d <= len(right)
                 and b - a == d - c, "invalid_range")
        total += b - a + 1
    _require(total <= 512, "cut_budget")
    geometry = _candidates(left, right, ranges)
    if not isinstance(geometry, dict):
        end, _, groups = geometry
        return end, groups
    _require(geometry.get("reason") in ("outside_end_windows", "both_ends"),
             geometry.get("reason", "invalid_geometry"))
    groups = {}
    for a, b, c, _ in ranges:
        for x in range(a, b + 1):
            y = c + x - a
            groups.setdefault(left[:x] + right[y:], set()).add((x, y))
            _require(len(groups) <= 32, "template_budget")
    return None, groups


def _aliases(template, panel, reverse):
    """For fixed right parent y = x + len(right) - len(template)."""
    size = len(template)
    rev = template[::-1]
    heads = []
    tails = []
    for name, ref in panel.items():
        head = min(size - 1, _common(template, ref))
        tail = min(size - 1, _common(rev, reverse[name]))
        if head > 0:
            heads.append((name, head))
        if tail > 0:
            tails.append((size - tail, name))
    tails.sort()
    paths = []
    for left, hi in sorted(heads):
        for lo, right in tails:
            if lo > hi:
                break
            shift = len(panel[right]) - size
            paths.append(dict(parents=[left, right],
                              range=[lo, hi, lo + shift, hi + shift]))
            _require(len(paths) <= 128, "alias_output_budget")
    return paths


def _unique(paths, pair):
    return (len(pair) == 2 and pair[0] != pair[1] and len(paths) == 1
            and paths[0]["parents"] == list(pair))


def _fit(seq, qual, template, profile, cost, raw=False):
    floor, cap = (8, 32) if raw else (12, 40)
    drift = max(floor, abs(len(seq) - len(template)) + 8, min(cap, cost + 4))
    _require(drift <= 96, "drift_budget")
    ll, z = score_single_parent_hmm(seq, qual, template, profile, drift=drift)
    _require(burst._number(ll) and ll > -1e8 and burst._number(z), "invalid_fit")
    return float(ll)


def _representative(points):
    mid = min(points)[0] + max(points)[0]
    return min(points, key=lambda pt: (abs(2 * pt[0] - mid), pt))


def _rank(groups, seq, qual, profile):
    rows = []
    for t in groups:
        cost = _ed(seq, t)
        rows.append((_fit(seq, qual, t, profile, cost), cost, t))
    return sorted(rows, key=lambda row: (-row[0], row[1], row[2]))


def _near(seq, qual, panel, reverse, pair, end, winner, profile, points):
    ll, ed, template = winner
    x, y = _representative(points)
    left, right = (panel[n] for n in pair)
    short = x if end == "5p" else len(right) - y
    seen = set()
    best = None
    competitive = {}
    path_count = 0
    tested = 0
    # Outside the variable junction region the donor must match the winner
    # within one edit. Allow a one-base length shift at that region's edge.
    fixed = max(0, short - 3)
    outer = template if end == "5p" else template[::-1]
    for name, ref in panel.items():
        donor = ref if end == "5p" else reverse[name]
        if fixed and all(_ed(donor[:fixed], outer[:k], k=1) not in (0, 1)
                         for k in (fixed - 1, fixed, fixed + 1)):
            continue
        for u in range(max(1, short - 3), min(len(ref), short + 3) + 1):
            for delta in range(-3, 4):
                if end == "5p":
                    v = y + delta
                    if not 0 <= v < len(right):
                        continue
                    t = ref[:u] + right[v:]
                else:
                    v = x + delta
                    if not 1 <= v <= len(left):
                        continue
                    t = left[:v] + ref[len(ref) - u:]
                if abs(len(t) - len(template)) > 1 or t in seen:
                    continue
                seen.add(t)
                _require(len(seen) <= 768, "neighbor_budget")
                if _ed(t, template, k=1) != 1:
                    continue
                cost = _ed(seq, t, k=ed + 1)
                if not 0 <= cost <= ed + 1:
                    continue
                paths = _aliases(t, panel, reverse)
                if len(paths) < 2:
                    continue
                tested += 1
                _require(tested <= 48, "neighbor_hmm_budget")
                score = _fit(seq, qual, t, profile, cost)
                row = dict(paths=paths, ed=cost, ll=score, ll_delta=score - ll)
                if best is None or score > best["ll"]:
                    best = row
                if row["ll_delta"] < -log(1000):
                    continue
                key = tuple(sorted((tuple(p["parents"]), tuple(p["range"])) for p in paths))
                if key not in competitive:
                    path_count += len(paths)
                    _require(path_count <= 256, "neighbor_path_budget")
                    competitive[key] = row
                elif score > competitive[key]["ll"]:
                    competitive[key] = row
    alternatives = sorted(competitive.values(), key=lambda r: (-r["ll"], r["ed"]))
    return dict(tested=tested, best=best, alternatives=alternatives,
                sensitive=bool(alternatives))


def _junction(final):
    return any(v == "J" or "junction" in str(v).lower()
               for v in [final.get("call"), *(final.get("possible") or [])])


def _covered(lo, hi, intervals):
    for a, b in sorted(intervals):
        if a > lo:
            break
        lo = max(lo, b + 1)
        if lo > hi:
            return True
    return False


def _safe_span(span, original, ranges):
    a, b, c, d = span
    return (b - a <= original[1] - original[0]
            and _covered(a, b, [(r[0], r[1]) for r in ranges])
            and _covered(c, d, [(r[2], r[3]) for r in ranges]))


def _fragment(boundaries, lo, hi):
    # Touching or crossing a fragment boundary disqualifies a move.
    index = bisect_right(boundaries, lo)
    if lo in boundaries or (index < len(boundaries) and boundaries[index] <= hi):
        return None
    return index


def _replacement_ok(span, old_points, ranges):
    a, b, c, d = span
    if b - a != d - c or b - a + 1 > len(old_points):
        return False
    if len(ranges) == 1 and len(old_points) == ranges[0][1] - ranges[0][0] + 1:
        return True
    # With retained placements, each projection stays inside the old union.
    # This bounds both union cardinality and envelope and preserves old gaps.
    return _safe_span(span, [0, len(old_points)-1], ranges)


def _translation_ok(span, old_points, retained):
    a, b, c, d = span
    width = b - a + 1
    if not 0 < width <= len(old_points) or d - c + 1 != width:
        return False
    before = retained | old_points
    after = retained | {(a + i, c + i) for i in range(width)}
    if len(after) > len(before):
        return False
    for axis in (0, 1):
        previous = {pt[axis] for pt in before}
        proposed = {pt[axis] for pt in after}
        lo, hi = min(previous), max(previous)
        if len(proposed) > len(previous) or max(proposed) - min(proposed) > hi - lo:
            return False
        # An exterior translation is admissible. Adding even one formerly
        # absent interior coordinate would fill part of a gap.
        if any(lo < value < hi for value in proposed - previous):
            return False
    return True


def _small_cuts(left, right, points):
    for x, y in sorted(points):
        for u in range(max(1, x - 3), min(len(left), x + 3) + 1):
            for v in range(max(0, y - 3), min(len(right) - 1, y + 3) + 1):
                yield left[:u] + right[v:], u, v


def _raw_cuts(seq, panel, pair, major, end, ceiling):
    search_panel = {(n, 0): panel[n] for n in pair}
    hits, null = _search(seq, search_panel, (major, 0), ceiling)
    _require(hits is not None, "raw_search_budget")
    for t, placements in hits.items():
        for p, q, x, y, side in sorted(placements):
            if (p[0], q[0], side) == (*pair, end):
                yield t, x, y, null
                break


def _low_quality(qual, end):
    arm = qual[:75] if end == "5p" else qual[-75:]
    return min(median(arm), sum(arm) / len(arm)) - 33 < 20


def _local(seq, qual, panel, refs, pair, end, groups, ranked, profile, final, aliases,
           metrics):
    ll, ed, old = ranked[0]
    if not _low_quality(qual, end):
        return dict(reason="end_quality")
    if _junction(final) or any(not _unique(aliases[t], pair) for t in groups):
        return dict(reason="junction_or_alias")
    p, q = (panel[n] for n in pair)
    boundaries = [tuple(accumulate(map(len, refs[n][:-1]))) for n in pair]
    original = aliases[old][0]["range"]

    def fragments(span):
        return tuple(_fragment(bounds, span[i], span[i + 1])
                     for bounds, i in zip(boundaries, (0, 2)))

    region = fragments(original)
    if None in region:
        return dict(reason="fragment_boundary")
    ranges = final["ranges"]
    retained = set().union(*(points for t, points in groups.items() if t != old))
    raw = metrics[2] == "raw"
    major = pair[1] if end == "5p" else pair[0]
    old_cost = min(ed, int(metrics[1])) if raw else ed
    old_score = max(ll, metrics[0]) if raw else ll
    small = ((t, u, v, None) for t, u, v in _small_cuts(p, q, groups[old])
             if not raw or abs(len(t) - len(old)) <= 3)
    searches = [("raw_small" if raw else "accepted", small,
                 old_cost + (1 if raw else 2), log(10 if raw else 3))]
    if raw and old_cost >= 3:
        split = _raw_cuts(seq, panel, pair, major, end, int(metrics[1]))
        searches.insert(0, ("raw_split", split, old_cost - 3, log(100)))

    pending = []
    limits = set()
    for method, candidates, ceiling, gain in searches:
        seen = set()
        try:
            for t, u, v, null in candidates:
                if t in groups or t in seen or abs(len(seq) - len(t)) > ceiling:
                    continue
                if len(seen) == 384:
                    limits.add("local_template_budget")
                    break
                seen.add(t)
                cost = _ed(seq, t, k=ceiling)
                if not 0 <= cost <= ceiling:
                    continue
                span = list(_span(p, q, u, v))
                if fragments(span) != region:
                    continue
                covered = _replacement_ok(span, groups[old], ranges)
                if not covered and not _translation_ok(span, groups[old], retained):
                    continue
                # Reserve the original search's opportunity to fit its
                # candidates before spending remaining slots on extensions.
                extension = not covered or method == "raw_small"
                pending.append((extension, cost, t, method, span, null, gain))
        except _Incomplete as exc:
            if not _budget(exc):
                raise
            limits.add(str(exc))

    scores = {}
    best = {}
    reverse = {name: ref[::-1] for name, ref in panel.items()} if raw else {}
    for extension, cost, t, method, span, null, gain in sorted(pending):
        if t not in scores and len(scores) == 48:
            limits.add("local_hmm_budget")
            continue
        try:
            if not _unique(aliases[t], pair):
                continue
            if raw:
                rev = t[::-1]
                if any(_ed(t, ref, k=1) in (0, 1) or
                       _common(t, ref) + _common(rev, reverse[name]) >= min(len(t), len(ref))
                       for name, ref in panel.items()):
                    continue
            if t not in scores:
                scores[t] = _fit(seq, qual, t, profile, cost)
            fit = scores[t]
            if fit < old_score + gain:
                continue
            if raw:
                cut = (span[0] + span[1]) // 2
                null_gain = null - cost if method == "raw_split" else 0
                native = _native_soft(seq, qual, t, panel[major], end, cut, null_gain)
                mapped = _soft_markers(_sites(seq, qual, t, panel[major], cut, end))
                if native["strong_against"] or mapped["strong_against"]:
                    continue
                supported = (native["eligible"] if method == "raw_split"
                             else native["passes"] or mapped["passes"])
                if not supported:
                    continue
            row = (-fit, cost, t, method, span)
            if extension not in best or row < best[extension]:
                best[extension] = row
        except _Incomplete as exc:
            if not _budget(exc):
                raise
            limits.add(str(exc))
    details = dict(tested=len(scores), search_limits=sorted(limits))
    if not best:
        return dict(reason="no_admissible_improvement", **details)
    keep = []
    for a, b, c, d in ranges:
        # A synchronized input interval can encode several sequences.
        start = None
        for u in range(a, b + 2):
            retain = u <= b and p[:u] + q[c + u - a:] != old
            if retain and start is None:
                start = u
            if not retain and start is not None:
                keep.append([start, u - 1, c + start - a, c + u - 1 - a])
                start = None
    def proposal(row):
        neg_fit, cost, _, method, span = row
        return dict(reason="improved", method=method, previous_ll=ll, previous_ed=ed,
                    ll=-neg_fit, ed=cost, previous_ranges=deepcopy(ranges),
                    ranges=[span, *keep], point=[(span[0] + span[1]) // 2,
                                                 (span[2] + span[3]) // 2], **details)

    winner = min(best.values())
    move = proposal(winner)
    # If a newly admitted winner fails the independent post-review, the
    # previous search's winner still gets its original verification.
    if False in best and best[False][2] != winner[2]:
        move["fallback"] = proposal(best[False])
    return move


def _windows(seq, ref, end=None):
    for rev in (False, True):
        s, t = (seq[::-1], ref[::-1]) if rev else (seq, ref)
        points, ops = burst._alignment(s, t)
        for i, op in enumerate(ops):
            if op == "=" or (i and ops[i-1] != "="):
                continue
            a, b = points[i]
            if a > 100 and len(s) - a > 112:
                continue
            matches = 0
            gap = False
            for j in range(i, min(i + 24, len(ops))):
                c, d = points[j + 1]
                matches += ops[j] == "="
                if max(c - a, d - b) > 12 or matches > 2:
                    break
                gap |= ops[j] in "ID"
                if not gap or ops[j] == "=" or c - a == d - b:
                    continue
                if j + 1 < len(ops) and ops[j+1] != "=":
                    continue
                residual = len(s) - len(t) - (c-a) + (d-b)
                if abs(residual) > 3:
                    continue
                ra, rc, rb, rd = ((len(s)-c, len(s)-a, len(t)-d, len(t)-b)
                                  if rev else (a, c, b, d))
                if ((end != "3p" and rc <= 100)
                        or (end != "5p" and len(seq) - ra <= 100)):
                    yield ra, rc, rb, rd


def _mixed(seq, qual, panel, groups, end, metrics, profile):
    ll, ed, origin = metrics[:3]
    _require(burst._number(ll) and ll > -1e8 and burst._number(ed)
             and 0 <= ed == int(ed), "missing_switch_metrics")
    ranked = sorted((_ed(seq, ref), name) for name, ref in panel.items())
    views = [burst._switch_view(seq, t, [(min(pts)[0], max(pts)[0])])
             for t, pts in groups.items()]
    distributed = False
    # Compare to the reported major, even if a different intact parent
    # supplies the best tract. Include native support across inserted bases.
    if groups and end and origin == "raw":
        major = panel[metrics[3]] if len(metrics) > 3 else None
        if major is not None:
            for t, pts in groups.items():
                cut, _ = _representative(pts)
                mapped = _soft_markers(_sites(seq, qual, t, major, cut, end))
                native = _native_soft(seq, qual, t, major, end, cut, 0)
                if mapped["passes"] or native["passes"]:
                    distributed = True
                    break
    pool = {}
    generated = vetoed = 0
    for distance, name in ranked:
        if distance > ranked[0][0] + 1:
            break
        ref = panel[name]
        intact = burst._mapped(ref, *burst._alignment(seq, ref))
        markers = {i for mapped, _ in views for i, base in mapped.items()
                   if i in intact and seq[i] == base != intact[i] and qual[i] >= 40}
        first, last = min(markers, default=None), max(markers, default=None)
        for a, c, b, d in _windows(seq, ref, end):
            generated += 1
            _require(generated <= 3072, "mixed_window_budget")
            if markers and (first < a or last >= c):
                vetoed += 1
                continue
            if views and not all(any(lo < hi and a <= hi + 10 and c >= lo - 10
                                     for lo, hi in arms) for _, arms in views):
                vetoed += 1
                continue
            t = ref[:b] + seq[a:c] + ref[d:]
            penalty = log(10) + (c-a)*log(4) + log(1+d-b)
            record = (penalty, name, distance, a, c, b, d)
            # Equal templates from different intact parents can differ on
            # the minimum improvement gate. Apply it before deduplication.
            if t not in pool:
                pool[t] = {}
            previous = pool[t].get(name)
            if previous is None or record < previous:
                pool[t][name] = record
            _require(len(pool) <= 384, "mixed_template_budget")
    contenders = []
    for t, records in pool.items():
        cost = _ed(seq, t, k=int(ed))
        if 0 <= cost <= ed:
            eligible = [r for r in records.values() if r[2] - cost >= 3]
            if eligible:
                contenders.append((cost, t, min(eligible)))
    audit = dict(reason="no_competitive_event", tested=0, vetoed=vetoed,
                 switch_ll=ll, switch_ed=ed, metrics_source=origin,
                 distributed_support=distributed, competitive_long_event=False, demote=False)
    if not contenders:
        return audit
    floor = min(row[0] for row in contenders)
    band = sorted(row for row in contenders if row[0] <= floor + 1)
    _require(len(band) <= 48, "mixed_hmm_budget")
    for cost, t, record in band:
        penalty, name, distance, a, c, b, d = record
        fit = _fit(seq, qual, t, profile, cost, raw=origin == "raw")
        delta = fit - penalty - ll
        net_size = abs((c - a) - (d - b))
        if delta >= 0 and net_size > 3:
            audit["competitive_long_event"] = True
        if "score_delta" not in audit or delta > audit["score_delta"]:
            audit.update(score_delta=delta, ll=fit, penalty=penalty, ed=cost,
                         residual_drift=abs(len(seq) - len(t)), net_event_size=net_size,
                         parent=name, parent_ed=distance, read_span=[a, c],
                         ref_span=[b, d], reason="competitive" if delta >= 0
                         else "switch_preferred")
    audit["tested"] = len(band)
    audit["demote"] = (audit["reason"] == "competitive" and origin == "raw"
                       and audit["net_event_size"] <= 3
                       and (not groups or (audit["residual_drift"] <= 2
                            and ed - audit["ed"] >= 2 and not distributed)))
    return audit


def _baseline(seq, qual, parents, refs, final, profile, mode, raw, active=None):
    if mode not in ("aliases", "mixed", "local"):
        raise ValueError("invalid path review mode")
    raw = raw or {}
    result = deepcopy(final)
    audit = result["path_review"] = dict(mode=mode, path_status="unreviewed",
                                         confirmed_parents=[], reason="non_cross")
    if final.get("source") != "cross" or raw.get("scope_flags"):
        if raw.get("scope_flags"):
            audit["reason"] = "scope_flags"
        return result
    pair = final.get("parents") or []
    ranges = final.get("ranges") or []
    audit["ranked_parents"] = list(pair)
    try:
        _require(isinstance(seq, bytes) and 0 < len(seq) <= 8192
                 and not seq.strip(b"ACGT") and isinstance(qual, bytes)
                 and len(qual) == len(seq) and min(qual) >= 33 and max(qual) <= 126
                 and profile is not None, "invalid_read")
        _require(0 < len(parents) <= 64 and all(
            isinstance(p, bytes) and 0 < len(p) <= 8192 and not p.strip(b"ACGT")
            for p in parents.values()), "panel_budget_or_invalid_parent")
        reverse = {n: p[::-1] for n, p in parents.items()}
        cache = {}

        class Aliases(dict):
            def __missing__(self, template):
                _require(len(self) < 512, "alias_search_budget")
                paths = self[template] = _aliases(template, parents, reverse)
                return paths

        cache = Aliases()
        groups = {}
        end = None
        status, reason = "unresolved", "missing_pair_or_ranges"
        metrics = active or burst._metrics(raw, final)
        if pair and ranges:
            _require(len(pair) == 2 and all(n in parents for n in pair), "invalid_pair")
            p, q = (parents[n] for n in pair)
            end, groups = _groups(p, q, ranges)
            accepted = metrics[2] in ("joint", "offset_evidence", "local")
            ranked = _rank(groups, seq, qual, profile) if end and accepted else None
            rows = []
            all_pairs = set()
            total_paths = 0
            ordered = ranked or [(None, None, t) for t in groups]
            for rank, (ll, cost, t) in enumerate(ordered, 1):
                paths = cache[t]
                total_paths += len(paths)
                _require(total_paths <= 256, "alias_output_budget")
                all_pairs.update(tuple(path["parents"]) for path in paths)
                rows.append(dict(rank=rank, ll=ll, ed=cost, paths=paths,
                                 representative=list(_representative(groups[t]))))
            audit.update(templates=rows, candidate_pairs=sorted(map(list, all_pairs)),
                         same_parent_possible=any(a == b for a, b in all_pairs))
            if any(not any(path["parents"] == list(pair) for path in row["paths"])
                   for row in rows):
                status, reason = "unresolved", "unsupported_reported_pair"
            elif len(all_pairs) > 1 or pair[0] == pair[1]:
                status, reason = "ambiguous", "exact_parent_alias"
            else:
                status, reason = "unique", "unique_ordered_pair"
                if ranked:
                    near = _near(seq, qual, parents, reverse, pair, end, ranked[0],
                                 profile, groups[ranked[0][2]])
                    audit["neighbor"] = near
                    if near["sensitive"]:
                        status, reason = "noise_sensitive", "one_edit_parent_alias"
            audit.update(path_status=status, reason=reason)
        if mode != "aliases" and not _junction(final) and (end or not groups):
            if groups and end:
                metrics = (*metrics, pair[1] if end == "5p" else pair[0])
            mixed = _mixed(seq, qual, parents, groups, end, metrics, profile)
            audit["mixed"] = mixed
            if mixed["demote"]:
                audit.setdefault("baseline", deepcopy(final))
                for key in ("offset_point", "offset_evidence", "offset_gain"):
                    result.pop(key, None)
                for key in ("joint", "burst"):
                    if key in result:
                        result[key] = dict(status=result[key]["status"], historical=True)
                result.update(source="uncertain", call="ambiguous", parents=[], ranges=[],
                              cross_placements=0, possible=["mixed_error", "cross"],
                              alternatives=[], variant_candidate=False,
                              molecular_origin="unresolved")
                status, reason = "ambiguous", "mixed_event_competes"
        audit.update(path_status=status, reason=reason,
                     confirmed_parents=list(pair) if status == "unique" else [])
    except (_Incomplete, burst._Limit, ValueError, ArithmeticError, RuntimeError) as exc:
        audit.update(path_status="unresolved", reason=str(exc) or "incomplete_review",
                     confirmed_parents=[])
        if _budget(exc):
            audit["budget_exception"] = str(exc)
    return result


def _budget(exc):
    return any(word in str(exc) for word in ("budget", "_cap", "_limit"))


def review(seq, qual, parents, refs, final, profile, mode, *, raw=None):
    raw = raw or {}
    baseline = _baseline(seq, qual, parents, refs, final, profile, mode, raw)
    if mode != "local":
        return baseline
    audit = baseline["path_review"]
    local = audit["local"] = dict(reason="baseline_ineligible", applied=False,
                                  previous_reason=audit["reason"])
    if baseline["source"] != "cross" or audit["path_status"] != "unique":
        return baseline
    if _junction(final):
        local["reason"] = "junction"
        return baseline
    pair = final["parents"]
    p, q = (parents[n] for n in pair)
    try:
        end, groups = _groups(p, q, final["ranges"])
        if not end or not _low_quality(qual, end):
            local["reason"] = "non_terminal" if not end else "end_quality"
            return baseline
        # Accepted templates already have current whole-read scores from A.
        # Raw templates are scored only after the low-Q and baseline gates.
        metrics = burst._metrics(raw, final)
        if metrics[2] == "raw":
            ranked = _rank(groups, seq, qual, profile)
        else:
            ranked = []
            for row in audit["templates"]:
                x, y = row["representative"]
                ranked.append((row["ll"], row["ed"], p[:x] + q[y:]))
        reverse = {n: ref[::-1] for n, ref in parents.items()}

        class Candidates(dict):
            def __missing__(self, t):
                _require(len(self) < 512, "alias_search_budget")
                self[t] = paths = _aliases(t, parents, reverse)
                return paths

        move = _local(seq, qual, parents, refs, pair, end, groups, ranked,
                      profile, final, Candidates(), metrics)
        fallback = move.pop("fallback", None)
        if move.get("search_limits"):
            audit["budget_exception"] = move["search_limits"][0]
        attempts = []
        for candidate in [move] if fallback is None else [move, fallback]:
            local = dict(candidate, applied=False, previous_reason=audit["reason"],
                         attempts=attempts)
            audit["local"] = local
            if candidate["reason"] != "improved":
                return baseline
            try:
                new_end, _ = _groups(p, q, candidate["ranges"])
                _require(new_end == end, "terminal_geometry_changed")
            except _Incomplete as exc:
                local["reason"] = str(exc)
                attempts.append(dict(method=candidate["method"], reason=str(exc)))
                if _budget(exc):
                    audit["budget_exception"] = str(exc)
                continue
            proposed = deepcopy(final)
            for key in ("offset_point", "offset_gain", "offset_evidence"):
                proposed.pop(key, None)
            for key in ("joint", "burst"):
                if key in proposed:
                    proposed[key] = dict(status=proposed[key]["status"], historical=True)
            proposed.update(ranges=candidate["ranges"], offset_point=candidate["point"],
                            cross_placements=len(candidate["ranges"]))
            checked = _baseline(seq, qual, parents, refs, proposed, profile, mode, raw,
                                active=(candidate["ll"], candidate["ed"], "local"))
            current = checked["path_review"]
            attempts.append(dict(method=candidate["method"], reason=current["reason"],
                                 path_status=current["path_status"]))
            if "budget_exception" in current:
                audit["budget_exception"] = current["budget_exception"]
            if (checked["source"] != baseline["source"]
                    or current["confirmed_parents"] != audit["confirmed_parents"]
                    or current["path_status"] != audit["path_status"]):
                local.update(reason="proposal_review", proposal_status=current["path_status"],
                             proposal_reason=current["reason"])
                continue
            local.update(applied=True, proposal_reason=current["reason"])
            current.update(local=local, baseline=deepcopy(final),
                           previous_review={k: v for k, v in audit.items() if k != "local"})
            if "budget_exception" in audit:
                current["budget_exception"] = audit["budget_exception"]
            return checked
        return baseline
    except (_Incomplete, burst._Limit, ValueError, ArithmeticError, RuntimeError) as exc:
        local.update(reason=str(exc) or "incomplete_local_search", applied=False)
        if _budget(exc):
            audit["budget_exception"] = str(exc)
        return baseline
