"""Bounded donor sensitivity and exploratory terminal coordinate review."""

from copy import deepcopy
from itertools import accumulate
from math import log
from statistics import median

from . import bp_joint_arms as joint
from . import bp_path_review as path
from . import bp_stability as stable


ALIAS_FITS = 96
COUPLED_FITS = 64
MAX_ALIAS_ROWS = 2048
MAX_ACTIVE = 32
MAX_JUNCTION_FITS = 64
MAX_POINTS = 512


def _metrics(row):
    ll, ed, template = row
    return dict(ll=ll, ed=ed, length=len(template))


def _orientation(parents, pair, end):
    donor_axis = 0 if end == "5p" else 1
    step = 1 if end == "5p" else -1
    donor, major = pair[donor_axis], pair[1 - donor_axis]
    return donor, major, parents[donor][::step], parents[major][::step], step


class _Scores:
    def __init__(self, seq, qual, profile, ranked):
        self.seq = seq
        self.qual = qual
        self.profile = profile
        self.cache = {t: (ll, ed) for ll, ed, t in ranked}
        self.alias_templates = set()

    def row(self, t, ed):
        if t not in self.cache:
            ll = path._fit(self.seq, self.qual, t, self.profile, ed)
            self.cache[t] = (ll, ed)
        ll, cost = self.cache[t]
        return ll, cost, t


def _order(row):
    return -row[0], row[1], row[2]


def _offset_statuses(final):
    # Local review can wrap an accepted joint fit, which itself retains the
    # pre-joint offset result. Inspect both levels of recorded provenance.
    statuses = set()
    for record in (final, final["path_review"].get("baseline") or {}):
        statuses.add(record.get("offset_status"))
        prior = record.get("joint", {}).get("baseline") or {}
        statuses.add(prior.get("offset_status"))
    return statuses


def _neutral(parents, major_name, major, step, old):
    if abs(len(old) - len(major)) > 2:
        return
    oriented_old = old[::step]
    for name in sorted(parents):
        if name == major_name:
            continue
        donor = parents[name][::step]
        limit = min(96, len(donor), len(major) - 1)
        previous = None
        for u in range(10, limit + 1):
            # Extending a collinear split over an identical base leaves the
            # complete template unchanged.
            if u > 10 and donor[u - 1] == major[u - 1]:
                continue
            candidate = donor[:u] + major[u:]
            if candidate != previous and path._ed(candidate, oriented_old, k=2) >= 0:
                yield candidate[::step]
            previous = candidate


def _donors(seq, parents, pair, end, winner, scores, reverse, fallback, audit,
            *, supplement=False):
    _, major_name, _, major, step = _orientation(parents, pair, end)
    axis = int(end == "5p")
    ll, ed, old = winner
    candidates = set(_neutral(parents, major_name, major, step, old))
    if fallback:
        panel = {(n, 0): parents[n] for n in sorted(parents)}
        hits, _ = joint._search(seq, panel, (major_name, 0), ed + 2)
        if hits is None:
            audit["split_incomplete"] = True
        else:
            for t, placements in hits.items():
                if any(side == end and (p, q)[axis][0] == major_name
                       for p, q, _, _, side in placements):
                    candidates.add(t)

    distances = {}
    if fallback and supplement:
        for t, cost, _ in _independent(seq, parents, pair, end, ed, slack=2, max_drift=2):
            distances[t] = cost
        candidates.update(distances)

    rows = []
    for t in sorted(candidates):
        cost = distances.get(t)
        if cost is None:
            cost = path._ed(seq, t, k=ed + 1)
        if cost < 0:
            continue
        aliases = [a for a in path._aliases(t, parents, reverse)
                   if a["parents"][0] != a["parents"][1]]
        pairs = {tuple(a["parents"]) for a in aliases}
        if len(pairs) >= 2 and any(p[axis] == major_name and p != pair for p in pairs):
            rows.append((cost, t, aliases))
    needed = {t for _, t, _ in rows}
    path._require(len(scores.alias_templates | needed) <= ALIAS_FITS, "donor_hmm_budget")
    scores.alias_templates.update(needed)
    alternatives = []
    for cost, t, aliases in rows:
        score, _, _ = scores.row(t, cost)
        if score >= ll - log(150):
            aliases.sort(key=lambda a: (a["parents"], a["range"]))
            alternatives.append((score, cost, t, aliases))
    alternatives.sort(key=_order)
    retained = []
    count = 0
    for score, cost, t, aliases in alternatives:
        if count + len(aliases) > MAX_ALIAS_ROWS:
            break
        count += len(aliases)
        retained.append(dict(ed=cost, ll=score, ll_delta=score - ll,
                             length=len(t), paths=aliases))
    audit.update(tested=True, candidates=len(candidates), scored=len(rows),
                 alternatives=retained, total_alternatives=len(alternatives),
                 retained_alias_rows=count, conflict=bool(alternatives))
    if len(retained) < len(alternatives):
        audit.update(incomplete=True, reason="donor_alias_output_budget")
        raise path._Incomplete(audit["reason"])
    path._require(not audit.get("split_incomplete"), "donor_split_budget")


def _independent(seq, parents, pair, end, ceiling, *, slack=1, max_drift=12):
    _, _, donor, major, step = _orientation(parents, pair, end)
    read = seq[::step]
    left, right = (parents[n] for n in pair)
    band = min(max_drift, ceiling)
    candidates = {}
    for u in range(10, min(96, len(donor)) + 1):
        center = len(major) + u - len(seq)
        lo = max(1, center - band)
        hi = min(105, len(major) - 1, center + band)
        if lo > hi or path._ed(donor[:u], read[:u + ceiling], mode="SHW", k=ceiling) < 0:
            continue
        for v in range(lo, hi + 1):
            t = (donor[:u] + major[v:])[::step]
            if t not in candidates:
                point = (u, v) if step == 1 else (len(left) - v, len(right) - u)
                candidates[t] = point
    distances = {}
    for t in candidates:
        cost = path._ed(seq, t, k=ceiling)
        if cost >= 0:
            distances[t] = cost
    if not distances:
        return []
    limit = min(distances.values()) + slack
    return [(t, distances[t], candidates[t]) for t in sorted(distances)
            if distances[t] <= limit]


def _boundaries(refs, pair):
    return [tuple(accumulate(map(len, refs[n][:-1]))) for n in pair]


def _at_junction(span, boundaries):
    a, b, c, _ = span
    return any(a <= x <= b and c + x - a == y
               for x, y in zip(*boundaries))


def _junction_controls(seq, parents, pair, boundaries, end, scores):
    """Score registered matching fragment boundaries and read-supported SNVs."""
    left, right = (parents[n] for n in pair)
    controls = set()
    for x, y in zip(*boundaries):
        arm = x if end == "5p" else len(right) - y
        if not 0 < arm <= 105:
            continue
        t = left[:x] + right[y:]
        controls.add(t)
        for backwards in (False, True):
            s, ref = (seq[::-1], t[::-1]) if backwards else (seq, t)
            points, ops = path.burst._alignment(s, ref)
            for i, op in enumerate(ops):
                if op == "X":
                    a, b = points[i]
                    variant = ref[:b] + s[a:a + 1] + ref[b + 1:]
                    controls.add(variant[::-1] if backwards else variant)
                    path._require(len(controls) <= MAX_JUNCTION_FITS, "junction_fit_budget")
        path._require(len(controls) <= MAX_JUNCTION_FITS, "junction_fit_budget")
    return sorted((scores.row(t, path._ed(seq, t)) for t in controls), key=_order)


def _blocked(final, issued):
    stability = final["stability"]
    review = final["path_review"]
    if any(path._junction({"call": c}) or str(c).upper().startswith("J+")
           for c in (final["call"], issued)):
        return "issued_junction"
    if (list(stability["robust_parents"]) != list(final["parents"])
            or stability["incomplete"] or stability["position_incomplete"]
            or stability["unstable_cut"] or review.get("budget_exception")):
        return "stable_guard"
    if (final.get("burst", {}).get("status") == "competitive"
            or review.get("mixed", {}).get("reason") == "competitive"):
        return "mixed_competition"


def _couple(seq, qual, parents, refs, final, profile, raw, end, ranked, scores,
            reverse, audit):
    pair = tuple(final["parents"])
    left, right = (parents[n] for n in pair)
    _, _, _, major, _ = _orientation(parents, pair, end)
    old_ll, old_ed, _ = ranked[0]
    end_q = median(qual[:75] if end == "5p" else qual[-75:]) - 33
    audit["end_q"] = end_q
    if end_q >= 20:
        return final, "end_quality"
    candidates = _independent(seq, parents, pair, end, old_ed)
    path._require(len(candidates) <= COUPLED_FITS, "coupled_hmm_budget")
    audit.update(coupled_tested=True, coupled_scored=len(candidates))
    if not candidates:
        return final, "no_candidate"
    points = {t: pt for t, _, pt in candidates}
    rows = sorted((scores.row(t, cost) for t, cost, _ in candidates), key=_order)
    best_ll, best_ed, best = rows[0]
    neutral = any(abs(len(t) - len(major)) <= 1 for _, _, t in ranked)
    gain = log(1000 if neutral else 50)
    audit.update(proposed=_metrics(rows[0]), required_gain=gain)
    if best_ed > min(r[1] for r in ranked) - (3 if neutral else 1):
        return final, "active_ed_guard"
    if best_ll - old_ll < gain:
        return final, "active_fit_guard"

    bounds = _boundaries(refs, pair)
    controls = _junction_controls(seq, parents, pair, bounds, end, scores)
    if controls:
        audit["best_junction_control"] = _metrics(controls[0])
        if best_ll - controls[0][0] < gain:
            return final, "junction_competes"

    credible = [r for r in rows if r[0] >= best_ll - log(10)]
    spans = []
    panel = {(n, 0): parents[n] for n in sorted(parents)}
    before = stable._points(final["ranges"])
    after = set()
    for _, _, t in credible:
        if abs(len(t) - len(major)) < 3:
            return final, "neutral_competes"
        if joint._alternative(t, panel, pair):
            return final, "panel_alternative"
        span = list(path._span(left, right, *points[t]))
        if _at_junction(span, bounds):
            return final, "junction_compatible"
        if span[1] - span[0] + 1 > min(MAX_POINTS, len(before)):
            return final, "width_guard"
        after.update(stable._points([span]))
        spans.append(span)
    if not stable._fits(before, after):
        return final, "width_guard"

    new_end, groups = path._groups(left, right, spans)
    if (new_end != end or set(groups) != {r[2] for r in credible}
            or set().union(*groups.values()) != after):
        return final, "geometry_guard"
    point = path._representative(groups[best])
    proposed = deepcopy(final)
    proposed.pop("path_review")
    for field in ("offset_point", "offset_gain", "offset_evidence"):
        proposed.pop(field, None)
    for field in ("joint", "burst"):
        if field in proposed:
            proposed[field] = dict(status=proposed[field]["status"], historical=True)
    proposed.update(ranges=spans, cross_placements=len(spans), offset_point=list(point))
    # A possible junction suppresses the legacy mixed check. Run it explicitly
    # on these exploratory coordinates while preserving the issued labels.
    if path._junction(proposed):
        mixed = path._mixed(seq, qual, parents, groups, end,
                            (best_ll, best_ed, "local"), profile)
        if mixed["reason"] == "competitive":
            return final, "mixed_competition"
        audit["proposal_mixed"] = mixed
    checked = path._baseline(seq, qual, parents, refs, proposed, profile, "mixed", raw,
                             active=(best_ll, best_ed, "local"))
    review = checked["path_review"]
    path._require(review["path_status"] != "unresolved", review["reason"])
    if (not stable._same_review(final, checked) or review["path_status"] != "unique"
            or review.get("mixed", {}).get("reason") == "competitive"):
        return final, "proposal_review"
    x, y = review["templates"][0]["representative"]
    if (x, y) not in groups[best] or left[:x] + right[y:] != best:
        return final, "representative_guard"

    check = audit["proposal_donor"] = {}
    _donors(seq, parents, pair, end, rows[0], scores, reverse, True, check)
    if check["conflict"]:
        return final, "proposal_donor_conflict"
    audit.update(previous=deepcopy(final), after=_metrics(rows[0]),
                 changed=True, possible_junction=path._junction(final),
                 competitive=[dict(**_metrics(r), range=s) for r, s in zip(credible, spans)])
    return checked, "exploratory_coordinates"


def assess(seq, qual, parents, refs, final, profile, mode, raw, *, issued=None):
    if mode not in ("donor", "coupled"):
        raise ValueError("unknown donor review mode")
    review = final["path_review"]
    audit = dict(mode=mode, reason="ineligible", tested=False, incomplete=False,
                 conflict=False, alternatives=[], changed=False, coupled_tested=False,
                 before=None, after=None)
    result = final
    scores = None
    try:
        if final["source"] == "cross" and review["path_status"] == "unique":
            pair = tuple(final["parents"])
            left, right = (parents[n] for n in pair)
            end, groups = path._groups(left, right, final["ranges"])
            if end:
                path._require(len(groups) <= MAX_ACTIVE, "donor_active_budget")
                ranked = path._rank(groups, seq, qual, profile)
                scores = _Scores(seq, qual, profile, ranked)
                reverse = {n: ref[::-1] for n, ref in parents.items()}
                audit.update(end=end, before=_metrics(ranked[0]), after=_metrics(ranked[0]))
                statuses = _offset_statuses(final)
                fallback = statuses - {None, "accepted", "resolved", "no_offset",
                                       "insufficient_gain"}
                supplement = statuses & {"gapped_single_rival", "candidate_limit"}
                _donors(seq, parents, pair, end, ranked[0], scores, reverse,
                        bool(fallback), audit, supplement=bool(supplement))
                audit["reason"] = "donor_competition" if audit["conflict"] else "completed"
                if mode == "coupled" and not audit["conflict"]:
                    blocked = _blocked(final, issued)
                    if blocked:
                        audit["reason"] = blocked
                    else:
                        result, audit["reason"] = _couple(
                            seq, qual, parents, refs, final, profile, raw, end, ranked,
                            scores, reverse, audit)
            else:
                audit["reason"] = "non_terminal"
    except (path._Incomplete, path.burst._Limit) as exc:
        audit.update(incomplete=True, reason=str(exc), after=audit["before"], changed=False)
        result = final
    audit["distinct_fits"] = len(scores.cache) if scores else 0
    audit["status"] = ("incomplete" if audit["incomplete"] else
                       "sensitive" if audit["conflict"] else
                       "exploratory" if audit["changed"] else
                       "screened" if audit["tested"] else "unreviewed")
    return dict(result, donor_joint=audit)


def point_in_ranges(point, ranges):
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        return False
    x, y = point
    return any(a <= x <= b and y == c + x - a for a, b, c, _ in ranges)
