"""Bounded review of terminal placements after local path review."""

from copy import deepcopy
from itertools import accumulate
from math import isfinite, log
from statistics import median

from . import bp_joint_arms as joint
from . import bp_path_review as path
from .bp_terminal import _sites


_ERRORS = (path._Incomplete, path.burst._Limit, ValueError, ArithmeticError,
           RuntimeError)


def _points(ranges):
    return {(x, c + x - a) for a, b, c, _ in ranges for x in range(a, b + 1)}


def _fits(before, after):
    """Bound paired and projected cardinalities, envelopes and interior gaps."""
    return bool(before and after) and _fits_points(before, after)


def _fits_points(before, after):
    if len(after) > len(before):
        return False
    for axis in (0, 1):
        old = {pt[axis] for pt in before}
        new = {pt[axis] for pt in after}
        lo, hi = min(old), max(old)
        if len(new) > len(old) or max(new) - min(new) > hi - lo:
            return False
        if any(lo < value < hi for value in new - old):
            return False
    return True


def _ranges(points):
    spans = []
    for x, y in sorted(points, key=lambda pt: (pt[1] - pt[0], pt[0])):
        if spans and (x, y) == (spans[-1][1] + 1, spans[-1][3] + 1):
            spans[-1][1], spans[-1][3] = x, y
        else:
            spans.append([x, x, y, y])
    return spans


def _offsets(final):
    pairs = set()
    rows = []
    flagged = False
    unavailable = False
    for record in (final, final["path_review"].get("baseline") or {}):
        candidates = record.get("offset_candidates") or []
        alternative = record.get("offset_status") == "alternative_donors"
        flagged |= alternative
        for candidate in candidates:
            row = candidate if isinstance(candidate, dict) else {"parents": candidate}
            pair = row.get("parents")
            if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                    or not all(isinstance(n, str) and n for n in pair)):
                unavailable = True
                continue
            pairs.add(tuple(pair))
            normalized = dict(row, parents=list(pair))
            if normalized not in rows:
                rows.append(normalized)
    # A richer record already accounts for an ID-only entry for the same pair.
    detailed = {tuple(row["parents"]) for row in rows if len(row) > 1}
    rows = [row for row in rows if len(row) > 1 or tuple(row["parents"]) not in detailed]
    return flagged or len(pairs) > 1, rows, unavailable or (flagged and len(pairs) < 2)


def _arm(end, right, point):
    return point[0] if end == "5p" else len(right) - point[1]


def _qualities(qual, end, arm):
    oriented = qual if end == "5p" else qual[::-1]
    split = min(max(1, arm), len(qual))
    return (median(oriented[:split]) - 33,
            median(oriented[max(0, split - 6):split + 7]) - 33)


def _threshold(delta, split_q):
    return log(10) + abs(delta) * log(3 / max(.005, 10 ** (-split_q / 10)))


def _same_review(old, new):
    return (all(old.get(k) == new.get(k) for k in ("source", "call", "parents"))
            and all(old["path_review"].get(k) == new["path_review"].get(k)
                    for k in ("path_status", "confirmed_parents")))


class _Scores:
    """Share a finite fit budget between ranking, neighbor and extension checks."""

    def __init__(self, seq, qual, profile):
        self.seq, self.qual, self.profile = seq, qual, profile
        self.cache = {}
        self.count = 0

    def fit(self, template, ed):
        if template not in self.cache:
            path._require(self.count < 128, "stability_hmm_budget")
            self.count += 1
            self.cache[template] = path._fit(
                self.seq, self.qual, template, self.profile, ed)
        return self.cache[template]

    def winner(self, groups):
        rows = []
        for template in groups:
            ed = path._ed(self.seq, template)
            rows.append((-self.fit(template, ed), ed, template))
        neg, ed, template = min(rows)
        return -neg, ed, template


def _small_gaps(seq, parents, pair, end, arm, ceiling):
    orient = slice(None, None, 1 if end == "5p" else -1)
    read = seq[orient]
    major_axis = int(end == "5p")
    major = parents[pair[major_axis]][orient]
    for name in sorted(parents):
        if name in pair:
            continue
        donor = parents[name][orient]
        for u in range(max(1, arm - 10), min(len(donor), arm + 10) + 1):
            # A global fit within k edits must fit this fixed prefix to a
            # read prefix ending no later than prefix_length + k.
            n = u - 1
            if n and not 0 <= path._ed(donor[:n], read[:n + ceiling],
                                       mode="SHW", k=ceiling) <= ceiling:
                continue
            for delta in (-2, -1, 1, 2):
                v = u - delta
                if 0 <= v < len(major) and abs(len(major) + delta - len(seq)) <= ceiling:
                    yield (donor[:u] + major[v:])[orient]


def _neighbors(seq, parents, pair, end, winner, scores, audit, small_arm=None):
    ll, ed, _ = winner
    major_axis = int(end == "5p")
    major = pair[major_axis]
    panel = {(name, 0): ref for name, ref in parents.items()}
    hits, _ = joint._search(seq, panel, (major, 0), ed + 2)
    reverse = {name: ref[::-1] for name, ref in parents.items()}
    candidates = set()
    for template, placements in (hits or {}).items():
        if any(side == end and (p, q)[major_axis][0] == major
               for p, q, _, _, side in placements):
            candidates.add(template)
    if small_arm is not None:
        # Panel size, the 21 prefix lengths and four deltas bound this set.
        candidates.update(_small_gaps(seq, parents, pair, end, small_arm, ed + 1))
    eligible = []
    for template in sorted(candidates):
        cost = path._ed(seq, template, k=ed + 1)
        if 0 <= cost <= ed + 1:
            eligible.append((cost, template))
    best = {}
    try:
        for cost, template in sorted(eligible):
            aliases = path._aliases(template, parents, reverse)
            pairs = {tuple(a["parents"]) for a in aliases}
            if len(pairs) < 2 or not any(
                p[major_axis] == major and p[1 - major_axis] != pair[1 - major_axis]
                for p in pairs
            ):
                continue
            fit = scores.fit(template, cost)
            if fit < ll - log(50):
                continue
            for alias in aliases:
                key = tuple(alias["parents"])
                rank = (-fit, cost, tuple(alias["range"]))
                if key not in best:
                    path._require(len(best) < 128, "stability_path_budget")
                if key not in best or rank < best[key][0]:
                    best[key] = rank, dict(alias, ll=fit, ed=cost, ll_delta=fit - ll)
        path._require(hits is not None, "stability_split_budget")
    finally:
        audit["neighbor_paths"] = [best[k][1] for k in sorted(best)]
        if best:
            audit.update(path_confidence="competing_neighbor", robust_parents=[])


def _risk(seq, qual, parents, refs, final, profile, raw, scores, audit):
    review = final["path_review"]
    move = review.get("local", {})
    if not move.get("applied") or move.get("method") != "raw_small":
        return final
    prior = review["baseline"]
    left, right = (parents[n] for n in final["parents"])
    end, groups = path._groups(left, right, prior["ranges"])
    x, y = move["point"]
    current = left[:x] + right[y:]
    arm_q, split_q = _qualities(qual, end, _arm(end, right, (x, y)))
    if arm_q >= 14:
        return final
    old_ll, _, old = scores.winner(groups)
    delta = len(current) - len(old)
    if delta >= 0:
        return final
    gain = move["ll"] - old_ll
    major = right if end == "5p" else left
    collinear = len(old) == len(major)
    threshold = _threshold(delta, split_q)
    if collinear:
        error = max(.005, 10 ** (-split_q / 10))
        threshold = log(10) + abs(delta) * log(4 / error) + log(3)
    audit["shortening"] = dict(delta=delta, gain=gain, required=threshold,
                               arm_q=arm_q, split_q=split_q, collinear=collinear)
    if gain >= threshold:
        return final
    audit.update(unstable_cut=True, prior_ranges=deepcopy(prior["ranges"]),
                 local_move=deepcopy(move))
    if not _fits(_points(final["ranges"]), _points(prior["ranges"])):
        audit.update(action="retained_width_guard", width_blocked=True)
        return final
    restored = path.review(seq, qual, parents, refs, prior, profile, "mixed", raw=raw)
    restored_review = restored["path_review"]
    if restored_review["path_status"] == "unresolved" or restored_review.get("budget_exception"):
        raise path._Incomplete(restored_review.get("budget_exception")
                               or restored_review["reason"])
    if not _same_review(final, restored):
        audit["action"] = "retained_review_guard"
        return final
    audit.update(action="restored_baseline", displaced_ranges=deepcopy(final["ranges"]),
                 active_metrics_source=path.burst._metrics(raw, prior)[2])
    return restored


def _region(span, bounds):
    return tuple(path._fragment(b, span[i], span[i + 1])
                 for b, i in zip(bounds, (0, 2)))


def _extend(seq, qual, parents, refs, final, profile, raw, end, groups,
            winner, scores, audit):
    pair = final["parents"]
    left, right = (parents[n] for n in pair)
    major = right if end == "5p" else left
    ll, ed, old = winner
    points = groups[old]
    old_ranges = final["ranges"]
    retained = _points(old_ranges) - points
    if not 1 <= abs(len(old) - len(major)) <= 3:
        return final
    reverse = {n: ref[::-1] for n, ref in parents.items()}
    bounds = [tuple(accumulate(map(len, refs[n][:-1]))) for n in pair]
    current = path._aliases(old, parents, reverse)
    if not path._unique(current, pair):
        return final
    region = _region(current[0]["range"], bounds)
    if None in region:
        return final
    candidates = set()
    for x, _ in points:
        for u in range(max(1, x - 6), min(len(left), x + 6) + 1):
            v = len(right) + u - len(major)
            if 0 <= v < len(right):
                t = left[:u] + right[v:]
                if t not in groups:
                    candidates.add(t)
                    path._require(len(candidates) <= 512, "stability_template_budget")
    eligible = []
    for t in candidates:
        cost = path._ed(seq, t, k=ed)
        if 0 <= cost <= ed:
            eligible.append((cost, t))
    best = None
    for cost, t in sorted(eligible):
        aliases = path._aliases(t, parents, reverse)
        if not path._unique(aliases, pair):
            continue
        if any(path._ed(t, ref, k=1) in (0, 1) or
               path._common(t, ref) + path._common(t[::-1], reverse[n])
               >= min(len(t), len(ref)) for n, ref in parents.items()):
            continue
        span = aliases[0]["range"]
        proposed = _points([span])
        if (_region(span, bounds) != region or len(proposed) > len(points)
                or not _fits(points | retained, proposed | retained)):
            continue
        point = path._representative(proposed)
        arm = _arm(end, right, point)
        if not 0 < arm < 85:
            continue
        score = scores.fit(t, cost)
        if score - ll < log(2):
            continue
        sites = _sites(seq, qual, t, major, point[0], end)
        mapped = joint._soft_markers(sites)
        native = joint._native_soft(seq, qual, t, major, end, point[0], 0)
        if mapped["strong_against"] or native["strong_against"]:
            continue
        row = (-score, cost, t, span, point)
        if best is None or row < best:
            best = row
    if best is None:
        return final
    neg, cost, template, span, point = best
    ranges = [span, *_ranges(retained)]
    new_end, _ = path._groups(left, right, ranges)
    if new_end != end:
        return final
    proposed = deepcopy(final)
    proposed.pop("path_review")
    for key in ("offset_gain", "offset_evidence"):
        proposed.pop(key, None)
    for key in ("joint", "burst"):
        if key in proposed:
            proposed[key] = dict(status=proposed[key]["status"], historical=True)
    proposed.update(ranges=ranges, offset_point=list(point), cross_placements=len(ranges))
    checked = path._baseline(seq, qual, parents, refs, proposed, profile, "mixed", raw,
                             active=(-neg, cost, "local"))
    checked_path = checked["path_review"]
    if checked_path.get("budget_exception") or checked_path["path_status"] == "unresolved":
        raise path._Incomplete(checked_path.get("budget_exception") or checked_path["reason"])
    if (not _same_review(final, checked)
            or checked_path.get("mixed", {}).get("reason") == "competitive"):
        return final
    # Verify that the active competition actually ranked the proposed template first.
    x, y = checked_path["templates"][0]["representative"]
    if left[:x] + right[y:] != template:
        return final
    checked_path.update(local=deepcopy(final["path_review"]["local"]),
                        previous_review=deepcopy(final["path_review"]))
    audit.update(action="extended", previous_ranges=deepcopy(old_ranges),
                 previous_ll=ll, previous_ed=ed, active_ll=-neg, active_ed=cost,
                 previous_length=len(old), active_length=len(template),
                 active_metrics_source="local")
    return checked


def stabilize(seq, qual, parents, refs, final, profile, mode, *, raw=None):
    if mode not in ("stable", "propagate"):
        raise ValueError("unknown stability mode")
    raw = raw or {}
    review = final["path_review"]
    unique = final["source"] == "cross" and review["path_status"] == "unique"
    audit = dict(mode=mode, action="retained", tested=False, incomplete=False,
                 position_incomplete=False, width_blocked=False,
                 unstable_cut=False, neighbor_paths=[], offset_paths=[],
                 path_confidence="no_conflict_found" if unique else review["path_status"],
                 robust_parents=list(review["confirmed_parents"]) if unique else [],
                 ranked_parents=list(review.get("ranked_parents", [])),
                 ranked_pairs=deepcopy(review.get("candidate_pairs", [])),
                 search_reason="not_checked")
    scores = _Scores(seq, qual, profile)
    conflict, rows, unavailable = _offsets(final)
    audit["offset_paths"] = deepcopy(rows)
    if conflict:
        audit.update(path_confidence="competing_offset", robust_parents=[])
    if unavailable:
        audit.update(search_reason="offset_candidates_unavailable", incomplete=True)
    result = final
    try:
        if unique and not conflict and not unavailable:
            _inspect(seq, qual, parents, refs, final, profile, raw, "propagate", scores, audit)
    except _ERRORS as exc:
        audit.update(incomplete=True, search_reason=str(exc) or "incomplete_review")
    if review.get("budget_exception"):
        audit.update(incomplete=True, local_limit=review["budget_exception"])
    if audit["incomplete"]:
        audit["robust_parents"] = []
        if audit["path_confidence"] == "no_conflict_found":
            audit["path_confidence"] = "incomplete"
    # Coordinate checks share the remaining fit slots. Their outcome cannot
    # change a path decision already made against the local placement.
    if mode == "stable" and unique and not path._junction(final):
        try:
            if review.get("local", {}).get("applied"):
                result = _risk(seq, qual, parents, refs, final, profile, raw, scores, audit)
            elif audit["robust_parents"]:
                proposal = _inspect(seq, qual, parents, refs, final, profile, raw,
                                    "stable", scores, audit)
                if proposal is not None:
                    result = proposal
        except _ERRORS as exc:
            audit.update(position_incomplete=True,
                         position_reason=str(exc) or "coordinate_review_unavailable")
    audit["fits"] = scores.count
    return dict(result, stability=audit)


def _inspect(seq, qual, parents, refs, final, profile, raw, mode, scores, audit):
    pair = final["parents"]
    status = final.get("offset_status")
    position = mode == "stable"
    if status not in ("insufficient_gain", "no_offset"):
        return
    if position:
        review = final["path_review"]
        local = review.get("local", {})
        if (path._junction(final) or local.get("applied")
                or local.get("reason") not in ("no_admissible_improvement", "end_quality")
                or review.get("mixed", {}).get("reason") not in
                ("no_competitive_event", "switch_preferred")
                or final.get("burst", {}).get("status") == "competitive"):
            return
    elif status != "insufficient_gain" or path._junction({"call": final.get("call")}):
        return
    origin = final["path_review"].get("baseline") or final
    metrics = path.burst._metrics(raw, origin)
    path._require(metrics and len(metrics) >= 3, "switch_metrics_unavailable")
    if metrics[2] != "raw":
        return
    path._require(all(isinstance(v, (int, float)) and isfinite(v) for v in metrics[:2])
                  and metrics[0] > -1e8 and metrics[1] >= 0, "raw_metrics_unavailable")
    path._require(len(pair) == 2 and all(n in parents for n in pair), "parents_unavailable")
    left, right = (parents[n] for n in pair)
    end, groups = path._groups(left, right, final["ranges"])
    if not end:
        return
    if not any(0 < _arm(end, right, path._representative(pts)) < 85
               for pts in groups.values()):
        return
    path._require(qual and len(qual) == len(seq) and profile is not None,
                  "fit_inputs_unavailable")
    end_q = median(qual[:75] if end == "5p" else qual[-75:]) - 33
    major = right if end == "5p" else left
    drift = abs(len(seq) - len(major))
    if position and end_q >= 20:
        return
    if not position and end_q >= 16 and drift < 4:
        return
    winner = scores.winner(groups)
    arm = _arm(end, right, path._representative(groups[winner[2]]))
    if not 0 < arm < 85:
        return
    if position:
        return _extend(seq, qual, parents, refs, final, profile, raw, end,
                       groups, winner, scores, audit)
    if end_q >= 16 and winner[1] < 4:
        return
    small_arm = arm if end_q < 16 and final.get("joint", {}).get("status") != "accepted" else None
    _neighbors(seq, parents, pair, end, winner, scores, audit, small_arm)
    audit.update(tested=True, search_reason="completed")
