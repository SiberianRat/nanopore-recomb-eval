"""Additive terminal QC evidence. Coordinates are native, synchronized cuts."""

import os
from math import isfinite, log
from statistics import median

from . import bp_joint_arms as joint
from . import bp_path_review as path
from .bp_offset_review import _ed, _span


def _pair(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(name, str) and name for name in value)
            and value[0] != value[1])


def confirmed(row):
    decision = row["decision"]
    names = decision.get("confirmed_parents")
    if _pair(names):
        return list(names)
    if "confirmed_parents" in decision and names is not True:
        return []
    term = row.get("terminal", {})
    if names is True or decision.get("path_status") == "unique" or term.get("selected_point") is not None:
        for names in (term.get("parents"), row["final"].get("parents")):
            if _pair(names):
                return list(names)
    return []


def coordinates(ranges):
    """Expand each synchronized diagonal separately, counting overlaps once."""
    points = set()
    for a, b, c, d in ranges:
        if (any(type(v) is not int for v in (a, b, c, d))
                or min(a, c) < 0 or b < a or b - a != d - c):
            raise ValueError("invalid synchronized range")
        points.update((a + i, c + i) for i in range(b - a + 1))
    return points


def _guard(row):
    final, decision = row["final"], row["decision"]
    local = final.get("path_review", {})
    mixed = local.get("mixed") or {}
    term = row.get("terminal", {})
    donor = final.get("donor_joint") or {}
    if (term.get("junction_variant_guard") or term.get("possible_junction")
            or donor.get("possible_junction")):
        return "prior_junction"
    if any(str(v).lower() in ("j", "junction") or "junction" in str(v).lower()
           for v in [decision.get("call"), final.get("call"), *final.get("possible", [])]):
        return "prior_junction"
    if (mixed.get("demote") or mixed.get("competitive") or mixed.get("status") == "competitive"
            or mixed.get("reason") == "competitive"
            or final.get("burst", {}).get("status") == "competitive"):
        return "mixed_competitor"
    statuses = (decision.get("path_status"), local.get("path_status"))
    if any(s and any(k in str(s).lower() for k in ("ambig", "alias", "multiple", "tie"))
           for s in statuses):
        return "path_ambiguity"
    if (term.get("status") in ("ineligible", "error_prone") or term.get("qc_flags")
            or term.get("ineligible") or final.get("qc_flags")):
        return "terminal_qc"
    return None


def _quality(seq, qual):
    if (not isinstance(seq, bytes) or not isinstance(qual, bytes) or len(seq) < 240
            or len(seq) != len(qual) or seq.strip(b"ACGT") or min(qual) < 33 or max(qual) > 126):
        return {}
    result = {}
    for end, chunk in (("5p", qual[:75]), ("3p", qual[-75:])):
        result[end] = dict(q=median(chunk) - 33, expected_errors=sum(10 ** ((33 - c) / 10) for c in chunk))
    return result


def changed_ok(row, point):
    final = row["final"]
    donor = final.get("donor_joint", {})
    stable = final.get("stability", {})
    term = row.get("terminal", {})
    proposal = donor.get("proposal_donor") or {}
    reviewed = stable.get("tested") is True or (
        stable.get("tested") is False
        and stable.get("search_reason") == "not_checked"
        and proposal.get("tested") is True
        and proposal.get("conflict") is False
    )
    return bool(
        point is not None and donor.get("changed") is True
        and donor.get("conflict") is False and donor.get("incomplete") is False
        and stable.get("robust_parents") and reviewed
        and all(stable.get(k) is False for k in ("unstable_cut", "incomplete", "position_incomplete"))
        and stable.get("action") not in ("extended", "restored_baseline")
        and row["decision"].get("path_status") == "unique"
        and not (row["decision"].get("donor_conflict") or term.get("donor_conflict")
                 or term.get("guards") or donor.get("guards") or _guard(row))
        and coordinates(final.get("ranges", [])) == {tuple(point)}
    )


def _difference(after, before):
    if all(type(v) in (float, int) and isfinite(v) for v in (after, before)):
        gap = after - before
        if isfinite(gap):
            return gap
    return None


def assess(seq, qual, parents, row, profile, scope_flags):
    quality = _quality(seq, qual)
    fixed_band = os.environ.get("RECOMB_FIXED_BAND") == "1"
    audit = dict(quality=quality, eligible=False, parents=[], ranges=[], ranked_point=None,
                 ambiguous=False, formal_eligible=False,
                 band_mode="fixed" if fixed_band else "adaptive")

    def stop(reason):
        audit["reason"] = reason
        return audit

    term = row.get("terminal", {})
    pair = confirmed(row)
    if pair:
        donor = row["final"].get("donor_joint", {})
        point = term.get("selected_point") or term.get("ranked_point")
        ranges = row["final"].get("ranges", [])
        gap = _difference((donor.get("after") or {}).get("ll"), (donor.get("before") or {}).get("ll"))
        audit.update(parents=pair, ranges=ranges, ranked_point=point, width=len(coordinates(ranges)),
                     next_gap=gap, winner_end=term.get("end"),
                     winner_q=quality.get(term.get("end"), {}).get("q"),
                     formal_eligible=bool(quality and not scope_flags and gap is not None
                                          and changed_ok(row, point)))
        return stop("existing")
    if scope_flags:
        return stop("scope_flags")
    guard = _guard(row)
    if guard:
        audit["ambiguous"] = guard == "path_ambiguity"
        return stop(guard)
    if not quality:
        return stop("read_filter")
    if not 2 <= len(parents) <= 128:
        return stop("panel_size")
    if any(not isinstance(ref, bytes) or not ref or ref.strip(b"ACGT") for ref in parents.values()):
        return stop("panel_sequence")
    panel = {(name, 0): ref for name, ref in parents.items()}
    ranked = sorted((_ed(seq[100:-100], ref, mode="HW"), key) for key, ref in panel.items())
    if ranked[1][0] - ranked[0][0] < 5:
        return stop("long_parent_ambiguous")
    key = ranked[0][1]
    major = panel[key]
    if abs(len(seq) - len(major)) < 6:
        return stop("read_length_shift")
    intact = {k: _ed(seq, ref) for k, ref in panel.items()}
    best_intact = min(intact.values())
    if best_intact < 8:
        return stop("intact_fit")
    low_median = any(end["q"] < 20 for end in quality.values())
    high_errors = any(end["expected_errors"] >= 3.5 for end in quality.values())
    widen = (low_median or high_errors) and not fixed_band
    slack, arm = (2, 9) if widen else (1, 12)
    audit.update(low_median=low_median, high_expected_errors=high_errors)
    audit.update(slack=slack, min_arm=arm, major=key[0], intact_ed=best_intact)
    templates, null = joint._search(seq, panel, key, intact[key] + 2, slack=slack, min_arm=arm)
    audit["null_ed"] = null
    if templates is None:
        return stop("template_cap")
    if not templates:
        return stop("no_split")
    distances = {t: _ed(seq, t) for t in templates}
    best = min(distances.values())
    band = [t for t, ed in distances.items() if ed <= best + slack]
    audit.update(best_ed=best, fits_requested=len(band))
    if len(band) > 192:
        return stop("hmm_cap")
    scores = {}
    try:
        for t in band:
            score = path._fit(seq, qual, t, profile, distances[t])
            if not isfinite(score):
                return stop("invalid_fit")
            scores[t] = score
    except path._Incomplete:
        return stop("incomplete_fit")
    band.sort(key=lambda t: (-scores[t], distances[t], t))
    winner = band[0]
    p, q, _, _, end = min(templates[winner])
    pair = (p[0], q[0])
    ll = scores[winner]
    gaps = {t: ll - scores[t] for t in band}
    if not all(isfinite(gap) for gap in gaps.values()):
        return stop("invalid_fit")
    credible = [t for t in band if gaps[t] <= log(10)]
    cross_gap = None
    alternative = None
    spans = set()
    winning_spans = set()
    for t in band:
        other = any((a[0], b[0]) != pair for a, b, *_ in templates[t])
        # A sequence may have aliases outside the short-arm search domain.
        alias = joint._alternative(t, panel, pair) if gaps[t] <= log(30) else None
        if other or alias == "identical_pair_alternative":
            cross_gap = gaps[t] if cross_gap is None else min(cross_gap, gaps[t])
        if t in credible:
            alternative = alternative or alias
            for a, b, x, y, _ in templates[t]:
                if (a[0], b[0]) == pair:
                    span = tuple(_span(panel[a], panel[b], x, y))
                    spans.add(span)
                    if t == winner:
                        winning_spans.add(span)
    points = coordinates(spans)
    point = path._representative(coordinates(winning_spans))
    ed = distances[winner]
    audit.update(parents=list(pair), ranked_point=list(point), ranges=[list(s) for s in sorted(spans)],
                 width=len(points), credible=len(credible), winner_q=quality[end]["q"], winner_end=end,
                 next_gap=gaps[band[1]] if len(band) > 1 else None, pair_margin=cross_gap,
                 ll=ll, winner_ed=ed, drift=len(winner) - len(major),
                 intact_gain=best_intact - ed, null_gain=null - ed)
    if alternative or (cross_gap is not None and cross_gap <= log(30)):
        audit["ambiguous"] = True
        return stop(alternative or "ordered_pair_competitor")
    if abs(audit["drift"]) < 5:
        return stop("template_length_shift")
    if best > 0.11 * len(seq) or ed > 0.11 * len(seq):
        return stop("winner_ed")
    if audit["intact_gain"] < 8:
        return stop("intact_gain")
    if audit["null_gain"] < 2:
        if (audit["null_gain"] != 1 or audit["intact_gain"] < 12
                or (cross_gap is not None and cross_gap <= 6)):
            return stop("null_gain")
        audit["weak_null"] = True
    audit.update(eligible=True, formal_eligible=len(points) == 1)
    return stop("candidate")
