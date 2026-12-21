"""Compare a switch call with one compact equal-length tract on an intact parent."""

import re
from copy import deepcopy
from math import isfinite, log

import edlib

from .bp_cut_hmm import score_single_parent_hmm
from .bp_offset_review import _ed


_MAX_WINDOWS = 384
_MAX_FITS = 48
_MAX_COLUMNS = 8192
_MAX_PARENTS = 64
_MAX_PLACEMENTS = 48
_CIGAR = re.compile(r"(\d+)([=XID])")


class _Limit(Exception):
    """An incomplete comparison must leave the decision unchanged."""


def _number(x):
    return isinstance(x, (float, int)) and not isinstance(x, bool) and isfinite(x)


def _metrics(raw, final):
    for tag in ("joint", "offset_evidence"):
        evidence = final.get(tag)
        if not isinstance(evidence, dict):
            continue
        if evidence.get("status") != "accepted" and not (
                tag == "offset_evidence" and evidence.get("status") is None):
            continue
        ll, ed = evidence.get("ll"), evidence.get("ed")
        if tag == "offset_evidence" and ll is None and ed is None:
            continue
        return ll, ed, tag
    ll = raw.get("best_score")
    ed = raw.get("best_ed")
    ranks = raw.get("ranks")
    if isinstance(ranks, list) and _number(ll):
        tied = [
            row["ed"] for row in ranks
            if isinstance(row, dict) and row.get("best") == ll
            and _number(row.get("ed")) and row["ed"] >= 0 and row["ed"] == int(row["ed"])
        ]
        if tied:
            ed = min(tied)
    return ll, ed, "raw"


def _alignment(read, ref):
    cigar = edlib.align(read, ref, mode="NW", task="path")["cigar"]
    r = p = 0
    points = [(0, 0)]
    ops = []
    for count, op in _CIGAR.findall(cigar or ""):
        for _ in range(int(count)):
            r += op != "D"
            p += op != "I"
            points.append((r, p))
            ops.append(op)
    if (r, p) != (len(read), len(ref)):
        raise _Limit("invalid_path")
    return points, ops


def _windows(read, ref):
    for reverse in (False, True):
        s, t = (read[::-1], ref[::-1]) if reverse else (read, ref)
        points, ops = _alignment(s, t)
        for i in range(len(ops)):
            a, b = points[i]
            # A mismatch in direct coordinates is necessary even if gaps in
            # the path align the interior bases to identical shifted bases.
            if a == len(s) or b == len(t) or s[a] == t[b]:
                continue
            for j in range(i, min(i + 18, len(ops))):
                c, d = points[j + 1]
                n = c - a
                if max(n, d - b) > 9:
                    break
                if n != d - b or n < 2:
                    continue
                x, y = s[a:c], t[b:d]
                if x[0] == y[0] or x[-1] == y[-1]:
                    continue
                if sum(u == v for u, v in zip(x, y)) > 1:
                    continue
                if reverse:
                    yield len(read) - c, len(read) - a, len(ref) - d, len(ref) - b
                else:
                    yield a, c, b, d


def _mapped(template, points, ops):
    return {r: template[p] for (r, p), op in zip(points, ops) if op in "=X"}


def _switches(final, parents):
    pair = final.get("parents") or []
    if not pair:
        return {}
    if len(pair) != 2 or any(p not in parents for p in pair):
        raise _Limit("invalid_pair")
    left, right = (parents[p] for p in pair)
    switches = {}
    ranges = final.get("ranges") or []
    if not ranges:
        raise _Limit("missing_placement")
    if len(ranges) > _MAX_PLACEMENTS:
        raise _Limit("placement_cap")
    for span in ranges:
        if not isinstance(span, (list, tuple)) or len(span) != 4:
            raise _Limit("invalid_span")
        a, b, c, d = span
        if not all(type(x) is int for x in span) or not (
                0 <= a <= b <= len(left) and 0 <= c <= d <= len(right)):
            raise _Limit("invalid_span")
        # Paired endpoints on a microhomology interval encode the same sequence.
        first = left[:a] + right[c:]
        if first != left[:b] + right[d:]:
            raise _Limit("unresolved_span")
        switches.setdefault(first, []).append((a, b))
    return switches


def _switch_view(seq, template, cuts):
    points, ops = _alignment(seq, template)
    # At a cut with a read insertion, include the insertion in either
    # incident arm. Keep the union of compatible short arms per template.
    prefix_end = suffix_start = None
    length = len(template)
    for lo, hi in cuts:
        left = min(hi, length // 2)
        if left >= lo:
            prefix_end = left if prefix_end is None else max(prefix_end, left)
        right = max(lo, (length + 1) // 2)
        if right <= hi:
            suffix_start = right if suffix_start is None else min(suffix_start, right)
    arms = []
    if prefix_end is not None:
        arms.append((0, max(r for r, p in points if p == prefix_end)))
    if suffix_start is not None:
        arms.append((min(r for r, p in points if p == suffix_start), len(seq)))
    return _mapped(template, points, ops), arms


def compete(seq, qual, parents, raw, final, profile):
    result = deepcopy(final)
    audit = result["burst"] = dict(status="unchanged", tested=0, ed_tested=0)

    def stop(reason):
        audit["reason"] = reason
        return result

    if raw.get("scope_flags"):
        return stop("scope_flags")
    if final.get("source") != "cross":
        return stop("non_cross")
    labels = [final.get("call"), *(final.get("possible") or [])]
    if any(v == "J" or "junction" in str(v).lower() for v in labels):
        return stop("prior_junction")
    if (not isinstance(seq, bytes) or not isinstance(qual, bytes)
            or not seq or seq.strip(b"ACGT") or len(seq) != len(qual)
            or min(qual) < 33 or max(qual) > 126 or profile is None):
        return stop("invalid_input")
    if not parents or len(parents) > _MAX_PARENTS or len(seq) > _MAX_COLUMNS:
        return stop("panel_limit")
    if any(not isinstance(name, str) or not isinstance(ref, bytes) or not ref
           or len(ref) > _MAX_COLUMNS or ref.strip(b"ACGT")
           for name, ref in parents.items()):
        return stop("invalid_parent")
    ll, ed, origin = _metrics(raw, final)
    if not (_number(ll) and ll > -1e8 and _number(ed) and ed >= 0 and ed == int(ed)):
        return stop("invalid_cross_metrics")
    ranked = sorted((_ed(seq, ref), name) for name, ref in parents.items())
    nearest = ranked[0][0]
    audit.update(cross_ll=ll, cross_ed=ed, cross_metrics_source=origin, intact_ed=nearest)
    if not 0 <= nearest - ed <= 8:
        return stop("cross_gain")

    candidates = {}
    generated = 0
    length_limit = max(3, min(12, int(0.015 * len(seq))))
    audit.update(length_limit=length_limit, marker_vetoes=0, arm_vetoes=0)
    try:
        switches = _switches(final, parents)
        views = [_switch_view(seq, t, cuts) for t, cuts in switches.items()]
        for distance, name in ranked:
            if distance > nearest + 1:
                break
            ref = parents[name]
            if abs(len(ref) - len(seq)) > length_limit:
                continue
            markers = set()
            if views:
                intact = _mapped(ref, *_alignment(seq, ref))
                for mapping, _ in views:
                    markers.update(i for i, base in mapping.items()
                                   if i in intact and seq[i] == base != intact[i]
                                   and qual[i] >= 40)
            first_marker = min(markers, default=None)
            last_marker = max(markers, default=None)
            if markers:
                guard = "mapped_support"
            elif views:
                guard = "short_arm"
            else:
                guard = "unresolved"
            for a, c, b, d in _windows(seq, ref):
                generated += 1
                if generated > 8 * _MAX_WINDOWS:
                    raise _Limit("window_cap")
                if markers and (first_marker < a or last_marker >= c):
                    audit["marker_vetoes"] += 1
                    continue
                if guard == "short_arm" and not all(
                    any(lo < hi and a <= hi + 10 and c >= lo - 10 for lo, hi in arms)
                    for _, arms in views
                ):
                    audit["arm_vetoes"] += 1
                    continue
                template = ref[:b] + seq[a:c] + ref[d:]
                record = (c - a, distance, name, a, c, b, d, guard, len(markers))
                if template not in candidates or record < candidates[template]:
                    candidates[template] = record
                if len(candidates) > _MAX_WINDOWS:
                    raise _Limit("template_cap")
    except _Limit as exc:
        return stop(str(exc))

    band = []
    for t, record in candidates.items():
        cost = _ed(seq, t)
        audit["ed_tested"] += 1
        if cost <= ed and record[1] - cost >= 2:
            band.append((cost, t, record))
    if not band:
        return stop("no_competitive_tract")
    best = min(row[0] for row in band)
    band = sorted(row for row in band if row[0] <= best + 1)
    if len(band) > _MAX_FITS:
        return stop("hmm_cap")

    fits = []
    floor, cap = (8, 32) if origin == "raw" else (12, 40)
    for cost, t, record in band:
        drift = max(floor, abs(len(seq) - len(t)) + 8, min(cap, cost + 4))
        fit, z = score_single_parent_hmm(seq, qual, t, profile, drift=drift)
        audit["tested"] += 1
        if not (_number(fit) and fit > -1e8 and _number(z)):
            return stop("invalid_fit")
        penalty = log(5) + record[0] * log(3)
        fits.append((fit - penalty - ll, -cost, record, fit, penalty))
    delta, neg_cost, record, fit, penalty = max(fits)
    _, distance, name, a, c, b, d, guard, marker_count = record
    audit.update(parent=name, read_span=[a, c], ref_span=[b, d], ll=fit,
                 location_guard=guard, mapped_support_count=marker_count,
                 penalty=penalty, score_delta=delta, ed=-neg_cost, parent_ed=distance)
    if delta < -log(3):
        return stop("switch_preferred")

    audit.update(status="competitive", reason="compact_tract_competes", baseline=deepcopy(final))
    for key in ("offset_point", "offset_evidence", "offset_gain"):
        result.pop(key, None)
    result.update(source="uncertain", call="ambiguous", possible=["burst_error", "cross"],
                  parents=[], ranges=[], cross_placements=0, molecular_origin="unresolved",
                  variant_candidate=False)
    return result
