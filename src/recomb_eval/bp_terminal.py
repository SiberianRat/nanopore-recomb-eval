"""Descriptive terminal evidence for existing single-event cross predictions."""
import math
import re
from statistics import median

import edlib

from .bp_cut_hmm import score_single_parent_hmm


def _path(final, parents):
    pair = final.get("parents")
    if not isinstance(pair, list) or len(pair) != 2:
        return None
    if not all(isinstance(name, str) and name in parents for name in pair):
        return None
    p, q = pair
    return (p, q) if p != q else None


def _candidates(p, q, ranges):
    groups = {}
    ends = set()
    baseline = None
    for span in ranges:
        if (not isinstance(span, (tuple, list)) or len(span) != 4
                or any(type(v) is not int for v in span)):
            return {"status": "unresolved_geometry", "reason": "invalid_range"}
        a, b, c, d = span
        if not (0 <= a <= b <= len(p) and 0 <= c <= d <= len(q) and b-a == d-c):
            return {"status": "unresolved_geometry", "reason": "invalid_range"}
        if baseline is None:
            baseline = ((a+b)//2, (c+d)//2)
        if min(a, c) <= 75:
            ends.add("5p")
        if min(len(p)-b, len(q)-d) <= 75:
            ends.add("3p")
    if len(ends) != 1:
        return {"status": "unresolved_geometry" if ends else "non_terminal",
                "reason": "both_ends" if ends else "outside_end_windows"}
    for a, b, c, _ in ranges:
        for x in range(a, b+1):
            y = c+x-a
            template = p[:x] + q[y:]
            groups.setdefault(template, set()).add((x, y))
            if len(groups) > 32:
                return {"status": "unsupported", "reason": "template_budget"}
    return ends.pop(), baseline, groups


def _distance(seq, ref, mode="NW"):
    if not seq or not ref:
        return len(seq) if mode == "SHW" else len(seq) + len(ref)
    distance = edlib.align(seq, ref, mode=mode, task="distance")["editDistance"]
    if distance < 0:
        raise ValueError("alignment_failed")
    return distance


def _mapping(seq, ref, reverse=False):
    query, target = (seq[::-1], ref[::-1]) if reverse else (seq, ref)
    cigar = edlib.align(query, target, mode="NW", task="path")["cigar"] or ""
    result = [None] * len(seq)
    i = j = stop = 0
    for match in re.finditer(r"(\d+)([=XID])", cigar):
        if match.start() != stop:
            raise ValueError("invalid_alignment_path")
        stop = match.end()
        size, op = int(match[1]), match[2]
        if op in "=X":
            for k in range(size):
                if reverse:
                    result[len(seq)-1-i-k] = len(ref)-1-j-k
                else:
                    result[i+k] = j+k
        if op != "D":
            i += size
        if op != "I":
            j += size
    if (stop, i, j) != (len(cigar), len(seq), len(ref)):
        raise ValueError("incomplete_alignment_path")
    return result


def _sites(seq, qual, template, major, cut, end):
    maps = [_mapping(seq, ref, reverse) for ref in (template, major)
            for reverse in (False, True)]
    sites = []
    for i, (t, tr, m, mr) in enumerate(zip(*maps)):
        if t is None or m is None or t != tr or m != mr or (t < cut) != (end == "5p"):
            continue
        bases = bytes((seq[i], template[t], major[m]))
        if any(b not in b"ACGT" for b in bases) or bases[1] == bases[2]:
            continue
        read, cross, intact = bases.decode("ascii")
        sites.append(dict(position=i, q=qual[i]-33, read=read, template=cross, major=intact))
    return sites


def _stress(seq, template, major, end):
    if end == "5p":
        seq, template, major = seq[::-1], template[::-1], major[::-1]
    gains = {}
    for clip in (0, 6):
        query = seq[:max(0, len(seq)-clip)]
        gains[str(clip)] = _distance(query, major, "SHW") - _distance(query, template, "SHW")
    return gains


def _median(qual):
    return median(v-33 for v in qual) if qual else None


def _guard_junction_variant(final, fragments, path, baseline):
    if "junction+variant" not in final.get("possible", []):
        return False
    if fragments is None or any(name not in fragments for name in path):
        return True
    left, right = (fragments[name] for name in path)
    x = y = 0
    for p_part, q_part in zip(left[:-1], right[:-1]):
        x += len(p_part)
        y += len(q_part)
        if (x, y) == baseline:
            return True
    return False


def assess(seq, qual, parents, row, profile, fragments=None):
    if row["decision"]["source"] != "cross":
        return {"status": "non_cross"}
    final = row["final"]
    path = _path(final, parents)
    ranges = final.get("ranges")
    if path is None or not isinstance(ranges, (tuple, list)) or not ranges:
        return {"status": "unresolved_path", "reason": "missing_unique_path_or_ranges"}
    p, q = (parents[name] for name in path)
    geometry = _candidates(p, q, ranges)
    if isinstance(geometry, dict):
        return geometry
    end, baseline, groups = geometry
    major = q if end == "5p" else p
    result = dict(end=end, parents=list(path), major_parent=path[end == "5p"],
                  baseline_point=list(baseline), template_count=len(groups))
    if not seq or not major or len(seq) != len(qual) or any(v < 33 or v > 126 for v in qual):
        return dict(result, status="unsupported", reason="invalid_read_quality_or_major")
    ranked = []
    try:
        for template, points in groups.items():
            delta = abs(len(seq)-len(template))
            if not template or delta+8 > 96:
                raise ValueError("template_length_budget")
            ed = _distance(seq, template)
            drift = min(96, max(12, delta+8, ed+4))
            value, _ = score_single_parent_hmm(seq, qual, template, profile, drift=drift)
            value = float(value)
            if not math.isfinite(value) or value <= -1e8:
                raise ValueError("invalid_hmm_score")
            ranked.append((-value, ed, sorted(points), template))
        ranked.sort()
        neg_score, ed, points, template = ranked[0]
        gap = ranked[1][0]-neg_score if len(ranked) > 1 else None
        # All pairs for an identical template have the same x-y offset.
        middle_twice = points[0][0]+points[-1][0]
        rep = min(points, key=lambda pt: (abs(2*pt[0]-middle_twice), pt))
        weak_gap = gap is not None and gap < math.log(3)
        unprotected = baseline if weak_gap else rep
        guard = _guard_junction_variant(final, fragments, path, baseline)
        result.update(best_score=-neg_score, score_gap=gap, coordinates=list(map(list, points)),
                      suggested_point=list(rep), unprotected_point=list(unprotected),
                      junction_variant_guard=guard, baseline_retained=weak_gap or guard,
                      selected_point=list(baseline if guard else unprotected))
        sites = _sites(seq, qual, template, major, rep[0], end)
        major_ed = _distance(seq, major)
        gains = _stress(seq, template, major, end)
    except (ValueError, TypeError, ArithmeticError, RuntimeError, IndexError) as exc:
        return dict(result, status="unsupported", reason=str(exc) or type(exc).__name__)
    matches = [s["position"] for s in sites if s["q"] >= 15 and s["read"] == s["template"]]
    contradictions = [s["position"] for s in sites if s["q"] >= 15 and s["read"] == s["major"]]
    low = sum(s["q"] < 15 and s["read"] == s["template"] for s in sites)
    spread = matches[-1]-matches[0] if matches else 0
    first, last = _median(qual[:75]), _median(qual[-75:])
    end_q = first if end == "5p" else last
    gain = major_ed-ed
    checks = dict(three_high_matches=len(matches) >= 3, spread_ge_5=spread >= 5,
                  no_high_contradictions=not contradictions, global_gain_ge_3=gain >= 3,
                  stress_gains_ge_3=min(gains.values()) >= 3)
    risks = dict(two_low_matches=low >= 2, low_end_quality=end_q < 15,
                 high_contradiction=bool(contradictions), nonpositive_stress=min(gains.values()) <= 0)
    status = "inconclusive"
    if all(checks.values()):
        status = "switch_supported"
    elif not matches and any(risks.values()):
        status = "error_prone"
    return dict(result, status=status, support_checks=checks, error_indicators=risks,
                sites=sites, informative=len(sites), high_matches=matches,
                high_contradictions=contradictions, low_template_matches=low, spread=spread,
                first75_median_q=first, last75_median_q=last, interior_median_q=_median(qual[75:-75]),
                template_ed=ed, major_ed=major_ed, ed_gain=gain, stress_gains=gains)
