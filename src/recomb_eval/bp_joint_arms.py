"""Conservative joint search of independent native terminal coordinates."""

from copy import deepcopy
from math import isfinite, log
from statistics import median

import edlib

from .bp_arm_blocks import _mapping, analyze
from .bp_cut_hmm import score_single_parent_hmm
from .bp_offset_review import _common, _ed, _span
from .bp_terminal import _sites


GAIN = log(20)


def _prefix(query, target):
    if not query:
        return 0, (0,)
    hit = edlib.align(query, target, mode="SHW", task="locations")
    return hit["editDistance"], tuple(last + 1 for _, last in hit["locations"])


def _search(seq, panel, major_id, ceiling, *, slack=1, min_arm=12):
    major = panel[major_id]
    best, null, rows = float("inf"), _ed(seq, major), []
    for end in ("5p", "3p"):
        read = seq if end == "5p" else seq[::-1]
        oriented = panel if end == "5p" else {k: v[::-1] for k, v in panel.items()}
        opposite = oriented[major_id][::-1]
        suffix = read[::-1]
        limit = min(90, len(read) // 3)
        tails = {}
        for j in range(min(110, len(read) // 3) + 1):
            cost, coords = _prefix(suffix[:len(read) - j], opposite)
            tails[j] = cost, coords
            null = min(null, cost + _prefix(read[:j], oriented[major_id])[0])
        for donor, ref in oriented.items():
            if donor[0] == major_id[0]:
                continue
            if tails[limit][0] + _prefix(read[:min_arm], ref)[0] > ceiling:
                continue
            local, hits = float("inf"), []
            for j in range(min_arm, limit + 1):
                head, ends = _prefix(read[:j], ref)
                tail, starts = tails[j]
                cost = head + tail
                if cost <= local + slack:
                    hits.append((cost, end, donor, ends, starts))
                local = min(local, cost)
            best = min(best, local)
            rows.extend(row for row in hits if row[0] <= local + slack)
    templates = {}
    for cost, end, donor, ends, starts in rows:
        if cost > best + slack:
            continue
        for u in ends:
            if not min_arm <= u <= 96:
                continue
            for v in starts:
                if abs(u + v - len(major)) < 3:
                    continue
                if end == "5p":
                    p, q, x, y = donor, major_id, u, len(major) - v
                else:
                    p, q, x, y = major_id, donor, v, len(panel[donor]) - u
                template = panel[p][:x] + panel[q][y:]
                templates.setdefault(template, set()).add((p, q, x, y, end))
                if len(templates) > 384:
                    return None, null
    if templates and len(seq) > len(major):
        reversed_major, reversed_seq = major[::-1], seq[::-1]
        for parent, read, opposite_parent, opposite_read in (
            (major, seq, reversed_major, reversed_seq),
            (reversed_major, reversed_seq, major, seq),
        ):
            for j in range(min(110, len(parent) // 3) + 1):
                if null == 0:
                    break
                head = _ed(parent[:j], read, mode="SHW") if j else 0
                if head >= null:
                    continue
                # Independent end fits allow any intervening read sequence.
                # Overlap can only make this competitor more conservative.
                tail = _ed(opposite_parent[:len(parent) - j], opposite_read, mode="SHW")
                null = min(null, head + tail)
    return templates, null


def _alternative(template, panel, pair):
    lengths = {}
    reverse = template[::-1]
    for key, ref in panel.items():
        a, b = _common(template, ref), _common(reverse, ref[::-1])
        if _ed(template, ref, k=1) in (0, 1):
            return "intact_alternative"
        if a + b >= min(len(ref), len(template)):
            if len(ref) != len(template):
                return "single_parent_gap"
        lengths[key] = min(a, len(template) - 1), min(b, len(template) - 1)
    for p, (a, _) in lengths.items():
        for q, (_, b) in lengths.items():
            if (p[0], q[0]) != pair and a + b >= len(template):
                return "identical_pair_alternative"
    return None


def _soft_markers(sites):
    blocks = []
    positions = []
    previous = None
    strong_against = False
    seen = set()
    for site in sorted(sites, key=lambda s: s["position"]):
        pos, q = site["position"], site["q"]
        read, template, major = site["read"], site["template"], site["major"]
        if q < 7 or template == major or pos in seen:
            continue
        seen.add(pos)
        error = max(0.001, 10 ** (-q / 10))
        weight = log(3 * (1 - error) / error)
        if read == template:
            positions.append(pos)
        elif read == major:
            weight = -weight
            strong_against |= q >= 15
        else:
            weight = 0.0
        if previous is None or pos - previous > 3:
            blocks.append(dict(start=pos, end=pos, score=0.0))
        blocks[-1]["end"] = pos
        blocks[-1]["score"] += weight
        previous = pos
    for block in blocks:
        block["score"] = max(-log(30), min(log(30), block["score"]))
    score = sum(b["score"] for b in blocks)
    passes = (not strong_against and sum(b["score"] > 0 for b in blocks) >= 2
              and positions[-1] - positions[0] >= 6 and score >= log(100))
    return dict(score=score, clusters=blocks, passes=passes,
                strong_against=strong_against, support_count=len(positions))


def _native_soft(seq, qual, template, major, end, cut, null_gain):
    forward = _mapping(template, seq, reverse=False)
    backward = _mapping(template, seq, reverse=True)
    if end == "5p":
        offset = 0
        arm = range(min(cut, len(major)))
    else:
        offset = len(major) - len(template)
        arm = range(max(cut, -offset), len(template))
    sites = []
    for i in arm:
        alt, ref = template[i], major[i + offset]
        pos = forward[i]
        if (alt == ref or alt not in b"ACGT" or ref not in b"ACGT"
                or pos is None or pos != backward[i]):
            continue
        sites.append(dict(position=pos, q=qual[pos] - 33, read=chr(seq[pos]),
                          template=chr(alt), major=chr(ref)))
    markers = _soft_markers(sites)
    markers.update(null_gain=null_gain,
                   eligible=(markers["passes"] and markers["support_count"] >= 3
                             and null_gain >= 3))
    return markers


def refine(seq, qual, refs, raw, final, profile, soft=False):
    result = deepcopy(final)
    audit = result["joint"] = {"status": "unchanged", "eligible": False}

    def stop(reason):
        audit["reason"] = reason
        return result

    if raw.get("scope_flags"):
        return stop("scope_flags")
    if (not isinstance(seq, bytes) or not isinstance(qual, bytes)
            or len(seq) < 240 or len(seq) != len(qual) or seq.strip(b"ACGT")
            or min(qual) < 33 or max(qual) > 126 or median(qual) < 43):
        return stop("read_filter")
    old = raw.get("best_ed")
    if old is None or not isfinite(old) or old < 2:
        return stop("baseline_ed")
    prior_cross = final.get("source") == "cross"
    if final.get("call") in ("J", "junction") or (
        prior_cross and any(v == "J" or "junction" in str(v).lower()
                            for v in final.get("possible", []))
    ):
        return stop("prior_junction")
    if prior_cross and (len(final.get("parents") or []) != 2 or not final.get("ranges")):
        return stop("prior_cross")
    panel = {(name, 0): b"".join(fragments) for name, fragments in refs.items()}
    core = seq[100:-100]
    ranked = sorted((_ed(core, ref, mode="HW"), key) for key, ref in panel.items())
    if len(ranked) < 2 or ranked[1][0] - ranked[0][0] < 5:
        return stop("long_parent_ambiguous")
    key = ranked[0][1]
    major = panel[key]
    if abs(len(seq) - len(major)) < 4 or _ed(seq, major) < 6:
        return stop("long_parent_fit")
    audit["eligible"] = True
    # Allow the competitive one-edit band at the optimization boundary.
    templates, null = _search(seq, panel, key, old - 2 + 1)
    audit["null_ed"] = null
    if templates is None:
        return stop("template_cap")
    if not templates:
        return stop("no_split")
    distances = {t: _ed(seq, t) for t in templates}
    best = min(distances.values())
    competitive = sorted(t for t, ed in distances.items() if ed <= best + 1)
    if len(competitive) > 48:
        return stop("hmm_cap")
    intact = min(_ed(seq, ref) for ref in panel.values())
    previous_single = raw.get("best_single_ed")
    if previous_single is not None and previous_single >= 0:
        intact = min(intact, previous_single)
    allowed = min(0.12 * len(seq), intact - 6, null - 3, old - 2)
    strict_allowed = allowed
    if soft:
        allowed = min(0.12 * len(seq), intact - 4, null - 2, old - 1)
    if best > allowed:
        return stop("insufficient_ed_gain")
    fits = []
    for t in competitive:
        ed = distances[t]
        drift = max(12, abs(len(seq) - len(t)) + 8, min(40, ed + 4))
        ll, z = score_single_parent_hmm(seq, qual, t, profile, drift=drift)
        if (ll is None or z is None or not isfinite(ll) or not isfinite(z)
                or ll <= -1e8):
            return stop("invalid_fit")
        fits.append((ll, t, z))
    fits.sort(key=lambda item: (-item[0], distances[item[1]], item[1]))
    ll, winner, z = fits[0]
    credible = [t for score, t, _ in fits if ll - score <= GAIN]
    pairs = {(p[0], q[0]) for t in credible for p, q, *_ in templates[t]}
    if len(pairs) != 1:
        return stop("ordered_pair_tie")
    pair = pairs.pop()
    if prior_cross and tuple(final["parents"]) != pair:
        return stop("prior_cross")
    for t in credible:
        reason = _alternative(t, panel, pair)
        if reason:
            return stop(reason)
    old_ll = raw.get("best_score")
    relaxed = distances[winner] > strict_allowed
    if relaxed and (old_ll is None or not isinstance(old_ll, (int, float))
                    or not isfinite(old_ll) or old_ll <= -1e8
                    or ll - old_ll < log(100)):
        audit.update(soft_required=True, soft_baseline_ll=old_ll if isinstance(
            old_ll, (int, float)) and isfinite(old_ll) else None)
        return stop("insufficient_fit")
    if (z > 6 or distances[winner] > allowed or
            (old_ll is not None and isfinite(old_ll) and old_ll > -1e8
             and ll - old_ll < GAIN)):
        return stop("insufficient_fit")
    ranges, placements = [], []
    for t in credible:
        for p, q, x, y, end in sorted(templates[t]):
            span = list(_span(panel[p], panel[q], x, y))
            if span not in ranges:
                ranges.append(span)
                placements.append(dict(parents=list(pair), point=[x, y], range=span, end=end))
    # Keep the evidence on the first displayed placement of the winning sequence.
    p, q, cut, _, end = min(templates[winner])
    evidence = analyze(seq, qual, winner, major, end, cut)
    sites = _sites(seq, qual, winner, major, cut, end)
    positions = sorted({s["position"] for s in sites if s["q"] >= 15
                        and s["read"] == s["template"] != s["major"]})
    against = sorted({s["position"] for s in sites if s["q"] >= 15
                      and s["read"] == s["major"] != s["template"]})
    audit.update(evidence=evidence, substitution_positions=positions,
                 contradicting_positions=against,
                 ed=distances[winner], intact_ed=intact, ll=ll, z=z)
    stable = (len(positions) >= 3 and positions[-1] - positions[0] >= 5
              and any(b - a >= 4 for a, b in zip(positions, positions[1:])))
    native = (evidence.get("native", {}).get("strong", False)
              and null - distances[winner] >= 4)
    strict_markers = evidence["independent_support"] >= 2 or stable or native
    if soft:
        markers = _soft_markers(sites)
        native_soft = _native_soft(seq, qual, winner, major, end, cut, null - distances[winner])
        audit.update(soft_markers=markers, native_soft=native_soft,
                     soft_required=relaxed or not strict_markers)
    if against or evidence["contradict"]:
        return stop("contradicting_markers")
    if soft and audit["soft_required"]:
        if markers["strong_against"] or native_soft["strong_against"]:
            return stop("contradicting_markers")
        if not (markers["passes"] or native_soft["eligible"]):
            return stop("insufficient_markers")
    elif not strict_markers:
        return stop("insufficient_markers")
    if prior_cross:
        left, right = panel[p], panel[q]
        for span in final["ranges"]:
            a, _, c, _ = span
            if not (0 <= a <= len(left) and 0 <= c <= len(right)):
                return stop("prior_span_fit")
            if _ed(seq, left[:a] + right[c:]) - distances[winner] < 2:
                return stop("prior_span_fit")
            if min(a, len(right) - c) > 96:
                return stop("prior_nonterminal")
            if list(span) not in ranges:
                ranges.append(list(span))
    audit.update(status="accepted", placements=placements,
                 baseline={k: deepcopy(v) for k, v in final.items() if k in (
                     "source", "call", "parents", "ranges", "possible", "alternatives",
                     "reasons", "offset_status", "cross_placements") or "hint" in k})
    return dict(source="cross", call="ambiguous", parents=list(pair), ranges=ranges,
                possible=["offset_switch", "boundary_uncertain"], joint=audit,
                reasons=[], alternatives=[], variant_candidate=False,
                offset_status="boundary_uncertain", molecular_origin="unresolved",
                cross_placements=len(ranges))
