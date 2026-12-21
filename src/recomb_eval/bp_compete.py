"""Relative scores for hypotheses about one oriented, untrimmed core interval."""
import math
import re
from statistics import median

import edlib

from .bp_compete_candidates import generate
from .bp_cut_hmm import score_single_parent_hmm
from .bp_pipeline_v3 import default_phred_profile_v3


KINDS = ("single", "deletion", "junction", "internal")
CROSS = {"junction", "internal"}
STAGES = ("edit", "quality", "full")
# Keep all templates within this many global edits of the winner, plus the
# nearest single(s). A length difference is already a lower bound on global ED.
ED_WINDOW = 4
MAX_HMM = 64
MAX_DRIFT = 48
MAX_SINGLE_DRIFT = 160
DEFAULT_VARIANT_PRIOR = 1e-3
MIN_ARM = 5
CLASS_GAP = math.log(20)
MIN_MEDIAN_Q = 10


def _ed(a, b, k=-1):
    return edlib.align(a, b, mode="NW", task="distance", k=k)["editDistance"]


def _empty(why):
    return dict(call="unknown", source="uncertain", possible=[], parents=[],
                reason=why, left=None, right=None, ranges=[], ranks=[],
                best_score=None, class_scores={}, gap=None, compatible=[],
                counts={}, score_units=None, variant_sites=[], variant_scores=[])


def _mean_log(values):
    peak = max(values)
    return peak + math.log(sum(math.exp(x - peak) for x in values) / len(values))


def _geometry(key, native):
    kind, parents, left, right = key
    if kind == "single":
        return [], {kind}, None
    a, b = native[parents[0]], native[parents[-1]]
    lo, hi = 0, 0
    while left + lo > 0 and right + lo > 0 and a[left+lo-1] == b[right+lo-1]:
        lo -= 1
    while left + hi < len(a) and right + hi < len(b) and a[left+hi] == b[right+hi]:
        hi += 1
    span = [left+lo, left+hi, right+lo, right+hi]
    # Across simultaneous shifts, the two arm lengths change in opposite directions.
    balance = (len(b) - right - left) // 2
    d = max(lo, min(hi, balance))
    arm = max(min(left + s, len(b) - right - s) for s in {d, min(hi, d + 1)})
    return [span], {kind}, arm


def _shift_kinds(key, span, refs):
    _, (p, q), left, right = key
    a = b = 0
    junctions = set()
    for x, y in zip(refs[p][:-1], refs[q][:-1]):
        a += len(x)
        b += len(y)
        if a-left == b-right and span[0] <= a <= span[1]:
            junctions.add(a)
    kinds = {"junction"} if junctions else set()
    if len(junctions) < span[1] - span[0] + 1:
        kinds.add("internal")
    return kinds


def _variant_alternatives(seq, qual, template, prior):
    """Score each isolated alternate separately against an unchanged template."""
    cigar = edlib.align(seq, template, mode="NW", task="path")["cigar"] or ""
    ops = re.findall(r"(\d+)([=XID])", cigar)
    pos = ref_pos = 0
    sites = []
    for i, (n, op) in enumerate(ops):
        n = int(n)
        flanks = ops[max(0, i-1):i] + ops[i+1:i+2]
        if (op == "X" and n == 1 and flanks
                and all(o == "=" and int(s) >= 3 for s, o in flanks)
                and seq[pos] in b"ACGT" and template[ref_pos] in b"ACGT"):
            err = 10 ** (-(qual[pos]-33) / 10)
            # The factors 1/3 for the specific alternate and specific error cancel.
            odds = math.log(prior / (1-prior)) + math.log(max(1e-300, 1-err)) - math.log(err)
            sites.append(dict(site=pos, parent_site=ref_pos, ref=chr(template[ref_pos]),
                              alt=chr(seq[pos]), log_odds=odds))
        if op != "I":
            ref_pos += n
        if op != "D":
            pos += n
    return sites


def _boundary_rivals(top, parents, refs, native):
    p, q = parents
    left = right = 0
    for a, b in zip(refs[p][:-1], refs[q][:-1]):
        left += len(a)
        right += len(b)
        boundary = native[p][:left] + native[q][right:]
        if len(top) == len(boundary) and _ed(top, boundary, 1) == 1:
            yield ("junction", parents, left, right)


def _run(seq, qual, refs, profile, hints, stages, variant_prior):
    if not 0 < variant_prior < 1:
        raise ValueError("variant_prior must lie strictly between zero and one")
    if not seq or len(seq) != len(qual) or any(q < 33 or q > 126 for q in qual):
        return {s: _empty("empty core or invalid Phred+33 qualities") for s in stages}
    native = {p: b"".join(parts) for p, parts in refs.items()}
    suppressed = 0
    nested_null = 0
    groups = {}
    for c in generate(seq, refs, hints):
        key = (c["kind"], tuple(c["parents"]), c["left"], c["right"])
        if key[0] in CROSS:
            p, q = key[1]
            a, b = native[p], native[q]
            spans, _, arm = _geometry(key, native)
            lo, hi, rlo, rhi = spans[0]
            terminal = lo == 0 or rlo == 0 or hi == len(a) or rhi == len(b)
            aliases = p != q and a == b
            nested = terminal and c["template"] in (a, b)
            # A real design boundary with sufficient arms can reproduce the
            # complete parent exactly. Keep both mechanisms in that case.
            boundary = False
            if nested and arm >= MIN_ARM and not aliases:
                ex = ey = 0
                for sx, sy in zip(refs[p][:-1], refs[q][:-1]):
                    ex += len(sx)
                    ey += len(sy)
                    if (lo <= ex <= hi and ex - lo == ey - rlo
                            and min(ex, len(b) - ey) >= MIN_ARM):
                        boundary = True
                        break
            if arm < MIN_ARM or (nested and not (boundary or aliases)):
                suppressed += 1
                nested_null += int(nested)
                continue
        groups.setdefault(c["template"], set()).add(key)
    if not groups:
        output = {s: _empty("no candidate in generator range") for s in stages}
        for r in output.values():
            r["counts"].update(suppressed_cross=suppressed, suppressed_nested_null=nested_null)
        return output
    dist = {t: _ed(seq, t) for t in groups}
    floor = min(dist.values())
    singles = {t for t, keys in groups.items() if any(k[0] == "single" for k in keys)}
    single_ed = min((dist[t] for t in singles), default=None)
    near = [t for t in groups if dist[t] <= floor + ED_WINDOW
            or (t in singles and dist[t] == single_ed)]
    ll, zfit = {}, {}
    dominated = {t for t in near if t in singles and dist[t] > floor + ED_WINDOW
                 and abs(len(seq) - len(t)) > MAX_DRIFT}
    hmm_templates = [t for t in near if t not in dominated]
    if any(s != "edit" for s in stages) and len(hmm_templates) <= MAX_HMM:
        profile = default_phred_profile_v3() if profile is None else profile
        for t in hmm_templates:
            drift = max(8, abs(len(seq)-len(t)) + 8, min(32, dist[t] + 4))
            limit = MAX_SINGLE_DRIFT if t in singles and dist[t] == single_ed else MAX_DRIFT
            if drift <= limit:
                v, z = score_single_parent_hmm(seq, qual, t, profile, drift=drift)
                if math.isfinite(v) and v > -1e8 and math.isfinite(z):
                    ll[t], zfit[t] = float(v), float(z)
    output = {}
    for stage in stages:
        edit = stage == "edit"
        values = {t: -dist[t] for t in near} if edit else ll
        r = output[stage] = _empty("no usable score")
        r.update(score_units="negative global edits" if edit else "relative log likelihood",
                 counts=dict(distinct=len(groups), retained=len(near), scored=len(values),
                             suppressed_cross=suppressed, suppressed_nested_null=nested_null,
                             dominated_single_pruned=0 if edit else len(dominated),
                             competitive_unscored=sum(dist[t] <= floor + ED_WINDOW
                                                      and t not in values for t in near)),
                 best_single_ed=single_ed, best_ed=floor,
                 single_scored=bool(singles.intersection(values)), variant_sites=[])
        if not values:
            if len(hmm_templates) > MAX_HMM:
                r["reason"] = "competitive shortlist exceeds scoring budget"
            continue
        by_kind = {k: sorted({t for t in values if any(x[0] == k for x in groups[t])},
                             key=lambda t: (-values[t], dist[t], t)) for k in KINDS}
        scores = {k: (values[ts[0]] if edit else _mean_log([values[t] for t in ts]))
                  for k, ts in by_kind.items() if ts}
        order = sorted(scores, key=lambda k: (-scores[k], KINDS.index(k)))
        # Report class means, but do not dilute a strong template by adding weak
        # alternatives of its own class in the full competition.
        win = (max(order, key=lambda k: values[by_kind[k][0]])
               if stage == "full" else order[0])
        top = by_kind[win][0]
        key = min(x for x in groups[top] if x[0] == win)
        _, parents, left, right = key
        ranges, kinds, arm = _geometry(key, native)
        if win in CROSS:
            kinds |= _shift_kinds(key, ranges[0], refs)
        gap = scores[order[0]]-scores[order[1]] if len(order) > 1 else None
        r.update(call=win, parents=list(parents), left=left, right=right, ranges=ranges,
                 best_score=values[top], class_scores=scores, gap=gap,
                 ranks=[dict(kind=k, score=scores[k], best=values[by_kind[k][0]],
                             distinct=len(by_kind[k]), ed=dist[by_kind[k][0]]) for k in order],
                 gof_z=zfit.get(top) if not edit else None)
        compatible = set(groups[top])
        reasons = []
        if stage == "full":
            for k in order:
                for t in by_kind[k]:
                    # A single strong rival can survive dilution of its class mean.
                    if values[t] >= values[top]-CLASS_GAP:
                        compatible.update(groups[t])
            r["variant_prior"] = variant_prior
            rivals = []
            for t in sorted(singles.intersection(values)):
                if dist[t] > floor + ED_WINDOW:
                    continue
                assignments = sorted(x for x in groups[t] if x[0] == "single")
                for alt in _variant_alternatives(seq, qual, t, variant_prior):
                    score = values[t] + alt["log_odds"]
                    r["variant_scores"].append(dict(
                        alt, score=score, reference_score=values[t],
                        parents=[x[1][0] for x in assignments]))
                    # An exact switch and a one-substitution version of a single
                    # can be sequence-identical. Switch priors are unspecified.
                    equivalent = (win in CROSS and len(top) == len(t)
                                  and top == t[:alt["parent_site"]]
                                  + alt["alt"].encode("ascii") + t[alt["parent_site"]+1:])
                    if score >= values[top]-CLASS_GAP or equivalent:
                        rivals.append((score, alt, assignments))
            if rivals:
                # Each score assumes one substitution, never a combination of sites.
                best = max(item[0] for item in rivals)
                retained = [item for item in rivals if item[0] >= best-CLASS_GAP]
                for _, _, assignments in retained:
                    compatible.update(assignments)
                r["variant_sites"] = sorted({alt["site"] for _, alt, _ in retained})
                if win in CROSS:
                    reasons.append("competing single-parent substitution")
            if win in CROSS:
                for path in sorted({x[1] for x in groups[top] if x[0] in CROSS}):
                    boundaries = list(_boundary_rivals(top, path, refs, native))
                    if boundaries:
                        compatible.update(boundaries)
                        kinds.add("junction+variant")
                        reasons.append("design boundary plus one substitution fits the switch template")
        kinds.update(x[0] for x in compatible)
        donors = {x[1] for x in compatible}
        r["compatible"] = [dict(kind=k, parents=list(p), left=l, right=h)
                           for k, p, l, h in sorted(compatible)]
        r["source"] = ("cross" if kinds <= CROSS | {"junction+variant"} else
                       "single" if kinds <= {"single", "deletion"} else "uncertain")
        if len(donors) == 1 and stage == "full":
            spans = set()
            for placement in sorted(compatible):
                placement_ranges, _, _ = _geometry(placement, native)
                spans.update(map(tuple, placement_ranges))
                if placement[0] in CROSS:
                    kinds.update(_shift_kinds(placement, placement_ranges[0], refs))
            r["ranges"] = [list(span) for span in sorted(spans)]
            if len(spans) > 1:
                r.update(left=None, right=None)
                # Positional uncertainty alone leaves the mechanism intact.
        if len(donors) > 1:
            r.update(parents=[], left=None, right=None, ranges=[])
            reasons.append("multiple compatible parent assignments")
        possible = set(kinds)
        if stage == "full" and "single" in kinds and r["variant_sites"]:
            possible.add("variant")
        r["possible"] = sorted(possible)
        if stage != "full":
            r["reason"] = "forced edit baseline" if edit else "highest class mean log likelihood"
            continue
        if win == "junction":
            r["possible"] = sorted(possible | {"internal+variant"})
        if len(kinds) > 1:
            reasons.append("compatible mechanisms or equivalent endpoint shifts")
        if r["counts"]["competitive_unscored"] or not singles:
            r.update(call="unknown", source="uncertain", reason="incomplete competitive or single scoring")
        elif median(qual)-33 < MIN_MEDIAN_Q or dist[top] > max(2, .15*len(seq)) or (
                dist[top] > 1 and zfit[top] > 6):
            r.update(call="unknown", source="uncertain", reason="low quality or poor overall fit")
        elif win == "deletion" and arm is not None and arm < MIN_ARM:
            r.update(call="ambiguous", source="uncertain", reason="insufficient observable arm")
        elif reasons:
            r.update(call="ambiguous", reason="; ".join(dict.fromkeys(reasons)))
        elif possible == {"single", "variant"}:
            # A reported variant is one candidate SNV on a single parent.
            # Multiple sites or additional edits do not establish that model.
            unique_snv = (dist[top] == 1 and len(r["variant_sites"]) == 1
                          and all(alt["log_odds"] > 0 for _, alt, _ in retained))
            r.update(call="variant" if unique_snv else "ambiguous",
                     reason=("one candidate substitution favored over read error under the specified prior"
                             if unique_snv else "single-parent mismatch mechanism unresolved"))
        elif win == "single" and any(top == native[p] for v in r["variant_scores"]
                                     for p in v["parents"]):
            r.update(call="ambiguous", possible=["single", "variant"],
                     reason="isolated mismatch with insufficient substitution support")
        else:
            r["reason"] = ("mechanism supported with multiple compatible placement ranges"
                           if len(r["ranges"]) > 1
                           else "structurally compatible within scored candidates")
    return output


def infer(seq, qual, refs, *, profile=None, hints=(), stage="full", variant_prior=DEFAULT_VARIANT_PRIOR):
    if stage not in STAGES:
        raise ValueError("stage must be edit, quality, or full")
    return _run(seq, qual, refs, profile, hints, (stage,), variant_prior)[stage]


def infer_stages(seq, qual, refs, *, profile=None, hints=(), variant_prior=DEFAULT_VARIANT_PRIOR):
    return _run(seq, qual, refs, profile, hints, STAGES, variant_prior)
