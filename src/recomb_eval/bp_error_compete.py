"""Optional short-arm error competition on ordered bp_local_donor scores."""

import argparse
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from statistics import median

from . import bp_donor_joint as dj
from . import bp_joint_arms as arms
from . import bp_local_donor as ld
from . import bp_path_review as path
from . import bp_qcal as qc
from . import bp_stability as stability
from .bp_adaptive_q import coordinates


FIELDS = ("id", "parents", "source", "call", "ranges", "selected_point",
          "ranked_point", "path_probability", "exact_probability", "status")
STATE = None
MAX_VARIANT_TRIALS = 16384
PATH_TEMPLATE_BUDGET = 512
JOIN_RADIUS = 20
LAST_START = 100
DONOR_VETOES = {
    "rival_alias", "insufficient_edit_support", "insufficient_donor_gain",
    "displayed_competition", "truncated_competition", "geometry",
    "width_or_gap", "junction", "panel_alias", "intact_alternative",
    "single_parent_gap", "identical_pair_alternative",
}
L3, L10, L30, L50, L100 = map(math.log, (3, 10, 30, 50, 100))
require = path._require


def _points(ranges):
    return {tuple(p) for p in coordinates(ranges)}


def _side(point, right):
    x, y = point
    five, three = 1 <= x <= 96, 1 <= len(right) - y <= 96
    if five != three:
        return "5p" if five else "3p"


def _groups(call, parents):
    left, right = (parents[n] for n in call["parents"])
    require(call.get("ranked_point") is not None, "missing_rank")
    # This also validates synchronized intervals and bounds their expansion.
    _, groups = path._groups(left, right, call["ranges"])
    points = _points(call["ranges"])
    pt = qc._point(call["ranked_point"])
    require(pt is not None and tuple(pt) in points, "rank_outside_ranges")
    selected = call["selected_point"]
    require(selected is None or tuple(qc._point(selected)) in points,
            "selection_outside_ranges")
    end = _side(pt, right)
    require(end and all(_side(p, right) == end for p in points), "end_unresolved")
    x, y = pt
    return groups, end, left[:x] + right[y:]


class Fits:
    def __init__(self, seq, qual, profile):
        self.seq = seq
        self.qual = qual
        self.robust = bytes(max(40, min(51, q)) for q in qual)
        self.upper_qual = bytes(min(51, q) for q in qual)
        self.profile = profile
        self.cache = {}
        self.upper_cache = {}

    def score(self, t):
        if t not in self.cache:
            ed = ld._default_distance(self.seq, t)
            scores = [path._fit(self.seq, q, t, self.profile, ed)
                      for q in (self.qual, self.robust)]
            require(all(math.isfinite(v) for v in scores), "nonfinite_fit")
            self.cache[t] = dict(ed=ed, native=scores[0], robust=scores[1])
        return self.cache[t]

    def upper_score(self, t):
        if t not in self.upper_cache:
            ed = self.score(t)["ed"]
            ll = path._fit(self.seq, self.upper_qual, t, self.profile, ed)
            require(math.isfinite(ll), "nonfinite_upper_fit")
            self.upper_cache[t] = ll
        return self.upper_cache[t]


def _path_budget(count, stage, audit):
    audit.update(template_count=count, template_budget=PATH_TEMPLATE_BUDGET)
    require(count <= PATH_TEMPLATE_BUDGET, f"{stage}_hmm_budget")


def _lead(a, others):
    rows = list(others)
    require(rows, "missing_comparator")
    result = {k: a[k] - max(r[k] for r in rows) for k in ("native", "robust")}
    require(all(math.isfinite(v) for v in result.values()), "nonfinite_margin")
    result["saved"] = min(r["ed"] for r in rows) - a["ed"]
    return result


def _passes(delta, native, robust):
    return delta["native"] >= native and delta["robust"] >= robust


def _placement(call, parents, refs, pair, point, end, template):
    left, right = (parents[n] for n in pair)
    x, y = point
    require(left[:x] + right[y:] == template, "placement_mismatch")
    span = list(path._span(left, right, x, y))
    points = _points([span])
    require(points and all(_side(p, right) == end for p in points), "geometry")
    require(stability._fits(_points(call["ranges"]), points), "width_or_gap")
    require(not dj._at_junction(span, dj._boundaries(refs, pair)), "junction")
    aliases = path._aliases(template, parents, {n: s[::-1] for n, s in parents.items()})
    require(path._unique(aliases, pair), "panel_alias")
    reason = arms._alternative(template, {(n, 0): s for n, s in parents.items()}, pair)
    require(not reason, reason or "panel_alternative")
    return span, list(path._representative(points))


def _placed(old, pair, span, point, formal):
    result = dict(old, parents=list(pair), ranges=[span], ranked_point=point,
                  selected_point=point if formal else None, exact_probability=None)
    if list(pair) != old["parents"]:
        result.update(path_probability=None, call="ambiguous", status="donor_reassigned")
    return result


def _rival(row, parents):
    templates = set()
    for alias in row["aliases"]:
        p, m = alias["parents"]
        a, b, c, d = alias["range"]
        left, right = parents[p], parents[m]
        require(0 < a <= b <= len(left) and 0 <= c <= d < len(right)
                and b - a == d - c and left[a:b] == right[c:d], "invalid_alias")
        templates.add(left[:a] + right[c:])
    require(len(templates) == 1, "inconsistent_displayed_template")
    return templates.pop()


def _donor(old, local, parents, refs, fits, audit):
    groups, end, ranked = _groups(old, parents)
    if end != "5p" or local["risk"] not in {"strong_rival", "fragile", "crowded"}:
        audit["reason"] = "outside_donor_review"
        return old
    rows = local["rivals"]
    require(0 < len(rows) <= ld.DISPLAY, "missing_or_invalid_rivals")
    templates = [_rival(r, parents) for r in rows]
    t = templates[0]
    proposal = rows[0]["aliases"][0]
    pair = tuple(proposal["parents"])
    incumbent = fits.score(ranked)
    top = fits.score(t)
    delta = _lead(top, [incumbent])
    audit.update(proposal=proposal, ranked=incumbent, proposed=top, versus_ranked=delta,
                 quality_sensitive=(delta["native"] * delta["robust"] <= 0 or
                                    abs(delta["robust"]) < abs(delta["native"])))
    if local["risk"] != "strong_rival":
        audit["reason"] = "quality_sensitivity_only"
        return old
    original = tuple(old["parents"])
    same = set(groups)
    same.update(s for s, _, _ in dj._independent(
        fits.seq, parents, original, end, incumbent["ed"], slack=1))
    _path_budget(len(same.union(templates)), "donor", audit)
    active = _lead(top, (fits.score(s) for s in same))
    audit["versus_same_donor"] = active
    require(pair[1] == original[1] and pair[0] not in original, "invalid_swap")
    require(all(tuple(a["parents"]) == pair for a in rows[0]["aliases"]), "rival_alias")
    require(delta["saved"] >= 2 and active["saved"] >= 2, "insufficient_edit_support")
    require(_passes(active, L30, L10), "insufficient_donor_gain")
    others = [fits.score(s) for s in templates[1:] if s != t]
    lead = _lead(top, others) if others else None
    audit["versus_displayed"] = lead
    require(not lead or _passes(lead, L3, L3), "displayed_competition")
    margin = rows[-1]["margin"] - rows[0]["margin"]
    require(math.isfinite(margin), "nonfinite_display_margin")
    require(not local["truncated"] or margin > L3, "truncated_competition")
    a, _, c, _ = proposal["range"]
    span, point = _placement(old, parents, refs, pair, (a, c), end, t)
    formal = old["selected_point"] is not None or (
        span[0] == span[1] and active["native"] >= L100 and
        (not lead or _passes(lead, L10, L10)) and
        (not local["truncated"] or margin > L10))
    audit["reason"] = "changed_donor"
    return _placed(old, pair, span, point, formal)


def _columns(read, template, reverse=False):
    """Global alignment columns in original oriented byte coordinates."""
    step = -1 if reverse else 1
    r, t = read[::step], template[::step]
    points, ops = path.burst._alignment(r, t)
    for (i, j), (ni, nj), op in zip(points[:-1], points[1:], ops, strict=True):
        ri = (len(read) - 1 - i if reverse else i) if ni != i else None
        tj = (len(template) - 1 - j if reverse else j) if nj != j else None
        boundary = len(read) - i if reverse else i
        yield ri, tj, boundary, op


def _errors(read, template, reverse):
    # Score a deletion at its interbase boundary, separately from a base error.
    return {(i, boundary if i is None else i)
            for i, _, boundary, op in _columns(read, template, reverse) if op != "="}


def _markers(read, quality, cross, gap):
    sites = set()
    for reverse in (False, True):
        errors = _errors(read, gap, reverse) - _errors(read, cross, reverse)
        for i, j in errors:
            if i is None:
                sites.update(k for k in (j - 1, j) if 0 <= k < len(read))
            else:
                sites.add(i)
    qs = [quality[i] - 33 for i in sorted(sites)]
    weak = bool(qs and max(sites) - min(sites) < 18 and median(qs) <= 12 and max(qs) < 18)
    return dict(positions=sorted(sites), qualities=qs, localized_low_q=weak)


def _deletions(read, major, deficit, cross_ed, *, limit=None):
    lengths = set(range(deficit - 2, deficit + 3))
    observed = len(major) - len(read)
    if observed > 0 and abs(observed - deficit) <= 3:
        lengths.add(observed)
    # For a given loss size, all candidates share the suffix after the
    # last possible substituted base. (size, prefix) is an exact sequence
    # key, including for parents shorter than this prefix.
    prefix_end = LAST_START + JOIN_RADIUS + 1
    suffix = {size: major[prefix_end + size:] for size in lengths}
    pure = defaultdict(list)
    for size in sorted(lengths):
        for start in range(1, min(LAST_START, len(major) - size) + 1):
            prefix = major[:start] + major[start + size:prefix_end + size]
            pure[size, prefix].append(start)
    distances = {key: path._ed(read, key[1] + suffix[key[0]], k=cross_ed + 3)
                 for key in pure}
    best = min((v for v in distances.values() if v >= 0), default=-1)
    costs = {}
    placements = defaultdict(set)
    trials = 0
    for (size, prefix), cost in distances.items():
        if not 0 <= cost <= best + 1:
            continue
        key = size, prefix
        starts = pure[key]
        costs[key] = cost
        if cost <= cross_ed + 1:
            placements[key].update((s, size, None, None) for s in starts)
        joins = defaultdict(list)
        for s in starts:
            for j in range(max(0, s - JOIN_RADIUS), min(len(prefix), s + JOIN_RADIUS + 1)):
                joins[j].append(s)
        for j, near in joins.items():
            trials += 3
            require(trials <= MAX_VARIANT_TRIALS, "gap_variant_budget")
            for base in b"ACGT":
                if base == prefix[j]:
                    continue
                alt = prefix[:j] + bytes([base]) + prefix[j + 1:]
                key = size, alt
                if key not in costs:
                    costs[key] = path._ed(read, alt + suffix[size], k=cross_ed + 1)
                if 0 <= costs[key] <= cross_ed + 1:
                    placements[key].update((s, size, j, chr(base)) for s in near)
    floor = min((costs[key] for key in placements), default=-1)
    retained = [key for key in placements if costs[key] <= floor + 1]
    require(limit is None or len(retained) <= limit, "gap_hmm_budget")
    return {prefix + suffix[size]: placements[size, prefix] for size, prefix in retained}


def _gap(call, parents, fits, audit):
    groups, end, _ = _groups(call, parents)
    _, name, _, major, step = dj._orientation(parents, call["parents"], end)
    read = fits.seq[::step]
    quality = fits.qual[::step]
    audit.update(end=end, major=name, comparisons=[], cross_templates=len(groups),
                 substitutions="hypotheses")
    pool = set()
    searches = []
    for cross in sorted(groups):
        deficit = len(major) - len(cross)
        if not 3 <= deficit <= 90:
            searches.append((cross, {}))
            continue
        variants = _deletions(read, major, deficit, ld._default_distance(fits.seq, cross),
                              limit=128)
        pool.update(t[::step] for t in variants)
        require(len(pool.union(groups)) <= 128, "gap_hmm_budget")
        searches.append((cross, variants))
    outcomes = []
    for cross, variants in searches:
        comparison = dict(cross_ranges=[list(path._span(*(parents[n] for n in
                          call["parents"]), *path._representative(groups[cross])))],
                          controls=[])
        audit["comparisons"].append(comparison)
        if not variants:
            comparison["reason"] = "no_applicable_competitive_control"
            outcomes.append(False)
            continue
        baseline = fits.score(cross)
        comparison["cross"] = baseline
        best = max(fits.score(t[::step])["native"] for t in variants)
        decisions = []
        for t, placements in sorted(variants.items()):
            score = fits.score(t[::step])
            delta = _lead(score, [baseline])
            row = dict(score=score, delta=delta,
                       placements=sorted(placements, key=lambda a: (
                           a[0], a[1], -1 if a[2] is None else a[2], a[3] or "")))
            comparison["controls"].append(row)
            if score["native"] != best:
                continue
            decisive = delta["saved"] >= 1 and _passes(delta, L10, L10)
            close = (abs(delta["native"]) <= L10 and abs(delta["robust"]) <= L10
                     and delta["saved"] >= -1)
            markers = _markers(read, quality, cross[::step], t)
            # Delta is control minus cross. Recheck only when the floor
            # takes a native-close comparison outside the band toward cross.
            if (markers["localized_low_q"] and len(markers["qualities"]) == 1
                    and markers["qualities"][0] < 7 and delta["saved"] >= -1
                    and abs(delta["native"]) <= L10
                    and -L30 <= delta["robust"] < -L10):
                cross_ll = fits.upper_score(cross)
                control_ll = fits.upper_score(t[::step])
                upper_delta = control_ll - cross_ll
                require(math.isfinite(upper_delta), "nonfinite_upper_margin")
                close = abs(upper_delta) <= L10
                row["upper_only"] = dict(cross=cross_ll, control=control_ll,
                                         delta=upper_delta, close=close)
            row.update(markers=markers, outcome="decisive" if decisive else
                       "ambiguous_low_q" if close and markers["localized_low_q"]
                       else "retain_cross")
            decisions.append(row["outcome"] != "retain_cross")
        outcomes.append(all(decisions))
    if len(groups) > 1:
        audit.update(reason="multiple_cross_templates_retained",
                     templates_with_competing_control=sum(outcomes))
        return call
    if outcomes and all(outcomes):
        audit["reason"] = "gap_competes"
        return dict(call, source="uncertain", status="uncertain", call="ambiguous",
                    parents=[], ranges=[], selected_point=None, ranked_point=None,
                    path_probability=None, exact_probability=None)
    audit["reason"] = "retain_cross"
    return call


def _local_check(call, parents, end, fits):
    probe = dict(call)
    step = 1 if end == "5p" else -1
    if step == -1:
        p, m = probe["parents"]
        x, y = probe["ranked_point"]
        probe.update(parents=[m, p], ranked_point=[len(parents[m])-y, len(parents[p])-x])
        parents = {n: v[::-1] for n, v in parents.items()}
    return ld.review(probe, "5p", fits.seq[::step], fits.qual[::step], parents,
                     fits.profile, ())


def _joint(old, local, parents, refs, fits, audit):
    groups, end, ranked = _groups(old, parents)
    require(local["risk"] != "incomplete", "incomplete_local")
    require(local["risk"] != "unreviewed" or
            (end == "3p" and local.get("reason") == "other_end"), "skipped_local_qc")
    pair = tuple(old["parents"])
    major = parents[pair[1 if end == "5p" else 0]]
    ranked_ed = fits.score(ranked)["ed"]
    independent = dj._independent(fits.seq, parents, pair, end, ranked_ed + 2, slack=2)
    points = {t: path._representative(pts) for t, pts in groups.items()}
    points.update({t: pt for t, _, pt in independent})
    _path_budget(len(points), "joint", audit)
    rows = {t: fits.score(t) for t in points}
    left, right = (parents[n] for n in pair)
    audit["templates"] = [dict(score=rows[t], range=list(path._span(left, right, *pt)),
                               incumbent=t in groups) for t, pt in points.items()]
    t = min(rows, key=lambda s: (-rows[s]["native"], rows[s]["ed"], s))
    proposal = rows[t]
    competitors = [row for s, row in rows.items() if s != t]
    lead = _lead(proposal, competitors) if competitors else None
    audit.update(proposed=proposal, versus_others=lead)
    require(any(s == t for s, _, _ in independent), "no_independent_winner")
    if lead:
        require(_passes(lead, L10, L3), "competing_placement")
    span, point = _placement(old, parents, refs, pair, points[t], end, t)
    require(abs(len(t) - len(major)) >= 3, "neutral_length")
    was_selected = old["selected_point"] is not None
    same = t in groups
    if same:
        require(not was_selected and t == ranked and _points(old["ranges"]) == {tuple(point)}
                and span[0] == span[1], "incumbent_retained")
    else:
        delta = _lead(proposal, (rows[s] for s in groups))
        audit["versus_active"] = delta
        neutral = any(abs(len(s) - len(major)) <= 1 for s in groups)
        bounds = dj._boundaries(refs, pair)
        junction = any(dj._at_junction(r, bounds) for r in old["ranges"])
        minimum = 3 if neutral else 2 if junction else 1
        audit.update(incumbent_junction=junction, required_ed_saved=minimum)
        require(delta["saved"] >= minimum and _passes(delta, L50, L10),
                "insufficient_coordinate_gain")
    candidate = _placed(old, pair, span, point, was_selected)
    promote = False
    if not was_selected and span[0] == span[1]:
        promotable = (lead is not None and local["risk"] in {"separated", "unreviewed"}
                      and ld._default_distance(fits.seq, major) - proposal["ed"] >= 6)
        if promotable:
            check = audit["local_at_proposal"] = _local_check(candidate, parents, end, fits)
            require(check["risk"] != "incomplete", "local_recheck_incomplete")
            require(check["risk"] in ld.REVIEWED, "local_recheck_skipped")
            promote = check["risk"] == "separated"
        if same and not promote:
            audit["reason"] = "promotion_guard"
            return old
    gap_audit = audit["gap_at_proposal"] = {}
    checked = _gap(candidate, parents, fits, gap_audit)
    require(checked["source"] == "cross", "proposed_gap_competes")
    require(gap_audit.get("reason") == "retain_cross", "proposed_gap_incomplete")
    if promote:
        candidate["selected_point"] = point
    candidate["status"] = "promoted_point" if promote else "coordinates_revised"
    audit["reason"] = "selected_singleton" if same else "revised_coordinates"
    return candidate


def _init(refs, model):
    global STATE
    from .bp_pipeline_v3 import default_phred_profile_v3
    parents = {n: b"".join(s.encode("ascii") if isinstance(s, str) else s for s in frags)
               for n, frags in refs.items()}
    STATE = parents, refs, model, default_phred_profile_v3()


def _review(item):
    score, meta, seq, qual = item
    parents, refs, model, profile = STATE
    applied = ld.apply(score, model)
    old = {k: applied[k] for k in FIELDS}
    local = score["local"]
    audit = dict(score_id=score["id"], base_id=score["base"]["id"],
                 fallback_id=score["fallback"]["id"], fastq_id=qc._id(meta),
                 local_risk=local["risk"])
    result = dict(id=score["id"], old=old, donor=old, gap=old, joint=old, audit=audit)
    stage = "eligibility"
    try:
        detail = audit[stage] = {}
        require(old["source"] == "cross" and old["status"] in ld.ACCEPTED and
                ld._pair(old["parents"]), "no_confirmed_cross")
        require(meta.get("scope_flags") in ([], ()), "missing_or_flagged_scope")
        for record in (applied, meta, score["base"]):
            require(not path._junction(record) and not str(record.get("call", "")).upper()
                    .startswith("J+"), "explicit_junction")
        require(local["risk"] != "incomplete", "incomplete_local")
        require(isinstance(seq, bytes) and 0 < len(seq) <= 8192 and not seq.strip(b"ACGT")
                and isinstance(qual, bytes) and len(seq) == len(qual)
                and 33 <= min(qual) <= max(qual) <= 126, "invalid_read")
        require(profile is not None and 0 < len(parents) <= 64 and all(
            0 < len(p) <= 8192 and not p.strip(b"ACGT") for p in parents.values()),
            "invalid_panel")
        _, end, _ = _groups(old, parents)
        if local["risk"] == "unreviewed":
            require(end == "3p" and local.get("reason") == "other_end", "skipped_local_qc")
        else:
            require(end == "5p", "conflicting_local_orientation")
        fits = Fits(seq, qual, profile)
        detail.update(reason="eligible", end=end)
        stage = "donor"
        detail = audit[stage] = {}
        try:
            donor = _donor(old, local, parents, refs, fits, detail)
        except path._Incomplete as exc:
            if str(exc) not in DONOR_VETOES:
                raise
            detail["reason"] = str(exc)
            donor = old
        result["donor"] = donor
        stage = "gap"
        detail = audit[stage] = {}
        gap = _gap(donor, parents, fits, detail)
        require(detail.get("reason") in {"gap_competes", "retain_cross",
                                         "multiple_cross_templates_retained"}, "gap_incomplete")
        result.update(gap=gap, joint=gap)
        stage = "joint"
        detail = audit[stage] = {}
        if gap["parents"] == old["parents"]:
            result["joint"] = _joint(gap, local, parents, refs, fits, detail)
        else:
            detail["reason"] = "original_pair_not_retained"
    except path._Incomplete as exc:
        detail["reason"] = str(exc)
        audit["stopped_at"] = stage
    except Exception as exc:
        detail.update(reason="incomplete", error=f"{type(exc).__name__}: {exc}")
        audit["stopped_at"] = stage
    return result


def _items(scores, jobs):
    seen = set()
    for score, (meta, seq, qual, _) in zip(scores, jobs, strict=True):
        ld._match(score, meta, seen)
        ident = qc._id(score)
        if any(qc._id(score[k]) != ident for k in ("base", "fallback")):
            raise ValueError(f"inconsistent nested ID at {ident}")
        yield score, meta, seq, qual


def main(argv=None):
    from .bp_compete_cli import _jobs
    from .bp_pipeline_v3 import _fragment_count
    from .io_preprocess import iter_fastq
    from .reference import load_design_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "model", "fastq", "manifest", "calls", "background", "out"):
        parser.add_argument("--" + name, type=Path, required=name not in ("calls", "background"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("workers must be positive")
    for key, src in vars(args).items():
        if key != "out" and isinstance(src, Path) and (src.resolve() == args.out.resolve()
                or src.exists() and args.out.exists() and src.samefile(args.out)):
            parser.error("out must differ from inputs")
    model = ld.validate(ld._load(args.model))
    design = load_design_manifest(args.manifest, num_fragments=_fragment_count(args.manifest))
    refs = {c.construct_id: c.fragments for c in design.constructs}
    if args.background:
        from .bp_shared_background import condition
        refs, _, _ = condition(refs, args.background)
    calls = qc._rows(args.calls) if args.calls else None
    items = _items(qc._rows(args.scores), _jobs(iter_fastq(args.fastq), calls))
    with qc._output(args.out) as stream:
        if args.workers == 1:
            _init(refs, model)
            for row in map(_review, items):
                ld._write(stream, row)
        else:
            with ProcessPoolExecutor(args.workers, initializer=_init,
                                     initargs=(refs, model)) as pool:
                while batch := list(islice(items, args.workers * 8)):
                    for row in pool.map(_review, batch, chunksize=2):
                        ld._write(stream, row)


if __name__ == "__main__":
    main()
