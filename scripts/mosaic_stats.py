"""Paired, block-level gates and all-read/event descriptive denominators."""

import hashlib
import math
from collections import Counter, defaultdict

from mosaic_evidence import covered
from mosaic_outputs import ABSTAIN, YES


def rate(a, b):
    return {"n": a, "denominator": b, "rate": a/b if b else None}


def score_support(truth, data, lo, hi):
    fields = ("complete", "bounded", "unscored", "lower", "upper", "lower_at_positive", "upper_at_negative")
    strata = defaultdict(lambda: dict.fromkeys(fields, 0))
    decided = Counter()
    blockers = set()
    for rid, t in truth.items():
        p = data.get(rid, {})
        kind = t["kind"]
        s = strata[kind+"/"+t["error"]]
        bounds = p.get("delta_bounds", {})
        s["complete" if p.get("delta") is not None else "bounded" if bounds else "unscored"] += 1
        for side in bounds:
            s[side] += 1
        if bounds.get("lower", -math.inf) >= hi:
            s["lower_at_positive"] += 1
            if not t["events"]:
                blockers.add(kind+"_bounded_negative_at_positive")
        s["upper_at_negative"] += bounds.get("upper", math.inf) <= lo
        if kind in ("deletion", "multi_deletion"):
            decided[kind] += p.get("decision") in (YES, "not_detected")
    blockers.update(k+"_all_abstained" for k, count in decided.items() if not count)
    return dict(strata), sorted(blockers)


def reported_coverage_issue(new, old):
    n, b = new["denominator"], old["denominator"]
    if not n or not b:
        return "all_reported_coverage_undefined"
    if 100*(old["n"]*n-new["n"]*b) > n*b:
        return "all_reported_coverage_drop_exceeds_margin"
    return None


def measure(truth, predictions, aliases):
    totals, matrix = Counter(), Counter()
    sizes, spans, claims = [], [], []
    strata = defaultdict(Counter)
    event_strata = defaultdict(Counter)
    events, reads = {}, {}
    extra = 0
    for rid, t in truth.items():
        p = predictions.get(rid, {})
        d = p.get("decision", ABSTAIN)
        pos = bool(t["events"])
        if pos and not t["equals_panel_parent"]:
            totals["observable_positive"] += 1
            totals["observable_detected"] += int(d == YES)
        totals["positives" if pos else "negatives"] += 1
        totals["tp" if pos else "fp"] += int(d == YES)
        totals["positive_abstain" if pos else "negative_abstain"] += int(d == ABSTAIN)
        totals["missing_rows"] += int(not p)
        totals["unknown_count"] += int(p.get("unknown", False))
        reads[rid] = int(d == YES)
        for key in ("kind", "error", "loss", "pattern", "strand"):
            st = strata[f"{key}={t[key]}"]
            st[("positive/" if pos else "negative/")+d] += 1
        called = p.get("events", {})
        matched = 0
        for e in t["events"]:
            k = e["index"]
            a = called.get(k, {})
            match = (a.get("strand") == t["strand"] and a.get("left") in aliases[e["left"]]
                     and a.get("right") in aliases[e["right"]])
            matched += int(match)
            ranges = a.get("ranges", []) if match else []
            size = sum(y-x+1 for x, y in ranges)
            loc = a.get("location", ABSTAIN) if match else "missing"
            loss_span = t.get("deletion")
            across_loss = bool(loss_span and loss_span[0] <= e["clean_cut"] <= loss_span[1])
            hit = not across_loss and any(x <= e["cut"] <= y for x, y in ranges)
            observable = e["location"] != ABSTAIN and not t["equals_panel_parent"]
            correct = bool(observable and match and loc == e["location"])
            complete = observable and match and covered(e["equivalent_oriented"], ranges)
            events[rid, k] = dict(hit=int(hit), assigned=int(bool(size)), width=size,
                                  complete=int(complete), correct=int(correct), observable=observable,
                                  definite=loc in ("interior_only", "junction_only"),
                                  label=loc, expected=e["location"])
            matrix[e["location"]+"/"+loc] += 1
            for label in (t["error"], "loss="+t["loss"], "pattern="+t["pattern"],
                          "shared_length="+str(e["equivalent_clean"][1]-e["equivalent_clean"][0])):
                st = event_strata[label]
                st["truth"] += 1
                st["matched"] += int(match)
                st["assigned"] += int(bool(size))
                st["hit"] += int(hit)
                st["observable"] += int(observable)
                st["complete_set"] += int(complete)
                st["classified_correctly"] += int(correct)
            if size:
                claims.append((size, hit))
                sizes.append(size)
                spans.append(ranges[-1][1]-ranges[0][0]+1)
        for k, call in called.items():
            e = events.get((rid, k))
            if e and e["assigned"]:
                continue
            width = sum(y-x+1 for x, y in call["ranges"])
            if width:
                claims.append((width, False))
        extra += len(called)-matched
        totals["matched"] += matched
    n, f = len(events), totals["fp"]
    hit = sum(e["hit"] for e in events.values())
    a = len(sizes)
    positive, negative = totals["positives"], totals["negatives"]
    abstain = totals["positive_abstain"] + totals["negative_abstain"]
    curves = {}
    for width in (1, 3, 10, 30, 100, math.inf):
        sub = [hit for w, hit in claims if w <= width]
        assigned = sum(0 < e["width"] <= width for e in events.values())
        curves[str(width)] = dict(coverage=rate(assigned, n),
                                  coordinate_risk=rate(len(sub)-sum(sub), len(sub)))
    def quantiles(values):
        ordered = sorted(values)
        return [ordered[round((len(ordered)-1)*q)] for q in (0, .5, .95, 1)] if ordered else []
    observable_events = [e for e in events.values() if e["observable"]]
    complete_sets = sum(e["complete"] for e in observable_events)
    report = dict(counts=dict(totals), sensitivity=rate(totals["tp"], positive),
                  observable_sensitivity=rate(totals["observable_detected"], totals["observable_positive"]),
                  complete_equivalence_coverage=rate(complete_sets, len(observable_events)),
                  complete_equivalence_assigned=rate(complete_sets, sum(e["assigned"] for e in observable_events)),
                  fpr=rate(f, negative), fpr_decided=rate(f, negative-totals["negative_abstain"]),
                  abstain=rate(abstain, len(truth)), decided=rate(len(truth)-abstain, len(truth)),
                  event_recall=rate(totals["matched"], n), missing_events=n-totals["matched"],
                  extra_events=extra, assigned=rate(a, n), coverage_all=rate(hit, n),
                  coverage_assigned=rate(hit, a), coverage_all_reported=rate(hit, len(claims)),
                  width_min_med_p95_max=quantiles([w for w, _ in claims]),
                  span_min_med_p95_max=quantiles(spans), confusion=dict(matrix),
                  risk_coverage=curves, read_strata=dict(strata), event_strata=dict(event_strata))
    return report, reads, events


def upper(k, n, alpha):
    """One-sided Clopper-Pearson upper bound via monotone binomial CDF inversion."""
    if not n or k == n:
        return 1.
    if not k:
        return -math.expm1(math.log(alpha)/n)
    logs = [math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1) for i in range(k+1)]
    lo, hi = 0., 1.
    for _ in range(52):
        p = (lo+hi)/2
        terms = [v+i*math.log(p)+(n-i)*math.log1p(-p) for i, v in enumerate(logs)]
        m = max(terms)
        log_cdf = m+math.log(sum(math.exp(x-m) for x in terms))
        if log_cdf > math.log(alpha):
            lo = p
        else:
            hi = p
    return hi


def interval(k, n, tail):
    if not n:
        return 0., 1.
    return 1-upper(n-k, n, tail), upper(k, n, tail)


def paired(pairs, alpha):
    n = len(pairs)
    plus = sum(x > y for x, y in pairs)
    minus = sum(x < y for x, y in pairs)
    a, b = interval(plus, n, alpha/4)
    c, d = interval(minus, n, alpha/4)
    return [a-d, b-c]


def representatives(items):
    """Hash-select one truth unit per disjoint donor block, before inspecting calls."""
    chosen = {}
    for block, key in items:
        rank = hashlib.sha256(repr(key).encode()).digest()
        if block not in chosen or rank < chosen[block][0]:
            chosen[block] = (rank, key)
    return [key for rank, key in chosen.values()]


def conditional(new, old, keys, alpha):
    # Let H denote an assigned hit, A an assignment and p_b baseline conditional coverage.
    # Difference = [E(H_n-H_b) - p_b E(A_n-A_b)] / E(A_n).
    hits = [(new[k]["hit"], old[k]["hit"]) for k in keys]
    assigned = [(new[k]["assigned"], old[k]["assigned"]) for k in keys]
    hn, hb = [sum(side) for side in zip(*assigned)] if assigned else (0, 0)
    if not min(hn, hb):
        return [-1., 1.]
    h = paired(hits, alpha/3)
    a = paired(assigned, alpha/3)
    den = interval(hn, len(keys), alpha/6)
    if den[0] <= 0:
        return [-1., 1.]
    nums = [h[0]-max(0, a[1]), h[1]-min(0, a[0])]
    vals = [x/y for x in nums for y in den]
    return [max(-1., min(vals)), min(1., max(vals))]


def compare(truth, new_reads, old_reads, new, old):
    alpha = .05/7
    gates = {}

    def gate(name, keys, bounds, margin, strict=False, pairs=None):
        passes = bounds[0] > margin if strict else bounds[0] >= margin
        fails = bounds[1] <= margin if strict else bounds[1] < margin
        gates[name] = dict(independent_blocks=len(keys), interval=bounds, minimum=margin,
                           representatives=keys,
                           status="PASS" if passes else "FAIL" if fails else "INCONCLUSIVE")
        if pairs is not None:
            gates[name]["paired_counts"] = dict(Counter(f"{int(a)},{int(b)}" for a, b in pairs))

    for kind in ("intact", "deletion", "switch"):
        keys = representatives((t["block"], rid) for rid, t in truth.items()
                               if not t.get("reused_intact_control")
                               if t["kind"] == kind and (kind != "switch" or not t["equals_panel_parent"]))
        pairs = [(new_reads[k], old_reads[k]) for k in keys]
        if kind != "switch":
            pairs = [(b, a) for a, b in pairs]
        gate(kind, keys, paired(pairs, alpha), -.01 if kind == "switch" else -.005, pairs=pairs)
    keys = representatives((truth[r]["block"], (r, k)) for r, k in new)
    gate("coverage_assigned", keys, conditional(new, old, keys, alpha), -.01)
    for group in ("interior", "with_loss"):
        keys = representatives((truth[r]["block"], (r, k)) for (r, k), e in new.items()
                               if e["observable"] and (e["expected"] == "interior_only"
                               if group == "interior" else truth[r]["deletion"] is not None))
        pairs = [(new[k]["correct"], old[k]["correct"]) for k in keys]
        gate(group+"_classification_gain", keys, paired(pairs, alpha), 0., True, pairs)
    shared = [k for k in new if new[k]["assigned"] and old[k]["assigned"]]
    keys = representatives((truth[k[0]]["block"], k) for k in shared)
    pairs = [(new[k]["width"] < old[k]["width"], new[k]["width"] > old[k]["width"])
             for k in keys]
    gate("common_width_net_improvement", keys, paired(pairs, alpha), 0., pairs=pairs)
    broad = []
    for (r, k), e in new.items():
        if e["definite"] and not old[r, k]["definite"]:
            points = truth[r]["events"][k-1]["equivalent_oriented"]
            cap = old[r, k]["width"] or sum(hi-lo+1 for lo, hi in points)
            if not e["assigned"] or e["width"] > cap:
                broad.append([r, k])
    common = {}
    for label, data in (("mosaic", new), ("baseline", old)):
        observable = [k for k in shared if data[k]["observable"]]
        points = sum(data[k]["width"] for k in shared)
        common[label] = dict(points=points, mean_width=points/len(shared) if shared else None,
                             incomplete_set_risk=rate(sum(1-data[k]["complete"] for k in observable),
                                                      len(observable)),
                             coordinate_error=rate(sum(1-data[k]["hit"] for k in shared), len(shared)))
    status = {g["status"] for g in gates.values()}
    decision = ("FAIL" if broad or "FAIL" in status else
                "INCONCLUSIVE" if "INCONCLUSIVE" in status else "PASS")
    return dict(status=decision, gates=gates, broadened_new_definite=broad, common=common,
                alpha_per_gate=alpha, common_events=len(shared))
