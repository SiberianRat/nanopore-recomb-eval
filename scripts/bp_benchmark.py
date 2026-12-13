"""Audit frozen per-read holdout predictions from the repository root.

    python scripts/bp_benchmark.py --truth truth.jsonl --chain DIR --prof PROF_DIR
        --local local.jsonl --joint joint.jsonl --cal final.jsonl --out fresh_folder

Enter the command on one line. Both directories supply reads.tsv. DIR also supplies
events.tsv and chain_candidates.tsv. Use a new or empty output directory.
Truth enters only the evaluator. All read-level inputs must cover the same IDs.
Event matching takes an immediate equal pair and skips truth on a mismatch tie.
Width counts integer interbase positions in the union. Equivalent hits require
intersection. The truth generator's hidden flag includes boundary losses.
Blank metrics have zero denominator. Chain range-only calls have no point estimate.
Deletion length errors assume truth intervals and joins have corresponding order.
Template endpoint recall requires both endpoints within 5 bp on the correct strand.
Reconstructed template coordinates can shift even when the read join is correct.
Pooled counts and rates summarize dependent noise repeats and omit Wilson intervals.
Calibration evaluates the supplied scenario-specific probabilities without re-tuning.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np


STATES = {"detected": "D", "not_detected": "N", "insufficient_evidence": "U"}
LOSSES = ("none", "hidden", "touch", "close", "mid", "far", "double", "single")
PROBS = ("p_read", "p_event", "p_visible_given_event", "p_within5", "p_joint5",
         "p_junction")
SCORES = ("event_score", "visible_score", "local_score", "junction_score")
STAGES = ("formal", "marker", "review", "local", "joint", "cal90", "cal95")


def integer(value):
    if type(value) is not int or value < 0:
        raise ValueError(f"expected a nonnegative integer, got {value!r}")
    return value


def ranges(value):
    intervals = []
    for a, b in value:
        if integer(a) > integer(b):
            raise ValueError(f"reversed interval {(a, b)}")
        intervals.append((a, b))
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def align(xs, ys, cost):
    """Maximize ordered matches, minimize total cost, then prefer earliest indices."""
    below = [(0, 0, ())] * (len(ys) + 1)
    for i in reversed(range(len(xs))):
        row = below.copy()
        for j in reversed(range(len(ys))):
            best = min(below[j], row[j + 1])
            delta = cost(xs[i], ys[j])
            if delta is not None:
                n, dist, pairs = below[j + 1]
                best = min(best, (n - 1, dist + delta, ((i, j),) + pairs))
            row[j] = best
        below = row
    return below[0][2]


def source(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix == ".tsv":
            yield from csv.DictReader(f, delimiter="\t")
        else:
            for line in f:
                yield json.loads(line)


def indexed(path, ids=None):
    rows = {}
    for r in source(path):
        k = r["id"]
        if not isinstance(k, str) or not k or k in rows:
            raise ValueError(f"{path}: empty, invalid or duplicate ID {k!r}")
        rows[k] = r
    if ids is not None and rows.keys() != ids:
        raise ValueError(f"{path}: missing {len(ids - rows.keys())}, extra {len(rows.keys() - ids)} IDs")
    return rows


def flag(x):
    return {"0": False, "1": True}[x]


def candidates(path, ids, formal):
    by_id = defaultdict(dict)
    for r in source(path):
        k, idx = r["id"], int(r["index"])
        if k not in ids or idx in by_id[k]:
            raise ValueError(f"{path}: unknown read or duplicate event {(k, idx)}")
        by_id[k][idx] = r
    groups = {}
    for k, entries in by_id.items():
        ordered = [entries[i] for i in sorted(entries)]
        groups[k] = [r for r in ordered if not formal or flag(r["counted"])]
    return groups


def chain_record(k, state, rows, column):
    events = []
    for r in rows:
        e = dict.fromkeys(SCORES)
        e.update(left=r["left_parent"], right=r["right_parent"], details={"index": int(r["index"])},
                 strand=r["position_strand"], point=None,
                 ranges=ranges(json.loads(r[column] or "[]") or []))
        events.append(e)
    strands = {e["strand"] for e in events}
    return dict(id=k, state=state, strand=next(iter(strands)) if len(strands) == 1 else None,
                events=events, deletions=[], read_score=float(state == "D"))


def groups(t):
    yield "all"
    if t["kind"] == "switch":
        yield "positive"
        if t["loss"] != "none":
            yield "positive_with_loss"
        yield "positive_" + t["loss"]
    else:
        yield "pure_deletion"
        yield "pure_deletion_" + ("one" if t["kind"] == "deletion" else "double")


def ratio(a, b):
    return a / b if b else None


def wilson(k, n):
    if not n:
        return None, None
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0, center - half), min(1, center + half)


class Tables:
    def __init__(self, out, stack):
        self.out, self.stack, self.writers = out, stack, {}

    def row(self, name, values):
        if name not in self.writers:
            f = self.stack.enter_context((self.out / (name + ".tsv")).open(
                "w", encoding="utf-8", newline=""))
            writer = csv.DictWriter(f, fieldnames=list(values), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            self.writers[name] = writer
        self.writers[name].writerow(values)


def dump(x):
    return json.dumps(x, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def match_events(truth, pred, truth_strand, pred_strand):
    expected = [(truth_strand, e["left"], e["right"]) for e in truth]
    called = [(e.get("strand", pred_strand), e["left"], e["right"]) for e in pred]
    n, m = len(expected), len(called)
    lengths = [[0] * (m + 1) for _ in range(n + 1)]
    for i in reversed(range(n)):
        for j in reversed(range(m)):
            if expected[i] == called[j]:
                lengths[i][j] = 1 + lengths[i + 1][j + 1]
            else:
                lengths[i][j] = max(lengths[i + 1][j], lengths[i][j + 1])

    i = j = 0
    pairs = []
    while i < n and j < m:
        if expected[i] == called[j]:
            pairs.append((i, j))
            i += 1
            j += 1
        elif lengths[i + 1][j] >= lengths[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def assess(t, rec, stage, tables, calibrate):
    truth = t["events"]
    pred = rec["events"]
    pairs = match_events(truth, pred, t["strand"], rec["strand"])
    by_pred = {j: i for i, j in pairs}
    assigned = set(by_pred.values())
    counts = Counter(dict.fromkeys(("issued", "matched_visible_issued", "hidden_issued", "true_hits",
                                    "equal_hits", "exact_points", "within5", "issued_points"), 0))
    counts.update(total_truth=len(truth), visible=sum(not a["hidden"] for a in truth))
    widths = []
    audits = [(by_pred.get(j), j) for j in range(len(pred))]
    audits.extend((i, None) for i in range(len(truth)) if i not in assigned)
    for i, j in audits:
        a = truth[i] if i is not None else None
        b = pred[j] if j is not None else {}
        field = {"cal90": "cut_sets_90", "cal95": "cut_sets_95"}.get(stage, "ranges")
        rr = ranges(b[field] or []) if j is not None else []
        point = b.get("point")
        if point is not None:
            integer(point)
        matched = i is not None and j is not None
        visible = matched and not a["hidden"]
        issued = bool(rr)
        width = sum(hi - lo + 1 for lo, hi in rr)
        if issued:
            widths.append(width)
        hit = visible and any(lo <= a["cut"] <= hi for lo, hi in rr)
        eq = visible and any(lo <= end and start <= hi for lo, hi in rr
                             for start, end in a["equivalent_oriented"])
        pe = visible and point is not None
        exact = pe and point == a["cut"]
        near = pe and abs(point - a["cut"]) <= 5
        counts.update(issued=int(issued), matched_visible_issued=int(visible and issued),
                      hidden_issued=int(matched and a["hidden"] and issued),
                      true_hits=int(hit), equal_hits=int(eq), exact_points=int(exact),
                      within5=int(near), issued_points=int(point is not None))
        if stage == "cal90" and j is not None:
            outcomes = (matched, visible if matched else None, near if pe else None,
                        near if point is not None else None,
                        a["generating_type"] == "J" if visible else None)
            for key, y in zip(PROBS[1:], outcomes):
                calibrate(key, b.get(key), y)
        tables.row("event_details", dict(id=t["id"], error=t["error"], loss=t["loss"],
                   stage=stage, state=rec["state"], truth_index=i, prediction_index=j,
                   truth_strand=t["strand"], prediction_strand=b.get("strand", rec["strand"]) if b else None,
                   truth_event=dump(a), prediction=dump(b) if b else None,
                   issued_ranges=dump(rr), width=width, matched=int(matched),
                   true_hit=int(hit), equal_hit=int(eq), exact=int(exact), within5=int(near)))
    return counts, widths


def template_endpoint_hits(intervals, rec, strand):
    endpoints = []
    for d in rec["deletions"]:
        if not isinstance(d, dict) or d.get("strand", rec["strand"]) != strand:
            continue
        lo, hi = d.get("template_lo"), d.get("template_hi")
        if lo is not None and hi is not None and integer(lo) <= integer(hi):
            endpoints.append((lo, hi))
    neighbors = [[j for j, (lo, hi) in enumerate(endpoints)
                  if abs(a - lo) <= 5 and abs(b - hi) <= 5]
                 for a, b in intervals]
    owner = {}

    def assign(i, seen):
        for j in neighbors[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or assign(owner[j], seen):
                owner[j] = i
                return True
        return False

    return sum(assign(i, set()) for i in range(len(intervals)))


def deletion_metrics(t, rec):
    joins = t["joins"]
    intervals = t["deletions"]
    pred = []
    for d in rec["deletions"]:
        if not isinstance(d, dict):
            continue
        pos = d.get("join", d.get("point"))
        if pos is not None:
            pred.append((integer(pos), d))
    xs = sorted(enumerate(joins), key=lambda x: x[1])
    pred.sort(key=lambda x: x[0])
    def cost(x, y):
        delta = abs(x[1] - y[0])
        if delta <= 5 and y[1].get("strand", rec["strand"]) == t["strand"]:
            return delta
        return None
    pairs = align(xs, pred, cost)
    c = Counter(truth_joins=len(joins), predictions=len(rec["deletions"]), locatable=len(pred),
                join_hits=len(pairs), length_n=0, length_abs_sum=0, length_signed_sum=0)
    c["truth_deletions"] = len(intervals)
    c["template_endpoint_hits"] = template_endpoint_hits(intervals, rec, t["strand"])
    for i, j in pairs:
        d = pred[j][1]
        length = d.get("length", d.get("deleted_len"))
        if length is not None and len(intervals) == len(joins):
            a, b = intervals[xs[i][0]]
            delta = integer(length) - (b - a)
            c.update(length_n=1, length_abs_sum=abs(delta), length_signed_sum=delta)
    return c


def calibration_bins():
    return np.zeros((10, 4), dtype=float)


def observe(arr, p, y):
    if p is None or y is None:
        return
    if type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError(f"invalid probability {p!r}")
    arr[min(int(10 * p), 9)] += (1, p, int(y), (p - int(y)) ** 2)


def write_cal(tables, stats):
    for (noise, key), arr in sorted(stats.items()):
        n, sp, sy, se = arr.sum(axis=0)
        freq = ratio(sy, n)
        ece = ratio(np.abs(arr[:, 1] - arr[:, 2]).sum(), n)
        meta = dict(error=noise, probability=key)
        tables.row("reliability", dict(meta, n=int(n), mean_prediction=ratio(sp, n),
                   observed=freq, ece=ece, brier=ratio(se, n),
                   constant_brier=freq * (1 - freq) if n else None))
        for i, (m, p, y, _) in enumerate(arr):
            tables.row("bins", dict(meta, bin_lo=i / 10, bin_hi=(i + 1) / 10, n=int(m),
                                    mean_prediction=ratio(p, m), observed=ratio(y, m)))


def summarize(tables, det, loc, deletions):
    for (noise, group, method), c in sorted(det.items()):
        n = sum(c.values())
        row = dict(error=noise, stratum=group, method=method, n=n)
        for s in "DNU":
            row[s] = c[s]
            row[s + "_rate"] = ratio(c[s], n)
            interval = wilson(c[s], n) if noise != "pooled" else (None, None)
            row[s + "_lo95"], row[s + "_hi95"] = interval
        tables.row("detection", row)
    for (noise, group, stage), (c, widths) in sorted(loc.items()):
        row = dict(error=noise, stratum=group, stage=stage, **c)
        for metric in ("true_hits", "equal_hits"):
            for denom, label in (("matched_visible_issued", "conditional_coverage"),
                                 ("issued", "issued_precision"), ("total_truth", "per_all"),
                                 ("visible", "per_visible")):
                row[metric + "_" + label] = ratio(c[metric], c[denom])
        row["width_median"], row["width_p90"] = np.percentile(widths, [50, 90]) if widths else (None, None)
        tables.row("location", row)
    for (noise, group, stage), c in sorted(deletions.items()):
        tables.row("deletion_joins", dict(error=noise, stratum=group, stage=stage, **c,
                   recall=ratio(c["join_hits"], c["truth_joins"]), precision=ratio(c["join_hits"], c["predictions"]),
                   template_endpoint_recall=ratio(c["template_endpoint_hits"], c["truth_deletions"]),
                   length_mae=ratio(c["length_abs_sum"], c["length_n"]), length_bias=ratio(c["length_signed_sum"], c["length_n"])))


def run(args):
    truth = indexed(args.truth)
    if not truth:
        raise ValueError("empty truth holdout")
    ids = truth.keys()
    chain = indexed(args.chain / "reads.tsv", ids)
    prof = indexed(args.prof / "reads.tsv", ids)
    side = {key: indexed(getattr(args, key), ids) for key in ("local", "joint", "cal")}
    formal = candidates(args.chain / "events.tsv", ids, True)
    other = candidates(args.chain / "chain_candidates.tsv", ids, False)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError(f"output directory must be empty: {args.out}")
    det, loc = defaultdict(Counter), defaultdict(lambda: (Counter(), []))
    dels = defaultdict(Counter)
    stats = {(n, k): calibration_bins() for n in ("clean", "low", "high", "pooled") for k in PROBS}
    with ExitStack() as stack:
        tables = Tables(args.out, stack)
        for k, t in truth.items():
            noise = t["error"]
            if noise not in ("clean", "low", "high") or t["loss"] not in LOSSES:
                raise ValueError(f"{k}: invalid noise or loss stratum")
            if t["kind"] not in ("switch", "deletion", "multi_deletion") or t["strand"] not in ("+", "-"):
                raise ValueError(f"{k}: invalid truth kind or strand")
            for a in t["events"]:
                if type(a["hidden"]) is not bool or a["generating_type"] not in ("J", "I"):
                    raise ValueError(f"{k}: invalid truth event")
                if not a["hidden"]:
                    integer(a["cut"])
                ranges(a["equivalent_oriented"])
            keys = [(n, g) for n in (noise, "pooled") for g in groups(t)]
            s = STATES[chain[k]["switch_detection"]]
            pr = prof[k]
            ps = ("D" if flag(pr["teacher_chimeric"]) else "N") if flag(pr["teacher_eligible"]) else "U"
            records = {"formal": chain_record(k, s, formal.get(k, ()), "candidate_read_cut_ranges"),
                       "marker": chain_record(k, s, other.get(k, ()), "candidate_read_cut_ranges"),
                       "review": chain_record(k, s, other.get(k, ()), "review_cut_ranges")}
            records.update({key: side[key][k] for key in ("local", "joint")})
            records["cal90"] = records["cal95"] = side["cal"][k]
            states = dict(chain=s, professor=ps, **{key: rows[k]["state"] for key, rows in side.items()})
            if any(state not in ("D", "N", "U") for state in states.values()):
                raise ValueError(f"{k}: invalid detection state")
            tables.row("paired", dict(id=k, clean_hash=t["clean_hash"], error=noise, kind=t["kind"], loss=t["loss"], **states))
            for method, state in states.items():
                for key in keys:
                    det[key + (method,)][state] += 1
            def calibrate(key, p, y):
                for name in (noise, "pooled"):
                    observe(stats[name, key], p, y)
            calibrate("p_read", side["cal"][k].get("p_read"), t["kind"] == "switch")
            for stage in STAGES:
                c, w = assess(t, records[stage], stage, tables, calibrate)
                for key in keys:
                    accum, ww = loc[key + (stage,)]
                    accum.update(c)
                    ww.extend(w)
            for stage in ("local", "joint", "cal"):
                c = deletion_metrics(t, side[stage][k])
                for key in keys:
                    dels[key + (stage,)].update(c)
        summarize(tables, det, loc, dels)
        write_cal(tables, stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("truth", "chain", "prof", "local", "joint", "cal", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
