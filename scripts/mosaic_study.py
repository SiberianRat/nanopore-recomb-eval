"""Generate, calibrate, run and score a matched mosaic caller study. See docs/mosaic_study.md."""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import tempfile

import numpy as np

import mosaic_evidence
import mosaic_generate
import mosaic_outputs
import mosaic_stats
from mosaic_generate import dump, file_hash, generate, load
from mosaic_outputs import calls, read_truth, run
from mosaic_stats import compare, measure


def protocol():
    paths = (__file__, mosaic_evidence.__file__, mosaic_generate.__file__,
             mosaic_outputs.__file__, mosaic_stats.__file__)
    return {Path(p).name: file_hash(p) for p in paths}


def thresholds(tails, tail):
    upper_neg = {}
    negatives = ("intact", "deletion") + (("multi_deletion",) if "multi_deletion" in tails else ())
    for kind in negatives:
        values = sorted(tails.get(kind, ()))
        if values:
            upper_neg[kind] = values[math.ceil((1-tail)*(len(values)-1))]
    values = sorted(tails.get("switch", ()))
    lower_pos = values[math.floor(tail*(len(values)-1))] if values else None
    # Retain the prior inside a separation gap. Only an opposite-class tail
    # can move a decision boundary into a more conservative position.
    high = max([2.] + [math.nextafter(v, math.inf) for v in upper_neg.values()])
    low = min(-1., math.nextafter(lower_pos, -math.inf)) if lower_pos is not None else -1.
    config = dict(delta_negative=max(-100., low), delta_positive=min(100., high), tolerance=.25)
    provisional = [k+"_unscored" for k in (*negatives, "switch") if not tails.get(k)]
    if any(v >= config["delta_positive"] for v in upper_neg.values()):
        provisional.append("negative_tail_at_positive_limit")
    if lower_pos is not None and lower_pos <= config["delta_negative"]:
        provisional.append("positive_tail_at_negative_limit")
    return config, provisional, dict(negative_upper=upper_neg, positive_lower=lower_pos)


def training_replay(args, info, config, out):
    directory = Path(str(out)+".train")
    with tempfile.TemporaryDirectory() as tmp:
        config_path = Path(tmp)/"candidate.json"
        dump(config_path, config)
        command = argparse.Namespace(**info["inputs"], study=args.study, role="mosaic",
                                     split="train", argv=info["argv"], out=directory,
                                     calibration=str(config_path))
        run(command, fitting=True)
    truth, _ = read_truth(args.study, "train")
    data, replay = calls(directory, args.study, "train", "mosaic", truth)
    if any(info[k] != replay[k] for k in ("build", "source", "teacher_files", "study")):
        raise ValueError("Training replay used different sources or inputs")
    counts = defaultdict(Counter)
    for rid, t in truth.items():
        counts[t["kind"]+"/"+t["error"]][data.get(rid, {}).get("decision", "missing")] += 1
    support, blockers = mosaic_stats.score_support(truth, data, config["delta_negative"],
                                                  config["delta_positive"])
    return dict(run_sha256=file_hash(directory/"run.json"), decisions=dict(counts),
                score_support=support, pass_blockers=blockers,
                total=len(truth), missing=len(truth)-len(data))


def fit(args):
    if not 0 < args.tail < .5:
        raise ValueError("Expected 0 < tail < 0.5")
    truth, _ = read_truth(args.study, "train")
    data, run_info = calls(args.run, args.study, "train", "mosaic", truth)
    strata = defaultdict(lambda: {"total": 0, "delta": []})
    tails = defaultdict(list)
    exact = Counter()
    for rid, t in truth.items():
        positive = bool(t["events"])
        s = strata[(t["kind"], t["error"])]
        s["total"] += 1
        p = data.get(rid, {})
        d = p.get("delta")
        if d is not None:
            s["delta"].append(d)
        if t["kind"] in ("intact", "deletion", "multi_deletion") or (positive and not t["equals_panel_parent"]):
            values = tails[t["kind"]]
            exact[t["kind"]] += d is not None
            value = d if d is not None else p.get("delta_bounds", {}).get("lower" if positive else "upper")
            if value is not None:
                values.append(value)
    config, provisional, quantiles = thresholds(tails, args.tail)
    lo, hi = config["delta_negative"], config["delta_positive"]
    support, blockers = mosaic_stats.score_support(truth, data, lo, hi)
    provisional.extend(b for b in blockers if not b.endswith("_all_abstained"))
    out = Path(args.out)
    sidecar = Path(str(out)+".audit.json")
    if out.exists() or sidecar.exists():
        raise ValueError("Choose a fresh calibration filename")
    summary = {}
    for (kind, mode), s in sorted(strata.items()):
        vals = s["delta"]
        summary[kind+"/"+mode] = dict(total=s["total"], scored=len(vals),
                                      above=sum(v >= hi for v in vals), below=sum(v <= lo for v in vals),
                                      percentiles=np.percentile(vals, [0, 5, 50, 95, 100]).tolist() if vals else [])
        summary[kind+"/"+mode].update(support[kind+"/"+mode])
    replay = training_replay(args, run_info, config, out)
    provisional.extend(b for b in replay["pass_blockers"] if b not in provisional)
    if replay["missing"]:
        provisional.append("missing_training_replay_reads")
    if len(data) != len(truth):
        provisional.append("missing_training_score_rows")
    dump(out, config)
    dump(sidecar, dict(config=file_hash(out), study=run_info["study"], source=run_info["source"],
                       argv=run_info["argv"], protocol=protocol(), tail=args.tail,
                       build=run_info["build"], teacher_files=run_info["teacher_files"],
                       scored={k: exact[k] for k in {"intact", "deletion", "switch", *tails}},
                       quantiles=quantiles, provisional=provisional, replay=replay,
                       training_reads=run_info["reads"][1], strata=summary))


def score(args):
    truth, meta = read_truth(args.study, "blind")
    by_role, reports, lineage = {}, {}, {}
    config = load(args.calibration)
    blind_blockers = []
    for role, folder in (("mosaic", args.mosaic), ("baseline", args.baseline),
                         ("v031", args.v031), ("professor", args.v031)):
        data, provenance = calls(folder, args.study, "blind", role, truth)
        report, reads, events = measure(truth, data, meta["aliases"])
        if role in ("mosaic", "baseline"):
            support, blockers = mosaic_stats.score_support(truth, data, config["delta_negative"],
                                                          config["delta_positive"])
            if role == "mosaic":
                report["score_support"] = support
            blind_blockers.extend(role+"/"+b for b in blockers)
        report["event_source"] = {"professor": "unavailable_teacher_read_flag_only",
                                  "v031": "release_event_ranges_if_present"}.get(role, "breakmap")
        by_role[role] = reads, events
        reports[role] = report
        lineage[role] = provenance
    verified_builds = mosaic_evidence.verify_comparators(lineage)
    frozen = load(str(args.calibration)+".audit.json")
    if (file_hash(args.calibration) != lineage["mosaic"]["config"] or
            any(frozen[k] != lineage["mosaic"][k]
                for k in ("study", "source", "build", "teacher_files", "argv")) or
            frozen["config"] != lineage["mosaic"]["config"] or frozen["protocol"] != protocol()):
        raise ValueError("Scoring protocol or frozen calibration changed")
    nr, ne = by_role["mosaic"]
    br, be = by_role["baseline"]
    verdict = compare(truth, nr, br, ne, be)
    verdict["paired_comparison"] = dict(candidate="mosaic", comparator="baseline")
    reasons = list(frozen["provisional"]) + blind_blockers
    if any(s.get("reused_intact_reads", 0) for s in meta["splits"].values()):
        reasons.append("historically_reused_intact_controls")
    if not verified_builds:
        reasons.append("unverified_executed_package_or_teacher")
    new, old = (reports[k]["coverage_all_reported"] for k in ("mosaic", "baseline"))
    verdict["all_reported_guard"] = dict(mosaic=new, baseline=old, margin=.01)
    issue = mosaic_stats.reported_coverage_issue(new, old)
    if issue:
        reasons.append(issue)
    verdict["pass_blockers"] = reasons
    if reasons and verdict["status"] == "PASS":
        verdict["status"] = "INCONCLUSIVE"
    if any(r["counts"]["missing_rows"] for r in reports.values()):
        verdict["input_issue"] = "missing_prediction_rows"
        if verdict["status"] == "PASS":
            verdict["status"] = "INCONCLUSIVE"
    dump(Path(args.out), dict(decision=verdict, methods=reports, provenance=lineage,
                              frozen=frozen, blind_collection=meta["splits"]["blind"]))
    print(verdict["status"])
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[verdict["status"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--manifest", required=True)
    g.add_argument("--split-points")
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=8319)
    g.add_argument("--blocks", type=int, default=1, help="Maximum disjoint blocks per split")
    g.add_argument("--rounds", type=int, default=1)
    g.add_argument("--replicas", type=int, default=3)
    g.add_argument("--cluster-distance", type=float, default=.03)
    g.add_argument("--exclude", action="append", default=[])
    g.add_argument("--reuse-intact-controls", action="store_true")
    g.add_argument("--train-empirical")
    g.add_argument("--blind-empirical")
    g.add_argument("--empirical-limit", type=int, default=100)
    r = sub.add_parser("run")
    for name in ("study", "manifest", "out"):
        r.add_argument("--"+name, required=True)
    r.add_argument("--role", required=True, choices=("baseline", "v031", "mosaic"))
    r.add_argument("--split", required=True, choices=("blind", "train"))
    r.add_argument("--calibration")
    r.add_argument("--source", action="append", required=True)
    r.add_argument("--read-table", default="reads.tsv")
    r.add_argument("--event-table", default="events.tsv")
    r.add_argument("argv", nargs=argparse.REMAINDER)
    f = sub.add_parser("fit")
    for name in ("study", "run", "out"):
        f.add_argument("--"+name, required=True)
    f.add_argument("--tail", type=float, default=.05)
    s = sub.add_parser("score")
    for name in ("study", "calibration", "mosaic", "baseline", "v031", "out"):
        s.add_argument("--"+name, required=True)
    args = parser.parse_args()
    return {"generate": generate, "run": run, "fit": fit, "score": score}[args.action](args)


if __name__ == "__main__":
    raise SystemExit(main())
