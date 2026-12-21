"""Score frozen s3, t1 and t2 calls against paired per-read truth."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path


SETS = ("blind", "stress")
STAGES = ("s3", "t1", "t2")
SOURCES = ("single", "cross", "uncertain")
POOLS = ("positives", "negatives", "tiny25_39", "all")
COUNTS = (
    "n X U explicit correct_path wrong_path true_events located covered "
    "width_sum new_fp withdrawn_fp added_tp lost_tp"
).split()
RATES = (
    "sensitivity conditional_path_accuracy path_recovery all_coverage "
    "conditional_coverage mean_width"
).split()
METRICS = ["dataset", "group", "view", "stage", *COUNTS, *RATES]
CHANGES = (
    "dataset id group view truth_cross old new old_path_correct "
    "new_path_correct action"
).split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, name):
    require(type(value) is int, f"{name} must be an integer")
    return value


def labels(value):
    require(isinstance(value, list), "expected a path list")
    require(all(isinstance(x, str) for x in value), "invalid path label")
    return tuple(value)


def boundaries(path):
    return tuple(i for i in range(len(path) - 1) if path[i] != path[i + 1])


def collapsed(path, edges):
    return path[:1] + tuple(path[i + 1] for i in edges)


def interval_map(entries, path):
    require(isinstance(entries, list), "expected candidate_read_ranges list")
    result = {}
    for entry in entries:
        event = integer(entry["event"], "event")
        require(event >= 0 and (not path or event < len(path) - 1), "event outside uncollapsed path")
        require(event not in result, "duplicate candidate event")
        spans = []
        require(isinstance(entry["ranges"], list), "expected ranges list")
        for pair in entry["ranges"]:
            require(isinstance(pair, list) and len(pair) == 2, "invalid range")
            lo, hi = (integer(x, "read boundary") for x in pair)
            require(lo <= hi, "reversed interval")
            spans.append((lo, hi))
        spans.sort()
        require(all(a[1] < b[0] for a, b in zip(spans, spans[1:])),
                "overlapping inclusive intervals")
        result[event] = tuple(spans)
    return result


@dataclass
class Call:
    source: str
    path: tuple
    ranges: dict

    @classmethod
    def parse(cls, row, baseline):
        source = row["source"]
        require(source in SOURCES, "unknown source")
        path = labels(row.get("path", []))
        if baseline and not path:
            path = labels(row.get("parents", []))
        return cls(source, path, interval_map(row.get("candidate_read_ranges", []), path))


def checked_calls(rows):
    base, first, final = (Call.parse(row, i == 0) for i, row in enumerate(rows))
    failed = integer(rows[0]["effective_failed"], "effective_failed")
    previous, changed_at = base, 0
    for stage, call in enumerate((first, final), 1):
        row = rows[stage]
        require(row["baseline_source"] == base.source, "baseline_source mismatch")
        require(integer(row["qc_failed"], "qc_failed") == failed, "QC mismatch")
        require(isinstance(row["action"], str), "expected action string")
        if call.source == previous.source:
            require(call == previous, "preserved call changed path or ranges")
        else:
            allowed = ("cross", "uncertain") if stage == 1 else ("uncertain", "cross")
            require(not failed and not changed_at and
                    (previous.source, call.source) == allowed, "illegal source change")
            changed_at = stage
        require(integer(row["stage_changed"], "stage_changed") == changed_at,
                "stage_changed mismatch")
        previous = call
    return base, first, final


def read_score(call, base, positive, truth_path, cuts):
    x = call.source == "cross"
    old_x = base.source == "cross"
    edges = boundaries(call.path)
    explicit = positive and x and bool(edges)
    correct = explicit and collapsed(call.path, edges) == truth_path
    c = Counter(n=1, positive=int(positive), X=int(x), U=int(call.source == "uncertain"),
                explicit=int(explicit), correct_path=int(correct),
                wrong_path=int(explicit and not correct), true_events=len(cuts) if positive else 0,
                new_fp=int(not positive and x and not old_x),
                withdrawn_fp=int(not positive and old_x and not x),
                added_tp=int(positive and x and not old_x),
                lost_tp=int(positive and old_x and not x))
    if correct:
        for event, cut in zip(edges, cuts, strict=True):
            spans = call.ranges.get(event, ())
            if spans:
                c["located"] += 1
                c["covered"] += int(any(lo <= cut <= hi for lo, hi in spans))
                c["width_sum"] += sum(hi - lo + 1 for lo, hi in spans)
    return c


def dataset_rows(root, dataset):
    folder = root / dataset
    paths = [folder / "truth.jsonl", *(folder / s / "reads.jsonl.gz" for s in STAGES)]
    with ExitStack() as stack:
        files = []
        for path in paths:
            opener = gzip.open if path.suffix == ".gz" else open
            files.append(stack.enter_context(opener(path, "rt", encoding="utf-8")))
        for number, lines in enumerate(zip(*files, strict=True), 1):
            rows = []
            for path, line in zip(paths, lines, strict=True):
                try:
                    row = json.loads(line)
                    require(isinstance(row, dict), "expected JSON object")
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
                rows.append(row)
            yield number, rows


def accumulate(dataset, rows, seen, groups, totals, changes):
    truth, *stages = rows
    rid, group, view = (truth[k] for k in ("id", "group", "view"))
    require(isinstance(rid, str) and rid and rid not in seen, "invalid or duplicate id")
    require(all(row["id"] == rid for row in stages), "unpaired ids")
    seen.add(rid)
    require(isinstance(group, str) and group and group not in POOLS, "invalid group")
    require(view in ("high", "low"), "invalid view")
    groups.add(group)
    positive = truth["cross"]
    require(type(positive) is bool, "truth.cross must be boolean")
    path = labels(truth["path"])
    cuts = truth["cuts"]
    require(isinstance(cuts, list) and all(type(c) is int for c in cuts), "invalid cuts")
    if positive:
        require(len(path) >= 2 and len(cuts) == len(path) - 1 and
                len(boundaries(path)) == len(cuts), "inconsistent truth events")
    strata = [group, "positives" if positive else "negatives", "all"]
    if dataset == "stress" and group == "variable_gap" and 25 <= integer(truth["arm"], "arm") < 40:
        strata.append("tiny25_39")

    calls = checked_calls(stages)
    scores = [read_score(call, calls[0], positive, path, cuts) for call in calls]
    for stage, score in enumerate(scores):
        for stratum in strata:
            for v in ("all", view):
                totals[stratum, v, stage].update(score)
    if calls[0].source != calls[2].source:
        changed_at = stages[2]["stage_changed"]
        changes.append(dict(dataset=dataset, id=rid, group=group, view=view,
                            truth_cross=int(positive), old=calls[0].source, new=calls[2].source,
                            old_path_correct=scores[0]["correct_path"],
                            new_path_correct=scores[2]["correct_path"],
                            action=stages[changed_at]["action"]))


def ratio(numerator, denominator):
    return numerator / denominator if denominator else ""


def metric_row(dataset, group, view, stage, c):
    pos = c["positive"]
    rates = (
        ratio(c["X"], pos) if pos == c["n"] else "",
        ratio(c["correct_path"], c["explicit"]),
        ratio(c["correct_path"], pos),
        ratio(c["covered"], c["true_events"]),
        ratio(c["covered"], c["located"]),
        ratio(c["width_sum"], c["located"]),
    )
    return dict(dataset=dataset, group=group, view=view, stage=stage,
                **{key: c[key] for key in COUNTS}, **dict(zip(RATES, rates, strict=True)))


def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(root, outdir):
    require(not outdir.exists(), f"OUTDIR already exists: {outdir}")
    metrics, changes, seen = [], [], set()
    for dataset in SETS:
        groups, totals = set(), defaultdict(Counter)
        for number, rows in dataset_rows(root, dataset):
            try:
                accumulate(dataset, rows, seen, groups, totals, changes)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{dataset} line {number}: {exc}") from exc
        require(groups, f"empty dataset: {dataset}")
        for group in (*sorted(groups), *POOLS):
            if dataset == "blind" and group == "tiny25_39":
                continue
            for view in ("all", "high", "low"):
                for stage in range(3):
                    metrics.append(metric_row(dataset, group, view, stage, totals[group, view, stage]))
    outdir.mkdir(parents=True, exist_ok=False)
    write_csv(outdir / "metrics.csv", METRICS, metrics)
    write_csv(outdir / "changes.csv", CHANGES, changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", metavar="ROOT", type=Path)
    parser.add_argument("outdir", metavar="OUTDIR")
    args = parser.parse_args()
    if not args.outdir.strip():
        parser.error("empty OUTDIR")
    try:
        run(args.root, Path(args.outdir))
    except (ValueError, OSError, EOFError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
