"""Fit separate path and unconditional exact-point frequencies on a holdout."""

import argparse
import json
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

if __package__:
    from . import score_walk_low as score
else:
    import score_walk_low as score
from recomb_eval import bp_walk_points as points


def _count_points(table, stage, truth):
    selection = stage["selection"]
    events = selection["events"]
    mapping = score.match(dict(strand=stage["strand"], events=events), truth)
    for i, event in enumerate(events):
        if event["point"] is None or (selection["source"] == "walk_candidate" and event["raw_support"] is None):
            continue
        point = score.coord(event["point"], truth["length"])
        target = truth["events"][mapping[i]] if i in mapping else None
        correct = (stage["strand"] == truth["strand"] and target is not None
                   and all(event[k] == target[k] for k in ("left", "right"))
                   and point == target["cut"])
        for key in points.point_keys(event["point_group"]):
            cell = table[key]
            cell[0] += 1
            cell[1] += int(correct)


def _structure(stage):
    selection = stage["selection"]
    return (stage["strand"], selection["source"], selection["donors"],
            [(event["left"], event["right"]) for event in selection["events"]])


def calibrate(coords, predictions, truths):
    counts = {name: defaultdict(lambda: [0, 0]) for name in ("path", "point", "prior_point")}
    seen = set()
    for pred, truth in zip_longest(predictions, truths):
        if pred is None or truth is None:
            raise ValueError("prediction and truth counts differ")
        rid, n = truth["id"], truth["length"]
        quality, prior = pred["quality"], pred["refined"]
        if (not isinstance(rid, str) or not rid or rid in seen or rid != pred["id"]
                or rid != quality["id"] or rid != prior["id"] or _structure(quality) != _structure(prior)
                or type(n) is not int or n < 0 or type(pred["length"]) is not int or pred["length"] != n):
            raise ValueError(f"invalid alignment on {rid!r}")
        score.check_length(quality, n)
        score.check_length(prior, n)
        seen.add(rid)
        if quality["selection"]["donors"]:
            result, _ = score.score_stage(quality, truth, score.truth_kinds(truth, coords))
            cell = counts["path"][pred["path_group"]]
            cell[0] += 1
            cell[1] += result["n_path"]
        _count_points(counts["point"], quality, truth)
        _count_points(counts["prior_point"], prior, truth)
    if not seen:
        raise ValueError("empty calibration input")
    return points.fit(counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "pred", "truth", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args(argv)
    design = score.load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    coords = {c.construct_id: c.split_coords for c in design.constructs}
    with points.old.cli._open(args.pred, "rt") as p, points.old.cli._open(args.truth, "rt") as t:
        model = calibrate(coords, map(json.loads, p), map(json.loads, t))
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(model, out, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
