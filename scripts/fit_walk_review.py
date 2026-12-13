"""Fit a conditional point ranker from separate, read-aligned development labels."""

import argparse
import json
from itertools import zip_longest
from pathlib import Path

import numpy as np

from recomb_eval import bp_walk_review as review
from recomb_eval.bp_calibrate import match


def examples(records, truths, refs):
    for record, truth in zip_longest(records, truths):
        if record is None or truth is None:
            raise ValueError("development record counts differ")
        pred, read = record
        row = review.pts.process(pred, read, refs, model=None)["quality"]
        if (row["id"] != truth["id"] or type(truth["length"]) is not int
                or pred["length"] != truth["length"] or truth["strand"] not in ("+", "-")
                or not isinstance(truth["events"], list) or not isinstance(truth["blocks"], list)):
            raise ValueError(f"invalid aligned truth for {row['id']!r}")
        donors = [b["donor"] for b in truth["blocks"]]
        if (any(d not in refs for d in donors) or any(
                type(e["cut"]) is not int or not 0 <= e["cut"] <= truth["length"]
                or e["left"] not in refs or e["right"] not in refs for e in truth["events"])):
            raise ValueError(f"invalid truth coordinates or donors for {row['id']!r}")
        sel = row["selection"]
        if (sel["source"] != "walk_candidate" or donors != sel["donors"]
                or len(sel["events"]) != len(truth["events"])
                or [(e["left"], e["right"]) for e in truth["events"]]
                != list(zip(donors, donors[1:]))):
            continue
        matches = match({"strand": row["strand"], "events": sel["events"]}, truth)
        if len(matches) != len(sel["events"]):
            continue
        options = list(review.choices(pred, read, refs, row))
        for i, j in matches.items():
            cut = truth["events"][j]["cut"]
            opts = options[i]
            if len(opts) >= 2 and cut in opts:
                yield [v for v, _ in opts.values()], list(opts).index(cut)


def fit(data):
    data = list(data)
    if not data:
        raise ValueError("no eligible development events")
    matrices, target = zip(*data)
    sizes = np.array([len(x) for x in matrices])
    starts = np.cumsum(sizes) - sizes
    x = np.concatenate(matrices).astype(float)
    target = np.asarray(target)
    if (x.shape != (sum(sizes), review.NF) or not np.isfinite(x).all() or min(sizes) < 2
            or target.dtype.kind not in "iu" or np.any(target < 0) or np.any(target >= sizes)):
        raise ValueError("invalid conditional fitting examples")
    observed = x[starts + target].sum(axis=0)
    w, m, v = np.zeros((3, review.NF))
    for t in range(1, 301):
        score = x @ w
        mass = np.exp(score - np.repeat(np.maximum.reduceat(score, starts), sizes))
        probability = mass / np.repeat(np.add.reduceat(mass, starts), sizes)
        gradient = x.T @ probability - observed + 8 * w
        m = .9 * m + .1 * gradient
        v = .999 * v + .001 * gradient**2
        w -= .05 * (m / (1 - .9**t)) / (np.sqrt(v / (1 - .999**t)) + 1e-8)
    return review.validate(dict(version=review.VERSION, weights=w.tolist(), n=len(data)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "fastq", "pred", "truth", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args(argv)
    old = review.old
    design = old.load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    old._init(design.constructs, False)
    if isinstance(old._walk, Exception):
        raise old._walk
    with old.cli._open(args.pred, "rt") as p, old.cli._open(args.truth, "rt") as t:
        records = review.pts.records(old.cli._rows(p), old.iter_fastq(args.fastq))
        rank = fit(examples(records, old.cli._rows(t), old._walk.refs))
    payload = json.dumps(rank, allow_nan=False) + "\n"
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
