"""Conditional candidate scores and terminal reporting for frozen bp_qprob calls."""

import argparse
import hashlib
import json
import math
from itertools import zip_longest
from pathlib import Path

import numpy as np

from . import bp_qprob as q


def _model(filename):
    data = Path(filename).read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _probability(value):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("invalid probability")
    return value


def _width(ranges):
    width = 0
    previous = None
    for interval in sorted(ranges):
        if not isinstance(interval, list) or len(interval) != 2:
            raise ValueError("invalid interval")
        lo, hi = interval
        if type(lo) is not int or type(hi) is not int or lo < 0 or lo > hi:
            raise ValueError("invalid inclusive endpoints")
        if previous is not None and lo <= previous:
            raise ValueError("overlapping intervals")
        width += hi - lo + 1
        previous = hi
    return width


def _design(opt):
    f = opt["f"]
    other, runner, ties, arm, specificity, disjoint = (
        float(f[k]) for k in
        ("raw_other", "runner", "ties", "arm_err", "specificity", "disjoint")
    )
    if not all(map(math.isfinite, (other, runner, ties, arm, specificity, disjoint))):
        raise ValueError("nonfinite proposal feature")
    return [1, np.clip(other, 0, 4), np.clip(runner, 0, 4), min(4, ties),
            min(3, arm * 20), min(3, specificity * 20), min(3, disjoint)]


def _unique_id(row, seen):
    key = row["id"]
    if key is None or key == "" or key in seen:
        raise ValueError(f"missing or duplicate id {key!r}")
    seen.add(key)
    return key


def fit(train, calib, model, out):
    _, digest = _model(model)
    design, labels = [], []
    # Indices are arm error >= .03, union width > 4, and [n, covered].
    counts = np.zeros((2, 2, 2), dtype=int)
    support = {}
    train_ids, train_hashes = set(), set()
    for split, prefix in (("train", train), ("calib", calib)):
        ids, hashes = set(), set()
        stats = dict(rows=0, proposed_cross=0, correct_path=0, covered=0)
        support[split] = stats
        features = q._rows(f"{prefix}.features.gz")
        truths = q._rows(f"{prefix}.truth.gz")
        for row, truth in zip_longest(features, truths):
            if row is None or truth is None:
                raise ValueError(f"{split} feature/truth length mismatch")
            key = _unique_id(row, ids)
            if truth["id"] != key:
                raise ValueError(f"{split} feature/truth id mismatch")
            row_hashes = {
                value.strip().lower()
                for record in (row, truth)
                for field in ("clean_hash", "clean_sha256", "hash", "sha256")
                if isinstance(value := record.get(field), str) and value.strip()
            }
            if not row_hashes:
                raise ValueError(f"{split} missing nonempty string hash for {key!r}")
            if not isinstance(truth.get("cross"), bool):
                raise ValueError(f"{split} truth.cross must be bool for {key!r}")
            if key in train_ids or row_hashes & train_hashes:
                raise ValueError("cross-split id/hash overlap")
            hashes.update(row_hashes)
            stats["rows"] += 1
            opt = q._option(row)
            if opt is None or not opt["ranges"]:
                continue
            width = _width(opt["ranges"])
            if not truth["cross"]:
                continue
            events = q._labels(opt, truth)
            design.append(_design(opt))
            labels.append(int(events["path"]))
            stats["proposed_cross"] += 1
            if events["path"]:
                arm = int(opt["f"]["arm_err"] >= .03)
                covered = int(events["cover"])
                counts[arm, int(width > 4)] += (1, covered)
                stats["correct_path"] += 1
                stats["covered"] += covered
        if split == "train":
            train_ids, train_hashes = ids, hashes
    if set(labels) != {0, 1}:
        raise ValueError("conditional path fit requires both classes")
    beta = q._irls(np.asarray(design), np.asarray(labels, dtype=float),
                   np.array([.1, 3, 3, 3, 3, 3, 3]), np.zeros(7))
    groups = []
    for group in counts:
        n, covered = map(int, group.sum(axis=0))
        rate = (covered + 1) / (n + 2)
        cells = []
        for cell_n, cell_covered in group.tolist():
            cells.append(dict(n=cell_n, covered=cell_covered,
                              rate=(cell_covered + 40 * rate) / (cell_n + 40)))
        groups.append(dict(n=n, covered=covered, rate=rate, cells=cells))
    result = dict(model_sha256=digest, beta=beta.tolist(), groups=groups,
                  support=support)
    with q._new_output(out) as stream:
        json.dump(result, stream, allow_nan=False)
        stream.write("\n")


def _pair(value):
    return (isinstance(value, list) and len(value) == 2
            and all(isinstance(name, str) and name.strip() for name in value))


def _reported(call, confidence):
    report = dict(source="uncertain", path=[], candidate_read_ranges=[],
                  confidence={}, status="unresolved")
    if not call["scored"]:
        report.update(source="unassessed", status="unassessed")
        return report
    opt, final = call["candidate"], call["final"]
    if not opt or not opt.get("valid") or opt.get("single_exact"):
        return report
    pair = opt.get("pair")
    if not _pair(pair) or pair[0] == pair[1] or final["source"] != "cross":
        return report
    equivalents = opt.get("equivalents")
    if not isinstance(equivalents, list) or pair not in equivalents:
        return report
    if any(
        not _pair(p) or p[0] == p[1] for p in equivalents
    ):
        return report
    report.update(source="cross", confidence={"cross": confidence["cross"]},
                  status="source_only")
    possible = {tuple(p) for p in [pair, *equivalents]}
    if not opt.get("unique") or len(possible) != 1 or final["path"] != pair:
        return report
    report.update(path=list(pair), status="path")
    report["confidence"]["path"] = confidence["path"]
    ranges = opt["ranges"]
    expected = [{"event": 0, "ranges": ranges}]
    if ranges and final["candidate_read_ranges"] == expected:
        report.update(candidate_read_ranges=expected, status="localized")
        report["confidence"]["cover"] = confidence["cover"]
    return report


def _append(call, beta, groups):
    confidence = dict(call["prob"])
    for value in confidence.values():
        _probability(value)
    conditional = {}
    opt = call["candidate"]
    if call["scored"] and opt and opt["ranges"]:
        width = _width(opt["ranges"])
        logit = float(np.dot(_design(opt), beta))
        if not math.isfinite(logit):
            raise ValueError("nonfinite path logit")
        arm = int(opt["f"]["arm_err"] >= .03)
        path = _probability(q._prob(logit))
        cover = _probability(groups[arm]["cells"][int(width > 4)]["rate"])
        conditional.update(path_given_cross=path, cover_given_path=cover)
        confidence["path"] = confidence["cross"] * path
        confidence["cover"] = confidence["path"] * cover
    return dict(call, conditional=conditional, confidence=confidence,
                reported=_reported(call, confidence))


def predict(features, model, conditional, out):
    models, digest = _model(model)
    fitted = json.loads(Path(conditional).read_bytes())
    if fitted["model_sha256"] != digest:
        raise ValueError("frozen model digest mismatch")
    beta = np.asarray(fitted["beta"], dtype=float)
    if beta.shape != (7,) or not np.isfinite(beta).all():
        raise ValueError("invalid conditional coefficients")
    groups = fitted["groups"]
    if len(groups) != 2 or any(len(g["cells"]) != 2 for g in groups):
        raise ValueError("invalid coverage groups")
    for group in groups:
        _probability(group["rate"])
        for cell in group["cells"]:
            _probability(cell["rate"])
    ids = set()
    with q._new_output(out, compressed=True) as stream:
        for row in q._rows(features):
            _unique_id(row, ids)
            result = _append(q.predict(row, models), beta, groups)
            stream.write(json.dumps(result, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command, keys in (
        ("fit", ("train", "calib", "model", "out")),
        ("predict", ("features", "model", "conditional", "out")),
    ):
        sub = subs.add_parser(command)
        for key in keys:
            sub.add_argument("--" + key, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    (fit if command == "fit" else predict)(**args)


if __name__ == "__main__":
    main()
