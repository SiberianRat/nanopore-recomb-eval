"""Fit and apply candidate-level recombination evidence models."""

import argparse
from contextlib import contextmanager
import gzip
from itertools import zip_longest
import json
import math
from pathlib import Path

import numpy as np


FIELDS = (
    "u gap arm_err peak_err left_ed right_rate plain robust gain marker_count "
    "spread disjoint specificity weighted_margin cluster_gain raw_long raw_other "
    "runner ties ties_2_5 n_equiv eq_cuts same valid side_right"
).split()
LOG_FIELDS = {"n_equiv", "eq_cuts", "ties"}
NAMES = [f"log1p_{k}" if k in LOG_FIELDS else k for k in FIELDS] + [
    "plain_x_arm_err", "raw_long_x_arm_err"
]
ENDS = ("cross", "path", "cover")


def _rows(filename):
    with gzip.open(filename, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _option(row):
    opts = row["options"]
    if (len(opts) == 1 and row["base"] in ("cross", "uncertain")
            and row["qc_failed"] == 0
            and row["action"] in ("review_keep", "terminal_cross")):
        return opts[0]
    return None


def _vector(opt, endpoint):
    f = opt["f"]
    values = []
    for key in FIELDS:
        v = f[key]
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"invalid feature {key}")
        if key in LOG_FIELDS and v < 0:
            raise ValueError(f"negative count {key}")
        values.append(math.log1p(v) if key in LOG_FIELDS else v)
    values.extend([f["plain"] * f["arm_err"], f["raw_long"] * f["arm_err"]])
    if endpoint == "cover":
        values.append(sum(hi - lo + 1 for lo, hi in opt["ranges"]))
    if not np.isfinite(values).all():
        raise ValueError("nonfinite derived feature")
    return values


def _labels(opt, truth):
    cross = truth["cross"]
    if type(cross) is not bool:
        raise ValueError("truth.cross must be boolean")
    path = cross and opt["pair"] == truth["path"]
    cuts = truth["cuts"]
    labels = {"cross": cross, "path": path}
    if opt["ranges"]:
        labels["cover"] = path and len(cuts) == 1 and any(
            lo <= cuts[0] <= hi for lo, hi in opt["ranges"]
        )
    return labels


def _dataset(prefix):
    data = {key: ([], []) for key in ENDS}
    ids, hashes = set(), set()
    for row, truth in zip_longest(_rows(f"{prefix}.features.gz"),
                                  _rows(f"{prefix}.truth.gz")):
        if row is None or truth is None or row["id"] != truth["id"]:
            raise ValueError("feature/truth count or ID mismatch")
        if row["id"] in ids:
            raise ValueError("duplicate ID")
        ids.add(row["id"])
        digest = truth["hash"]
        if not isinstance(digest, str) or not digest.strip():
            raise ValueError("missing clean hash")
        hashes.add(digest.strip().lower())
        opt = _option(row)
        if opt is not None:
            for key, label in _labels(opt, truth).items():
                x, y = data[key]
                x.append(_vector(opt, key))
                y.append(label)
    return data, ids, hashes


def _sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -np.asarray(z, dtype=float)))


def _irls(x, y, penalty, center):
    """Newton minimization of summed logistic loss plus quadratic shrinkage."""
    y = np.asarray(y, dtype=float)
    b = np.array(center, dtype=float)

    def loss(beta):
        margins = (1 - 2 * y) * (x @ beta)
        return np.logaddexp(0.0, margins).sum() + .5 * (penalty @ (beta - center)**2)

    for _ in range(100):
        p = _sigmoid(x @ b)
        g = x.T @ (p - y) + penalty * (b - center)
        h = x.T @ ((p * (1 - p))[:, None] * x) + np.diag(penalty)
        step = np.linalg.solve(h, g)
        if np.max(np.abs(step)) < 1e-9:
            break
        old = loss(b)
        scale = 1.0
        while loss(b - scale * step) > old:
            scale *= .5
            if scale < 1e-12:
                return b
        b -= scale * step
    return b


def _scaled(x, model):
    return np.clip((np.asarray(x) - model["mean"]) / model["std"], -5, 5)


def _logits(x, model):
    b = model["coef"]
    return _scaled(x, model) @ b[1:] + b[0]


def _platt(z, y):
    if len(set(y)) < 2:
        return [0.0, 1.0]
    ones = np.ones(len(y))
    a, b = _irls(np.column_stack((ones, z)), y, np.array([.02, .02]),
                 np.array([0., 1.]))
    if b < 0:
        # Convex objective: the constrained minimum lies on the boundary.
        a, = _irls(ones[:, None], y, np.array([.02]), np.zeros(1))
        b = 0.
    return [float(a), float(b)]


def fit(train, calib):
    training, ids, hashes = _dataset(train)
    calibration, other_ids, other_hashes = _dataset(calib)
    if ids & other_ids or hashes & other_hashes:
        raise ValueError("train/calibration overlap in ID or clean hash")
    models = {}
    for key in ENDS:
        x, y = training[key]
        if len(set(y)) != 2:
            raise ValueError(f"{key} training requires both classes")
        x = np.asarray(x, dtype=float)
        names = NAMES + (["union_width"] if key == "cover" else [])
        model = dict(features=names, mean=x.mean(axis=0).tolist(),
                     std=np.maximum(x.std(axis=0), .00001).tolist())
        design = np.column_stack((np.ones(len(y)), _scaled(x, model)))
        penalty = np.full(design.shape[1], 3.)
        penalty[0] = .02
        model["coef"] = _irls(design, y, penalty, np.zeros(len(penalty))).tolist()
        cx, cy = calibration[key]
        model["platt"] = _platt(_logits(cx, model) if cx else [], cy)
        models[key] = model
    return models


def _prob(z):
    if not math.isfinite(z):
        raise ValueError("nonfinite prediction logit")
    # Keep floating-point saturation from serializing absolute certainty.
    return float(np.clip(_sigmoid(z), np.nextafter(0., 1.), np.nextafter(1., 0.)))


def _scores(opt, models):
    raw, calibrated = {}, {}
    for key in ENDS:
        if key == "cover" and not opt["ranges"]:
            continue
        model = models[key]
        if model["features"] != NAMES + (["union_width"] if key == "cover" else []):
            raise ValueError(f"incompatible feature order for {key}")
        z = _logits(_vector(opt, key), model)
        raw[key] = _prob(z)
        a, b = model["platt"]
        calibrated[key] = _prob(a + b * z)
    prob = calibrated.copy()
    prob["path"] = min(prob["path"], prob["cross"])
    if "cover" in prob:
        prob["cover"] = min(prob["cover"], prob["path"])
    return raw, calibrated, prob


def _state(source, path, ranges, reason):
    return dict(source=source, path=path, candidate_read_ranges=ranges, reason=reason)


def _decide(row, opt, p):
    base, path, ranges = row["base"], row["path"], row["candidate_read_ranges"]
    guarded = _state(base, path, ranges, "preserved" if opt is not None else "unassessed")
    if opt is None:
        return guarded, guarded.copy()
    pair = opt["pair"]
    pairs = {tuple(v) for v in opt["equivalents"]}
    pair_present = tuple(pair) in pairs
    same = any(a == b for a, b in pairs)
    cross_veto = not pair_present or same or opt["single_exact"] or not opt["valid"]
    unique = not cross_veto and opt["unique"] and len(pairs) == 1
    if base == "cross":
        if cross_veto or p["cross"] < .5:
            guarded = _state("uncertain", [], [], "cross_veto")
        elif not unique or p["path"] < .80 or (path and path != pair):
            guarded = _state("cross", [], [], "path_veto")
        return guarded, guarded.copy()

    f = opt["f"]
    restore = (
        row["action"] == "review_keep" and not cross_veto
        and 21 <= f["u"] <= 48 and f["marker_count"] >= 1
        and f["raw_long"] >= 3 and f["plain"] >= 2.9 and f["robust"] >= 2.
        and f["gain"] >= 6 and f["arm_err"] <= .125 and p["cross"] >= .985
    )
    if not restore:
        return guarded, guarded.copy()
    restore_path = (
        unique and f["raw_other"] >= 1 and f["runner"] >= 1 and p["path"] >= .94
        and f["ties"] <= 1 and f["eq_cuts"] >= 1
        and max(f["raw_other"], f["runner"], f["disjoint"]) >= 2
    )
    if not restore_path:
        return guarded, _state("cross", [], [], "restored_source")
    ranges = []
    if opt["ranges"] and p["cover"] >= .85:
        ranges = [{"event": 0, "ranges": opt["ranges"]}]
    return guarded, _state("cross", pair, ranges, "restored_path")


def predict(row, models):
    opt = _option(row)
    raw, calibrated, prob = ({}, {}, {}) if opt is None else _scores(opt, models)
    guarded, final = _decide(row, opt, prob)
    return {**{k: row[k] for k in ("id", "base", "qc_failed", "action")},
            "scored": opt is not None, "raw": raw,
            "calibrated_unconstrained": calibrated, "prob": prob,
            "candidate": opt, "guarded": guarded, "final": final}


@contextmanager
def _new_output(filename, compressed=False):
    opener = gzip.open if compressed else open
    stream = opener(filename, "xt", encoding="utf-8")
    try:
        with stream:
            yield stream
    except BaseException:
        Path(filename).unlink()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, args in (("fit", ("train", "calib")), ("predict", ("features", "model"))):
        cmd = sub.add_parser(name)
        for arg in (*args, "out"):
            cmd.add_argument("--" + arg, required=True)
    args = parser.parse_args(argv)
    if args.command == "fit":
        models = fit(args.train, args.calib)
        with _new_output(args.out) as out:
            json.dump(models, out, allow_nan=False)
            out.write("\n")
    else:
        with open(args.model, encoding="utf-8") as stream:
            models = json.load(stream)
        seen = set()
        with _new_output(args.out, compressed=True) as out:
            for row in _rows(args.features):
                if row["id"] in seen:
                    raise ValueError("duplicate prediction ID")
                seen.add(row["id"])
                out.write(json.dumps(predict(row, models), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
