"""Fit and apply empirical terminal call reliability on ordered JSONL."""

import argparse
import gzip
import json
import os
import tempfile
from contextlib import contextmanager
from math import isfinite, log
from pathlib import Path

from .bp_adaptive_q import _guard, _pair, changed_ok, confirmed, coordinates


VERSION = "adaptive-q/2"
RESCUE_GROUPS = {"rescue", "rescue_weak"}
GROUPS = {"existing_selected", "existing_changed", "existing_flagged"} | RESCUE_GROUPS
WIDTHS = {"single", "two_three", "wide", "unknown"}


def _id(record):
    ident = record.get("id")
    if not isinstance(ident, str) or not ident:
        raise ValueError("missing or invalid ID")
    return ident


def _point(value):
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or len(value) != 2 or any(
        type(k) is not int or k < 0 for k in value
    ):
        raise ValueError("invalid coordinate pair")
    return list(value)


def _at_least(value, threshold):
    if value is None:
        return False
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("invalid evidence value")
    return value >= threshold


def _validate_report(row):
    audit = row.get("adaptive")
    if not isinstance(audit, dict):
        raise ValueError("adaptive report required")
    for key in ("eligible", "formal_eligible", "ambiguous"):
        if type(audit.get(key)) is not bool:
            raise ValueError(f"invalid adaptive field {key}")
    if not isinstance(audit.get("reason"), str) or not audit["reason"]:
        raise ValueError("missing adaptive reason")
    pair = audit.get("parents")
    if not isinstance(pair, list) or (pair and not _pair(pair)):
        raise ValueError("invalid adaptive parents")
    ranges = audit.get("ranges")
    if not isinstance(ranges, list) or any(
        not isinstance(span, (list, tuple)) or len(span) != 4 for span in ranges
    ):
        raise ValueError("invalid adaptive ranges")
    points = coordinates(ranges)
    if "ranked_point" not in audit:
        raise ValueError("missing adaptive ranked_point")
    point = _point(audit["ranked_point"])
    existing = confirmed(row)
    weak = audit.get("weak_null", False)
    if type(weak) is not bool:
        raise ValueError("invalid adaptive weak_null flag")
    if weak:
        margin = audit.get("pair_margin")
        if (existing or audit["null_gain"] != 1 or not _at_least(audit.get("intact_gain"), 12)
                or "pair_margin" not in audit
                or (margin is not None and (not _at_least(margin, 6) or margin == 6))):
            raise ValueError("inconsistent adaptive weak-null evidence")
    elif (not existing and audit["eligible"] and audit.get("null_gain") is not None
          and not _at_least(audit["null_gain"], 2)):
        # A missing marker must never route a one-edit rescue into the ordinary table.
        raise ValueError("insufficient adaptive null gain for ordinary rescue")
    if existing:
        if existing != pair or audit["reason"] != "existing" or audit["eligible"]:
            raise ValueError("inconsistent existing adaptive path")
    elif (not pair and (points or point is not None or audit["eligible"])
          or pair and (point is None or tuple(point) not in points)):
        raise ValueError("inconsistent adaptive rescue coordinates")


def _rescue_block(row):
    audit = row["adaptive"]
    if audit["reason"] != "candidate":
        return audit["reason"]
    if audit["ambiguous"]:
        return "path_ambiguity"
    if not audit["eligible"]:
        return "ineligible"
    if row.get("terminal", {}).get("selected_point") is not None:
        return "existing_selection"
    return _guard(row)


def _features(row):
    _validate_report(row)
    term = row.get("terminal", {})
    audit = row["adaptive"]
    parents = confirmed(row)
    donor = row["final"].get("donor_joint", {})
    if parents:
        point = _point(term.get("selected_point") or term.get("ranked_point"))
        if donor.get("changed"):
            group = "existing_changed"
        elif term.get("selected_point") is not None:
            group = "existing_selected"
        else:
            group = "existing_flagged"
        ranges = row["final"].get("ranges", [])
    else:
        group = "rescue_weak" if audit.get("weak_null") else "rescue"
        parents = audit.get("parents", [])
        point = _point(audit.get("ranked_point"))
        ranges = audit.get("ranges", [])
    width = len(coordinates(ranges))
    size = ("unknown" if width == 0 else "single" if width == 1 else
            "two_three" if width <= 3 else "wide")
    q = audit.get("winner_q")
    quality = "Q?" if q is None else "Qhigh" if _at_least(q, 20) else "Qlow"
    gap = _at_least(audit.get("next_gap"), log(10))
    if group in RESCUE_GROUPS:
        # No competitor in the completed band is a separate observation.
        margin = audit.get("pair_margin")
        strength = "absent" if margin is None else str(int(_at_least(margin, log(100))))
        detail = f"{int(_at_least(audit.get('null_gain'), 4))}/{strength}/{quality}"
    else:
        detail = f"{int(bool(donor.get('conflict')))}/{quality}"
    return group, parents, ranges, point, (group, detail), (f"{group}/{size}", f"{int(gap)}/{quality}")


def _count(table, keys, success):
    coarse, detail = keys
    bucket = table.setdefault(coarse, {"total": [0, 0], "detail": {}})
    for counts in (bucket["total"], bucket["detail"].setdefault(detail, [0, 0])):
        counts[0] += 1
        counts[1] += int(success)


def fit(reports, truth):
    model = dict(version=VERSION, path={}, exact={})
    seen = set()
    for row, label in zip(reports, truth, strict=True):
        ident = _id(row)
        if ident != _id(label) or ident in seen:
            raise ValueError(f"duplicate or mismatched ID at {ident}")
        seen.add(ident)
        names = label["parents"]
        if not isinstance(names, list) or any(not isinstance(n, str) or not n for n in names):
            raise ValueError("invalid truth parents")
        x, y = label["x"], label["y"]
        if (x is None) != (y is None):
            raise ValueError("partial truth coordinate")
        target = _point([x, y]) if x is not None else None
        group, pair, _, point, pk, ek = _features(row)
        if not pair or (group in RESCUE_GROUPS and _rescue_block(row)):
            continue
        right = list(pair) == names
        _count(model["path"], pk, right)
        if point is not None:
            _count(model["exact"], ek, right and point == target)
    return model


def validate(model):
    if not isinstance(model, dict) or model.get("version") != VERSION:
        raise ValueError("incompatible calibration model")
    for endpoint in ("path", "exact"):
        table = model.get(endpoint)
        if not isinstance(table, dict):
            raise ValueError("invalid calibration table")
        for key, bucket in table.items():
            parts = key.split("/")
            if (parts[0] not in GROUPS or len(parts) != (1 if endpoint == "path" else 2)
                    or (endpoint == "exact" and parts[1] not in WIDTHS)):
                raise ValueError("unknown calibration stratum")
            if not isinstance(bucket, dict) or not isinstance(bucket.get("detail"), dict):
                raise ValueError("invalid reliability bucket")
            total = bucket.get("total")
            details = list(bucket["detail"].values())
            for counts in [total, *details]:
                if (not isinstance(counts, list) or len(counts) != 2
                        or any(type(n) is not int for n in counts)
                        or not 0 <= counts[1] <= counts[0]):
                    raise ValueError("invalid calibration counts")
            if total != [sum(c[i] for c in details) for i in range(2)]:
                raise ValueError("inconsistent calibration counts")
    return model


def _estimate(table, keys):
    bucket = table.get(keys[0], {})
    n, hits = bucket.get("total", [0, 0])
    if n == 0:
        return None, 0, 0
    local, successes = bucket.get("detail", {}).get(keys[1], [0, 0])
    coarse = (hits + 0.1) / (n + 1)
    return (successes + 8 * coarse) / (local + 8), n, local


def baseline(row):
    term = row.get("terminal", {})
    parents = confirmed(row)
    return dict(id=_id(row), source=row["decision"]["source"], parents=parents,
                call=row["decision"]["call"],
                ranges=row["final"].get("ranges", []) if parents else [],
                selected_point=_point(term.get("selected_point")),
                ranked_point=_point(term.get("ranked_point") or term.get("selected_point")),
                status="existing" if parents else "withheld", path_probability=None,
                exact_probability=None, path_support=0, exact_support=0,
                path_detail_support=0, exact_detail_support=0,
                reason="coupled", candidate=None, candidate_status="none")


def _apply(row, model):
    group, parents, ranges, point, pk, ek = _features(row)
    result = baseline(row)
    audit = row["adaptive"]
    if not parents:
        result["reason"] = audit.get("reason", "no_pair")
        return result
    rescue = group in RESCUE_GROUPS
    weak = group == "rescue_weak"
    candidate = dict(parents=parents, ranges=ranges, ranked_point=point,
                     path_probability=None, exact_probability=None, reason=audit.get("reason"))
    if weak:
        candidate["weak_null"] = True
    result["candidate"] = candidate
    result["candidate_status"] = "proposed" if rescue else "existing"
    block = _rescue_block(row) if rescue else None
    if block:
        result.update(candidate_status="blocked", reason=block)
        candidate["reason"] = block
        return result
    if model is None:
        if rescue:
            result.update(status="withheld", reason="uncalibrated_candidate")
        return result
    pp, pn, pd = _estimate(model["path"], pk)
    pe, en, ed = None, 0, 0
    if point is not None:
        pe, en, ed = _estimate(model["exact"], ek)
        pe = min(pe, pp) if pe is not None and pp is not None else None
    result.update(path_support=pn, exact_support=en, path_detail_support=pd, exact_detail_support=ed)
    candidate.update(path_probability=pp, exact_probability=pe)
    path_threshold = 0.975 if weak else 0.95
    if rescue:
        path_minimum = 60 if weak else 30
        if pp is None or pn < path_minimum or pp < path_threshold:
            result["candidate_status"] = "withheld"
            result["reason"] = "path_support" if pn < path_minimum else "path_probability"
            return result
        result.update(source="cross", call="ambiguous", parents=parents, ranges=ranges,
                      ranked_point=point, status="rescued", candidate_status="accepted", reason="calibrated_path")
    result.update(path_probability=pp, exact_probability=pe)
    if result["selected_point"] is not None or not audit.get("formal_eligible"):
        return result
    if not (rescue or (group == "existing_changed" and changed_ok(row, point))):
        return result
    if point is None or coordinates(ranges) != {tuple(point)}:
        return result
    exact_threshold = 0.80 if weak else 0.60
    exact_minimum = 30 if weak else 20
    if (pp is not None and pp >= path_threshold and pe is not None
            and pe >= exact_threshold and en >= exact_minimum):
        result.update(selected_point=point, status="rescued" if rescue else "promoted_point",
                      reason="calibrated_singleton")
    else:
        result["reason"] = "point_support_or_probability"
    return result


def apply(row, model=None):
    return _apply(row, validate(model) if model is not None else None)


def _open(path, mode):
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, mode + "t", encoding="utf-8")


def _invalid(value):
    raise ValueError(f"invalid JSON constant {value}")


def _rows(path):
    with _open(path, "r") as stream:
        for line in stream:
            yield json.loads(line, parse_constant=_invalid)


@contextmanager
def _output(target):
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as tmp:
        scratch = Path(tmp.name)
    try:
        with _open(scratch, "w") as stream:
            yield stream
        os.replace(scratch, target)
    finally:
        scratch.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    train.add_argument("--truth", required=True, type=Path)
    predict = commands.add_parser("apply")
    predict.add_argument("--model", type=Path)
    for sub in (train, predict):
        sub.add_argument("--reports", required=True, type=Path)
        sub.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    inputs = [args.reports, getattr(args, "truth", None), getattr(args, "model", None)]
    if args.out.resolve() in {p.resolve() for p in inputs if p is not None}:
        parser.error("out must differ from inputs")
    reports = _rows(args.reports)
    if args.command == "fit":
        model = validate(fit(reports, _rows(args.truth)))
        with _output(args.out) as stream:
            stream.write(json.dumps(model, allow_nan=False) + "\n")
        return
    model = None
    if args.model:
        with _open(args.model, "r") as stream:
            model = validate(json.load(stream, parse_constant=_invalid))
    seen = set()
    with _output(args.out) as stream:
        for row in reports:
            ident = _id(row)
            if ident in seen:
                raise ValueError(f"duplicate ID at {ident}")
            seen.add(ident)
            stream.write(json.dumps(_apply(row, model), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
