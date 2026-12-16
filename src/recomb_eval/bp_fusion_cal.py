"""Fit simulation calibration groups on development reads and annotate held-out fusion calls."""

import argparse
import hashlib
import json
import math
import re
from bisect import bisect_left, bisect_right
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

from .bp_calibrate import match
from .bp_walk_cli import cli
from .params import resolve_params
from .reference import load_design_manifest


LEVELS = {
    "cross": ("state route low status professor gain pair", "state route low status professor",
              "state route low", "state"),
    "path": ("source low count unresolved agreement slots", "source low count unresolved",
             "source low count", "source low", "source"),
    "points": ("source low support ident pair margin", "source low support ident",
               "source low support", "source support", "source low", "source"),
}
KINDS = ("ordered", "return", "skip", "unknown")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(row):
    rid = row["id"]
    require(isinstance(rid, str) and rid and type(row["length"]) is int and row["length"] > 0,
            "invalid read ID or length")
    return hashlib.sha256(rid.encode("utf-8")).hexdigest()


def keys(task, **values):
    return [json.dumps({k: values[k] for k in level.split()}, separators=(",", ":"))
            for level in LEVELS[task]]


def bucket(value, edges):
    require(type(value) in (float, int) and math.isfinite(value), "invalid numeric evidence")
    return bisect_right(edges, value)


def flag(value):
    require(value is None or type(value) is bool, "invalid evidence flag")
    return value


def coordinate(value, length):
    require(type(value) is int and 0 <= value <= length, "invalid interbase cut")
    return value


def features(row, cal_params=None):
    cal = cal_params if cal_params is not None else resolve_params(None).calibration
    stage = row["integrated"]
    sel = stage["selection"]
    donors, events = sel["donors"], sel["events"]
    state, route, status = row["fused_state"], row["route"], row["status"]
    low, professor = row["low_quality"], row["professor"]
    require(stage.get("id", row["id"]) == row["id"] and stage.get("strand") in (None, "+", "-")
            and state in ("D", "N", "U") and isinstance(status, str) and status
            and route in ("official", "none", "tile_only", "tile_walk", "joint_ordered",
                          "structural_walk", "joint_ordered_fuzzy", "joint_gapped", "single_parent_glrt")
            and type(low) is bool and type(professor) is bool, "invalid fusion evidence")
    require(isinstance(donors, list) and all(isinstance(d, str) and d for d in donors)
            and isinstance(events, list) and sel["source"] in ("baseline", "walk_candidate"),
            "invalid integrated selection")
    source = ("joint_ordered" if route in ("joint_ordered", "joint_ordered_fuzzy", "joint_gapped") else
              "baseline" if sel["source"] == "baseline" else "structural_walk")
    agreement = flag(row.get("teacher_agreement"))
    counts = row["reliable_slots"]
    require(isinstance(counts, dict) and all(type(n) is int and n >= 0 for n in counts.values()),
            "invalid reliable slot counts")
    contexts = row["event_context"]
    require(isinstance(contexts, list) and len(events) == len(contexts), "event context count mismatch")
    points, slots, named_support = [], [], []
    for e, ctx in zip(events, contexts):
        pair = e["left"], e["right"]
        require(all(isinstance(d, str) and d for d in pair) and pair == (ctx["left"], ctx["right"])
                and e.get("kind", "ordered") in KINDS, "invalid directed event or context")
        sides = [ctx.get(k + "_reliable_slots") for k in ("left", "right")]
        require(all(n is None or type(n) is int and n >= 0 for n in sides), "invalid event slot counts")
        supported = None if None in sides else min(sides) > 0
        slots.append(supported)
        teacher_pair = flag(ctx.get("professor_pair"))
        if teacher_pair and supported is not None:
            named_support.append(supported)
        margin = ctx.get("split_margin", row.get("split_margin"))
        margin = None if margin is None else bucket(margin, cal.split_margin_edges)
        confidence, raw = e.get("point_confidence"), e.get("raw_support")
        support = None
        if confidence is not None:
            support = ["confidence", bucket(confidence, cal.confidence_edges)]
            require(0 <= confidence <= 1, "point confidence outside [0,1]")
        elif raw is not None:
            support = ["raw", bucket(raw, cal.raw_support_edges)]
        ident = e.get("identifiability")
        require(ident is None or isinstance(ident, str), "invalid identifiability")
        point = e.get("point")
        if point is not None:
            coordinate(point, row["length"])
        points.append([] if point is None else keys("points", source=source, low=low, support=support,
                                                    ident=ident, pair=teacher_pair, margin=margin))
    pair_support = any(named_support) if named_support else agreement
    if professor and agreement and donors and counts:
        pair_support = all(counts.get(d, 0) > 0 for d in (donors[0], donors[-1]))
    cross = keys("cross", state=state, route=route, low=low, status=status, professor=professor,
                 gain=bucket(row["advantage"], cal.advantage_edges), pair=pair_support)
    unresolved = flag(sel.get("unresolved"))
    if unresolved is None:
        unresolved = state == "U" or any(e.get("point") is None for e in events)
    path = keys("path", source=source, low=low, count=len(events), unresolved=unresolved,
                agreement=agreement if status == "full_length" else None,
                slots=all(slots) if slots and None not in slots else None) if donors else []
    return cross, path, points


def axis(intervals, value):
    require(type(value) is int, "invalid native coordinate")
    for i, (lo, hi) in enumerate(intervals):
        if lo <= value <= hi and hi > lo:
            return i + Fraction(value - lo, hi - lo)
    raise ValueError("native coordinate outside manifest slots")


def fit(predictions, truths, coords):
    groups, seen = {task: {} for task in LEVELS}, set()

    def record(task, candidates, correct):
        for key in candidates:
            cell = groups[task].setdefault(key, [0, 0])
            cell[0] += int(correct)
            cell[1] += 1

    for row, truth in zip(predictions, truths, strict=True):
        fingerprint = digest(row)
        require(fingerprint not in seen and row["id"] == truth["id"] and type(truth["length"]) is int
                and row["length"] == truth["length"], "duplicate ID or misaligned development streams")
        seen.add(fingerprint)
        cross, path, points = features(row)
        stage = row["integrated"]
        donors, events = (stage["selection"][k] for k in ("donors", "events"))
        names = [b["donor"] for b in truth["blocks"]]
        kinds = []
        for e in truth["events"]:
            left, right = e["native"]
            delta = axis(coords[e["right"]], right) - axis(coords[e["left"]], left)
            kinds.append("skip" if 2 * delta >= 1 else "return" if 2 * delta <= -1 else "ordered")
            coordinate(e["cut"], truth["length"])
        oriented = stage["strand"] in ("+", "-") and stage["strand"] == truth["strand"]
        mapping = match({"strand": stage["strand"], "events": events}, truth) if oriented else {}
        aligned = [(e["left"], e["right"]) for e in events] == list(zip(donors, donors[1:]))
        record("cross", cross, len(set(names)) >= 2)
        record("path", path, oriented and donors == names and aligned and len(mapping) == len(events)
               and [e.get("kind", "ordered") for e in events] == kinds)
        for i, candidates in enumerate(points):
            record("points", candidates, i in mapping and events[i].get("point") == truth["events"][mapping[i]]["cut"])
    require(seen, "empty development set")
    return {"version": 1, "training_sha256": sorted(seen), "groups": groups}


def validate(model):
    require(isinstance(model, dict) and type(model.get("version")) is int and model["version"] == 1,
            "invalid fusion calibration version")
    ids, groups = model.get("training_sha256"), model.get("groups")
    require(isinstance(ids, list) and ids and all(isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s)
            for s in ids) and ids == sorted(set(ids)), "invalid training fingerprints")
    require(isinstance(groups, dict) and groups.keys() == LEVELS.keys(), "invalid calibration tables")
    total = 0
    for task, table in groups.items():
        require(isinstance(table, dict), "invalid calibration table")
        for key, cell in table.items():
            fields = json.loads(key)
            require(isinstance(fields, dict) and " ".join(fields) in LEVELS[task]
                    and json.dumps(fields, separators=(",", ":")) == key and isinstance(cell, list)
                    and len(cell) == 2 and all(type(n) is int for n in cell)
                    and 0 <= cell[0] <= cell[1] and cell[1] > 0, "invalid calibration cell")
            if task != "points":
                require(cell[1] <= len(ids), "invalid read count")
            if task == "cross" and list(fields) == ["state"]:
                require(fields["state"] in ("D", "N", "U"), "invalid state group")
                total += cell[1]
    require(total == len(ids), "development count differs from cross groups")
    return model


def _annotate(row, model, seen, cal_params=None):
    cal = cal_params if cal_params is not None else resolve_params(None).calibration
    fingerprint = digest(row)
    ids = model["training_sha256"]
    i = bisect_left(ids, fingerprint)
    require(i == len(ids) or ids[i] != fingerprint, "development read reused at application")
    require(fingerprint not in seen, "duplicate application read")
    seen.add(fingerprint)
    cross, path, points = features(row, cal)

    def cell(task, candidates):
        for key in candidates:
            correct, n = model["groups"][task].get(key, (0, 0))
            if n >= cal.fusion_cal_min_count:
                alpha = cal.jeffreys_alpha
                return dict(probability=(correct + alpha) / (n + 2 * alpha), n=n, key=key)
        return dict(probability=None, n=0, key=None)

    return dict(row, fusion_confidence=dict(cross=cell("cross", cross), path=cell("path", path),
                                            points=[cell("points", p) for p in points]))


def annotate(row, model, params=None):
    cal = resolve_params(params).calibration
    return _annotate(row, validate(model), set(), cal)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, names in (("fit", ("manifest", "pred", "truth", "out")), ("apply", ("pred", "model", "out"))):
        sub = commands.add_parser(command)
        for name in names:
            sub.add_argument("--" + name, type=Path, required=True)
        sub.add_argument("--params", type=Path, default=None, help="optional PipelineParams JSON")
        sub.add_argument("--cal-v2", action="store_true", help="use equivalence-aware IRLS cal_v2 model")
    args = parser.parse_args(argv)
    inputs = [p for k, p in vars(args).items() if k not in ("command", "out") and isinstance(p, Path)]
    if args.out.exists() and any(args.out.samefile(p) for p in inputs):
        parser.error("output aliases an input")
    from .params import load_json
    cfg = load_json(args.params) if args.params else None
    cal_params = cfg.calibration if cfg is not None else None
    with ExitStack() as stack:
        def rows(path):
            return cli._rows(stack.enter_context(cli._open(path, "rt")))

        if args.command == "fit":
            design = load_design_manifest(args.manifest, num_fragments=15, split_points=None)
            coords = {c.construct_id: c.split_coords for c in design.constructs}
            if args.cal_v2:
                from . import bp_cal_v2 as cal2
                model = cal2.fit_cal_v2(rows(args.pred), rows(args.truth), coords, temperature_scale=True)
                cal2.save_cal_v2(model, args.out)
            else:
                model = fit(rows(args.pred), rows(args.truth), coords)
                with args.out.open("x", encoding="utf-8") as out:
                    json.dump(validate(model), out, sort_keys=True)
        else:
            if args.cal_v2:
                from . import bp_cal_v2 as cal2
                model = cal2.load_cal_v2(args.model)
                write, seen = stack.enter_context(cli._out(args.out)), set()
                for row in rows(args.pred):
                    write(cal2._annotate_row_v2(row, model, seen))
            else:
                model = validate(json.loads(args.model.read_text(encoding="utf-8")))
                write, seen = stack.enter_context(cli._out(args.out)), set()
                for row in rows(args.pred):
                    write(_annotate(row, model, seen, cal_params=cal_params))


if __name__ == "__main__":
    main()
