"""Infer conditional breakpoint windows and calibrate their simulation-only scores."""

import argparse
import csv
import gzip
import json
import math
import multiprocessing
from bisect import bisect_right
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from itertools import zip_longest
from pathlib import Path

_LOCATION = set("point ranges raw_ranges native alias peak mass".split())
_FIELDS = _LOCATION.union(("gain", "votes", "gap", "q"))
_QC = set("id route strand lo hi read_length allow_location".split())
_SIM = "simulation_only_not_directly_validated_on_real_reads"
_MIN = 20
_engine = None
_sizes = {}


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _integer(value):
    return type(value) is int


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _object(pairs):
    result = dict(pairs)
    _need(len(result) == len(pairs), "duplicate JSON key")
    return result


def _load(data):
    def number(token):
        value = float(token)
        _need(math.isfinite(value), "nonfinite JSON number")
        return value
    return json.loads(data, parse_float=number, parse_constant=number, object_pairs_hook=_object)


def _open(path, mode):
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, mode, encoding="utf-8-sig", newline="")


@contextmanager
def _out(path):
    raw = path.open("xb")
    try:
        with ExitStack() as stack:
            stack.enter_context(raw)
            dst = stack.enter_context(gzip.GzipFile(fileobj=raw, mode="wb")) if path.suffix == ".gz" else raw
            def write(row):
                data = json.dumps(row, separators=(",", ":"), allow_nan=False)
                dst.write(data.encode("utf-8") + b"\n")
            yield write
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _rows(stream):
    seen = set()
    for line in stream:
        row = _load(line)
        _need(isinstance(row, dict) and _text(row.get("id")), "missing or empty read ID")
        rid = row["id"]
        _need(rid not in seen, f"duplicate read ID {rid!r}")
        seen.add(rid)
        yield row


def _allow(value):
    flag = value.strip().lower()
    _need(flag in ("1", "true", "yes", "0", "false", "no"), "invalid QC allow_location")
    return flag in ("1", "true", "yes")


def _records(base, reads, stream):
    qc = csv.DictReader(stream, delimiter="\t", strict=True)
    fields = qc.fieldnames or []
    _need(_QC <= set(fields) and all(map(_text, fields)) and len(fields) == len(set(fields)), "invalid QC header")
    for row, read, q in zip_longest(_rows(base), reads, qc):
        _need(all(x is not None for x in (row, read, q)), "FASTQ, base and QC counts differ")
        _need(None not in q and None not in q.values(), "invalid QC field count")
        rid = read.read_id.decode() if isinstance(read.read_id, bytes) else read.read_id
        _need(rid == row["id"] == q["id"], f"FASTQ/base/QC ID mismatch at {rid!r}")
        n = len(read.sequence)
        _need(int(q["read_length"]) == n == row.get("read_length", n) == row.get("length", n), "length mismatch")
        _need(len(read.quality) == n and all(33 <= v <= 126 for v in read.quality), f"invalid quality for {rid!r}")
        _allow(q["allow_location"])
        yield row, read, {k: v for k, v in q.items() if k in _QC or k == "reason"}


def _pair(value):
    return isinstance(value, list) and len(value) == 2 and all(map(_integer, value))


def _check(base, diag, size=None, qc=None, sizes=None):
    _need(isinstance(diag, dict) and set(diag) == {"id", "events"} and base["id"] == diag["id"], "invalid sidecar ID or keys")
    events, items = base["events"], diag["events"]
    _need(isinstance(events, list) and isinstance(items, list) and len(events) == len(items), "event count mismatch")
    if size is None:
        size = base.get("read_length", base.get("length"))
    if size is not None:
        _need(_integer(size) and size >= 0, "invalid read length")
    located = [(i, e["point"]) for i, e in enumerate(events) if e.get("point") is not None]
    _need(all(_integer(p) and p >= 0 and (size is None or p <= size) for _, p in located), "invalid base point")
    previous_end = -1
    for i, (event, item) in enumerate(zip(events, items)):
        _need(isinstance(item, dict) and _integer(item.get("index")) and item["index"] == i, "event index mismatch")
        _need(_text(item.get("status")), "missing diagnostic status")
        if item["status"] != "candidate":
            _need(_LOCATION.isdisjoint(item), "location fields on skipped event")
            continue
        _need(_FIELDS <= item.keys(), "incomplete window candidate")
        _need(base["state"] == "D" and base["strand"] in ("+", "-")
              and event["call"] == "U" and event["point"] is None
              and event["native"] is None and event["ranges"] == [], "ineligible base event")
        if qc is not None:
            _need(_allow(qc["allow_location"])
                  and qc["route"].strip().lower() not in ("exclude", "excluded"), "QC forbids candidate")
        spans, raw, point = item["ranges"], item["raw_ranges"], item["point"]
        _need(isinstance(spans, list) and spans and all(map(_pair, spans)), "invalid oriented ranges")
        _need(all(0 <= a <= b and (size is None or b <= size) for a, b in spans)
              and all(b < c for (_, b), (c, _) in zip(spans, spans[1:])), "unordered or invalid ranges")
        _need(sum(b - a + 1 for a, b in spans) <= 25 and _integer(point)
              and any(a <= point <= b for a, b in spans), "invalid point or excessive interval width")
        _need(previous_end < spans[0][0], "candidate windows overlap or are out of order")
        previous_end = spans[-1][1]
        _need(all((p < spans[0][0] if j < i else p > spans[-1][1]) for j, p in located), "window crosses base point")
        _need(isinstance(raw, list) and len(raw) == len(spans) and all(map(_pair, raw)), "invalid raw ranges")
        if base["strand"] == "+":
            expected = spans
        else:
            n = size if size is not None else raw[0][0] + spans[-1][1]
            expected = [[n - b, n - a] for a, b in reversed(spans)]
        _need(raw == expected and raw[0][0] >= 0, "raw range coordinate mismatch")
        native, alias = item["native"], item["alias"]
        _need(_pair(native) and _pair(alias) and min(native) >= 0
              and 0 <= alias[0] <= native[0] <= alias[1], "invalid native cuts or alias")
        if sizes is not None:
            left, right = event["left"], event["right"]
            _need(left in sizes and right in sizes and alias[1] <= sizes[left]
                  and 0 <= native[1] + alias[0] - native[0]
                  and native[1] + alias[1] - native[0] <= sizes[right], "native alias outside donor")
        for key in ("peak", "mass"):
            _need(_number(item[key]) and 0 <= item[key] <= 1, f"invalid {key}")
        _need(_number(item["gain"]) and _number(item["q"]) and 0 <= item["q"] <= 93, "invalid gain or Phred")
        _need(all(_integer(item[k]) and item[k] >= 0 for k in ("votes", "gap")), "invalid votes or gap")


def _init(constructs):
    global _engine, _sizes
    try:
        from .bp_window import WindowReview

        _sizes = {r.construct_id: len(r.full_seq) for r in constructs}
        _engine = WindowReview(constructs)
    except Exception as exc:
        _engine = exc


def _work(record):
    if isinstance(_engine, Exception):
        raise _engine
    base, read, qc = record
    diag = _engine.review(deepcopy(base), read, qc.copy())
    _check(base, diag, len(read.sequence), qc, _sizes)
    return diag


def _infer(args, stack, write):
    from .io_preprocess import iter_fastq
    from .reference import load_design_manifest

    _need(args.workers >= 1, "workers must be positive")
    design = load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    base = stack.enter_context(_open(args.base, "rt"))
    qc = stack.enter_context(_open(args.qc, "rt"))
    records = _records(base, iter_fastq(args.fastq), qc)
    if args.workers == 1:
        _init(design.constructs)
        rows = map(_work, records)
    else:
        pool = stack.enter_context(multiprocessing.Pool(args.workers, initializer=_init,
                                                       initargs=(design.constructs,)))
        rows = pool.imap(_work, records, chunksize=8)
    for row in rows:
        write(row)


def _bins(item, kind):
    risk = "risk" if item["gap"] <= 12 or item["q"] < 13 or item["gain"] < 5 else "low"
    if kind == "exact":
        primary = f"p{bisect_right((.20, .50), item['peak'])}"
        alias = "unique" if item["alias"][0] == item["alias"][1] else "multi"
        full = f"{primary}/{alias}-{risk}"
    else:
        width = sum(b - a + 1 for a, b in item["ranges"])
        primary = f"w{bisect_right((6, 13), width)}"
        full = f"{primary}/{risk}"
    return full, primary, "all"


def _labels(base, diag, truth):
    from .bp_calibrate import match

    events = truth["events"]
    for actual in events:
        _need(type(actual.get("hidden")) is bool, "invalid truth hidden flag")
        if not actual["hidden"]:
            _need(_integer(actual.get("cut")) and actual["cut"] >= 0, "invalid visible truth cut")
    aligned = match(base, truth)
    for i, item in enumerate(diag["events"]):
        if item["status"] != "candidate":
            continue
        ok = False
        cut = None
        if i in aligned:
            pred, actual = base["events"][i], events[aligned[i]]
            ok = (base["strand"] == truth["strand"] and not actual["hidden"]
                  and (pred["left"], pred["right"]) == (actual["left"], actual["right"]))
            if ok:
                cut = actual["cut"]
        yield item, int(ok and cut == item["point"]), int(ok and any(a <= cut <= b for a, b in item["ranges"]))


def _rescued(base):
    return (base.get("rescue") or {}).get("status") == "accepted"


def _fit(pairs, truth_rows):
    truths = {}
    for row in truth_rows:
        _need(row.get("split") == "calibration" and _text(row.get("template_id"))
              and _text(row.get("clean_hash")) and isinstance(row.get("events"), list)
              and row.get("strand") in ("+", "-"), "invalid calibration truth")
        _need(row["id"] not in truths, "duplicate truth ID")
        truths[row["id"]] = row
    domains = {key: {kind: defaultdict(dict) for kind in ("exact", "cover")}
               for key in ("cells", "rescue_cells")}
    for base, diag in pairs:
        truth = truths.pop(base["id"], None)
        _need(truth is not None, f"missing truth for {base['id']!r}")
        groups = domains["rescue_cells" if _rescued(base) else "cells"]
        for item, exact, cover in _labels(base, diag, truth):
            for kind, hit in (("exact", exact), ("cover", cover)):
                for key in _bins(item, kind):
                    totals = groups[kind][key].setdefault(truth["template_id"], [0, 0])
                    totals[0] += hit
                    totals[1] += 1
    _need(not truths, "extra truth IDs")
    return dict(scope=_SIM, min_templates=_MIN, cells=_summarize(domains["cells"]),
                rescue_cells=_summarize(domains["rescue_cells"]))


def _summarize(groups):
    cells = {}
    for kind, group in groups.items():
        group.setdefault("all", {})
        cells[kind] = {}
        for key, templates in group.items():
            cells[kind][key] = dict(templates=len(templates), events=sum(n for _, n in templates.values()),
                                    hits=math.fsum(h / n for h, n in templates.values()))
    return cells


def _model(model):
    _need(isinstance(model, dict) and set(model) == {"scope", "min_templates", "cells", "rescue_cells"}
          and model["scope"] == _SIM and model["min_templates"] == _MIN, "invalid calibration model")
    _validate_cells(model["cells"])
    _validate_cells(model["rescue_cells"])
    return model


def _validate_cells(cells):
    _need(isinstance(cells, dict) and set(cells) == {"exact", "cover"}, "invalid calibration targets")
    for kind, group in cells.items():
        primaries = ("p0", "p1", "p2") if kind == "exact" else ("w0", "w1", "w2")
        prefixes = ("unique-", "multi-") if kind == "exact" else ("",)
        valid = {f"{p}/{s}{r}" for p in primaries for s in prefixes for r in ("risk", "low")}
        _need(isinstance(group, dict) and "all" in group and group.keys() <= valid.union(primaries, {"all"}), "invalid bins")
        for key, c in group.items():
            _need(isinstance(c, dict) and set(c) == {"templates", "events", "hits"}, "invalid cell")
            n, m, hits = c["templates"], c["events"], c["hits"]
            _need(_integer(n) and _integer(m) and 0 <= n <= m and (n > 0 or m == 0 and key == "all")
                  and _number(hits) and 0 <= hits <= n, "invalid support or template sum")
            if key != "all":
                parent = key.split("/")[0] if "/" in key else "all"
                _need(parent in group and n <= group[parent]["templates"], "invalid parent support")
        for key in ("all", *(p for p in primaries if p in group)):
            children = [v for k, v in group.items() if (k in primaries if key == "all" else k.startswith(key + "/"))]
            _need(sum(v["events"] for v in children) == group[key]["events"] and
                  group[key]["templates"] <= sum(v["templates"] for v in children), "inconsistent cell counts")
    a, b = cells["exact"]["all"], cells["cover"]["all"]
    _need((a["events"], a["templates"]) == (b["events"], b["templates"]) and a["hits"] <= b["hits"], "inconsistent targets")


def _score(item, model, rescued=False):
    result = {"scope": _SIM, "domain": "rescue" if rescued else "standard"}
    for kind in ("exact", "cover"):
        group = model["rescue_cells" if rescued else "cells"][kind]
        for level, key in zip(("full", "single", "overall"), _bins(item, kind)):
            c = group.get(key)
            if c and (c["templates"] >= _MIN or level == "overall"):
                n = c["templates"]
                result["p_" + kind] = None if level == "overall" else (c["hits"] + .5) / (n + 1)
                result[kind + "_support"] = dict(templates=n, events=c["events"], level=level, bin=key)
                break
    if result["p_cover"] is None:
        result["p_exact"] = None
    elif result["p_exact"] is not None:
        result["p_exact"] = min(result["p_exact"], result["p_cover"])
    return result


def _pairs(base, diag):
    for row, side in zip_longest(_rows(base), _rows(diag)):
        _need(row is not None and side is not None, "base and sidecar counts differ")
        _check(row, side)
        yield row, side


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name, flags in (("infer", "manifest fastq base qc out"), ("fit", "base diag truth out"),
                        ("apply", "base diag model out")):
        sub = subs.add_parser(name)
        for flag in flags.split():
            sub.add_argument("--" + flag, type=Path, required=True)
        if name == "infer":
            sub.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    with _out(args.out) as write, ExitStack() as stack:
        if args.command == "infer":
            _infer(args, stack, write)
            return
        def source(path):
            return stack.enter_context(_open(path, "rt"))
        pairs = _pairs(source(args.base), source(args.diag))
        if args.command == "fit":
            write(_model(_fit(pairs, _rows(source(args.truth)))))
            return
        model = _model(_load(source(args.model).read()))
        for base, diag in pairs:
            for item in diag["events"]:
                if item["status"] == "candidate":
                    item["confidence"] = _score(item, model, rescued=_rescued(base))
            write(diag)


if __name__ == "__main__":
    main()
