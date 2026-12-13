"""Recalibrate issued breakpoint ranges on reads with mean FASTQ Phred below 18.

Fit on an independent labeled calibration split and freeze the model before
blind evaluation. The empirical target is conditional on issuance, a directed
event match and visibility. Correlated cuts within reads limit interpretation
of the event-level quantile and preclude a universal coverage guarantee.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .bp_calibrate import _coord, _digest, _expand, _margin, _read_info, _records, _write, match


FORMAT = "bp-recover-ranges-below-q18-1"
SOURCES = ("baseline", "recovered")
MIN_EVENTS = 100


def _events(row):
    events = row["events"]
    if not isinstance(events, list):
        raise ValueError(f"expected an event list for {row['id']!r}")
    for event in events:
        for key in ("left", "right"):
            label = event[key]
            if type(label) not in (str, int) or (isinstance(label, str) and not label.strip()):
                raise ValueError(f"invalid {key} donor label for {row['id']!r}")
    return events


def _prediction(row, n):
    strand = row["strand"]
    if row["state"] not in ("D", "U", "N") or strand not in ("+", "-", None, ".", "?"):
        raise ValueError(f"invalid prediction state or strand for {row['id']!r}")
    if not isinstance(row["extra_candidates"], list):
        raise ValueError(f"expected a candidate list for {row['id']!r}")
    for event in _events(row):
        if "original_ranges" in event:
            raise ValueError(f"already recalibrated event for {row['id']!r}")
        point, ranges, source = event["point"], event["ranges"], event["source"]
        if source not in (*SOURCES, "none") or not isinstance(ranges, list):
            raise ValueError(f"invalid event source or ranges for {row['id']!r}")
        if (point is not None or ranges) and strand not in ("+", "-"):
            raise ValueError(f"missing coordinate strand for {row['id']!r}")
        if point is not None:
            _coord(point, n)
        if source == "none" and point is not None and ranges:
            raise ValueError(f"issued interval without a source for {row['id']!r}")
        previous = -1
        for interval in ranges:
            if not isinstance(interval, list) or len(interval) != 2:
                raise ValueError(f"expected two interval endpoints for {row['id']!r}")
            lo, hi = (_coord(x, n) for x in interval)
            if lo <= previous or lo > hi:
                raise ValueError(f"expected ordered disjoint inclusive ranges for {row['id']!r}")
            previous = hi


def _truth(row, n):
    if type(row["length"]) is not int or row["length"] != n or row["strand"] not in ("+", "-"):
        raise ValueError(f"invalid truth length or strand for {row['id']!r}")
    for event in _events(row):
        if type(event["hidden"]) is not bool:
            raise ValueError(f"expected boolean hidden label for {row['id']!r}")
        if event["cut"] is not None or not event["hidden"]:
            _coord(event["cut"], n)


def _aligned(pred, lengths, groups):
    remaining = set(lengths)
    if not remaining or remaining != groups.keys():
        raise ValueError("expected complete nonempty FASTQ lengths and quality groups")
    for row in pred:
        rid = row["id"]
        if rid not in remaining or groups[rid] not in ("below_q18", "at_least_q18"):
            raise ValueError(f"unexpected or duplicate prediction ID or invalid quality group for {rid!r}")
        remaining.remove(rid)
        _prediction(row, lengths[rid])
        yield row, lengths[rid], groups[rid] == "below_q18"
    if remaining:
        raise ValueError(f"missing predictions for {len(remaining)} FASTQ records")


def _quantile(hist, level):
    count = sum(hist.values())
    if count < MIN_EVENTS:
        raise ValueError(f"need at least {MIN_EVENTS} relevant events, found {count}")
    index = _margin(range(count), level)
    if index == "full":
        raise ValueError(f"unsupported finite-sample rank for level {level} and count {count}")
    for distance, frequency in sorted(hist.items()):
        if index < frequency:
            return distance
        index -= frequency
    raise ValueError("inconsistent distance histogram")


def _summary(histograms, level):
    if type(level) is not int or not 1 <= level <= 100:
        raise ValueError("level must be an integer percentage in [1, 100]")
    pooled = histograms["baseline"] + histograms["recovered"]
    margin = _quantile(pooled, level)
    sources = {}
    for source, hist in histograms.items():
        count = sum(hist.values())
        sources[source] = {
            "count": count,
            "histogram": {str(k): hist[k] for k in sorted(hist)},
            "margin": _quantile(hist, level) if count >= MIN_EVENTS else None,
        }
    return {"count": sum(pooled.values()), "margin": margin, "sources": sources}


def _fit(pred, truth, lengths, groups, level=97):
    labels = {}
    for row in truth:
        rid = row["id"]
        if rid not in lengths or rid in labels:
            raise ValueError(f"unexpected or duplicate truth ID {rid!r}")
        _truth(row, lengths[rid])
        labels[rid] = row
    if labels.keys() != lengths.keys():
        raise ValueError("truth and FASTQ ID sets differ")
    histograms = {source: Counter() for source in SOURCES}
    for row, _, low in _aligned(pred, lengths, groups):
        target = labels.pop(row["id"])
        if not low:
            continue
        for i, j in match(row, target).items():
            event, label = row["events"][i], target["events"][j]
            if label["hidden"] or event["point"] is None or not event["ranges"]:
                continue
            cut = label["cut"]
            distance = min(max(lo - cut, cut - hi, 0) for lo, hi in event["ranges"])
            histograms[event["source"]][distance] += 1
    return {
        "format": FORMAT,
        "level": level,
        "training_id_hashes": sorted(map(_digest, lengths)),
        **_summary(histograms, level),
    }


def _validate(model):
    if model["format"] != FORMAT or set(model["sources"]) != set(SOURCES):
        raise ValueError("unrecognized interval model format or sources")
    ids = model["training_id_hashes"]
    if not isinstance(ids, list) or not ids or any(
        not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h) for h in ids
    ):
        raise ValueError("invalid training ID digests")
    trained = set(ids)
    if len(trained) != len(ids):
        raise ValueError("duplicate training ID digests")
    histograms = {}
    for source in SOURCES:
        hist = Counter()
        for key, value in model["sources"][source]["histogram"].items():
            if not re.fullmatch(r"0|[1-9][0-9]*", key) or type(value) is not int or value <= 0:
                raise ValueError(f"invalid {source} distance histogram")
            hist[int(key)] = value
        histograms[source] = hist
    expected = _summary(histograms, model["level"])
    for key, value in expected.items():
        if json.dumps(model[key], sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f"inconsistent interval model field {key!r}")
    return trained


def _apply(pred, model, lengths, groups):
    trained = _validate(model)
    for row, n, low in _aligned(pred, lengths, groups):
        if _digest(row["id"]) in trained:
            raise ValueError(f"calibration ID reused at inference: {row['id']!r}")
        events = []
        for event in row["events"]:
            original = event["ranges"]
            margin = 0
            ranges = original
            if low and event["point"] is not None and original:
                margin = model["sources"][event["source"]]["margin"]
                if margin is None:
                    margin = model["margin"]
                ranges = _expand(original, margin, n)
            raw = ranges
            if row["strand"] == "-":
                raw = [[n - hi, n - lo] for lo, hi in reversed(ranges)]
            events.append(dict(event, original_ranges=original, ranges=ranges, raw_ranges=raw, margin=margin))
        yield dict(row, events=events)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    fit = modes.add_parser("fit", help="fit on an independent labeled calibration split")
    fit.add_argument("--truth", type=Path, required=True)
    fit.add_argument("--level", type=int, default=97)
    apply = modes.add_parser("apply", help="apply frozen margins to a disjoint split")
    apply.add_argument("--model", type=Path, required=True)
    for mode in (fit, apply):
        for option in ("--fastq", "--pred", "--out"):
            mode.add_argument(option, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        lengths, groups = _read_info(args.fastq, True)
        pred = _records(args.pred)
        if args.command == "fit":
            model = _fit(pred, _records(args.truth), lengths, groups, args.level)
            _write(args.out, [model])
        else:
            with args.model.open(encoding="utf-8") as stream:
                model = json.load(stream)
            _write(args.out, _apply(pred, model, lengths, groups))
    except (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
