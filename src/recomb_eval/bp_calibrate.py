"""Fit and apply empirical confidence calibration to joint breakpoint calls."""

import argparse
import hashlib
import json
import math
from itertools import groupby
from pathlib import Path

from .io_preprocess import iter_fastq


FIELDS = {
    "p_event": "event_score",
    "p_visible_given_event": "visible_score",
    "p_within5": "local_score",
    "p_junction": "junction_score",
}
LEVELS = (90, 95)


def match(pred, truth):
    """Match the LCS of directed donor pairs, retaining event list order."""
    if pred["strand"] not in ("+", "-") or pred["strand"] != truth["strand"]:
        return {}
    a = [(e["left"], e["right"]) for e in pred["events"]]
    b = [(e["left"], e["right"]) for e in truth["events"]]
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in reversed(range(n)):
        for j in reversed(range(m)):
            if a[i] == b[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    result = {}
    i = j = 0
    while i < n and j < m:
        if a[i] == b[j]:
            result[i] = j
            i += 1
            j += 1
        elif dp[i][j + 1] >= dp[i + 1][j]:
            j += 1
        else:
            i += 1
    return result


def _score(value):
    if value is None:
        return None
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"expected a probability score or null, got {value!r}")
    return float(value)


def _joint(event):
    scores = [_score(event.get(k)) for k in ("event_score", "visible_score", "local_score")]
    available = [value for value in scores if value is not None]
    return math.prod(available) if available else None


def _curve(samples, minimum):
    n = len(samples)
    if n < minimum:
        return None
    bins = min(10, n // minimum)
    target = (n + bins - 1) // bins
    blocks = []
    size = good = used = 0
    for score, group in groupby(sorted(samples), key=lambda item: item[0]):
        for _, label in group:
            size += 1
            good += label
        if used + size < n and (size < target or n - used - size < minimum):
            continue
        blocks.append([score, size, good, 1])
        used += size
        size = good = 0

    def rate(block):
        _, count, hits, priors = block
        return (hits + priors) / (count + 2 * priors)

    pooled = []
    for block in blocks:
        pooled.append(block)
        while len(pooled) >= 2 and rate(pooled[-2]) > rate(pooled[-1]):
            hi, n2, h2, w2 = pooled.pop()
            _, n1, h1, w1 = pooled.pop()
            pooled.append([hi, n1 + n2, h1 + h2, w1 + w2])
    return [{"hi": block[0], "n": block[1], "p": rate(block)} for block in pooled]


def _estimate(curve, value):
    value = _score(value)
    if value is None or not curve:
        return None
    for block in curve:
        if value <= block["hi"]:
            return block["p"]
    return curve[-1]["p"]


def _coord(x, length):
    if type(x) is not int or not 0 <= x <= length:
        raise ValueError(f"interbase coordinate {x!r} outside integer domain [0, {length}]")
    return x


def _calls(row, length):
    if row["state"] not in ("D", "U", "N"):
        raise ValueError(f"invalid state for {row['id']!r}")
    _score(row["read_score"])
    for e in row["events"]:
        if (e["ranges"] or e["point"] is not None) and row["strand"] not in ("+", "-"):
            raise ValueError(f"missing strand for coordinates on {row['id']!r}")
        if e["point"] is not None:
            _coord(e["point"], length)
        for a, b in e["ranges"]:
            if _coord(a, length) > _coord(b, length):
                raise ValueError(f"reversed interval on {row['id']!r}")
        for field in FIELDS.values():
            _score(e.get(field))


def _margin(errors, level):
    if not errors:
        return None
    rank = ((len(errors) + 1) * level + 99) // 100
    return errors[rank - 1] if rank <= len(errors) else "full"


def _expand(ranges, margin, length):
    if not ranges:
        return []
    if margin is None:
        return None
    if margin == "full":
        return [[0, length]]
    merged = []
    for a, b in sorted(ranges):
        lo, hi = max(0, a - margin), min(length, b + margin)
        if merged and lo <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def _digest(identifier):
    return hashlib.sha256(identifier.encode("utf-8")).hexdigest()


def _records(path):
    seen = set()
    with Path(path).open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            identifier = row["id"]
            if not isinstance(identifier, str) or not identifier or identifier in seen:
                raise ValueError(f"invalid or duplicate ID {identifier!r} in {path}")
            seen.add(identifier)
            yield row


def _read_info(path, by_quality):
    lengths = {}
    groups = {} if by_quality else None
    for read in iter_fastq(Path(path)):
        if read.read_id in lengths:
            raise ValueError(f"duplicate FASTQ ID {read.read_id!r}")
        lengths[read.read_id] = len(read.sequence)
        if by_quality:
            quality = read.quality
            if not isinstance(quality, bytes) or not quality or len(quality) != len(read.sequence):
                raise ValueError(f"empty, invalid or length-mismatched quality for {read.read_id!r}")
            if min(quality) < 33 or max(quality) > 126:
                raise ValueError(f"invalid Phred+33 quality for {read.read_id!r}")
            mean_q = (sum(quality) - 33 * len(quality)) / len(quality)
            if not math.isfinite(mean_q):
                raise ValueError(f"nonfinite mean quality for {read.read_id!r}")
            groups[read.read_id] = "below_q18" if mean_q < 18 else "at_least_q18"
    return lengths, groups


def _fit(pred, truth, lengths, minimum, groups=None):
    if minimum < 1:
        raise ValueError("--min-bin must be positive")
    labels = {r["id"]: r for r in truth}
    buckets = {}
    ids = []

    def add(name, value, outcome):
        value = _score(value)
        if value is not None:
            samples[name].append((value, int(outcome)))

    for row in pred:
        identifier = row["id"]
        if identifier not in labels or identifier not in lengths:
            raise ValueError(f"missing truth or FASTQ record for {identifier!r}")
        t = labels.pop(identifier)
        length = lengths[identifier]
        _calls(row, length)
        if t["kind"] not in ("switch", "deletion", "multi_deletion"):
            raise ValueError(f"unknown truth kind for {identifier!r}")
        group = groups[identifier] if groups is not None else None
        if group not in buckets:
            buckets[group] = ({name: [] for name in ("p_read", *FIELDS, "p_joint5")}, [])
        samples, errors = buckets[group]
        ids.append(_digest(identifier))
        add("p_read", row["read_score"], t["kind"] == "switch")
        matches = match(row, t)
        for i, e in enumerate(row["events"]):
            hit = i in matches
            add("p_event", e.get("event_score"), hit)
            point = e["point"]
            close = False
            if hit:
                ev = t["events"][matches[i]]
                if type(ev["hidden"]) is not bool:
                    raise ValueError(f"expected boolean hidden label for {identifier!r}")
                visible = not ev["hidden"]
                add("p_visible_given_event", e.get("visible_score"), visible)
                if visible:
                    cut = _coord(ev["cut"], length)
                    if point is not None:
                        close = abs(point - cut) <= 5
                        add("p_within5", e.get("local_score"), close)
                    if ev.get("generating_type") in ("I", "J"):
                        add("p_junction", e.get("junction_score"), ev["generating_type"] == "J")
                    if e["ranges"]:
                        errors.append(min(max(a - cut, cut - b, 0) for a, b in e["ranges"]))
            if point is not None:
                add("p_joint5", _joint(e), close)
    if labels or not ids:
        raise ValueError("fit requires identical, nonempty prediction and truth ID sets")
    model = {
        "format": "bp-calibration-q18-1" if groups is not None else "bp-calibration-1",
        "training_id_hashes": sorted(ids),
        "min_bin": minimum,
    }
    fitted = {}
    for group, (samples, errors) in buckets.items():
        errors.sort()
        fitted[group] = {
            "curves": {k: _curve(v, minimum) for k, v in samples.items()},
            "sample_counts": {k: len(v) for k, v in samples.items()},
            "interval_count": len(errors),
            "margins": {str(level): _margin(errors, level) for level in LEVELS},
        }
    if groups is None:
        model.update(fitted[None])
    else:
        model["groups"] = fitted
    return model


def _apply(pred, model, lengths, groups=None):
    grouped = model["format"] == "bp-calibration-q18-1"
    if not grouped and model["format"] != "bp-calibration-1":
        raise ValueError("unrecognized calibration model")
    trained = set(model["training_id_hashes"])
    for row in pred:
        identifier = row["id"]
        if _digest(identifier) in trained:
            raise ValueError(f"calibration ID reused at inference: {identifier!r}")
        if identifier not in lengths:
            raise ValueError(f"missing FASTQ record for {identifier!r}")
        length = lengths[identifier]
        _calls(row, length)
        calibration = model
        if grouped:
            if groups is None or identifier not in groups:
                raise ValueError(f"missing FASTQ quality group for {identifier!r}")
            group = groups[identifier]
            if group not in model["groups"]:
                raise ValueError(f"unsupported quality group {group!r} for {identifier!r}")
            calibration = model["groups"][group]
        curves = calibration["curves"]
        out = dict(row, p_read=_estimate(curves["p_read"], row["read_score"]), events=[])
        for e in row["events"]:
            event = dict(e)
            for name, field in FIELDS.items():
                score = e.get(field)
                if name == "p_within5" and e["point"] is None:
                    score = None
                event[name] = _estimate(curves[name], score)
            joint = _joint(e) if e["point"] is not None else None
            event["p_joint5"] = _estimate(curves["p_joint5"], joint)
            for level in LEVELS:
                oriented = _expand(e["ranges"], calibration["margins"][str(level)], length)
                raw = oriented
                if oriented and row["strand"] == "-":
                    raw = [[length - b, length - a] for a, b in reversed(oriented)]
                event[f"cut_sets_{level}"] = oriented
                event[f"raw_cut_sets_{level}"] = raw
            out["events"].append(event)
        yield out


def _write(path, rows):
    path = Path(path)
    stream = path.open("x", encoding="utf-8", newline="\n")
    try:
        with stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    except BaseException:
        path.unlink()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    fit = modes.add_parser("fit", help="fit on a labeled calibration split")
    fit.add_argument("--truth", type=Path, required=True)
    fit.add_argument("--min-bin", type=int, default=20)
    fit.add_argument("--by-quality", action="store_true", help="fit separately below and at or above mean Q18")
    apply = modes.add_parser("apply", help="apply a frozen calibration model")
    apply.add_argument("--model", type=Path, required=True)
    for mode in (fit, apply):
        for opt in ("--pred", "--fastq", "--out"):
            mode.add_argument(opt, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        pred = _records(args.pred)
        if args.command == "fit":
            lengths, groups = _read_info(args.fastq, args.by_quality)
            model = _fit(pred, _records(args.truth), lengths, args.min_bin, groups)
            _write(args.out, [model])
        else:
            with args.model.open(encoding="utf-8") as src:
                model = json.load(src)
            lengths, groups = _read_info(args.fastq, model["format"] == "bp-calibration-q18-1")
            _write(args.out, _apply(pred, model, lengths, groups))
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
