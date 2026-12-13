"""Evaluate neutral, recovered, and optionally calibrated breakpoint proposals."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import bp_junction_eval as je
from recomb_eval.bp_calibrate import match


DETAIL = [name for name in je.DETAIL if name != "model"]
DETAIL += "stage source pred_index stable truth_event".split()
COUNTS = "n issued interval_hit exact_read native_exact within5 i_to_j".split()
METRICS = "localization coverage width_median width_p90".split()
AUDIT = ("reads negative false_positive events_issued unmatched_predictions_issued "
         "hidden_issued stable_i_to_j newly_issued extra_candidates").split()


def indexed(path):
    return {row["id"]: row for row in je.records(path)}


def take(index, key, label):
    try:
        return index.pop(key)
    except KeyError as exc:
        raise ValueError(f"missing {label} record for {key!r}") from exc


def checked_native(value):
    xy = je.pair(value)
    if min(xy) < 0:
        raise ValueError(f"negative native coordinate in {value!r}")
    return xy


def neutral(event, length):
    review = event.get("junction_review")
    if review is not None:
        if not isinstance(review, dict):
            raise ValueError("expected a junction_review object")
        review = {k: review[k] for k in ("neutral", "unavailable") if k in review}
    p = je.proposals(dict(event, junction_review=review), length)["E"]
    if p.get("native") is not None:
        checked_native(list(p["native"]))
    p["source"] = "baseline" if p["point"] is not None else "none"
    return p


def compact(event, length):
    point, call, source = event["point"], event["call"], event["source"]
    if point is not None:
        je.coord(point, length)
    ranges = je.intervals(event["ranges"], length)
    xy = None if event["native"] is None else checked_native(event["native"])
    if call not in ("J", "I", "B", "U") or source not in ("baseline", "recovered", "none"):
        raise ValueError(f"invalid compact call/source {call!r}/{source!r}")
    if point is None and (ranges or xy is not None or call != "U" or source != "none"):
        raise ValueError("unlocated compact event has a range, native pair, call, or source")
    return dict(point=point, ranges=ranges, native=xy, call=call, source=source,
                raw_call=call, map_j=None, j_mass=None, junctions=[])


def layout(read):
    return read["state"], read["strand"], [(e["left"], e["right"]) for e in read["events"]]


def fixed_fields(event):
    return {k: v for k, v in event.items() if k not in ("ranges", "original_ranges", "raw_ranges", "margin")}


def validate_calibration(event, original, ranges, strand, length):
    if "margin" in event:
        margin = event["margin"]
        if type(margin) is not int or margin < 0:
            raise ValueError(f"invalid calibration margin {margin!r}")
    if "original_ranges" in event and je.intervals(event["original_ranges"], length) != original:
        raise ValueError("R original_ranges differ from F ranges")
    if "raw_ranges" in event:
        raw = je.intervals(event["raw_ranges"], length)
        if ranges and strand not in ("+", "-"):
            raise ValueError(f"cannot orient ranges for strand {strand!r}")
        expected = ([(length - hi, length - lo) for lo, hi in reversed(ranges)]
                    if strand == "-" else ranges)
        if raw != expected:
            raise ValueError("R raw_ranges differ from R ranges in raw orientation")


def stage_calls(reads, length):
    base = reads["E"]
    expected = layout(base)
    calls = {"E": [neutral(e, length) for e in base["events"]]}
    for stage, read in reads.items():
        if stage == "E":
            continue
        if layout(read) != expected:
            raise ValueError(f"{stage} changed state, strand, or directed pairs on {read['id']!r}")
        extras = read["extra_candidates"]
        if not isinstance(extras, list):
            raise ValueError("expected an extra_candidates list")
        if stage == "R" and extras != reads["F"]["extra_candidates"]:
            raise ValueError(f"R changed extra_candidates on {read['id']!r}")
        for extra in extras:
            if not isinstance(extra, dict) or extra.get("call", "U") != "U":
                raise ValueError(f"invalid extra candidate or call on {read['id']!r}")
            if extra.get("point") is not None:
                je.coord(extra["point"], length)
            if "ranges" in extra:
                je.intervals(extra["ranges"], length)
            if extra.get("native") is not None:
                checked_native(extra["native"])
        calls[stage] = []
        for i, event in enumerate(read["events"]):
            p = compact(event, length)
            e = calls["E"][i]
            if stage == "F":
                if e["point"] is not None:
                    if any(p[k] != e[k] for k in ("point", "native", "ranges", "call", "source")):
                        raise ValueError(f"F changed neutral event {i + 1} on {read['id']!r}")
                elif p["point"] is not None and (p["call"], p["source"]) != ("U", "recovered"):
                    raise ValueError(f"invalid recovery at event {i + 1} on {read['id']!r}")
            else:
                f = reads["F"]["events"][i]
                if fixed_fields(event) != fixed_fields(f):
                    raise ValueError(f"R changed fixed fields at event {i + 1} on {read['id']!r}")
                original = calls["F"][i]["ranges"]
                validate_calibration(event, original, p["ranges"], read["strand"], length)
                if not je.covers(p["ranges"], original):
                    raise ValueError(f"R narrowed event {i + 1} on {read['id']!r}")
            calls[stage].append(p)
    return calls


def issued(p):
    return p["point"] is not None and bool(p["ranges"])


class Summary:
    def __init__(self):
        self.counts = Counter()
        self.widths = []

    def add(self, row):
        self.counts["n"] += 1
        for name in COUNTS[1:-1]:
            self.counts[name] += row.get(name) or 0
        self.counts["i_to_j"] += row["truth_type"] == "I" and row["call"] == "J"
        if row["issued"]:
            self.widths.append(row["width"])

    def result(self):
        c = {k: self.counts[k] for k in COUNTS}
        widths = sorted(self.widths)
        return dict(c, localization=c["interval_hit"] / c["n"] if c["n"] else None,
                    coverage=c["interval_hit"] / c["issued"] if c["issued"] else None,
                    width_median=je.percentile(widths, 0.5),
                    width_p90=je.percentile(widths, 0.9))


def evaluate_read(truth, reads, details, totals, audits):
    base, length, quality = reads["E"], truth["length"], truth["error"]
    if type(length) is not int or length < 0:
        raise ValueError(f"invalid read length on {truth['id']!r}")
    if quality not in ("clean", "low", "high") or base["state"] not in ("D", "N", "U"):
        raise ValueError(f"invalid quality or prediction state on {truth['id']!r}")
    calls = stage_calls(reads, length)
    matches = match(base, truth)
    reverse = {j: i for i, j in matches.items()}
    stable = [len(partners) == 1 and not can_skip
              for partners, can_skip in je.possible_partners(base, truth)]
    events = truth["events"]
    for stage, predictions in calls.items():
        negative = not events
        audit = Counter(reads=1, negative=int(negative),
                        false_positive=int(negative and base["state"] == "D"),
                        extra_candidates=len(reads[stage].get("extra_candidates", [])))
        for i, p in enumerate(predictions):
            if not issued(p):
                continue
            audit["events_issued"] += 1
            audit["newly_issued"] += not issued(calls["E"][i])
            if i not in matches:
                audit["unmatched_predictions_issued"] += 1
            else:
                event = events[matches[i]]
                audit["hidden_issued"] += event["hidden"]
                audit["stable_i_to_j"] += (stable[i] and not event["hidden"]
                                           and event["generating_type"] == "I" and p["call"] == "J")
        for q in (quality, "ALL"):
            audits[q, stage].update(audit)
    for j, event in enumerate(events):
        checked_native(event["native"])
        fields, target, clean, equiv = je.truth_fields(truth, j, event, length)
        i = reverse.get(j)
        for stage, predictions in calls.items():
            p = predictions[i] if i is not None else None
            row = je.score(fields, target, clean, equiv, event.get("slot") or 0,
                           stage, p)
            row["stage"] = row.pop("model")
            if stage != "E":
                row.pop("correct_j", None)
                if p is not None:
                    row["raw_call"] = p["call"]
            row.update(source=p["source"] if p is not None else "none",
                       pred_index=None if i is None else i + 1, stable=int(i is not None and stable[i]),
                       truth_event=json.dumps(event, separators=(",", ":")))
            details.writerow(row)
            for q in (quality, "ALL"):
                for group in je.strata(fields, len(events)):
                    totals[q, stage, group].add(row)


def evaluate(truth_path, base_path, candidate_path, out, calibrated_path=None):
    indices = {"truth": indexed(truth_path), "F": indexed(candidate_path)}
    if calibrated_path is not None:
        indices["R"] = indexed(calibrated_path)
    stages = ("E", "F", "R") if calibrated_path is not None else ("E", "F")
    totals, audits = defaultdict(Summary), defaultdict(Counter)
    qualities = {"ALL"}
    out = Path(out)
    out.mkdir()
    try:
        with je.writer(out / "details.tsv", DETAIL) as details:
            for base in je.records(base_path):
                key = base["id"]
                truth = take(indices["truth"], key, "truth")
                reads = {"E": base}
                for stage in stages[1:]:
                    reads[stage] = take(indices[stage], key, stage)
                qualities.add(truth["error"])
                evaluate_read(truth, reads, details, totals, audits)
        for label, index in indices.items():
            if index:
                raise ValueError(f"{label} contains ID absent from base: {next(iter(index))!r}")
        with (
            je.writer(out / "summary.tsv",
                      ["quality", "stage", "stratum", *COUNTS, *METRICS]) as summary,
            je.writer(out / "audit.tsv", ["quality", "stage", *AUDIT]) as audit,
        ):
            for q in sorted(qualities):
                for stage in stages:
                    counts = audits[q, stage]
                    audit.writerow(dict(quality=q, stage=stage,
                                        **{k: counts[k] for k in AUDIT}))
                    for group in je.STRATA:
                        stats = totals[q, stage, group].result()
                        summary.writerow(dict(quality=q, stage=stage, stratum=group,
                                              **stats))
    except BaseException:
        for name in ("details.tsv", "summary.tsv", "audit.tsv"):
            (out / name).unlink(missing_ok=True)
        out.rmdir()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("truth", "base", "candidate", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--calibrated", type=Path)
    args = parser.parse_args(argv)
    try:
        evaluate(args.truth, args.base, args.candidate, args.out, args.calibrated)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
