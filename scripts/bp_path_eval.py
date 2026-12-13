"""Evaluate frozen, path-repaired and locally refined breakpoint predictions."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import bp_junction_eval as je
from recomb_eval.bp_calibrate import match


STAGES = ("R", "A", "B")
STRATA = "all unique_J I J with_loss hidden multi single triple".split()
DETAIL = ("id template_id quality loss truth_index truth_type hidden unique truth_point "
          "native_x native_y stage matched stable issued source pred_index pred_point pred_nx pred_ny "
          "ranges width exact_read native_exact within5 interval_hit call").split()
COUNTS = "n matched issued exact_read native_exact within5 hit i_to_j stable_i_to_j".split()
METRICS = "localization coverage width_median width_p90 exact_rate".split()
AUDIT = ("reads negative false_positive multi_exact multi_reads unmatched_predictions_issued "
         "hidden_issued events_issued").split()


def identifier(value):
    return isinstance(value, str) and bool(value.strip()) and value.isprintable()


def records(path):
    for row in je.records(path):
        if not identifier(row["id"]):
            raise ValueError(f"malformed read id {row['id']!r} in {path}")
        yield row


def check_switches(read):
    events = read["events"]
    if not isinstance(events, list):
        raise ValueError(f"expected an event list on {read['id']!r}")
    for event in events:
        left, right = event["left"], event["right"]
        if any(type(p) is not int and not identifier(p) for p in (left, right)):
            raise ValueError(f"invalid donor identifier on {read['id']!r}")
        if left == right:
            raise ValueError(f"switch with identical donors on {read['id']!r}")


def validate(read, length):
    check_switches(read)
    if read["state"] not in ("D", "N", "U") or read["strand"] not in ("+", "-", None):
        raise ValueError(f"invalid prediction state or strand on {read['id']!r}")
    for event in read["events"]:
        point, native = event["point"], event["native"]
        if event["call"] not in ("J", "I", "B", "U") or not isinstance(event["source"], str):
            raise ValueError(f"invalid call or source on {read['id']!r}")
        event["ranges"] = je.intervals(event["ranges"], length)
        if native is not None and min(je.pair(native)) < 0:
            raise ValueError(f"negative native coordinate on {read['id']!r}")
        if point is None:
            if event["ranges"] or native is not None or event["call"] != "U":
                raise ValueError(f"unlocated event has localization or call on {read['id']!r}")
        else:
            je.coord(point, length)
            if read["strand"] is None:
                raise ValueError(f"located event lacks orientation on {read['id']!r}")


def fixed(event):
    return tuple(event[k] for k in ("left", "right", "native", "call", "point", "ranges"))


def transition(old, new, stage, quality):
    if (old["state"], old["strand"]) != (new["state"], new["strand"]):
        raise ValueError(f"{stage} changed state or strand on {new['id']!r}")
    previous = (fixed(e) for e in old["events"] if e["point"] is not None)
    expected = next(previous, None)
    for event in new["events"]:
        if event["point"] is None:
            continue
        if fixed(event) == expected:
            expected = next(previous, None)
            continue
        width = sum(hi - lo + 1 for lo, hi in event["ranges"])
        if event["call"] != "U" or not 1 <= width <= 5:
            raise ValueError(f"{stage} has an invalid newly located event on {new['id']!r}")
        if stage == "B" and quality != "low":
            raise ValueError(f"B introduced a point on a {quality} read {new['id']!r}")
    if expected is not None:
        raise ValueError(f"{stage} failed to preserve ordered located events on {new['id']!r}")


class Summary:
    def __init__(self):
        self.counts = Counter()
        self.widths = []

    def add(self, row):
        c = self.counts
        c["n"] += 1
        for key in ("matched", "issued", "exact_read", "native_exact", "within5"):
            c[key] += row.get(key, 0)
        c["hit"] += row.get("interval_hit", 0)
        wrong = row["truth_type"] == "I" and row["call"] == "J"
        c["i_to_j"] += wrong
        c["stable_i_to_j"] += wrong and row["stable"]
        if row["issued"]:
            self.widths.append(row["width"])

    def result(self):
        c = {k: self.counts[k] for k in COUNTS}
        widths = sorted(self.widths)
        return dict(c, localization=c["hit"] / c["n"] if c["n"] else None,
                    coverage=c["hit"] / c["issued"] if c["issued"] else None,
                    exact_rate=c["exact_read"] / c["n"] if c["n"] else None,
                    width_median=je.percentile(widths, 0.5),
                    width_p90=je.percentile(widths, 0.9))


def evaluate_read(truth, reads, details, totals, audits):
    length, quality = truth["length"], truth["error"]
    if type(length) is not int or length < 0 or quality not in ("low", "high", "clean"):
        raise ValueError(f"invalid length or quality on {truth['id']!r}")
    if truth["strand"] not in ("+", "-", None):
        raise ValueError(f"invalid truth strand on {truth['id']!r}")
    check_switches(truth)
    events = truth["events"]
    bases = []
    for j, event in enumerate(events):
        if min(je.pair(event["native"])) < 0:
            raise ValueError(f"negative native truth coordinate on {truth['id']!r}")
        fields, *_ = je.truth_fields(truth, j, event, length)
        groups = set(je.strata(fields, len(events))).intersection(STRATA)
        if not fields["hidden"]:
            groups.add("multi" if len(events) >= 2 else "single")
            if len(events) == 3:
                groups.add("triple")
        bases.append((fields, groups))
    previous_wrong = set()
    for s, stage in enumerate(STAGES):
        read = reads[stage]
        validate(read, length)
        if s:
            transition(reads[STAGES[s - 1]], read, stage, quality)
        pred = read["events"]
        matches = match(read, truth)
        reverse = {j: i for i, j in matches.items()}
        stable = [len(options) == 1 and not can_skip
                  for options, can_skip in je.possible_partners(read, truth)]
        issued = {i for i, e in enumerate(pred) if e["point"] is not None and e["ranges"]}
        multi = len(events) >= 2
        counts = dict(reads=1, negative=int(not events),
                      false_positive=int(not events and read["state"] == "D"),
                      multi_reads=int(multi), multi_exact=int(multi and len(matches) == len(events) == len(pred)),
                      events_issued=len(issued), unmatched_predictions_issued=len(issued - matches.keys()),
                      hidden_issued=sum(events[matches[i]]["hidden"] for i in issued & matches.keys()))
        for q in (quality, "ALL"):
            audits[q, stage].update(counts)
        wrong = set()
        for j, (fields, groups) in enumerate(bases):
            i = reverse.get(j)
            row = dict(fields, stage=stage, matched=int(i is not None), stable=0, source="none")
            if i is not None:
                e = pred[i]
                row.update(stable=int(stable[i]), source=e["source"],
                           pred_index=i + 1, pred_point=e["point"])
                if e["point"] is not None:
                    distance = abs(e["point"] - row["truth_point"])
                    row.update(exact_read=int(distance == 0), within5=int(distance <= 5))
                if i in issued:
                    ranges = e["ranges"]
                    row.update(issued=1, call=e["call"], ranges=json.dumps(ranges, separators=(",", ":")),
                               width=sum(hi - lo + 1 for lo, hi in ranges),
                               interval_hit=int(any(lo <= row["truth_point"] <= hi for lo, hi in ranges)))
                    if e["native"] is not None:
                        x, y = e["native"]
                        row.update(pred_nx=x, pred_ny=y,
                                   native_exact=int((x, y) == (row["native_x"], row["native_y"])))
            if not row["hidden"] and row["truth_type"] == "I" and row["call"] == "J":
                wrong.add(j)
            details.writerow({k: row.get(k) for k in DETAIL})
            for q in (quality, "ALL"):
                for group in groups:
                    totals[q, stage, group].add(row)
        if s and wrong - previous_wrong:
            raise ValueError(f"{stage} newly scored visible I->J on {truth['id']!r}, truth index {min(wrong - previous_wrong) + 1}")
        previous_wrong = wrong


def evaluate(truth_path, base_path, path_path, local_path, out):
    inputs = {label: {row["id"]: row for row in records(path)}
              for label, path in (("truth", truth_path), ("A", path_path), ("B", local_path))}
    totals, audits = defaultdict(Summary), defaultdict(Counter)
    qualities = {"ALL"}
    out = Path(out)
    out.mkdir()
    try:
        with je.writer(out / "details.tsv", DETAIL) as details:
            for base in records(base_path):
                key = base["id"]
                for label, index in inputs.items():
                    if key not in index:
                        raise ValueError(f"missing {label} record for {key!r}")
                truth = inputs["truth"].pop(key)
                reads = dict(R=base, A=inputs["A"].pop(key), B=inputs["B"].pop(key))
                evaluate_read(truth, reads, details, totals, audits)
                qualities.add(truth["error"])
        for label, index in inputs.items():
            if index:
                raise ValueError(f"{label} contains id absent from R: {next(iter(index))!r}")
        with (
            je.writer(out / "summary.tsv", ["quality", "stage", "stratum", *COUNTS, *METRICS]) as summary,
            je.writer(out / "audit.tsv", ["quality", "stage", *AUDIT]) as audit,
        ):
            for q in sorted(qualities):
                for stage in STAGES:
                    counts = audits[q, stage]
                    audit.writerow(dict(quality=q, stage=stage, **{k: counts[k] for k in AUDIT}))
                    for group in STRATA:
                        summary.writerow(dict(quality=q, stage=stage, stratum=group,
                                              **totals[q, stage, group].result()))
    except BaseException:
        for name in ("details.tsv", "summary.tsv", "audit.tsv"):
            (out / name).unlink(missing_ok=True)
        out.rmdir()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("truth", "base", "path", "local", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        evaluate(args.truth, args.base, args.path, args.local, args.out)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
