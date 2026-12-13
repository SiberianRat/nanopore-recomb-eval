"""Evaluate joint topology changes and subsequent breakpoint localization."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import bp_junction_eval as je
import bp_path_eval as pe
from recomb_eval.bp_calibrate import match


STAGES = ("B", "J", "L")
STRATA = ("all multi fully_visible_multi short20 short40 short60 short60_visible "
          "short60_hidden middle41_60 return_short60 single with_loss I unique_J").split()
PATH = ("id template_id quality stage loss count min_middle hidden path_exact pred_count "
        "issued unmatched_issued hidden_issued negative_fp").split()
PATH_COUNTS = ("reads path_exact pred_count issued unmatched_issued hidden_issued negative_fp "
               "correct_to_wrong wrong_to_correct").split()
OUTPUTS = ("details.tsv", "paths.tsv", "summary.tsv", "paths_summary.tsv")


def direction(event):
    return event["left"], event["right"]


def check_transition(old, new, stage, quality):
    pe.transition(old, new, stage, quality)
    before, after = old["events"], new["events"]
    if stage == "localized":
        if list(map(direction, before)) != list(map(direction, after)):
            raise ValueError(f"localization changed directed path on {new['id']!r}")
        for previous, current in zip(before, after):
            if previous["point"] is not None and not same_located(previous, current):
                raise ValueError(f"localization changed a located event on {new['id']!r}")
            if previous["point"] is None and current["point"] is not None:
                width = sum(hi - lo + 1 for lo, hi in current["ranges"])
                if current["call"] != "U" or not 1 <= width <= 5:
                    raise ValueError(f"invalid localization at previously empty slot on {new['id']!r}")
        return

    # Take the earliest finishing span for each old switch. This leaves the
    # longest possible suffix for the remaining switches and located anchors.
    index = 0
    pending_right = None
    for event in after:
        previous = before[index] if index < len(before) else None
        if event["point"] is not None:
            if previous is None or not same_located(previous, event):
                raise ValueError(f"joint introduced or changed a located event on {new['id']!r}")
            index += 1
        elif previous is not None and previous["point"] is None:
            left, right = direction(event)
            if left == previous["left"] or left == pending_right:
                pending_right = right
                if right == previous["right"]:
                    index += 1
                    pending_right = None
            else:
                pending_right = None
    if index != len(before):
        raise ValueError(f"joint failed to extend the ordered base path on {new['id']!r}")


def same_located(left, right):
    return pe.fixed(left) == pe.fixed(right) and left["source"] == right["source"]


def read_groups(truth):
    events = truth["events"]
    gaps = [abs(right["clean_cut"] - left["clean_cut"])
            for left, right in zip(events, events[1:])]
    minimum = min(gaps, default=None)
    hidden = any(event["hidden"] for event in events)
    groups = {"all"}
    if truth["loss"] not in ("none", "no_loss"):
        groups.add("with_loss")
    if len(events) == 1:
        groups.add("single")
    if gaps:
        groups.add("multi")
        if not hidden:
            groups.add("fully_visible_multi")
        for cutoff in (20, 40, 60):
            if minimum <= cutoff:
                groups.add(f"short{cutoff}")
        if minimum <= 60:
            groups.add("short60_hidden" if hidden else "short60_visible")
            if minimum > 40:
                groups.add("middle41_60")
            if any(gap <= 60 and direction(a) == direction(b)[::-1]
                   for gap, a, b in zip(gaps, events, events[1:])):
                groups.add("return_short60")
    return groups, minimum, int(hidden)


def event_groups(row):
    if row["truth_type"] == "I":
        return {"I"}
    return {"unique_J"} if row["unique"] else set()


def detail(field, stage, i, pred, stable):
    row = dict(field, stage=stage, matched=int(i is not None), source="none", stable=0)
    if i is None:
        return row
    event = pred[i]
    point, ranges = event["point"], event["ranges"]
    row.update(pred_index=i + 1, pred_point=point, source=event["source"], stable=int(stable[i]))
    if point is not None:
        distance = abs(point - row["truth_point"])
        row.update(exact_read=int(distance == 0), within5=int(distance <= 5))
    if ranges:
        row.update(issued=1, call=event["call"], ranges=json.dumps(ranges, separators=(",", ":")),
                   width=sum(hi - lo + 1 for lo, hi in ranges),
                   interval_hit=int(any(lo <= row["truth_point"] <= hi for lo, hi in ranges)))
        if event["native"] is not None:
            x, y = event["native"]
            row.update(pred_nx=x, pred_ny=y,
                       native_exact=int((x, y) == (row["native_x"], row["native_y"])))
    return row


def evaluate_read(truth, reads, details, paths, totals, path_totals):
    length, quality = truth["length"], truth["error"]
    if type(length) is not int or length < 0 or quality not in ("clean", "high", "low"):
        raise ValueError(f"invalid length or quality on {truth['id']!r}")
    if truth["strand"] not in ("+", "-", None):
        raise ValueError(f"invalid truth strand on {truth['id']!r}")
    pe.check_switches(truth)
    events = truth["events"]
    fields = [je.truth_fields(truth, j, event, length)[0]
              for j, event in enumerate(events)]
    if any(min(row["native_x"], row["native_y"]) < 0 for row in fields):
        raise ValueError(f"negative native truth coordinate on {truth['id']!r}")
    groups, minimum, hidden = read_groups(truth)
    read_strata = groups.copy()
    for field in fields:
        if not field["hidden"]:
            read_strata.update(event_groups(field))
    truth_path = list(map(direction, events))
    prior_exact, prior_wrong = None, set()
    for index, stage in enumerate(STAGES):
        read = reads[stage]
        pe.validate(read, length)
        if index:
            check_transition(reads[STAGES[index - 1]], read,
                             "joint" if stage == "J" else "localized", quality)
        pred = read["events"]
        matches = match(read, truth)
        reverse = {j: i for i, j in matches.items()}
        stable = [len(options) == 1 and not can_skip
                  for options, can_skip in je.possible_partners(read, truth)]
        issued = {i for i, event in enumerate(pred) if event["ranges"]}
        detected = read["state"] == "D"
        exact = int(list(map(direction, pred)) == truth_path
                    and read["strand"] == truth["strand"] and (not events or detected))
        path_row = dict(id=truth["id"], template_id=truth["template_id"],
                        quality=quality, stage=stage, loss=truth["loss"], count=len(events),
                        min_middle=minimum, hidden=hidden, path_exact=exact, pred_count=len(pred),
                        issued=len(issued), unmatched_issued=len(issued - matches.keys()),
                        hidden_issued=sum(events[matches[i]]["hidden"] for i in issued & matches.keys()),
                        negative_fp=int(not events and detected))
        paths.writerow(path_row)
        counts = {k: path_row[k] for k in PATH_COUNTS if k in path_row}
        counts.update(reads=1, correct_to_wrong=int(prior_exact == 1 and not exact),
                      wrong_to_correct=int(prior_exact == 0 and exact))
        for q in (quality, "ALL"):
            for group in read_strata:
                path_totals[q, stage, group].update(counts)
        wrong = set()
        for j, field in enumerate(fields):
            row = detail(field, stage, reverse.get(j), pred, stable)
            details.writerow({k: row.get(k) for k in pe.DETAIL})
            if row["hidden"]:
                continue
            if row["truth_type"] == "I" and row["call"] == "J":
                wrong.add(j)
            for group in groups | event_groups(row):
                for q in (quality, "ALL"):
                    totals[q, stage, group].add(row)
        if index and wrong - prior_wrong:
            j = min(wrong - prior_wrong)
            raise ValueError(f"{stage} newly scored visible I->J on {truth['id']!r}, truth index {j + 1}")
        prior_exact, prior_wrong = exact, wrong


def evaluate(truth_path, base_path, joint_path, localized_path, out):
    inputs = {label: {row["id"]: row for row in pe.records(path)}
              for label, path in (("truth", truth_path), ("J", joint_path), ("L", localized_path))}
    totals, path_totals = defaultdict(pe.Summary), defaultdict(Counter)
    qualities = {"ALL"}
    out = Path(out)
    out.mkdir()
    try:
        with (je.writer(out / "details.tsv", pe.DETAIL) as details,
              je.writer(out / "paths.tsv", PATH) as paths):
            for base in pe.records(base_path):
                key = base["id"]
                for label, records in inputs.items():
                    if key not in records:
                        raise ValueError(f"missing {label} record for {key!r}")
                truth = inputs["truth"].pop(key)
                reads = dict(B=base, J=inputs["J"].pop(key), L=inputs["L"].pop(key))
                evaluate_read(truth, reads, details, paths, totals, path_totals)
                qualities.add(truth["error"])
        for label, records in inputs.items():
            if records:
                raise ValueError(f"{label} contains id absent from base: {next(iter(records))!r}")
        keys = ["quality", "stage", "stratum"]
        with (je.writer(out / "summary.tsv", [*keys, *pe.COUNTS, *pe.METRICS]) as summary,
              je.writer(out / "paths_summary.tsv", [*keys, *PATH_COUNTS, "path_exact_rate"]) as paths):
            for q in sorted(qualities):
                for stage in STAGES:
                    for group in STRATA:
                        label = dict(quality=q, stage=stage, stratum=group)
                        summary.writerow(dict(label, **totals[q, stage, group].result()))
                        counts = path_totals[q, stage, group]
                        rate = counts["path_exact"] / counts["reads"] if counts["reads"] else None
                        paths.writerow(dict(label, path_exact_rate=rate,
                                            **{k: counts[k] for k in PATH_COUNTS}))
    except BaseException:
        for name in OUTPUTS:
            (out / name).unlink(missing_ok=True)
        out.rmdir()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("truth", "base", "joint", "localized", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        evaluate(args.truth, args.base, args.joint, args.localized, args.out)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
