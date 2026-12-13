"""Evaluate paired breakpoint predictions in oriented, interbase read coordinates."""

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

from recomb_eval.bp_calibrate import match


MODELS = ("D_raw", "D_cal", "E", "P", "G")
BRANCHES = {"E": "neutral", "P": "prior", "G": "guarded"}
D_CALLS = {"only_interior": "I", "both": "B", "only_junction": "J"}
STRATA = ("all", "J", "I", "unique_J", "unique_I", "ambiguous_J", "ambiguous_I",
          "no_loss", "with_loss", "single_no_loss_unique_J", "hidden")
DETAIL = ("id template_id quality loss truth_index truth_type unique hidden truth_point "
          "native_x native_y signed_offset matched issued model pred_point ranges width "
          "exact_read within5 interval_hit eq_covered pred_nx pred_ny native_exact "
          "native_equivalent call raw_call map_j j_mass correct_j reverted "
          "review_unavailable").split()
COUNTS = ("n matched issued hit exact_read within5 eq_covered native_exact native_equivalent "
          "correct_j call_J raw_J map_J call_I call_B reverted").split()
METRICS = "localization coverage width_median width_p90 exact_read_fraction".split()
AUDIT = ("reads truth_positive detected_positive true_positive negative false_positive events_issued "
         "unmatched_predictions_issued hidden_issued missing_reviews").split()
EFFECT_METRICS = ("exact_read", "interval_hit", "native_exact", "correct_j",
                  "map_j", "call_J", "raw_J")
PAIRING = ("id quality pred_index matched_index possible_indices can_skip stable truth_types "
           "hidden_flags located neutral_call prior_call guarded_call prior_exact_candidates").split()


def records(path):
    seen = set()
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, str) or not key or key in seen:
                raise ValueError(f"invalid or duplicate id {key!r} in {path}")
            seen.add(key)
            yield row


def coord(value, length):
    if type(value) is not int or not 0 <= value <= length:
        raise ValueError(f"invalid interbase coordinate {value!r} for length {length}")
    return value


def intervals(values, length):
    if not isinstance(values, list):
        raise ValueError(f"expected an interval list, got {values!r}")
    result = []
    for interval in values:
        lo, hi = interval
        result.append((coord(lo, length), coord(hi, length)))
    result.sort()
    previous = -1
    for lo, hi in result:
        if lo > hi or lo <= previous:
            raise ValueError(f"reversed or overlapping intervals {values!r}")
        previous = hi
    return result


def covers(ranges, target):
    i = 0
    for lo, hi in target:
        cursor = lo
        while i < len(ranges) and ranges[i][1] < cursor:
            i += 1
        while cursor <= hi:
            if i == len(ranges) or ranges[i][0] > cursor:
                return False
            cursor = ranges[i][1] + 1
            if cursor <= hi:
                i += 1
    return True


def pair(value):
    if not isinstance(value, list) or len(value) != 2 or any(type(x) is not int for x in value):
        raise ValueError(f"expected a pair of integers, got {value!r}")
    return tuple(value)


def proposals(event, length):
    """Keep a shared D point even when calibration could not issue a cut set."""
    point = event["point"]
    if point is not None:
        coord(point, length)
    raw = intervals(event["ranges"], length)
    cal = [] if event["cut_sets_95"] is None else intervals(event["cut_sets_95"], length)
    call = D_CALLS.get((event.get("details") or {}).get("classification"), "U")
    predictions = {}
    for model, ranges in (("D_raw", raw), ("D_cal", cal)):
        predictions[model] = dict(point=point, ranges=ranges, call=call)
    review = event.get("junction_review")
    if point is None and review is not None:
        raise ValueError("junction_review on an unlocated event")
    if review is not None and not isinstance(review, dict):
        raise ValueError("expected a junction_review object")
    review = review or {}
    for model, branch in BRANCHES.items():
        part = review.get(branch) or {}
        reason = review.get("unavailable") or part.get("unavailable")
        if reason is not None or not part:
            missing = reason or ("absent" if point is not None else None)
            predictions[model] = dict(point=None, ranges=[], unavailable=missing)
            continue
        if any(part[k] not in ("J", "B", "I") for k in ("call", "raw_call")):
            raise ValueError(f"invalid call or raw_call in {branch} junction review")
        ranges = intervals(part["ranges"], length)
        p = coord(part["point"], length)
        mass = part["j_mass"]
        if type(mass) not in (int, float) or not 0 <= mass <= 1:
            raise ValueError(f"invalid junction mass {mass!r}")
        if type(part["map_j"]) is not bool:
            raise ValueError("expected boolean map_j")
        predictions[model] = dict(point=p, ranges=ranges, native=pair(part["native"]),
                                  call=part["call"], raw_call=part["raw_call"], j_mass=mass,
                                  map_j=int(part["map_j"]), junctions=part["junctions"])
        if model == "G":
            if type(review.get("reverted")) is not bool:
                raise ValueError("expected boolean junction_review.reverted for guarded result")
            predictions[model]["reverted"] = int(review["reverted"])
    return predictions


def strata(row, event_count):
    if row["hidden"]:
        return ("hidden",)
    kind = row["truth_type"]
    no_loss = row["loss"] in ("none", "no_loss")
    groups = ["all", kind, ("unique_" if row["unique"] else "ambiguous_") + kind,
              "no_loss" if no_loss else "with_loss"]
    if event_count == 1 and no_loss and row["unique"] and kind == "J":
        groups.append("single_no_loss_unique_J")
    return groups


def truth_fields(truth, index, event, length):
    kind = event["generating_type"]
    if kind not in ("I", "J") or type(event["hidden"]) is not bool:
        raise ValueError(f"invalid truth event on {truth['id']!r}")
    cut = coord(event["cut"], length)
    nx, ny = pair(event["native"])
    lo, hi = pair(event["equivalent_clean"])
    clean = event["clean_cut"]
    if type(clean) is not int or not 0 <= lo <= clean <= hi:
        raise ValueError(f"invalid clean equivalence interval on {truth['id']!r}")
    target = intervals(event["equivalent_oriented"], length)
    row = dict(id=truth["id"], template_id=truth["template_id"],
               quality=truth["error"], loss=truth["loss"],
               truth_index=index + 1, truth_type=kind, unique=int(lo == hi),
               hidden=int(event["hidden"]), truth_point=cut, native_x=nx, native_y=ny,
               signed_offset=event.get("signed_offset"),
               issued=0, call="U", ranges="[]")
    return row, target, clean, (lo, hi)


def score(base, target, clean, equiv, slot, model, proposal):
    row = dict(base, model=model, matched=int(proposal is not None))
    if proposal is None:
        return row
    point, ranges = proposal["point"], proposal["ranges"]
    issued = int(point is not None and bool(ranges))
    row.update(pred_point=point, ranges=json.dumps(ranges, separators=(",", ":")),
               issued=issued, review_unavailable=proposal.get("unavailable"))
    if point is not None:
        distance = abs(point - row["truth_point"])
        row.update(exact_read=int(distance == 0), within5=int(distance <= 5))
    if issued:
        row.update(width=sum(b - a + 1 for a, b in ranges),
                   interval_hit=int(any(a <= row["truth_point"] <= b for a, b in ranges)),
                   eq_covered=int(covers(ranges, target)), call=proposal["call"])
    native = proposal.get("native")
    if native is not None and issued:
        x, y = native
        dx, dy = x - row["native_x"], y - row["native_y"]
        exact = dx == dy == 0
        row.update(pred_nx=x, pred_ny=y, native_exact=int(exact),
                   native_equivalent=int(dx == dy and equiv[0] <= clean + dx <= equiv[1]),
                   raw_call=proposal["raw_call"], map_j=proposal["map_j"],
                   j_mass=proposal["j_mass"], reverted=proposal.get("reverted"),
                   correct_j=int(row["truth_type"] == "J" and row["call"] == "J"
                                 and exact and proposal["junctions"] == [slot - 1]))
    return row


def percentile(sorted_values, fraction):
    if not sorted_values:
        return None
    rank = (len(sorted_values) - 1) * fraction
    lower = math.floor(rank)
    return sorted_values[lower] + (sorted_values[math.ceil(rank)] - sorted_values[lower]) * (rank - lower)


class Summary:
    def __init__(self):
        self.counts = Counter()
        self.widths = []

    def add(self, row):
        counts = self.counts
        counts["n"] += 1
        for key in ("matched", "issued", "exact_read", "within5", "eq_covered",
                    "native_exact", "native_equivalent", "correct_j", "reverted"):
            counts[key] += row.get(key) or 0
        counts["hit"] += row.get("interval_hit", 0)
        for call in "JIB":
            counts["call_" + call] += row["call"] == call
        counts["raw_J"] += row.get("raw_call") == "J"
        counts["map_J"] += row.get("map_j", 0)
        if row["issued"]:
            self.widths.append(row["width"])

    def result(self, model):
        c = self.counts
        values = {key: c[key] for key in COUNTS}
        # Localization includes unmatched and unissued truths. Coverage conditions on issuance.
        if c["n"]:
            values.update(localization=c["hit"] / c["n"], exact_read_fraction=c["exact_read"] / c["n"])
        if c["issued"]:
            values["coverage"] = c["hit"] / c["issued"]
        if model.startswith("D_"):
            values.update(dict.fromkeys(("native_exact", "native_equivalent", "raw_J", "map_J", "correct_j")))
        values["reverted"] = c["reverted"] if model == "G" else None
        widths = sorted(self.widths)
        return dict(values, width_median=percentile(widths, 0.5), width_p90=percentile(widths, 0.9))


def lcs_prefixes(left, right):
    """Return LCS lengths for every pair of prefixes, including empty prefixes."""
    table = [[0] * (len(right) + 1)]
    for pair in left:
        previous = table[-1]
        row = [0]
        for j, other in enumerate(right):
            if pair == other:
                row.append(previous[j] + 1)
            else:
                row.append(max(previous[j + 1], row[-1]))
        table.append(row)
    return table


def possible_partners(pred, truth):
    """Yield feasible zero-based truth indices and a skip flag for each prediction."""
    if pred["strand"] not in ("+", "-") or pred["strand"] != truth["strand"]:
        for _ in pred["events"]:
            yield [], True
        return
    a = [(event["left"], event["right"]) for event in pred["events"]]
    b = [(event["left"], event["right"]) for event in truth["events"]]
    forward = lcs_prefixes(a, b)
    backward = lcs_prefixes(a[::-1], b[::-1])
    n, m = len(a), len(b)
    optimum = forward[n][m]
    for i, pair in enumerate(a):
        prefix = forward[i]
        suffix = backward[n - i - 1]
        # Fix the pair (i, j) and optimize independently on each side of it.
        possible = [j for j, other in enumerate(b)
                    if pair == other and prefix[j] + 1 + suffix[m - j - 1] == optimum]
        # Skipping i allows any truth boundary between the two subalignments.
        can_skip = any(prefix[j] + suffix[m - j] == optimum for j in range(m + 1))
        yield possible, can_skip


def pairing_rows(pred, truth, matches, calls):
    events = truth["events"]
    for i, (possible, can_skip) in enumerate(possible_partners(pred, truth)):
        original = matches.get(i)
        assert (can_skip if original is None else original in possible), (
            f"original match inconsistent with optimal alignments on {pred['id']!r}, prediction {i + 1}")
        models = calls[i]
        prior_native = models["P"].get("native")
        exact = [j + 1 for j in possible
                 if prior_native is not None and prior_native == tuple(events[j]["native"])]
        yield dict(
            id=pred["id"], quality=truth["error"], pred_index=i + 1,
            matched_index=None if original is None else original + 1,
            possible_indices=json.dumps([j + 1 for j in possible]),
            can_skip=int(can_skip), stable=int(len(possible) == 1 and not can_skip),
            truth_types=json.dumps([events[j]["generating_type"] for j in possible]),
            hidden_flags=json.dumps([events[j]["hidden"] for j in possible]),
            located=int(models["D_raw"]["point"] is not None),
            neutral_call=models["E"].get("call", "U"),
            prior_call=models["P"].get("call", "U"),
            guarded_call=models["G"].get("call", "U"),
            prior_exact_candidates=json.dumps(exact),
        )


def indicator(row, metric):
    if metric == "call_J":
        return row["call"] == "J"
    if metric == "raw_J":
        return row["raw_call"] == "J"
    return row[metric]


def record_effects(counts, rows):
    # Both contrasts use the same visible truth events with all three review intervals issued.
    reference = rows["E"]
    if reference["hidden"] or not all(rows[m]["issued"] for m in ("E", "P", "G")):
        return
    for metric in EFFECT_METRICS:
        before = indicator(reference, metric)
        for model in ("P", "G"):
            transition = (before, indicator(rows[model], metric))
            for quality in (reference["quality"], "ALL"):
                counts[quality, reference["truth_type"], model, metric][transition] += 1


def effect_rows(counts, qualities):
    for quality in sorted(qualities):
        for truth_type in ("I", "J"):
            for model in ("P", "G"):
                for metric in EFFECT_METRICS:
                    changes = counts[quality, truth_type, model, metric]
                    yield dict(quality=quality, truth_type=truth_type, model=model, metric=metric,
                               paired=sum(changes.values()), added=changes[0, 1],
                               lost=changes[1, 0], unchanged0=changes[0, 0],
                               unchanged1=changes[1, 1])


@contextmanager
def writer(path, fields):
    with path.open("x", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n")
        table.writeheader()
        yield table


def evaluate(truth_path, pred_path, out):
    truths = {row["id"]: row for row in records(truth_path)}
    totals = defaultdict(Summary)
    effects = defaultdict(Counter)
    audits = defaultdict(Counter)
    audits["ALL"] = Counter()
    out = Path(out)
    out.mkdir()
    try:
        with (
            writer(out / "details.tsv", DETAIL) as details,
            writer(out / "pairing.tsv", PAIRING) as pairing,
        ):
            for pred in records(pred_path):
                key = pred["id"]
                if key not in truths:
                    raise ValueError(f"missing truth for {key!r}")
                truth = truths.pop(key)
                quality = truth["error"]
                if quality not in ("low", "high", "clean"):
                    raise ValueError(f"invalid quality on {key!r}")
                length = truth["length"]
                if type(length) is not int or length < 0:
                    raise ValueError(f"invalid read length on {key!r}")
                if pred["state"] not in ("D", "N", "U"):
                    raise ValueError(f"invalid prediction state on {key!r}")
                matches = match(pred, truth)
                reverse = {j: i for i, j in matches.items()}
                events = truth["events"]
                calls = [proposals(event, length) for event in pred["events"]]
                pairing.writerows(pairing_rows(pred, truth, matches, calls))
                # Read detection counts all D reads, including positives with no matched event.
                detected = pred["state"] == "D"
                positive = bool(events)
                audit = Counter(reads=1, truth_positive=int(positive), detected_positive=int(detected),
                                true_positive=int(detected and positive),
                                negative=int(not positive), false_positive=int(detected and not positive))
                for i, models in enumerate(calls):
                    if models["D_raw"]["point"] is None:
                        continue
                    audit["events_issued"] += 1
                    if i not in matches:
                        audit["unmatched_predictions_issued"] += 1
                    elif events[matches[i]]["hidden"]:
                        audit["hidden_issued"] += 1
                    audit["missing_reviews"] += any("unavailable" in models[m] for m in BRANCHES)
                for group in (quality, "ALL"):
                    audits[group].update(audit)
                for j, event in enumerate(events):
                    base, target, clean, equiv = truth_fields(truth, j, event, length)
                    groups = strata(base, len(events))
                    pred_models = calls[reverse[j]] if j in reverse else {}
                    scored = {}
                    for model in MODELS:
                        row = score(base, target, clean, equiv, event.get("slot"), model,
                                    pred_models.get(model))
                        scored[model] = row
                        details.writerow(row)
                        for group in (quality, "ALL"):
                            for stratum in groups:
                                totals[group, model, stratum].add(row)
                    record_effects(effects, scored)
        if truths:
            raise ValueError(f"missing predictions for {len(truths)} reads, including {next(iter(truths))!r}")
        with writer(out / "summary.tsv",
                    ["quality", "model", "stratum", *COUNTS, *METRICS]) as summary:
            for quality in sorted(audits):
                for model in MODELS:
                    for stratum in STRATA:
                        summary.writerow(dict(quality=quality, model=model, stratum=stratum,
                                              **totals[quality, model, stratum].result(model)))
        with writer(out / "audit.tsv", ["quality", *AUDIT]) as table:
            for quality, counts in sorted(audits.items()):
                table.writerow(dict(quality=quality, **{k: counts[k] for k in AUDIT}))
        fields = "quality truth_type model paired metric added lost unchanged0 unchanged1".split()
        with writer(out / "prior_effects.tsv", fields) as table:
            table.writerows(effect_rows(effects, audits))
    except BaseException:
        for name in ("details.tsv", "summary.tsv", "audit.tsv", "prior_effects.tsv", "pairing.tsv"):
            (out / name).unlink(missing_ok=True)
        out.rmdir()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("--truth", "--pred", "--out"):
        parser.add_argument(arg, required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        evaluate(args.truth, args.pred, args.out)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
