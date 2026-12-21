"""Review fragment-parent decisions using the oriented read and its slot evidence."""

import argparse
import gzip
import json
from itertools import groupby
from pathlib import Path

import edlib

from . import bp_fragment_parent as fp


def _runs(slots):
    return [(donor, list(group)) for donor, group in
            groupby(slots, key=lambda slot: slot.get("donor"))]


def _ordered_check(final, slots, fragments, seq, qual):
    if len(slots) != 15:
        return None
    runs = _runs(slots)
    if len(runs) < 2:
        return None
    for donor, run in runs:
        if donor not in fragments:
            return None
        if any(type(s.get("ed")) is not int or not 0 <= s["ed"] <= 4
               for s in run):
            return None
        if len(run) == 1:
            slot = run[0]
            if (slot["ed"] > 2 or slot.get("margin") is None
                    or slot["margin"] < 4):
                return None
    if sum(slot["ed"] for slot in slots) > 25:
        return None
    dummy = dict(final, path=[], candidate_read_ranges=[], reason="check",
                 source="uncertain")
    proposal = fp._ordered(dummy, slots, fragments, seq, qual)
    if (proposal.get("source") == "cross"
            and proposal.get("reason") == "ordered_full"
            and proposal.get("path") == [donor for donor, _ in runs]):
        return proposal
    return None


def _terminal_singleton_check(final, slots, fragments, seq, qual):
    if len(slots) != 15:
        return None
    runs = _runs(slots)
    if len(runs) != 3:
        return None
    labels = [donor for donor, _ in runs]
    if any(donor is None or donor not in fragments for donor in labels):
        return None

    old = [donor for donor, _ in groupby(final["path"])]
    left_single = len(runs[0][1]) == 1
    right_single = len(runs[-1][1]) == 1
    if left_single == right_single:
        return None
    if left_single:
        index, remaining, other_runs = 0, labels[1:], runs[1:]
    else:
        index, remaining, other_runs = len(slots) - 1, labels[:-1], runs[:-1]
    if remaining != old:
        return None

    for slot in slots:
        if type(slot.get("ed")) is not int or not 0 <= slot["ed"] <= 3:
            return None
        start, stop = slot.get("start"), slot.get("stop")
        if (type(start) is not int or type(stop) is not int
                or not 0 <= start < stop <= len(seq)):
            return None
    if sum(s["ed"] for s in slots) > 20 or fp._error(qual) > .035:
        return None
    if slots[0]["start"] > 60 or len(seq) - slots[-1]["stop"] > 60:
        return None
    for prev, curr in zip(slots, slots[1:]):
        if (curr["start"] < prev["start"] or curr["stop"] < prev["stop"]
                or abs(curr["start"] - prev["stop"]) > 3):
            return None

    terminal = slots[index]
    if terminal["ed"] > 1 or (terminal.get("margin") or 0) < 2:
        return None
    if any(max(s.get("margin") or 0 for s in run) < 3 for _, run in other_runs):
        return None

    donor = terminal["donor"]
    winner = edlib.align(fragments[donor][index], seq, mode="HW",
                         task="distance")["editDistance"]
    if winner < 0:
        return None
    for rival in old:
        if rival == donor:
            continue
        distance = edlib.align(fragments[rival][index], seq, mode="HW",
                               task="distance")["editDistance"]
        required = 3 if rival == labels[1] else 2
        if distance - winner < required:
            return None

    ranges = []
    for i in (len(runs[0][1]), len(slots) - len(runs[-1][1])):
        supported = fp._ordered_boundary(seq, slots, fragments, i)
        if not supported:
            return None
        ranges.append(supported)
    return fp._decision(final, labels, ranges, "ordered_full")


def _excluded(donor, slots, fragments, seq):
    alternatives = fragments.get(donor)
    if alternatives is None or len(alternatives) != len(slots):
        return False
    for slot, fragment in zip(slots, alternatives):
        distance = edlib.align(fragment, seq, mode="HW", task="distance")[
            "editDistance"]
        if distance <= slot["ed"] + 1:
            return False
    return True


def _repair(final, proposal, slots, fragments, seq):
    old = final["path"]
    # Each collapsed transition corresponds to the last slot-label index
    # before the change in the uncollapsed decision path.
    transitions = [i for i, pair in enumerate(zip(old, old[1:]))
                   if pair[0] != pair[1]]
    collapsed = [old[0]] + [old[i + 1] for i in transitions]
    if proposal["path"] != collapsed:
        missing = set(old).difference(proposal["path"])
        if all(_excluded(d, slots, fragments, seq) for d in missing):
            return dict(proposal, reason="reconciled_ordered"), "reconciled_ordered"
        return final, "retained"

    existing = final.get("candidate_read_ranges", [])
    localized = {entry["event"] for entry in existing if entry["ranges"]}
    additions = {}
    for entry in proposal.get("candidate_read_ranges", []):
        index = entry["event"]
        if 0 <= index < len(transitions) and entry["ranges"]:
            event = transitions[index]
            if event not in localized:
                additions[event] = dict(entry, event=event)
    if not additions:
        return final, "retained"
    ranges = [entry for entry in existing if entry["event"] not in additions]
    ranges.extend(additions.values())
    ranges.sort(key=lambda entry: entry["event"])
    return dict(final, candidate_read_ranges=ranges, reason="filled_interval"), "filled_interval"


def _terminal_edge(slots, donor, coordinate):
    edge = None
    for slot in slots:
        if slot.get("donor") != donor:
            break
        edge = slot.get(coordinate)
    return edge


def _review_gap(row, fragments, seq, qual):
    final = row["final"]
    baseline = row["baseline"]
    score = row["diagnostics"].get("cross")
    if type(score) is not int or not 0 <= score <= 12:
        return baseline, "gap_residual"
    slots = row["slots"]
    path = final["path"]
    if len(path) < 2:
        return baseline, "gap_interval"
    ordered = _ordered_check(final, slots, fragments, seq, qual)
    if ordered and ordered["path"] != [name for name, _ in groupby(path)]:
        return baseline, "gap_disagreement"
    side = row["diagnostics"].get("side")
    left = (_terminal_edge(slots, path[0], "stop")
            if side != "right" else None)
    right = (_terminal_edge(reversed(slots), path[-1], "start")
             if side != "left" else None)
    changes = [i for i in range(len(path) - 1) if path[i] != path[i + 1]]
    if not changes:
        return baseline, "gap_interval"
    reviewed = []
    supported = set()
    for entry in final.get("candidate_read_ranges", []):
        event = entry["event"]
        intervals = []
        for lo, hi in entry["ranges"]:
            if event == changes[0] and left is not None:
                lo = max(lo, left - 4)
            if event == changes[-1] and right is not None:
                hi = min(hi, right + 4)
            if lo <= hi:
                intervals.append([lo, hi])
        if not intervals:
            return baseline, "gap_interval"
        reviewed.append(dict(entry, ranges=intervals))
        supported.add(event)
    if not set(changes) <= supported:
        return baseline, "gap_interval"
    if reviewed != final["candidate_read_ranges"]:
        return dict(final, candidate_read_ranges=reviewed), "trimmed_interval"
    return final, "retained"


def _review(row, raw, seq, qual, fragments):
    final = row["final"]
    result = dict(row, pre_review=final, review_reason="retained")
    strand = raw.get("strand")
    if row["qc_failed"] or strand not in ("+", "-"):
        return result
    if strand == "-":
        seq, qual = fp.revcomp(seq), qual[::-1]
    slots = row["slots"]
    baseline = row["baseline"]
    diagnostics = row.get("diagnostics") or {}
    vetoes = {"cross_veto", "path_veto"}
    vetoed = any(d.get("reason") in vetoes for d in
                 (row, raw, baseline, row.get("ordered") or {}, final, diagnostics))
    if (final != baseline and final.get("reason") == "terminal_gap"
            and diagnostics.get("reason") == "terminal_gap"):
        final, reason = _review_gap(row, fragments, seq, qual)
        result.update(final=final, review_reason=reason)
    elif (final == baseline and baseline.get("source") == "cross"
          and len(set(baseline["path"])) >= 2 and not vetoed):
        proposal = _ordered_check(final, slots, fragments, seq, qual)
        if proposal is None:
            proposal = _terminal_singleton_check(final, slots, fragments, seq, qual)
        if proposal:
            final, reason = _repair(final, proposal, slots, fragments, seq)
            result.update(final=final, review_reason=reason)
    if final.get("source") == "uncertain":
        donors = {s["donor"] for s in slots if s.get("donor") is not None}
        if len(donors) == 1:
            checked = list(slots)
            for i in (0, len(slots) - 1):
                slot = slots[i]
                if slot.get("donor") is not None and (slot.get("ed") or 0) > 0:
                    checked[i] = dict(slot, match_donor=slot["donor"], donor=None,
                                      reason="unverified_terminal")
            if checked != slots:
                result["slots"] = checked
                if result["review_reason"] == "retained":
                    result["review_reason"] = "unverified_terminal"
    return result


def reconcile(row, raw, seq, qual, fragments):
    result = _review(row, raw, seq, qual, fragments)
    votes = {slot.get("donor") for slot in result["slots"]}
    result["unsupported_parents"] = list(dict.fromkeys(
        donor for donor in result["final"]["path"]
        if donor is not None and donor not in votes))
    return result


def run(manifest, fastq, calls, prior, out):
    constructs = fp.load_design(manifest).constructs
    fragments = {c.construct_id: c.fragments for c in constructs}
    with gzip.open(calls, "rb") as raw_calls, gzip.open(prior, "rb") as parents:
        # Establish ownership outside the cleanup handler. An exclusive-open
        # collision must never remove the existing file.
        stream = gzip.open(out, "xt", encoding="utf-8")
        try:
            with stream:
                for seq, qual, raw, row in fp._items(
                        fp.iter_fastq(fastq), raw_calls, parents):
                    reviewed = reconcile(row, raw, seq, qual, fragments)
                    stream.write(json.dumps(reviewed, separators=(",", ":")) + "\n")
        except BaseException:
            Path(out).unlink(missing_ok=True)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "fastq", "calls", "prior", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
