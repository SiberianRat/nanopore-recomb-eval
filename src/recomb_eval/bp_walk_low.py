"""Write staged walk diagnostics for reads with matched baseline and QC records."""

import argparse
import multiprocessing
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

from . import bp_walk_cli as old


def _orientation(read, qc, minimum, maximum):
    seq = read.sequence.upper()
    if not minimum <= len(seq) <= maximum or seq.translate(None, b"ACGT"):
        return None
    oriented = old._orient(seq, read.quality, qc)
    if oriented is None:
        return None
    seq, qual, lo, hi, _ = oriented
    core = seq[lo:hi]
    if sum(old._ERROR[q] for q in qual[lo:hi]) > .15 * len(core):
        return None

    def hits(s):
        unique = old._walk.panel.unique
        return sum(s[i:i + 9] in unique for i in range(len(s) - 8))

    winner = hits(core)
    opposite = hits(core.translate(old._RC)[::-1])
    if winner < 3 or 100 * opposite >= 45 * winner:
        return None
    return oriented


def _veto(row, oriented, *, gap_limit=550):
    if row["decision"] != "candidate":
        return "not_candidate"
    _, _, lo, hi, strand = oriented
    if row["strand"] != strand or row["selection"]["source"] != "walk_candidate":
        return "strand_conflict"
    blocks, events = row["blocks"], row["events"]
    counts = Counter()
    for block in blocks:
        if block["count"] < 2 or not lo <= block["start"] < block["end"] <= hi:
            return "weak_or_outside_block"
        counts[block["donor"]] += block["count"]
    if sum(counts.values()) < 10 or min(counts.values()) < 3:
        return "insufficient_markers"
    strong = False
    heavy = False
    for a, b, event in zip(blocks, blocks[1:], events):
        if (event["gap"] is None or abs(event["gap"]) > gap_limit
                or b["start"] - a["end"] > 550
                or event["status"] == "conflict"):
            return "gap_or_conflict"
        if (event["kind"] == "return" and event["gap"] <= -32
                and all(block["count"] >= 3 and block["end"] - block["start"] >= 26
                        for block in (a, b))):
            strong = True
            heavy |= min(a["count"], b["count"]) >= 5
    if not strong:
        return "weak_return"
    if not heavy and not any(e["status"] == "ok" for e in events):
        return "unlocalized_weak_return"
    return None


def _balance_status(row, oriented):
    veto = _veto(row, oriented, gap_limit=700)
    if veto:
        return veto
    blocks, events = row["blocks"], row["events"]
    donor = blocks[0]["donor"]
    if (any(b["donor"] != donor for b in blocks)
            or len(events) != len(blocks) - 1
            or any(e["status"] != "ok" or e["kind"] not in ("skip", "return")
                   or e["left"] != donor or e["right"] != donor for e in events)):
        return "not_single_donor_reorder"
    returns = [e["gap"] for e in events if e["kind"] == "return"]
    if len(returns) != 1 or not -700 <= returns[0] < -550:
        return "not_large_return"
    size = len(old._walk.refs[donor].full_seq)
    if 10 * abs(oriented[3] - oriented[2] - size) > size:
        return "core_length_mismatch"
    if len(events) < 2 or abs(sum(e["gap"] for e in events)) > 20:
        return "incomplete_balance"
    return "balanced"


def _improves(before, after, *, require_gain=True):
    blocks, new = before["blocks"], after["blocks"]
    events, revised = before["events"], after["events"]
    if require_gain and sum(e["status"] == "ok" for e in revised) <= sum(e["status"] == "ok" for e in events):
        return False
    for offset in range(len(new) - len(blocks) + 1):
        aligned = new[offset:offset + len(blocks)]
        if not all(a["donor"] == b["donor"] and b["start"] <= a["start"]
                   and a["end"] <= b["end"]
                   for a, b in zip(blocks, aligned)):
            continue
        middle = revised[offset:offset + len(events)]
        added = revised[:offset] + revised[offset + len(events):]
        if any(e["status"] != "ok" for e in added):
            continue
        if all(all(a[k] == b[k] for k in ("left", "right", "kind"))
               and (a["status"] != "ok" or
                    (b["status"] == "ok" and all(a.get(k) == b.get(k)
                                                 for k in ("ranges", "raw_ranges", "point", "native"))))
               for a, b in zip(events, middle)):
            return True
    return False


def _local(base, row, oriented, *, balance=False):
    original_status = _balance_status(row, oriented) if balance else None
    if balance and original_status not in ("balanced", "incomplete_balance"):
        return row, original_status
    from .bp_walk_refine import refine

    seq, qual, lo, hi, strand = oriented
    blocks = refine(old._walk, seq, qual, lo, hi, deepcopy(row["blocks"]))
    if blocks == row["blocks"]:
        if balance:
            return row, "accepted_balance" if original_status == "balanced" else original_status
        return row, "unchanged_blocks"
    events = old._events(seq, qual, blocks, strand, lo, hi)
    if any(e["gap"] is None for e in events):
        return row, "gap_or_conflict"
    revised = dict(row, blocks=blocks, events=events, decision=old._decision(blocks, events))
    revised["selection"] = old.select_path(revised, base)
    if balance:
        status = _balance_status(revised, oriented)
        veto = None if status == "balanced" else status
    else:
        veto = _veto(revised, oriented)
    if veto:
        return row, veto
    if not _improves(row, revised, require_gain=original_status != "balanced"):
        return row, "no_preserved_localization_gain"
    return revised, "accepted_balance" if balance else "accepted"


def _work(record):
    base, read, qc = record
    baseline = old._work(record)
    reason, route = qc.get("reason"), qc["route"].strip().lower()
    allowed = old.cli._allow(qc["allow_location"])
    structural = baseline
    audit = dict(structural="ineligible", local="ineligible", extended="ineligible")
    eligible = base.get("state") == "U"
    abstained = eligible and baseline["decision"] == "abstain"
    oriented = None
    if abstained and not allowed and route == "rescue" and reason == "globally_poor_core":
        permitted = dict(qc, allow_location="true")
        oriented = _orientation(read, permitted, 350, 1300)
        if oriented is None:
            audit["structural"] = "orientation_or_core_quality"
        else:
            row = old._work((base, read, permitted))
            veto = _veto(row, oriented)
            audit["structural"] = veto or "accepted"
            if veto is None:
                structural = row
    local = structural
    if audit["structural"] == "gap_or_conflict":
        proposal, audit["local"] = _local(base, row, oriented, balance=True)
        if audit["local"] == "accepted_balance":
            local = proposal
    elif eligible and structural["selection"]["source"] == "walk_candidate":
        if oriented is None and allowed:
            oriented = _orientation(read, qc, 350, 1300)
        elif oriented is None and structural["repeat_review"]:
            oriented = _orientation(read, None, 450, 1150)
        if oriented is None:
            audit["local"] = "orientation_or_core_quality"
        else:
            local, audit["local"] = _local(base, structural, oriented)
    extended = local
    if (abstained and not allowed and reason == "repeated_panel_structure"
            and route in ("exclude", "excluded")):
        oriented = _orientation(read, None, 450, 1150)
        if oriented is None:
            audit["extended"] = "orientation_or_core_quality"
        else:
            row = old._work((base, read, None))
            veto = _veto(row, oriented)
            if veto is None and not old._repeat_supported(row["blocks"], row["events"], len(read.sequence)):
                veto = "unsupported_repeat"
            audit["extended"] = veto or "accepted"
            if veto is None:
                extended = row
    return dict(id=baseline["id"], reason=reason, base_strand=base.get("strand"),
                length=len(read.sequence), baseline=baseline, structural=structural,
                local=local, extended=extended, audit=audit)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "fastq", "base", "qc", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    design = old.load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    initargs = (design.constructs, False, True)
    with old.cli._out(args.out) as write, ExitStack() as stack:
        base = stack.enter_context(old.cli._open(args.base, "rt"))
        qc = stack.enter_context(old.cli._open(args.qc, "rt"))
        records = old.cli._records(base, old.iter_fastq(args.fastq), qc)
        if args.workers == 1:
            old._init(*initargs)
            rows = map(_work, records)
        else:
            pool = stack.enter_context(multiprocessing.Pool(
                args.workers, initializer=old._init, initargs=initargs))
            rows = pool.imap(_work, records, chunksize=8)
        for row in rows:
            write(row)


if __name__ == "__main__":
    main()
