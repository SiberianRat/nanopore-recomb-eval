"""Generate and check additional read paths for retrospective walk diagnostics."""

import argparse
import multiprocessing
from contextlib import ExitStack
from pathlib import Path

from . import bp_walk as walk
from . import bp_walk_cli as old
from . import bp_walk_cut as cut
from . import bp_walk_ends as ends
from . import bp_walk_low as low
from . import bp_walk_refine as local


def _core(base, read, qc):
    reason, route = qc.get("reason"), qc["route"].strip().lower()
    rescue = route == "rescue" and reason in ("globally_poor_core", "uncertain_panel_end")
    excluded = route in ("exclude", "excluded") and reason in ("repeated_panel_structure", "excessive_core_span")
    repeat = excluded and reason == "repeated_panel_structure"
    allowed = old.cli._allow(qc["allow_location"]) and route in ("standard", "loss", "rescue")
    if (reason in ("globally_poor_core", "uncertain_panel_end") and not rescue
            or reason in ("repeated_panel_structure", "excessive_core_span") and not excluded
            or not (allowed or rescue or excluded)):
        return None, None, "closed_qc"
    missing = any(qc.get(key) in ("", None) for key in ("lo", "hi"))
    if missing and not (repeat or rescue and reason == "uncertain_panel_end"):
        return None, None, "missing_bounds"
    bounds = ends._bounds(qc, len(read.sequence))
    if bounds is None:
        return None, None, "invalid_bounds"
    strand = qc.get("strand")
    if repeat and strand not in ("+", "-"):
        inferred = low._orientation(read, None, 350, 1300)
        strand = inferred[4] if inferred else None
    permitted = dict(qc, allow_location="true", route="rescue" if excluded else route,
                     strand=strand, lo=str(bounds[0]), hi=str(bounds[1]))
    ori = low._orientation(read, permitted, 350, 1300)
    if ori is None or base.get("strand") in ("+", "-") and base["strand"] != ori[4]:
        return None, None, "orientation_or_core_quality"
    return ori, permitted, "not_needed"


def _selected(row):
    return row["selection"]["source"] == "walk_candidate"


def _preserved(before, after):
    located = iter(e for e in after["events"] if e["status"] == "ok")
    return all(any(e == other for other in located) for e in before["events"] if e["status"] == "ok")


def _integrity(row, ori, missing):
    blocks, events = row["blocks"], row["events"]
    if len(blocks) < 2 or len(events) != len(blocks) - 1:
        return "incomplete_path"
    if any(e["status"] != "ok" or e["gap"] is None for e in events):
        return "unresolved_join"
    _, _, lo, hi, strand = ori
    if row["strand"] != strand or any(not lo <= b["start"] < b["end"] <= hi for b in blocks):
        return "outside_oriented_core"
    first, last = blocks[0], blocks[-1]
    head, tail = (old._walk.refs[b["donor"]] for b in (first, last))
    for native, observed in ((first["x"], first["start"] - lo),
                             (len(tail.full_seq) - last["y"], hi - last["end"])):
        if min(native, observed) < 0 or max(native, observed) > 155 or abs(native - observed) > 16:
            return "edge_projection"
    if missing and ends._edges(row, ori)[1] & missing:
        return "unsupported_missing_edge"
    size = (len(head.full_seq) if all(b["donor"] == first["donor"] for b in blocks) else
            cut._axis(tail.split_coords, len(tail.full_seq)) - cut._axis(head.split_coords, 0))
    if abs(hi - lo + sum(e["gap"] for e in events) - size) > .065 * size:
        return "core_jump_imbalance"
    veto = low._veto(row, ori)
    return veto if veto and low._balance_status(row, ori) != "balanced" else "consistent"


def _panel_points(b, seq, qual, *, running=False):
    unique = old._walk.panel.unique
    start_diag = b["x"] - b["start"]
    band = 10 if running else 4
    points = []
    for r, word in local._words(seq, qual, b["start"], b["end"]):
        hit = unique.get(word)
        if not hit or hit[0] != b["donor"]:
            continue
        x = hit[1]
        if not b["x"] <= x <= b["y"] - 9 or abs(x - r - start_diag) > band:
            continue
        if points:
            last_r, last_x = points[-1]
            if min(r - last_r, x - last_x) < 9:
                continue
            if running and abs((x - r) - (last_x - last_r)) > 5:
                continue
        points.append((r, x))
    return points


def _supplement(blocks, ori):
    seq, qual, lo, hi, _ = ori
    out = list(blocks)
    for i, b in enumerate(blocks):
        if b["count"] != 2:
            continue
        seeds = _panel_points(b, seq, qual)
        if len(seeds) < 2:
            continue
        a, z = seeds[0], seeds[-1]
        if (a, z) != ((b["start"], b["x"]), (b["end"] - 9, b["y"] - 9)):
            continue
        index = local._index(old._walk.refs[b["donor"]].full_seq)
        points = [a, z]
        for step, anchor, limit, rival in (
                (1, a, z[0] - 9, None),
                (-1, a, max(lo, a[0] - 36), blocks[i - 1] if i else None),
                (1, z, min(hi - 9, z[0] + 36), blocks[i + 1] if i + 1 < len(blocks) else None)):
            r, x = anchor
            if rival:
                edge, origin = ("end", "y") if step < 0 else ("start", "x")
                limit = (max(limit, (r + rival[edge] + 1) // 2) if step < 0 else
                         min(limit, (r + rival[edge] - 9) // 2))
            if (limit - r) * step < 9:
                continue
            start, stop = sorted((r, limit))
            for s, word in local._words(seq, qual, start, stop + 9)[::step]:
                if rival and local._near(old._walk.refs[rival["donor"]].full_seq, word,
                                         s + rival[origin] - rival[edge], 4):
                    break
                y = index.get(word, -1)
                if (y >= 0 and min(step * (s - r), step * (y - x)) >= 9
                        and abs(y - s - (anchor[1] - anchor[0])) <= 4
                        and (step < 0 or anchor == z or z[1] - y >= 9)):
                    points.append((s, y))
                    r, x = s, y
        out[i] = walk._block(b["donor"], sorted(points))
    return out


def _candidate(base, seed, blocks, ori):
    seq, qual, lo, hi, strand = ori
    events = old._events(seq, qual, blocks, strand, lo, hi)
    row = dict(seed, blocks=blocks, events=events, decision=old._decision(blocks, events))
    row["selection"] = old.select_path(row, base)
    return row


def _review(row, prior, ori, missing, excess):
    why = _integrity(row, ori, missing)
    if why != "consistent":
        return why
    emitted = iter(row["selection"]["events"])
    if any(e not in emitted for e in prior["selection"]["events"] if e.get("point") is not None):
        return "located_event_changed"
    if _selected(prior) and not _preserved(prior, row):
        return "located_event_changed"
    if excess:
        blocks = row["blocks"]
        if (len(blocks) != 2 or row["events"][0]["kind"] != "return"
                or min(len(_panel_points(b, *ori[:2], running=True)) for b in blocks) < 6
                or ori[3] - ori[2] > 1.45 * min(len(old._walk.refs[b["donor"]].full_seq) for b in blocks)):
            return "unsupported_excess_span"
    return "accepted"


def _bridge(a, b, ori):
    n, m = b["start"] - a["end"], b["x"] - a["y"]
    if a["donor"] != b["donor"] or min(n, m) < 0 or abs(n - m) > 10:
        return False
    seq = ori[0]
    ref = old._walk.refs[a["donor"]].full_seq
    read = seq[a["end"]:b["start"]]
    _, costs = cut._arm(read, b"I" * n, ref[a["y"]:b["x"]])
    allowance = .22 * max(n, m)
    if max(n, m) <= 4 and abs(n - m) <= 1:
        left = seq[a["end"] - 9:a["end"]]
        right = seq[b["start"]:b["start"] + 9]
        if (len(left) == len(right) == 9 and left == ref[a["y"] - 9:a["y"]]
                and right == ref[b["x"]:b["x"] + 9]):
            allowance = 1
    return costs.get(m, float("inf")) <= 4 * allowance


def _collapse(row, ori):
    blocks = [row["blocks"][0]]
    for event, b in zip(row["events"], row["blocks"][1:]):
        a = blocks[-1]
        if event["status"] == "collinear" and _bridge(a, b, ori):
            blocks[-1] = dict(a, end=b["end"], y=b["y"], count=a["count"] + b["count"])
        else:
            blocks.append(b)
    return blocks


def _reseed(seed, ori):
    blocks = seed["blocks"]
    if len(blocks) < 2 or len({b["donor"] for b in blocks}) != 1:
        return None, "no_single_donor_proposal"
    donor = blocks[0]["donor"]
    if (sum(b["count"] for b in blocks) < 10
            or not any(e["kind"] in ("skip", "return") and abs(e["gap"] or 0) >= 32 for e in seed["events"])):
        return None, "insufficient_panel_evidence"
    seq, qual, lo, hi, _ = ori
    index = local._index(old._walk.refs[donor].full_seq)
    hits = [(r, donor, x) for r, w in local._words(seq, qual, lo, hi) if (x := index.get(w, -1)) >= 0]
    chains = [(d, walk._retain(points)) for d, points in walk._chains(hits, 5, 65)]
    choices, supported = walk._candidates(chains)
    path = walk._schedule(choices)
    if not 2 <= len(path) <= 12:
        return None, "unsupported_local_path"
    for b in path:
        if any(min(b["end"], c["end"]) - max(b["start"], c["start"]) >= 18
               and abs((b["x"] - b["start"]) - (c["x"] - c["start"])) > 8
               and c["count"] >= b["count"] - 1 for c in choices):
            return None, "ambiguous_local_path"
    merged = walk._finish(path, {donor: len(hits)}, supported)
    for b in merged:
        parts = [p for p in path if b["start"] <= p["start"] and p["end"] <= b["end"]]
        if any(not _bridge(a, z, ori) for a, z in zip(parts, parts[1:])):
            return None, "unsupported_local_bridge"
    return merged, "reseeded"


def _work(record):
    previous = ends._work(record)
    base, read, qc = record
    baseline = generated = verified = complete = previous["joint"]
    ori = permitted = None
    reason = "protected_state"
    if base.get("state") == "U":
        ori, permitted, reason = _core(base, read, qc)
    audit = dict.fromkeys(("generated", "verified", "complete"), reason)
    missing = {k for k in ("lo", "hi") if qc.get(k) in ("", None)}
    excess = qc.get("reason") == "excessive_core_span"
    if ori:
        seed = None
        if not _selected(baseline):
            seed = old._work((base, read, permitted))
            if seed["blocks"]:
                trial = seed
                if _review(trial, baseline, ori, missing, excess) != "accepted":
                    trial = _candidate(base, seed, _supplement(seed["blocks"], ori), ori)
                audit["generated"] = _review(trial, baseline, ori, missing, excess)
                if audit["generated"] == "accepted":
                    generated = verified = complete = trial
            else:
                audit["generated"] = "no_blocks"
        repair = _selected(generated)
        if repair and any(e["status"] == "collinear" for e in generated["events"]):
            blocks = _collapse(generated, ori)
            if len(blocks) < len(generated["blocks"]):
                trial = _candidate(base, generated, blocks, ori)
                audit["complete"] = _review(trial, generated, ori, missing, excess)
                if audit["complete"] == "accepted":
                    complete = trial
        if not excess and (not repair or _integrity(complete, ori, missing) != "consistent"):
            if seed is None:
                seed = old._work((base, read, permitted))
            target = "complete" if repair else "verified"
            blocks, audit[target] = _reseed(seed, ori)
            if blocks:
                trial = _candidate(base, seed, blocks, ori)
                status = _review(trial, complete, ori, missing, excess)
                if status == "accepted" and not any(e["kind"] == "skip" for e in trial["events"]):
                    status = "no_reordering_skip"
                if (status == "accepted" and repair
                        and len(trial["events"]) <= sum(e["status"] == "ok" for e in complete["events"])):
                    status = "no_localization_gain"
                audit[target] = status
                if status == "accepted":
                    complete = trial
                    if not repair:
                        verified = trial
        elif excess and not repair:
            audit["verified"] = "excessive_core_span"
    flag = None
    if _selected(complete):
        audit["integrity"] = _integrity(complete, ori, missing) if ori else reason
        flag = audit["integrity"] == "consistent"
    else:
        audit["integrity"] = "not_selected"
    return dict(id=previous["id"], reason=qc.get("reason"), length=len(read.sequence), base_strand=base.get("strand"),
                baseline=baseline, generated=generated, verified=verified, complete=complete, integrity=flag, audit=audit)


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
