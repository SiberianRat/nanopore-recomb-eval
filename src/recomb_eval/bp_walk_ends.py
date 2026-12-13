"""Audit uncertain boundaries and missing blocks in previously reviewed read paths."""

import argparse
import multiprocessing
from contextlib import ExitStack
from itertools import product
from pathlib import Path

from . import bp_walk_cli as old
from . import bp_walk_low as low
from . import bp_walk_refine as local
from .bp_walk import _block, _chains, _retain
from .bp_walk_cut import _arm


def _bounds(qc, size):
    bounds = []
    for key, edge in (("lo", 0), ("hi", size)):
        value = qc.get(key)
        if value in ("", None):
            bounds.append(edge)
        elif type(value) is int or (isinstance(value, str) and len(value) <= 12 and value.isascii() and value.isdigit()):
            bounds.append(int(value))
        else:
            return None
    lo, hi = bounds
    return (lo, hi) if 0 <= lo < hi <= size else None


def _aligned_end(flank, parent, native):
    """Check the distal sequence inward from the proposed native edge."""
    span = min(48, len(flank))
    costs, _ = _arm(flank[:span], b"I" * span, parent[:span + 7])
    cost, consumed = costs[-1]
    return (cost <= 4 * (26 * span // 100)
            and costs[min(16, span)][0] <= 4 * 5
            and (span < len(flank) or abs(consumed - native) <= 5))


def _edges(row, oriented):
    seq, _, lo, hi, _ = oriented
    first, last = row["blocks"][0], row["blocks"][-1]
    head = old._walk.refs[first["donor"]].full_seq
    tail = old._walk.refs[last["donor"]].full_seq
    projected = dict(projected_lo=first["start"] - first["x"], projected_hi=last["end"] + len(tail) - last["y"])
    failed = set()
    for side, flank, native, parent in (
            ("lo", seq[lo:first["start"]], first["x"], head),
            ("hi", seq[last["end"]:hi][::-1], len(tail) - last["y"], tail[::-1])):
        diff = native - len(flank)
        if max(native, len(flank)) > 155 or abs(diff) > 16:
            failed.add(side)
        elif (len(flank) >= 24
              and not any(local._near(parent, flank[i:i + 9], i + diff, 7) for i in range(16))
              and not _aligned_end(flank, parent, native)):
            failed.add(side)
    return projected, failed


def _boundary(base, read, qc, row, audit):
    missing = {key for key in ("lo", "hi") if qc.get(key) in ("", None)}
    if (row["decision"] != "abstain" or not missing or old.cli._allow(qc["allow_location"])
            or qc["route"].strip().lower() != "rescue"
            or qc.get("reason") != "uncertain_panel_end"):
        return row, None, None, set()
    bounds = _bounds(qc, len(read.sequence))
    ori = low._orientation(read, None, 350, 1300) if bounds else None
    if not ori or ori[4] != qc.get("strand") or base.get("strand") in ("+", "-") and base["strand"] != ori[4]:
        audit["boundary"] = "orientation_conflict" if bounds else "invalid_bounds"
        return row, None, None, set()
    permitted = dict(qc, allow_location="true", lo=str(bounds[0]), hi=str(bounds[1]))
    audit["proposed_bounds"] = dict(lo=bounds[0], hi=bounds[1])
    ori = low._orientation(read, permitted, 350, 1300)
    if ori is None:
        audit["boundary"] = "core_quality_or_orientation"
        return row, None, None, set()
    trial = old._work((base, read, permitted))
    veto = low._veto(trial, ori)
    if veto or not any(e["status"] == "ok" for e in trial["events"]):
        audit["boundary"] = veto or "no_localization"
        return row, None, None, set()
    projection, failed = _edges(trial, ori)
    audit["proposed_bounds"].update(projection)
    pending = missing & failed
    audit["boundary"] = "deferred_" + "_".join(sorted(pending)) if pending else "accepted"
    return row if pending else trial, trial, ori, pending


def _chains_in(words, donor):
    index = local._index(old._walk.refs[donor].full_seq)
    hits = [(r, donor, index[word]) for r, word in words if index.get(word, -1) >= 0]
    for _, chain in _chains(hits, 5, 65):
        points = _retain(chain)
        diagonals = [x - r for r, x in points]
        if max(diagonals) - min(diagonals) <= 7 and all(
                max(s - r, y - x) <= 65 for (r, x), (s, y) in zip(points, points[1:])):
            yield points, chain


def _terminal_blocks(block, words, edge, right):
    donor = block["donor"]
    parent = old._walk.refs[donor].full_seq
    offset = (len(parent) if right else 0) - edge
    previous = block["y"] - block["end"] if right else block["x"] - block["start"]
    rivals = [r for r, w in words if local._near(parent, w, r + previous, 10)]
    near = [(r, w) for r, w in words if abs(r + (9 if right else 0) - edge) <= 155
            and local._near(parent, w, r + offset, 13)]
    for points, _ in _chains_in(near, donor):
        first, last = points[0][0], points[-1][0]
        edge_distance = abs(last + 9 - edge) if right else abs(first - edge)
        if len(points) < 2 or edge_distance > 90:
            continue
        start, stop = (first, edge - 9) if right else (edge, last)
        competing = _retain((r, r) for r in rivals if start <= r <= stop)
        if len(points) > len(competing):
            yield dict(_block(donor, points), local_only=True)


def _revise(base, row, ori, blocks):
    seq, qual, lo, hi, strand = ori
    events = old._events(seq, qual, blocks, strand, lo, hi)
    if any(e["gap"] is None for e in events):
        return None
    result = dict(row, blocks=blocks, events=events, decision=old._decision(blocks, events))
    result["selection"] = old.select_path(result, base)
    if low._veto(result, ori) and low._balance_status(result, ori) != "balanced":
        return None
    if len({b["donor"] for b in blocks}) == 1:
        size = len(old._walk.refs[blocks[0]["donor"]].full_seq)
        if (10 * abs(hi - lo - size) > size or abs(sum(e["gap"] for e in events)) > 20
                or any(e["status"] != "ok" or e["kind"] not in ("return", "skip") for e in events)):
            return None
    return result


def _same_events(left, right):
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if a == b:
            continue
        if (a["status"] != "ok" or b["status"] != "ok"
                or any(a[k] != b[k] for k in ("left", "right", "kind"))):
            return False
        p, q = a.get("point"), b.get("point")
        if type(p) is not int or type(q) is not int or abs(p - q) > 3:
            return False
        x, y = a.get("native") or (), b.get("native") or ()
        if len(x) != 2 or len(y) != 2 or not all(
                type(i) is int and type(j) is int and abs(i - j) <= 5 for i, j in zip(x, y)):
            return False
        if not any(max(lo, start) <= min(hi, end)
                   for lo, hi in a["ranges"] for start, end in b["ranges"]):
            return False
    return True


def _choose(candidates):
    if not candidates:
        return None, "no_supported_gain"
    candidates.sort(key=lambda item: item[0], reverse=True)
    score, best = candidates[0]
    competitive = [best["events"]]
    for support, row in candidates[1:]:
        if support < score - 1:
            break
        events = row["events"]
        if any(not _same_events(events, other) for other in competitive):
            return None, "ambiguous_path"
        competitive.append(events)
    return best, "accepted"


def _terminal(base, row, ori, pending):
    blocks = row["blocks"]
    if len({b["donor"] for b in blocks}) != 1 or low._veto(row, ori, gap_limit=700):
        return None, "ineligible_return"
    seq, qual, lo, hi, _ = ori
    first, last = blocks[0], blocks[-1]
    refined = local.refine(old._walk, seq, qual, lo, hi, [b.copy() for b in blocks])
    head = list(_terminal_blocks(first, local._words(seq, qual, lo, first["start"]),
                                 lo, False))
    tail = list(_terminal_blocks(last, local._words(seq, qual, last["end"], hi),
                                 hi, True))
    if (1 + len(head)) * (1 + len(tail)) > 24:
        return None, "ambiguous_path"
    paths = [refined]
    paths.extend(([a] if a else []) + blocks + ([b] if b else [])
                 for a, b in product([None] + head, [None] + tail) if a or b)
    candidates = []
    for path in paths:
        left = path[0]["end"] <= first["start"]
        right = path[-1]["start"] >= last["end"]
        if (not (left or right) or "lo" in pending and not left
                or "hi" in pending and not right):
            continue
        revised = _revise(base, row, ori, path)
        if revised is None or not low._improves(row, revised):
            continue
        events = revised["events"]
        if ((left and events[0]["kind"] != "skip")
                or (right and events[-1]["kind"] != "skip")):
            continue
        required = pending | ({"lo"} if left else set()) | ({"hi"} if right else set())
        if required & _edges(revised, ori)[1]:
            continue
        support = (path[0]["count"] if left else 0) + (path[-1]["count"] if right else 0)
        candidates.append((support, revised))
    return _choose(candidates)


def _middle(base, row, ori):
    blocks = row["blocks"]
    seq, qual, _, _, _ = ori
    candidates = []
    for i, event in enumerate(row["events"]):
        a, b = blocks[i:i + 2]
        if (event["kind"] != "return" or event["status"] not in ("long_gap", "high_cost")
                or not 90 <= b["start"] - a["end"] <= 240):
            continue
        words = local._words(seq, qual, a["end"], b["start"])
        unique = old._walk.panel.unique
        same = a["donor"] == b["donor"]
        donors = {a["donor"]}
        if not same:
            donors = {unique[word][0] for _, word in words if word in unique}
            donors.difference_update((a["donor"], b["donor"]))
        if len(donors) > 12:
            return None, "ambiguous_panel"
        flanks = [(old._walk.refs[a["donor"]].full_seq, a["y"] - a["end"]),
                  (old._walk.refs[b["donor"]].full_seq, b["x"] - b["start"])]
        inner = [(r, w) for r, w in words if not any(
            local._near(parent, w, r + offset, 10) for parent, offset in flanks)]
        proposals = []
        for donor in donors:
            for points, chain in _chains_in(inner, donor):
                if len(points) < 3 or points[-1][0] + 9 - points[0][0] < 26:
                    continue
                seeds = [(r, x) for r, x in chain
                         if (unique.get(seq[r:r + 9]) or ())[:2] == (donor, x)]
                if same or len(_retain(seeds)) >= 2:
                    proposals.append(dict(_block(donor, points), local_only=True))
        if len(proposals) > 12 or len({p["donor"] for p in proposals}) > 1:
            return None, "ambiguous_middle"
        for block in proposals:
            revised = _revise(base, row, ori, blocks[:i + 1] + [block] + blocks[i + 1:])
            if revised is None:
                continue
            events = revised["events"]
            pair = events[i:i + 2]
            if ({e["kind"] for e in pair} != {"skip", "return"}
                    or any(e["status"] != "ok" for e in pair)):
                continue
            preserved = events[:i] + events[i + 2:]
            if any(e["status"] == "ok" and e != other
                   for e, other in zip(row["events"][:i] + row["events"][i + 1:], preserved)):
                continue
            candidates.append((block["count"], revised))
    return _choose(candidates)


def _work(record):
    previous = low._work(record)
    base, read, qc = record
    baseline = previous["extended"]
    audit = dict(boundary="ineligible", terminal="ineligible", joint="ineligible", proposed_bounds=None)
    boundary = terminal = joint = baseline
    if base.get("state") == "U":
        boundary, trial, ori, pending = _boundary(base, read, qc, baseline, audit)
        seed = trial or boundary
        terminal = joint = boundary
        if seed["selection"]["source"] == "walk_candidate":
            if ori is None:
                permitted = qc
                if not old.cli._allow(qc["allow_location"]):
                    if seed["repeat_review"] or previous["audit"].get("extended") == "accepted":
                        permitted = None
                    elif qc.get("reason") == "globally_poor_core" and qc["route"].strip().lower() == "rescue":
                        permitted = dict(qc, allow_location="true")
                ori = low._orientation(read, permitted, 350, 1300)
            if (ori is None or ori[4] != seed["strand"] or base.get("strand") in ("+", "-") and base["strand"] != ori[4]
                    or qc.get("strand") in ("+", "-") and qc["strand"] != ori[4]):
                audit["terminal"] = audit["joint"] = "orientation_or_strand"
            else:
                result, audit["terminal"] = _terminal(base, seed, ori, pending)
                terminal = joint = result or boundary
                if terminal["selection"]["source"] == "walk_candidate":
                    result, audit["joint"] = _middle(base, terminal, ori)
                    joint = result or terminal
    return dict(id=previous["id"], reason=qc.get("reason"), length=len(read.sequence), base_strand=base.get("strand"),
                baseline=baseline, boundary=boundary, terminal=terminal, joint=joint, audit=audit)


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
