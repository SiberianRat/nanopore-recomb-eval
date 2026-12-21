"""Staged source review on fixed, oriented read blocks."""

import argparse
import gzip
import json
import os
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice, zip_longest
from pathlib import Path

from . import synthesis_report as sr
from .bp_pipeline_v3 import ADAPTIVE_V05, self_calibrate_profile
from .error_profile import error_profile_sha256
from .io_preprocess import iter_fastq, revcomp
from .params import params_sha256


ERROR = tuple(10 ** (-(q - 33) / 10) for q in range(127))
SWITCH = 5
STATE = None


def _pair(value):
    return (isinstance(value, (tuple, list)) and len(value) == 2
            and all(type(v) is int for v in value))


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def _geometry(raw, length, strand):
    if raw.get("strand") not in ("+", "-") or raw["strand"] != strand:
        return "invalid_orientation"
    span = raw.get("core_span")
    if not _pair(span) or not 0 <= span[0] < span[1] <= length:
        return "invalid_span"
    return None


def _layout(raw, joint, qc, old):
    blocks = raw.get("blocks") or []
    events = raw.get("events") or []
    deletions = raw.get("deletions") or []
    donors = {b.get("donor") for b in blocks if _name(b.get("donor"))}
    reported = {d for d in raw.get("donors") or [] if _name(d)}
    kinds = {e.get("kind") for e in events}
    dk = {d.get("kind") for d in deletions}
    projected = any(type(raw.get(k)) is int and raw[k] != 0
                    for k in ("truncation_5p", "truncation_3p"))
    single_deletion = old == "S" and joint.get("call") in ("D", "deletion")
    flags = {
        "terminal": bool(qc["END"]), "projected": projected,
        "return": "return" in kinds | dk,
        "skip": "recomb_skip" in dk or "skip" in kinds,
        "other_internal_deletion": bool(qc["L"] and ("intra_deletion" in dk or single_deletion)),
        "multi": len(events) > 1 or len(donors | reported) > 2,
    }
    if not qc["eligible"]:
        structure = "unknown"
    elif flags["terminal"]:
        structure = "terminal"
    elif flags["return"]:
        structure = "return"
    elif flags["skip"] and qc["L"]:
        structure = "skip"
    elif flags["other_internal_deletion"]:
        structure = "other_internal_deletion"
    elif qc["L"] or flags["multi"] or events or len(blocks) > 1 or deletions:
        structure = "unknown"
    elif old == "S":
        structure = "no_flag"
    else:
        structure = "unknown"
    if flags["terminal"] or projected:
        group, stage = "end", 3
    elif flags["return"]:
        group, stage = "return", 2
    elif flags["multi"]:
        group, stage = "multi", 2
    elif flags["skip"]:
        group, stage = "skip", 1
    else:
        group, stage = "other", 0
    return flags, structure, group, stage


def _tiles(seq, quality, start, stop):
    size = stop - start
    if size < 44:
        return
    n = max(1, (size + 32) // 65)
    for i in range(n):
        a, b = start + size * i // n, start + size * (i + 1) // n
        window, q = seq[a:b], quality[a:b]
        if len(window) < 44 or window.strip(b"ACGT") or min(q) < 33 or max(q) > 126:
            continue
        if sum(ERROR[c] for c in q) <= .12 * len(q):
            yield window


def _windows(raw, seq, quality, refs):
    import edlib

    if raw["strand"] == "-":
        seq, quality = revcomp(seq), quality[::-1]
    seq = seq.upper()
    if len(seq) != len(quality):
        return None
    lo, hi = raw["core_span"]
    blocks = raw["blocks"]
    bounds = [(b.get("start"), b.get("end")) for b in blocks]
    if any(not _pair(p) or not 0 <= p[0] < p[1] <= len(seq) for p in bounds):
        return None
    if any(a[0] > b[0] or a[1] >= b[1] for a, b in zip(bounds, bounds[1:])):
        return None
    result = []
    for i, (a, b) in enumerate(bounds):
        start = max(lo, a, bounds[i-1][1] if i else lo) + 4
        stop = min(hi, b, bounds[i+1][0] if i+1 < len(bounds) else hi) - 4
        rows = []
        for window in _tiles(seq, quality, start, stop):
            dist = [edlib.align(window, ref, mode="HW", task="distance")["editDistance"]
                    for ref in refs]
            best = min(dist)
            if best >= 0 and best * 10 <= len(window):
                rows.append([min(6, d - best) for d in dist])
        result.append(rows)
    return result


def _forward(costs):
    layers = [costs[0]]
    for cost in costs[1:]:
        prev = layers[-1]
        switched = min(prev) + SWITCH
        layers.append([v + min(p, switched) for v, p in zip(cost, prev)])
    return layers


def _score(blocks, rows, names):
    idx = [i for i, windows in enumerate(rows) if len(windows) >= 2]
    candidates = [[] for _ in blocks]
    evidence = {"windows": list(map(len, rows))}
    if len(idx) < 2:
        return "insufficient_windows", [], candidates, evidence
    costs = [list(map(sum, zip(*rows[i]))) for i in idx]
    fwd = _forward(costs)
    back = _forward(costs[::-1])[::-1]
    best = min(fwd[-1])
    # Recover one optimal path for the leave-one-window-out margin.
    path = [fwd[-1].index(best)]
    for layer in reversed(fwd[:-1]):
        nxt = path[-1]
        path.append(min(range(len(names)), key=lambda j: layer[j] + SWITCH * (j != nxt)))
    path.reverse()
    supported = []
    for i, left, right, cost in zip(idx, fwd, back, costs):
        near = {name for name, a, b, c in zip(names, left, right, cost)
                if a + b - c <= best + 2}
        candidates[i] = sorted(near)
        if blocks[i].get("donor") in near:
            supported.append(near)
    singles = list(map(sum, zip(*costs)))
    base = sum(c[p] for c, p in zip(costs, path))
    favorable = [0] * len(names)
    for i, p in zip(idx, path):
        for row in rows[i]:
            for j, cost in enumerate(row):
                favorable[j] = max(favorable[j], cost - row[p])
    robust = min(s - base - drop for s, drop in zip(singles, favorable))
    evidence.update(optimum=best, best_single=min(singles), margin=min(singles)-best,
                    robust_margin=robust, switches=sum(a != b for a, b in zip(path, path[1:])))
    if not evidence["switches"] or evidence["margin"] < 5 or robust < 3:
        return "weak_single_margin", [], candidates, evidence
    if not any(a.isdisjoint(b) for i, a in enumerate(supported) for b in supported[:i]):
        return "ambiguous_blocks", [], candidates, evidence
    agreed = all(c == [b.get("donor")] for c, b in zip(candidates, blocks))
    return "rescued", [names[j] for j in path] if agreed else [], candidates, evidence


def _candidate_ranges(raw, candidates, length):
    events = raw.get("events") or []
    result = []
    if len(events) != len(candidates) - 1:
        return result
    for i, event in enumerate(events):
        left, right = event.get("left"), event.get("right")
        if (event.get("status") != "ok" or not _name(left) or not _name(right)
                or left == right or candidates[i:i+2] != [[left], [right]]
                or [b.get("donor") for b in raw["blocks"][i:i+2]] != [left, right]):
            continue
        ranges = event.get("ranges")
        if not isinstance(ranges, list) or not ranges:
            continue
        if any(not _pair(p) or not 0 <= p[0] <= p[1] < length for p in ranges):
            continue
        if any(a[1] >= b[0] for a, b in zip(ranges, ranges[1:])):
            continue
        result.append({"event": i, "ranges": ranges})
    return result


def _review(read, raw, joint, flags, strand, names, refs, stage):
    failed = bool(flags["failed"])
    old = "U" if failed else "X" if flags["X"] else "U" if flags["U"] else "S"
    source = {"X": "cross", "S": "single", "U": "uncertain"}[old]
    overlap, structure, group, threshold = _layout(raw, joint, flags, old)
    invalid = _geometry(raw, len(read.sequence), strand)
    rec = {k: int(flags[k]) for k in ("L", "END", "failed", "C", "T", "C_bg") if k in flags}
    rec.update(id=read.read_id, old=old, source=source,
               structure="unknown" if failed or invalid else structure,
               position="not_applicable" if source == "single" and not failed else "unknown",
               group=group, stage=0, reason="preserved", path=[], candidates=[],
               evidence={}, **overlap)
    if old == "X":
        for k in ("parents", "selected_point", "ranges"):
            rec[k] = joint.get(k)
        rec["coordinate_system"] = "native_cuts"
        if not failed:
            if rec["selected_point"] is not None:
                rec["position"] = "point"
            elif rec["ranges"]:
                rec["position"] = "interval"
    if failed or invalid:
        rec["reason"] = "qc_failed" if failed else invalid
    elif old == "U" and flags["U"]:
        blocks = raw.get("blocks") or []
        labels = {b.get("donor") for b in blocks if _name(b.get("donor"))}
        if not flags["eligible"]:
            rec["reason"] = "ineligible"
        elif len(labels) < 2 or not threshold:
            rec["reason"] = "unsupported_structure"
        elif threshold > stage:
            rec["reason"] = "stage_disabled"
        else:
            rows = _windows(raw, read.sequence, read.quality, refs)
            if rows is None:
                rec.update(reason="invalid_blocks", structure="unknown")
            else:
                reason, path, candidates, evidence = _score(blocks, rows, names)
                rec.update(reason=reason, path=path, candidates=candidates, evidence=evidence)
                if reason == "rescued":
                    ranges = _candidate_ranges(raw, candidates, len(read.sequence))
                    rec.update(source="cross", stage=threshold, candidate_read_ranges=ranges,
                               position="partial" if ranges else "unknown")
    return rec


def _init(manifest, profile, bg, lengths, targets, refs, stage):
    global STATE
    sr.setup(manifest, profile, bg)
    STATE = lengths, targets, tuple(refs), tuple(refs.values()), stage


def _batch(batch):
    lengths, targets, names, refs, stage = STATE
    result = []
    for read, calls, joints in batch:
        raw, wrapper = json.loads(calls), json.loads(joints)
        if raw["id"] != read.read_id or wrapper["id"] != read.read_id:
            raise ValueError(f"mismatched IDs at {read.read_id}")
        obs = sr.inspect(read)
        _, flags, _, _ = sr.classify(obs, raw, wrapper, lengths, targets)
        result.append(_review(read, raw, wrapper["joint"], flags, obs[2].get("strand"),
                              names, refs, stage))
    return result


def _records(a):
    with gzip.open(a.calls, "rb") as calls, gzip.open(a.joint, "rb") as joint:
        for triple in zip_longest(iter_fastq(a.fastq), calls, joint):
            if any(item is None for item in triple):
                raise ValueError("FASTQ/calls/joint length mismatch")
            yield triple


def _ordered(a, args):
    records = _records(a)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=args) as pool:
        pending = deque()
        try:
            while True:
                batch = list(islice(records, 32))
                if not batch:
                    break
                pending.append(pool.submit(_batch, batch))
                if len(pending) >= 2 * a.workers:
                    yield from pending.popleft().result()
            while pending:
                yield from pending.popleft().result()
        finally:
            records.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "fastq", "calls", "joint", "summary", "targets", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--error-profile", type=Path, default=None)
    parser.add_argument("--background", type=Path)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), default=3)
    a = parser.parse_args(argv)
    if a.workers < 1:
        parser.error("workers must be positive")
    design = sr.load_design(a.manifest)
    summary = json.loads(a.summary.read_text(encoding="utf-8"))
    if summary.get("clustering", {}).get("enabled"):
        raise ValueError("clustered calls are unsupported")
    if params_sha256(ADAPTIVE_V05) != summary["params_sha256"]:
        raise ValueError("parameter digest mismatch")
    bg = sr.background_cores(design, a.background)
    constructs = [(c.construct_id, c.full_seq) for c in design.constructs]
    lengths = {name: len(seq) for name, seq in constructs}
    pairs = constructs if bg is None else bg
    refs = dict(pairs)
    if len(refs) < 2 or len(refs) != len(pairs) or not all(_name(n) and s for n, s in pairs):
        raise ValueError("expected at least two nonempty references with distinct donor names")
    lines = [s.strip() for s in a.targets.read_text(encoding="utf-8-sig").splitlines()]
    targets = set(lines)
    if not targets or "" in targets or len(targets) != len(lines) or targets - lengths.keys():
        raise ValueError("invalid target list")
    if a.error_profile is not None:
        from .error_profile import load_error_profile, as_v3

        profile = as_v3(load_error_profile(a.error_profile))
    else:
        profile, _, _ = self_calibrate_profile(iter_fastq(a.fastq), design, ADAPTIVE_V05)
    if error_profile_sha256(profile) != summary["profile_sha256"]:
        raise ValueError("profile digest mismatch")
    args = a.manifest, profile, bg, lengths, targets, refs, a.stage
    counts = dict.fromkeys("all C T C_bg X U L END failed old_X old_U LX LU stage1 stage2 stage3".split(), 0)
    counts["resolved_path"] = 0
    hist = {k: Counter() for k in ("remaining_U_by_reason", "new_crosses_by_group",
                                   "position", "structure")}
    seen = set()
    with sr.new_directory(a.out) as directory:
        with gzip.open(directory / "reads.jsonl.gz", "wt", encoding="utf-8") as out:
            for r in _ordered(a, args):
                if r["id"] in seen:
                    raise ValueError(f"duplicate read ID {r['id']}")
                seen.add(r["id"])
                out.write(json.dumps(r, separators=(",", ":")) + "\n")
                counts["all"] += 1
                for k in ("C", "T", "C_bg", "L", "END", "failed"):
                    counts[k] += r.get(k, 0)
                for k, source in (("X", "cross"), ("U", "uncertain")):
                    counts[k] += r["source"] == source
                    counts["L"+k] += bool(r["L"]) and r["source"] == source
                    counts["old_"+k] += r["old"] == k
                if r["stage"]:
                    counts[f"stage{r['stage']}"] += 1
                    counts["resolved_path"] += bool(r["path"])
                    hist["new_crosses_by_group"][r["group"]] += 1
                if r["source"] == "uncertain":
                    hist["remaining_U_by_reason"][r["reason"]] += 1
                for k in ("position", "structure"):
                    hist[k][r[k]] += 1
        if counts["all"] != summary["n_reads"]:
            raise ValueError("summary read count mismatch")
        (directory / "sample.json").write_text(json.dumps({**counts, **hist}, indent=2) + "\n",
                                               encoding="utf-8")


if __name__ == "__main__":
    main()
