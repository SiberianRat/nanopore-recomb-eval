"""Recover donor transitions from an independent chain of panel-unique exact runs."""

import argparse
import gzip
import json
from bisect import bisect_left, bisect_right
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
from typing import NamedTuple

from .bp_recover import _pairs, _project


class Run(NamedTuple):
    start: int
    end: int
    donor: str
    native: int  # Native coordinate corresponding to start.


def _pair(event):
    return event["left"], event["right"]


class BreakpointPath:
    def __init__(self, constructs):
        self.refs = {r.construct_id: r for r in constructs}
        self.seq = {name: ref.full_seq.upper() for name, ref in self.refs.items()}
        span = max(map(len, self.seq.values()), default=0)
        self.scale = {name: span / max(1, len(parent)) for name, parent in self.seq.items()}
        self.index = {}
        for name, parent in self.seq.items():
            for pos in range(len(parent) - 10):
                word = parent[pos:pos + 11]
                if all(base in b"ACGT" for base in word):
                    self.index[word] = None if word in self.index else (name, pos)
        self.allowed = lru_cache(maxsize=64)(self._allowed)

    def _allowed(self, left, right):
        ls = self.refs[left].split_coords
        rs = self.refs[right].split_coords
        return frozenset(_pairs(ls, rs, 0, min(len(ls), len(rs)) - 1))

    def _runs(self, seq, qual):
        runs = []
        active = None
        for i in range(len(seq) - 10):
            hit = self.index.get(seq[i:i + 11]) if min(qual[i:i + 11]) >= 39 else None
            if hit is None:
                continue
            if active is not None and i < active.end:
                name, pos = hit
                if name == active.donor and pos - active.native == i - active.start:
                    active = Run(active.start, i + 11, name, active.native)
                    continue
            if active is not None and active.end - active.start >= 12:
                runs.append(active)
                if len(runs) > 300:
                    return None
            active = Run(i, i + 11, *hit)
        if active is not None and active.end - active.start >= 12:
            runs.append(active)
        return runs if len(runs) <= 300 else None

    def chain(self, seq, qual, deletions, known=()):
        runs = self._runs(seq, qual)
        if not runs:
            return [], [], "run_cap" if runs is None else "no_runs"
        joins = [j for j, _ in deletions]
        loss = [0]
        for _, length in deletions:
            loss.append(loss[-1] + length)
        scores = []
        previous = []
        for j, r in enumerate(runs):
            length = r.end - r.start
            best, back = length, -1
            for i in range(j):
                l = runs[i]
                gap = r.start - l.end
                if r.end <= l.end or gap < -10:
                    continue
                switch = l.donor != r.donor
                native_end = l.native + l.end - l.start
                if switch:
                    native_gap = r.native * self.scale[r.donor] - native_end * self.scale[l.donor]
                else:
                    native_gap = r.native - native_end
                missing = loss[bisect_right(joins, r.start)] - loss[bisect_left(joins, l.end)] if gap >= 0 else 0
                tolerance = 25 if switch else 12
                if native_gap < -tolerance or abs(native_gap - gap - missing) > tolerance:
                    continue
                gap_cost = min(5, max(0, gap) // 20) if switch else min(3, max(0, gap) // 25)
                value = scores[i] + length + min(gap, 0) - 8 * switch - gap_cost
                if value > best:
                    best, back = value, i
            scores.append(best)
            previous.append(back)
        idx = max(range(len(scores)), key=scores.__getitem__)
        path = []
        while idx >= 0:
            path.append(runs[idx])
            idx = previous[idx]
        blocks = []
        for r in reversed(path):
            if not blocks or blocks[-1][-1].donor != r.donor:
                blocks.append([])
            blocks[-1].append(r)
        support = [sum(r.end - max(r.start, block[i - 1].end if i else r.start)
                       for i, r in enumerate(block)) for block in blocks]
        totals = {}
        for block, size in zip(blocks, support):
            name = block[0].donor
            totals[name] = totals.get(name, 0) + size
        kept = []
        for block, size in zip(blocks, support):
            name = block[0].donor
            novel_singleton = len(block) == 1 and name not in known and totals[name] < 22
            if size < 18 or novel_singleton:
                continue
            if kept and kept[-1][-1].donor == name:
                kept[-1].extend(block)
            else:
                kept.append(block)
        donors = [block[0].donor for block in kept]
        hits = []
        for left, right in zip(kept, kept[1:]):
            l, r = left[-1], right[0]
            # Extend inner anchors through exact sequence omitted by seeding.
            end, start = l.end, r.start
            lhs, rhs = self.seq[l.donor], self.seq[r.donor]
            while end < start:
                x = l.native + end - l.start
                if x >= len(lhs) or qual[end] < 39 or seq[end] not in b"ACGT" or seq[end] != lhs[x]:
                    break
                end += 1
            while start > end:
                y = r.native + start - r.start - 1
                if y < 0 or qual[start - 1] < 39 or seq[start - 1] not in b"ACGT" or seq[start - 1] != rhs[y]:
                    break
                start -= 1
            a, b = end - 8, start + 8
            hits.append(dict(left=l.donor, right=r.donor, a=a, b=b,
                             u=l.native + a - l.start, v=r.native + b - r.start))
        return donors, hits, "ok" if kept else "weak_blocks"

    def _exact(self, seq, qual, hit):
        a, b, u, v = (hit[k] for k in ("a", "b", "u", "v"))
        left, right = (self.seq[name] for name in _pair(hit))
        size = b - a
        if not (0 <= u <= len(left) - size and size <= v <= len(right)):
            return None
        observed = seq[a:b]
        lhs, rhs = left[u:u + size], right[v - size:v]
        if min(qual[a:b]) < 39 or any(base not in b"ACGT" for base in observed + lhs + rhs):
            return None
        if min(sum(x != y for x, y in zip(observed, parent)) for parent in (lhs, rhs)) < 2:
            return None
        pairs = self.allowed(*_pair(hit))
        lo = next((i + 1 for i in range(size - 1, -1, -1) if rhs[i] != observed[i]), 0)
        hi = next((i for i in range(size) if lhs[i] != observed[i]), size)
        solutions = []
        for k in range(lo, hi + 1):
            x, y = u + k, v - size + k
            if (x, y) in pairs:
                solutions.append((a + k, x, y))
                if len(solutions) > 1:
                    return None
        if not solutions:
            return None
        p, x, y = solutions[0]
        if not (0 < x < len(left) and 0 < y < len(right)):
            return None
        if left[x - 1] == right[y - 1] or left[x] == right[y]:
            return None
        return dict(point=p, ranges=[[p, p]], native=[x, y], reason="unique_exact_split")

    def _local(self, seq, qual, strand, hit, joins):
        from .bp_evidence import infer

        a, b = hit["a"], hit["b"]
        # Include crossing 11-mers so clipping cannot make a boundary overlap look contained.
        start = max(0, a - 10)
        end = min(len(seq), b + 10)
        parents = _pair(hit)
        runs = self._runs(seq[start:end], qual[start:end]) or ()
        if any(r.donor not in parents and r.end - r.start >= 12
               and a <= start + r.start and start + r.end <= b for r in runs):
            return None
        proof = infer(seq, qual, self.refs, hit, joins)
        event = _event(proof, hit, self.seq, len(seq), strand, "local")
        if event is None:
            return None
        left, right = _pair(hit)
        x, y = event["native"]
        ends = zip(self.refs[left].split_coords, self.refs[right].split_coords)
        if any(x == ls[1] and y == rs[1] for ls, rs in ends):
            p = event["point"]
            lhs, rhs = self.seq[left], self.seq[right]
            if min(p, len(seq) - p, x, len(rhs) - y) < 5:
                return None
            if lhs[x - 1] == rhs[y - 1] or lhs[x] == rhs[y]:
                return None
            flank = seq[p - 5:p + 5]
            if flank != lhs[x - 5:x] + rhs[y:y + 5] or any(base not in b"ACGT" for base in flank):
                return None
            if lhs[x] not in b"ACGT" or rhs[y - 1] not in b"ACGT":
                return None
        return event

    def _slot_hit(self, runs, detail, lower, upper, deletions, aligned, offsets):
        left, right = _pair(detail)
        if left == right or left not in self.refs or right not in self.refs:
            return None
        slots = []
        for name, field in ((left, "left_slot"), (right, "right_slot")):
            i = detail.get(field)
            coords = self.refs[name].split_coords
            if type(i) is not int or not 1 <= i <= len(coords):
                return None
            slots.append(coords[i - 1])
        if detail["left_slot"] >= detail["right_slot"]:
            return None
        (ls, le), (rs, re) = slots
        if offsets is not None:
            left_offset = offsets.get((detail["left_slot"], left))
            right_offset = offsets.get((detail["right_slot"], right))
            if left_offset is None or right_offset is None:
                return None
        anchors = [[], []]
        for run in runs:
            if run.donor == left:
                a = run.end - 10
                u = run.native + a - run.start
                if ls - 12 <= u <= le + 12 and lower < a < upper:
                    anchors[0].append((a, u))
            elif run.donor == right:
                b = run.start + 10
                v = run.native + 10
                if rs - 12 <= v <= re + 12 and lower < b < upper:
                    anchors[1].append((b, v))
        best = None
        rank = None
        common_lo, common_hi = lower, upper
        for a, u in anchors[0]:
            for b, v in anchors[1]:
                if not 0 < b - a <= 240:
                    continue
                projected = v * self.scale[right] - u * self.scale[left]
                loss = sum(length for join, length in deletions if a <= join <= b)
                if abs(projected - (b - a + loss)) > 25:
                    continue
                if offsets is not None and (
                        abs(_project(u + left_offset, deletions) - a) > 30
                        or abs(_project(v + right_offset, deletions) - b) > 30):
                    continue
                common_lo, common_hi = max(common_lo, a), min(common_hi, b)
                if common_lo > common_hi:
                    return None
                score = (abs(le - u) + abs(v - rs), b - a, a, u, b, v)
                if rank is None or score < rank:
                    rank = score
                    best = dict(left=left, right=right, a=a, b=b, u=u, v=v)
        if best and aligned and (best["b"] < aligned["a"] or aligned["b"] < best["a"]):
            return None
        return best

    def _fallback(self, seq, qual, strand, evidence, events, hits, deletions):
        eligible = [i for i, e in enumerate(events) if _empty(e)
                    and (evidence["events"][i].get("path_support") or 0) >= 0.75]
        if not eligible:
            return events
        runs = self._runs(seq, qual)
        if not runs:
            return events
        aligned = dict(_align(events, hits))
        joins = [j for j, _ in deletions]
        offsets = {}
        total = 0
        for k, donor in enumerate(evidence.get("template_path") or ()):
            if donor not in self.refs or k >= len(self.refs[donor].split_coords):
                break
            start, end = self.refs[donor].split_coords[k]
            offsets[k + 1, donor] = total - start
            total += end - start
        candidates = {}
        for i in eligible:
            lower = max((e["point"] for e in events[:i] if e["point"] is not None), default=-1)
            upper = min((e["point"] for e in events[i + 1:] if e["point"] is not None), default=len(seq) + 1)
            detail = evidence["events"][i]
            repeated = sum(_pair(e) == _pair(detail) for e in events) > 1
            hit = self._slot_hit(runs, detail, lower, upper, deletions,
                                 hits[aligned[i]] if i in aligned else None, offsets if repeated else None)
            if hit is not None:
                event = self._local(seq, qual, strand, hit, joins)
                if event is not None:
                    candidates[i] = event
        return _fills(events, candidates)

    def row(self, base, evidence, read, mode="path"):
        rid = read.read_id.decode() if isinstance(read.read_id, bytes) else read.read_id
        if not rid or rid != base["id"] or rid != evidence["id"]:
            raise ValueError(f"mismatched read ID: {rid!r}, {base['id']!r}, {evidence['id']!r}")
        if any(base[k] != evidence[k] for k in ("state", "strand")):
            raise ValueError(f"state or strand mismatch for {rid!r}")
        old = base["events"]
        if list(map(_pair, old)) != list(map(_pair, evidence["events"])):
            raise ValueError(f"event mismatch for {rid!r}")
        if mode not in ("path", "local"):
            raise ValueError(f"unknown mode {mode!r}")
        seq, qual = read.sequence.upper(), read.quality
        if len(seq) != len(qual) or any(q < 33 or q > 126 for q in qual):
            raise ValueError(f"invalid FASTQ quality for {rid!r}")
        diag = dict(donors=[], chain="ineligible", path="unchanged", local="skipped")
        result = dict(base, path_diagnostics=diag)
        if base["state"] != "D" or base["strand"] not in ("+", "-"):
            return result
        strand = base["strand"]
        if strand == "-":
            seq = seq.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1]
            qual = qual[::-1]
        deletions = sorted((d["join"], d["length"]) for d in evidence.get("deletions") or ())
        joins = [j for j, _ in deletions]
        known = set(evidence.get("template_path") or ())
        known.update(name for e in old for name in _pair(e))
        donors, hits, status = self.chain(seq, qual, deletions, known)
        diag.update(donors=donors, chain=status)
        extras = {}
        for event in base.get("extra_candidates") or ():
            extras.setdefault(_pair(event), []).append(event)
        proposals = []
        for hit in hits:
            a, b = hit["a"], hit["b"]
            blocked = bisect_left(joins, a - 5) < bisect_right(joins, b + 5)
            proof = None if blocked else self._exact(seq, qual, hit)
            if proof is None and not blocked:
                matched = []
                for extra in extras.get(_pair(hit), ()):
                    p = extra["point"]
                    if type(p) is int and a <= p <= b and extra.get("native") == [
                            hit["u"] + p - a, hit["v"] + p - b]:
                        matched.append(extra)
                if len(matched) == 1:
                    proof = dict(matched[0], reason="chain_supported_extra")
            proposals.append(_event(proof, hit, self.seq, len(seq), strand, "path"))
        events, diag["path"] = _reconcile(old, hits, proposals)
        if mode == "local" and qual and sum(qual) < 51 * len(qual):
            fixed = {j for i, j in _align(events, hits) if events[i]["point"] is not None}
            for j, hit in enumerate(hits):
                if j in fixed or proposals[j] is not None:
                    continue
                proposals[j] = self._local(seq, qual, strand, hit, joins)
            events, diag["local"] = _reconcile(events, hits, proposals)
            if "edited" not in (diag["path"], diag["local"]):
                filled = self._fallback(seq, qual, strand, evidence, events, hits, deletions)
                if filled != events:
                    events, diag["local"] = filled, "filled"
        result["events"] = events
        return result


def _event(proof, hit, refs, length, strand, source):
    if not proof:
        return None
    p = proof.get("point")
    ranges = proof.get("ranges")
    native = proof.get("native")
    if type(p) is not int or not hit["a"] <= p <= hit["b"]:
        return None
    if not isinstance(native, (list, tuple)) or len(native) != 2:
        return None
    if any(type(x) is not int or not 0 < x < len(refs[name])
           for x, name in zip(native, _pair(hit))):
        return None
    if not isinstance(ranges, (list, tuple)) or not ranges:
        return None
    clean = []
    for interval in ranges:
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            return None
        lo, hi = interval
        if type(lo) is not int or type(hi) is not int or not hit["a"] <= lo <= hi <= hit["b"]:
            return None
        if clean and lo <= clean[-1][1]:
            return None
        clean.append([lo, hi])
    if sum(hi - lo + 1 for lo, hi in clean) > 5 or not any(lo <= p <= hi for lo, hi in clean):
        return None
    raw = [[length - hi, length - lo] for lo, hi in reversed(clean)] if strand == "-" else clean
    event = dict(left=hit["left"], right=hit["right"], point=p, ranges=clean, native=list(native),
                 raw_ranges=raw, call="U", source=source, reason=proof.get("reason"))
    if "mass" in proof:
        event["mass"] = proof["mass"]
    return event


def _align(old, hits):
    """Prefer retaining located events, then longest directed LCS, then nearest anchors."""
    n, m = len(old), len(hits)
    dp = [[(0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    move = {}
    for i in reversed(range(n)):
        e = old[i]
        for j in reversed(range(m)):
            h = hits[j]
            choices = [(dp[i][j + 1], 1), (dp[i + 1][j], 0)]
            p = e["point"]
            if _pair(e) == _pair(h) and (p is None or h["a"] - 12 <= p <= h["b"] + 12):
                located, count, distance = dp[i + 1][j + 1]
                delta = abs(2 * p - h["a"] - h["b"]) if p is not None else 0
                choices.append(((located + int(p is not None), count + 1, distance - delta), 2))
            dp[i][j], move[i, j] = max(choices)
    mapping = []
    i = j = 0
    while i < n and j < m:
        direction = move[i, j]
        if direction == 2:
            mapping.append((i, j))
        if direction != 1:
            i += 1
        if direction != 0:
            j += 1
    return mapping


def _empty(event):
    return event["point"] is None and not event["ranges"] and event["call"] == "U"


def _bridges(old, hits):
    """Partition a gap into supported replacements with the original endpoints."""
    if not old:
        return True
    if any(not _empty(e) for e in old):
        return False
    j = 0
    for e in old:
        if j >= len(hits) or hits[j]["left"] != e["left"]:
            return False
        j += 1
        while j < len(hits) and hits[j - 1]["right"] != e["right"]:
            j += 1
        if hits[j - 1]["right"] != e["right"]:
            return False
    return j == len(hits)


def _ordered(events):
    points = [e["point"] for e in events if e["point"] is not None]
    return all(p < q for p, q in zip(points, points[1:]))


def _reconcile(old, hits, proposals):
    matched = _align(old, hits)
    aligned = {j: i for i, j in matched}
    def fill(i, j):
        return proposals[j] if _empty(old[i]) and proposals[j] is not None else old[i]

    can_edit = all(e["call"] != "J" and (e["point"] is not None or not e["ranges"]) for e in old)
    i0 = j0 = 0
    for i, j in matched + [(len(old), len(hits))]:
        if not _bridges(old[i0:i], hits[j0:j]):
            can_edit = False
            break
        i0, j0 = i + 1, j + 1
    if can_edit and len(aligned) < len(hits):
        chain = [fill(aligned[j], j) if j in aligned else p for j, p in enumerate(proposals)]
        if all(e is not None for e in chain) and _ordered(chain):
            return chain, "edited"
    candidates = {i: proposals[j] for i, j in matched if _empty(old[i]) and proposals[j]}
    result = _fills(old, candidates)
    return result, "filled" if result != old else "unchanged"


def _fills(old, candidates):
    # Veto both sides of conflicting fills without making acceptance depend on iteration order.
    result = list(old)
    located = [(i, e["point"]) for i, e in enumerate(old) if e["point"] is not None]
    located.extend((i, e["point"]) for i, e in candidates.items())
    for i, event in candidates.items():
        p = event["point"]
        if all((q < p if k < i else q > p) for k, q in located if k != i):
            result[i] = event
    return result


def run(args):
    from .io_preprocess import iter_fastq
    from .reference import load_design_manifest

    design = load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    engine = BreakpointPath(design.constructs)
    def reader(path):
        return gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb")

    with reader(args.base) as base, reader(args.evidence) as evidence:
        dst = Path(args.out).open("x", encoding="utf-8", newline="\n")
        try:
            with dst:
                seen = set()
                for b, e, read in zip_longest(base, evidence, iter_fastq(args.fastq)):
                    if b is None or e is None or read is None:
                        raise ValueError("base, evidence and FASTQ record counts differ")
                    row = engine.row(json.loads(b), json.loads(e), read, args.mode)
                    if row["id"] in seen:
                        raise ValueError(f"duplicate read ID {row['id']!r}")
                    seen.add(row["id"])
                    dst.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        except BaseException:
            Path(args.out).unlink()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "fastq", "base", "evidence", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--mode", choices=("path", "local"), required=True)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
