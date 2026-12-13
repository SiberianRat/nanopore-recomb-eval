"""Propose neutral breakpoint locations from independent two-sided exact matches."""

import argparse
import gzip
import json
from bisect import bisect_left
from collections import Counter
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path


def _pairs(left, right, lo, hi):
    pairs = set()
    for slot in range(lo, hi + 1):
        a, b = left[slot]
        c, d = right[slot]
        w, v = b - a, d - c
        for i in range(w + 1 if w else 0):
            q, r = divmod(i * v, w)
            pairs.add((a + i, c + q))
            pairs.add((a + i, c + q + bool(r)))
        for j in range(v + 1 if v else 0):
            q, r = divmod(j * w, v)
            pairs.add((a + q, c + j))
            pairs.add((a + q + bool(r), c + j))
        pairs.update(((a, c), (b, d)))
        if slot < hi:
            pairs.update((b + k, d + k) for k in range(-10, 11))
    return sorted(pairs)


def _project(pos, deletions):
    for join, length in deletions:
        pos -= min(length, max(0, pos - join))
    return pos


def _extent(seq, qual, p, parent, cut, step, limit):
    size = 0
    while size < limit:
        base = seq[p]
        if base not in b"ACGT" or qual[p] < 40 or base != parent[cut]:
            break
        size += 1
        p += step
        cut += step
    return size


def _support(seq, qual, p, left, right, x, y, start, end):
    nl = _extent(seq, qual, p - 1, left, x - 1, -1, min(p - start, x))
    nr = _extent(seq, qual, p, right, y, 1, min(end - p, len(right) - y))
    if min(nl, nr) < 7 or nl + nr < 24:
        return None
    # A missing base in the continuing parent does not count as a difference.
    dl = [i for i in range(1, min(nl, y) + 1) if seq[p - i] != right[y - i] and right[y - i] in b"ACGT"]
    dr = [i for i in range(min(nr, len(left) - x)) if seq[p + i] != left[x + i] and left[x + i] in b"ACGT"]
    if min(len(dl), len(dr)) < 2:
        return None
    # Keep the shortest core containing the diagnostic bases and enough total support.
    lsize, rsize = max(7, dl[1]), max(7, dr[1] + 1)
    while lsize + rsize < 24:
        if lsize < nl and (lsize <= rsize or rsize == nr):
            lsize += 1
        else:
            rsize += 1
    word = seq[p - lsize:p + rsize]
    if word in left or word in right:
        return None
    return lsize, rsize


def _specific(word, parent, start, opposite):
    return word not in opposite and parent.find(word) == start == parent.rfind(word)


class BreakpointRecovery:
    def __init__(self, constructs):
        self.refs = {p.construct_id: (p.full_seq.upper(), p.split_coords) for p in constructs}
        self.seeds = lru_cache(maxsize=128)(self._seeds)

    def _seeds(self, left, right, lo, hi):
        a, ls = self.refs[left]
        b, rs = self.refs[right]
        return [(x, y, a[x - 7:x] + b[y:y + 7])
                for x, y in _pairs(ls, rs, lo, hi)
                if 7 <= x <= len(a) and 0 <= y <= len(b) - 7]

    def propose(self, ctx, left, right, lo, hi):
        seq, qual, prefix, deletions, joins, strand = ctx
        a, ls = self.refs[left]
        b, rs = self.refs[right]
        left_offset = prefix[lo] - ls[lo][0]
        right_offset = prefix[hi + 1] - rs[hi][1]
        counts = Counter(seed_hits=0, guarded=0)
        hits = []
        for x, y, seed in self.seeds(left, right, lo, hi):
            q1, q2 = sorted((left_offset + x, right_offset + y))
            low = max(7, _project(q1, deletions) - 45)
            high = min(len(seq) - 7, _project(q2, deletions) + 45)
            k = seq.find(seed, low - 7, high + 7)
            while k >= 0:
                p = k + 7
                counts["seed_hits"] += 1
                j = bisect_left(joins, p)
                start = joins[j - 1] if j else 0
                end = joins[j] if j < len(joins) else len(seq)
                if (j and p - start < 5) or (j < len(joins) and end - p < 5):
                    counts["guarded"] += 1
                else:
                    support = _support(seq, qual, p, a, b, x, y, start, end)
                    if support:
                        hits.append((p, x, y, support))
                k = seq.find(seed, k + 1, high + 7)
        counts["solutions"] = len(hits)
        if len(hits) != 1:
            reason = "ambiguous" if hits else "no_witness"
            return dict(reason=reason, diagnostics=dict(counts))
        p, x, y, (nl, nr) = hits[0]
        if not (0 < x < len(a) and 0 < y < len(b)) or a[x - 1] == b[y - 1] or a[x] == b[y]:
            return dict(reason="equivalent_native", diagnostics=dict(counts))
        if not (_specific(seq[p - nl:p], a, x - nl, b)
                and _specific(seq[p:p + nr], b, y, a)):
            return dict(reason="non_specific_flank", diagnostics=dict(counts))
        raw = len(seq) - p if strand == "-" else p
        return dict(point=p, ranges=[[p, p]], native=[x, y], call="U",
                    raw_ranges=[[raw, raw]], left_support=nl, right_support=nr,
                    source="recovered", reason="unique_exact_witness")

    def row(self, pred, read):
        seq, qual = read.sequence, read.quality
        if len(seq) != len(qual):
            raise ValueError(f"sequence/quality length mismatch for {read.read_id!r}")
        state, strand = pred["state"], pred["strand"]
        seq = seq.upper()
        if strand == "-":
            seq = seq.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1]
            qual = qual[::-1]
        path = pred.get("template_path") or ()
        eligible = state == "D" and strand in ("+", "-") and (pred.get("single_gain") or 0) > 0
        ctx = None
        if eligible and path and all(parent in self.refs for parent in path):
            prefix = [0]
            for i, parent in enumerate(path):
                slots = self.refs[parent][1]
                if i >= len(slots):
                    break
                a, b = slots[i]
                prefix.append(prefix[-1] + b - a)
            else:
                deletions = sorted((d["join"], d["length"]) for d in (pred.get("deletions") or ()))
                ctx = seq, qual, prefix, deletions, [j for j, _ in deletions], strand
        events, extras, covered = [], [], set()
        recovered_switches = {}
        for e in pred["events"]:
            left, right = e["left"], e["right"]
            event = dict(left=left, right=right, point=None, ranges=[], native=None,
                         call="U", source="none", reason="ineligible")
            neutral = (e.get("junction_review") or {}).get("neutral")
            lo, hi = (e.get("left_slot") or 0) - 1, (e.get("right_slot") or 0) - 1
            switches = [i for i in range(max(0, lo), min(hi, len(path) - 1))
                        if path[i] == left and path[i + 1] == right and left != right]
            covered.update(switches)
            if neutral is not None:
                event.update((k, neutral[k]) for k in ("point", "ranges", "native", "call"))
                event.update(source="baseline", reason="existing_neutral")
            elif (ctx and 0 <= lo < hi < len(path) and switches and path[lo] == left and path[hi] == right
                  and (e.get("path_support") or 0) >= 0.75):
                event.update(self.propose(ctx, left, right, lo, hi))
                if event["source"] == "recovered":
                    recovered_switches[len(events)] = switches[0] + 1, switches[-1] + 1
            events.append(event)
        if ctx:
            for i, (left, right) in enumerate(zip(path, path[1:])):
                if left == right or i in covered:
                    continue
                proposal = self.propose(ctx, left, right, i, i + 1)
                if proposal.get("point") is not None:
                    extras.append(dict(left=left, right=right, left_slot=i + 1, right_slot=i + 2, **proposal))
        # Compare against the full set so both recoveries in a conflicting pair are vetoed.
        located = [(i, e["point"]) for i, e in enumerate(events) if e["point"] is not None]
        for i, (first, last) in recovered_switches.items():
            event = events[i]
            point = event["point"]
            primary_ordered = all(other < point if j < i else other > point
                                  for j, other in located if j != i)
            extras_ordered = all(
                (extra["left_slot"] < first and extra["point"] < point)
                or (extra["left_slot"] > last and extra["point"] > point)
                for extra in extras
            )
            if not (primary_ordered and extras_ordered):
                events[i] = dict(left=event["left"], right=event["right"], point=None, ranges=[],
                                 native=None, call="U", source="none", reason="out_of_order")
        return dict(id=pred["id"], strand=strand, state=state, events=events, extra_candidates=extras)


def run(args):
    from .io_preprocess import iter_fastq
    from .reference import load_design_manifest

    design = load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    engine = BreakpointRecovery(design.constructs)
    opener = gzip.open if str(args.pred).endswith(".gz") else open
    output = Path(args.out)
    with opener(args.pred, "rb") as src, output.open("a+b") as dst:
        if dst.tell():
            raise FileExistsError(f"nonempty output: {output}")
        seen = set()
        try:
            for line, read in zip_longest(src, iter_fastq(args.fastq)):
                if line is None or read is None:
                    raise ValueError("prediction and FASTQ record counts differ")
                pred = json.loads(line)
                rid = read.read_id
                if isinstance(rid, bytes):
                    rid = rid.decode()
                if not rid or rid != pred["id"] or rid in seen:
                    raise ValueError(f"missing, mismatched or duplicate ID: {rid!r}, {pred['id']!r}")
                seen.add(rid)
                row = engine.row(pred, read)
                dst.write(json.dumps(row, separators=(",", ":")).encode() + b"\n")
        except BaseException:
            dst.truncate(0)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("pred", "fastq", "manifest", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
