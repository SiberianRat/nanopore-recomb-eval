"""Compare two lattice paths and localize supported donor transitions."""

import argparse
import gzip
import json
import math
import multiprocessing
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path

from .bp_path import _align, _bridges, _event, _fills, _pair


def _solve(*args):
    from .bp_lattice import solve

    return solve(*args)


def _infer(*args):
    from .bp_evidence import infer

    return infer(*args)


def _coverage(starts, lo, hi):
    """Observed bases covered by complete specific markers inside [lo, hi)."""
    covered = []
    end = lo
    for i in range(bisect_left(starts, lo), bisect_right(starts, hi - 9)):
        start = starts[i]
        covered.extend(range(max(end, start), start + 9))
        end = start + 9
    return covered


def _anchor(seq, qual, parent, point, cut, side, available):
    for dist in sorted(range(6, min(22, available) + 1), key=lambda d: abs(d - 15)):
        start = point - dist if side < 0 else point + dist - 4
        word = seq[start:start + 4]
        if min(qual[start:start + 4]) < 39 or any(c not in b"ACGT" for c in word):
            continue
        for delta in (0, -1, 1, -2, 2, -3, 3):
            pos = cut + start - point + delta
            if 0 <= pos <= len(parent) - 4 and parent[pos:pos + 4] == word:
                return (start, pos) if side < 0 else (start + 4, pos + 4)
    return None


def _spans(old, edges):
    """Assign each old transition a nonoverlapping span in read order."""
    states = {0: ((0, 0, 0, 0), ())}
    for event in old:
        pair = _pair(event)
        p = event["point"]
        following = {}
        prefix = None
        for a, first in enumerate(edges):
            state = states.get(a)
            if state is not None and (prefix is None or state[0] > prefix[0]):
                prefix = state
            if prefix is None or first["left"] != pair[0]:
                continue
            has_direct = False
            for b in range(a, len(edges)):
                last = edges[b]
                has_direct |= _pair(last) == pair
                if has_direct and b > a:
                    break
                if last["right"] != pair[1]:
                    continue
                if p is not None and not first["point"] - 20 <= p <= last["point"] + 20:
                    continue
                exact = a == b
                located, direct, distance, width = prefix[0]
                rank = (located + (exact and p is not None), direct + exact,
                        distance - (abs(p - first["point"]) if exact and p is not None else 0), width - (b - a))
                if b + 1 not in following or rank > following[b + 1][0]:
                    following[b + 1] = rank, prefix[1] + ((a, b),)
        if not following:
            return None
        states = following
    return max(states.values(), key=lambda s: s[0])[1]


def _agrees(seq, qual, parent, lo, hi, query_lo, query_hi, native_lo, native_hi):
    """Find seven consecutive observed matches projected from either native cut."""
    if not 0 <= native_lo <= native_hi <= len(parent):
        return False
    for pos in range(lo, hi - 6):
        word = seq[pos:pos + 7]
        if min(qual[pos:pos + 7]) < 39 or any(c not in b"ACGT" for c in word):
            continue
        for guess in (native_lo + pos - query_lo, native_hi + pos - query_hi):
            for u in range(max(native_lo, guess - 3), min(native_hi - 7, guess + 3) + 1):
                if parent[u:u + 7] == word:
                    return True
    return False


class BreakpointBridge:
    def __init__(self, constructs, penalties=(9.0, 12.0)):
        if not all(math.isfinite(p) for p in penalties) or not 0 < penalties[0] < penalties[1]:
            raise ValueError("expected two increasing positive finite penalties")
        self.penalties = tuple(penalties)
        self.refs = {r.construct_id: r for r in constructs}
        self.seq = {name: ref.full_seq.upper() for name, ref in self.refs.items()}
        self.index = {}
        for name, parent in self.seq.items():
            for pos in range(len(parent) - 8):
                word = parent[pos:pos + 9]
                if all(c in b"ACGT" for c in word):
                    self.index[word] = None if word in self.index else name

    def _markers(self, seq, qual):
        starts = defaultdict(list)
        for i in range(len(seq) - 8):
            donor = self.index.get(seq[i:i + 9])
            if donor is not None and min(qual[i:i + 9]) >= 39:
                starts[donor].append(i)
        return starts

    def _panel(self, known, starts, size):
        scores = []
        for donor, positions in starts.items():
            if donor in known:
                continue
            bases = _coverage(positions, 0, size)
            if len(bases) >= 12:
                window = max(bisect_left(bases, p + 40, i) - i for i, p in enumerate(bases))
                scores.append((-(len(bases) + window), -window, donor))
        return known + [donor for _, _, donor in sorted(scores)[:9 - len(known)]]

    def _trace_ok(self, result, panel, size):
        chain, events = result["donors"], result["events"]
        if (not chain or not math.isfinite(result["cost"])
                or any(name not in panel for name in chain)):
            return False
        if len(events) != len(chain) - 1:
            return False
        previous = 0
        for edge, left, right in zip(events, chain, chain[1:]):
            p, xy = edge["point"], edge["native"]
            if (left == right or _pair(edge) != (left, right)
                    or type(p) is not int or not previous < p < size
                    or not isinstance(xy, (list, tuple)) or len(xy) != 2
                    or any(type(c) is not int or not 0 <= c <= len(self.seq[name])
                           for c, name in zip(xy, (left, right)))):
                return False
            previous = p
        return all(type(j) is int and 0 <= j <= size for j in result["joins"])

    def _local(self, seq, qual, strand, edge, prior, joins, lo, hi, starts):
        p, (x, y) = edge["point"], edge["native"]
        left, right = _pair(edge)
        for join in joins:
            if abs(join - p) <= 10:
                return None
            if join < p:
                lo = max(lo, join + 1)
            else:
                hi = min(hi, join - 1)
        first = _anchor(seq, qual, self.seq[left], p, x, -1, p - lo)
        last = _anchor(seq, qual, self.seq[right], p, y, 1, hi - p)
        if not first or not last:
            return None
        hit = dict(left=left, right=right, a=first[0], u=first[1], b=last[0], v=last[1])
        proof = _infer(seq, qual, self.refs, hit, joins)
        if not proof or not 0.975 <= proof.get("mass", 0) <= 1:
            return None
        event = _event(proof, hit, self.seq, len(seq), strand, "bridge")
        if event is None or abs(event["point"] - p) > 6:
            return None
        q = event["point"]
        ranges = event["ranges"]
        if any(a <= 5 or b >= len(seq) - 5 or any(a - 10 <= j <= b + 10 for j in joins)
               for a, b in ranges):
            return None
        if any(len(_coverage(positions, q - 10, q + 10)) >= 10
               for donor, positions in starts.items() if donor not in (left, right)):
            return None
        if prior.get("ranges") and any(
                not any(a <= c <= b for a, b in prior["ranges"])
                for lo_cut, hi_cut in ranges for c in range(lo_cut, hi_cut + 1)):
            return None
        x, y = event["native"]
        if any(x == ls[1] and y == rs[1]
               for ls, rs in zip(self.refs[left].split_coords, self.refs[right].split_coords)):
            lhs, rhs = self.seq[left], self.seq[right]
            if (min(q, len(seq) - q, x, len(rhs) - y) < 5
                    or lhs[x - 1] == rhs[y - 1] or lhs[x] == rhs[y]
                    or any(c not in b"ACGT" for c in seq[q - 5:q + 5] + lhs[x:x + 1] + rhs[y - 1:y])
                    or seq[q - 5:q + 5] != lhs[x - 5:x] + rhs[y:y + 5]):
                return None
        return dict(prior, **event)

    def row(self, base, read):
        return self._analyze(base, read)[:2]

    def row3(self, base, read):
        joint, local, trace = self._analyze(base, read)
        resolved = self._resolved(base, local, *trace) if trace is not None else local
        return joint, local, resolved

    def _analyze(self, base, read):
        rid = read.read_id.decode() if isinstance(read.read_id, bytes) else read.read_id
        if not rid or rid != base["id"]:
            raise ValueError(f"FASTQ/base ID mismatch: {rid!r}, {base['id']!r}")
        seq, qual = read.sequence.upper(), read.quality
        if len(seq) != len(qual) or any(q < 33 or q > 126 for q in qual):
            raise ValueError(f"invalid FASTQ quality for {rid!r}")
        diag = dict(status="ineligible", donors=[], proposed=[], rough_points=[])
        joint = dict(base, bridge=diag)
        if base["state"] != "D":
            return joint, dict(joint), None
        strand = base["strand"]
        if strand not in ("+", "-"):
            raise ValueError(f"invalid D strand for {rid!r}: {strand!r}")
        if strand == "-":
            seq = seq.translate(bytes.maketrans(b"ACGTRYMKBDHV", b"TGCAYRKMVHDB"))[::-1]
            qual = qual[::-1]
        old = base["events"]
        known = list(dict.fromkeys(name for e in old for name in _pair(e)))
        known.extend(n for n in dict.fromkeys((base.get("path_diagnostics") or {}).get("donors") or ()) if n not in known)
        if len(known) > 9 or any(n not in self.refs for n in known):
            diag["status"] = "baseline_panel"
            return joint, dict(joint), None
        starts = self._markers(seq, qual)
        panel = self._panel(known, starts, len(seq))
        if len(panel) < 2:
            diag["status"] = "insufficient_donors"
            return joint, dict(joint), None
        first, second = (_solve(seq, qual, self.refs, panel, p) for p in self.penalties)
        if not all(self._trace_ok(r, panel, len(seq)) for r in (first, second)):
            diag["status"] = "invalid_trace"
            return joint, dict(joint), None
        edges = first["events"]
        chain = first["donors"]
        diag.update(donors=chain, rough_points=[e["point"] for e in edges])
        if chain != second["donors"] or any(abs(e["point"] - f["point"]) > 6 for e, f in zip(edges, second["events"])):
            diag["status"] = "unstable"
            return joint, dict(joint), None
        joins = sorted(set(first["joins"]).union(second["joins"]))
        points = diag["rough_points"]
        other = [e["point"] for e in second["events"]]
        trace = seq, qual, strand, edges, points, other, joins, starts, chain
        joint, localized = self._legacy(joint, old, known, *trace)
        return joint, localized, trace

    def _legacy(self, joint, old, known, seq, qual, strand, edges, points, other, joins, starts, chain):
        diag = joint["bridge"]
        hits = [dict(e, a=p - 9, b=p + 9) for e, p in zip(edges, points)]
        matched = _align(old, hits)
        mapping = {j: i for i, j in matched}
        new = [j for j in range(len(edges)) if j not in mapping]
        same = len(old) == len(matched) == len(edges)
        if not same:
            if len(edges) <= len(old) or any(e["call"] == "J" for e in old) or set(known).difference(chain):
                diag["status"] = "baseline_protected"
                return joint, dict(joint)
            i0 = j0 = 0
            for i, j in matched + [(len(old), len(edges))]:
                if not _bridges(old[i0:i], hits[j0:j]) or any(e.get("native") is not None for e in old[i0:i]):
                    diag["status"] = "unmatched_baseline"
                    return joint, dict(joint)
                i0, j0 = i + 1, j + 1
            for k, (i, j) in enumerate(matched):
                if old[i]["point"] is not None:
                    continue
                low = matched[k - 1][1] + 1 if k else 0
                high = matched[k + 1][1] if k + 1 < len(matched) else len(edges)
                if sum(_pair(e) == _pair(old[i]) for e in edges[low:high]) != 1:
                    diag["status"] = "ambiguous_alignment"
                    return joint, dict(joint)
            cuts = [0, *points, len(seq)]
            cuts2 = [0, *other, len(seq)]
            repeats = Counter(chain)
            supports = [len(_coverage(starts[n], max(cuts[k], cuts2[k]), min(cuts[k + 1], cuts2[k + 1])))
                        for k, n in enumerate(chain)]
            for j in new:
                if any(min([p, len(seq) - p] + [abs(p - g) for g in joins]) <= 5 for p in (points[j], other[j])):
                    diag["status"] = "near_gap_or_end"
                    return joint, dict(joint)
                for k in (j, j + 1):
                    lower, upper = max(cuts[k], cuts2[k]), min(cuts[k + 1], cuts2[k + 1])
                    repeated = repeats[chain[k]] > 1 and any(
                        i != k and n == chain[k] and supports[i] >= 12 for i, n in enumerate(chain))
                    need = 9 if repeated else 11
                    if upper - lower < 12 or supports[k] < need:
                        diag["status"] = "weak_block"
                        return joint, dict(joint)
            events = [old[mapping[j]] if j in mapping else
                      dict(left=e["left"], right=e["right"], point=None, native=None,
                           call="U", source="none", ranges=[], reason="joint_path") for j, e in enumerate(edges)]
            effective = [e["point"] if e["point"] is not None else p for e, p in zip(events, points)]
            if any(p >= q for p, q in zip(effective, effective[1:])):
                diag["status"] = "conflicting_order"
                return joint, dict(joint)
            joint["events"] = events
        diag.update(status="unchanged" if same else "edited", proposed=new)
        return joint, self._localize(joint, seq, qual, strand, edges, points, other, joins, starts)

    def _localize(self, joint, seq, qual, strand, edges, points, other, joins, starts, eligible=None):
        candidates = {}
        bounds = [0, *points, len(seq)]
        for j, (prior, edge) in enumerate(zip(joint["events"], edges)):
            if (eligible is not None and j not in eligible) or any(abs(other[j] - g) <= 10 for g in joins):
                continue
            if prior["point"] is not None or prior["call"] != "U" or prior.get("native") is not None:
                continue
            lo, hi = bounds[j], bounds[j + 2]
            event = self._local(seq, qual, strand, edge, prior, joins, lo, hi, starts)
            if event:
                candidates[j] = event
        localized = _fills(joint["events"], candidates)
        filled = [j for j in candidates if localized[j] is candidates[j]]
        return dict(joint, events=localized, bridge=dict(joint["bridge"], localized=filled))

    def _resolved(self, base, local, seq, qual, strand, edges, points, other, joins, starts, chain):
        old = base["events"]
        if len(edges) <= len(old) or any(e["call"] == "J" for e in old):
            return local
        cuts = [0, *points, len(seq)]
        alt = [0, *other, len(seq)]
        markers = []
        for k, name in enumerate(chain):
            lo = max(cuts[k], alt[k])
            hi = min(cuts[k + 1], alt[k + 1])
            bp = len(_coverage(starts.get(name, ()), lo, hi))
            markers.append(dict(donor=name, start=lo, end=hi, unique_bp=bp))
        if local["bridge"]["status"] == "edited":
            return dict(local, bridge=dict(local["bridge"], markers=markers, superseded=[]))
        spans = _spans(old, edges)
        located = [e["point"] for e in old if e["point"] is not None]
        if spans is None or any(p >= q for p, q in zip(located, located[1:])):
            return local
        mapped = {}
        superseded = []
        required = set()
        for event, (a, b) in zip(old, spans):
            if a == b:
                mapped[a] = event
            elif event["point"] is not None:
                superseded.append(event)
                required.update(range(a, b + 2))
            elif event.get("native") is not None or event.get("ranges"):
                return local
        new = [j for j in range(len(edges)) if j not in mapped]
        for j in new:
            required.update((j, j + 1))
        actual = {name for e in old for name in _pair(e)}
        for k in sorted(required):
            name = chain[k]
            m = markers[k]
            middle = 0 < k < len(chain) - 1
            short = middle and max(cuts[k + 1], alt[k + 1]) - min(cuts[k], alt[k]) <= 20
            threshold = 9 if name in actual or short else 11
            if m["unique_bp"] >= threshold:
                continue
            if not (middle and name in actual and chain.count(name) > 1
                    and markers[k - 1]["unique_bp"] >= 11 and markers[k + 1]["unique_bp"] >= 11):
                return local
            native_lo, native_hi = edges[k - 1]["native"][1], edges[k]["native"][0]
            if not _agrees(seq, qual, self.seq[name], m["start"], m["end"],
                           cuts[k], cuts[k + 1], native_lo, native_hi):
                return local
            m["agreement_fallback"] = True
        events = [mapped[j] if j in mapped else
                  dict(left=e["left"], right=e["right"], point=None, native=None,
                       call="U", source="none", ranges=[], reason="joint_path") for j, e in enumerate(edges)]
        effective = [p if e["point"] is None else e["point"] for e, p in zip(events, points)]
        if any(p >= q for p, q in zip(effective, effective[1:])):
            return local
        diag = dict(local["bridge"], status="resolved", proposed=new,
                    markers=markers, superseded=superseded)
        resolved = dict(local, events=events, bridge=diag)
        return self._localize(resolved, seq, qual, strand, edges, points, other, joins, starts, set(new))


_ENGINE = None


def _init(constructs, penalties):
    global _ENGINE
    _ENGINE = BreakpointBridge(constructs, penalties)


def _work(item):
    return _ENGINE.row(*item)


def _work3(item):
    return _ENGINE.row3(*item)


def _records(base, reads):
    seen = set()
    for line, read in zip_longest(base, reads):
        if line is None or read is None:
            raise ValueError("base and FASTQ record counts differ")
        row = json.loads(line)
        rid = row["id"]
        if rid in seen:
            raise ValueError(f"duplicate read ID {rid!r}")
        seen.add(rid)
        yield row, read


def run(args):
    from .io_preprocess import iter_fastq
    from .reference import load_design_manifest

    if args.workers < 1 or not all(map(math.isfinite, args.penalties)) or not 0 < args.penalties[0] < args.penalties[1]:
        raise ValueError("expected positive workers and increasing positive finite penalties")
    design = load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    created = []
    def stream(path, mode):
        return gzip.open(path, mode) if str(path).endswith(".gz") else open(path, mode)

    try:
        with ExitStack() as stack:
            base = stack.enter_context(stream(args.base, "rb"))
            outputs = []
            paths = [args.joint, args.localized]
            if getattr(args, "resolved", None) is not None:
                paths.append(args.resolved)
            work = _work3 if len(paths) == 3 else _work
            for path in paths:
                dst = stack.enter_context(stream(path, "xb"))
                created.append(Path(path))
                outputs.append(dst)
            items = _records(base, iter_fastq(args.fastq))
            if args.workers == 1:
                _init(design.constructs, args.penalties)
                rows = map(work, items)
            else:
                pool = stack.enter_context(multiprocessing.Pool(args.workers, initializer=_init,
                                           initargs=(design.constructs, args.penalties)))
                rows = pool.imap(work, items, chunksize=8)
            for pair in rows:
                for dst, row in zip(outputs, pair):
                    dst.write(json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n")
    except BaseException:
        for path in created:
            path.unlink()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "fastq", "base", "joint", "localized"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--resolved", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--penalties", type=float, nargs=2, default=(9.0, 12.0))
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
