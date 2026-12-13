"""Expand stable donor paths using local evidence for short donor runs."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict

from .bp_bridge import BreakpointBridge, _agrees, _pair, _solve, _spans


def _bases(starts, width, lo, hi):
    end, total = lo, 0
    for i in range(bisect_left(starts, lo), bisect_right(starts, hi - width)):
        pos = starts[i]
        total += pos + width - max(pos, end)
        end = pos + width
    return total


class ShortPanel(BreakpointBridge):
    def __init__(self, constructs):
        super().__init__(constructs, penalties=(6.0, 9.0))
        self.index8 = {}
        for name, parent in self.seq.items():
            for i in range(len(parent) - 7):
                word = parent[i:i + 8]
                if all(c in b"ACGT" for c in word) and self.index8.setdefault(word, name) != name:
                    self.index8[word] = None

    def _candidates(self, known, seq, qual, nine):
        eight = defaultdict(list)
        for i in range(len(seq) - 7):
            name = self.index8.get(seq[i:i + 8])
            if name is not None and min(qual[i:i + 8]) >= 39:
                eight[name].append(i)
        panel = self._panel(known, nine, len(seq)) if len(known) < 9 else list(known)
        scores = []
        for name in eight.keys() | nine.keys():
            if name in panel:
                continue
            covered = sorted({p for k, starts in ((8, eight.get(name, ())), (9, nine.get(name, ())))
                              for start in starts for p in range(start, start + k)})
            peak = max(bisect_left(covered, p + 30, i) - i for i, p in enumerate(covered))
            scores.append((-peak, -len(covered), name))
        panel.extend(name for _, _, name in sorted(scores)[:10 - len(panel)])
        return panel, eight

    def expand(self, base, read):
        diag = dict(status="ineligible", panel=[], rough=[], edges=[], joins=[], superseded=[])
        row = dict(base, short_panel=diag)
        old = base["events"]
        if base["state"] != "D" or not old or base.get("strand") not in ("+", "-"):
            return row
        seq, qual = read.sequence.upper(), read.quality
        if len(seq) != len(qual) or any(q < 33 or q > 126 for q in qual):
            raise ValueError("invalid FASTQ quality")
        if base["strand"] == "-":
            seq = seq.translate(bytes.maketrans(b"ACGTRYMKBDHV", b"TGCAYRKMVHDB"))[::-1]
            qual = qual[::-1]
        actual = list(dict.fromkeys(name for e in old for name in _pair(e)))
        prior = (base.get("path_diagnostics") or {}).get("donors") or ()
        known = list(dict.fromkeys([*actual, *prior]))
        if len(known) > 10 or any(name not in self.refs for name in known):
            diag.update(status="baseline_panel", panel=known[:10])
            return row
        nine = self._markers(seq, qual)
        panel, eight = self._candidates(known, seq, qual, nine)
        diag["panel"] = panel
        if any(e["call"] == "J" for e in old):
            diag["status"] = "baseline_protected"
            return row
        first, second = (_solve(seq, qual, self.refs, panel, p) for p in self.penalties)
        if not all(self._trace_ok(r, panel, len(seq)) for r in (first, second)):
            diag["status"] = "invalid_trace"
            return row
        chain, edges = first["donors"], first["events"]
        rough = [e["point"] for e in edges]
        other = [e["point"] for e in second["events"]]
        diag.update(edges=[{k: e[k] for k in ("left", "right", "point", "native")} for e in edges],
                    rough=rough, joins=sorted(set(first["joins"]).union(second["joins"])))
        if chain != second["donors"] or any(abs(a - b) > 5 for a, b in zip(rough, other)):
            diag["status"] = "unstable"
            return row
        if len(edges) <= len(old):
            diag["status"] = "unchanged"
            return row
        cuts, alt = [0, *rough, len(seq)], [0, *other, len(seq)]
        runs = [(max(cuts[k], alt[k]), min(cuts[k + 1], alt[k + 1]))
                for k in range(len(chain))]
        if not any(max(cuts[k + 1], alt[k + 1]) - min(cuts[k], alt[k]) <= 65
                   for k in range(1, len(chain) - 1)):
            diag["status"] = "no_short_middle"
            return row
        spans = _spans(old, edges)
        if spans is None or spans != _spans(old, second["events"]):
            diag["status"] = "incompatible_anchors"
            return row
        mapped, superseded = {}, []
        directions = {_pair(e) for e in edges}
        for event, (a, b) in zip(old, spans):
            if a == b:
                mapped[a] = event
            elif (_pair(event) in directions or
                  (event["point"] is None and (event.get("native") is not None or event.get("ranges")))):
                diag["status"] = "incompatible_anchors"
                return row
            elif event["point"] is not None:
                superseded.append(event)
        located = [e["point"] for e in old if e["point"] is not None]
        for points in (rough, other):
            effective = [mapped[j]["point"] if j in mapped and mapped[j]["point"] is not None else p
                         for j, p in enumerate(points)]
            bounds = [0, *effective, len(seq)]
            if (any(p >= q for p, q in zip(bounds, bounds[1:]))
                    or any(p >= q for p, q in zip(located, located[1:]))
                    or any(not bounds[a] < e["point"] < bounds[b + 2]
                           for e, (a, b) in zip(old, spans) if e["point"] is not None)):
                diag["status"] = "conflicting_order"
                return row
        new = [j for j in range(len(edges)) if j not in mapped]
        support8 = [_bases(eight.get(n, ()), 8, lo, hi) for n, (lo, hi) in zip(chain, runs)]
        support = [max(support8[k], _bases(nine.get(name, ()), 9, lo, hi))
                   for k, (name, (lo, hi)) in enumerate(zip(chain, runs))]
        repeats = Counter(_pair(e) for e in edges)
        for j in new:
            for k in (j, j + 1):
                if support[k] >= 11:
                    continue
                name = chain[k]
                flanked = (0 < k < len(chain) - 1
                           and min(support[k - 1], support[k + 1]) >= 11)
                if name not in actual:
                    ok = (flanked and support8[k] >= 8
                          and max(cuts[k + 1], alt[k + 1]) - min(cuts[k], alt[k]) <= 65)
                else:
                    ok = support[k] >= 8
                    if (not ok and flanked and chain.count(name) > 1 and repeats[_pair(edges[j])] == 1
                            and runs[k][1] - runs[k][0] >= 8):
                        ok = _agrees(seq, qual, self.seq[name], *runs[k], cuts[k], cuts[k + 1],
                                     edges[k - 1]["native"][1], edges[k]["native"][0])
                if not ok:
                    diag["status"] = "weak_block"
                    return row
        if set(chain).difference(actual):
            rival = _solve(seq, qual, self.refs, actual, self.penalties[0])
            if not self._trace_ok(rival, actual, len(seq)) or first["cost"] >= rival["cost"]:
                diag["status"] = "no_net_gain"
                return row
        row["events"] = [mapped[j] if j in mapped else
                         dict(left=e["left"], right=e["right"], point=None, native=None,
                              call="U", source="none", ranges=[], reason="short_panel")
                         for j, e in enumerate(edges)]
        diag.update(status="expanded", proposed=new, superseded=superseded)
        return row
