"""Recover supported donor switches in unknown full-core reads with gapped teacher calls."""

from collections import Counter

from .bp_bridge import BreakpointBridge, _coverage, _solve


def _window(qc, size):
    """Return oriented analysis bounds and whether one QC end is missing."""
    try:
        if int(qc["read_length"]) != size:
            return None
        lo, hi = qc["lo"], qc["hi"]
        location = str(qc.get("allow_location")).lower()
        if lo in ("", None) or hi in ("", None):
            if (qc.get("route") != "rescue" or qc.get("reason") != "uncertain_panel_end"
                    or location not in ("false", "0") or (lo in ("", None) and hi in ("", None))):
                return None
            overhang = size - int(hi) if lo in ("", None) else int(lo)
            if 0 <= overhang <= 8:
                return 0, size, True
            return None
        lo, hi = int(lo), int(hi)
        if location not in ("true", "1") or not 0 <= lo < hi <= size:
            return None
        if max(lo, size - hi) <= 8:
            return 0, size, False
        if 12 <= lo <= 160 and 12 <= size - hi <= 160:
            return lo, hi, False
    except (KeyError, TypeError, ValueError):
        return None
    return None


class Rescue(BreakpointBridge):
    def rescue(self, base, read, prof, qc):
        diag = {"status": "ineligible"}
        row = dict(base, rescue=diag)
        if base["state"] != "U" or base["events"]:
            return row
        seq, qual = read.sequence.upper(), read.quality
        size, strand = len(seq), qc.get("strand")
        window = _window(qc, size)
        if (qc.get("route") not in ("standard", "loss", "rescue")
                or strand not in ("+", "-") or window is None
                or (base.get("strand") in ("+", "-") and base["strand"] != strand)):
            diag["status"] = "qc"
            return row
        offset, stop, missing_end = window
        diag.update(window=[offset, stop], rough_point_offset=offset, missing_end=missing_end)
        pair = [prof.get("geneA"), prof.get("geneB")]
        if (prof.get("status") != "gapped_chimera" or prof.get("chimeric") != "1"
                or prof.get("strand") != strand or pair[0] == pair[1]
                or any(name not in self.refs for name in pair)):
            diag["status"] = "teacher"
            return row
        if (not 160 <= stop - offset <= max(map(len, self.seq.values())) + 40
                or len(qual) != size or any(c not in b"ACGTN" for c in seq)
                or any(q < 33 or q > 126 for q in qual)):
            diag["status"] = "invalid_read"
            return row
        if strand == "-":
            seq = seq.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1]
            qual = qual[::-1]
        if offset or stop != size:
            seq, qual = seq[offset:stop], qual[offset:stop]
            size = len(seq)
        starts = self._markers(seq, qual)
        panel = self._panel(pair, starts, size)
        diag["panel"] = panel
        paths = [_solve(seq, qual, self.refs, panel, p) for p in (9, 12)]
        if not all(self._trace_ok(path, panel, size) for path in paths):
            diag["status"] = "invalid_trace"
            return row
        first, strict = paths
        chain = first["donors"]
        points, alt = ([e["point"] for e in path["events"]] for path in paths)
        joins = sorted(set(first["joins"]).union(strict["joins"]))
        diag.update(chains=[chain, strict["donors"]], rough_points=[offset + p for p in points],
                    joins=[offset + j for j in joins])
        if chain != strict["donors"] or any(abs(p - q) > 6 for p, q in zip(points, alt)):
            diag["status"] = "unstable"
            return row
        internal = [any(10 <= j <= size - 10 for j in path["joins"]) for path in paths]
        if not set(pair).issubset(chain) or not (all(internal) if missing_end else any(internal)):
            diag["status"] = "missing_switch_or_loss"
            return row
        single = _solve(seq, qual, self.refs, panel, 1e6)
        if not self._trace_ok(single, panel, size) or len(single["donors"]) != 1:
            diag["status"] = "invalid_single"
            return row
        diag["margin"] = single["cost"] - strict["cost"]
        if diag["margin"] < (9 if missing_end else 6):
            diag["status"] = "single_competes"
            return row
        cuts, other = [0, *points, size], [0, *alt, size]
        bases, markers = Counter(), Counter()
        supports = []
        for i, name in enumerate(chain):
            lo, hi = max(cuts[i], other[i]), min(cuts[i + 1], other[i + 1])
            positions = starts.get(name, ())
            covered = len(_coverage(positions, lo, hi))
            next_start = lo
            count = 0
            for p in positions:
                if next_start <= p <= hi - 9:
                    count += 1
                    next_start = p + 9
            bases[name] += covered
            markers[name] += count
            supports.append(dict(donor=name, lo=offset + lo, hi=offset + hi,
                                 unique_bp=covered, nonoverlap=count))
        diag["supports"] = supports
        if (all(s["hi"] - s["lo"] >= 15 and s["unique_bp"] >= 12 for s in supports)
                and sum(bp >= 16 for bp in bases.values()) >= 2 and all(markers[n] >= 2 for n in pair)):
            mode = "strict"
        elif (not missing_end and all(internal) and diag["margin"] >= 12
              and all(s["hi"] - s["lo"] >= 10 and s["unique_bp"] >= 9 for s in supports)
              and all(markers[n] >= 1 for n in pair) and any(markers[n] >= 2 for n in pair)):
            mode = "short_supported"
        else:
            diag["status"] = "weak_support"
            return row
        diag.update(status="accepted", support_mode=mode)
        events = [dict(left=a, right=b, point=None, native=None, ranges=[], reason="rescue",
                       call="U", source="none") for a, b in zip(chain, chain[1:])]
        return dict(row, state="D", strand=strand, events=events)
