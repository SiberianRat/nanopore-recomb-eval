"""Local panel evidence for QC-routed reads. Intervals use oriented read coordinates."""

from itertools import groupby
from math import sqrt

import numpy as np

from .io_preprocess import revcomp
from .qc_profile import error_probs


_CODE = np.full(256, 4, dtype=np.uint8)
_CODE[list(b"ACGT")] = np.arange(4)


def _weighted(alleles, seq, p):
    """Fit equal-length alleles end-to-end inside seq with free read ends."""
    x = _CODE[np.frombuffer(seq, dtype=np.uint8)]
    a = _CODE[np.frombuffer(b"".join(alleles), dtype=np.uint8)].reshape(len(alleles), -1)
    p = np.where(x < 4, p, 0.75)
    match, miss = -np.log(4 * (1 - p)), -np.log(4 * p / 3)
    gap = -np.log(p / 2)
    prefix = np.r_[0., np.cumsum(gap)]
    delete = np.r_[gap[0], np.minimum(gap[:-1], gap[1:]), gap[-1]]
    rows = np.empty((a.shape[1] + 1, len(a), len(x) + 1))
    rows[0] = 0.
    for i in range(1, len(rows)):
        bases = a[:, i - 1, None]
        sub = np.where(bases == x, match, miss)
        sub = np.where((bases == 4) | (x == 4), 0., sub)
        prev = rows[i - 1]
        row = prev + delete
        np.minimum(row[:, 1:], prev[:, :-1] + sub, out=row[:, 1:])
        # Horizontal gap recurrence via a prefix minimum across all read positions.
        rows[i] = prefix + np.minimum.accumulate(row - prefix, axis=1)
    ends = rows[-1].argmin(axis=1)
    costs = rows[-1, np.arange(len(a)), ends]
    k = int(costs.argmin())
    i, end = a.shape[1], int(ends[k])
    j, ops = end, []
    while i:
        here = rows[i, k, j]
        base = a[k, i - 1]
        if j:
            obs = x[j - 1]
            s = 0. if 4 in (base, obs) else (match if base == obs else miss)[j - 1]
            if abs(here - rows[i - 1, k, j - 1] - s) < 1e-8:
                ops.append("?" if 4 in (base, obs) else "=" if base == obs else "X")
                i -= 1
                j -= 1
                continue
        if j == 0 or abs(here - rows[i - 1, k, j] - delete[j]) < 1e-8:
            ops.append("D")
            i -= 1
        else:
            ops.append("I")
            j -= 1
    errors = sum(op in "XID" for op in ops)
    q = p[j:end][x[j:end] < 4]
    limit = float(q.sum() + 2.5 * sqrt(1 + np.sum(q * (1 - q))))
    return costs, dict(start=j, end=end, ops="".join(reversed(ops)), errors=errors,
                       error_limit=limit)


def _regions(edlib, alleles, core):
    hits = []
    for allele in alleles:
        hit = edlib.align(allele, core, mode="HW", task="locations")
        d = hit["editDistance"]
        for lo, last in hit["locations"]:
            if lo is not None and 0 <= lo <= last:
                hits.append((d / len(allele), d, lo, last + 1, len(allele)))
    if not hits:
        return [], False
    hits.sort()
    centers, windows = [], []
    for rate, d, lo, hi, length in hits:
        if (rate - hits[0][0]) * length > 2.01:
            continue
        mid = (lo + hi) / 2
        if any(abs(mid - c) <= max(2, min(length, m) / 2) for c, m in centers):
            continue
        if len(windows) == 3:
            return windows, True
        centers.append((mid, length))
        pad = max(3, min(length // 3, d + 3)) + max(map(len, alleles)) - length
        windows.append((max(0, lo - pad), min(len(core), hi + pad)))
    return windows, False


def _independent_slots(calls):
    """Maximize nonoverlapping slot count, then total support, in validated order."""
    best = [(0, 0., ())]
    for i, tile in enumerate(calls):
        j = i
        while j and calls[j - 1]["interval"][1] > tile["interval"][0]:
            j -= 1
        count, support, slots = best[j]
        take = (count + 1, support + tile["support"], slots + (tile["slot"],))
        best.append(take if take[:2] > best[-1][:2] else best[-1])
    return set(best[-1][2])


class EvidencePanel:
    def __init__(self, refs, profile=None):
        self.profile = profile
        self.names = tuple(c.construct_id for c in refs.constructs)
        self.slots = []
        for column in zip(*(c.fragments for c in refs.constructs)):
            owners = {}
            for name, allele in zip(self.names, column):
                if allele:
                    owners.setdefault(allele, []).append(name)
            groups = [tuple(g) for _, g in groupby(sorted(owners, key=lambda a: (len(a), a)), len)]
            self.slots.append((owners, groups))

    def _slot(self, edlib, slot, core, p, offset):
        owners, groups = self.slots[slot]
        tile = dict(slot=slot + 1, best=None, allele_parents=[], interval=None,
                    support=0., cost=None, fit=None, reason="no_fit")
        windows, overflow = _regions(edlib, owners, core)
        fitted = []
        for left, right in windows:
            scores = {}
            best_cost = float("inf")
            for group in groups:
                costs, fit = _weighted(group, core[left:right], p[left:right])
                scores.update(zip(group, map(float, costs)))
                k = int(costs.argmin())
                if costs[k] < best_cost:
                    best_cost, winner, detail = float(costs[k]), group[k], fit
            # Require enough gain over random sequence to cover the location search.
            if -best_cost < np.log(max(2, len(core) * len(owners))) + 1:
                continue
            if detail["errors"] > detail["error_limit"]:
                continue
            lo = offset + left + detail.pop("start")
            hi = offset + left + detail.pop("end")
            fitted.append((best_cost, lo, hi, winner, detail, scores))
        if not fitted:
            return tile, {}
        fitted.sort(key=lambda f: f[:4])
        cost, lo, hi, winner, fit, scores = fitted[0]
        names = owners[winner]
        regrets = {name: max(0., value - cost) for allele, value in scores.items()
                   for name in owners[allele]}
        margin = min((v for n, v in regrets.items() if n not in names), default=0.)
        tile.update(best=names[0] if len(names) == 1 else None, allele_parents=list(names),
                    cost=cost, interval=[lo, hi], support=margin, fit=fit)
        if any(end <= lo or start >= hi for _, start, end, *_ in fitted[1:]):
            tile["reason"] = "repeated_locus"
        elif overflow:
            tile["reason"] = "unresolved_locations"
        elif len(regrets) != len(self.names) or any(a.strip(b"ACGT") for a in owners):
            tile["reason"] = "incomplete_panel_slot"
        elif len(names) != 1:
            tile["reason"] = "shared_allele"
        elif margin < 2.5:
            tile["reason"] = "weak_margin"
        else:
            tile["reason"] = "supported"
        return tile, regrets

    def assess(self, read, qc, t):
        result = dict(state="unknown", reason="ineligible", parents=[], tiles=[],
                      best_single=None, single_cost_gap=None, dropped_slots=[])
        strand, lo, hi = qc.get("strand"), qc.get("lo"), qc.get("hi")
        if qc.get("route") == "excluded" or strand not in ("+", "-"):
            return result
        seq, qual = read.sequence, read.quality
        if not (isinstance(lo, int) and isinstance(hi, int) and 0 <= lo < hi <= len(seq)):
            return result
        if not qual or len(qual) != len(seq) or min(qual) < 33 or max(qual) > 126:
            result["reason"] = "invalid_quality"
            return result
        import edlib

        p = error_probs(seq, qual, self.profile)
        if strand == "-":
            seq, p = revcomp(seq), p[::-1]
        core, p = seq[lo:hi], p[lo:hi]
        calls, costs = [], []
        for slot in range(len(self.slots)):
            tile, regret = self._slot(edlib, slot, core, p, lo)
            result["tiles"].append(tile)
            costs.append(regret)
            if tile["reason"] == "supported":
                calls.append(tile)
        if any(tile["reason"] == "repeated_locus" for tile in result["tiles"]):
            result["reason"] = "repeated_locus"
            return result
        neighbors = list(zip(calls, calls[1:]))
        for left, right in neighbors:
            a, b = left["interval"], right["interval"]
            if a[0] >= b[0] or a[1] >= b[1] or a[1] - b[0] > 3:
                result["reason"] = "unordered_or_overlapping"
                return result
        if not calls:
            result["reason"] = "insufficient_support"
            return result
        n = len(self.slots)
        missing_endpoint = calls[0]["slot"] != 1 or calls[-1]["slot"] != n
        unexplained_gap = any(b["interval"][0] - a["interval"][1] > 6
                              for a, b in neighbors)
        kept = _independent_slots(calls)
        independent = [c for c in calls if c["slot"] in kept]
        result["dropped_slots"] = [c["slot"] for c in calls if c["slot"] not in kept]
        # Cap each independent slot's log-cost advantage against every constant donor.
        totals = {name: sum(min(6., costs[c["slot"] - 1][name]) for c in independent)
                  for name in self.names}
        single = min(totals, key=totals.get)
        gap = totals[single]
        result.update(best_single=single, single_cost_gap=gap)
        # Preserve every original donor run, including runs with no retained slots.
        runs = [(name, sum(c["slot"] in kept for c in group))
                for name, group in groupby(calls, key=lambda c: c["best"])]
        parents = [name for name, _ in runs]
        if len(runs) > 1:
            if min(count for _, count in runs) >= 2 and gap >= 5.5 + 1.5 * (len(runs) - 2):
                result.update(state="switch", reason="ordered_donor_support", parents=parents)
            else:
                result["reason"] = "insufficient_run_support"
            return result
        positions = [c["slot"] for c in independent]
        donor = parents[0]
        conflict = any(r.get(donor, 0.) >= 1.25 for tile, r in zip(result["tiles"], costs)
                       if tile["reason"] in ("weak_margin", "shared_allele"))
        if conflict:
            result["reason"] = "conflicting_evidence"
        elif missing_endpoint:
            result["reason"] = "unsupported_endpoint"
        elif unexplained_gap:
            result["reason"] = "unexplained_read_gap"
        elif (len(independent) >= max(4, (n + 1) // 2)
              and sum(i <= (n + 1) // 2 for i in positions) >= 2
              and sum(i > n // 2 for i in positions) >= 2):
            result.update(state="single", reason="concordant_flanking_slots", parents=parents)
        else:
            result["reason"] = "insufficient_flanking_support"
        return result
