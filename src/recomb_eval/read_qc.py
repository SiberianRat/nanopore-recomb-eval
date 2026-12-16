"""Panel-relative read screening in forward-oriented core coordinates."""

from bisect import bisect_left
from dataclasses import replace
from statistics import median

import numpy as np

from .adaptive_thresholds import derive_qc_thresholds
from .error_profile import as_v3, from_qc_profile_v1, hp_len_bins
from .io_preprocess import revcomp
from .panel_geometry import derive_panel_geometry
from .params import resolve_params
from .qc_profile import error_probs


QC_FIELDS = (
    "route", "reason", "strand", "lo", "hi", "raw_q", "core_q", "worst50_q",
    "left50_q", "right50_q", "quality_alert", "suspected_loss", "allow_location",
    "n_count", "read_length", "poor_fraction", "longest_weak_run",
    "raw_phred_q", "core_phred_q", "expected_errors_per_fragment", "global_poor",
)

_PHRED_ERROR = np.power(10.0, -np.arange(94, dtype=float) / 10.0)


def _q(p):
    return float(-10 * np.log10(np.mean(p, dtype=float)))


def _quality(out, p, unit, qc_params=None):
    qp = qc_params if qc_params is not None else resolve_params(None).qc
    n = len(p)
    w = min(qp.long_window, n)
    sums = np.concatenate(([0.0], np.cumsum(p, dtype=float)))
    peak = float(np.max(sums[w:] - sums[:-w]))
    # poor_fraction and longest_weak_run describe risk relative to this core's lower quartile.
    baseline = float(np.quantile(p, qp.weak_baseline_quantile))
    weak = p >= qp.weak_baseline_mult * baseline
    edges = np.flatnonzero(np.diff(np.r_[False, weak, False]))
    longest = int(max(edges[1::2] - edges[::2], default=0))
    # Cap each contribution at 1/8 so a ten-base window needs sustained risk to spend its budget.
    short_alert = False
    sw = qp.short_window
    if n >= sw:
        capped = np.r_[0.0, np.cumsum(np.minimum(p, qp.short_cap), dtype=float)]
        short_alert = np.max(capped[sw:] - capped[:-sw]) >= qp.short_alert_budget - 1e-6
    local_alert = short_alert or peak >= qp.long_alert_budget - 1e-6
    expected = float(unit * np.mean(p, dtype=float))
    # A typical base can exhaust the window budget even on a panel with short fragments.
    widespread = local_alert and np.median(p) * qp.widespread_median_window >= qp.widespread_median_budget - 1e-6
    global_alert = bool(expected >= qp.expected_errors_per_frag_alert - 1e-6 or widespread)
    out.update(core_q=_q(p), left50_q=_q(p[:w]), right50_q=_q(p[-w:]),
               worst50_q=_q(peak / w), poor_fraction=float(weak.mean()),
               longest_weak_run=longest, expected_errors_per_fragment=expected,
               global_poor=global_alert, quality_alert=bool(local_alert or global_alert))


def _endpoint(alleles, seq, side, max_cost=0.15):
    import edlib

    hits = []
    for allele in alleles:
        n = len(allele)
        result = edlib.align(allele, seq, mode="HW", task="locations", k=n // 4)
        d = result["editDistance"]
        if d >= 0:
            hits.extend((d / n, a if side == 0 else b + 1, n)
                        for a, b in result["locations"])
    if not hits:
        return None, 0, False
    cost, cut, n = min(hits)
    rivals = [x for c, x, _ in hits if c <= cost + 1.01 / n]
    ambiguous = max(rivals) - min(rivals) > max(2, n // 16)
    if ambiguous or cost > max_cost:
        return None, 1, ambiguous
    return cut, 3, False


def _advance(chain, slot):
    i = bisect_left(chain, slot)
    if i == len(chain):
        chain.append(slot)
    else:
        chain[i] = slot


class QCPanel:
    def __init__(self, refs, profile=None, params=None):
        self.profile = profile
        self.geometry = derive_panel_geometry(refs.constructs)
        self.qc_params = resolve_params(params).qc
        self._called_error = None
        # Legacy QC dictionaries keep their two-bin calibration. Native v3
        # profiles resolve each base using all five homopolymer contexts.
        p3 = None
        if profile is not None and not isinstance(profile, dict):
            p3 = as_v3(profile)
            self._called_error = np.asarray(p3.p_sub) + np.asarray(p3.p_ins_open)
        if self.qc_params.use_adaptive_qc_thresholds:
            if isinstance(profile, dict):
                p3 = as_v3(from_qc_profile_v1(profile))
            values = derive_qc_thresholds(self.geometry, p3, self.qc_params)
            del values["adaptive"]
            self.qc_params = replace(self.qc_params, **values)
        rows = [c.fragments for c in refs.constructs]
        self.ends = [sorted({row[i] for row in rows}) for i in (0, -1)]
        lengths = [c.split_coords[-1][1] - c.split_coords[0][0] for c in refs.constructs]
        self.short, self.long = min(lengths), max(lengths)
        self.unit = median(len(f) for row in rows for f in row)
        self.last = len(rows[0]) - 1
        shortest = min(len(f) for row in rows for f in row)
        self.k = min(shortest, max(3, shortest // 2), 12)
        self.index = {}
        for row in rows:
            for slot, frag in enumerate(row):
                for i in range(len(frag) - self.k + 1):
                    word = frag[i:i + self.k]
                    if b"N" not in word and self.index.setdefault(word, slot) != slot:
                        self.index[word] = -1

    def _structure(self, seq):
        k = self.k
        start = [-3 * k] * (self.last + 1)
        calls = []
        for i in range(len(seq) - k + 1):
            slot = self.index.get(seq[i:i + k], -1)
            if 0 < slot < self.last:
                if i - start[slot] > 2 * k:
                    start[slot] = i
                elif i - start[slot] >= max(1, k // 2):
                    if not calls or calls[-1] != slot:
                        calls.append(slot)
        chain, prefix = [], []
        for slot in calls:
            _advance(chain, slot)
            prefix.append(len(chain))
        suffix = []
        repeated = False
        for i in range(len(calls) - 1, 0, -1):
            _advance(suffix, -calls[i])
            before, after = prefix[i - 1], len(suffix)
            if min(before, after) >= 3 and before + after >= self.last + 2:
                repeated = True
                break
        lo, left, amb_l = _endpoint(self.ends[0], seq, 0, self.qc_params.endpoint_max_cost)
        hi, right, amb_r = _endpoint(self.ends[1], seq, 1, self.qc_params.endpoint_max_cost)
        strength = len(chain) + left + right
        repeated = repeated or (amb_l and amb_r and len(chain) >= 4)
        return strength, len(chain), lo, hi, left, right, repeated, calls

    def inspect(self, read):
        qp = self.qc_params
        seq, qual = read.sequence, read.quality
        n = len(seq)
        out = dict.fromkeys(QC_FIELDS)
        out.update(route="excluded", reason="no_panel_support", strand="", quality_alert=False, global_poor=False,
                   suspected_loss=False, allow_location=False, n_count=seq.count(b"N"), read_length=n)
        p = None
        if n and isinstance(qual, bytes) and len(qual) == n and min(qual) >= 33 and max(qual) <= 126:
            if self._called_error is None:
                p = error_probs(seq, qual, self.profile)
            else:
                p = self._called_error[hp_len_bins(seq), np.frombuffer(qual, dtype=np.uint8) - 33]
            out["raw_q"] = _q(p)
            phred = _PHRED_ERROR[np.frombuffer(qual, dtype=np.uint8) - 33]
            out["raw_phred_q"] = _q(phred)
            # Use the whole read until both endpoints permit a core-specific assessment.
            if self.unit * np.mean(p, dtype=float) >= qp.expected_errors_per_frag_alert - 1e-6:
                out.update(global_poor=True, quality_alert=True)
        if not n or out["n_count"] == n:
            out["reason"] = "empty_or_ambiguous_sequence"
            return out
        views = [self._structure(seq), self._structure(revcomp(seq))]
        direction = int(views[1][0] > views[0][0])
        score, supported, lo, hi, left, right, repeated, calls = views[direction]
        other = views[1 - direction]
        if repeated or other[6]:
            out["reason"] = "repeated_panel_structure"
            return out
        if score < 3:
            return out
        if score - other[0] <= 2 or (supported >= 9 and other[1] >= 9):
            out["reason"] = "strand_conflict"
            return out
        out.update(strand="-" if direction else "+", lo=lo, hi=hi)
        if lo is not None and hi is not None:
            if hi <= lo:
                out.update(lo=None, hi=None, reason="reversed_end_order")
                return out
            core = (revcomp(seq) if direction else seq)[lo:hi]
            if p is not None:
                _quality(out, (p[::-1] if direction else p)[lo:hi], self.unit, qp)
                out["core_phred_q"] = _q((phred[::-1] if direction else phred)[lo:hi])
            span = hi - lo
            out["suspected_loss"] = span < self.short - max(3, self.unit * 0.5)
            if span > self.long + max(self.unit * 2, self.long * 0.3):
                out["reason"] = "excessive_core_span"
                return out
            if core.count(b"N") > span * qp.max_n_exclude_frac:
                out["reason"] = "ambiguous_core"
                return out
            if supported < 2 and not out["suspected_loss"]:
                return out
        else:
            available = (hi if hi is not None else n) - (lo if lo is not None else 0)
            far_left = left or any(s <= 2 for s in calls)
            far_right = right or any(s >= self.last - 2 for s in calls)
            if available < qp.min_truncation_frac * self.short and not (far_left and far_right):
                out["reason"] = "severe_terminal_truncation"
                return out
            if n > 2 * self.long:
                out["reason"] = "excessive_unbounded_length"
                return out
            if out["n_count"] > n * qp.max_n_exclude_frac:
                out["reason"] = "ambiguous_unbounded_sequence"
                return out
            if supported < 2:
                return out
        if p is None:
            out["reason"] = "quality_unavailable"
        elif lo is None or hi is None:
            out.update(route="rescue", reason="uncertain_panel_end")
        elif out["global_poor"]:
            out.update(route="rescue", reason="globally_poor_core")
        elif b"NNNNN" in core or core.count(b"N") > span * qp.max_n_core_frac:
            out.update(route="rescue", reason="ambiguous_core_bases")
        elif out["quality_alert"]:
            out.update(route="rescue", reason="local_quality_dropout",
                       allow_location=supported >= qp.min_location_supported_slots)
        elif out["suspected_loss"]:
            out.update(route="loss", reason="short_anchored_core",
                       allow_location=supported >= qp.min_location_supported_slots)
        elif supported < qp.min_location_supported_slots:
            out.update(route="rescue", reason="sparse_internal_support")
        else:
            out.update(route="standard", reason="ordered_panel_structure", allow_location=True)
        return out
