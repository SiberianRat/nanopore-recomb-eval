"""Control calibration, length adjustment of edit distributions and design risk."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import combinations
import json
import math
from multiprocessing import Pool
import os
from contextlib import suppress
from tempfile import NamedTemporaryFile

import numpy as np

from . import audit
from .io_preprocess import kmers, reverse_read
from .reference import polish, seed_groups


READ_Q_STRATA = (16.0, 18.0, 20.0)
MAX_EDIT_FRACTION = 0.15


def q_stratum_index(q_mean: float) -> int:
    return int(np.searchsorted(READ_Q_STRATA, q_mean, side="right"))


def smooth_pmf(pmf):
    p = np.asarray(pmf, dtype=float).reshape(-1)
    if not len(p):
        return p
    kernel = np.convolve(p, np.full(5, 0.2), mode="same")
    # NumPy centers "same" on the longer input, including for PMFs shorter than five bins.
    start = (len(kernel) - len(p) + 1) // 2
    kernel = kernel[start : start + len(p)]
    bins = np.arange(len(p))
    smoothed = np.where((bins >= 30) | (p == 0), 0.5 * (p + kernel), p)
    smoothed += 1e-6 * np.exp(-bins / 35.0)
    return smoothed / smoothed.sum()


def poisson(mean, last):
    if mean == 0:
        result = np.zeros(last + 1)
        result[0] = 1
        return result
    return np.array(
        [math.exp(k * math.log(mean) - mean - math.lgamma(k + 1)) for k in range(last + 1)]
    )


def adjust_pmf(pmf, factor):
    p = np.asarray(pmf, dtype=float)
    if factor == 1:
        return p
    if factor < 1:
        result = np.zeros(len(p))
        for k in np.flatnonzero(p):
            # Log binomial coefficients avoid overflow for long amplicons.
            for j in range(k + 1):
                log_prob = (
                    math.lgamma(k + 1)
                    - math.lgamma(j + 1)
                    - math.lgamma(k - j + 1)
                    + j * math.log(factor)
                    + (k - j) * math.log1p(-factor)
                )
                result[j] += p[k] * math.exp(log_prob)
    else:
        extra = (factor - 1) * np.dot(p, np.arange(len(p)))
        result = np.convolve(p, poisson(extra, math.ceil(extra + 12 * math.sqrt(extra + 1) + 12)))
    return result / result.sum()


@dataclass(frozen=True)
class ErrorModel:
    source: str
    sub_rate: float
    ins_rate: float
    del_rate: float
    total_error_rate: float
    homopolymer_indel_rate: float
    non_homopolymer_indel_rate: float
    q_bin_emp_sub: tuple[float, ...]
    q_bin_emp_total: tuple[float, ...]
    control_ref_len: int = 0
    control_error_pmf: tuple[float, ...] = ()
    control_bg_chimera_rate: float = 0.0
    q_bin_edges: tuple[int, ...] = (10, 15, 20, 25, 30)
    control_reads_used: int = 0
    control_reads_screened: int = 0
    control_error_pmf_by_q: tuple[tuple[float, ...], ...] = ()

    def scale(self, factor):
        if factor <= 0:
            raise ValueError("Error scale must be positive")

        def scalar(x):
            return max(1e-5, min(0.45, x * factor))

        rates = {
            key: scalar(getattr(self, key))
            for key in (
                "sub_rate",
                "ins_rate",
                "del_rate",
                "total_error_rate",
                "homopolymer_indel_rate",
                "non_homopolymer_indel_rate",
            )
        }
        return replace(
            self,
            **rates,
            q_bin_emp_sub=tuple(map(scalar, self.q_bin_emp_sub)),
            q_bin_emp_total=tuple(map(scalar, self.q_bin_emp_total)),
            control_error_pmf=tuple(adjust_pmf(self.control_error_pmf, factor))
            if self.control_error_pmf
            else (),
            control_error_pmf_by_q=tuple(
                tuple(adjust_pmf(pmf, factor)) if pmf else () for pmf in self.control_error_pmf_by_q
            ),
        )

    def pmf(self, length, q_stratum=None, max_k=None):
        base_pmf = self.control_error_pmf
        if q_stratum is not None and 0 <= q_stratum < len(self.control_error_pmf_by_q):
            base_pmf = self.control_error_pmf_by_q[q_stratum] or base_pmf
        if base_pmf:
            pmf = adjust_pmf(base_pmf, length / self.control_ref_len)
            # Preserve the moments exposed by the legacy length-only API.
            if q_stratum is None and max_k is None:
                return pmf
            if max_k is not None and max_k >= len(pmf):
                pmf = np.pad(pmf, (0, max_k + 1 - len(pmf)))
            return smooth_pmf(pmf)
        # With a nominal rate and no control, identical per-site error
        # probabilities give the binomial special case of a Poisson-binomial.
        p = self.total_error_rate
        mean = p * length
        last = min(length, math.ceil(mean + 12 * math.sqrt(mean + 1) + 12))
        pmf = np.array(
            [
                math.exp(
                    math.lgamma(length + 1)
                    - math.lgamma(k + 1)
                    - math.lgamma(length - k + 1)
                    + k * math.log(p)
                    + (length - k) * math.log1p(-p)
                )
                for k in range(last + 1)
            ]
        )
        return pmf / pmf.sum()


def save_error_model(model: ErrorModel, path):
    directory = os.path.dirname(os.path.abspath(path))
    payload = json.dumps(asdict(model), indent=2, allow_nan=False) + "\n"
    os.makedirs(directory, exist_ok=True)
    handle = NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False)
    temp_path = handle.name
    try:
        with handle:
            handle.write(payload)
        os.replace(temp_path, path)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temp_path)


def load_error_model(path) -> ErrorModel:
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    for field in ("q_bin_emp_sub", "q_bin_emp_total", "q_bin_edges", "control_error_pmf"):
        if field in data:
            data[field] = tuple(data[field])
    if "control_error_pmf_by_q" in data:
        data["control_error_pmf_by_q"] = tuple(tuple(pmf) for pmf in data["control_error_pmf_by_q"])
    return ErrorModel(**data)


def default_error_model(nominal_error_rate=10**-1.7):
    e = nominal_error_rate
    if not 0 < e < 0.45:
        raise ValueError("nominal-error-rate must be between 0 and 0.45")
    curve = np.array([2.8, 1.65, 0.85, 0.44, 0.19, 0.07])
    curve = np.minimum(curve / curve.mean() * e, 0.45)
    return ErrorModel(
        "parametric_default",
        0.42 * e,
        0.22 * e,
        0.36 * e,
        e,
        0.58 * e * 1.6 / 1.3,
        0.58 * e / 1.3,
        tuple(0.42 * curve),
        tuple(curve),
    )


def _control_chunk(task):
    ref, reads = task
    errs, hist = Counter(), Counter()
    hist_by_q = [Counter() for _ in range(len(READ_Q_STRATA) + 1)]
    qtable = np.zeros((6, 5), dtype=np.int64)
    ref_codes = audit.base_codes(ref)
    hp = audit.homopolymer_positions(ref)
    for read in reads:
        aln = audit.align_read(ref, read)
        mapping = audit.query_mapping(aln, len(ref))
        deleted = mapping < 0
        query = audit.base_codes(read.sequence)[mapping]
        paired = ~deleted & (query < 4)
        mask = ref_codes < 4
        mismatch = paired & (query != ref_codes)
        inserted = np.zeros(len(ref), dtype=int)
        for a, c, d in aln.insertions:
            inserted[max(0, a - 1)] += d - c
        # Count ambiguous calls consistently with the sample edit histogram.
        # Empirical Q calibration below uses canonical paired bases only.
        e = int(np.count_nonzero(~deleted & (query != ref_codes)) + deleted.sum() + inserted.sum())
        if e > MAX_EDIT_FRACTION * len(ref):
            continue
        hist[e] += 1
        hist_by_q[q_stratum_index(read.q_mean)][e] += 1
        errs.update(audit.error_counts(mask, hp, paired, mismatch, deleted, inserted))
        qtable += audit.quality_calibration(
            read.quality, mapping, mask, paired, mismatch, deleted, inserted
        )
    return errs, hist, hist_by_q, qtable


def calibrate_from_control(control_reads, control_ref=None, workers=8):
    reads = list(control_reads)
    if not reads:
        raise ValueError("No full-length control reads")
    if control_ref is None:
        groups = seed_groups(sorted(reads, key=lambda r: -r.q_mean)[:6000])
        control_ref = polish(groups[0], 500)
    words = kmers(control_ref)
    indices = np.random.default_rng(42).choice(len(reads), min(10000, len(reads)), replace=False)
    chosen = []
    for i in indices:
        read = reads[i]
        rev = reverse_read(read)
        chosen.append(
            rev if len(kmers(rev.sequence) & words) > len(kmers(read.sequence) & words) else read
        )
    tasks = [(control_ref, batch) for batch in audit.chunks(chosen, 64)]
    if workers > 1 and len(tasks) > 1:
        with Pool(min(workers, len(tasks))) as pool:
            results = pool.map(_control_chunk, tasks)
    else:
        results = map(_control_chunk, tasks)
    errors, hist = Counter(), Counter()
    hist_by_q = [Counter() for _ in range(len(READ_Q_STRATA) + 1)]
    table = np.zeros((6, 5), dtype=np.int64)
    for counts, h, by_q, t in results:
        errors.update(counts)
        hist.update(h)
        for subtotal, stratum_hist in zip(hist_by_q, by_q):
            subtotal.update(stratum_hist)
        table += t
    n = sum(hist.values())
    if not n or not errors["opportunities"]:
        raise ValueError("Control has no usable alignments within 15% divergence")
    pmf = tuple(hist[k] / n for k in range(max(hist) + 1))
    pmfs_by_q = []
    for stratum_hist in hist_by_q:
        total = sum(stratum_hist.values())
        pmfs_by_q.append(
            tuple(stratum_hist[k] / total for k in range(len(pmf))) if total >= 100 else ()
        )
    s, i, d = (
        errors[key] / errors["opportunities"]
        for key in ("substitutions", "inserted_bases", "deleted_bases")
    )
    context_rates = [
        errors[prefix + "_indels"] / max(1, errors[prefix + "_opportunities"])
        for prefix in ("homopolymer", "non_homopolymer")
    ]
    # Background proxy requires a recurrent, divergent minor sequence family.
    # A lone noisy control read does not demonstrate background recombination.
    background_reads = chosen[:5000]
    groups = seed_groups(background_reads)
    minor = sum(
        len(g)
        for g in groups[1:]
        if len(g) >= 15 and audit.edit_distance(polish(g), control_ref) > 0.03 * len(control_ref)
    )
    return ErrorModel(
        "control",
        s,
        i,
        d,
        s + i + d,
        *context_rates,
        tuple((table[:, 2] + 0.5) / (table[:, 0] + 100)),
        tuple((table[:, 3] + 0.5) / (table[:, 0] + 100)),
        len(control_ref),
        pmf,
        minor / len(background_reads),
        control_reads_used=n,
        control_reads_screened=len(chosen),
        control_error_pmf_by_q=tuple(pmfs_by_q),
    )


@lru_cache(maxsize=8192)
def _confusion(distance, p):
    if p == 0:
        return 0.0
    logs = [
        math.lgamma(distance + 1)
        - math.lgamma(k + 1)
        - math.lgamma(distance - k + 1)
        + k * math.log(p / 3)
        + (distance - k) * math.log1p(-p)
        for k in range((distance + 1) // 2, distance + 1)
    ]
    return min(1.0, sum(math.exp(x) for x in logs) + (p if distance <= 2 else 0.0))


def analyze_design_identifiability(ref_set, error_model):
    constructs = ref_set.constructs
    pairs = list(combinations(range(len(constructs)), 2))
    separated = np.zeros(len(pairs), dtype=bool)
    risky = np.zeros(len(pairs), dtype=bool)
    rows, flags = [], []
    for slot, fragments in enumerate(ref_set.slot_unique_fragments):
        idx = ref_set.construct_slot_frag_idx[:, slot]
        distances = {
            (u, v): audit.edit_distance(a.seq, b.seq)
            for (u, a), (v, b) in combinations(enumerate(fragments), 2)
        }
        counts = Counter()
        worst = 0.0
        for k, (i, j) in enumerate(pairs):
            d = distances.get(tuple(sorted((idx[i], idx[j]))), 0)
            label = (
                "IDENTICAL"
                if not d
                else "HIGH_RISK"
                if d <= 2
                else "MODERATE"
                if d <= 5
                else "WELL_SEPARATED"
            )
            counts[label] += 1
            p = _confusion(d, error_model.total_error_rate) if d else 0.5
            if d:
                worst = max(worst, p)
            separated[k] |= d >= 3
            risky[k] |= 0 < d < 3
            if d <= 2:
                flags.append(
                    dict(
                        slot=slot + 1,
                        left=constructs[i].construct_id,
                        right=constructs[j].construct_id,
                        distance=d,
                        risk=label,
                        confusion=p,
                    )
                )
        rows.append(
            dict(
                slot=slot + 1,
                shared_pairs=counts["IDENTICAL"],
                high_risk_pairs=counts["HIGH_RISK"],
                moderate_pairs=counts["MODERATE"],
                well_separated_pairs=counts["WELL_SEPARATED"],
                max_differing_pair_confusion=worst,
            )
        )
    return dict(
        slots=rows,
        high_risk_pairs=flags,
        identifiability_score=float(np.mean(separated & ~risky)) if pairs else None,
    )
