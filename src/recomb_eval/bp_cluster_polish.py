"""Topology-preserving conservative read clustering and Bayesian quality-aware consensus polishing."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
import gzip
import heapq
import json
import math
from pathlib import Path
from statistics import NormalDist, median
from typing import Any
from zlib import crc32

import numpy as np

from . import audit
from . import bp_cut_hmm as hmm
from . import bp_fusion_v2 as fv2
from . import bp_lattice
from . import bp_walk_cli as old
from . import bp_walk_points as pts
from .adaptive_thresholds import (
    derive_cluster_len_tol, derive_local_llr_threshold, panel_mean_pair_mismatch, project_core_insert,
)
from .error_profile import ErrorProfileV2, ErrorProfileV3, as_v3, hp_len_bins, load_error_profile
from .io_preprocess import FastqRead, iter_fastq
from .params import LEGACY_V041, load_json, resolve_params
from .reference import load_design_manifest


_BASES = (ord("A"), ord("C"), ord("G"), ord("T"))
_BASE_TO_IDX = {ord("A"): 0, ord("C"): 1, ord("G"): 2, ord("T"): 3}


@dataclass(frozen=True)
class MemberAlignment:
    read_id: str
    strand: str
    cigar: str
    edit_distance: int
    seq: bytes
    qual: bytes


@dataclass(frozen=True)
class ClusterRecord:
    cluster_id: str
    topology_sig: tuple[str, ...]
    strand: str | None
    cluster_size: int
    is_consensus: bool
    consensus_seq: bytes
    consensus_qual: bytes
    member_ids: tuple[str, ...]
    member_alignments: tuple[MemberAlignment, ...]
    mean_raw_error: float
    mean_consensus_error: float
    split_vetoes: int
    core_span: tuple[int, int] | None = None
    truncation_5p: int = 0
    truncation_3p: int = 0


def _read_id_str(r) -> str:
    return r.read_id.decode("utf-8") if isinstance(r.read_id, bytes) else str(r.read_id)


def _oriented_kmers(seq: bytes, k: int = LEGACY_V041.clustering.kmer_k) -> set[bytes]:
    if len(seq) < k:
        return set()
    return {seq[i:i + k] for i in range(len(seq) - k + 1)}


def _minimizers(seq: bytes, k: int = 7, w: int = 10) -> set[bytes]:
    """Window minima on an already oriented read. Each k-mer enters and leaves once."""
    if k < 1 or w < 1:
        raise ValueError("k and w must be positive")
    count = len(seq) - k + 1
    if count < w:
        return _oriented_kmers(seq, k)
    minima = set()
    window = deque()
    for i in range(count):
        word = seq[i:i + k]
        key = (crc32(word), word)
        if window and window[0][0] <= i - w:
            window.popleft()
        while window and window[-1][1] >= key:
            window.pop()
        window.append((i, key))
        if i >= w - 1:
            minima.add(window[0][1][1])
    return minima


def _alignment_to_cigar_and_ed(aligned: audit.ReadAlignment, ref_seq: bytes, qry_seq: bytes) -> tuple[str, int]:
    """Convert ReadAlignment into canonical CIGAR (M/I/D) and exact edit distance."""
    blocks = aligned.blocks
    ins = aligned.insertions
    dels = aligned.deletions
    nb, ni, nd = len(blocks), len(ins), len(dels)
    bi = ii = di = 0
    cur_r = cur_q = 0
    ops: list[tuple[str, int]] = []
    ed = 0

    while bi < nb or ii < ni or di < nd:
        progressed = False
        if ii < ni and ins[ii][0] == cur_r and ins[ii][1] == cur_q:
            ln = ins[ii][2] - ins[ii][1]
            ops.append(("I", ln))
            ed += ln
            cur_q = ins[ii][2]
            ii += 1
            progressed = True
        elif di < nd and dels[di][0] == cur_r:
            ln = dels[di][1] - dels[di][0]
            ops.append(("D", ln))
            ed += ln
            cur_r = dels[di][1]
            di += 1
            progressed = True
        elif bi < nb and blocks[bi][0] == cur_r and blocks[bi][2] == cur_q:
            rs, re_, qs, qe = blocks[bi]
            ln = re_ - rs
            if ln > 0:
                ops.append(("M", ln))
                if ref_seq[rs:re_] != qry_seq[qs:qe]:
                    ed += sum(a != b for a, b in zip(ref_seq[rs:re_], qry_seq[qs:qe]))
                cur_r = re_
                cur_q = qe
            bi += 1
            progressed = True
        if not progressed:
            raise ValueError("Inconsistent alignment block/gap coordinates")

    if cur_r != len(ref_seq) or cur_q != len(qry_seq):
        raise ValueError(f"CIGAR coverage mismatch: ref {cur_r}/{len(ref_seq)}, qry {cur_q}/{len(qry_seq)}")

    # Coalesce adjacent identical ops
    merged: list[str] = []
    prev_op = None
    prev_len = 0
    for op, ln in ops:
        if ln <= 0:
            continue
        if op == prev_op:
            prev_len += ln
        else:
            if prev_op is not None:
                merged.append(f"{prev_len}{prev_op}")
            prev_op = op
            prev_len = ln
    if prev_op is not None:
        merged.append(f"{prev_len}{prev_op}")
    return "".join(merged), ed


@lru_cache(maxsize=1)
def _phred_prior() -> ErrorProfileV3:
    # The pipeline itself imports this module.
    from .bp_pipeline_v3 import default_phred_profile_v3
    return default_phred_profile_v3()


def _overridden(cp, *fields):
    return any(getattr(cp, key) != getattr(LEGACY_V041.clustering, key) for key in fields)


def _max_local_llr(scores):
    best = running = 0.0
    for score in scores:
        running = max(0.0, running + score)
        best = max(best, running)
    return best


_PHRED_ERRORS = tuple(min(.45, max(1e-5, e)) for e in old._ERROR)


def _passes_local_llr(seed_seq, seed_qual, qry_seq, qry_qual, aligned, cp, prof3, h1_mm, bp_window):
    """Score internal alignment columns on the seed axis. Terminal gaps are unobserved."""
    n_ref = len(seed_seq)
    scores = [0.0] * n_ref
    exp_ed = var_ed = 0.0
    obs_ed = 0
    for rs, re_, qs, qe in aligned.blocks:
        for rp, qp in zip(range(rs, re_), range(qs, qe)):
            es, eq = _PHRED_ERRORS[seed_qual[rp]], _PHRED_ERRORS[qry_qual[qp]]
            p0 = min(.74, es * (1 - eq) + eq * (1 - es) + (2 / 3) * es * eq)
            p1 = min(.74, max(1e-4, h1_mm * (1 - p0) + (1 - h1_mm) * (p0 / 3)))
            diff = seed_seq[rp] != qry_seq[qp]
            scores[rp] = math.log(p1 / p0 if diff else (1 - p1) / (1 - p0))
            exp_ed += p0
            var_ed += p0 * (1 - p0)
            obs_ed += diff

    def gap_llr(length, p_open, p_ext):
        # Log space also handles long structural changes without underflow.
        log_h0 = math.log(max(1e-12, p_open * p_ext ** (length - 1)))
        return math.log(max(.05, .25 * h1_mm)) + (length - 1) * math.log(.65) - log_h0

    hp5 = hp_len_bins(seed_seq)
    for pos, qs, qe in aligned.insertions:
        if not 0 < pos < n_ref:
            continue
        hp = int(max(hp5[pos - 1], hp5[pos]))
        q = min(93, max(0, int(median(qry_qual[qs:qe])) - 33))
        po = max(1e-5, prof3.p_ins_open[hp][q])
        pe = prof3.p_ins_ext[hp]
        scores[pos] += max(0.0, gap_llr(qe - qs, po, pe))
        obs_ed += qe - qs
        exp_ed += po / (1 - pe)  # geometric run length times opening probability
    for rs, re_ in aligned.deletions:
        if rs == 0 or re_ == n_ref:
            continue
        hp = int(max(hp5[rs - 1:re_]))
        po, pe = prof3.p_del_open[hp], prof3.p_del_ext[hp]
        scores[rs] += gap_llr(re_ - rs, po, pe)
        obs_ed += re_ - rs
        exp_ed += po / (1 - pe)

    r_ind = prof3.r_indel_global
    mu = exp_ed + r_ind * n_ref
    sd = math.sqrt(max(1.0, var_ed + r_ind * n_ref * (1 - r_ind)))
    z = -NormalDist().inv_cdf(cp.merge_alpha_ed / 2)
    if obs_ed > mu + z * sd + 2:
        return False
    if _max_local_llr(scores) > derive_local_llr_threshold(n_ref, cp.merge_alpha_local):
        return False
    if bp_window is not None:
        lo, hi = bp_window
        if max(0, lo) < min(n_ref, hi):
            local = _max_local_llr(scores[max(0, lo):min(n_ref, hi)])
            if local > derive_local_llr_threshold(max(20, hi - lo), cp.merge_alpha_local):
                return False
    return True


def _uses_local_guard(cp, high_q_floor, window_len, max_window_hq_diffs, min_hq_indel_block):
    overrides = (high_q_floor, window_len, max_window_hq_diffs, min_hq_indel_block)
    return (cp.use_local_llr_guard and all(v is None for v in overrides)
            and not _overridden(cp, "high_q_floor", "window_len", "max_window_hq_diffs", "min_hq_indel_block"))


def _passes_anti_merge_guard(
    seed_seq: bytes,
    seed_qual: bytes,
    qry_seq: bytes,
    qry_qual: bytes,
    *,
    aligned: audit.ReadAlignment | None = None,
    params=None,
    high_q_floor: int | None = None,
    window_len: int | None = None,
    max_window_hq_diffs: int | None = None,
    min_hq_indel_block: int | None = None,
    profile: ErrorProfileV2 | ErrorProfileV3 | None = None,
    pair_mismatch_rate: float | None = None,
    bp_window: tuple[int, int] | None = None,
) -> tuple[bool, audit.ReadAlignment | None]:
    """Use the local likelihood guard unless legacy thresholds were requested."""
    cp = resolve_params(params).clustering
    if aligned is None:
        aligned = audit.align_read(seed_seq, FastqRead("_qry", qry_seq, qry_qual, 0))
    if seed_seq == qry_seq:
        return True, aligned
    n_ref = len(seed_seq)
    if n_ref == 0:
        return len(qry_seq) == 0, aligned

    if _uses_local_guard(cp, high_q_floor, window_len, max_window_hq_diffs, min_hq_indel_block):
        prof3 = as_v3(profile) if profile is not None else _phred_prior()
        h1_mm = float(pair_mismatch_rate) if pair_mismatch_rate is not None else .25
        return _passes_local_llr(seed_seq, seed_qual, qry_seq, qry_qual, aligned, cp,
                                 prof3, h1_mm, bp_window), aligned

    high_q_floor = cp.high_q_floor if high_q_floor is None else high_q_floor
    window_len = cp.window_len if window_len is None else window_len
    max_window_hq_diffs = cp.max_window_hq_diffs if max_window_hq_diffs is None else max_window_hq_diffs
    min_hq_indel_block = cp.min_hq_indel_block if min_hq_indel_block is None else min_hq_indel_block
    err_s = sum(old._ERROR[q] for q in seed_qual) / len(seed_qual)
    err_q = sum(old._ERROR[q] for q in qry_qual) / len(qry_qual)
    max_rate = min(cp.max_edit_rate, cp.edit_error_mult * (err_s + err_q) + cp.edit_rate_floor)

    # Track global edits and high-Q substitutions / multi-bp indels along seed coordinates.
    hq_diff = np.zeros(n_ref + 1, dtype=np.int64)
    total_ed = 0
    for rs, re_, qs, qe in aligned.blocks:
        for k in range(re_ - rs):
            rp, qp = rs + k, qs + k
            if seed_seq[rp] != qry_seq[qp]:
                total_ed += 1
                if seed_qual[rp] >= high_q_floor and qry_qual[qp] >= high_q_floor:
                    hq_diff[rp] += 1

    for pos, qs, qe in aligned.insertions:
        ln = qe - qs
        total_ed += ln
        q_ok = min(qry_qual[qs:qe]) >= high_q_floor
        s_flank = (
            (pos > 0 and seed_qual[pos - 1] >= high_q_floor)
            or (pos < n_ref and seed_qual[pos] >= high_q_floor)
        )
        if q_ok and s_flank:
            if ln >= min_hq_indel_block:
                return False, aligned
            if ln >= 2:
                hq_diff[min(n_ref, pos)] += 1

    for rs, re_ in aligned.deletions:
        ln = re_ - rs
        total_ed += ln
        s_ok = min(seed_qual[rs:re_]) >= high_q_floor
        if s_ok:
            if ln >= min_hq_indel_block:
                return False, aligned
            if ln >= 2:
                hq_diff[rs] += 1

    if (total_ed / n_ref) > max_rate:
        return False, aligned

    if n_ref <= window_len:
        if int(np.sum(hq_diff)) >= max_window_hq_diffs:
            return False, aligned
    else:
        csum = np.concatenate(([0], np.cumsum(hq_diff)))
        win_max = int(np.max(csum[window_len:] - csum[:-window_len]))
        if win_max >= max_window_hq_diffs:
            return False, aligned

    return True, aligned


def _binomial_tail(n, k, p):
    """Exact upper tail in log space, without subtracting a near-unit CDF."""
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.log(math.comb(n, i)) + i * lp + (n - i) * lq for i in range(k, n + 1)]
    peak = max(terms)
    return math.exp(peak + math.log(math.fsum(math.exp(t - peak) for t in terms)))


def _split_improves_bic(phased, calls, errors, n_members, n_minor):
    """Compare a major-only model with a mixture over whole read haplotypes."""
    frac = n_minor / n_members
    majority = {c: Counter(calls[c].values()).most_common(1)[0][0] for c, _, _ in phased}
    gain = 0.0
    n_obs = 0
    for idx in range(n_members):
        ll_a, ll_b = math.log1p(-frac), math.log(frac)
        ll_one = 0.0
        for col, a, b in phased:
            base = calls[col].get(idx)
            if base is None:
                continue
            n_obs += 1
            e = errors[col]
            match, miss = math.log1p(-e), math.log(e / 3)
            ll_a += match if base == a else miss
            ll_b += match if base == b else miss
            # Phasing can flip which allele is the column majority.
            ll_one += match if base == majority[col] else miss
        gain += max(ll_a, ll_b) + math.log1p(math.exp(-abs(ll_a - ll_b))) - ll_one
    # One additional allele per column and one mixing fraction.
    return 2 * gain > (len(phased) + 1) * math.log(n_obs)


def _maybe_split_bimodal(
    members: list[dict[str, Any]],
    *,
    ref_seq: bytes | None = None,
    params=None,
    high_q_floor: int | None = None,
    window_len: int | None = None,
) -> list[list[dict[str, Any]]]:
    """Test for phased alternatives, preserving the old threshold mode on request."""
    cp = resolve_params(params).clustering
    legacy = (high_q_floor is not None or window_len is not None
              or _overridden(cp, "high_q_floor", "window_len", "bimodal_min_cov_frac",
                             "bimodal_min_minor_frac", "bimodal_min_top2_frac", "bimodal_min_concordance"))
    if high_q_floor is None:
        high_q_floor = cp.high_q_floor if legacy else 33 + 12
    window_len = cp.window_len if window_len is None else window_len
    if len(members) < 4:
        return [members]

    if ref_seq is None:
        ref_seq = _poa_consensus(members, params=params)
    n_ref = len(ref_seq)
    if n_ref == 0:
        return [members]

    # Collect high-Q bases per reference column (masking +-1 bp around internal indels)
    # and include short deletions (1-2 bp) so deletion-encoded haplotype splits remain visible.
    col_calls: list[dict[int, int]] = [{} for _ in range(n_ref)]
    errors = [0.0] * n_ref
    for m_idx, m in enumerate(members):
        m_seq, m_qual = m["seq"], m["qual"]
        aligned = audit.align_read(ref_seq, FastqRead("_m", m_seq, m_qual, 0))
        q_pos_map: dict[int, int] = {}
        for rs, re_, qs, qe in aligned.blocks:
            for k in range(re_ - rs):
                rp, qp = rs + k, qs + k
                if legacy:
                    q_pos_map[rp] = qp
                if (rs > 0 and rp < rs + 1) or (re_ < n_ref and rp >= re_ - 1):
                    continue
                if m_qual[qp] >= high_q_floor and m_seq[qp] in _BASES:
                    col_calls[rp][m_idx] = m_seq[qp]
                    errors[rp] += old._ERROR[m_qual[qp]]
        if not legacy:
            continue
        for rs, re_ in aligned.deletions:
            if 1 <= (re_ - rs) <= 2 and rs > 0 and re_ < n_ref:
                q_l = m_qual[q_pos_map[rs - 1]] if (rs - 1) in q_pos_map else 0
                q_r = m_qual[q_pos_map[re_]] if re_ in q_pos_map else 0
                if q_l >= high_q_floor and q_r >= high_q_floor:
                    for rp in range(rs, re_):
                        col_calls[rp][m_idx] = ord("-")

    min_cov = max(4, math.ceil(cp.bimodal_min_cov_frac * len(members))) if legacy else 4
    informative: list[tuple[int, int, int]] = []  # (col, major_base, minor_base)
    for col, calls in enumerate(col_calls):
        if len(calls) < min_cov:
            continue
        counts = Counter(calls.values()).most_common(2)
        if len(counts) < 2:
            continue
        (maj_b, maj_c), (min_b, min_c) = counts
        if min_c < 2:
            continue
        if legacy:
            if (min_c / len(calls) < cp.bimodal_min_minor_frac
                    or maj_c + min_c < cp.bimodal_min_top2_frac * len(calls)):
                continue
        else:
            errors[col] = min(.25, max(1e-4, errors[col] / len(calls)))
            if _binomial_tail(len(calls), min_c, errors[col] / 3) >= cp.bimodal_alpha_col / n_ref:
                continue
        informative.append((col, maj_b, min_b))

    if len(informative) < 2:
        return [members]

    # Only the legacy rule restricts phasing to nearby sites.
    for idx_a in range(len(informative) if legacy else 1):
        col_a = informative[idx_a][0]
        group_cols = [info for info in informative[idx_a:] if not legacy or info[0] - col_a <= window_len]
        if len(group_cols) < 2:
            continue

        c0, b0_a, b0_b = group_cols[0]
        set_a = {m_idx for m_idx, b in col_calls[c0].items() if b == b0_a}
        set_b = {m_idx for m_idx, b in col_calls[c0].items() if b == b0_b}
        phased_cols: list[tuple[int, int, int]] = [(c0, b0_a, b0_b)]
        for ck, bk_0, bk_1 in group_cols[1:]:
            ck_calls = col_calls[ck]
            m0 = {m_idx for m_idx, b in ck_calls.items() if b == bk_0}
            m1 = {m_idx for m_idx, b in ck_calls.items() if b == bk_1}
            direct = len(m0 & set_a) + len(m1 & set_b)
            flipped = len(m1 & set_a) + len(m0 & set_b)
            if direct >= flipped:
                phased_cols.append((ck, bk_0, bk_1))
            else:
                phased_cols.append((ck, bk_1, bk_0))

        grp_a: list[dict[str, Any]] = []
        grp_b: list[dict[str, Any]] = []
        a_hits = a_tot = 0
        b_hits = b_tot = 0
        for m_idx, m in enumerate(members):
            va = sum(1 for c, ba, _ in phased_cols if col_calls[c].get(m_idx) == ba)
            vb = sum(1 for c, _, bb in phased_cols if col_calls[c].get(m_idx) == bb)
            ans = sum(1 for c, _, _ in phased_cols if m_idx in col_calls[c])
            if vb > va:
                grp_b.append(m)
                b_hits += vb
                b_tot += ans
            else:
                grp_a.append(m)
                a_hits += va
                a_tot += ans

        if len(grp_a) >= 2 and len(grp_b) >= 2 and a_tot > 0 and b_tot > 0:
            if legacy:
                accept = min(a_hits / a_tot, b_hits / b_tot) >= cp.bimodal_min_concordance
            else:
                accept = _split_improves_bic(phased_cols, col_calls, errors, len(members), len(grp_b))
            if accept:
                return [grp_a, grp_b]
    return [members]


def _base_error_prob(q_byte: int, base: int, hp_bin: int, profile3: ErrorProfileV3 | None) -> float:
    q = max(0, min(93, q_byte - 33))
    if profile3 is not None:
        return max(1e-4, min(0.5, float(profile3.p_sub[hp_bin][q] + profile3.p_ins_open[hp_bin][q])))
    return max(1e-4, min(0.5, 10.0 ** (-q / 10.0)))


def _call_bayesian_column(
    obs: list[tuple[int, int, int]] | list[tuple[int, int, int, str | None]],
    profile3: ErrorProfileV3 | None,
    *,
    rho: float = 0.08,
    single_strand_q_cap: int = 28,
    strand_conflict_q_cap: int = 15,
) -> tuple[int, int]:
    """Return the MAP base and Phred+33 byte. Legacy triples have unknown strand."""
    ll = [0.0] * 4
    by_strand = {"+": [0.0] * 4, "-": [0.0] * 4}
    counts = Counter()
    bins = Counter()
    for item in obs:
        base, qb, hb = item[:3]
        idx = _BASE_TO_IDX.get(base)
        if idx is None:
            continue
        strand = item[3] if len(item) == 4 else None
        bins[hb] += 1
        e = _base_error_prob(qb, base, hb, profile3)
        # Drop the common log(e/3) term from all four hypotheses.
        evidence = math.log(3.0 * (1.0 - e) / e)
        ll[idx] += evidence
        if strand in by_strand:
            counts[strand] += 1
            by_strand[strand][idx] += evidence

    n = sum(bins.values())
    if not n:
        return ord("N"), 35
    hp = bins.most_common(1)[0][0]
    rho_eff = min(0.45, 2 * rho) if hp >= 3 else rho
    scale = 1.0 / (1.0 + max(0.0, rho_eff) * (n - 1))
    best = max(range(4), key=ll.__getitem__)
    z = sum(math.exp((v - ll[best]) * scale) for v in ll)
    p_err = max(1e-4, min(0.5, 1.0 - 1.0 / z))
    q_val = round(-10.0 * math.log10(p_err))
    if n >= 3:
        if counts["+"] >= 2 and counts["-"] >= 2:
            plus = max(range(4), key=by_strand["+"].__getitem__)
            minus = max(range(4), key=by_strand["-"].__getitem__)
            if plus != minus:
                q_val = min(q_val, strand_conflict_q_cap)
        elif n in (counts["+"], counts["-"]):
            q_val = min(q_val, single_strand_q_cap)
    return _BASES[best], 33 + q_val


def _read_weight(qual: bytes) -> float:
    return max(0.2, min(4.0, (sum(qual) / len(qual) - 33.0) / 10.0))


def _polish_one_pass(
    draft: bytes,
    members: list[dict[str, Any]],
    profile3: ErrorProfileV3 | None,
    *,
    params=None,
) -> tuple[bytes, bytes]:
    cp = resolve_params(params).clustering
    calibration = dict(rho=cp.consensus_overdisp_rho,
                       single_strand_q_cap=cp.consensus_single_strand_q_cap,
                       strand_conflict_q_cap=cp.consensus_strand_conflict_q_cap)
    n = len(draft)
    hp5_draft = hp_len_bins(draft) if profile3 is not None else None
    keep_prior = [1.0] * 5
    if profile3 is not None:
        # A missing base is weaker evidence for shortening when deletions
        # are more common than insertions. Temper the Q20 odds for close votes.
        for hp in range(2, 5):
            p_del = max(1e-9, profile3.p_del_open[hp])
            p_ins = max(1e-9, profile3.p_ins_open[hp][20])
            log_ratio = math.log(p_del / p_ins)
            keep_prior[hp] = max(0.85, min(1.18, math.exp(0.1 * log_ratio)))
    col_obs: list[list[tuple[int, int, int, str | None]]] = [[] for _ in range(n)]
    col_keep_w = np.zeros(n, dtype=float)
    col_del_w = np.zeros(n, dtype=float)
    ins_obs = defaultdict(list)
    total_w = 0.0

    for m in members:
        seq, qual, strand = m["seq"], m["qual"], m.get("strand")
        hp5 = hp_len_bins(seq)
        rw = _read_weight(qual)
        total_w += rw
        aligned = audit.align_read(draft, FastqRead("_p", seq, qual, 0))
        q_pos_map: dict[int, int] = {}
        for rs, re_, qs, qe in aligned.blocks:
            q_pos_map.update(zip(range(rs, re_), range(qs, qe)))

        # Left-align gaps within the preceding matching block. Move the paired
        # observations too, so a read cannot vote both keep and delete at a site.
        starts = {end: start for start, end, _, _ in aligned.blocks}
        for rs, re_ in aligned.deletions:
            start = starts.get(rs, rs)
            while rs > start and draft[rs - 1] == draft[re_ - 1] == seq[q_pos_map[rs - 1]]:
                rs -= 1
                re_ -= 1
                q_pos_map[re_] = q_pos_map.pop(rs)
            flank_errs = []
            for fp in (rs - 1, re_):
                if fp in q_pos_map:
                    qp = q_pos_map[fp]
                    flank_errs.append(_base_error_prob(qual[qp], seq[qp], int(hp5[qp]), profile3))
            e_flank = (sum(flank_errs) / len(flank_errs)) if flank_errs else 0.05
            col_del_w[rs:re_] += rw * max(0.05, 1.0 - 2.0 * e_flank)
        for pos, qs, qe in aligned.insertions:
            start = starts.get(pos, pos)
            while pos > start and draft[pos - 1] == seq[qs - 1] == seq[qe - 1]:
                pos -= 1
                qs -= 1
                qe -= 1
                q_pos_map[pos] = qe
            inserted = [(seq[i], qual[i], int(hp5[i]), strand) for i in range(qs, qe)]
            e_ins = sum(_base_error_prob(q, b, h, profile3) for b, q, h, _ in inserted) / len(inserted)
            ins_obs[pos].append((inserted, rw * max(0.05, 1.0 - 2.0 * e_ins)))
        for rp, qp in q_pos_map.items():
            hb = int(hp5[qp])
            col_obs[rp].append((seq[qp], qual[qp], hb, strand))
            e_b = _base_error_prob(qual[qp], seq[qp], hb, profile3)
            col_keep_w[rp] += rw * max(0.05, 1.0 - 2.0 * e_b)

    out_seq = bytearray()
    out_qual = bytearray()

    def maybe_emit_insertion(pos: int, pos_total_w: float):
        items = ins_obs.get(pos)
        if not items:
            return
        w_ins = sum(w for _, w in items)
        if w_ins * 2.0 <= pos_total_w:
            return
        len_w: dict[int, float] = defaultdict(float)
        for s_in, w in items:
            len_w[len(s_in)] += w
        modal_len = max(len_w, key=lambda ln: (len_w[ln], -ln))
        matching = [s_in for s_in, _ in items if len(s_in) == modal_len]
        for k in range(modal_len):
            col_c = [s_in[k] for s_in in matching]
            b_call, q_call = _call_bayesian_column(col_c, profile3, **calibration)
            out_seq.append(b_call)
            out_qual.append(q_call)

    for pos in range(n):
        pos_w = max(col_keep_w[pos] + col_del_w[pos], total_w * 0.85)
        maybe_emit_insertion(pos, pos_w)
        prior = keep_prior[hp5_draft[pos]] if hp5_draft is not None else 1.0
        if col_del_w[pos] > col_keep_w[pos] * prior:
            continue
        b_call, q_call = _call_bayesian_column(col_obs[pos], profile3, **calibration)
        out_seq.append(b_call)
        out_qual.append(q_call)
    maybe_emit_insertion(n, total_w * 0.9)

    if not out_seq:
        return draft, b"#" * n
    return bytes(out_seq), bytes(out_qual)


def _ranked_sample(members, limit):
    """Keep the modal-length, highest-quality backbone and represent both strands."""
    lengths = Counter(len(m["seq"]) for m in members)
    modal = max(lengths, key=lambda n: (lengths[n], -n))
    ranked = sorted(members, key=lambda m: (
        abs(len(m["seq"]) - modal), -sum(m["qual"]) / len(m["qual"]), m["id"],
    ))
    if len(ranked) <= limit:
        return ranked
    # Reserve half the slots for each known strand, then fill any unused
    # slots in rank order. Preserve the top read even with missing labels.
    chosen = {0}
    for strand in ("+", "-"):
        indices = [i for i, m in enumerate(ranked) if m.get("strand") == strand]
        chosen.update(indices[:limit // 2])
    if len(chosen) > limit:
        chosen.remove(max(chosen))
    for i in range(len(ranked)):
        if len(chosen) >= limit:
            break
        chosen.add(i)
    return [ranked[i] for i in sorted(chosen)]


class _POAGraph:
    """Columns are in topological order. Each holds parallel nodes keyed by base.

    Node 0 is the source. Incoming edge counts and terminal counts include
    skips over deleted columns, including leading and trailing deletions.
    """

    def __init__(self, backbone: bytes, weight: float):
        self.columns: list[dict[int, int]] = []
        self.bases = [0]
        self.preds: list[dict[int, float]] = [{}]
        self.ends: dict[int, float] = {}
        self.depth = 0.0
        self.length = len(backbone)
        self.positions = [0]
        self.paths = {}
        self.add(backbone, weight, [None] * len(backbone))

    def add(self, seq: bytes, weight: float, mapping: list[int | None] | None):
        """Merge aligned bases, adding new columns only for query insertions."""
        if mapping is not None:
            path = []
            expanded = []
            cursor = 0
            for i, (base, col) in enumerate(zip(seq, mapping)):
                if col is None:
                    column = {}
                    expanded.append(column)
                    if self.columns:
                        pos = self.positions[path[-1]] if path else 0
                    else:
                        pos = i + 1
                else:
                    expanded.extend(self.columns[cursor:col + 1])
                    cursor = col + 1
                    column = self.columns[col]
                    pos = self.positions[next(iter(column.values()))]
                if base not in column:
                    column[base] = len(self.bases)
                    self.bases.append(base)
                    self.positions.append(pos)
                    self.preds.append({})
                path.append(column[base])
            expanded.extend(self.columns[cursor:])
            self.columns = expanded
            self.paths[seq] = path

        prev = 0
        for v in self.paths[seq]:
            incoming = self.preds[v]
            incoming[prev] = incoming.get(prev, 0.0) + weight
            prev = v
        self.ends[prev] = self.ends.get(prev, 0.0) + weight
        self.depth += weight

    def heaviest(self) -> tuple[bytes, list[int]]:
        """Source-to-sink DP with support for both bases and transitions.

        Center node support by the weight skipping its column. Otherwise a
        rare insertion can only increase the path score, regardless of depth.
        """
        scores = [0.0] * len(self.bases)
        parent = [0] * len(self.bases)
        col_ids = [0] * len(self.bases)
        for i, column in enumerate(self.columns):
            coverage = sum(sum(self.preds[v].values()) for v in column.values())
            for v in column.values():
                edges = self.preds[v]
                u = max(edges, key=lambda p: scores[p] + edges[p])
                parent[v] = u
                col_ids[v] = i
                scores[v] = scores[u] + edges[u] + sum(edges.values()) - (self.depth - coverage)
        v = max(self.ends, key=lambda p: scores[p] + self.ends[p])
        path = []
        while v:
            path.append(v)
            v = parent[v]
        path.reverse()
        return bytes(self.bases[v] for v in path), [col_ids[v] for v in path]

    def _project(self, seq: bytes) -> list[int | None]:
        """Project large graphs onto the bundle, reusing off-path insertion nodes."""
        guide, columns = self.heaviest()
        aligned = audit.align_read(guide, FastqRead("_guide", seq, b"I" * len(seq), 0))
        mapping: list[int | None] = [None] * len(seq)
        for rs, re_, qs, qe in aligned.blocks:
            mapping[qs:qe] = columns[rs:re_]
        for pos, qs, qe in aligned.insertions:
            # Search only columns skipped by the guide at this boundary.
            # Repeated insertion evidence must accumulate on a single branch.
            lo = columns[pos - 1] + 1 if pos else 0
            hi = columns[pos] if pos < len(columns) else len(self.columns)
            j = qs
            for col in range(lo, hi):
                if seq[j] in self.columns[col]:
                    mapping[j] = col
                    j += 1
                    if j == qe:
                        break
        return mapping

    def align(self, seq: bytes) -> list[int | None]:
        """Banded global alignment against all DAG predecessors, with linear gaps.

        Rows are centered on the original backbone coordinate, so an off-path
        branch does not shift the band on subsequent columns. Trace entries
        encode a diagonal (u), deletion (~u), or insertion (None).
        """
        n = len(seq)
        native = bp_lattice.has_poa_accel()
        if len(self.bases) > (3000 if native else 1200):
            return self._project(seq)

        band = max(35, abs(n - self.length) + 25)
        if native:
            return bp_lattice.poa_align_dag_cpp(
                self.bases, self.positions, self.columns, self.preds, self.ends, seq, band)
        gap = 4
        unreachable = -10**9
        offsets = [max(0, pos - band) for pos in self.positions]
        rows = [[] for _ in self.bases]
        rows[0] = [-gap * j for j in range(min(band, n) + 1)]
        trace = [[] for _ in self.bases]
        col_ids = [0] * len(self.bases)
        for col, column in enumerate(self.columns):
            for v in column.values():
                col_ids[v] = col
                lo = offsets[v]
                hi = min(n, self.positions[v] + band)
                row = [unreachable] * (hi - lo + 1)
                back = [None] * len(row)
                base = self.bases[v]
                for u in self.preds[v]:
                    prev = rows[u]
                    start = offsets[u]
                    end = start + len(prev)
                    for j in range(max(lo, start), min(hi, end) + 1):
                        k = j - lo
                        if j > start:
                            diag = prev[j - start - 1] + (2 if base == seq[j - 1] else -3)
                            if diag > row[k]:
                                row[k], back[k] = diag, u
                        if j < end:
                            deletion = prev[j - start] - gap
                            if deletion > row[k]:
                                row[k], back[k] = deletion, ~u
                for k in range(1, len(row)):
                    ins = row[k - 1] - gap
                    if ins > row[k]:
                        row[k], back[k] = ins, None
                rows[v], trace[v] = row, back

        v = max((v for v in self.ends if offsets[v] + len(rows[v]) > n),
                key=lambda v: rows[v][n - offsets[v]])
        j = n
        mapping = [None] * n
        while v:
            u = trace[v][j - offsets[v]]
            if u is None:
                j -= 1
            elif u < 0:
                v = ~u
            else:
                j -= 1
                mapping[j] = col_ids[v]
                v = u
        return mapping


def _poa_consensus(members: list[dict[str, Any]], *, params=None) -> bytes:
    """Build a strand-stratified DAG and return its heaviest bundle."""
    limit = max(1, resolve_params(params).clustering.poa_max_reads)
    ranked = _ranked_sample(members, limit)
    graph = _POAGraph(ranked[0]["seq"], _read_weight(ranked[0]["qual"]))
    for m in ranked[1:]:
        seq = m["seq"]
        mapping = None if seq in graph.paths else graph.align(seq)
        graph.add(seq, _read_weight(m["qual"]), mapping)
    return graph.heaviest()[0]


def polish_cluster(
    cluster_id: str,
    topology_sig: tuple[str, ...],
    strand: str | None,
    members: list[dict[str, Any]],
    profile: ErrorProfileV2 | ErrorProfileV3 | None = None,
    split_vetoes: int = 0,
    *,
    params=None,
    polish_max_seeds: int | None = None,
) -> ClusterRecord:
    """Polish a homogeneous cluster into a calibrated consensus read and SAM member alignments."""
    # polish_max_seeds remains accepted for callers of the retired tournament.
    record, _ = _polish_with_guard(cluster_id, topology_sig, strand, members, profile,
                                    split_vetoes, params=resolve_params(params))
    return record


def _vote_members(members, cp):
    limit = max(80, cp.poa_max_reads * 2)
    return _ranked_sample(members, limit) if len(members) > limit else members


def _polish_with_guard(cluster_id, topology_sig, strand, members, profile, split_vetoes,
                       *, params, guard=None, draft=None):
    """Use each final alignment for both the CIGAR and the optional inlier check."""
    prof3 = as_v3(profile) if profile is not None else None
    if len(members) == 1:
        m = members[0]
        seq, qual = m.get("raw_seq", m["seq"]), m.get("raw_qual", m["qual"])
        mean_raw_err = sum(old._ERROR[q] for q in qual) / len(qual)
        aln = MemberAlignment(
            read_id=m["id"],
            strand=strand or "+",
            cigar=f"{len(seq)}M",
            edit_distance=0,
            seq=seq,
            qual=qual,
        )
        return ClusterRecord(
            cluster_id=cluster_id,
            topology_sig=topology_sig,
            strand=strand,
            cluster_size=1,
            is_consensus=False,
            consensus_seq=seq,
            consensus_qual=qual,
            member_ids=(m["id"],),
            member_alignments=(aln,),
            mean_raw_error=mean_raw_err,
            mean_consensus_error=mean_raw_err,
            split_vetoes=split_vetoes,
            core_span=m.get("core_span"),
            truncation_5p=int(m.get("trunc_5p", 0)),
            truncation_3p=int(m.get("trunc_3p", 0)),
        ), []

    raw_errs = [sum(old._ERROR[q] for q in m["qual"]) / len(m["qual"]) for m in members]
    mean_raw_err = sum(raw_errs) / len(raw_errs)
    voters = _vote_members(members, params.clustering)
    if draft is None:
        draft = _poa_consensus(voters, params=params)
    c_seq, c_qual = _polish_one_pass(draft, voters, prof3, params=params)
    cons_ref_qual = b"I" * len(c_seq)
    alns = []
    outliers = []
    for m in members:
        read = FastqRead(m["id"], m["seq"], m["qual"], 0)
        aligned = audit.align_read(c_seq, read)
        cigar, ed = _alignment_to_cigar_and_ed(aligned, c_seq, m["seq"])
        alns.append(MemberAlignment(
            read_id=m["id"], strand=m.get("strand") or strand or "+",
            cigar=cigar, edit_distance=ed, seq=m["seq"], qual=m["qual"],
        ))
        if guard is not None and len(members) >= 3:
            ok, _ = _passes_anti_merge_guard(
                c_seq, cons_ref_qual, m["seq"], m.get("guard_qual", m["qual"]), aligned=aligned, **guard,
            )
            if not ok:
                outliers.append(m)

    mean_cons_err = sum(old._ERROR[q] for q in c_qual) / len(c_qual)
    return ClusterRecord(
        cluster_id=cluster_id,
        topology_sig=topology_sig,
        strand=strand,
        cluster_size=len(members),
        is_consensus=True,
        consensus_seq=c_seq,
        consensus_qual=c_qual,
        member_ids=tuple(m["id"] for m in members),
        member_alignments=tuple(alns),
        mean_raw_error=mean_raw_err,
        mean_consensus_error=mean_cons_err,
        split_vetoes=split_vetoes,
        core_span=(0, len(c_seq)),
        truncation_5p=int(median(m.get("trunc_5p", 0) for m in members)),
        truncation_3p=int(median(m.get("trunc_3p", 0) for m in members)),
    ), outliers


def _extend_split(members, split, cfg):
    """Assign unsampled reads to the nearer haplotype without losing member order."""
    if sum(map(len, split)) == len(members):
        return split
    labels = {id(m): i for i, group in enumerate(split) for m in group}
    a, b = (_poa_consensus(group, params=cfg) for group in split)
    groups = [[], []]
    for m in members:
        label = labels.get(id(m))
        if label is None:
            seq = m["seq"]
            label = int(audit.edit_distance(seq, b) < audit.edit_distance(seq, a))
        groups[label].append(m)
    return groups


def _compute_topology_sig(
    blocks: list[dict],
    tile_row: dict[str, Any] | None,
    cfg,
) -> tuple[str, ...]:
    if tile_row is not None and tile_row.get("matrix") is not None:
        from .bp_fusion import slot_path
        path, _, _ = slot_path(tile_row["matrix"], tile_row["genes"], params=cfg)
        if path:
            missing_tag = tuple(str(x) for x in (tile_row.get("missing") or []))
            return ("tile", tile_row.get("status", "unknown"), *path, "miss", *missing_tag)
    if blocks:
        return ("walk", *(b["donor"] for b in blocks))
    return ("unblocked",)


def _guard_quality(seq, qual, blocks, refs, alpha):
    """Check uncalibrated Phred scores against independent within-donor anchors.

    Some inputs mark errors with low Q but drastically underestimate their
    frequency. Check the Phred prediction against within-block discrepancies,
    independently of candidate pairs and outside the uncertain junction.
    """
    if not any(min(qual[b["start"]:b["end"]], default=126) < 33 + 12 for b in blocks):
        return qual
    n = edits = 0
    expected = 0.0
    for b in blocks:
        start, end = b["start"], b["end"]
        parent = refs[b["donor"]].full_seq[b["x"]:b["y"]]
        edits += audit.edit_distance(seq[start:end], parent)
        expected += sum(_PHRED_ERRORS[q] for q in qual[start:end])
        n += end - start
    z = -NormalDist().inv_cdf(alpha / 2)
    if not n or edits <= expected + z * math.sqrt(max(1, expected)):
        return qual
    cap = 33 + max(0, math.floor(-10 * math.log10(edits / n)))
    return bytes(min(q, cap) for q in qual)


def _breakpoint_events(refs, seq, qual, blocks, offset, prof3, cfg):
    """Keep adjacent-pair indices stable even if an intermediate HMM fails."""
    def clip(pos):
        return min(len(seq), max(0, pos - offset))

    adjusted = [dict(b, start=clip(b["start"]), end=clip(b["end"])) for b in blocks]
    events = []
    for a, b in zip(adjusted, adjusted[1:]):
        res = hmm.localize_hmm(refs, seq, qual, a, b, prof3, affine=True, params=cfg)
        ranges = res.get("ranges")
        if res["status"] == "ok" and ranges:
            # A read's prefix may contain indels. Register the two HPDs via
            # their shared left donor, keeping the scoring window on the seed.
            shift = res["native"][0] - res["point"] if res.get("native") and res.get("point") is not None else 0
            events.append((ranges[0][0], ranges[-1][1], int(res.get("drift_used") or 12), shift))
        else:
            events.append(None)
    return events


def _compatible_events(seed_events, query_events):
    """Only reject separated, narrow HPDs. Return a padded focus for local scoring."""
    window = None
    if len(seed_events) == len(query_events):
        for s, q in zip(seed_events, query_events):
            if s is None or q is None:
                continue
            sl, sh, sd, s_shift = s
            ql, qh, qd, q_shift = q
            ql += q_shift - s_shift
            qh += q_shift - s_shift
            if max(sh - sl, qh - ql) <= 20 and min(sh, qh) + 2 < max(sl, ql):
                return False, None
            pad = max(12, sd, qd)
            lo, hi = min(sl, ql) - pad, max(sh, qh) + pad
            window = (lo, hi) if window is None else (min(window[0], lo), max(window[1], hi))
    return True, window


def _seed_candidates(seq, mins, clusters, min_index, exact_index, shortlist, max_len_diff):
    """Bound postings work per read even when all seeds share an adapter."""
    if seq in exact_index:
        # Maximal Jaccard, even if many distinct seeds share the same k-mer set.
        return [exact_index[seq]]

    def eligible(idx):
        return abs(len(clusters[idx]["seed"]["seq"]) - len(seq)) <= max_len_diff

    def top_hits():
        return heapq.nlargest(shortlist, filter(eligible, cand_hits),
                              key=lambda idx: (cand_hits[idx], -idx))

    cand_hits: Counter[int] = Counter()
    posting_limit = max(256, shortlist)
    common = []
    for word in mins:
        hits = min_index.get(word)
        if not hits:
            continue
        if len(hits) <= posting_limit:
            cand_hits.update(hits)
        else:
            common.append(hits)
    candidates = top_hits()
    if not candidates and common:
        # Low-complexity fallback when no informative word hits a viable seed.
        for hits in common:
            cand_hits.update(hits[:shortlist])
            cand_hits.update(hits[-shortlist:])
        candidates = top_hits()
    if not candidates and len(clusters) <= 16:
        candidates = [idx for idx in range(len(clusters)) if eligible(idx)]
    return candidates


def cluster_reads(
    reads,
    constructs,
    *,
    profile: ErrorProfileV2 | ErrorProfileV3 | None = None,
    tiles_by_id: dict[str, dict[str, Any]] | None = None,
    kmer_k: int | None = None,
    minimizer_w: int | None = None,
    max_len_diff: int | None = None,
    min_kmer_jaccard: float | None = None,
    high_q_floor: int | None = None,
    window_len: int | None = None,
    max_window_hq_diffs: int | None = None,
    min_hq_indel_block: int | None = None,
    params=None,
) -> list[ClusterRecord]:
    """Cluster oriented reads conservatively within identical topology buckets and polish clusters."""
    cfg = resolve_params(params)
    old._init(constructs, False)
    if isinstance(old._walk, Exception):
        raise old._walk
    process, check_phred = _make_clusterer(
        old._walk.refs, profile, cfg, kmer_k, minimizer_w, max_len_diff, min_kmer_jaccard,
        high_q_floor, window_len, max_window_hq_diffs, min_hq_indel_block)
    buckets = defaultdict(list)
    singletons = []
    for sig, item in _oriented_items(reads, profile, tiles_by_id, cfg, check_phred):
        if sig in _SINGLETONS:
            singletons.append((sig, item))
        else:
            buckets[sig].append(item)
    records = []
    for sig in sorted(buckets):
        records.extend(process(sig, buckets[sig], len(records)))
    for sig, item in singletons:
        records.append(_singleton_record(sig, item, len(records)+1, profile, cfg))
    return records


_SINGLETONS = {("unblocked",), ("unoriented",)}


def _singleton_record(sig, item, index, profile, cfg):
    return polish_cluster(f"CL_{index:05d}", sig, item["strand"], [item], profile=profile,
                          params=cfg, split_vetoes=0)


def _oriented_items(reads, profile, tiles_by_id, cfg, check_phred):
    """Stream projected, oriented reads. Compute bulky sketches only during clustering."""
    cp = cfg.clustering
    walk_engine = old._walk
    prof3 = as_v3(profile) if profile is not None else _phred_prior()

    @lru_cache(maxsize=128)
    def features(oseq, oqual):
        # Identical oriented reads share Walk and HMM work, never IDs or tile calls.
        prop = walk_engine.propose(oseq, oqual, 0, len(oseq), params=cfg, profile=prof3)
        blocks = prop.get("blocks") or []
        lo, hi, t5, t3 = 0, len(oseq), 0, 0
        if cp.use_core_projection and blocks:
            lo, hi, t5, t3 = project_core_insert(len(oseq), blocks, walk_engine.refs)
            if hi - lo < 50:
                lo, hi, t5, t3 = 0, len(oseq), 0, 0
        seq, qual = oseq[lo:hi], oqual[lo:hi]
        events = []
        if cp.use_breakpoint_guided and len(blocks) >= 2:
            events = _breakpoint_events(walk_engine.refs, seq, qual, blocks, lo, prof3, cfg)
        guard_qual = (_guard_quality(oseq, oqual, blocks, walk_engine.refs, cp.merge_alpha_ed)
                      if check_phred else oqual)
        return {
            "seq": seq,
            "qual": qual,
            "guard_qual": guard_qual[lo:hi],
            "raw_seq": oseq,
            "raw_qual": oqual,
            "core_span": (lo, hi),
            "trunc_5p": t5,
            "trunc_3p": t3,
            "blocks": blocks,
            "bp_events": events,
            "q_mean": sum(qual) / len(qual) - 33.0,
        }

    for r in reads:
        rid = _read_id_str(r)
        seq_u = r.sequence.upper()
        qual = r.quality
        ori = old._orient(seq_u, qual, None, params=cfg, profile=prof3)
        if ori is None:
            yield ("unoriented",), {"id": rid, "seq": seq_u, "qual": qual, "strand": None}
            continue
        oseq, oqual, _, _, strand = ori
        item = dict(features(oseq, oqual), id=rid, strand=strand)
        t_row = tiles_by_id.get(rid) if tiles_by_id else None
        sig = _compute_topology_sig(item.pop("blocks"), t_row, cfg)
        yield sig, item


def _make_clusterer(refs, profile, cfg, kmer_k=None, minimizer_w=None, max_len_diff=None,
                    min_kmer_jaccard=None, high_q_floor=None, window_len=None,
                    max_window_hq_diffs=None, min_hq_indel_block=None):
    """Prepare one reusable bucket processor per process, including panel-wide guards."""
    cp = cfg.clustering
    kmer_k = cp.kmer_k if kmer_k is None else kmer_k
    w = cp.minimizer_w if minimizer_w is None else minimizer_w
    adaptive_len = max_len_diff is None and cp.use_local_llr_guard and not _overridden(cp, "max_len_diff")
    max_len_diff = cp.max_len_diff if max_len_diff is None else max_len_diff
    min_kmer_jaccard = cp.min_kmer_jaccard if min_kmer_jaccard is None else min_kmer_jaccard
    prof3 = as_v3(profile) if profile is not None else _phred_prior()
    r_indel = prof3.r_indel_global
    overrides = dict(high_q_floor=high_q_floor, window_len=window_len,
                     max_window_hq_diffs=max_window_hq_diffs, min_hq_indel_block=min_hq_indel_block)
    guard = dict(params=cfg, profile=prof3, pair_mismatch_rate=panel_mean_pair_mismatch(refs),
                 **overrides)
    check_phred = prof3.source == "default_phred" and _uses_local_guard(cp, **overrides)

    def len_tol(a, b):
        if adaptive_len:
            return derive_cluster_len_tol(a, b, r_indel, r_indel, cp.merge_alpha_len, end_slack=4.0)
        return max_len_diff

    @lru_cache(maxsize=128)
    def sketches(seq):
        return _oriented_kmers(seq, k=kmer_k), _minimizers(seq, k=kmer_k, w=w)

    def process(sig, items, c_counter=0):
        final_records = []
        # Among equal-Q seeds avoid starting at one extreme of homopolymer jitter.
        center = median(len(it["seq"]) for it in items) if adaptive_len else None

        def seed_rank(it):
            length = len(it["seq"])
            return -it["q_mean"], abs(length - center) if center is not None else -length, it["id"]

        items_sorted = sorted(items, key=seed_rank)
        clusters: list[dict[str, Any]] = []  # seed_item, members, vetoes
        min_index: dict[bytes, list[int]] = defaultdict(list)
        exact_index: dict[bytes, int] = {}
        shortlist = max(8, cp.max_candidates * 3)
        max_len = max(len(it["seq"]) for it in items)

        for item in items_sorted:
            seq, qual = item["seq"], item["guard_qual"]
            km, mins = sketches(seq)
            candidates = _seed_candidates(seq, mins, clusters, min_index, exact_index, shortlist,
                                          len_tol(max_len, len(seq)))
            scored_cands = []
            for idx in candidates:
                seed = clusters[idx]["seed"]
                seed_len = len(seed["seq"])
                if abs(seed_len - len(seq)) > len_tol(seed_len, len(seq)):
                    continue
                seed_kmers = seed["kmers"]
                shared = len(km & seed_kmers)
                union = len(km) + len(seed_kmers) - shared
                jacc = shared / union if union else 0.0
                if jacc >= min_kmer_jaccard:
                    compatible, focus = _compatible_events(seed["bp_events"], item["bp_events"])
                    if compatible:
                        scored_cands.append((jacc, idx, focus))
                    else:
                        clusters[idx]["vetoes"] += 1
            scored_cands.sort(key=lambda pair: (-pair[0], pair[1]))

            placed = False
            for _, cl_idx, focus in scored_cands[:cp.max_candidates]:
                cl = clusters[cl_idx]
                seed = cl["seed"]
                ok, _ = _passes_anti_merge_guard(
                    seed["seq"],
                    seed["guard_qual"],
                    seq,
                    qual,
                    bp_window=focus,
                    **guard,
                )
                if ok:
                    cl["members"].append(item)
                    placed = True
                    break
                cl["vetoes"] += 1
            if not placed:
                item["kmers"] = km
                exact_index.setdefault(seq, len(clusters))
                for m in mins:
                    min_index[m].append(len(clusters))
                clusters.append({"seed": item, "members": [item], "vetoes": 0})

        # Reuse the graph draft after the phase check unless a split changes its membership.
        min_index.clear()
        exact_index.clear()
        for cl in clusters:
            del cl["seed"]["kmers"]
        for cl in clusters:
            members = cl["members"]
            groups = [members]
            draft = None
            if len(members) >= 4:
                voters = _vote_members(members, cp)
                draft = _poa_consensus(voters, params=cfg)
                split = _maybe_split_bimodal(voters, ref_seq=draft, params=cfg,
                                             high_q_floor=high_q_floor, window_len=window_len)
                if len(split) == 2:
                    groups = _extend_split(members, split, cfg)
                    draft = None
            veto_n = cl["vetoes"] + len(groups) - 1
            for grp in groups:
                strand_maj = Counter(m["strand"] for m in grp).most_common(1)[0][0]
                prelim, outliers = _polish_with_guard(
                    f"CL_{c_counter + 1:05d}", sig, strand_maj, grp, profile, veto_n,
                    params=cfg, guard=guard, draft=draft,
                )
                if not outliers or len(outliers) == len(grp):
                    c_counter += 1
                    final_records.append(prelim)
                    continue
                rejected = {id(m) for m in outliers}
                inliers = [m for m in grp if id(m) not in rejected]
                for sub_g in (inliers, outliers):
                    c_counter += 1
                    s_maj = Counter(m["strand"] for m in sub_g).most_common(1)[0][0]
                    final_records.append(polish_cluster(
                        f"CL_{c_counter:05d}", sig, s_maj, sub_g, profile=profile,
                        params=cfg, split_vetoes=veto_n + 1,
                    ))

        return final_records

    return process, check_phred


def run_clustered_hmm(
    clusters: list[ClusterRecord],
    constructs,
    profile: ErrorProfileV2 | ErrorProfileV3,
    *,
    params=None,
) -> list[dict[str, Any]]:
    """Run Walk + Pair-HMM cut localization on each cluster consensus and retain posteriors."""
    cfg = resolve_params(params)
    cm = cfg.cut_model
    old._init(constructs, False)
    if isinstance(old._walk, Exception):
        raise old._walk
    refs = old._walk.refs
    results: list[dict[str, Any]] = []

    for cl in clusters:
        cseq = cl.consensus_seq
        cqual = cl.consensus_qual
        prop = old._walk.propose(cseq, cqual, 0, len(cseq), params=cfg, profile=profile)
        blocks = prop.get("blocks") or []
        donors = [b["donor"] for b in blocks]
        events = []
        if len(blocks) >= 2:
            for a, b in zip(blocks, blocks[1:]):
                res = hmm.localize_hmm(
                    refs,
                    cseq,
                    cqual,
                    a,
                    b,
                    profile,
                    hpd_mass=cfg.path_fusion.v2_hpd_mass,
                    junction_hpd_mass=cm.j_call_hpd_mass,
                    gof_z_max=cm.hmm_gof_z_max,
                    anchor_relax_bp=cfg.anchors.v2_anchor_relax_bp,
                    max_unanchored_len=cm.hmm_max_unanchored_len,
                    max_hpd_width=cm.max_candidate_width,
                    affine=True,
                    is_consensus=cl.is_consensus,
                    overdisp_rho=cfg.clustering.consensus_overdisp_rho,
                    params=cfg,
                )
                ev = dict(res)
                if ev["status"] == "ok":
                    ev["call"] = fv2.classify_junction_call(ev, params=cfg)
                    band = "high" if cl.mean_consensus_error <= cfg.path_fusion.fusion_low_q_error else "low"
                    pts._annotate(
                        ev, refs, len(cseq), cl.strand or "+",
                        "walk_candidate", f"walk_candidate|cluster|{band}",
                        ev.get("raw_support"), model=None, table="point", params=cfg,
                    )
                else:
                    ev["call"] = "U"
                events.append(ev)
        results.append({
            "cluster": cl,
            "id": cl.cluster_id,
            "strand": cl.strand or "+",
            "blocks": blocks,
            "donors": donors,
            "events": events,
            "status": prop.get("status", "unknown"),
        })
    return results


def cluster_to_json_dict(cl: ClusterRecord) -> dict[str, Any]:
    return {
        "cluster_id": cl.cluster_id,
        "topology_sig": list(cl.topology_sig),
        "strand": cl.strand,
        "cluster_size": cl.cluster_size,
        "is_consensus": cl.is_consensus,
        "length": len(cl.consensus_seq),
        "consensus_seq": cl.consensus_seq.decode("ascii"),
        "consensus_qual": cl.consensus_qual.decode("ascii"),
        "member_ids": list(cl.member_ids),
        "mean_raw_error": round(cl.mean_raw_error, 6),
        "mean_consensus_error": round(cl.mean_consensus_error, 6),
        "split_vetoes": cl.split_vetoes,
        "core_span": list(cl.core_span) if cl.core_span is not None else None,
        "truncation_5p": cl.truncation_5p,
        "truncation_3p": cl.truncation_3p,
        "member_alignments": [
            {
                "read_id": aln.read_id,
                "strand": aln.strand,
                "cigar": aln.cigar,
                "edit_distance": aln.edit_distance,
                "seq": aln.seq.decode("ascii"),
                "qual": aln.qual.decode("ascii"),
            }
            for aln in cl.member_alignments
        ],
    }


def cluster_from_json_dict(d: dict[str, Any]) -> ClusterRecord:
    return ClusterRecord(
        cluster_id=d["cluster_id"],
        topology_sig=tuple(d["topology_sig"]),
        strand=d.get("strand"),
        cluster_size=int(d["cluster_size"]),
        is_consensus=bool(d["is_consensus"]),
        consensus_seq=d["consensus_seq"].encode("ascii"),
        consensus_qual=d["consensus_qual"].encode("ascii"),
        member_ids=tuple(d["member_ids"]),
        member_alignments=tuple(
            MemberAlignment(
                read_id=a["read_id"],
                strand=a["strand"],
                cigar=a["cigar"],
                edit_distance=int(a["edit_distance"]),
                seq=a["seq"].encode("ascii"),
                qual=a["qual"].encode("ascii"),
            )
            for a in d["member_alignments"]
        ),
        mean_raw_error=float(d["mean_raw_error"]),
        mean_consensus_error=float(d["mean_consensus_error"]),
        split_vetoes=int(d.get("split_vetoes", 0)),
        core_span=tuple(d["core_span"]) if d.get("core_span") is not None else None,
        truncation_5p=int(d.get("truncation_5p", 0)),
        truncation_3p=int(d.get("truncation_3p", 0)),
    )


def save_clusters_jsonl(clusters: list[ClusterRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as handle:
        for cl in clusters:
            handle.write(json.dumps(cluster_to_json_dict(cl), separators=(",", ":"), allow_nan=False) + "\n")


def load_clusters_jsonl(path: Path) -> list[ClusterRecord]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as handle:
        return [cluster_from_json_dict(json.loads(line)) for line in handle if line.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fastq", type=Path, required=True)
    parser.add_argument("--out-fastq", type=Path, required=True)
    parser.add_argument("--out-clusters", type=Path, required=True)
    parser.add_argument("--error-profile", type=Path, default=None)
    parser.add_argument("--tiles", type=Path, default=None)
    parser.add_argument("--params", type=Path)
    parser.add_argument("--num-fragments", type=int, default=15)
    parser.add_argument("--max-len-diff", type=int)
    parser.add_argument("--window-hq-diffs", type=int)
    args = parser.parse_args(argv)

    design = load_design_manifest(args.manifest, num_fragments=args.num_fragments, split_points=None)
    prof = load_error_profile(args.error_profile) if args.error_profile else None
    tiles_by_id = None
    if args.tiles:
        opener = gzip.open if args.tiles.suffix == ".gz" else open
        with opener(args.tiles, "rt", encoding="utf-8-sig") as tf:
            tiles_by_id = {row["id"]: row for row in (json.loads(l) for l in tf if l.strip())}

    reads = list(iter_fastq(args.fastq))
    clusters = cluster_reads(
        reads,
        design.constructs,
        profile=prof,
        tiles_by_id=tiles_by_id,
        params=load_json(args.params) if args.params else None,
        max_len_diff=args.max_len_diff,
        max_window_hq_diffs=args.window_hq_diffs,
    )

    args.out_fastq.parent.mkdir(parents=True, exist_ok=True)
    fq_opener = gzip.open if args.out_fastq.suffix == ".gz" else open
    with fq_opener(args.out_fastq, "wt", encoding="utf-8") as fh:
        for cl in clusters:
            hdr = f"@{cl.cluster_id} size={cl.cluster_size} strand={cl.strand or '+'} consensus={int(cl.is_consensus)}"
            fh.write(f"{hdr}\n{cl.consensus_seq.decode('ascii')}\n+\n{cl.consensus_qual.decode('ascii')}\n")

    save_clusters_jsonl(clusters, args.out_clusters)


if __name__ == "__main__":
    main()
