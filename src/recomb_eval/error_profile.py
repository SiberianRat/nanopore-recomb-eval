"""Empirical Pair-HMM base-error profiles (v2 and affine-gap context-rich v3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from .io_preprocess import revcomp
from .qc_profile import _RAW, _events as _cigar_events, _features, _hp, _labels


FORMAT_V2 = "recomb_eval.error_profile.2"
FORMAT_V3 = "recomb_eval.error_profile.3"

_BASE_TO_IDX = {ord("A"): 0, ord("C"): 1, ord("G"): 2, ord("T"): 3}
_IDX_BASES = (ord("A"), ord("C"), ord("G"), ord("T"))


def hp_len_bins(seq: bytes) -> np.ndarray:
    """Map each position to 5 homopolymer run-length bins: {0:1, 1:2, 2:3, 3:4, 4:>=5}."""
    n = len(seq)
    if n == 0:
        return np.zeros(0, dtype=np.intp)
    arr = np.frombuffer(seq, dtype=np.uint8)
    is_n = arr == ord("N")
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    if n > 1:
        diff[1:] = (arr[1:] != arr[:-1]) | is_n[1:] | is_n[:-1]
    starts = np.flatnonzero(diff)
    ends = np.r_[starts[1:], n]
    lens = ends - starts
    bins = np.repeat(np.minimum(4, lens - 1), lens).astype(np.intp)
    bins[is_n] = 0
    return bins


def _pava_calibrate(total: np.ndarray, wrong: np.ndarray, prior: np.ndarray, prior_strength: float) -> np.ndarray:
    """Pool 5 adjacent Q levels, shrink toward prior, and enforce decreasing risk via PAVA."""
    table = np.empty_like(total, dtype=float)
    n_ctx = total.shape[0]
    for h in range(n_ctx):
        weights = np.empty(94, dtype=float)
        values = np.empty(94, dtype=float)
        for lo in range(0, 94, 5):
            window = slice(lo, min(lo + 5, 94))
            width = window.stop - lo
            n = int(total[h, window].sum())
            e = int(wrong[h, window].sum())
            weights[window] = (n + prior_strength) / width
            values[window] = (e + prior_strength * prior[window]) / width
        blocks: list[list[float | int]] = []
        for j, (w, v) in enumerate(zip(weights, values)):
            blocks.append([j, j + 1, float(w), float(v)])
            while len(blocks) >= 2:
                a, b = blocks[-2:]
                if a[3] / a[2] >= b[3] / b[2]:
                    break
                blocks[-2:] = [[a[0], b[1], a[2] + b[2], a[3] + b[3]]]
        for start, stop, weight, mass in blocks:
            table[h, int(start):int(stop)] = np.clip(mass / weight, 1e-6, 0.75)
    return table


def _normalize_emissions(p_sub: np.ndarray, p_ins: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensure p_match, p_sub, p_ins are strictly positive and sum to 1.0 at every (ctx, Q)."""
    p_s = np.clip(p_sub, 1e-6, 0.75)
    p_i = np.clip(p_ins, 1e-6, 0.75)
    p_m = np.maximum(1e-6, 1.0 - p_s - p_i)
    total = p_m + p_s + p_i
    return p_m / total, p_s / total, p_i / total


def _compute_nll_moments(
    p_match: np.ndarray,
    p_sub: np.ndarray,
    p_ins: np.ndarray,
    p_del: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical per-called-base mean and variance of Pair-HMM negative log-likelihood."""
    expected_nll = np.empty((2, 94), dtype=float)
    var_nll = np.empty((2, 94), dtype=float)
    for h in range(2):
        pd = float(np.clip(p_del[h], 1e-6, 0.45))
        keep = 1.0 - pd
        del_nll = -math.log(pd)
        for q in range(94):
            pm = float(p_match[h, q])
            ps = float(p_sub[h, q])
            pi = float(p_ins[h, q])
            xm = -math.log(keep * pm)
            xs = -math.log(keep * (ps / 3.0))
            xi = -math.log(pi / 4.0)
            mu_call = pm * xm + ps * xs + pi * xi
            var_call = pm * (xm - mu_call) ** 2 + ps * (xs - mu_call) ** 2 + pi * (xi - mu_call) ** 2
            lam_d = (pm + ps) * (pd / keep)
            expected_nll[h, q] = mu_call + lam_d * del_nll
            var_nll[h, q] = var_call + (lam_d / keep) * (del_nll ** 2)
    return expected_nll, var_nll


def _compute_nll_moments_v3(
    p_match: np.ndarray,
    p_sub: np.ndarray,
    p_ins_open: np.ndarray,
    p_ins_ext: np.ndarray,
    p_del_open: np.ndarray,
    p_del_ext: np.ndarray,
    sub_matrix: np.ndarray,
    ins_base_probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical per-called-base mean and variance of 3-state affine-gap Pair-HMM NLL."""
    n_ctx = p_match.shape[0]
    expected_nll = np.empty((n_ctx, 94), dtype=float)
    var_nll = np.empty((n_ctx, 94), dtype=float)

    sub_ent_nll = 0.0
    sub_ent_sq = 0.0
    for r in range(4):
        for b in range(4):
            if r == b:
                continue
            pr = max(1e-9, float(sub_matrix[r, b]))
            w = 0.25 * pr
            nl = -math.log(pr)
            sub_ent_nll += w * nl
            sub_ent_sq += w * (nl ** 2)
    ins_ent_nll = -sum(float(p) * math.log(max(1e-9, float(p))) for p in ins_base_probs)

    for h in range(n_ctx):
        pdo = float(np.clip(p_del_open[h], 1e-6, 0.35))
        pde = float(np.clip(p_del_ext[h], 0.05, 0.85))
        pie = float(np.clip(p_ins_ext[h], 0.05, 0.85))
        keep_d = 1.0 - pdo
        del_mean_len = 1.0 / (1.0 - pde)
        del_run_nll = -math.log(pdo) + (del_mean_len - 1.0) * (-math.log(pde))

        for q in range(94):
            pm = float(p_match[h, q])
            ps = float(p_sub[h, q])
            pio = float(p_ins_open[h, q])
            xm = -math.log(keep_d * pm)
            xs_base = -math.log(keep_d * ps) + sub_ent_nll
            # Effective per-insertion-base cost combining opening and extension geometrically.
            l_ins = 1.0 / (1.0 - pie)
            xi_run = -math.log(pio) + (l_ins - 1.0) * (-math.log(pie)) + l_ins * ins_ent_nll
            xi_per_base = xi_run / l_ins
            p_ins_total = min(0.75, pio * l_ins)
            norm = pm + ps + p_ins_total
            wm, ws, wi = pm / norm, ps / norm, p_ins_total / norm
            mu_call = wm * xm + ws * xs_base + wi * xi_per_base
            var_call = (
                wm * (xm - mu_call) ** 2
                + ws * ((xs_base - mu_call) ** 2 + max(0.0, sub_ent_sq - sub_ent_nll ** 2))
                + wi * (xi_per_base - mu_call) ** 2
            )
            lam_d = (wm + ws) * pdo
            expected_nll[h, q] = mu_call + lam_d * del_run_nll
            var_nll[h, q] = max(1e-4, var_call + lam_d * (del_run_nll ** 2))
    return expected_nll, var_nll


def _aligned_events_biopython(aligned_blocks, seq: bytes, parent: bytes):
    """Extract (wrong, sub, inserted, deleted_by_ctx) from Bio.Align.PairwiseAligner blocks."""
    wrong = np.zeros(len(seq), dtype=bool)
    sub = np.zeros(len(seq), dtype=bool)
    inserted = np.zeros(len(seq), dtype=bool)
    deleted = np.zeros(2, dtype=np.int64)
    parent_hp = _hp(parent)
    ref_blocks, qry_blocks = aligned_blocks

    cur_r = 0
    cur_q = 0
    for (rs, re_), (qs, qe) in zip(ref_blocks, qry_blocks):
        if rs > cur_r:
            deleted += np.bincount(parent_hp[cur_r:rs], minlength=2)
        if qs > cur_q:
            wrong[cur_q:qs] = True
            inserted[cur_q:qs] = True
        for ri, qi in zip(range(int(rs), int(re_)), range(int(qs), int(qe))):
            if seq[qi] != parent[ri]:
                wrong[qi] = True
                sub[qi] = True
        cur_r = int(re_)
        cur_q = int(qe)

    if len(parent) > cur_r:
        deleted += np.bincount(parent_hp[cur_r:len(parent)], minlength=2)
    if len(seq) > cur_q:
        wrong[cur_q:len(seq)] = True
        inserted[cur_q:len(seq)] = True
    return wrong, sub, inserted, deleted


def _aligned_events_biopython_v3(
    aligned_blocks,
    seq: bytes,
    parent: bytes,
    *,
    semiglobal: bool = False,
):
    """Extract V3 affine-gap & 4x4 substitution events, trimming overhangs when semiglobal."""
    ref_blocks, qry_blocks = aligned_blocks
    if not len(ref_blocks):
        return None
    q_lo = int(qry_blocks[0][0]) if semiglobal else 0
    q_hi = int(qry_blocks[-1][1]) if semiglobal else len(seq)
    r_lo = int(ref_blocks[0][0]) if semiglobal else 0
    r_hi = int(ref_blocks[-1][1]) if semiglobal else len(parent)
    subseq = seq[q_lo:q_hi]
    m = len(subseq)
    is_sub = np.zeros(m, dtype=bool)
    is_ins = np.zeros(m, dtype=bool)
    is_ins_open = np.zeros(m, dtype=bool)
    parent_hp5 = hp_len_bins(parent)
    del_bases = np.zeros(5, dtype=np.int64)
    del_runs = np.zeros(5, dtype=np.int64)
    sub_mat = np.zeros((4, 4), dtype=np.int64)

    cur_r = r_lo
    cur_q = q_lo
    for (rs, re_), (qs, qe) in zip(ref_blocks, qry_blocks):
        rs_i, re_i, qs_i, qe_i = int(rs), int(re_), int(qs), int(qe)
        if rs_i > cur_r:
            del_bases += np.bincount(parent_hp5[cur_r:rs_i], minlength=5)
            del_runs[int(parent_hp5[cur_r])] += 1
        if qs_i > cur_q:
            is_ins[cur_q - q_lo:qs_i - q_lo] = True
            is_ins_open[cur_q - q_lo] = True
        for ri, qi in zip(range(rs_i, re_i), range(qs_i, qe_i)):
            qb = seq[qi]
            rb = parent[ri]
            if qb != rb:
                is_sub[qi - q_lo] = True
                r_idx = _BASE_TO_IDX.get(rb)
                q_idx = _BASE_TO_IDX.get(qb)
                if r_idx is not None and q_idx is not None and r_idx != q_idx:
                    sub_mat[r_idx, q_idx] += 1
        cur_r = re_i
        cur_q = qe_i

    if r_hi > cur_r:
        del_bases += np.bincount(parent_hp5[cur_r:r_hi], minlength=5)
        del_runs[int(parent_hp5[cur_r])] += 1
    if q_hi > cur_q:
        is_ins[cur_q - q_lo:q_hi - q_lo] = True
        is_ins_open[cur_q - q_lo] = True

    ref_opp = np.bincount(parent_hp5[r_lo:r_hi], minlength=5)
    return {
        "q_lo": q_lo,
        "q_hi": q_hi,
        "r_lo": r_lo,
        "r_hi": r_hi,
        "is_sub": is_sub,
        "is_ins": is_ins,
        "is_ins_open": is_ins_open,
        "sub_mat": sub_mat,
        "del_bases": del_bases,
        "del_runs": del_runs,
        "ref_opp": ref_opp,
    }


def _cigar_sub_ins_del(cigar: str, seq: bytes, parent: bytes):
    wrong, inserted, deleted = _cigar_events(cigar, seq, parent)
    sub = wrong & (~inserted)
    return wrong, sub, inserted, deleted


def _cigar_sub_ins_del_v3(cigar: str, seq: bytes, parent: bytes):
    m = len(seq)
    is_sub = np.zeros(m, dtype=bool)
    is_ins = np.zeros(m, dtype=bool)
    is_ins_open = np.zeros(m, dtype=bool)
    parent_hp5 = hp_len_bins(parent)
    del_bases = np.zeros(5, dtype=np.int64)
    del_runs = np.zeros(5, dtype=np.int64)
    sub_mat = np.zeros((4, 4), dtype=np.int64)

    i = j = 0
    for size, op in re.findall(r"(\d+)([=XID])", cigar):
        n = int(size)
        if op == "=":
            i += n
            j += n
        elif op == "X":
            is_sub[i:i + n] = True
            for off in range(n):
                r_idx = _BASE_TO_IDX.get(parent[j + off])
                q_idx = _BASE_TO_IDX.get(seq[i + off])
                if r_idx is not None and q_idx is not None and r_idx != q_idx:
                    sub_mat[r_idx, q_idx] += 1
            i += n
            j += n
        elif op == "I":
            is_ins[i:i + n] = True
            is_ins_open[i] = True
            i += n
        else:
            del_bases += np.bincount(parent_hp5[j:j + n], minlength=5)
            del_runs[int(parent_hp5[j])] += 1
            j += n

    ref_opp = np.bincount(parent_hp5, minlength=5)
    return {
        "q_lo": 0,
        "q_hi": m,
        "r_lo": 0,
        "r_hi": len(parent),
        "is_sub": is_sub,
        "is_ins": is_ins,
        "is_ins_open": is_ins_open,
        "sub_mat": sub_mat,
        "del_bases": del_bases,
        "del_runs": del_runs,
        "ref_opp": ref_opp,
    }


@dataclass(frozen=True)
class ErrorProfileV2:
    format: str
    source: str
    design_sha256: str | None
    controls_sha256: str | None
    reads_used: int
    query_bases: int
    sub_count: int
    ins_by_ctx: tuple[int, int]
    del_by_ctx: tuple[int, int]
    p_match: tuple[tuple[float, ...], tuple[float, ...]]
    p_sub: tuple[tuple[float, ...], tuple[float, ...]]
    p_ins: tuple[tuple[float, ...], tuple[float, ...]]
    p_del: tuple[float, float]
    r_indel_global: float
    expected_nll: tuple[tuple[float, ...], tuple[float, ...]]
    var_nll: tuple[tuple[float, ...], tuple[float, ...]]

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.asarray(self.p_match, dtype=float),
            np.asarray(self.p_sub, dtype=float),
            np.asarray(self.p_ins, dtype=float),
            np.asarray(self.p_del, dtype=float),
            np.asarray(self.expected_nll, dtype=float),
            np.asarray(self.var_nll, dtype=float),
        )


@dataclass(frozen=True)
class ErrorProfileV3:
    format: str
    source: str
    design_sha256: str | None
    controls_sha256: str | None
    reads_used: int
    query_bases: int
    sub_count: int
    ins_bases_by_ctx: tuple[int, ...]
    ins_runs_by_ctx: tuple[int, ...]
    del_bases_by_ctx: tuple[int, ...]
    del_runs_by_ctx: tuple[int, ...]
    sub_matrix: tuple[tuple[float, ...], ...]
    ins_base_probs: tuple[float, ...]
    p_match: tuple[tuple[float, ...], ...]
    p_sub: tuple[tuple[float, ...], ...]
    p_ins_open: tuple[tuple[float, ...], ...]
    p_ins_ext: tuple[float, ...]
    p_del_open: tuple[float, ...]
    p_del_ext: tuple[float, ...]
    r_indel_global: float
    expected_nll: tuple[tuple[float, ...], ...]
    var_nll: tuple[tuple[float, ...], ...]


def validate_error_profile(profile: ErrorProfileV2 | ErrorProfileV3):
    if isinstance(profile, ErrorProfileV3):
        return validate_error_profile_v3(profile)
    if not isinstance(profile, ErrorProfileV2):
        raise ValueError("Expected ErrorProfileV2 or ErrorProfileV3")
    if profile.format != FORMAT_V2:
        raise ValueError(f"Unsupported error profile format: {profile.format!r}")
    if profile.reads_used < 1 or profile.query_bases < 1 or profile.sub_count < 0:
        raise ValueError("Invalid counts in ErrorProfileV2")
    if len(profile.ins_by_ctx) != 2 or len(profile.del_by_ctx) != 2 or len(profile.p_del) != 2:
        raise ValueError("Invalid context dimensions in ErrorProfileV2")
    for name in ("p_match", "p_sub", "p_ins", "expected_nll", "var_nll"):
        tbl = getattr(profile, name)
        if len(tbl) != 2 or any(len(row) != 94 for row in tbl):
            raise ValueError(f"Invalid table shape for {name}")
    for h in range(2):
        if not 1e-6 <= profile.p_del[h] <= 0.45:
            raise ValueError(f"Invalid p_del[{h}]={profile.p_del[h]}")
        for q in range(94):
            pm = profile.p_match[h][q]
            ps = profile.p_sub[h][q]
            pi = profile.p_ins[h][q]
            if not (0 < pm < 1 and 0 < ps < 1 and 0 < pi < 1):
                raise ValueError(f"Emission out of (0, 1) at ({h}, {q})")
            if abs((pm + ps + pi) - 1.0) > 1e-9:
                raise ValueError(f"Emissions do not sum to 1 at ({h}, {q})")
            if not (math.isfinite(profile.expected_nll[h][q]) and profile.expected_nll[h][q] > 0):
                raise ValueError(f"Invalid expected_nll at ({h}, {q})")
            if not (math.isfinite(profile.var_nll[h][q]) and profile.var_nll[h][q] > 0):
                raise ValueError(f"Invalid var_nll at ({h}, {q})")
    if not (math.isfinite(profile.r_indel_global) and 0 <= profile.r_indel_global <= 1):
        raise ValueError("Invalid r_indel_global")
    return profile


def validate_error_profile_v3(profile: ErrorProfileV3) -> ErrorProfileV3:
    if not isinstance(profile, ErrorProfileV3):
        raise ValueError("Expected ErrorProfileV3")
    if profile.format != FORMAT_V3:
        raise ValueError(f"Unsupported error profile v3 format: {profile.format!r}")
    if profile.reads_used < 1 or profile.query_bases < 1 or profile.sub_count < 0:
        raise ValueError("Invalid counts in ErrorProfileV3")
    for name in ("ins_bases_by_ctx", "ins_runs_by_ctx", "del_bases_by_ctx", "del_runs_by_ctx",
                 "p_ins_ext", "p_del_open", "p_del_ext"):
        if len(getattr(profile, name)) != 5:
            raise ValueError(f"Invalid length for {name}")
    if len(profile.sub_matrix) != 4 or any(len(r) != 4 for r in profile.sub_matrix):
        raise ValueError("Invalid sub_matrix shape")
    for r in range(4):
        if abs(profile.sub_matrix[r][r]) > 1e-12 or abs(sum(profile.sub_matrix[r]) - 1.0) > 1e-6:
            raise ValueError(f"Invalid sub_matrix row {r}")
    if len(profile.ins_base_probs) != 4 or abs(sum(profile.ins_base_probs) - 1.0) > 1e-6:
        raise ValueError("Invalid ins_base_probs")
    for name in ("p_match", "p_sub", "p_ins_open", "expected_nll", "var_nll"):
        tbl = getattr(profile, name)
        if len(tbl) != 5 or any(len(row) != 94 for row in tbl):
            raise ValueError(f"Invalid table shape for {name}")
    for h in range(5):
        if not 1e-6 <= profile.p_del_open[h] <= 0.45:
            raise ValueError(f"Invalid p_del_open[{h}]")
        if not 0.0 <= profile.p_del_ext[h] <= 0.95:
            raise ValueError(f"Invalid p_del_ext[{h}]")
        if not 0.0 <= profile.p_ins_ext[h] <= 0.95:
            raise ValueError(f"Invalid p_ins_ext[{h}]")
        for q in range(94):
            pm = profile.p_match[h][q]
            ps = profile.p_sub[h][q]
            pi = profile.p_ins_open[h][q]
            if not (0 < pm < 1 and 0 < ps < 1 and 0 < pi < 1):
                raise ValueError(f"Emission out of (0, 1) at ({h}, {q})")
            if abs((pm + ps + pi) - 1.0) > 1e-9:
                raise ValueError(f"Emissions do not sum to 1 at ({h}, {q})")
            if not (math.isfinite(profile.expected_nll[h][q]) and profile.expected_nll[h][q] > 0):
                raise ValueError(f"Invalid expected_nll at ({h}, {q})")
            if not (math.isfinite(profile.var_nll[h][q]) and profile.var_nll[h][q] > 0):
                raise ValueError(f"Invalid var_nll at ({h}, {q})")
    if not (math.isfinite(profile.r_indel_global) and 0 <= profile.r_indel_global <= 1):
        raise ValueError("Invalid r_indel_global")
    return profile


def as_v3(profile: ErrorProfileV2 | ErrorProfileV3) -> ErrorProfileV3:
    """Promote an ErrorProfileV2 into an ErrorProfileV3 deterministically."""
    if isinstance(profile, ErrorProfileV3):
        return validate_error_profile_v3(profile)
    validate_error_profile(profile)
    # Map 2-bin (hp=0 -> bin 0, hp=1 -> bins 1..4) cleanly
    p_m = np.vstack([np.asarray(profile.p_match[0])] + [np.asarray(profile.p_match[1])] * 4)
    p_s = np.vstack([np.asarray(profile.p_sub[0])] + [np.asarray(profile.p_sub[1])] * 4)
    p_i = np.vstack([np.asarray(profile.p_ins[0])] + [np.asarray(profile.p_ins[1])] * 4)
    p_do = np.asarray([profile.p_del[0]] + [profile.p_del[1]] * 4, dtype=float)
    p_ie = np.full(5, 0.05, dtype=float)
    p_de = np.full(5, 0.05, dtype=float)
    sub_mat = np.full((4, 4), 1.0 / 3.0, dtype=float)
    np.fill_diagonal(sub_mat, 0.0)
    ins_b = np.full(4, 0.25, dtype=float)
    exp_nll, var_nll = _compute_nll_moments_v3(p_m, p_s, p_i, p_ie, p_do, p_de, sub_mat, ins_b)
    return validate_error_profile_v3(
        ErrorProfileV3(
            format=FORMAT_V3,
            source=f"promoted:{profile.source}",
            design_sha256=profile.design_sha256,
            controls_sha256=profile.controls_sha256,
            reads_used=profile.reads_used,
            query_bases=profile.query_bases,
            sub_count=profile.sub_count,
            ins_bases_by_ctx=(profile.ins_by_ctx[0], profile.ins_by_ctx[1], 0, 0, 0),
            ins_runs_by_ctx=(profile.ins_by_ctx[0], profile.ins_by_ctx[1], 0, 0, 0),
            del_bases_by_ctx=(profile.del_by_ctx[0], profile.del_by_ctx[1], 0, 0, 0),
            del_runs_by_ctx=(profile.del_by_ctx[0], profile.del_by_ctx[1], 0, 0, 0),
            sub_matrix=tuple(tuple(r.tolist()) for r in sub_mat),
            ins_base_probs=tuple(ins_b.tolist()),
            p_match=tuple(tuple(r.tolist()) for r in p_m),
            p_sub=tuple(tuple(r.tolist()) for r in p_s),
            p_ins_open=tuple(tuple(r.tolist()) for r in p_i),
            p_ins_ext=tuple(p_ie.tolist()),
            p_del_open=tuple(p_do.tolist()),
            p_del_ext=tuple(p_de.tolist()),
            r_indel_global=profile.r_indel_global,
            expected_nll=tuple(tuple(r.tolist()) for r in exp_nll),
            var_nll=tuple(tuple(r.tolist()) for r in var_nll),
        )
    )


def error_profile_sha256(profile: ErrorProfileV2 | ErrorProfileV3) -> str:
    payload = json.dumps(asdict(profile), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save_error_profile(profile: ErrorProfileV2 | ErrorProfileV3, path: str | Path) -> None:
    validate_error_profile(profile)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(asdict(profile), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_error_profile(path: str | Path) -> ErrorProfileV2 | ErrorProfileV3:
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    fmt = raw.get("format")
    if fmt == FORMAT_V3:
        for key in ("ins_bases_by_ctx", "ins_runs_by_ctx", "del_bases_by_ctx", "del_runs_by_ctx"):
            raw[key] = tuple(int(v) for v in raw[key])
        for key in ("ins_base_probs", "p_ins_ext", "p_del_open", "p_del_ext"):
            raw[key] = tuple(float(v) for v in raw[key])
        for key in ("sub_matrix", "p_match", "p_sub", "p_ins_open", "expected_nll", "var_nll"):
            raw[key] = tuple(tuple(float(v) for v in row) for row in raw[key])
        return validate_error_profile_v3(ErrorProfileV3(**raw))
    raw["ins_by_ctx"] = tuple(raw["ins_by_ctx"])
    raw["del_by_ctx"] = tuple(raw["del_by_ctx"])
    raw["p_del"] = tuple(raw["p_del"])
    for key in ("p_match", "p_sub", "p_ins", "expected_nll", "var_nll"):
        raw[key] = tuple(tuple(float(v) for v in row) for row in raw[key])
    return validate_error_profile(ErrorProfileV2(**raw))


def from_qc_profile_v1(profile_v1: dict[str, Any]) -> ErrorProfileV2:
    """Upgrade a recomb_eval.qc_profile.1 dictionary into a normalized ErrorProfileV2."""
    probs = np.asarray(profile_v1["probabilities"], dtype=float)
    if probs.shape != (2, 94):
        raise ValueError("Expected (2, 94) probabilities in qc_profile v1")
    subs = int(profile_v1["substitutions"])
    ins = [int(v) for v in profile_v1["insertions_by_context"]]
    dels = [int(v) for v in profile_v1["deletions_by_context"]]
    q_bases = int(profile_v1["query_bases"])

    total_ins = sum(ins)
    total_called_err = max(1, subs + total_ins)
    global_ins_share = total_ins / total_called_err

    p_sub = np.empty((2, 94), dtype=float)
    p_ins = np.empty((2, 94), dtype=float)
    for h in range(2):
        ctx_ins_share = min(0.85, max(0.05, global_ins_share * (1.25 if h == 1 and ins[1] > ins[0] else 0.85 if h == 0 and ins[1] > ins[0] else 1.0)))
        if total_ins == 0:
            ctx_ins_share = 0.01
        p_ins[h] = probs[h] * ctx_ins_share
        p_sub[h] = probs[h] * (1.0 - ctx_ins_share)

    p_m, p_s, p_i = _normalize_emissions(p_sub, p_ins)
    est_ref_per_ctx = max(1.0, 0.5 * (q_bases - total_ins + sum(dels)))
    p_del = np.clip(np.asarray([dels[0] / est_ref_per_ctx, dels[1] / est_ref_per_ctx], dtype=float), 1e-6, 0.25)
    r_indel = min(0.5, (total_ins + sum(dels)) / max(1, q_bases - total_ins + sum(dels)))
    exp_nll, var_nll = _compute_nll_moments(p_m, p_s, p_i, p_del)

    return validate_error_profile(
        ErrorProfileV2(
            format=FORMAT_V2,
            source="qc_profile_v1",
            design_sha256=profile_v1.get("design_sha256"),
            controls_sha256=profile_v1.get("controls_sha256"),
            reads_used=int(profile_v1["reads_used"]),
            query_bases=q_bases,
            sub_count=subs,
            ins_by_ctx=(ins[0], ins[1]),
            del_by_ctx=(dels[0], dels[1]),
            p_match=(tuple(p_m[0].tolist()), tuple(p_m[1].tolist())),
            p_sub=(tuple(p_s[0].tolist()), tuple(p_s[1].tolist())),
            p_ins=(tuple(p_i[0].tolist()), tuple(p_i[1].tolist())),
            p_del=(float(p_del[0]), float(p_del[1])),
            r_indel_global=float(r_indel),
            expected_nll=(tuple(exp_nll[0].tolist()), tuple(exp_nll[1].tolist())),
            var_nll=(tuple(var_nll[0].tolist()), tuple(var_nll[1].tolist())),
        )
    )


def _kmer_set(seq: bytes, k: int = 9) -> set[bytes]:
    if len(seq) < k:
        return set()
    return {seq[i:i + k] for i in range(len(seq) - k + 1)}


def fit_from_controls(
    reads,
    refs,
    labels: dict[str, str] | str | Path | None = None,
    prior_strength: float = 32.0,
    design_sha256: str | None = None,
    use_edlib: bool = True,
    ref_slices: dict[str, bytes] | None = None,
) -> ErrorProfileV2:
    """Fit ErrorProfileV2 directly from single-parent control reads."""
    constructs = (
        refs.constructs if hasattr(refs, "constructs")
        else list(refs.values()) if isinstance(refs, dict)
        else list(refs)
    )
    named = {c.construct_id: c.full_seq for c in constructs}
    parents = tuple(dict.fromkeys(named.values()))
    parent_kmers = {p: _kmer_set(p) for p in parents}

    assignments = None
    if isinstance(labels, (str, Path)):
        assignments = _labels(labels, named)
    elif isinstance(labels, dict):
        assignments = {}
        for rid, cid in labels.items():
            if cid not in named:
                raise ValueError(f"Unknown construct label {cid!r}")
            assignments[rid] = named[cid]

    edlib_mod = None
    if use_edlib:
        try:
            import edlib as _edlib
            edlib_mod = _edlib
        except ImportError:
            edlib_mod = None

    bp_aligner = None
    if edlib_mod is None:
        from Bio.Align import PairwiseAligner
        bp_aligner = PairwiseAligner(
            mode="global",
            match_score=0,
            mismatch_score=-1,
            open_gap_score=-1,
            extend_gap_score=-1,
        )

    digest = hashlib.sha256()
    seen: set[str] = set()
    total = np.zeros((2, 94), dtype=np.int64)
    subs = np.zeros_like(total)
    ins_q = np.zeros_like(total)
    ins_ctx = np.zeros(2, dtype=np.int64)
    del_ctx = np.zeros(2, dtype=np.int64)
    ref_opp_ctx = np.zeros(2, dtype=np.int64)
    reads_used = 0

    for r in reads:
        rid = r.read_id.decode() if isinstance(r.read_id, bytes) else r.read_id
        if rid in seen:
            raise ValueError(f"Duplicate control read ID {rid!r}")
        seen.add(rid)
        for field_bytes in (rid.encode("utf-8"), r.sequence, r.quality):
            digest.update(len(field_bytes).to_bytes(8, "big"))
            digest.update(field_bytes)

        seq_f = r.sequence.upper()
        seq_r = revcomp(seq_f)
        qual_f = r.quality
        qual_r = qual_f[::-1]

        if ref_slices is not None:
            if rid not in ref_slices:
                raise ValueError(f"Missing ref_slice for {rid!r}")
            cand_parents = (ref_slices[rid],)
        elif assignments is not None:
            if rid not in assignments:
                raise ValueError(f"Missing control label for {rid!r}")
            cand_parents = (assignments[rid],)
        elif len(parents) > 4:
            kf = _kmer_set(seq_f)
            kr = _kmer_set(seq_r)
            scored = sorted(
                (max(len(kf & parent_kmers[p]), len(kr & parent_kmers[p])), p)
                for p in parents
            )
            cand_parents = tuple(p for _, p in scored[-4:])
        else:
            cand_parents = parents

        best_dist = float("inf")
        best_choices: list[tuple[bytes, bytes, bytes, Any]] = []
        for parent in cand_parents:
            p_str = parent.decode("ascii") if bp_aligner is not None else None
            for s, q in ((seq_f, qual_f), (seq_r, qual_r)):
                if edlib_mod is not None:
                    res = edlib_mod.align(s, parent, mode="NW", task="distance")
                    dist = int(res["editDistance"])
                    payload = None
                else:
                    aln = bp_aligner.align(p_str, s.decode("ascii"))[0]
                    dist = int(round(-aln.score))
                    payload = aln.aligned
                if dist < best_dist:
                    best_dist = dist
                    best_choices = [(s, q, parent, payload)]
                elif dist == best_dist:
                    best_choices.append((s, q, parent, payload))

        distinct_parents = {p for _, _, p, _ in best_choices}
        if len(distinct_parents) != 1:
            continue

        seq, qual, parent, payload = best_choices[0]
        hp, q_arr = _features(seq, qual)
        if edlib_mod is not None:
            cigar = edlib_mod.align(seq, parent, mode="NW", task="path")["cigar"]
            _, is_sub, is_ins, deleted = _cigar_sub_ins_del(cigar, seq, parent)
        else:
            _, is_sub, is_ins, deleted = _aligned_events_biopython(payload, seq, parent)

        reads_used += 1
        np.add.at(total, (hp, q_arr), 1)
        np.add.at(subs, (hp[is_sub], q_arr[is_sub]), 1)
        np.add.at(ins_q, (hp[is_ins], q_arr[is_ins]), 1)
        ins_ctx += np.bincount(hp[is_ins], minlength=2)
        del_ctx += deleted
        ref_opp_ctx += np.bincount(_hp(parent), minlength=2)

    if not reads_used or not total.any():
        raise ValueError("No assessable single-parent control reads")

    total_sub = int(subs.sum())
    total_ins = int(ins_ctx.sum())
    total_err = max(1, total_sub + total_ins)
    sub_share = max(0.05, min(0.95, total_sub / total_err))
    ins_share = 1.0 - sub_share

    p_sub_raw = _pava_calibrate(total, subs, _RAW * sub_share, prior_strength)
    p_ins_raw = _pava_calibrate(total, ins_q, _RAW * ins_share, prior_strength)
    p_m, p_s, p_i = _normalize_emissions(p_sub_raw, p_ins_raw)

    p_del = np.clip(del_ctx / np.maximum(1, ref_opp_ctx), 1e-6, 0.25)
    total_ref_bases = int(ref_opp_ctx.sum())
    r_indel = min(0.5, (total_ins + int(del_ctx.sum())) / max(1, total_ref_bases))
    exp_nll, var_nll = _compute_nll_moments(p_m, p_s, p_i, p_del)

    return validate_error_profile(
        ErrorProfileV2(
            format=FORMAT_V2,
            source="controls",
            design_sha256=design_sha256,
            controls_sha256=digest.hexdigest(),
            reads_used=reads_used,
            query_bases=int(total.sum()),
            sub_count=total_sub,
            ins_by_ctx=(int(ins_ctx[0]), int(ins_ctx[1])),
            del_by_ctx=(int(del_ctx[0]), int(del_ctx[1])),
            p_match=(tuple(p_m[0].tolist()), tuple(p_m[1].tolist())),
            p_sub=(tuple(p_s[0].tolist()), tuple(p_s[1].tolist())),
            p_ins=(tuple(p_i[0].tolist()), tuple(p_i[1].tolist())),
            p_del=(float(p_del[0]), float(p_del[1])),
            r_indel_global=float(r_indel),
            expected_nll=(tuple(exp_nll[0].tolist()), tuple(exp_nll[1].tolist())),
            var_nll=(tuple(var_nll[0].tolist()), tuple(var_nll[1].tolist())),
        )
    )


def fit_from_controls_v3(
    reads,
    refs,
    labels: dict[str, str] | str | Path | None = None,
    prior_strength: float = 32.0,
    design_sha256: str | None = None,
    use_edlib: bool = True,
    ref_slices: dict[str, bytes] | None = None,
    semiglobal: bool = False,
    min_core_cov: float = 0.80,
    max_edit_rate: float = 0.25,
) -> ErrorProfileV3:
    """Fit context-rich affine-gap ErrorProfileV3 from single-parent controls.

    When ``semiglobal=True``, free query overhangs outside the aligned parent core
    are trimmed so sequencing adapters do not corrupt indel statistics.
    """
    constructs = (
        refs.constructs if hasattr(refs, "constructs")
        else list(refs.values()) if isinstance(refs, dict)
        else list(refs)
    )
    named = {c.construct_id: c.full_seq for c in constructs}
    parents = tuple(dict.fromkeys(named.values()))
    parent_kmers = {p: _kmer_set(p) for p in parents}

    assignments = None
    if isinstance(labels, (str, Path)):
        assignments = _labels(labels, named)
    elif isinstance(labels, dict):
        assignments = {}
        for rid, cid in labels.items():
            if cid not in named:
                raise ValueError(f"Unknown construct label {cid!r}")
            assignments[rid] = named[cid]

    edlib_mod = None
    if use_edlib and not semiglobal:
        try:
            import edlib as _edlib
            edlib_mod = _edlib
        except ImportError:
            edlib_mod = None

    bp_aligner = None
    if edlib_mod is None:
        from Bio.Align import PairwiseAligner
        if semiglobal:
            bp_aligner = PairwiseAligner(
                mode="global",
                match_score=0,
                mismatch_score=-1,
                open_gap_score=-1,
                extend_gap_score=-1,
                end_insertion_score=0,
                end_deletion_score=-1,
            )
        else:
            bp_aligner = PairwiseAligner(
                mode="global",
                match_score=0,
                mismatch_score=-1,
                open_gap_score=-1,
                extend_gap_score=-1,
            )

    digest = hashlib.sha256()
    seen: set[str] = set()
    total = np.zeros((5, 94), dtype=np.int64)
    subs = np.zeros_like(total)
    ins_open_q = np.zeros_like(total)
    ins_bases_ctx = np.zeros(5, dtype=np.int64)
    ins_runs_ctx = np.zeros(5, dtype=np.int64)
    del_bases_ctx = np.zeros(5, dtype=np.int64)
    del_runs_ctx = np.zeros(5, dtype=np.int64)
    ref_opp_ctx = np.zeros(5, dtype=np.int64)
    sub_mat_acc = np.zeros((4, 4), dtype=np.int64)
    ins_base_acc = np.zeros(4, dtype=np.int64)
    reads_used = 0

    for r in reads:
        rid = r.read_id.decode() if isinstance(r.read_id, bytes) else r.read_id
        if rid in seen:
            raise ValueError(f"Duplicate control read ID {rid!r}")
        seen.add(rid)
        for field_bytes in (rid.encode("utf-8"), r.sequence, r.quality):
            digest.update(len(field_bytes).to_bytes(8, "big"))
            digest.update(field_bytes)

        seq_f = r.sequence.upper()
        if semiglobal and (len(seq_f) < 100 or seq_f.strip(b"ACGTN")):
            continue
        seq_r = revcomp(seq_f)
        qual_f = r.quality
        qual_r = qual_f[::-1]

        if ref_slices is not None:
            if rid not in ref_slices:
                raise ValueError(f"Missing ref_slice for {rid!r}")
            cand_parents = (ref_slices[rid],)
        elif assignments is not None:
            if rid not in assignments:
                raise ValueError(f"Missing control label for {rid!r}")
            cand_parents = (assignments[rid],)
        elif len(parents) > 4:
            kf = _kmer_set(seq_f)
            kr = _kmer_set(seq_r)
            scored = sorted(
                (max(len(kf & parent_kmers[p]), len(kr & parent_kmers[p])), p)
                for p in parents
            )
            best_hits = scored[-1][0]
            if semiglobal and best_hits < 6:
                continue
            cand_parents = tuple(p for _, p in scored[-4:])
        else:
            cand_parents = parents

        best_dist = float("inf")
        best_choices: list[tuple[bytes, bytes, bytes, Any]] = []
        for parent in cand_parents:
            p_str = parent.decode("ascii") if bp_aligner is not None else None
            for s, q in ((seq_f, qual_f), (seq_r, qual_r)):
                if edlib_mod is not None:
                    res = edlib_mod.align(s, parent, mode="NW", task="distance")
                    dist = int(res["editDistance"])
                    payload = None
                else:
                    aln = bp_aligner.align(p_str, s.decode("ascii"))[0]
                    dist = int(round(-aln.score))
                    payload = aln.aligned
                if dist < best_dist:
                    best_dist = dist
                    best_choices = [(s, q, parent, payload)]
                elif dist == best_dist:
                    best_choices.append((s, q, parent, payload))

        distinct_parents = {p for _, _, p, _ in best_choices}
        if len(distinct_parents) != 1:
            continue

        seq, qual, parent, payload = best_choices[0]
        if len(qual) != len(seq):
            raise ValueError("Sequence and quality lengths differ")
        if edlib_mod is not None:
            cigar = edlib_mod.align(seq, parent, mode="NW", task="path")["cigar"]
            ev = _cigar_sub_ins_del_v3(cigar, seq, parent)
        else:
            ev = _aligned_events_biopython_v3(payload, seq, parent, semiglobal=semiglobal)
            if ev is None:
                continue

        if semiglobal:
            ref_cov = (ev["r_hi"] - ev["r_lo"]) / max(1, len(parent))
            core_len = max(1, ev["r_hi"] - ev["r_lo"])
            if ref_cov < min_core_cov or (best_dist / core_len) > max_edit_rate:
                continue

        subseq = seq[ev["q_lo"]:ev["q_hi"]]
        subqual = qual[ev["q_lo"]:ev["q_hi"]]
        if not subseq:
            continue
        hp5 = hp_len_bins(subseq)
        q_arr = np.frombuffer(subqual, dtype=np.uint8) - 33
        if q_arr.min() < 0 or q_arr.max() > 93:
            raise ValueError("Invalid Phred+33 quality")

        is_sub = ev["is_sub"]
        is_ins = ev["is_ins"]
        is_ins_open = ev["is_ins_open"]

        reads_used += 1
        np.add.at(total, (hp5, q_arr), 1)
        np.add.at(subs, (hp5[is_sub], q_arr[is_sub]), 1)
        np.add.at(ins_open_q, (hp5[is_ins_open], q_arr[is_ins_open]), 1)
        ins_bases_ctx += np.bincount(hp5[is_ins], minlength=5)
        ins_runs_ctx += np.bincount(hp5[is_ins_open], minlength=5)
        del_bases_ctx += ev["del_bases"]
        del_runs_ctx += ev["del_runs"]
        ref_opp_ctx += ev["ref_opp"]
        sub_mat_acc += ev["sub_mat"]

        ins_seq = np.frombuffer(subseq, dtype=np.uint8)[is_ins]
        for b_idx, code in enumerate(_IDX_BASES):
            ins_base_acc[b_idx] += int(np.sum(ins_seq == code))

    if not reads_used or not total.any():
        raise ValueError("No assessable single-parent control reads")

    total_sub = int(subs.sum())
    total_ins_runs = int(ins_runs_ctx.sum())
    total_ins_bases = int(ins_bases_ctx.sum())
    total_err = max(1, total_sub + total_ins_runs)
    sub_share = max(0.05, min(0.95, total_sub / total_err))
    ins_open_share = 1.0 - sub_share

    p_sub_raw = _pava_calibrate(total, subs, _RAW * sub_share, prior_strength)
    p_ins_open_raw = _pava_calibrate(total, ins_open_q, _RAW * ins_open_share, prior_strength)
    p_m, p_s, p_io = _normalize_emissions(p_sub_raw, p_ins_open_raw)

    # Empirical affine gap extension probabilities shrunk toward global run length.
    global_ins_len = max(1.0, total_ins_bases / max(1, total_ins_runs))
    prior_runs = 8.0
    p_ins_ext = np.empty(5, dtype=float)
    for h in range(5):
        eff_r = ins_runs_ctx[h] + prior_runs
        eff_b = ins_bases_ctx[h] + prior_runs * global_ins_len
        p_ins_ext[h] = float(np.clip(1.0 - eff_r / max(eff_r, eff_b), 0.05, 0.85))

    total_del_runs = int(del_runs_ctx.sum())
    total_del_bases = int(del_bases_ctx.sum())
    global_del_len = max(1.0, total_del_bases / max(1, total_del_runs))
    p_del_ext = np.empty(5, dtype=float)
    for h in range(5):
        eff_r = del_runs_ctx[h] + prior_runs
        eff_b = del_bases_ctx[h] + prior_runs * global_del_len
        p_del_ext[h] = float(np.clip(1.0 - eff_r / max(eff_r, eff_b), 0.05, 0.85))

    global_del_rate = total_del_runs / max(1, int(ref_opp_ctx.sum()))
    p_del_open = np.clip(
        (del_runs_ctx + prior_runs * global_del_rate) / (np.maximum(1, ref_opp_ctx) + prior_runs),
        1e-6,
        0.35,
    )

    sub_matrix = np.zeros((4, 4), dtype=float)
    for r_i in range(4):
        row = sub_mat_acc[r_i].astype(float) + 1.0
        row[r_i] = 0.0
        sub_matrix[r_i] = row / float(row.sum())

    ins_b_arr = ins_base_acc.astype(float) + 1.0
    ins_base_probs = ins_b_arr / float(ins_b_arr.sum())

    total_ref_bases = int(ref_opp_ctx.sum())
    r_indel = min(0.5, (total_ins_bases + total_del_bases) / max(1, total_ref_bases))
    exp_nll, var_nll = _compute_nll_moments_v3(
        p_m, p_s, p_io, p_ins_ext, p_del_open, p_del_ext, sub_matrix, ins_base_probs
    )

    return validate_error_profile_v3(
        ErrorProfileV3(
            format=FORMAT_V3,
            source="controls_v3_semiglobal" if semiglobal else "controls_v3",
            design_sha256=design_sha256,
            controls_sha256=digest.hexdigest(),
            reads_used=reads_used,
            query_bases=int(total.sum()),
            sub_count=total_sub,
            ins_bases_by_ctx=tuple(int(v) for v in ins_bases_ctx),
            ins_runs_by_ctx=tuple(int(v) for v in ins_runs_ctx),
            del_bases_by_ctx=tuple(int(v) for v in del_bases_ctx),
            del_runs_by_ctx=tuple(int(v) for v in del_runs_ctx),
            sub_matrix=tuple(tuple(row.tolist()) for row in sub_matrix),
            ins_base_probs=tuple(ins_base_probs.tolist()),
            p_match=tuple(tuple(row.tolist()) for row in p_m),
            p_sub=tuple(tuple(row.tolist()) for row in p_s),
            p_ins_open=tuple(tuple(row.tolist()) for row in p_io),
            p_ins_ext=tuple(float(v) for v in p_ins_ext),
            p_del_open=tuple(float(v) for v in p_del_open),
            p_del_ext=tuple(float(v) for v in p_del_ext),
            r_indel_global=float(r_indel),
            expected_nll=tuple(tuple(row.tolist()) for row in exp_nll),
            var_nll=tuple(tuple(row.tolist()) for row in var_nll),
        )
    )
