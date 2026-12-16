"""Unified Pair-HMM breakpoint cut localizer (v2 linear and v3 affine-gap) with HPD credible sets."""

from __future__ import annotations

import math
from statistics import median
from typing import Any

import numpy as np

from . import bp_lattice
from . import bp_walk_cut as cut
from .error_profile import ErrorProfileV2, ErrorProfileV3, as_v3, hp_len_bins, validate_error_profile
from .params import LEGACY_V041, resolve_params
from .qc_profile import _hp


_BASE_LUT = [-1] * 256
for _ch, _idx in ((ord("A"), 0), (ord("C"), 1), (ord("G"), 2), (ord("T"), 3)):
    _BASE_LUT[_ch] = _idx
    _BASE_LUT[_ch + 32] = _idx


def adaptive_drift(
    window_len: int,
    r_indel: float,
    min_drift: int = 7,
    z_drift: float = 4.0,
    max_drift: int = 40,
) -> int:
    """Geometry- and indel-rate-derived alignment band half-width."""
    expected = max(0.0, float(window_len) * max(0.0, float(r_indel)))
    bound = math.ceil(expected + z_drift * math.sqrt(max(1.0, expected)))
    return min(max_drift, max(min_drift, bound))


def _arm_hmm(
    seq: bytes,
    qual: bytes,
    parent: bytes,
    p_match: tuple[tuple[float, ...], tuple[float, ...]],
    p_sub: tuple[tuple[float, ...], tuple[float, ...]],
    p_ins: tuple[tuple[float, ...], tuple[float, ...]],
    p_del: tuple[float, float],
    drift: int,
):
    """Scaled forward Pair-HMM prefix endpoint weights (v2 linear gap)."""
    if len(seq) != len(qual):
        raise ValueError("arm sequence and quality lengths differ")
    if not seq:
        yield 0.0, {0: 1.0}
        return

    q_hp = _hp(seq)
    r_hp = _hp(parent)
    q_arr = np.frombuffer(qual, dtype=np.uint8) - 33

    max_j0 = min(drift, len(parent))
    row: dict[int, float] = {0: 1.0}
    for j in range(1, max_j0 + 1):
        row[j] = row[j - 1] * p_del[int(r_hp[j - 1])]
    scale = 0.0
    yield scale, row

    keep_del = (1.0 - p_del[0], 1.0 - p_del[1])
    for i in range(1, len(seq) + 1):
        base = seq[i - 1]
        qh = int(q_hp[i - 1])
        qq = int(q_arr[i - 1])
        pm = p_match[qh][qq]
        ps3 = p_sub[qh][qq] / 3.0
        pi4 = p_ins[qh][qq] / 4.0

        prev, row = row, {}
        lo_j = max(0, i - drift)
        hi_j = min(len(parent), i + drift)
        for j in range(lo_j, hi_j + 1):
            val = prev.get(j, 0.0) * pi4
            if j:
                rh = int(r_hp[j - 1])
                emit = pm if base == parent[j - 1] else ps3
                val += prev.get(j - 1, 0.0) * keep_del[rh] * emit + row.get(j - 1, 0.0) * p_del[rh]
            row[j] = val

        peak = max(row.values(), default=0.0)
        if peak > 0.0:
            inv_peak = 1.0 / peak
            row = {j: v * inv_peak for j, v in row.items() if v > 0.0}
            scale += math.log(peak)
        else:
            row = {}
        yield scale, row


def _arm_bins(seq):
    # Noncanonical symbols break runs, including repeated ambiguous bases.
    return hp_len_bins(seq.translate(_HP_TRANSLATION))


_HP_TRANSLATION = bytes(i if b >= 0 else ord("N") for i, b in enumerate(_BASE_LUT))


def _arm_hmm_affine(
    seq: bytes,
    qual: bytes,
    parent: bytes,
    profile: ErrorProfileV3,
    drift: int,
    *, use_cpp: bool | None = None,
):
    """Fast scaled 3-state (M/I/D) banded affine-gap forward Pair-HMM."""
    n = len(seq)
    if n != len(qual):
        raise ValueError("arm sequence and quality lengths differ")
    if not n:
        yield 0.0, {0: 1.0}
        return

    if use_cpp is not False and drift >= 1 and bp_lattice.has_hmm_accel():
        yield from bp_lattice.hmm_arm_affine_cpp(seq, qual, parent, profile, drift)
        return
    lp_len = len(parent)
    q_hp5 = _arm_bins(seq).tolist()
    r_hp5 = _arm_bins(parent).tolist()
    q_arr = (np.frombuffer(qual, dtype=np.uint8) - 33).tolist()
    seq_b = [_BASE_LUT[b] for b in seq]
    ref_b = [_BASE_LUT[b] for b in parent]

    p_m = profile.p_match
    p_s = profile.p_sub
    p_io = profile.p_ins_open
    p_ie = profile.p_ins_ext
    p_do = profile.p_del_open
    p_de = profile.p_del_ext
    keep_m_d = [1.0 - v for v in p_do]
    exit_i = [1.0 - v for v in p_ie]
    exit_d = [1.0 - v for v in p_de]
    sub_mat = profile.sub_matrix
    ins_bp = profile.ins_base_probs

    prev_lo = 0
    max_j0 = min(drift, lp_len)
    w0 = max_j0 + 1
    prev_M = [0.0] * w0
    prev_I = [0.0] * w0
    prev_D = [0.0] * w0
    prev_M[0] = 1.0
    if max_j0 >= 1:
        prev_D[1] = p_do[r_hp5[0]]
        for j in range(2, max_j0 + 1):
            prev_D[j] = prev_D[j - 1] * p_de[r_hp5[j - 1]]
    scale = 0.0
    yield scale, {j: prev_M[j] + prev_D[j] for j in range(w0) if (prev_M[j] + prev_D[j]) > 0.0}

    prev_W = w0
    for i in range(1, n + 1):
        qb = seq_b[i - 1]
        qh = q_hp5[i - 1]
        pqh = q_hp5[i - 2] if i >= 2 else 0
        qq = q_arr[i - 1]

        pm = p_m[qh][qq]
        ps_val = p_s[qh][qq]
        pio = p_io[qh][qq]
        pie_prev = p_ie[pqh]
        ex_i_prev = exit_i[pqh]
        ins_e = ins_bp[qb] if qb >= 0 else 0.25

        lo_j = max(0, i - drift)
        hi_j = min(lp_len, i + drift)
        W = hi_j - lo_j + 1
        cur_M = [0.0] * W
        cur_I = [0.0] * W
        cur_D = [0.0] * W
        row_tot = [0.0] * W

        for k in range(W):
            j = lo_j + k
            pk_same = j - prev_lo
            if 0 <= pk_same < prev_W:
                # Transition to I: from M (with (1 - p_del_open)) or extend I
                # Use adjacent ref context when available; fall back to 0 at boundary.
                rh_cur = r_hp5[j - 1] if j > 0 else 0
                cur_I[k] = (
                    prev_M[pk_same] * keep_m_d[rh_cur] * pio + prev_I[pk_same] * pie_prev
                ) * ins_e

            if j > 0:
                pk_diag = (j - 1) - prev_lo
                rh = r_hp5[j - 1]
                if 0 <= pk_diag < prev_W:
                    rb = ref_b[j - 1]
                    if qb >= 0 and rb >= 0:
                        emit = pm if qb == rb else ps_val * sub_mat[rb][qb]
                    else:
                        emit = pm if seq[i - 1] == parent[j - 1] else ps_val / 3.0
                    prh = r_hp5[j - 2] if j >= 2 else 0
                    cur_M[k] = (
                        prev_M[pk_diag] * keep_m_d[rh]
                        + prev_I[pk_diag] * ex_i_prev
                        + prev_D[pk_diag] * exit_d[prh]
                    ) * emit
                if k > 0:
                    cur_D[k] = cur_M[k - 1] * p_do[rh] + cur_D[k - 1] * p_de[rh]

            tot = cur_M[k] + cur_I[k] + cur_D[k]
            row_tot[k] = tot

        peak = max(row_tot) if row_tot else 0.0
        if peak > 0.0:
            inv_peak = 1.0 / peak
            cur_M = [v * inv_peak for v in cur_M]
            cur_I = [v * inv_peak for v in cur_I]
            cur_D = [v * inv_peak for v in cur_D]
            row_dict = {lo_j + k: v * inv_peak for k, v in enumerate(row_tot) if v > 0.0}
            scale += math.log(peak)
        else:
            row_dict = {}

        yield scale, row_dict
        prev_M, prev_I, prev_D = cur_M, cur_I, cur_D
        prev_lo, prev_W = lo_j, W


def _kind(delta: float, ret_thresh: float, skip_thresh: float) -> str:
    return "return" if delta <= ret_thresh else "skip" if delta >= skip_thresh else "ordered"


def _boundary_offsets(slots: tuple[tuple[int, int], ...], lo: int, hi: int) -> dict[int, tuple[float, int | None]]:
    boundaries = [x for x, _ in slots[1:]]
    radius = min(24.0, median(b - a for a, b in slots) / 2.0)
    out: dict[int, tuple[float, int | None]] = {}
    for v in range(lo, hi + 1):
        offset = v - min(boundaries, key=lambda x: (abs(v - x), x))
        out[v] = cut._axis(slots, v), offset if abs(offset) <= radius else None
    return out


def _equiv_class_flags(
    lp: bytes,
    rp: bytes,
    lb_set: set[int],
    rb_set: set[int],
    lv: int,
    rv: int,
    cache: dict[tuple[int, int], tuple[int, bool, bool]],
) -> tuple[int, bool, bool]:
    """Return (equiv_width, has_boundary_shift, has_internal_shift) for native cut (lv, rv)."""
    key = (lv, rv)
    cached = cache.get(key)
    if cached is not None:
        return cached
    lo = hi = 0
    while lv + lo > 0 and rv + lo > 0 and lp[lv + lo - 1] == rp[rv + lo - 1]:
        lo -= 1
    while lv + hi < len(lp) and rv + hi < len(rp) and lp[lv + hi] == rp[rv + hi]:
        hi += 1
    has_bnd = False
    has_int = False
    for d in range(lo, hi + 1):
        if (lv + d) in lb_set and (rv + d) in rb_set:
            has_bnd = True
        else:
            has_int = True
        if has_bnd and has_int:
            break
    val = (hi - lo + 1, has_bnd, has_int)
    cache[key] = val
    return val


def _consensus_gof_moments(seq_bytes: bytes, qual_bytes: bytes, prof3: ErrorProfileV3,
                           rho: float) -> tuple[float, float]:
    """Floor the variance of consensus residuals without changing HMM emissions."""
    caps = []
    for hp in range(5):
        p_sys = max(1e-4, min(0.05, rho * (prof3.p_del_open[hp] + prof3.p_sub[hp][20] + 0.02)))
        caps.append(max(14, min(30, round(-10.0 * math.log10(p_sys)))))

    mu = excess = var = 0.0
    for h, q in zip(_arm_bins(seq_bytes), qual_bytes, strict=True):
        q_idx = q - 33
        q_var = min(q_idx, caps[h])
        expected = prof3.expected_nll[h]
        variance = prof3.var_nll[h]
        mu += expected[q_idx]
        excess += max(0.0, expected[q_var] - expected[q_idx])
        var += max(variance[q_idx], variance[q_var])
    return mu + 0.25 * rho * excess, var


def _score_window(
    lp: bytes,
    ls: tuple[tuple[int, int], ...],
    rp: bytes,
    rs: tuple[tuple[int, int], ...],
    left_name: str,
    right_name: str,
    seq: bytes,
    q_bytes: bytes,
    start: int,
    end: int,
    y: int,
    x: int,
    exact_l: int,
    exact_r: int,
    profile: ErrorProfileV2 | ErrorProfileV3,
    kind: str,
    gap: float,
    *,
    hpd_mass: float = 0.99,
    junction_hpd_mass: float = 0.95,
    gof_z_max: float | None = 6.0,
    anchor_relax_bp: int = 0,
    max_unanchored_len: int = 250,
    max_hpd_width: int | None = 45,
    min_drift: int = 7,
    z_drift: float = 4.0,
    max_drift: int = 40,
    affine: bool = True,
    use_cpp: bool | None = None,
    is_consensus: bool = False,
    overdisp_rho: float | None = None,
    params=None,
) -> dict[str, Any]:
    cfg = resolve_params(params)
    pf = cfg.path_fusion

    ret_t, skip_t = cut._thresholds(ls, rs, pf)
    unit = cut._slot_unit(ls, rs)
    axis_factor = 1.0 if unit is None else unit / cut._AXIS_UNIT
    out: dict[str, Any] = dict(
        left=left_name,
        right=right_name,
        point=None,
        ranges=[],
        native=None,
        kind=kind,
        status="invalid_anchors",
        gap=gap,
        posterior={},
        raw_support=None,
        gof_z=None,
        hpd_mass_achieved=None,
        drift_used=None,
        candidates_detail={},
        hpd_width=None,
        equiv_width=None,
        native_junction=None,
        junction_mass=None,
        internal_mass=None,
        hpd_has_junction=None,
        hpd_has_internal=None,
    )

    n = end - start
    if n < 0:
        return out
    if kind == "ordered" and left_name == right_name:
        out["status"] = "collinear"
        return out
    if n > max_unanchored_len:
        out["status"] = "long_gap"
        return out

    win_lo = start - exact_l
    win_hi = end + exact_r
    origin = y - exact_l
    limit = x + exact_r
    lo_cand = max(win_lo, start - anchor_relax_bp)
    hi_cand = min(win_hi, end + anchor_relax_bp)
    if lo_cand > hi_cand or win_lo < 0 or win_hi > len(seq) or origin < 0 or limit > len(rp):
        return out

    win_seq = seq[win_lo:win_hi]
    win_qual = q_bytes[win_lo:win_hi]
    drift = adaptive_drift(len(win_seq), profile.r_indel_global, min_drift=min_drift, z_drift=z_drift, max_drift=max_drift)
    out["drift_used"] = drift
    span = len(win_seq) + drift

    use_v3 = isinstance(profile, ErrorProfileV3)
    lc = _boundary_offsets(ls, origin, min(len(lp), origin + span))
    rc = _boundary_offsets(rs, max(0, limit - span), limit)
    lb_set = {pos for pos, _ in ls[1:]}
    rb_set = {pos for pos, _ in rs[1:]}
    equiv_cache: dict[tuple[int, int], tuple[int, bool, bool]] = {}

    native_window = (use_v3 and affine and use_cpp is not False and drift >= 1
                     and bp_lattice.has_hmm_window_accel())
    if native_window:
        cuts, mu, var, hpd_bnd, hpd_int = bp_lattice.hmm_cut_window_affine_cpp(
            win_seq, win_qual, drift, lp, origin, lc, lb_set, rp, limit, rc, rb_set,
            lo_cand - win_lo, hi_cand - win_lo, kind, ret_t, skip_t, axis_factor,
            junction_hpd_mass, profile)
        details = {win_lo + off: det for off, det in cuts.items()}
        log_mass = {p: det["log_mass"] for p, det in details.items()}
        for p, det in details.items():
            lv, rv = det["native"]
            det["discrepancy"] = abs((lv - y) - (p - start)) + abs((x - rv) - (end - p))
    else:
        if use_v3 and affine:
            prof3 = profile
            left_arm = list(_arm_hmm_affine(win_seq, win_qual, lp[origin:origin + span], prof3, drift, use_cpp=use_cpp))
            right_arm = list(_arm_hmm_affine(win_seq[::-1], win_qual[::-1], rp[max(0, limit - span):limit][::-1], prof3, drift, use_cpp=use_cpp))
        elif use_v3:
            prof3 = profile
            p_m2 = (prof3.p_match[0], prof3.p_match[1])
            p_s2 = (prof3.p_sub[0], prof3.p_sub[1])
            p_i2 = (prof3.p_ins_open[0], prof3.p_ins_open[1])
            p_d2 = (prof3.p_del_open[0], prof3.p_del_open[1])
            left_arm = list(_arm_hmm(win_seq, win_qual, lp[origin:origin + span], p_m2, p_s2, p_i2, p_d2, drift))
            right_arm = list(_arm_hmm(win_seq[::-1], win_qual[::-1], rp[max(0, limit - span):limit][::-1], p_m2, p_s2, p_i2, p_d2, drift))
        else:
            left_arm = list(_arm_hmm(
                win_seq, win_qual, lp[origin:origin + span],
                profile.p_match, profile.p_sub, profile.p_ins, profile.p_del, drift,
            ))
            right_arm = list(_arm_hmm(
                win_seq[::-1], win_qual[::-1], rp[max(0, limit - span):limit][::-1],
                profile.p_match, profile.p_sub, profile.p_ins, profile.p_del, drift,
            ))

        log_mass: dict[int, float] = {}
        details: dict[int, dict[str, Any]] = {}
        native_log_mass: dict[tuple[int, int], float] = {}
        for p in range(lo_cand, hi_cand + 1):
            sl, wl = left_arm[p - win_lo]
            sr, wr = right_arm[win_hi - p]
            if not wl or not wr:
                continue
            mass = 0.0
            pure_j_mass = 0.0
            best_joint = -1.0
            best_pair = None
            best_coherent = False
            best_boundary = False
            pair_mass: dict[tuple[int, int], float] = {}
            for jl, lw in wl.items():
                lv = origin + jl
                la, ld = lc[lv]
                l_bnd = lv in lb_set
                for jr, rw in wr.items():
                    rv = limit - jr
                    ra, rd = rc[rv]
                    if _kind((ra - la) * axis_factor, ret_t, skip_t) != kind:
                        continue
                    joint = lw * rw
                    mass += joint
                    pair_mass[(lv, rv)] = pair_mass.get((lv, rv), 0.0) + joint
                    eq_w, eq_bnd, eq_int = _equiv_class_flags(lp, rp, lb_set, rb_set, lv, rv, equiv_cache)
                    if eq_bnd and not eq_int:
                        pure_j_mass += joint
                    if joint > best_joint:
                        best_joint = joint
                        best_pair = [lv, rv]
                        best_coherent = ld is not None and ld == rd
                        best_boundary = l_bnd and (rv in rb_set)
            if mass > 0.0 and best_pair is not None:
                lm = sl + sr + math.log(mass)
                log_mass[p] = lm
                for n_pair, nm in pair_mass.items():
                    if nm > 0.0:
                        nlm = sl + sr + math.log(nm)
                        prev_nlm = native_log_mass.get(n_pair)
                        if prev_nlm is None:
                            native_log_mass[n_pair] = nlm
                        else:
                            hi_v, lo_v = (prev_nlm, nlm) if prev_nlm >= nlm else (nlm, prev_nlm)
                            native_log_mass[n_pair] = hi_v + math.log1p(math.exp(lo_v - hi_v))
                l_native, r_native = best_pair
                disc = abs((l_native - y) - (p - start)) + abs((x - r_native) - (end - p))
                details[p] = {
                    "log_mass": lm,
                    "native": best_pair,
                    "coherent": best_coherent,
                    "boundary": best_boundary,
                    "discrepancy": disc,
                    "pure_j_frac": pure_j_mass / mass,
                }

    if not log_mass:
        out["status"] = "high_cost"
        return out

    max_log = max(log_mass.values())
    if win_seq:
        if is_consensus and use_v3:
            rho = cfg.clustering.consensus_overdisp_rho if overdisp_rho is None else overdisp_rho
            mu, var = _consensus_gof_moments(win_seq, win_qual, profile, rho)
        elif not native_window:
            w_hp = _arm_bins(win_seq) if use_v3 else _hp(win_seq)
            w_q = np.frombuffer(win_qual, dtype=np.uint8) - 33
            mu = float(sum(profile.expected_nll[int(h)][int(q)] for h, q in zip(w_hp, w_q)))
            var = float(sum(profile.var_nll[int(h)][int(q)] for h, q in zip(w_hp, w_q)))
        gof_z = (-max_log - mu) / math.sqrt(max(1e-9, var))
    else:
        gof_z = 0.0
    out["gof_z"] = gof_z
    if gof_z_max is not None and gof_z > gof_z_max:
        out["status"] = "high_cost"
        return out

    log_z = max_log + math.log(sum(math.exp(v - max_log) for v in log_mass.values()))
    post = {p: math.exp(v - log_z) for p, v in log_mass.items()}

    ordered_pts = sorted(post, key=lambda p: (-post[p], p))
    hpd_pts: list[int] = []
    cum = 0.0
    cutoff_prob = None
    for p in ordered_pts:
        prob = post[p]
        if cum >= hpd_mass and cutoff_prob is not None and prob < cutoff_prob - 1e-12:
            break
        hpd_pts.append(p)
        cum += prob
        if cum >= hpd_mass and cutoff_prob is None:
            cutoff_prob = prob

    if max_hpd_width is not None and len(hpd_pts) > max_hpd_width:
        out["status"] = "diffuse"
        return out

    top_pts = [p for p, v in log_mass.items() if v >= max_log - 1e-12]
    top_modes = cut._runs(top_pts)
    lo_m, hi_m = max(top_modes, key=lambda run: (run[1] - run[0], -run[0]))
    point = (lo_m + hi_m) // 2
    if point not in details:
        point = max(top_pts, key=lambda p: (post[p], -p))

    j_mass = 0.0
    for p, det in details.items():
        det["post"] = post[p]
        j_mass += post[p] * det["pure_j_frac"]

    # Equivalence-class-aware HPD over native (lv, rv) cut pairs
    if not native_window:
        n_max = max(native_log_mass.values())
        n_log_z = n_max + math.log(sum(math.exp(v - n_max) for v in native_log_mass.values()))
        n_post = {npair: math.exp(v - n_log_z) for npair, v in native_log_mass.items()}
        ordered_pairs = sorted(n_post, key=lambda npair: (-n_post[npair], npair))
        hpd_bnd = False
        hpd_int = False
        n_cum = 0.0
        n_cutoff = None
        for npair in ordered_pairs:
            prob = n_post[npair]
            if n_cum >= junction_hpd_mass and n_cutoff is not None and prob < n_cutoff - 1e-12:
                break
            _, eq_bnd, eq_int = _equiv_class_flags(lp, rp, lb_set, rb_set, npair[0], npair[1], equiv_cache)
            hpd_bnd |= eq_bnd
            hpd_int |= eq_int
            n_cum += prob
            if n_cum >= junction_hpd_mass and n_cutoff is None:
                n_cutoff = prob

    map_native = details[point]["native"]
    map_eq_w, _, _ = _equiv_class_flags(lp, rp, lb_set, rb_set, map_native[0], map_native[1], equiv_cache)
    map_bnd = map_native[0] in lb_set and map_native[1] in rb_set

    out.update(
        status="ok",
        point=point,
        ranges=cut._runs(hpd_pts),
        native=list(map_native),
        posterior=post,
        raw_support=post[point],
        hpd_mass_achieved=cum,
        candidates_detail=details,
        hpd_width=len(hpd_pts),
        equiv_width=map_eq_w,
        native_junction=bool(map_bnd),
        junction_mass=float(min(1.0, max(0.0, j_mass))),
        internal_mass=float(min(1.0, max(0.0, 1.0 - j_mass))),
        hpd_has_junction=hpd_bnd,
        hpd_has_internal=hpd_int,
    )
    return out


def localize_hmm(
    refs: dict[str, Any],
    seq: bytes,
    qual: bytes,
    a: dict[str, Any],
    b: dict[str, Any],
    profile: ErrorProfileV2 | ErrorProfileV3,
    *,
    hpd_mass: float = 0.99,
    junction_hpd_mass: float = 0.95,
    gof_z_max: float | None = 6.0,
    anchor_relax_bp: int = 0,
    max_unanchored_len: int = 250,
    max_hpd_width: int | None = 45,
    min_drift: int = 7,
    z_drift: float = 4.0,
    max_drift: int = 40,
    affine: bool = True,
    use_cpp: bool | None = None,
    spaced_donor: str | None = None,
    is_consensus: bool = False,
    overdisp_rho: float | None = None,
    params=None,
) -> dict[str, Any]:
    """Localize breakpoint between anchors (a, b) via calibrated Pair-HMM + HPD + GoF."""
    validate_error_profile(profile)
    cfg = resolve_params(params)
    pf = cfg.path_fusion

    names = [v.get("donor") if isinstance(v, dict) else None for v in (a, b)]
    invalid = dict(
        left=names[0], right=names[1], point=None, ranges=[], native=None,
        kind="unknown", status="invalid_anchors", gap=None, posterior={},
        raw_support=None, gof_z=None, hpd_mass_achieved=None, drift_used=None,
        candidates_detail={}, hpd_width=None, equiv_width=None, native_junction=None,
        junction_mass=None, internal_mass=None, hpd_has_junction=None, hpd_has_internal=None,
    )
    try:
        lp, ls = cut._anchor(refs, seq, a, spaced=spaced_donor is not None and names[0] == spaced_donor)
        rp, rs = cut._anchor(refs, seq, b, spaced=spaced_donor is not None and names[1] == spaced_donor)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return invalid

    start, end, y, x = a["end"], b["start"], a["y"], b["x"]
    n = end - start
    if n < 0 or len(ls) != len(rs):
        return invalid
    ret_t, skip_t = cut._thresholds(ls, rs, pf)
    gap = round(cut._gap(ls, y, rs, x, n), 6)
    kind = _kind(gap, ret_t, skip_t)
    invalid["gap"] = gap
    invalid["kind"] = kind

    if not isinstance(qual, (bytes, bytearray)) or len(qual) != len(seq):
        invalid["status"] = "invalid_quality"
        return invalid
    q_bytes = bytes(qual)
    if any(v < 33 or v > 126 for v in q_bytes):
        invalid["status"] = "invalid_quality"
        return invalid

    flank_req = max(8, anchor_relax_bp)
    exact_l = 0
    max_l = min(flank_req, start - a["start"], y - a["x"])
    while exact_l < max_l and seq[start - 1 - exact_l] == lp[y - 1 - exact_l]:
        exact_l += 1
    exact_r = 0
    max_r = min(flank_req, b["end"] - end, b["y"] - x)
    while exact_r < max_r and seq[end + exact_r] == rp[x + exact_r]:
        exact_r += 1

    return _score_window(
        lp, ls, rp, rs, names[0], names[1], seq, q_bytes,
        start, end, y, x, exact_l, exact_r, profile, kind, gap,
        hpd_mass=hpd_mass, junction_hpd_mass=junction_hpd_mass, gof_z_max=gof_z_max, anchor_relax_bp=anchor_relax_bp,
        max_unanchored_len=max_unanchored_len, max_hpd_width=max_hpd_width,
        min_drift=min_drift, z_drift=z_drift, max_drift=max_drift, affine=affine, use_cpp=use_cpp, params=cfg,
        is_consensus=is_consensus, overdisp_rho=overdisp_rho,
    )


def _best_flank_anchor(
    seq_win: bytes,
    ref_win: bytes,
    from_left: bool,
    ref_offset: int,
    read_offset: int,
) -> tuple[int, int]:
    """Find best local coordinate pairing (read_pos, ref_pos) via exact 6-mer or banded edit match."""
    if from_left:
        # Look for exact 6-mer nearest the inner (right) side of left flank or use diagonal projection
        k = 6
        for off in range(len(seq_win) - k, -1, -1):
            sub = seq_win[off:off + k]
            pos = ref_win.rfind(sub)
            if pos >= 0 and abs((pos - off) - (len(ref_win) - len(seq_win))) <= 12:
                return read_offset + off + k, ref_offset + pos + k
        return read_offset + len(seq_win), ref_offset + len(ref_win)
    k = 6
    for off in range(0, max(0, len(seq_win) - k + 1)):
        sub = seq_win[off:off + k]
        pos = ref_win.find(sub)
        if pos >= 0 and abs(pos - off) <= 12:
            return read_offset + off, ref_offset + pos
    return read_offset, ref_offset


def localize_around_cut(
    refs: dict[str, Any],
    seq: bytes,
    qual: bytes,
    left_donor: str,
    right_donor: str,
    approx_point: int,
    approx_native: tuple[int, int] | list[int],
    kind: str | None,
    profile: ErrorProfileV2 | ErrorProfileV3,
    *,
    left_bound: int = 0,
    right_bound: int | None = None,
    flank_bp: int = 36,
    orig_ranges: list[list[int]] | None = None,
    hpd_mass: float = 0.99,
    junction_hpd_mass: float = 0.95,
    gof_z_max: float | None = 8.0,
    max_hpd_width: int | None = 45,
    affine: bool = True,
    use_cpp: bool | None = None,
    params=None,
) -> dict[str, Any]:
    """Localize or refine an approximate cut (such as a baseline event) without marker-block prerequisites."""
    validate_error_profile(profile)
    cfg = resolve_params(params)
    pf = cfg.path_fusion

    n_seq = len(seq)
    rb_lim = n_seq if right_bound is None else min(n_seq, int(right_bound))
    lb_lim = max(0, int(left_bound))

    lref = refs[left_donor]
    rref = refs[right_donor]
    lp, ls = lref.full_seq, lref.split_coords
    rp, rs = rref.full_seq, rref.split_coords
    lv, rv = int(approx_native[0]), int(approx_native[1])
    if kind is None or kind == "unknown":
        kind = _kind(cut._gap(ls, lv, rs, rv, 0), *cut._thresholds(ls, rs, pf))

    eff_l_flank = flank_bp
    eff_r_flank = flank_bp
    if orig_ranges:
        o_lo = int(orig_ranges[0][0])
        o_hi = int(orig_ranges[-1][1])
        eff_l_flank = min(90, max(flank_bp, (approx_point - o_lo) + 16))
        eff_r_flank = min(90, max(flank_bp, (o_hi - approx_point) + 16))

    l_span = min(eff_l_flank, approx_point - lb_lim, lv)
    r_span = min(eff_r_flank, rb_lim - approx_point, len(rp) - rv)
    if l_span < 8 or r_span < 8 or not isinstance(qual, (bytes, bytearray)) or len(qual) != n_seq:
        return dict(
            left=left_donor, right=right_donor, point=None, ranges=[], native=None,
            kind=kind, status="invalid_anchors", gap=None,
        )
    q_bytes = bytes(qual)
    if any(v < 33 or v > 126 for v in q_bytes):
        return dict(
            left=left_donor, right=right_donor, point=None, ranges=[], native=None,
            kind=kind, status="invalid_quality", gap=None,
        )

    # Anchor edges near approx_point +- half_win with small exact 6-mer snapping on outer flank
    half_win = min(14, l_span // 2, r_span // 2)
    l_anchor_lo = approx_point - l_span
    l_ref_lo = lv - l_span
    start_est = approx_point - half_win
    y_est = lv - half_win
    start, y = _best_flank_anchor(
        seq[l_anchor_lo:start_est], lp[l_ref_lo:y_est], True, l_ref_lo, l_anchor_lo
    )

    end_est = approx_point + half_win
    x_est = rv + half_win
    r_anchor_hi = approx_point + r_span
    r_ref_hi = rv + r_span
    end, x = _best_flank_anchor(
        seq[end_est:r_anchor_hi], rp[x_est:r_ref_hi], False, x_est, end_est
    )
    if end < start:
        start, y = approx_point - half_win, lv - half_win
        end, x = approx_point + half_win, rv + half_win

    n_gap = end - start
    gap = round(cut._gap(ls, y, rs, x, n_gap), 6)
    return _score_window(
        lp, ls, rp, rs, left_donor, right_donor, seq, q_bytes,
        start, end, y, x, 0, 0, profile, kind, gap,
        hpd_mass=hpd_mass, junction_hpd_mass=junction_hpd_mass, gof_z_max=gof_z_max, anchor_relax_bp=0,
        max_unanchored_len=max(120, eff_l_flank + eff_r_flank + 30), max_hpd_width=max_hpd_width,
        min_drift=7, z_drift=4.0, max_drift=30, affine=affine, use_cpp=use_cpp, params=cfg,
    )


def score_single_parent_hmm(
    seq: bytes,
    qual: bytes,
    parent: bytes,
    profile: ErrorProfileV2 | ErrorProfileV3,
    *,
    drift: int = 24,
    use_cpp: bool | None = None,
    is_consensus: bool = False,
    overdisp_rho: float | None = None,
) -> tuple[float, float]:
    """Return (log_likelihood, gof_z) of full sequence vs one parent under Pair-HMM."""
    prof3 = as_v3(profile)
    if len(seq) != len(qual) or not seq:
        raise ValueError("Invalid read or quality length")
    native = use_cpp is not False and drift >= 1 and bp_lattice.has_hmm_accel()
    if native:
        ll, gof_z = bp_lattice.hmm_single_parent_score_cpp(seq, qual, parent, prof3, drift)
        if not is_consensus or ll <= -1e8:
            return ll, gof_z
    else:
        ll = _single_parent_ll_python(seq, qual, parent, prof3, drift)
        if ll <= -1e8:
            return ll, 1e6

    w_hp = _arm_bins(seq)
    mu = sum(prof3.expected_nll[h][q - 33] for h, q in zip(w_hp, qual))
    var = sum(prof3.var_nll[h][q - 33] for h, q in zip(w_hp, qual))
    sigma = math.sqrt(max(1e-9, var))
    if not native:
        gof_z = (-ll - mu) / sigma
    if is_consensus:
        rho = LEGACY_V041.clustering.consensus_overdisp_rho if overdisp_rho is None else overdisp_rho
        nll_obs = mu + gof_z * sigma
        mu_eff, var_eff = _consensus_gof_moments(seq, qual, prof3, rho)
        gof_z = (nll_obs - mu_eff) / math.sqrt(max(1e-9, var_eff))
    return ll, gof_z


def _single_parent_ll_python(seq, qual, parent, prof3, drift):
    arm = _arm_hmm_affine(seq, qual, parent, prof3, drift, use_cpp=False)
    last_scale = 0.0
    last_row: dict[int, float] = {}
    for last_scale, last_row in arm:
        pass
    # Marginalize over valid full-parent end (including trailing deletions within band).
    lp = len(parent)
    end_w = last_row.get(lp, 0.0)
    if end_w <= 0.0:
        # Check slightly inside band in case of tiny 1-2bp trim/jitter, otherwise -inf
        end_w = max((w for j, w in last_row.items() if abs(j - lp) <= min(drift, 12)), default=0.0)
    if end_w <= 0.0:
        return -1e9
    return last_scale + math.log(end_w)
