"""Panel and error-model dependent thresholds. No fitted state or native dependencies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from functools import lru_cache
from itertools import combinations
import math
from statistics import NormalDist, fmean
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .error_profile import ErrorProfileV3
    from .panel_geometry import PanelGeometry
    from .params import AnchorParams, PathFusionParams, QCParams


def project_core_insert(seq_len: int, blocks: list[dict], refs: dict) -> tuple[int, int, int, int]:
    """Project the two outer anchors to half-open oriented read coordinates."""
    fallback = (0, seq_len, 0, 0)
    if not blocks:
        return fallback
    b0, b1 = blocks[0], blocks[-1]
    try:
        left_ref_len = len(refs[b0["donor"]].full_seq)
        right_ref_len = len(refs[b1["donor"]].full_seq)
        start, x = int(b0["start"]), int(b0["x"])
        end, y = int(b1["end"]), int(b1["y"])
    except KeyError:
        # Tile-derived blocks may lack native anchor coordinates.
        return fallback
    lo = max(0, start - x)
    hi = min(seq_len, end + right_ref_len - y)
    if hi <= lo or not left_ref_len:
        return fallback
    return lo, hi, max(0, x - start), max(0, right_ref_len - y - (seq_len - end))


def _upper_z(tail: float) -> float:
    # Avoid rounding 1 - tail to 1 for small policy targets.
    p = 1.0 - tail
    return NormalDist().inv_cdf(p) if p < 1.0 else -NormalDist().inv_cdf(tail)


def _profile_rates(profile: ErrorProfileV3 | None) -> tuple[float, float]:
    """Called-base errors count insertion openings once, including the Q20 prior (10/1000)."""
    if profile is None:
        return 0.02, 0.015
    from .error_profile import ErrorProfileV3, as_v3

    p3 = profile if isinstance(profile, ErrorProfileV3) else as_v3(profile)
    rate = (p3.sub_count + sum(p3.ins_runs_by_ctx)) / max(1, p3.query_bases)
    return min(0.15, max(0.003, rate)), max(1e-4, float(p3.r_indel_global))


_WALK_KEYS = (
    "walk_chain_drift", "walk_chain_gap", "walk_stage1_gap", "walk_pair_max_span",
    "walk_diag_tol", "walk_merge_tol", "walk_switch_penalty", "walk_block_overhead",
    "walk_min_q", "orient_min_votes", "orient_min_lead", "walk_island_flank_min",
)


def derive_walk_thresholds(geom: PanelGeometry, refs: Any, profile: ErrorProfileV3 | None,
                           ap: AnchorParams, unique_kmer_count: int | None = None) -> dict[str, Any]:
    """Resolve per-panel Walk thresholds, preserving individual non-default overrides."""
    if not ap.use_adaptive_walk_thresholds:
        return dict(adaptive=False, **{key: getattr(ap, key) for key in _WALK_KEYS})
    from .params import LEGACY_V041

    slot = max(8.0, float(geom.slot_len_median))
    total = max(20.0, float(geom.total_len_median))
    n = max(2, int(geom.n_constructs))
    constructs = getattr(refs, "constructs", refs)
    if isinstance(constructs, Mapping):
        constructs = constructs.values()
    bases = max(n * int(total), sum(len(r.full_seq) for r in constructs))
    rho = 0.25 if unique_kmer_count is None else min(1.0, max(0.02, unique_kmer_count / bases))
    r_base, r_indel = _profile_rates(profile)
    drift = max(3, min(18, math.ceil(3.5 * math.sqrt(slot * r_indel) + 2)))
    gap = max(round(1.5 * slot), math.ceil(2 * slot + 3 / rho))
    votes = max(2, min(10, math.ceil(0.008 * total * rho)))
    values = dict(
        walk_chain_drift=drift, walk_chain_gap=gap,
        walk_stage1_gap=max(round(1.2 * slot), round(0.85 * gap)),
        walk_pair_max_span=max(25, round(0.9 * slot)), walk_diag_tol=drift,
        walk_merge_tol=max(10, min(30, math.ceil(4.0 * math.sqrt(gap * r_indel) + 2.0 * drift))),
        walk_switch_penalty=max(2, math.ceil(math.log(n))),
        walk_block_overhead=max(ap.k + 1, min(ap.k + 3, round(ap.k + 0.3 * math.log(total)))),
        walk_min_q=max(4, min(8, round(-10.0 * math.log10(min(0.40, 0.25 + r_base))))),
        orient_min_votes=votes, orient_min_lead=votes,
        walk_island_flank_min=max(2, min(5, math.ceil(math.log2(max(4, n)) / 2))),
    )
    for key in values:
        if getattr(ap, key) != getattr(LEGACY_V041.anchors, key):
            values[key] = getattr(ap, key)
    return dict(adaptive=True, **values)


def derive_qc_thresholds(geom: PanelGeometry, profile: ErrorProfileV3 | None,
                         qp: QCParams) -> dict[str, Any]:
    values = asdict(qp)
    if not qp.use_adaptive_qc_thresholds:
        return dict(adaptive=False, **values)
    z = _upper_z(qp.qc_alpha_alert)
    rate, _ = _profile_rates(profile)
    unit = max(10.0, float(geom.slot_len_median))
    n_slots = max(2, int(geom.n_slots))

    def budget(length, floor):
        mean = length * rate
        return max(floor, mean + z * math.sqrt(mean))

    long_budget = budget(qp.long_window, 2.0)
    values.update(
        short_alert_budget=budget(qp.short_window, 0.75),
        long_alert_budget=long_budget, widespread_median_budget=long_budget,
        expected_errors_per_frag_alert=budget(unit, 1.5),
        endpoint_max_cost=min(0.30, max(0.10, rate + z * math.sqrt(rate / unit))),
        min_truncation_frac=round(1 - min(0.35, max(0.15, 2 / n_slots)), 4),
        min_location_supported_slots=max(2, math.ceil(0.25 * n_slots)),
    )
    return dict(adaptive=True, **values)


def derive_neg_thresholds(parent_len: int, n_constructs: int, profile: ErrorProfileV3,
                          pf: PathFusionParams) -> dict[str, Any]:
    if not pf.use_adaptive_neg_thresholds:
        return dict(len_tol=pf.v2_neg_len_tol, drift=pf.v2_neg_drift,
                    max_gof_z=pf.v2_neg_max_gof_z, min_ll_margin=pf.v2_neg_min_ll_margin,
                    adaptive=False)
    sigma = math.sqrt(max(1, parent_len) * max(1e-4, float(profile.r_indel_global)))
    beta = pf.neg_beta_posterior
    k_eff = max(2, int(n_constructs))
    return dict(
        len_tol=max(12, math.ceil(_upper_z(pf.neg_alpha_len / 2) * sigma + 2 * pf.neg_end_proj_slack)),
        drift=max(7, min(60, math.ceil(pf.neg_band_z * sigma + 6))),
        max_gof_z=_upper_z(pf.neg_alpha_gof),
        min_ll_margin=math.log((1 - beta) / beta) + math.log(k_eff - 1),
        adaptive=True,
    )


def derive_cluster_len_tol(len_a: int, len_b: int, r_indel_a: float, r_indel_b: float,
                           alpha: float, end_slack: float = 4.0) -> int:
    var = max(1e-6, max(1, len_a) * max(1e-4, r_indel_a) + max(1, len_b) * max(1e-4, r_indel_b))
    return max(4, math.ceil(_upper_z(alpha / 2) * math.sqrt(var) + end_slack))


def derive_local_llr_threshold(eff_len: int, alpha: float) -> float:
    return math.log(max(2, eff_len) / alpha)


def derive_min_struct_del_len(profile: ErrorProfileV3, panel_len: float, alpha: float) -> tuple[int, ...]:
    """Minimum deletion outside the null tail in each HP bin, capped at 40 bp."""
    threshold = alpha / max(1.0, float(panel_len))
    lengths = []
    for hp in range(5):
        p_o = max(1e-6, float(profile.p_del_open[hp]))
        p_e = max(1e-3, min(0.95, float(profile.p_del_ext[hp])))
        lengths.append(next((m for m in range(2, 41) if p_o * p_e ** (m - 1) < threshold), 40))
    return tuple(lengths)


def panel_mean_pair_mismatch(refs: Any) -> float:
    """Cache by panel content so replacing a sequence under an existing ID is safe."""
    refs = getattr(refs, "constructs", refs)
    items = refs.items() if isinstance(refs, Mapping) else ((r.construct_id, r) for r in refs)
    return _mean_pair_mismatch(tuple(r.full_seq for _, r in sorted(items)))


@lru_cache(maxsize=32)
def _mean_pair_mismatch(seqs: tuple[bytes, ...]) -> float:
    unique = list(dict.fromkeys(seqs))
    if len(unique) < 2:
        return 0.25
    if len(unique) > 20:
        unique = [unique[round(i * (len(unique) - 1) / 19)] for i in range(20)]
    rate = fmean(sum(x != y for x, y in zip(a, b)) / min(len(a), len(b))
                 for a, b in combinations(unique, 2))
    return max(0.05, min(0.75, rate))
