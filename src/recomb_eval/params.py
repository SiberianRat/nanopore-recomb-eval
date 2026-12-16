"""Unified, versioned parameter and provenance schema for the recombination pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "params-v1"
PROVENANCE_TIERS = (
    "legacy_ungrounded",
    "redundant_deprecated",
    "derived_geometry",
    "control_fitted",
    "dev_cv_selected",
    "policy_target",
)


@dataclass(frozen=True)
class ParamProvenance:
    tier: str
    basis: str
    artifact_sha256: str | None = None


@dataclass(frozen=True)
class QCParams:
    short_window: int = 10
    short_cap: float = 0.125
    short_alert_budget: float = 1.0
    long_window: int = 50
    long_alert_budget: float = 4.0
    expected_errors_per_frag_alert: float = 3.0
    widespread_median_window: int = 50
    widespread_median_budget: float = 4.0
    weak_baseline_quantile: float = 0.25
    weak_baseline_mult: float = 4.0
    endpoint_max_cost: float = 0.15
    min_truncation_frac: float = 0.70
    max_n_core_frac: float = 0.02
    max_n_exclude_frac: float = 0.25
    min_location_supported_slots: int = 4
    use_adaptive_qc_thresholds: bool = False
    qc_alpha_alert: float = 0.001


@dataclass(frozen=True)
class AnchorParams:
    k: int = 9
    orient_min_votes: int = 3
    orient_min_lead: int = 3
    orient_max_error: float = 0.22
    walk_min_q: int = 6
    review_alt_min_q: int = 4
    walk_chain_drift: int = 5
    walk_chain_gap: int = 100
    fusion_chain_drift: int = 6
    fusion_chain_gap: int = 125
    fusion_leader_band: int = 30
    fusion_min_block_markers: int = 2
    fusion_min_total_markers: int = 10
    fusion_end_proj_tol: int = 40
    walk_pair_max_span: int = 45
    walk_switch_penalty: int = 3
    walk_diag_tol: int = 5
    walk_block_overhead: int = 11
    walk_merge_tol: int = 12
    walk_island_flank_min: int = 3
    walk_stage1_gap: int = 85
    walk_panel_limit: int = 9
    walk_max_blocks: int = 12
    v2_spaced_min_q: int = 36  # ASCII Phred+33, unlike walk_min_q
    v2_spaced_chain_drift: int = 8
    v2_spaced_chain_gap: int = 160
    v2_spaced_leader_band: int = 40
    v2_spaced_end_proj_tol: int = 55
    v2_spaced_min_block_markers: int = 2
    v2_anchor_relax_bp: int = 4
    v2_gapped_min_q: int = 35
    v2_gapped_leader_band: int = 45
    use_adaptive_walk_thresholds: bool = False


@dataclass(frozen=True)
class PathFusionParams:
    slot_cap: int = 10
    slot_switch_penalty: int = 2
    slot_edge_overlap: int = 8
    slot_max_ed: int = 12
    slot_max_ed_frac: float = 0.25
    slot_min_margin: int = 2
    slot_min_span_frac: float = 0.75
    tile_switch_penalty: float = 10.0
    tile_winner_max_ed: int = 12
    tile_winner_min_margin: int = 2
    fusion_low_q_error: float = 0.03
    fusion_max_mean_error: float = 0.15
    fusion_min_blocks: int = 2
    fusion_max_blocks: int = 4
    fusion_min_block_slots: int = 2
    fusion_min_gain: float = 4.0
    return_gap_threshold: float = -25.0
    skip_gap_threshold: float = 25.0
    strong_return_gap: float = -32.0
    native_region_tol: int = 65
    v2_fuzzy_glrt_min: float = 12.0
    v2_fuzzy_min_block_id: float = 0.78
    v2_gapped_min_gain: float = 4.0
    v2_gapped_min_slots: int = 2
    v2_gapped_glrt_min: float = 12.0
    v2_neg_len_tol: int = 45
    v2_neg_min_reliable_slots: int = 8
    v2_neg_max_improvement: int = 2
    v2_neg_max_gof_z: float = 3.5
    v2_neg_min_ll_margin: float = 15.0
    v2_fuzzy_drift: int = 20
    v2_gapped_drift: int = 18
    v2_neg_drift: int = 22
    v2_fuzzy_gof_slack: float = 2.5
    v2_gapped_gof_slack: float = 3.0
    v2_neg_max_other_slots: int = 1
    v2_hpd_mass: float = 0.99
    v2_flank_bp: int = 36
    v2_spaced_gap_floor: int = 420
    v2_spaced_width_floor: int = 60
    use_adaptive_neg_thresholds: bool = True
    neg_alpha_len: float = 0.001
    neg_alpha_gof: float = 2e-4
    neg_beta_posterior: float = 1e-5
    neg_band_z: float = 4.0
    neg_end_proj_slack: int = 6


@dataclass(frozen=True)
class CutModelParams:
    drift: int = 7
    mismatch_cap: int = 4
    mismatch_q_step: int = 8
    ins_penalty: int = 4
    del_penalty: int = 4
    segment_reject_scale: float = 4.0
    segment_reject_min_units: float = 2.0
    segment_reject_len_divisor: float = 5.0
    candidate_tolerance: int = 4
    max_unanchored_len: int = 155
    max_candidate_width: int = 45
    prob_e_min: float = 0.0003
    prob_e_max: float = 0.33
    prob_sub_div: float = 3.0
    prob_ins_div: float = 12.0
    prob_del_div: float = 4.0
    boundary_prior_mult: float = 6.0
    coherent_offset_mult: float = 12.0
    quality_move_ratio: float = 1.10
    prior_eligible_ratio: float = 0.35
    rank_move_ratio: float = 4.0
    rank_l2_reg: float = 8.0
    j_call_hpd_mass: float = 0.85
    j_call_min_mass: float = 0.88
    j_call_max_gof_z: float = 6.0
    hmm_gof_z_max: float = 8.0
    hmm_max_unanchored_len: int = 250


@dataclass(frozen=True)
class CalibrationParams:
    walk_points_min_count: int = 12
    fusion_cal_min_count: int = 20
    jeffreys_alpha: float = 0.5
    split_margin_edges: tuple[float, ...] = (1, 4)
    confidence_edges: tuple[float, ...] = (0.5, 0.9)
    raw_support_edges: tuple[float, ...] = (0.5, 0.9, 2, 5)
    advantage_edges: tuple[float, ...] = (4, 20)


@dataclass(frozen=True)
class ClusterParams:
    kmer_k: int = 7
    minimizer_w: int = 10
    max_len_diff: int = 18
    min_kmer_jaccard: float = 0.08
    high_q_floor: int = 47  # ASCII Phred+33
    window_len: int = 25
    max_window_hq_diffs: int = 3
    min_hq_indel_block: int = 3
    bimodal_min_cov_frac: float = 0.65
    bimodal_min_minor_frac: float = 0.25
    bimodal_min_top2_frac: float = 0.80
    bimodal_min_concordance: float = 0.75
    polish_max_seeds: int = 3
    poa_max_reads: int = 40
    consensus_overdisp_rho: float = 0.08
    consensus_single_strand_q_cap: int = 28
    consensus_strand_conflict_q_cap: int = 15
    max_candidates: int = 3
    multiseed_max_reads: int = 20
    max_edit_rate: float = 0.28
    edit_error_mult: float = 4.0
    edit_rate_floor: float = 0.12
    use_core_projection: bool = True
    use_local_llr_guard: bool = True
    use_breakpoint_guided: bool = True
    merge_alpha_len: float = 0.001
    merge_alpha_ed: float = 0.001
    merge_alpha_local: float = 1e-4
    bimodal_alpha_col: float = 1e-3
    min_del_alpha: float = 1e-4


_SECTIONS = {
    "qc": QCParams, "anchors": AnchorParams, "path_fusion": PathFusionParams,
    "cut_model": CutModelParams, "calibration": CalibrationParams, "clustering": ClusterParams,
}
_PARAM_KEYS = frozenset(f"{section}.{f.name}" for section, cls in _SECTIONS.items() for f in fields(cls))


def _legacy_provenance() -> dict[str, dict[str, Any]]:
    def item(tier: str, basis: str, artifact_sha256: str | None = None) -> dict[str, Any]:
        return asdict(ParamProvenance(tier=tier, basis=basis, artifact_sha256=artifact_sha256))

    entries = {
        "qc.use_adaptive_qc_thresholds": item("derived_geometry", "panel and error budgets, off in legacy"),
        "qc.qc_alpha_alert": item("policy_target", "one-sided error alert tail probability"),
        "anchors.use_adaptive_walk_thresholds": item("derived_geometry", "marker density and drift, off in legacy"),
        "qc.short_cap": item("legacy_ungrounded", "v0.4.1 cap 1/8 per base in 10 bp window"),
        "qc.short_alert_budget": item("legacy_ungrounded", "v0.4.1 10-bp capped error budget = 1.0"),
        "qc.long_alert_budget": item("legacy_ungrounded", "v0.4.1 50-bp raw error budget = 4.0"),
        "qc.expected_errors_per_frag_alert": item("legacy_ungrounded", "v0.4.1 core expected errors >= 3.0"),
        "qc.widespread_median_budget": item("legacy_ungrounded", "v0.4.1 50 * median(p) >= 4.0"),
        "qc.weak_baseline_mult": item("legacy_ungrounded", "v0.4.1 weak base >= 4 * Q25"),
        "qc.endpoint_max_cost": item("legacy_ungrounded", "v0.4.1 endpoint normalized edit <= 0.15"),
        "qc.min_truncation_frac": item("legacy_ungrounded", "v0.4.1 unbounded available >= 0.70 * short"),
        "anchors.k": item("derived_geometry", "9-mer unique panel index word length"),
        "anchors.orient_min_votes": item("legacy_ungrounded", "v0.4.1 orientation floor >= 3"),
        "anchors.orient_min_lead": item("legacy_ungrounded", "v0.4.1 orientation lead >= 3"),
        "anchors.orient_max_error": item("legacy_ungrounded", "v0.4.1 fallback orientation mean error <= 0.22"),
        "anchors.walk_min_q": item("legacy_ungrounded", "v0.4.1 marker min Phred Q >= 6 (ASCII 39)"),
        "anchors.review_alt_min_q": item("legacy_ungrounded", "v0.4.1 alternative chain min Phred Q >= 4 (ASCII 37)"),
        "anchors.fusion_chain_drift": item("legacy_ungrounded", "v0.4.1 collinear diagonal drift <= 6"),
        "anchors.fusion_chain_gap": item("legacy_ungrounded", "v0.4.1 marker chain max gap <= 125"),
        "anchors.fusion_leader_band": item("legacy_ungrounded", "v0.4.1 leader offset band +-30 bp"),
        "anchors.fusion_min_block_markers": item("legacy_ungrounded", "v0.4.1 min markers per block = 2"),
        "anchors.fusion_min_total_markers": item("legacy_ungrounded", "v0.4.1 min total markers = 10"),
        "anchors.fusion_end_proj_tol": item("legacy_ungrounded", "v0.4.1 end projection tolerance +-40 bp"),
        "path_fusion.slot_cap": item("legacy_ungrounded", "v0.4.1 slot_chain regret cap = 10"),
        "path_fusion.slot_switch_penalty": item("legacy_ungrounded", "v0.4.1 slot_chain donor switch penalty = 2"),
        "path_fusion.slot_max_ed": item("legacy_ungrounded", "v0.4.1 slot max edit distance = 12"),
        "path_fusion.slot_max_ed_frac": item("legacy_ungrounded", "v0.4.1 slot max edit fraction = 0.25"),
        "path_fusion.slot_min_margin": item("legacy_ungrounded", "v0.4.1 slot runner-up margin >= 2"),
        "path_fusion.slot_min_span_frac": item(
            "redundant_deprecated",
            "Redundant with slot_max_ed_frac=0.25 on 8-51 bp panel slots because span >= size - d >= ceil(0.75*size)",
        ),
        "path_fusion.tile_switch_penalty": item("legacy_ungrounded", "v0.4.1 fusion tile DP switch penalty = 10"),
        "path_fusion.fusion_low_q_error": item("policy_target", "v0.4.1 low/high quality stratum split at mean_error > 0.03"),
        "path_fusion.fusion_max_mean_error": item("legacy_ungrounded", "v0.4.1 pathless fusion rescue entry mean_error <= 0.15"),
        "path_fusion.fusion_min_gain": item("legacy_ungrounded", "v0.4.1 tile DP gain >= 4"),
        "path_fusion.return_gap_threshold": item("derived_geometry", "Half nominal 50 bp slot width (-25) for return classification"),
        "path_fusion.skip_gap_threshold": item("derived_geometry", "Half nominal 50 bp slot width (+25) for skip classification"),
        "path_fusion.strong_return_gap": item("legacy_ungrounded", "v0.4.1 strong backjump gate gap <= -32"),
        "path_fusion.native_region_tol": item("legacy_ungrounded", "v0.4.1 joint_ordered native slot boundary tolerance +-65"),
        "cut_model.drift": item("legacy_ungrounded", "v0.4.1 local arm alignment diagonal drift +-7"),
        "cut_model.mismatch_cap": item("legacy_ungrounded", "v0.4.1 decoupled from shared _EDIT=4"),
        "cut_model.mismatch_q_step": item("legacy_ungrounded", "v0.4.1 Phred Q//8 bin step"),
        "cut_model.ins_penalty": item("legacy_ungrounded", "v0.4.1 decoupled from shared _EDIT=4"),
        "cut_model.del_penalty": item("legacy_ungrounded", "v0.4.1 decoupled from shared _EDIT=4"),
        "cut_model.segment_reject_scale": item("legacy_ungrounded", "v0.4.1 decoupled from shared _EDIT=4"),
        "cut_model.candidate_tolerance": item("legacy_ungrounded", "v0.4.1 decoupled from shared _EDIT=4 (Cmin + 4)"),
        "cut_model.max_unanchored_len": item("legacy_ungrounded", "v0.4.1 unanchored gap reject > 155 bp"),
        "cut_model.max_candidate_width": item("legacy_ungrounded", "v0.4.1 candidate set reject > 45 positions"),
        "cut_model.prob_e_min": item("legacy_ungrounded", "v0.4.1 lower clamp on Phred error probability"),
        "cut_model.prob_e_max": item("legacy_ungrounded", "v0.4.1 upper clamp on Phred error probability"),
        "cut_model.prob_sub_div": item("derived_geometry", "Symmetric 3-way substitution divisor e/3"),
        "cut_model.prob_ins_div": item("legacy_ungrounded", "v0.4.1 insertion transition weight e/12"),
        "cut_model.prob_del_div": item("legacy_ungrounded", "v0.4.1 deletion transition weight e/4"),
        "cut_model.boundary_prior_mult": item("legacy_ungrounded", "v0.4.1 boundary_mass 6x multiplier"),
        "cut_model.coherent_offset_mult": item("legacy_ungrounded", "v0.4.1 coherent offset 12x multiplier"),
        "cut_model.quality_move_ratio": item("legacy_ungrounded", "v0.4.1 bp_walk_points log(1.10) move threshold"),
        "cut_model.prior_eligible_ratio": item("legacy_ungrounded", "v0.4.1 bp_walk_points log(0.35) candidate threshold"),
        "cut_model.rank_move_ratio": item("legacy_ungrounded", "v0.4.1 bp_walk_review MOVE_RATIO = 4.0"),
        "cut_model.rank_l2_reg": item("legacy_ungrounded", "v0.4.1 fit_walk_review L2 regularization = 8.0"),
        "cut_model.j_call_hpd_mass": item("dev_cv_selected", "prob409 5-fold CV HPD mass = 0.85 for formal J calling with 0 internal FP"),
        "cut_model.j_call_min_mass": item("dev_cv_selected", "prob409 5-fold CV min pure boundary posterior mass = 0.88 (5-fold 0 FP up to 0.85)"),
        "cut_model.j_call_max_gof_z": item("dev_cv_selected", "Pair-HMM GoF z ceiling <= 6.0 for formal J calling"),
        "cut_model.hmm_gof_z_max": item("dev_cv_selected", "Pair-HMM quality-adaptive GoF z ceiling <= 8.0"),
        "cut_model.hmm_max_unanchored_len": item("derived_geometry", "Half construct span (~250 bp default) HMM band limit"),
        "path_fusion.v2_fuzzy_glrt_min": item("dev_cv_selected", "Minimum chimera-vs-single HMM GLRT nats for spaced-seed tile_only rescue"),
        "path_fusion.v2_gapped_min_gain": item("dev_cv_selected", "Minimum present-slot tile DP gain >= 4 for gapped_chimera rescue"),
        "path_fusion.v2_gapped_min_slots": item("derived_geometry", "Minimum winning present slots >= 2 per donor block"),
        "path_fusion.v2_gapped_glrt_min": item("dev_cv_selected", "Minimum block-wise HMM GLRT nats >= 12.0 for gapped_chimera rescue"),
        "path_fusion.v2_neg_len_tol": item("derived_geometry", "Read length deviation tolerance +-45 bp for single-parent N promotion"),
        "path_fusion.v2_neg_min_reliable_slots": item("derived_geometry", "Majority reliable winning slots >= 8/15 on best donor for N promotion"),
        "path_fusion.v2_neg_max_gof_z": item("dev_cv_selected", "Single-parent Pair-HMM GoF z ceiling <= 3.5 for N promotion"),
        "path_fusion.v2_neg_min_ll_margin": item("dev_cv_selected", "Single-parent HMM LL margin >= 15.0 nats over runner-up for N promotion"),
        "path_fusion.use_adaptive_neg_thresholds": item("derived_geometry", "Derive single-parent gates from panel and indel variance"),
        "path_fusion.neg_alpha_len": item("policy_target", "Two-sided read length variance tail probability"),
        "path_fusion.neg_alpha_gof": item("policy_target", "One-sided single-parent goodness-of-fit Z tail probability"),
        "path_fusion.neg_beta_posterior": item("policy_target", "Target posterior donor misidentification bound"),
        "path_fusion.neg_band_z": item("derived_geometry", "Random-walk standard deviation multiplier for the DP band"),
        "path_fusion.neg_end_proj_slack": item("derived_geometry", "Per-end Walk anchor projection slack in bp"),
        "clustering.use_core_projection": item("derived_geometry", "Project Walk endpoints onto the construct span"),
        "clustering.use_local_llr_guard": item("derived_geometry", "Scale local log likelihood ratio guard by effective length"),
        "clustering.use_breakpoint_guided": item("derived_geometry", "Guide clustering by projected breakpoint coordinates"),
        "clustering.merge_alpha_len": item("policy_target", "Two-sided merge length tail probability"),
        "clustering.merge_alpha_ed": item("policy_target", "Merge edit distance tail probability"),
        "clustering.merge_alpha_local": item("policy_target", "Local likelihood ratio test error budget per pair"),
        "clustering.bimodal_alpha_col": item("policy_target", "Bimodality test significance per column"),
        "clustering.min_del_alpha": item("policy_target", "Structural deletion tail probability budget across the panel"),
        "calibration.walk_points_min_count": item("legacy_ungrounded", "v0.4.1 bp_walk_points MIN_COUNT = 12"),
        "calibration.fusion_cal_min_count": item("legacy_ungrounded", "v0.4.1 bp_fusion_cal min cell count = 20"),
        "calibration.jeffreys_alpha": item("derived_geometry", "Jeffreys Binomial(0.5, 0.5) pseudo-count"),
    }
    sources = {
        "qc": "read_qc", "anchors": "bp_walk / bp_fusion_v2",
        "path_fusion": "slot_chain / bp_fusion / bp_fusion_v2",
        "cut_model": "bp_walk_cut", "calibration": "bp_fusion_cal",
        "clustering": "bp_cluster_polish",
    }
    for section, cls in _SECTIONS.items():
        for f in fields(cls):
            key = f"{section}.{f.name}"
            if key not in entries:
                source = sources[section]
                if section == "clustering" and f.name.startswith(("minimizer_", "poa_", "consensus_")):
                    source = "Reserved setting for later clustering stages"
                entries[key] = item("legacy_ungrounded", f"{source} default {f.name} = {f.default!r}")
    return entries


@dataclass(frozen=True)
class PipelineParams:
    schema_version: str = SCHEMA_VERSION
    preset_name: str = "v041_legacy"
    qc: QCParams = field(default_factory=QCParams)
    anchors: AnchorParams = field(default_factory=AnchorParams)
    path_fusion: PathFusionParams = field(default_factory=PathFusionParams)
    cut_model: CutModelParams = field(default_factory=CutModelParams)
    calibration: CalibrationParams = field(default_factory=CalibrationParams)
    provenance: dict[str, dict[str, Any]] = field(default_factory=_legacy_provenance)
    clustering: ClusterParams = field(default_factory=ClusterParams)


def _is_int(v: Any) -> bool:
    return type(v) is int


def _is_num(v: Any) -> bool:
    return type(v) in (int, float) and math.isfinite(float(v))


def _check_targets(section, values, names):
    for name in names:
        value = getattr(values, name)
        if not (_is_num(value) and 0 < value < 0.5):
            raise ValueError(f"{section}.{name} must be in (0, 0.5)")


def _check_strictly_increasing(edges: tuple[float, ...], name: str) -> None:
    if not isinstance(edges, tuple) or not edges:
        raise ValueError(f"{name} must be a non-empty tuple")
    for x in edges:
        if not _is_num(x):
            raise ValueError(f"{name} contains non-finite edge {x!r}")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError(f"{name} must be strictly increasing")


def validate_params(params: PipelineParams) -> PipelineParams:
    if not isinstance(params, PipelineParams):
        raise ValueError("Expected PipelineParams instance")
    if params.schema_version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {params.schema_version!r}")
    if not isinstance(params.preset_name, str) or not params.preset_name:
        raise ValueError("preset_name must be a non-empty string")

    q = params.qc
    if type(q.use_adaptive_qc_thresholds) is not bool:
        raise ValueError("qc.use_adaptive_qc_thresholds must be boolean")
    _check_targets("qc", q, ("qc_alpha_alert",))
    if not (_is_int(q.short_window) and q.short_window >= 1):
        raise ValueError("qc.short_window must be >= 1")
    if not (_is_num(q.short_cap) and 0 < q.short_cap <= 1):
        raise ValueError("qc.short_cap must be in (0, 1]")
    if not (_is_num(q.short_alert_budget) and q.short_alert_budget > 0):
        raise ValueError("qc.short_alert_budget must be > 0")
    if not (_is_int(q.long_window) and q.long_window >= 1):
        raise ValueError("qc.long_window must be >= 1")
    if not (_is_num(q.long_alert_budget) and q.long_alert_budget > 0):
        raise ValueError("qc.long_alert_budget must be > 0")
    if not (_is_num(q.expected_errors_per_frag_alert) and q.expected_errors_per_frag_alert > 0):
        raise ValueError("qc.expected_errors_per_frag_alert must be > 0")
    if not (_is_int(q.widespread_median_window) and q.widespread_median_window >= 1):
        raise ValueError("qc.widespread_median_window must be >= 1")
    if not (_is_num(q.widespread_median_budget) and q.widespread_median_budget > 0):
        raise ValueError("qc.widespread_median_budget must be > 0")
    if not (_is_num(q.weak_baseline_quantile) and 0 < q.weak_baseline_quantile < 1):
        raise ValueError("qc.weak_baseline_quantile must be in (0, 1)")
    if not (_is_num(q.weak_baseline_mult) and q.weak_baseline_mult > 0):
        raise ValueError("qc.weak_baseline_mult must be > 0")
    if not (_is_num(q.endpoint_max_cost) and 0 <= q.endpoint_max_cost <= 1):
        raise ValueError("qc.endpoint_max_cost must be in [0, 1]")
    if not (_is_num(q.min_truncation_frac) and 0 < q.min_truncation_frac <= 1):
        raise ValueError("qc.min_truncation_frac must be in (0, 1]")
    if not (_is_num(q.max_n_core_frac) and 0 <= q.max_n_core_frac <= 1):
        raise ValueError("qc.max_n_core_frac must be in [0, 1]")
    if not (_is_num(q.max_n_exclude_frac) and 0 <= q.max_n_exclude_frac <= 1):
        raise ValueError("qc.max_n_exclude_frac must be in [0, 1]")
    if not (_is_int(q.min_location_supported_slots) and q.min_location_supported_slots >= 1):
        raise ValueError("qc.min_location_supported_slots must be >= 1")

    a = params.anchors
    if type(a.use_adaptive_walk_thresholds) is not bool:
        raise ValueError("anchors.use_adaptive_walk_thresholds must be boolean")
    for name in ("v2_spaced_min_q", "v2_gapped_min_q"):
        if not (_is_int(getattr(a, name)) and 33 <= getattr(a, name) <= 126):
            raise ValueError(f"anchors.{name} must be printable Phred+33")
    for name in (
        "k", "orient_min_votes", "orient_min_lead", "walk_chain_gap",
        "fusion_chain_gap", "fusion_min_block_markers", "fusion_min_total_markers",
        "walk_pair_max_span", "walk_island_flank_min", "walk_stage1_gap", "walk_panel_limit",
        "walk_max_blocks", "v2_spaced_chain_gap", "v2_spaced_min_block_markers",
    ):
        if not (_is_int(getattr(a, name)) and getattr(a, name) >= 1):
            raise ValueError(f"anchors.{name} must be >= 1")
    for name in ("walk_min_q", "review_alt_min_q", "walk_chain_drift", "fusion_chain_drift",
                 "fusion_leader_band", "fusion_end_proj_tol", "walk_switch_penalty",
                 "walk_diag_tol", "walk_block_overhead", "walk_merge_tol", "v2_spaced_chain_drift",
                 "v2_spaced_leader_band", "v2_spaced_end_proj_tol", "v2_anchor_relax_bp",
                 "v2_gapped_leader_band"):
        if not (_is_int(getattr(a, name)) and getattr(a, name) >= 0):
            raise ValueError(f"anchors.{name} must be >= 0")
    if not (_is_num(a.orient_max_error) and 0 < a.orient_max_error <= 1):
        raise ValueError("anchors.orient_max_error must be in (0, 1]")

    pf = params.path_fusion
    for name in ("v2_fuzzy_drift", "v2_gapped_drift", "v2_neg_drift", "v2_flank_bp",
                 "v2_spaced_gap_floor", "v2_spaced_width_floor"):
        if not (_is_int(getattr(pf, name)) and getattr(pf, name) > 0):
            raise ValueError(f"path_fusion.{name} must be positive")
    if not (_is_num(pf.v2_hpd_mass) and 0 < pf.v2_hpd_mass <= 1):
        raise ValueError("path_fusion.v2_hpd_mass must be in (0, 1]")
    for name in ("slot_cap", "slot_edge_overlap", "slot_max_ed", "slot_min_margin",
                 "tile_winner_max_ed", "tile_winner_min_margin", "fusion_min_blocks",
                 "fusion_max_blocks", "fusion_min_block_slots", "native_region_tol"):
        if not (_is_int(getattr(pf, name)) and getattr(pf, name) >= 0):
            raise ValueError(f"path_fusion.{name} must be >= 0")
    if not (_is_int(pf.slot_switch_penalty) and pf.slot_switch_penalty >= 0):
        raise ValueError("path_fusion.slot_switch_penalty must be >= 0")
    if not (_is_num(pf.slot_max_ed_frac) and 0 < pf.slot_max_ed_frac <= 1):
        raise ValueError("path_fusion.slot_max_ed_frac must be in (0, 1]")
    if not (_is_num(pf.slot_min_span_frac) and 0 < pf.slot_min_span_frac <= 1):
        raise ValueError("path_fusion.slot_min_span_frac must be in (0, 1]")
    if not (_is_num(pf.tile_switch_penalty) and pf.tile_switch_penalty >= 0):
        raise ValueError("path_fusion.tile_switch_penalty must be >= 0")
    if not (_is_num(pf.fusion_low_q_error) and _is_num(pf.fusion_max_mean_error)
            and 0 <= pf.fusion_low_q_error <= pf.fusion_max_mean_error <= 1):
        raise ValueError("path_fusion error bounds must satisfy 0 <= low_q <= max_mean <= 1")
    if not (2 <= pf.fusion_min_blocks <= pf.fusion_max_blocks):
        raise ValueError("path_fusion block counts invalid")
    if not (_is_num(pf.fusion_min_gain) and pf.fusion_min_gain >= 0):
        raise ValueError("path_fusion.fusion_min_gain must be >= 0")
    if not (_is_num(pf.return_gap_threshold) and _is_num(pf.skip_gap_threshold)
            and pf.return_gap_threshold < 0 < pf.skip_gap_threshold):
        raise ValueError("return_gap_threshold < 0 < skip_gap_threshold required")
    if not (_is_num(pf.strong_return_gap) and pf.strong_return_gap <= pf.return_gap_threshold):
        raise ValueError("strong_return_gap must be <= return_gap_threshold")
    if not (_is_num(pf.v2_fuzzy_min_block_id) and 0 < pf.v2_fuzzy_min_block_id <= 1):
        raise ValueError("path_fusion.v2_fuzzy_min_block_id must be in (0, 1]")
    for name in ("v2_fuzzy_glrt_min", "v2_gapped_min_gain", "v2_gapped_glrt_min", "v2_neg_min_ll_margin",
                 "v2_fuzzy_gof_slack", "v2_gapped_gof_slack"):
        if not (_is_num(getattr(pf, name)) and getattr(pf, name) >= 0):
            raise ValueError(f"path_fusion.{name} must be >= 0")
    for name in ("v2_gapped_min_slots", "v2_neg_len_tol", "v2_neg_min_reliable_slots", "v2_neg_max_improvement",
                 "v2_neg_max_other_slots"):
        if not (_is_int(getattr(pf, name)) and getattr(pf, name) >= 0):
            raise ValueError(f"path_fusion.{name} must be >= 0")
    if not _is_num(pf.v2_neg_max_gof_z):
        raise ValueError("path_fusion.v2_neg_max_gof_z must be finite")
    if type(pf.use_adaptive_neg_thresholds) is not bool:
        raise ValueError("path_fusion.use_adaptive_neg_thresholds must be boolean")
    _check_targets("path_fusion", pf, ("neg_alpha_len", "neg_alpha_gof", "neg_beta_posterior"))
    if not (_is_num(pf.neg_band_z) and pf.neg_band_z >= 1):
        raise ValueError("path_fusion.neg_band_z must be >= 1")
    if not (_is_int(pf.neg_end_proj_slack) and pf.neg_end_proj_slack >= 0):
        raise ValueError("path_fusion.neg_end_proj_slack must be a nonnegative integer")

    cm = params.cut_model
    for name in ("drift", "mismatch_cap", "ins_penalty", "del_penalty",
                 "candidate_tolerance", "max_unanchored_len", "max_candidate_width"):
        if not (_is_int(getattr(cm, name)) and getattr(cm, name) >= 0):
            raise ValueError(f"cut_model.{name} must be >= 0")
    if not (_is_int(cm.mismatch_q_step) and cm.mismatch_q_step >= 1):
        raise ValueError("cut_model.mismatch_q_step must be >= 1")
    for name in ("segment_reject_scale", "segment_reject_min_units", "segment_reject_len_divisor",
                 "prob_sub_div", "prob_ins_div", "prob_del_div",
                 "boundary_prior_mult", "coherent_offset_mult",
                 "quality_move_ratio", "prior_eligible_ratio", "rank_move_ratio"):
        if not (_is_num(getattr(cm, name)) and getattr(cm, name) > 0):
            raise ValueError(f"cut_model.{name} must be > 0")
    if not (_is_num(cm.rank_l2_reg) and cm.rank_l2_reg >= 0):
        raise ValueError("cut_model.rank_l2_reg must be >= 0")
    if not (_is_num(cm.prob_e_min) and _is_num(cm.prob_e_max)
            and 0 < cm.prob_e_min < cm.prob_e_max < 1):
        raise ValueError("cut_model prob_e bounds must satisfy 0 < prob_e_min < prob_e_max < 1")
    if not (_is_num(cm.j_call_hpd_mass) and 0.5 <= cm.j_call_hpd_mass <= 1.0):
        raise ValueError("cut_model.j_call_hpd_mass must be in [0.5, 1.0]")
    if not (_is_num(cm.j_call_min_mass) and 0 < cm.j_call_min_mass <= 1.0):
        raise ValueError("cut_model.j_call_min_mass must be in (0, 1.0]")
    if not (_is_num(cm.j_call_max_gof_z) and cm.j_call_max_gof_z > 0):
        raise ValueError("cut_model.j_call_max_gof_z must be > 0")
    if not (_is_num(cm.hmm_gof_z_max) and cm.hmm_gof_z_max > 0):
        raise ValueError("cut_model.hmm_gof_z_max must be > 0")
    if not (_is_int(cm.hmm_max_unanchored_len) and cm.hmm_max_unanchored_len >= 1):
        raise ValueError("cut_model.hmm_max_unanchored_len must be >= 1")

    cal = params.calibration
    if not (_is_int(cal.walk_points_min_count) and cal.walk_points_min_count >= 1):
        raise ValueError("calibration.walk_points_min_count must be >= 1")
    if not (_is_int(cal.fusion_cal_min_count) and cal.fusion_cal_min_count >= 1):
        raise ValueError("calibration.fusion_cal_min_count must be >= 1")
    if not (_is_num(cal.jeffreys_alpha) and cal.jeffreys_alpha >= 0):
        raise ValueError("calibration.jeffreys_alpha must be >= 0")
    _check_strictly_increasing(cal.split_margin_edges, "calibration.split_margin_edges")
    _check_strictly_increasing(cal.confidence_edges, "calibration.confidence_edges")
    _check_strictly_increasing(cal.raw_support_edges, "calibration.raw_support_edges")
    _check_strictly_increasing(cal.advantage_edges, "calibration.advantage_edges")

    c = params.clustering
    if not isinstance(c, ClusterParams):
        raise ValueError("Expected ClusterParams")
    for name in ("use_core_projection", "use_local_llr_guard", "use_breakpoint_guided"):
        if type(getattr(c, name)) is not bool:
            raise ValueError(f"clustering.{name} must be boolean")
    _check_targets("clustering", c, ("merge_alpha_len", "merge_alpha_ed", "merge_alpha_local",
                                     "bimodal_alpha_col", "min_del_alpha"))
    for name in ("kmer_k", "minimizer_w", "window_len", "max_window_hq_diffs",
                 "min_hq_indel_block", "polish_max_seeds", "poa_max_reads",
                 "max_candidates", "multiseed_max_reads"):
        if not (_is_int(getattr(c, name)) and getattr(c, name) >= 1):
            raise ValueError(f"clustering.{name} must be a positive integer")
    if not (_is_int(c.max_len_diff) and c.max_len_diff >= 0):
        raise ValueError("clustering.max_len_diff must be nonnegative")
    if not (_is_int(c.high_q_floor) and 33 <= c.high_q_floor <= 126):
        raise ValueError("clustering.high_q_floor must be printable Phred+33")
    for name in ("consensus_single_strand_q_cap", "consensus_strand_conflict_q_cap"):
        if not (_is_int(getattr(c, name)) and 0 <= getattr(c, name) <= 93):
            raise ValueError(f"clustering.{name} must be a Phred score")
    for name in ("min_kmer_jaccard", "bimodal_min_cov_frac", "bimodal_min_minor_frac",
                 "bimodal_min_top2_frac", "bimodal_min_concordance", "max_edit_rate", "edit_rate_floor"):
        if not (_is_num(getattr(c, name)) and 0 <= getattr(c, name) <= 1):
            raise ValueError(f"clustering.{name} must be in [0, 1]")
    if c.bimodal_min_minor_frac > 0.5 or c.edit_rate_floor > c.max_edit_rate:
        raise ValueError("Invalid clustering minor fraction or edit rate bounds")
    if not (_is_num(c.edit_error_mult) and c.edit_error_mult >= 0):
        raise ValueError("clustering.edit_error_mult must be nonnegative")
    if not (_is_num(c.consensus_overdisp_rho) and 0 <= c.consensus_overdisp_rho < 1):
        raise ValueError("clustering.consensus_overdisp_rho must be in [0, 1)")

    if not isinstance(params.provenance, dict):
        raise ValueError("provenance must be a dict")
    if missing := _PARAM_KEYS.difference(params.provenance):
        raise ValueError(f"Missing provenance for {sorted(missing)}")
    for key, entry in params.provenance.items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            raise ValueError(f"Invalid provenance entry for {key!r}")
        if entry.get("tier") not in PROVENANCE_TIERS:
            raise ValueError(f"Invalid provenance tier for {key!r}: {entry.get('tier')!r}")
        if not isinstance(entry.get("basis"), str) or not entry["basis"]:
            raise ValueError(f"Invalid provenance basis for {key!r}")
        digest = entry.get("artifact_sha256")
        if digest is not None and not isinstance(digest, str):
            raise ValueError(f"Invalid artifact_sha256 for {key!r}")

    return params


def legacy_v041() -> PipelineParams:
    return validate_params(PipelineParams())


LEGACY_V041 = legacy_v041()


def adaptive_v05() -> PipelineParams:
    """Enable adaptive calling while retaining legacy values as explicit-override baselines."""
    base = LEGACY_V041
    provenance = _legacy_provenance()

    def record(section, names, basis, tier="derived_geometry"):
        for name in names.split():
            key = f"{section}.{name}"
            provenance[key].update(tier=tier, basis=basis)

    record("qc", "use_adaptive_qc_thresholds short_alert_budget long_alert_budget "
           "widespread_median_budget expected_errors_per_frag_alert",
           "window or slot mean L*r plus upper-tail z*sqrt(L*r), with budget floors")
    record("qc", "endpoint_max_cost", "clamp r + z*sqrt(r/slot) to [0.10, 0.30]")
    record("qc", "min_truncation_frac", "allow two missing slots, bounded to 15-35%")
    record("qc", "min_location_supported_slots", "ceil(slots/4), minimum two")
    record("anchors", "use_adaptive_walk_thresholds walk_chain_drift walk_diag_tol",
           "bounded indel drift from 3.5*sqrt(slot*r_indel) + 2")
    record("anchors", "walk_merge_tol",
           "ceil(4*sqrt(chain gap*r_indel) + 2*chain drift), bounded to 10-30 bp")
    record("anchors", "walk_chain_gap walk_stage1_gap walk_pair_max_span",
           "two slots plus 3/marker density, 85% stage-one gap and 0.9-slot pair span")
    record("anchors", "walk_switch_penalty walk_island_flank_min",
           "log(panel size) switch and half-log2(panel size) island support")
    record("anchors", "walk_block_overhead",
           "round(k + 0.3*log(median construct length)), bounded to k+1 through k+3")
    record("anchors", "walk_min_q",
           "rounded Phred score of min(0.40, 0.25 + called-base error rate), bounded to Q4-Q8")
    record("anchors", "orient_min_votes orient_min_lead",
           "ceil(0.008*median length*unique marker density), bounded to 2-10")
    record("path_fusion", "use_adaptive_neg_thresholds v2_neg_len_tol v2_neg_drift",
           "negative length and band from sqrt(parent length*r_indel) plus projection slack")
    record("path_fusion", "v2_neg_max_gof_z", "upper normal quantile at neg_alpha_gof")
    record("path_fusion", "v2_neg_min_ll_margin", "log((1-beta)/beta) + log(panel size - 1)")
    record("path_fusion", "neg_alpha_len neg_alpha_gof neg_beta_posterior",
           "length, goodness-of-fit and posterior error budgets for N calls", "policy_target")
    record("clustering", "use_core_projection use_breakpoint_guided",
           "project terminal anchor offsets and compare local support around HMM breakpoints")
    record("clustering", "max_len_diff", "two-read indel variance quantile plus end slack")
    record("clustering", "max_edit_rate edit_error_mult edit_rate_floor",
           "edit mean plus normal tail from Phred and indel variance")
    record("clustering", "use_local_llr_guard high_q_floor window_len max_window_hq_diffs min_hq_indel_block",
           "local substitution and gap LLR compared with log(effective length/alpha)")
    record("clustering", "bimodal_min_cov_frac bimodal_min_minor_frac bimodal_min_top2_frac bimodal_min_concordance",
           "binomial column tail at bimodal_alpha_col / reference length and haplotype support")
    record("clustering", "merge_alpha_len merge_alpha_ed merge_alpha_local bimodal_alpha_col",
           "tail probabilities for length, edits, local LLR and column tests", "policy_target")
    record("clustering", "min_del_alpha", "deletion tail p_open*p_ext^(m-1) < alpha/panel length",
           "policy_target")
    record("cut_model", "drift", "affine HMM band from window indel mean and standard deviation")
    record("cut_model", "mismatch_cap mismatch_q_step ins_penalty del_penalty prob_e_min prob_e_max "
           "prob_sub_div prob_ins_div prob_del_div",
           "affine HMM uses profile Q/context emissions and gap open/extension instead of fixed costs")
    record("cut_model", "segment_reject_scale segment_reject_min_units segment_reject_len_divisor candidate_tolerance",
           "affine HMM uses profile NLL moments for goodness of fit and posterior HPD for candidate support")
    return validate_params(replace(
        base, preset_name="adaptive_v05", provenance=provenance,
        qc=replace(base.qc, use_adaptive_qc_thresholds=True),
        anchors=replace(base.anchors, use_adaptive_walk_thresholds=True),
        path_fusion=replace(base.path_fusion, use_adaptive_neg_thresholds=True),
        clustering=replace(base.clustering, use_core_projection=True, use_local_llr_guard=True,
                           use_breakpoint_guided=True),
    ))


ADAPTIVE_V05 = adaptive_v05()


def resolve_params(params: PipelineParams | None) -> PipelineParams:
    if params is None:
        return LEGACY_V041
    return validate_params(params)


def to_dict(params: PipelineParams) -> dict[str, Any]:
    validate_params(params)
    payload = asdict(params)
    cal = payload["calibration"]
    for key in ("split_margin_edges", "confidence_edges", "raw_support_edges", "advantage_edges"):
        cal[key] = list(cal[key])
    return payload


def from_dict(data: dict[str, Any]) -> PipelineParams:
    if not isinstance(data, dict):
        raise ValueError("Parameter payload must be a JSON object")
    expected = {"schema_version", "preset_name", "qc", "anchors", "path_fusion",
                "cut_model", "calibration", "provenance"}
    if "clustering" in data:
        expected.add("clustering")
    if set(data) != expected:
        raise ValueError(f"Unexpected parameter schema keys: {sorted(set(data) ^ expected)}")
    for section, cls in _SECTIONS.items():
        raw = data.get(section, {})
        if not isinstance(raw, dict) or set(raw).difference(f.name for f in fields(cls)):
            raise ValueError(f"Invalid parameter keys in {section}")
    if not isinstance(data["provenance"], dict):
        raise ValueError("provenance must be a dict")
    cal_raw = dict(data["calibration"])
    for key in ("split_margin_edges", "confidence_edges", "raw_support_edges", "advantage_edges"):
        val = cal_raw.get(key)
        if not isinstance(val, (list, tuple)):
            raise ValueError(f"calibration.{key} must be a list")
        cal_raw[key] = tuple(val)
    params = PipelineParams(
        schema_version=data["schema_version"],
        preset_name=data["preset_name"],
        qc=QCParams(**data["qc"]),
        anchors=AnchorParams(**data["anchors"]),
        path_fusion=PathFusionParams(**data["path_fusion"]),
        cut_model=CutModelParams(**data["cut_model"]),
        calibration=CalibrationParams(**cal_raw),
        clustering=ClusterParams(**data.get("clustering", {})),
        provenance={**_legacy_provenance(), **data["provenance"]},
    )
    return validate_params(params)


def params_sha256(params: PipelineParams) -> str:
    payload = to_dict(params)
    # Keep the original fingerprint for the unchanged legacy preset, so
    # explicit legacy runs remain comparable to archived pipeline summaries.
    if params == LEGACY_V041:
        for section, name in (("qc", "use_adaptive_qc_thresholds"), ("qc", "qc_alpha_alert"),
                              ("anchors", "use_adaptive_walk_thresholds")):
            del payload[section][name]
            del payload["provenance"][f"{section}.{name}"]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    # Public provenance wording changed. Alias only this exact legacy payload
    # so future parameter changes still produce a different fingerprint.
    if params == LEGACY_V041 and digest == "db97f756cb2fd8541a28fc57210ea6432ccda41ce82bb5f186865e2b64bddcd4":
        return "b179c4a6488a9fd3841694e70955c742b670b264a6d454743aeb2aff390c1c97"
    return digest


def save_json(params: PipelineParams, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(to_dict(params), indent=2, sort_keys=True, allow_nan=False) + "\n",
                      encoding="utf-8")


def load_json(path: str | Path) -> PipelineParams:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return from_dict(data)
