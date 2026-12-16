"""Tier-1 panel-derived geometry, coordinate normalization, and threshold provenance."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from statistics import median
from typing import Any

from .bp_cut_hmm import adaptive_drift
from .bp_walk_cut import _axis


@dataclass(frozen=True)
class PanelGeometry:
    n_constructs: int
    n_slots: int
    n_fragments: int
    slot_len_min: int
    slot_len_median: float
    slot_len_max: int
    total_len_min: int
    total_len_median: float
    total_len_max: int
    max_cumulative_norm_bias_bp: float
    span_75pct_redundant: bool
    return_gap_threshold: float
    skip_gap_threshold: float
    strong_return_gap: float
    boundary_search_radius: float
    end_proj_tol: int
    native_region_tol: int


def _slot_width_at(slots: tuple[tuple[int, int], ...], pos: int) -> float:
    for lo, hi in slots:
        if pos <= hi:
            return float(hi - lo)
    lo, hi = slots[-1]
    return float(hi - lo)


def exact_normalized_gap(
    left_slots: tuple[tuple[int, int], ...],
    y: int,
    right_slots: tuple[tuple[int, int], ...],
    x: int,
    read_gap_n: int,
    slot_len_median: float | None = None,
) -> float:
    """Compute slot-unit-consistent gap by normalizing read_gap_n by local slot widths."""
    if slot_len_median is None:
        slot_len_median = float(median(hi - lo for s in (left_slots, right_slots) for lo, hi in s))
    left_slot_pos = _axis(left_slots, y) / 50.0
    right_slot_pos = _axis(right_slots, x) / 50.0
    local_unit = 0.5 * (_slot_width_at(left_slots, y) + _slot_width_at(right_slots, x))
    return (right_slot_pos - left_slot_pos - (read_gap_n / max(1.0, local_unit))) * slot_len_median


def derive_panel_geometry(refs: Any, r_indel: float = 0.02) -> PanelGeometry:
    """Derive geometric thresholds directly from panel constructs and global indel rate."""
    constructs = (
        refs.constructs if hasattr(refs, "constructs")
        else list(refs.values()) if isinstance(refs, dict)
        else list(refs)
    )
    if not constructs:
        raise ValueError("Expected non-empty panel constructs")
    slot_counts = {len(c.split_coords) for c in constructs}
    if len(slot_counts) != 1:
        raise ValueError("Constructs must share uniform slot count")
    n_slots = next(iter(slot_counts))
    slot_lens = [hi - lo for c in constructs for lo, hi in c.split_coords]
    total_lens = [c.split_coords[-1][1] - c.split_coords[0][0] for c in constructs]

    slot_min = min(slot_lens)
    slot_med = float(median(slot_lens))
    slot_max = max(slot_lens)
    tot_min = min(total_lens)
    tot_med = float(median(total_lens))
    tot_max = max(total_lens)

    # Measure worst-case discrepancy between legacy 50-bp normalized position and true bp coordinate.
    max_bias = 0.0
    for c in constructs:
        base0 = c.split_coords[0][0]
        for i, (lo, hi) in enumerate(c.split_coords):
            for p in (lo, (lo + hi) // 2, hi):
                norm_50 = 50.0 * (i + (p - lo) / (hi - lo))
                true_bp = float(p - base0)
                max_bias = max(max_bias, abs(norm_50 - true_bp))

    # Exhaustively verify 75% span redundancy under slot_max_ed_frac=0.25 and slot_max_ed=12.
    redundant = True
    for size in range(slot_min, slot_max + 1):
        max_d = min(12, max(2, size // 4))
        req_span = max(1, (3 * size + 3) // 4)
        for d in range(max_d + 1):
            if size - d < req_span:
                redundant = False
                break

    slot_drift = adaptive_drift(slot_max, r_indel, min_drift=5, z_drift=4.0, max_drift=30)
    ret_thresh = -0.5 * slot_min
    skip_thresh = 0.5 * slot_min
    strong_ret = -(0.5 * slot_min + float(slot_drift))
    bnd_radius = min(24.0, slot_med / 2.0)
    end_proj = adaptive_drift(tot_max, r_indel, min_drift=10, z_drift=4.0, max_drift=80)
    native_tol = int(slot_max + slot_drift)

    return PanelGeometry(
        n_constructs=len(constructs),
        n_slots=n_slots,
        n_fragments=len(slot_lens),
        slot_len_min=slot_min,
        slot_len_median=slot_med,
        slot_len_max=slot_max,
        total_len_min=tot_min,
        total_len_median=tot_med,
        total_len_max=tot_max,
        max_cumulative_norm_bias_bp=round(max_bias, 6),
        span_75pct_redundant=redundant,
        return_gap_threshold=ret_thresh,
        skip_gap_threshold=skip_thresh,
        strong_return_gap=strong_ret,
        boundary_search_radius=bnd_radius,
        end_proj_tol=end_proj,
        native_region_tol=native_tol,
    )


def to_provenance_entries(geom: PanelGeometry, manifest_sha256: str) -> dict[str, dict[str, Any]]:
    def item(basis: str) -> dict[str, Any]:
        return {"tier": "derived_geometry", "basis": basis, "artifact_sha256": manifest_sha256}

    return {
        "path_fusion.return_gap_threshold": item(
            f"-0.5 * slot_len_min ({geom.slot_len_min} bp) = {geom.return_gap_threshold}"
        ),
        "path_fusion.skip_gap_threshold": item(
            f"+0.5 * slot_len_min ({geom.slot_len_min} bp) = {geom.skip_gap_threshold}"
        ),
        "path_fusion.strong_return_gap": item(
            f"-(0.5 * slot_len_min + slot_drift) = {geom.strong_return_gap}"
        ),
        "anchors.fusion_end_proj_tol": item(
            f"adaptive_drift(total_len_max={geom.total_len_max}, r_indel) = {geom.end_proj_tol}"
        ),
        "path_fusion.native_region_tol": item(
            f"slot_len_max ({geom.slot_len_max}) + slot_drift = {geom.native_region_tol}"
        ),
        "path_fusion.slot_min_span_frac": {
            "tier": "redundant_deprecated",
            "basis": f"Exhaustively verified redundant={geom.span_75pct_redundant} across [{geom.slot_len_min},{geom.slot_len_max}] bp",
            "artifact_sha256": manifest_sha256,
        },
    }


def geometry_to_dict(geom: PanelGeometry) -> dict[str, Any]:
    return asdict(geom)
