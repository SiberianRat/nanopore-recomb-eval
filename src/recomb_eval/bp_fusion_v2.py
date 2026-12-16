"""Unified Pair-HMM fusion engine (v2): baseline refinement, fuzzy/gapped rescue, probabilistic J-call, negative GLRT."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
import math
from statistics import median
from typing import Any

from . import bp_cut_hmm as hmm
from . import bp_walk as walk
from . import bp_walk_cli as old
from . import bp_walk_cut as cut
from . import bp_walk_points as pts
from . import bp_walk_review as review
from .bp_fusion import _winners, _split, _near, slot_path
from .error_profile import ErrorProfileV2, ErrorProfileV3, as_v3
from .params import LEGACY_V041, resolve_params


_SPACED_MASKS = cut._SPACED_MASKS
_SEED_SPAN = cut._SEED_SPAN


class SpacedSeedIndex:
    """Fast panel spaced-seed index restricted dynamically to donor subsets."""

    def __init__(self, refs: dict[str, Any]):
        self.refs = refs
        self.tables = self._tables(tuple(sorted((d, ref.full_seq) for d, ref in refs.items())))

    @staticmethod
    @lru_cache(maxsize=4)
    def _tables(panel):
        # Only the sequence index is shared. Slot boundaries belong to each caller.
        tables = [defaultdict(list) for _ in _SPACED_MASKS]
        for donor, seq in panel:
            n = len(seq)
            for m_idx, mask in enumerate(_SPACED_MASKS):
                tbl = tables[m_idx]
                for pos in range(0, n - _SEED_SPAN + 1):
                    key = bytes(seq[pos + off] for off in mask)
                    tbl[key].append((donor, pos))
        return tables

    def hits_for_donors(
        self,
        seq: bytes,
        qual: bytes,
        donor_intervals: list[tuple[str, int, int]],
        min_q: int = LEGACY_V041.anchors.v2_spaced_min_q,
    ) -> list[list[tuple[int, str, int]]]:
        """Find spaced-seed hits uniquely mapping within the candidate donor set."""
        n = len(seq)
        donor_set = {d for d, _, _ in donor_intervals}
        per_block: list[list[tuple[int, str, int]]] = [[] for _ in donor_intervals]
        for r in range(0, n - _SEED_SPAN + 1):
            # Check min quality across the 9 solid seed bases for each mask
            for m_idx, mask in enumerate(_SPACED_MASKS):
                if any(qual[r + off] < min_q for off in mask):
                    continue
                key = bytes(seq[r + off] for off in mask)
                raw_locs = self.tables[m_idx].get(key)
                if not raw_locs:
                    continue
                sub_locs = [(d, pos) for d, pos in raw_locs if d in donor_set]
                if not sub_locs:
                    continue
                matched_donors = {d for d, _ in sub_locs}
                if len(matched_donors) != 1 or len(sub_locs) != 1:
                    continue
                donor, nat = sub_locs[0]
                for i, (bd, lo, hi) in enumerate(donor_intervals):
                    if donor == bd and lo <= nat and nat + _SEED_SPAN <= hi:
                        per_block[i].append((r, donor, nat))
        return per_block


def classify_junction_call(hmm_res: dict[str, Any] | None, params=None) -> str:
    """Equivalence-aware probabilistic J / I / B / U classification from Pair-HMM posterior."""
    if not hmm_res or hmm_res.get("status") != "ok":
        return "U"
    cm = resolve_params(params).cut_model
    has_j = hmm_res.get("hpd_has_junction")
    has_i = hmm_res.get("hpd_has_internal")
    if (
        hmm_res.get("native_junction") is True
        and hmm_res.get("equiv_width") == 1
        and has_i is False
        and (hmm_res.get("junction_mass") or 0.0) >= cm.j_call_min_mass
        and (hmm_res.get("gof_z") is not None and hmm_res["gof_z"] <= cm.j_call_max_gof_z)
    ):
        return "J"
    if has_j is False:
        return "I"
    if has_j is True and has_i is True:
        return "B"
    return "U"


def _attach_hmm_fields(
    ev: dict[str, Any],
    res: dict[str, Any],
    refs: dict[str, Any],
    n: int,
    strand: str,
    source: str,
    path_group: str | None,
    params,
) -> None:
    """Update an event dict cleanly from a successful localize_hmm / localize_around_cut result."""
    spans = res["ranges"]
    raw_spans = spans if strand == "+" else [[n - hi, n - lo] for lo, hi in reversed(spans)]
    ev.update(
        point=res["point"],
        ranges=spans,
        raw_ranges=raw_spans,
        native=list(res["native"]),
        kind=res["kind"],
        status="ok",
        gap=res["gap"],
        hpd_width=res.get("hpd_width"),
        gof_z=res.get("gof_z"),
        equiv_width=res.get("equiv_width"),
        junction_mass=res.get("junction_mass"),
        internal_mass=res.get("internal_mass"),
        hpd_has_junction=res.get("hpd_has_junction"),
        hpd_has_internal=res.get("hpd_has_internal"),
    )
    ev["call"] = classify_junction_call(res, params=params)
    pts._annotate(
        ev,
        refs,
        n,
        strand,
        source,
        path_group or f"{source}|v2|unknown",
        res.get("raw_support"),
        model=None,
        table="point",
        prior_used=False,
        params=params,
    )


def _derive_event_kind(refs: dict[str, Any], ev: dict[str, Any], params) -> str:
    kind = ev.get("kind")
    if kind in ("ordered", "return", "skip"):
        return kind
    nat = ev.get("native")
    if nat and len(nat) == 2:
        pf = resolve_params(params).path_fusion
        ls = refs[ev["left"]].split_coords
        rs = refs[ev["right"]].split_coords
        delta = cut._gap(ls, int(nat[0]), rs, int(nat[1]), 0)
        return hmm._kind(delta, *cut._thresholds(ls, rs, pf))
    return "ordered"


def relocalize_events_v2(
    out: dict[str, Any],
    read,
    refs: dict[str, Any],
    profile: ErrorProfileV2 | ErrorProfileV3,
    *,
    walk_blocks: list[dict[str, Any]] | None = None,
    params=None,
) -> dict[str, Any]:
    """Item #1 & #3: Re-localize baseline (official) and walk_candidate events under unified Pair-HMM."""
    cfg = resolve_params(params)
    cm = cfg.cut_model
    integrated = out["integrated"]
    sel = integrated["selection"]
    events = sel["events"]
    if not events or out["fused_state"] != "D":
        return out

    strand = integrated.get("strand")
    if strand not in ("+", "-"):
        return out
    seq = read.sequence.upper()
    qual = read.quality
    n = len(seq)
    oseq, oqual = (seq, qual) if strand == "+" else (seq.translate(old._RC)[::-1], qual[::-1])
    path_group = integrated.get("path_group")
    source = sel.get("source", "baseline")

    aligned_blocks = (
        source == "walk_candidate"
        and walk_blocks is not None
        and len(walk_blocks) == len(events) + 1
        and [b.get("donor") for b in walk_blocks] == sel.get("donors")
    )

    # First pass for walk_candidate with valid blocks: compute HMM posteriors directly.
    if aligned_blocks:
        for i, ev in enumerate(events):
            a, b = walk_blocks[i], walk_blocks[i + 1]
            # Avoid crossing neighboring anchor/event bounds
            if ev.get("status") == "conflict":
                continue
            res = hmm.localize_hmm(
                refs,
                oseq,
                oqual,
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
                params=cfg,
            )
            if res["status"] == "ok":
                prev_end = events[i - 1]["ranges"][-1][1] if i > 0 and events[i - 1].get("ranges") else -1
                if res["ranges"][0][0] > prev_end:
                    _attach_hmm_fields(ev, res, refs, n, strand, "walk_candidate", path_group, cfg)
                elif ev.get("point") is not None:
                    ev["call"] = "U"
            elif ev.get("point") is not None and ev.get("call") is None:
                ev["call"] = "U"
        return out

    # Baseline (official) or non-block walk events: refine via localize_around_cut within neighbor bounds.
    pts_existing = [e.get("point") for e in events]
    for i, ev in enumerate(events):
        pt = ev.get("point")
        nat = ev.get("native")
        if type(pt) is not int or not nat or len(nat) != 2:
            continue
        lb = max((pts_existing[j] + 2 for j in range(i) if type(pts_existing[j]) is int), default=0)
        rb = min((pts_existing[j] - 2 for j in range(i + 1, len(events)) if type(pts_existing[j]) is int), default=n)
        if not (lb < pt < rb):
            continue
        orig_kind = _derive_event_kind(refs, ev, cfg)
        res = hmm.localize_around_cut(
            refs,
            oseq,
            oqual,
            ev["left"],
            ev["right"],
            pt,
            nat,
            orig_kind,
            profile,
            left_bound=lb,
            right_bound=rb,
            flank_bp=cfg.path_fusion.v2_flank_bp,
            orig_ranges=ev.get("ranges"),
            hpd_mass=cfg.path_fusion.v2_hpd_mass,
            junction_hpd_mass=cm.j_call_hpd_mass,
            gof_z_max=cm.hmm_gof_z_max,
            max_hpd_width=cm.max_candidate_width,
            affine=True,
            params=cfg,
        )
        if (
            res["status"] == "ok"
            and lb < res["point"] < rb
            and res["kind"] == orig_kind
        ):
            _attach_hmm_fields(ev, res, refs, n, strand, source, path_group, cfg)
            pts_existing[i] = res["point"]
    return out


def _blocks_from_spaced_hits(
    oseq: bytes,
    oqual: bytes,
    refs: dict[str, Any],
    path: list[str],
    intervals: list[tuple[str, int, int]],
    seed_index: SpacedSeedIndex,
    *,
    params=None,
    min_q: int | None = None,
    chain_drift: int | None = None,
    chain_gap: int | None = None,
    leader_band: int | None = None,
    end_proj_tol: int | None = None,
    min_block_markers: int | None = None,
) -> tuple[list[dict[str, Any]], list[int], str | None]:
    """Build ordered donor blocks using 11-bp spaced seeds across candidate donor intervals."""
    ap = resolve_params(params).anchors
    min_q = ap.v2_spaced_min_q if min_q is None else min_q
    chain_drift = ap.v2_spaced_chain_drift if chain_drift is None else chain_drift
    chain_gap = ap.v2_spaced_chain_gap if chain_gap is None else chain_gap
    leader_band = ap.v2_spaced_leader_band if leader_band is None else leader_band
    end_proj_tol = ap.v2_spaced_end_proj_tol if end_proj_tol is None else end_proj_tol
    min_block_markers = ap.v2_spaced_min_block_markers if min_block_markers is None else min_block_markers
    hits = seed_index.hits_for_donors(oseq, oqual, intervals, min_q=min_q)
    # Estimate leader from whichever block has hits, prioritizing the first non-empty block
    anchor_offsets = [r - x for group in hits for r, _, x in group]
    if not hits[0] and not anchor_offsets:
        return [], [0] * len(path), "missing_anchors"
    leader = median(r - x for r, _, x in hits[0]) if hits[0] else median(anchor_offsets)

    blocks, counts = [], []
    for donor, group in zip(path, hits):
        # Two masks can report the same exact seed. Repeated coordinates
        # restart a chain. Preserve historical chaining on legacy panels.
        if len(refs[donor].split_coords) != cut._LEGACY_SLOTS:
            group = list(dict.fromkeys(group))
        centered = [h for h in group if abs(h[0] - h[2] - leader) <= leader_band]
        chains = [walk._retain(c) for _, c in walk._chains(centered, chain_drift, chain_gap)]
        points = max(chains, key=len, default=[])
        counts.append(len(points))
        if points:
            r, x = points[0]
            s, y = points[-1]
            blocks.append(dict(donor=donor, start=r, end=s + _SEED_SPAN, x=x, y=y + _SEED_SPAN, count=len(points)))

    if min(counts) < min_block_markers:
        return blocks, counts, "insufficient_markers"
    if any(a["end"] > b["start"] for a, b in zip(blocks, blocks[1:])):
        return blocks, counts, "marker_order"
    tail = refs[path[-1]]
    projected_end = len(tail.full_seq) + leader
    if leader < -end_proj_tol or abs(len(oseq) - projected_end) > end_proj_tol:
        return blocks, counts, "end_projection"
    return blocks, counts, None


def _build_chimera_ref(
    refs: dict[str, Any],
    donors: list[str],
    cuts_native: list[list[int] | None],
    slot_bounds: list[tuple[int, int]],
) -> bytes:
    """Assemble piece-wise donor reference from native cuts or slot boundaries."""
    parts = []
    cur_start = refs[donors[0]].split_coords[slot_bounds[0][0]][0]
    for i in range(len(donors) - 1):
        nat = cuts_native[i]
        l_seq = refs[donors[i]].full_seq
        if nat is not None:
            lv, rv = int(nat[0]), int(nat[1])
            parts.append(l_seq[cur_start:lv])
            cur_start = rv
        else:
            l_end = refs[donors[i]].split_coords[slot_bounds[i][1] - 1][1]
            r_start = refs[donors[i + 1]].split_coords[slot_bounds[i + 1][0]][0]
            parts.append(l_seq[cur_start:l_end])
            cur_start = r_start
    last_end = refs[donors[-1]].split_coords[slot_bounds[-1][1] - 1][1]
    parts.append(refs[donors[-1]].full_seq[cur_start:last_end])
    return b"".join(parts)


def _score_events_spaced_blocks(
    refs: dict[str, Any],
    oseq: bytes,
    oqual: bytes,
    blocks: list[dict[str, Any]],
    profile: ErrorProfileV3,
    params,
) -> list[dict[str, Any]]:
    """Score gaps between spaced-seed blocks via Pair-HMM without strict 9-mer edge assumption."""
    cfg = resolve_params(params)
    cm = cfg.cut_model
    pf = cfg.path_fusion
    events = []
    for a, b in zip(blocks, blocks[1:]):
        lp, ls = refs[a["donor"]].full_seq, refs[a["donor"]].split_coords
        rp, rs = refs[b["donor"]].full_seq, refs[b["donor"]].split_coords
        start, end, y, x = a["end"], b["start"], a["y"], b["x"]
        n = end - start
        gap = round(cut._gap(ls, y, rs, x, n), 6)
        kind = hmm._kind(gap, *cut._thresholds(ls, rs, pf))
        res = hmm._score_window(
            lp, ls, rp, rs, a["donor"], b["donor"], oseq, oqual,
            start, end, y, x, 0, 0, profile, kind, gap,
            hpd_mass=cfg.path_fusion.v2_hpd_mass,
            junction_hpd_mass=cm.j_call_hpd_mass,
            gof_z_max=cm.hmm_gof_z_max,
            anchor_relax_bp=cfg.anchors.v2_anchor_relax_bp,
            max_unanchored_len=max(cm.hmm_max_unanchored_len, pf.v2_spaced_gap_floor),
            max_hpd_width=max(cm.max_candidate_width, pf.v2_spaced_width_floor),
            affine=True,
            params=cfg,
        )
        events.append(res)
    return events


def _try_fuzzy_tile_recovery(
    out: dict[str, Any],
    t: dict[str, Any],
    oseq: bytes,
    oqual: bytes,
    strand: str,
    refs: dict[str, Any],
    profile: ErrorProfileV3,
    seed_index: SpacedSeedIndex,
    params,
) -> bool:
    """Item #2a: Recover tile_only full_length misses rejected by rigid exact 9-mers."""
    cfg = resolve_params(params)
    pf = cfg.path_fusion
    path, ends = out["tile_path"], out["slot_ends"]
    bounds = [0, *ends, len(t["matrix"])]
    if len(path) == 2 and out["professor"] and (t["geneA"], t["geneB"]) != tuple(path):
        return False

    slot_spans = list(zip(bounds, bounds[1:]))
    intervals = [
        (d, refs[d].split_coords[s_lo][0], refs[d].split_coords[s_hi - 1][1])
        for d, (s_lo, s_hi) in zip(path, slot_spans)
    ]
    blocks, counts, rej = _blocks_from_spaced_hits(oseq, oqual, refs, path, intervals, seed_index, params=cfg)
    if rej:
        return False

    events = _score_events_spaced_blocks(refs, oseq, oqual, blocks, profile, cfg)
    if any(e["status"] != "ok" or e["kind"] != "ordered" for e in events):
        return False
    if not _near(events, ends, pf, refs=refs):
        return False

    # Chimera vs Best Single-Parent GLRT Gate
    cuts_native = [e["native"] for e in events]
    chim_ref = _build_chimera_ref(refs, path, cuts_native, slot_spans)
    ll_chim, gz_chim = hmm.score_single_parent_hmm(oseq, oqual, chim_ref, profile, drift=pf.v2_fuzzy_drift)
    if gz_chim > pf.v2_neg_max_gof_z + pf.v2_fuzzy_gof_slack:
        return False

    cand_singles = list(dict.fromkeys([*path, t.get("best_gene")]))
    ll_best_single = max(
        hmm.score_single_parent_hmm(oseq, oqual, refs[d].full_seq, profile, drift=pf.v2_fuzzy_drift)[0]
        for d in cand_singles if d in refs
    )
    if (ll_chim - ll_best_single) < pf.v2_fuzzy_glrt_min:
        return False

    n = len(oseq)
    band = "high" if out["mean_error"] <= pf.fusion_low_q_error else "low"
    pgroup = f"walk_candidate|v2|{band}"
    for ev in events:
        ev["call"] = classify_junction_call(ev, params=cfg)
        raw_spans = ev["ranges"] if strand == "+" else [[n - hi, n - lo] for lo, hi in reversed(ev["ranges"])]
        ev["raw_ranges"] = raw_spans
        pts._annotate(
            ev, refs, n, strand, "walk_candidate", pgroup,
            ev.get("raw_support"), model=None, table="point", params=cfg,
        )
    sel = dict(
        base_state="D",
        source="walk_candidate",
        donors=list(path),
        events=events,
        topology="ordered_fusion",
        confidence=None,
        official_change=False,
        strand_conflict=False,
    )
    integrated = dict(id=out["id"], strand=strand, selection=sel)
    out.update(
        integrated=integrated,
        evidence=True,
        fused=True,
        fused_state="D",
        route="joint_ordered_fuzzy",
        rejection=None,
        marker_counts=counts,
        fuzzy_glrt=round(ll_chim - ll_best_single, 3),
    )
    return True


def _try_gapped_chimera_recovery(
    out: dict[str, Any],
    t: dict[str, Any],
    read,
    refs: dict[str, Any],
    profile: ErrorProfileV3,
    seed_index: SpacedSeedIndex,
    params,
) -> bool:
    """Item #2b: Rescue deletion-bearing gapped_chimera reads with slot & GLRT evidence."""
    cfg = resolve_params(params)
    pf = cfg.path_fusion
    if t.get("status") != "gapped_chimera" or t.get("matrix") is None:
        return False
    if out["mean_error"] > pf.fusion_max_mean_error:
        return False

    # t["missing"] is 1-based slot numbers
    n_slots = len(t["matrix"])
    missing_zero = {int(s) - 1 for s in (t.get("missing") or []) if 1 <= int(s) <= n_slots}
    present = [i for i in range(n_slots) if i not in missing_zero]
    if len(present) < max(2, pf.fusion_min_blocks * pf.v2_gapped_min_slots):
        return False

    genes = t["genes"]
    sub_mat = [t["matrix"][i] for i in present]
    path, p_ends, gain = slot_path(sub_mat, genes, pf.tile_switch_penalty)
    if not (pf.fusion_min_blocks <= len(path) <= pf.fusion_max_blocks) or len(set(path)) < 2:
        return False
    if gain < pf.v2_gapped_min_gain:
        return False

    # Check reliable winning slots restricted strictly to present slots
    sub_leads = _winners(
        {"genes": genes, "matrix": sub_mat, "status": "gapped_chimera"},
        pf,
    )
    sub_counts = Counter(g for g in sub_leads if g is not None)
    p_bounds = [0, *p_ends, len(present)]
    if not set(sub_counts).issubset(set(path)):
        return False
    if not all(
        (b - a) >= pf.v2_gapped_min_slots and g in sub_leads[a:b]
        for g, a, b in zip(path, p_bounds, p_bounds[1:])
    ):
        return False

    seq_u = read.sequence.upper()
    ori = old._orient(seq_u, read.quality, None, params=cfg, profile=profile)
    if ori is None or ori[4] != t["strand"]:
        return False
    oseq, oqual, _, _, strand = ori

    slot_spans = [(present[a], present[b - 1] + 1) for a, b in zip(p_bounds, p_bounds[1:])]
    # Build contiguous gap-free present slot runs for each donor in path
    run_intervals: list[tuple[int, str, int, int]] = []
    for path_idx, (d, a, b) in enumerate(zip(path, p_bounds, p_bounds[1:])):
        run_start = present[a]
        prev_s = present[a]
        for pi in range(a + 1, b):
            cur_s = present[pi]
            if cur_s != prev_s + 1:
                run_intervals.append((path_idx, d, refs[d].split_coords[run_start][0], refs[d].split_coords[prev_s][1]))
                run_start = cur_s
            prev_s = cur_s
        run_intervals.append((path_idx, d, refs[d].split_coords[run_start][0], refs[d].split_coords[prev_s][1]))

    iv_list = [(d, lo, hi) for _, d, lo, hi in run_intervals]
    ap = cfg.anchors
    raw_hits = seed_index.hits_for_donors(oseq, oqual, iv_list, min_q=ap.v2_gapped_min_q)
    run_blocks: list[tuple[int, dict[str, Any]]] = []
    for (path_idx, donor, _, _), group in zip(run_intervals, raw_hits):
        if not group:
            continue
        if n_slots != cut._LEGACY_SLOTS:
            group = list(dict.fromkeys(group))
        loc_med = median(r - x for r, _, x in group)
        centered = [h for h in group if abs(h[0] - h[2] - loc_med) <= ap.v2_gapped_leader_band]
        chains = [walk._retain(c) for _, c in walk._chains(centered, ap.v2_spaced_chain_drift, ap.v2_spaced_chain_gap)]
        points = max(chains, key=len, default=[])
        if len(points) >= 1:
            r, x = points[0]
            s, y = points[-1]
            run_blocks.append((path_idx, dict(donor=donor, start=r, end=s + _SEED_SPAN, x=x, y=y + _SEED_SPAN, count=len(points))))

    # Require at least one valid anchored run for every donor in path and strictly ordered blocks
    covered_path_idxs = {pi for pi, _ in run_blocks}
    if len(covered_path_idxs) != len(path):
        return False
    if any(a[1]["end"] > b[1]["start"] for a, b in zip(run_blocks, run_blocks[1:])):
        return False

    # Per-block Pair-HMM GLRT (completely invariant to arbitrary deleted gap lengths)
    cand_singles = list(dict.fromkeys([*path, t.get("best_gene")]))
    cand_singles = [d for d in cand_singles if d in refs]
    ll_chim = 0.0
    ll_by_single = {d: 0.0 for d in cand_singles}
    for _, blk in run_blocks:
        bseq = oseq[blk["start"]:blk["end"]]
        bqual = oqual[blk["start"]:blk["end"]]
        if len(bseq) < _SEED_SPAN:
            return False
        bx, by = blk["x"], blk["y"]
        d_own = blk["donor"]
        ll_own, gz_own = hmm.score_single_parent_hmm(bseq, bqual, refs[d_own].full_seq[bx:by], profile, drift=pf.v2_gapped_drift)
        if gz_own > pf.v2_neg_max_gof_z + pf.v2_gapped_gof_slack:
            return False
        ll_chim += ll_own
        for d in cand_singles:
            if d == d_own:
                ll_by_single[d] += ll_own
            else:
                ll_alt, _ = hmm.score_single_parent_hmm(bseq, bqual, refs[d].full_seq[bx:by], profile, drift=pf.v2_gapped_drift)
                ll_by_single[d] += ll_alt

    ll_best_single = max(ll_by_single.values())
    if (ll_chim - ll_best_single) < pf.v2_gapped_glrt_min:
        return False

    # Merge first/last run block per path index for transition localization
    blocks_by_pidx: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for pi, blk in run_blocks:
        blocks_by_pidx[pi].append(blk)
    counts = [sum(blk["count"] for blk in blocks_by_pidx[i]) for i in range(len(path))]

    n = len(oseq)
    band = "high" if out["mean_error"] <= pf.fusion_low_q_error else "low"
    pgroup = f"walk_candidate|v2|{band}"
    events = []
    for i in range(len(path) - 1):
        a_blk = blocks_by_pidx[i][-1]
        b_blk = blocks_by_pidx[i + 1][0]
        left_end_slot = slot_spans[i][1]
        right_start_slot = slot_spans[i + 1][0]
        if left_end_slot != right_start_slot or a_blk["end"] > b_blk["start"]:
            events.append(dict(
                left=path[i], right=path[i + 1], point=None, ranges=[], raw_ranges=[],
                native=None, kind="skip", status="masked_deletion", call="U",
            ))
        else:
            res = _score_events_spaced_blocks(refs, oseq, oqual, [a_blk, b_blk], profile, cfg)[0]
            if res["status"] == "ok":
                res["call"] = classify_junction_call(res, params=cfg)
                res["raw_ranges"] = res["ranges"] if strand == "+" else [[n - hi, n - lo] for lo, hi in reversed(res["ranges"])]
                pts._annotate(
                    res, refs, n, strand, "walk_candidate", pgroup,
                    res.get("raw_support"), model=None, table="point", params=cfg,
                )
                events.append(res)
            else:
                events.append(dict(
                    left=path[i], right=path[i + 1], point=None, ranges=[], raw_ranges=[],
                    native=None, kind=res.get("kind", "ordered"), status=res["status"], call="U",
                ))

    sel = dict(
        base_state="D",
        source="walk_candidate",
        donors=list(path),
        events=events,
        topology="gapped_chimera",
        confidence=None,
        official_change=False,
        strand_conflict=False,
    )
    integrated = dict(id=out["id"], strand=strand, selection=sel)
    out.update(
        integrated=integrated,
        evidence=True,
        fused=True,
        fused_state="D",
        route="joint_gapped",
        rejection=None,
        tile_path=path,
        advantage=gain,
        marker_counts=counts,
        gapped_glrt=round(ll_chim - ll_best_single, 3),
    )
    return True


def maybe_call_negative_glrt(
    out: dict[str, Any],
    t: dict[str, Any],
    read,
    refs: dict[str, Any],
    profile: ErrorProfileV3,
    params=None,
) -> bool:
    """Item #6: Promote clear single-parent U reads to definitive negative N via Pair-HMM GLRT."""
    cfg = resolve_params(params)
    pf = cfg.path_fusion
    if (
        out["fused_state"] != "U"
        or t.get("status") != "full_length"
        or out["professor"]
        or out["advantage"] > 0
        or len(set(out["integrated"]["selection"].get("donors") or [])) >= 2
        or out["mean_error"] > pf.fusion_max_mean_error
        or t.get("matrix") is None
        or out.get("rejection") == "strand_or_event_conflict"
    ):
        return False

    best_d = t.get("best_gene")
    if best_d not in refs:
        return False
    if t.get("improvement", 99) > pf.v2_neg_max_improvement:
        return False
    counts = out["reliable_slots"]
    n_slots = len(t["matrix"])
    if n_slots < 2 or n_slots != len(refs[best_d].split_coords):
        return False
    required = pf.v2_neg_min_reliable_slots
    if required == LEGACY_V041.path_fusion.v2_neg_min_reliable_slots:
        required = n_slots // 2 + 1
    if counts.get(best_d, 0) < required:
        return False
    other_max = max((c for g, c in counts.items() if g != best_d), default=0)
    if other_max > pf.v2_neg_max_other_slots:
        return False

    seq_u = read.sequence.upper()
    if abs(len(seq_u) - len(refs[best_d].full_seq)) > pf.v2_neg_len_tol:
        return False
    ori = old._orient(seq_u, read.quality, None, params=cfg, profile=profile)
    if ori is None or ori[4] != t.get("strand"):
        return False
    oseq, oqual, _, _, _ = ori

    # Find second best donor by matrix column sum
    genes = t["genes"]
    col_sums = sorted((sum(row[j] for row in t["matrix"]), genes[j]) for j in range(len(genes)))
    if col_sums[0][1] != best_d and col_sums[0][0] < col_sums[1][0]:
        return False
    second_d = next((g for _, g in col_sums if g != best_d and g in refs), None)

    ll_best, gz_best = hmm.score_single_parent_hmm(oseq, oqual, refs[best_d].full_seq, profile, drift=pf.v2_neg_drift)
    if gz_best > pf.v2_neg_max_gof_z:
        return False
    if second_d is not None:
        ll_second, _ = hmm.score_single_parent_hmm(oseq, oqual, refs[second_d].full_seq, profile, drift=pf.v2_neg_drift)
        if (ll_best - ll_second) < pf.v2_neg_min_ll_margin:
            return False
    else:
        ll_second = ll_best

    out.update(
        fused_state="N",
        route="single_parent_glrt",
        single_parent_donor=best_d,
        single_parent_gof_z=round(gz_best, 3),
        single_parent_ll_margin=round(ll_best - ll_second, 3),
    )
    return True


def _refresh_context(out: dict[str, Any], t: dict[str, Any], refs: dict[str, Any], pf) -> None:
    """Recompute teacher_agreement and event_context after any v2 route mutation."""
    leads = _winners(t, pf)
    counts = Counter(g for g in leads if g is not None)
    profile = t.get("profile", [])
    best, margin = _split(profile)
    out["reliable_slots"] = dict(counts)
    out.update(best_split=best, split_margin=margin, event_context=[])
    chosen = out["integrated"]["selection"]
    teacher = (t["geneA"], t["geneB"])
    named = out["professor"] and t["matrix"] is not None and all(g in refs for g in teacher)
    if named and chosen["donors"]:
        out["teacher_agreement"] = teacher == (chosen["donors"][0], chosen["donors"][-1])
    for e in chosen["events"]:
        pair = e["left"], e["right"]
        pair_split, pair_margin = _split(profile, pair)
        out["event_context"].append(
            dict(
                left=pair[0],
                right=pair[1],
                left_reliable_slots=counts[pair[0]] if leads else None,
                right_reliable_slots=counts[pair[1]] if leads else None,
                professor_pair=(set(pair) == set(teacher)) if named else None,
                best_split=best,
                split_margin=margin,
                pair_split=pair_split,
                pair_margin=pair_margin,
            )
        )


def _orient_with_spaced(seq_u: bytes, qual: bytes, refs: dict[str, Any], seed_index: SpacedSeedIndex, path: list[str], expected_strand: str | None, params=None) -> tuple[bytes, bytes, str] | None:
    if expected_strand not in ("+", "-"):
        return None
    intervals = [(d, 0, len(refs[d].full_seq)) for d in dict.fromkeys(path) if d in refs]
    f_hits = sum(len(g) for g in seed_index.hits_for_donors(seq_u, qual, intervals, min_q=33))
    r_seq = seq_u.translate(old._RC)[::-1]
    r_qual = qual[::-1]
    r_hits = sum(len(g) for g in seed_index.hits_for_donors(r_seq, r_qual, intervals, min_q=33))
    ap = resolve_params(params).anchors
    if max(f_hits, r_hits) < ap.orient_min_votes or abs(f_hits - r_hits) < ap.orient_min_lead:
        return None
    chosen_strand = "+" if f_hits > r_hits else "-"
    if chosen_strand != expected_strand:
        return None
    return (seq_u, qual, "+") if chosen_strand == "+" else (r_seq, r_qual, "-")


def process_v2(
    x: dict[str, Any],
    t: dict[str, Any],
    read,
    rank: dict[str, Any],
    profile: ErrorProfileV2 | ErrorProfileV3,
    *,
    walk_blocks: list[dict[str, Any]] | None = None,
    seed_index: SpacedSeedIndex | None = None,
    params=None,
) -> dict[str, Any]:
    """Run baseline bp_fusion.process followed by all v2 Pair-HMM & path/negative upgrades."""
    from . import bp_fusion as fusion

    cfg = resolve_params(params)
    pf = cfg.path_fusion
    prof3 = as_v3(profile)
    refs = old._walk.refs
    if seed_index is None:
        seed_index = SpacedSeedIndex(refs)

    out = fusion.process(x, t, read, rank, params=cfg)
    changed_path = False

    # 1. Path recovery branches when fused_state == U
    if out["fused_state"] == "U":
        rej = out.get("rejection")
        if out.get("route") == "tile_only" and rej in ("insufficient_markers", "missing_first_anchor", "end_projection"):
            ori = old._orient(read.sequence.upper(), read.quality, None, params=cfg, profile=prof3)
            if ori is not None and ori[4] == t.get("strand"):
                changed_path = _try_fuzzy_tile_recovery(
                    out, t, ori[0], ori[1], ori[4], refs, prof3, seed_index, cfg,
                )
        elif rej == "orientation" and t.get("status") == "full_length" and out["mean_error"] <= pf.fusion_max_mean_error:
            path, ends, gain = out["tile_path"], out["slot_ends"], out["advantage"]
            bounds = [0, *ends, len(t["matrix"])]
            leads = _winners(t, pf)
            counts = out["reliable_slots"]
            eligible = (
                pf.fusion_min_blocks <= len(path) <= pf.fusion_max_blocks
                and gain >= pf.fusion_min_gain
                and set(counts).issubset(set(path))
                and all(b - a >= pf.fusion_min_block_slots and g in leads[a:b] for g, a, b in zip(path, bounds, bounds[1:]))
            )
            if eligible:
                ori_s = _orient_with_spaced(read.sequence.upper(), read.quality, refs, seed_index, path, t.get("strand"), params=cfg)
                if ori_s is not None:
                    changed_path = _try_fuzzy_tile_recovery(
                        out, t, ori_s[0], ori_s[1], ori_s[2], refs, prof3, seed_index, cfg,
                    )
        if not changed_path and t.get("status") == "gapped_chimera":
            changed_path = _try_gapped_chimera_recovery(
                out, t, read, refs, prof3, seed_index, cfg,
            )

    # 2. Cut relocalization & formal J call on D reads (both baseline and walk_candidate)
    if out["fused_state"] == "D" and not changed_path:
        relocalize_events_v2(out, read, refs, prof3, walk_blocks=walk_blocks, params=cfg)

    # 3. Single-parent negative promotion U -> N
    if out["fused_state"] == "U":
        maybe_call_negative_glrt(out, t, read, refs, prof3, params=cfg)

    if changed_path:
        _refresh_context(out, t, refs, cfg.path_fusion)
    return out
