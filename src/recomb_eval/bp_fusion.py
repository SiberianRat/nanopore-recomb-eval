"""This entry point is deprecated in favor of recomb_eval.bp_pipeline_v3.

Combine Professor slot distances with frozen walk selections for read-level QC.
"""

import argparse
import json
import math
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from itertools import zip_longest
from pathlib import Path
from statistics import median

from . import bp_walk as walk
from .bp_walk_cut import _LEGACY_SLOTS
from . import bp_walk_cli as old
from . import bp_walk_review as review
from .params import LEGACY_V041, resolve_params


def slot_path(matrix, genes, penalty=None, params=None):
    """Return donor runs, exclusive slot ends and gain over the best single donor."""
    if matrix is None:
        return [], [], 0
    if penalty is None:
        penalty = resolve_params(params).path_fusion.tile_switch_penalty
    if (len(matrix) < 2 or len(genes) < 2 or len(set(genes)) != len(genes)
            or not math.isfinite(penalty) or penalty < 0):
        raise ValueError("invalid slot panel or switch penalty")
    cols = range(len(genes))
    cost = [0] * len(genes)
    totals = cost.copy()
    parents = []
    for row in matrix:
        if len(row) != len(cols) or any(type(d) is not int or d < 0 for d in row):
            raise ValueError("invalid slot distances")
        best = min(cols, key=cost.__getitem__)
        switch = cost[best] + penalty
        prev = [best if switch < cost[j] else j for j in cols]
        parents.append(prev)
        cost = [row[j] + min(cost[j], switch) for j in cols]
        totals = [v + d for v, d in zip(totals, row)]
    j = min(cols, key=cost.__getitem__)
    gain = min(totals) - cost[j]
    path = []
    for prev in reversed(parents):
        path.append(genes[j])
        j = prev[j]
    path.reverse()
    ends = [i for i in range(1, len(path)) if path[i] != path[i - 1]]
    return [path[i] for i in [0, *ends]], ends, gain


def _winners(t, pf=None):
    pf = pf if pf is not None else resolve_params(None).path_fusion
    genes, matrix = t["genes"], t["matrix"]
    if matrix is None:
        if t.get("leads") or t.get("profile") or t["status"] not in ("concatemer", "truncated"):
            raise ValueError("inconsistent missing matrix")
        return []
    if t["status"] in ("concatemer", "truncated"):
        raise ValueError("unexpected matrix")
    leads = []
    for row in matrix:
        best = min(range(len(genes)), key=row.__getitem__)
        second = min(d for i, d in enumerate(row) if i != best)
        leads.append([genes[best], row[best], second])
    if "leads" in t and t["leads"] != leads:
        raise ValueError("leads disagree with matrix")
    return [g if a <= pf.tile_winner_max_ed and b - a >= pf.tile_winner_min_margin else None for g, a, b in leads]


def _split(profile, pair=None):
    splits = sorted((cost, i) for i, (a, b, cost) in enumerate(profile, 1)
                    if pair is None or (a, b) == pair)
    if not splits:
        return None, None
    return splits[0][1], splits[1][0] - splits[0][0] if len(splits) > 1 else None


def _validate(x, t, read):
    rid = read.read_id.decode() if isinstance(read.read_id, bytes) else read.read_id
    row = x["recovered"]
    seq, qual = read.sequence.upper(), read.quality
    if (not isinstance(rid, str) or not rid or any(r["id"] != rid for r in (x, t, row))
            or any(type(r["length"]) is not int or r["length"] != len(seq) for r in (x, t))
            or not seq or len(qual) != len(seq) or any(q < 33 or q > 126 for q in qual)
            or seq.translate(None, b"ACGTRYSWKMBDHVN")):
        raise ValueError(f"invalid aligned read {rid!r}")
    if (t["genes"] != sorted(old._walk.refs) or row["selection"]["base_state"] not in ("D", "N", "U")
            or any(s not in (None, "+", "-") for s in (row["strand"], x["base_strand"], t["strand"]))):
        raise ValueError(f"invalid panel, state or strand on {rid!r}")
    n_slots = len(next(iter(old._walk.refs.values())).split_coords)
    if (n_slots < 2 or any(len(r.split_coords) != n_slots for r in old._walk.refs.values())
            or (t["matrix"] is not None and len(t["matrix"]) != n_slots)):
        raise ValueError(f"inconsistent slot count on {rid!r}")
    profile = t.get("profile", [])
    if profile and (len(profile) != n_slots - 1 or any(
            a == b or a not in old._walk.refs or b not in old._walk.refs or type(v) is not int or v < 0
            for a, b, v in profile)):
        raise ValueError(f"invalid split profile on {rid!r}")
    if t["chimeric"] not in (False, True) or not isinstance(t["status"], str):
        raise ValueError(f"invalid Professor call on {rid!r}")


def _panel_default(value, legacy, attribute):
    """Use cached panel geometry for nonlegacy designs unless the caller tuned the gate."""
    geometry = getattr(old._walk, "geometry", None)
    if geometry is not None and geometry.n_slots != _LEGACY_SLOTS and value == legacy:
        return getattr(geometry, attribute)
    return value


def _blocks(ori, path, bounds, anchors=None):
    ap = anchors if anchors is not None else resolve_params(None).anchors
    seq, qual = ori[:2]
    hits = [[] for _ in path]
    intervals = []
    for donor, start, end in zip(path, bounds, bounds[1:]):
        slots = old._walk.refs[donor].split_coords
        intervals.append((slots[start][0], slots[end - 1][1]))
    min_q = 33 + ap.walk_min_q
    k = ap.k
    for r, donor, native, q in review._markers(seq, qual, min_q=min_q, k=k):
        if q < min_q:
            continue
        for i, (lo, hi) in enumerate(intervals):
            if donor == path[i] and lo <= native and native + k <= hi:
                hits[i].append((r, donor, native))
    if not hits[0]:
        return [], [0] * len(path), "missing_first_anchor"
    leader = median(r - x for r, _, x in hits[0])
    blocks, counts = [], []
    for donor, group in zip(path, hits):
        centered = (h for h in group if abs(h[0] - h[2] - leader) <= ap.fusion_leader_band)
        chains = (walk._retain(c) for _, c in walk._chains(centered, ap.fusion_chain_drift, ap.fusion_chain_gap))
        points = max(chains, key=len, default=[])
        counts.append(len(points))
        if points:
            blocks.append(walk._block(donor, points))
    if min(counts) < ap.fusion_min_block_markers or sum(counts) < ap.fusion_min_total_markers:
        return blocks, counts, "insufficient_markers"
    if any(a["end"] > b["start"] for a, b in zip(blocks, blocks[1:])):
        return blocks, counts, "marker_order"
    tail = old._walk.refs[path[-1]]
    projected_end = len(tail.full_seq) + leader
    tol = _panel_default(ap.fusion_end_proj_tol, LEGACY_V041.anchors.fusion_end_proj_tol, "end_proj_tol")
    if leader < -tol or abs(len(seq) - projected_end) > tol:
        return blocks, counts, "end_projection"
    return blocks, counts, None


def _near(events, ends, pf=None, *, refs=None):
    refs = old._walk.refs if refs is None else refs
    tol = (pf if pf is not None else resolve_params(None).path_fusion).native_region_tol
    if refs is getattr(old._walk, "refs", None):
        tol = _panel_default(tol, LEGACY_V041.path_fusion.native_region_tol, "native_region_tol")
    for e, end in zip(events, ends, strict=True):
        if e.get("native") is not None:
            ls, rs = refs[e["left"]].split_coords, refs[e["right"]].split_coords
            if not 0 < end < len(ls) or len(ls) != len(rs):
                return False
            left, right = ls[end - 1][1], rs[end][0]
            a, b = e["native"]
            if abs(a - left) > tol or abs(b - right) > tol:
                return False
    return True


def _ordered(out, x, t, read, rank, ori, bounds, params=None):
    cfg = resolve_params(params)
    path, ends = out["tile_path"], out["slot_ends"]
    if len(path) == 2 and out["professor"] and (t["geneA"], t["geneB"]) != tuple(path):
        return "professor_pair"
    blocks, out["marker_counts"], rejection = _blocks(ori, path, bounds, cfg.anchors)
    if rejection:
        return rejection
    seq, qual, lo, hi, strand = ori
    use_default = cfg == LEGACY_V041
    events = (old._events(seq, qual, blocks, strand, lo, hi)
              if use_default else old._events(seq, qual, blocks, strand, lo, hi, params=cfg))
    if any(e["kind"] != "ordered" or e["status"] == "conflict" for e in events):
        return "event_geometry"
    if not _near(events, ends, cfg.path_fusion):
        return "native_region"
    for event in events:
        event["call"] = "U"
    row = dict(id=x["id"], strand=strand, status="ok", blocks=blocks, events=events, decision="candidate")
    row["selection"] = old.select_path(row, dict(state="U", strand=None, events=[]))
    row["selection"]["topology"] = "ordered_fusion"
    pred = dict(id=x["id"], length=len(seq), base_strand=x["base_strand"], reason=x["reason"], complete=row)
    # Review runs pts.process on this exact candidate before ranking its point choices.
    ranked = (review.process(pred, read, old._walk.refs, rank, model=None)["ranked"]
              if use_default else review.process(pred, read, old._walk.refs, rank, model=None, params=cfg)["ranked"])
    if not _near(ranked["selection"]["events"], ends, cfg.path_fusion):
        return "native_region"
    out.update(integrated=ranked, fused=True, fused_state="D", route="joint_ordered")
    return None


def process(x, t, read, rank, params=None):
    cfg = resolve_params(params)
    pf = cfg.path_fusion
    _validate(x, t, read)
    row = x["recovered"]
    sel = row["selection"]
    state, donors, events = sel["base_state"], sel["donors"], sel["events"]
    path, ends, gain = slot_path(t["matrix"], t["genes"], params=cfg)
    leads = _winners(t, pf)
    counts = Counter(g for g in leads if g is not None)
    error = sum(old._ERROR[q] for q in read.quality) / len(read.quality)
    official = state == "D"
    out = dict(id=x["id"], length=x["length"], reason=x["reason"], base_state=state,
               official=official, professor=bool(t["chimeric"]), evidence=official, fused=official,
               fused_state=state, route="official" if official else "none", recovered=deepcopy(row),
               integrated=deepcopy(row), tile_path=path, slot_ends=ends, advantage=gain, marker_counts=[],
               status=t["status"], improvement=t["improvement"], teacher_agreement=None,
               low_quality=error > pf.fusion_low_q_error, mean_error=error, reliable_slots=dict(counts), rejection=None)
    out["baseline_metadata"] = {k: deepcopy(x[k]) for k in (
        "path_confidence", "path_group", "path_n", "path_calibration_key", "rank_audit", "recovery_reason"
    ) if k in x}
    strand = t["strand"]
    conflict = (sel.get("strand_conflict") or x.get("recovery_reason") == "strand_conflict"
                or any(e.get("status") == "conflict" for e in events)
                or any(s is not None and s != strand for s in (row["strand"], x["base_strand"])))
    if state == "U" and conflict:
        out["rejection"] = "strand_or_event_conflict"
    elif state == "U" and len(set(donors)) >= 2 and strand and row["strand"] == strand:
        aligned = (len(events) + 1 == len(donors) and all(
            (e.get("left"), e.get("right")) == (a, b) for e, a, b in zip(events, donors, donors[1:])))
        strong_return = _panel_default(pf.strong_return_gap, LEGACY_V041.path_fusion.strong_return_gap,
                                       "strong_return_gap")
        has_return = any(e.get("kind") == "return" and e.get("gap") is not None
                         and e["gap"] <= strong_return for e in events)
        if aligned and has_return:
            if len(set(donors).intersection(counts)) >= 2:
                out.update(evidence=True, fused=True, fused_state="D", route="tile_walk")
            elif t["status"] == "concatemer" and t["matrix"] is None:
                out.update(evidence=True, fused=True, fused_state="D", route="structural_walk")
    elif state == "U" and not donors and not events and t["status"] == "full_length" and error <= pf.fusion_max_mean_error:
        bounds = [0, *ends, len(leads)]
        eligible = (pf.fusion_min_blocks <= len(path) <= pf.fusion_max_blocks and gain >= pf.fusion_min_gain
                    and counts.keys() <= set(path)
                    and all(b - a >= pf.fusion_min_block_slots and g in leads[a:b]
                            for g, a, b in zip(path, bounds, bounds[1:])))
        if eligible:
            ori = (old._orient(read.sequence.upper(), read.quality, None)
                   if cfg == LEGACY_V041 else old._orient(read.sequence.upper(), read.quality, None, params=cfg))
            if ori is None or ori[4] != strand:
                out["rejection"] = "orientation"
            else:
                out.update(evidence=True, route="tile_only")
                out["rejection"] = _ordered(out, x, t, read, rank, ori, bounds, params=cfg)
    profile = t.get("profile", [])
    best, margin = _split(profile)
    out.update(best_split=best, split_margin=margin, event_context=[])
    chosen = out["integrated"]["selection"]
    teacher = (t["geneA"], t["geneB"])
    named = out["professor"] and t["matrix"] is not None and all(g in old._walk.refs for g in teacher)
    if named and chosen["donors"]:
        out["teacher_agreement"] = teacher == (chosen["donors"][0], chosen["donors"][-1])
    for e in chosen["events"]:
        pair = e["left"], e["right"]
        pair_split, pair_margin = _split(profile, pair)
        out["event_context"].append(dict(left=pair[0], right=pair[1],
            left_reliable_slots=counts[pair[0]] if leads else None,
            right_reliable_slots=counts[pair[1]] if leads else None,
            professor_pair=(set(pair) == set(teacher)) if named else None,
            best_split=best, split_margin=margin, pair_split=pair_split, pair_margin=pair_margin))
    return out


def records(reviews, tiles, reads):
    seen = set()
    for x, t, read in zip_longest(reviews, tiles, reads):
        if x is None or t is None or read is None:
            raise ValueError("review, tile and FASTQ counts differ")
        rid = x["id"]
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ValueError(f"empty or duplicate read ID {rid!r}")
        seen.add(rid)
        yield x, t, read


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "fastq", "review", "tiles", "rank", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--params", type=Path, default=None, help="optional PipelineParams JSON")
    parser.add_argument("--error-profile", type=Path, default=None, help="optional ErrorProfileV2/V3 JSON")
    parser.add_argument("--cut-model", choices=("legacy", "hmm"), default="legacy")
    parser.add_argument("--v2-fusion", action="store_true", help="enable unified v2 HMM/rescue/negative fusion engine")
    parser.add_argument("--num-fragments", type=int, default=15)
    args = parser.parse_args(argv)
    inputs = (args.manifest, args.fastq, args.review, args.tiles, args.rank)
    if args.out.exists() and any(args.out.samefile(p) for p in inputs):
        parser.error("--out must be separate from all inputs")
    if (args.v2_fusion or args.cut_model == "hmm") and args.error_profile is None:
        parser.error("--v2-fusion / --cut-model hmm requires --error-profile")
    from .error_profile import load_error_profile
    from .params import load_json
    cfg = load_json(args.params) if args.params else None
    prof = load_error_profile(args.error_profile) if args.error_profile else None
    rank = review.validate(json.loads(args.rank.read_text(encoding="utf-8")))
    design = old.load_design_manifest(args.manifest, num_fragments=args.num_fragments, split_points=None)
    old._init(design.constructs, False)
    if isinstance(old._walk, Exception):
        raise old._walk
    seed_idx = None
    fv2_mod = None
    if args.v2_fusion or args.cut_model == "hmm":
        from . import bp_fusion_v2 as fv2_mod
        seed_idx = fv2_mod.SpacedSeedIndex(old._walk.refs)
    with ExitStack() as stack:
        reviews, tiles = (old.cli._rows(stack.enter_context(old.cli._open(p, "rt")))
                          for p in (args.review, args.tiles))
        write = stack.enter_context(old.cli._out(args.out))
        for x, t, read in records(reviews, tiles, old.iter_fastq(args.fastq)):
            if fv2_mod is not None:
                write(fv2_mod.process_v2(x, t, read, rank, prof, seed_index=seed_idx, params=cfg))
            else:
                write(process(x, t, read, rank, params=cfg))


if __name__ == "__main__":
    main()
