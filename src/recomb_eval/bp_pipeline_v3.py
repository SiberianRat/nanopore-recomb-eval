"""Call recombination from FASTQ or Professor tiles using Walk and affine Pair-HMM.

The default preset is adaptive_v05. FASTQ defaults to clustering. Supplying reviews defaults to per-read
v2 fusion. With explicit clustering, raw review coordinates are used only for
singletons. A consensus uses its own coordinates and a representative tile.
Without controls or a saved profile the synthetic Phred prior is used unless
optional self-calibration finds enough high-confidence single-parent reads.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing, contextmanager
import csv
from dataclasses import replace
import gzip
import hashlib
import heapq
from itertools import groupby, islice
import json
import math
from pathlib import Path
import sqlite3
import tempfile
from typing import Any
from zlib import crc32

from . import bp_browser_export as browser
from . import bp_cal_v2 as cal
from . import bp_cluster_polish as cp
from . import bp_cut_hmm as hmm
from . import bp_deletions as deletions
from . import bp_fusion_v2 as fv2
from . import bp_lattice
from . import bp_walk
from . import bp_walk_cli as walk
from . import bp_walk_points as points
from . import bp_walk_review as review
from . import error_profile as ep
from .adaptive_thresholds import derive_neg_thresholds, derive_walk_thresholds, project_core_insert
from .bp_fusion import slot_path
from .io_preprocess import FastqRead, iter_fastq, revcomp
from .panel_geometry import derive_panel_geometry, geometry_to_dict
from .params import ADAPTIVE_V05, load_json, params_sha256, resolve_params
from .reference import load_design_manifest


def _fragment_count(path: Path) -> int:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        first = handle.readline()
        handle.seek(0)
        rows = csv.DictReader(handle, delimiter="\t" if "\t" in first else ",")
        if "fragment_index" not in (rows.fieldnames or ()):
            return 15
        counts = Counter(row["construct_id"].strip() for row in rows)
        if len(set(counts.values())) != 1:
            raise ValueError("Expected a uniform fragment count per construct")
        return next(iter(counts.values()))


def default_phred_profile_v3() -> ep.ErrorProfileV3:
    """Promote a synthetic Q20 prior (one pseudo-read, 80/20 sub/ins, 0.2% deletions).

    The Q-dependent total error follows Phred with the profile converter's
    numerical floors. Pseudo-counts set the indel mix, not observed read counts.
    """
    phred = [10 ** (-q / 10) for q in range(94)]
    prior = ep.from_qc_profile_v1(dict(
        probabilities=[phred, phred], reads_used=1, query_bases=1000,
        substitutions=8, insertions_by_context=[1, 1], deletions_by_context=[1, 1],
    ))
    return replace(ep.as_v3(prior), source="default_phred")


def _profile(design, path, controls, labels):
    if labels and not controls:
        raise ValueError("control_labels_path requires control_fastq_path")
    if path and controls:
        raise ValueError("Choose either an error profile or control FASTQ")
    if path:
        return ep.as_v3(ep.load_error_profile(path)), "error_profile"
    if controls:
        if labels and labels.suffix.lower() == ".json":
            labels = json.loads(labels.read_text(encoding="utf-8-sig"))
            if not isinstance(labels, dict):
                raise ValueError("Expected a JSON object mapping control IDs to parents")
        return ep.fit_from_controls_v3(iter_fastq(controls), design, labels=labels), "controls"
    return default_phred_profile_v3(), "default_phred"


def _indexed_rows(path):
    rows = {}
    if path:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    rid = row["id"]
                    if not rid or rid in rows:
                        raise ValueError(f"Empty or duplicate ID {rid!r} in {path}")
                    rows[rid] = row
    return rows


def _secondary_wins(anchors, donor, seq, qual, lo, refs, profile, drift):
    """Check competing marker chains even if Walk dropped them from the final path."""
    parent = refs[donor].full_seq
    for block in anchors:
        other = block["donor"]
        if other == donor:
            continue
        start, end = block["start"], block["end"]
        if end - start < 30:
            continue
        if start < lo or end - lo > len(parent) or "x" not in block or "y" not in block:
            # Do not explain away a distinct terminal donor as an adapter.
            return True
        alt = refs[other].full_seq[block["x"]:block["y"]]
        single = parent[start - lo:end - lo]
        segment = seq[start:end], qual[start:end]
        ll_alt, _ = hmm.score_single_parent_hmm(*segment, alt, profile, drift=drift)
        ll_parent, _ = hmm.score_single_parent_hmm(*segment, single, profile, drift=drift)
        if ll_alt > ll_parent:
            return True
    return False


def _single_parent_fit(panel, seq, qual, refs, profile, pf, lo, hi, anchors, *,
                       is_consensus=False, overdisp_rho=None):
    """Apply the same likelihood, fit and secondary-anchor gates to calls and controls."""
    core_seq, core_qual = seq[lo:hi], qual[lo:hi]
    consensus = dict(is_consensus=True, overdisp_rho=overdisp_rho) if is_consensus else {}
    scores = []
    for donor in panel:
        parent = refs[donor].full_seq
        neg = derive_neg_thresholds(len(parent), len(refs), profile, pf)
        if abs(len(parent) - len(core_seq)) <= neg["len_tol"]:
            ll, z = hmm.score_single_parent_hmm(core_seq, core_qual, parent, profile,
                                                drift=neg["drift"], **consensus)
            scores.append((ll, donor, z, neg))
    if not scores:
        return None
    scores.sort(key=lambda s: s[0], reverse=True)
    ll, donor, z, neg = scores[0]
    margin = ll - scores[1][0] if len(scores) > 1 else None
    if not math.isfinite(ll) or not math.isfinite(z) or z > neg["max_gof_z"]:
        return None
    if margin is not None and (not math.isfinite(margin) or margin < neg["min_ll_margin"]):
        return None
    if _secondary_wins(anchors, donor, seq, qual, lo, refs, profile, neg["drift"]):
        return None
    return donor, z, margin, neg


def _record_core(row, lo, hi, t5, t3):
    row.update(core_span=[lo, hi], truncation_5p=t5, truncation_3p=t3)


def _negative(row, panel, seq, qual, refs, profile, pf, core_span=None, trunc_5p=0, trunc_3p=0, *,
              is_consensus=False, overdisp_rho=None):
    """Test the best fitting marker candidates without relaxing tile vetoes."""
    blocks = row["blocks"]
    if core_span is None:
        lo, hi, trunc_5p, trunc_3p = project_core_insert(len(seq), blocks, refs)
        if hi - lo < 50:
            lo, hi, trunc_5p, trunc_3p = 0, len(seq), 0, 0
    else:
        lo, hi = core_span
    _record_core(row, lo, hi, trunc_5p, trunc_3p)
    if (not row["strand"] or row["mean_error"] > pf.fusion_max_mean_error
            or row["status"] in ("panel_overflow", "too_many_blocks")
            or len({b["donor"] for b in blocks}) > 1):
        return
    fit = _single_parent_fit(panel, seq, qual, refs, profile, pf, lo, hi,
                             [*blocks, *row.get("stage1", ())],
                             is_consensus=is_consensus, overdisp_rho=overdisp_rho)
    if fit is None:
        return
    donor, z, margin, neg = fit
    if not blocks or blocks[0]["donor"] != donor:
        row["blocks"] = [dict(donor=donor, start=lo, end=hi)]
    row.update(fused_state="N", route="single_parent_glrt", donors=[donor],
               single_parent_donor=donor, single_parent_gof_z=z, single_parent_ll_margin=margin,
               neg_thresholds=neg)


def self_calibrate_profile(reads, design, cfg=None, *, max_reads: int = 400,
                           min_reads: int = 15) -> tuple[ep.ErrorProfileV3, str, int]:
    """Fit on the lowest-Z single-block cores, retaining only a bounded shortlist."""
    cfg = ADAPTIVE_V05 if cfg is None else resolve_params(cfg)
    walk._init(design.constructs, False, params=cfg)
    if isinstance(walk._walk, Exception):
        raise walk._walk
    refs = walk._walk.refs
    prior = default_phred_profile_v3()
    # A small panel fits in the HMM shortlist without any k-mer screening.
    parent_kmers = {d: ep._kmer_set(r.full_seq) for d, r in refs.items()} if len(refs) > 3 else {}

    def candidates():
        for read in islice(reads, max(2000, 5 * max_reads)):
            oriented = walk._orient(read.sequence.upper(), read.quality, None, params=cfg, profile=prior)
            if not oriented:
                continue
            seq, qual, *_ = oriented
            prop = walk._walk.propose(seq, qual, 0, len(seq), params=cfg, profile=prior)
            blocks = prop["blocks"]
            if len(blocks) != 1:
                continue
            lo, hi, _, _ = project_core_insert(len(seq), blocks, refs)
            donor = blocks[0]["donor"]
            panel = prop["panel"] if parent_kmers else refs
            others = [d for d in panel if d != donor][:2]
            if parent_kmers and len(others) < 2:
                words = ep._kmer_set(seq[lo:hi])
                others = heapq.nsmallest(2, (d for d in refs if d != donor),
                                         key=lambda d: (-len(words & parent_kmers[d]), d))
            fit = _single_parent_fit([donor, *others], seq, qual, refs, prior, cfg.path_fusion,
                                     lo, hi, prop.get("stage1", ()))
            if fit and fit[0] == donor:
                yield fit[1], donor, FastqRead(cp._read_id_str(read), seq[lo:hi], qual[lo:hi], 0)

    chosen = heapq.nsmallest(max_reads, candidates(), key=lambda item: item[0])
    if len(chosen) < min_reads:
        return prior, "default_phred_fallback", len(chosen)
    labels = {r.read_id: donor for _, donor, r in chosen}
    # Hash the normalized design, including slot boundaries, independent of manifest syntax.
    panel = [(d, r.full_seq.decode("ascii"), r.split_coords) for d, r in sorted(refs.items())]
    digest = hashlib.sha256(json.dumps(panel, separators=(",", ":")).encode()).hexdigest()
    prof = ep.fit_from_controls_v3([r for _, _, r in chosen], design, labels=labels,
                                   design_sha256=digest, use_edlib=True, semiglobal=False)
    return replace(prof, source="self_calibrated"), "self_calibrated", len(chosen)


def _walk_events(seq, qual, strand, blocks, refs, profile, cfg, *, spaced_donor=None, is_consensus=False):
    cm = cfg.cut_model
    events = []
    for left, right in zip(blocks, blocks[1:]):
        event = hmm.localize_hmm(
            refs, seq, qual, left, right, profile, affine=True, params=cfg, spaced_donor=spaced_donor,
            is_consensus=is_consensus, overdisp_rho=cfg.clustering.consensus_overdisp_rho,
            hpd_mass=cfg.path_fusion.v2_hpd_mass, junction_hpd_mass=cm.j_call_hpd_mass,
            gof_z_max=cm.hmm_gof_z_max, anchor_relax_bp=cfg.anchors.v2_anchor_relax_bp,
            max_unanchored_len=cm.hmm_max_unanchored_len, max_hpd_width=cm.max_candidate_width,
        )
        event["call"] = fv2.classify_junction_call(event, params=cfg)
        event.pop("candidates_detail", None)
        if event["status"] == "ok":
            _, lo, hi = points.shifts(refs, event)
            event.update(shift_min=lo, shift_max=hi,
                         raw_point=len(seq) - event["point"] if strand == "-" else event["point"])
        events.append(event)
    return events


def _rescue_single_block_chimera(row, seq, qual, strand, refs, profile, seeds, geom, cfg, *,
                                  is_consensus=False):
    """Test the strongest independent spaced chain on an unexplained core arm."""
    ap, pf = cfg.anchors, cfg.path_fusion
    if strand not in ("+", "-") or row["mean_error"] > pf.fusion_max_mean_error:
        return
    blk, = row["blocks"]
    parent = refs[blk["donor"]].full_seq
    lo, hi = row.get("core_span") or (0, len(seq))
    min_arm = max(30, int(0.75 * geom.slot_len_median))
    arms = []
    if blk["start"] - lo >= min_arm and blk["x"] >= 30:
        arms.append((lo, blk["start"]))
    if hi - blk["end"] >= min_arm and len(parent) - blk["y"] >= 30:
        arms.append((blk["end"], hi))
    if not arms or len(refs) < 2:
        return

    intervals = [(d, 0, len(refs[d].full_seq)) for d in sorted(refs) if d != blk["donor"]]
    drift = max(8, derive_walk_thresholds(geom, refs, profile, ap)["walk_chain_drift"])
    best = None
    for start, end in arms:
        hits = seeds.hits_for_donors(seq[start:end], qual[start:end], intervals,
                                    min_q=33 + max(4, ap.walk_min_q))
        for group in hits:
            # Both masks can hit one coordinate. Count independent markers only.
            for donor, chain in bp_walk._chains(sorted(set(group)), drift, ap.v2_spaced_chain_gap):
                markers = bp_walk._retain(chain)
                if len(markers) < max(2, ap.v2_spaced_min_block_markers):
                    continue
                if best is not None and len(markers) <= best["count"]:
                    continue
                r, x = markers[0]
                s, y = markers[-1]
                best = dict(donor=donor, start=start + r, end=start + s + fv2._SEED_SPAN,
                            x=x, y=y + fv2._SEED_SPAN, count=len(markers))
    if best is None:
        return
    blocks = sorted((blk, best), key=lambda b: b["start"])
    left, right = blocks
    if left["end"] > right["start"]:
        return
    ev, = _walk_events(seq, qual, strand, blocks, refs, profile, cfg, spaced_donor=best["donor"],
                       is_consensus=is_consensus)
    z = ev.get("gof_z")
    if ev["status"] != "ok" or z is None or not math.isfinite(z) or z > cfg.cut_model.hmm_gof_z_max:
        return

    # localize_hmm scores only the junction window. Compare complete hypotheses
    # on exactly the same oriented core, including any projected terminal trims.
    lv, rv = ev["native"]
    donors = [left["donor"], right["donor"]]
    chimera = refs[donors[0]].full_seq[:lv] + refs[donors[1]].full_seq[rv:]
    neg = derive_neg_thresholds(len(parent), len(refs), profile, pf)
    t5, t3 = row.get("truncation_5p", 0), row.get("truncation_3p", 0)
    core, q = seq[lo:hi], qual[lo:hi]
    band = max(neg["drift"], pf.v2_fuzzy_drift)

    def score(reference):
        if len(reference) <= t5 + t3:
            return -math.inf
        target = reference[t5:len(reference) - t3]
        # Include the terminal cell even for variable-length donor panels.
        drift = max(band, abs(len(target) - len(core)))
        return hmm.score_single_parent_hmm(core, q, target, profile, drift=drift)[0]

    ll = score(chimera)
    singles = [score(ref.full_seq) for ref in refs.values()]
    # Both HMM implementations use -1e9 for a band with no valid end.
    if not all(math.isfinite(v) and v > -1e9 for v in [ll, *singles]):
        return
    single = max(singles)
    if ll - single < max(pf.v2_fuzzy_glrt_min, neg["min_ll_margin"]):
        return
    ev.update(ll_total=ll, best_single_ll=single, ll_margin=ll - single)
    row.update(fused_state="D", route="fastq_spaced_rescue", blocks=blocks, donors=donors, events=[ev])


def _tile_call(read, tile, recovered, rank, profile, seeds, cfg):
    """Seed an undecided selection if no frozen review exists, then run v2 gates."""
    if recovered is None:
        selection = dict(base_state="U", source="baseline", donors=[], events=[])
        recovered = dict(id=tile["id"], length=len(read.sequence), reason="unblocked",
                         base_strand=None, recovered=dict(id=tile["id"], strand=tile["strand"],
                                                          selection=selection))
    row = fv2.process_v2(recovered, tile, read, rank, profile, seed_index=seeds, params=cfg)
    stage = row["integrated"]
    sel = stage["selection"]
    row.update(strand=stage.get("strand") or tile["strand"], events=sel["events"],
               donors=sel["donors"] or ([row["single_parent_donor"]] if "single_parent_donor" in row else []))
    for event in row["events"]:
        event.pop("candidates_detail", None)
        event["call"] = event.get("call") or "U"
    coords = browser._grid_coords(row, seeds.refs, None)
    row["blocks"] = browser._blocks_from_fusion_row(row, row["length"], coords)
    return row


def _call_cluster_unified(cl, tile, recovered, rank, profile, seeds, cfg):
    seq, qual = cl.consensus_seq, cl.consensus_qual
    refs = walk._walk.refs
    prop = walk._walk.propose(seq, qual, 0, len(seq), params=cfg, profile=profile)
    blocks = prop["blocks"]
    if len(blocks) < 2 and tile is not None:
        # v2 expects raw FASTQ orientation. Consensus coordinates supersede
        # member coordinates, but singleton IDs must still match frozen reviews.
        if cl.is_consensus:
            tile = dict(tile, id=cl.cluster_id, length=len(seq), strand=cl.strand)
            recovered = None
        raw, q = (revcomp(seq), qual[::-1]) if cl.strand == "-" else (seq, qual)
        read = FastqRead(tile["id"], raw, q, 0)
        return _tile_call(read, tile, recovered, rank, profile, seeds, cfg)

    row = dict(id=cl.cluster_id, length=len(seq), strand=cl.strand, status=prop["status"],
               mean_error=cl.mean_consensus_error, blocks=blocks, events=[],
               donors=[b["donor"] for b in blocks], fused_state="U", route="none")
    unique_donors = len(set(row["donors"]))
    events = _walk_events(seq, qual, cl.strand, blocks, refs, profile, cfg, is_consensus=cl.is_consensus)
    # A same-donor split needs a localized skip or return. Collinear blocks
    # still provide the outer anchors for the single-parent core projection.
    if unique_donors >= 2 or any(ev.get("status") == "ok" for ev in events):
        row.update(fused_state="D", route="clustered_walk" if cl.is_consensus else "walk_hmm", events=events)
        if tile is not None:
            path, ends, gain = slot_path(tile["matrix"], tile["genes"], params=cfg)
            sel = dict(source="walk_candidate", donors=row["donors"], events=row["events"])
            row.update(integrated=dict(id=cl.cluster_id, strand=cl.strand, selection=sel),
                       status=tile["status"], professor=bool(tile["chimeric"]),
                       tile_path=path, slot_ends=ends, advantage=gain, teacher_agreement=None,
                       low_quality=row["mean_error"] > cfg.path_fusion.fusion_low_q_error)
            fv2._refresh_context(row, tile, refs, cfg.path_fusion)
    else:
        row["stage1"] = prop.get("stage1", ())
        _negative(row, prop["panel"], seq, qual, refs, profile, cfg.path_fusion,
                  is_consensus=cl.is_consensus, overdisp_rho=cfg.clustering.consensus_overdisp_rho)
        del row["stage1"]
        if cfg.anchors.use_adaptive_walk_thresholds and row["fused_state"] == "U" and len(blocks) == 1:
            _rescue_single_block_chimera(row, seq, qual, cl.strand, refs, profile, seeds,
                                         walk._walk.geometry, cfg, is_consensus=cl.is_consensus)
    return row


def _singleton(read, cfg, profile=None):
    rid = cp._read_id_str(read)
    seq, qual, strand = read.sequence.upper(), read.quality, None
    oriented = walk._orient(seq, qual, None, params=cfg, profile=profile)
    if oriented:
        seq, qual, _, _, strand = oriented
    return cp.polish_cluster(rid, (), strand, [dict(id=rid, seq=seq, qual=qual)], params=cfg)


def score_clusters_or_reads(records, constructs, profile, *, tiles_by_id=None, reviews_by_id=None,
                            rank=None, cal_model=None, params=None):
    """Yield JSON-ready calls for ClusterRecord or FastqRead inputs, in input order.

    A missing review rank uses flat weights (no point moves). Raw review selections
    take precedence for individual reads. Clusters always try a fresh walk first.
    """
    cfg = ADAPTIVE_V05 if params is None else resolve_params(params)
    profile = ep.as_v3(profile)
    score = _make_scorer(constructs, profile, cfg, rank, cal_model)
    yield from _score_batch(records, tiles_by_id or {}, reviews_by_id or {}, score)


def _make_scorer(constructs, profile, cfg, rank, cal_model):
    walk._init(constructs, False, params=cfg)
    if isinstance(walk._walk, Exception):
        raise walk._walk
    geom = walk._walk.geometry
    seeds = fv2.SpacedSeedIndex(walk._walk.refs)
    if rank is None:
        rank = dict(version=review.VERSION, n=1, weights=[0.0] * review.NF)
    review.validate(rank)
    training = None
    if cal_model is not None:
        training = set(cal.validate_cal_v2(cal_model)["training_sha256"])

    return profile, cfg, rank, cal_model, geom, seeds, training


def _score_batch(records, tiles, reviews_by_id, context):
    profile, cfg, rank, cal_model, geom, seeds, training = context
    cal_mode = cal_model.get("feature_mode", "tile") if cal_model else None
    seen = set()
    for record in records:
        clustered = isinstance(record, cp.ClusterRecord)
        members = record.member_ids if clustered else (cp._read_id_str(record),)
        rid = next((mid for mid in members if mid in tiles), members[0])
        tile = tiles.get(rid)
        recovered = (reviews_by_id or {}).get(rid)
        if recovered is not None and tile is None:
            raise ValueError(f"Missing tile for reviewed read {rid!r}")
        if not clustered and recovered is not None:
            row = _tile_call(record, tile, recovered, rank, profile, seeds, cfg)
        else:
            cl = record if clustered else _singleton(record, cfg, profile)
            row = _call_cluster_unified(cl, tile, recovered, rank, profile, seeds, cfg)

        if "core_span" not in row:
            _record_core(row, *project_core_insert(row["length"], row["blocks"], walk._walk.refs))
        if clustered and (record.core_span is not None or record.truncation_5p or record.truncation_3p):
            # Polished ends no longer carry the original member flanks. Retain
            # Core projection in the final call's oriented coordinate frame.
            t5, t3 = record.truncation_5p, record.truncation_3p
            span = record.core_span
            if (row["strand"] == "-") != (record.strand == "-"):
                if span is not None:
                    span = row["length"] - span[1], row["length"] - span[0]
                t5, t3 = t3, t5
            _record_core(row, *(span or row["core_span"]), t5, t3)
        if tile is not None:
            row["tile_read_id"] = rid
            if tile.get("missing"):
                row["missing"] = tile["missing"]
        row.update(cluster_size=len(members), member_ids=list(members),
                   is_consensus=clustered and record.is_consensus)
        if clustered:
            row["id"] = record.cluster_id
        if cal_model is not None:
            if cal_mode == "tile" and "event_context" not in row:
                row["calibration_skipped_reason"] = "missing_tile_event_context"
            else:
                if any(cal.digest({"id": mid, "length": row["length"]}) in training for mid in members):
                    raise ValueError("development read reused at application")
                row = cal._annotate_row_v2(row, cal_model, seen)
                row["calibration_label_mode"] = cal_model.get("label_mode", "equiv")
                row["calibration_feature_mode"] = cal_mode
        row["deletions"] = deletions.extract_deletions(row, record, walk._walk.refs, profile, geom, cfg)
        yield row


def _browser_record(record, row):
    if isinstance(record, cp.ClusterRecord):
        seq, alignments = record.consensus_seq, record.member_alignments
        strand = record.strand
    else:
        seq, alignments, strand = record.sequence, (), None
    if (row["strand"] == "-") != (strand == "-"):
        seq = revcomp(seq)
        alignments = ()
    return dict(id=row["id"], seq=seq, strand=row["strand"], cluster_size=row["cluster_size"],
                blocks=row["blocks"], events=row["events"], deletions=row.get("deletions", []),
                member_alignments=alignments,
                donors=row["donors"], tile_path=row.get("tile_path"), slot_ends=row.get("slot_ends"))


def _jsonl_rows(path):
    with gzip.open(path, "rb") as handle:
        for line in handle:
            yield json.loads(line)


def _browser_records(out_dir, fastq_path, cluster):
    """Replay only the view requiring sequences, without retaining all member alignments."""
    if cluster:
        records = map(cp.cluster_from_json_dict, _jsonl_rows(out_dir / "clusters.jsonl.gz"))
    else:
        records = iter_fastq(fastq_path)
    for record, row in zip(records, _jsonl_rows(out_dir / "calls.jsonl.gz"), strict=True):
        rid = record.cluster_id if cluster else cp._read_id_str(record)
        if rid != row["id"]:
            raise ValueError("Read and call IDs differ during IGV export")
        yield _browser_record(record, row)


class _Scratch:
    """Keep small inputs in RAM and migrate the exact ID index on first overflow."""

    def __init__(self, stack, limit):
        self.stack = stack
        self.limit = limit
        self.ids = set()
        self.db = None

    def check_id(self, rid):
        if self.db is None and len(self.ids) == self.limit:
            self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
            self.db = self.stack.enter_context(closing(sqlite3.connect(self.root / "index.db")))
            self.db.execute("CREATE TABLE ids (id TEXT PRIMARY KEY) WITHOUT ROWID")
            self.db.executemany("INSERT INTO ids VALUES (?)", ((i,) for i in self.ids))
            self.ids.clear()
        if self.db is None:
            if rid in self.ids:
                raise ValueError("Duplicate FASTQ read ID")
            self.ids.add(rid)
        else:
            try:
                self.db.execute("INSERT INTO ids VALUES (?)", (rid,))
            except sqlite3.IntegrityError:
                raise ValueError("Duplicate FASTQ read ID") from None


def _write_jsonl(handle, row):
    handle.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())


@contextmanager
def _output_file(path):
    # Do not publish a partial stream if a late input check or a worker fails.
    raw = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            yield handle
        Path(raw.name).replace(path)
    finally:
        Path(raw.name).unlink(missing_ok=True)


def _spill(scratch, groups, n_shards):
    # Each chunk contributes a seekable gzip member per signature. The offsets
    # let us merge in global topology order without ever loading a whole shard.
    for sig, items in groups.items():
        encoded = json.dumps(sig, separators=(",", ":")).encode()
        shard = crc32(encoded) % n_shards
        with (scratch.root / f"{shard}.jsonl.gz").open("ab") as raw:
            offset = raw.tell()
            with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=1) as handle:
                for item in items:
                    data = {k: v.decode("ascii") if isinstance(v, bytes) else v for k, v in item.items()}
                    _write_jsonl(handle, data)
        # Hex digits sort after '/' so prefix comparisons match Python tuple
        # order even for variable-length IDs. The singleton stream sorts last.
        key = "/".join(s.encode().hex() for s in sig) if sig else "~"
        scratch.db.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
                           (key, encoded, shard, offset, len(items)))


def _load_run(root, run):
    _, _, shard, offset, count = run
    with (root / f"{shard}.jsonl.gz").open("rb") as raw:
        raw.seek(offset)
        with gzip.GzipFile(fileobj=raw) as handle:
            for _ in range(count):
                item = json.loads(handle.readline())
                for key in ("seq", "qual", "raw_seq", "raw_qual", "guard_qual"):
                    if key in item:
                        item[key] = item[key].encode("ascii")
                if "core_span" in item:
                    item["core_span"] = tuple(item["core_span"])
                if "singleton_sig" in item:
                    item["singleton_sig"] = tuple(item["singleton_sig"])
                yield item


def _buckets(oriented, scratch, workers, chunk_size):
    groups = defaultdict(list)
    n_shards = max(16, workers * 4)
    for i, (sig, item) in enumerate(oriented):
        if i and i % chunk_size == 0:
            if i == chunk_size:
                scratch.db.execute("CREATE TABLE runs (sort_key TEXT, sig BLOB, shard, offset, n)")
                scratch.db.execute("CREATE INDEX by_sig ON runs(sort_key)")
            _spill(scratch, groups, n_shards)
            groups.clear()
        if sig in cp._SINGLETONS:
            # Unblocked and unoriented reads share one input-ordered tail.
            item["singleton_sig"] = sig
            sig = ()
        groups[sig].append(item)
    if scratch.db is None:
        for sig in sorted(groups, key=lambda s: (not s, s)):
            yield sig, groups.pop(sig)
        return
    _spill(scratch, groups, n_shards)
    groups.clear()
    runs = scratch.db.execute("SELECT * FROM runs ORDER BY sort_key, rowid")
    for encoded, members in groupby(runs, key=lambda run: run[1]):
        sig = tuple(json.loads(encoded))
        if sig:
            yield sig, [item for run in members for item in _load_run(scratch.root, run)]
        else:
            for run in members:
                yield sig, list(_load_run(scratch.root, run))


def _init_worker(constructs, profile, cfg, rank, model, cluster):
    global _worker_context
    if cluster:
        refs = {c.construct_id: c for c in constructs}
        process, _ = cp._make_clusterer(refs, profile, cfg)
        _worker_context = process, profile, cfg
    else:
        _worker_context = _make_scorer(constructs, profile, cfg, rank, model)


def _polish_bucket(batch, context):
    sig, items = batch
    process, profile, cfg = context
    if sig:
        return process(sig, items)
    return [cp._singleton_record(item["singleton_sig"], item, i, profile, cfg)
            for i, item in enumerate(items, 1)]


def _worker_polish(batch):
    return _polish_bucket(batch, _worker_context)


def _worker_score(batch):
    return list(_score_batch(*batch, _worker_context))


def _ordered_results(pool, fn, batches, workers):
    """Bound both pending work and completed results waiting behind a slow batch."""
    pending = deque()
    for batch in batches:
        pending.append((batch, pool.submit(fn, batch)))
        if len(pending) == workers:
            submitted, future = pending.popleft()
            yield submitted, future.result()
    while pending:
        submitted, future = pending.popleft()
        yield submitted, future.result()


def _read_batches(reads, tiles, reviews, size):
    while chunk := list(islice(reads, size)):
        ids = [cp._read_id_str(read) for read in chunk] if tiles or reviews else ()
        yield (chunk, {i: tiles[i] for i in ids if i in tiles},
               {i: reviews[i] for i in ids if i in reviews})


def _pipeline_rows(reads, tiles, reviews, scratch, workers, chunk_size, pool,
                   constructs, profile, cfg, rank, model, cluster):
    if not cluster:
        batches = _read_batches(reads, tiles, reviews, chunk_size)
        if pool is None:
            scorer = _make_scorer(constructs, profile, cfg, rank, model)
            for batch in batches:
                yield from zip(batch[0], _score_batch(*batch, scorer), strict=True)
        else:
            for batch, rows in _ordered_results(pool, _worker_score, batches, workers):
                yield from zip(batch[0], rows, strict=True)
        return

    scorer = _make_scorer(constructs, profile, cfg, rank, model)
    process, check_phred = cp._make_clusterer(walk._walk.refs, profile, cfg)
    oriented = cp._oriented_items(reads, profile, tiles, cfg, check_phred)
    buckets = _buckets(oriented, scratch, workers, chunk_size)
    if pool is None:
        results = (_polish_bucket(batch, (process, profile, cfg)) for batch in buckets)
    else:
        results = (records for _, records in _ordered_results(pool, _worker_polish, buckets, workers))
    # Assign IDs before scoring because tile selections may embed the cluster ID.
    index = 0
    for records in results:
        for record in records:
            index += 1
            record = replace(record, cluster_id=f"CL_{index:05d}")
            row, = _score_batch([record], tiles, reviews, scorer)
            yield record, row


def run_pipeline(
    *,
    manifest_path: Path,
    fastq_path: Path,
    out_dir: Path,
    error_profile_path: Path | None = None,
    control_fastq_path: Path | None = None,
    control_labels_path: Path | None = None,
    self_calibrate: bool = False,
    params_path: Path | None = None,
    tiles_path: Path | None = None,
    reviews_path: Path | None = None,
    rank_path: Path | None = None,
    cal_model_path: Path | None = None,
    num_fragments: int | None = None,
    cluster: bool = True,
    workers: int = 1,
    chunk_size: int = 5000,
    export_igv_dir: Path | None = None,
    export_stats_dir: Path | None = None,
    params=None,
) -> dict[str, Any]:
    """Write calls and provenance. State and route counts are per call, J/I/B/U per event."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if params is not None and params_path is not None:
        raise ValueError("Supply either params or params_path")
    if reviews_path and not tiles_path:
        raise ValueError("Reviews require tiles")
    if self_calibrate and (error_profile_path or control_fastq_path or control_labels_path):
        raise ValueError("Self-calibration cannot be combined with an error profile or controls")
    if num_fragments is None:
        num_fragments = _fragment_count(manifest_path)
    design = load_design_manifest(manifest_path, num_fragments=num_fragments, split_points=None)
    geom = derive_panel_geometry(design.constructs)
    if params_path is not None:
        params = load_json(params_path)
    cfg = ADAPTIVE_V05 if params is None else resolve_params(params)
    tiles, reviews = _indexed_rows(tiles_path), _indexed_rows(reviews_path)
    rank = review.validate(json.loads(rank_path.read_text(encoding="utf-8-sig"))) if rank_path else None
    model = cal.load_cal_v2(cal_model_path) if cal_model_path else None
    self_calibration_reads = 0
    if self_calibrate:
        profile, source, self_calibration_reads = self_calibrate_profile(iter_fastq(fastq_path), design, cfg)
    else:
        profile, source = _profile(design, error_profile_path, control_fastq_path, control_labels_path)
    constructs = tuple(design.constructs)
    genes = sorted(c.construct_id for c in constructs)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_reads = n_calls = 0
    states = Counter(dict.fromkeys("DNU", 0))
    calls = Counter(dict.fromkeys("JIBU", 0))
    read_calls = Counter(dict.fromkeys("JIBU", 0))
    expected_j_count = 0.0
    deletion_counts = Counter(dict.fromkeys(deletions.KINDS, 0))
    routes = Counter()
    consensus_count = skipped = 0
    with ExitStack() as stack:
        scratch = _Scratch(stack, chunk_size)

        def validated_reads():
            nonlocal n_reads
            for read in iter_fastq(fastq_path):
                rid = cp._read_id_str(read)
                scratch.check_id(rid)
                n_reads += 1
                tile = tiles.get(rid)
                if reviews_path and (rid not in reviews or tile is None):
                    raise ValueError("Review, tile and FASTQ IDs differ")
                if tile is not None and (tile["length"] != len(read.sequence) or tile["genes"] != genes
                        or (tile["matrix"] is not None and len(tile["matrix"]) != geom.n_slots)):
                    raise ValueError(f"Tile length or panel mismatch for {rid!r}")
                yield read
            if reviews_path and not n_reads == len(tiles) == len(reviews):
                raise ValueError("Review, tile and FASTQ IDs differ")

        handle = stack.enter_context(_output_file(out_dir / "calls.jsonl.gz"))
        if cluster:
            cluster_handle = stack.enter_context(_output_file(out_dir / "clusters.jsonl.gz"))
        initargs = (constructs, profile, cfg, rank, model, cluster)
        pool = None
        if workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=workers, initializer=_init_worker, initargs=initargs))
        for record, row in _pipeline_rows(validated_reads(), tiles, reviews, scratch, workers,
                                          chunk_size, pool, *initargs):
            n_calls += 1
            if cluster:
                _write_jsonl(cluster_handle, cp.cluster_to_json_dict(record))
            _write_jsonl(handle, row)
            states[row["fused_state"]] += 1
            routes[row["route"]] += 1
            for event in row["events"]:
                calls[event["call"]] += 1
                read_calls[event["call"]] += row["cluster_size"]
                if event.get("status") in (None, "ok") and event.get("junction_mass") is not None:
                    expected_j_count += row["cluster_size"] * float(event["junction_mass"])
            for deletion in row["deletions"]:
                deletion_counts[deletion["kind"]] += row["cluster_size"]
            consensus_count += int(row["is_consensus"])
            skipped += int("calibration_skipped_reason" in row)
    if export_igv_dir:
        browser.export_read_view(_browser_records(out_dir, fastq_path, cluster), export_igv_dir,
                                 constructs=constructs)
        browser.export_panel_view(_jsonl_rows(out_dir / "calls.jsonl.gz"), constructs, export_igv_dir)
    if export_stats_dir:
        from .bp_stats_viz import export_stats_visualizations
        stats = deletions.compute_distribution_stats(_jsonl_rows(out_dir / "calls.jsonl.gz"),
                                                     constructs, profile, geom, cfg)
        deletions.write_distribution_tables(stats, export_stats_dir)
        export_stats_visualizations(stats, geom, export_stats_dir)

    summary = dict(
        params_sha256=params_sha256(cfg), panel_geometry=geometry_to_dict(geom),
        profile_source=source, profile_sha256=ep.error_profile_sha256(profile),
        self_calibration_reads=self_calibration_reads,
        hmm_accelerated=bp_lattice.has_hmm_accel(), n_reads=n_reads, n_calls=n_calls,
        fused_state=dict(states), route=dict(routes), call=dict(calls),
        call_read_weighted=dict(read_calls), expected_j_count=expected_j_count,
        deletions_by_kind=dict(deletion_counts),
        clustering=dict(enabled=cluster, n_clusters=n_calls if cluster else 0,
                        n_consensus=consensus_count, n_singletons=n_calls - consensus_count),
        calibration_label_mode=model.get("label_mode", "equiv") if model else None,
        calibration_feature_mode=model.get("feature_mode", "tile") if model else None,
        calibration_skipped=skipped,
    )
    (out_dir / "pipeline_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "fastq", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--error-profile", type=Path, help="saved v2 or v3 error profile")
    source.add_argument("--control-fastq", type=Path, help="fit a v3 profile from single-parent controls")
    source.add_argument("--self-calibrate", action="store_true",
                        help="fit from confident single-parent input reads, falling back to the Phred prior")
    parser.add_argument("--control-labels", type=Path, help="id/parent TSV or JSON object")
    parser.add_argument("--params", type=Path, help="PipelineParams JSON")
    parser.add_argument("--tiles", type=Path, help="Professor JSONL[.gz] keyed by read ID")
    parser.add_argument("--reviews", type=Path, help="frozen review JSONL[.gz] matching tiles")
    parser.add_argument("--rank", type=Path, help="walk rank JSON (default disables rank moves)")
    parser.add_argument("--cal-model", type=Path, help="fitted fusion calibration v2 JSON")
    parser.add_argument("--num-fragments", type=int, help="default infers fragment rows, otherwise 15")
    parser.add_argument("--workers", type=int, default=1, help="number of scoring or polishing processes")
    parser.add_argument("--chunk-size", type=int, default=5000, help="reads per batch before spilling buckets")
    parser.add_argument("--cluster", action=argparse.BooleanOptionalAction, default=None,
                        help="cluster reads (default on unless reviews supplied)")
    parser.add_argument("--export-igv", type=Path, metavar="DIR", help="write both IGV views")
    parser.add_argument("--export-stats", type=Path, metavar="DIR", help="write distribution tables, figures and dashboard")
    args = parser.parse_args(argv)
    run_pipeline(
        manifest_path=args.manifest, fastq_path=args.fastq, out_dir=args.out_dir,
        error_profile_path=args.error_profile, control_fastq_path=args.control_fastq,
        self_calibrate=args.self_calibrate,
        control_labels_path=args.control_labels, params_path=args.params, tiles_path=args.tiles,
        reviews_path=args.reviews, rank_path=args.rank, cal_model_path=args.cal_model,
        num_fragments=args.num_fragments, export_igv_dir=args.export_igv,
        export_stats_dir=args.export_stats, workers=args.workers, chunk_size=args.chunk_size,
        cluster=args.reviews is None if args.cluster is None else args.cluster,
    )


if __name__ == "__main__":
    main()
