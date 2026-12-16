"""Structural deletion evidence and distributions on a common panel axis.

Native and read spans are zero-based, half-open. Slot labels are one-based.
A breakpoint contributes once (its outgoing donor cut), unlike the two
native endpoints in the panel IGV tracks.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from math import ceil
from pathlib import Path
from typing import Any

from . import audit
from .adaptive_thresholds import derive_min_struct_del_len
from .bp_walk_cut import _axis, _AXIS_UNIT
from .error_profile import as_v3, hp_len_bins
from .io_preprocess import FastqRead, revcomp
from .panel_geometry import exact_normalized_gap
from .params import resolve_params


KINDS = ("recomb_skip", "intra_deletion", "truncation_5p", "truncation_3p")
MODES = ("read_weighted", "cluster_weighted")
CALLS = ("J", "I", "B", "U")
GAPS = ("return", "ordered", "skip")


def _slots(ref, start, end):
    return [i for i, (lo, hi) in enumerate(ref.split_coords, 1) if start < hi and lo < end]


def _thresholds(profile, geom, cfg):
    return (derive_min_struct_del_len(as_v3(profile), geom.total_len_median, cfg.clustering.min_del_alpha),
            max(10, 2 * int(cfg.path_fusion.neg_end_proj_slack)))


def _native(ev, refs):
    native = ev.get("native")
    if (ev.get("left") in refs and ev.get("right") in refs and native
            and len(native) == 2 and None not in native):
        return int(native[0]), int(native[1])
    return None


def _gap(ev, refs, native, geom):
    return exact_normalized_gap(refs[ev["left"]].split_coords, native[0],
                                refs[ev["right"]].split_coords, native[1], 0, geom.slot_len_median)


@lru_cache(maxsize=128)
def _hp(parent):
    return hp_len_bins(parent)


def _alignments(row, seq, refs):
    """Yield internal reference gaps and their oriented query cuts."""
    lo, hi = row.get("core_span") or (0, len(seq))
    blocks = row.get("blocks") or []
    if row.get("fused_state") == "N":
        donor = row.get("single_parent_donor") or (blocks[0]["donor"] if blocks else None)
        blocks = [dict(donor=donor, start=lo, end=hi)]
    events = row.get("events") or []
    for i, block in enumerate(blocks):
        donor = block["donor"]
        if donor not in refs or not seq:
            continue
        parent = refs[donor].full_seq
        # For tile blocks without anchors, bound the candidate with adjacent
        # localized donor cuts when available. Never use a read cut as a native one.
        r0, r1 = 0, len(parent)
        if row.get("fused_state") != "N" and len(events) == len(blocks) - 1:
            if i and events[i - 1].get("right") == donor:
                prev = events[i - 1]
                if prev.get("status") in (None, "ok") and _native(prev, refs):
                    r0 = int(prev["native"][1])
            if i < len(events) and events[i].get("left") == donor:
                nxt = events[i]
                if nxt.get("status") in (None, "ok") and _native(nxt, refs):
                    r1 = int(nxt["native"][0])
        r0, r1 = max(0, block.get("x", r0)), min(len(parent), block.get("y", r1))
        q0, q1 = max(lo, block.get("start", lo)), min(hi, block.get("end", hi))
        if q0 >= q1 or r0 >= r1:
            continue
        query = seq[q0:q1]
        if query:
            aln = audit.align_read(parent[r0:r1], FastqRead("_d", query, b"I" * len(query), 0))
            for a, b in aln.deletions:
                if 0 < a < b < r1 - r0:
                    # Aligned query blocks include preceding indels in the offset.
                    cut = next((d for _, y, _, d in aln.blocks if y == a), None)
                    if cut is None:
                        cut = next((c for x, _, c, _ in aln.blocks if x == b), None)
                    yield donor, r0 + a, r0 + b, None if cut is None else q0 + cut


def extract_deletions(row, record, refs, profile, geom, cfg) -> list[dict[str, Any]]:
    """Combine localized skips, structural gaps, projected ends and tile evidence."""
    min_dels, trunc_min = _thresholds(profile, geom, cfg)
    blocks = row.get("blocks") or []
    result = []

    def emit(kind, donor, start, end, length, q0, q1, hp=None):
        if donor not in refs:
            return
        start, end = max(0, start), min(len(refs[donor].full_seq), end)
        if start >= end:
            return
        result.append(dict(kind=kind, donor=donor, start=start, end=end, length=length,
                           hp_bin=hp, slots=_slots(refs[donor], start, end), read_start=q0, read_end=q1))

    for ev in row.get("events") or []:
        if ev.get("status") not in (None, "ok") or ev.get("kind") == "return":
            continue
        native = _native(ev, refs)
        if native is None:
            continue
        a, b = native
        if b > a and (ev.get("kind") == "skip" or
                      (b - a >= min_dels[0] and _gap(ev, refs, native, geom) >= geom.skip_gap_threshold)):
            emit("recomb_skip", ev["left"], a, b, b - a, ev.get("point"), ev.get("point"))

    def intra(donor, a, b, length, q0, q1):
        if donor not in refs or length < min(min_dels):
            return
        parent = refs[donor].full_seq
        if not 0 <= a < b <= len(parent):
            return
        hp = int(_hp(parent)[a:b].max())
        if length >= min_dels[hp] and not any(
                (d["donor"], d["start"], d["end"]) == (donor, a, b) for d in result):
            emit("intra_deletion", donor, a, b, length, q0, q1, hp)

    for left, right in zip(blocks, blocks[1:]):
        if left["donor"] == right["donor"] and all("x" in b and "y" in b for b in (left, right)):
            a, b = left["y"], right["x"]
            q0, q1 = left["end"], max(left["end"], right["start"])
            intra(left["donor"], a, b, b - a - (q1 - q0), q0, q1)

    seq = getattr(record, "consensus_seq", None)
    if seq is None:
        seq = getattr(record, "sequence", b"").upper()
    if row.get("strand") and (row["strand"] == "-") != (getattr(record, "strand", None) == "-"):
        seq = revcomp(seq)
    for donor, a, b, cut in _alignments(row, seq, refs):
        intra(donor, a, b, b - a, cut, cut)

    if blocks:
        t5, t3 = int(row.get("truncation_5p", 0)), int(row.get("truncation_3p", 0))
        if t5 >= trunc_min:
            emit("truncation_5p", blocks[0]["donor"], 0, t5, t5, 0, 0)
        last = blocks[-1]["donor"]
        if t3 >= trunc_min and last in refs:
            end = len(refs[last].full_seq)
            emit("truncation_3p", last, end - t3, end, t3, row["length"], row["length"])

    tile = row.get("tile") or {}
    missing = row.get("missing") or tile.get("missing") or []
    path = row.get("tile_path") or row.get("donors") or [b["donor"] for b in blocks]
    if not path and tile.get("best_gene") in refs:
        path = [tile["best_gene"]]
    covered = {s for d in result for s in d["slots"]}
    for slot in sorted(set(map(int, missing)) - covered):
        if path and 1 <= slot <= geom.n_slots:
            i = sum(slot > end for end in row.get("slot_ends") or [])
            donor = path[min(i, len(path) - 1)]
            if donor in refs:
                a, b = refs[donor].split_coords[slot - 1]
                intra(donor, a, b, b - a, None, None)
    return result


def _counts(counter, keys, total="total"):
    return {total: sum(counter.values()), **{key: counter[key] for key in keys}}


def _breakpoint(ev, refs, geom, size):
    native = _native(ev, refs)
    if native:
        fraction = _axis(refs[ev["left"]].split_coords, native[0]) / _AXIS_UNIT
    elif ev.get("point") is not None:
        fraction = ev["point"] * geom.n_slots / size
    else:
        return None
    fraction = max(0, min(geom.n_slots, fraction))
    pos = min(size - 1, round(fraction * size / geom.n_slots))
    offset = round((fraction - round(fraction)) * geom.slot_len_median)
    gap = ev.get("gap")
    if gap is None and native:
        gap = _gap(ev, refs, native, geom)
    kind = ev.get("kind")
    if kind not in GAPS and gap is not None:
        kind = ("skip" if gap >= geom.skip_gap_threshold else
                "return" if gap <= geom.return_gap_threshold else "ordered")
    return pos, offset, kind, round(gap) if gap is not None else None


class _Distribution:
    def __init__(self):
        self.total = self.affected = 0
        self.expected = 0.0
        self.calls = Counter()
        self.bp = defaultdict(Counter)
        self.offsets = defaultdict(Counter)
        self.transitions = defaultdict(Counter)
        self.pairs = defaultdict(lambda: defaultdict(Counter))
        self.gaps = defaultdict(Counter)
        self.gap_kinds = Counter()
        self.kinds = Counter()
        self.slot_counts = defaultdict(Counter)
        self.slot_covered = Counter()
        self.bases = defaultdict(Counter)
        self.covered = Counter()
        self.lengths = defaultdict(Counter)
        self.intervals = Counter()

    def breakpoint(self, ev, point, weight):
        call = ev.get("call") or "U"
        if call not in CALLS:
            call = "U"
        self.calls[call] += weight
        if ev.get("status") not in (None, "ok"):
            return
        self.expected += weight * float(ev.get("junction_mass") or 0)
        if point is None:
            return
        pos, offset, kind, gap = point
        self.bp[pos][call] += weight
        self.offsets[offset][call] += weight
        if ev.get("left") and ev.get("right"):
            pair = ev["left"], ev["right"]
            self.transitions[pair][call] += weight
            self.pairs[pos]["All"][pair] += weight
            self.pairs[pos][call][pair] += weight
        if kind in GAPS:
            self.gap_kinds[kind] += weight
            if gap is not None:
                self.gaps[gap][kind] += weight

    def deletions(self, spans, weight):
        self.total += weight
        if not spans:
            return
        self.affected += weight
        slots_seen = set()
        bases_seen = defaultdict(set)
        for key, lo, hi in spans:
            donor, kind, start, end, length, slots = key
            self.intervals[key] += weight
            self.kinds[kind] += weight
            self.lengths[length][kind] += weight
            for slot in slots:
                self.slot_counts[slot][kind] += weight
                slots_seen.add(slot)
            for pos in range(lo, hi):
                bases_seen[pos].add(kind)
        # Coverage counts a row once, even across overlapping donors or kinds.
        for slot in slots_seen:
            self.slot_covered[slot] += weight
        for pos, kinds in bases_seen.items():
            self.covered[pos] += weight
            for kind in kinds:
                self.bases[pos][kind] += weight
            if any(k.startswith("truncation") for k in kinds):
                self.bases[pos]["truncation"] += weight

    def finish(self, geom, size):
        n = geom.n_slots
        slots = [Counter() for _ in range(n)]
        density = []
        for pos, counts in sorted(self.bp.items()):
            slot = min(n, int((pos + 0.5) * n / size) + 1)
            slots[slot - 1].update(counts)
            top = {key: "->".join(min(pairs, key=lambda p: (-pairs[p], p)))
                   for key, pairs in self.pairs[pos].items()}
            density.append(dict(pos=pos, slot=slot, top_donor_pair=top.pop("All", ""), top_pair_by_call=top,
                                **_counts(counts, CALLS)))
        radius = ceil(geom.slot_len_median / 2)
        bp = dict(
            by_call={c: self.calls[c] for c in CALLS}, expected_j_count=self.expected,
            by_slot=[dict(slot=i, **_counts(c, CALLS)) for i, c in enumerate(slots, 1)],
            density_1bp=density,
            boundary_offset_hist=[dict(offset=i, **_counts(self.offsets[i], CALLS, "count"))
                                  for i in range(-radius, radius + 1)],
            donor_transitions=[dict(left=l, right=r, **_counts(c, CALLS, "count"))
                               for (l, r), c in sorted(self.transitions.items(),
                                                       key=lambda t: (-sum(t[1].values()), t[0]))],
            gap_hist={**{k: self.gap_kinds[k] for k in GAPS},
                      "bins": [dict(gap=g, **_counts(c, GAPS, "count")) for g, c in sorted(self.gaps.items())]},
        )
        denom = self.total or 1
        dels = dict(
            by_kind={k: self.kinds[k] for k in KINDS},
            recomb_return_count=self.gap_kinds["return"],
            affected_count=self.affected, deletion_rate=self.affected / denom,
            by_slot=[dict(slot=i, coverage_rate=self.slot_covered[i] / denom,
                          **_counts(self.slot_counts[i], KINDS)) for i in range(1, n + 1)],
            density_1bp=[dict(pos=p, total=self.covered[p], coverage_rate=self.covered[p] / denom,
                              truncation=c["truncation"], **{k: c[k] for k in KINDS})
                         for p, c in sorted(self.bases.items())],
            length_hist=[dict(length=l, **_counts(c, KINDS)) for l, c in sorted(self.lengths.items())],
            hotspots=[dict(donor=d, kind=k, start=a, end=b, length=l, slots=list(s), count=count)
                      for (d, k, a, b, l, s), count in sorted(self.intervals.items(),
                                                             key=lambda t: (-t[1], t[0]))],
        )
        for kind in KINDS[2:]:
            dels[kind + "_hist"] = [dict(length=l, count=c[kind])
                                    for l, c in sorted(self.lengths.items()) if c[kind]]
        return bp, dels


def compute_distribution_stats(rows, constructs, profile, geom, cfg=None) -> dict[str, Any]:
    """Aggregate read and cluster weights in one pass, without expanding clusters.

    by_call includes unresolved attempts. Spatial summaries require localization.
    Each native slot maps linearly onto one equal fraction of the median panel.
    Slot totals count overlapping events, coverage rates count distinct rows.
    """
    constructs = getattr(constructs, "constructs", constructs)
    refs = constructs if isinstance(constructs, dict) else {c.construct_id: c for c in constructs}
    size = round(geom.total_len_median)
    thresholds, trunc_min = _thresholds(profile, geom, resolve_params(cfg))
    read, cluster = _Distribution(), _Distribution()
    for row in rows:
        w = int(row.get("cluster_size", 1))
        for ev in row.get("events") or []:
            point = _breakpoint(ev, refs, geom, size) if ev.get("status") in (None, "ok") else None
            read.breakpoint(ev, point, w)
            cluster.breakpoint(ev, point, 1)
        spans = []
        for d in row.get("deletions") or []:
            donor, kind = d["donor"], d["kind"]
            if donor not in refs or kind not in KINDS:
                continue
            ref = refs[donor]
            a, b = max(0, d["start"]), min(len(ref.full_seq), d["end"])
            if b <= a:
                continue
            key = donor, kind, a, b, d["length"], tuple(_slots(ref, a, b))
            scale = size / (geom.n_slots * _AXIS_UNIT)
            lo = max(0, min(size - 1, round(_axis(ref.split_coords, a) * scale)))
            hi = min(size, max(lo + 1, round(_axis(ref.split_coords, b) * scale)))
            spans.append((key, lo, hi))
        read.deletions(spans, w)
        cluster.deletions(spans, 1)
    stats = dict(total_reads=read.total, total_calls=cluster.total, expected_j_count=read.expected,
                 panel_length=size, min_dels=list(thresholds), trunc_min=trunc_min,
                 breakpoints={}, deletions={})
    for mode, dist in zip(MODES, (read, cluster)):
        stats["breakpoints"][mode], stats["deletions"][mode] = dist.finish(geom, size)
    return stats


def write_distribution_tables(stats: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Write complete, deterministic interval and position tables in both modes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / name for name in ("distribution_stats.json", "breakpoint_distribution.tsv",
                                               "deletion_distribution.tsv")}
    paths["distribution_stats.json"].write_text(
        json.dumps(stats, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    with paths["breakpoint_distribution.tsv"].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("weight_mode", "slot", "pos_bp", "total", *CALLS, "top_donor_pair"))
        for mode in MODES:
            for d in stats["breakpoints"][mode]["density_1bp"]:
                writer.writerow((mode, d["slot"], d["pos"], d["total"], *(d[c] for c in CALLS),
                                 d["top_donor_pair"]))
    fields = ("kind", "donor", "start", "end", "length")
    counts = [{tuple(d[k] for k in fields): d["count"] for d in stats["deletions"][mode]["hotspots"]}
              for mode in MODES]
    with paths["deletion_distribution.tsv"].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("weight_mode", *fields, "slots", "read_count", "cluster_count"))
        for mode in MODES:
            for d in stats["deletions"][mode]["hotspots"]:
                key = tuple(d[k] for k in fields)
                writer.writerow((mode, *key, ",".join(map(str, d["slots"])), *(c[key] for c in counts)))
    return paths

