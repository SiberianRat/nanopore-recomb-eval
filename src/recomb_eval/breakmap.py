"""This entry point is deprecated in favor of recomb_eval.bp_pipeline_v3.

Read-level comparison of the external detector and the frozen structure caller.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
import csv
from dataclasses import asdict, dataclass, replace
from functools import cached_property, lru_cache
from itertools import accumulate, product
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
from Bio.Align import PairwiseAligner

from .io_preprocess import iter_fastq, revcomp
from .reference import load_design_manifest
from .structure import CIGAR, MIN_LOSS, SWITCH_GAIN, StructureCall, StructureCaller, WORD, _closed_ranges
from .switch_reporting import (detection, equivalent_offsets, fixed_nominal_seam, native_location,
                               split_candidate_types, summary_rows, typed_ranges)


SLOTS = 15
LOCAL_POSITIVE = {"recombination_only", "deletion_recombination"}
TEACHER_ELIGIBLE = {"full_length", "gapped_chimera", "internal_deletion"}
TEACHER_FIELDS = ("status", "strand", "insert_len", "best_gene", "E_single", "E_split",
                  "improvement", "chimeric", "geneA", "geneB", "junction", "missing_slots")
READ_FIELDS = (
    "id", "class", "class_reason", "teacher_raw_class", "structure_raw_class",
    "switch_detection", "switch_basis",
    "comparison", "teacher_eligible", "structure_eligible", "path_relation",
    "strand_relation", "candidate_relation", "teacher_candidate_before_slot",
    "event_source", "event_path", "slot_edges_ref", "slot_edges",
    "missing_tile_spans", "mapped_deletion", "deletion_projections", "forward_loss_join",
    "read_length", "evidence_strand", "anchor_source", "forward_core_start", "forward_core_end",
    "teacher_junction_edges", "donor_slot_evidence", "gapped_order_audit", "gapped_competition",
    "teacher_raw_slot_votes",
    *("teacher_" + k for k in TEACHER_FIELDS),
    *("structure_" + k for k in StructureCall.__dataclass_fields__),
    "loss_start_range", "loss_length", "loss_placement_count", "loss_join_ranges",
    "loss_join_count", "loss_join_status", "panel_slot_evidence", "loss_exterior_support",
)


@dataclass
class Event:
    id: str
    index: int | None
    source: str
    path_relation: str
    left_parent: str = ""
    right_parent: str = ""
    candidate_before_slot: int | None = None
    resolution: str = "unknown"
    reason: str = ""
    coordinate_ref: str = ""
    slot_first: int | None = None
    slot_last: int | None = None
    cut_lo: int | None = None
    cut_hi: int | None = None
    coordinate_system: str = ""
    strand: str = ""
    read_cut_lo: int | None = None
    read_cut_hi: int | None = None
    left_design_bound: int | None = None
    right_design_bound: int | None = None
    left_slot_x: float | None = None
    right_slot_x: float | None = None
    read_cut_ranges: tuple = ()
    nominal_read_cut_ranges: tuple = ()
    split_edit_gain: int | None = None
    structure_read_cut_ranges: tuple = ()
    teacher_read_cut_ranges: tuple = ()
    range_provenance: str = ""
    junction_before_slot: int | None = None
    junction_status: str = ""
    certified_read_cut: int | None = None
    junction_method: str = ""
    observed_reason: str = ""
    counted: bool = False
    location_class: str = "insufficient_evidence"
    position_source: str = "unlocated"
    candidate_read_cut_ranges: tuple = ()
    marker_bound_ranges: tuple = ()
    position_strand: str = ""
    position_system: str = "full_oriented_read_0based_interbase_inclusive"
    candidate_junction_ranges: tuple = ()
    candidate_interior_ranges: tuple = ()

    def clear_positions(self, source):
        self.position_source = source
        self.location_class = "insufficient_evidence"
        self.candidate_read_cut_ranges = self.candidate_junction_ranges = self.candidate_interior_ranges = ()


def load_panel(design, teacher_ref, fragments):
    try:
        from scfvrecomb.detect import Detector, _IDFIX
    except ImportError as exc:
        raise ImportError("Install the supplied scfvrecomb package and its edlib dependency "
                          "in the environment running recomb-breakmap") from exc

    refs = load_design_manifest(design, num_fragments=SLOTS)
    parents = {p.construct_id: p for p in refs.constructs}
    if len(parents) < 2 or len(refs.slot_unique_fragments) != SLOTS:
        raise ValueError("The teacher requires at least two parents and exactly 15 slots")
    with open(teacher_ref, encoding="utf-8") as stream:
        ids = [line.strip()[1:] for line in stream if line.startswith(">")]
    if len(ids) != len(parents) or set(ids) != parents.keys():
        raise ValueError("Teacher FASTA IDs/count disagree with the manifest (or duplicate ID)")
    # The upstream loader overwrites duplicate keys and silently ignores extra genes/slots.
    seen = set()
    with open(fragments, encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not {"gene", "frag", "seq", "is_long"} <= set(reader.fieldnames or ()):
            raise ValueError("Invalid teacher fragment TSV header")
        for row in reader:
            key = (_IDFIX.get(row["gene"], row["gene"]), row["frag"])
            if key in seen or row["is_long"] not in {"0", "1"}:
                raise ValueError("Duplicate teacher fragment or invalid is_long")
            seen.add(key)
    if seen != {(g, f"f{i}") for g in parents for i in range(1, SLOTS + 1)}:
        raise ValueError("Teacher fragment IDs/count disagree with the 15-slot panel")

    teacher = Detector(str(teacher_ref), str(fragments))
    if set(teacher.genes) != parents.keys() or set(teacher.refs) != parents.keys():
        raise ValueError("Effective detector panel differs from manifest")
    footprints = {}
    for name, parent in parents.items():
        core = parent.full_seq.decode()
        tiles = teacher.gene_slots[name]
        if core != teacher.refs[name].upper() or len(tiles) != SLOTS:
            raise ValueError(f"Effective core or slot count mismatch for {name}")
        spans = []
        for tile in tiles:
            start = core.find(tile)
            stop = start + len(tile)
            if not tile or start < 0 or core.find(tile, start + 1) >= 0:
                raise ValueError(f"Teacher tile missing or nonunique in core for {name}")
            if spans:
                a, b = spans[-1]
                if not a < start <= b < stop:
                    raise ValueError(f"Teacher tiles do not cover the core in order for {name}")
            spans.append((start, stop))
        if spans[0][0] or spans[-1][1] != len(core):
            raise ValueError(f"Teacher tiles do not cover both core ends for {name}")
        footprints[name] = spans
    return teacher, refs, footprints


def _cut_envelopes(core, donors):
    """All minimum-Hamming ordered cuts, permitting arbitrary (positive) segment lengths."""
    read = np.frombuffer(core, dtype="S1")
    prefix = [np.r_[0, np.cumsum(read != np.frombuffer(s, dtype="S1"))] for s in donors]
    # Candidate cut indices are 1..n-1. Each expression below omits a constant.
    first = (prefix[0] - prefix[1])[1:-1]
    if len(donors) == 2:
        costs = [first]
    else:
        second = (prefix[1] - prefix[2])[1:-1]
        inf = 4 * len(core)
        costs = [first + np.r_[np.minimum.accumulate(second[::-1])[::-1][1:], inf],
                 second + np.r_[inf, np.minimum.accumulate(first)[:-1]]]
    windows = []
    for cost in costs:
        cuts = np.flatnonzero(cost == cost.min()) + 1
        lo, hi = int(cuts[0]), int(cuts[-1])
        if hi - lo + 1 != len(cuts):
            return None
        windows.append((lo, hi))
    if len(windows) == 2 and windows[0][1] >= windows[1][0]:
        return None
    return windows


def _unique_ungapped(aligner, a, b):
    if a == b:
        return True
    alignments = iter(aligner.align(a, b))
    best = next(alignments)
    return best.coordinates.shape[1] == 2 and next(alignments, None) is None


@lru_cache(maxsize=2048)
def _collinear(a, b):
    # Within a shared manifest slot, refuse an equally good or better offset
    # alignment. Affine gaps distinguish coherent shifts from scattered variants.
    aligner = PairwiseAligner(mode="global", match_score=1, mismatch_score=0,
                              open_gap_score=-5, extend_gap_score=-1)
    return _unique_ungapped(aligner, a, b)


def _flank_marker(core, donor, rival, start, end, left):
    """Two disjoint exact diagnostic words; return nearest verified differing base."""
    nearest = None
    previous = None
    independent = False
    offsets = range(start, end - WORD + 1)
    for i in reversed(offsets) if left else offsets:
        word = core[i:i + WORD]
        if (word != donor[i:i + WORD] or word in rival
                or donor.find(word) != i or donor.find(word, i + 1) >= 0):
            continue
        if previous is None:
            previous = i
        elif abs(i - previous) >= WORD:
            independent = True
        sites = [j for j in range(i, i + WORD) if donor[j] != rival[j]]
        if sites:
            marker = max(sites) if left else min(sites)
            if nearest is None:
                nearest = marker
            else:
                nearest = max(nearest, marker) if left else min(nearest, marker)
        if independent and nearest is not None:
            return nearest
    return None


def refine(core, parents):
    """Return ordered inclusive interbase brackets conditional on these parents."""
    coords = parents[0].split_coords
    if any(p.split_coords != coords for p in parents[1:]):
        return None, "unequal_design_coordinates"
    donors = [p.full_seq for p in parents]
    if len(core) != len(donors[0]):
        return None, "core_length_or_indel"
    windows = _cut_envelopes(core, donors)
    if not windows:
        return None, "ambiguous_ordered_cuts"
    cuts = [0, *(lo for lo, _ in windows), len(core)]
    template = b"".join(seq[a:b] for seq, a, b in zip(donors, cuts, cuts[1:]))
    mismatches = sum(a != b for a, b in zip(template, core))
    if mismatches > max(3, int(0.08 * len(core))):
        return None, "poor_ungapped_fit"
    aligner = PairwiseAligner(mode="global", match_score=0, mismatch_score=-1,
                              open_gap_score=-1, extend_gap_score=-1)
    if not _unique_ungapped(aligner, template, core):
        return None, "ambiguous_or_gapped_read_alignment"

    brackets = []
    for i, (lo, hi) in enumerate(windows):
        a, b = donors[i:i + 2]
        start = windows[i - 1][1] if i else 0
        stop = windows[i + 1][0] if i + 1 < len(windows) else len(core)
        left = _flank_marker(core, a, b, start, lo, True)
        right = _flank_marker(core, b, a, hi, stop, False)
        if left is None or right is None:
            return None, "insufficient_diagnostic_flanks"
        # Widen across shared or unverified bases. Inspect both marker slots
        # and the full intervening sequence for indel-shifted donor homology.
        spans = [(x, y) for x, y in coords if x <= right and y > left]
        x, y = spans[0][0], spans[-1][1]
        if not _collinear(a[x:y], b[x:y]):
            return None, "ambiguous_or_gapped_donor_alignment"
        brackets.append((left + 1, right))
    if len(brackets) == 2 and brackets[0][1] >= brackets[1][0]:
        return None, "unseparated_middle_evidence"
    return brackets, "matched_diagnostic_flanks"


def _word_index(seq):
    positions = {}
    for i in range(len(seq) - WORD + 1):
        word = seq[i:i + WORD]
        positions[word] = -1 if word in positions else i
    return positions


_parent_words = lru_cache(maxsize=256)(_word_index)


def _aligned_words(query, donor):
    """Exact words on one NW traceback, in forward coordinates of both inputs."""
    from edlib import align
    q = d = 0
    hits = set()
    for length, op in CIGAR.findall(align(query, donor, task="path")["cigar"]):
        n = int(length)
        if op == "=":
            hits.update((q + j, d + j) for j in range(n - WORD + 1))
        if op != "D":
            q += n
        if op != "I":
            d += n
    return hits


class _PanelWords:
    """Forward full-core specificity, including competitors across slot boundaries."""

    def __init__(self, parents):
        self.parents = parents
        self.sequences = tuple(seq for p in parents.values()
                               for seq in (p.full_seq, revcomp(p.full_seq)))
        self.arm_size = lru_cache(maxsize=8192)(self._arm_size)
        self.mosaic = lru_cache(maxsize=256)(self._mosaic)
        occurrences = Counter()
        for parent in parents.values():
            seq = parent.full_seq
            occurrences.update(seq[i:i + WORD] for i in range(len(seq) - WORD + 1))
        self.specific = {w: g for g, p in parents.items() for w in _parent_words(p.full_seq)
                         if occurrences[w] == 1}
        self.rows = []
        groups = {}
        for g, parent in parents.items():
            for j, (a, b) in enumerate(parent.split_coords, 1):
                count = 0
                i = a
                while i + WORD <= b:
                    if parent.full_seq[i:i + WORD] in self.specific:
                        count += 1
                        i += WORD
                    else:
                        i += 1
                group = groups.setdefault((j, parent.full_seq[a:b]), len(groups) + 1)
                self.rows.append(dict(parent=g, slot=j, allele_group=group,
                                      panel_unique_9mers=count))

    def _mosaic(self, path, slots):
        parts = [self.parents[path[bisect_right(slots, j + 1)]].fragments[j]
                 for j in range(len(self.parents[path[0]].fragments))]
        return b"".join(parts), (0, *accumulate(map(len, parts)))

    def _arm_size(self, gene, edge, left, width):
        """Shortest exact native context with one placement across both panel strands."""
        seq = self.parents[gene].full_seq
        limit = edge if left else len(seq) - edge

        def unique(size):
            word = seq[edge-size:edge] if left else seq[edge:edge+size]
            seen = False
            for target in self.sequences:
                pos = target.find(word)
                if pos >= 0:
                    if seen or target.find(word, pos + 1) >= 0:
                        return False
                    seen = True
            return seen

        if width > limit:
            return None
        if unique(width):
            return width
        if not unique(limit):
            return None
        lo, hi = width + 1, limit
        while lo < hi:
            mid = (lo + hi) // 2
            if unique(mid):
                hi = mid
            else:
                lo = mid + 1
        return lo


def _observations(core, raw, offset, genes, parents, masks):
    """Exact unmasked words with unique positions and matching forward/reverse traces."""
    raw_positions = _word_index(raw)
    hits = {}
    for g in genes:
        parent = parents[g]
        seq = parent.full_seq
        own = _parent_words(seq)
        backward = {(len(core) - q - WORD, len(seq) - d - WORD)
                    for q, d in _aligned_words(core[::-1], seq[::-1])}
        retained = []
        for q, d in sorted(_aligned_words(core, seq) & backward):
            word = core[q:q + WORD]
            if (own[word] == d and raw_positions[word] == q + offset
                    and not any(d < b and d + WORD > a for a, b in masks.get(g, ()))):
                retained.append((q, d))
        hits[g] = retained
    return hits


def _slot_counts(hits, parent):
    return [sum(1 for _ in _independent((q, d) for q, d in hits if a <= d and d + WORD <= b))
            for a, b in parent.split_coords]


def _excluded(parent, spans):
    return [(a, b, _slot_x(parent, a), _slot_x(parent, b)) for a, b in spans]


def _diagnostics(core, raw, offset, genes, parents, masks, observations=None):
    """Pair/set-conditional words, unique in both molecules, collinear in both traces."""
    if observations is None:
        observations = _observations(core, raw, offset, genes, parents, masks)
    hits, counts = {}, []
    for g in genes:
        rivals = [_parent_words(parents[r].full_seq) for r in genes if r != g]
        hits[g] = [(q, d) for q, d in observations[g]
                   if all(core[q:q + WORD] not in rival for rival in rivals)]
        counts.append(dict(parent=g, counts=_slot_counts(hits[g], parents[g]),
                           excluded=_excluded(parents[g], masks.get(g, ()))))
    return hits, counts


def _independent(hits):
    """Greedy disjoint exact words in the supplied (forward or reverse) order."""
    last = None
    for q, d in hits:
        if last is None or abs(q - last) >= WORD:
            yield q, d
            last = q


def _order_audit(genes, hits):
    """Count retained markers inconsistent with each possible single-switch order."""
    audits = []
    for left, right in (genes, genes[::-1]):
        a = np.array([q for q, _ in _independent(hits[left])])
        b = np.array([q for q, _ in _independent(hits[right])])
        # A cut inside either witness word is compatible with that observation.
        cuts = np.unique(np.r_[0, a + 1, a + WORD, b, b + WORD - 1])
        wrong = len(a) - a.searchsorted(cuts) + (b + WORD).searchsorted(cuts, side="right")
        best = cuts[wrong == wrong.min()]
        both = np.minimum((a + WORD).searchsorted(best, side="right"), len(b) - b.searchsorted(best))
        audits.append(dict(order=[left, right], discordant=int(wrong.min()),
                           balanced_disjoint=int(both.max())))
    return audits


def _edit_row(prev, columns, bases, base):
    cur = prev + 1
    cur[1:] = np.minimum(cur[1:], prev[:-1] + (bases != base))
    return columns + np.minimum.accumulate(cur - columns)


def _prefix_profile(core, donor, entry=None, *, free_start=False):
    """Unit edits from the left end; each read prefix may finish anywhere on the donor.

    For a middle donor, entry[i] permits entering any donor coordinate after i
    read bases. Taking the prefix minimum closes all within-row deletion edges.
    """
    bases = np.frombuffer(donor, dtype=np.uint8)
    columns = np.arange(len(donor) + 1, dtype=np.int32)
    prev = columns if entry is None else np.full_like(columns, entry[0])
    if free_start:
        prev = np.zeros_like(columns)
    profile = np.empty(len(core) + 1, dtype=np.int32)
    profile[0] = prev.min()
    for i, base in enumerate(core, 1):
        prev = _edit_row(prev, columns, bases, base)
        if entry is not None:
            np.minimum(prev, entry[i], out=prev)
        profile[i] = prev.min()
    return profile


def _single_loss_cost(core, donor):
    """Residual unit edits allowing one free contiguous deletion, including at an end."""
    bases = np.frombuffer(donor, dtype=np.uint8)
    columns = np.arange(len(donor) + 1, dtype=np.int32)
    prev, after = columns, np.zeros_like(columns)
    for base in core:
        prev = _edit_row(prev, columns, bases, base)
        after = np.minimum(_edit_row(after, columns, bases, base), np.minimum.accumulate(prev))
    return int(after[-1])


@lru_cache(maxsize=128)
def _homologous_cuts(left, right):
    """All interbase pairs traversed by any optimal global donor/donor edit alignment."""
    def matrix(a, b):
        bases = np.frombuffer(b, dtype=np.uint8)
        columns = np.arange(len(b) + 1, dtype=np.int32)
        scores = np.empty((len(a) + 1, len(b) + 1), dtype=np.int32)
        scores[0] = columns
        for i, base in enumerate(a, 1):
            scores[i] = _edit_row(scores[i - 1], columns, bases, base)
        return scores

    fwd = matrix(left, right)
    rev = matrix(left[::-1], right[::-1])
    return np.nonzero(fwd + rev[::-1, ::-1] == fwd[-1, -1])


def _opposing_block(segment, other):
    """A solitary contrary allele amid correct markers cannot establish another phase."""
    return next(_opposing_spans(segment, other), None) is not None


def _opposing_spans(segment, other):
    """Shortest disjoint opposing pair ending at each word on the same ordered trace."""
    starts = [q for q, _ in segment]
    qs = [q for q, _ in other]
    ds = [d for _, d in other]
    for q, d in other:
        i = min(bisect_right(qs, q - WORD), bisect_right(ds, d - WORD)) - 1
        if i >= 0 and bisect_right(starts, qs[i]) == bisect_right(starts, q):
            yield qs[i], q + WORD


def _terminal_support(raw, core, offset, first, last):
    """Check independent, uniquely placed terminal words in the nominated orientation."""
    raw_index = _word_index(raw)
    for parent, side in ((first, 0), (last, -1)):
        a, b = parent.split_coords[side]
        seq = parent.full_seq
        words = _parent_words(seq)
        matches = []
        for d in range(a, b - WORD + 1):
            word = seq[d:d + WORD]
            q = raw_index.get(word, -1) - offset
            if words[word] != d or q < 0 or q + WORD > len(core):
                continue
            displacement = q - d if side == 0 else (len(core) - q) - (len(seq) - d)
            if abs(displacement) < MIN_LOSS:
                matches.append((q, d))
        if not any(q2 >= q1 + WORD and d2 >= d1 + WORD
                   for q1, d1 in matches for q2, d2 in matches):
            return False
    return True


def _read_brackets(core, path, parents, hits):
    """Fit ordered segments with indels and guard the all-optima hull with observed markers."""
    genes = tuple(dict.fromkeys(path))
    prefix = {g: _prefix_profile(core, parents[g].full_seq) for g in genes}
    suffix = {g: _prefix_profile(core[::-1], parents[g].full_seq[::-1])[::-1] for g in genes}
    fwd, rev = [prefix[path[0]]], [suffix[path[-1]]]
    if len(path) == 3:
        middle = parents[path[1]].full_seq
        fwd.append(_prefix_profile(core, middle, fwd[0]))
        rev.insert(0, _prefix_profile(core[::-1], middle[::-1], rev[0][::-1])[::-1])
    costs = [left + right for left, right in zip(fwd, rev)]
    best = costs[0].min()
    if best > max(3, int(0.08 * len(core))):
        return None, "poor_segment_fit"
    # Relaxed alternatives permit any internal donor jump, including a deletion.
    # For two events also challenge the path with every nominated one-switch path.
    competitors = [(g, g) for g in genes] if len(path) == 2 else product(genes, repeat=2)
    if any((prefix[a] + suffix[b]).min() - best < SWITCH_GAIN for a, b in competitors):
        return None, "competitive_simpler_path"
    windows = []
    for cost in costs:
        cuts = np.flatnonzero(cost == best)
        if not len(cuts) or cuts[-1] - cuts[0] + 1 != len(cuts):
            return None, "ambiguous_edit_phase"
        windows.append((int(cuts[0]), int(cuts[-1])))
    starts = [0] + [hi for _, hi in windows]
    ends = [lo for lo, _ in windows] + [len(core)]
    markers = []
    for g, start, end in zip(path, starts, ends):
        segment = [(q, d) for q, d in hits[g] if start <= q and q + WORD <= end]
        if len(list(_independent(segment))) < 2:
            return None, "insufficient_independent_read_markers"
        for rival in genes:
            if rival == g:
                continue
            other = [(q, d) for q, d in hits[rival] if start <= q and q + WORD <= end]
            if _opposing_block(segment, other):
                return None, "conflicting_read_markers"
        markers.append(segment)
    result = []
    for i in range(len(windows)):
        # Leave the junction-nearest independent word on either side out of the
        # bound. An isolated diagnostic sequencing error cannot tighten a flank.
        ql, dl = list(_independent(reversed(markers[i])))[1]
        qr, dr = list(_independent(markers[i + 1]))[1]
        left, right = parents[path[i]], parents[path[i + 1]]
        observed = qr + WORD - 1 - (ql + 1)
        # Can a collinear crossover explain the observed distance without a
        # structural-size jump? Include tied homology alignments and keep the
        # actual reported marker coordinates independent of this veto.
        x, y = _homologous_cuts(left.full_seq, right.full_seq)
        left_span, right_span = x - (dl + 1), dr + WORD - 1 - y
        possible = (left_span >= 0) & (right_span >= 0)
        if not np.any(possible & (abs(left_span + right_span - observed) < MIN_LOSS)):
            return None, "possible_loss_between_flanks"
        result.append((ql + 1, qr + WORD - 1, dl + 1, dr + WORD - 1))
    if len(result) == 2 and result[0][1] >= result[1][0]:
        return None, "unseparated_middle_evidence"
    return result, "collinear_read_markers"


def _slot_x(parent, bp):
    edges = [a for a, _ in parent.split_coords] + [len(parent.full_seq)]
    return float(np.interp(bp, edges, np.arange(len(edges))))


def _oriented_core(read, t, s, teacher, use_teacher):
    strand = t.strand if use_teacher else s.strand
    if strand not in ("+", "-"):
        return b"", b"", 0, "", ""
    raw = revcomp(read.sequence) if strand == "-" else read.sequence
    if use_teacher and teacher is not None:
        lo, hi, e1, e15 = teacher._anchor(raw.decode("ascii"))
        hi = min(hi, len(raw))
        if max(e1, e15) <= teacher.anchor_ed and 0 <= lo < hi:
            return raw, raw[lo:hi], lo, strand, "teacher"
    if s.strand == strand and s.core_start is not None and s.core_end is not None:
        lo, hi = s.core_start, s.core_end
        if strand == "-":
            lo, hi = len(raw) - hi, len(raw) - lo
        return raw, raw[lo:hi], lo, strand, "structure"
    return raw, b"", 0, strand, ""

@dataclass(frozen=True)
class _MosaicLoss:
    template: bytes
    owners: tuple
    edges: tuple
    switches: tuple
    gap: tuple

    @cached_property
    def starts(self):
        a, b = self.gap
        size = b - a
        lo = hi = a
        while lo > 0 and self.template[lo - 1] == self.template[lo + size - 1]:
            lo -= 1
        while hi + size < len(self.template) and self.template[hi] == self.template[hi + size]:
            hi += 1
        return range(lo, hi + 1)

    @property
    def envelope(self):
        return self.starts[0], self.starts[-1] + self.gap[1] - self.gap[0]

    def project(self, parent, parents, gap=None):
        """Transfer the two cut sites through the individual normalized slots."""
        bounds = []
        for pos, last in zip(gap or self.gap, (False, True)):
            slot = bisect_right(self.edges, pos - int(last)) - 1
            offset = pos - self.edges[slot]
            source = parents[self.owners[slot]].fragments[slot]
            target = parent.fragments[slot]
            if offset == len(source):
                offset = len(target)
            elif offset and source != target:
                if len(self.starts) > 1 or len(source) != len(target) or not _collinear(source, target):
                    x, y = _homologous_cuts(source, target)
                    positions = y[x == offset]
                    if positions.min() != positions.max():
                        return None
                    offset = int(positions[0])
            bounds.append(parent.split_coords[slot][0] + offset)
        return tuple(bounds) if bounds[0] < bounds[1] else None

    def projected_envelope(self, parent, parents):
        size = self.gap[1] - self.gap[0]
        lo, hi = len(parent.full_seq), 0
        for start in self.starts:
            span = self.project(parent, parents, (start, start + size))
            if span is None:
                return None
            lo, hi = min(lo, span[0]), max(hi, span[1])
        return lo, hi

    def inherited_masks(self, parents, donor_masks):
        """Transfer native mask envelopes back onto every inherited slot."""
        masks = []
        for slot, owner in enumerate(self.owners):
            start, end = parents[owner].split_coords[slot]
            for a, b in donor_masks[owner]:
                lo, hi = max(start, a), min(end, b)
                if lo < hi:
                    shift = self.edges[slot] - start
                    masks.append((lo + shift, hi + shift))
        return masks

    def donor_loss_masks(self, parent, projection):
        if projection:
            return [projection]
        # A transfer with ambiguous endpoints excludes every touched slot.
        return [parent.split_coords[j] for j in range(len(self.owners))
                if self.edges[j] < self.envelope[1] and self.edges[j + 1] > self.envelope[0]]

    def candidates(self, path, parents, mosaic_masks, donor_masks, *, check_native=False):
        slots = []
        for i, boundary in enumerate(self.switches):
            cut = self.edges[boundary]
            masked = any(a <= cut <= b for a, b in mosaic_masks)
            if check_native or len(self.starts) > 1:
                # Includes masks merely touching the boundary on either native donor.
                for g in path[i:i + 2]:
                    native_cut = parents[g].split_coords[boundary][0]
                    masked |= any(a <= native_cut <= b for a, b in donor_masks[g])
            slots.append(None if masked else boundary + 1)
        return slots


def _mosaic_loss(call, parents):
    slots = call.switch_slots
    a, b = call.deletion_start, call.deletion_end
    n = len(parents[call.parents[0]].fragments) if call.parents else 0
    if (not call.parents or a is None or b is None or len(slots) + 1 != len(call.parents)
            or any(j is None or not 2 <= j <= n for j in slots)
            or tuple(sorted(set(slots))) != slots):
        return None
    switches = tuple(j - 1 for j in slots)
    owners = tuple(call.parents[bisect_right(switches, j)] for j in range(n))
    parts = [parents[g].fragments[j] for j, g in enumerate(owners)]
    edges = (0, *accumulate(map(len, parts)))
    if not 0 <= a < b <= edges[-1] or b - a < MIN_LOSS:
        return None
    return _MosaicLoss(b"".join(parts), owners, edges, switches, (a, b))


def _exact_loss_word(r, m, loss, retained, core, raw, offset, mapping):
    word = retained[r:r + WORD]
    u = mapping[r]
    return (u >= 0 and np.array_equal(mapping[r:r + WORD + 1], np.arange(u, u + WORD + 1))
            and core[u:u + WORD] == word and _parent_words(loss.template).get(word) == m
            and raw.find(word) == offset + u and raw.find(word, offset + u + 1) < 0)


def _bounded_loss_sides(loss, core, raw, offset, mapping, missing_masks):
    """Two disjoint exact words per side, wholly within 27 bp of the tract."""
    first, end = loss.envelope
    cuts = [loss.edges[j] for j in loss.switches]
    a, b = loss.gap
    retained = loss.template[:a] + loss.template[b:]
    lo = max(0, first - 3 * WORD, max((cut for cut in cuts if cut < first), default=0))
    hi = min(len(loss.template), end + 3 * WORD,
             min((cut for cut in cuts if cut > end), default=len(loss.template)))
    # Stop at a missing footprint even if a unique word exists beyond it.
    for left, right in missing_masks:
        if left < first:
            lo = max(lo, min(right, first))
        if right > end:
            hi = min(hi, max(left, end))
    sides = []
    for positions, shift in ((range(lo, first - WORD + 1), 0),
                             (range(end, hi - WORD + 1), b - a)):
        hits = ((m, m) for m in positions
                if _exact_loss_word(m - shift, m, loss, retained, core, raw, offset, mapping))
        sides.append(len(list(_independent(hits))) >= 2)
    return sides


def _loss_mapping(loss, core, raw, offset, call):
    """Map retained mosaic interbases only where every optimal traceback agrees."""
    a, b = loss.gap
    seq = loss.template
    retained = seq[:a] + seq[b:]
    from edlib import align
    distance = align(core, retained)["editDistance"]
    if call.deletion_bp != b - a or distance != call.residual_edits:
        return None, [], "loss_fit_disagrees"
    x, y = _homologous_cuts(retained, core)
    lo = np.full(len(retained) + 1, len(core) + 1)
    hi = np.full(len(retained) + 1, -1)
    np.minimum.at(lo, x, y)
    np.maximum.at(hi, x, y)
    mapping = np.where(lo == hi, lo, -1)
    first, last = loss.starts[0], loss.starts[-1]
    joins = np.unique(y[(x >= first) & (x <= last)])
    ranges = list(_closed_ranges(joins + offset))
    if first < WORD or len(retained) - last < WORD:
        return mapping, ranges, "weak_loss_anchors"
    # Only bases outside the entire equivalence tract witness the loss.
    for r, m in ((first - WORD, first - WORD), (last, loss.envelope[1])):
        if not _exact_loss_word(r, m, loss, retained, core, raw, offset, mapping):
            return mapping, ranges, "weak_or_ambiguous_loss_join"
    return mapping, ranges, "supported"


def _retained_pair_cuts(query, pair, parents, cost, bounds, nominated):
    """Challenge a newly rescued window with arbitrary cuts and alternative partners."""
    prefix, suffix = {}, {}
    for gene, donor in parents.items():
        prefix[gene] = _prefix_profile(query, donor.full_seq, free_start=True)
        suffix[gene] = _prefix_profile(query[::-1], donor.full_seq[::-1], free_start=True)[::-1]
    left, right = pair
    scores = prefix[left] + suffix[right]
    best = int(scores.min())
    gain = cost - best
    cuts = np.flatnonzero(scores == best)
    if (gain < 0 or (gain and len(nominated) == 1) or not np.any(scores[nominated] == best)
            or cuts[0] < bounds[0] or cuts[-1] > bounds[1]):
        return None, 0, "ambiguous_retained_cuts"
    # Any alternative differs on the left, the right, or both. Minima are
    # taken per read cut, so this also covers two previously unnamed donors.
    other_left = np.minimum.reduce([p for g, p in prefix.items() if g != left])
    other_right = np.minimum.reduce([p for g, p in suffix.items() if g != right])
    alternative = np.minimum(other_left + np.minimum(suffix[right], other_right),
                             prefix[left] + other_right)
    if alternative.min() < best + SWITCH_GAIN:
        return None, 0, "competitive_retained_partner"
    return cuts, gain, ""


@dataclass(frozen=True)
class _CutSet:
    ranges: tuple
    nominal: tuple
    gain: int
    crop: tuple


def _anchored_cuts(core, retained, pair, parents, left, right, cuts, separator, event_index,
                   donor_masks, gain):
    """Splice a split into the global optimum at two universally mapped coordinates.

    Clamp neighboring crops to the same middle-run witness. Their optimal paths
    can then be concatenated with the unchanged pieces of one retained alignment.
    """
    from edlib import align
    q0, d0, _, r0 = left
    q1, d1, _, r1 = right
    q1, d1, r1 = q1 + WORD, d1 + WORD, r1 + WORD
    if separator is not None:
        q, d, _, r = separator
        if event_index == 0 and q < q1:
            q1, d1, r1 = q, d, r
        if event_index == 1 and q > q0:
            q0, d0, r0 = q, d, r
    if q0 >= q1:
        return np.array([], dtype=int)
    # A retained split cannot align through a masked interval on either donor,
    # even when a remote matching substring gives the same relaxed crop score.
    left_end = min((lo for lo, hi in donor_masks[pair[0]] if hi > d0),
                   default=len(parents[pair[0]].full_seq))
    right_start = max((hi for lo, hi in donor_masks[pair[1]] if lo < d1), default=0)
    if left_end <= d0 or right_start >= d1:
        return np.array([], dtype=int)
    query = core[q0:q1]
    target_cost = align(query, retained[r0:r1])["editDistance"]
    prefix = _prefix_profile(query, parents[pair[0]].full_seq[d0:left_end])
    suffix = _prefix_profile(query[::-1], parents[pair[1]].full_seq[right_start:d1][::-1])[::-1]
    scores = prefix + suffix
    # Everything outside these fixed endpoints keeps its nominated residual.
    # A relaxed improvement counts only if this compatible subpath earns it all.
    best = target_cost - gain
    if scores.min() != best:
        return np.array([], dtype=int)
    interior = cuts[(cuts > q0) & (cuts < q1)]
    return interior[scores[interior - q0] == best]


def _retained_window(cut, left, right, hits, donor_pair, masks, core, retained, loss, mapping,
                     parents, seam_limits, *, legacy_seam, distal, separator, index,
                     donor_masks):
    """Test one nominated switch using only its connected, unmasked read crop."""
    from edlib import align
    lo = max((v for _, v in masks if v < cut), default=0)
    hi = min((u for u, _ in masks if u > cut), default=float("inf"))
    left = [h for h in left if lo <= h[2]]
    right = [h for h in right if h[2] + WORD <= hi]
    lwords = list(_independent((q, d) for q, d, _, _ in reversed(left)))
    rwords = list(_independent((q, d) for q, d, _, _ in right))
    if len(lwords) < 2 or len(rwords) < 2:
        return None, "insufficient_retained_flanks"

    # Use the second disjoint word on each side so an isolated nearest word
    # cannot tighten the bracket. Check the full witnesses, not just the bounds.
    ql, dl = lwords[1]
    qr, dr = rwords[1]
    a, b = loss.gap
    q0, _, _, r0 = left[0]
    q1, _, _, r1 = right[-1]
    if legacy_seam:
        clear = qr + WORD <= mapping[loss.starts[0]] or mapping[loss.starts[-1]] <= ql
    else:
        clear = q1 + WORD <= seam_limits[0] or seam_limits[1] <= q0
    if ql + WORD > qr or not clear:
        return None, "loss_between_retained_flanks"
    rcut = cut if cut < a else cut - (b - a)
    qcut = mapping[rcut]
    if qcut < 0:
        x, y = _homologous_cuts(retained, core)
        nominal = y[x == rcut]
    else:
        nominal = np.array([qcut])
    if nominal[0] < ql + WORD or nominal[-1] > qr:
        return None, "ambiguous_retained_switch_mapping"

    query = core[q0:q1 + WORD]
    cost = align(query, retained[r0:r1 + WORD])["editDistance"]
    # The panel pair profiles below include same-parent prefix/suffix joins,
    # which also cover every contiguous single-parent fit. For an ambiguous
    # projection the relevant margin is against the best proposed split.
    if qcut >= 0:
        for p in parents.values():
            rival = align(query, p.full_seq, mode="HW", k=cost + SWITCH_GAIN - 1)
            if rival["editDistance"] >= 0:
                return None, "competitive_retained_single_parent"
    if len(loss.starts) > 1 or qcut < 0 or distal:
        cuts, gain, reason = _retained_pair_cuts(query, donor_pair, parents, cost,
                                                 (ql + 1 - q0, qr + WORD - 1 - q0), nominal - q0)
        if reason:
            return None, reason
        if distal or qcut < 0 or np.any(np.diff(cuts) != 1):
            for g in donor_pair:
                native = parents[g].split_coords[loss.switches[index]][0]
                if any(lo <= native <= hi for lo, hi in donor_masks[g]):
                    return None, "loss_or_missing_tile_at_switch"
            if not (q1 + WORD <= seam_limits[0] or seam_limits[1] <= q0):
                return None, "loss_between_retained_flanks"
            cuts = _anchored_cuts(core, retained, donor_pair, parents, left[0], right[-1],
                                  cuts + q0, separator, index, donor_masks, gain)
            if not np.intersect1d(cuts, nominal).size:
                return None, "ambiguous_retained_switch_mapping"
            if distal:
                upstream = ((q, d) for q, d, _, _ in left if q + WORD <= cuts[0])
                downstream = ((q, d) for q, d, _, _ in right if q >= cuts[-1])
                if min(len(list(_independent(side))) for side in (upstream, downstream)) < 2:
                    return None, "insufficient_distal_cut_flanks"
            return _CutSet(_closed_ranges(cuts), _closed_ranges(nominal), gain, (q0, q1 + WORD)), (
                "independent_distal_switch" if distal else "conditional_retained_optimal_cuts")
    # Original marker-bracket certificate. Candidate sets are audited against
    # positional rival observations after all switch coordinates are available.
    for g, markers, start, end in ((donor_pair[0], left, q0, qcut),
                                    (donor_pair[1], right, qcut, q1 + WORD)):
        supported = [(q, d) for q, d, _, _ in markers]
        for rival, words in hits.items():
            if rival != g and _opposing_block(supported, [(q, d) for q, d in words
                                                          if start <= q and q + WORD <= end]):
                return None, "opposing_retained_markers"
    return (ql + 1, qr + WORD - 1, dl + 1, dr + WORD - 1), "conditional_retained_mosaic_flanks"


def _loss_switches(loss, call, core, mapping, parents, hits, masks, allowed, fallbacks, seam_limits,
                   distal, specific, new_call_veto, donor_masks, panel_observations):
    """Conditional, independent marker windows on connected retained pieces."""
    a, b = loss.gap
    retained = loss.template[:a] + loss.template[b:]
    run_slots = (0, *loss.switches, SLOTS)
    segments = []
    for g, first, stop in zip(call.parents, run_slots, run_slots[1:]):
        start, end = loss.edges[first], loss.edges[stop]
        shift = start - parents[g].split_coords[first][0]
        markers = []
        for q, d in hits[g]:
            if distal and core[q:q + WORD] not in specific:
                continue
            m = d + shift
            if not start <= m <= end - WORD or any(m < v and m + WORD > u for u, v in masks):
                continue
            r = m if m < a else m - (b - a)
            if np.array_equal(mapping[r:r + WORD + 1], np.arange(q, q + WORD + 1)):
                markers.append((q, d, m, r))
        segments.append(markers)

    if distal and any(len(list(_independent((q, d) for q, d, _, _ in run))) < 2 for run in segments):
        return [None] * len(allowed), ["insufficient_distal_path_markers"] * len(allowed)

    middle = segments[1] if len(segments) == 3 else []
    separator = middle[len(middle) // 2] if middle else None
    windows, reasons = [], []
    for i, slot in enumerate(allowed):
        window = None
        reason = "loss_or_missing_tile_at_switch"
        if slot is not None:
            cut = loss.edges[slot - 1]
            window, reason = _retained_window(
                cut, segments[i], segments[i + 1], hits, call.parents[i:i + 2],
                masks, core, retained, loss, mapping, parents, seam_limits,
                legacy_seam=not fallbacks[i] and not distal, distal=distal,
                separator=separator, index=i, donor_masks=donor_masks)
            if window and not isinstance(window, _CutSet) and fallbacks[i]:
                reason = fallbacks[i]
        windows.append(window)
        reasons.append(reason)
    bounds = [(w.ranges[0][0], w.ranges[-1][1]) if isinstance(w, _CutSet) else w
              for w in windows]
    if len(windows) == 2 and all(windows) and bounds[0][1] >= bounds[1][0]:
        new_sets = [isinstance(w, _CutSet) for w in windows]
        discard = new_sets if any(new_sets) else [bool(f) or not any(fallbacks) for f in fallbacks]
        for i, veto in enumerate(discard):
            # A new window cannot displace an already certified neighbor.
            if veto:
                windows[i], reasons[i] = None, "unseparated_retained_middle"
    if any(isinstance(w, _CutSet) for w in windows):
        rivals, rival_masks = panel_observations() if distal else (hits, donor_masks)
        blocks = _retained_rival_blocks(loss, retained, core, mapping, parents, masks,
                                        rivals, rival_masks, segments, windows)
        for i, w in enumerate(windows):
            if isinstance(w, _CutSet) and any(distal or (w.crop[0] <= lo and hi <= w.crop[1])
                                               for lo, hi in blocks):
                windows[i], reasons[i] = None, "opposing_retained_markers"
        survivors = [i for i, w in enumerate(windows) if isinstance(w, _CutSet)]
        if survivors:
            gain = sum(windows[i].gain for i in survivors)
            veto = new_call_veto(gain)
            if veto:
                for i in survivors:
                    windows[i], reasons[i] = None, veto
    return windows, reasons


@lru_cache(maxsize=1024)
def _slot_projection(source, target):
    """Target interbases fixed across all optimal alignments of homologous slots."""
    x, y = _homologous_cuts(source, target)
    lo = np.full(len(source) + 1, len(target) + 1)
    hi = np.full(len(source) + 1, -1)
    np.minimum.at(lo, x, y)
    np.maximum.at(hi, x, y)
    return np.where(lo == hi, lo, -1)


def _word_at_locus(loss, parents, rival, m, d):
    """Check the rival's observed native coordinate, including a word crossing a slot edge."""
    end = m + WORD
    while m < end:
        j = bisect_right(loss.edges, m) - 1
        source = parents[loss.owners[j]].fragments[j]
        target = parents[rival].fragments[j]
        n = min(end, loss.edges[j + 1]) - m
        u, v = m - loss.edges[j], d - parents[rival].split_coords[j][0]
        if source == target:
            if u != v:
                return False
        elif not np.array_equal(_slot_projection(source, target)[u:u + n + 1], np.arange(v, v + n + 1)):
            return False
        m, d = m + n, d + n
    return True


def _retained_rival_blocks(loss, retained, core, mapping, parents, masks, rivals, rival_masks,
                           segments, windows):
    """Qualify rival observations once on the whole path, with the actual cut exclusions."""
    x, y = _homologous_cuts(retained, core)
    a, b = loss.gap
    run_limits = [(0, 0)]
    for j, window in zip(loss.switches, windows):
        m = loss.edges[j]
        qs = y[x == min(m, a) + max(0, m - b)]
        lo, hi = int(qs.min()), int(qs.max())
        if isinstance(window, _CutSet):
            lo, hi = min(lo, window.ranges[0][0]), max(hi, window.ranges[-1][1])
        elif window:
            lo, hi = min(lo, window[0]), max(hi, window[1])
        run_limits.append((lo, hi))
    run_limits.append((len(core), len(core)))

    # Index only whole words on a universally mapped, connected part of one run.
    # The owner may differ in sequence from the observed rival at these coordinates.
    loci = {}
    breaks = sorted({0, len(loss.template), *(loss.edges[j] for j in loss.switches),
                     *(v for span in masks for v in span)})
    for lo, hi in zip(breaks, breaks[1:]):
        if any(u <= lo < v for u, v in masks):
            continue
        slot = bisect_right(loss.edges, lo) - 1
        run = bisect_right(loss.switches, slot)
        for m in range(lo, hi - WORD + 1):
            r = m if m < a else m - (b - a)
            q = mapping[r]
            if (run_limits[run][1] <= q and q + WORD <= run_limits[run + 1][0]
                    and np.array_equal(mapping[r:r + WORD + 1], np.arange(q, q + WORD + 1))):
                loci[q] = (m, run, lo, loss.owners[slot])

    blocks = []
    for rival, words in rivals.items():
        ends = sorted(hi for _, hi in rival_masks[rival])
        groups = {}
        for q, d in words:
            if q not in loci:
                continue
            m, run, region, owner = loci[q]
            if rival != owner and _word_at_locus(loss, parents, rival, m, d):
                groups.setdefault((run, region, bisect_right(ends, d)), []).append((q, d))
        for (run, _, _), other in groups.items():
            expected = [(q, d) for q, d, _, _ in segments[run]]
            blocks.extend(_opposing_spans(expected, other))
    return blocks


def _single_loss_challenge(core, parents, residual, diagnostics):
    """One free loss can disrupt at most one additional disjoint read word."""
    known = {d["parent"]: d["single_loss_edits"] for d in diagnostics if "single_loss_edits" in d}
    words = [core[i:i + WORD] for i in range(0, len(core) - WORD + 1, WORD)]
    limit = residual + SWITCH_GAIN
    for g, p in parents.items():
        if g in known:
            edits = known[g]
        else:
            index = _parent_words(p.full_seq)
            if sum(w not in index for w in words) - 1 >= limit:
                continue
            edits = _single_loss_cost(core, p.full_seq)
        if edits < limit:
            return True
    return False


def _localize(read, t, s, parents, footprints, teacher, panel_words):
    tpos = t.chimeric
    spos = s.label in LOCAL_POSITIVE
    te = t.status in TEACHER_ELIGIBLE
    se = s.label != "unresolved"
    comparison = ("intersection" if tpos and spos else "teacher_only" if tpos else
                  "structure_only" if spos else "neither")
    ordered = tpos and t.status == "full_length"
    tp = (t.geneA, t.geneB) if tpos else ()
    sp = s.parents if spos else ()
    source = "structure" if spos else "teacher" if tpos else ""
    path = sp or (tp if ordered else ())
    if tpos and spos:
        if ordered:
            relation = "same_ordered_path" if tp == sp else "competing_ordered_paths"
        else:
            relation = ("unordered_compatible" if len(set(tp)) == 2 and set(tp) <= set(sp)
                        else "competing_parent_sets")
    elif tpos or spos:
        relation = "single_parent_vs_switch" if te and se else "other_abstains"
    elif te and se and t.best_gene and s.parents and t.best_gene != s.parents[0]:
        relation = "different_single_parents"
    else:
        relation = "no_positive_path"
    strand = ("unassessed" if not s.strand or not te else
              "agree" if s.strand == t.strand else "conflict")
    before = None
    if ordered:
        j = t.junction
        # Raw Jj has a normalized counterpart only when both tile edges agree.
        if (footprints[tp[0]][j - 1][1] == parents[tp[0]].split_coords[j][0]
                and footprints[tp[1]][j][0] == parents[tp[1]].split_coords[j][0]
                and parents[tp[0]].split_coords[j][0] == parents[tp[1]].split_coords[j][0]):
            before = j + 1
    candidate_relation = "unassessed"
    if ordered and spos and tp == sp and before and s.switch_slot is not None:
        candidate_relation = "agree" if before == s.switch_slot else "different_slots"
    if ordered and spos and s.reason == "supported":
        j = t.junction
        if (footprints[tp[0]][j - 1][1] == parents[tp[0]].split_coords[j][0]
                and footprints[tp[1]][j][0] == parents[tp[1]].split_coords[j][0]):
            matches = [slot for i, slot in enumerate(s.switch_slots) if sp[i:i + 2] == tp]
            if matches:
                candidate_relation = "agree" if j + 1 in matches else "different_slots"
                if len(sp) > 2 and candidate_relation == "agree":
                    relation = "ordered_subpath"
    name = (path or s.parents or (t.best_gene or next(iter(parents)),))[0]
    coords = parents[name].split_coords
    edges = [x for x, _ in coords] + [coords[-1][1]]
    missing = []
    for j in t.missing_slots or ():
        span = footprints[name][j - 1]
        if all(p.split_coords == coords and footprints[g][j - 1] == span
               for g, p in parents.items()):
            missing.append((j, *span))
    deletion = ()
    refined = spos and s.reason == "within_fragment_switch"
    refined_loss = refined and s.label == "deletion_recombination"
    loss = None if refined else _mosaic_loss(s, parents)
    gapped_pair = t.status == "gapped_chimera"
    genes = tuple(dict.fromkeys(tp if gapped_pair else path))
    teacher_single = (t.best_gene,) if te and not tpos and t.best_gene else ()
    nominees = tuple(dict.fromkeys((*genes, *s.parents, *tp, *teacher_single)))
    projections = {}
    if loss:
        projections = {g: loss.projected_envelope(parents[g], parents) for g in nominees}
        deletion = projections.get(name) or ()
    elif (s.parents and s.deletion_start is not None and s.deletion_end is not None
            and all(parents[g].split_coords == coords for g in s.parents)):
        deletion = (s.deletion_start, s.deletion_end)
    row = dict(id=read.read_id, comparison=comparison, teacher_eligible=int(te),
               structure_eligible=int(se), path_relation=relation, strand_relation=strand,
               candidate_relation=candidate_relation, teacher_candidate_before_slot=before,
               event_source=source, event_path=path, slot_edges_ref=name, slot_edges=edges,
               missing_tile_spans=missing, mapped_deletion=deletion,
               deletion_projections=[(g, *projections[g]) for g in dict.fromkeys((*s.parents, *tp))
                                     if projections.get(g)],
               forward_loss_join=None, loss_join_ranges=[], loss_join_count=None, loss_exterior_support=[],
               loss_join_status="unmapped" if loss or refined_loss else "",
               loss_start_range=(loss.starts[0], loss.starts[-1]) if loss else (),
               loss_length=loss.gap[1] - loss.gap[0] if loss else (s.deletion_bp if refined_loss else None),
               loss_placement_count=len(loss.starts) if loss else None)
    row.update(("teacher_" + k, getattr(t, k)) for k in TEACHER_FIELDS)
    row.update(("structure_" + k, v) for k, v in asdict(s).items())

    raw, core, offset, direction, anchor = _oriented_core(
        read, t, s, teacher, use_teacher=(gapped_pair and (not spos or strand == "conflict"))
        or (ordered and not spos and not se) or (te and not tpos and not se and not s.strand))
    junction_edges = []
    if ordered:
        for g, bp in ((tp[0], footprints[tp[0]][t.junction - 1][1]),
                      (tp[1], footprints[tp[1]][t.junction][0])):
            junction_edges.append((g, bp, _slot_x(parents[g], bp)))
    hits, counts = {}, []
    masks = {g: [footprints[g][j - 1] for j in t.missing_slots or ()]
             for g in nominees}
    missing_masks = loss.inherited_masks(parents, masks) if loss else []
    # Keep the original singleton candidate test on the native tile masks.
    if loss and len(loss.starts) == 1:
        mosaic_masks = [loss.envelope, *missing_masks]
    for g, spans in masks.items():
        if loss:
            spans.extend(loss.donor_loss_masks(parents[g], projections[g]))
        elif deletion and parents[g].split_coords == coords:
            spans.append(deletion)
    observations = _observations(core, raw, offset, nominees, parents, masks) if core else {}
    if core and genes:
        hits, counts = _diagnostics(core, raw, offset, genes, parents, masks, observations)
    panel_words = panel_words or _PanelWords(parents)
    measured = []
    for g in nominees:
        usable = specific = None
        if g in observations and strand != "conflict":
            usable = _slot_counts(observations[g], parents[g])
            specific = _slot_counts([(q, d) for q, d in observations[g]
                                     if core[q:q + WORD] in panel_words.specific], parents[g])
        measured.append(dict(parent=g, usable=usable, counts=specific,
                             excluded=_excluded(parents[g], masks[g])))
    row["panel_slot_evidence"] = measured
    mapping = None
    if loss and core and anchor == "structure" and strand != "conflict" and s.reason == "supported":
        mapping, ranges, status = _loss_mapping(loss, core, raw, offset, s)
        row.update(loss_join_status=status, loss_join_ranges=ranges,
                   loss_join_count=sum(hi - lo + 1 for lo, hi in ranges) if ranges else None)
    competition = ""
    if gapped_pair:
        competition = ("structure_supports_single_parent_deletion" if s.label == "deletion_only"
                       else "single_parent_deletion_and_other_panel_parents_possible")
        for entry in counts:
            entry["single_loss_edits"] = _single_loss_cost(core, parents[entry["parent"]].full_seq)
    row.update(read_length=len(read.sequence), evidence_strand=direction, anchor_source=anchor,
               forward_core_start=offset if core else None, forward_core_end=offset + len(core) if core else None,
               teacher_junction_edges=junction_edges, donor_slot_evidence=counts,
               gapped_order_audit=_order_audit(tp, hits) if gapped_pair and hits else [],
               gapped_competition=competition, teacher_raw_slot_votes=t.slot_dists if gapped_pair else [])
    if not path:
        events = ([Event(read.read_id, None, source, relation, reason="unordered_gapped_parents")]
                  if tpos else [])
        return row, events
    switches = s.switch_slots if spos else (before,)
    brackets = None
    read_brackets = None
    event_reasons = None
    if refined:
        event = Event(read.read_id, 1, source, relation, path[0], path[1],
                      reason="within_fragment_cut_unlocalized")
        if not core or anchor != "structure" or direction != s.strand or strand == "conflict":
            event.reason = "unresolved_anchors_or_strand"
        elif t.missing_slots:
            event.reason = "unassessed_missing_tile_overlap"
        elif s.switch_core_ranges:
            event.reason = "within_fragment_switch"
            event.coordinate_system = "forward_read"
            event.coordinate_ref = read.read_id
            event.strand = direction
            event.read_cut_ranges = tuple((offset + lo, offset + hi) for lo, hi in s.switch_core_ranges)
            if len(event.read_cut_ranges) == 1:
                event.resolution = "bracket"
                lo, hi = event.read_cut_ranges[0]
                event.cut_lo = event.read_cut_lo = lo
                event.cut_hi = event.read_cut_hi = hi
            else:
                event.resolution = "cut_set"
        return row, [event]
    elif s.label.startswith("deletion") or t.status in {"gapped_chimera", "internal_deletion"}:
        reason = "gapped_read"
        # Retain only local candidates strictly outside a definite loss and
        # the teacher's mapped missing-tile footprints. Native calls remain in reads.tsv.
        if spos and loss:
            multiple = len(loss.starts) > 1
            if multiple:
                mosaic_masks = [loss.envelope, *loss.inherited_masks(parents, masks)]
            switches = loss.candidates(path, parents, mosaic_masks, masks)
            allowed = [slot if all(projections[g] for g in path[i:i + 2]) else None
                       for i, slot in enumerate(switches)]
            if not multiple and not all(projections[g] for g in path):
                allowed = [None] * len(switches)
            if any(allowed) and row["loss_join_status"] != "unmapped":
                reason = row["loss_join_status"]
            adjacent = row["loss_join_status"] == "supported"
            internal = (s.label == "deletion_recombination" and 0 < loss.envelope[0]
                        and loss.envelope[1] < len(loss.template))
            local = (multiple and internal and any(switches)
                     and row["loss_join_status"] != "weak_loss_anchors")
            distal = False
            if mapping is not None and not adjacent and internal:
                sides = _bounded_loss_sides(loss, core, raw, offset, mapping, missing_masks)
                row["loss_exterior_support"] = sides
                start, end = loss.envelope
                exterior = ((start - 3 * WORD, start), (end, end + 3 * WORD))
                distal = all(switches) and any(
                    not supported and any(l < v and u < h for u, v in missing_masks)
                    for supported, (l, h) in zip(sides, exterior))
            if not adjacent and not (local or distal):
                mapping = None

            @lru_cache(maxsize=1)
            def terminal_ok():
                first, last = parents[path[0]], parents[path[-1]]
                return (_terminal_support(raw, core, offset, first, last)
                        and not _terminal_support(revcomp(raw), revcomp(core),
                                                  len(raw) - offset - len(core), first, last))

            def new_call_veto(gain):
                if not terminal_ok():
                    return "weak_or_ambiguous_terminal_markers"
                if s.residual_edits > max(3, int(0.08 * len(core))):
                    return "poor_retained_fit"
                accepted_cost = s.residual_edits - gain
                if (len(path) > 2 and s.one_switch_residual_edits is not None
                        and s.one_switch_residual_edits < accepted_cost + SWITCH_GAIN):
                    return "competitive_simpler_path"
                if _single_loss_challenge(core, parents, accepted_cost, counts):
                    return "competitive_single_parent_with_loss"
                return ""

            def panel_observations():
                # Raw lookup only shortlists owners. Every vote must pass the
                # same read/reference alignment and native masks as a positive word.
                owners = {panel_words.specific.get(core[q:q + WORD])
                          for q in range(len(core) - WORD + 1)} - {None}
                native_masks = dict(masks)
                for g in owners - masks.keys():
                    projected = loss.projected_envelope(parents[g], parents)
                    native_masks[g] = [footprints[g][j - 1] for j in t.missing_slots or ()]
                    native_masks[g].extend(loss.donor_loss_masks(parents[g], projected))
                aligned = dict(observations)
                aligned.update(_observations(core, raw, offset, owners - observations.keys(),
                                             parents, native_masks))
                return ({g: [(q, d) for q, d in aligned[g] if panel_words.specific.get(core[q:q + WORD]) == g]
                         for g in owners}, native_masks)

            if mapping is not None and (multiple or distal) and not terminal_ok():
                mapping, reason = None, "weak_or_ambiguous_terminal_markers"
            fallbacks = [None] * len(switches)
            if local and not distal and mapping is not None and (not adjacent or switches != allowed):
                if not adjacent:
                    if (all(row["loss_exterior_support"]) and
                            not any(loss.envelope[0] <= loss.edges[j] <= loss.envelope[1]
                                    for j in loss.switches)):
                        row["loss_join_status"] = "supported_bounded_flanks"
                    else:
                        mapping = None
                if mapping is not None:
                    for i, slot in enumerate(switches):
                        if slot and (not allowed[i] or not adjacent):
                            if adjacent:
                                fallbacks[i] = "conditional_retained_slot_mask_flanks"
                            elif allowed[i]:
                                fallbacks[i] = "conditional_retained_bounded_loss_flanks"
                            else:
                                fallbacks[i] = "conditional_retained_slot_mask_and_bounded_loss_flanks"
                            allowed[i] = slot
            if distal:
                # Use all transferred exclusions, including conservative whole-slot masks.
                mosaic_masks = [loss.envelope, *loss.inherited_masks(parents, masks)]
                allowed = loss.candidates(path, parents, mosaic_masks, masks, check_native=True)
                if not all(allowed):
                    allowed = [None] * len(switches)
            if any(allowed) and mapping is not None:
                path_genes = tuple(dict.fromkeys(path))
                path_hits = hits
                if set(path_genes) != set(genes):
                    path_hits, _ = _diagnostics(core, raw, offset, path_genes, parents, masks, observations)
                ranges = row["loss_join_ranges"]
                seam_limits = (ranges[0][0] - offset, ranges[-1][1] - offset)
                read_brackets, event_reasons = _loss_switches(
                    loss, s, core, mapping, parents, path_hits, mosaic_masks, allowed,
                    fallbacks, seam_limits, distal, panel_words.specific, new_call_veto, masks,
                    panel_observations)
                if not multiple and adjacent:
                    row["forward_loss_join"] = row["loss_join_ranges"][0][0]
            if multiple and mapping is not None:
                event_reasons = event_reasons or ["loss_or_missing_tile_at_switch"] * len(switches)
                for i, slot in enumerate(switches):
                    if slot and not allowed[i]:
                        event_reasons[i] = "uncertain_loss_projection"
        elif spos and deletion and len(missing) == len(t.missing_slots or ()):
            common_masks = [deletion, *((start, end) for _, start, end in missing)]
            switches = tuple(slot if slot and all(not a <= edges[slot - 1] <= b
                                                   for a, b in common_masks) else None
                             for slot in switches)
        else:
            switches = (None,) * len(switches)
    elif not core or strand == "conflict":
        reason = "unresolved_anchors_or_strand"
    else:
        if se and s.strand == direction and anchor == "structure":
            brackets, reason = refine(core, [parents[g] for g in path])
        if not brackets:
            first, last = parents[path[0]], parents[path[-1]]
            supported = _terminal_support(raw, core, offset, first, last)
            if supported and not _terminal_support(revcomp(raw), revcomp(core),
                                                    len(raw) - offset - len(core), first, last):
                read_brackets, reason = _read_brackets(core, path, parents, hits)
            else:
                reason = "weak_or_ambiguous_terminal_markers"
    events = []
    for i, slot in enumerate(switches):
        event = Event(read.read_id, i + 1, source, relation, path[i], path[i + 1], slot,
                      reason=event_reasons[i] if event_reasons else reason)
        if brackets:
            lo, hi = brackets[i]
            event.resolution = "bracket"
            event.coordinate_ref = name
            event.cut_lo, event.cut_hi = lo, hi
            event.coordinate_system = "normalized_design"
            event.strand = direction
            event.read_cut_lo, event.read_cut_hi = offset + lo, offset + hi
            event.left_design_bound, event.right_design_bound = lo, hi
            event.left_slot_x, event.right_slot_x = _slot_x(parents[name], lo), _slot_x(parents[name], hi)
            event.slot_first = bisect_right(edges, lo - 1)
            event.slot_last = bisect_right(edges, hi)
        elif read_brackets and isinstance(read_brackets[i], _CutSet):
            event.resolution = "cut_set"
            event.coordinate_system = "forward_read"
            event.coordinate_ref = read.read_id
            event.strand = direction
            event.read_cut_ranges = tuple((offset + lo, offset + hi)
                                          for lo, hi in read_brackets[i].ranges)
            event.nominal_read_cut_ranges = tuple((offset + lo, offset + hi)
                                                  for lo, hi in read_brackets[i].nominal)
            event.split_edit_gain = read_brackets[i].gain
            event.candidate_read_cut_ranges = event.read_cut_ranges
            event.position_source = "retained_alignment_minimizers"
        elif read_brackets and read_brackets[i] is not None:
            lo, hi, left, right = read_brackets[i]
            event.resolution = "bracket"
            event.coordinate_system = "forward_read"
            event.coordinate_ref = read.read_id
            event.strand = direction
            event.cut_lo = event.read_cut_lo = offset + lo
            event.cut_hi = event.read_cut_hi = offset + hi
            event.left_design_bound, event.right_design_bound = left, right
            p, q = parents[path[i]], parents[path[i + 1]]
            event.left_slot_x, event.right_slot_x = _slot_x(p, left), _slot_x(q, right)
            event.slot_first = bisect_right([a for a, _ in p.split_coords], left - 1)
            event.slot_last = bisect_right([a for a, _ in q.split_coords], right)
        elif slot is not None:
            event.resolution = "slot_candidate"
            event.slot_first, event.slot_last = slot - 1, slot
        events.append(event)
        if event.resolution == "bracket":
            event.read_cut_ranges = ((event.read_cut_lo, event.read_cut_hi),)
    return row, events


def _union_ranges(a, b):
    """Union of closed interbase components, preserving unsupported holes."""
    result = []
    for lo, hi in sorted((*a, *b)):
        if result and lo <= result[-1][1] + 1:
            result[-1] = (result[-1][0], max(result[-1][1], hi))
        else:
            result.append((lo, hi))
    return tuple(result)


def _fuse_marker(event, marker):
    structural, teacher = event.read_cut_ranges, marker.read_cut_ranges
    if structural and not any(a <= d and c <= b for a, b in structural for c, d in teacher):
        return replace(event, reason="discordant_localizations", resolution="unknown",
                       read_cut_ranges=(), cut_lo=None, cut_hi=None, read_cut_lo=None,
                       read_cut_hi=None, structure_read_cut_ranges=structural,
                       teacher_read_cut_ranges=teacher, range_provenance="discordant")
    primary = _union_ranges(structural, teacher)
    result = replace(marker, path_relation=event.path_relation,
                     structure_read_cut_ranges=structural, teacher_read_cut_ranges=teacher,
                     read_cut_ranges=primary, range_provenance="structure+teacher" if structural else "teacher")
    if primary != teacher:
        # The marker's native bounds describe only its own component.
        result.left_design_bound = result.right_design_bound = None
        result.left_slot_x = result.right_slot_x = result.slot_first = result.slot_last = None
        result.cut_lo = result.cut_hi = result.read_cut_lo = result.read_cut_hi = None
        result.resolution = "cut_set"
        if len(primary) == 1:
            result.resolution = "bracket"
            result.cut_lo = result.read_cut_lo = primary[0][0]
            result.cut_hi = result.read_cut_hi = primary[0][1]
    return result


def _junction(event, raw, parents, panel):
    ranges = event.read_cut_ranges
    if not ranges:
        return None, "unlocated"
    if len(ranges) != 1 or ranges[0][0] != ranges[0][1]:
        return None, "multiple_possible_cuts"
    cut = ranges[0][0]
    if not WORD <= cut <= len(raw) - WORD:
        return None, "insufficient_junction_flanks"
    # Each adjacent word must identify its donor, position and orientation.
    slots = []
    for gene, word, end in ((event.left_parent, raw[cut-WORD:cut], WORD),
                            (event.right_parent, raw[cut:cut+WORD], 0)):
        if (b"N" in word or panel.specific.get(word) != gene
                or raw.find(word) != raw.rfind(word)
                or any(revcomp(word) in p.full_seq for p in parents.values())):
            return None, "ambiguous_junction_flank"
        parent = parents[gene]
        bp = _parent_words(parent.full_seq)[word] + end
        slots.append(next((i for i, (a, _) in enumerate(parent.split_coords) if a == bp), None))
    j, other = slots
    if not j or j != other:
        return None, "flanks_do_not_map_to_same_junction"
    left, right = parents[event.left_parent], parents[event.right_parent]
    a, b = left.fragments[j-1:j+1]
    c, d = right.fragments[j-1:j+1]
    if a[-1] == c[-1] or b[0] == d[0]:
        return None, "movable_junction"
    # Across both neighboring alleles, every optimal homology path must
    # traverse the two edges together. A tied gap at either edge fails.
    x, y = _homologous_cuts(a + b, c + d)
    if np.any((x == len(a)) != (y == len(c))):
        return None, "ambiguous_junction_homology"
    return j + 1, "certified"


def _certify_read(raw, lo, hi, call, parents, panel, events, masks, loss=None, loss_joins=(),
                  *, families=False):
    """Condition exact local split tests on the complete supported raw path."""
    from edlib import align
    from .structure import _Fit, _core_cut_sites

    slots = call.switch_slots
    if (call.reason != "supported" or call.label not in LOCAL_POSITIVE
            or not slots or len(slots) != len(events) or len(call.parents) != len(slots) + 1
            or call.strand not in ("+", "-") or lo is None or hi is None
            or not 0 <= lo < hi <= len(raw)):
        return
    n = len(parents[call.parents[0]].fragments)
    if (any(j is None or not 2 <= j <= n for j in slots)
            or tuple(sorted(set(slots))) != slots):
        return
    if (call.label == "deletion_recombination") != (loss is not None):
        return
    template, edges = panel.mosaic(call.parents, slots)
    a, b = loss.gap if loss else (0, 0)
    retained = template[:a] + template[b:]
    core = raw[lo:hi]
    cuts = [edges[j - 1] for j in slots]
    run_edges = [0, *cuts, len(template)]
    proofs = []
    for i, (j, cut, event) in enumerate(zip(slots, cuts, events)):
        left, right = call.parents[i:i + 2]
        if ((left, right) != (event.left_parent, event.right_parent)
                or event.candidate_before_slot not in (None, j)
                or event.strand not in ("", call.strand)
                or event.reason in {"discordant_localizations", "opposing_retained_markers",
                                    "conflicting_read_markers", "loss_between_retained_flanks",
                                    "unseparated_retained_middle", "uncertain_loss_projection",
                                    "ambiguous_retained_cuts", "ambiguous_retained_switch_mapping"}
                or (event.split_edit_gain is not None and (event.split_edit_gain or
                    event.read_cut_ranges != event.nominal_read_cut_ranges))
                or event.reason.startswith(("competitive_", "poor_"))):
            event.observed_reason = "conflicting_path_evidence"
            continue
        legacy, _ = _junction(event, raw, parents, panel)
        if legacy is not None and legacy != j:
            event.observed_reason = "discordant_junction"
            continue
        width = WORD if legacy == j else 20
        p, q = parents[left], parents[right]
        x, y = p.split_coords[j - 1][0], q.split_coords[j - 1][0]
        first = last = 0
        movable = p.full_seq[x-1] == q.full_seq[y-1] or p.full_seq[x] == q.full_seq[y]
        if b"N" in p.full_seq[x-1:x+1] + q.full_seq[y-1:y+1] or (movable and not families):
            event.observed_reason = "movable_junction"
            continue
        if movable:
            first, last = equivalent_offsets(p.full_seq, x, q.full_seq, y)
            # An ambiguous base cannot delimit an equivalence tract.
            if any(u+first <= 0 or u+last >= len(seq) or
                   seq[u+first-1:u+last+1].strip(b"ACGT")
                   for seq, u in ((p.full_seq, x), (q.full_seq, y))):
                continue
        # At the nominated split each arm has one native panel placement.
        # Any cut farther right must include the first opposing base on the
        # left copy. Any cut farther left must include the last opposing
        # base on the right copy. This exhausts exact splits at arbitrary
        # donor endpoints, including a continuous copy of the whole word.
        lsize = panel.arm_size(left, x + first, True, width)
        rsize = panel.arm_size(right, y + last, False, width)
        if lsize is not None and rsize is not None:
            lsize -= first
            rsize += last
        if (lsize is None or rsize is None or cut - lsize < run_edges[i]
                or cut + rsize > run_edges[i + 2]):
            event.observed_reason = "ambiguous_donor_context"
            continue
        if (any(u <= x and x - lsize < v for u, v in masks.get(left, ()))
                or any(u < y + rsize and y <= v for u, v in masks.get(right, ()))
                or (loss and cut - lsize <= loss.envelope[1] and loss.envelope[0] <= cut + rsize)):
            event.observed_reason = "masked_junction_context"
            continue
        if movable and any(a <= u+last and u+first <= bnd
                           for gene, u in ((left, x), (right, y)) for a, bnd in masks.get(gene, ())):
            continue
        arm1, arm2 = p.full_seq[x-lsize:x], q.full_seq[y:y+rsize]
        word = arm1 + arm2
        start = raw.find(word)
        seam = word if movable else arm1[-width:] + arm2[:width]
        if (start < lo or start + len(word) > hi or word.strip(b"ACGT")
                or raw.find(seam) != raw.rfind(seam) or revcomp(seam) in raw
                or any(seam in seq for seq in panel.sequences)
                or raw.find(arm1) != raw.rfind(arm1) or raw.find(arm2) != raw.rfind(arm2)):
            event.observed_reason = "absent_or_repeated_read_context"
            continue
        if any(u <= start + len(word) and start <= v for u, v in loss_joins):
            event.observed_reason = "masked_junction_context"
            continue
        pos = start + lsize
        evidence = (event.read_cut_ranges, event.structure_read_cut_ranges,
                    event.teacher_read_cut_ranges, event.nominal_read_cut_ranges)
        if any(ranges and not all(any(u <= pos+d <= v for u, v in ranges)
                                  for d in range(first, last+1)) for ranges in evidence):
            event.observed_reason = "discordant_localizations"
            continue
        m = cut - (b - a if cut > b else 0)
        edits = call.residual_edits
        if edits is None:
            edits = align(core, retained)["editDistance"]
        # Anchor the whole exact crop on an optimal retained alignment. Also
        # require every optimal projection of the native cut to agree.
        before = align(core[:start-lo], retained[:m-lsize])["editDistance"]
        after = align(core[pos+rsize-lo:], retained[m+rsize:])["editDistance"]
        fit = _Fit(edits, edits, None, "")
        offsets = range(first, last + 1)
        if before + after != edits or any(
                _core_cut_sites(align, core, retained, fit, {m+d}, (0, len(retained)))
                != {pos-lo+d} for d in offsets):
            event.observed_reason = "ambiguous_read_projection"
            continue
        if movable:
            if any((k < i and other.read_cut_ranges[-1][1] >= start)
                   or (k > i and other.read_cut_ranges[0][0] <= start+len(word))
                   for k, other in enumerate(events) if other.read_cut_ranges):
                continue
            event.candidate_junction_ranges, event.candidate_interior_ranges = typed_ranges(
                (pos+d, native_location(p, x+d), native_location(q, y+d)) for d in offsets)
            if event.candidate_junction_ranges and event.candidate_interior_ranges:
                event.location_class = "junction_or_interior"
            event.candidate_read_cut_ranges = ((pos+first, pos+last),)
            event.position_source = "exact_mosaic_equivalence"
            proofs.append((event, start, pos + rsize))
            continue
        event.certified_read_cut = pos
        event.junction_before_slot = j
        event.junction_status = "certified"
        event.junction_method = "singleton_flanks" if legacy else "observed_native_arms"
        event.observed_reason = "unique_exact_split"
        proofs.append((event, start, pos + rsize))
    for (first, _, end), (second, start, _) in zip(proofs, proofs[1:]):
        if end > start:
            for event in (first, second):
                event.junction_before_slot = event.certified_read_cut = None
                event.junction_method = ""
                event.junction_status = event.observed_reason = "unseparated_junctions"
                event.clear_positions("unlocated")


def _official(row, events, call, teacher):
    if call.label == "unresolved":
        return "unknown", "structure_unresolved"
    # A negative single-split detector does not challenge the two-switch
    # model. The path and both event certificates are still checked below.
    if row["path_relation"] == "single_parent_vs_switch":
        if (teacher.chimeric or call.label not in LOCAL_POSITIVE or len(call.switch_slots) != 2
                or (teacher.best_gene and teacher.best_gene not in call.parents)):
            return "unknown", "discordant_callers"
    if row["strand_relation"] == "conflict" or row["path_relation"] in {
            "competing_ordered_paths", "competing_parent_sets",
            "different_single_parents"} or row["candidate_relation"] == "different_slots":
        return "unknown", "discordant_callers"
    if call.label in {"intact", "deletion_only"}:
        if events or teacher.chimeric:
            return "unknown", "conflicting_switch_evidence"
        if teacher.status == "internal_deletion" and call.label == "intact":
            return "unknown", "discordant_loss"
        return call.label, "single_parent"
    if (call.label not in LOCAL_POSITIVE or not events or len(events) != len(call.parents) - 1
            or len(events) != len(call.switch_slots)):
        return "unknown", "incomplete_path"
    for i, event in enumerate(events):
        if (event.left_parent, event.right_parent) != call.parents[i:i+2]:
            return "unknown", "discordant_event_path"
        if event.junction_before_slot is None:
            return "unknown", event.observed_reason or event.junction_status
        if any(slot is not None and slot != event.junction_before_slot
               for slot in (call.switch_slots[i], event.candidate_before_slot,
                            row["teacher_candidate_before_slot"] if len(events) == 1 else None)):
            return "unknown", "discordant_junction"
    return call.label, "all_junctions_certified"


def _location_disputed(row):
    return (row["strand_relation"] == "conflict" or row["candidate_relation"] == "different_slots"
            or row["path_relation"] in {"competing_ordered_paths", "competing_parent_sets"})


def _report_switches(row, events, call, teacher, raw, parents):
    state, basis = detection(call, teacher.chimeric)
    row.update(switch_detection=state, switch_basis=basis)
    start, stop = row["forward_core_start"], row["forward_core_end"]
    remaining = dict(enumerate(zip(call.parents, call.parents[1:]), 1)) if state == "detected" else {}
    for event in events:
        event.position_strand = row["evidence_strand"]
        event.counted = remaining.get(event.index) == (event.left_parent, event.right_parent)
        if event.counted:
            del remaining[event.index]
        if event.teacher_read_cut_ranges:
            event.marker_bound_ranges = event.teacher_read_cut_ranges
        elif call.reason != "within_fragment_switch" and event.resolution == "bracket":
            event.marker_bound_ranges = event.read_cut_ranges
        if not event.counted:
            event.clear_positions("diagnostic_only")
            continue
        retained = (event.position_source == "retained_alignment_minimizers"
                    and event.reason in {"independent_distal_switch", "conditional_retained_optimal_cuts"}
                    and event.strand == call.strand
                    and event.candidate_before_slot in (None, call.switch_slots[event.index-1]))
        if (_location_disputed(row) or event.reason == "discordant_localizations"
                or event.observed_reason in {"discordant_localizations", "unseparated_junctions"}
                or (event.position_source == "retained_alignment_minimizers" and not retained)
                or (event.observed_reason == "conflicting_path_evidence" and not retained)):
            event.clear_positions("conflicting_evidence")
            continue
        if event.certified_read_cut is not None:
            pos = event.certified_read_cut
            event.location_class = "junction_only"
            event.candidate_read_cut_ranges = event.candidate_junction_ranges = ((pos, pos),)
            event.candidate_interior_ranges = ()
            event.position_source = event.junction_method
            continue
        if event.position_source == "exact_mosaic_equivalence" or retained:
            continue
        event.clear_positions("marker_bracket_only" if event.marker_bound_ranges else "unlocated")
        if row["anchor_source"] != "structure" or start is None or stop is None:
            continue
        if teacher.missing_slots or len(call.parents) != 2:
            continue
        left, right = (parents[g] for g in call.parents)
        core = raw[start:stop]
        if call.reason == "within_fragment_switch":
            ranges = event.structure_read_cut_ranges
            edits, loss = call.residual_edits, call.deletion_bp
            source = "refined_alignment_minimizers"
        elif (call.label == "recombination_only" and call.reason == "supported"
              and event.marker_bound_ranges and call.residual_edits):
            # The markers support the ordered pair. Challenge the nominal
            # template with every anchored split, including disjoint minima.
            costs = (_prefix_profile(core, left.full_seq)
                     + _prefix_profile(core[::-1], right.full_seq[::-1])[::-1])
            edits, loss = int(costs.min()), 0
            if edits >= call.residual_edits:
                continue
            cuts = np.flatnonzero(costs == edits) + start
            ranges = _closed_ranges(cuts)
            source = "anchored_alignment_minimizers"
        else:
            continue
        if not ranges:
            continue
        if event.marker_bound_ranges and any(
                not any(a <= lo and hi <= b for a, b in event.marker_bound_ranges)
                for lo, hi in ranges):
            event.position_source = "conflicting_evidence"
            continue
        event.candidate_read_cut_ranges = ranges
        event.position_source = source
        if source == "anchored_alignment_minimizers" and not fixed_nominal_seam(core, left, right, call, event):
            continue
        junction, interior = split_candidate_types(core, ranges, start, left, right, edits, loss)
        event.candidate_junction_ranges, event.candidate_interior_ranges = junction, interior
        if interior:
            event.location_class = "junction_or_interior" if junction else "interior_only"
    if remaining:
        raise ValueError(f"Missing ordered structural events for {row['id']}")


def integrate(read, t, s, parents, footprints, teacher=None, panel_words=None):
    panel = panel_words or _PanelWords(parents)
    row, events = _localize(read, t, s, parents, footprints, teacher, panel)
    direction = row["evidence_strand"]
    raw = revcomp(read.sequence) if direction == "-" else read.sequence
    if s.reason == "within_fragment_switch" and len(events) == 1:
        event = events[0]
        event.structure_read_cut_ranges = event.read_cut_ranges
        event.range_provenance = "structure" if event.read_cut_ranges else ""
        if (teacher is not None and row["path_relation"] == "same_ordered_path"
                and row["strand_relation"] == "agree" and row["anchor_source"] == "structure"
                and not t.missing_slots):
            lo, hi = row["forward_core_start"], row["forward_core_end"]
            first, last = (parents[g] for g in s.parents)
            if (_terminal_support(raw, raw[lo:hi], lo, first, last)
                    and not _terminal_support(revcomp(raw), revcomp(raw[lo:hi]), len(raw)-hi, first, last)):
                independent, markers = _localize(read, t, StructureCall("unresolved", ""), parents,
                                                 footprints, teacher, panel)
                if (independent["anchor_source"] == "teacher" and independent["evidence_strand"] == direction
                        and len(markers) == 1 and markers[0].read_cut_ranges
                        and markers[0].coordinate_ref == read.read_id and markers[0].strand == direction
                        and (markers[0].left_parent, markers[0].right_parent) == s.parents):
                    events[0] = _fuse_marker(event, markers[0])
                    row["event_source"] = events[0].source
    for event in events:
        _, status = _junction(event, raw, parents, panel)
        event.junction_status = "uncertified" if status == "certified" else status
    if (s.label in LOCAL_POSITIVE and s.reason == "supported"
            and row["anchor_source"] == "structure" and direction == s.strand
            and not _location_disputed(row)):
        masks = {g: [footprints[g][j - 1] for j in t.missing_slots or ()]
                 for g in set(s.parents)}
        loss = _mosaic_loss(s, parents) if s.label == "deletion_recombination" else None
        if loss and row["loss_join_status"] in {"supported", "supported_bounded_flanks"}:
            for g in masks:
                span = loss.projected_envelope(parents[g], parents)
                masks[g].extend(loss.donor_loss_masks(parents[g], span))
        elif loss:
            loss = None
        _certify_read(raw, row["forward_core_start"], row["forward_core_end"], s,
                      parents, panel, events, masks, loss, row["loss_join_ranges"])
        if any(e.observed_reason == "movable_junction" for e in events):
            probes = [replace(e) for e in events]
            _certify_read(raw, row["forward_core_start"], row["forward_core_end"], s,
                          parents, panel, probes, masks, loss, row["loss_join_ranges"], families=True)
            for event, probe in zip(events, probes):
                if probe.candidate_read_cut_ranges:
                    event.candidate_read_cut_ranges = probe.candidate_read_cut_ranges
                    event.candidate_junction_ranges = probe.candidate_junction_ranges
                    event.candidate_interior_ranges = probe.candidate_interior_ranges
                    event.position_source = probe.position_source
                    event.location_class = probe.location_class
    row["class"], row["class_reason"] = _official(row, events, s, t)
    _report_switches(row, events, s, t, raw, parents)
    row.update(teacher_raw_class=t.status, structure_raw_class=s.label)
    return row, events


def _write(writer, row):
    writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (tuple, list))
                     else int(v) if isinstance(v, bool) else v for k, v in row.items()})


def run(args):
    engine = getattr(args, "engine", "legacy")
    if engine != "qc" and any(getattr(args, k, None) is not None
                              for k in ("qc_stage", "qc_profile", "sample_metadata")):
        raise ValueError("--qc-stage, --qc-profile and --sample-metadata require --engine qc")
    if engine in ("mosaic", "qc") and (engine == "qc" or not getattr(args, "qc_only", False)):
        from .mosaic_output import run as run_mosaic
        return run_mosaic(args)
    if getattr(args, "qc_only", False):
        raise ValueError("--qc-only requires --engine qc")
    if engine != "legacy":
        raise ValueError("Unknown breakpoint engine")
    if getattr(args, "calibration", None) is not None or getattr(args, "workers", 1) != 1:
        raise ValueError("--calibration and parallel --workers require --engine mosaic")
    out = args.out
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValueError("--out must be a new or empty directory")
    teacher, refs, footprints = load_panel(args.design, args.teacher_ref, args.teacher_fragments)
    caller = StructureCaller(refs)
    parents = {p.construct_id: p for p in refs.constructs}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".breakmap-") as tmp:
        stage = Path(tmp) / "products"
        stage.mkdir()
        panel_words = _PanelWords(parents)
        with (stage / "panel_slots.tsv").open("w", encoding="utf-8", newline="") as stream:
            panel = csv.DictWriter(stream, ("parent", "slot", "allele_group", "panel_unique_9mers"),
                                   delimiter="\t", lineterminator="\n")
            panel.writeheader()
            panel.writerows(panel_words.rows)
        (stage / "evidence_legend.txt").write_text(
            "Use reads.switch_detection for ancestry, events.location_class and "
            "candidate_read_cut_ranges for counted event locations, and summary.tsv for totals. "
            "Marker bounds are constraints. The legacy strict read label is class. Teacher/Professor calls, "
            "structure_label and their comparison describe raw detection. Historical HMM "
            "posteriors measure support for the HMM class. Event tracks include unknown reads.\n"
            "Panel band: reference / observed, in the listed donor order within each slot.\n"
            "Reference: panel_unique_9mers in panel_slots.tsv counts maximum nonoverlapping "
            "9-mers unique across the complete forward panel. A top rule and '=' identify a shared allele; "
            "look up other parents with the same allele_group. A numeric 0 can occur for a "
            "distinct allele.\n"
            "Observed: panel_slot_evidence in reads.tsv. Shade darkens at 1, 2 and 3 words. "
            "The number gives the full count. 0 = usable words but no panel-specific hit, "
            "× = no usable word, ? = unavailable. Hatch = masked donor bases.\n"
            "The main grid shows switch locations. Its lower bar spans possible deletion "
            "placements. Every integer s in loss_start_range gives a zero-based half-open "
            "gap [s,s+loss_length) on the pre-deletion forward mosaic. "
            "The F track shows closed oriented-read coordinates. Dotted join "
            "ranges include all alignment alternatives; check loss_join_status for external "
            "flank support. Each cut_set is one ordered event. Its read_cut_ranges "
            "contain only the separate supported components. A singleton is a tick. "
            "Sum hi-lo for width, or hi-lo+1 for the number of interbases. "
            "Dots below the grid count nominee-conditioned words. "
            "These counts and intervals have no probability scale.\n", encoding="utf-8")
        read_counts, event_counts = Counter(), Counter()
        ids = sqlite3.connect(Path(tmp) / "ids.sqlite")
        try:
            ids.execute("CREATE TABLE reads (id TEXT PRIMARY KEY) WITHOUT ROWID")
            with (stage / "reads.tsv").open("w", encoding="utf-8", newline="") as rf, (
                    stage / "events.tsv").open("w", encoding="utf-8", newline="") as ef:
                reads = csv.DictWriter(rf, READ_FIELDS, delimiter="\t", lineterminator="\n")
                events = csv.DictWriter(ef, Event.__dataclass_fields__, delimiter="\t", lineterminator="\n")
                reads.writeheader()
                events.writeheader()
                for read in iter_fastq(args.fastq):
                    try:
                        ids.execute("INSERT INTO reads VALUES (?)", (read.read_id,))
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(f"Duplicate FASTQ ID: {read.read_id}") from exc
                    t = teacher.classify(read.sequence.decode("ascii"))
                    s = caller.classify(read.sequence)
                    row, locations = integrate(read, t, s, parents, footprints, teacher, panel_words)
                    _write(reads, row)
                    read_counts[row["switch_detection"]] += 1
                    for event in locations:
                        _write(events, asdict(event))
                        if event.counted:
                            event_counts[event.location_class] += 1
            with (stage / "summary.tsv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
                writer.writerow(("unit", "category", "count", "denominator"))
                writer.writerows(summary_rows(read_counts, event_counts))
        finally:
            ids.close()
        if args.plot:
            from .breakmap_plot import plot_page
            plot_page(stage, stage / "fragments.svg", args.page, args.rows)
        if out.exists():
            out.rmdir()  # Only succeeds for an empty directory, including at publication time.
        stage.rename(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastq", required=True)
    parser.add_argument("--design", required=True)
    parser.add_argument("--teacher-ref", required=True)
    parser.add_argument("--teacher-fragments", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", choices=("legacy", "mosaic", "qc"), default="legacy")
    parser.add_argument("--qc-profile", type=Path, help="single-parent control profile")
    parser.add_argument("--qc-stage", choices=("audit", "endpoint", "weighted", "robust", "chain"),
                        help="QC stage (default robust)")
    parser.add_argument("--sample-metadata", action="append", metavar="KEY=LABEL",
                        help="record a supplied sample label in QC provenance (repeatable)")
    parser.add_argument("--qc-only", action="store_true", help="write QC tables and provenance only")
    parser.add_argument("--calibration", type=Path, help="mosaic calibration JSON")
    parser.add_argument("--workers", type=int, default=1, help="mosaic worker processes")
    parser.add_argument("--plot", action="store_true", help="write fragments.svg")
    parser.add_argument("--page", type=int, default=1, help="1-based plot page")
    parser.add_argument("--rows", type=int, default=20, help="reads per plot page")
    args = parser.parse_args(argv)
    if args.page < 1 or args.rows < 1 or (not args.plot and (args.page != 1 or args.rows != 20)):
        parser.error("--page and --rows must be positive and require --plot")
    try:
        run(args)
    except (ValueError, ImportError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
