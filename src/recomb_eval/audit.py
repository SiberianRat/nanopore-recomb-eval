"""Sequence, alignment and error-calibration primitives."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import itertools
import math
import re
from typing import TYPE_CHECKING

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.Seq import Seq

if TYPE_CHECKING:
    from .io_preprocess import FastqRead

STRUCTURES = ("full_length_oriented", "truncated_short", "concatemer_or_long", "unoriented_other")
Q_CUTS = (10, 15, 20, 25, 30)
KMER_LENGTH = 11
BASES = b"ACGT"
COMPLEMENT = bytes.maketrans(b"ACGTRYSWKMBDHVN", b"TGCAYRSWMKVHDBN")
BASE_CODE = np.full(256, 4, dtype=np.uint8)
BASE_CODE[list(BASES)] = np.arange(4)
KMER_CODE = BASE_CODE.tobytes()
QS_FIELD = re.compile(rb"(?:^|\s)qs:f:([^\s]+)")


def _phred_vote_weights():
    # Index by the FASTQ byte (Phred+33). Cap at Q40 so extreme qualities
    # carry at most the weight of a 1-in-10,000 error probability.
    q = np.clip(np.arange(256) - 33, 0, 40)
    odds = 3 * np.expm1(q * (math.log(10) / 10))  # 3 * (1-e) / e
    # Clip uninformative calls to zero. Fixed-point log odds make chunk sums exact.
    return np.rint(1_000_000 * np.log(np.maximum(1, odds))).astype(np.int64)


_PHRED_VOTE_WEIGHTS = _phred_vote_weights()


@dataclass(frozen=True)
class Motif:
    """Use disjoint exact seeds to find all bounded-substitution hits."""

    pattern: bytes
    mismatches: int
    seeds: tuple = field(init=False, repr=False)

    def __post_init__(self):
        parts = self.mismatches + 1
        edges = [i * len(self.pattern) // parts for i in range(parts + 1)]
        object.__setattr__(self, "seeds", tuple(
            (start, self.pattern[start:stop]) for start, stop in zip(edges, edges[1:])
        ))

    def hits(self, sequence, start=0, stop=None, include_near_exact=False):
        stop = len(sequence) if stop is None else min(stop, len(sequence))
        length = len(self.pattern)
        if stop - start < length:
            return []
        hits = {}
        location = sequence.find(self.pattern, start, stop)
        while location >= 0:
            hits[location] = 0
            location = sequence.find(self.pattern, location + 1, stop)
        if self.mismatches and (include_near_exact or not hits):
            checked = set(hits)
            for offset, seed in self.seeds:
                seed_stop = stop - length + offset + len(seed)
                location = sequence.find(seed, start + offset, seed_stop)
                while location >= 0:
                    candidate = location - offset
                    if candidate not in checked:
                        checked.add(candidate)
                        section = sequence[candidate:candidate + length]
                        distance = sum(a != b for a, b in zip(section, self.pattern))
                        if distance <= self.mismatches:
                            hits[candidate] = distance
                    location = sequence.find(seed, location + 1, seed_stop)
        return [(position, position + length, mismatches) for position, mismatches in hits.items()]


def best_hit(motifs, sequence, start=0, stop=None, prefer_last=False):
    return min(
        (hit for motif in motifs for hit in motif.hits(sequence, start, stop)),
        key=lambda hit: (hit[2], hit[0] if not prefer_last else -hit[0], hit[0] - hit[1]),
        default=None,
    )


def mean_q(header, quality):
    match = QS_FIELD.search(header)
    if match:
        try:
            q = float(match[1])
        except ValueError:
            q = math.nan
        if math.isfinite(q):
            return q, False
    return sum(quality) / len(quality) - 33, True


def sorted_counts(counts):
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


ALIGNER = None


EDIT_ALIGNER = None


def global_aligner():
    global ALIGNER
    if ALIGNER is None:
        ALIGNER = PairwiseAligner(mode="global", match_score=2, mismatch_score=-3,
                                  open_gap_score=-5, extend_gap_score=-2)
    return ALIGNER


def edit_distance(left, right):
    """Levenshtein distance with unit-cost substitutions and gap bases."""
    global EDIT_ALIGNER
    if left == right:
        return 0
    if not left or not right:
        return max(len(left), len(right))
    if EDIT_ALIGNER is None:
        EDIT_ALIGNER = PairwiseAligner(mode="global", match_score=0, mismatch_score=-1,
                                       open_gap_score=-1, extend_gap_score=-1)
    return int(-EDIT_ALIGNER.score(left, right))


def translate(sequence):
    return str(Seq(sequence[:len(sequence) // 3 * 3]).translate())


@dataclass(frozen=True)
class ReadAlignment:
    read: FastqRead
    blocks: tuple
    insertions: tuple
    deletions: tuple


def align_read(reference, read):
    if reference == read.sequence:
        return ReadAlignment(read, ((0, len(reference), 0, len(reference)),), (), ())
    aln = global_aligner().align(reference, read.sequence)[0]
    ref_blocks, qry_blocks = aln.aligned
    blocks = tuple((int(a), int(b), int(c), int(d))
                   for (a, b), (c, d) in zip(ref_blocks, qry_blocks))
    # Paired blocks omit gaps. Read the path for the placement of each gap,
    # including at the ends or when different gap types occur back to back.
    ref_path, qry_path = aln.coordinates.tolist()
    insertions, deletions = [], []
    for a, b, c, d in zip(ref_path, ref_path[1:], qry_path, qry_path[1:]):
        if a == b and c < d:
            insertions.append((a, c, d))
        elif c == d and a < b:
            deletions.append((a, b))
    return ReadAlignment(read, blocks, tuple(insertions), tuple(deletions))


def chunks(items, size=64):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def base_codes(sequence):
    return BASE_CODE[np.frombuffer(sequence, dtype=np.uint8)]


def empty_counts(length):
    # A C G T ambiguous deletion, plus inserted bases and insertion-bearing reads.
    return np.zeros((length, 6), dtype=np.int64), np.zeros((length + 1, 2), dtype=np.int64)


def count_alignment(aligned, counts, insertions):
    codes = base_codes(aligned.read.sequence)
    for a, b, c, d in aligned.blocks:
        counts[np.arange(a, b), codes[c:d]] += 1
    for a, b in aligned.deletions:
        counts[a:b, 5] += 1
    for boundary, c, d in aligned.insertions:
        insertions[boundary, 0] += d - c
        insertions[boundary, 1] += 1


def _vote_chunk(task, with_quality=True):
    seed, reads = task
    counts, insertion_counts = empty_counts(len(seed))
    # The fifth column absorbs ambiguous observations and is excluded from calling.
    scores = np.zeros((len(seed), 5), dtype=np.int64) if with_quality else None
    positions = np.arange(len(seed))
    insertion_votes = defaultdict(Counter)
    for read in reads:
        aligned = align_read(seed, read)
        count_alignment(aligned, counts, insertion_counts)
        if scores is not None:
            codes = base_codes(read.sequence)
            weights = _PHRED_VOTE_WEIGHTS[np.frombuffer(read.quality, dtype=np.uint8)]
            for a, b, c, d in aligned.blocks:
                scores[positions[a:b], codes[c:d]] += weights[c:d]
        for boundary, c, d in aligned.insertions:
            insertion_votes[boundary][read.sequence[c:d]] += 1
    return counts, scores, dict(insertion_votes)


def vote_chunk(task):
    counts, _, inserts = _vote_chunk(task, with_quality=False)
    return counts, inserts


def insertion_consensus(votes):
    lengths = Counter()
    for sequence, n in votes.items():
        lengths[len(sequence)] += n
    length = sorted_counts(lengths)[0][0]
    columns = [Counter() for _ in range(length)]
    for sequence, n in votes.items():
        if len(sequence) == length:
            for column, base in zip(columns, sequence):
                if base in BASES:
                    column[base] += n
    return bytes(sorted_counts(column)[0][0] if column else ord("N") for column in columns)


def consensus(pool, reads):
    lengths = Counter(len(read.sequence) for read in reads)
    mode = sorted_counts(lengths)[0][0]
    ranked = sorted(reads, key=lambda read: (-read.q, abs(len(read.sequence) - mode), read.sequence))
    seed = next(read.sequence for read in ranked if len(read.sequence) == mode)
    candidates = ranked
    counts, _ = empty_counts(len(seed))
    scores = np.zeros((len(seed), 4), dtype=np.int64)
    votes = defaultdict(Counter)
    for bases, weights, inserts in pool.imap(_vote_chunk, ((seed, batch) for batch in chunks(candidates))):
        counts += bases
        scores += weights[:, :4]
        for boundary, choices in inserts.items():
            votes[boundary].update(choices)
    # With no positive canonical evidence, use the original majority and tie rules.
    unweighted = ~scores.any(axis=1)
    scores[unweighted] = counts[unweighted, :4]
    reference = bytearray()
    for position in range(len(seed) + 1):
        if sum(votes[position].values()) * 2 > len(candidates):
            reference.extend(insertion_consensus(votes[position]))
        if position == len(seed) or counts[position, 5] * 2 > len(candidates):
            continue
        canonical = scores[position]
        best = max(canonical)
        if not best:
            reference.append(seed[position])
        else:
            choices = [base for base, count in zip(BASES, canonical) if count == best]
            reference.append(seed[position] if seed[position] in choices else choices[0])
    return bytes(reference), mode, len(candidates)


def canonical_kmers(sequence):
    """Encode distinct canonical 11-mers, skipping windows with ambiguous bases."""
    mask = (1 << (2 * KMER_LENGTH)) - 1
    shift = 2 * (KMER_LENGTH - 1)
    forward = reverse = length = 0
    result = set()
    for code in sequence.translate(KMER_CODE):
        if code == 4:
            forward = reverse = length = 0
            continue
        forward = ((forward << 2) | code) & mask
        reverse = (reverse >> 2) | ((3 - code) << shift)
        length += 1
        if length >= KMER_LENGTH:
            result.add(min(forward, reverse))
    return result


def kmer_edit_bound(left, right, left_size, right_size, shared):
    # An edit can remove or introduce at most KMER_LENGTH distinct words.
    lost = max(left_size, right_size) - shared
    return max(abs(len(left) - len(right)), (lost + KMER_LENGTH - 1) // KMER_LENGTH)


def cumulative_alignment_edits(reference, read):
    """Attribute aligned edits to query positions for scoring every split."""
    aligned = align_read(reference, read)
    costs = np.ones(len(read.sequence), dtype=np.int32)  # unpaired query bases are inserted
    ref_bases, query_bases = map(base_codes, (reference, read.sequence))
    for a, b, c, d in aligned.blocks:
        costs[c:d] = ref_bases[a:b] != query_bases[c:d]
    if aligned.deletions:
        mapping = query_mapping(aligned, len(reference))
        paired_positions = np.flatnonzero(mapping >= 0)
        for a, b in aligned.deletions:
            index = paired_positions.searchsorted(b)
            position = mapping[paired_positions[index]] if index < len(paired_positions) else len(costs) - 1
            costs[position] += b - a
    return np.append(0, np.cumsum(costs))


def locate_breakpoint(left, right, read):
    # Fit a one-switch model, taking the left parent's prefix alignment and
    # the right parent's suffix alignment at each interior query coordinate.
    left_edits = cumulative_alignment_edits(left, read)
    right_edits = cumulative_alignment_edits(right, read)
    scores = (left_edits + right_edits[-1] - right_edits)[1:-1]
    # The midpoint of the optimal coordinates handles identical parental DNA.
    best = np.flatnonzero(scores == scores.min()) + 1
    center = (int(best[0]) + int(best[-1])) / 2
    return int(best[np.argmin(np.abs(best - center))])


def homopolymer_positions(reference):
    context = np.zeros(len(reference), dtype=bool)
    index = 0
    for _, run in itertools.groupby(reference):
        length = sum(1 for _ in run)
        if length >= 3:
            context[max(0, index - 1):index + length + 1] = True
        index += length
    return context


def error_bin(errors):
    return errors if errors <= 3 else 4 if errors <= 5 else 5 if errors <= 10 else 6


def error_counts(mask, hp, paired, mismatch, deleted, inserted):
    sub = int(np.count_nonzero(mask & mismatch))
    ins = int(inserted[mask].sum())
    deletion = int(np.count_nonzero(mask & deleted))
    homopolymer = mask & hp
    hp_indels = int(inserted[homopolymer].sum() + np.count_nonzero(homopolymer & deleted))
    return Counter(
        reads=1, opportunities=int(np.count_nonzero(mask & (paired | deleted))),
        substitutions=sub, inserted_bases=ins, deleted_bases=deletion, homopolymer_indels=hp_indels,
        non_homopolymer_indels=ins + deletion - hp_indels,
        homopolymer_opportunities=int(np.count_nonzero(homopolymer & (paired | deleted))),
        non_homopolymer_opportunities=int(np.count_nonzero(mask & ~hp & (paired | deleted))),
        **{f"read_errors_{error_bin(sub + ins + deletion)}": 1},
    )


def quality_calibration(qual, query_map, mask, paired, mismatch, deleted, inserted):
    # Every canonical aligned base supplies one Q observation. Indels lack an
    # aligned reference/query pair, so associate them with the nearest such
    # observation in reference coordinates (right neighbour wins a tie).
    positions = np.flatnonzero(mask & paired)
    indel_positions = np.flatnonzero(mask & (deleted | (inserted > 0)))
    if not positions.size:
        return np.zeros((6, 5), dtype=np.int64)
    scores = np.frombuffer(qual, dtype=np.uint8)[query_map[positions]].astype(np.int16) - 33
    bins = np.searchsorted(Q_CUTS, scores, side="right")
    substitutions = mismatch[positions]
    indel_observations = np.zeros(len(positions), dtype=np.int64)
    for index, cut in zip(indel_positions, np.searchsorted(positions, indel_positions)):
        left, right = max(0, cut - 1), min(len(positions) - 1, cut)
        nearest = left if abs(positions[left] - index) < abs(positions[right] - index) else right
        indel_observations[nearest] += int(deleted[index]) + inserted[index]
    any_error = substitutions | (indel_observations > 0)
    return np.column_stack([
        np.bincount(bins, minlength=6),
        np.bincount(bins, weights=scores, minlength=6),
        np.bincount(bins, weights=substitutions, minlength=6),
        np.bincount(bins, weights=any_error, minlength=6),
        np.bincount(bins, weights=indel_observations, minlength=6),
    ]).astype(np.int64)


def query_mapping(aligned, length):
    mapping = np.full(length, -1, dtype=np.int32)
    for a, b, c, d in aligned.blocks:
        mapping[a:b] = np.arange(c, d)
    return mapping
