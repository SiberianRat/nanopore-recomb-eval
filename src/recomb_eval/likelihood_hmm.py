"""Per-slot emission statistics and batched log-space forward/backward inference."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math
from multiprocessing import Pool

import numpy as np
from Bio.Align import PairwiseAligner

from . import audit

locate_breakpoint = audit.locate_breakpoint
lse = np.logaddexp.reduce


def kmers(seq, k=11):
    return {s[i:i + k] for s in seq.split(b"N") for i in range(len(s) - k + 1)}


class WordIndex:
    def __init__(self, sequences, k=11):
        self.postings = defaultdict(list)
        self.sizes = []
        for i, seq in enumerate(sequences):
            words = kmers(seq, k)
            self.sizes.append(len(words))
            for word in words:
                self.postings[word].append(i)

    def score(self, words):
        counts = Counter(i for w in words for i in self.postings.get(w, ()))
        scores = np.zeros(len(self.sizes), dtype=int)
        for i, n in counts.items():
            scores[i] = n
        return scores


def top(scores, n):
    return np.argsort(-scores, kind="stable")[:n]


@lru_cache(maxsize=2048)
def hp_context(seq):
    return audit.homopolymer_positions(seq)


@lru_cache(maxsize=1)
def slot_aligner():
    # Query overhangs are free. Missing reference bases are penalized.
    aligner = PairwiseAligner(mode="global", match_score=2, mismatch_score=-3,
                              open_gap_score=-5, extend_gap_score=-2)
    if hasattr(type(aligner), "end_insertion_score"):
        aligner.end_insertion_score = 0
        aligner.end_deletion_score = -5
    else:
        aligner.target_end_gap_score = 0
        aligner.query_end_gap_score = -5
    return aligner


def alignment_features(ref, seq, qbins, semi_global=False):
    # Sufficient statistics allow recalibration without repeating alignments.
    matches = np.zeros(6, dtype=int)
    subs = np.zeros(6, dtype=int)
    opens = [0, 0]
    extends = 0
    if seq == ref:
        matches = np.bincount(qbins, minlength=6)
    elif not seq:
        opens[int(any(hp_context(ref)))] = 1
        extends = len(ref) - 1
    else:
        aligner = slot_aligner() if semi_global else audit.global_aligner()
        x, y = aligner.align(ref, seq)[0].coordinates.tolist()
        rb, qb = np.frombuffer(ref, np.uint8), np.frombuffer(seq, np.uint8)
        hp = hp_context(ref)
        for a, b, c, d in zip(x, x[1:], y, y[1:]):
            if semi_global and a == b and a in (0, len(ref)):
                continue
            if a < b and c < d:
                equal = (rb[a:b] == qb[c:d]) & (qb[c:d] != ord("N"))
                bins = qbins[c:d]
                matches += np.bincount(bins[equal], minlength=6)
                subs += np.bincount(bins[~equal], minlength=6)
            else:
                context = hp[min(a, len(ref) - 1)] if a == b else hp[a:b].any()
                opens[int(context)] += 1
                extends += max(b - a, d - c) - 1
    return np.r_[matches, subs, opens, extends, 0, 0]


def weights(model):
    rate = np.clip(model.total_error_rate, 1e-5, 0.45)
    return np.r_[
        np.log1p(-np.clip(model.q_bin_emp_total, 1e-5, 0.45)),
        np.log(np.clip(model.q_bin_emp_sub, 1e-5, 0.45) / 3),
        np.log(
            np.clip([model.non_homopolymer_indel_rate, model.homopolymer_indel_rate], 1e-4, 0.3)
        ),
        math.log(0.25),
        np.log1p(-rate),
        np.log(rate / 3),
    ]


@dataclass
class Evidence:
    active: tuple
    features: np.ndarray  # unique evaluated (slot, fragment) x coefficient
    lookup: np.ndarray  # slot x active state -> feature row
    length: int

    def emissions(self, model):
        scores = (self.features @ weights(model))[self.lookup]
        p = np.clip(model.total_error_rate, 1e-5, 0.45)
        null = self.length * (0.85 * np.log1p(-p) + 0.15 * np.log(p / 3))
        return scores, null


class CandidateIndex:
    def __init__(self, refs):
        self.refs = refs
        slots = refs.slot_unique_fragments
        self.short_mode = np.median([len(f.seq) for slot in slots for f in slot]) < 80
        self.active = tuple(range(len(refs.constructs)))
        self.n_features = sum(map(len, slots))
        offsets = np.cumsum([0, *(len(slot) for slot in slots[:-1])])
        self.lookup = refs.construct_slot_frag_idx.T + offsets[:, None]
        self.lookup.setflags(write=False)

    def _features(self, read):
        seq = read.sequence
        qbins = np.searchsorted(
            [43, 48, 53, 58, 63], np.frombuffer(read.quality, np.uint8), side="right"
        )
        features = np.empty((self.n_features, 17), dtype=np.int32)
        row = 0
        for (a, b), fragments in zip(self.refs.split_coords_norm, self.refs.slot_unique_fragments):
            start, end = round(a * len(seq)), round(b * len(seq))
            if self.short_mode:
                start, end = max(0, start - 15), min(len(seq), end + 15)
            part, qs = seq[start:end], qbins[start:end]
            for fragment in fragments:
                features[row] = alignment_features(fragment.seq, part, qs, semi_global=self.short_mode)
                row += 1
        # Count ranges vary with slot length. Cache the smallest lossless integer type.
        return features.astype(np.min_scalar_type(int(features.max())), copy=False)

    def evaluate(self, read):
        return Evidence(self.active, self._features(read), self.lookup, len(read.sequence))


def _init_worker(refs):
    global _index
    _index = CandidateIndex(refs)


def _evaluate(read):
    return _index._features(read), len(read.sequence)


def cache_evidence(reads, refs, workers=1):
    index = CandidateIndex(refs)
    if workers > 1 and len(reads) >= 32:
        with Pool(workers, initializer=_init_worker, initargs=(refs,)) as pool:
            return [
                Evidence(index.active, features, index.lookup, length)
                for features, length in pool.imap(_evaluate, reads, chunksize=16)
            ]
    return [index.evaluate(r) for r in reads]


def transitions(prior, rho):
    n = len(prior)
    if n == 1:
        return np.zeros((len(rho), 1, 1))
    jump = np.broadcast_to(prior, (n, n)).copy()
    np.fill_diagonal(jump, 0)
    jump /= jump.sum(axis=1, keepdims=True)
    result = []
    for r in rho:
        t = r * jump
        np.fill_diagonal(t, 1 - r)
        result.append(np.log(t))
    return np.array(result).reshape(-1, n, n)


def _exclude_self(values):
    """Log-sum of all other columns, including when a column dominates."""
    left = np.full_like(values, -np.inf)
    right = left.copy()
    left[:, 1:] = np.logaddexp.accumulate(values[:, :-1], axis=1)
    right[:, :-1] = np.logaddexp.accumulate(values[:, 1:][:, ::-1], axis=1)[:, ::-1]
    return np.logaddexp(left, right)


def _jump_terms(prior, trans=None, *, rho=None):
    stays = [t[0, 0] for t in trans] if rho is None else np.log(1 - np.asarray(rho))
    if len(prior) == 1:
        return [(0.0, np.array([-np.inf]), np.zeros(1)) for _ in stays]
    log_target = np.log(prior)
    normalization = -np.log1p(-prior)
    return [(stay, np.log(-np.expm1(stay)) + log_target, normalization) for stay in stays]


def valid_log_priors(ids, prior, trans, *, terms=None):
    # Integrate every hidden path producing each catalogued fragment tuple.
    # Duplicate designs share that tuple's mass in proportion to their priors.
    if terms is None:
        terms = _jump_terms(prior, trans)
    patterns, inv = np.unique(ids, axis=0, return_inverse=True)
    masses = np.where(patterns[:, 0, None] == ids[:, 0], np.log(prior), -np.inf)
    for m, (stay, target, source) in enumerate(terms, 1):
        masses = np.logaddexp(masses + stay, _exclude_self(masses + source) + target)
        masses = np.where(patterns[:, m, None] == ids[:, m], masses, -np.inf)
    sums = np.bincount(inv, weights=prior)
    return lse(masses, axis=1)[inv] + np.log(prior / sums[inv])


def forward_backward(
    emit, null, prior, trans, valid_prior, null_prior, pair_counts=False, *, terms=None
):
    """Batched arrays have shape (reads, slots, active constructs)."""
    batch, m, n = emit.shape
    alpha = np.empty_like(emit)
    alpha[:, 0] = np.log(prior) + emit[:, 0]
    if terms is None:
        terms = _jump_terms(prior, trans)
    jump_in = np.empty_like(emit)
    for j, (stay, target, source) in enumerate(terms, 1):
        jump_in[:, j] = _exclude_self(alpha[:, j - 1] + source) + target
        alpha[:, j] = np.logaddexp(alpha[:, j - 1] + stay, jump_in[:, j]) + emit[:, j]
    all_ll = lse(alpha[:, -1], axis=1)
    total_emit = emit.sum(axis=1)
    valid = total_emit + valid_prior
    valid_ll = lse(valid, axis=1)
    single = total_emit.max(axis=1)
    delta = np.maximum(0.0, emit.max(axis=2).sum(axis=1) - single)
    delta[delta < 1e-10] = 0.0
    guard = delta < 1.0
    log_valid_frac = np.minimum(0.0, valid_ll - all_ll)
    log_valid_frac[guard] = 0
    null_ll = np.log(null_prior) + null
    parent_ll = np.log1p(-null_prior) + all_ll
    norm = np.logaddexp(null_ll, parent_ll)
    nondef = np.exp(parent_ll - norm)
    correct = nondef * np.exp(log_valid_frac)
    chimera = nondef * (-np.expm1(log_valid_frac))
    probs = np.column_stack([correct, chimera, np.exp(null_ll - norm)])
    assigned = np.exp(valid - valid_ll[:, None])
    occupancy = np.zeros((batch, n))
    jumps = np.zeros((batch, m - 1))
    matrices = []
    beta = np.zeros((batch, n))
    for j in range(m - 1, -1, -1):
        occupancy += np.exp(alpha[:, j] + beta - all_ll[:, None])
        if j:
            future = emit[:, j] + beta
            jumps[:, j - 1] = np.exp(jump_in[:, j] + future - all_ll[:, None]).sum(axis=1)
            if pair_counts:
                step = trans[j - 1] + future[:, None, :]
                joint = np.exp(alpha[:, j - 1, :, None] + step - all_ll[:, None, None])
                diag = np.arange(n)
                joint[:, diag, diag] = 0
                matrices.append(np.einsum("bij,b->ij", joint, nondef))
            stay, target, source = terms[j - 1]
            beta = np.logaddexp(stay + future, source + _exclude_self(target + future))
    return probs, assigned, occupancy, jumps, delta, matrices[::-1]
