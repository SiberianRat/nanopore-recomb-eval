"""Independent, end-anchored structural calls on individual manifest-panel reads."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import astuple, dataclass
from functools import cached_property, lru_cache
import gzip
from itertools import accumulate, islice, product
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

from .io_preprocess import fastq_files, iter_fastq, revcomp
from .reference import ReferenceSet, load_design_manifest


WORD = 9
MIN_LOSS = 20
MIN_GAP_FIT = 10
FLANK = 12
SWITCH_GAIN = 5
GAP_COST = 3
CIGAR = re.compile(r"(\d+)([=XID])")


@dataclass(frozen=True)
class StructureCall:
    label: str
    reason: str
    strand: str = ""
    core_start: int | None = None
    core_end: int | None = None
    parents: tuple[str, ...] = ()
    switch_slot: int | None = None
    deletion_bp: int | None = None
    deletion_start: int | None = None
    deletion_end: int | None = None
    residual_edits: int | None = None
    fit_score: int | None = None
    single_score: int | None = None
    single_residual_edits: int | None = None
    single_search_limit: int | None = None
    left_specific_words: int | None = None
    right_specific_words: int | None = None
    switch_slots: tuple[int | None, ...] = ()
    distinct_parent_count: int | None = None
    segment_specific_words: tuple[int, ...] = ()
    one_switch_score: int | None = None
    one_switch_residual_edits: int | None = None
    one_switch_search_limit: int | None = None
    # Inclusive interbases in the forward-oriented core. Empty means unavailable.
    switch_core_range: tuple[int, ...] = ()
    switch_core_ranges: tuple[tuple[int, int], ...] = ()


class _Ends:
    """Two edits leave at least one of three disjoint anchor seeds unchanged."""

    def __init__(self, sequences, align):
        self.align = align
        length = min(27, min(map(len, sequences)) // 2)
        if length < FLANK:
            raise ValueError("Each design core must contain at least 24 bases")
        self.word = length // 3
        index = defaultdict(set)
        for seq in sequences:
            for strand, ends in (("+", (seq[:length], seq[-length:])),
                                 ("-", (revcomp(seq[-length:]), revcomp(seq[:length])))):
                for side, anchor in enumerate(ends):
                    for offset in range(0, 3 * self.word, self.word):
                        index[anchor[offset:offset + self.word]].add((strand, side, anchor, offset))
        self.index = dict(index)

    def locate(self, seq):
        proposals = set()
        for i in range(len(seq) - self.word + 1):
            for strand, side, anchor, offset in self.index.get(seq[i:i + self.word], ()):
                proposals.add((strand, side, anchor, i - offset))
        hits = defaultdict(list)
        for strand, side, anchor, start in proposals:
            lo = max(0, start - 2)
            hi = min(len(seq), start + len(anchor) + 2)
            if seq.startswith(anchor, max(0, start)) and start >= 0:
                hits[strand, side].append((0, start if side == 0 else start + len(anchor)))
                continue
            fit = self.align(anchor, seq[lo:hi], mode="HW", task="locations", k=2)
            if fit["editDistance"] >= 0:
                for a, b in fit["locations"]:
                    hits[strand, side].append((fit["editDistance"], lo + (a if side == 0 else b + 1)))
        bounds = {}
        for key, choices in hits.items():
            sites = [pos for _, pos in choices]
            if max(sites) - min(sites) > 5:
                return None, "repeated_end"
            bounds[key] = min(choices)[1]
        oriented = [(s, bounds[s, 0], bounds[s, 1]) for s in ("+", "-")
                    if (s, 0) in bounds and (s, 1) in bounds and bounds[s, 1] - bounds[s, 0] >= 2 * FLANK]
        if len(oriented) != 1 or len(bounds) != 2:
            return None, "unsupported_or_ambiguous_ends"
        return oriented[0], ""


@dataclass(frozen=True)
class _Fit:
    score: int
    edits: int
    gap: tuple[int, int] | None
    cigar: str

    @property
    def structural_loss(self):
        return self.gap is not None and self.gap[1] - self.gap[0] >= MIN_LOSS


def _gap_fit(align, core, template, budget):
    """Search read splits. Prefix/suffix semi-global costs are monotone in length."""
    reverse_core, reverse_template = core[::-1], template[::-1]
    n = len(core)

    def end(query, target, size):
        fit = align(query[:size], target[:size + budget], mode="SHW", k=budget)
        cost = fit["editDistance"]
        if cost < 0:
            return budget + 1, 0
        return cost, fit["locations"][0][1] + 1

    left = lru_cache(None)(lambda j: end(core, template, j))
    right = lru_cache(None)(lambda j: end(reverse_core, reverse_template, n - j))
    best = None
    stack = [(FLANK, n - FLANK)]
    while stack:
        lo, hi = stack.pop()
        if lo > hi or left(lo)[0] + right(hi)[0] > budget:
            continue
        mid = (lo + hi) // 2
        lcost, start = left(mid)
        rcost, tail = right(mid)
        stop = len(template) - tail
        cost = lcost + rcost
        # Fit borderline losses too. Constraining the optimizer to >=20 can
        # turn a true 19-base loss into a 20-base loss plus a fictitious insertion.
        if cost <= budget and stop - start >= MIN_GAP_FIT and min(start, tail) >= FLANK:
            best = start, stop
            budget_bound = cost - 1
            if budget_bound < 0:
                break
            # Cached distances were calculated with the original, wider cutoff.
            budget = budget_bound
        children = [(lo, mid - 1), (mid + 1, hi)]
        if lcost > rcost:
            children.reverse()
        stack.extend(children)
    return best


def _fit(align, core, template, limit):
    delta = len(template) - len(core)
    ordinary = None
    if abs(delta) <= limit:
        raw = align(core, template, task="path", k=limit)
        if raw["editDistance"] >= 0:
            ordinary = _Fit(raw["editDistance"], raw["editDistance"], None, raw["cigar"])
    budget = min(limit, ordinary.score - 1 if ordinary else limit) - GAP_COST
    if delta + budget < MIN_GAP_FIT or budget < 0:
        return ordinary
    gap = _gap_fit(align, core, template, budget)
    if gap is None:
        return ordinary
    a, b = gap
    raw = align(core, template[:a] + template[b:], task="path", k=budget)
    edits = raw["editDistance"]
    if edits < 0:
        raise RuntimeError("Split and joined alignment costs disagree")
    return _Fit(edits + GAP_COST, edits, gap, raw["cigar"])


def _alignment_evidence(fit, length):
    """Coordinates follow the template after excising the fitted deletion."""
    if fit.gap and not fit.structural_loss:
        return "borderline_loss", ()
    pos = 0
    matches, errors = [], []
    for count, op in CIGAR.findall(fit.cigar):
        size = int(count)
        if op == "=":
            matches.append((pos, pos + size))
        else:
            if size >= 10:
                return "additional_or_borderline_event", ()
            errors.extend([pos] * size if op == "I" else range(pos, pos + size))
        if op != "I":
            pos += size
    if any(b - a < 20 for a, b in zip(errors, errors[8:])):
        return "clustered_residual_edits", ()
    checks = [(0, FLANK, "weak_template_end"), (length - FLANK, length, "weak_template_end")]
    if fit.gap:
        cut = fit.gap[0]
        checks.extend(((cut - FLANK, cut, "weak_deletion_flank"), (cut, cut + FLANK, "weak_deletion_flank")))
    for lo, hi, reason in checks:
        support = sum(max(0, min(hi, b) - max(lo, a)) for a, b in matches)
        if lo < 0 or hi > length or support < FLANK - 2:
            return reason, ()
    return "", matches


def _specific_words(template, matches, gap, segments):
    """Count disjoint words wholly retained and specific against every adjacent rival."""
    a, b = gap or (0, 0)
    counts = [[0] * len(rivals) for _, _, rivals in segments]
    for start, stop in matches:
        # Map spliced alignment coordinates back onto the complete mosaic.
        pieces = ((start, min(stop, a)), (max(start, a) + b - a, stop + b - a))
        for lo, hi in pieces:
            for side, (start_bp, end_bp, rivals) in enumerate(segments):
                for j, rival in enumerate(rivals):
                    x, y = max(lo, start_bp), min(hi, end_bp)
                    while x + WORD <= y and counts[side][j] < 2:
                        if template[x:x + WORD] in rival:
                            x += 1
                        else:
                            counts[side][j] += 1
                            x += WORD
    return [min(per_rival) for per_rival in counts]


def _retained(template, fit):
    if not fit.gap:
        return template
    start, end = fit.gap
    return template[:start] + template[end:]


def _edit_rows(a, b):
    rows = [list(range(len(b) + 1))]
    for i, base in enumerate(a, 1):
        prev = rows[-1]
        row = [i]
        for j, other in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (base != other)))
        rows.append(row)
    return rows


@lru_cache(maxsize=256)
def _homologous_cuts(left, right):
    """Interbase pairs bordering aligned bases on minimum-edit allele alignments."""
    n, m = len(left), len(right)
    if left == right:
        return tuple((i, i) for i in range(n + 1))
    prefix = _edit_rows(left, right)
    suffix = _edit_rows(left[::-1], right[::-1])
    distance = prefix[n][m]
    cuts = []
    for i in range(n + 1):
        for j in range(m + 1):
            if prefix[i][j] + suffix[n - i][m - j] != distance:
                continue
            before = (i > 0 and j > 0 and prefix[i][j] ==
                      prefix[i - 1][j - 1] + (left[i - 1] != right[j - 1]))
            after = (i < n and j < m and suffix[n - i][m - j] ==
                     suffix[n - i - 1][m - j - 1] + (left[i] != right[j]))
            if before or after or (i, j) in ((0, 0), (n, m)):
                cuts.append((i, j))
    return tuple(cuts)


def _closed_ranges(positions):
    """Encode sorted, distinct interbases without filling gaps."""
    return tuple((int(part[0]), int(part[-1])) for part in
                 np.split(positions, np.flatnonzero(np.diff(positions) != 1) + 1) if len(part))


def _core_cut_sites(align, core, template, fit, cuts, window):
    """Project every candidate, or abstain if any candidate lacks localization."""
    start, stop = window
    if not cuts or min(cuts) <= start or max(cuts) >= stop:
        return set()
    if fit.gap:
        if fit.edits:
            return set()
        a, b = fit.gap
        loss = b - a
        # Every one-base shift through a repeat preserves the retained
        # sequence. The union of the closed loss spans is exactly [a, b].
        while a and template[a - 1] == template[a + loss - 1]:
            a -= 1
        while b < len(template) and template[b] == template[b - loss]:
            b += 1
        if any(a <= cut <= b for cut in cuts):
            return set()
        return {cut if cut < a else cut - loss for cut in cuts}

    edits = fit.edits
    if not edits:
        return set(cuts)
    n = len(core)
    delta = n - len(template)
    # For displacement d = q - cut the two length discrepancies alone
    # cost |d| + |delta - d|. Only search displacements within budget.
    low_shift = (delta - edits + 1) // 2
    high_shift = (delta + edits) // 2

    def optimal_sites(cut):
        prefix, suffix = template[:cut], template[cut:]
        sites = set()
        for q in range(max(0, cut + low_shift), min(n, cut + high_shift) + 1):
            left_limit = edits - abs(len(suffix) - (n - q))
            left = align(prefix, core[:q], mode="NW", task="distance", k=left_limit)["editDistance"]
            if left < 0 or left > left_limit:
                continue
            remaining = edits - left
            right = align(suffix, core[q:], mode="NW", task="distance", k=remaining)["editDistance"]
            if right == remaining:
                sites.add(q)
        return sites

    projected = set()
    for cut in cuts:
        sites = optimal_sites(cut)
        if not sites:
            return set()
        projected.update(sites)
    # A deleted base or an alternative gap placement in an ordinary NW
    # alignment can map an interior cut onto the searched window's edge.
    # Compute edge profiles only if their feasible bands can reach a site.
    first, last = min(projected), max(projected)
    if first <= start + high_shift:
        edge = optimal_sites(start)
        if not edge or first <= max(edge):
            return set()
    if last >= stop + low_shift:
        edge = optimal_sites(stop)
        if not edge or last >= min(edge):
            return set()
    return projected


class StructureCaller:
    """Compile a normalized ReferenceSet once and classify independent raw reads."""

    def __init__(self, refs: ReferenceSet):
        try:
            from edlib import align
        except ImportError as exc:
            raise ImportError("Install nanopore-recomb-eval[structure] to use this caller") from exc
        self.align = align
        self.parents = refs.constructs
        seqs = [p.full_seq for p in self.parents]
        self.ends = _Ends(seqs, align)
        self.index = refs.construct_slot_frag_idx.T.copy()
        variants = defaultdict(list)
        offset = 0
        self.slots = len(refs.slot_unique_fragments)
        for slot, alleles in enumerate(refs.slot_unique_fragments):
            self.index[slot] += offset
            for i, allele in enumerate(alleles):
                for word in set(allele.seq[j:j + WORD] for j in range(len(allele.seq) - WORD + 1)):
                    variants[word].append((slot, offset + i))
            offset += len(alleles)
        self.variant_count = offset
        # Words at multiple slot positions give no localized ancestry evidence.
        self.variants = {w: tuple(i for _, i in hits) for w, hits in variants.items()
                         if hits[0][0] == hits[-1][0]}
        membership = defaultdict(set)
        for i, seq in enumerate(seqs):
            for j in range(len(seq) - WORD + 1):
                membership[seq[j:j + WORD]].add(i)
        self.word_row = {w: j for j, w in enumerate(membership, 1)}
        self.absent = np.ones((len(membership) + 1, len(seqs)), dtype=np.uint8)
        for word, members in membership.items():
            self.absent[self.word_row[word], list(members)] = 0
        # A read word can survive a one-switch fit if it occurs wholly in the
        # left donor prefix or wholly in the right donor suffix at that cut.
        dtype = np.min_scalar_type(-max(128, self.slots + 1))
        shape = self.absent.shape
        self.first_end_slot = np.full(shape, self.slots, dtype=dtype)
        self.last_start_slot = np.full(shape, -1, dtype=dtype)
        for i, parent in enumerate(self.parents):
            seq = parent.full_seq
            rows = [self.word_row[seq[j:j + WORD]] for j in range(len(seq) - WORD + 1)]
            slots = np.repeat(np.arange(self.slots), list(map(len, parent.fragments)))
            np.minimum.at(self.first_end_slot[:, i], rows, slots[WORD - 1:])
            np.maximum.at(self.last_start_slot[:, i], rows, slots[:len(rows)])
        self.template = lru_cache(maxsize=256)(self._template)

    def _template(self, path):
        parts = [self.parents[p].fragments[j] for j, p in enumerate(path)]
        return b"".join(parts), (0, *accumulate(map(len, parts)))

    def _panel_overhang(self, flank):
        # Detect partial tandem or inverted copies even when the extra copy
        # contains neither terminal anchor. Unrelated adapter sequence is free.
        width = 3 * WORD
        if len(flank) < width:
            return False
        for seq in (flank, revcomp(flank)):
            for j in range(0, len(seq) - width + 1, 2 * WORD):
                tile = seq[j:j + width]
                rows = [self.word_row[w] for k in (0, WORD, 2 * WORD)
                        if (w := tile[k:k + WORD]) in self.word_row]
                if rows:
                    for p in np.flatnonzero(~self.absent[rows].all(axis=0)):
                        if self.align(tile, self.parents[p].full_seq, mode="HW", k=2)["editDistance"] >= 0:
                            return True
        return False

    def _propose(self, core):
        hits = [i for j in range(0, len(core) - WORD + 1, 3)
                for i in self.variants.get(core[j:j + WORD], ())]
        counts = np.bincount(hits, minlength=self.variant_count)[self.index]
        totals = counts.sum(axis=0)
        if totals.max() == counts.max(axis=1).sum():
            return None
        # Viterbi over ordered slots. A missing slot contributes zero to every parent.
        scores = counts[0].copy()
        back = []
        for row in counts[1:]:
            p = int(scores.argmax())
            switch = scores[p] - 2 > scores
            back.append((p, switch))
            scores = np.maximum(scores, scores[p] - 2) + row
        path = [int(scores.argmax())]
        for p, switch in reversed(back):
            path.append(p if switch[path[-1]] else path[-1])
        path.reverse()
        return tuple(path) if len(set(path)) > 1 else None

    def _singles(self, core, limit):
        rows = [self.word_row.get(core[j:j + WORD], 0) for j in range(0, len(core) - WORD + 1, WORD)]
        # An edit can destroy one disjoint read word, a free deletion one more.
        lower = self.absent[rows].sum(axis=0, dtype=int) - 1
        candidates = []
        best = limit
        seen = {}
        for idx in np.argsort(lower, kind="stable"):
            if lower[idx] > best:
                break
            i = int(idx)
            seq = self.parents[i].full_seq
            if seq not in seen:
                seen[seq] = _fit(self.align, core, seq, best)
            fit = seen[seq]
            if fit is not None and fit.score <= best:
                candidates.append((fit, i))
                best = min(best, fit.score + GAP_COST + 1)
        return sorted(candidates, key=lambda item: (item[0].score, item[1]))

    def _one_switch_scores(self, core, limit):
        """Challenge a double switch with all panel donor pairs at every slot cut."""
        words = [self.word_row.get(core[j:j + WORD], 0) for j in range(0, len(core) - WORD + 1, WORD)]
        first = self.first_end_slot[words]
        last = self.last_start_slot[words]
        best_score = best_edits = None
        seen = set()

        def groups(absent):
            donors = defaultdict(list)
            for p, row in enumerate(np.packbits(absent, axis=0).T):
                donors[int.from_bytes(row.tobytes(), "little")].append(p)
            return donors.items()

        for cut in range(1, self.slots):
            pairs = product(groups(first >= cut), groups(last < cut))
            for (left_mask, left_donors), (right_mask, right_donors) in pairs:
                # A switch and a deletion can each disrupt one disjoint word.
                if (left_mask & right_mask).bit_count() > limit + 2:
                    continue
                for left, right in product(left_donors, right_donors):
                    if left == right:
                        continue
                    p, q = self.parents[left], self.parents[right]
                    seq = p.full_seq[:p.split_coords[cut][0]] + q.full_seq[q.split_coords[cut][0]:]
                    if seq in seen:
                        continue
                    seen.add(seq)
                    fit = _fit(self.align, core, seq, limit)
                    if fit is not None:
                        best_score = fit.score if best_score is None else min(best_score, fit.score)
                        best_edits = fit.edits if best_edits is None else min(best_edits, fit.edits)
                        limit = min(limit, best_score + GAP_COST)
        return best_score, best_edits

    def _gap_alternatives(self, core, path, edges, switches, fit):
        """Refit ordered donor assignments at junctions whose evidence touches the loss."""
        a, b = fit.gap
        nearby = [j for j in range(1, self.slots) if a - FLANK <= edges[j] <= b + FLANK]
        choices = [nearby if cut in nearby else (cut,) for cut in switches]
        donors = [path[i] for i in (0, *switches)]
        yield switches, fit
        for cuts in product(*choices):
            if cuts == switches or any(x >= y for x, y in zip(cuts, cuts[1:])):
                continue
            ends = (0, *cuts, self.slots)
            other_path = tuple(p for p, lo, hi in zip(donors, ends, ends[1:]) for _ in range(lo, hi))
            template, _ = self.template(other_path)
            other = _fit(self.align, core, template, fit.score + 1)
            if other and other.edits <= fit.edits + 1:
                yield cuts, other

    def _refine_switch(self, core, path, cut, seed, info):
        left, right = self.parents[path[0]], self.parents[path[-1]]
        candidates = defaultdict(set)
        edge_templates = set()
        for slot in (cut - 1, cut):
            p, q = left.split_coords[slot][0], right.split_coords[slot][0]
            a, b = left.fragments[slot], right.fragments[slot]
            if a == b:
                seq = left.full_seq[:p] + right.full_seq[q:]
                candidates[seq].update(range(p, p + len(a) + 1))
                edge_templates.add(seq)
                continue
            for i, j in _homologous_cuts(a, b):
                pos = p + i
                seq = left.full_seq[:pos] + right.full_seq[q + j:]
                candidates[seq].add(pos)
                if ((slot == cut - 1 and (i == 0 or j == 0)) or
                        (slot == cut and (i == len(a) or j == len(b)))):
                    edge_templates.add(seq)

        # The seed already beat the panel's deletion-aware single search on
        # both metrics. Require a further gain on both. Keep enough headroom
        # to detect a competing gap state with comparable retained-base cost.
        best = seed.score - SWITCH_GAIN
        fits = []
        for seq, cuts in candidates.items():
            fit = _fit(self.align, core, seq, best + GAP_COST + 1)
            if fit:
                fits.append((fit, seq, cuts))
                best = min(best, fit.score)
        winners = [item for item in fits if item[0].score == best]
        if not winners:
            return None
        winner = winners[0][0]
        if seed.edits - winner.edits < SWITCH_GAIN:
            return None
        for fit, _, _ in fits:
            if fit.score <= best + 1 or fit.edits <= winner.edits + 1:
                if bool(fit.gap) != bool(winner.gap) or fit.structural_loss != winner.structural_loss:
                    return None

        rivals = [[parent.full_seq for j, parent in enumerate(self.parents) if j != donor]
                  for donor in (path[0], path[-1])]
        sites = set()
        complete = all(seq not in edge_templates for _, seq, _ in winners)
        window_start = left.split_coords[cut - 1][0]
        right_tail = len(right.full_seq) - right.split_coords[cut][1]
        support = []
        gap_lengths = set()
        for fit, seq, cuts in winners:
            a, b = fit.gap or (0, 0)
            reason, matches = _alignment_evidence(fit, len(seq) - (b - a))
            if reason:
                return None
            # _fit returns one gap state per sequence. Challenge the other
            # state on the same mosaic when the length bound permits it.
            delta = len(seq) - len(core)
            if fit.gap:
                if abs(delta) <= best + 1 and self.align(core, seq, k=best + 1)["editDistance"] >= 0:
                    return None
            elif delta + fit.edits + 1 >= MIN_GAP_FIT:
                if _gap_fit(self.align, core, seq, fit.edits + 1) is not None:
                    return None
            # Only the prefix before the earliest cut and the suffix after
            # the latest belong to their respective donors under every tie.
            arms = ((0, min(cuts), rivals[0]), (max(cuts), len(seq), rivals[1]))
            counts = _specific_words(seq, matches, fit.gap, arms)
            if min(counts) < 2:
                return None
            support.append(counts)
            if complete:
                projected = _core_cut_sites(self.align, core, seq, fit, cuts,
                                            (window_start, len(seq) - right_tail))
                complete = bool(projected)
                sites.update(projected)
            gap_lengths.add(b - a)

        ranges = _closed_ranges(sorted(sites)) if complete else ()
        counts = tuple(map(min, zip(*support)))
        gap_bp = None
        if not winner.gap or (winner.edits == 0 and len(gap_lengths) == 1):
            gap_bp = next(iter(gap_lengths))
        return StructureCall(
            "deletion_recombination" if winner.gap else "recombination_only",
            "within_fragment_switch", parents=(left.construct_id, right.construct_id),
            switch_slots=(None,), switch_core_ranges=ranges, distinct_parent_count=2,
            switch_core_range=ranges[0] if len(ranges) == 1 else (),
            left_specific_words=counts[0], right_specific_words=counts[1],
            segment_specific_words=counts, deletion_bp=gap_bp,
            **dict(info, fit_score=best, residual_edits=winner.edits))

    def classify(self, seq_bytes: bytes) -> StructureCall:
        if not isinstance(seq_bytes, bytes):
            raise TypeError("classify expects sequence bytes")
        seq = seq_bytes.upper()
        if not seq or seq.strip(b"ACGTN"):
            raise ValueError("Read must contain ACGTN bases")
        ends, reason = self.ends.locate(seq)
        if not ends:
            return StructureCall("unresolved", reason)
        strand, lo, hi = ends
        if self._panel_overhang(seq[:lo]) or self._panel_overhang(seq[hi:]):
            return StructureCall("unresolved", "panel_sequence_in_overhang", strand, lo, hi)
        core = seq[lo:hi]
        if strand == "-":
            core = revcomp(core)
        info = dict(strand=strand, core_start=lo, core_end=hi)
        limit = max(3, int(0.08 * len(core))) + GAP_COST
        path = self._propose(core)
        mosaic = None
        switches = ()
        if path:
            switches = tuple(i for i in range(1, len(path)) if path[i] != path[i - 1])
            if len(switches) > 2:
                return StructureCall("unresolved", "multiple_switches", **info)
            template, edges = self.template(path)
            mosaic = _fit(self.align, core, template, limit)
        # Allow the full gap cost in the challenger budget so that a marginal
        # improvement in retained bases cannot be amplified by the event penalty.
        single_limit = mosaic.score + SWITCH_GAIN + GAP_COST if mosaic else limit
        singles = self._singles(core, single_limit)
        single = singles[0][0] if singles else None
        single_edits = min((f.edits for f, _ in singles), default=None)
        info.update(single_score=single.score if single else None, single_residual_edits=single_edits,
                    single_search_limit=single_limit)
        if mosaic and (single is None or mosaic.score < single.score):
            fit = mosaic
            info.update(fit_score=fit.score, residual_edits=fit.edits)
            if single and min(single.score - fit.score, single_edits - fit.edits) < SWITCH_GAIN:
                return StructureCall("unresolved", "weak_switch_gain", **info)
            donors = tuple(path[i] for i in (0, *switches))
            names = tuple(self.parents[p].construct_id for p in donors)
        elif len(switches) == 2:
            return StructureCall("unresolved", "unsupported_double_switch", **info)
        elif single and single.score <= limit:
            fit, p = singles[0]
            if mosaic and mosaic.score <= fit.score + 1 and mosaic.edits <= fit.edits + 1:
                if _retained(template, mosaic) != _retained(self.parents[p].full_seq, fit):
                    return StructureCall("unresolved", "competing_ancestry", **info)
            gap_states = {
                (bool(other.gap), other.structural_loss)
                for other, _ in singles if other.edits <= fit.edits + 1
            }
            if len(gap_states) > 1:
                return StructureCall("unresolved", "competing_deletion_status", **info)
            template = self.parents[p].full_seq
            names = (self.parents[p].construct_id,)
            switches = ()
        else:
            return StructureCall("unresolved", "poor_global_fit", **info)

        info.update(fit_score=fit.score, residual_edits=fit.edits)
        if fit.edits > max(3, int(0.08 * len(core))):
            return StructureCall("unresolved", "poor_global_fit", **info)
        a, b = fit.gap or (0, 0)
        reason, matches = _alignment_evidence(fit, len(template) - (b - a))
        if reason:
            if reason == "clustered_residual_edits" and len(switches) == 1:
                refined = self._refine_switch(core, path, switches[0], fit, info)
                if refined is not None:
                    return refined
            return StructureCall("unresolved", reason, **info)
        gaps = [fit.gap]
        positions = [cut + 1 for cut in switches]
        if switches:
            segments = []
            for i, (lo, hi) in enumerate(zip((0, *switches), (*switches, self.slots))):
                rivals = {donors[j] for j in (i - 1, i + 1) if 0 <= j < len(donors)}
                sequences = [b"".join(self.parents[p].fragments[lo:hi]) for p in rivals]
                segments.append((edges[lo], edges[hi], sequences))
            counts = _specific_words(template, matches, fit.gap, segments)
            info.update(left_specific_words=counts[0], right_specific_words=counts[-1],
                        segment_specific_words=tuple(counts))
            if min(counts) < 2:
                return StructureCall("unresolved", "weak_switch_flank", **info)
            if len(switches) == 2:
                score, edits = self._one_switch_scores(core, single_limit)
                info.update(one_switch_score=score, one_switch_residual_edits=edits,
                            one_switch_search_limit=single_limit)
                if score is not None and min(score - fit.score, edits - fit.edits) < SWITCH_GAIN:
                    return StructureCall("unresolved", "weak_second_switch_gain", **info)
            if fit.gap:
                for cuts, other in self._gap_alternatives(core, path, edges, switches, fit):
                    if not other.structural_loss:
                        return StructureCall("unresolved", "competing_deletion_status", **info)
                    gaps.append(other.gap)
                    for i, cut in enumerate(switches):
                        if cut != cuts[i] or a < edges[cut] < b:
                            positions[i] = None
        elif fit.gap:
            gaps = [other.gap for other, _ in singles if other.gap and other.edits <= fit.edits + 1]
        label = (("deletion_recombination" if fit.gap else "recombination_only") if switches
                 else ("deletion_only" if fit.gap else "intact"))
        ambiguous_gap = len(set(gaps)) > 1
        ambiguous_length = ambiguous_gap and len({end - start for start, end in gaps}) > 1
        status = "conditional_switch" if None in positions else "supported"
        return StructureCall(label, "conditional_gap" if ambiguous_gap else status, parents=names,
                             switch_slot=positions[0] if positions else None, switch_slots=tuple(positions),
                             distinct_parent_count=len(set(names)),
                             deletion_bp=None if ambiguous_length else b - a,
                             deletion_start=a if fit.gap and not ambiguous_gap else None,
                             deletion_end=b if fit.gap and not ambiguous_gap else None, **info)

    @cached_property
    def _reporting_panel(self):
        from .breakmap import _PanelWords

        parents = {parent.construct_id: parent for parent in self.parents}
        return parents, _PanelWords(parents)

    def _reported_class(self, read_id, seq, call, evidence=None):
        if call.label in {"intact", "deletion_only"}:
            return call.label
        from .breakmap import Event, LOCAL_POSITIVE, _certify_read, _loss_mapping, _mosaic_loss, refine

        if call.label not in LOCAL_POSITIVE or call.reason != "supported":
            return "unknown"
        slots = call.switch_slots
        if not slots or None in slots or len(call.parents) != len(slots) + 1:
            return "unknown"
        lo, hi = call.core_start, call.core_end
        if call.strand not in ("+", "-") or lo is None or hi is None or not 0 <= lo < hi <= len(seq):
            return "unknown"
        raw = seq.upper()
        if call.strand == "-":
            raw = revcomp(raw)
            lo, hi = len(raw) - hi, len(raw) - lo
        parents, panel = self._reporting_panel
        loss, windows, masks, joins = None, None, {}, ()
        if call.label == "deletion_recombination":
            loss = _mosaic_loss(call, parents)
            if loss is None:
                return "unknown"
            _, joins, status = _loss_mapping(loss, raw[lo:hi], raw, lo, call)
            if status != "supported":
                return "unknown"
            for g in set(call.parents):
                span = loss.projected_envelope(parents[g], parents)
                masks[g] = loss.donor_loss_masks(parents[g], span)
        else:
            windows, _ = refine(raw[lo:hi], [parents[g] for g in call.parents])
        events = []
        for i, slot in enumerate(slots):
            ranges = ()
            if windows:
                start, end = windows[i]
                ranges = ((lo + start, lo + end),)
            events.append(Event(read_id, i + 1, "structure", "", *call.parents[i:i + 2],
                                slot, read_cut_ranges=ranges))
        _certify_read(raw, lo, hi, call, parents, panel, events, masks, loss, joins)
        if evidence is not None:
            evidence.extend(dict(index=e.index, junction_before_slot=e.junction_before_slot,
                                 certified_read_cut=e.certified_read_cut, method=e.junction_method,
                                 reason=e.observed_reason, read_cut_ranges=e.read_cut_ranges)
                            for e in events)
        return call.label if all(e.junction_before_slot for e in events) else "unknown"


_worker_caller = None


def _initialize(refs):
    global _worker_caller
    _worker_caller = StructureCaller(refs)


def _row(caller, read_id, seq):
    call = caller.classify(seq)
    evidence = []
    official = caller._reported_class(read_id, seq, call, evidence)
    return (read_id, official, *(json.dumps(v, ensure_ascii=False) if isinstance(v, tuple) else v
                       for v in astuple(call)), json.dumps(evidence, ensure_ascii=False))


def _batch(records):
    return [_row(_worker_caller, read_id, seq) for read_id, seq in records]


def _rows(refs, fastq, workers):
    records = ((r.read_id, r.sequence) for r in iter_fastq(fastq))
    if workers == 1:
        caller = StructureCaller(refs)
        for read_id, seq in records:
            yield _row(caller, read_id, seq)
        return
    batches = iter(lambda: list(islice(records, 64)), [])
    with ProcessPoolExecutor(workers, initializer=_initialize, initargs=(refs,)) as pool:
        pending = deque(pool.submit(_batch, batch) for batch in islice(batches, 2 * workers))
        while pending:
            yield from pending.popleft().result()
            batch = next(batches, None)
            if batch:
                pending.append(pool.submit(_batch, batch))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True)
    parser.add_argument("--fastq", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    refs = load_design_manifest(args.design)
    out = args.out
    inputs = [Path(args.design), *map(Path, fastq_files(args.fastq))]
    if out.exists() and any(out.samefile(source) for source in inputs):
        parser.error("--out must be distinct from the input files")
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, prefix=out.name + ".", suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        opener = gzip.open if out.suffix.lower() == ".gz" else open
        with opener(tmp_path, "wt", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(("id", "class", "raw_class", *tuple(StructureCall.__dataclass_fields__)[1:],
                             "junction_evidence"))
            writer.writerows(_rows(refs, args.fastq, args.workers))
        os.replace(tmp_path, out)
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
