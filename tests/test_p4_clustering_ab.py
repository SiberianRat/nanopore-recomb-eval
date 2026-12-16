"""Clustering, coordinate compatibility, and independent guard checks."""

from dataclasses import replace
import math
import random
from time import perf_counter
from types import SimpleNamespace

import pytest

from recomb_eval import bp_cluster_polish as cp
from recomb_eval.bp_pipeline_v3 import default_phred_profile_v3
from recomb_eval.io_preprocess import FastqRead, revcomp
from recomb_eval.params import LEGACY_V041


def _panel():
    rng = random.Random(2026)
    slots = [(i, i + 50) for i in range(0, 750, 50)]
    refs = []
    for i, pattern in enumerate((b"ACGT", b"TGCA", None)):
        seq = bytearray(rng.choice(b"ACGT") for _ in range(750))
        if pattern:
            seq[280:330] = (pattern * 13)[:50]
        refs.append(SimpleNamespace(construct_id=f"P{i}", full_seq=bytes(seq), split_coords=slots))
    return refs


def _chimera(panel, cut=300):
    return panel[0].full_seq[:cut] + panel[1].full_seq[cut:]


def _read(name, seq, q=40):
    return FastqRead(name, seq, bytes([33 + q]) * len(seq), q)


def _params(**changes):
    return replace(LEGACY_V041, clustering=replace(LEGACY_V041.clustering, **changes))


def _flank(seq, rng):
    left = bytes(rng.choices(b"ACGT", k=rng.randint(80, 120)))
    right = bytes(rng.choices(b"ACGT", k=rng.randint(80, 120)))
    return left + seq + right, (len(left), len(left) + len(seq))


def test_projection_keeps_singleton_coordinates_and_polishes_only_insert():
    panel = _panel()
    truth = _chimera(panel)
    rng = random.Random(114)
    copies = [_flank(truth, rng) for _ in range(6)]
    reads = [_read(str(i), seq) for i, (seq, _) in enumerate(copies)]
    seq, span = copies[0]
    qual = b"5" * span[0] + b"I" * len(truth) + b"?" * (len(seq) - span[1])
    reads[0] = FastqRead("0", revcomp(seq), qual[::-1], 35)
    single, = cp.cluster_reads(reads[:1], panel)
    assert (single.consensus_seq, single.consensus_qual, single.core_span) == (seq, qual, span)
    aln, = single.member_alignments
    assert (aln.seq, aln.qual, aln.strand, aln.cigar) == (seq, qual, "-", f"{len(seq)}M")
    record, = cp.cluster_reads(reads, panel, min_kmer_jaccard=1.0)
    assert record.cluster_size == 6 and record.consensus_seq == truth
    assert record.core_span == (0, len(truth))
    assert all(a.seq == truth and a.qual == b"I" * len(truth) and a.cigar == "750M"
               for a in record.member_alignments)
    row = cp.cluster_to_json_dict(single)
    assert row["core_span"] == list(span)
    assert cp.cluster_from_json_dict(row).core_span == span
    for key in ("core_span", "truncation_5p", "truncation_3p"):
        del row[key]
    old = cp.cluster_from_json_dict(row)
    assert (old.core_span, old.truncation_5p, old.truncation_3p) == (None, 0, 0)


def test_truncation_medians_and_roundtrip():
    members = [dict(id=str(i), seq=b"ACGT", qual=b"IIII", trunc_5p=i, trunc_3p=10 - i)
               for i in [1, 3, 4, 9]]
    cl = cp.polish_cluster("c", (), "+", members)
    loaded = cp.cluster_from_json_dict(cp.cluster_to_json_dict(cl))
    assert (loaded.core_span, loaded.truncation_5p, loaded.truncation_3p) == ((0, 4), 3, 6)


def test_explicit_default_length_overrides_adaptive_tolerance():
    panel = _panel()
    parent = panel[0].full_seq
    reads = [_read("full", parent), _read("short", parent[16:])]
    separated = cp.cluster_reads(reads, panel)
    assert {c.member_ids: c.truncation_5p for c in separated} == {("full",): 0, ("short",): 16}
    merged, = cp.cluster_reads(reads, panel, max_len_diff=LEGACY_V041.clustering.max_len_diff)
    assert merged.cluster_size == 2 and merged.truncation_5p == 8


def test_hpd_gate_masks_failed_events_and_registers_prefix_drift():
    seed = [(301, 301, 7, -1), None]
    assert cp._compatible_events(seed, [(297, 297, 7, 3), None]) == (True, (289, 313))
    assert cp._compatible_events(seed, [(304, 304, 7, 0), None]) == (False, None)
    assert cp._compatible_events(seed, [(310, 335, 15, 0), None]) == (True, (286, 351))
    assert cp._compatible_events(seed, [None, (350, 350, 7, 0)]) == (True, None)
    assert cp._compatible_events(seed, [(350, 350, 7, 0)]) == (True, None)


def test_homopolymer_jitter_and_structural_gap():
    panel = _panel()
    seq = _chimera(panel)
    hp = seq[:165] + b"GAAAAACT" + seq[173:]
    reads = [_read(str(i), hp) for i in range(4)]
    reads += [_read("short", hp[:166] + hp[169:]), _read("long", hp[:166] + b"AAA" + hp[166:])]
    cl, = cp.cluster_reads(reads, panel)
    assert cl.cluster_size == 6 and cl.consensus_seq == hp
    other = hp[:430] + b"CGCTGTACCA" + hp[430:]
    assert not cp._passes_anti_merge_guard(hp, b"I" * 750, other, b"I" * len(other))[0]
    # Explicitly supplying even a default-valued legacy keyword restores the indel veto.
    assert not cp._passes_anti_merge_guard(hp, reads[0].quality, reads[-1].sequence, reads[-1].quality,
                                           window_len=LEGACY_V041.clustering.window_len)[0]


def test_gap_context_terminal_overhangs_and_focused_threshold():
    profile = default_phred_profile_v3()
    profile = replace(profile, p_ins_ext=(.05,) * 4 + (.45,))
    seq = b"CGT" * 100 + b"AAAAA" + b"CGT" * 90 + b"G" * 30
    q = b"I" * len(seq)

    def passes(other, **kwargs):
        return cp._passes_anti_merge_guard(seq, q, other, b"I" * len(other), profile=profile, **kwargs)[0]

    assert passes(seq[:300] + b"AAA" + seq[300:], bp_window=(285, 315))
    gap = seq[:150] + b"AAA" + seq[150:]
    assert passes(gap)
    assert not passes(gap, bp_window=(135, 165))
    assert passes(b"T" * 60 + seq + b"A" * 60)
    assert passes(seq[30:-30])


def test_shifts_have_strictly_disjoint_clusters():
    panel = _panel()
    reads = [_read(f"{cut}-{i}", _chimera(panel, cut)) for cut in (300, 304, 308) for i in range(4)]
    clusters = cp.cluster_reads(reads, panel)
    assert {frozenset(c.member_ids) for c in clusters} == {
        frozenset(f"{cut}-{i}" for i in range(4)) for cut in (300, 304, 308)
    }


def test_noisy_recovery_and_rare_same_topology_singletons():
    panel = _panel()
    rng = random.Random(114)
    reads = []
    for i in range(12):
        seq = bytearray(_chimera(panel))
        for j in rng.sample(range(len(seq)), 68):  # 9.1% substitutions
            seq[j] = rng.choice([x for x in b"ACGT" if x != seq[j]])
        reads.append(_read(f"copy{i}", _flank(bytes(seq), rng)[0], 11))
    rare = [_read(f"rare{j}", _chimera(panel, j)) for j in (110, 540, 620)]
    legacy = _params(use_core_projection=False, use_local_llr_guard=False, use_breakpoint_guided=False)
    before = cp.cluster_reads(reads + rare, panel, params=legacy)
    after = cp.cluster_reads(reads + rare, panel)
    assert max(c.cluster_size for c in before) * 2 <= max(c.cluster_size for c in after)
    assert {c.member_ids[0] for c in after if not c.is_consensus} == {r.read_id for r in rare}
    assert any(set(c.member_ids) == {r.read_id for r in reads} for c in after)


@pytest.mark.parametrize("minor", [4, 5])  # bracket 15% at 30x
def test_statistical_split_and_noisy_null(minor):
    seq = _chimera(_panel())
    alt = bytearray(seq)
    for pos in (230, 240):
        alt[pos] = next(b for b in b"ACGT" if b != seq[pos])
    members = [dict(id=i, seq=bytes(alt) if i < minor else seq, qual=b"I" * 750) for i in range(30)]
    split = cp._maybe_split_bimodal(members, ref_seq=seq)
    assert {frozenset(m["id"] for m in g) for g in split} == {frozenset(range(minor)), frozenset(range(minor, 30))}
    assert cp._maybe_split_bimodal(members, ref_seq=seq, window_len=25) == [members]
    custom = _params(bimodal_min_minor_frac=.2)
    assert cp._maybe_split_bimodal(members, ref_seq=seq, params=custom) == [members]
    rng = random.Random(78)
    for m in members:
        noisy = bytearray(seq)
        for pos in rng.sample(range(len(seq)), 15):
            noisy[pos] = rng.choice([b for b in b"ACGT" if b != noisy[pos]])
        m.update(seq=bytes(noisy), qual=b"2" * len(seq))  # Q17
    assert cp._maybe_split_bimodal(members, ref_seq=seq) == [members]
    assert cp._binomial_tail(30, 4, .001) == pytest.approx(
        sum(math.comb(30, k) * .001 ** k * .999 ** (30 - k) for k in range(4, 31)), abs=1e-18)


def test_bic_penalizes_unphased_weak_evidence():
    phased = [(i, 65, 67) for i in range(3)]
    # Three columns pass the marginal test but different reads carry each
    # allele. Two reads each support two columns, with no complete minor read.
    carriers = [{0, 1, 2, 3}, {0, 4, 5, 6}, {1, 7, 8, 9}]
    calls = [{i: 67 if i in group else 65 for i in range(30)} for group in carriers]
    assert cp._binomial_tail(30, 4, .003 / 3) < LEGACY_V041.clustering.bimodal_alpha_col / 750
    assert not cp._split_improves_bic(phased, calls, [.003] * 3, 30, 2)


def test_1500_chimeric_reads():
    panel = _panel()
    seqs = [_chimera(panel, cut) for cut in (300, 304, 308)]
    reads = [_read(str(i), seqs[i % 3]) for i in range(1500)]
    start = perf_counter()
    clusters = cp.cluster_reads(reads, panel)
    elapsed = perf_counter() - start
    print(f"1500 chimeric reads: {elapsed:.3f}s")
    assert {c.consensus_seq: c.cluster_size for c in clusters} == dict.fromkeys(seqs, 500)
    assert sum(c.cluster_size for c in clusters) == len(reads)
    assert elapsed < 8.0
