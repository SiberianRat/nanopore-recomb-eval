"""Regression, calibration and single-topology throughput checks."""

from dataclasses import replace
import random
from time import perf_counter
from types import SimpleNamespace
from zlib import crc32

import pytest

from recomb_eval import bp_cluster_polish as cp
from recomb_eval.io_preprocess import FastqRead, revcomp
from recomb_eval.params import LEGACY_V041


def _member(i, seq, strand="+", q=27):
    return dict(id=f"r{i:04d}", seq=seq, qual=bytes([q + 33]) * len(seq), strand=strand)


def _params(**kwargs):
    return replace(LEGACY_V041, clustering=replace(LEGACY_V041.clustering, **kwargs))


def test_minimizers_match_naive_windows():
    seq = b"GATTACAACCCGACTGTTTAGCCAAAGTCA" * 3
    assert cp._minimizers(seq[:6]) == set()
    assert cp._minimizers(seq[:15]) == cp._oriented_kmers(seq[:15])
    for w in (1, 2, 10, len(seq) - 6):
        words = [seq[i:i + 7] for i in range(len(seq) - 6)]
        expected = {min(words[i:i + w], key=lambda x: (crc32(x), x))
                    for i in range(len(words) - w + 1)}
        assert cp._minimizers(seq, w=w) == expected


def test_poa_recovers_indels_without_an_error_free_seed():
    rng = random.Random(109)
    left, mid, right = [bytes(rng.choices(b"ACGT", k=70)) for _ in range(3)]
    truth = left + b"CAAAAAAG" + mid + b"TCCCCCTA" + right
    members = []
    for i in range(18):
        # The best-ranked read is one base long in A and one short in C.
        a = 7 if i < 4 else 5 if i in (4, 5) else 6
        c = 4 if i < 4 else 6 if i in (6, 7) else 5
        seq = bytearray(left + b"C" + b"A" * a + b"G" + mid + b"T" + b"C" * c + b"TA" + right)
        for start in (5, 90, 175):
            pos = rng.randrange(start, start + 35)
            seq[pos] = rng.choice([b for b in b"ACGT" if b != seq[pos]])
        if i >= 8:
            seq.insert(20 + i, ord("G"))
            del seq[180 + i]
        members.append(_member(i, bytes(seq), "+-"[i % 2], 32 if i == 0 else 27))
    assert all(m["seq"] != truth for m in members)
    assert cp._poa_consensus(members) == truth
    cl = cp.polish_cluster("test", ("A",), "+", members)
    assert cl.consensus_seq == truth
    assert len(cl.consensus_qual) == len(truth)
    assert all(a.edit_distance > 0 for a in cl.member_alignments)


def test_large_graph_projection_reuses_insertion_support():
    seq = bytes(random.Random(88).choices(b"ACGT", k=1300))
    truth = seq[:600] + b"A" + seq[600:]
    members = [_member(0, seq), _member(1, seq)]
    # Each insertion carrier has a distinct distal deletion. No two are identical.
    for i in range(8):
        pos = 900 + i * 40
        members.append(_member(i + 2, truth[:pos] + truth[pos + 1:]))
    assert cp._poa_consensus(members) == truth


def test_overdispersion_shrinks_effective_depth_in_long_runs():
    # Q6 prevents the existing Q40 output ceiling from hiding shrinkage.
    def q(hp, rho):
        obs = [(65, 39, hp, s) for s in "++--"] + [(78, 73, 4, "+")]
        base, qb = cp._call_bayesian_column(obs, None, rho=rho)
        assert base == 65
        return qb - 33

    assert q(4, .08) < q(0, .08) < q(4, 0)
    assert q(3, .08) == q(4, .08)
    assert cp._call_bayesian_column([(65, 39, 0)] * 4, None)[1] - 33 == q(0, .08)
    seq = b"CTAAAAAG"
    members = [_member(i, seq, st, 6) for i, st in enumerate("++--")]
    cl = cp.polish_cluster("hp", (), "+", members)
    assert cl.consensus_qual[3] < cl.consensus_qual[0]
    independent = cp.polish_cluster("hp", (), "+", members, params=_params(consensus_overdisp_rho=0))
    assert independent.consensus_qual[3] > cl.consensus_qual[3]


def test_strand_caps_on_consensus_and_insertions():
    truth = b"CGTACGATCG"
    plus = [_member(i, truth) for i in range(6)]
    minus = [_member(i + 6, truth, "-") for i in range(2)]
    conflict = [_member(i + 6, b"CGTTCGATCG", "-") for i in range(2)]
    single = cp.polish_cluster("single", (), "+", plus)
    dual = cp.polish_cluster("dual", (), "+", plus + minus)
    mixed = cp.polish_cluster("mixed", (), "+", plus + conflict)
    assert mixed.consensus_seq == truth
    assert mixed.consensus_qual[3] - 33 == 15
    assert max(single.consensus_qual) - 33 == 28
    assert dual.consensus_qual[3] == mixed.consensus_qual[4] > single.consensus_qual[3]
    cfg = _params(consensus_single_strand_q_cap=19, consensus_strand_conflict_q_cap=11)
    assert cp.polish_cluster("custom", (), "+", plus + conflict, params=cfg).consensus_qual[3] == 44
    seq, qual = cp._polish_one_pass(truth[:3] + truth[4:], plus, None, params=cfg)
    assert seq == truth and qual[3] == 33 + 19


def test_vote_and_graph_limits_keep_rare_strand():
    seq = b"GATCGATTACA"
    members = [_member(i, seq) for i in range(110)] + [_member(110, seq, "-", 20)]
    voters = cp._vote_members(members, LEGACY_V041.clustering)
    assert len(voters) == 80
    assert cp._ranked_sample(voters, 2) == [members[0], members[-1]]
    cl = cp.polish_cluster("large", (), "+", members, params=_params(poa_max_reads=2))
    assert min(cl.consensus_qual) - 33 > 28
    assert len(cl.member_alignments) == len(members)


def _panel(rng):
    slots = [(i, i + 50) for i in range(0, 750, 50)]
    return [SimpleNamespace(construct_id=name, full_seq=bytes(rng.choices(b"ACGT", k=750)),
                            split_coords=slots) for name in ("A", "B")]


def _tiles(reads):
    tile = {"status": "ok", "matrix": [[0, 10]] * 15, "genes": ["A", "B"]}
    return {r.read_id: tile for r in reads}


def test_large_split_keeps_unsampled_members():
    panel = _panel(random.Random(809))
    a = panel[0].full_seq
    b = bytearray(a)
    for j in (290, 300):
        b[j] = next(x for x in b"ACGT" if x != b[j])
    b = bytes(b)
    reads = [FastqRead(str(i), b if i % 2 else a, b"I" * 750, 40) for i in range(100)]
    clusters = cp.cluster_reads(reads, panel, tiles_by_id=_tiles(reads))
    assert len(clusters) == 2
    assert {c.consensus_seq: set(c.member_ids) for c in clusters} == {
        seq: {r.read_id for r in reads if r.sequence == seq} for seq in (a, b)
    }


def test_saturated_minimizers_still_find_a_middle_seed():
    rng = random.Random(173)
    panel = _panel(rng)
    anchor = panel[0].full_seq[:40]
    reads = [FastqRead(f"r{i:03d}", anchor + bytes(rng.choices(b"ACGT", k=110)), b"I" * 150, 40)
             for i in range(280)]
    reads.append(FastqRead("repeat", reads[136].sequence, b"I" * 150, 40))
    # All four 1-mers saturate. Only an exact duplicate should survive the guard.
    clusters = cp.cluster_reads(reads, panel, tiles_by_id=_tiles(reads), kmer_k=1, minimizer_w=1)
    assert len(clusters) == 280
    assert [c.member_ids for c in clusters if c.is_consensus] == [("r136", "repeat")]


def test_outlier_check_reuses_final_alignments(monkeypatch):
    panel = _panel(random.Random(110))
    parent = panel[0].full_seq
    members = [FastqRead(f"r{i}", parent, b"I" * 750, 40) for i in range(9)]
    calls = []
    align = cp.audit.align_read

    def track(ref, read):
        calls.append(read.read_id)
        return align(ref, read)

    monkeypatch.setattr(cp.audit, "align_read", track)
    clusters = cp.cluster_reads(members, panel, tiles_by_id=_tiles(members))
    assert len(clusters) == 1
    assert calls.count("_qry") == len(members) - 1  # Placement only
    assert all(calls.count(m.read_id) == 1 for m in members)


@pytest.mark.parametrize("regime", ["homogeneous", "singletons"])
def test_1500_reads_one_topology(regime):
    rng = random.Random(721)
    panel = _panel(rng)
    parent = panel[0].full_seq
    reads = []
    for i in range(1500):
        # A common orientation anchor and supplied tiles force one real bucket.
        seq = parent if regime == "homogeneous" else parent[:50] + bytes(rng.choices(b"ACGT", k=700))
        reads.append(FastqRead(str(i), revcomp(seq) if i % 2 else seq, b"I" * 750, 40))
    tiles = _tiles(reads)
    start = perf_counter()
    clusters = cp.cluster_reads(reads, panel, tiles_by_id=tiles)
    elapsed = perf_counter() - start
    print(f"{regime} 1500 x 750 bp: {elapsed:.3f}s")
    assert {c.topology_sig for c in clusters} == {("tile", "ok", "A", "miss")}
    assert {m for c in clusters for m in c.member_ids} == set(tiles)
    if regime == "homogeneous":
        assert len(clusters) == 1 and clusters[0].cluster_size == 1500
        assert clusters[0].consensus_seq == parent
        assert len(clusters[0].member_alignments) == 1500
        assert all(a.cigar == "750M" and a.edit_distance == 0 for a in clusters[0].member_alignments)
    else:
        assert len(clusters) == 1500
        for cl in clusters:
            assert not cl.is_consensus and cl.cluster_size == 1
            raw = reads[int(cl.member_ids[0])]
            oriented = revcomp(raw.sequence) if cl.strand == "-" else raw.sequence
            assert cl.consensus_seq == oriented and cl.consensus_qual == raw.quality
    assert elapsed < 8.0
