import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from recomb_eval import error_profile as ep
from recomb_eval import qc_profile
from recomb_eval.io_preprocess import revcomp


def _make_refs():
    rng = random.Random(101)
    seqs = [bytes(rng.choice(b"ACGT") for _ in range(300)) for _ in range(2)]
    slots = [(i, i + 20) for i in range(0, 300, 20)]
    return [
        SimpleNamespace(construct_id=f"P{i}", full_seq=s, split_coords=slots)
        for i, s in enumerate(seqs)
    ]


def _corrupt(seq: bytes, rng: random.Random, sub_rate=0.03, ins_rate=0.01, del_rate=0.01):
    out = []
    quals = []
    for base in seq:
        r = rng.random()
        if r < del_rate:
            continue
        if r < del_rate + ins_rate:
            out.append(rng.choice(b"ACGT"))
            quals.append(43)  # Q10
        if rng.random() < sub_rate:
            alts = [b for b in b"ACGT" if b != base]
            out.append(rng.choice(alts))
            quals.append(45)  # Q12
        else:
            out.append(base)
            quals.append(63)  # Q30
    return bytes(out), bytes(quals)


def test_fit_from_controls_biopython_and_roundtrip():
    refs = _make_refs()
    rng = random.Random(2026)
    reads = []
    labels = {}
    for i in range(60):
        c = refs[i % 2]
        seq, qual = _corrupt(c.full_seq, rng)
        if i % 3 == 0:
            seq, qual = revcomp(seq), qual[::-1]
        rid = f"ctrl_{i}"
        reads.append(SimpleNamespace(read_id=rid.encode("ascii"), sequence=seq, quality=qual))
        labels[rid] = c.construct_id

    prof = ep.fit_from_controls(reads, refs, labels=labels, use_edlib=False)
    assert prof.format == ep.FORMAT_V2
    assert prof.reads_used == 60
    assert prof.sub_count > 0
    assert sum(prof.ins_by_ctx) > 0
    assert sum(prof.del_by_ctx) > 0
    assert prof.r_indel_global > 0

    for h in range(2):
        # Monotonic decreasing total called error risk via PAVA
        err = [prof.p_sub[h][q] + prof.p_ins[h][q] for q in range(94)]
        assert all(a >= b - 1e-12 for a, b in zip(err, err[1:]))
        for q in range(94):
            assert math.isclose(
                prof.p_match[h][q] + prof.p_sub[h][q] + prof.p_ins[h][q], 1.0, rel_tol=1e-9, abs_tol=1e-9
            )
            assert prof.expected_nll[h][q] > 0
            assert prof.var_nll[h][q] > 0

    digest = ep.error_profile_sha256(prof)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "profile_v2.json"
        ep.save_error_profile(prof, path)
        loaded = ep.load_error_profile(path)
    assert loaded == prof
    assert ep.error_profile_sha256(loaded) == digest

    # Also test nearest-parent without labels
    prof_nearest = ep.fit_from_controls(reads[:20], refs, labels=None, use_edlib=False)
    assert prof_nearest.reads_used == 20


def test_from_qc_profile_v1_upgrade():
    v1 = {
        "format": qc_profile._FORMAT,
        "caveat": qc_profile._CAVEAT,
        "selection": "nearest",
        "controls_sha256": "0" * 64,
        "design_sha256": "1" * 64,
        "labels_sha256": None,
        "reads_seen": 100,
        "reads_used": 100,
        "skipped_ties": 0,
        "query_bases": 50000,
        "substitutions": 500,
        "insertions_by_context": [100, 200],
        "deletions_by_context": [150, 250],
        "brier_before": 0.01,
        "brier_after": 0.009,
        "probabilities": [
            [max(1e-6, min(0.75, 10.0 ** (-q / 10.0))) for q in range(94)],
            [max(1e-6, min(0.75, 1.2 * 10.0 ** (-q / 10.0))) for q in range(94)],
        ],
    }
    v2 = ep.from_qc_profile_v1(v1)
    assert v2.source == "qc_profile_v1"
    assert v2.reads_used == 100
    assert v2.p_del[1] > v2.p_del[0]
    with pytest.raises(ValueError):
        ep.validate_error_profile(
            ep.ErrorProfileV2(**{**v2.__dict__, "p_del": (-0.1, 0.01)})
        )


def test_hp_len_bins():
    import numpy as np

    seq = b"ACGTAAATTTGGGGCCCCCNNN"
    bins = ep.hp_len_bins(seq)
    expected = [0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 0, 0, 0]
    assert np.array_equal(bins, np.array(expected))


def test_fit_from_controls_v3_ti_tv_affine_and_roundtrip():
    refs = _make_refs()
    rng = random.Random(303)
    reads = []
    labels = {}
    ti_map = {ord("A"): ord("G"), ord("G"): ord("A"), ord("C"): ord("T"), ord("T"): ord("C")}
    for i in range(60):
        c = refs[i % 2]
        seq = bytearray()
        qual = bytearray()
        idx = 0
        while idx < len(c.full_seq):
            r = rng.random()
            if r < 0.006:
                # 3-bp block deletion
                idx += 3
                continue
            if r < 0.012:
                # 3-bp block insertion
                for _ in range(3):
                    seq.append(rng.choice(b"ACGT"))
                    qual.append(46)
            base = c.full_seq[idx]
            if rng.random() < 0.04:
                # 85% transition bias
                if rng.random() < 0.85:
                    seq.append(ti_map[base])
                else:
                    seq.append(rng.choice([x for x in b"ACGT" if x not in (base, ti_map[base])]))
                qual.append(45)
            else:
                seq.append(base)
                qual.append(63)
            idx += 1
        s_b, q_b = bytes(seq), bytes(qual)
        if i % 3 == 0:
            s_b, q_b = revcomp(s_b), q_b[::-1]
        rid = f"v3_{i}"
        reads.append(SimpleNamespace(read_id=rid.encode("ascii"), sequence=s_b, quality=q_b))
        labels[rid] = c.construct_id

    prof = ep.fit_from_controls_v3(reads, refs, labels=labels, use_edlib=False)
    assert prof.format == ep.FORMAT_V3
    assert prof.reads_used == 60
    # Transitions A->G (0->2) and G->A (2->0) must clearly exceed transversion A->C (0->1)
    assert prof.sub_matrix[0][2] > prof.sub_matrix[0][1]
    assert prof.sub_matrix[2][0] > prof.sub_matrix[2][1]
    # Multi-base block indels yield substantial extension probabilities
    assert max(prof.p_del_ext) > 0.35
    assert max(prof.p_ins_ext) > 0.35

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "profile_v3.json"
        ep.save_error_profile(prof, path)
        loaded = ep.load_error_profile(path)
    assert loaded == prof

    # Also test as_v3 promotion from V2
    v2 = ep.fit_from_controls(reads[:15], refs, labels={f"v3_{i}": refs[i % 2].construct_id for i in range(15)}, use_edlib=False)
    promoted = ep.as_v3(v2)
    assert promoted.format == ep.FORMAT_V3


def test_fit_from_controls_v3_semiglobal_adapters():
    refs = _make_refs()
    rng = random.Random(909)
    reads = []
    labels = {}
    for i in range(30):
        c = refs[i % 2]
        core_s, core_q = _corrupt(c.full_seq, rng, sub_rate=0.015, ins_rate=0.005, del_rate=0.005)
        left_adp = bytes(rng.choice(b"ACGT") for _ in range(35))
        right_adp = bytes(rng.choice(b"ACGT") for _ in range(40))
        seq = left_adp + core_s + right_adp
        qual = b"I" * 35 + core_q + b"I" * 40
        if i % 2 == 1:
            seq, qual = revcomp(seq), qual[::-1]
        rid = f"adp_{i}"
        reads.append(SimpleNamespace(read_id=rid.encode("ascii"), sequence=seq, quality=qual))
        labels[rid] = c.construct_id

    prof = ep.fit_from_controls_v3(reads, refs, labels=labels, semiglobal=True)
    assert prof.reads_used == 30
    # Overhangs (75 bp per read * 30 = 2250 bp) must NOT be counted as insertions!
    assert sum(prof.ins_bases_by_ctx) < 200
    assert prof.r_indel_global < 0.03

