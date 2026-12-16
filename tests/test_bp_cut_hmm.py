import random
from types import SimpleNamespace

from recomb_eval import bp_cut_hmm as hmm
from recomb_eval import error_profile as ep


def _synthetic_profile(r_sub=0.01, r_ins=0.005, r_del=0.005):
    refs = [
        SimpleNamespace(
            construct_id="R0",
            full_seq=b"ACGT" * 60,
            split_coords=[(i, i + 16) for i in range(0, 240, 16)],
        )
    ]
    rng = random.Random(77)
    reads = []
    for k in range(30):
        seq = bytearray()
        qual = bytearray()
        for b in refs[0].full_seq:
            if rng.random() < r_del:
                continue
            if rng.random() < r_ins:
                seq.append(rng.choice(b"ACGT"))
                qual.append(48)
            if rng.random() < r_sub:
                seq.append(rng.choice([x for x in b"ACGT" if x != b]))
                qual.append(48)
            else:
                seq.append(b)
                qual.append(63)
        reads.append(SimpleNamespace(read_id=f"r{k}".encode("ascii"), sequence=bytes(seq), quality=bytes(qual)))
    return ep.fit_from_controls(reads, refs, labels={f"r{k}": "R0" for k in range(30)}, use_edlib=False)


def _hmm_case(read=b"TTGGGG", lp=b"T" * 750, rp=b"G" * 750, y=200, x=None, width=18, qual=None):
    slots = [(p, p + 50) for p in range(0, 750, 50)]
    x = y + len(read) if x is None else x
    refs = {
        "A": SimpleNamespace(full_seq=lp, split_coords=slots),
        "B": SimpleNamespace(full_seq=rp, split_coords=slots),
    }
    seq = lp[y - width:y] + read + rp[x:x + width]
    a = dict(donor="A", start=0, end=width, x=y - width, y=y, count=2)
    b = dict(donor="B", start=width + len(read), end=len(seq), x=x, y=x + width, count=2)
    if qual is None:
        qual = b"I" * len(seq)
    return refs, seq, qual, a, b


def _in_ranges(pt, ranges):
    return any(lo <= pt <= hi for lo, hi in ranges)


def test_hmm_exact_and_hpd_nesting():
    prof = _synthetic_profile()
    refs, seq, qual, a, b = _hmm_case()
    r99 = hmm.localize_hmm(refs, seq, qual, a, b, prof, hpd_mass=0.99)
    r90 = hmm.localize_hmm(refs, seq, qual, a, b, prof, hpd_mass=0.90)
    assert r99["status"] == "ok" and r99["kind"] == "ordered"
    assert r99["point"] == 20
    assert r99["native"] == [202, 202]
    assert r90["point"] == 20
    pts99 = {p for lo, hi in r99["ranges"] for p in range(lo, hi + 1)}
    pts90 = {p for lo, hi in r90["ranges"] for p in range(lo, hi + 1)}
    assert pts90 <= pts99
    assert r99["gof_z"] < 3.0


def test_hmm_indel_and_anchor_relaxation():
    prof = _synthetic_profile()
    # Indel on left arm (inserted base at read pos 18+4=22 has realistic low Q='0' (Q15))
    lp = b"T" * 200 + b"ACGTAC" + b"T" * 544
    q_indel = bytearray(b"I" * (36 + 11))
    q_indel[22] = ord("0")
    refs, seq, qual, a, b = _hmm_case(read=b"ACGTTACGGGG", lp=lp, qual=bytes(q_indel))
    res = hmm.localize_hmm(refs, seq, qual, a, b, prof, hpd_mass=0.99)
    assert res["status"] == "ok"
    assert res["point"] == 25

    # True cut placed 3 bp INSIDE anchor a (at position 15 while a['end'] == 18):
    # lp and rp share distinct non-T/G sequence around 195..200 vs 200..210
    rng = random.Random(19)
    lp_u = bytes(rng.choice(b"ACGT") for _ in range(750))
    rp_u = bytes(rng.choice(b"ACGT") for _ in range(750))
    # True junction at lp_u[:197] + rp_u[197:], while anchor a covers lp_u[180:200] with last 3 bases matching rp_u
    lp_u = lp_u[:197] + rp_u[197:200] + lp_u[200:]
    seq_u = lp_u[180:200] + rp_u[200:220]  # read[:17]=lp_u[180:197], read[17:]=rp_u[200:220]?? Wait:
    # Make read exactly lp_u[180:197] + rp_u[197:220], so read[17:20] == rp_u[197:200] == lp_u[197:200]
    # Anchor a has end=20 (y=200), anchor b has start=23 (x=203) -> true cut 17 is inside [11, 20]!
    seq_u = lp_u[180:197] + rp_u[197:223]
    refs_u = {
        "A": SimpleNamespace(full_seq=lp_u, split_coords=[(p, p + 50) for p in range(0, 750, 50)]),
        "B": SimpleNamespace(full_seq=rp_u, split_coords=[(p, p + 50) for p in range(0, 750, 50)]),
    }
    a_u = dict(donor="A", start=0, end=20, x=180, y=200, count=2)
    b_u = dict(donor="B", start=23, end=43, x=203, y=223, count=2)
    q_u = b"I" * len(seq_u)

    strict = hmm.localize_hmm(refs_u, seq_u, q_u, a_u, b_u, prof, anchor_relax_bp=0)
    relaxed = hmm.localize_hmm(refs_u, seq_u, q_u, a_u, b_u, prof, anchor_relax_bp=6)
    assert not _in_ranges(17, strict["ranges"])
    assert _in_ranges(17, relaxed["ranges"])


def test_hmm_adaptive_drift_and_gof_rejection():
    prof = _synthetic_profile()
    assert hmm.adaptive_drift(20, 0.01) == 7
    assert hmm.adaptive_drift(200, 0.10) > 20

    # Random corrupted segment with high Q should trigger GoF high_cost
    rng = random.Random(555)
    corrupt_read = bytes(rng.choice(b"ACGT") for _ in range(40))
    refs, seq, qual, a, b = _hmm_case(read=corrupt_read, qual=b"I" * (36 + 40))
    bad = hmm.localize_hmm(refs, seq, qual, a, b, prof, gof_z_max=6.0)
    assert bad["status"] == "high_cost"
    assert bad["gof_z"] > 6.0

    # Same corrupted bases at very low Q (Q5='&') have much higher expected NLL -> lower gof_z
    lowq = b"I" * 18 + b"&" * 40 + b"I" * 18
    low_res = hmm.localize_hmm(refs, seq, lowq, a, b, prof, gof_z_max=None)
    assert low_res["gof_z"] < bad["gof_z"]


def _synthetic_v3_profile():
    rng = random.Random(77)
    refs = [
        SimpleNamespace(
            construct_id="R0",
            full_seq=bytes(rng.choice(b"ACGT") for _ in range(240)),
            split_coords=[(i, i + 16) for i in range(0, 240, 16)],
        )
    ]
    reads = []
    for k in range(30):
        seq = bytearray()
        qual = bytearray()
        idx = 0
        while idx < len(refs[0].full_seq):
            if rng.random() < 0.005:
                idx += 2
                continue
            b = refs[0].full_seq[idx]
            if rng.random() < 0.005:
                seq.append(rng.choice(b"ACGT"))
                qual.append(48)
            if rng.random() < 0.01:
                seq.append(rng.choice([x for x in b"ACGT" if x != b]))
                qual.append(48)
            else:
                seq.append(b)
                qual.append(63)
            idx += 1
        reads.append(SimpleNamespace(read_id=f"r{k}".encode("ascii"), sequence=bytes(seq), quality=bytes(qual)))
    return ep.fit_from_controls_v3(reads, refs, labels={f"r{k}": "R0" for k in range(30)}, use_edlib=False)


def test_affine_v3_equiv_junction_and_localize_around_cut():
    prof3 = _synthetic_v3_profile()
    rng = random.Random(42)
    lp = bytearray(rng.choice(b"ACGT") for _ in range(750))
    rp = bytearray(rng.choice(b"ACGT") for _ in range(750))
    # Force non-identical unique bases immediately around slot boundary 200 (equiv_width == 1)
    lp[195:205] = b"ACGTACGTAC"
    rp[195:205] = b"TGCATGCATG"
    slots = [(p, p + 50) for p in range(0, 750, 50)]
    refs = {
        "A": SimpleNamespace(full_seq=bytes(lp), split_coords=slots),
        "B": SimpleNamespace(full_seq=bytes(rp), split_coords=slots),
    }

    # Boundary chimera exactly at 200
    seq_j = bytes(lp[160:200] + rp[200:240])
    q_j = b"I" * len(seq_j)
    a_j = dict(donor="A", start=0, end=20, x=160, y=180, count=2)
    b_j = dict(donor="B", start=60, end=80, x=220, y=240, count=2)
    res_j = hmm.localize_hmm(refs, seq_j, q_j, a_j, b_j, prof3, hpd_mass=0.99, affine=True)
    assert res_j["status"] == "ok"
    assert res_j["point"] == 40
    assert res_j["native"] == [200, 200]
    assert res_j["native_junction"] is True
    assert res_j["equiv_width"] == 1
    assert res_j["junction_mass"] > 0.95
    assert res_j["hpd_has_internal"] is False

    # Now make an aliased boundary where lp[196:204] == rp[196:204] -> equiv_width >= 9!
    lp_al = bytearray(lp)
    rp_al = bytearray(rp)
    lp_al[196:204] = b"ACGTACGT"
    rp_al[196:204] = b"ACGTACGT"
    refs_al = {
        "A": SimpleNamespace(full_seq=bytes(lp_al), split_coords=slots),
        "B": SimpleNamespace(full_seq=bytes(rp_al), split_coords=slots),
    }
    seq_al = bytes(lp_al[160:200] + rp_al[200:240])
    res_al = hmm.localize_hmm(refs_al, seq_al, q_j, a_j, b_j, prof3, hpd_mass=0.99, affine=True)
    assert res_al["status"] == "ok"
    assert res_al["equiv_width"] >= 9
    assert res_al["hpd_has_internal"] is True
    assert res_al["hpd_has_junction"] is True
    assert res_al["junction_mass"] < 0.05

    # Test localize_around_cut starting 4 bp off (approx_point=36, approx_native=[196, 196])
    refined = hmm.localize_around_cut(
        refs, seq_j, q_j, "A", "B", 36, [196, 196], "ordered", prof3,
    )
    assert refined["status"] == "ok"
    assert refined["point"] == 40
    assert refined["native"] == [200, 200]
    assert refined["junction_mass"] > 0.90

    # Test single-parent HMM likelihood separation
    ll_match, z_match = hmm.score_single_parent_hmm(refs["A"].full_seq, b"I" * 750, refs["A"].full_seq, prof3)
    ll_wrong, z_wrong = hmm.score_single_parent_hmm(refs["A"].full_seq, b"I" * 750, refs["B"].full_seq, prof3)
    assert ll_match > ll_wrong + 50.0
    assert z_match < 2.0 and z_wrong > 10.0

