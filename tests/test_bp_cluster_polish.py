from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from recomb_eval import (
    bp_cluster_polish as cp,
    error_profile as ep,
)
from recomb_eval.io_preprocess import FastqRead, revcomp
from recomb_eval.reference import load_design_manifest


def _make_panel(seed=2026):
    rng = random.Random(seed)
    slots = [(i, i + 50) for i in range(0, 750, 50)]
    constructs = []
    for idx in range(3):
        seq = bytearray(rng.choice(b"ACGT") for _ in range(750))
        # Ensure distinctive 50-bp window around pos 300 between Parent0 and Parent1
        if idx == 0:
            seq[280:330] = (b"ACGT" * 13)[:50]
        elif idx == 1:
            seq[280:330] = (b"TGCA" * 13)[:50]
        constructs.append(SimpleNamespace(construct_id=f"Parent{idx}", full_seq=bytes(seq), split_coords=slots))
    return constructs


def _noisy_copy(seq: bytes, rng: random.Random, sub=0.07, ins=0.015, dele=0.015, rid="r"):
    out = bytearray()
    qual = bytearray()
    for b in seq:
        r = rng.random()
        if r < dele:
            continue
        if r < dele + ins:
            out.append(rng.choice(b"ACGT"))
            qual.append(41)  # Q8 noisy indel
        if rng.random() < sub:
            out.append(rng.choice([x for x in b"ACGT" if x != b]))
            qual.append(43)  # Q10 low-Q sequencing error
        else:
            out.append(b)
            qual.append(60)  # Q27
    return FastqRead(rid, bytes(out), bytes(qual), round(sum(qual) / len(qual) - 33, 2))


def _cigar_lens(cigar: str) -> tuple[int, int]:
    """Return (ref_len, qry_len) from SAM CIGAR string."""
    r_len = q_len = 0
    for ln, op in re.findall(r"(\d+)([MID])", cigar):
        v = int(ln)
        if op == "M":
            r_len += v
            q_len += v
        elif op == "I":
            q_len += v
        else:
            r_len += v
    return r_len, q_len


def test_singleton_passthrough_and_multicopy_polishing():
    constructs = _make_panel()
    rng = random.Random(101)
    true_seq = constructs[0].full_seq[:300] + constructs[1].full_seq[300:]

    # 1. Singleton read must pass through untouched
    singleton = _noisy_copy(true_seq, rng, sub=0.04, ins=0.005, dele=0.005, rid="single_1")
    cls_s = cp.cluster_reads([singleton], constructs)
    assert len(cls_s) == 1
    assert cls_s[0].cluster_size == 1
    assert cls_s[0].is_consensus is False
    assert cls_s[0].consensus_seq == singleton.sequence
    assert cls_s[0].consensus_qual == singleton.quality

    # 2. 6 noisy copies (~10% error) polish cleanly back to >=99.5% true_seq with higher calibrated Q
    copies = [
        _noisy_copy(true_seq, rng, sub=0.07, ins=0.015, dele=0.015, rid=f"m_{i}")
        for i in range(6)
    ]
    # Flip 2 copies to reverse strand to test orientation normalization
    copies[2] = FastqRead("m_2", revcomp(copies[2].sequence), copies[2].quality[::-1], copies[2].q_mean)
    copies[4] = FastqRead("m_4", revcomp(copies[4].sequence), copies[4].quality[::-1], copies[4].q_mean)

    cls_m = cp.cluster_reads(copies, constructs)
    assert len(cls_m) == 1
    cl = cls_m[0]
    assert cl.cluster_size == 6
    assert cl.is_consensus is True
    assert cl.consensus_seq == true_seq
    assert cl.mean_consensus_error < cl.mean_raw_error * 0.25
    assert len(cl.member_alignments) == 6
    for aln in cl.member_alignments:
        rl, ql = _cigar_lens(aln.cigar)
        assert rl == len(cl.consensus_seq)
        assert ql == len(aln.seq)


def test_anti_merge_preserves_singleton_and_4bp_shifted_breakpoint():
    constructs = _make_panel()
    rng = random.Random(303)

    seq_parent = constructs[0].full_seq
    seq_cut300 = constructs[0].full_seq[:300] + constructs[1].full_seq[300:]
    # At pos 304 vs 300 inside distinct region [280:330]: ACGT vs TGCA differs at all 4 bases [300:304]!
    seq_cut304 = constructs[0].full_seq[:304] + constructs[1].full_seq[304:]

    reads = []
    # 8 copies of parent Parent0
    for i in range(8):
        reads.append(_noisy_copy(seq_parent, rng, sub=0.03, ins=0.005, dele=0.005, rid=f"p0_{i}"))
    # 1 singleton chimera at 300
    reads.append(_noisy_copy(seq_cut300, rng, sub=0.02, ins=0.0, dele=0.0, rid="rare_300"))
    # 4 copies of chimera shifted by just 4 bp to 304
    for i in range(4):
        reads.append(_noisy_copy(seq_cut304, rng, sub=0.02, ins=0.0, dele=0.0, rid=f"shift304_{i}"))

    clusters = cp.cluster_reads(reads, constructs)
    by_member = {mid: cl for cl in clusters for mid in cl.member_ids}

    # Rare singleton MUST remain its own cluster of size 1, never merged into Parent0 or shift304!
    assert by_member["rare_300"].cluster_size == 1
    assert by_member["rare_300"].cluster_id != by_member["shift304_0"].cluster_id
    assert by_member["rare_300"].cluster_id != by_member["p0_0"].cluster_id
    # Shifted 304 copies stay separated from Parent0 and rare_300
    assert {by_member[f"shift304_{i}"].cluster_id for i in range(4)} == {by_member["shift304_0"].cluster_id}
    assert by_member["shift304_0"].cluster_size == 4
    assert by_member["p0_0"].cluster_size == 8


def test_bimodal_cluster_two_pass_split():
    # Direct unit test of _maybe_split_bimodal on 6 high-Q haplotypes differing at 2 close sites
    constructs = _make_panel()
    s_a = bytearray(constructs[0].full_seq[:300] + constructs[1].full_seq[300:])
    s_b = bytearray(s_a)
    s_b[295] = next(x for x in b"ACGT" if x != s_b[295])
    s_b[298] = next(x for x in b"ACGT" if x != s_b[298])
    q = b"I" * len(s_a)
    members = [
        {"id": f"a_{i}", "seq": bytes(s_a), "qual": q} for i in range(3)
    ] + [
        {"id": f"b_{i}", "seq": bytes(s_b), "qual": q} for i in range(3)
    ]
    groups = cp._maybe_split_bimodal(members)
    assert len(groups) == 2
    assert sorted(len(g) for g in groups) == [3, 3]
    id_sets = [set(m["id"] for m in g) for g in groups]
    assert {"a_0", "a_1", "a_2"} in id_sets
    assert {"b_0", "b_1", "b_2"} in id_sets


def test_cluster_cli_and_run_clustered_hmm_smoke():
    constructs = _make_panel()
    rng = random.Random(707)
    seq_chim = constructs[0].full_seq[:300] + constructs[1].full_seq[300:]

    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        manifest = d / "manifest.tsv"
        manifest.write_text(
            "construct_id\tfull_seq\n"
            + "\n".join(f"{c.construct_id}\t{c.full_seq.decode()}" for c in constructs) + "\n",
            encoding="utf-8",
        )
        fq = d / "reads.fastq"
        lines = []
        for i in range(4):
            r = _noisy_copy(seq_chim, rng, sub=0.03, ins=0.005, dele=0.005, rid=f"c_{i}")
            lines.append(f"@{r.read_id}\n{r.sequence.decode()}\n+\n{r.quality.decode()}\n")
        fq.write_text("".join(lines), encoding="utf-8")

        out_fq = d / "consensus.fastq"
        out_cl = d / "clusters.jsonl.gz"
        cp.main(["--manifest", str(manifest), "--fastq", str(fq), "--out-fastq", str(out_fq), "--out-clusters", str(out_cl)])
        loaded = cp.load_clusters_jsonl(out_cl)
        assert len(loaded) == 1
        assert loaded[0].cluster_size == 4

        # Fit tiny V3 profile and verify run_clustered_hmm returns posterior + call
        refs_obj = load_design_manifest(manifest, num_fragments=15, split_points=None)
        ctrl_reads = [
            FastqRead(f"k_{i}", constructs[i % 3].full_seq, b"I" * 750, 40.0)
            for i in range(15)
        ]
        prof3 = ep.fit_from_controls_v3(
            ctrl_reads, refs_obj, labels={f"k_{i}": f"Parent{i % 3}" for i in range(15)}, use_edlib=False,
        )
        res = cp.run_clustered_hmm(loaded, refs_obj.constructs, prof3)
        assert len(res) == 1
        ev = res[0]["events"][0]
        assert ev["status"] == "ok"
        assert ev["native"] == [300, 300]
        assert abs(ev["point"] - 300) <= 1
        assert ev["call"] == "J"
        assert len(ev["posterior"]) >= 1
