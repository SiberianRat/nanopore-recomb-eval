import random
from types import SimpleNamespace

from recomb_eval import (
    bp_fusion_v2 as fv2,
    bp_walk as walk,
    bp_walk_cli as old,
    bp_walk_cut as cut,
    bp_walk_points as pts,
    bp_walk_review as review,
    error_profile as ep,
)
from recomb_eval.bp_fusion_tiles import build as build_tile
from recomb_eval.params import legacy_v041


def _panel_refs_and_profile():
    rng = random.Random(2026)
    slots = [(i, i + 50) for i in range(0, 750, 50)]
    constructs = []
    for idx in range(3):
        cid = f"Parent{idx}"
        seq = bytearray(rng.choice(b"ACGT") for _ in range(750))
        # Ensure sharp unique boundary sequence at slot 4 (200) between Parent0 and Parent1
        if idx == 0:
            seq[195:205] = b"ACGTACGTAC"
        elif idx == 1:
            seq[195:205] = b"TGCATGCATG"
        constructs.append(SimpleNamespace(construct_id=cid, full_seq=bytes(seq), split_coords=slots))

    # Corrupt controls cleanly to fit ErrorProfileV3
    reads = []
    labels = {}
    for k in range(30):
        c = constructs[k % 3]
        s = bytearray()
        q = bytearray()
        for b in c.full_seq:
            if rng.random() < 0.01:
                s.append(rng.choice([x for x in b"ACGT" if x != b]))
                q.append(48)
            else:
                s.append(b)
                q.append(68)
        rid = f"c_{k}"
        reads.append(SimpleNamespace(read_id=rid.encode("ascii"), sequence=bytes(s), quality=bytes(q)))
        labels[rid] = c.construct_id
    prof3 = ep.fit_from_controls_v3(reads, constructs, labels=labels, use_edlib=False)
    return constructs, {c.construct_id: c for c in constructs}, prof3


def _fake_tile(genes, matrix, best_gene, status="full_length", chimeric=False, geneA="Parent0", geneB="Parent0", missing=None, improvement=0):
    call = SimpleNamespace(
        status=status, strand="+", best_gene=best_gene,
        E_single=0, E_split=0, improvement=improvement,
        chimeric=chimeric, geneA=geneA, geneB=geneB, junction=0,
        insert_len=750, missing_slots=missing or [],
    )
    return build_tile(call, genes, matrix)


def test_classify_junction_call_variants():
    assert fv2.classify_junction_call({"status": "high_cost"}) == "U"
    assert fv2.classify_junction_call({
        "status": "ok", "native_junction": True, "equiv_width": 1,
        "hpd_has_junction": True, "hpd_has_internal": False,
        "junction_mass": 0.98, "gof_z": 0.5,
    }) == "J"
    # Aliased boundary (hpd_has_internal=True) -> "B", never "J"!
    assert fv2.classify_junction_call({
        "status": "ok", "native_junction": True, "equiv_width": 5,
        "hpd_has_junction": True, "hpd_has_internal": True,
        "junction_mass": 0.0, "gof_z": 0.5,
    }) == "B"
    assert fv2.classify_junction_call({
        "status": "ok", "native_junction": False, "equiv_width": 1,
        "hpd_has_junction": False, "hpd_has_internal": True,
        "junction_mass": 0.0, "gof_z": 0.5,
    }) == "I"


def test_baseline_relocalization_and_negative_glrt(monkeypatch):
    constructs, refs, prof3 = _panel_refs_and_profile()
    old._init(constructs, False)
    rank = dict(version=review.VERSION, n=1, weights=[0.0] * review.NF)
    seed_idx = fv2.SpacedSeedIndex(refs)
    genes = sorted(refs)

    # 1. Baseline event 4bp off true sharp boundary at 200 (Parent0 -> Parent1)
    seq_chim = refs["Parent0"].full_seq[:200] + refs["Parent1"].full_seq[200:]
    q_chim = b"I" * len(seq_chim)
    read_chim = SimpleNamespace(read_id=b"chim1", sequence=seq_chim, quality=q_chim)
    ev_base = {
        "left": "Parent0", "right": "Parent1", "point": 196, "ranges": [[194, 198]],
        "raw_ranges": [[194, 198]], "native": [196, 196], "call": "I",
        "kind": "ordered", "status": "ok", "raw_support": None,
    }
    x_chim = dict(
        id="chim1", length=len(seq_chim), reason="ok", base_strand="+",
        recovered=dict(id="chim1", strand="+", selection=dict(
            base_state="D", source="baseline", donors=["Parent0", "Parent1"],
            events=[ev_base], official_change=False, strand_conflict=False, confidence=None,
        )),
    )
    mat_chim = [[0, 12, 12]] * 4 + [[12, 0, 12]] * 11
    t_chim = _fake_tile(genes, mat_chim, "Parent1", chimeric=True, geneA="Parent0", geneB="Parent1", improvement=12)
    t_chim.update(id="chim1", length=len(seq_chim))

    out_chim = fv2.process_v2(x_chim, t_chim, read_chim, rank, prof3, seed_index=seed_idx)
    ev_out = out_chim["integrated"]["selection"]["events"][0]
    assert ev_out["point"] == 200
    assert ev_out["native"] == [200, 200]
    assert ev_out["call"] == "J"

    # 2. Clean single-parent negative read promoted U -> N via GLRT
    seq_neg = refs["Parent2"].full_seq
    read_neg = SimpleNamespace(read_id=b"neg1", sequence=seq_neg, quality=b"I" * len(seq_neg))
    x_neg = dict(
        id="neg1", length=len(seq_neg), reason="ok", base_strand="+",
        recovered=dict(id="neg1", strand="+", selection=dict(
            base_state="U", source="baseline", donors=[], events=[],
            official_change=False, strand_conflict=False, confidence=None,
        )),
    )
    mat_neg = [[12, 12, 0]] * 15
    t_neg = _fake_tile(genes, mat_neg, "Parent2", chimeric=False, improvement=0)
    t_neg.update(id="neg1", length=len(seq_neg))
    out_neg = fv2.process_v2(x_neg, t_neg, read_neg, rank, prof3, seed_index=seed_idx)
    assert out_neg["fused_state"] == "N"
    assert out_neg["route"] == "single_parent_glrt"
    assert out_neg["single_parent_donor"] == "Parent2"

    # 3. True chimera MUST NOT be promoted U -> N even if forced into U pre-state
    x_guard = dict(
        id="chim1", length=len(seq_chim), reason="ok", base_strand="+",
        recovered=dict(id="chim1", strand="+", selection=dict(
            base_state="U", source="baseline", donors=[], events=[],
            official_change=False, strand_conflict=False, confidence=None,
        )),
    )
    out_guard = dict(
        id="chim1", fused_state="U", professor=False, advantage=0,
        mean_error=0.001, rejection=None,
        reliable_slots={"Parent0": 10},
        integrated={"selection": {"donors": []}},
    )
    t_false_neg = _fake_tile(genes, [[12, 0, 12]] * 15, "Parent1", chimeric=False, improvement=0)
    assert fv2.maybe_call_negative_glrt(out_guard, t_false_neg, read_chim, refs, prof3) is False
    assert out_guard["fused_state"] == "U"


def test_fuzzy_tile_and_gapped_chimera_recovery():
    constructs, refs, prof3 = _panel_refs_and_profile()
    old._init(constructs, False)
    rank = dict(version=review.VERSION, n=1, weights=[0.0] * review.NF)
    seed_idx = fv2.SpacedSeedIndex(refs)
    genes = sorted(refs)
    rng = random.Random(88)

    # 1. Exact 9-mer markers destroyed every 8 bp (SNP every 8th bp) so walk/9-mer fails, yet spaced 11-mer works!
    raw_chim = bytearray(refs["Parent0"].full_seq[:300] + refs["Parent1"].full_seq[300:])
    for i in range(4, len(raw_chim), 9):
        raw_chim[i] = next(b for b in b"ACGT" if b != raw_chim[i])
    seq_fz = bytes(raw_chim)
    q_fz = b"0" * len(seq_fz)  # Q15 (~3.1% mean error)
    read_fz = SimpleNamespace(read_id=b"fz1", sequence=seq_fz, quality=q_fz)
    x_fz = dict(
        id="fz1", length=len(seq_fz), reason="ok", base_strand="+",
        recovered=dict(id="fz1", strand="+", selection=dict(
            base_state="U", source="baseline", donors=[], events=[],
            official_change=False, strand_conflict=False, confidence=None,
        )),
    )
    mat_fz = [[4, 15, 15]] * 6 + [[15, 4, 15]] * 9
    t_fz = _fake_tile(genes, mat_fz, "Parent0", status="full_length", chimeric=False, improvement=20)
    t_fz.update(id="fz1", length=len(seq_fz))
    out_fz = fv2.process_v2(x_fz, t_fz, read_fz, rank, prof3, seed_index=seed_idx)
    assert out_fz["fused_state"] == "D"
    assert out_fz["route"] == "joint_ordered_fuzzy"
    assert out_fz["integrated"]["selection"]["donors"] == ["Parent0", "Parent1"]

    # 2. Gapped chimera: Parent0[0:300] + Parent1[400:750] (missing slots 7 and 8 -> 1-based [7, 8])
    seq_gap = refs["Parent0"].full_seq[:300] + refs["Parent1"].full_seq[400:]
    q_gap = b"I" * len(seq_gap)
    read_gap = SimpleNamespace(read_id=b"gap1", sequence=seq_gap, quality=q_gap)
    x_gap = dict(
        id="gap1", length=len(seq_gap), reason="ok", base_strand="+",
        recovered=dict(id="gap1", strand="+", selection=dict(
            base_state="U", source="baseline", donors=[], events=[],
            official_change=False, strand_conflict=False, confidence=None,
        )),
    )
    mat_gap = [[0, 14, 14]] * 6 + [[16, 16, 16]] * 2 + [[14, 0, 14]] * 7
    t_gap = _fake_tile(
        genes, mat_gap, "Parent1", status="gapped_chimera",
        chimeric=True, geneA="Parent0", geneB="Parent1", missing=[7, 8], improvement=30,
    )
    t_gap.update(id="gap1", length=len(seq_gap))
    out_gap = fv2.process_v2(x_gap, t_gap, read_gap, rank, prof3, seed_index=seed_idx)
    assert out_gap["fused_state"] == "D"
    assert out_gap["route"] == "joint_gapped"
    assert out_gap["integrated"]["selection"]["donors"] == ["Parent0", "Parent1"]

    # 3. Single-parent internal deletion read with missing=[7, 8] MUST NOT trigger joint_gapped!
    seq_intdel = refs["Parent0"].full_seq[:300] + refs["Parent0"].full_seq[400:]
    read_intdel = SimpleNamespace(read_id=b"id1", sequence=seq_intdel, quality=b"I" * len(seq_intdel))
    x_id = dict(
        id="id1", length=len(seq_intdel), reason="ok", base_strand="+",
        recovered=dict(id="id1", strand="+", selection=dict(
            base_state="U", source="baseline", donors=[], events=[],
            official_change=False, strand_conflict=False, confidence=None,
        )),
    )
    mat_id = [[0, 14, 14]] * 6 + [[16, 16, 16]] * 2 + [[0, 14, 14]] * 7
    t_id = _fake_tile(genes, mat_id, "Parent0", status="gapped_chimera", chimeric=False, missing=[7, 8], improvement=0)
    t_id.update(id="id1", length=len(seq_intdel))
    out_id = fv2.process_v2(x_id, t_id, read_intdel, rank, prof3, seed_index=seed_idx)
    assert out_id["fused_state"] != "D"


def test_cli_flags_wiring_smoke(monkeypatch):
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from recomb_eval import bp_fusion, bp_fusion_cal, bp_walk_cli, bp_walk_review
    from recomb_eval.params import save_json

    constructs, refs, prof3 = _panel_refs_and_profile()
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        manifest = d / "manifest.tsv"
        # Build tiny valid manifest matching constructs
        lines = ["construct_id\tfull_seq"]
        for c in constructs:
            lines.append(f"{c.construct_id}\t{c.full_seq.decode()}")
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

        fq = d / "reads.fastq"
        seq = (refs["Parent0"].full_seq[:200] + refs["Parent1"].full_seq[200:]).decode()
        q = "I" * len(seq)
        fq.write_text(f"@r1\n{seq}\n+\n{q}\n", encoding="utf-8")

        ep_path = d / "ep3.json"
        ep.save_error_profile(prof3, ep_path)
        par_path = d / "params.json"
        save_json(legacy_v041(), par_path)
        rank_path = d / "rank.json"
        rank_path.write_text(json.dumps({"version": review.VERSION, "n": 1, "weights": [0.0] * review.NF}), encoding="utf-8")

        # 1. bp_walk_cli with --cut-model hmm --error-profile --params
        walk_out = d / "walk.jsonl"
        bp_walk_cli.main([
            "--manifest", str(manifest), "--fastq", str(fq), "--out", str(walk_out),
            "--params", str(par_path), "--error-profile", str(ep_path), "--cut-model", "hmm",
        ])
        assert walk_out.exists() and json.loads(walk_out.read_text().strip())["id"] == "r1"

        # 2. bp_walk_review with --cut-model hmm
        pred_path = d / "pred.jsonl"
        comp = json.loads(walk_out.read_text().strip())
        comp["selection"]["base_state"] = "U"
        pred_row = {"id": "r1", "length": len(seq), "base_strand": "+", "reason": "ordered_panel_structure",
                    "complete": comp}
        pred_path.write_text(json.dumps(pred_row) + "\n", encoding="utf-8")
        rev_out = d / "rev.jsonl"
        bp_walk_review.main([
            "--manifest", str(manifest), "--fastq", str(fq), "--pred", str(pred_path),
            "--rank", str(rank_path), "--out", str(rev_out),
            "--params", str(par_path), "--error-profile", str(ep_path), "--cut-model", "hmm",
        ])
        assert rev_out.exists()

        # 3. bp_fusion with --v2-fusion --error-profile
        tiles_path = d / "tiles.jsonl"
        mat = [[0, 12, 12]] * 4 + [[12, 0, 12]] * 11
        t_row = _fake_tile(sorted(refs), mat, "Parent1", chimeric=True, geneA="Parent0", geneB="Parent1", improvement=12)
        t_row.update(id="r1", length=len(seq))
        tiles_path.write_text(json.dumps(t_row) + "\n", encoding="utf-8")
        fus_out = d / "fusion.jsonl"
        bp_fusion.main([
            "--manifest", str(manifest), "--fastq", str(fq), "--review", str(rev_out),
            "--tiles", str(tiles_path), "--rank", str(rank_path), "--out", str(fus_out),
            "--params", str(par_path), "--error-profile", str(ep_path), "--v2-fusion",
        ])
        f_res = json.loads(fus_out.read_text().strip())
        assert f_res["fused_state"] == "D"
        assert f_res["integrated"]["selection"]["events"][0]["call"] in ("J", "B", "I", "U")

        # 4. bp_fusion_cal with --cal-v2 fit + apply checks arg parsing cleanly
        import pytest
        with pytest.raises(SystemExit):
            bp_fusion_cal.main(["fit", "--help"])

