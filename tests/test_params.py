import dataclasses
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

from recomb_eval import (
    bp_fusion as fusion,
    bp_fusion_cal as fusion_cal,
    bp_walk_cut as cut,
    bp_walk_points as pts,
    bp_walk_review as review,
    read_qc,
    slot_chain,
)
from recomb_eval.params import (
    LEGACY_V041,
    CutModelParams,
    PipelineParams,
    from_dict,
    legacy_v041,
    load_json,
    params_sha256,
    save_json,
    to_dict,
    validate_params,
)


def _cut_case(read=b"TTGGGG", lp=b"T" * 750, rp=b"G" * 750, y=200, x=None, width=18, qual=None):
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


def test_params_serialization_and_validation():
    p = legacy_v041()
    assert p == LEGACY_V041
    d = to_dict(p)
    assert from_dict(d) == p
    digest = params_sha256(p)
    with TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "params.json"
        save_json(p, out)
        loaded = load_json(out)
        assert loaded == p
        assert params_sha256(loaded) == digest
        bad = json.loads(out.read_text(encoding="utf-8"))
    bad["cut_model"]["prob_e_min"] = 0.5
    with pytest.raises(ValueError):
        from_dict(bad)

    with pytest.raises(ValueError):
        validate_params(dataclasses.replace(p, schema_version="params-v999"))

    with pytest.raises(ValueError):
        validate_params(
            dataclasses.replace(p, cut_model=dataclasses.replace(p.cut_model, drift=-1))
        )


def test_legacy_equivalence_across_modules(monkeypatch):
    p = legacy_v041()

    # 1. bp_walk_cut.locate
    refs, seq, qual, a, b = _cut_case(read=b"TACCGG", qual=b"I" * 18 + b"!!" + b"I" * 22)
    assert cut.locate(refs, seq, qual, a, b) == cut.locate(refs, seq, qual, a, b, params=p)

    # 2. bp_walk_points.process & bp_walk_review.process
    event = cut.locate(refs, seq, qual, a, b)
    sel = dict(source="walk_candidate", donors=["A", "B"], events=[event], official_change=False)
    complete = dict(id="r1", blocks=[a, b], events=[event], selection=sel, strand="+")
    pred = dict(id="r1", length=len(seq), complete=complete, audit={"integrity": "consistent"},
                base_strand="+", reason="ordered_panel_structure")
    read = SimpleNamespace(read_id=b"r1", sequence=seq, quality=qual)
    assert pts.process(pred, read, refs) == pts.process(pred, read, refs, params=p)

    rank = dict(version=review.VERSION, n=1, weights=[0.1] * review.NF)
    # Minimal mock walk for review._recover check
    monkeypatch.setattr(review.old, "_walk", SimpleNamespace(refs=refs, panel=SimpleNamespace(unique={})))
    assert review.process(pred, read, refs, rank) == review.process(pred, read, refs, rank, params=p)

    # 3. bp_fusion.process
    genes = ["A", "B"]
    m = [[0, 8]] * 7 + [[8, 0]] * 8
    x = dict(id="r1", length=len(seq), reason="qc", base_strand="+", recovered=dict(
        id="r1", strand="+", selection=dict(base_state="U", source="baseline", donors=[], events=[],
                                            strand_conflict=False, confidence=None)
    ))
    t = dict(id="r1", length=len(seq), genes=genes, matrix=m, strand="+", status="full_length",
             chimeric=True, improvement=24, geneA="A", geneB="B", profile=[["A", "B", 1]] * 14)
    assert fusion.process(x, t, read, rank) == fusion.process(x, t, read, rank, params=p)

    # 4. bp_fusion_cal.annotate
    coords = {g: [(0, 20), (20, 42)] for g in genes}
    cal_row = dict(
        id="r1", length=len(seq), fused_state="U", route="none", low_quality=False, professor=True,
        status="full_length", advantage=4, reliable_slots={"A": 3, "B": 2}, teacher_agreement=False,
        integrated=dict(id="r1", strand="+", selection=dict(
            source="walk_candidate", donors=["A", "B"], events=[
                dict(left="A", right="B", point=20, point_confidence=0.8, identifiability="local_unique", kind="ordered")
            ]
        )),
        event_context=[dict(left="A", right="B", left_reliable_slots=3, right_reliable_slots=2,
                            professor_pair=True, split_margin=1)],
    )
    truth_rows = [
        dict(id=f"t{i}", length=len(seq), strand="+", blocks=[dict(donor="A"), dict(donor="B")],
             events=[dict(left="A", right="B", cut=20, native=[10, 25])])
        for i in range(20)
    ]
    pred_rows = [dict(cal_row, id=f"t{i}", integrated=dict(cal_row["integrated"], id=f"t{i}")) for i in range(20)]
    model = fusion_cal.fit(iter(pred_rows), iter(truth_rows), coords)
    assert fusion_cal.annotate(cal_row, model) == fusion_cal.annotate(cal_row, model, params=p)

    # 5. read_qc._quality
    probs = np.full(120, 0.01)
    out_a, out_b = {}, {}
    read_qc._quality(out_a, probs, 49.0)
    read_qc._quality(out_b, probs, 49.0, p.qc)
    assert out_a == out_b

    # 6. slot_chain._strong
    for d in range(0, 15):
        for span in range(30, 52):
            assert slot_chain._strong(d, d + 2, span, 50) == slot_chain._strong(d, d + 2, span, 50, p.path_fusion)


def test_cut_model_four_usages_decoupled():
    base = legacy_v041()

    # Case A: high-Q single mismatch (no indels) -> lowering mismatch_cap to 2 changes cost, ins/del do not
    refs, seq, qual, a, b = _cut_case(read=b"C" + b"G" * 5, qual=b"I" * 42)
    b0, _ = cut._arm(seq[18:24], qual[18:24], refs["B"].full_seq[200:210], base.cut_model)
    p_cap = dataclasses.replace(base.cut_model, mismatch_cap=2)
    b_cap, _ = cut._arm(seq[18:24], qual[18:24], refs["B"].full_seq[200:210], p_cap)
    p_ins = dataclasses.replace(base.cut_model, ins_penalty=9)
    b_ins, _ = cut._arm(seq[18:24], qual[18:24], refs["B"].full_seq[200:210], p_ins)
    p_del = dataclasses.replace(base.cut_model, del_penalty=9)
    b_del, _ = cut._arm(seq[18:24], qual[18:24], refs["B"].full_seq[200:210], p_del)
    assert b0[6][0] == 4
    assert b_cap[6][0] == 2
    assert b_ins[6][0] == 4
    assert b_del[6][0] == 4

    # Case B: insertion-only read base ('A' inserted inside G*5) -> lowering ins_penalty to 2 changes cost, del does not
    p_ins2 = dataclasses.replace(base.cut_model, ins_penalty=2)
    p_del2 = dataclasses.replace(base.cut_model, del_penalty=2)
    b_arm_ins0, _ = cut._arm(b"GGAGGG", b"I" * 6, refs["B"].full_seq[200:210], base.cut_model)
    b_arm_ins2, _ = cut._arm(b"GGAGGG", b"I" * 6, refs["B"].full_seq[200:210], p_ins2)
    b_arm_del2, _ = cut._arm(b"GGAGGG", b"I" * 6, refs["B"].full_seq[200:210], p_del2)
    assert b_arm_ins0[6][0] == 4
    assert b_arm_ins2[6][0] == 2
    assert b_arm_del2[6][0] == 4

    # Case C: deletion-only missing ref base ('A' deleted in read) -> lowering del_penalty to 2 changes cost, ins does not
    lp_del = b"T" * 202 + b"A" + b"T" * 547
    b_del0, _ = cut._arm(b"TTTTT", b"I" * 5, lp_del[200:210], base.cut_model)
    b_del_i2, _ = cut._arm(b"TTTTT", b"I" * 5, lp_del[200:210], p_ins2)
    b_del_d2, _ = cut._arm(b"TTTTT", b"I" * 5, lp_del[200:210], p_del2)
    assert b_del0[5][0] == 4
    assert b_del_i2[5][0] == 4
    assert b_del_d2[5][0] == 2

    # Case D: segment_reject_scale vs candidate_tolerance
    # 3 high-Q mismatches in 10 bp -> optimum = 12 > 4 * max(2, 10/5)=8 (high_cost); with reject_scale=7 -> 14 -> ok!
    refs_d, seq_d, qual_d, a_d, b_d = _cut_case(read=b"TTTTACCGGG")
    hit_default = cut.locate(refs_d, seq_d, qual_d, a_d, b_d, params=base)
    assert hit_default["status"] == "high_cost"
    p_relax_rej = dataclasses.replace(
        base, cut_model=dataclasses.replace(base.cut_model, segment_reject_scale=7.0)
    )
    hit_rej = cut.locate(refs_d, seq_d, qual_d, a_d, b_d, params=p_relax_rej)
    assert hit_rej["status"] == "ok"

    # Case E: candidate_tolerance only narrows/widens reported ranges without altering segment_reject
    refs_e, seq_e, qual_e, a_e, b_e = _cut_case(read=b"TTGGGG")
    hit_tol4 = cut.locate(refs_e, seq_e, qual_e, a_e, b_e, params=base)
    p_tol0 = dataclasses.replace(
        base, cut_model=dataclasses.replace(base.cut_model, candidate_tolerance=0)
    )
    hit_tol0 = cut.locate(refs_e, seq_e, qual_e, a_e, b_e, params=p_tol0)
    assert hit_tol4["ranges"] == [[19, 21]]
    assert hit_tol0["ranges"] == [[20, 20]]


def test_slot_chain_75pct_span_redundancy():
    # Exhaustive verification: for size in [8, 51] (covering 48-51 bp panel slots),
    # d <= min(12, max(2, size // 4)) and any valid infix span >= size - d
    # automatically satisfies span >= ceil(0.75 * size) == (3 * size + 3) // 4.
    for size in range(8, 52):
        max_d = min(12, max(2, size // 4))
        req_span = max(1, (3 * size + 3) // 4)
        for d in range(0, max_d + 1):
            min_possible_span = size - d
            assert min_possible_span >= req_span, (
                f"Expected redundancy for size={size}, d={d}: "
                f"min_possible_span={min_possible_span} < req_span={req_span}"
            )
