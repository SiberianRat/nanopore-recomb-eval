from dataclasses import replace
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import pytest

from recomb_eval import bp_cal_v2 as cal, bp_cluster_polish as polish, bp_cut_hmm as hmm
from recomb_eval import bp_fusion_tiles as tiles, bp_pipeline_v3 as pipeline, error_profile as ep
from recomb_eval.reference import construct
from tests.test_bp_cut_hmm import _hmm_case
from tests.test_bp_fusion_tiles import call
from tests.test_bp_pipeline_v3 import _inputs, _results


def test_fastq_feature_order_clipping_and_unresolved_events():
    events = [
        dict(point=20, hpd_width=3, equiv_width=2, gof_z=-15, call="J", kind="skip",
             junction_mass=0.8, raw_support=0.6),
        dict(point=None, gof_z=42, kind="return"),
        dict(point=31, gof_z=float("nan"), call="B"),
    ]
    row = dict(mean_error=0.04, is_consensus=True, cluster_size=5, events=events,
               fused_state="D", single_parent_ll_margin=80)
    cross, path, pts = cal.extract_fastq_features(row)
    common = [1, 0.04, 1, math.log1p(5)]
    assert cross == [*common, 1, 0, 0, math.log1p(3), -10, 50]
    assert path == [*common, math.log1p(3), 1, 30, math.log1p(3), 1, 1]
    assert pts[0] == ([*common, math.log1p(3), math.log1p(2), -10, 0.8, 0.6, 1, 0, 0, 1, 0], 2)
    assert pts[1] is None and pts[2][0][6] == 0 and pts[2][1] == 1
    assert cal.extract_fastq_features({}) == ([0, 0.02, 0, math.log1p(1), 0, 0, 1, 0, 0, 0], [], [])


def _development_calls():
    rows, truths = [], {}
    for i in range(150):
        rid = f"dev{i}"
        background = i % 5 == 0
        donors = ["A"] if background else ["A", "B"]
        truth = dict(id=rid, donors=donors, category="background" if background else "J",
                     group=f"g{i // 2}")
        if not background:
            truth.update(cut=25, native=[25, 25], equiv=[24, 26])
        truths[rid] = truth
        events = [] if background else [dict(point=26 if i % 3 else 32, call="J", kind="ordered",
                                              hpd_width=2, equiv_width=3, gof_z=0.2)]
        rows.append(dict(id=rid, member_ids=[rid], length=50, mean_error=0.04 if i % 2 else 0.01,
                         fused_state="N" if background else "D", donors=donors, events=events))
    return rows, truths


def test_fastq_grouped_fit_and_member_guard(monkeypatch):
    rows, truths = _development_calls()
    truths["extra"] = dict(truths["dev1"], id="extra")
    rows[1].update(id="CL_00001", is_consensus=True, cluster_size=2, member_ids=["dev1", "extra"])
    rows.append(dict(rows[1], id="mixed", member_ids=["x", "y"]))
    truths.update(x=dict(truths["dev0"], id="x"), y=dict(truths["dev1"], id="y"))
    folds = []
    assign = cal._assign_group_folds

    def record(groups, n_folds, seed):
        result = assign(groups, n_folds=n_folds, seed=seed)
        folds.append(set(result.values()))
        return result

    monkeypatch.setattr(cal, "_assign_group_folds", record)
    model = cal.fit_cal_v2_fastq(rows, truths, l2_grid=(1.0, 4.0))
    assert folds == [set(range(5))] * 3
    assert model["feature_mode"] == "fastq" and model["label_mode"] == "equiv"
    assert model["models"]["cross"]["n_events"] == 150
    assert model["models"]["cross"]["n_templates"] == 75
    assert len(model["training_sha256"]) == 151
    for task, size in zip(cal.TASKS, (10, 10, 14)):
        assert len(model["models"][task]["weights"]) == size
        assert model["cv_summary"][task]["temp_low"] > 0
        assert model["cv_summary"][task]["temp_high"] > 0
    with pytest.raises(ValueError, match="feature_mode"):
        cal.validate_cal_v2(dict(model, feature_mode="other"))
    with pytest.raises(ValueError, match="weights"):
        cal.validate_cal_v2(dict(model, feature_mode="tile"))
    with pytest.raises(ValueError, match="development read reused"):
        cal.annotate_cal_v2(dict(rows[1], id="new", member_ids=["fresh", "extra"]), model)
    held_out = dict(rows[1], member_ids=["a", "b"])
    exact = cal.fit_cal_v2_fastq(rows, truths.values(), label_mode="exact", l2_grid=(1.0,))
    equiv_p = cal.annotate_cal_v2(held_out, model)["fusion_confidence_v2"]["points"][0]
    exact_p = cal.annotate_cal_v2(held_out, exact)["fusion_confidence_v2"]["points"][0]
    assert equiv_p["probability"] > exact_p["probability"]


def test_p4_skip_groups_and_query_coordinates():
    predictions, truths = [], []
    for i in range(10):
        rid, cut = f"skip{i}", 100 + i // 2
        truths.append(dict(id=rid, category="recomb_skip", donors=["A", "B"],
                           native=[cut, cut + 50], query_cuts=[cut - 1, cut + 51]))
        predictions.append(dict(id=rid, length=700, fused_state="D", donors=["A", "B"],
                                events=[dict(kind="skip", point=cut - 1)]))
    model = cal.fit_cal_v2_fastq(predictions, reversed(truths), label_mode="exact", l2_grid=(1.0,))
    assert model["models"]["points"]["n_templates"] == 5
    assert model["models"]["points"]["bias"] > 0
    assert model["models"]["path"]["bias"] > 0


@pytest.mark.parametrize("workers,cluster", [(1, False), (2, False), (2, True)])
def test_fastq_calibrated_pipeline(workers, cluster):
    model = cal.fit_cal_v2_fastq(*_development_calls(), l2_grid=(1.0,))
    rng = random.Random(32)
    parents = {d: bytes(rng.choices(b"ACGT", k=750)) for d in "ABC"}
    chim = parents["A"][:300] + parents["B"][300:]
    reads = [("sw", chim, "I"), ("copy", chim, "I"), ("neg", parents["C"], "I"),
             ("unknown", b"N" * 750, "I")]
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        _inputs(d, parents, reads)
        cal.save_cal_v2(model, d / "cal.json")
        assert cal.load_cal_v2(d / "cal.json") == model
        pipeline.run_pipeline(manifest_path=d / "design.tsv", fastq_path=d / "reads.fastq",
                              out_dir=d / "out", cal_model_path=d / "cal.json", cluster=cluster,
                              workers=workers, chunk_size=1)
        summary, rows = _results(d)
        if cluster:
            _inputs(d, parents, [("fresh", chim, "I"), ("dev1", chim, "I")])
            with pytest.raises(ValueError, match="development read reused"):
                pipeline.run_pipeline(manifest_path=d / "design.tsv", fastq_path=d / "reads.fastq",
                                      out_dir=d / "leak", cal_model_path=d / "cal.json", cluster=True)
    assert summary["calibration_feature_mode"] == "fastq" and summary["calibration_skipped"] == 0
    assert {r["fused_state"] for r in rows} == {"D", "N", "U"}
    assert any(r["is_consensus"] for r in rows) == cluster
    for row in rows:
        assert row["calibration_feature_mode"] == "fastq" and row["calibration_label_mode"] == "equiv"
        out = row["fusion_confidence_v2"]
        assert 0 < out["cross"]["probability"] < 1
        assert len(out["points"]) == len(row["events"])
        if row["fused_state"] == "D":
            assert 0 < out["points"][0]["probability"] < 1


@pytest.mark.parametrize("n", [8, 15])
def test_variable_slots(n):
    matrix = [[0, 4]] * 4 + [[5, 0]] * (n - 4)
    row = tiles.build(call(), ["A", "B"], matrix)
    assert len(row["leads"]) == n and len(row["profile"]) == n - 1
    assert row["profile"][3] == ["A", "B", 0]
    assert row == tiles.build(call(), ["A", "B"], matrix, expected_slots=n)
    with pytest.raises(ValueError, match=f"expected {n + 1} slots"):
        tiles.build(call(), ["A", "B"], matrix, expected_slots=n + 1)
    with pytest.raises(ValueError, match="at least two slots"):
        tiles.build(call(), ["A", "B"], matrix[:1])


@pytest.mark.parametrize("use_cpp", [False, True])
def test_consensus_gof_keeps_hp_jitter_but_rejects_wrong_arm(use_cpp):
    phred = [10 ** (-q / 10) for q in range(94)]
    profile = ep.as_v3(ep.from_qc_profile_v1(dict(
        probabilities=[phred, phred], reads_used=500, query_bases=100000,
        substitutions=80, insertions_by_context=[10, 10], deletions_by_context=[1, 1])))
    rng = random.Random(123)
    lp, rp = (bytes(rng.choices(b"ACGT", k=750)) for _ in range(2))
    lp = lp[:200] + b"GCAAAAAGTACG" + lp[212:]
    window = _hmm_case(read=lp[200:204] + lp[205:212] + rp[212:219], lp=lp, rp=rp, x=219)
    raw = hmm.localize_hmm(*window, profile, use_cpp=use_cpp)
    corrected = hmm.localize_hmm(*window, profile, use_cpp=use_cpp, is_consensus=True)
    assert raw["status"] == "high_cost" and corrected["status"] == "ok"
    assert corrected["gof_z"] < 6 < raw["gof_z"]
    wrong_arm = bytes(rng.choices(b"ACGT", k=15))
    wrong_window = _hmm_case(read=lp[200:212] + wrong_arm + rp[227:232], lp=lp, rp=rp, x=232)
    rejected = hmm.localize_hmm(*wrong_window, profile, use_cpp=use_cpp, is_consensus=True)
    assert rejected["status"] == "high_cost" and rejected["gof_z"] > 6

    left, right = lp[150:350], rp[150:350]
    seq = left[:54] + left[55:]
    qual = b"I" * len(seq)
    ll, raw_z = hmm.score_single_parent_hmm(seq, qual, left, profile, use_cpp=use_cpp)
    ll_cons, z = hmm.score_single_parent_hmm(seq, qual, left, profile, use_cpp=use_cpp, is_consensus=True)
    assert ll_cons == ll
    refs = [construct(name, [s[i:i + 50] for i in range(0, len(s), 50)])
            for name, s in zip("AB", (left, right))]
    cluster = polish.ClusterRecord("CL_00001", ("A",), "+", 2, True, seq, qual, ("r1", "r2"),
                                   (), 0.01, 0.0001, 0)
    row, = pipeline.score_clusters_or_reads([cluster], refs, profile)
    assert row["fused_state"] == "N" and row["single_parent_gof_z"] == pytest.approx(z)
    threshold = row["neg_thresholds"]["max_gof_z"]
    assert z < threshold < raw_z
    chim = left[:-15] + right[-15:]
    _, wrong_z = hmm.score_single_parent_hmm(chim, b"I" * len(chim), left, profile,
                                            use_cpp=use_cpp, is_consensus=True)
    assert wrong_z > threshold
    bad_cluster = replace(cluster, consensus_seq=chim, consensus_qual=b"I" * len(chim))
    rejected_row, = pipeline.score_clusters_or_reads([bad_cluster], refs, profile)
    assert rejected_row["fused_state"] != "N"


def test_polish_hp_prior_only_changes_close_votes():
    draft = b"CGTGTAAAAAGCGTAC"
    short = draft[:6] + draft[7:]
    full_vote, gap_vote = [dict(seq=s, qual=b"I" * len(s)) for s in (draft, short)]
    profile = pipeline.default_phred_profile_v3()
    deletion_prone = replace(profile, p_del_open=(0.02,) * 5)
    insertion_prone = replace(profile, p_del_open=(0.0001,) * 5)
    tie = [full_vote, gap_vote]
    assert polish._polish_one_pass(draft, tie, deletion_prone)[0] == draft
    assert polish._polish_one_pass(draft, tie, insertion_prone)[0] == short
    assert polish._polish_one_pass(draft, tie + [gap_vote], deletion_prone)[0] == short
