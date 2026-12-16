"""Adaptive gates, core projection and end-to-end calibration."""

from dataclasses import replace
import json
import math
from pathlib import Path
import random
from statistics import NormalDist
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from recomb_eval import adaptive_thresholds as at, bp_pipeline_v3 as pipeline, params
from recomb_eval.bp_walk import Walk
from recomb_eval.io_preprocess import FastqRead, revcomp
from recomb_eval.reference import construct
from tests.test_bp_pipeline_v3 import _inputs, _results


def _panel(n=400):
    rng = random.Random(808)
    return {d: construct(d, [bytes(rng.choices(b"ACGT", k=50)) for _ in range(n // 50)])
            for d in "ABC"}


def _flank(seq, seed):
    rng = random.Random(seed)
    return bytes(rng.choices(b"ACGT", k=90)) + seq + bytes(rng.choices(b"ACGT", k=100))


def _read(rid, seq):
    return FastqRead(rid, seq, b"I" * len(seq), 40)


def test_negative_formula_and_legacy_switch():
    pf = params.PathFusionParams()
    profile = replace(pipeline.default_phred_profile_v3(), r_indel_global=0.02)
    neg = at.derive_neg_thresholds(800, 6, profile, pf)
    assert neg == dict(len_tol=26, drift=22, max_gof_z=NormalDist().inv_cdf(0.9998),
                       min_ll_margin=math.log(99999) + math.log(5), adaptive=True)
    longer = at.derive_neg_thresholds(3200, 10, profile, pf)
    assert all(longer[k] > neg[k] for k in ("len_tol", "drift", "min_ll_margin"))
    assert at.derive_neg_thresholds(10**6, 1, profile, pf)["drift"] == 60
    strict = replace(pf, neg_alpha_len=1e-6, neg_alpha_gof=1e-6, neg_beta_posterior=1e-7)
    tightened = at.derive_neg_thresholds(800, 6, profile, strict)
    assert all(tightened[k] > neg[k] for k in ("len_tol", "max_gof_z", "min_ll_margin"))
    legacy = replace(pf, use_adaptive_neg_thresholds=False, v2_neg_drift=17)
    assert at.derive_neg_thresholds(800, 6, profile, legacy) == dict(
        len_tol=45, drift=17, max_gof_z=3.5, min_ll_margin=15.0, adaptive=False)


def test_cluster_and_structural_formulas():
    assert at.derive_cluster_len_tol(400, 600, .01, .02, .001) == 18
    assert at.derive_cluster_len_tol(600, 400, .02, .01, .001) == 18
    assert at.derive_cluster_len_tol(400, 600, .01, .02, .00001) > 18
    assert at.derive_cluster_len_tol(400, 600, .02, .04, .001) > 18
    assert at.derive_local_llr_threshold(0, .001) == math.log(2000)
    assert at.derive_local_llr_threshold(400, .001) == math.log(400000)
    profile = SimpleNamespace(p_del_open=(.01,) * 5, p_del_ext=(0., .01, .1, .5, 1.))
    lengths = at.derive_min_struct_del_len(profile, 1000, .001)
    assert lengths == (3, 4, 6, 15, 40)
    assert all(a <= b for a, b in zip(lengths, at.derive_min_struct_del_len(profile, 2000, .001)))


def test_distinct_pair_mismatch_and_panel_cache():
    refs = {"b": SimpleNamespace(full_seq=b"AAAA"), "a": SimpleNamespace(full_seq=b"AAAA")}
    assert at.panel_mean_pair_mismatch(refs) == .25
    refs["c"] = SimpleNamespace(full_seq=b"CCAATT")
    assert at.panel_mean_pair_mismatch(refs) == .5
    refs["c"].full_seq = b"CCCCAA"
    assert at.panel_mean_pair_mismatch(refs) == .75
    refs["c"].full_seq = b"AAAAAT"
    assert at.panel_mean_pair_mismatch(refs) == .05
    many = [SimpleNamespace(construct_id=str(i).zfill(2), full_seq=b"A" * i + b"C" * (30 - i))
            for i in range(30)]
    sample = [many[round(i * 29 / 19)] for i in range(20)]
    assert at.panel_mean_pair_mismatch(many[::-1]) == at.panel_mean_pair_mismatch(sample)


@pytest.mark.parametrize("length", [400, 750])
def test_projected_walk_and_calls(length):
    refs = _panel(length)
    constructs = tuple(refs.values())
    a, b = refs["A"].full_seq, refs["B"].full_seq
    cut = length // 2
    seq = _flank(a, 15)
    blocks = Walk(constructs).propose(seq, b"I" * len(seq), 0, len(seq))["blocks"]
    assert at.project_core_insert(len(seq), blocks, refs) == (90, 90 + length, 0, 0)
    chim = a[:cut] + b[cut:]
    reads = [_read("neg", seq), _read("rev", revcomp(seq)), _read("chim", _flank(chim, 13)),
             _read("short", chim[16:-23])]
    rows = list(pipeline.score_clusters_or_reads(reads, constructs, pipeline.default_phred_profile_v3()))
    assert [r["fused_state"] for r in rows] == ["N", "N", "D", "D"]
    for row in rows[:3]:
        assert row["core_span"] == [90, 90 + length]
        assert row["truncation_5p"] == row["truncation_3p"] == 0
    for row in rows[:2]:
        assert row["route"] == "single_parent_glrt" and row["donors"] == ["A"]
        assert row["neg_thresholds"]["min_ll_margin"] == pytest.approx(math.log(99999 * 2))
    assert rows[-1]["core_span"] == [0, length - 39]
    assert (rows[-1]["truncation_5p"], rows[-1]["truncation_3p"]) == (16, 23)


def test_projection_missing_anchors_and_invalid_span():
    refs = _panel()
    for blocks in ([], [dict(donor="missing")], [dict(donor="A", start=10, end=90)],
                   [dict(donor="A", start=90, x=0, end=10, y=400)]):
        assert at.project_core_insert(100, blocks, refs) == (0, 100, 0, 0)


def test_secondary_anchor_veto_and_explicit_span(monkeypatch):
    refs = _panel()
    a, b = refs["A"].full_seq, refs["B"].full_seq
    core = a[:100] + b[100:130] + a[130:]
    seq, qual = _flank(core, 2), b"5" * 590
    pf = params.PathFusionParams()
    prof = pipeline.default_phred_profile_v3()
    row = dict(blocks=[], strand="+", mean_error=.01, status="ok", fused_state="U",
               stage1=[dict(donor="B", start=190, end=220, x=100, y=130)])

    def score(s, q, parent, profile, *, drift):
        assert len(q) == len(s)
        if len(s) == 30:
            return (0. if s == parent else -10.), 0.
        assert s == core and drift == at.derive_neg_thresholds(400, 3, prof, pf)["drift"]
        return (-1. if parent == a else -100.), 1.

    monkeypatch.setattr(pipeline.hmm, "score_single_parent_hmm", score)
    args = (row, ["A", "B"], seq, qual, refs, prof, pf, (90, 490), 3, 4)
    pipeline._negative(*args)
    assert row["fused_state"] == "U"
    assert (row["truncation_5p"], row["truncation_3p"]) == (3, 4)
    row["stage1"] = []
    pipeline._negative(*args)
    assert row["fused_state"] == "N"


def test_cli_self_calibration_labels_and_fallback(monkeypatch):
    parents = {d: r.full_seq for d, r in _panel().items()}
    labels = {f"r{i}": "ABC"[i % 3] for i in range(18)}
    reads = []
    for i, (rid, donor) in enumerate(labels.items()):
        seq = _flank(parents[donor], 100 + i)
        reads.append((rid, revcomp(seq) if i % 2 else seq, "I"))
    chim = parents["A"][:200] + parents["B"][200:]
    reads.extend([("spike", _flank(chim, 20), "I"), ("rc", revcomp(chim), "I"),
                  ("unoriented", b"N" * 400, "I")])
    original_fit = pipeline.ep.fit_from_controls_v3
    fitted = []

    def trace(chosen, design, **kwargs):
        assert kwargs["labels"] == labels
        assert kwargs["use_edlib"] and not kwargs["semiglobal"]
        assert len(kwargs["design_sha256"]) == 64
        assert all(r.sequence == parents[labels[r.read_id]] and r.quality == b"I" * 400 for r in chosen)
        prof = original_fit(chosen, design, **kwargs)
        fitted.append(replace(prof, source="self_calibrated"))
        return prof

    monkeypatch.setattr(pipeline.ep, "fit_from_controls_v3", trace)
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        args = _inputs(d, parents, reads) + ["--num-fragments", "8", "--self-calibrate", "--no-cluster"]
        pipeline.main(args)
        summary, rows = _results(d)
        assert summary["profile_source"] == "self_calibrated"
        assert summary["self_calibration_reads"] == fitted[0].reads_used == 18
        assert summary["profile_sha256"] == pipeline.ep.error_profile_sha256(fitted[0])
        assert all(r["fused_state"] != "N" for r in rows if r["id"] not in labels)
        _inputs(d, parents, reads[:14] + reads[-3:])
        pipeline.main(args)
        summary, _ = _results(d)
        assert summary["profile_source"] == "default_phred_fallback"
        assert summary["self_calibration_reads"] == 14 and len(fitted) == 1
        assert summary["profile_sha256"] == pipeline.ep.error_profile_sha256(pipeline.default_phred_profile_v3())
        for option in ("--error-profile", "--control-fastq"):
            with pytest.raises(SystemExit):
                pipeline.main(args + [option, "other"])
        with pytest.raises(ValueError, match="Self-calibration"):
            pipeline.run_pipeline(manifest_path=d / "design.tsv", fastq_path=d / "reads.fastq",
                                  out_dir=d / "out", self_calibrate=True, control_fastq_path=d / "other")


def test_self_calibration_caps_by_fit_and_rejects_ambiguous_donors(monkeypatch):
    refs = _panel()
    refs["D"] = construct("D", [b"C" * 50] * 8)
    design = SimpleNamespace(constructs=tuple(refs.values()))
    parent = refs["A"].full_seq
    reads = [FastqRead(str(i), parent, bytes([i]) * len(parent), 0) for i in range(65, 71)]
    prior = pipeline.default_phred_profile_v3()
    z = {65: 2., 66: -1., 67: -2., 68: 1., 69: 0., 70: -3.}
    scored = []

    def score(seq, qual, ref, profile, *, drift):
        scored.append(ref)
        q = qual[0]
        if ref == parent:
            return -10., z[q]
        # A tie and a better alternative both disqualify the Walk donor.
        return {67: -10., 70: 0.}.get(q, -100.), 0.

    def fit(chosen, design, *, labels, **kwargs):
        assert [r.read_id for r in chosen] == ["66", "69"]
        assert labels == {"66": "A", "69": "A"}
        return prior

    monkeypatch.setattr(pipeline.hmm, "score_single_parent_hmm", score)
    monkeypatch.setattr(pipeline.ep, "fit_from_controls_v3", fit)
    prof, source, count = pipeline.self_calibrate_profile(iter(reads), design, max_reads=2, min_reads=2)
    assert count == 2 and source == prof.source == "self_calibrated"
    assert len(scored) == 3 * len(reads)


def test_weighted_event_summary():
    parents = {d: r.full_seq for d, r in _panel().items()}
    chim = parents["A"][:200] + parents["B"][200:]
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        args = _inputs(d, parents, [("one", chim, "I"), ("two", revcomp(chim), "I")])
        pipeline.main(args + ["--num-fragments", "8", "--cluster"])
        summary, (row,) = _results(d)
        event, = row["events"]
        assert summary["self_calibration_reads"] == 0
        assert row["cluster_size"] == 2 and event["status"] == "ok"
        assert summary["call"][event["call"]] == 1
        assert summary["call_read_weighted"] == {c: 2 * (c == event["call"]) for c in "JIBU"}
        assert summary["expected_j_count"] == pytest.approx(2 * event["junction_mass"])


def test_legacy_json_and_strict_stage5_validation():
    base = params.validate_params(params.PipelineParams())
    assert not params._PARAM_KEYS.difference(base.provenance)
    old = json.loads(json.dumps(params.to_dict(base)))
    for section, fields in {
        "path_fusion": ("use_adaptive_neg_thresholds", "neg_alpha_len", "neg_alpha_gof",
                        "neg_beta_posterior", "neg_band_z", "neg_end_proj_slack"),
        "clustering": ("use_core_projection", "use_local_llr_guard", "use_breakpoint_guided",
                       "merge_alpha_len", "merge_alpha_ed", "merge_alpha_local", "bimodal_alpha_col",
                       "min_del_alpha"),
    }.items():
        for field in fields:
            del old[section][field]
            entry = old["provenance"].pop(f"{section}.{field}")
            if field.startswith("use_"):
                invalid = [1, 0, None]
            elif field == "neg_band_z":
                invalid = [.99, True, math.inf]
            elif field == "neg_end_proj_slack":
                invalid = [-1, False, .5]
            else:
                invalid = [0, .5, math.nan, True]
            assert entry["tier"] == ("policy_target" if "alpha" in field or "beta" in field else "derived_geometry")
            for bad in invalid:
                with pytest.raises(ValueError, match=field):
                    params.validate_params(replace(base, **{section: replace(getattr(base, section), **{field: bad})}))
    assert params.from_dict(old) == base
