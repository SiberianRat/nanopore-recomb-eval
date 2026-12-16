"""Upstream formulas and FASTQ-only second-arm evidence."""

from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random
from statistics import NormalDist
import tempfile
from types import SimpleNamespace

import pytest

from recomb_eval import adaptive_thresholds as at, bp_pipeline_v3 as pipeline, params
from recomb_eval import bp_walk_cli, bp_fusion_v2
from recomb_eval.bp_walk import Walk
from recomb_eval.io_preprocess import FastqRead, revcomp
from recomb_eval.panel_geometry import derive_panel_geometry
from recomb_eval.params import ADAPTIVE_V05 as adaptive, LEGACY_V041 as legacy
from recomb_eval.read_qc import QCPanel
from recomb_eval.reference import construct


def _panel(width=40, slots=8):
    rng = random.Random(987)
    return [construct(d, [bytes(rng.choices(b"ACGT", k=width)) for _ in range(slots)]) for d in "ABC"]


def _profile(rate):
    return replace(pipeline.default_phred_profile_v3(), source="controls", r_indel_global=rate,
                   query_bases=1000, sub_count=round(1000 * rate) - 2)


def test_profile_rates_and_legacy_values():
    assert at._profile_rates(None) == (.02, .015)
    assert at._profile_rates(pipeline.default_phred_profile_v3()) == (.01, .004)
    assert at._profile_rates(replace(_profile(.005), sub_count=0, r_indel_global=0)) == (.003, .0001)
    assert at._profile_rates(_profile(.2)) == (.15, .2)
    refs = _panel()
    geom = derive_panel_geometry(refs)
    assert at.derive_qc_thresholds(geom, None, legacy.qc) == dict(adaptive=False, **asdict(legacy.qc))
    walk = at.derive_walk_thresholds(geom, refs, None, legacy.anchors)
    assert walk.pop("adaptive") is False and len(walk) == 12
    assert all(value == getattr(legacy.anchors, key) for key, value in walk.items())


def test_rates_and_slot_length_monotonicity():
    low, high = _profile(.005), _profile(.05)
    z = NormalDist().inv_cdf(.999)
    previous = None
    for width in (30, 50, 100):
        refs = _panel(width, 15)
        geom = derive_panel_geometry(refs)
        count = sum(len(r.full_seq) for r in refs)
        w, noisy = [at.derive_walk_thresholds(geom, refs, p, adaptive.anchors, count) for p in (low, high)]
        q, alert = [at.derive_qc_thresholds(geom, p, adaptive.qc) for p in (low, high)]
        assert w["adaptive"] and q["adaptive"]
        assert w["walk_chain_gap"] == 2 * width + 3
        assert w["walk_stage1_gap"] == round(.85 * w["walk_chain_gap"])
        assert w["walk_diag_tol"] == w["walk_chain_drift"] < noisy["walk_chain_drift"]
        assert 10 <= w["walk_merge_tol"] < noisy["walk_merge_tol"] <= 30
        assert 4 <= noisy["walk_min_q"] <= w["walk_min_q"] <= 8
        assert (w["walk_min_q"], noisy["walk_min_q"]) == (6, 5)
        for thresholds, rate in ((w, .005), (noisy, .05)):
            spread = 4 * math.sqrt(thresholds["walk_chain_gap"] * rate)
            expected = math.ceil(spread + 2 * thresholds["walk_chain_drift"])
            assert thresholds["walk_merge_tol"] == max(10, min(30, expected))
            assert thresholds["walk_block_overhead"] == adaptive.anchors.k + 2
        assert w["orient_min_votes"] == w["orient_min_lead"] == min(10, math.ceil(.008 * 15 * width))
        sparse = at.derive_walk_thresholds(geom, refs, low, adaptive.anchors, 0)
        assert sparse["walk_chain_gap"] > w["walk_chain_gap"]
        assert sparse["orient_min_votes"] == 2
        assert q["min_truncation_frac"] == .85 and q["min_location_supported_slots"] == 4
        assert q["widespread_median_budget"] == q["long_alert_budget"]
        assert alert["expected_errors_per_frag_alert"] == pytest.approx(.05 * width + z * math.sqrt(.05 * width))
        for key in ("short_alert_budget", "long_alert_budget", "expected_errors_per_frag_alert", "endpoint_max_cost"):
            assert 0 < q[key] < alert[key]
        if previous:
            prev_walk, prev_alert = previous
            assert noisy["walk_chain_drift"] >= prev_walk["walk_chain_drift"]
            assert noisy["walk_pair_max_span"] > prev_walk["walk_pair_max_span"]
            assert alert["expected_errors_per_frag_alert"] > prev_alert["expected_errors_per_frag_alert"]
            assert alert["endpoint_max_cost"] <= prev_alert["endpoint_max_cost"]
        previous = noisy, alert


def test_preset_coverage_strict_types_and_old_json():
    assert params.resolve_params(None) == legacy == params.legacy_v041()
    assert params.params_sha256(legacy) == "b179c4a6488a9fd3841694e70955c742b670b264a6d454743aeb2aff390c1c97"
    assert adaptive == params.adaptive_v05() == params.from_dict(params.to_dict(adaptive))
    assert adaptive.preset_name == "adaptive_v05"
    assert adaptive.anchors.use_adaptive_walk_thresholds and adaptive.qc.use_adaptive_qc_thresholds
    assert adaptive.path_fusion.use_adaptive_neg_thresholds
    assert adaptive.clustering.use_core_projection and adaptive.clustering.use_local_llr_guard
    assert adaptive.clustering.use_breakpoint_guided
    for cfg in (adaptive, legacy):
        assert len(cfg.provenance) == len(params._PARAM_KEYS) == 160
        assert cfg.provenance.keys() == params._PARAM_KEYS
    for key, basis in {
        "qc.endpoint_max_cost": "sqrt(r/slot)",
        "anchors.walk_chain_gap": "3/marker density",
        "anchors.orient_min_votes": "unique marker density",
        "path_fusion.v2_neg_drift": "sqrt(parent length*r_indel)",
        "clustering.max_window_hq_diffs": "log(effective length/alpha)",
        "clustering.bimodal_min_minor_frac": "bimodal_alpha_col",
        "cut_model.ins_penalty": "gap open/extension",
    }.items():
        assert adaptive.provenance[key]["tier"] == "derived_geometry"
        assert basis in adaptive.provenance[key]["basis"]
    assert legacy.provenance["qc.endpoint_max_cost"]["tier"] == "legacy_ungrounded"
    old = json.loads(json.dumps(params.to_dict(legacy)))
    for section, field in (("qc", "qc_alpha_alert"), ("qc", "use_adaptive_qc_thresholds"),
                           ("anchors", "use_adaptive_walk_thresholds")):
        del old[section][field]
        del old["provenance"][f"{section}.{field}"]
        for value in ([0, .5, math.nan, True] if field == "qc_alpha_alert" else [0, 1, None, "true"]):
            part = replace(getattr(legacy, section), **{field: value})
            with pytest.raises(ValueError, match=field):
                params.validate_params(replace(legacy, **{section: part}))
    assert params.from_dict(old) == legacy


@pytest.mark.parametrize("width", [40, 80])
def test_variable_panel_qc_walk_and_overrides(width):
    refs, profile = _panel(width), pipeline.default_phred_profile_v3()
    qc = QCPanel(SimpleNamespace(constructs=refs), profile, adaptive)
    seq = refs[0].full_seq
    qual = b"5" * len(seq)
    assert qc.qc_params.min_location_supported_slots == 2
    assert qc.inspect(FastqRead("ok", seq, qual, 20))["route"] == "standard"
    walk = Walk(refs, adaptive)
    assert walk.geometry == qc.geometry
    assert walk.propose(seq, qual, 0, len(seq), profile=profile)["blocks"][0]["donor"] == "A"
    weak = bytes([33 + 6]) * len(seq)
    assert walk.propose(seq, weak, 0, len(seq), profile=profile)["blocks"]
    ap = replace(adaptive.anchors, walk_min_q=8, orient_min_lead=len(seq))
    cfg = replace(adaptive, anchors=ap)
    assert not walk.propose(seq, weak, 0, len(seq), params=cfg, profile=profile)["blocks"]
    bp_walk_cli._init(refs, False)
    assert bp_walk_cli._orient(seq, qual, None, cfg, profile) is None
    assert bp_walk_cli._orient(seq, qual, None, adaptive, profile)[-1] == "+"
    # Exactly three votes suffice on the shorter panel, but not the longer one.
    sparse = seq[:11] + b"N" * 100
    oriented = bp_walk_cli._orient(sparse, qual[:len(sparse)], None, adaptive, profile)
    assert (oriented is not None) == (width == 40)


def test_spaced_index_cache_uses_panel_content():
    refs = {r.construct_id: r for r in _panel()}
    index = bp_fusion_v2.SpacedSeedIndex(refs)
    same = bp_fusion_v2.SpacedSeedIndex(dict(reversed(list(refs.items()))))
    assert same.tables is index.tables
    other = bp_fusion_v2.SpacedSeedIndex(dict(refs, A=construct("A", refs["B"].fragments)))
    assert other.tables is not index.tables


def _noisy_arm(main, other, left, length=56, q=12):
    # One mismatch every eight bases breaks every contiguous 9-mer.
    arm = bytearray(other[:length] if left else other[-length:])
    for i in range(4, length, 8):
        arm[i] = b"CGTA"[b"ACGT".index(arm[i])]
    weak = bytes([q + 33]) * length
    strong = b"5" * (len(main) - length)
    if left:
        return bytes(arm) + main[length:], weak + strong
    return main[:-length] + bytes(arm), strong + weak


@pytest.mark.parametrize("left", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
def test_fastq_second_arm_and_glrt(left, reverse):
    refs, profile = _panel(), pipeline.default_phred_profile_v3()
    seq, qual = _noisy_arm(refs[0].full_seq, refs[1].full_seq, left)
    blocks = Walk(refs, adaptive).propose(seq, qual, 0, len(seq), profile=profile)["blocks"]
    assert [b["donor"] for b in blocks] == ["A"]
    read = FastqRead("chim", revcomp(seq) if reverse else seq, qual[::-1] if reverse else qual, 0)
    row, = pipeline.score_clusters_or_reads([read], refs, profile)
    assert row["route"] == "fastq_spaced_rescue" and row["fused_state"] == "D"
    assert row["donors"] == (["B", "A"] if left else ["A", "B"])
    assert row["blocks"][0]["end"] <= row["blocks"][1]["start"]
    event, = row["events"]
    assert event["status"] == "ok" and event["gof_z"] <= adaptive.cut_model.hmm_gof_z_max
    assert event["ll_total"] - event["best_single_ll"] >= adaptive.path_fusion.v2_fuzzy_glrt_min
    assert event["call"] == bp_fusion_v2.classify_junction_call(event, params=adaptive)
    assert event["shift_min"] <= 0 <= event["shift_max"]
    assert abs(event["point"] - (56 if left else len(seq) - 56)) <= 1
    assert event["raw_point"] == (len(seq) - event["point"] if reverse else event["point"])
    strict = replace(adaptive, path_fusion=replace(adaptive.path_fusion, v2_fuzzy_glrt_min=1000))
    for cfg in (legacy, strict):
        rejected, = pipeline.score_clusters_or_reads([read], refs, profile, params=cfg)
        expected = Walk(refs, cfg).propose(seq, qual, 0, len(seq), profile=profile)["blocks"]
        assert rejected["fused_state"] == "U" and rejected["blocks"] == expected and not rejected["events"]


@pytest.mark.parametrize("gap, expected", [(12, "N"), (22, "U")])
def test_same_donor_collinear_split_is_not_chimeric(gap, expected):
    refs, profile = _panel(50, 15), pipeline.default_phred_profile_v3()
    parent = refs[0].full_seq
    # Enough diagonal change to split Walk, below the half-slot skip threshold.
    seq = parent[:350] + parent[350 + gap:]
    qual = b"5" * len(seq)
    walk = Walk(refs, adaptive)
    blocks = walk.propose(seq, qual, 0, len(seq), profile=profile)["blocks"]
    assert [b["donor"] for b in blocks] == ["A", "A"]
    event, = pipeline._walk_events(seq, qual, "+", blocks, walk.refs, profile, adaptive)
    assert event["status"] == "collinear"
    row, = pipeline.score_clusters_or_reads([FastqRead("split", seq, qual, 20)], refs, profile)
    assert row["fused_state"] == expected and row["events"] == []
    assert row["blocks"] == blocks and row["core_span"] == [0, len(seq)]
    if expected == "N":
        assert row["route"] == "single_parent_glrt" and row["donors"] == ["A"]


@pytest.mark.parametrize("gap, kind", [(50, "skip"), (-50, "return")])
def test_same_donor_noncollinear_event_is_retained(gap, kind):
    refs, profile = _panel(50, 15), pipeline.default_phred_profile_v3()
    parent = refs[0].full_seq
    seq = parent[:350] + parent[350 + gap:]
    read = FastqRead("junction", seq, b"5" * len(seq), 20)
    row, = pipeline.score_clusters_or_reads([read], refs, profile)
    assert row["fused_state"] == "D" and row["donors"] == ["A", "A"]
    event, = row["events"]
    assert event["status"] == "ok" and event["kind"] == kind


def test_no_false_d_on_noisy_parents_and_shared_terminal_decoy():
    refs, profile = _panel(), pipeline.default_phred_profile_v3()
    reads = []
    for ref in refs:
        for left in (True, False):
            for length in (40, 48, 56, 64, 72, 80, 88, 96):
                seq, qual = _noisy_arm(ref.full_seq, ref.full_seq, left, length, q=12)
                reads.append(FastqRead(str(len(reads)), seq, qual, 0))
    rows = list(pipeline.score_clusters_or_reads(reads, refs, profile))
    assert len(rows) == 48 and all(row["fused_state"] == "N" for row in rows)

    # C shares A's tail and wins spaced hits when A is excluded. Recombining
    # there gives no likelihood gain, even though overconfident Q fails N.
    refs[2] = construct("C", refs[2].fragments[:-2] + refs[0].fragments[-2:])
    seq, qual = _noisy_arm(refs[0].full_seq, refs[0].full_seq, False, 72, q=30)
    row, = pipeline.score_clusters_or_reads([FastqRead("decoy", seq, qual, 0)], refs, profile)
    assert row["fused_state"] == "U" and row["donors"] == ["A"] and not row["events"]


def test_explicit_legacy_config_or_path():
    refs = _panel()
    seq, qual = _noisy_arm(refs[0].full_seq, refs[1].full_seq, False)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest, fastq, path = root / "design.tsv", root / "reads.fastq", root / "legacy.json"
        manifest.write_text("construct_id\tfull_seq\n" + "".join(
            f"{r.construct_id}\t{r.full_seq.decode()}\n" for r in refs), encoding="ascii")
        fastq.write_bytes(b"@r\n" + seq + b"\n+\n" + qual + b"\n")
        params.save_json(legacy, path)
        for i, kwargs in enumerate(({}, dict(params=legacy), dict(params_path=path))):
            summary = pipeline.run_pipeline(manifest_path=manifest, fastq_path=fastq,
                                            out_dir=root / str(i), num_fragments=8, **kwargs)
            assert summary["params_sha256"] == params.params_sha256(legacy if kwargs else adaptive)
            assert summary["route"] == ({"none": 1} if kwargs else {"fastq_spaced_rescue": 1})
