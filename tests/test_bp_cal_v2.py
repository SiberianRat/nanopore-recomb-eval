from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from recomb_eval import bp_cal_v2 as cal2


COORDS = {d: [(0, 20), (20, 40)] for d in ("A", "B")}


def _synth_row(i: int, equiv_w: int, hit: bool, low: bool = True, tpl: str | None = None):
    rid = f"r_{i}"
    pt = 20 if hit else 21
    smin = 0
    smax = equiv_w - 1
    ev = {
        "left": "A",
        "right": "B",
        "point": pt,
        "kind": "ordered",
        "raw_support": 0.6 if equiv_w == 1 else 0.52,
        "shift_min": smin,
        "shift_max": smax,
    }
    row = {
        "id": rid,
        "length": 40,
        "fused_state": "D",
        "route": "structural_walk",
        "low_quality": low,
        "mean_error": 0.08 if low else 0.01,
        "professor": True,
        "status": "full_length",
        "advantage": 8.0,
        "reliable_slots": {"A": 5, "B": 5},
        "teacher_agreement": True,
        "split_margin": 3,
        "integrated": {
            "id": rid,
            "strand": "+",
            "selection": {
                "source": "walk_candidate",
                "donors": ["A", "B"],
                "events": [ev],
            },
        },
        "event_context": [
            {
                "left": "A",
                "right": "B",
                "left_reliable_slots": 5,
                "right_reliable_slots": 5,
                "professor_pair": True,
                "split_margin": 3,
            }
        ],
    }
    truth = {
        "id": rid,
        "template_id": tpl or f"tpl_{i // 2}",
        "length": 40,
        "strand": "+",
        "blocks": [{"donor": "A"}, {"donor": "B"}],
        "events": [{"left": "A", "right": "B", "cut": 20, "native": [20, 20]}],
    }
    return row, truth


def test_cal_v2_separates_equivalence_widths_and_guards_leakage():
    preds, truths = [], []
    # 60 local_unique (W=1, 80% exact) and 60 equivalent (W=5, 20% exact)
    for i in range(60):
        r, t = _synth_row(i, equiv_w=1, hit=(i % 5 != 0))
        preds.append(r)
        truths.append(t)
    for j in range(60, 120):
        r, t = _synth_row(j, equiv_w=5, hit=(j % 5 == 0))
        preds.append(r)
        truths.append(t)

    model = cal2.fit_cal_v2(preds, truths, COORDS)
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "cal_v2.json"
        cal2.save_cal_v2(model, p)
        loaded = cal2.load_cal_v2(p)
    assert loaded == model

    # Held-out annotations: W=1 must get much higher exact probability than W=5
    r_u, _ = _synth_row(999, equiv_w=1, hit=True)
    r_e, _ = _synth_row(1000, equiv_w=5, hit=True)
    out_u = cal2.annotate_cal_v2(r_u, loaded)["fusion_confidence_v2"]["points"][0]
    out_e = cal2.annotate_cal_v2(r_e, loaded)["fusion_confidence_v2"]["points"][0]
    assert out_u["equiv_width"] == 1 and out_u["theoretical_exact_ceiling"] == 1.0
    assert out_e["equiv_width"] == 5 and out_e["theoretical_exact_ceiling"] == 0.2
    assert out_u["probability"] > 0.65
    assert out_e["probability"] < 0.35

    # Leakage guard refuses training read reuse
    with pytest.raises(ValueError):
        cal2.annotate_cal_v2(preds[0], loaded)


def test_calibration_diagnostics_counts_templates_separately():
    diag = cal2.calibration_diagnostics(
        probs=[0.52, 0.52, 0.54, 0.85],
        labels=[1, 0, 0, 1],
        template_ids=["t1", "t1", "t2", "t3"],
        n_boot=50,
    )
    assert diag["n_events"] == 4
    assert diag["n_templates"] == 3
    bin_50 = next(b for b in diag["bins"] if b["bin"] == "50-60%")
    assert bin_50["n_events"] == 3
    assert bin_50["n_templates"] == 2


def test_cal_v2_hmm_features_and_temperature_scaling():
    preds, truths = [], []
    for i in range(160):
        low = (i % 2 == 0)
        # Inject strong sharpness signal in hpd_width & gof_z
        sharp = (i % 4 < 2)
        r, t = _synth_row(i, equiv_w=1, hit=sharp, low=low, tpl=f"t_{i}")
        ev = r["integrated"]["selection"]["events"][0]
        ev.update(hpd_width=1 if sharp else 12, gof_z=0.1 if sharp else 4.2, junction_mass=0.98 if sharp else 0.2)
        if not sharp and i % 8 == 3:
            r["route"] = "joint_ordered_fuzzy"
        preds.append(r)
        truths.append(t)

    model = cal2.fit_cal_v2(preds, truths, COORDS, temperature_scale=True)
    assert len(model["models"]["points"]["weights"]) == 15
    assert "temp_low" in model["models"]["path"]
    r_hi, _ = _synth_row(9999, equiv_w=1, hit=True, low=True)
    r_hi["integrated"]["selection"]["events"][0].update(hpd_width=1, gof_z=0.1, junction_mass=0.98)
    r_lo, _ = _synth_row(10000, equiv_w=1, hit=False, low=True)
    r_lo["integrated"]["selection"]["events"][0].update(hpd_width=12, gof_z=4.2, junction_mass=0.2)
    p_hi = cal2.annotate_cal_v2(r_hi, model)["fusion_confidence_v2"]["points"][0]["probability"]
    p_lo = cal2.annotate_cal_v2(r_lo, model)["fusion_confidence_v2"]["points"][0]["probability"]
    assert p_hi > 0.7 and p_lo < 0.3

