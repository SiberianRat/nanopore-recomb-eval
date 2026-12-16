"""Equivalence-aware, template-clustered logistic calibration for fusion calls (v2)."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any

import numpy as np

from .bp_calibrate import match
from .bp_fusion_cal import axis, digest, require
from .bp_walk_points import shifts


FORMAT_CAL_V2 = "recomb_eval.fusion_cal.2"
TASKS = ("cross", "path", "points")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _fit_logreg_irls(X: np.ndarray, y: np.ndarray, l2: float, max_iter: int = 30) -> tuple[float, np.ndarray]:
    """Fit binary logistic regression (intercept + weights) via regularized IRLS."""
    n, d = X.shape
    if n == 0:
        return 0.0, np.zeros(d, dtype=float)
    pos = float(y.sum())
    if pos == 0.0 or pos == float(n):
        p0 = (pos + 0.5) / (n + 1.0)
        return math.log(p0 / (1.0 - p0)), np.zeros(d, dtype=float)

    Xa = np.column_stack([np.ones(n, dtype=float), X])
    reg = np.zeros(d + 1, dtype=float)
    reg[1:] = l2
    w = np.zeros(d + 1, dtype=float)
    p0 = (pos + 0.5) / (n + 1.0)
    w[0] = math.log(p0 / (1.0 - p0))

    for _ in range(max_iter):
        p = _sigmoid(Xa @ w)
        wt = np.maximum(1e-9, p * (1.0 - p))
        grad = Xa.T @ (p - y) + reg * w
        H = (Xa * wt[:, None]).T @ Xa + np.diag(reg + 1e-8)
        step = np.linalg.solve(H, grad)
        w -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return float(w[0]), w[1:]


def _predict_logreg(X: np.ndarray, bias: float, weights: np.ndarray) -> np.ndarray:
    if len(X) == 0:
        return np.zeros(0, dtype=float)
    return _sigmoid(bias + X @ weights)


def _assign_group_folds(groups: list[str], n_folds: int = 5, seed: int = 42) -> dict[str, int]:
    uniq = sorted(set(groups))
    random.Random(seed).shuffle(uniq)
    return {g: i % n_folds for i, g in enumerate(uniq)}


def calibration_diagnostics(
    probs: list[float] | np.ndarray,
    labels: list[int] | np.ndarray,
    template_ids: list[str] | None = None,
    n_bins: int = 10,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute ECE, Brier score, per-bin counts (events & templates), and clustered bootstrap CI."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    n = len(p)
    if n == 0:
        return {"n_events": 0, "n_templates": 0, "brier": None, "ece": None, "bins": []}
    tids = template_ids if template_ids is not None else [str(i) for i in range(n)]
    n_tpl = len(set(tids))
    brier = float(np.mean((p - y) ** 2))

    ece = 0.0
    bins_out = []
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mp = float(np.mean(p[mask]))
            ma = float(np.mean(y[mask]))
            ece += (cnt / n) * abs(mp - ma)
            bt = len({tids[i] for i in np.flatnonzero(mask)})
        else:
            mp = ma = None
            bt = 0
        bins_out.append({
            "bin": f"{int(lo*100)}-{int(hi*100)}%",
            "lo": lo,
            "hi": hi,
            "n_events": cnt,
            "n_templates": bt,
            "mean_pred": mp,
            "actual_acc": ma,
        })

    # Template-clustered bootstrap for Brier 95% CI
    by_tpl: dict[str, list[int]] = defaultdict(list)
    for i, tid in enumerate(tids):
        by_tpl[tid].append(i)
    tpl_keys = sorted(by_tpl)
    rng = random.Random(seed)
    boot_briers = []
    if n_boot > 0 and len(tpl_keys) >= 2:
        sq = (p - y) ** 2
        tpl_sums = [float(np.sum(sq[by_tpl[k]])) for k in tpl_keys]
        tpl_cnts = [len(by_tpl[k]) for k in tpl_keys]
        m = len(tpl_keys)
        for _ in range(n_boot):
            idxs = [rng.randrange(m) for _ in range(m)]
            s_num = sum(tpl_sums[j] for j in idxs)
            s_den = sum(tpl_cnts[j] for j in idxs)
            boot_briers.append(s_num / s_den)
        boot_briers.sort()
        ci_lo = boot_briers[int(0.025 * len(boot_briers))]
        ci_hi = boot_briers[int(0.975 * len(boot_briers))]
    else:
        ci_lo = ci_hi = brier

    return {
        "n_events": n,
        "n_templates": n_tpl,
        "brier": brier,
        "brier_ci95": [ci_lo, ci_hi],
        "ece": float(ece),
        "bins": bins_out,
    }


def extract_features(row: dict[str, Any]) -> tuple[list[float], list[float], list[tuple[list[float], int] | None]]:
    """Extract smooth continuous features for (cross, path, points) from a fusion record."""
    stage = row["integrated"]
    sel = stage["selection"]
    donors, events = sel["donors"], sel["events"]
    state, route, status = row["fused_state"], row["route"], row["status"]
    low = 1.0 if row["low_quality"] else 0.0
    mean_err = float(row.get("mean_error", 0.03 if low else 0.01))
    prof = 1.0 if row["professor"] else 0.0
    adv = math.log1p(max(0.0, float(row.get("advantage") or 0.0)))
    agreement = row.get("teacher_agreement")
    agr_val = 1.0 if agreement is True else -1.0 if agreement is False else 0.0
    counts = row["reliable_slots"]
    contexts = row["event_context"]
    require(len(events) == len(contexts), "event context count mismatch")

    src = (
        "joint_ordered" if route in ("joint_ordered", "joint_ordered_fuzzy", "joint_gapped")
        else "baseline" if sel["source"] == "baseline"
        else "structural_walk"
    )
    is_joint = 1.0 if src == "joint_ordered" else 0.0
    is_base = 1.0 if src == "baseline" else 0.0
    is_walk = 1.0 if src == "structural_walk" else 0.0

    # Cross features
    pair_support = 0.0
    if row.get("teacher_agreement") and donors and counts:
        pair_support = 1.0 if all(counts.get(d, 0) > 0 for d in (donors[0], donors[-1])) else 0.0
    cross_vec = [
        1.0 if state == "D" else 0.0,
        1.0 if state == "U" else 0.0,
        is_joint,
        is_walk,
        1.0 if route == "tile_walk" else 0.0,
        1.0 if route == "official" else 0.0,
        low,
        mean_err,
        prof,
        1.0 if status == "full_length" else 0.0,
        adv,
        pair_support,
    ]

    # Points & slot support
    pts_feats: list[tuple[list[float], int] | None] = []
    all_slots = True if events else False
    for e, ctx in zip(events, contexts):
        sides = [ctx.get(k + "_reliable_slots") for k in ("left", "right")]
        if None in sides or min(sides) <= 0:
            all_slots = False
        pt = e.get("point")
        if pt is None:
            pts_feats.append(None)
            continue
        smin, smax = e.get("shift_min"), e.get("shift_max")
        if type(smin) is int and type(smax) is int and smax >= smin:
            eq_w = smax - smin + 1
        else:
            eq_w = 1
        raw_sup = e.get("raw_support")
        if raw_sup is None:
            raw_sup = e.get("point_confidence")
        if raw_sup is not None:
            p_c = min(0.999, max(0.001, float(raw_sup)))
            sup_logit = math.log(p_c / (1.0 - p_c))
            has_sup = 1.0
        else:
            sup_logit = 0.0
            has_sup = 0.0
        pp = ctx.get("professor_pair")
        pp_val = 1.0 if pp is True else -1.0 if pp is False else 0.0
        sm = ctx.get("split_margin", row.get("split_margin"))
        log_sm = math.log1p(max(0.0, float(sm))) if sm is not None else 0.0
        hpd_w = e.get("hpd_width")
        gof_z = e.get("gof_z")
        j_mass = e.get("junction_mass")
        has_hmm = 1.0 if (hpd_w is not None and gof_z is not None) else 0.0
        log_hpd = math.log1p(max(0.0, float(hpd_w))) if hpd_w is not None else 0.0
        clip_gof = max(-4.0, min(8.0, float(gof_z))) if gof_z is not None else 0.0
        jm_val = max(0.0, min(1.0, float(j_mass))) if j_mass is not None else 0.0
        pvec = [
            1.0 / eq_w,
            math.log(eq_w),
            sup_logit,
            has_sup,
            low,
            mean_err,
            is_joint,
            is_base,
            is_walk,
            pp_val,
            log_sm,
            log_hpd,
            clip_gof,
            jm_val,
            has_hmm,
        ]
        pts_feats.append((pvec, eq_w))

    # Path features
    unresolved = sel.get("unresolved")
    if unresolved is None:
        unresolved = state == "U" or any(e.get("point") is None for e in events)
    path_vec = [
        low,
        mean_err,
        math.log1p(len(events)),
        1.0 if unresolved else 0.0,
        agr_val if status == "full_length" else 0.0,
        1.0 if all_slots else 0.0,
        is_joint,
        is_base,
        is_walk,
        adv,
    ] if donors else []

    return cross_vec, path_vec, pts_feats


def extract_fastq_features(
    row: dict[str, Any],
) -> tuple[list[float], list[float], list[tuple[list[float], int] | None]]:
    """Extract cross, path and aligned point features directly from a v3 call."""
    mean_err = float(row.get("mean_error", 0.02))
    common = [float(mean_err > 0.03), mean_err, float(bool(row.get("is_consensus"))),
              math.log1p(max(1, int(row.get("cluster_size", 1))))]
    events = row.get("events") or []
    state = row.get("fused_state", "U")
    donors = row.get("donors") or []
    log_count = math.log1p(len(events))
    gofs = []
    log_hpds = []
    pts_feats = []
    for ev in events:
        z = ev.get("gof_z")
        clipped = 0.0
        if z is not None and math.isfinite(float(z)):
            clipped = min(30.0, max(-10.0, float(z)))
            gofs.append(clipped)
        log_hpd = math.log1p(max(1, int(ev.get("hpd_width") or 1)))
        if ev.get("hpd_width") is not None:
            log_hpds.append(log_hpd)
        if ev.get("point") is None:
            pts_feats.append(None)
            continue
        eq_w = max(1, int(ev.get("equiv_width") or 1))
        call, kind = ev.get("call"), ev.get("kind")
        pvec = [*common, log_hpd, math.log1p(eq_w), clipped,
                float(ev.get("junction_mass") or 0.0), float(ev.get("raw_support") or 0.0),
                float(call == "J"), float(call == "I"), float(call == "B"),
                float(kind == "skip"), float(kind == "return")]
        pts_feats.append((pvec, eq_w))

    cross_vec = [
        *common, float(state == "D"), float(state == "N"), float(state == "U"),
        log_count, min(gofs, default=0.0),
        min(50.0, max(0.0, float(row.get("single_parent_ll_margin") or 0.0))),
    ]
    path_vec = []
    if state == "D" or donors:
        path_vec = [
            *common, log_count, float(state == "U" or any(e.get("point") is None for e in events)),
            max(gofs, default=0.0), sum(log_hpds) / len(log_hpds) if log_hpds else 0.0,
            float(any(e.get("kind") == "skip" for e in events)),
            float(any(e.get("kind") == "return" for e in events)),
        ]
    return cross_vec, path_vec, pts_feats


def _truth_point_hit(pred_ev: dict[str, Any], truth_ev: dict[str, Any],
                     label_mode: str, refs: dict[str, Any] | None) -> bool:
    """Use only truth-side bounds, never the prediction's uncertainty interval."""
    require(label_mode in ("exact", "equiv"), "invalid label_mode")
    point, cut = pred_ev.get("point"), truth_ev.get("cut")
    if type(point) is not int:
        return False
    if label_mode == "exact":
        return type(cut) is int and point == cut
    equiv = truth_ev.get("equiv")
    if isinstance(equiv, (list, tuple)) and len(equiv) == 2:
        return int(equiv[0]) <= point <= int(equiv[1])
    if type(cut) is not int:
        return False
    if refs is not None:
        # shifts scans identical donor bases in both directions from native cuts.
        _, lo, hi = shifts(refs, truth_ev)
        if lo is not None:
            return cut + lo <= point <= cut + hi
    spans = truth_ev.get("ranges") or []
    if any(lo - 1 <= cut <= hi + 1 for lo, hi in spans):
        return any(lo <= point <= hi for lo, hi in spans)
    return point == cut


def _truth_refs(label_mode, constructs):
    require(label_mode in ("exact", "equiv"), "invalid label_mode")
    if constructs is not None and label_mode == "equiv":
        constructs = getattr(constructs, "constructs", constructs)
        return constructs if isinstance(constructs, dict) else {c.construct_id: c for c in constructs}
    return None


def _collect_task_data(predictions, truths, coords, template_ids: dict[str, str] | None = None,
                       label_mode: str = "exact", constructs=None):
    refs = _truth_refs(label_mode, constructs)
    data = {t: {"X": [], "y": [], "tpl": []} for t in TASKS}
    seen = set()
    for row, truth in zip(predictions, truths, strict=True):
        fp = digest(row)
        require(fp not in seen and row["id"] == truth["id"] and row["length"] == truth["length"],
                "duplicate ID or misaligned streams")
        seen.add(fp)
        tid = (template_ids or {}).get(row["id"], truth.get("template_id", row["id"]))
        cross_x, path_x, pts_x = extract_features(row)
        stage = row["integrated"]
        donors, events = stage["selection"]["donors"], stage["selection"]["events"]
        names = [b["donor"] for b in truth["blocks"]]
        kinds = []
        for e in truth["events"]:
            if e.get("native") is None:
                kinds.append(e.get("kind"))
                continue
            left, right = e["native"]
            delta = axis(coords[e["right"]], right) - axis(coords[e["left"]], left)
            kinds.append("skip" if 2 * delta >= 1 else "return" if 2 * delta <= -1 else "ordered")

        oriented = stage["strand"] in ("+", "-") and stage["strand"] == truth["strand"]
        mapping = match({"strand": stage["strand"], "events": events}, truth) if oriented else {}
        aligned = [(e["left"], e["right"]) for e in events] == list(zip(donors, donors[1:]))

        y_cross = 1 if len(set(names)) >= 2 else 0
        data["cross"]["X"].append(cross_x)
        data["cross"]["y"].append(y_cross)
        data["cross"]["tpl"].append(tid)

        if path_x:
            y_path = 1 if (
                oriented and donors == names and aligned and len(mapping) == len(events)
                and [e.get("kind", "ordered") for e in events] == kinds
            ) else 0
            data["path"]["X"].append(path_x)
            data["path"]["y"].append(y_path)
            data["path"]["tpl"].append(tid)

        for i, item in enumerate(pts_x):
            if item is None:
                continue
            pvec, _ = item
            y_pt = int(i in mapping and _truth_point_hit(
                events[i], truth["events"][mapping[i]], label_mode, refs))
            data["points"]["X"].append(pvec)
            data["points"]["y"].append(y_pt)
            data["points"]["tpl"].append(tid)

    require(seen, "empty development set")
    return sorted(seen), {
        t: (np.asarray(d["X"], dtype=float), np.asarray(d["y"], dtype=float), d["tpl"])
        for t, d in data.items()
    }


def _fit_temperature_1d(logits: np.ndarray, y: np.ndarray) -> float:
    """Fit 1-parameter temperature T in [0.4, 3.5] on OOF logits minimizing NLL with unit prior."""
    if len(logits) < 50:
        return 1.0
    pos = float(np.sum(y))
    if pos == 0.0 or pos == float(len(y)):
        return 1.0
    best_t = 1.0
    best_obj = float("inf")
    # Coarse grid + local refinement
    for t_step in range(40, 355, 5):
        t = t_step / 100.0
        p = np.clip(_sigmoid(logits / t), 1e-9, 1.0 - 1e-9)
        nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        obj = nll + 0.015 * (t - 1.0) ** 2
        if obj < best_obj:
            best_obj = obj
            best_t = t
    lo_f = max(0.35, best_t - 0.05)
    hi_f = min(3.55, best_t + 0.05)
    for k in range(21):
        t = lo_f + (hi_f - lo_f) * k / 20.0
        p = np.clip(_sigmoid(logits / t), 1e-9, 1.0 - 1e-9)
        nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        obj = nll + 0.015 * (t - 1.0) ** 2
        if obj < best_obj:
            best_obj = obj
            best_t = t
    return float(round(best_t, 4))


def fit_cal_v2(
    predictions,
    truths,
    coords,
    template_ids: dict[str, str] | None = None,
    l2_grid: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
    seed: int = 42,
    temperature_scale: bool = True,
    label_mode: str = "exact",
    constructs=None,
) -> dict[str, Any]:
    """Fit v2 calibrators with exact (default) or truth-equivalent point labels."""
    seen_ids, task_data = _collect_task_data(
        predictions, truths, coords, template_ids=template_ids, label_mode=label_mode, constructs=constructs)
    return _fit_tasks(seen_ids, task_data, l2_grid, seed, temperature_scale, label_mode)


def _fastq_template(truth):
    """Keep replicate groups and copies of a native template together."""
    for key in ("template_id", "group", "event"):
        if truth.get(key) is not None:
            return str(truth[key])
    position = truth.get("native") or truth.get("cut")
    if position is not None:
        return json.dumps([truth["donors"], position])
    return truth["id"]


def _fastq_truth_group(truth):
    # Query cuts and strand can differ between copies of the same native event.
    position = truth.get("native")
    if position is None and truth.get("group") is None and truth.get("template_id") is None:
        position = truth.get("cut")
    return (truth["donors"], truth.get("category"), position, truth.get("template_id"),
            truth.get("group"), truth.get("event"))


def _fastq_truth_event(truth):
    """cut and equiv are query coordinates. Some records also include the left query cut."""
    native = truth.get("native") or []
    cut = truth.get("cut")
    if cut is None:
        coords = truth.get("query_cuts") or native
        cut = coords[0] if coords else None
    donors = truth["donors"]
    return dict(left=donors[0], right=donors[-1], native=native, cut=cut, equiv=truth.get("equiv"))


def fit_cal_v2_fastq(
    predictions, truths, *, label_mode: str = "equiv", constructs=None,
    l2_grid: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
    seed: int = 42, temperature_scale: bool = True,
) -> dict[str, Any]:
    """Fit once per FASTQ call using one representative of each homogeneous cluster."""
    refs = _truth_refs(label_mode, constructs)
    by_id = {}
    for truth in truths.values() if isinstance(truths, dict) else truths:
        require(truth["id"] not in by_id, "duplicate truth ID")
        by_id[truth["id"]] = truth

    data = {t: ([], [], []) for t in TASKS}

    def add(task, features, label, template):
        xs, ys, templates = data[task]
        xs.append(features)
        ys.append(int(label))
        templates.append(template)

    seen = set()
    for row in predictions:
        members = row.get("member_ids") or [row["id"]]
        # CL_00001 etc. are local to a run. Only original read IDs are stable.
        fingerprints = {digest(dict(id=mid, length=row["length"])) for mid in members}
        require(len(fingerprints) == len(members) and seen.isdisjoint(fingerprints),
                "duplicate development read")
        require(all(mid in by_id for mid in members), "missing truth for development read")
        truth = by_id[members[0]]
        names = list(truth["donors"])
        require(names, "missing truth donors")
        group = _fastq_truth_group(truth)
        if any(_fastq_truth_group(by_id[mid]) != group for mid in members[1:]):
            continue
        seen.update(fingerprints)
        tid = _fastq_template(truth)
        cross, path, points = extract_fastq_features(row)
        events = row.get("events") or []
        if truth.get("category") == "intra_deletion" and len(names) == 1:
            names *= 2
        correct_path = (row.get("fused_state") == ("D" if len(names) > 1 else "N")
                        and list(row.get("donors") or []) == names and len(events) == len(names) - 1)
        if truth.get("category") in ("recomb_skip", "intra_deletion"):
            correct_path = correct_path and all(e.get("kind") == "skip" for e in events)

        add("cross", cross, len(set(names)) >= 2, tid)
        if path:
            add("path", path, correct_path, tid)
        for ev, item in zip(events, points, strict=True):
            if item is not None:
                hit = correct_path and len(events) == 1 and _truth_point_hit(
                    ev, _fastq_truth_event(truth), label_mode, refs)
                add("points", item[0], hit, tid)

    require(seen, "empty development set")
    task_data = {t: (np.asarray(x, dtype=float), np.asarray(y, dtype=float), tpl)
                 for t, (x, y, tpl) in data.items()}
    return _fit_tasks(sorted(seen), task_data, l2_grid, seed, temperature_scale, label_mode,
                      feature_mode="fastq")


def _fit_tasks(seen_ids, task_data, l2_grid, seed, temperature_scale, label_mode, *,
               feature_mode: str = "tile"):
    low_cols = (dict.fromkeys(TASKS, 0) if feature_mode == "fastq"
                else {"cross": 6, "path": 0, "points": 4})
    models = {}
    cv_summary = {}

    for task in TASKS:
        X, y, tpls = task_data[task]
        if len(X) == 0:
            raise ValueError(f"No calibration examples for task {task!r}")
        folds = _assign_group_folds(tpls, n_folds=5, seed=seed)
        fold_arr = np.array([folds[t] for t in tpls], dtype=np.int64)

        best_l2 = l2_grid[0]
        best_brier = float("inf")
        best_oof_p = None
        best_oof_logits = None
        l2_scores = {}

        for l2 in l2_grid:
            oof_p = np.zeros(len(X), dtype=float)
            oof_z = np.zeros(len(X), dtype=float)
            for k in range(5):
                tr = fold_arr != k
                va = fold_arr == k
                if not np.any(va):
                    continue
                bias, w = _fit_logreg_irls(X[tr], y[tr], l2=float(l2))
                oof_z[va] = bias + X[va] @ w
                oof_p[va] = _sigmoid(oof_z[va])
            brier = float(np.mean((oof_p - y) ** 2))
            l2_scores[str(l2)] = brier
            if brier < best_brier:
                best_brier = brier
                best_l2 = l2
                best_oof_p = oof_p
                best_oof_logits = oof_z

        temp_low = 1.0
        temp_high = 1.0
        scaled_oof_p = best_oof_p
        if temperature_scale and best_oof_logits is not None:
            is_low = X[:, low_cols[task]] > 0.5
            temp_low = _fit_temperature_1d(best_oof_logits[is_low], y[is_low])
            temp_high = _fit_temperature_1d(best_oof_logits[~is_low], y[~is_low])
            temps = np.where(is_low, temp_low, temp_high)
            scaled_oof_p = _sigmoid(best_oof_logits / temps)

        bias_full, w_full = _fit_logreg_irls(X, y, l2=float(best_l2))
        diag_unscaled = calibration_diagnostics(best_oof_p, y, template_ids=tpls, n_boot=200, seed=seed)
        diag = calibration_diagnostics(scaled_oof_p, y, template_ids=tpls, n_boot=200, seed=seed)
        models[task] = {
            "bias": float(bias_full),
            "weights": [float(v) for v in w_full.tolist()],
            "l2": float(best_l2),
            "temp_low": temp_low,
            "temp_high": temp_high,
            "n_events": int(len(X)),
            "n_templates": int(len(set(tpls))),
        }
        cv_summary[task] = {
            "best_l2": float(best_l2),
            "l2_brier_grid": l2_scores,
            "temp_low": temp_low,
            "temp_high": temp_high,
            "oof_diagnostics_unscaled": diag_unscaled,
            "oof_diagnostics": diag,
        }

    return validate_cal_v2({
        "format": FORMAT_CAL_V2,
        "version": 2,
        "feature_mode": feature_mode,
        "label_mode": label_mode,
        "training_sha256": seen_ids,
        "models": models,
        "cv_summary": cv_summary,
    })


def validate_cal_v2(model: dict[str, Any]) -> dict[str, Any]:
    require(isinstance(model, dict) and model.get("format") == FORMAT_CAL_V2 and model.get("version") == 2,
            "invalid v2 calibration model")
    if "label_mode" in model:
        require(model["label_mode"] in ("exact", "equiv"), "invalid label_mode")
    ids = model.get("training_sha256")
    require(isinstance(ids, list) and ids and all(isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) for s in ids)
            and ids == sorted(set(ids)), "invalid training fingerprints")
    models = model.get("models")
    require(isinstance(models, dict) and set(models) == set(TASKS), "invalid v2 model tasks")
    feature_mode = model.get("feature_mode", "tile")
    require(feature_mode in ("tile", "fastq"), "invalid feature_mode")
    exp_dims = ({"cross": (10,), "path": (10,), "points": (14,)} if feature_mode == "fastq"
                else {"cross": (12,), "path": (10,), "points": (11, 15)})
    for task, dims in exp_dims.items():
        m = models[task]
        require(isinstance(m, dict) and math.isfinite(m["bias"])
                and isinstance(m["weights"], list) and len(m["weights"]) in dims
                and all(math.isfinite(w) for w in m["weights"]),
                f"invalid weights for task {task!r}")
        for tk in ("temp_low", "temp_high"):
            if tk in m:
                require(type(m[tk]) in (int, float) and 0.1 <= float(m[tk]) <= 10.0, f"invalid {tk} for {task!r}")
    return model


def _annotate_row_v2(row: dict[str, Any], model: dict[str, Any], seen: set[str], enforce_training_guard: bool = True):
    fp = digest(row)
    fastq = model.get("feature_mode", "tile") == "fastq"
    if enforce_training_guard:
        ids = model["training_sha256"]
        members = row.get("member_ids") if fastq else None
        for mid in members or [row["id"]]:
            key = fp if mid == row["id"] else digest(dict(id=mid, length=row["length"]))
            i = bisect_left(ids, key)
            require(i == len(ids) or ids[i] != key, "development read reused at application")
    require(fp not in seen, "duplicate application read")
    seen.add(fp)

    cross_x, path_x, pts_x = extract_fastq_features(row) if fastq else extract_features(row)
    models = model["models"]
    is_low = bool(row["low_quality"]) if "low_quality" in row else float(row.get("mean_error", 0.0)) > 0.03

    def score(task: str, vec: list[float]) -> float:
        m = models[task]
        w = m["weights"]
        temp = float(m.get("temp_low", 1.0) if is_low else m.get("temp_high", 1.0))
        z = (m["bias"] + sum(a * b for a, b in zip(vec[:len(w)], w))) / temp
        z = max(-35.0, min(35.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    cross_out = {"probability": score("cross", cross_x), "model_version": "fusion-cal-2"}
    path_out = (
        {"probability": score("path", path_x), "model_version": "fusion-cal-2"}
        if path_x else {"probability": None, "model_version": "fusion-cal-2"}
    )
    pts_out = []
    for item in pts_x:
        if item is None:
            pts_out.append({
                "probability": None,
                "model_version": "fusion-cal-2",
                "equiv_width": None,
                "theoretical_exact_ceiling": None,
            })
        else:
            pvec, eq_w = item
            pts_out.append({
                "probability": score("points", pvec),
                "model_version": "fusion-cal-2",
                "equiv_width": eq_w,
                "theoretical_exact_ceiling": 1.0 / eq_w,
            })
    return dict(row, fusion_confidence_v2={"cross": cross_out, "path": path_out, "points": pts_out})


def annotate_cal_v2(row: dict[str, Any], model: dict[str, Any], enforce_training_guard: bool = True) -> dict[str, Any]:
    return _annotate_row_v2(row, validate_cal_v2(model), set(), enforce_training_guard=enforce_training_guard)


def save_cal_v2(model: dict[str, Any], path: str | Path) -> None:
    validate_cal_v2(model)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(model, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def load_cal_v2(path: str | Path) -> dict[str, Any]:
    return validate_cal_v2(json.loads(Path(path).read_text(encoding="utf-8-sig")))
