"""EM inference, synthesis edit mixture fitting and uncertainty propagation."""

from __future__ import annotations

from collections import defaultdict
import math
from multiprocessing import Pool

import numpy as np

from . import audit
from .error_model import MAX_EDIT_FRACTION, poisson, q_stratum_index
from .likelihood_hmm import (
    _exclude_self,
    _jump_terms,
    forward_backward,
    lse,
    transitions,
    valid_log_priors,
)
from .reference import polish


def _visits(emit, prior, trans, ids, probs, null, defect):
    """P(chimera AND ever uses i), subtracting all paths that avoid i."""
    b, _, n = emit.shape
    result = np.zeros((b, n))
    selected = probs[:, 1] > 1e-12
    if n == 1 or not selected.any():
        return result
    e = emit[selected]
    log_prior = np.log(prior)
    log_nondef = np.log1p(-defect)
    terms = _jump_terms(prior, trans)
    alpha = log_prior + e[:, 0]
    for j, (stay, target, source) in enumerate(terms, 1):
        alpha = np.logaddexp(alpha + stay, _exclude_self(alpha + source) + target) + e[:, j]
    ll = lse(alpha, axis=1)
    norm = np.logaddexp(ll + log_nondef, null[selected] + np.log(defect))
    patterns, indices = np.unique(ids, axis=0, return_index=True)
    pattern_emit = e.sum(axis=1)[:, indices]
    states = np.arange(n)
    for i in states:
        keep = states != i
        kept_ids = ids[keep]
        a = log_prior[keep] + e[:, 0, keep]
        v = np.where(patterns[:, 0, None] == kept_ids[:, 0], log_prior[keep], -np.inf)
        for j, (stay, target, source) in enumerate(terms, 1):
            # Slice the full-model jump terms to preserve each retained transition's mass.
            kept_target, kept_source = target[keep], source[keep]
            a = np.logaddexp(a + stay, _exclude_self(a + kept_source) + kept_target) + e[:, j, keep]
            v = np.logaddexp(v + stay, _exclude_self(v + kept_source) + kept_target)
            v = np.where(patterns[:, j, None] == kept_ids[:, j], v, -np.inf)
        ll_avoid = lse(a, axis=1)
        valid_avoid = lse(pattern_emit + lse(v, axis=1), axis=1)
        avoid_chimera = np.exp(ll_avoid + log_nondef - norm) * (
            -np.expm1(np.minimum(0.0, valid_avoid - ll_avoid))
        )
        result[selected, i] = np.maximum(0.0, probs[selected, 1] - avoid_chimera)
    return result


def parent_path(emit, prior, trans):
    scores = np.log(prior) + emit[0]
    history = []
    for j, t in enumerate(trans, 1):
        products = scores[:, None] + t
        history.append(products.argmax(axis=0))
        scores = products.max(axis=0) + emit[j]
    path = [int(scores.argmax())]
    for back in reversed(history):
        path.append(int(back[path[-1]]))
    path.reverse()
    return path if len(set(path)) > 1 else list(emit.argmax(axis=1))


def run_em_deconvolution(
    evidence, ref_set, error_model, full_yield_ratio=1.0, max_iter=50, detailed=True
):
    if not evidence:
        raise ValueError("No full-length reads for inference")
    n, m = ref_set.construct_slot_frag_idx.shape
    groups = defaultdict(list)
    for i, item in enumerate(evidence):
        emit, null = item.emissions(error_model)
        groups[item.active].append((i, emit, null))
    batches = {}
    for active, items in groups.items():
        idx, emit, null = zip(*items)
        batches[active] = (np.array(idx), np.array(emit), np.array(null))
    pi = np.full(n, 1 / n)
    rho = np.full(m - 1, 0.02)
    defect = 0.02
    r = len(evidence)
    calls = [None] * r
    converged = False
    for iteration in range(max_iter + 1):
        final = converged or iteration == max_iter
        occ, jumps = np.zeros(n), np.zeros(m - 1)
        null_sum = 0.0
        if final:
            consistent, involved = np.zeros(n), np.zeros(n)
            pairs = [np.zeros((n, n)) for _ in rho]
            posteriors = np.empty((r, 3))
        for active, (idx, emissions, nulls) in batches.items():
            active_ids = list(active)
            ids = ref_set.construct_slot_frag_idx[active_ids]
            prior = pi[active_ids] / pi[active_ids].sum()
            terms = _jump_terms(prior, rho=rho)
            trans = transitions(prior, rho) if final and detailed else None
            valid = valid_log_priors(ids, prior, trans, terms=terms)
            size = max(1, min(256, 200000 // len(active) ** 2)) if (final and detailed) else 512
            for start in range(0, len(idx), size):
                where = idx[start : start + size]
                emit = emissions[start : start + size]
                null = nulls[start : start + size]
                probs, assign, counts, switches, delta, matrices = forward_backward(
                    emit, null, prior, trans, valid, defect, final and detailed, terms=terms
                )
                nondef = probs[:, :2].sum(axis=1)
                occ[active_ids] += np.einsum("bi,b->i", counts, nondef)
                jumps += np.einsum("bj,b->j", switches, nondef)
                null_sum += probs[:, 2].sum()
                if final:
                    posteriors[where] = probs
                    consistent[active_ids] += np.einsum("bi,b->i", assign, probs[:, 0])
                    if detailed:
                        involved[active_ids] += _visits(
                            emit, prior, trans, ids, probs, null, defect
                        ).sum(axis=0)
                        for j, matrix in enumerate(matrices):
                            pairs[j][np.ix_(active_ids, active_ids)] += matrix
                    for k, ordinal in enumerate(where):
                        p = probs[k]
                        best = float(p.max())
                        margin = math.log(max(best, 1e-300) / max(np.sort(p)[-2], 1e-300))
                        path = (
                            tuple(active[v] for v in parent_path(emit[k], prior, trans))
                            if detailed and p[1] >= 0.5
                            else ()
                        )
                        calls[ordinal] = dict(
                            assigned=active[int(assign[k].argmax())],
                            delta_llr_chimera=float(delta[k]),
                            posterior_entropy=float(-p @ np.log(np.maximum(p, 1e-300))),
                            confidence_tier="HIGH"
                            if best >= 0.95 and max(delta[k], margin) >= 5
                            else "MEDIUM"
                            if best >= 0.80
                            else "AMBIGUOUS",
                            path=path,
                        )
        if final:
            break
        new_pi = (occ + 0.5) / (occ.sum() + n * 0.5)
        new_rho = (
            np.clip((0.5 + jumps) / (10 + r - null_sum), 1e-4, 0.8) if n > 1 else np.zeros(m - 1)
        )
        new_defect = float(np.clip((0.5 + null_sum) / (10 + r), 1e-4, 0.95))
        converged = (
            max(abs(new_pi - pi).max(), abs(new_rho - rho).max(initial=0), abs(new_defect - defect))
            < 1e-5
        )
        pi, rho, defect = new_pi, new_rho, new_defect
    total = posteriors.sum(axis=0)
    rate = float(total[0] / total[:2].sum()) if total[:2].sum() else None
    bg = error_model.control_bg_chimera_rate
    metrics = dict(
        topology_success_rate_fl=rate,
        topology_success_rate_fl_bg_adjusted=min(1.0, rate / (1 - bg))
        if rate is not None and bg < 0.5
        else None,
        topology_success_rate_total_yield=float(total[0] / r * full_yield_ratio),
        defect_fraction_fl=float(total[2] / r),
        em_iterations=iteration,
        em_converged=bool(converged),
    )
    return dict(
        metrics=metrics,
        posteriors=posteriors,
        calls=calls,
        pi=pi,
        rho=rho,
        pi_null=defect,
        consistent=consistent,
        involved=involved,
        jumps=jumps,
        pairs=pairs,
    )


class EditMixture:
    """Profile the zero mass at each positive-Poisson mean using group-specific PMFs."""

    def __init__(self, keys, pmfs, max_edit):
        self.keys = sorted(set(keys))
        self.key_index = {key: i for i, key in enumerate(self.keys)}
        self.n = max_edit + 1
        self.base = np.zeros((len(self.keys), self.n))
        for key, row in zip(self.keys, self.base):
            pmf = pmfs[key][: self.n]
            row[: len(pmf)] = pmf
            zero_bins = np.flatnonzero(row == 0)
            if len(zero_bins):
                mass = row.sum() or 1.0
                row[zero_bins] = 1e-7 * np.exp(-zero_bins / 35.0)
                row *= mass / row.sum()
        self.grid = np.r_[np.linspace(0.05, 1.5, 16), np.linspace(2, 15, 14)]
        self.components = np.array([self.component(lam) for lam in self.grid])

    def component(self, lam):
        p = poisson(lam, self.n - 1)
        p[0] = 0
        p /= -math.expm1(-lam)
        return np.stack([np.convolve(row, p)[: self.n] for row in self.base])

    def fit(self, hist, crosscheck=False):
        observed = hist > 0
        h = hist[observed]
        ctrl = self.base[observed]

        def profile(alt):
            diff = ctrl - alt
            lo, hi = np.zeros(len(alt)), np.ones(len(alt))
            for _ in range(28):
                mid = (lo + hi) / 2
                grad = (h * diff / np.maximum(alt + mid[:, None] * diff, 1e-300)).sum(axis=1)
                lo, hi = np.where(grad > 0, mid, lo), np.where(grad > 0, hi, mid)
            perfect = (lo + hi) / 2
            perfect = np.where(perfect < 1e-8, 0.0, np.where(perfect > 1 - 1e-8, 1.0, perfect))
            ll = (
                np.log(np.maximum(perfect[:, None] * ctrl + (1 - perfect[:, None]) * alt, 1e-300))
                @ h
            )
            return ll, perfect

        ll, p = profile(self.components[:, observed])
        k = int(ll.argmax())
        lam, best, pf = self.grid[k], ll[k], p[k]
        a, b = self.grid[max(k - 1, 0)], self.grid[min(k + 1, len(ll) - 1)]
        for _ in range(4):
            grid = np.linspace(a, b, 7)
            ll, p = profile(np.stack([self.component(x)[observed] for x in grid]))
            k = int(ll.argmax())
            if ll[k] > best:
                lam, best, pf = grid[k], ll[k], p[k]
            a, b = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
        result = dict(molecule_error_free_given_topology=float(pf), lambda_syn=float(lam))
        if crosscheck:

            def pure(x):
                component = self.component(x)[observed] if x else ctrl
                mixture = math.exp(-x) * ctrl - math.expm1(-x) * component
                return np.log(np.maximum(mixture, 1e-300)) @ h

            a, b = 0.0, max(15.0, float(self.n))
            for _ in range(35):
                u, v = (2 * a + b) / 3, (a + 2 * b) / 3
                if pure(u) > pure(v):
                    b = v
                else:
                    a = u
            x = max([0.0, (a + b) / 2], key=pure)
            result.update(poisson_lambda=float(x), p_perfect_poisson=math.exp(-x))
        return result


def _hist(counts, key_idx, shape, weights=None):
    return np.bincount(
        key_idx * shape[1] + counts, weights=weights, minlength=math.prod(shape)
    ).reshape(shape)


def _edit_count(task):
    ref, read = task
    return int(audit.cumulative_alignment_edits(ref, read)[-1])


def deconvolve_base_error_free_rate(
    reads, ref_set, error_model, em, *, detailed=True, edit_cache=None, workers=1
):
    post = em["posteriors"]
    ids = np.flatnonzero(post[:, 0] >= 0.80)
    frame_fraction = (
        float(np.mean([ref_set.constructs[em["calls"][i]["assigned"]].in_frame for i in ids]))
        if len(ids)
        else None
    )
    if len(ids) > 5000:
        ids = np.sort(np.random.default_rng(42).choice(ids, 5000, replace=False))
    grouped = defaultdict(list)
    lengths, edit_keys = [], []
    if edit_cache is None:
        edit_cache = {}
    for i in ids:
        j = em["calls"][i]["assigned"]
        c = ref_set.constructs[j]
        read = reads[i]
        grouped[j].append(read)
        # Use the same affine-alignment edit convention as the control.
        edit_keys.append((i, j))
        lengths.append(len(c.full_seq))
    missing = [key for key in edit_keys if key not in edit_cache]
    tasks = [(ref_set.constructs[j].full_seq, reads[i]) for i, j in missing]
    if workers > 1 and len(tasks) >= 32:
        with Pool(workers) as pool:
            edit_cache.update(zip(missing, pool.imap(_edit_count, tasks, chunksize=16)))
    else:
        edit_cache.update(zip(missing, map(_edit_count, tasks)))
    counts = np.array([edit_cache[key] for key in edit_keys], dtype=int)
    consensus = {}
    if detailed and ref_set.mode == "design":
        groups = [sorted(g, key=lambda r: -r.q_mean)[:300] for g in grouped.values()]
        if workers > 1 and len(groups) > 1:
            with Pool(min(workers, len(groups))) as pool:
                sequences = pool.map(polish, groups)
        else:
            sequences = map(polish, groups)
        consensus = {j: seq == ref_set.constructs[j].full_seq for j, seq in zip(grouped, sequences)}
    lengths = np.array(lengths, dtype=int)
    in_bound = counts <= MAX_EDIT_FRACTION * lengths
    tail_outlier_reads = int(np.count_nonzero(~in_bound))
    metrics = dict(
        in_frame_weighted_fraction=frame_fraction,
        consistent_reads_aligned=len(ids),
        tail_outlier_reads=tail_outlier_reads,
        tail_outlier_fraction=tail_outlier_reads / len(counts) if len(counts) else 0.0,
    )
    in_bound_indices = ids[in_bound]
    counts, lengths = counts[in_bound], lengths[in_bound]
    keys = [
        (int(length), q_stratum_index(reads[i].q_mean))
        for i, length in zip(in_bound_indices, lengths)
    ]
    pmfs = {}
    if len(counts):
        max_edit = int(counts.max())
        pmfs = {
            key: error_model.pmf(key[0], q_stratum=key[1], max_k=max_edit) for key in set(keys)
        }
        fit = EditMixture(keys, pmfs, max_edit)
        key_idx = np.array([fit.key_index[key] for key in keys])
        metrics.update(fit.fit(_hist(counts, key_idx, fit.base.shape), crosscheck=True))
    else:
        metrics.update(
            molecule_error_free_given_topology=None,
            lambda_syn=None,
            poisson_lambda=None,
            p_perfect_poisson=None,
        )
    pf = metrics["molecule_error_free_given_topology"]
    topo = em["metrics"]["topology_success_rate_fl"]
    metrics.update(
        overall_perfect_rate_fl=topo * pf if topo is not None and pf is not None else None,
        overall_perfect_in_frame_rate_fl=topo * frame_fraction * pf
        if topo is not None and pf is not None
        else None,
        overall_perfect_yield_total=em["metrics"]["topology_success_rate_total_yield"] * pf
        if pf is not None
        else None,
        naive_zero_edit_fraction=float(np.mean(counts == 0)) if len(counts) else None,
    )
    return dict(
        metrics=metrics,
        indices=ids,
        in_bound_indices=in_bound_indices,
        counts=counts,
        lengths=lengths,
        keys=keys,
        pmfs=pmfs,
        consensus=consensus,
    )


def bootstrap_confidence_intervals(
    posteriors,
    edit_counts,
    control_pmf,
    full_yield_ratio,
    n_boot=400,
    seed=42,
    *,
    indices=None,
    lengths=None,
    keys=None,
):
    post = np.asarray(posteriors)
    counts = np.asarray(edit_counts, dtype=int)
    rng = np.random.default_rng(seed)
    metrics = defaultdict(list)
    if n_boot <= 0:
        return {}
    if len(counts):
        if keys is None:
            keys = lengths if lengths is not None else [0] * len(counts)
        pmfs = control_pmf if isinstance(control_pmf, dict) else dict.fromkeys(keys, control_pmf)
        fit = EditMixture(keys, pmfs, int(counts.max()))
        key_idx = np.array([fit.key_index[key] for key in keys])
    for _ in range(n_boot):
        sample = rng.integers(len(post), size=len(post))
        u = rng.random(len(post))
        correct = u < post[sample, 0]
        usable = u < post[sample, :2].sum(axis=1)
        if not usable.any():
            continue
        rate = correct.sum() / usable.sum()
        metrics["topology_success_rate_fl"].append(rate)
        yld = correct.mean() * full_yield_ratio
        metrics["topology_success_rate_total_yield"].append(yld)
        if len(counts):
            if indices is None:
                idx = rng.integers(len(counts), size=len(counts))
                h = _hist(counts[idx], key_idx[idx], fit.base.shape)
            else:
                freq = np.bincount(sample[correct], minlength=len(post))[indices]
                h = _hist(counts, key_idx, fit.base.shape, weights=freq)
            if h.sum():
                pf = fit.fit(h)["molecule_error_free_given_topology"]
                metrics["molecule_error_free_given_topology"].append(pf)
                metrics["overall_perfect_rate_fl"].append(rate * pf)
                metrics["overall_perfect_yield_total"].append(yld * pf)
    return {
        key: dict(zip(("ci_low", "ci_high"), map(float, np.percentile(v, [2.5, 97.5]))))
        for key, v in metrics.items()
    }


def error_sensitivity_analysis(
    reads, refs, evidence, model, full_yield_ratio, *, edit_cache=None, workers=1
):
    estimates = {}
    for factor in (0.75, 1.35):
        scaled = model.scale(factor)
        em = run_em_deconvolution(evidence, refs, scaled, full_yield_ratio, detailed=False)
        base = deconvolve_base_error_free_rate(
            reads, refs, scaled, em, detailed=False, edit_cache=edit_cache, workers=workers
        )
        estimates[str(factor)] = {**em["metrics"], **base["metrics"]}
    bands = {}
    for key in (
        "topology_success_rate_fl",
        "molecule_error_free_given_topology",
        "overall_perfect_rate_fl",
    ):
        values = [row[key] for row in estimates.values() if row[key] is not None]
        bands[key] = dict(sens_low=min(values), sens_high=max(values)) if len(values) == 2 else None
    return dict(estimates=estimates, bands=bands)
