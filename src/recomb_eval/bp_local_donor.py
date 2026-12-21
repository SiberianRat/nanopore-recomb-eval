"""Review nearby 5-prime donor alternatives on an accepted adaptive call."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from statistics import median

import edlib

from . import bp_path_review as path
from . import bp_qcal as qc
from .bp_adaptive_q import _pair, coordinates
from .bp_offset_review import _ed, _span


VERSION = "local-donor/2"
HARD_GATE = {"equivalent", "strong_rival", "incomplete"}
AMBIGUOUS = HARD_GATE | {"fragile", "crowded"}
REVIEWED = (AMBIGUOUS - {"incomplete"}) | {"separated"}
ACCEPTED = {"rescued", "existing", "promoted_point"}
LIMIT = 512
DISPLAY = 6
_STATE = None


def _stop(risk, reason):
    return {"risk": risk, "reason": reason}


def _alignment(seq, winner):
    result = edlib.align(seq, winner, mode="NW", task="path")
    aligned = edlib.getNiceAlignment(result, seq.decode("ascii"), winner.decode("ascii"))
    return aligned["query_aligned"], aligned["target_aligned"]


def _block(winner, rival):
    limit = min(len(winner), len(rival))
    left = 0
    while left < limit and winner[left] == rival[left]:
        left += 1
    tail = 0
    while tail < limit - left and winner[-tail-1] == rival[-tail-1]:
        tail += 1
    end, other = len(winner) - tail, len(rival) - tail
    localized = max(end - left, other - left) <= 6
    if not localized:
        localized = _ed(winner[left:end], rival[left:other]) == 1
    return left, end, other, localized


def _quality_window(alignment, qual, start, end):
    # Include inserted read bases at either boundary. For a read deletion
    # the empty read interval still has flanking quality observations.
    read = target = 0
    lo = hi = None
    for q, t in zip(*alignment, strict=True):
        if target == start and lo is None:
            lo = read
        if target == end:
            hi = read
        if target > end:
            break
        read += q != "-"
        target += t != "-"
    if target == start and lo is None:
        lo = read
    if target == end:
        hi = read
    if lo is None or hi is None:
        raise ValueError("inconsistent alignment coordinates")
    a, b = max(0, lo - 2), min(len(qual), hi + 2)
    values = [c - 33 for c in qual[a:b]]
    return dict(read_span=[lo, hi], quality_span=[a, b],
                minQ=min(values), medianQ=median(values))


def _aliases(entries):
    return [dict(parents=[p, m], range=list(span)) for p, m, span in sorted(entries)]


def _default_distance(seq, template):
    cost = _ed(seq, template)
    if type(cost) is not int or cost < 0:
        raise ValueError("invalid unbounded edit distance")
    return cost


def review(base, end, seq, qual, parents, profile, scope_flags=()):
    if base["status"] not in ACCEPTED or not _pair(base["parents"]):
        return _stop("unreviewed", "no_accepted_pair")
    if end != "5p":
        return _stop("unreviewed", "other_end")
    if scope_flags:
        return _stop("unreviewed", "scope_flags")
    if scope_flags is None:
        return _stop("incomplete", "missing_scope_flags")
    point = qc._point(base["ranked_point"])
    if point is None or not 1 <= point[0] <= 96:
        return _stop("unreviewed", "outside_short_arm")
    p, m = base["parents"]
    x, y = point
    if not parents or p not in parents or m not in parents:
        return _stop("incomplete", "missing_parent")
    if any(not isinstance(ref, bytes) or not ref or ref.strip(b"ACGT")
           for ref in parents.values()):
        return _stop("incomplete", "invalid_parent_sequence")
    donor, major = parents[p], parents[m]
    if x > len(donor) or not 0 < y < len(major):
        return _stop("incomplete", "invalid_cut")
    if not isinstance(seq, bytes) or not seq or seq.strip(b"ACGT"):
        return _stop("incomplete", "read_sequence")
    if (not isinstance(qual, bytes) or len(seq) != len(qual)
            or min(qual) < 33 or max(qual) > 126):
        return _stop("incomplete", "read_quality")
    winner = donor[:x] + major[y:]
    winner_cost = _default_distance(seq, winner)
    aliases = {winner: {(p, m, tuple(_span(donor, major, x, y)))}}
    costs = {winner: winner_cost}
    winner_distances = {winner: 0}
    rejected = set()
    for name, ref in sorted(parents.items()):
        if name in (p, m):
            continue
        for u in range(max(1, x - 5), min(101, x + 5, len(ref)) + 1):
            center = y + u - x
            # Equal template lengths require v == center. Check that cut even
            # after overflow so winner aliases do not depend on donor order.
            if 0 < center < len(major):
                tail = max(y, center)
                if ref[:u] + major[center:tail] == donor[:x] + major[y:tail]:
                    aliases[winner].add((name, m, tuple(_span(ref, major, u, center))))
            if len(costs) - 1 > LIMIT:
                continue
            for v in range(max(1, center - 2), min(len(major) - 1, center + 2) + 1):
                tail = max(y, v)
                distance = _ed(donor[:x] + major[y:tail], ref[:u] + major[v:tail], k=3)
                if not 1 <= distance <= 3:
                    continue
                template = ref[:u] + major[v:]
                if template in rejected:
                    continue
                if template not in costs:
                    cost = _default_distance(seq, template)
                    if cost > winner_cost + 2:
                        rejected.add(template)
                        continue
                    costs[template] = cost
                    winner_distances[template] = distance
                    if len(costs) - 1 > LIMIT:
                        break
                aliases.setdefault(template, set()).add(
                    (name, m, tuple(_span(ref, major, u, v))))
    if len(costs) - 1 > LIMIT:
        return dict(risk="incomplete", reason="candidate_cap", winner_ed=winner_cost,
                    winner_aliases=_aliases(aliases[winner]), distinct_rivals_at_least=len(costs) - 1)
    scores = {}
    try:
        for template, cost in costs.items():
            ll = path._fit(seq, qual, template, profile, cost)
            if not math.isfinite(ll):
                return _stop("incomplete", "nonfinite_fit")
            scores[template] = ll
    except path._Incomplete:
        return _stop("incomplete", "incomplete_fit")
    rivals = sorted((scores[winner] - ll, t) for t, ll in scores.items() if t != winner)
    if any(not math.isfinite(gap) for gap, _ in rivals):
        return _stop("incomplete", "nonfinite_margin")
    near = [(gap, t) for gap, t in rivals if gap <= 8]
    best = rivals[0][0] if rivals else None
    alignment = _alignment(seq, winner) if near else None
    displayed = []
    fragile_block = None
    for gap, template in near:
        start, end_w, end_t, localized = _block(winner, template)
        window = _quality_window(alignment, qual, start, end_w)
        first_fragile = (fragile_block is None and localized and window["minQ"] < 20
                         and gap <= math.log(400))
        if len(displayed) >= DISPLAY and not first_fragile:
            continue
        evidence = dict(margin=gap, ed=costs[template], distance_to_winner=winner_distances[template],
                        aliases=_aliases(aliases[template]), winner_span=[start, end_w],
                        rival_span=[start, end_t], localized=localized, **window)
        if first_fragile:
            fragile_block = evidence
        if len(displayed) < DISPLAY:
            displayed.append(evidence)
    log_support = None
    if near:
        log_support = -best + math.log(sum(math.exp(best - gap) for gap, _ in near))
    equivalent = any(name != p for name, _, _ in aliases[winner])
    risk = "separated"
    if equivalent:
        risk = "equivalent"
    elif best is not None and best <= math.log(30):
        risk = "strong_rival"
    elif fragile_block is not None:
        risk = "crowded" if log_support >= -math.log(100) else "fragile"
    return dict(risk=risk, winner_aliases=_aliases(aliases[winner]), winner_ed=winner_cost,
                distinct_rivals=len(rivals), near_rivals=len(near), best_margin=best,
                fragile_block=fragile_block,
                rival_log_support=log_support, rivals=displayed, truncated=len(near) > DISPLAY)


def _init(parents, model):
    global _STATE
    from .bp_pipeline_v3 import default_phred_profile_v3
    _STATE = parents, model, default_phred_profile_v3()


def _score(item):
    row, seq, qual, scope_flags = item
    parents, model, profile = _STATE
    base = qc._apply(row, model)
    audit = review(base, row["adaptive"].get("winner_end"), seq, qual, parents, profile, scope_flags)
    return dict(id=qc._id(row), base=base, fallback=qc.baseline(row), local=audit)


def _match(left, right, seen):
    ident = qc._id(left)
    if ident != qc._id(right) or ident in seen:
        raise ValueError(f"duplicate or mismatched ID at {ident}")
    seen.add(ident)


def _items(reports, jobs):
    seen = set()
    for row, (meta, seq, qual, _) in zip(reports, jobs, strict=True):
        _match(row, meta, seen)
        yield row, seq, qual, meta.get("scope_flags")


def _load(pathname):
    with qc._open(pathname, "r") as stream:
        return json.load(stream, parse_constant=qc._invalid)


def _scores(args):
    from .bp_compete_cli import _jobs
    from .bp_pipeline_v3 import _fragment_count
    from .io_preprocess import iter_fastq
    from .reference import load_design_manifest

    model = qc.validate(_load(args.base_model))
    design = load_design_manifest(args.manifest, num_fragments=_fragment_count(args.manifest))
    refs = {c.construct_id: c.fragments for c in design.constructs}
    if args.background:
        from .bp_shared_background import condition
        refs, _, _ = condition(refs, args.background)
    parents = {name: b"".join(s.encode("ascii") if isinstance(s, str) else s for s in frags)
               for name, frags in refs.items()}
    calls = qc._rows(args.calls) if args.calls else None
    items = _items(qc._rows(args.reports), _jobs(iter_fastq(args.fastq), calls))
    if args.workers == 1:
        _init(parents, model)
        yield from map(_score, items)
        return
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(parents, model)) as pool:
        while batch := list(islice(items, args.workers * 16)):
            yield from pool.map(_score, batch, chunksize=4)


def _prob(value):
    if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1):
        raise ValueError("invalid old probability")
    return value


def _keys(score, endpoint):
    base = score["base"]
    origin = "rescue" if base["status"] == "rescued" else "existing"
    group = f"{origin}/{score['local']['risk']}"
    if endpoint == "exact":
        size = len(coordinates(base["ranges"]))
        group += "/single" if size == 1 else "/multiple" if size else "/unknown"
    old = _prob(base[endpoint + "_probability"])
    return group, "unknown" if old is None else str(min(4, int(old * 5))), old


def _eligible(score):
    ident = qc._id(score)
    if any(qc._id(score[k]) != ident for k in ("base", "fallback")):
        raise ValueError("inconsistent nested ID")
    risk = score["local"]["risk"]
    if risk not in REVIEWED | {"incomplete", "unreviewed"}:
        raise ValueError("unknown local risk")
    accepted = score["base"]["status"] in ACCEPTED and _pair(score["base"]["parents"])
    if risk in REVIEWED and not accepted:
        raise ValueError("review requires an accepted ordered pair")
    return accepted and risk in REVIEWED


def fit(pairs):
    model = dict(version=VERSION, path={}, exact={})
    seen = set()
    for scores, labels in pairs:
        for score, truth in zip(scores, labels, strict=True):
            _match(score, truth, seen)
            names = truth["parents"]
            if not isinstance(names, list) or any(not isinstance(n, str) or not n for n in names):
                raise ValueError("invalid truth parents")
            x, y = truth["x"], truth["y"]
            target = None if x is None and y is None else qc._point([x, y])
            if not _eligible(score):
                continue
            base = score["base"]
            right = base["parents"] == names
            point = qc._point(base["ranked_point"])
            for endpoint in ("path", "exact"):
                if endpoint == "exact" and point is None:
                    continue
                group, band, _ = _keys(score, endpoint)
                counts = model[endpoint].setdefault(group, {}).setdefault(band, [0, 0])
                counts[0] += 1
                counts[1] += int(right and (endpoint == "path" or point == target))
    return validate(model)


def validate(model):
    if not isinstance(model, dict) or model.get("version") != VERSION:
        raise ValueError("incompatible local donor model")
    for endpoint in ("path", "exact"):
        groups = {f"{origin}/{risk}" for origin in ("existing", "rescue") for risk in REVIEWED}
        if endpoint == "exact":
            groups = {f"{g}/{size}" for g in groups for size in ("single", "multiple", "unknown")}
        table = model.get(endpoint)
        if not isinstance(table, dict) or table.keys() - groups:
            raise ValueError("invalid local calibration groups")
        for bins in table.values():
            if not isinstance(bins, dict) or bins.keys() - {"unknown", "0", "1", "2", "3", "4"}:
                raise ValueError("invalid probability bins")
            for counts in bins.values():
                if (not isinstance(counts, list) or len(counts) != 2
                        or any(type(n) is not int for n in counts)
                        or not 0 <= counts[1] <= counts[0] or not counts[0]):
                    raise ValueError("invalid local calibration counts")
    return model


def _estimate(score, endpoint, table):
    group, band, old = _keys(score, endpoint)
    bins = table.get(group, {})
    total = sum(n for n, _ in bins.values())
    n, hits = bins.get(band, [0, 0])
    info = dict(group=group, band=band, support=total, bin_support=n,
                warning="no_support" if not n else "limited_support" if n < 20 else None)
    if not n:
        return dict(info, estimate=old)
    other_n = total - n
    other_hits = sum(h for _, h in bins.values()) - hits
    # Disjoint coarse evidence. Jeffreys prior avoids certainty after an
    # all-success sample. Risky calls get no optimistic old-model pseudocounts.
    alpha, beta = 0.5, 0.5
    if score["local"]["risk"] == "separated" and old is not None:
        alpha += 4 * old
        beta += 4 * (1 - old)
    if other_n:
        weight = min(4, other_n)
        coarse = (other_hits + 0.5) / (other_n + 1)
        alpha += weight * coarse
        beta += weight * (1 - coarse)
    estimate = (hits + alpha) / (n + alpha + beta)
    if old is not None and (n < 20 or score["local"]["risk"] != "separated"):
        estimate = min(old, estimate)
    return dict(info, estimate=estimate)


def _supported(estimates, endpoint, minimum):
    info = estimates.get(endpoint)
    return (info is not None and info["bin_support"] >= 20
            and info["estimate"] is not None and info["estimate"] >= minimum)


def apply(score, model, strict=False, gate=False):
    if strict and gate:
        raise ValueError("strict and gate are mutually exclusive")
    if model.get("version") != VERSION:
        raise ValueError("incompatible local donor model")
    eligible = _eligible(score)
    base = score["base"]
    risk = score["local"]["risk"]
    result = dict(base)
    old = {e: base[e + "_probability"] for e in ("path", "exact")}
    estimates = {}
    if eligible:
        for e in ("path", "exact"):
            if e == "exact" and base["ranked_point"] is None:
                continue
            info = _estimate(score, e, model[e])
            if e == "exact" and info["estimate"] is not None:
                pp = estimates["path"]["estimate"]
                info["estimate"] = min(info["estimate"], pp) if pp is not None else None
            estimates[e] = info
            result[e + "_probability"] = info["estimate"]
    flagged = risk in AMBIGUOUS
    rescue = flagged and base["status"] == "rescued"
    path_demoted = rescue and (strict or (gate and (
        risk in HARD_GATE or not _supported(estimates, "path", 0.95))))
    point_demoted = (rescue and gate and not path_demoted and base["selected_point"] is not None
                     and not _supported(estimates, "exact", 0.60))
    proposal = None
    if path_demoted or point_demoted:
        proposal = dict(call=dict(result), calibration=estimates)
    if path_demoted:
        result = dict(score["fallback"])
    elif point_demoted:
        result["selected_point"] = None
    warnings = [f"{endpoint}:{info['warning']}" for endpoint, info in estimates.items()
                if info["warning"]]
    if risk == "incomplete":
        warnings.append("incomplete_review:no_local_calibration")
    result.update(local=score["local"], old_probabilities=old, local_calibration=estimates,
                  local_flagged=flagged, strict_demoted=strict and path_demoted,
                  path_demoted=path_demoted, point_demoted=point_demoted,
                  local_warnings=warnings, reviewed_proposal=proposal)
    return result


def _write(stream, row):
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    score = cmds.add_parser("score")
    for name in ("reports", "base-model", "manifest", "fastq", "calls", "background"):
        score.add_argument("--" + name, type=Path, required=name not in ("calls", "background"))
    score.add_argument("--workers", type=int, default=1)
    train = cmds.add_parser("fit")
    for name in ("scores", "truth"):
        train.add_argument("--" + name, nargs="+", type=Path, required=True)
    predict = cmds.add_parser("apply")
    predict.add_argument("--scores", type=Path, required=True)
    predict.add_argument("--model", type=Path, required=True)
    mode = predict.add_mutually_exclusive_group()
    mode.add_argument("--strict", action="store_true")
    mode.add_argument("--gate", action="store_true")
    for sub in (score, train, predict):
        sub.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    for key, value in vars(args).items():
        if key == "out":
            continue
        for src in value if isinstance(value, list) else [value]:
            if isinstance(src, Path) and (src.resolve() == args.out.resolve() or
                    (src.exists() and args.out.exists() and src.samefile(args.out))):
                parser.error("out must differ from inputs")
    if args.command == "score" and args.workers < 1:
        parser.error("workers must be positive")
    with qc._output(args.out) as stream:
        if args.command == "score":
            for row in _scores(args):
                _write(stream, row)
        elif args.command == "fit":
            pairs = zip(args.scores, args.truth, strict=True)
            _write(stream, fit((qc._rows(s), qc._rows(t)) for s, t in pairs))
        else:
            model = validate(_load(args.model))
            seen = set()
            for row in qc._rows(args.scores):
                ident = qc._id(row)
                if ident in seen:
                    raise ValueError(f"duplicate ID at {ident}")
                seen.add(ident)
                _write(stream, apply(row, model, strict=args.strict, gate=args.gate))


if __name__ == "__main__":
    main()
