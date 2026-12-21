"""Review single-event structural evidence in input order."""
import argparse
import gzip
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import islice
from pathlib import Path

from .bp_compete_cli import _jobs, _predict
from .bp_identifiability import review
from .bp_pipeline_v3 import _fragment_count, default_phred_profile_v3
from .bp_shared_background import compare, condition
from .bp_snv_review import corroborate, snv_evidence
from .io_preprocess import iter_fastq
from .reference import load_design_manifest


_path_review = None
_DONOR_MODES = ("donor", "coupled", "adaptive")
_STABILITY_MODES = ("propagate", "stable", *_DONOR_MODES)


def _open(path):
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, "rt", encoding="utf-8")


def _records(path):
    with _open(path) as stream:
        for line in stream:
            yield json.loads(line)


def _mapping(path):
    groups = {}
    if path:
        with _open(path) as stream:
            for line in stream:
                ident, group = line.rstrip("\r\n").split("\t")
                if not ident or not group or ident in groups:
                    raise ValueError("empty or duplicate group mapping")
                groups[ident] = group
    return groups


def _inputs(args):
    calls = _records(args.calls) if args.calls else None
    jobs = _jobs(iter_fastq(args.fastq), calls)
    seen = set()
    if args.predictions is None:
        for job in jobs:
            ident = job[0]["id"]
            if ident in seen:
                raise ValueError(f"duplicate input ID at {ident}")
            seen.add(ident)
            yield job, None
        return

    for job, record in zip(jobs, _records(args.predictions), strict=True):
        meta = job[0]
        ident = meta["id"]
        raw = record["stages"]["full"] if "stages" in record else record
        if ident in seen or ident != record["id"] or raw.get("id", ident) != ident:
            raise ValueError(f"duplicate or mismatched prediction ID at {ident}")
        if raw.get("scope_flags", []) != meta["scope_flags"]:
            raise ValueError(f"scope flags differ at {ident}")
        seen.add(ident)
        yield job, raw


def _init(refs, offset, structure_only, direct, counter_refs=None, terminal=False,
          arm_blocks=False, joint_arms=False, burst=False, soft=False, path_review=None):
    global _refs, _parents, _resolve, _structure_only, _profile
    global _counter_refs, _counter_parents, _terminal_profile
    global _arm_blocks, _joint_arms, _burst, _soft, _path_review
    _path_review = path_review
    _soft = soft or path_review is not None
    _burst = burst or _soft
    _joint_arms = joint_arms or _burst
    _arm_blocks = arm_blocks or _joint_arms
    _refs = refs
    _parents = {name: b"".join(parts) for name, parts in refs.items()}
    _counter_refs = counter_refs
    _counter_parents = ({name: b"".join(parts) for name, parts in counter_refs.items()}
                        if counter_refs is not None else None)
    _structure_only = structure_only
    _profile = default_phred_profile_v3() if direct else None
    _terminal_profile = None
    if terminal or _arm_blocks:
        _terminal_profile = _profile if direct else default_phred_profile_v3()
    _resolve = None
    if offset:
        from .bp_offset_review import resolve
        _resolve = resolve


def _evaluate(item, refs, parents, structure_only):
    job, raw = item
    meta, seq, qual, _ = job
    if raw is None:
        raw = _predict(job, refs, _profile)
    base = review(raw, parents)
    final = (_resolve(seq, qual, refs, raw, base.copy()) if _resolve else
             dict(base, ranges=raw.get("ranges", [])))
    if _joint_arms:
        from .bp_joint_arms import refine
        final = refine(seq, qual, refs, raw, final, _profile, soft=_soft)
    if _burst:
        from .bp_burst import compete
        final = compete(seq, qual, parents, raw, final, _profile)
    stability_mode = _path_review in _STABILITY_MODES
    if _path_review is not None:
        from .bp_path_review import review as review_path
        final = review_path(seq, qual, parents, refs, final, _profile,
                            "local" if stability_mode else _path_review, raw=raw)
    local_final = final
    if stability_mode:
        from .bp_stability import stabilize
        mode = "stable" if _path_review in _DONOR_MODES else _path_review
        final = stabilize(seq, qual, parents, refs, final, _profile, mode, raw=raw)
    checks, reranked = {}, []
    if _resolve is not None:
        from .bp_evidence_checks import sensitivity
        checks = sensitivity(seq, qual, refs, raw, final)
    call = local_final["call"]
    if not ((_joint_arms and local_final["joint"]["status"] == "accepted")
            or (_burst and local_final["burst"]["status"] == "competitive")):
        local = local_final.get("path_review", {}).get("local", {})
        if (_path_review == "local" or stability_mode) and local.get("applied") and _resolve is not None:
            previous = local_final["path_review"]["baseline"]
            previous_checks = sensitivity(seq, qual, refs, raw, previous)
            call = previous_checks.get("strict_call", previous["call"])
            local["previous_decision_call"] = call
        elif (_resolve is not None and stability_mode
              and final.get("ranges") != local_final.get("ranges")):
            call = sensitivity(seq, qual, refs, raw, local_final).get("strict_call", call)
        else:
            call = checks.get("strict_call", call)
    decision = dict(source=final["source"], call=call, molecular_origin="unresolved")
    if stability_mode:
        stability = final["stability"]
        decision.update(path_confidence=stability["path_confidence"],
                        robust_parents=stability["robust_parents"])
    if _path_review is not None:
        path = local_final["path_review"]
        decision.update(path_status=path["path_status"],
                        confirmed_parents=path["confirmed_parents"])
        if (path.get("mixed", {}).get("demote")
                or (final["source"] == "cross" and path["path_status"] != "unique")):
            decision["call"] = "ambiguous"
    if _path_review in _DONOR_MODES:
        from .bp_donor_joint import assess as review_donors, point_in_ranges
        stable_final = final
        donor_mode = "coupled" if _path_review == "adaptive" else _path_review
        final = review_donors(seq, qual, parents, refs, stable_final, _profile,
                              donor_mode, raw, issued=decision["call"])
        audit = final["donor_joint"]
        if audit["changed"]:
            from .bp_terminal import assess as assess_terminal
            probe = dict(id=meta["id"], base=base, final=final, decision=decision,
                         snv=None, checks=checks, reranked=[])
            term = assess_terminal(seq, qual, parents, probe, _terminal_profile, refs)
            points = [term[k] for k in ("selected_point", "suggested_point",
                                        "confirmed_point", "unprotected_point",
                                        "representative_point", "ranked_point")
                      if term.get(k) is not None]
            if (not points or list(term.get("parents") or []) != list(final["parents"])
                    or term.get("end") != audit["end"]
                    or not all(point_in_ranges(p, final["ranges"]) for p in points)):
                audit.update(reason="terminal_point_guard", changed=False, incomplete=True,
                             status="incomplete", after=audit["before"])
                audit.pop("previous")
                final = dict(stable_final, donor_joint=audit)
        decision.update(donor_conflict=audit["conflict"], donor_status=audit["status"])
    snv = None
    if not structure_only:
        snv = snv_evidence(seq, qual, refs, raw, final)
        if _resolve is not None:
            from .bp_evidence_checks import rerank
            reranked = rerank(seq, qual, refs, raw, snv)
        snv["exploratory"] = True
    return dict(id=meta["id"], base=base, final=final, decision=decision,
                snv=snv, checks=checks, reranked=reranked)


def _process(item):
    row = _evaluate(item, _refs, _parents, _structure_only)
    if _counter_refs is not None:
        counter = _evaluate((item[0], None), _counter_refs, _counter_parents, True)
        row["background"] = compare(row, counter)
    if _terminal_profile is not None:
        from .bp_terminal import assess
        job = item[0]
        term = assess(job[1], job[2], _parents, row, _terminal_profile, _refs)
        if _path_review is not None:
            term["path_status"] = row["decision"]["path_status"]
            flagged = term["path_status"] != "unique"
            if _path_review in _STABILITY_MODES:
                stability = row["final"]["stability"]
                term.update(path_confidence=stability["path_confidence"],
                            robust_parents=stability["robust_parents"],
                            unstable_cut=stability["unstable_cut"],
                            position_incomplete=stability["position_incomplete"],
                            stability_tested=stability["tested"],
                            stability_incomplete=stability["incomplete"])
                flagged |= (not stability["robust_parents"] or stability["unstable_cut"]
                            or stability["incomplete"] or stability["position_incomplete"]
                            or stability["action"] in ("extended", "restored_baseline"))
            if _path_review in _DONOR_MODES:
                audit = row["final"]["donor_joint"]
                term.update(donor_status=audit["status"], donor_conflict=audit["conflict"],
                            donor_incomplete=audit["incomplete"],
                            coordinates_exploratory=audit["changed"])
                if audit["changed"]:
                    term["exploratory_point"] = list(row["final"]["offset_point"])
                    term["possible_junction"] = audit["possible_junction"]
                flagged |= audit["conflict"] or audit["incomplete"] or audit["changed"]
            if flagged:
                if term.get("selected_point") is not None:
                    term["ranked_point"] = term["selected_point"]
                if term["status"] == "switch_supported":
                    term["status"] = "inconclusive"
                for field in ("confirmed_point", "selected_point", "suggested_point",
                              "unprotected_point"):
                    term.pop(field, None)
        row["terminal"] = term
        if _arm_blocks:
            row["arm_blocks"] = None
            if (term.get("status") in ("switch_supported", "error_prone", "inconclusive")
                    and term.get("suggested_point") is not None):
                from .bp_arm_blocks import analyze
                x, y = term["suggested_point"]
                left, right = (_parents[name] for name in term["parents"])
                end = term["end"]
                major = right if end == "5p" else left
                row["arm_blocks"] = analyze(job[1], job[2], left[:x] + right[y:],
                                            major, end, x)
    if _path_review == "adaptive":
        from .bp_adaptive_q import assess as assess_adaptive
        meta, seq, qual, _ = item[0]
        row["adaptive"] = assess_adaptive(seq, qual, _parents, row, _terminal_profile, meta["scope_flags"])
    return row


def _ordered(args, refs, counter_refs=None):
    jobs = _inputs(args)
    initargs = (refs, args.offset, args.structure_only, args.predictions is None,
                counter_refs, getattr(args, "terminal_evidence", False),
                getattr(args, "arm_blocks", False), getattr(args, "joint_arms", False),
                getattr(args, "burst_competition", False), getattr(args, "soft_arms", False),
                getattr(args, "path_review", None))
    if args.workers == 1:
        _init(*initargs)
        yield from map(_process, jobs)
        return
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=initargs) as pool:
        while batch := list(islice(jobs, 8 * args.workers)):
            yield from pool.map(_process, batch)


@contextmanager
def _compressed(path):
    import io
    with path.open("wb") as dest, gzip.GzipFile(filename="", mode="wb", fileobj=dest,
                                                mtime=0) as gz, io.TextIOWrapper(
            gz, encoding="utf-8", newline="\n") as stream:
        yield stream


def _line(stream, obj):
    stream.write(json.dumps(obj, allow_nan=False) + "\n")


def _run(args, dest):
    design = load_design_manifest(args.manifest, num_fragments=_fragment_count(args.manifest))
    refs = {c.construct_id: c.fragments for c in design.constructs}
    counter_refs = audit = None
    background_statuses = Counter()
    if getattr(args, "background", None) is not None:
        refs, counter_refs, audit = condition(refs, args.background)
    mapping = _mapping(args.groups)
    remaining = Counter(mapping.values())
    pending = defaultdict(list)
    totals = dict(reads=0, eligible=0, priority=0, with_sites=0)
    statuses = Counter()
    sources = Counter()
    calls = Counter()
    path_statuses = Counter()
    path_budgets = Counter()
    confidence_counts = Counter()
    action_counts = Counter()
    donor_counts = Counter()
    donor_reasons = Counter()
    donor_totals = dict(tested=0, conflict=0, incomplete=0, changed=0)
    incomplete_count = 0
    unstable_count = 0
    offset_statuses = Counter()
    burst_enabled = getattr(args, "burst_competition", False) or getattr(args, "soft_arms", False)
    burst_statuses = Counter()
    joint_enabled = getattr(args, "joint_arms", False) or burst_enabled
    blocks_enabled = joint_enabled or getattr(args, "arm_blocks", False)
    joint_statuses = Counter()
    block_statuses = Counter()
    with ExitStack() as stack:
        reports = stack.enter_context(_compressed(dest / "reports.jsonl.gz"))
        if args.groups:
            groups = stack.enter_context((dest / "groups.jsonl").open("w", encoding="utf-8"))
        for row in _ordered(args, refs, counter_refs):
            if getattr(args, "path_review", None) is not None:
                path_statuses[row["decision"]["path_status"]] += 1
                if getattr(args, "path_review", None) in _DONOR_MODES:
                    donor = row["final"]["donor_joint"]
                    donor_counts[donor["status"]] += 1
                    donor_reasons[donor["reason"]] += 1
                    for key in donor_totals:
                        donor_totals[key] += int(donor[key])
                if "stability" in row["final"]:
                    stability = row["final"]["stability"]
                    confidence_counts[stability["path_confidence"]] += 1
                    action_counts[stability["action"]] += 1
                    incomplete_count += stability["incomplete"]
                    unstable_count += stability["unstable_cut"]
                budget = row["final"]["path_review"].get("budget_exception")
                if budget:
                    path_budgets[budget] += 1
            if audit is not None:
                background_statuses[row["background"]["status"]] += 1
            if burst_enabled:
                burst_statuses[row["final"]["burst"]["status"]] += 1
            if joint_enabled:
                joint_statuses[row["final"]["joint"]["status"]] += 1
            if blocks_enabled:
                status = "scored" if row["arm_blocks"] is not None else "unscored"
                block_statuses[status] += 1
            snv = row["snv"]
            ident = row["id"]
            if args.groups:
                if ident not in mapping:
                    raise ValueError(f"missing group for {ident}")
                group = mapping.pop(ident)
                pending[group].append(dict(snv, id=ident))
                remaining[group] -= 1
                if remaining[group] == 0:
                    result = corroborate(pending.pop(group))
                    statuses[result["status"]] += 1
                    _line(groups, dict(result, group=group, exploratory=True))
            if snv is not None:
                del snv["observations"], snv["reference"]
                totals["eligible"] += snv["eligible"]
                totals["priority"] += snv["priority"]
                totals["with_sites"] += bool(snv["sites"])
            totals["reads"] += 1
            sources[row["decision"]["source"]] += 1
            calls[row["decision"]["call"]] += 1
            fallback = "unknown" if args.offset else "disabled"
            offset_statuses[row["final"].get("offset_status", fallback)] += 1
            _line(reports, row)
        if mapping:
            raise ValueError("group mapping contains IDs absent from input")
    if args.groups:
        totals["groups"] = dict(statuses)
    if getattr(args, "path_review", None) is not None:
        totals["path_status"] = dict(path_statuses)
        totals["path_budget_exceptions"] = dict(path_budgets)
    if getattr(args, "path_review", None) in _DONOR_MODES:
        totals["donor_joint"] = dict(statuses=dict(donor_counts),
                                     reasons=dict(donor_reasons), **donor_totals)
    if getattr(args, "path_review", None) in _STABILITY_MODES:
        totals.update(path_confidence=dict(confidence_counts),
                      stability_actions=dict(action_counts),
                      stability_incomplete=incomplete_count, unstable_cuts=unstable_count)
    if audit is not None:
        totals["background"] = dict(audit=audit, statuses=dict(background_statuses))
    if joint_enabled:
        totals["joint_status"] = dict(joint_statuses)
    if burst_enabled:
        totals["burst_status"] = dict(burst_statuses)
    if blocks_enabled:
        totals["arm_blocks_status"] = dict(block_statuses)
    if blocks_enabled or getattr(args, "terminal_evidence", False):
        totals["terminal_enabled"] = True
    totals.update(decision_source=dict(sources), decision_call=dict(calls),
                  offset_status=dict(offset_statuses), offset_enabled=args.offset,
                  prediction_mode="cached" if args.predictions else "direct",
                  snv_exploratory=True, snv_enabled=not args.structure_only)
    (dest / "summary.json").write_text(json.dumps(totals, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "fastq", "out-dir"):
        parser.add_argument("--" + flag, required=True, type=Path)
    core = parser.add_mutually_exclusive_group(required=True)
    core.add_argument("--oriented-core", action="store_true")
    core.add_argument("--calls", type=Path)
    parser.add_argument("--groups", type=Path)
    prediction = parser.add_mutually_exclusive_group()
    prediction.add_argument("--predictions", type=Path, help="reuse ordered raw full predictions")
    prediction.add_argument("--background", type=Path, help="registered sample SNV profile")
    parser.add_argument("--offset", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--terminal-evidence", action="store_true",
                        help="assess short-arm evidence and report a representative cut")
    parser.add_argument("--arm-blocks", action="store_true",
                        help="also score marker blocks at the terminal representative cut")
    parser.add_argument("--joint-arms", action="store_true",
                        help="review independent terminal cuts and report marker blocks")
    parser.add_argument("--burst-competition", action="store_true",
                        help="compare switches with compact substitution tracts")
    parser.add_argument("--soft-arms", action="store_true",
                        help="enable distributed quality-weighted markers and tract competition")
    parser.add_argument("--path-review",
                        choices=("aliases", "mixed", "local", *_STABILITY_MODES),
                        help="review aliases, mixed events, local cuts, stability or terminal donors")
    parser.add_argument("--structure-only", action="store_true",
                        help="skip exploratory SNV evidence and re-ranking")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    args.soft_arms |= args.path_review is not None
    args.burst_competition |= args.soft_arms
    args.joint_arms |= args.burst_competition
    if args.joint_arms and (not args.offset or args.predictions is not None):
        parser.error("--joint-arms requires offset review and direct predictions")
    if args.structure_only and args.groups:
        parser.error("--groups cannot be used with --structure-only")
    target = args.out_dir
    if args.workers < 1 or os.path.lexists(target):
        parser.error("workers must be positive and out-dir must be fresh")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=f".{target.name}-"))
    try:
        _run(args, staging)
        if os.path.lexists(target):
            raise FileExistsError(target)
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


if __name__ == "__main__":
    main()
