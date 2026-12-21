"""Offline, per-read competing-hypothesis review."""

import argparse
import gzip
import json
import os
import tempfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from .bp_compete import infer
from .bp_pipeline_v3 import _fragment_count, _profile
from .io_preprocess import iter_fastq, revcomp
from .reference import load_design_manifest


def _archived_rows(stream):
    for number, line in enumerate(stream, 1):
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"invalid calls JSON on line {number}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"calls line {number} must contain one object")
        yield row


def _validate_singleton(row, read):
    rid = read.read_id
    size = row.get("cluster_size")
    if (type(size) is not int or size != 1
            or row.get("is_consensus", False) is not False):
        raise ValueError(f"{rid}: cluster/consensus output requires a new --no-cluster run")

    ids = [row[key] for key in ("read_id", "id") if key in row]
    if not ids or any(value != rid for value in ids):
        raise ValueError(f"{rid}: calls ID mismatch in FASTQ order")
    if row.get("member_ids") != [rid]:
        raise ValueError(f"{rid}: cluster member_ids must contain only the matching read ID")

    lengths = [row[key] for key in ("read_length", "read_len", "length", "seq_len")
               if key in row]
    if not lengths or any(type(n) is not int or n != len(read.sequence) for n in lengths):
        raise ValueError(f"{rid}: archived read length missing or inconsistent with FASTQ")


def _prepare(read, row):
    rid, seq, qual = read.read_id, read.sequence, read.quality
    if len(seq) != len(qual):
        raise ValueError(f"{rid}: FASTQ sequence and quality lengths differ")
    record = {"id": rid, "fused_state": None, "donors": None, "scope_flags": []}
    if row is None:
        return record, seq, qual, ()

    _validate_singleton(row, read)
    donors, events = row.get("donors"), row.get("events")
    if not isinstance(donors, list) or not all(isinstance(d, str) for d in donors):
        raise ValueError(f"{rid}: expected an array of donor names")
    if not isinstance(events, list) or not all(
        isinstance(event, dict) and isinstance(event.get("kind"), str) for event in events
    ):
        raise ValueError(f"{rid}: expected an array of events with a kind")
    record.update(fused_state=row.get("fused_state"), donors=donors)

    flags = record["scope_flags"]
    strand, span = row.get("strand"), row.get("core_span")
    if strand not in ("+", "-"):
        flags.append("unorientable")
    if not (isinstance(span, list) and len(span) == 2
            and all(type(n) is int for n in span)
            and 0 <= span[0] < span[1] <= len(seq)):
        flags.append("invalid_core_span")
    for field in ("truncation_5p", "truncation_3p"):
        value = row.get(field)
        if type(value) is not int or value < 0:
            flags.append(f"invalid_{field}")
        elif value:
            flags.append(field)
    kinds = {event["kind"] for event in events}
    if "return" in kinds:
        flags.append("return")
    if len(events) > 1:
        flags.append("multiple_events")
    if "skip" in kinds and len(set(donors)) > 1:
        flags.append("cross_and_skip")
    if len(donors) > 2:
        flags.append("donor_path_over_two")
    if flags:
        return record, b"", b"", ()

    if strand == "-":
        seq, qual = revcomp(seq), qual[::-1]
    lo, hi = span
    return record, seq[lo:hi], qual[lo:hi], tuple(donors)


def _jobs(reads, calls):
    pairs = ((read, None) for read in reads) if calls is None else zip(
        reads, calls, strict=True
    )
    seen = set()
    for read, row in pairs:
        if read.read_id in seen:
            raise ValueError(f"duplicate FASTQ ID: {read.read_id}")
        seen.add(read.read_id)
        yield _prepare(read, row)


def _predict(job, refs, profile):
    record, seq, qual, hints = job
    if record["scope_flags"]:
        result = dict(call="unknown", source="uncertain", possible=[], parents=[],
                      reason=", ".join(record["scope_flags"]), left=None, right=None,
                      ranges=[])
    else:
        result = infer(seq, qual, refs, profile=profile, hints=hints, stage="full")
    return {**result, **record}


def _init_worker(refs, profile):
    global _worker_refs, _worker_profile
    _worker_refs, _worker_profile = refs, profile


def _worker_predict(job):
    return _predict(job, _worker_refs, _worker_profile)


def _predictions(jobs, refs, profile, workers):
    if workers == 1:
        for job in jobs:
            yield _predict(job, refs, profile)
        return
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(refs, profile)) as pool:
        pending = deque()
        for job in jobs:
            pending.append(pool.submit(_worker_predict, job))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _write_results(directory, predictions, mode, profile_source):
    calls, sources, flags = Counter(), Counter(), Counter()
    raw_d = dict(same_donor=0, different_donors=0, missing_donor=0)
    excluded = 0
    with gzip.open(directory / "predictions.jsonl.gz", "wt", encoding="utf-8") as out:
        for record in predictions:
            out.write(json.dumps(record, allow_nan=False) + "\n")
            calls[record["call"]] += 1
            sources[record["source"]] += 1
            if record["scope_flags"]:
                excluded += 1
                flags.update(record["scope_flags"])
            if record["fused_state"] == "D":
                donors = set(record["donors"])
                if not donors:
                    raw_d["missing_donor"] += 1
                elif len(donors) == 1:
                    raw_d["same_donor"] += 1
                else:
                    raw_d["different_donors"] += 1
    summary = dict(input_mode=mode, profile_mode=profile_source, stage="full",
                   event_scope="single_event", denominator=sum(calls.values()),
                   scope_excluded=excluded, scope_flag_counts=flags,
                   call_counts=calls, source_counts=sources, raw_D_breakdown=raw_d)
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "fastq", "out-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calls", type=Path)
    mode.add_argument("--oriented-core", action="store_true")
    parser.add_argument("--error-profile", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")

    dest = args.out_dir.absolute()
    if os.path.lexists(dest):
        parser.error("--out-dir must be a new path")
    design = load_design_manifest(args.manifest, num_fragments=_fragment_count(args.manifest))
    refs = {c.construct_id: c.fragments for c in design.constructs}
    profile, profile_source = _profile(design, args.error_profile, None, None)

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage_dir = Path(tmp) / "review"
        stage_dir.mkdir()
        calls_context = nullcontext(None)
        if args.calls is not None:
            opener = gzip.open if args.calls.suffix.lower() == ".gz" else open
            calls_context = opener(args.calls, "rt", encoding="utf-8")
        with calls_context as stream:
            calls = _archived_rows(stream) if stream is not None else None
            jobs = _jobs(iter_fastq(args.fastq), calls)
            predictions = _predictions(jobs, refs, profile, args.workers)
            try:
                _write_results(stage_dir, predictions,
                               "oriented_core" if args.oriented_core else "archived_calls",
                               profile_source)
            finally:
                predictions.close()
        if os.path.lexists(dest):
            raise FileExistsError(dest)
        stage_dir.rename(dest)


if __name__ == "__main__":
    main()
