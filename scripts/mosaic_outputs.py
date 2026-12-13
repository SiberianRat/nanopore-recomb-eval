"""Run an installed breakmap on FASTQ only and normalize release-specific outputs."""

import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from mosaic_evidence import build_identity, count_bound, teacher_files, verified_delta, verify_histories
from mosaic_generate import digest, dump, file_hash, load

ABSTAIN = "insufficient_evidence"
YES, NO = "detected", "not_detected"
LOC = ("junction_only", "interior_only", "junction_or_interior", ABSTAIN)


def windows_peak(child):
    """Query the completed process while Popen still owns its process handle."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (key, ctypes.c_size_t) for key in ("peak", "working", "peak_paged", "paged",
                                               "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")
        ]

    info = Counters()
    info.size = ctypes.sizeof(info)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(child._handle)),
                                                  ctypes.byref(info), info.size)
    return info.peak if ok else None


def run(args, *, fitting=False):
    if fitting and (args.role, args.split) != ("mosaic", "train"):
        raise ValueError("Threshold replay requires training mosaic reads")
    study, out = Path(args.study), Path(args.out)
    meta = load(study/"study.json")
    reads = study/args.split/"reads.fastq"
    if file_hash(args.manifest) != meta["manifest"] or file_hash(reads) != meta["splits"][args.split]["fastq"]:
        raise ValueError("Manifest or FASTQ fingerprint differs from the generated study")
    if args.split == "blind" and args.role == "mosaic" and not args.calibration:
        raise ValueError("Blind mosaic prediction requires frozen training calibration")
    if args.calibration and not fitting:
        frozen = load(str(args.calibration)+".audit.json")
        if (args.role != "mosaic" or frozen["study"] != file_hash(study/"study.json")
                or frozen["config"] != file_hash(args.calibration)):
            raise ValueError("Calibration provenance mismatch")
    argv = list(args.argv)
    if argv[:1] == ["--"]:
        argv.pop(0)
    if not argv or any(not any(k in a for a in argv) for k in ("{reads}", "{out}", "{manifest}")):
        raise ValueError("Pass a breakmap argv with {reads}, {manifest} and {out}")
    if any("truth.jsonl" in a or a.startswith(("--calibration", "--engine")) for a in argv):
        raise ValueError("The runner supplies engine and calibration arguments")
    pred = out / "pred"
    terms = {"{reads}": reads, "{manifest}": Path(args.manifest), "{out}": pred}
    command = []
    for arg in argv:
        for key, path in terms.items():
            arg = arg.replace(key, str(path.resolve()))
        command.append(arg)
    if args.role == "mosaic":
        command += ["--engine", "mosaic"]
    if args.calibration:
        command += ["--calibration", str(Path(args.calibration).resolve())]
    if not args.source:
        raise ValueError("Supply --source for the exact installed implementation or source tree")
    sources = {}
    for item in args.source:
        p = Path(item)
        files = sorted(p.rglob("*.py")) if p.is_dir() else [p]
        if not files:
            raise ValueError("Empty source fingerprint")
        for f in files:
            name = str(len(sources)) + "/" + (f.relative_to(p).as_posix() if p.is_dir() else f.name)
            sources[name] = file_hash(f)
    fingerprint = digest(json.dumps(sources, sort_keys=True).encode())
    teachers = teacher_files(command)
    build = build_identity(command, args.source)
    if args.calibration and not fitting and (
            frozen["source"] != fingerprint or frozen["argv"] != argv
            or frozen["teacher_files"] != teachers or frozen["build"] != build):
        raise ValueError("Use the same mosaic build, arguments and teacher files used for training")
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with (out/"stdout.log").open("wb") as stdout, (out/"stderr.log").open("wb") as stderr:
        child = subprocess.Popen(command, stdout=stdout, stderr=stderr)
        peak = None
        if hasattr(os, "wait4"):
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
            peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        else:
            child.wait()
            if os.name == "nt":
                peak = windows_peak(child)
    inputs = dict(manifest=str(Path(args.manifest).resolve()),
                  source=[str(Path(s).resolve()) for s in args.source],
                  read_table=args.read_table, event_table=args.event_table)
    record = dict(role=args.role, split=args.split, source=fingerprint, source_files=sources,
                  inputs=inputs, build=build, teacher_files=teachers,
                  study=file_hash(study/"study.json"), argv=argv, elapsed_s=time.monotonic()-start,
                  peak_rss_bytes=peak, exit_code=child.returncode,
                  config=file_hash(args.calibration) if args.calibration else None)
    dump(out/"run.json", record)
    if child.returncode:
        raise RuntimeError(f"Caller exited {child.returncode}. Inspect stderr.log")
    if teachers != teacher_files(command):
        raise ValueError("Teacher input changed during the run")
    files = {"reads": args.read_table, "events": args.event_table}
    if args.role == "mosaic":
        files["hypotheses"] = "hypotheses.jsonl"
    for key, relative in files.items():
        table = Path(relative)
        if table.anchor or ".." in table.parts:
            raise ValueError(f"Expected a table path relative to the prediction directory: {relative}")
        path = pred / table
        if path.is_file():
            record[key] = [path.relative_to(out).as_posix(), file_hash(path)]
        elif key == "reads" or args.role != "v031":
            raise ValueError(f"Missing caller output {relative}")
    dump(out/"run.json", record)


def first(row, *keys):
    return next((row[k].strip() for k in keys if row.get(k, "").strip()), "")


def split_list(value):
    if value.startswith("["):
        return json.loads(value)
    return [s.strip() for s in re.split(r"\s*(?:->|→|[;,|>])\s*", value) if s.strip()]


def ranges(value, length):
    if value in ("", ".", "NA", "[]"):
        return []
    if value.startswith("["):
        items = json.loads(value)
    else:
        items = []
        for part in re.split(r"[;,|]", value):
            m = re.fullmatch(r"\s*(\d+)(?:\s*(?:-|\.\.|:)\s*(\d+))?\s*", part)
            if not m:
                raise ValueError(f"Unrecognized interbase range {part!r}")
            items.append([int(m[1]), int(m[2] or m[1])])
    merged = []
    for a, b in sorted(items):
        if type(a) != int or type(b) != int or not 0 <= a <= b <= length:
            raise ValueError("Invalid full oriented interbase range")
        if merged and merged[-1][1]+1 >= a:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def tables(out, key):
    if key not in out[1]:
        return
    rel, sha = out[1][key]
    path = out[0]/rel
    if file_hash(path) != sha:
        raise ValueError(f"Modified {key} output")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def read_truth(study, split):
    root = Path(study)
    meta = load(root/"study.json")
    path = root/split/"truth.jsonl"
    if file_hash(path) != meta["splits"][split]["truth"]:
        raise ValueError("Truth fingerprint mismatch")
    truth = {}
    with path.open(encoding="utf-8") as rows:
        for line in rows:
            t = json.loads(line)
            if t["id"] in truth or t["split"] != split:
                raise ValueError("Duplicate ID or mixed truth split")
            truth[t["id"]] = t
    return truth, meta


def calls(folder, study, split, role, truth):
    root = Path(folder)
    run_info = load(root/"run.json")
    origin = "v031" if role == "professor" else role
    if (run_info["role"] != origin or run_info["exit_code"] != 0 or run_info["split"] != split
            or run_info["study"] != file_hash(Path(study)/"study.json")):
        raise ValueError("Run provenance mismatch")
    if "reads" not in run_info or (origin != "v031" and "events" not in run_info):
        raise ValueError("Caller output inventory is incomplete")
    data = {}
    for row in tables((root, run_info), "reads"):
        rid = first(row, "id", "read_id")
        if rid not in truth or rid in data:
            raise ValueError("Unmatched or duplicate prediction ID")
        label = row.get("structure_label", "")
        if role == "professor":
            if "teacher_chimeric" not in row:
                raise ValueError("Release lacks teacher_chimeric")
            value = row["teacher_chimeric"].lower().strip()
            decision = {"1": YES, "true": YES, "yes": YES, "0": NO, "false": NO,
                        "no": NO}.get(value, ABSTAIN)
        elif role == "v031":
            if "structure_label" not in row:
                raise ValueError("Release lacks structure_label")
            decision = (YES if label in ("recombination_only", "deletion_recombination") else
                        NO if label in ("intact", "deletion_only") else ABSTAIN)
        else:
            decision = row["switch_detection"]
            if decision not in (YES, NO, ABSTAIN):
                raise ValueError("Unknown switch_detection")
        delta = verified_delta(row) if role == "mosaic" else None
        parents = split_list(first(row, "mosaic_parents", "structure_parents"))
        unknown = False
        bounds = (None, None)
        if role == "mosaic" and decision == YES:
            bounds = tuple(count_bound(first(row, k)) for k in ("event_count_min", "event_count_max"))
            unknown = None in bounds or bounds[0] != bounds[1]
        data[rid] = dict(decision=decision, parents=parents, delta=delta, unknown=unknown,
                         c0=first(row, "c0") if role == "mosaic" else None,
                         bounds=bounds, search=first(row, "search_status"), count_status=first(row, "count_status"),
                         strand=first(row, "mosaic_strand", "structure_strand", "position_strand"),
                         events={})
    if role != "professor":
        for row in tables((root, run_info), "events"):
            rid = first(row, "id", "read_id")
            if rid not in data:
                raise ValueError("Orphan event")
            if row.get("counted", "1").lower() in ("0", "false", "no"):
                continue
            pred = data[rid]
            if pred["unknown"]:
                raise ValueError("Count-uncertain positive has counted events")
            if pred["decision"] != YES:
                if role == "mosaic":
                    raise ValueError("Counted event on a read without a detected switch")
                continue
            index = int(first(row, "index", "event_index", "switch_index", "event_number", "event_ordinal"))
            if index < 1 or index in pred["events"]:
                raise ValueError("Duplicate or invalid event ordinal")
            path = pred["parents"]
            range_field = ("candidate_read_cut_ranges" if "candidate_read_cut_ranges" in row
                           else "read_cut_ranges")
            r = ranges(first(row, range_field), truth[rid]["length"])
            location = first(row, "location_class") or ABSTAIN
            if location not in LOC:
                raise ValueError("Unknown location_class")
            strand = first(row, "position_strand")
            if not strand and role == "v031":
                strand = first(row, "strand")
            pred["events"][index] = dict(
                left=first(row, "left_parent", "parent_left") or (path[index-1] if len(path) >= index else ""),
                right=first(row, "right_parent", "parent_right") or (path[index] if len(path) > index else ""),
                strand=strand or first(row, "structure_strand") or pred["strand"],
                ranges=r, location=location, source=first(row, "position_source"))
    if role == "mosaic":
        verify_histories(root, run_info, data, truth, ranges)
    return data, run_info
