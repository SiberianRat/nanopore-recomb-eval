"""Evidence and provenance checks used by the mosaic study driver."""

import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

from mosaic_generate import file_hash


COMPLETE = {"complete", "exact", "exhaustive", "complete_exact", "exact_complete"}
CENSORED = {"censored", "truncated", "incomplete", "resource_limit", "resource_limited",
            "best_effort", "search_truncated", "budget_exhausted", "insufficient_evidence"}


def verified_delta(row):
    search = row.get("search_status", "").strip().lower()
    if search not in COMPLETE:
        return None
    if row.get("score_status", "").strip().lower() not in {"", "scored", *COMPLETE}:
        return None
    values = [row.get(k, "").strip() for k in ("c0", "c1", "delta")]
    if any(v.lower() in {"", "na", "none", "null", ".", "censored"} for v in values):
        return None
    c0, c1, delta = map(float, values)
    if not all(map(math.isfinite, (c0, c1, delta))):
        raise ValueError("Nonfinite complete score")
    if not math.isclose(c0-c1, delta, rel_tol=1e-7, abs_tol=2e-5):
        raise ValueError("Complete delta disagrees with c0-c1")
    return delta


def verified_bounds(pred, diagnostics):
    status = pred["search"].lower()
    if not (is_censored(status) or status in {"resource_cap", "resource_capped"}):
        return {}
    raw = pred.get("c0", "")
    if not diagnostics or str(raw).lower() in {"", ".", "na", "none", "null", "censored"}:
        return {}
    result = {}
    for side, opposite in (("lower", "upper"), ("upper", "lower")):
        cost = diagnostics.get(f"c1_{opposite}_bound")
        delta = diagnostics.get(f"delta_{side}_bound")
        if cost is None or delta is None:
            continue
        c0 = float(raw)
        if (any(type(v) not in (int, float) or not math.isfinite(v) for v in (cost, delta))
                or not math.isfinite(c0) or min(c0, cost) < 0
                or not math.isclose(c0-cost, delta, rel_tol=1e-7, abs_tol=2e-5)):
            raise ValueError(f"Invalid certified delta {side} bound")
        result[side] = (min if side == "lower" else max)(delta, c0-cost)
    if result.get("lower", -math.inf) > result.get("upper", math.inf):
        raise ValueError("Reversed certified delta bounds")
    return result


def count_bound(value):
    if value.strip().lower() in {"", ".", "na", "none", "null"}:
        return None
    if not value.isdecimal() or int(value) < 1:
        raise ValueError("A detected read requires positive integer count bounds")
    return int(value)


def teacher_files(argv):
    result = {}
    for flag in ("--teacher-ref", "--teacher-fragments"):
        values = []
        for i, arg in enumerate(argv):
            if arg == flag and i+1 < len(argv):
                values.append(argv[i+1])
            elif arg.startswith(flag+"="):
                values.append(arg[len(flag)+1:])
        if len(values) != 1 or not Path(values[0]).is_file():
            raise ValueError(f"Pass exactly one existing file for {flag}")
        result[flag] = file_hash(values[0])
    return result


def tree_hash(root):
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(bytes.fromhex(file_hash(path)))
    return h.hexdigest()


def revision(root):
    git = shutil.which("git")
    if not git:
        return {}
    def query(*args):
        result = subprocess.run([git, "-C", str(root), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    head = query("rev-parse", "HEAD")
    if not head:
        return {}
    return dict(commit=head, head_tags=(query("tag", "--points-at", "HEAD") or "").splitlines(),
                modified=query("status", "--porcelain", "--", "."))


def build_identity(argv, sources):
    executable = Path(shutil.which(argv[0]) or argv[0]).resolve(strict=True)
    info = dict(executable_sha256=file_hash(executable), verified=False)
    if argv[1:3] != ["-m", "recomb_eval.breakmap"]:
        return info
    # Preserve the invoked interpreter path so virtual-environment imports match the caller.
    probe = (
        "import importlib.util as u,json\n"
        "def origin(name):\n"
        " try: spec=u.find_spec(name)\n"
        " except ModuleNotFoundError: return None\n"
        " return spec.origin if spec else None\n"
        "print(json.dumps([origin('recomb_eval.breakmap'),origin('scfvrecomb.detect')]))"
    )
    result = subprocess.run([argv[0], "-c", probe], capture_output=True,
                            text=True, check=True)
    caller, teacher = json.loads(result.stdout)
    module = Path(caller).resolve(strict=True)
    roots = [Path(s).resolve(strict=True) for s in sources]
    if not any(module == root or module.is_relative_to(root) for root in roots):
        raise ValueError("--source does not contain the executed breakmap module")
    info.update(verified=True, caller=tree_hash(module.parent), module=file_hash(module),
                revision=revision(module.parent),
                teacher=tree_hash(Path(teacher).resolve(strict=True).parent) if teacher else None)
    return info


def verify_comparators(lineage):
    methods = [lineage[k] for k in ("mosaic", "baseline", "v031")]
    if any(not m.get("teacher_files") or m["teacher_files"] != methods[0]["teacher_files"]
           for m in methods):
        raise ValueError("Teacher reference or fragment content differs across methods")
    if len({m["source"] for m in methods}) != len(methods):
        raise ValueError("Duplicate declared comparator source fingerprints")
    builds = [m.get("build", {}) for m in methods]
    known = [b["caller"] for b in builds if b.get("verified")]
    if len(known) != len(set(known)):
        raise ValueError("Duplicate executed breakmap package fingerprints")
    if len({b["teacher"] for b in builds if b.get("teacher")}) > 1:
        raise ValueError("Executed teacher package fingerprints differ")
    return len(known) == len(methods) and all(b.get("teacher") for b in builds)


def covered(needed, available):
    """Both collections use sorted, closed interbase intervals; available is merged."""
    j = 0
    for lo, hi in needed:
        while j < len(available) and available[j][1] < lo:
            j += 1
        if j == len(available) or available[j][0] > lo or available[j][1] < hi:
            return False
    return bool(needed)


def is_censored(status):
    value = str(status or "").strip().lower()
    return value in CENSORED or value.startswith(("censored_", "truncated_", "resource_limit_"))


def joint_sites(event, length, parse_ranges):
    sites = []
    for key in ("read_cut", "read_cut_full", "oriented_read_cut", "read_interbase", "q"):
        if key in event and event[key] is not None:
            q = event[key]
            if type(q) is not int or not 0 <= q <= length:
                raise ValueError("Invalid joint full-oriented interbase")
            sites.append([q, q])
    for key in ("read_cut_ranges", "candidate_read_cut_ranges"):
        if key in event and event[key] is not None:
            sites.extend(parse_ranges(json.dumps(event[key]), length))
    return sites


def validate_loss_join(event, sites, losses, index, left, right):
    cut = event.get("read_cut")
    if (type(cut) is not int or event.get("kind") != "unknown"
            or event.get("position_source") != "loss_at_switch"
            or any(site != [cut, cut] for site in sites)):
        raise ValueError("Inconsistent loss-only join coordinates or provenance")
    for loss in losses:
        if not isinstance(loss, dict):
            continue
        segment, parent = loss.get("segment"), loss.get("parent")
        start, end = loss.get("native_start"), loss.get("native_end")
        if (type(segment) is int and (segment, parent) in ((index, left), (index+1, right))
                and type(loss.get("read_cut")) is int and loss["read_cut"] == cut
                and type(start) is int and type(end) is int and 0 <= start < end):
            return
    raise ValueError("Loss-only join lacks a matching loss in its history")


def validate_positive(pred, histories, length, parse_ranges):
    low, high = pred["bounds"]
    if low is not None and high is not None and low > high:
        raise ValueError("Reversed event count bounds")
    fixed = low is not None and low == high
    counts = []
    loss_ordinals, conflicts = set(), set()
    if not histories:
        raise ValueError("Detected read lacks joint histories")
    for h in histories:
        if not isinstance(h, dict):
            raise ValueError("Expected a joint history object")
        parents, events, losses = (h.get(k) for k in ("parents", "events", "losses"))
        if (not isinstance(parents, list) or len(parents) < 2
                or not all(isinstance(p, str) and p for p in parents)
                or any(a == b for a, b in zip(parents, parents[1:]))
                or not isinstance(events, list) or len(events) != len(parents)-1
                or not isinstance(losses, list)):
            raise ValueError("Incomplete or inconsistent positive joint history")
        if fixed and len(events) != low:
            raise ValueError("Joint history contradicts the fixed event count")
        counts.append(len(events))
        for index, event in enumerate(events, 1):
            if not isinstance(event, dict) or event.get("index", index) != index:
                raise ValueError("Invalid joint event ordinal")
            left, right = parents[index-1:index+1]
            if (event.get("left_parent", left), event.get("right_parent", right)) != (left, right):
                raise ValueError("Joint event contradicts its parent path")
            sites = joint_sites(event, length, parse_ranges)
            join_only = event.get("read_cut_role") == "loss_join_only"
            projection = join_only and event.get("position_source") == "censored_loss_at_switch"
            loss_join = fixed and join_only and not projection
            if loss_join:
                validate_loss_join(event, sites, losses, index, left, right)
            unresolved = (event.get("censored") is True or any(is_censored(event.get(k))
                          for k in ("status", "position_status", "position_source", "location_class")))
            if fixed:
                call = pred["events"][index]
                unresolved |= (call["location"] == "insufficient_evidence"
                               and is_censored(call.get("source")))
            if not sites and not unresolved:
                raise ValueError("Joint event lacks full-oriented coordinates or explicit censor")
            if not fixed:
                continue
            strand = h.get("strand") or pred["strand"]
            same_strand = strand in {"+", "-"} and strand == call["strand"]
            same_pair = (left, right) == (call["left"], call["right"])
            if loss_join:
                loss_ordinals.add(index)
                if call["location"] != "insufficient_evidence":
                    raise ValueError("Counted loss-only join requires insufficient evidence")
            ambiguous_pair = (call.get("source") == "censored_ambiguous_donor_pairs"
                              and call["left"] == call["right"] == "")
            if not projection and (not same_strand or not (same_pair or ambiguous_pair)):
                conflicts.add(index)
            if not same_strand:
                if call["location"] != "insufficient_evidence" or not unresolved:
                    raise ValueError("Joint and counted strands disagree")
            represented = loss_join or covered(sorted(sites), call["ranges"])
            if sites and not represented and not projection:
                conflicts.add(index)
            if not (same_pair and represented):
                if call["location"] != "insufficient_evidence" or not unresolved:
                    raise ValueError("Joint event absent from the counted donor/coordinate candidates")
    if loss_ordinals & conflicts:
        raise ValueError("Loss-join group has inconsistent donors, strand or uncovered switch sites")
    if (low is not None and min(counts) < low) or (high is not None and max(counts) > high):
        raise ValueError("Joint history outside declared count bounds")
    if not (is_censored(pred["search"]) or is_censored(pred.get("count_status"))):
        if (min(counts), max(counts)) != (low, high):
            raise ValueError("Count bounds lack joint witnesses or explicit search censor")


def verify_histories(root, info, data, truth, parse_ranges):
    if "hypotheses" not in info:
        raise ValueError("Missing hypotheses fingerprint; rerun the mosaic caller")
    relative, sha = info["hypotheses"]
    path = root/relative
    if file_hash(path) != sha:
        raise ValueError("Modified hypotheses output")
    detected = {rid for rid, pred in data.items() if pred["decision"] == "detected"}
    for rid in detected:
        pred = data[rid]
        low, high = pred["bounds"]
        indices = sorted(pred["events"])
        if low is not None and low == high:
            if len(indices) != low or any(i != k for i, k in enumerate(indices, 1)):
                raise ValueError("Fixed count disagrees with counted event ordinals")
        elif indices:
            raise ValueError("Count-uncertain positive has counted events")
    seen = set()
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            row = json.loads(line)
            rid = row.get("id", row.get("read_id"))
            histories = row.get("hypotheses")
            if rid in seen or rid not in data or not isinstance(histories, list):
                raise ValueError("Unmatched, repeated or malformed hypotheses record")
            seen.add(rid)
            data[rid]["delta_bounds"] = verified_bounds(data[rid], row.get("diagnostics"))
            if rid in detected:
                validate_positive(data[rid], histories, truth[rid]["length"], parse_ranges)
    if detected - seen:
        raise ValueError("Missing positive read in hypotheses output")
