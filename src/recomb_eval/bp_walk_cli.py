"""Write read-ordered reconstruction diagnostics for QC-approved or pretrimmed reads."""

import argparse
import multiprocessing
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

from . import bp_window_cli as cli
from .bp_walk import Walk
from .bp_walk_cut import locate
from .io_preprocess import iter_fastq
from .params import resolve_params
from .reference import load_design_manifest

_RC = bytes.maketrans(b"ACGTRYSWKMBDHVN", b"TGCAYRSWMKVHDBN")
_ERROR = tuple(10 ** ((33 - q) / 10) for q in range(127))
_walk = None
_lattice = False
_review_repeats = False
_PARAMS = None
_CUT_MODEL = "legacy"
_ERROR_PROFILE = None


def _init(constructs, lattice, review_repeats=False, params=None, cut_model="legacy", error_profile=None):
    global _walk, _lattice, _review_repeats, _PARAMS, _CUT_MODEL, _ERROR_PROFILE
    _lattice = lattice
    _review_repeats = review_repeats
    _PARAMS = params
    _CUT_MODEL = cut_model
    _ERROR_PROFILE = error_profile
    try:
        _walk = Walk(constructs, params=params)
    except Exception as exc:
        _walk = exc


def _benchmark_records(reads):
    seen = set()
    for read in reads:
        rid = read.read_id.decode() if isinstance(read.read_id, bytes) else read.read_id
        cli._need(cli._text(rid) and rid not in seen, f"empty or duplicate read ID {rid!r}")
        seen.add(rid)
        yield None, read, None


def _orient(seq, qual, qc, params=None, profile=None):
    n = len(seq)
    if n != len(qual) or any(q < 33 or q > 126 for q in qual) or seq.translate(None, b"ACGTRYSWKMBDHVN"):
        return None
    if qc is not None:
        if not cli._allow(qc["allow_location"]) or qc["route"].strip().lower() not in ("standard", "rescue", "loss"):
            return None
        try:
            lo, hi = int(qc["lo"]), int(qc["hi"])
        except ValueError:
            return None
        strand = qc["strand"]
        if strand not in ("+", "-") or not 0 <= lo < hi <= n:
            return None
        return (seq, qual, lo, hi, strand) if strand == "+" else (seq.translate(_RC)[::-1], qual[::-1], lo, hi, strand)
    ap = resolve_params(params).anchors
    if ap.use_adaptive_walk_thresholds and isinstance(_walk, Walk):
        ap = _walk.effective_anchors(ap, profile)
    if n < 100 or sum(_ERROR[q] for q in qual) / n > ap.orient_max_error:
        return None
    rev = seq.translate(_RC)[::-1]
    k = ap.k
    def hits(s):
        return sum(s[i:i + k] in _walk.panel.unique for i in range(n - k + 1))
    plus, minus = hits(seq), hits(rev)
    if max(plus, minus) < ap.orient_min_votes or abs(plus - minus) < ap.orient_min_lead:
        return None
    return (seq, qual, 0, n, "+") if plus > minus else (rev, qual[::-1], 0, n, "-")


def _repeat_orientation(seq, qual, qc):
    if (qc is None or qc.get("reason") != "repeated_panel_structure"
            or qc["route"].strip().lower() not in ("exclude", "excluded")
            or cli._allow(qc["allow_location"])):
        return None
    if not 450 <= len(seq) <= 1150 or seq.translate(None, b"ACGT"):
        return None
    oriented = _orient(seq, qual, None, params=_PARAMS, profile=_ERROR_PROFILE)
    if oriented is None or sum(_ERROR[q] for q in qual) > .06 * len(seq):
        return None
    winner = oriented[0]

    def hits(s):
        return sum(s[i:i + 9] in _walk.panel.unique for i in range(len(s) - 8))

    if 5 * hits(winner.translate(_RC)[::-1]) >= hits(winner):
        return None
    return oriented


def _events(seq, qual, blocks, strand, lo, hi, params=None, cut_model=None, error_profile=None):
    events = []
    conflicts = set()
    windows = []
    use_model = cut_model or _CUT_MODEL
    prof = error_profile if error_profile is not None else _ERROR_PROFILE
    eff_params = params if params is not None else _PARAMS
    hmm_mod = None
    if use_model == "hmm":
        if prof is None:
            raise ValueError("--cut-model hmm requires --error-profile")
        from . import bp_cut_hmm as hmm_mod
        cm = resolve_params(eff_params).cut_model
    for i, (a, b) in enumerate(zip(blocks, blocks[1:])):
        if hmm_mod is not None:
            event = dict(hmm_mod.localize_hmm(
                _walk.refs, seq, qual, a, b, prof,
                hpd_mass=0.99,
                junction_hpd_mass=cm.j_call_hpd_mass,
                gof_z_max=cm.hmm_gof_z_max,
                anchor_relax_bp=4,
                max_unanchored_len=cm.hmm_max_unanchored_len,
                max_hpd_width=cm.max_candidate_width,
                affine=True,
                params=eff_params,
            ))
        else:
            event = dict(locate(_walk.refs, seq, qual, a, b, params=eff_params))
        events.append(event)
        spans = event["ranges"]
        if a["end"] > b["start"]:
            conflicts.add(i)
        if event["status"] != "ok":
            event.update(point=None, ranges=[], native=None)
            continue
        if (not spans or any(not lo <= x <= y <= hi for x, y in spans)
                or any(y >= x for (_, y), (x, _) in zip(spans, spans[1:]))
                or type(event["point"]) is not int or not any(x <= event["point"] <= y for x, y in spans)):
            conflicts.add(i)
            continue
        for j, end in windows:
            if end >= spans[0][0]:
                conflicts.update((i, j))
        windows.append((i, spans[-1][1]))
    for i, event in enumerate(events):
        if i in conflicts:
            event.update(status="conflict", point=None, ranges=[], native=None)
        spans = event["ranges"]
        event["raw_ranges"] = spans if strand == "+" else [[len(seq) - y, len(seq) - x] for x, y in reversed(spans)]
    return events


def _decision(blocks, events):
    supported = all(b["count"] >= 2 for b in blocks) and all(e["status"] != "conflict" for e in events)
    for a, b, event in zip(blocks, blocks[1:], events):
        if (supported and event["kind"] == "return" and event["gap"] <= -32
                and all(s["count"] >= 3 and s["end"] - s["start"] >= 26 for s in (a, b))):
            return "candidate"
    if any(e["kind"] == "return" or (e["kind"] == "skip" and e["left"] != e["right"])
           for e in events):
        return "review"
    return "ordinary"


def _repeat_supported(blocks, events, size):
    first, last = blocks[0], blocks[-1]
    return (first["x"] <= 100 and 0 <= len(_walk.refs[last["donor"]].full_seq) - last["y"] <= 100
            and first["start"] <= 140 and size - last["end"] <= 140
            and all(b["count"] >= 3 for b in blocks)
            and any(e["kind"] == "return" for e in events)
            and all(e["status"] == "ok" and abs(e["gap"]) <= 500 for e in events))


def select_path(row, base):
    state = (base or {}).get("state")
    candidate = row["decision"] == "candidate"
    strand = (base or {}).get("strand")
    conflict = (candidate and strand in ("+", "-") and row.get("strand") in ("+", "-")
                and strand != row["strand"])
    result = dict(source="abstain", donors=[], events=[], topology="not_promoted",
                  base_state=state, official_change=False, confidence=None, strand_conflict=conflict)
    if candidate and not conflict:
        events = row["events"]
        same_return = any(e["kind"] == "return" and e["left"] == e["right"] for e in events)
        skip = any(e["kind"] == "skip" for e in events)
        if same_return:
            topology = "reordered_or_combined" if skip else "repeat"
        else:
            topology = "mixed" if skip else "cross_return"
        result.update(source="walk_candidate", donors=[b["donor"] for b in row["blocks"]],
                      events=deepcopy(events), topology=topology)
    elif base is not None:
        events = base.get("events") or []
        donors = [events[0]["left"]] + [e["right"] for e in events] if state == "D" and events else []
        result.update(source="baseline", donors=donors, events=deepcopy(events))
    else:
        legacy = row.get("legacy") or {}
        if legacy.get("donors"):
            result.update(source="lattice", donors=list(legacy["donors"]), events=deepcopy(legacy["events"]))
    return result


def _work(record):
    if isinstance(_walk, Exception):
        raise _walk
    base, read, qc = record
    rid = read.read_id.decode() if isinstance(read.read_id, bytes) else read.read_id
    row = dict(id=rid, strand=None, status="ineligible", stage1=[], blocks=[],
               panel=[], events=[], decision="abstain", legacy=None, repeat_review=False)
    seq = read.sequence.upper()
    oriented = _orient(seq, read.quality, qc, params=_PARAMS, profile=_ERROR_PROFILE)
    if oriented is None and _review_repeats:
        oriented = _repeat_orientation(seq, read.quality, qc)
        row["repeat_review"] = oriented is not None
    if oriented is None:
        row["selection"] = select_path(row, base)
        return row
    seq, qual, lo, hi, strand = oriented
    if _ERROR_PROFILE is None:
        proposal = _walk.propose(seq, qual, lo, hi)
    else:
        proposal = _walk.propose(seq, qual, lo, hi, profile=_ERROR_PROFILE)
    row.update({k: proposal[k] for k in ("stage1", "blocks", "panel", "status")})
    row["strand"] = strand
    if _lattice and row["panel"]:
        from .bp_lattice import solve
        legacy = solve(seq[lo:hi], qual[lo:hi], _walk.refs, row["panel"], 9.)
        for event in legacy["events"]:
            if event["point"] is not None:
                event["point"] += lo
        if isinstance(legacy.get("joins"), list):
            legacy["joins"] = [point + lo for point in legacy["joins"]]
        row["legacy"] = legacy
    elif _lattice:
        row["legacy"] = dict(status="no_panel", donors=[], events=[])
    if row["blocks"]:
        row["events"] = _events(seq, qual, row["blocks"], strand, lo, hi)
        row.update(status="ok", decision=_decision(row["blocks"], row["events"]))
        if row["repeat_review"] and (row["decision"] != "candidate"
                                     or not _repeat_supported(row["blocks"], row["events"], len(seq))):
            row["decision"] = "review"
    row["selection"] = select_path(row, base)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "fastq", "out", "base", "qc"):
        parser.add_argument("--" + name, type=Path, required=name in ("manifest", "fastq", "out"))
    parser.add_argument("--lattice", action="store_true")
    parser.add_argument("--review-repeats", action="store_true", help="re-review repeated_panel_structure exclusions")
    parser.add_argument("--params", type=Path, default=None, help="optional PipelineParams JSON")
    parser.add_argument("--error-profile", type=Path, default=None, help="optional ErrorProfileV2/V3 JSON")
    parser.add_argument("--cut-model", choices=("legacy", "hmm"), default="legacy")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if (args.base is None) != (args.qc is None):
        parser.error("--base and --qc must be supplied together")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.cut_model == "hmm" and args.error_profile is None:
        parser.error("--cut-model hmm requires --error-profile")
    from .error_profile import load_error_profile
    from .params import load_json
    cfg = load_json(args.params) if args.params else None
    prof = load_error_profile(args.error_profile) if args.error_profile else None
    design = load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    with cli._out(args.out) as write, ExitStack() as stack:
        reads = iter_fastq(args.fastq)
        if args.base:
            base = stack.enter_context(cli._open(args.base, "rt"))
            qc = stack.enter_context(cli._open(args.qc, "rt"))
            records = cli._records(base, reads, qc)
        else:
            records = _benchmark_records(reads)
        initargs = (design.constructs, args.lattice, args.review_repeats, cfg, args.cut_model, prof)
        if args.workers == 1:
            _init(*initargs)
            rows = map(_work, records)
        else:
            pool = stack.enter_context(multiprocessing.Pool(
                args.workers, initializer=_init, initargs=initargs))
            rows = pool.imap(_work, records, chunksize=8)
        for row in rows:
            write(row)


if __name__ == "__main__":
    main()
