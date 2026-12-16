"""This entry point is deprecated in favor of recomb_eval.bp_pipeline_v3.

Local and deletion-aware breakpoint sidecars for qc-stage chain.
"""

import argparse
import csv
import json
import math
import re
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from itertools import combinations, groupby
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import edlib
import numpy as np

from .io_preprocess import iter_fastq, revcomp
from .slot_chain import SlotChain, _coordinates


STATES = {"detected": "D", "not_detected": "N", "insufficient_evidence": "U"}
MIN_LOSS = 12
MAX_MOSAICS = 24
SWITCH_COST = 12
CIGAR = re.compile(r"(\d+)([=XID])")
_JUNCTION_ODDS = None


def _runs(path):
    return tuple(p for p, _ in groupby(path))


def _window(read, diag, parents):
    n = len(read.sequence)
    teacher = diag.get("teacher") or {}
    for source in ("inference_window", "qc", "teacher"):
        w = diag.get(source) or {}
        strand, lo, hi = (w.get(k) for k in ("strand", "lo", "hi"))
        if (strand in ("+", "-") and type(lo) is int and type(hi) is int
                and 0 <= lo < hi <= n):
            return strand, lo, hi, source
    strand = teacher.get("strand")
    size = teacher.get("insert_len")
    if strand not in ("+", "-") or type(size) is not int or not 0 < size <= n:
        return None
    seq = read.sequence if strand == "+" else revcomp(read.sequence)
    # Locate both observed termini independently, allowing a mosaic pair.
    ends = set()
    for p in parents.values():
        if len(p.full_seq) < 24:
            continue
        a, b = p.full_seq[:12], p.full_seq[-12:]
        for word, offset, side in ((a, 0, "left"), (b, 12, "right")):
            pos = seq.find(word)
            if pos >= 0 and pos == seq.rfind(word):
                ends.add((side, pos + offset))
    choices = [i for side, i in ends if side == "left" and ("right", i + size) in ends]
    if len(choices) == 1:
        return strand, choices[0], choices[0] + size, "teacher_anchored"
    return None


def _affine_block(ref, query):
    """Global affine alignment of an unanchored block, in quarter-edit units."""
    m, n = len(query), len(ref)
    if not m or not n:
        return ((12 + n, [(n, "D")]) if n else
                (6 + 2 * m, [(m, "I")]) if m else (0, []))
    if ref == query:
        return 0, [(n, "=")]
    h = np.empty((m + 1, n + 1), dtype=np.int32)
    ins = np.full_like(h, 1 << 28)
    x = np.arange(n + 1, dtype=np.int32)
    h[0] = 12 + x
    h[0, 0] = 0
    letters = np.frombuffer(ref, dtype=np.uint8)
    for i, base in enumerate(query, 1):
        ins[i] = np.minimum(h[i - 1] + 8, ins[i - 1] + 2)
        row = h[i]
        row[0] = ins[i, 0]
        row[1:] = np.minimum(h[i - 1, :-1] + 4 * (letters != base), ins[i, 1:])
        # A deletion ending at j may start at any earlier column in this row.
        starts = np.minimum.accumulate(row[:-1] - x[:-1])
        row[1:] = np.minimum(row[1:], starts + x[1:] + 12)
    i, j = m, n
    trace = []
    while i or j:
        value = int(h[i, j])
        if i and j and value == h[i - 1, j - 1] + 4 * (query[i - 1] != ref[j - 1]):
            trace.append((1, "=" if query[i - 1] == ref[j - 1] else "X"))
            i -= 1
            j -= 1
        elif i and value == ins[i, j]:
            k = i - 1
            while value != h[k, j] + 6 + 2 * (i - k):
                k -= 1
            trace.append((i - k, "I"))
            i = k
        else:
            k = j - 1
            while value != h[i, k] + 12 + j - k:
                k -= 1
            trace.append((j - k, "D"))
            j = k
    return int(h[m, n]), trace[::-1]


@lru_cache(maxsize=1)
def _native_block_scorer():
    """Use native score-only DP when the installed API matches our gap convention."""
    try:
        from Bio.Align import PairwiseAligner

        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 0
        aligner.mismatch_score = -4
        try:
            aligner.open_deletion_score = -13
            aligner.extend_deletion_score = -1
            aligner.open_insertion_score = -8
            aligner.extend_insertion_score = -2
        except AttributeError:
            aligner.query_open_gap_score = -13
            aligner.query_extend_gap_score = -1
            aligner.target_open_gap_score = -8
            aligner.target_extend_gap_score = -2
        probes = ((b"AT", b"AGGT", 10), (b"AGGT", b"AT", 14),
                  (b"AC", b"GGAC", 10), (b"ACGG", b"AC", 14),
                  (b"AN", b"AT", 4))
        if any(aligner.score(r, q) != -cost for r, q, cost in probes):
            return None
    except (ImportError, AttributeError, TypeError, ValueError):
        return None

    def score(ref, query):
        if not ref or not query:
            return _affine_block(ref, query)[0], ()
        return int(-aligner.score(ref, query)), ()

    return score


def _alignment(ref, query, offset, block_fit=_affine_block, score_only=False):
    if ref == query:
        return 0, []
    cigar = edlib.align(query, ref, mode="NW", task="path")["cigar"]
    ops = [(int(n), op) for n, op in CIGAR.findall(cigar)]
    gaps = [(n, op) for n, op in ops if op in "ID"]
    mismatches = sum(n for n, op in ops if op == "X")
    if (not gaps and mismatches <= 4) or (len(gaps) == 1 and not mismatches):
        cost = 4 * mismatches + sum(12 + n if op == "D" else 6 + 2*n for n, op in gaps)
    else:
        # Keep interiors of long unique exact runs. Refit both edges of every seed.
        r = q = start_r = start_q = cost = 0
        trace = []
        for length, op in ops:
            if op == "=" and length >= 18:
                seed = ref[r + 3:r + length - 3]
                if ref.find(seed) == ref.rfind(seed) and query.find(seed) == query.rfind(seed):
                    c, block = block_fit(ref[start_r:r + 3], query[start_q:q + 3])
                    cost += c
                    trace.extend(block)
                    trace.append((length - 6, "="))
                    start_r, start_q = r + length - 3, q + length - 3
            if op != "I":
                r += length
            if op != "D":
                q += length
        c, block = block_fit(ref[start_r:], query[start_q:])
        cost += c
        if score_only:
            return cost, None
        ops = trace + block
    r = q = aligned = 0
    total = sum(n for n, op in ops if op == "=")
    losses = []
    for length, op in ops:
        if op == "D" and length >= MIN_LOSS and min(aligned, total - aligned) >= 6:
            losses.append(dict(template_lo=r, template_hi=r + length,
                               join=offset + q, length=length))
        if op == "=":
            aligned += length
        if op != "I":
            r += length
        if op != "D":
            q += length
    return cost, losses


def _pieces(parents):
    pieces = {}
    for name, p in parents.items():
        coords = _coordinates(p)
        if not coords:
            raise ValueError(f"No ordered fragment coordinates for {name}")
        cuts = [0, *(a for a, _ in coords[1:]), len(p.full_seq)]
        pieces[name] = tuple(p.full_seq[a:b] for a, b in zip(cuts, cuts[1:]))
    if not pieces or len({len(v) for v in pieces.values()}) != 1:
        raise ValueError("Parents must share a nonempty slot layout")
    return pieces


def _fill(markers, size, bias=0):
    if not markers:
        return ()
    cuts = []
    for (a, _), (b, _) in zip(markers, markers[1:]):
        cuts.append(a if bias < 0 else b - 1 if bias > 0 else (a + b - 1) // 2)
    return tuple(p for (s, p), lo, hi in zip(markers, [0] + cuts, cuts + [size])
                 for _ in range(lo, hi))


def _candidates(parents, size, votes, teacher):
    singles = [(p,) * size for p in parents]
    candidates = dict.fromkeys(singles)

    def add(path):
        if path and len(candidates) < len(singles) + MAX_MOSAICS:
            candidates.setdefault(path, None)

    observed = [(v["slot"], v["parent"]) for v in votes]
    by_slot = {}
    for item in teacher.get("slot_dists") or ():
        if not item or len(item) != 4:
            continue
        s, p, d, second = item
        if (type(s) is int and 1 <= s <= size and p in parents
                and d is not None and second is not None and 0 <= d < second):
            by_slot[s] = p
    nominated = sorted(by_slot.items())
    for markers in (observed, nominated):
        add(_fill(markers, size))
    groups = [list(g) for _, g in groupby(observed, key=lambda x: x[1])]
    for i in sorted(range(len(groups)), key=lambda j: len(groups[j])):
        add(_fill([m for j, group in enumerate(groups) if j != i for m in group], size))
    for markers in (observed, nominated):
        for bias in (-1, 1):
            add(_fill(markers, size, bias))
    a, b = teacher.get("geneA"), teacher.get("geneB")
    if a in parents and b in parents and a != b:
        pair = [m for m in observed if m[1] in (a, b)]
        add(_fill(pair, size))
        # If no usable teacher slot distances, nominate the best-supported cuts.
        cuts = sorted(range(1, size), key=lambda k: (
            sum(p != (a if s <= k else b) for s, p in observed), abs(2*k - size), k))
        for k in cuts[:3]:
            add((a,) * k + (b,) * (size - k))
    return candidates


def _pairs(votes):
    return [(a, b) for a, b in zip(votes, votes[1:]) if a["parent"] != b["parent"]]


def _supports(path, a, b):
    return _runs(path[a["slot"] - 1:b["slot"]]) == (a["parent"], b["parent"])


def _marker_support(path, votes, seq, parents):
    """Identify the marker criterion met on verified nonoverlapping spans."""
    counts = Counter()
    distinctive = set()
    ends = []
    for i, p in enumerate(path):
        if not i or path[i - 1] != p:
            ends.append(i)
    last = -1
    for v in votes:
        s, lo, hi, p = v["slot"] - 1, v["lo"], v["hi"], v["parent"]
        if p != path[s] or lo < last or v["second"] - v["d"] < 2:
            continue
        allele = parents[p].fragments[s]
        observed = seq[lo:hi]
        d = edlib.align(allele, observed)["editDistance"]
        if d > min(12, max(2, len(allele) // 4)):
            continue
        rivals = (edlib.align(ref.fragments[s], observed, k=d + 4)["editDistance"]
                  for name, ref in parents.items() if name != p)
        margin = min((other - d for other in rivals if other >= 0), default=5)
        if margin < 2:
            continue
        start = max(i for i in ends if i <= s)
        counts[start] += 1
        if margin >= 5:
            distinctive.add(start)
        last = hi
    if not ends or any(counts[i] == 0 for i in ends):
        return None
    if all(counts[i] >= 2 for i in ends):
        return "replicated_flanks_and_gain"
    donors = Counter()
    for i in ends:
        donors[path[i]] += counts[i]
    if sum(n >= 2 for n in donors.values()) >= 2:
        return "replicated_donors_across_runs"
    for left, right in zip(ends, ends[1:]):
        if any(counts[a] >= 2 and counts[b] == 1 and b in distinctive
               for a, b in ((left, right), (right, left))):
            return "distinctive_singleton_flank"
    return None


def _shared_extent(diag, row, window, n):
    strand, lo, hi, _ = window
    evidence = diag.get("evidence") or {}
    qc = diag.get("qc") or {}
    guards = {"repeated_end", "panel_in_overhang", "panel_sequence_in_overhang",
              "incompatible_terminal_evidence", "incompatible_window", "guard_conflict",
              "global_quality_incompatible_switch_path", "global_quality_without_corroborated_switch",
              "conflicting_switch_evidence", "mosaic_and_tile_evidence_disagree",
              "conflicting_slot_order", "repeated_slot_placement", "contrary_overlap_vote"}
    if (evidence.get("conflicting_slots") or evidence.get("repeated_slots")
            or any(reason in guards for reason in (row.get("switch_basis"), qc.get("reason"),
                                                    evidence.get("reason")))):
        return None
    for source in ("inference_window", "qc", "teacher"):
        w = diag.get(source) or {}
        if w.get("strand") in ("+", "-") and w["strand"] != strand:
            return None
        a, b = w.get("lo"), w.get("hi")
        if a is None and b is None:
            continue
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= n:
            return None
        lo, hi = max(lo, a), min(hi, b)
    return (lo, hi) if lo < hi else None


def _observed_marker(seq, qual, lo, hi, parents, slot, name):
    """Check the actual span, giving low-quality bases no allele-specific credit."""
    quality = qual[lo:hi]
    if len(quality) != hi - lo or not quality or min(quality) < 33 or max(quality) > 126:
        return False
    span = seq[lo:hi]
    if min(quality) < 40:
        span = bytes(base if q >= 40 else ord("N") for base, q in zip(span, quality))
    allele = parents[name].fragments[slot - 1]
    budget = min(12, max(2, len(allele) // 4))
    d = edlib.align(allele, span, k=budget)["editDistance"]
    return d >= 0 and all(
        edlib.align(p.fragments[slot - 1], span, k=d + 1)["editDistance"] < 0
        for other, p in parents.items() if other != name)


def _teacher_markers(seq, qual, extent, parents, winner, nominees, teacher):
    lo, hi = extent
    hits = {p: set() for p in nominees}
    for item in teacher.get("slot_dists") or ():
        if not item or len(item) != 4:
            continue
        slot, name, d, second = item
        if (type(slot) is not int or not 1 <= slot <= len(winner) or name not in hits
                or winner[slot - 1] != name or d is None or second is None
                or d < 0 or second - d < 3):
            continue
        allele = parents[name].fragments[slot - 1]
        match = edlib.align(allele, seq[lo:hi], mode="HW", task="locations",
                            k=min(12, max(2, len(allele) // 4)))
        if match["editDistance"] < 0:
            continue
        for first, last in match["locations"]:
            if not 0 <= first <= last < hi - lo:
                continue
            a, b = lo + first, lo + last + 1
            if _observed_marker(seq, qual, a, b, parents, slot, name):
                hits[name].add((a, b))
    left, right = nominees
    return any(b <= c or d <= a for a, b in hits[left] for c, d in hits[right])


def _corroboration(seq, qual, extent, parents, winner, assigned, nominees, teacher, gain):
    if extent is None or not isinstance(qual, bytes) or len(qual) != len(seq):
        return None, []
    lo, hi = extent
    verified = [v for v in assigned
                if lo <= v["lo"] < v["hi"] <= hi and 0 <= v["d"] <= v["second"] - 2
                and _observed_marker(seq, qual, v["lo"], v["hi"], parents,
                                     v["slot"], v["parent"])]
    nominated = [v for v in verified if v["parent"] in nominees]
    reason = None
    for triple in combinations(nominated, 3):
        if ({v["parent"] for v in triple} == set(nominees)
                and all(a["slot"] < b["slot"] and a["hi"] <= b["lo"]
                        for a, b in zip(triple, triple[1:]))):
            reason = "ordered_teacher_donors_and_positive_gain"
            break
    if reason is None and gain >= 8 and _teacher_markers(
            seq, qual, extent, parents, winner, nominees, teacher):
        reason = "verified_teacher_slots_and_strong_gain"
    if reason is None:
        return None, []
    # A missing run can hide additional transitions, including a return to the
    # same donor. Emit only an observed pair spanning exactly one winning cut.
    pairs = []
    for a, b in _pairs(verified):
        if a["slot"] >= b["slot"] or a["hi"] > b["lo"]:
            continue
        section = winner[a["slot"] - 1:b["slot"]]
        if (sum(x != y for x, y in zip(section, section[1:])) == 1
                and _supports(winner, a, b)):
            pairs.append((a, b))
    return reason, pairs


def _event(seq, qual, strand, parents, a, b, losses, cache, support=None):
    from .bp_local import raw_ranges, refine

    relevant = [d for d in losses if a["lo"] <= d["join"] <= b["hi"]]
    key = (strand, json.dumps([a, b], sort_keys=True, separators=(",", ":")),
           tuple((d["join"], d["length"]) for d in relevant))
    if key not in cache:
        cache[key] = refine(seq, qual, parents, a, b, relevant)
    event = dict(cache[key])
    ranges = event["ranges"]
    details = event.get("details") or {}
    join_hit = any(a["hi"] <= d["join"] <= b["lo"] or
                   any(lo <= d["join"] <= hi for lo, hi in ranges) for d in relevant)
    obscured = join_hit or details.get("reason") == "deletion_obscures_crossing"
    if obscured:
        reason = "deletion_obscures_crossing"
        event.update(ranges=[], point=None, visible_score=0.0, local_score=None,
                     junction_score=None, location_reason="deletion_join" if join_hit else reason,
                     details=dict(details, ranges90=[], ranges95=[], classification="obscured",
                                  reason=reason))
    if _JUNCTION_ODDS is not None and not obscured and event["point"] is not None:
        from .bp_junction import review
        event["junction_review"] = review(seq, qual, parents, a, b, _JUNCTION_ODDS)
    if support is not None and event["event_score"] is not None:
        event["event_score"] *= support
    event.update(left_slot=a["slot"], right_slot=b["slot"], path_support=support,
                 obscured=obscured, raw_ranges=raw_ranges(event["ranges"], len(seq), strand))
    return event


def _analyze(read, parents, row, diag, joint, cache, corroborate=False):
    state = STATES[row["switch_detection"]]
    qc = diag.get("qc") or {}
    teacher = diag.get("teacher") or {}
    rec = dict(id=read.read_id, state=state, strand=None, events=[], deletions=[],
               read_score={"D": 1., "N": 0., "U": .5}[state], reason="chain_state",
               rescue_reason=None, competing_margin=None, single_gain=None)
    if ("excluded" in (qc.get("route"), row.get("qc_route"))
            or str(row.get("teacher_eligible", "")).lower() in ("0", "false")
            or row.get("switch_basis", "").startswith(("qc_excluded:", "teacher_ineligible:"))):
        rec.update(state="U", read_score=None, reason="ineligible")
        return rec
    if teacher.get("status"):
        from .breakmap import TEACHER_ELIGIBLE
        if teacher["status"] not in TEACHER_ELIGIBLE:
            rec.update(state="U", read_score=None, reason="ineligible")
            return rec
    window = _window(read, diag, parents)
    evidence = diag.get("evidence") or {}
    if window:
        strand, lo, hi, source = window
    else:
        strand = next((s for s in (qc.get("strand"), row.get("mosaic_strand"),
                                   teacher.get("strand")) if s in ("+", "-")), None)
        lo, hi, source = 0, len(read.sequence), None
    rec.update(strand=strand, window_source=source)
    if not window:
        rec["read_score"] = None
    if strand is None:
        rec["reason"] = "missing_orientation"
        return rec
    seq, qual = read.sequence, read.quality
    if strand == "-":
        seq, qual = revcomp(seq), qual[::-1]
    votes = evidence.get("votes") or []
    if joint and window and not votes:
        evidence = SlotChain(SimpleNamespace(constructs=list(parents.values()))).assess(
            read, strand, lo, hi)
        votes = evidence["votes"]
    size = len(next(iter(parents.values())).fragments)
    votes = [v for v in votes if v["parent"] in parents and 1 <= v["slot"] <= size
             and 0 <= v["lo"] < v["hi"] <= len(seq)]
    original = _pairs(votes) if state == "D" else []
    if not joint or not window:
        rec["events"] = [_event(seq, qual, strand, parents, a, b, [], cache) for a, b in original]
        if not window:
            rec["reason"] = "missing_window"
        return rec

    pieces = _pieces(parents)
    usable = [v for v in votes if lo <= v["lo"] < v["hi"] <= hi]
    paths = _candidates(parents, size, usable, teacher)
    fits, models = {}, []
    query = seq[lo:hi]
    native = _native_block_scorer()
    block_fit = lru_cache(maxsize=128)(native or _affine_block)
    for path in paths:
        template = b"".join(pieces[p][i] for i, p in enumerate(path))
        if template not in fits:
            fits[template] = _alignment(template, query, lo, block_fit, score_only=native is not None)
        cost, losses = fits[template]
        switches = len(_runs(path)) - 1
        models.append((cost + SWITCH_COST * switches, switches, path, losses))
    models.sort(key=lambda m: m[:3])
    cost, switches, winner, losses = models[0]
    if losses is None:
        template = b"".join(pieces[p][i] for i, p in enumerate(winner))
        traced_cost, losses = _alignment(template, query, lo)
        if traced_cost + SWITCH_COST * switches != cost:
            raise ArithmeticError("Native score disagrees with winning affine traceback")
    single = next(m for m in models if not m[1])
    weights = [math.exp((cost - m[0]) / 6.) for m in models]
    total = math.fsum(weights)
    weights = [w / total for w in weights]
    gain = (single[0] - cost) / 4.
    rec.update(read_score=min(1., math.fsum(w for w, m in zip(weights, models) if m[1])),
               single_gain=gain, best_single=single[2][0], template_path=list(winner),
               candidate_count=len(models), deletions=losses,
               competing_margin=(models[1][0] - cost) / 4. if len(models) > 1 else None)

    def support(a, b):
        return min(1., math.fsum(w for w, m in zip(weights, models) if _supports(m[2], a, b)))

    assigned = [v for v in usable if winner[v["slot"] - 1] == v["parent"]]
    proposed = [(a, b) for a, b in _pairs(assigned) if _supports(winner, a, b)]
    pairs = original
    if state == "U":
        teacher_pair = (teacher.get("geneA"), teacher.get("geneB"))
        teacher_backed = (teacher.get("chimeric") in (True, 1, "1")
                          and teacher_pair[0] != teacher_pair[1]
                          and all(p in winner for p in teacher_pair))
        concordant = teacher_backed and _runs(winner) == teacher_pair
        weakest = min((support(a, b) for a, b in proposed), default=0.)
        unsafe = (qc.get("global_poor") or evidence.get("conflicting_slots")
                  or evidence.get("repeated_slots") or any(
                      s in ("+", "-") and s != strand
                      for s in (qc.get("strand"), teacher.get("strand"), row.get("mosaic_strand")))
                  or row.get("switch_basis") in ("incompatible_terminal_evidence",
                                                  "global_quality_incompatible_switch_path"))
        if unsafe:
            rec["reason"] = "conflicting_evidence"
        elif not switches or gain < (4 if concordant else 6):
            rec["reason"] = "single_competitive"
        elif len(proposed) != switches or weakest < .75:
            rec["reason"] = "competing_donor_paths"
        else:
            marker_reason = _marker_support(winner, usable, seq, parents)
            if marker_reason is None:
                rec["reason"] = "insufficient_independent_markers"
            elif marker_reason != "replicated_flanks_and_gain" and not (
                    teacher_backed and gain >= 8 and weakest >= .9):
                rec["reason"] = "singleton_requires_corroboration"
            else:
                pairs = proposed
                rec.update(state="D", reason="joint_rescue", rescue_reason=marker_reason)
        if corroborate and rec["state"] == "U" and teacher_backed and not unsafe and gain > 0:
            extent = _shared_extent(diag, row, window, len(seq))
            reason, supported_pairs = _corroboration(
                seq, qual, extent, parents, winner, assigned, teacher_pair, teacher, gain)
            if reason:
                pairs = supported_pairs
                rec.update(state="D", reason="secondary_read_corroboration",
                           rescue_reason=reason)
    rec["events"] = [_event(seq, qual, strand, parents, a, b, losses, cache, support(a, b))
                     for a, b in pairs]
    return rec


def analyze(read, parents, row, diag, joint=True, corroborate=False):
    """Analyze one read. diag is history['diagnostics']; no evaluation inputs."""
    return _analyze(read, parents, row, diag, joint, {}, corroborate)


def _init(parents, corroborate=False, junction_odds=None):
    global _PARENTS, _CORROBORATE, _JUNCTION_ODDS
    _PARENTS = parents
    _CORROBORATE = corroborate
    _JUNCTION_ODDS = junction_odds


def _both(task):
    read, row, diag = task
    start = perf_counter()
    cache = {}
    local = _analyze(read, _PARENTS, row, diag, False, cache)
    middle = perf_counter()
    joint = _analyze(read, _PARENTS, row, diag, True, cache)
    end_joint = perf_counter()
    records = [local, joint]
    if _CORROBORATE:
        extra = joint
        if (joint["state"] == "U" and (joint.get("single_gain") or 0) > 0
                and (diag.get("teacher") or {}).get("chimeric") in (True, 1, "1")):
            extra = _analyze(read, _PARENTS, row, diag, True, cache, corroborate=True)
        records.append(extra)
    return records, middle - start, end_joint - middle, perf_counter() - end_joint


def _put(index, key, value, source):
    if not isinstance(key, str) or not key or key in index:
        raise ValueError(f"Missing or duplicate ID in {source}: {key!r}")
    index[key] = value


def _inputs(chain, fastq):
    rows, diagnostics = {}, {}
    with (chain / "reads.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            _put(rows, row["id"], {k: row[k] for k in (
                "switch_detection", "switch_basis", "teacher_eligible", "qc_route", "mosaic_strand"
            ) if k in row}, "reads.tsv")
    with (chain / "hypotheses.jsonl").open(encoding="utf-8") as f:
        for line in f:
            h = json.loads(line)
            d = h["diagnostics"]
            if d.get("qc_stage", "chain") != "chain":
                raise ValueError("Expected qc-stage chain diagnostics")
            keep = {k: d.get(k) for k in ("qc", "inference_window", "teacher", "evidence")}
            _put(diagnostics, h["id"], keep, "hypotheses.jsonl")
    if rows.keys() != diagnostics.keys():
        raise ValueError("reads.tsv and hypotheses.jsonl have different IDs")
    for read in iter_fastq(fastq):
        key = read.read_id
        if key not in rows:
            raise ValueError(f"Duplicate or unmatched FASTQ ID: {key!r}")
        yield read, rows.pop(key), diagnostics.pop(key)
    if rows:
        raise ValueError(f"{len(rows)} chain IDs missing from FASTQ")


def main(argv=None):
    from .reference import load_design_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "fastq", "chain", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--corroborate", action="store_true",
                        help="also write secondary read-level candidates to corroborated.jsonl")
    parser.add_argument("--junction-odds", type=float, metavar="K",
                        help="review visible breakpoint candidates with junction odds 1 < K <= 100")
    args = parser.parse_args(argv)
    if args.junction_odds is not None and not 1 < args.junction_odds <= 100:
        parser.error("--junction-odds must be finite and satisfy 1 < K <= 100")
    if args.workers < 1:
        parser.error("--workers must be positive")
    start = perf_counter()
    design = load_design_manifest(args.manifest, num_fragments=15, split_points=None)
    parents = {}
    for p in design.constructs:
        _put(parents, p.construct_id, p, "design manifest")
    _pieces(parents)
    args.out.mkdir(parents=True, exist_ok=False)
    count = 0
    local_s = joint_s = extra_s = 0.
    names = ["local.jsonl", "joint.jsonl"]
    if args.corroborate:
        names.append("corroborated.jsonl")
    with TemporaryDirectory(dir=args.out) as tmp:
        staging = Path(tmp)
        with ExitStack() as stack:
            files = [stack.enter_context((staging / name).open("w", encoding="utf-8", newline="\n"))
                     for name in names]
            tasks = _inputs(args.chain, args.fastq)
            if args.workers == 1:
                _init(parents, args.corroborate, args.junction_odds)
                stack.callback(_init, parents, args.corroborate)
                results = map(_both, tasks)
            else:
                pool = stack.enter_context(Pool(args.workers, initializer=_init,
                                                initargs=(parents, args.corroborate, args.junction_odds)))
                results = pool.imap(_both, tasks, chunksize=8)
            for records, a, b, c in results:
                for f, record in zip(files, records):
                    f.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
                count += 1
                local_s += a
                joint_s += b
                extra_s += c
        runtime = dict(reads=count, workers=args.workers, wall_seconds=perf_counter() - start,
                       local_worker_seconds=local_s, joint_incremental_worker_seconds=joint_s)
        if args.corroborate:
            runtime["corroboration_incremental_worker_seconds"] = extra_s
        (staging / "runtimes.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
        for name in (*names, "runtimes.json"):
            (staging / name).rename(args.out / name)


if __name__ == "__main__":
    main()
