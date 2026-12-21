"""Extract model-conditional terminal evidence without changing T2 calls.

Weighted costs describe one minimum-edit traceback. Exact equivalence is
relative to the fitted core and supplied panel. Empty ranges mean abstention.
"""

import argparse
import gzip
import json
import math
import re
from collections import Counter
from itertools import zip_longest

import edlib

from . import bp_tiny as tiny
from .io_preprocess import iter_fastq, revcomp
from .synthesis_report import load_design


def _cap(value):
    if not math.isfinite(value):
        raise ValueError("nonfinite evidence score")
    return max(-32.0, min(32.0, value))


def _index(refs):
    counts = Counter()
    for ref in refs.values():
        prefix = ref[:100]
        counts.update({prefix[i:i + 7] for i in range(len(prefix) - 6)})
    return counts


def _trace(arm, target, probs, mode):
    hit = edlib.align(arm, target, mode=mode, task="path")
    errors = [0] * len(arm)
    markers = []
    i = 0
    for length, op in re.findall(r"(\d+)([=XID])", hit["cigar"] or ""):
        length = int(length)
        if op == "=":
            markers.extend(range(i, i + length - 6))
        elif op == "D":
            errors[min(i, len(arm) - 1)] += length
        else:
            for j in range(i, i + length):
                errors[j] += 1
        if op != "D":
            i += length
    if i != len(arm):
        raise ValueError("incomplete edlib query traceback")
    cost = sum(-n * math.log(max(.002, min(.35, p)))
               for n, p in zip(errors, probs))
    # Excess above the expected count in a uniformly placed window.
    width = min(12, len(arm))
    excess = max(sum(errors[j:j + width]) for j in range(len(arm) - width + 1))
    excess -= sum(errors) * width / len(arm)
    return cost, excess, markers


def _equivalents(core, refs, expected):
    m = len(core)
    pairs = []
    cuts = 0
    prefixes = {}
    suffixes = {}
    for name, ref in refs.items():
        p = 0
        while p < min(m - 1, len(ref)) and core[p] == ref[p]:
            p += 1
        if p:
            prefixes[name] = p
        if len(ref) > m:
            s = 0
            while s < m - 1 and core[-1 - s] == ref[-1 - s]:
                s += 1
            if s:
                suffixes[name] = s
    for a, p in prefixes.items():
        for b, s in suffixes.items():
            if p + s >= m:
                pairs.append([a, b])
                if [a, b] == expected:
                    cuts = p + s - m + 1
    return pairs, cuts


def _ranges(seq, lo, q, y, short, long, h, right):
    choices = {}
    for k in range(max(lo + 12, q - 240), q - 34):
        hit = edlib.align(seq[k:q][::-1], long[:y][::-1], mode="SHW",
                          task="locations", k=int(.14 * (q - k) + 2))
        if hit["editDistance"] < 0:
            continue
        starts = sorted({y - end - 1 for _, end in hit["locations"]
                         if end >= 0 and y - end - 1 >= 20})
        if starts:
            choices[k] = (hit["editDistance"], starts)
    cuts = set()
    for rank in range(max((len(v) for _, v in choices.values()), default=0)):
        rights = {k: (ed, v[rank]) for k, (ed, v) in choices.items()
                  if rank < len(v)}
        cuts.update(tiny._local_cuts(seq, lo, short, rights, h["score"] + 1))
        if len(cuts) > 18:
            return []
    if h["k"] not in cuts:
        return []
    return tiny._ranges(len(seq) - k if right else k for k in cuts)


def _option(seq, qual, lo, detail, long_id, refs, design, index, right):
    h = detail.get("cross")
    anchor = detail.get("anchor")
    plain = detail.get("single_margin")
    intact = detail.get("intact_cost")
    if (not h or not anchor or plain is None or intact is None
            or (detail.get("single") is None and detail.get("alternate") is None)
            or h.get("score") is None
            or detail.get("scored") is False or h.get("scored") is False):
        return None
    donor = h["donor"]
    if donor == long_id or donor not in refs or long_id not in refs:
        return None
    q, y = anchor
    s, k, u, gap = (h[key] for key in ("start", "k", "u", "gap"))
    short, long = refs[donor], refs[long_id]
    v = u + gap
    if not (19 <= u <= min(60, len(short)) and gap >= 15
            and 0 <= s < k < q <= len(seq) and v < y <= len(long)):
        return None
    arm = seq[s:k]
    probs = [10 ** (-(c - 33) / 10) for c in qual[s:k]]
    width = min(8, len(arm))
    peak = max(sum(probs[j:j + width]) / width for j in range(len(arm) - width + 1))
    cost, excess, matches = _trace(arm, short[:u], probs, "NW")
    other_cost, other_excess, _ = _trace(arm, long[:min(115, v)], probs, "SHW")
    markers = [j for j in matches if arm[j:j + 7] not in long]
    words = {arm[j:j + 7] for j in markers}
    disjoint = 0
    end = 0
    for j in markers:
        if j >= end:
            disjoint += 1
            end = j + 7
    distances = {d: edlib.align(arm, ref[:115], mode="SHW")["editDistance"]
                 for d, ref in refs.items()}
    raw_long = distances[long_id] - distances[donor]
    competitors = [n - distances[donor] for d, n in distances.items()
                   if d not in (donor, long_id)]
    raw_other = min(competitors, default=8)
    scores = detail.get("donor_scores") or {}
    deltas = [score - scores[donor] for d, score in scores.items()
              if d != donor and donor in scores and score is not None]
    pair = [long_id, donor] if right else [donor, long_id]
    core = short[:u] + long[v:]
    pairs, cuts = _equivalents(core[::-1] if right else core, design, pair)
    valid = cuts > 0
    unique = valid and len(pairs) == 1
    same = any(a == b for a, b in pairs)
    robust = detail.get("robust_margin")
    f = dict(u=u, gap=gap, arm_err=sum(probs) / len(probs), peak_err=peak,
             left_ed=h["left_ed"], right_rate=h["right_ed"] / (q - k),
             plain=_cap(plain), robust=_cap(plain if robust is None else robust),
             gain=_cap(intact - h["score"]), marker_count=len(markers),
             spread=markers[-1] - markers[0] if markers else 0, disjoint=disjoint,
             specificity=sum(1 / index[w] for w in sorted(words)) / len(arm),
             weighted_margin=_cap(other_cost - cost), cluster_gain=other_excess - excess,
             raw_long=_cap(raw_long), raw_other=_cap(raw_other),
             runner=_cap(min(deltas, default=8)), ties=sum(x <= 1 for x in deltas),
             ties_2_5=sum(x <= 2.5 for x in deltas), n_equiv=len(pairs),
             eq_cuts=cuts, same=int(same), valid=int(valid), side_right=int(right))
    if not all(math.isfinite(x) for x in f.values()):
        raise ValueError("nonfinite terminal evidence")
    ranges = []
    if unique and plain >= 1 and markers and raw_other >= 1 and raw_long >= 2:
        ranges = _ranges(seq, lo, q, y, short, long, h, right)
    return dict(side=detail["side"], pair=pair, equivalents=pairs, single_exact=same,
                valid=valid, unique=unique, ranges=ranges, f=f)


def _row(read, raw, prior, panels):
    rid = read.read_id
    seq, qual = read.sequence, read.quality
    n = len(seq)
    if (raw["id"] != rid or prior["id"] != rid or raw["cluster_size"] != 1
            or raw["member_ids"] != [rid] or raw["is_consensus"]
            or raw["length"] != n or len(qual) != n):
        raise ValueError(f"singleton, ID or length mismatch at {rid}")
    row = {key: prior[key] for key in ("path", "candidate_read_ranges", "action", "qc_failed")}
    row.update(id=rid, base=prior["source"], options=[])
    if (len(raw["blocks"]) != 1 or row["qc_failed"]
            or row["action"] not in ("review_keep", "terminal_cross")):
        return row
    strand = raw["strand"]
    lo, hi = raw["core_span"]
    if strand not in ("+", "-") or not 0 <= lo <= hi <= n:
        raise ValueError(f"invalid coordinates or strand at {rid}")
    if strand == "-":
        seq, qual = revcomp(seq), qual[::-1]
    details = prior.get("details") or []
    if isinstance(details, dict):
        details = details.values()
    used = set()
    for detail in details:
        if not detail:
            continue
        side = detail["side"]
        if side not in ("left", "right") or side in used:
            raise ValueError(f"invalid or repeated detail side at {rid}")
        used.add(side)
        right = side == "right"
        refs, index = panels[right]
        option = _option(seq[::-1] if right else seq, qual[::-1] if right else qual,
                         n - hi if right else lo, detail, raw["blocks"][0]["donor"],
                         refs, panels[0][0], index, right)
        if option is not None:
            row["options"].append(option)
    return row


def _json_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def run(manifest, fastq, calls, prior, out):
    refs = {c.construct_id: c.full_seq for c in load_design(manifest).constructs}
    reverse = {d: ref[::-1] for d, ref in refs.items()}
    panels = [(refs, _index(refs)), (reverse, _index(reverse))]
    seen = set()
    with open(out, "xb") as destination:
        try:
            with gzip.GzipFile(fileobj=destination, mode="wb") as stream:
                for read, raw, previous in zip_longest(
                        iter_fastq(fastq), _json_rows(calls), _json_rows(prior)):
                    if read is None or raw is None or previous is None:
                        raise ValueError("FASTQ, calls and prior counts differ")
                    if read.read_id in seen:
                        raise ValueError(f"duplicate ID {read.read_id}")
                    seen.add(read.read_id)
                    row = _row(read, raw, previous, panels)
                    stream.write((json.dumps(row, allow_nan=False) + "\n").encode())
        except BaseException:
            destination.close()
            from pathlib import Path
            Path(out).unlink()
            raise


def main():
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "fastq", "calls", "prior", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
