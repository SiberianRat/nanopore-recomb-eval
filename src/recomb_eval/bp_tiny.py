"""Review terminal donor competition on singleton reads in FASTQ order."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import islice, zip_longest
import json
from pathlib import Path
import re

import edlib

from . import io_preprocess, synthesis_report as sr


def _align(query, target, mode, limit=-1):
    if not query or not target:
        return {"editDistance": -1, "locations": []}
    result = edlib.align(query, target, mode=mode, task="locations", k=limit)
    result["locations"] = [
        (s, e) for s, e in (result.get("locations") or ())
        if s is not None and e is not None and 0 <= s <= e < len(target)
    ]
    return result


def _index(ref):
    positions = {}
    for y in range(min(len(ref), 450) - 12):
        word = ref[y:y + 13]
        positions[word] = -1 if word in positions else y
    return positions


def _panel(refs):
    panels = []
    for oriented in (refs, {d: s[::-1] for d, s in refs.items()}):
        panels.append((oriented, {d: _index(s) for d, s in oriented.items()}))
    return panels


def _anchor(seq, lo, hi, donor, refs, index):
    hits = []
    for q in range(lo, min(lo + 256, hi - 12)):
        y = index.get(seq[q:q + 13], -1)
        if y >= 0:
            hits.append((q, y))
    for q, y in sorted(hits, key=lambda hit: abs(hit[0] - lo - 200)):
        if y < 20 or q < lo + 120 or q + 120 > hi or y + 120 > len(refs[donor]):
            continue
        group = [p for p, t in hits if abs((p - t) - (q - y)) <= 5]
        if len(group) < 3 or max(group) - min(group) + 13 < 38:
            continue
        arm = seq[q:q + 120]
        # Verify this particular anchor as well as full-panel dominance.
        if edlib.align(arm, refs[donor][y:y + 120], mode="NW",
                       k=14)["editDistance"] < 0:
            continue
        distance = edlib.align(arm, refs[donor], mode="HW", k=14)["editDistance"]
        if distance >= 0 and all(
            edlib.align(arm, ref, mode="HW", k=distance + 3)["editDistance"] < 0
            for name, ref in refs.items() if name != donor
        ):
            return q, y
    return None


def _ranges(cuts):
    result = []
    for k in sorted(set(cuts)):
        if result and k == result[-1][1] + 1:
            result[-1][1] = k
        else:
            result.append([k, k])
    return result


def _hit(name, start, k, u, v, left, right, lo, q):
    return dict(donor=name, start=start, k=k, u=u, gap=v - u,
                left_ed=left, right_ed=right, aligned=u + q - k,
                score=left + right + 0.08 * (start - lo))


def _best(hits):
    return min(hits, key=lambda h: (h["score"], h["left_ed"], h["k"]),
               default=None)


def _plausible(h):
    return (h["u"] >= 17 and h["gap"] >= 15
            and h["left_ed"] + h["right_ed"] <= .12 * h["aligned"] + 3)


def _viable_single(h):
    return (h["u"] >= 17 and h["gap"] >= 15
            and h["left_ed"] <= .25 * h["u"] + 2
            and h["left_ed"] + h["right_ed"] <= .16 * h["aligned"] + 4)


def _cluster_size(cigar):
    """Count substitutions in the densest 12 target bases (read is query)."""
    pos = 0
    substitutions = []
    for count, op in re.findall(r"(\d+)([=XID])", cigar):
        length = int(count)
        if op == "X":
            substitutions.extend(range(pos, pos + length))
        if op != "I":
            pos += length
    first = best = 0
    for last, pos in enumerate(substitutions):
        while pos - substitutions[first] >= 12:
            first += 1
        best = max(best, last - first + 1)
    return best


def _robust_single(seq, ref, viable):
    best = None
    seen = set()
    for h in sorted(viable, key=lambda h: h["score"]):
        key = h["start"], h["k"], h["u"]
        if key in seen or h["left_ed"] <= 2:
            continue
        seen.add(key)
        s, k, u = key
        alignment = edlib.align(seq[s:k], ref[:u], mode="NW", task="path", k=h["left_ed"])
        if alignment["editDistance"] == h["left_ed"] and alignment["cigar"]:
            count = _cluster_size(alignment["cigar"])
            if count > 2:
                score = h["score"] - (count - 2)
                if best is None or score < best["robust_score"]:
                    best = dict(h, robust_score=score, cluster_substitutions=count,
                                cigar=alignment["cigar"])
        if len(seen) == 16:
            break
    return best


def _withdraw_reason(intact, cross, deletion, robust, diffuse):
    def competes(score):
        return intact - score >= 6 and (cross is None or score <= cross["score"] + 2)

    if deletion and competes(deletion["score"]):
        return "single_deletion"
    if robust and competes(robust["robust_score"]):
        return "single_deletion_cluster"
    if cross is None and diffuse and intact - diffuse["score"] >= 10:
        return "single_deletion_diffuse"
    return None


def _donor_support(winners, raw, long_donor):
    winner = winners[0]
    name = winner["donor"]
    candidates = [h["donor"] for h in winners if h["score"] - winner["score"] <= 2.5]
    # Include tied, better, or one-edit-away raw alternatives even if their
    # fitted split was different or no admissible full split was found.
    candidates.extend(d for d, ed in raw.items()
                      if d != long_donor and d not in candidates and ed <= raw[name] + 1)
    runner = min((ed for d, ed in raw.items() if d != name), default=None)
    margin = None if runner is None else runner - raw[name]
    return candidates, margin, len(candidates) == 1 and (margin is None or margin >= 2)


def _short_ok(h, seq, qual, long_ref, short_ref):
    u = h["u"]
    arm = seq[h["start"]:h["k"]]
    if b"N" in arm.upper():
        return False
    if not (21 <= u <= 100 and h["gap"] >= 15
            and h["left_ed"] <= max(2, .1 * u) and len(arm) >= 9):
        return False
    errors = sum(10 ** (-(v - 33) / 10) for v in qual[h["start"]:h["k"]])
    if errors > .11 * len(arm):
        return False
    return any(word in short_ref[:u] and word not in long_ref
               for word in (arm[i:i + 9] for i in range(len(arm) - 8)))


def _two_markers(arm, prefix, long_ref):
    """Find distinct donor-specific 9-mers with disjoint read intervals."""
    first_start = {}
    for i in range(len(arm) - 8):
        word = arm[i:i + 9]
        if word not in prefix or word in long_ref:
            continue
        if any(i - start >= 9 and earlier != word
               for earlier, start in first_start.items()):
            return True
        first_start.setdefault(word, i)
    return False


def _local_cuts(seq, lo, ref, rights, threshold):
    """Recover near-optimal endpoints, including non-optimal HW locations."""
    cuts = set()
    earliest = max(0, lo - 46)
    for k, (right, v) in rights.items():
        if k > lo + 165:
            continue
        # A start shift cannot lower the cost beyond this bound.
        budget = int((threshold - right - .08 * (earliest - lo)) + 1e-8)
        if budget < 0:
            continue
        for u in range(max(12, v - 170), min(115, len(ref), v - 12) + 1):
            limit = min(budget, int(2 + .09 * u))
            # Enumerate feasible lengths so a cheaper, slightly shorter
            # alignment cannot hide an admissible start at this endpoint.
            for s in range(max(earliest, k - u - limit),
                           min(lo + 65, k - 1, k - u + limit) + 1):
                cap = min(limit, int(threshold - right - .08 * (s - lo) + 1e-8))
                if cap < abs(k - s - u):
                    continue
                if edlib.align(ref[:u], seq[s:k], mode="NW", k=cap)["editDistance"] >= 0:
                    cuts.add(k)
                    break
            if k in cuts:
                break
    return cuts


def _end(seq, qual, lo, hi, donor, panel, side):
    refs, indexes = panel
    anchor = _anchor(seq, lo, hi, donor, refs, indexes[donor])
    details = dict(side=side, anchor=anchor)
    if anchor is None:
        return details
    q, y = anchor
    long_ref = refs[donor]
    prefix = long_ref[:y][::-1]
    intact = _align(prefix, seq[:q][::-1], "SHW")
    if not intact["locations"]:
        details["reason"] = "unscorable_intact"
        return details
    intact_cost = min(intact["editDistance"] + .08 * (q - end - 1 - lo)
                      for _, end in intact["locations"])
    rights = {}
    for k in range(max(lo + 12, q - 240), q - 34):
        arm = seq[k:q][::-1]
        result = _align(arm, prefix, "SHW", int(.14 * len(arm) + 2))
        if result["editDistance"] >= 0:
            vs = [y - end - 1 for _, end in result["locations"] if y - end - 1 >= 20]
            if vs:
                rights[k] = (result["editDistance"], tuple(sorted(set(vs))))

    window_start = max(0, lo - 48)
    window = seq[window_start:min(q - 34, lo + 165)]
    models = defaultdict(list)
    for name, ref in refs.items():
        for u in range(12, min(115, len(ref)) + 1):
            limit = int(max(5 + .1 * u, .25 * u + 2) if name == donor else 2 + .09 * u)
            result = _align(ref[:u], window, "HW", limit)
            for start, end in result["locations"]:
                s, k = window_start + start, window_start + end + 1
                if not lo - 46 <= s <= lo + 65 or k not in rights:
                    continue
                right, vs = rights[k]
                for v in vs:
                    if 12 <= v - u <= 170:
                        models[name].append(_hit(name, s, k, u, v, result["editDistance"],
                                                 right, lo, q))
    singles = models.pop(donor, [])
    winners = sorted(filter(None, (_best(hits) for hits in models.values())),
                     key=lambda h: h["score"])
    cross = winners[0] if winners else None
    alternate = None
    if cross:
        s = cross["start"]
        for k, (right, vs) in rights.items():
            if abs(k - cross["k"]) > 24 or k <= s:
                continue
            for v in vs:
                result = _align(seq[s:k], long_ref[:v - 10], "SHW")
                for _, end in result["locations"]:
                    h = _hit(donor, s, k, end + 1, v, result["editDistance"], right, lo, q)
                    if alternate is None or h["score"] < alternate["score"]:
                        alternate = h
                    if 12 <= h["gap"] <= 170:
                        singles.append(h)
    single = _best(singles)
    deletion = _best(h for h in singles if _plausible(h))
    viable = [h for h in singles if _viable_single(h)]
    robust = _robust_single(seq, long_ref, viable)
    diffuse = _best(viable)
    single_cost = min([intact_cost] + [h["score"] for h in (single, alternate) if h])
    reason = _withdraw_reason(intact_cost, cross, deletion, robust, diffuse)
    robust_margin = robust["robust_score"] - cross["score"] if robust and cross else None
    details.update(intact_cost=intact_cost, single=single, alternate=alternate,
                   deletion=deletion, diffuse_single=diffuse, robust_single=robust,
                   robust_margin=robust_margin, withdraw_reason=reason,
                   cross=cross, withdraw=reason is not None,
                   donor_scores={h["donor"]: h["score"] for h in winners},
                   single_margin=None if not cross else single_cost - cross["score"])
    if not cross:
        details["cross_reason"] = "no_cross_model"
        return details
    name = cross["donor"]
    margin = winners[1]["score"] - cross["score"] if len(winners) > 1 else None
    details["donor_margin"] = margin
    if not (single or alternate):
        details["cross_reason"] = "no_single_comparison"
        return details
    plain_margin = details["single_margin"]
    arm = seq[cross["start"]:cross["k"]]
    tier = "strict"
    if plain_margin < 5 or (robust_margin is not None and robust_margin < 4):
        u = cross["u"]
        if (plain_margin >= 4 and (robust_margin is None or robust_margin >= 3)
                and u <= 65 and cross["left_ed"] <= 1
                and _two_markers(arm, refs[name][:u], long_ref)):
            tier = "marker_only"
        else:
            details["cross_reason"] = (
                "plain_single_margin" if plain_margin < 5 else "cluster_single_margin"
            )
            return details
    if not _short_ok(cross, seq, qual, long_ref, refs[name]):
        details["cross_reason"] = "short_arm_evidence"
        return details
    details["tier"] = tier
    raw = {d: edlib.align(arm, ref[:115], mode="SHW")["editDistance"]
           for d, ref in refs.items()}
    details["raw_left_ed"] = raw
    candidates, raw_margin, unique = _donor_support(winners, raw, donor)
    details["candidates"] = candidates
    details["raw_left_margin"] = raw_margin
    if tier == "marker_only":
        details["cross_reason"] = "marker_only"
        details["unique"] = False
        return details
    details["cross_reason"] = "unique_donor" if unique else "donor_ambiguity"
    details["unique"] = unique
    if unique:
        cuts = set()
        # A minimum suffix ED can have several equally valid reference starts.
        for i in range(max((len(vs) for _, vs in rights.values()), default=0)):
            paired = {k: (ed, vs[i]) for k, (ed, vs) in rights.items() if i < len(vs)}
            cuts.update(_local_cuts(seq, lo, refs[name], paired, cross["score"] + 1))
        details["supported_cut_count"] = len(cuts)
        if 0 < len(cuts) <= 18:
            details["cuts"] = sorted(cuts)
    return details


def _review(item, panels, stage):
    seq, qual, raw, old = item
    source = old.get("source")
    failed = old.get("effective_failed")
    if source not in ("single", "cross", "uncertain"):
        raise ValueError(f"invalid prior source for {old['id']!r}: {source!r}")
    if type(failed) is not int or failed not in (0, 1):
        raise ValueError(f"invalid effective_failed for {old['id']!r}: {failed!r}")
    out = dict(id=old["id"], baseline_source=source, source=source,
               qc_failed=failed, action="preserve", coordinate_system="oriented_read",
               path=old.get("path") or old.get("parents") or [],
               candidate_read_ranges=old.get("candidate_read_ranges") or [],
               stage_changed=0, candidate_paths=[])
    blocks = raw.get("blocks") or []
    if (out["qc_failed"] or old.get("rescue_stage", 0) or source == "single"
            or (stage == 1 and source != "cross") or len(blocks) != 1
            or raw.get("events") or old.get("events")):
        return out
    donor = blocks[0].get("donor")
    if donor not in panels[0][0]:
        return out
    span = raw.get("core_span")
    strand = raw.get("strand")
    if (strand not in ("+", "-") or not isinstance(span, (tuple, list)) or len(span) != 2
            or any(type(v) is not int for v in span)):
        return out
    lo, hi = span
    n = len(seq)
    if lo < 0 or hi > n or hi - lo < 400:
        return out
    if strand == "-":
        seq, qual = io_preprocess.revcomp(seq), qual[::-1]
    ends = [_end(seq, qual, lo, hi, donor, panels[0], "left"),
            _end(seq[::-1], qual[::-1], n - hi, n - lo, donor, panels[1], "right")]
    out.update(details=ends, action="review_keep")
    strong = [e for e in ends if e.get("candidates")]
    if source == "cross":
        strict_support = any(e["tier"] == "strict" for e in strong)
        if not strict_support and any(e.get("withdraw") for e in ends):
            out.update(source="uncertain", action="withdraw_cross", path=[],
                       candidate_read_ranges=[], stage_changed=1)
        return out
    if len(strong) != 1:
        if strong:
            out["action"] = "opposite_end_ambiguity"
        return out
    end = strong[0]
    right = end["side"] == "right"
    paths = [[donor, d] if right else [d, donor] for d in end["candidates"]]
    out.update(source="cross", stage_changed=2, action="terminal_cross",
               candidate_paths=paths, path=[], candidate_read_ranges=[])
    if end["unique"]:
        out["path"] = paths[0]
        cuts = end.get("cuts", [])
        if cuts:
            intervals = _ranges(n - k if right else k for k in cuts)
            out["candidate_read_ranges"] = [dict(event=0, ranges=intervals)]
    return out


def _rows(fastq, calls, prior):
    seen = set()
    for read, line, previous in zip_longest(io_preprocess.iter_fastq(fastq), calls, prior):
        if read is None or line is None or previous is None:
            raise ValueError("FASTQ, calls and prior row counts differ")
        raw, old = json.loads(line), json.loads(previous)
        rid = read.read_id
        if rid != raw["id"] or rid != old["id"] or rid in seen:
            raise ValueError(f"unmatched or repeated read ID {rid!r}")
        seen.add(rid)
        if (raw["length"] != len(read.sequence) or len(read.sequence) != len(read.quality)
                or raw["cluster_size"] != 1 or raw["member_ids"] != [rid]
                or raw["is_consensus"]):
            raise ValueError(f"invalid singleton or read length for {rid!r}")
        yield read.sequence, read.quality, raw, old


def _init(refs, stage):
    global _worker_panels, _worker_stage
    _worker_panels, _worker_stage = _panel(refs), stage


def _batch(items):
    return [_review(item, _worker_panels, _worker_stage) for item in items]


def _ordered(rows, refs, stage, workers):
    if workers == 1:
        panels = _panel(refs)
        for item in rows:
            yield _review(item, panels, stage)
        return
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(refs, stage)) as pool:
        while True:
            pending = []
            for _ in range(2 * workers):
                batch = list(islice(rows, 32))
                if not batch:
                    break
                pending.append(pool.submit(_batch, batch))
            if not pending:
                break
            for future in pending:
                yield from future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "fastq", "calls", "prior", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage", type=int, choices=(1, 2), default=2)
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    if a.workers < 1:
        parser.error("--workers must be positive")
    refs = {c.construct_id: c.full_seq for c in sr.load_design(a.manifest).constructs}
    before, after, actions = Counter(), Counter(), Counter()
    with sr.new_directory(a.out) as d:
        with (gzip.open(a.calls, "rt", encoding="utf-8") as calls,
              gzip.open(a.prior, "rt", encoding="utf-8") as prior,
              gzip.open(d / "reads.jsonl.gz", "wt", encoding="utf-8") as output):
            rows = _rows(a.fastq, calls, prior)
            for row in _ordered(rows, refs, a.stage, a.workers):
                output.write(json.dumps(row, separators=(",", ":")) + "\n")
                before[row["baseline_source"]] += 1
                after[row["source"]] += 1
                actions[row["action"]] += 1
        def counts(counter):
            return dict(X=counter["cross"], U=counter["uncertain"], single=counter["single"])
        sample = dict(total=sum(actions.values()), stage=a.stage, before=counts(before),
                      after=counts(after), actions=actions)
        (d / "sample.json").write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
