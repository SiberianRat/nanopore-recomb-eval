"""Exploratory SNV evidence. Recurrent errors can also produce group support."""
import math
import re
from collections import Counter
from statistics import median

import edlib

DNA = b"ACGT"


def _weight(q, burden=0):
    e = min(.5, max(.001, 10 ** (-q / 10), burden / 50))
    return math.log(3 * (1 - e) / e)


def _bytes(value):
    return value.encode("ascii") if isinstance(value, str) else value


def _structural_ed(raw):
    scores = []
    best_ed = raw.get("best_ed")
    if type(best_ed) is int and best_ed >= 0:
        scores.append(best_ed)
    for key in ("cross", "structural", "deletion"):
        values = [raw.get(key + "_ed"), raw.get("ed_" + key)]
        candidate = raw.get(key)
        if isinstance(candidate, dict):
            values.append(candidate.get("ed"))
        scores.extend(x for x in values if type(x) in (int, float) and x >= 0)
    return min(scores, default=math.inf)


def snv_evidence(seq, qual, refs, raw, base):
    result = dict(parent=None, sites=[], observations=[], reference=None,
                  priority=bool(base.get("variant_candidate", False)), eligible=False,
                  top_site=None)
    if result["priority"]:
        parents = base.get("parents") or []
        parent = parents[0] if parents else None
        sites = raw.get("variant_sites") or []
        matches = [
            record for record in (raw.get("variant_scores") or [])
            if isinstance(record, dict) and record.get("site") is not None
            and record["site"] in sites
            and (parent is None or parent in (record.get("parents") or []))
        ]
        if len(matches) == 1:
            pos = matches[0].get("parent_site")
            alt = matches[0].get("alt")
            if type(pos) is int and pos >= 0 and isinstance(alt, str) and alt:
                result["top_site"] = dict(pos=pos, alt=alt)
    if raw.get("scope_flags") or any(
        str(row.get("source", "")).lower() == "cross" or row.get("deletion")
        or str(row.get("call", "")).lower() in {"d", "del", "deletion"}
        for row in (raw, base)
    ) or str(raw.get("call", "")).lower() in {"u", "unknown", "unk", "?"}:
        return result
    seq = _bytes(seq).upper()
    q = [v - 33 for v in _bytes(qual)]
    if not seq or len(seq) != len(q) or min(q) < 0 or median(q) < 10:
        return result
    parents = {name: b"".join(parts).upper() for name, parts in refs.items()}
    if not parents or any(not p for p in parents.values()):
        return result
    scores = sorted((edlib.align(seq, p, mode="NW")["editDistance"], name)
                    for name, p in parents.items())
    ed, name = scores[0]
    parent = parents[name]
    if ed > .12 * len(parent) or (len(scores) > 1 and scores[1][0] < ed + 4):
        return result
    if _structural_ed(raw) <= ed - 2:
        return result
    result.update(eligible=True, parent=name, reference=parent.decode("ascii"))
    cigar = edlib.align(seq, parent, mode="NW", task="path")["cigar"]
    columns, edits = [], Counter()
    i = j = 0
    for count, op in re.findall(r"(\d+)([=XID])", cigar):
        for _ in range(int(count)):
            clean = op in "=X" and seq[i] in DNA and parent[j] in DNA
            columns.append((op if clean else "-", i, j))
            if op != "=":
                edits[i] += 1
            if clean:
                result["observations"].append([j, chr(seq[i]), q[i]])
            i += op != "D"
            j += op != "I"
    for index in range(2, len(columns) - 2):
        op, i, j = columns[index]
        if op != "X" or any(columns[index + k][0] != "=" for k in (-2, -1, 1, 2)):
            continue
        burden = sum(edits[k] for k in range(i - 12, i + 13)) - 1
        result["sites"].append(dict(pos=j, alt=chr(seq[i]), q=q[i],
                                    log_bf=_weight(q[i], burden)))
    result["sites"].sort(key=lambda s: (-s["log_bf"], -s["q"], s["pos"]))
    return result


def corroborate(items):
    size = len(items)
    out = dict(status="insufficient", parent=None, supported=[], size=size)
    ids = [r["id"] for r in items if r.get("id") is not None]
    rows = [r for r in items if r["eligible"]]
    parents = {r["parent"] for r in rows}
    if len(set(ids)) != len(ids) or len(parents) != 1 or len(rows) < max(3, math.ceil(.8 * size)):
        return out
    reference = rows[0]["reference"]
    if not reference or any(r["reference"] != reference for r in rows):
        return out
    out.update(parent=rows[0]["parent"], status="unresolved")
    isolated = Counter()
    observations = []
    for r in rows:
        isolated.update({(s["pos"], s["alt"]) for s in r["sites"]})
        observations.append({pos: (base, q) for pos, base, q in r["observations"]})
    for (pos, alt), hits in sorted(isolated.items()):
        if hits < 2:
            continue
        calls = [obs[pos] for obs in observations if pos in obs]
        n = len(calls)
        support = sum(b == alt for b, _ in calls)
        if n < max(3, math.ceil(.8 * len(rows))) or support < max(3, math.ceil(.8 * n)):
            continue
        lr = math.fsum(((b == alt) - (b == reference[pos])) * _weight(min(q, 25))
                       for b, q in calls)
        if lr >= math.log(300 * len(reference)):
            out["supported"].append(dict(pos=pos, alt=alt, n=n, support=support, log_bf=lr))
    if len(out["supported"]) == 1:
        out["status"] = "supported"
    return out
