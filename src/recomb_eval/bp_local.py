"""Opt-in breakpoint refinement after the QC-stage chain.

Call refine_read(read, parents, history, row) for one sidecar record per read.
Inputs use FASTQ quality bytes and absolute oriented half-open vote intervals.
D denotes a reported detection with candidate events, N a negative call, U an
unresolved call. read_score is the strongest two-vote support among events.
Event ranges are closed interbase coordinates. Details contain conditional cut
mass as [coordinate, probability] pairs and tie-inclusive 90% and 95% sets.

Inference conditions on the vote centers and one gapped parent alignment.
Indel transitions, homopolymer adjustment and visibility are heuristic. Repeats
can admit other anchor placements, homologous cuts and deletion placements.
"""

import re
from math import expm1, isfinite

import edlib
import numpy as np

from .io_preprocess import revcomp


_CELL_LIMIT = 4_000_000
_LOG = np.log


def raw_ranges(ranges, n, strand):
    """Convert closed oriented interbase intervals to ascending raw intervals."""
    if strand not in ("+", "-"):
        raise ValueError("invalid_strand")
    return sorted([a, b] if strand == "+" else [n - b, n - a] for a, b in ranges)


def _hpd(prob, level):
    ranked = np.sort(prob)[::-1]
    cutoff = ranked[min(len(ranked) - 1, int(np.searchsorted(np.cumsum(ranked), level)))]
    selected = np.flatnonzero((prob > 0) & (prob >= cutoff * (1 - 1e-12)))
    pieces = np.split(selected, np.flatnonzero(np.diff(selected) != 1) + 1)
    return [[int(p[0]), int(p[-1])] for p in pieces if len(p)]


def _path(query, target):
    result = edlib.align(query, target, mode="NW", task="path")
    cigar = result.get("cigar")
    if result["editDistance"] < 0 or not cigar:
        raise ValueError("no_alignment")
    i = j = 0
    for count, op in re.findall(r"(\d+)([=XID])", cigar):
        n = int(count)
        yield i, j, n, op
        if op != "D":
            i += n
        if op != "I":
            j += n
    if i != len(query) or j != len(target):
        raise ValueError("incomplete_alignment")


def _anchor(seq, v, ref, left):
    start, _ = ref.split_coords[v["slot"] - 1]
    frag = ref.fragments[v["slot"] - 1]
    obs = seq[v["lo"]:v["hi"]]
    midpoint = len(obs) // 2
    anchors = []
    for i, j, n, op in _path(obs, frag):
        if op != "=" or n < 3:
            continue
        # Pin an internal matching base with a matching neighbor on either side.
        k = min(max(midpoint - i, 1), n - 2)
        u, w = i + k, j + k
        if abs(u - midpoint) <= max(2, len(obs) // 4) and obs[u] in b"ACGT":
            anchors.append((abs(u - midpoint), u, w))
    if not anchors:
        raise ValueError("unsupported_vote_center")
    _, u, w = min(anchors)
    return v["lo"] + u + int(left), start + w + int(left)


def _window(ref, first, last):
    coords = ref.split_coords[first - 1:last]
    if len(coords) != last - first + 1:
        raise ValueError("missing_reference_slot")
    for i, (a, b) in enumerate(coords):
        if not 0 <= a < b <= len(ref.full_seq) or (i and a < coords[i - 1][1]):
            raise ValueError("invalid_reference_coordinates")
        if ref.full_seq[a:b] != ref.fragments[first - 1 + i]:
            raise ValueError("reference_fragment_mismatch")
    return coords[0][0], coords[-1][1]


def _homology(lref, rref, lw, rw, lp, rp):
    ls, le = lw
    rs, re_ = rw
    pairs = []
    for i, j, n, op in _path(lref.full_seq[ls:le], rref.full_seq[rs:re_]):
        if op not in ("=", "X"):
            continue
        for k in range(n + 1):
            p = (ls + i + k, rs + j + k)
            if p[0] >= lp and p[1] <= rp and (not pairs or p != pairs[-1]):
                pairs.append(p)
    if not pairs:
        raise ValueError("no_homologous_cuts_between_anchors")
    return np.asarray(pairs, dtype=np.intp).T


def _affine(match, opening, ramp):
    deletion = np.full_like(match, -np.inf)
    deletion[1:] = opening + ramp + np.logaddexp.accumulate(match[:-1] - ramp)
    return deletion


def _forward(read, qual, ref):
    """Log-sum over anchored paths to every prefix, including terminal gaps."""
    bases = np.frombuffer(ref, np.uint8)
    known = np.isin(bases, list(b"ACGT"))
    repeat = np.zeros(len(ref), dtype=bool)
    repeat[1:] |= bases[1:] == bases[:-1]
    repeat[:-1] |= bases[1:] == bases[:-1]
    context = 1.0 + 0.4 * repeat
    q = np.frombuffer(qual, np.uint8).astype(float) - 33
    errors = np.power(10.0, -np.clip(q, 0, 60) / 10)
    ramp = np.arange(len(ref))
    short, long = ramp * _LOG(0.55), ramp * _LOG(0.96)
    mo, io, do, lo = _LOG([0.963, 0.018, 0.018, 0.001])
    ie, im, dm, lm = _LOG([0.45, 0.55, 0.45, 0.04])
    m = np.full(len(ref) + 1, -np.inf)
    ins = m.copy()
    m[0] = 0
    total = np.empty((len(read) + 1, len(m)))
    for i in range(len(read) + 1):
        d = _affine(m, do, short)
        jump = _affine(m, lo, long)
        total[i] = np.logaddexp(np.logaddexp(m, ins), np.logaddexp(d, jump))
        if i == len(read):
            break
        err = np.minimum(0.75, errors[i] * context)
        emission = np.where(bases == read[i], 1 - err, err / 3)
        emission = np.where(known & (read[i] in b"ACGT"), emission, 0.25)
        prev = np.logaddexp(np.logaddexp(m + mo, ins + im), np.logaddexp(d + dm, jump + lm))
        ins = np.logaddexp(m + io, ins + ie) - _LOG(4.0)
        m[0] = -np.inf
        m[1:] = prev[:-1] + _LOG(emission)
    return total


def _support(v):
    d, second = v.get("d"), v.get("second")
    if not all(isinstance(x, (int, float)) and isfinite(x) and x >= 0 for x in (d, second)):
        return 0.0
    margin = max(0, second - d)
    return -expm1(-margin) / (1 + d / (v["hi"] - v["lo"]))


def _losses(items, n):
    return sorted({(j["join"], j["length"]) for j in (items or ())
                   if isinstance(j, dict) and type(j.get("join")) is int
                   and type(j.get("length")) is int and j["length"] > 0
                   and 0 <= j["join"] <= n})


def _fit(seq, qual, parents, vl, vr):
    lref, rref = parents[vl["parent"]], parents[vr["parent"]]
    first, last = vl["slot"], vr["slot"]
    if not 1 <= first < last or vl["parent"] == vr["parent"]:
        raise ValueError("invalid_transition")
    lw, rw = _window(lref, first, last), _window(rref, first, last)
    a, lp = _anchor(seq, vl, lref, True)
    b, rp = _anchor(seq, vr, rref, False)
    if a >= b:
        raise ValueError("crossed_anchors")
    l, r = _homology(lref, rref, lw, rw, lp, rp)
    ls, rs = lref.full_seq[lp:int(l[-1])], rref.full_seq[int(r[0]):rp]
    obs, q = seq[a:b], qual[a:b]
    if (len(obs) + 1) * (len(ls) + len(rs) + 2 * len(l) + 2) > _CELL_LIMIT:
        raise ValueError("window_too_large")
    f = _forward(obs, q, ls)
    back = _forward(obs[::-1], q[::-1], rs[::-1])
    joint = f[:, l - lp] + back[::-1, rp - r]
    peak = joint.max()
    if not np.isfinite(peak):
        raise ValueError("no_finite_path")
    joint -= peak
    np.exp(joint, out=joint)
    joint /= joint.sum()
    ref_mass = joint.sum(axis=0)
    best = int(ref_mass.argmax())
    hybrid = lref.full_seq[lp:l[best]] + rref.full_seq[r[best]:rp]
    jumps = [(a + i, n) for i, _, n, op in _path(obs, hybrid) if op == "D" and n >= 8]
    lj = {x[1] for x in lref.split_coords[first - 1:last - 1]}
    rj = {x[1] for x in rref.split_coords[first - 1:last - 1]}
    junction = np.array([p in lj and s in rj for p, s in zip(l, r)])
    return a, joint.sum(axis=1), ref_mass, junction, jumps


def refine(seq, qual, parents, vl, vr, losses):
    """Score one transition on whole oriented sequence and oriented quality."""
    event = dict(left=vl["parent"], right=vr["parent"], ranges=[], point=None,
                 event_score=0.0, visible_score=None, local_score=None, junction_score=None,
                 details=dict(reason="insufficient", classification="insufficient",
                              ranges90=[], ranges95=[], mass=[], inferred_deletions=[]))
    details = event["details"]
    try:
        if not isinstance(seq, bytes) or not isinstance(qual, bytes) or len(seq) != len(qual):
            raise ValueError("invalid_read")
        for v in (vl, vr):
            if not 0 <= v["lo"] < v["hi"] <= len(seq):
                raise ValueError("invalid_vote_bounds")
        event["event_score"] = float((_support(vl) * _support(vr)) ** 0.5)
        a, mass, ref_mass, junction, jumps = _fit(seq, qual, parents, vl, vr)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        details["reason"] = str(exc)
        return event
    coords = np.arange(a, a + len(mass))
    known = set(_losses(losses, len(seq)))
    details["inferred_deletions"] = [dict(join=j, length=n) for j, n in jumps]
    hidden = np.zeros_like(mass)
    for join, length in known.union(jumps):
        radius = min(12.0, max(2.0, length / 2))
        proximity = np.exp(-0.5 * ((coords - join) / radius) ** 2)
        hidden = np.maximum(hidden, proximity)
    visible = float(np.clip(1 - mass @ hidden, 0, 1))
    event["visible_score"] = visible
    details["mass"] = [[int(x), float(p)] for x, p in zip(coords, mass) if p > 0]
    if visible < 0.5:
        details["reason"] = "deletion_obscures_crossing"
        return event
    point = int(mass.argmax())
    for level, key in ((0.90, "ranges90"), (0.95, "ranges95")):
        details[key] = [[a + x, a + y] for x, y in _hpd(mass, level)]
    support = np.zeros_like(junction)
    for x, y in _hpd(ref_mass, 0.95):
        support[x:y + 1] = True
    j, i = np.any(support & junction), np.any(support & ~junction)
    details["classification"] = "both" if j and i else ("only_junction" if j else "only_interior")
    details["reason"] = "localized"
    event.update(point=a + point, ranges=details["ranges95"],
                 local_score=float(np.clip(mass[max(0, point - 5):point + 6].sum(), 0, 1)),
                 junction_score=float(np.clip(ref_mass[junction].sum(), 0, 1)))
    return event


def refine_read(read, parents, history, row, losses=None):
    """Build a sidecar record from chain diagnostics without consulting a teacher."""
    diag = history.get("diagnostics") or {}
    evidence = diag.get("evidence") or {}
    qc = diag.get("qc") or {}
    seq, qual = read.sequence, read.quality
    supplied = list(losses or ()) + list(diag.get("losses") or ())
    known = set(_losses(supplied, len(seq)))
    state = {"detected": "D", "not_detected": "N"}.get(row.get("switch_detection"), "U")
    result = dict(id=read.read_id, state=state, strand=None, events=[], read_score=0.0,
                  deletions=[dict(join=j, length=n) for j, n in sorted(known)])
    window = diag.get("inference_window") or evidence.get("inference_window") or qc
    if qc.get("route") == "excluded":
        result["state"] = "U"
    if window.get("strand") not in ("+", "-"):
        if state == "D":
            result["state"] = "U"
        return result
    strand = window["strand"]
    lo, hi = window.get("lo"), window.get("hi")
    if type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= len(seq):
        result["state"] = "U" if state == "D" else result["state"]
        return result
    result["strand"] = strand
    if result["state"] != "D":
        return result
    if strand == "-":
        seq, qual = revcomp(seq), qual[::-1]
    votes = evidence.get("votes") or []
    if any(type(v.get("lo")) is not int or type(v.get("hi")) is not int
           or not lo <= v["lo"] < v["hi"] <= hi for v in votes):
        result["state"] = "U"
        return result
    for vl, vr in zip(votes, votes[1:]):
        if vl["parent"] == vr["parent"]:
            continue
        event = refine(seq, qual, parents, vl, vr, result["deletions"])
        result["events"].append(event)
        known.update(_losses(event["details"]["inferred_deletions"], len(seq)))
    if not result["events"]:
        result["state"] = "U"
    result["deletions"] = [dict(join=j, length=n) for j, n in sorted(known)]
    result["read_score"] = max((e["event_score"] for e in result["events"]), default=0.0)
    return result
