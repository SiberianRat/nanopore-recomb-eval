"""Read-only evidence for blocks of differences on a terminal arm."""

import re

import edlib

from .bp_terminal import _mapping


def _edits(template, major):
    cigar = edlib.align(template, major, mode="NW", task="path")["cigar"]
    t = m = 0
    blocks = []
    for count, op in re.findall(r"(\d+)([=XID])", cigar or ""):
        size = int(count)
        nt = t + (size if op != "D" else 0)
        nm = m + (size if op != "I" else 0)
        if op != "=":
            if blocks and t - blocks[-1][1] < 3:
                blocks[-1][1:4:2] = [nt, nm]
                blocks[-1][4].add(op)
            else:
                blocks.append([t, nt, m, nm, {op}])
        t, m = nt, nm
    return blocks


def _anchor(maps, t, m, step, available):
    for shift in range(min(5, available - 3) + 1):
        starts = (t + step * shift,) * 2 + (m + step * shift,) * 2
        windows = [list(mapping[i:i + 3]) for mapping, i in zip(maps, starts)]
        first = windows[0]
        if len(first) == 3 and first[0] is not None:
            if first == list(range(first[0], first[0] + 3)) and all(
                window == first for window in windows[1:]
            ):
                return starts[0], starts[2], first[0]
    return None


def native_markers(seq, qual, template, major, end, cut):
    """Compare short-arm bases at equal distances from the same outer end."""
    if end not in ("5p", "3p") or not 0 <= cut <= len(template):
        raise ValueError("Invalid terminal arm or template cut")
    positions, against = [], []
    if len(seq) != len(qual):
        return dict(positions=positions, against=against, strong=False)
    forward = _mapping(template, seq, reverse=False)
    backward = _mapping(template, seq, reverse=True)
    if end == "5p":
        indices = range(min(cut, len(major)))
        offset = 0
    else:
        indices = range(max(cut, len(template) - len(major)), len(template))
        offset = len(major) - len(template)
    for i in indices:
        alt, ref = template[i], major[i + offset]
        if alt == ref or alt not in b"ACGT" or ref not in b"ACGT":
            continue
        pos = forward[i]
        if pos is None or pos != backward[i] or qual[pos] - 33 < 15:
            continue
        if seq[pos] == alt:
            positions.append(pos)
        elif seq[pos] == ref:
            against.append(pos)
    positions.sort()
    against.sort()
    strong = (not against and len(positions) >= 3
              and positions[-1] - positions[0] >= 5
              and any(b - a >= 4 for a, b in zip(positions, positions[1:])))
    return dict(positions=positions, against=against, strong=strong)


def analyze(seq, qual, template, major, end, cut):
    if end not in ("5p", "3p") or not 0 <= cut <= len(template):
        raise ValueError("Invalid terminal arm or template cut")
    result = dict(blocks=[], support=0, contradict=0, low=0, unresolved=0,
                  indel_support=0, independent_support=0)
    edits = _edits(template, major)
    maps = [_mapping(ref, seq, reverse=reverse)
            for ref in (template, major) for reverse in (False, True)]
    forward = _mapping(template, major)
    backward = _mapping(template, major, reverse=True)
    for i, (t, u, m, v, ops) in enumerate(edits):
        inside = t < cut if end == "5p" else u > cut
        if not inside and not t == u == cut:
            continue
        left_room = t - (edits[i - 1][1] if i else 0)
        right_room = (edits[i + 1][0] if i + 1 < len(edits) else len(template)) - u
        left = _anchor(maps, t - 3, m - 3, -1, left_room)
        right = _anchor(maps, u, v, 1, right_room)
        indel = bool(ops & {"I", "D"})
        repeated = indel and (
            forward[max(0, t - 1):u + 1] != backward[max(0, t - 1):u + 1]
            or any(re.search(rb"(.)\1{3}", ref[max(0, a - 3):b + 3])
                   for ref, a, b in ((template, t, u), (major, m, v)))
        )
        block = dict(template_span=[t, u], major_span=[m, v], types=sorted(ops),
                     alt=template[t:u].decode("ascii"), ref=major[m:v].decode("ascii"),
                     repetitive=bool(repeated))
        state, reason = "unresolved", "missing_shared_anchors"
        if left and right:
            a, b, lo = left
            c, d, hi = right
            if (hi >= lo + 3 and seq[lo:lo + 3] == template[a:a + 3] == major[b:b + 3]
                    and seq[hi:hi + 3] == template[c:c + 3] == major[d:d + 3]):
                obs = seq[lo + 3:hi]
                alt = obs == template[a + 3:c]
                ref = obs == major[b + 3:d]
                block.update(read_span=[lo + 3, hi], observed=obs.decode("ascii"))
                reason = "no_unique_allele_match"
                if alt != ref and len(qual) == len(seq):
                    qmin = min(qual[lo:hi + 3]) - 33
                    block["min_q"] = qmin
                    if qmin < 15:
                        state, reason = "low", "low_base_quality"
                    else:
                        state = "support" if alt else "contradict"
                        reason = "exact_alt" if alt else "exact_ref"
        block.update(state=state, reason=reason)
        result["blocks"].append(block)
        result[state] += 1
        if state == "support" and not repeated:
            result["independent_support"] += 1
            result["indel_support"] += int(indel)
    result["native"] = native_markers(seq, qual, template, major, end, cut)
    return result
