"""Refine an existing return chain with donor-local exact markers."""

from functools import lru_cache

from .bp_walk import _block
from .bp_walk_cut import _anchor


@lru_cache(maxsize=64)
def _index(parent):
    positions = {}
    for x in range(len(parent) - 8):
        word = parent[x:x + 9]
        positions[word] = -1 if word in positions else x
    return positions


def _words(seq, qual, start, end):
    hits = []
    for r in range(start, end - 8):
        word = seq[r:r + 9]
        if not word.strip(b"ACGT") and min(qual[r:r + 9]) >= 39:
            hits.append((r, word))
    return hits


def _near(parent, word, x, drift):
    return parent.find(word, max(0, x - drift), max(0, x + drift + 9)) >= 0


def _jump(a, b):
    return b["x"] - a["y"] - (b["start"] - a["end"])


def _terminal(b, words, parent, edge, step):
    rk, xk = ("start", "x") if step == 1 else ("end", "y")
    old = b[xk] - b[rk]
    native = 0 if step == 1 else len(parent) - 9
    index = _index(parent)
    hits = []
    rival = 0
    last = None
    for r, word in words:
        if (last is None or (r - last) * step >= 9) and _near(parent, word, r + old, 10):
            rival += 1
            last = r
        x = index.get(word, -1)
        if x >= 0 and abs((x - native) - (r - edge)) <= 13:
            hits.append((r, x))
    best = None
    for i, (r, x) in enumerate(hits):
        if (r - edge) * step > 90:
            break
        if (x - native) * step > 90 or abs((x - native) - (r - edge)) > 10:
            continue
        points = [(r, x)]
        low = high = x - r
        for s, y in hits[i + 1:]:
            dr = (s - points[-1][0]) * step
            if dr > 45:
                break
            d = y - s
            if (min(dr, (y - points[-1][1]) * step) < 9
                    or max(high, d) - min(low, d) > 3):
                continue
            points.append((s, y))
            low, high = min(low, d), max(high, d)
        if len(points) <= max(1, rival) or (best and len(points) <= best["count"]):
            continue
        candidate = _block(b["donor"], points[::step])
        skip = _jump(candidate, b) if step == 1 else _jump(b, candidate)
        if skip >= 32:
            best = dict(candidate, local_only=True)
    return best


def _extend(b, other, words, refs, step):
    rk, xk = ("end", "y") if step == 1 else ("start", "x")
    ok, ox = ("start", "x") if step == 1 else ("end", "y")
    base = b[xk] - b[rk]
    competing = other[ox] - other[ok]
    rival = refs[other["donor"]].full_seq
    index = _index(refs[b["donor"]].full_seq)
    offset = 9 if step == 1 else 0
    last_r, last_x = b[rk] - offset, b[xk] - offset
    low = high = base
    count = 0
    for r, word in words:
        dr = (r - last_r) * step
        if dr > 45 or _near(rival, word, r + competing, 5):
            break
        x = index.get(word, -1)
        d = x - r
        if (x < 0 or min(dr, (x - last_x) * step) < 9
                or max(high, d) - min(low, d) > 5):
            continue
        last_r, last_x = r, x
        low, high = min(low, d), max(high, d)
        count += 1
    if count >= 2:
        b[rk], b[xk] = last_r + offset, last_x + offset


def refine(walk, seq, qual, lo, hi, blocks):
    """Return copied blocks with locally supported terminal skips and gap edges."""
    out = [b.copy() for b in blocks]
    if (len(out) < 2 or not isinstance(seq, bytes) or not isinstance(qual, bytes)
            or len(seq) != len(qual) or type(lo) is not int or type(hi) is not int
            or not 0 <= lo <= hi <= len(seq) or any(q < 33 or q > 126 for q in qual)):
        return out
    try:
        for b in out:
            _anchor(walk.refs, seq, b)
            if not lo <= b["start"] < b["end"] <= hi:
                return out
        pairs = list(zip(out, out[1:]))
        if any(a["end"] > b["start"] for a, b in pairs):
            return out
        jumps = [_jump(a, b) for a, b in pairs]
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return out
    if min(jumps) > -32:
        return out
    first, last = out[0], out[-1]
    prefix = suffix = None
    if (all(b["donor"] == first["donor"] for b in out)
            and (max(jumps) >= 32 or min(jumps) <= -120)):
        parent = walk.refs[first["donor"]].full_seq
        head = _words(seq, qual, lo, first["start"])
        tail = _words(seq, qual, last["end"], hi)
        prefix = _terminal(first, head, parent, lo, 1)
        suffix = _terminal(last, reversed(tail), parent, hi - 9, -1)
    for a, b in pairs:
        start, end = a["end"], b["start"]
        if end - start <= 110:
            continue
        mid = (start + end) // 2
        old_a = a.copy()
        left = _words(seq, qual, start, mid - 4)
        right = _words(seq, qual, mid + 4, end)
        _extend(a, b, left, walk.refs, 1)
        _extend(b, old_a, reversed(right), walk.refs, -1)
    return ([prefix] if prefix else []) + out + ([suffix] if suffix else [])
