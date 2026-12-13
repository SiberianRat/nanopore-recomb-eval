"""Diagnostic cut brackets from adjacent donor votes in an oriented read."""

from collections.abc import Mapping
from difflib import SequenceMatcher

from .io_preprocess import revcomp


_K = 9
_ARM_SLOP = 4
_MAX_REVIEW_WIDTH = 100
_KEYS = {"slot", "parent", "lo", "hi", "d", "second"}


def _raw(a, b, n, strand):
    return [a, b] if strand == "+" else [n - b, n - a]


def _arm(seq, strand, vote, ref, rival, left):
    a, b = vote["lo"], vote["hi"]
    slot = vote["slot"]
    start, stop = ref.split_coords[slot - 1]
    hits = []
    for p in range(start, stop - _K + 1):
        word = ref.full_seq[p:p + _K]
        if any(base not in b"ACGT" for base in word) or word in rival.full_seq:
            continue
        if ref.full_seq.find(word) != p or ref.full_seq.find(word, p + 1) >= 0:
            continue
        q = seq.find(word)
        if q < a or q + _K > b or seq.find(word, q + 1) >= 0:
            continue
        hits.append((p, q))

    # Include the edges so clipped slots and net losses also trigger uncertainty.
    points = [(start, a), *hits, (stop, b)]
    steps = [(v - u, y - x) for (u, x), (v, y) in zip(points, points[1:])]
    deletion = any(dq < dp for dp, dq in steps)
    inconsistent = any(
        dq <= 0 or (min(dp, dq) < _K and dp != dq)
        for dp, dq in steps[1:-1]
    )
    reason = "supported"
    if not hits:
        reason = "no_unique_diagnostic_marker"
    elif inconsistent:
        reason = "inconsistent_marker_order_or_spacing"
    elif deletion:
        reason = "deletion_or_clipping"
    elif hits[-1][1] - hits[0][1] < _K:
        reason = "no_disjoint_corroborating_marker"

    marker = {
        "slot": slot, "count": len(hits), "reason": reason,
        "reference": None, "oriented": None, "raw": None,
        "deletion_uncertain": deletion,
    }
    if hits:
        p, q = hits[-1 if left else 0]
        marker["reference"] = [p, p + _K]
        marker["oriented"] = [q, q + _K]
        marker["raw"] = _raw(q, q + _K, len(seq), strand)
    drift = None if inconsistent else sum(abs(dp - dq) for dp, dq in steps)
    return marker, hits, drift


def _separated(a, b):
    return b[0] - a[0] >= _K and b[1] - a[1] >= _K


def _supported_arm(seq, strand, votes, i, direction, ref, rival, evidence):
    _, hits, drift = evidence
    if not hits or drift is None or drift > _ARM_SLOP:
        return False
    if _separated(hits[0], hits[-1]):
        return True

    j = i + direction
    if not 0 <= j < len(votes):
        return False
    vote, other = votes[i], votes[j]
    if other["parent"] != vote["parent"] or other["slot"] != vote["slot"] + direction:
        return False
    earlier, later = (other, vote) if direction < 0 else (vote, other)
    if ref.split_coords[earlier["slot"] - 1][1] != ref.split_coords[later["slot"] - 1][0]:
        return False
    if abs(later["lo"] - earlier["hi"]) > _ARM_SLOP:
        return False
    _, extra, extra_drift = _arm(seq, strand, other, ref, rival, direction < 0)
    if not extra or extra_drift is None:
        return False
    a, b = (extra[-1], hits[0]) if direction < 0 else (hits[-1], extra[0])
    seam_drift = abs((b[0] - a[0]) - (b[1] - a[1]))
    return _separated(a, b) and drift + extra_drift + seam_drift <= _ARM_SLOP


def _retained(seq, a, b, ref, slot):
    """Require a unique observed seed and a bounded edit script across the entire gap."""
    if not (0 < b - a <= _MAX_REVIEW_WIDTH and slot <= len(ref.fragments)):
        return False
    frag = ref.fragments[slot - 1]
    if not isinstance(frag, bytes) or len(frag) < _K:
        return False
    slack = min(_ARM_SLOP, len(frag) // 6)
    if abs(len(frag) - (b - a)) > slack:
        return False
    observed = seq[a:b]
    i = j = errors = 0
    anchored = False
    for p, q, n in SequenceMatcher(None, frag, observed, autojunk=False).get_matching_blocks():
        errors += max(p - i, q - j)
        if errors > slack:
            return False
        if not anchored:
            for t in range(n - _K + 1):
                word = frag[p + t:p + t + _K]
                if any(base not in b"ACGT" for base in word):
                    continue
                pos = ref.full_seq.find(word)
                if pos < 0 or ref.full_seq.find(word, pos + 1) >= 0:
                    continue
                at = a + q + t
                if seq.find(word) == at and seq.find(word, at + 1) < 0:
                    anchored = True
                    break
        i, j = p + n, q + n
    return anchored


def _review(seq, strand, lo, hi, votes, i, lref, rref, left, right):
    vl, vr = votes[i], votes[i + 1]
    step = vr["slot"] - vl["slot"]
    if step not in (1, 2):
        return [], "multiple_unobserved_slots"
    for ref in (lref, rref):
        coords = ref.split_coords[vl["slot"] - 1:vr["slot"]]
        if len(coords) != step + 1 or any(x[1] != y[0] for x, y in zip(coords, coords[1:])):
            return [], "discontinuous_reference_slots"
    if step == 2:
        if not any(_retained(seq, vl["hi"], vr["lo"], ref, vl["slot"] + 1) for ref in (lref, rref)):
            return [], "unverified_skipped_slot"
    elif abs(vr["lo"] - vl["hi"]) > _ARM_SLOP:
        return [], "unexplained_vote_spacing"
    if not _supported_arm(seq, strand, votes, i, -1, lref, rref, left):
        return [], "unsupported_left_arm"
    if not _supported_arm(seq, strand, votes, i + 1, 1, rref, lref, right):
        return [], "unsupported_right_arm"
    lp, a = left[1][-1]
    rp, b = right[1][0]
    if a + _K > b:
        return [], "opposing_markers_overlap_or_cross"
    ltail = lref.split_coords[vl["slot"] - 1][1] - lp
    rhead = rp - rref.split_coords[vr["slot"] - 1][0]
    missing = max(0, ltail - (vl["hi"] - a)) + max(0, rhead - (b - vr["lo"]))
    if missing > _ARM_SLOP:
        return [], "loss_at_facing_vote_edges"
    padding = max(1, left[2], right[2])
    if any(isinstance(v["d"], (int, float)) and v["d"] >= 3 for v in (vl, vr)):
        padding += 3
    x, y = max(lo, a - padding), min(hi, b + _K + padding)
    if y - x > _MAX_REVIEW_WIDTH:
        return [], "review_width_exceeded"
    for pos in range(a + _K, b - _K + 1):
        word = seq[pos:pos + _K]
        for source in (seq, lref.full_seq, rref.full_seq):
            first = source.find(word)
            if first >= 0 and source.find(word, first + 1) >= 0:
                return [], "repeated_intervening_sequence"
    reason = "coarse_search_retained_like_unvoted_slot" if step == 2 else "coarse_marker_search"
    return [[x, y]], reason


def candidates(read, strand, lo, hi, parents, votes):
    """Return diagnostic transitions. Marker spans are half-open, cut ranges closed."""
    seq = getattr(read, "sequence", None)
    qual = getattr(read, "quality", None)
    if not isinstance(seq, bytes) or not isinstance(qual, bytes) or len(qual) != len(seq):
        return []
    if strand not in ("+", "-") or type(lo) is not int or type(hi) is not int:
        return []
    if not (0 <= lo < hi <= len(seq)) or not isinstance(parents, Mapping):
        return []
    if not isinstance(votes, (list, tuple)):
        return []
    prev_slot, prev_lo, prev_hi = 0, lo, lo
    for v in votes:
        if not isinstance(v, Mapping) or v.keys() != _KEYS:
            return []
        slot, name, a, b = v["slot"], v["parent"], v["lo"], v["hi"]
        if any(type(i) is not int for i in (slot, a, b)):
            return []
        if slot <= prev_slot or a < prev_lo or b < prev_hi or not (lo <= a < b <= hi):
            return []
        if not isinstance(name, str) or name not in parents:
            return []
        ref = parents[name]
        try:
            frag = ref.fragments[slot - 1]
            start, stop = ref.split_coords[slot - 1]
            if not isinstance(ref.full_seq, bytes) or not isinstance(frag, bytes):
                return []
            if type(start) is not int or type(stop) is not int:
                return []
            if not (0 <= start < stop <= len(ref.full_seq)) or ref.full_seq[start:stop] != frag:
                return []
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return []
        prev_slot, prev_lo, prev_hi = slot, a, b

    oriented = seq if strand == "+" else revcomp(seq)
    result = []
    for i, (vl, vr) in enumerate(zip(votes, votes[1:])):
        lname, rname = vl["parent"], vr["parent"]
        if lname == rname:
            continue
        lref, rref = parents[lname], parents[rname]
        left_arm = _arm(oriented, strand, vl, lref, rref, True)
        right_arm = _arm(oriented, strand, vr, rref, lref, False)
        review, review_reason = _review(
            oriented, strand, lo, hi, votes, i, lref, rref, left_arm, right_arm
        )
        left, right = left_arm[0], right_arm[0]
        skipped = vr["slot"] != vl["slot"] + 1
        deletion = left["deletion_uncertain"] or right["deletion_uncertain"]
        cuts = []
        if skipped:
            reason = "unobserved_slots"
        elif deletion:
            reason = "deletion_or_clipping"
        elif left["reason"] != "supported" or right["reason"] != "supported":
            reason = "insufficient_ordered_markers"
        else:
            x, y = left["oriented"][1], right["oriented"][0]
            if x <= y:
                cuts = [[x, y]]
                reason = "diagnostic_marker_bracket"
            else:
                reason = "opposing_markers_overlap_or_cross"
        result.append({
            "index": len(result) + 1, "left_parent": lname, "right_parent": rname,
            "position_strand": strand,
            "candidate_read_cut_ranges": cuts,
            "raw_cut_ranges": [_raw(x, y, len(seq), strand) for x, y in cuts],
            "review_cut_ranges": review,
            "raw_review_cut_ranges": [_raw(x, y, len(seq), strand) for x, y in review],
            "review_reason": review_reason,
            "reason": reason,
            "markers": {"left": left, "right": right},
            "gap": skipped or deletion,
        })
    return result
