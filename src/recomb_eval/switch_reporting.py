"""Reporting on the frozen structural path, in full oriented-read interbases."""

from bisect import bisect_right

from .structure import _Fit, _closed_ranges, _core_cut_sites

READ_BINS = ("detected", "not_detected", "insufficient_evidence")
LOCATION_BINS = ("junction_only", "interior_only", "junction_or_interior", "insufficient_evidence")


def detection(call, teacher_positive):
    if (call.label in {"recombination_only", "deletion_recombination"}
            and len(call.parents) >= 2 and len(call.switch_slots) == len(call.parents) - 1
            and all(a != b for a, b in zip(call.parents, call.parents[1:]))):
        return "detected", "ordered_structure_" + call.reason
    if call.label in {"intact", "deletion_only"}:
        if teacher_positive:
            return "insufficient_evidence", "teacher_switch_vs_structural_single"
        return "not_detected", "structural_single_parent"
    return "insufficient_evidence", "structure_" + call.reason


def native_location(parent, cut):
    edges = [a for a, _ in parent.split_coords]
    i = bisect_right(edges, cut) - 1
    if not 0 < cut < len(parent.full_seq) or parent.full_seq[cut-1:cut+1].strip(b"ACGT"):
        return None
    return ("junction" if cut == edges[i] else "interior", i)


def equivalent_offsets(left, x, right, y):
    lo = hi = 0
    while x + lo > 0 and y + lo > 0 and left[x+lo-1] == right[y+lo-1]:
        lo -= 1
    while x + hi < len(left) and y + hi < len(right) and left[x+hi] == right[y+hi]:
        hi += 1
    return lo, hi


def _arm_ends(query, donor, edits, loss):
    """Native ends compatible with this anchored arm and the whole-read budget."""
    n = len(query)
    if loss:
        # Refined loss minimizers are available only for an exact retained fit.
        end = n + loss
        if edits or end > len(donor):
            return {}
        target = donor[:end]
        common = next((i for i in range(n) if query[i] != target[i]), n)
        return {end: 0} if query[common:] == target[common+loss:] else {}
    from edlib import align

    ends = {}
    for end in range(max(0, n-edits), min(len(donor), n+edits) + 1):
        cost = align(query, donor[:end], k=edits)["editDistance"]
        if cost >= 0:
            ends[end] = cost
    return ends


def fixed_nominal_seam(core, left, right, call, event):
    """Can the nominal model distinguish its native edge and project it uniquely?"""
    from edlib import align

    slot = event.candidate_before_slot
    if (event.observed_reason != "absent_or_repeated_read_context" or slot is None
            or call.switch_slots != (slot,) or not 2 <= slot <= min(len(left.fragments), len(right.fragments))):
        return False
    x, y = left.split_coords[slot-1][0], right.split_coords[slot-1][0]
    a, b = left.full_seq[x-1:x+1], right.full_seq[y-1:y+1]
    if len(a) != 2 or len(b) != 2 or (a+b).strip(b"ACGT") or any(i == j for i, j in zip(a, b)):
        return False
    template = left.full_seq[:x] + right.full_seq[y:]
    fit = _Fit(call.residual_edits, call.residual_edits, None, "")
    sites = _core_cut_sites(align, core, template, fit, {x}, (0, len(template)))
    if len(sites) != 1:
        return False
    q = sites.pop()
    return 0 < q < len(core) and not core[q-1:q+1].strip(b"ACGT")


def typed_ranges(sites):
    groups = {"junction": [], "interior": []}
    for position, left, right in sites:
        if left is None or left != right:
            return (), ()
        groups[left[0]].append(position)
    return _closed_ranges(groups["junction"]), _closed_ranges(groups["interior"])


def split_candidate_types(core, ranges, offset, left, right, edits, loss):
    """Check both native endpoints for every supported read cut, including tied fits."""
    if edits is None or loss is None or (loss and edits):
        return (), ()
    sites = []
    for lo, hi in ranges:
        for q in range(lo-offset, hi-offset+1):
            if not 0 < q < len(core) or core[q-1:q+1].strip(b"ACGT"):
                return (), ()
            pairs = set()
            allocations = ((loss, 0), (0, loss)) if loss else ((0, 0),)
            for left_loss, right_loss in allocations:
                a = _arm_ends(core[:q], left.full_seq, edits, left_loss)
                b = _arm_ends(core[q:][::-1], right.full_seq[::-1], edits, right_loss)
                pairs.update((x, len(right.full_seq)-tail) for x, u in a.items()
                             for tail, v in b.items() if u + v == edits)
            if len(pairs) != 1:
                return (), ()
            x, y = pairs.pop()
            sites.append((q + offset, native_location(left, x), native_location(right, y)))
    return typed_ranges(sites)


def summary_rows(read_counts, event_counts):
    for unit, bins, counts in (("read", READ_BINS, read_counts),
                               ("event", LOCATION_BINS, event_counts)):
        for label in bins:
            yield unit, label, counts[label], sum(counts.values())
