"""Observed flank evidence for individual events in retained joint histories."""

from collections import Counter, defaultdict

from .io_preprocess import revcomp


LOCAL_FIELDS = ("id", "history_id", "history_event", "strand", "left_group", "right_group",
                "left_marker", "right_marker", "oriented_cut", "raw_cut", "oriented_loss_join",
                "raw_loss_join", "kind", "read_cut_role", "position_source", "search_status",
                "status", "local_class")
EXACT = {"exact_native_reconstruction", "exact_local_diagnostic_arms"}


def _marker(seq, starts, k, counts, own, rival, strand):
    for start in starts:
        word = seq[start:start+k]
        if counts[word] != 1 or word not in own or word in rival or word.strip(b"ACGT"):
            continue
        end = start+k
        raw = [start, end] if strand == "+" else [len(seq)-end, len(seq)-start]
        return dict(word=word.decode("ascii"), oriented=[start, end], raw=raw)
    return None


def _clean(seq, q, a, b, left, right, event, k):
    x, y = event.get("native_left"), event.get("native_right")
    if type(x) is not int or type(y) is not int:
        return False
    before, after = min(24, q-a), min(24, b-q)
    return (min(before, after) >= k and before <= x <= len(left) and 0 <= y <= len(right)-after
            and seq[q-before:q] == left[x-before:x]
            and seq[q:q+after] == right[y:y+after])


class LocalPanel:
    def __init__(self, constructs):
        groups = defaultdict(list)
        self.seqs = {}
        for parent in constructs:
            seq = getattr(parent, "full_seq", None)
            if seq is None:
                seq = b"".join(parent.fragments)
            self.seqs[parent.construct_id] = seq
            groups[seq].append(parent.construct_id)
        self.groups = {seq: tuple(sorted(names)) for seq, names in groups.items()}
        self.k = min(9, min(map(len, groups), default=0))
        self.words = {seq: {seq[i:i+self.k] for i in range(len(seq)-self.k+1)}
                      for seq in groups}

    def rows(self, read, result):
        histories = result["hypotheses"]
        strand = result["strand"]
        if (result["switch_detection"] != "detected" or strand not in ("+", "-") or not self.k
                or not any(h.get("events") for h in histories)):
            return []
        raw = read.sequence.upper()
        seq = raw if strand == "+" else revcomp(raw)
        lo, hi = result.get("oriented_core", (0, len(seq)))
        k = self.k
        counts = Counter(seq[i:i+k] for i in range(lo, hi-k+1))
        rows = []
        matches = defaultdict(list)
        for hid, history in enumerate(histories, 1):
            events = history.get("events")
            if history.get("strand", strand) != strand or not events:
                continue
            cuts = [e.get("read_cut") for e in events]
            if any(type(q) is not int or not lo < q < hi for q in cuts):
                continue
            if any(a >= b for a, b in zip(cuts, cuts[1:])):
                continue
            losses = {loss["read_cut"] for loss in history.get("losses", ()) if lo <= loss["read_cut"] <= hi}
            boundaries = sorted({lo, hi, *cuts, *losses})
            neighbors = {q: (a, b) for a, q, b in zip(boundaries, boundaries[1:], boundaries[2:])}
            for index, (event, q) in enumerate(zip(events, cuts), 1):
                a, b = neighbors[q]
                left = self.seqs.get(event.get("left_parent"))
                right = self.seqs.get(event.get("right_parent"))
                lm = rm = None
                if left is not None and right is not None and left != right:
                    lm = _marker(seq, range(q-k, a-1, -1), k, counts,
                                 self.words[left], self.words[right], strand)
                    rm = _marker(seq, range(q, b-k+1), k, counts,
                                 self.words[right], self.words[left], strand)
                role = event.get("read_cut_role", "")
                source = event.get("position_source", "")
                join = q in losses or role == "loss_join_only" or source in {
                    "loss_at_switch", "censored_loss_at_switch"}
                projected = (role == "alignment_projection" and source == "censored_feasible_alignment"
                             and a <= max(lo, q-24) and b >= min(hi, q+24)
                             and lm and rm and lm["oriented"][0] >= q-24 and rm["oriented"][1] <= q+24)
                point = (not join and lm and rm and (projected or (role == "candidate_switch" and source in EXACT))
                         and _clean(seq, q, a, b, left, right, event, k))
                raw_q = q if strand == "+" else len(seq)-q
                row = dict(id=read.read_id, history_id=hid, history_event=index, strand=strand,
                           left_group=self.groups.get(left, ()), right_group=self.groups.get(right, ()),
                           left_marker=lm, right_marker=rm, oriented_cut=q if point else None,
                           raw_cut=raw_q if point else None, oriented_loss_join=q if join else None,
                           raw_loss_join=raw_q if join else None, kind=event.get("kind", "unknown"),
                           read_cut_role=role, position_source=source, search_status=result["search_status"],
                           status="loss_unlocalized" if join else "candidate_only" if point else "incomplete",
                           local_class="insufficient_evidence")
                rows.append(row)
                if lm and rm:
                    key = (left, right, lm["oriented"][0], rm["oriented"][0])
                    matches[key].append(row)
        if result["search_status"] == "complete":
            for group in matches.values():
                if (len(group) != len(histories) or len({r["history_id"] for r in group}) != len(histories)
                        or any(r["status"] != "candidate_only" or r["position_source"] not in EXACT for r in group)):
                    continue
                kinds = frozenset(r["kind"] for r in group)
                classes = {frozenset(["junction"]): "junction_only", frozenset(["interior"]): "interior_only",
                           frozenset(["junction", "interior"]): "junction_or_interior"}
                for row in group:
                    row["status"] = "consistent"
                    row["local_class"] = classes.get(kinds, "insufficient_evidence")
        return rows
