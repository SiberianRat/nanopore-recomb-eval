"""Independent local-alignment check of per-read topology against the full catalog."""

import numpy as np
from Bio.Align import PairwiseAligner

try:
    from parasail import matrix_create, profile_create_32, sw_scan_profile_32
except Exception:
    # Some parasail installations raise a plain Exception when the DLL is missing.
    sw_scan_profile_32 = None


FIELDS = (
    "read_id", "main_model_class", "slot_call", "compatible_parent_count",
    "tied_parent_slots", "tied_distinct_fragment_slots",
)
MODEL_CLASSES = ("correct", "chimera", "defect")


class FragmentScorer:
    """Reuse one SIMD query profile per eligible catalog sequence across reads."""

    def __init__(self, slots):
        self.fragments = tuple(dict.fromkeys(f.seq for slot in slots for f in slot))
        self.aligner = PairwiseAligner(
            mode="local", match_score=5, mismatch_score=-4, open_gap_score=-8, extend_gap_score=-4
        )
        self.profiles = {}
        if sw_scan_profile_32 is not None:
            matrix = matrix_create("ACGTN", 5, -4)
            self.profiles = {
                seq: profile_create_32(seq, matrix)
                for seq in self.fragments if not seq.strip(b"ACGTN")
            }

    def scores(self, read):
        profiles = self.profiles if not read.strip(b"ACGTN") else {}
        scores = {}
        for seq in self.fragments:
            if seq in profiles:
                result = sw_scan_profile_32(profiles[seq], read, 8, 4)
                if not result.saturated:
                    scores[seq] = result.score
                    continue
            scores[seq] = self.aligner.score(read, seq)
        return scores


def audit_rows(reads, refs, posteriors):
    slots = refs.slot_unique_fragments
    scorer = FragmentScorer(slots)
    all_parents = set(range(len(refs.constructs)))
    for read, posterior in zip(reads, posteriors, strict=True):
        scores = scorer.scores(read.sequence)
        compatible = all_parents.copy()
        positive = True
        tied_parents = tied_fragments = 0
        for slot in slots:
            best = max(scores[f.seq] for f in slot)
            winners = [f for f in slot if scores[f.seq] == best]
            parents = {i for fragment in winners for i in fragment.member_constructs}
            compatible.intersection_update(parents)
            positive = positive and best > 0
            tied_parents += len(parents) > 1
            tied_fragments += len(winners) > 1

        if not positive or len(compatible) == len(all_parents) > 1:
            call = "uninformative"
        elif compatible:
            call = "compatible"
        else:
            call = "mosaic"
        yield dict(
            read_id=read.read_id,
            main_model_class=MODEL_CLASSES[np.argmax(posterior)],
            slot_call=call,
            compatible_parent_count=len(compatible),
            tied_parent_slots=tied_parents,
            tied_distinct_fragment_slots=tied_fragments,
        )
