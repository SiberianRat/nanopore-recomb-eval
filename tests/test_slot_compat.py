from recomb_eval.likelihood_hmm import slot_aligner


def test_slot_aligner_preserves_asymmetric_end_gap_scores():
    aligner = slot_aligner()
    assert aligner.score("ACGT", "TTACGTGG") == 8
    assert aligner.score("ACGT", "ACG") == 1
    assert aligner.score("ACG", "ACGT") == 6
