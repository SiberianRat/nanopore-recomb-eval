import unittest
from collections import Counter

from scripts.bp_benchmark import align, assess, deletion_metrics, summarize


class Audit:
    def __init__(self):
        self.rows = []

    def row(self, name, values):
        self.rows.append(values)


def truth_event(cut, hidden=False):
    return dict(left="A", right="B", cut=cut, hidden=hidden, generating_type="J",
                equivalent_oriented=[[cut, cut]])


def truth(*events):
    return dict(id="r", error="low", loss="none", strand="+", events=events)


def prediction(*events, strand="+"):
    return dict(state="D", strand=strand, events=events)


def event(point, rr):
    return dict(left="A", right="B", point=point, ranges=rr)


class BenchmarkTest(unittest.TestCase):
    def test_repeated_pair_and_abstention(self):
        t = truth(truth_event(4, True), truth_event(20))
        p = event(20, [[20, 20]])
        c, _ = assess(t, prediction(p), "local", Audit(), None)
        self.assertEqual((c["hidden_issued"], c["true_hits"]), (1, 0))
        c, _ = assess(t, prediction(event(None, []), p), "local", Audit(), None)
        self.assertEqual((c["issued"], c["true_hits"], c["visible"]), (1, 1, 1))
        self.assertEqual(align("XB", "BB", lambda a, b: 0 if a == b else None), ((1, 0),))

    def test_order_tie_skips_truth(self):
        t = truth(truth_event(3), dict(truth_event(9), left="B", right="A"))
        reverse = dict(event(9, [[9, 9]]), left="B", right="A")
        p = prediction(reverse, event(3, [[3, 3]]))
        audit = Audit()
        assess(t, p, "joint", audit, None)
        matched = [(r["truth_index"], r["prediction_index"]) for r in audit.rows if r["matched"]]
        self.assertEqual(matched, [(1, 0)])

    def test_disjoint_equivalence(self):
        e = truth_event(5)
        e["equivalent_oriented"] = [[5, 6], [12, 13]]
        p = event(3, [[12, 13], [2, 3], [1, 2]])
        c, widths = assess(truth(e), prediction(p), "joint", Audit(), None)
        self.assertEqual(widths, [5])
        self.assertEqual((c["true_hits"], c["equal_hits"], c["within5"]), (0, 1, 1))

    def test_wrong_strand_calibration_and_deletions(self):
        t = truth(truth_event(7))
        p = event(7, [[7, 7]])
        p["cut_sets_90"] = p["ranges"]
        labels = {}
        c, _ = assess(t, prediction(p, strand="-"), "cal90", Audit(),
                      lambda key, _, y: labels.update({key: y}))
        self.assertEqual((c["issued"], c["matched_visible_issued"], c["within5"]), (1, 0, 0))
        self.assertIs(labels["p_event"], False)
        self.assertIs(labels["p_joint5"], False)
        self.assertIsNone(labels["p_within5"])
        t.update(joins=[7, 9], deletions=[[1, 3], [8, 14]])
        rec = dict(strand="-", deletions=[dict(point=9, length=5)])
        self.assertEqual(deletion_metrics(t, rec)["join_hits"], 0)
        rec["strand"] = "+"
        c = deletion_metrics(t, rec)
        self.assertEqual((c["join_hits"], c["length_signed_sum"]), (1, -1))

    def test_template_endpoints_without_join(self):
        t = truth()
        t.update(joins=[3, 5, 8], deletions=[[10, 14], [16, 20], [40, 50]])
        rec = dict(strand="+", deletions=[
            dict(template_lo=13, template_hi=17), dict(template_lo=6, template_hi=10),
            dict(template_lo=40, template_hi=60), dict(template_lo=33, template_hi=50),
            dict(template_lo=40, template_hi=50, strand="-")])
        c = deletion_metrics(t, rec)
        self.assertEqual((c["join_hits"], c["template_endpoint_hits"], c["truth_deletions"]), (0, 2, 3))
        del rec["deletions"][1]
        self.assertEqual(deletion_metrics(t, rec)["template_endpoint_hits"], 1)

    def test_pooled_counts_without_intervals(self):
        audit = Audit()
        counts = Counter(D=1, U=1)
        det = {(noise, "all", "chain"): counts for noise in ("clean", "pooled")}
        summarize(audit, det, {}, {})
        clean, pooled = audit.rows
        self.assertIsNotNone(clean["D_lo95"])
        self.assertEqual((pooled["n"], pooled["D_rate"]), (2, 0.5))
        for state in "DNU":
            self.assertIsNone(pooled[state + "_lo95"])
            self.assertIsNone(pooled[state + "_hi95"])


if __name__ == "__main__":
    unittest.main()
