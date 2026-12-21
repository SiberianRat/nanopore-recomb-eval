import unittest

from recomb_eval.bp_evidence_checks import rerank, sensitivity


class EvidenceChecksTest(unittest.TestCase):
    refs = {"P": (b"AAAA", b"CCCC"), "Q": (b"GGGG", b"TTTT")}

    def check_read(self, seq, floor, call="junction", refs=None):
        final = dict(source="cross", parents=["P", "Q"], call=call, possible=[call])
        result = sensitivity(seq, b"5" * len(seq), refs or self.refs, {"best_ed": floor}, final)
        self.assertEqual(final["possible"], [call])
        return result

    def test_noisy_rival(self):
        result = self.check_read(b"CCAATTTT", 2)
        self.assertEqual(result["call"], "ambiguous")
        self.assertTrue(all(c["required_slack"] for c in result["competing_cuts"]))
        self.assertEqual(result["strict_call"], "junction")
        cut = next(c for c in result["competing_cuts"] if c["d"] == 1)
        self.assertEqual((cut["reason"], cut["ed"], cut["required_slack"]),
                         ("junction_plus_snv", 3, True))
        self.assertEqual(set(result["possible"]), {"junction", "junction+variant", "internal"})
        shifted = self.check_read(b"AAAACTTT", 0, "internal")
        self.assertEqual(set(shifted["possible"]), {"internal", "junction+variant"})

    def test_exact_alias(self):
        refs = dict(self.refs, P=(b"AAAA", b"TCCC"))
        result = self.check_read(b"AAAATTTT", 0, refs=refs)
        self.assertEqual(set(result["possible"]), {"internal", "junction"})
        self.assertIn("exact_shared", result["reasons"])
        self.assertEqual(result["strict_call"], "ambiguous")
        self.assertFalse(result["competing_cuts"][0]["required_slack"])

    def test_unknown(self):
        self.assertEqual(self.check_read(b"AAAATTTT", 2, "unknown"),
                         dict(call="unknown", strict_call="unknown", possible=["unknown"],
                              reasons=[], competing_cuts=[]))

    def test_accepted_offset_preserves_previous_model_ambiguity(self):
        from copy import deepcopy

        raw = dict(source="cross", call="ambiguous", possible=["junction", "internal"],
                   parents=["Q", "P"], ranges=[[2, 3]], best_ed=2)
        final = dict(source="cross", call="junction", possible=["junction"],
                     parents=["P", "Q"], ranges=[[4, 4]], offset_status="accepted",
                     offset_evidence={"ed": 0})
        before = deepcopy((raw, final))
        result = sensitivity(b"AAAATTTT", b"I" * 8, self.refs, raw, final)
        self.assertEqual((raw, final), before)
        self.assertEqual(result["previous_model"], {
            "possible": ["junction", "internal"], "parents": ["Q", "P"], "ranges": [[2, 3]],
        })
        self.assertEqual(result["competing_cuts"], [])
        self.assertEqual(result["reasons"], ["model_disagreement"])
        self.assertEqual(result["possible"], ["junction", "internal"])
        self.assertEqual((result["strict_call"], result["call"]), ("ambiguous", "ambiguous"))

    def test_clean_junction(self):
        self.assertEqual(self.check_read(b"AAAATTTT", 0)["call"], "junction")
        self.assertEqual(self.check_read(b"AAAATTTT", 0, "internal")["call"], "ambiguous")

    def test_rerank(self):
        ref = b"ACGT" * 10
        seq = ref[:20] + b"TG" + ref[22:]
        snv = dict(parent="P", sites=[dict(pos=20, alt="T", q=40, log_bf=1)],
                   observations=[[21, "G", 40], [22, "G", 40]])
        variants = [dict(parent_site=20, alt="T", parents=["P"]),
                    dict(parent_site=23, alt="C", parents=["Q"])]
        rows = rerank(seq, b"I" * len(seq), {"P": (ref,)}, {"variant_scores": variants}, snv)
        self.assertEqual(sorted((r["pos"], r["alt"]) for r in rows), [(20, "T"), (21, "G")])
        self.assertGreater(rows[-1]["log_lr"], 0)
        self.assertGreaterEqual(rows[0]["log_lr"], rows[-1]["log_lr"])
