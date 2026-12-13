import copy
import itertools
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from recomb_eval import qc_profile as profile


def _align(query, target, *, mode, task):
    assert mode == "NW" and len(query) == len(target)
    ops = ["=" if a == b else "X" for a, b in zip(query, target)]
    result = {"editDistance": ops.count("X")}
    if task == "path":
        result["cigar"] = "".join(f"{len(list(run))}{op}" for op, run in itertools.groupby(ops))
    return result


class QCProfileTests(unittest.TestCase):
    def test_phred_without_controls(self):
        raw = profile.error_probs(b"ACGN", b"!+I~", profile.load_profile(None))
        np.testing.assert_allclose(raw, [0.75, 0.1, 1e-4, 1e-6])
        self.assertEqual(raw.dtype.kind, "f")
        for seq, qual in [(b"A", None), (b"", b""), (b"A", b"II"), (b"N", b" "), (b"T", b"\x7f")]:
            with self.subTest(seq=seq, qual=qual), self.assertRaises(ValueError):
                profile.error_probs(seq, qual)

    def test_cigar_query_errors_and_reference_deletions(self):
        bad, ins, dels = profile._events("1=1I1X1D1=", b"AATA", b"ACCA")
        self.assertEqual(bad.tolist(), [False, True, True, False])
        self.assertEqual(ins.tolist(), [False, True, False, False])
        self.assertEqual(dels.tolist(), [0, 1])

    def test_control_cli_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", edlib=SimpleNamespace(align=_align)):
            root = Path(tmp)
            design = root / "design.fa"
            design.write_text(">private_parent\nAAAAAAAAAAAAAAAACCCC\n", encoding="ascii")
            controls = root / "reads.fastq"
            # Reverse strand with a single erroneous singleton at the first oriented base.
            controls.write_bytes(b"@private_id\nGGGG" + b"T" * 15 + b"C\n+\n" + b"I" * 19 + b"5\n")
            labels = root / "labels.tsv"
            labels.write_text("id\tparent\nprivate_id\tprivate_parent\n", encoding="ascii")
            out = root / "out.json"
            argv = ["--controls", str(controls), "--design", str(design), "--out", str(out), "--labels", str(labels)]
            profile.main(argv)
            p = profile.load_profile(out)
            self.assertEqual((p["reads_used"], p["query_bases"], p["substitutions"]), (1, 20, 1))
            self.assertEqual(p["insertions_by_context"], [0, 0])
            self.assertLess(p["brier_after"], p["brier_before"])
            self.assertGreater(profile.error_probs(b"GAA", b"555", p)[0], p["probabilities"][1][20])
            self.assertNotIn("private_", out.read_text(encoding="utf-8"))
            original = out.read_bytes()
            with self.assertRaises(SystemExit):
                profile.main(argv)
            self.assertEqual(out.read_bytes(), original)
            for invalid in (None, True, float("nan"), float("inf"), -1.0, 0.751):
                damaged = copy.deepcopy(p)
                damaged["probabilities"][0][20] = invalid
                out.write_text(json.dumps(damaged), encoding="utf-8")
                with self.assertRaises(ValueError):
                    profile.load_profile(str(out))
            out.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                profile.load_profile(out)

    def test_nearest_parent_and_label_consistency(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", edlib=SimpleNamespace(align=_align)):
            root = Path(tmp)
            design = root / "design.fa"
            common = "A" * 15
            design.write_text(f">a\n{common}C\n>alias\n{common}C\n>b\n{common}G\n", encoding="ascii")
            controls = root / "control.fastq"
            tie = f"@tie\n{common}T\n+\n{'I' * 16}\n"
            exact = f"@exact\n{common}C\n+\n{'I' * 16}\n"
            controls.write_text(tie + exact, encoding="ascii")
            p = profile.fit_profile(controls, design)
            self.assertEqual((p["reads_seen"], p["reads_used"], p["skipped_ties"]), (2, 1, 1))
            labels = root / "labels.tsv"
            header = "id\tparent\n"
            labels.write_text(header + "tie\tb\nexact\talias\n", encoding="ascii")
            self.assertEqual(profile.fit_profile(controls, design, labels)["reads_used"], 2)
            for rows in ("tie\tb\n", "tie\tb\nexact\tb\n", "tie\tz\n", "tie\ta\ntie\tb\n",
                         "tie\ta\nexact\ta\nextra\ta\n"):
                labels.write_text(header + rows, encoding="ascii")
                with self.assertRaises(ValueError):
                    profile.fit_profile(controls, design, labels)
            controls.write_text(tie, encoding="ascii")
            with self.assertRaises(ValueError):
                profile.fit_profile(controls, design)
