import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from recomb_eval import report_run


@pytest.fixture
def run_args(tmp_path):
    root = tmp_path / "with spaces"
    root.mkdir()
    for name in ("design.tsv", "reads.fastq", "targets.txt", *report_run.MODEL_FILES):
        (root / name).touch()
    return [
        "--manifest", str(root / "design.tsv"), "--fastq", str(root / "reads.fastq"),
        "--targets", str(root / "targets.txt"), "--name", "sample one", "--batch", "batch one",
        "--models", str(root), "--workers", "3", "--min-reads", "7", "--out", str(root / "out"),
    ]


@pytest.mark.parametrize("collect_only", [False, True])
def test_pipeline(monkeypatch, run_args, collect_only):
    out = Path(run_args[-1])
    root = out.parent
    run = Mock()
    check = Mock()
    monkeypatch.setattr(report_run.subprocess, "run", run)
    monkeypatch.setattr(report_run, "_check_dependencies", check)
    assert report_run.main(run_args + (["--collect-only"] if collect_only else [])) == 0
    check.assert_called_once_with(collect_only)
    assert out.is_dir()
    raw = ["--manifest", root / "design.tsv", "--fastq", root / "reads.fastq"]
    common = [*raw, "--calls", out / "base/calls.jsonl.gz"]
    job = [*common, "--workers", "3"]
    summary = out / "base/pipeline_summary.json"
    joint = ["--summary", summary, "--joint", out / "final.gz", "--targets", root / "targets.txt"]
    expected = [
        ("bp_pipeline_v3", *raw, "--out-dir", out / "base", "--no-cluster",
         "--self-calibrate", "--workers", "3", "--chunk-size", "500"),
        ("bp_evidence_cli", *job, "--structure-only", "--path-review", "adaptive",
         "--out-dir", out / "review"),
        ("bp_local_donor", "score", *job, "--reports", out / "review/reports.jsonl.gz",
         "--base-model", root / "final-adaptive.json", "--out", out / "scores.gz"),
        ("bp_error_compete", *job, "--scores", out / "scores.gz", "--model", root / "focused.json",
         "--out", out / "final.gz"),
        ("synthesis_report", "sample", *job, *joint, "--name", "sample one", "--batch",
         "batch one", "--out", out / "previous"),
        ("bp_structure_review", *job, *joint, "--out", out / "structure"),
        ("bp_short_review", *job, "--summary", summary, "--prior", out / "structure/reads.jsonl.gz",
         "--out", out / "short", "--stage", "3"),
        ("bp_tiny", *job, "--prior", out / "short/reads.jsonl.gz", "--out", out / "tiny",
         "--stage", "2"),
        ("bp_qarm", *common, "--prior", out / "tiny/reads.jsonl.gz", "--out", out / "features.gz"),
        ("bp_qconditional", "predict", "--features", out / "features.gz", "--model",
         root / "locked.json", "--conditional", root / "conditional.json", "--out",
         out / "conditional.gz"),
        ("bp_fragment_parent", *job, "--prior", out / "conditional.gz", "--out", out / "fragments.gz"),
        ("bp_fragment_reconcile", *common, "--prior", out / "fragments.gz", "--out", out / "reviewed.gz"),
        ("cohort_report", "sample", *common, "--previous", out / "previous", "--reviewed",
         out / "reviewed.gz", "--conditional", out / "conditional.gz", "--out", out / "sample"),
    ]
    if not collect_only:
        expected.append(("cohort_report", "render", "--min-reads", "7", "--out", out / "report",
                         out / "sample/summary.json"))
    assert run.call_count == len(expected)
    for call, (module, *arguments) in zip(run.call_args_list, expected):
        assert call.args == ([sys.executable, "-m", f"recomb_eval.{module}", *map(str, arguments)],)
        assert call.kwargs == {"check": True}


def test_failure_preserves_checkpoint(monkeypatch, run_args):
    out = Path(run_args[-1])
    checkpoint = out / "base/pipeline_summary.json"
    seen = []

    def simulate(command, *, check):
        assert check
        seen.append(command[2])
        if len(seen) == 1:
            checkpoint.parent.mkdir()
            checkpoint.touch()
            return
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(report_run, "_check_dependencies", lambda _: None)
    monkeypatch.setattr(report_run.subprocess, "run", simulate)
    with pytest.raises(subprocess.CalledProcessError):
        report_run.main(run_args)
    assert seen == ["recomb_eval.bp_pipeline_v3", "recomb_eval.bp_evidence_cli"]
    assert checkpoint.is_file()


@pytest.mark.parametrize("problem", ["existing", "missing_model"])
def test_preflight(run_args, monkeypatch, problem):
    out = Path(run_args[-1])
    if problem == "existing":
        out.mkdir()
    else:
        (out.parent / "conditional.json").unlink()
    monkeypatch.setattr(report_run.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected run"))
    monkeypatch.setattr(report_run, "_check_dependencies", lambda _: None)
    with pytest.raises(SystemExit) as error:
        report_run.main(run_args)
    assert error.value.code == 2
    if problem == "existing":
        assert list(out.iterdir()) == []
    else:
        assert not out.exists()
