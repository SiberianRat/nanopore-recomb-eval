"""Run the single-sample analysis and report stages in checkpoint order."""

import argparse
import subprocess
import sys
from pathlib import Path


MODEL_FILES = ("final-adaptive.json", "focused.json", "locked.json", "conditional.json")


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def commands(args):
    """Build subprocess argument vectors without reading inputs or creating output."""
    out = args.out
    models = args.models
    base = out / "base"
    summary = base / "pipeline_summary.json"
    raw = ["--manifest", args.manifest, "--fastq", args.fastq]
    common = [*raw, "--calls", base / "calls.jsonl.gz"]
    job = [*common, "--workers", args.workers]
    joint = ["--summary", summary, "--joint", out / "final.gz", "--targets", args.targets]

    def stage(module, *arguments):
        return [sys.executable, "-m", f"recomb_eval.{module}", *map(str, arguments)]

    plan = [
        stage("bp_pipeline_v3", *raw, "--out-dir", base, "--no-cluster",
              "--self-calibrate", "--workers", args.workers, "--chunk-size", 500),
        stage("bp_evidence_cli", *job, "--structure-only", "--path-review", "adaptive",
              "--out-dir", out / "review"),
        stage("bp_local_donor", "score", *job, "--reports", out / "review/reports.jsonl.gz",
              "--base-model", models / "final-adaptive.json", "--out", out / "scores.gz"),
        stage("bp_error_compete", *job, "--scores", out / "scores.gz",
              "--model", models / "focused.json", "--out", out / "final.gz"),
        stage("synthesis_report", "sample", *job, *joint, "--name", args.name,
              "--batch", args.batch, "--out", out / "previous"),
        stage("bp_structure_review", *job, *joint, "--out", out / "structure"),
        stage("bp_short_review", *job, "--summary", summary, "--prior",
              out / "structure/reads.jsonl.gz", "--out", out / "short", "--stage", 3),
        stage("bp_tiny", *job, "--prior", out / "short/reads.jsonl.gz",
              "--out", out / "tiny", "--stage", 2),
        stage("bp_qarm", *common, "--prior", out / "tiny/reads.jsonl.gz",
              "--out", out / "features.gz"),
        stage("bp_qconditional", "predict", "--features", out / "features.gz",
              "--model", models / "locked.json", "--conditional", models / "conditional.json",
              "--out", out / "conditional.gz"),
        stage("bp_fragment_parent", *job, "--prior", out / "conditional.gz",
              "--out", out / "fragments.gz"),
        stage("bp_fragment_reconcile", *common, "--prior", out / "fragments.gz",
              "--out", out / "reviewed.gz"),
        stage("cohort_report", "sample", *common, "--previous", out / "previous",
              "--reviewed", out / "reviewed.gz", "--conditional", out / "conditional.gz",
              "--out", out / "sample"),
    ]
    if not args.collect_only:
        plan.append(stage("cohort_report", "render", "--min-reads", args.min_reads,
                          "--out", out / "report", out / "sample/summary.json"))
    return plan


def _check_dependencies(collect_only):
    import Bio  # noqa: F401
    import edlib  # noqa: F401
    import numpy  # noqa: F401

    if not collect_only:
        import pypdf  # noqa: F401
        import xlsxwriter  # noqa: F401

        from .report_plots import _font

        _font()


def main(argv=None):
    parser = argparse.ArgumentParser(description="从原始读段生成单样本分析报告")
    parser.add_argument("--manifest", required=True, type=Path, help="设计清单")
    parser.add_argument("--fastq", required=True, type=Path, help="读段文件或目录")
    parser.add_argument("--targets", required=True, type=Path, help="目标构建体标识列表")
    parser.add_argument("--name", required=True, help="样本名称")
    parser.add_argument("--batch", required=True, help="批次名称")
    parser.add_argument("--out", required=True, type=Path, help="新输出目录")
    parser.add_argument("--workers", type=_positive, default=1, help="并行工作进程数")
    parser.add_argument("--min-reads", type=_positive, default=1, help="判定目标检出所需的最少兼容读段数")
    parser.add_argument("--models", type=Path, default=Path(__file__).with_name("models060"),
                        help="包含四个模型文件的目录")
    parser.add_argument("--collect-only", action="store_true", help="汇总至样本结果后结束")
    args = parser.parse_args(argv)

    if args.out.exists() or args.out.is_symlink():
        parser.error(f"输出路径已存在：{args.out}")
    for path in (args.manifest, args.targets, *(args.models / name for name in MODEL_FILES)):
        if not path.is_file():
            parser.error(f"缺少文件：{path}")
    if not (args.fastq.is_file() or args.fastq.is_dir()):
        parser.error(f"找不到读段文件或目录：{args.fastq}")
    try:
        _check_dependencies(args.collect_only)
    except (ImportError, RuntimeError, OSError) as exc:
        parser.error(f"运行环境检查失败：{exc}")

    plan = commands(args)
    try:
        args.out.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(f"无法新建输出目录：{exc}")
    for command in plan:
        subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
