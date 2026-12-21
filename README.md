# nanopore-recomb-eval

安装 `python -m pip install ".[structure,report]"` 后，可从单样本原始读段生成报告。输出目录须为新目录。

```sh
recomb-analyze --manifest design.tsv --fastq reads.fastq.gz --targets targets.txt --name "样本一" --batch "批次一" --out analysis
```

报告位于 `analysis/report/`，逐读段结果与各阶段检查点保存在 `analysis/` 下。
输入格式、模型适用范围和多样本用法见[分析与报告指南](docs/report_060.md)。

Version 0.6.0 includes an offline Chinese cohort report. From the source checkout,
install with `pip install ".[report]"` to render collected summaries, or
`pip install ".[structure,report]"` for raw-data structural processing and reporting. Run
`recomb-report render --out new-report sample1/summary.json sample2/summary.json`.
See the [report guide](docs/report_060.md) for sample collection and export formats.

For single-event, length-changing structural analysis, install the structural
dependencies and run the recommended review on oriented core reads.

```sh
pip install -e ".[structure]"
recomb-review --manifest design.tsv --fastq reads.fastq --oriented-core --structure-only --out-dir review
```

See [evidence review](docs/evidence_review.md) for input requirements, cached
predictions and exploratory substitution analysis.

Estimate how often a DNA assembly read follows an intended fragment order, how often it switches parents at each junction, and how much observed sequence error remains after accounting for sequencing noise. Design mode uses a supplied catalog. De novo mode infers parental consensuses from the input pool. The dashboard relates these estimates to all-read target abundance and sampled edit distances.

## Installation

From this checkout, with Python 3.10 or later, install the evaluator and optional figure renderer.

```console
python -m pip install ".[plot]"
recomb-eval --help
recomb-plot --help
```

For the unified pipeline, build the native library before installing the checkout with the structure dependencies.

```console
python scripts/build_native.py
python -m pip install ".[structure]"
recomb-pipeline --help
```

Use `python -m pip install .` for evaluation and summary tables alone. The two scripts in `scripts/` also run from a checkout with the dependencies installed.

## Unified v0.5.0 pipeline (`recomb-pipeline`)

![nanopore-recomb-eval v0.5.0 algorithm architecture](docs/architecture_v050.svg)

Supply a design manifest and a FASTQ file to call recombination events, locate breakpoints and summarize structural deletions.

```console
recomb-pipeline --manifest design.tsv --fastq reads.fastq --out-dir results --self-calibrate --export-stats results/stats
```

Open `results/stats/recomb_stats_report.html` offline. See the [v0.5.0 pipeline guide](docs/pipeline_v050.md) for calibration options, tile input and IGV sessions.

## Read-level breakpoint map

For a 15-slot design, install the supplied scfvrecomb package in the same environment and point both callers at the matching parent panel.

```console
python -m pip install /path/to/scfvrecomb
python -m pip install ".[structure,plot]"
recomb-breakmap --fastq reads/ --design panel.tsv --teacher-ref cores.fa --teacher-fragments tiles.tsv --out ../private-qc/run-01 --plot
```

Open `fragments.svg` to inspect individual reads. Join `events.tsv` to `reads.tsv` by `id` for the source calls, donor evidence and coordinate system of each interval. The [breakpoint guide](docs/breakmap.md) gives input formats, reverse-strand coordinate conversion and examples for plotting selected reads.

Add `--engine mosaic` to compare mosaic detection with the strict legacy class on each read. The [mosaic guide](docs/mosaic.md) describes joint histories, uncertain event counts, calibration, parallel processing and the SVG cut tracks.

The [mosaic study design](docs/mosaic_study.md) describes the validation strategy and interpretation of experimental results.

## Read QC and breakpoint fusion in v0.4.1

The [read QC guide](docs/qc.md) covers read-level evidence. The [fusion guide](docs/fusion.md) shows how to run the optional breakpoint stages and interpret their calls. The [synthetic benchmark](docs/fusion_benchmark.tsv) gives aggregate counts and denominators.

## Synthetic demo

From the repository root, generate an experiment in a sibling directory. The default seed is 42. The generator creates eight six-fragment targets, one single-parent control, and two experimental samples with elevated switch probabilities at junctions 2 and 4. Each file contains 400 reads. The experimental samples also contain short and unoriented reads.

```console
python examples/generate_synthetic_demo.py --seed 42 --out-dir ../assembly-demo
```

Run this Python block from the same working directory. It evaluates all three samples, calibrates once against the known control core, and reuses that calibration. The flanks come from the generated manifest.

```python
import csv
from os.path import join
import subprocess

root = "../assembly-demo"
model = join(root, "error_model.json")
with open(join(root, "samples.tsv"), encoding="utf-8", newline="") as stream:
    samples = list(csv.DictReader(stream, delimiter="\t"))

for index, sample in enumerate(samples):
    calibration = ["--load-error-model", str(model)]
    if index == 0:
        calibration = ["--control-fastq", join(root, "control.fastq"),
                       "--control-ref", join(root, "control_ref.fasta"),
                       "--save-error-model", str(model)]
    subprocess.run([
        "recomb-eval", "--mode", "design", "--design", join(root, "design_manifest.tsv"),
        "--fastq", join(root, sample["fastq_path"]), "--out-dir", join(root, sample["eval_dir"]),
        "--flank5", sample["flank5"], "--flank3", sample["flank3"],
        "--workers", "1", "--bootstrap", "100", *calibration,
    ], check=True)
```

Generate the dashboard, including a second edit-distance comparison against core sequences.

```console
recomb-plot --samples-tsv ../assembly-demo/samples.tsv --core-fasta ../assembly-demo/targets_core.fasta --out-dir ../assembly-demo/dashboard
```

## Evaluating other inputs

For core-only reads, design mode can determine the strand from directional reference 11-mers. A FASTA design can use explicit internal boundaries, as in this example with six 100-base slots.

```console
recomb-eval --mode design --fastq reads.fastq.gz --design targets.fasta --split-points 100,200,300,400,500 --out-dir results/design
```

For de novo inference, supply the expected number of slots or their core-relative split coordinates. In the absence of user-supplied flanks the evaluator clusters reads from both strands. For reads with known adapters, pass their forward-orientation DNA using `--flank5` and/or `--flank3` to trim before inference. Consensus calls weight aligned A/C/G/T substitutions by per-base FASTQ Phred scores capped at Q40 and use read counts to determine insertion or deletion presence.

```console
recomb-eval --mode denovo --fastq core_reads.fastq --num-fragments 6 --min-len 450 --max-len 750 --max-reads 2000 --workers 2 --bootstrap 100 --out-dir results/denovo
```

### Read selection for posterior inference

Both design and de novo modes use `--analysis-mode posterior` by default. The evaluator fits the model to at most 20,000 eligible full-length reads, sampled proportionally by FASTQ file when the eligible count exceeds the cap. Set a positive `--max-reads` to choose a different cap, as in the de novo command above. A FASTQ directory can contain multiple plain or gzipped files. Structural QC uses the full input in both modes.

Use `--analysis-mode full` to fit the same model and infer posterior probabilities for every eligible full-length read. Including more reads can increase runtime and memory use. In full mode, omit `--max-reads` or set it to `0`. Using `--max-reads 0` on its own also selects full mode.

```console
recomb-eval --mode design --analysis-mode full --fastq reads.fastq.gz --design targets.fasta --split-points 100,200,300,400,500 --out-dir results/design-full
```

The JSON summary records the effective `analysis_mode` and `max_reads` in `parameters`. The Markdown report gives the read selection method and the eligible and analyzed full-length read counts.

With no control, `--nominal-error-rate` supplies the expected total per-base sequencing error. The fitted mixture and bootstrap intervals are conditional on that calibration. Each evaluation also writes per-read calls and construct, junction, breakpoint, identifiability and calibration tables.

### Independent topology audit

Add `--audit-topology` to either evaluation command to write `topology_audit.tsv.gz`. Its rows match `per_read_calls.tsv.gz` in order, including repeated read IDs. Report totals count the analyzed full-length reads. The audit adds runtime because it scores every distinct catalog fragment against each entire oriented core using local Smith–Waterman alignment. Biopython is sufficient. An installed parasail package can accelerate ACGTN comparisons.

Each slot retains all best-scoring fragments and their parents. `compatible_parent_count` counts parents present among the winners in every slot. A read is `uninformative` if any slot's best score is zero or every slot permits every parent in a multi-parent catalog. Otherwise a surviving parent gives a `compatible` call and an empty intersection gives `mosaic`. The two tied-slot counts distinguish multiple winning parents (which may share a fragment) from multiple winning fragment sequences.

For review, compare `slot_call` with `main_model_class`, the HMM class with the highest posterior probability among correct, chimera and defect. For example, a correct/mosaic row flags a disagreement. Local matches can occur anywhere in the core, so the audit alone cannot establish fragment order.

### Standalone exact fragment order

From the unpacked source distribution or a checkout, build the optional utility with a C++17 compiler and zlib development headers and library. For example, using GCC with a synthetic 15-slot catalog and gzipped reads:

```console
g++ -std=c++17 -O2 analysis/exact_order.cpp -lz -o exact_order
./exact_order synthetic_15_slots.tsv synthetic_reads.fastq.gz
```

The input catalog is a TSV with exactly three columns in this order, `construct_id`, `fragment_index` and `fragment_seq`. Give each construct a nonempty ID and exactly one row per slot from 1 through 15. Use forward-orientation, non-overlapping core fragments of A/C/G/T. Across the entire catalog, each sequence must be unique and no sequence may be a prefix of another, ignoring case. Pass one or more gzip-compressed four-line FASTQ files.

The utility scans each read and its reverse complement for contiguous runs of 15 exact catalog fragments. A single span provides one of four calls:

| Call | Meaning |
|---|---|
| `canonical` | Slots 1 through 15 in order from one parent |
| `ordered_mixed` | Slots 1 through 15 in order from multiple parents |
| `reordered` | All 15 slots present once in a different order |
| `repeated_missing` | A 15-fragment span with a repeated slot and a missing slot |

`multiple_spans` marks ambiguous reads with more than one candidate span across the two orientations. `no_exact_span` is unassessable for order and can include incomplete or error-containing reads. The output is a TSV header and one count row pooled over all files. Divide each count by `total` (all input FASTQ records) to report its observed fraction. The four single-span calls describe exact sequence support. Fractions conditional on a single span use the sum of those four counts as their denominator and should be reported with the single-span fraction of `total`.

## Dashboard inputs and outputs

Each row of the tab-delimited sample manifest supplies a unique `sample_id`, a display `group`, a `fastq_path`, a `reference_fasta`, and its matching `eval_dir`. Optional `flank5` and `flank3` columns use forward-orientation DNA. Relative paths in this table resolve from the manifest directory. Reference identifiers must be unique within each FASTA. An optional `--core-fasta` matches target IDs across samples. Use the same ID for the same target in different catalogs.

The dashboard maps every read, then uses a reproducible mapped/unmapped sample for edit distances. Set `--ed-sample-reads` to choose its size per sample and `--seed` for reproducibility. Use `--summary-only` to write tables with the base installation, `--workers` for parallel samples, and `--fig-dir` for a separate figure directory.

| Output | Content |
|---|---|
| `per_target_counts_all_samples.tsv` | All-read counts and percentages per target, plus the unmapped bin |
| `edit_distance_distribution.tsv` | Inclusive edit thresholds and denominators per sample and reference basis |
| `assembly_summary.tsv`, `assembly_summary.md` | Target representation, calibration-adjusted assembly estimates, intervals and junction summaries |
| `all_pass_topology.tsv` | Expected read counts and fractions of all pass reads per sample, manifest group and across all samples |
| `fig1_<sample_id>_dashboard` | Abundance, depth, target representation and cumulative edit distances |
| `fig2_all_samples_overview` | Depth heatmap, edit curves and assembly estimates with 95% intervals |
| `fig3_recombination_junctions` | Junction switch rates and crossover offsets in 50-base bins |
| `fig4_all_pass_topology` | Design-consistent, recombinant and other reads as a 100% stack, with the combined design-plus-recombination percentage and pass count |

Each figure is exported as a 300-dpi PNG and a PDF. In the heatmap, a blank cell indicates a target absent from that sample's catalog.

The topology composition includes every pass read, including unclassified reads. The topology success rate in the assembly summary is conditional on nondefective full-length reads. Pooled composition divides summed expected counts by summed pass counts. When an evaluator summary lacks a usable composition estimate, the sample and its pools are marked unavailable. The table is also written with `--summary-only`.

The [design manifest schema](docs/design_manifest_schema.md) covers accepted layouts and coordinates. The [metrics reference](docs/metrics_reference.md) defines denominators, confidence tiers and inference limits.
