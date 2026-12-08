# nanopore-recomb-eval

Estimate how often a DNA assembly read follows an intended fragment order, how often it switches parents at each junction, and how much observed sequence error remains after accounting for sequencing noise. Design mode uses a supplied catalog. De novo mode infers parental consensuses from the input pool. The dashboard relates these estimates to all-read target abundance and sampled edit distances.

## Installation

From this checkout, with Python 3.10 or later, install the evaluator and optional figure renderer.

```console
python -m pip install ".[plot]"
recomb-eval --help
recomb-plot --help
```

Use `python -m pip install .` for evaluation and summary tables alone. The two scripts in `scripts/` also run from a checkout with the dependencies installed.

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

For de novo inference, supply the expected number of slots or their core-relative split coordinates. In the absence of user-supplied flanks the evaluator clusters reads from both strands. For reads with known adapters, pass their forward-orientation DNA using `--flank5` and/or `--flank3` to trim before inference.

```console
recomb-eval --mode denovo --fastq core_reads.fastq --num-fragments 6 --min-len 450 --max-len 750 --max-reads 2000 --workers 2 --bootstrap 100 --out-dir results/denovo
```

A FASTQ directory can contain multiple plain or gzipped files. The full input contributes to structural QC. `--max-reads` caps the full-length sample used for inference (zero uses all eligible reads). With no control, `--nominal-error-rate` supplies the expected total per-base sequencing error. The fitted mixture and bootstrap intervals are conditional on that calibration. Each evaluation writes a JSON summary, Markdown report, per-read calls, and construct, junction, breakpoint, identifiability and calibration tables.

## Dashboard inputs and outputs

Each row of the tab-delimited sample manifest supplies a unique `sample_id`, a display `group`, a `fastq_path`, a `reference_fasta`, and its matching `eval_dir`. Optional `flank5` and `flank3` columns use forward-orientation DNA. Relative paths in this table resolve from the manifest directory. Reference identifiers must be unique within each FASTA. An optional `--core-fasta` matches target IDs across samples. Use the same ID for the same target in different catalogs.

The dashboard maps every read, then uses a reproducible mapped/unmapped sample for edit distances. Set `--ed-sample-reads` to choose its size per sample and `--seed` for reproducibility. Use `--summary-only` to write tables with the base installation, `--workers` for parallel samples, and `--fig-dir` for a separate figure directory.

| Output | Content |
|---|---|
| `per_target_counts_all_samples.tsv` | All-read counts and percentages per target, plus the unmapped bin |
| `edit_distance_distribution.tsv` | Inclusive edit thresholds and denominators per sample and reference basis |
| `assembly_summary.tsv`, `assembly_summary.md` | Target representation, calibration-adjusted assembly estimates, intervals and junction summaries |
| `fig1_<sample_id>_dashboard` | Abundance, depth, target representation and cumulative edit distances |
| `fig2_all_samples_overview` | Depth heatmap, edit curves and assembly estimates with 95% intervals |
| `fig3_recombination_junctions` | Junction switch rates and crossover offsets in 50-base bins |

Each figure is exported as a 300-dpi PNG and a PDF. In the heatmap, a blank cell indicates a target absent from that sample's catalog.

The [design manifest schema](docs/design_manifest_schema.md) covers accepted layouts and coordinates. The [metrics reference](docs/metrics_reference.md) defines denominators, confidence tiers and inference limits.
