# Unified recombination pipeline in v0.5.0

`recomb-pipeline` (`python -m recomb_eval.bp_pipeline_v3`) calls recombination, localizes breakpoints and extracts structural deletions from FASTQ reads against a design manifest. Tile evidence is optional. Both input modes support distribution plots and IGV tracks. `panel_geometry.py` derives slot boundaries and lengths from the panel for any shared slot count (`n_slots >= 2`).

![nanopore-recomb-eval v0.5.0 algorithm architecture](architecture_v050.svg)

## Build and run

From the repository root, build the C++ kernels for the current platform and install the checkout.

```sh
python scripts/build_native.py
python -m pip install ".[structure]"
recomb-pipeline --help
```

The loader finds `src/recomb_eval/_native/libbplattice.so` on Linux and macOS or `src/recomb_eval/_native/bplattice.dll` on Windows. Set `BP_LATTICE_LIB` to an absolute library path to override discovery. An explicitly empty value (`BP_LATTICE_LIB=""`) disables discovery.

The six exports cover lattice mosaic alignment (`bp_lattice_solve`, `bp_lattice_solve_ex`), banded affine Pair-HMM scoring (`bp_hmm_arm_affine`, `bp_hmm_single_parent_score`, `bp_hmm_cut_window_affine`) and banded partial order alignment on a directed acyclic graph (`bp_poa_align_dag`).

Supply a tab-separated manifest, a FASTQ file with unique read IDs and an output directory.

```sh
recomb-pipeline --manifest design.tsv --fastq reads.fastq --out-dir results \
  --self-calibrate --export-stats results/stats --export-igv results/igv
```

Use `--num-fragments N` to set the slot count explicitly. Otherwise the caller infers it from fragment rows and defaults to 15 when those rows are absent. Use `construct_id`, `fragment_index` and `fragment_seq` rows to specify individual fragments.

## Calibration and processing options

Choose at most one profile source. Omitting all three uses the Phred prior.

- `--self-calibrate` fits an `ErrorProfileV3` from confident single-parent reads in the input. Insufficient support falls back to the Phred prior.
- `--control-fastq controls.fastq` fits a profile from single-parent controls. Optional `--control-labels labels.tsv` supplies an `id` and `parent` table or a JSON object mapping read IDs to parents.
- `--error-profile profile.json` loads a saved v2 or v3 profile.

Set `--workers` for scoring and polishing processes (default 1) and `--chunk-size` for reads per batch (default 5000). Clustering defaults to on unless reviews are supplied. Override with `--cluster` or `--no-cluster`.

The default preset is `ADAPTIVE_V05`. Use `--params` with a serialized `PipelineParams` JSON file to supply overrides or the `LEGACY_V041` preset. Supply read-keyed tile JSONL with `--tiles`. Frozen `--reviews` require matching tiles and FASTQ IDs. Both JSONL inputs may be gzip compressed. With clustering enabled, raw review coordinates apply only to singletons.

Use `--rank` for a walk ranker JSON and `--cal-model` for a fitted fusion calibration JSON. Rank moves are disabled by default. For FASTQ-only predictions, use a `bp_cal_v2` model fitted with `feature_mode="fastq"`. The `label_mode="equiv"` option credits equivalent cut positions.

## Interpreting calls

`adaptive_thresholds.py` combines panel geometry and estimated error rates to derive length, alignment and support thresholds. `params.py` records parameter provenance and the formulas used. `ErrorProfileV3` groups homopolymer runs by length (1, 2, 3, 4 and at least 5 bp).

Before polishing, `bp_cluster_polish.py` projects reads onto the core insert and uses a minimizer index to find candidate neighbors. An initial highest posterior density (HPD) compatibility check and a homopolymer-aware local log-likelihood ratio guard limit merges across distinct breakpoints or sequence variants. Banded DAG partial order alignment produces a consensus. Strand-aware beta-binomial calibration assigns consensus qualities. Bimodal support can split a cluster.

`bp_cut_hmm.py` scores cuts with a banded affine Pair-HMM with match, insertion and deletion states. The caller considers equivalent parental cut pairs when interpreting the HPD set.

| Call | Interpretation |
| --- | --- |
| `J` | A unique junction passes the posterior mass and fit checks. |
| `I` | The credible set excludes junctions. |
| `B` | Both junction and internal cuts remain plausible. |
| `U` | The event is unresolved. |

Only `J` counts as a formal junction. The population estimate `expected_j_count` sums junction posterior mass over eligible events, weighting each by cluster size.

`bp_deletions.py` distinguishes skipped sequence at a donor switch (`recomb_skip`), loss within a donor (`intra_deletion`) and missing ends (`truncation_5p`, `truncation_3p`). Return transitions are counted separately in `recomb_return_count`.

## Outputs

Read `pipeline_summary.json` for counts and provenance. Each line of `calls.jsonl.gz` describes one cluster or singleton, or one read with clustering disabled. Clustering also writes `clusters.jsonl.gz`.

### Distribution report

With `--export-stats DIR`, open `recomb_stats_report.html` locally for the standalone interactive dashboard. The same directory contains `distribution_stats.json`, `breakpoint_distribution.tsv`, `deletion_distribution.tsv` and three SVG figures rendered in pure Python. Matplotlib also enables PNG exports.

- `fig1_breakpoint_distribution.svg`
- `fig2_deletion_distribution.svg`
- `fig3_donor_transition_and_gap.svg`

### IGV Desktop

With `--export-igv DIR`, keep the session files, references, indexes and tracks together. In IGV Desktop, choose **File > Open Session** and select the XML for the coordinate system of interest. If prompted for a genome, load the corresponding FASTA.

- Open `igv_panel_session.xml` to compare donor coordinates on `panel_52.fa` with index `panel_52.fa.fai`. Inspect `panel_slots.bed`, the combined `breakpoint_density.bedGraph`, `breakpoint_density_J.bedGraph`, `breakpoint_density_I.bedGraph`, `breakpoint_density_B.bedGraph`, `deletion_density.bedGraph`, `deletions.bed` and `recomb_links.bedpe`.
- Open `igv_session.xml` to inspect individual reads or consensuses on `reads.fa` with index `reads.fa.fai`. Compare `segments.bed`, `breakpoints.bed`, `posterior.bedGraph` and `slot_grid.bed`. Look for `read_deletions.bed` when deletions are present and `cluster_reads.sam` when member alignments are available.
