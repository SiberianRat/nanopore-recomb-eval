# Offline competing-hypothesis review

Use the design manifest and the FASTQ that produced the archived v0.5 `--no-cluster` calls. The destination must be a new directory. Plain JSONL and gzip-compressed JSONL calls are supported.

~~~shell
python -m recomb_eval.bp_compete_cli --manifest design.tsv --fastq reads.fastq.gz --calls calls.jsonl.gz --out-dir review --workers 2
~~~

For FASTQ records that already contain only the oriented core, explicitly select direct inference.

~~~shell
python -m recomb_eval.bp_compete_cli --manifest design.tsv --fastq cores.fastq --oriented-core --out-dir core-review
~~~

Both CLI modes use the `full` stage. The Python API also offers `edit` (global edit-distance baseline) and `quality` (forced classification by class mean log likelihood). Full inference compares individual template scores, equivalent placements, and single-substitution rivals. Its class scores, ranks, and class gap are descriptive. The gap compares the two highest class scores. Add `--error-profile PATH` to select an error profile. `--workers` defaults to 1. FASTQ input can also be a directory accepted by the project FASTQ reader.

## Matching and event scope

Archived calls must appear in FASTQ order with exactly one row per unique read ID and a matching read length. Every row must have `cluster_size=1`, `member_ids=[id]`, and a false or absent `is_consensus`. A mismatch or cluster record aborts the run before publication.

For a minus-strand read, the reviewer reverse-complements the sequence and reverses the qualities before slicing both with the oriented, half-open `core_span`. Archived donors supply candidate hints. Direct mode passes the supplied core and qualities to inference without trimming or donor hints.

The review covers at most one event. Missing orientation, an invalid or missing span, terminal truncation, invalid truncation metadata, a return, multiple events, a combined cross and skip, or a donor path longer than two entries yields `unknown` with source `uncertain`. Direct mode requires the caller to establish orientation and core boundaries beforehand and has no archived event metadata to screen.

## Outputs

- `predictions.jsonl.gz` contains one record per input read in original order. `id`, `fused_state`, and `donors` identify the read and retain its archived classification. The latter two fields are null in direct mode. `scope_flags` lists all reasons the reviewer skipped inference. `call`, `source`, `possible`, `parents`, and `reason` describe the outcome. `left` and `right` are interbase coordinates on native parents when available. Each inclusive `[left_min, left_max, right_min, right_max]` range describes simultaneous shifts of the two bounds. For scored reads, `counts` records suppressed cross explanations, pruned distant single templates, and competitive templates without a score. Multiple ranges on one path can represent disjoint placements. Each `variant_scores` entry describes one alternate base, its zero-based read and parent positions, its quality-dependent log odds against sequencing error, and its score relative to the unchanged parent's score. `variant_sites` lists retained rival sites. A `variant` call depends on the substitution prior (default 0.001, configurable via `variant_prior` in both Python inference entry points). A low-quality isolated mismatch can have an ambiguous mechanism while retaining single-parent source. `suppressed_nested_null` is the subset of suppressed cross explanations that reproduce a participating parent and shift to a sequence end. An exact design-boundary switch with sufficient observable arms can remain compatible with an unchanged parent. Disjoint placement ranges can therefore require separate interpretation from the mechanism call. Template sequences are omitted.
- `summary.json` records the input and profile modes, inference stage, event scope, excluded-read count, and counts by scope flag, call, and source. The denominator includes every input read, including unknown calls and uncertain sources. One excluded read can contribute several scope flags.
- `raw_D_breakdown` counts archived `fused_state="D"` rows by whether their donor path names one distinct donor, multiple distinct donors, or no donor. The inferred cross-source count comes from `source_counts.cross`. Count maps for calls, sources, and flags omit zero entries.

## Interpretation and benchmark

Inference is conditional on the single-event scope and the supplied reference panel. The generator uses heuristic donor probes and alignment proposals. It checks whether the read itself has an exact reconstruction under the supported geometries. Global edit distance screens templates, then the quality-aware alignment model scores retained competitors. The full stage checks structural alternatives and uses a substitution prior for isolated mismatches. Each variant score represents a separate one-site alternative. Several sites in the diagnostics do not establish a multi-site variant.

An isolated SNV and a sequencing error can produce the same read. The prior and quality model affect their relative scores. Neither source nor mechanism establishes molecular origin, and the scores are not calibrated confidence probabilities.

Run the benchmark from the repository root with the package installed. Use a fresh directory for each split and pass the development template hashes when generating the test split.

~~~shell
python scripts/benchmark_compete.py --manifest design.tsv --out bench-dev --split dev
python scripts/benchmark_compete.py --manifest design.tsv --out bench-test --split test --exclude bench-dev/clean_sha256.txt
python scripts/benchmark_compete.py --manifest design.tsv --out bench-test --score-only
~~~

`audit.tsv` records calls and compatible labels per read and stage. `summary.json` separates offset-stress results from primary counts. Performance on these simulated views depends on the panel and noise model.

The reviewer publishes both files together after the input streams have been consumed and validated. It runs separately from the existing pipeline.
