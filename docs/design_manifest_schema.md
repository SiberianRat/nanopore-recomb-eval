# Design and sample manifests

## Fragment table

Use UTF-8 CSV or TSV, with one row per construct and fragment index. A tab in the header selects TSV. Header names are case-sensitive. A UTF-8 byte-order mark is accepted. The following small strings illustrate the coordinate convention.

```tsv
construct_id	fragment_index	fragment_seq	overlap_bp
target_a	1	AACCGG	0
target_a	2	GGTTAC	2
target_b	1	AATCGG	0
target_b	2	GGATAC	2
```

| Column | Requirement and interpretation |
|---|---|
| `construct_id` | Required. Nonempty identifier of the parent. Rows with the same ID form one construct. First appearance determines catalog order. |
| `fragment_index` | Required integer. Within each construct, start at 0 or 1 and increment by one. The loader sorts rows by index and rejects gaps and duplicates. |
| `fragment_seq` | Required contiguous DNA in the forward orientation. Lowercase is normalized. Each slot must retain at least one base. |
| `overlap_bp` | Optional integer, default 0. Number of leading bases also present as the suffix of the preceding raw fragment. The first fragment requires zero. The overlap must match exactly and be shorter than the current raw fragment. |

The evaluator keeps the first copy of each overlap. In the example, the first assembled sequence is `AACCGGTTAC`, partitioned into `AACCGG` and `TTAC`. Every parent must have the same number of slots. Slot lengths can vary. Parents with identical fragments in the same slot share that slot's emission score and retain separate HMM states. Distinct IDs may specify identical complete constructs, which limits parent attribution.

## Full-sequence table and FASTA

A CSV or TSV may instead supply `construct_id` and `full_seq`, one row per parent, optionally with a `split_points` column. Quote comma-separated split points inside a CSV cell.

```csv
construct_id,full_seq,split_points
target_a,AACCGGTTAC,"3,6"
target_b,AATCGGATAC,"3,6"
```

FASTA input starts with `>` on the first line. The identifier is the first whitespace-delimited token in the header. The table and FASTA forms accept A, C, G and T, in either case, and require unique nonempty IDs. Supply the core in its forward orientation, with external flanks removed.

A split point is the number of bases to its left. Internal boundaries must increase strictly from greater than zero to less than the sequence length. The example produces half-open core intervals [0,3), [3,6), and [6,10). An explicit list of K points defines K+1 slots. For full-sequence tables, the row value takes precedence over `--split-points`. For FASTA, use the CLI list. With neither, `--num-fragments M` creates boundaries at floor(j × length / M) for j from 1 to M−1. The default M is five. The fragment table already defines its slots.

De novo mode uses the specified number of slots or scales explicit boundaries from the supported modal core length to each inferred parent. Fragment coordinates reported in JSON always refer to the normalized core.

## Sample manifest for the dashboard

Use a UTF-8 tab-delimited file with one row per sample. Its row order controls dashboard order and the deterministic per-sample sampling seed.

| Column | Meaning |
|---|---|
| `sample_id` | Unique, filename-safe label for tables and the individual dashboard. IDs are compared case-insensitively for filename collisions. |
| `group` | Free-text group displayed with each sample. |
| `fastq_path` | Plain or gzipped FASTQ file, or a directory searched recursively for those files. |
| `reference_fasta` | Forward-oriented target FASTA for all-read mapping and target edit distance. May contain cores or sequences with the declared terminal flanks. |
| `eval_dir` | Matching evaluator output directory containing the JSON summary, junction table and breakpoints. Its pass-read total must match the FASTQ. |
| `flank5`, `flank3` | Optional terminal DNA, written in the forward read orientation. Leave blank for a missing flank. A mix of core and flanked reads is permitted for dashboard mapping. |

Relative paths inside the sample table resolve from its parent directory. CLI paths such as `--out-dir` and `--core-fasta` resolve from the working directory. The optional core FASTA must include every target ID used by any sample. Samples may have distinct target sets and fragment counts. Cross-sample axes align targets by ID and junctions by ordinal index. Compare junctions across samples only where the corresponding boundaries have the same interpretation.
