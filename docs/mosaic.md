# Mosaic breakpoint reports

Mosaic is an experimental, opt-in engine. Detection describes observable parental sequence changes in a read. Neither the read decision nor the score margin is a calibrated probability.

Install the matching scfvrecomb package and the evaluator's `structure` extra. Use the same 15-slot design, core FASTA and tile table as the legacy breakpoint map.

~~~console
recomb-breakmap --engine mosaic --fastq reads.fastq.gz --design design.tsv --teacher-ref cores.fa --teacher-fragments tiles.tsv --out mosaic-run --workers 2 --plot
~~~

The default engine is `legacy`. Mosaic passes the original FASTQ sequence and qualities and both proposal calls to `MosaicCaller`. It also computes the legacy integration once per read for comparison. Each process loads its own panel and callers. The default is one worker. Multiple workers process bounded batches in FASTQ order. Progress goes to stderr every 1,000 reads. Use a new or empty output directory. Invalid input or duplicate read IDs abort publication.

An optional `--calibration` file is a JSON object of finite numbers. Accepted keys are `switch_cost`, `delta_positive`, `delta_negative`, `tolerance`, `gap_open`, `gap_extend` and `quality_scale`. Omitted values use caller defaults. A larger delta (C0 minus C1) favors the switching model. Thresholds and tolerances require independent calibration.

Both serial and parallel runs validate the configuration with the caller constructor, including runs over empty FASTQ files. Inspect `search_status` alongside any search statistics, state limits and censored score or count bounds. A truncated search can leave competing explanations unevaluated. A missing bound is unknown, and a reported bound may only constrain the optimum. An evaluated order can fall outside the caller's tolerance.

| File | Interpretation |
| --- | --- |
| `reads.tsv` | One row per input read. `switch_detection` and `switch_basis` come from mosaic. `class` and `class_reason` retain the strict legacy call. `legacy_switch_detection` and `legacy_switch_basis` retain the original detection decision. Empty scores or count bounds indicate unavailable values. `mosaic_parents` is an ordered JSON array. |
| `events.tsv` | One row per ordered event of a detected read with known event count, including unlocalized events. Each candidate range column holds a JSON list of closed intervals in full oriented read interbases. For a minus-strand read of length L, [a,b] maps to [L-b,L-a] on the original FASTQ. |
| `local_evidence.tsv` | Per-history evidence for detected reads, including those with uncertain event counts. `history_id` and `history_event` are 1-based indices into that read's `hypotheses` array and the history's `events` array. These rows do not enter the summary denominators. |
| `hypotheses.jsonl` | Every read has an `id`, its original joint `hypotheses`, and a `diagnostics` object containing additional caller fields. Where supplied, these include search statistics, best single parents, oriented core coordinates, quality source, censoring, alternatives and provenance. Optional `event_diagnostics` entries retain additional event fields by 1-based index. Use joint histories to associate scores, native coordinates, event order and loss placements. |
| `summary.tsv` | Detection counts use all reads. Location classes use all counted events. The additional `event_count_uncertain` row uses detected reads as its denominator. Such a read contributes once to detection and zero event rows. |
| `fragments.svg` | Optional paged view with whole-run counts. The reported order of a detected read is labeled separately from evaluated orders, which can include losing alternatives. Reference strips give shared slot alleles related shades. Separate J and I tracks mark each closed interval at its exact left and right interbases. A singleton has one tick. The All track includes untyped candidates for unresolved events. |

Use `--page` and `--rows` with `--plot` to choose reads in input order. The panel strips show the reference alleles of candidate parents. Review `switch_basis`, `search_status` and the joint histories when an order, count or position is uncertain.

## Reading local evidence

Each donor group lists every panel ID with the same full sequence. Each flank marker gives the nearest exact word on its side that occurs once in the oriented core, occurs in the proposed donor and is absent from the opposite donor. The word length is nine bases or the shortest panel sequence length, whichever is smaller. The scan stops at a neighboring event, loss join or core end. Marker spans are half-open in both orientations. Words are shown in design orientation. Cut and join columns use full-read interbases.

`candidate_only` identifies an individual feasible point with ordered markers and locally matching native arms. For an alignment projection, both markers must lie within the checked 24-base arms, clear of neighboring events and losses. A capped search can yield several disjoint points. Keep their history IDs and leave gaps between them. `incomplete` means the history lacks the local support needed to display a switch point. `loss_unlocalized` reports only the observed loss join. Both switch coordinate columns are empty for that status.

`consistent` requires a complete search and exactly one supported event with the same ordered donor groups and observed marker positions in every retained history. This comparison permits different event counts and different event indices. `local_class` summarizes the matched histories' native kinds only at this level. Each row retains its own coordinate, original kind, role and source. Different marker choices can leave a genuine event at candidate status.

The table is staged with the other mosaic outputs in both worker modes. Reads without detailed switch histories contribute no local rows.
