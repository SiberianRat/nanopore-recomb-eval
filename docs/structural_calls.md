# Deletion-aware structural calls

Install the optional alignment dependency and run on a manifest and a raw FASTQ file or directory.

```sh
python -m pip install ".[structure]"
recomb-structure --design manifest.tsv --fastq reads/ --out calls.tsv.gz --workers 4
python -m recomb_eval.structure --design manifest.tsv --fastq reads/ --out calls.tsv.gz --workers 4
```

Both commands produce the same UTF-8 TSV schema. A `.gz` suffix selects gzip. The reader visits every record in sorted file order across `.fastq` and `.fastq.gz` inputs. Each worker reuses a compiled panel and receives batches of up to 64 reads. The caller publishes the complete table by atomic replacement. A malformed FASTQ or worker failure aborts the run and preserves any previous output.

```python
from recomb_eval.reference import load_design_manifest
from recomb_eval.structure import StructureCaller

caller = StructureCaller(load_design_manifest("manifest.tsv"))
call = caller.classify(raw_sequence_bytes)
print(call.label, call.parents, call.deletion_bp)
```

## Interpreting a row

| Class | Supported sequence interpretation |
|---|---|
| `intact` | One parent accounts for the retained core with ordinary sequencing edits. |
| `deletion_only` | One parent accounts for the core after excising one supported internal interval of at least 20 bp. |
| `recombination_only` | Retained sequence supports one or two donor switches at manifest slot boundaries. |
| `deletion_recombination` | Retained sequence supports one or two such switches and an internal loss. |
| `unresolved` | End evidence, global fit, competing explanations or local support prevent a hard call. |

`id` is the first FASTQ header token. `reason` gives the filter or support status. `core_start` and `core_end` are zero-based, half-open coordinates on the raw read in its original orientation. `strand` orients that interval to the manifest. `parents` is a JSON array in forward design order containing a representative donor path. Shared alleles can make several parent IDs equally compatible.

`switch_slots` lists the one-based first slot of each subsequent donor run in design order. `switch_slot` retains the first entry for compatibility. A switch inside a loss or movable across it in competitive fits receives JSON `null` and a blank scalar if first. Other localized switches retain their positions. For example, `parents=["A","B","A"]` and `switch_slots=[null,6]` describe two switches involving two distinct parents, with the return to A assigned to slot 6. `distinct_parent_count` counts unique IDs on the reported path.

`deletion_start` and `deletion_end` delimit a zero-based, half-open interval on the full forward parent or reconstructed mosaic **before** deletion, after manifest overlap normalization. Repeated bases can permit equivalent placements. `deletion_bp` is zero on supported loss-free calls. When competing fits imply different intervals, `conditional_gap` suppresses their coordinates and retains the length only if the fits agree. `conditional_switch` means the loss interval agrees but a switch position is unresolved.

## Evidence and bounds

- Both orientations are searched for the design ends. A core must contain at least 24 bp. Each terminal anchor covers up to 27 bp and tolerates two edits. Repeated or ambiguous ends abstain. External flanks are clipped. An additional panel-matching 27-base tile in an overhang can also flag a partial concatemer. A terminal truncation within the anchor edit tolerance can resemble an ordinary sequencing indel.
- Localized 9-mer votes propose an ordered donor path. Shared or missing sequence can leave the switch boundary underdetermined. The caller aligns the complete proposed template and challenges it against the panel of single parents. Disjoint read words absent from a parent bound its possible edit score and prune uncompetitive parents.
- For each competitive template, bounded edlib prefix and reverse-suffix alignments search read split points for an internal loss, including cuts inside a slot. The caller then globally aligns the read to the joined, retained template. `residual_edits` counts substitutions, insertions and deletions on this alignment. `fit_score` adds three edits for opening a structural loss. Borderline loss lengths are fitted before applying the 20-bp threshold.
- Each fitted end and each deletion flank requires at least 10 exact matches in 12 template bases. The residual allowance is 8% of core length with a three-edit minimum. A residual indel run of at least 10 bp or nine residual edits within 20 template bases triggers abstention.
- Each donor segment requires two disjoint, globally matched 9-mers absent from the corresponding slots of each adjacent rival. The middle segment of a double switch must pass both comparisons using surviving sequence. Words crossing a fitted deletion supply no support. `segment_specific_words` reports the minimum per-rival count for each run, capped at two. `left_specific_words` and `right_specific_words` report the two outer segments.
- A mosaic must improve both penalized score and retained edit count by at least five over competitive single parents. A double switch must also clear both margins against simpler one-switch fits. The search considers every ordered panel pair at every internal slot boundary, including both collapsed subpaths, with one internal deletion allowed. A disjoint-word bound prunes candidates outside the score budget. The `single_*` and `one_switch_*` score and edit fields give the respective minima. Blank minima with a populated search limit mean no fit fell within that budget.

The model fits up to two switches at manifest slot junctions and one internal deletion. Proposed paths with more switches or insufficient segment evidence abstain. The crossover search is restricted to slot junctions. It does not fit arbitrary nucleotide breakpoints inside slots. Deletion endpoints can fall inside a slot. Complex losses, shared alleles and sequencing errors limit identifiability. The five classes are per-read hard calls. The historical HMM is a separate analysis with its own posterior and denominator.

## Synthetic throughput check

Run `python tests/benchmark_structure.py --panel shared --reads 16384 --workers 1` from an installation with the structure extra. The `homologous` panel uses independently mutated versions of a common slot sequence. Both fixtures have 52 parents, 15 slots of 40 bp, external flanks, both orientations, sequencing errors and equal numbers of the four introduced structures. The benchmark measures gzipped FASTQ through atomic gzipped TSV, excludes fixture generation, and prints introduced versus called classes. Use the same command with a larger worker count to measure local parallel throughput.

The following historical measurements used the earlier single-switch implementation and fixtures introducing at most one switch. Double-switch calls also search one-switch competitors and can take longer.

| Synthetic panel | Workers | CPU seconds | Elapsed seconds | Reads/s | Projected elapsed for 1.67M |
|---|---:|---:|---:|---:|---:|
| Shared slot alleles | 1 | 10.44 | 10.46 | 1,566 | 17.8 min |
| Homologous parents | 1 | 15.36 | 15.38 | 1,065 | 26.1 min |
| Homologous parents | 4 | — | 6.66 | 2,460 | 11.3 min |

These Windows measurements used Python 3.13.9 and edlib 1.3.9.post1. The projection scales the measured rate linearly. On the shared panel, 16,113 calls matched the introduced class, 249 abstained, and 22 introduced switches were called single-parent. All 22 noiseless retained sequences fit the reported single parent exactly after any reported deletion. On the homologous panel, 16,001 calls matched, 382 abstained, and one composite was called deletion-only. Its noiseless retained sequence differed from the fitted single-parent explanation by four edits. These fixture results measure software behavior. Independent study performance requires separate validation.
