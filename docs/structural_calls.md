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
print(call.label, call.parents, call.deletion_bp)  # raw structural fit
```

## Breakmap ancestry and event counts

Use `reads.tsv:switch_detection` for ancestry. A resolved structural donor path
with an ordered change is `detected`, including refined or loss-conditional
switches. A supported single parent is `not_detected`. An unresolved fit or a
teacher-only switch is `insufficient_evidence`. `switch_basis` names the
structural evidence. The one-cut teacher can support a subpath, miss a return
switch, or disagree. Its raw result and the path, slot and strand comparisons
remain in each read row. Comparable location conflicts prevent localization.

`summary.tsv` reports counts and denominators for all three read states and
all four event locations, including zeros. Each FASTQ record counts once.
Each adjacent change on a detected path contributes one indexed, counted
event. For example, A>B>A contributes one read and two events. Teacher-only
and unordered diagnostic rows have `counted=0`. The earlier `class` column
continues to report the strict whole-read junction result.

In `events.tsv`, `candidate_read_cut_ranges` contains inclusive components.
Position 300 means after base 300 in the full design-oriented read. On
`position_strand=-`, oriented interbase q corresponds to original FASTQ
interbase read_length − q. `position_system` names this convention.
`marker_bound_ranges` records weaker outer constraints separately. A marker
bracket alone leaves the candidate set empty. The legacy `read_cut_ranges`
and its method-specific inputs retain their original meanings.

`candidate_junction_ranges` and `candidate_interior_ranges` partition the
reported candidates for each resolved location class in the same coordinates.
If a nominal seam can slide and its exact read context fails verification,
a sequencing error can favor a displaced split. Its alignment minimizers
remain visible as untyped candidates with `insufficient_evidence`.

A certified singleton is `junction_only`. For a movable seam, exact native
arms outside the shared sequence fix the two donor loci. Every consecutive
offset producing the same mosaic must project uniquely through the retained
alignment and satisfy the local evidence. An edge with a shared G immediately
after it can yield `[[400,401]]` and `junction_or_interior`. An aligned split
is `interior_only` when every minimizer maps strictly inside the corresponding
fragment on both donors. Incomplete, masked or discordant evidence yields
`insufficient_evidence`. A supported read-space minimizer can still be reported
when its fragment assignment is ambiguous. These fields carry no probability.

## Interpreting a row

| Class | Supported sequence interpretation |
|---|---|
| `intact` | One parent accounts for the retained core with ordinary sequencing edits. |
| `deletion_only` | One parent accounts for the core after excising one supported internal interval of at least 20 bp. |
| `recombination_only` | All observed switches are certified at normalized junctions. |
| `deletion_recombination` | All observed switches are certified and the structural fit supports an internal loss. |
| `unknown` | A fit is unresolved, callers disagree, or at least one switch lacks a junction certificate. |

The structural TSV records the official result in `class` and the detection result in `raw_class`. Its appended `junction_evidence` JSON array records the method, reason, normalized slot and certified interbase on the full forward-oriented read for each assessed switch. Both callers require a supported complete structural path. A remote mapped loss can qualify when its credible placements and masks clear every junction. An interior or unresolved switch leaves the whole read unknown.

Breakmap retains the prior marker and optimal-cut components, coordinate bounds and provenance. In `events.tsv`, `certified_read_cut` is the independently supported interbase, `junction_before_slot` names the following one-based slot, and `junction_method` and `observed_reason` describe the test. A negative single-split detector, an agreeing adjacent ordered subpath or a compatible unordered gapped pair can accompany two independently certified switches. Conflicting strands, donors or comparable slot coordinates give `unknown`.

The singleton-flank method uses diagnostic adjacent 9-mers and the donor homology check. The observed-native-arms method starts with 20 bases on each side of the proposed native edges and extends each arm until it uniquely identifies its source position across both panel strands. The entire joined word must occur exactly at the mapped read locus. Shifting the cut right would extend the unique left arm across a mismatching base. Shifting it left would extend the unique right arm across the other mismatch. This tests every exact split between the mapped flanks, including donor offsets absent from optimal donor–donor alignments. Both methods check the retained alignment, masks, existing coordinate sets and separation from neighboring certified events.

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

The raw model proposes up to two slot switches and one internal deletion. A clustered residual at a one-switch seed can trigger a search inside the two adjacent fragments. Deletion endpoints can also fall inside a fragment.

## Synthetic throughput check

Run `python tests/benchmark_structure.py --panel shared --reads 16384 --workers 1` from an installation with the structure extra. The `homologous` panel uses independently mutated versions of a common slot sequence. Both fixtures have 52 parents, 15 slots of 40 bp, external flanks, both orientations, sequencing errors and equal numbers of the four introduced structures. The benchmark measures gzipped FASTQ through atomic gzipped TSV, excludes fixture generation, and prints introduced versus called classes. Use the same command with a larger worker count to measure local parallel throughput.

The following historical measurements used the earlier single-switch implementation and fixtures introducing at most one switch. Double-switch calls also search one-switch competitors and can take longer.

| Synthetic panel | Workers | CPU seconds | Elapsed seconds | Reads/s | Projected elapsed for 1.67M |
|---|---:|---:|---:|---:|---:|
| Shared slot alleles | 1 | 10.44 | 10.46 | 1,566 | 17.8 min |
| Homologous parents | 1 | 15.36 | 15.38 | 1,065 | 26.1 min |
| Homologous parents | 4 | — | 6.66 | 2,460 | 11.3 min |

These Windows measurements used Python 3.13.9 and edlib 1.3.9.post1. The projection scales the measured rate linearly. On the shared panel, 16,113 calls matched the introduced class, 249 abstained, and 22 introduced switches were called single-parent. All 22 noiseless retained sequences fit the reported single parent exactly after any reported deletion. On the homologous panel, 16,001 calls matched, 382 abstained, and one composite was called deletion-only. Its noiseless retained sequence differed from the fitted single-parent explanation by four edits. These fixture results measure software behavior. Independent study performance requires separate validation.

### Within-fragment switch coordinates

For a `within_fragment_switch` call, `switch_core_ranges` lists inclusive pairs of zero-based interbase positions in the forward-oriented core. Each pair is one connected component. For an ungapped template, every listed position splits an optimal full-core alignment at a candidate donor cut. `switch_core_range` contains the sole pair when there is exactly one component. Breakmap adds the oriented core offset and emits one event, using `bracket` for one component and `cut_set` for several.

An exact deletion permits structural localization when every candidate lies strictly outside every equivalent loss placement. A noisy deletion, a search-edge cut or incomplete projection leaves the structural range empty. For rescued calls, breakmap checks the independent teacher-only marker procedure on the same oriented molecule with its own core offset. Both paths require terminal support. Missing tiles preclude this rescue.

For these events, `structure_read_cut_ranges` and `teacher_read_cut_ranges` record method-specific components in full forward-read interbases. `read_cut_ranges` is primary. Overlapping estimates contribute their union, including the full marker bracket and any additional supported components. Disjoint estimates leave the primary set empty with reason `discordant_localizations`. `range_provenance` identifies the contributors. Component width is the sum of `hi - lo`; interbase coverage counts `hi - lo + 1` per component.
