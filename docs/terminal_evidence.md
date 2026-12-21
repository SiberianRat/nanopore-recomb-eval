# Terminal evidence and representative cuts

Enable `--terminal-evidence` to add `terminal` to each primary report and
`terminal_enabled` to the summary. This also works with cached predictions.
The original call, ranges and background comparison retain their original values.

Assessment requires a cross decision, one distinct ordered pair of different
parents `(p,q)`, and synchronized inclusive ranges `[a,b,c,d]`. Each range
enumerates `(a+i,c+i)` for `0 <= i <= b-a == d-c`. Coordinates are zero-based
cut boundaries on the full oriented parents. A candidate template is
`p[:x] + q[y:]`. The 5′ window requires `min(x,y) <= 75`; the 3′ window
requires `min(len(p)-x,len(q)-y) <= 75`. Any candidate can qualify the row.
Evidence for both geometries anywhere in the ranges leaves the end unresolved.
The intact major comparator is `q` at 5′ and `p` at 3′.

Exact templates share a score even across disjoint ranges. The budget is
32 distinct templates and a length difference plus 8 of at most 96 nt.
The Phred-profile HMM uses drift `min(96,max(12,length_difference+8,ED+4))`.
Higher score wins, then smaller global edit distance, then coordinates.
`coordinates` lists the winning template's actual cuts. `suggested_point`
is the listed cut closest to the midpoint of its outer cuts, taking the lower
cut on a tie. `baseline_point` is the floor midpoint of the first input range.
`unprotected_point` retains that baseline when the top two distinct templates
differ by less than ln(3), including ties. Otherwise it takes `suggested_point`.
`selected_point` applies the junction safeguard described below. Marker evidence
always uses the best template and its suggested point.

`sites` records zero-based oriented read positions on the representative short
arm where the two aligned reference alleles differ. Each read-to-reference
mapping must agree between forward and reversed global traceback. Gaps and
non-ACGT alleles are excluded. `informative` counts these sites before quality
filtering, including third-allele reads. `spread` measures the distance between
outermost template matches at Q ≥15. Quality medians use Phred+33, the first
and last 75 read bases, and the interior after excluding both windows. An
empty interior has a null median.

ED gains subtract the template distance from the intact major distance.
Stress gains use prefix alignment from the opposite end after clipping 0 or
6 bases from the short end of the read. Both references remain full length.
`switch_supported` requires at least three distinct high-quality template-matching read positions spanning at
least 5 bp, zero high-quality major contradictions, and gains of at least
3 for the global and both stress comparisons. `error_prone` requires zero
high-quality template matches plus at least one of the following conditions:
two low-quality template matches, short-end median Q below 15, a high-quality
major contradiction, or a nonpositive stress gain. Other scored rows are
`inconclusive`. Quality, alignment ambiguity and parent similarity can limit
the evidence. Agreement of two tracebacks does not establish uniqueness
among all optimal alignments. These descriptive flags do not establish
molecular origin or estimate a calibrated probability.

When `final.possible` includes `junction+variant`, the safeguard retains the
baseline if its two cut coordinates fall at the end of the same numbered
fragment in their respective parents. Only internal boundaries qualify.
If fragment data for either parent are missing, the safeguard retains the
baseline for this interpretation as well. `junction_variant_guard` records
whether the safeguard applied. `unprotected_point` permits comparison.
