# Terminal error competition

Run the optional review on `bp_local_donor score` JSONL, using its fitted
local model and the same ordered reads, orientation calls and reference panel.

```sh
python -m recomb_eval.bp_error_compete --scores q.gz --model focused.json --fastq reads.fastq.gz --manifest A.tsv --calls calls.gz --out results.gz --workers 32
```

Omit `--calls` when the upstream run used FASTQ alone. Supply the same
`--background` file if the panel was conditioned upstream. Duplicate or
misordered IDs and unequal stream lengths abort the atomic output.

Each JSON line contains four successive calls. `old` uses the default local
model application. `donor` can change the 5′ minor parent, `gap` can withhold
the path, and `joint` can refine a retained original pair. `audit` records
the comparisons. Likelihood differences are natural logarithms. Positive
`saved` counts favor the proposal. Native and Q7–Q18 comparisons use
the same whole-read model and template. The clipped score measures
sensitivity to base qualities. Neither score is a calibrated probability.

A donor reassignment must save at least two edits against the ranked
template and against the lowest edit distance found for the original pair.
The latter comparison includes the issued ranges and the independent
terminal scan. Donor reassignment and joint coordinate review each admit
up to 512 distinct candidate sequences. Their audits record the candidate
count and budget before the full set is scored. Exceeding the budget stops
the stage without truncating candidates. Crowded reads can take longer,
and the terminal scan can still miss placements outside its search bounds.

Parent order follows the oriented read. For cut `(x,y)` the reconstructed
sequence is `left[:x] + right[y:]`. A four-integer range gives inclusive
endpoints on two synchronized cut axes. A ranked representative within a
range can coexist with a null formal selection. Geometry checks use the
entire equivalent span and the upstream width and gap rule.

Deletion placements are `[start, size, snv_index, base]` on the short-end-first
major sequence. `start` is a zero-based interbase offset and `snv_index` is
a zero-based base index **after** deletion. Null SNV fields indicate a pure
deletion. At 3′ the algorithm reverses byte order without complementing.
For major length `N`, the forward deleted interval is `[N-start-size,N-start)`;
the forward SNV index on the gapped major is `N-size-1-snv_index`.
Marker indices address the short-end-first read. Read deletions contribute
the adjacent observed qualities. Both global alignment directions contribute
markers to account for alternative indel placement.

For each retained pure deletion the search tries all three alternate bases
within 20 bases of each equivalent join. These substitutions are hypotheses.
In a homopolymer an optimal read alignment can place an indel elsewhere and
hide a competitive substitution. Equivalent hypotheses share a sequence
score and retain their individual placements. The enumeration budget is
16,384 substitution trials per cross template. The gap stage also limits
the union of cross and control sequences to 128 for likelihood scoring.
Broadening the search can therefore increase incomplete reviews.

Withdrawal requires exactly one distinct incumbent cross sequence. Every
native-best control must meet the decisive or localized low-quality rule.
For the ambiguity rule, a control may cost at most one extra edit. Normally
its absolute log-likelihood difference from the cross must be within ln(10)
under both profiles. If exactly one observed position supports the cross
and its quality is below Q7, the floor can exaggerate that support. When
the native difference is within ln(10) and the floored profile favors the
cross by more than ln(10) through ln(30) inclusive, both templates are
rescored with a Q18 ceiling and the original low qualities. An absolute
difference within ln(10) under that profile qualifies as low-quality
ambiguity. The control's `upper_only` record gives both log likelihoods,
their control-minus-cross difference, and the result of that check.

With multiple cross sequences the audit reports the controls separately and
retains the call, since different controls may explain different incumbents.
If gap review fails, `donor` still records its stage result and `gap` and
`joint` carry the original call.

A coordinate move must save one edit against every incumbent, rising to
two if an issued span contains a synchronized designed boundary and three
if any incumbent is within one base of the major parent's length. A newly
formal singleton must also pass the likelihood margins, major-parent signal,
local donor recheck and proposed-placement gap screen. Stage statuses
`donor_reassigned`, `coordinates_revised` and `promoted_point` identify
the accepted update. The thresholds are heuristics. A one-edit move away
from a plausible boundary can be genuine and still be withheld.

The terminal scan, edit-distance filters, displayed donor rivals and fit
budgets bound the search. A veto can reflect insufficient coverage of
alternatives. Inspect `audit` alongside the successive calls. A changed
pair clears both probability estimates. A placement or formal selection
change on the same pair clears the exact estimate. The review supplies
no newly calibrated estimates for these changes. Assess path corrections,
withheld calls and formal point changes independently on held-out labeled reads.
