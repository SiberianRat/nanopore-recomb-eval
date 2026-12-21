# Terminal donor and coupled coordinate review

`--path-review donor` and `--path-review coupled` require direct predictions
and offset review. Each panel goes through the stable workflow first. The
issued call, sensitivity checks, ordered parents, confirmed parents and
stability labels describe that workflow. The extra review records its
own result in `final.donor_joint`. Summary counts describe the primary panel.

## Donor competition

For a unique terminal cross, the screen compares full-read fits with the
highest-likelihood active sequence. At either end it examines collinear
splits with 10–96 short-parent bases across the panel when the active length
is within two bases of the major parent. A collinear competitor must be within
two global edits of the active sequence. A fallback offset status also
triggers the existing full-panel split search for length-changing templates.
For an original `gapped_single_rival` or `candidate_limit` offset status,
the donor screen also searches independent cuts on the issued ordered pair
at the assigned end. It considers lengths within two bases of the read and
edit distances through the best in this search plus two, capped at the
active edit distance. Candidates from both searches share the same panel
alias checks, likelihood threshold and 96-template alias fit budget.

A reported competitor fits the read within one edit of the active cost,
has log likelihood within ln(150) of the active fit or higher, and has at
least two distinct exact cross-parent explanations. At least one uses
another donor with the same major parent. Each alternative records its own
exact synchronized range for each ordered pair. The aliases are explanations
of the candidate template. Their ranges need not be near the active cut.

`total_alternatives` counts competitive templates before the output limit.
The report orders them by decreasing likelihood, increasing edit distance
and template bytes. It retains whole templates in that order until the next
would exceed 2,048 alias rows. `retained_alias_rows` counts the paths shown.
Truncation records `donor_alias_output_budget`, preserves the conflict flag
and marks the review incomplete. Coupled mode then keeps the stable placement.

`decision.donor_conflict` refers to competition against the issued placement.
`decision.donor_status` distinguishes a completed screen, sensitivity,
incomplete review, exploratory placement and an ineligible read. A conflict
or incomplete review suppresses strong terminal point claims. The original
robust-parent label stays available for comparison.

## Independent coordinates

Coupled mode examines low-quality terminal ends (median Phred below 20 across
the outer 75 read bases). It varies the short-parent contribution from 10 to
96 bases and the consumed major-parent length from 1 to 105 bases, in native
orientation. The length band is at most 12 bases. Full-read HMM ranking covers
the best global edit-distance band plus one edit, with a limit of 64 distinct
candidate templates. The shared donor screen allows 96 distinct alias fits.
An over-budget band cannot issue new coordinates.

The winner must improve global edit distance, gain at least ln(50) over the
best active likelihood, and differ in length from the major parent by at
least three bases. If any active template is within one base of the major
parent's length, the winner must save at least three edits against the lowest
active edit distance and gain at least ln(1000) over the highest active
likelihood. Junction controls use corresponding registered fragment
boundaries in the terminal window and single substitutions observed in
forward or reverse optimal alignments. An explicit junction call prevents
a coordinate change. An ambiguous possible junction retains its issued call.

All new templates within ln(10) of the winner contribute their complete exact
cut spans. Panel aliases, single-parent explanations, a competitive mixed
event, or a competing donor in the proposal screen veto replacement.
The complete new set must fit the original paired and projected coordinate
budgets, including internal gaps. Terminal coordinates on a changed row are
exploratory. `ranked_point`, when present, is a ranking convenience.

`before`, `proposed` and `after` record full-read log likelihood, global edit
distance and template length when available. `previous` preserves the stable
record when coordinates change. Sensitivity checks on such a row still
describe the stable placement. `proposal_donor` describes a separate screen
against the proposed winner. A rejected proposal does not establish donor
competition against the original winner. These bounded comparisons quantify
sequence-placement uncertainty and do not establish molecular origin.
