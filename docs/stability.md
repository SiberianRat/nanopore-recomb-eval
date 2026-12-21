# Terminal placement stability

`--path-review propagate` runs local review and adds a bounded comparison across
templates. `--path-review stable` also reviews low-quality coordinate moves.
Both modes use direct predictions and offset review. The primary panel and the
background comparison panel use the same procedure.

`decision.source`, `decision.call`, `decision.path_status` and
`decision.confirmed_parents` retain the local decision. `final.parents` is the
ranked ordered pair. A unique template-level assignment can coexist with
`decision.path_confidence = competing_offset` or `competing_neighbor`.
`decision.robust_parents` is empty for those conflicts, nonunique assignments,
and incomplete reviews. A populated pair with `no_conflict_found` means that
the available checks found no conflict. It has no calibrated probability.

`final.stability.offset_paths` records distinct upstream candidates from the
active and historical records. An ID-only candidate carries just `parents`.
An interval appears only when supplied upstream. Missing candidate evidence
on a flagged offset conflict leaves the conflict visible and sets `incomplete`.
`neighbor_paths` reports the best competitive exact interval per ordered pair.
The split search checks both orientations internally and accepts placements
matching the observed end and major parent. It requires raw evidence,
insufficient offset gain and a short arm below 85 bases. End-window median
Phred below 16 qualifies. Higher-quality ends qualify when the read and major
parent lengths differ by at least four and winner ED is at least four.
A possible junction allows path comparison. An actual junction skips it.
For low-quality ends without an accepted joint split, the search also checks
alternate donors within ten bases of the ranked short-arm length, with net
length changes of one or two bases in either direction. A prefix alignment
and a length bound filter these hypotheses before global scoring. With at most
64 parents, 21 prefix lengths and four length changes, the small-gap search
generates at most 5,376 templates before deduplication. Each distinct sequence
from either search receives one bounded global ED check. Templates within
winner ED plus one proceed to alias review in ED and sequence order. A competing
template must have multiple exact pair assignments including a different donor,
and its whole-read log likelihood must be within ln(50) of the winner or better.
`tested` records completion of this additional split check. `search_reason`
and `incomplete` distinguish a skipped check from exhaustion or an error.

Stable mode reviews a shortening raw-small move when short-arm median Phred is
below 14. The gain threshold is ln(10) plus the number of deleted bases times
ln(3 / e), with e estimated from local median Phred around the end-relative
split and floored at 0.005. When the pre-move winner was the major parent's
length, the stricter threshold is ln(10) + |delta| ln(4 / e) + ln(3).
These are heuristic deletion penalties. A risky move
can be rolled back only as a whole, after checking the original mixed review.
A rollback that would increase paired or projected counts, widen an axis, or
fill an interior projection gap sets `width_blocked` to true. The local ranges
stay active and `prior_ranges` preserves the full proposed rollback for audit.
`width_blocked` is false in all other cases.
`unstable_cut` flags uncertainty even when the ranked pair remains robust.
`action`, `prior_ranges`, and `local_move` describe the comparison.

Stable mode completes path propagation on the local coordinates first.
It then considers a coordinate correction for an eligible raw terminal call
with end-window median Phred below 20, insufficient gain or no offset, and a
winner one to three bases away from the major parent's length. An actual or
possible junction excludes coordinate changes. With the ordered pair fixed,
the left coordinate varies by up to six bases from a winning placement.
The right coordinate is determined by the major parent's length. A candidate
needs ED at least as good as the old winner and a whole-read log likelihood
gain of at least ln(2). Strong mapped or native contradictions veto the move.
The intact-parent, exact-alias, fragment, range and active competition checks
still apply. The winner keeps its full equivalent interval and all other
templates retain their placements. The audit includes old and active lengths,
scores, edit distances, previous ranges and the active score source.

Ranking, neighbor checks and coordinate checks share 128 distinct full-sequence
HMM fits per panel and read. Repeated templates reuse their cached scores.
An incomplete path review clears the robust assignment and retains any known
offset or competitive neighbor conflict. Reported neighbor intervals in an
incomplete search are the best among the templates scored. Coordinate-only exhaustion
retains the local coordinates and the completed path assessment and records
`position_incomplete` and `position_reason`.
The neighbor report displays at most 128 pair-specific paths. The existing
local and active verification stages retain their own budgets. Terminal
assessment and sensitivity use the active coordinates. For a changed placement
the decision call uses the same historical acceptance and strict-call rules as
local mode. Flagged terminal results suppress strong support and retain any
selected coordinate as a provisional `terminal.ranked_point`. This also applies
when a correction or rollback changes the active coordinates. Summary counts include confidence
labels, stability actions, incomplete reviews and unstable cuts.
