# Retrospective breakpoint junction review

Pass `--junction-odds K` to `bp_joint` with a finite `1 < K <= 100`.
Visible events with a localized point receive a `junction_review` annotation.
Omit the flag for the baseline sidecars. An infeasible review records `unavailable` and its reason.

Candidate native cuts combine one gapped parent alignment, corresponding design
boundaries with diagonal shifts of up to five bases, and proportional interior
positions within corresponding slots. Both parents' windows and vote anchors
constrain the fit. A junction requires both cuts to end the same numbered slot.

Each distinct complete hybrid receives its candidate members' mean column evidence.
The neutral fit shares that evidence equally among its members. The prior fit
multiplies each junction member's weight by K and renormalizes. Both project onto
read coordinates using the conditional read-cut distribution of each member.

`point` and inclusive `ranges` summarize the oriented read-cut marginal.
`native` gives the highest-mass native pair, breaking ties in ascending pair order.
`equiv` is its inclusive left-parent interval over both complete sequences.
Add `delta` to any left cut in that interval to recover the matching right cut.

`raw_call` describes the tie-inclusive 95% native set. J means all junctions,
I means all interiors, and B means both. `junctions` lists the one-based slot ends
in this candidate set. `map_j` describes the single native MAP. `j_mass` sums the
normalized candidate mass at junctions. `call` also considers full-sequence aliases.

`guarded` uses the neutral coordinates and summaries when the prior introduces a
junction MAP, gives a junction-only set without neutral junction-only support, or
selects a MAP hybrid with both junction and interior aliases. `reverted` records
that choice. A prior-only junction call becomes B in the guarded report.

All masses and support sets are conditional on the anchors, alignment, candidate
windows, visibility filter, and scoring model. The comparison measures sensitivity
to the junction prior. Empirical accuracy requires a separate truth-based evaluation.
