# Exploratory compact-tract competition and soft arm evidence

`--burst-competition` enables joint-arm review and then checks each direct cross call,
including calls with unresolved parent identities. `--soft-arms` additionally enables
distributed quality-weighted markers in joint review. Both flags require direct
predictions and offset review. Each panel undergoes review before sensitivity checks.

The compact competitor replaces one 2–9 base tract on an intact parent within one
edit of the nearest intact fit. The switch must improve on the nearest intact ED by
0–8 edits, inclusive. Forward and reversed global alignment paths supply anchored
windows with mismatching ends and at most one identical base in the direct,
equal-length comparison. Shifted matches inside balanced local indels are allowed.
The maximum absolute read–parent length difference is 1.5% of read length,
rounded down and bounded to 3–12 bases. All mapped Q7+ support for any reported
switch over the candidate parent must fall inside the tract. When all such sites
are absent, each resolved switch sequence must have a compatible short arm within
10 read bases of the tract. Unresolved parent identities use the ED and HMM gates.

A candidate must save at least two parent edits and fit at least as closely as the
switch by global ED. Candidates within one edit of the best surviving fit receive
quality-aware HMM scoring. For a raw switch likelihood, the comparison uses the
smallest ED tied at the top likelihood in `ranks`, falling back to `best_ed` if
unavailable. Its HMM drift is `max(8, abs(length_difference)+8, min(32, ED+4))`.
Joint and offset comparisons use `max(12, abs(length_difference)+8, min(40, ED+4))`.
The relative complexity
penalty is `ln(5) + tract_length * ln(3)`. A penalized score within `ln(3)` of the
switch or higher makes the call ambiguous. `final.burst` records the comparison,
including zero-based half-open coordinates and the prior decision on a changed call.
Prior offset point, evidence and gain are retained in `final.burst.baseline`.
`summary.json` counts burst statuses on the primary panel.

Soft arm evidence uses stable parental differences at Q7 or higher. Adjacent sites
at most three bases apart form a cluster. Each cluster contributes signed log odds
bounded by ±ln(30). Acceptance requires two positive clusters, supporting positions
spanning at least six bases, and total evidence of at least ln(100). A second
view compares bases at equal distances from the same outer edge within the short
arm, using winner-to-read coordinates shared by forward and reversed alignments.
Either view can satisfy the soft fallback independently. The native view also
requires three Q7+ supporting bases and a gain of at least three edits over the
null. A Q15+ base supporting the major parent in either view vetoes the fallback.
The relaxed ED path requires improvements of at least
4, 2 and 1 edits against intact, null and old fits respectively, plus a valid old
likelihood and an improvement of at least ln(100).

These rules express competition between sequence explanations. They provide neither
a calibrated error probability nor evidence of molecular origin. Alignment ties,
unresolved placements and search caps limit sensitivity. Inspect `reason`, the
number of HMM fits (`tested`), and the two ED and likelihood comparisons when
reviewing a changed call.
