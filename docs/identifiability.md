# Reporting identifiability for frozen competitions

~~~sh
python -m recomb_eval.bp_identifiability --manifest design.tsv --predictions calls.jsonl.gz --out-dir review
~~~

Use the manifest supplied to the frozen competition and a new output directory. The CLI reads plain or gzip JSONL, selecting `stages.full` for staged rows. It publishes the completed directory by rename. Duplicate IDs, unknown parents and invalid cross coordinates fail the run.

`reports.jsonl.gz` contains one review per input ID. Join by ID to inspect the full frozen record. `summary.json` gives the row total, marginal counts for each raw and reviewed source and call, and the number of rows carrying each reason. A row can contribute several reasons.

For a cross source, each retained junction or internal placement defines a template using the first parent's prefix through interbase boundary L and the second parent's suffix starting at its native boundary R. Each template is compared end to end against every manifest parent within one base of its length. `alternatives` lists distinct parent and edit combinations across placements. Edit direction runs from parent to template. An exact match or a one-base substitution, insertion or deletion makes the cross assignment ambiguous.

An observed improvement of fewer than two edits over the best single parent also makes the assignment ambiguous. This threshold is a conservative warning. Only the template comparison establishes a rival within the specified distance. Missing scores or absent cross placements also prevent retention of a cross source.

`cross_placements` counts distinct ordered parent and native boundary combinations. Several placements can support a cross source while leaving donor identity or breakpoint position unresolved. Junction and internal calls describe geometry under a single-event model. A single-parent variant candidate retains its parent assignment and receives an ambiguous call because a read error can explain the observation.

Molecular origin remains unresolved for every read. The comparison covers the supplied parents, retained placements and one-edit neighborhood. It uses neither truth labels nor cluster counts. Independent tests and the held-out audit remain for the reviewer.
