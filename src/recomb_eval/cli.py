"""Infer assembly topology and reference-relative molecule fidelity from FASTQ."""

import argparse

from Bio import SeqIO

from .deconvolution import (
    bootstrap_confidence_intervals,
    deconvolve_base_error_free_rate,
    error_sensitivity_analysis,
    run_em_deconvolution,
)
from .error_model import (
    analyze_design_identifiability,
    calibrate_from_control,
    default_error_model,
    load_error_model,
    save_error_model,
)
from .io_preprocess import kmers, preprocess, reverse_read
from .likelihood_hmm import cache_evidence
from .reference import discover_denovo_references, dna, load_design_manifest
from .report import write_outputs


DEFAULT_MAX_READS = 20_000


class _ReadScopeError(ValueError):
    pass


def _resolve_read_scope(analysis_mode, max_reads):
    if max_reads is not None and max_reads < 0:
        raise _ReadScopeError("--max-reads must be zero or a positive integer")
    if analysis_mode is None:
        analysis_mode = "full" if max_reads == 0 else "posterior"
    if analysis_mode == "full":
        if max_reads not in (None, 0):
            raise _ReadScopeError("--analysis-mode full requires --max-reads 0 or an omitted cap")
        return analysis_mode, 0
    if analysis_mode == "posterior":
        if max_reads == 0:
            raise _ReadScopeError("--analysis-mode posterior requires a positive --max-reads cap")
        return analysis_mode, DEFAULT_MAX_READS if max_reads is None else max_reads
    raise _ReadScopeError("--analysis-mode must be posterior or full")


def run(args):
    analysis_mode, max_reads = _resolve_read_scope(
        getattr(args, "analysis_mode", None), getattr(args, "max_reads", None)
    )
    params = vars(args).copy()
    params.update(analysis_mode=analysis_mode, max_reads=max_reads)
    refs = (
        load_design_manifest(args.design, args.split_points, args.num_fragments)
        if args.mode == "design"
        else None
    )
    options = dict(
        flank5=args.flank5,
        flank3=args.flank3,
        min_len=args.min_len,
        max_len=args.max_len,
        workers=args.workers,
    )
    reads, stats = preprocess(
        args.fastq,
        **options,
        max_reads=max_reads,
        ref_sequences=[c.full_seq for c in refs.constructs] if refs else (),
    )
    if not reads:
        raise ValueError("No full-length reads passed preprocessing")
    if refs is None:
        unanchored = not (args.flank5 or args.flank3)
        refs = discover_denovo_references(
            reads, args.num_fragments, args.split_points, args.workers, unanchored=unanchored
        )
        if unanchored:
            words = set().union(*(kmers(c.full_seq) for c in refs.constructs))
            for i, r in enumerate(reads):
                reverse = reverse_read(r)
                if len(kmers(reverse.sequence) & words) > len(kmers(r.sequence) & words):
                    reads[i] = reverse
    if args.load_error_model:
        model = load_error_model(args.load_error_model)
    elif args.control_fastq:
        ref = None
        if args.control_ref:
            record = SeqIO.read(args.control_ref, "fasta")
            ref = dna(str(record.seq))
        controls, _ = preprocess(
            args.control_fastq, **options, max_reads=10000, ref_sequences=[ref] if ref else ()
        )
        model = calibrate_from_control(controls, ref, workers=args.workers)
    else:
        model = default_error_model(args.nominal_error_rate)
    if args.save_error_model and not args.load_error_model:
        save_error_model(model, args.save_error_model)
    ident = analyze_design_identifiability(refs, model)
    evidence = cache_evidence(reads, refs, args.workers)
    ratio = stats["full_length_rate"]
    em = run_em_deconvolution(evidence, refs, model, ratio)
    edit_cache = {}
    base = deconvolve_base_error_free_rate(
        reads, refs, model, em, edit_cache=edit_cache, workers=args.workers
    )
    ci = bootstrap_confidence_intervals(
        em["posteriors"],
        base["counts"],
        base["pmfs"],
        ratio,
        args.bootstrap,
        indices=base["in_bound_indices"],
        keys=base["keys"],
    )
    sensitivity = error_sensitivity_analysis(
        reads, refs, evidence, model, ratio, edit_cache=edit_cache, workers=args.workers
    )
    return write_outputs(
        args.out_dir, reads, refs, stats, model, ident, em, base, ci, sensitivity, params
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["design", "denovo"], required=True)
    p.add_argument("--fastq", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--design")
    p.add_argument("--num-fragments", type=int, default=5)
    p.add_argument("--split-points")
    p.add_argument("--control-fastq")
    p.add_argument("--control-ref")
    p.add_argument("--save-error-model", help="save the calibrated or default error model as JSON")
    p.add_argument("--load-error-model", help="reuse an error model from a JSON file")
    p.add_argument("--nominal-error-rate", type=float, default=10**-1.7)
    p.add_argument("--flank5")
    p.add_argument("--flank3")
    p.add_argument("--min-len", type=int)
    p.add_argument("--max-len", type=int)
    p.add_argument(
        "--analysis-mode", choices=("posterior", "full"),
        help="Read selection for the posterior fit. posterior (default) samples by FASTQ file. "
        "full uses every eligible full-length read and can increase runtime and memory use.",
    )
    p.add_argument(
        "--max-reads", type=int, metavar="N",
        help=f"Positive cap on eligible full-length reads in posterior mode (default {DEFAULT_MAX_READS:,}). "
        "Use 0 for full mode, either alone or with --analysis-mode full.",
    )
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--bootstrap", type=int, default=400)
    p.add_argument(
        "--audit-topology", action="store_true", default=argparse.SUPPRESS,
        help="write an independent per-slot Smith-Waterman audit of the analyzed reads",
    )
    args = p.parse_args(argv)
    if args.mode == "design" and not args.design:
        p.error("--design is required for design mode")
    if args.load_error_model and (args.control_fastq or args.control_ref):
        p.error("--load-error-model cannot be combined with --control-fastq or --control-ref")
    if args.control_ref and not args.control_fastq:
        p.error("--control-ref requires --control-fastq")
    if min(args.num_fragments, args.workers) < 1 or args.bootstrap < 0:
        p.error("Invalid fragment, worker or bootstrap count")
    if any(x is not None and x < 1 for x in (args.min_len, args.max_len)):
        p.error("Length bounds must be positive")
    try:
        summary = run(args)
    except _ReadScopeError as e:
        p.error(str(e))
    except (ValueError, OSError) as e:
        p.exit(1, f"recomb_eval: {e}\n")

    # Installed console scripts pass the return value to sys.exit().
    if argv is not None:
        return summary


if __name__ == "__main__":
    main()
