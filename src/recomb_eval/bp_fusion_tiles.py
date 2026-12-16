"""Capture Professor tile distances and verify read-ordered calls against its TSV."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from decimal import Decimal, InvalidOperation
from itertools import islice, zip_longest
from pathlib import Path


_CALL_FIELDS = ("status", "strand", "best_gene", "E_single", "E_split", "improvement",
                "chimeric", "geneA", "geneB", "junction")
_HEADER = ("read", *_CALL_FIELDS, "missing")
_DETECTOR = _CACHE = None


def build(call, genes, matrix, *, expected_slots: int | None = None):
    """Keep the original call, including abundance-ranked parents on gapped reads."""
    genes = list(genes)
    if any(not isinstance(gene, str) or not gene for gene in genes):
        raise ValueError("expected nonempty gene names")
    if genes != sorted(set(genes)):
        raise ValueError("matrix columns require unique genes in detector order")
    record = {key: getattr(call, key) for key in _CALL_FIELDS}
    record.update(insert_len=call.insert_len, missing=list(call.missing_slots or []),
                  genes=genes, matrix=None, leads=[], profile=[])
    if call.status in ("truncated", "concatemer"):
        if matrix is not None:
            raise ValueError(f"unexpected matrix for {call.status}")
        return record
    if matrix is None or len(matrix) < 2 or len(genes) < 2:
        raise ValueError("expected at least two slots and two genes")
    if expected_slots is not None and len(matrix) != expected_slots:
        raise ValueError(f"expected {expected_slots} slots")
    record["matrix"] = []
    indices = range(len(genes))
    for row in matrix:
        if len(row) != len(genes) or any(type(d) is not int or d < 0 for d in row):
            raise ValueError("invalid slot distance row")
        record["matrix"].append(list(row))
        first, second = sorted(indices, key=row.__getitem__)[:2]
        record["leads"].append([genes[first], row[first], row[second]])

    totals = [sum(column) for column in zip(*record["matrix"])]
    left = [0] * len(genes)
    for row in record["matrix"][:-1]:
        left = [a + b for a, b in zip(left, row)]
        right = [total - prefix for total, prefix in zip(totals, left)]
        left_two = sorted(indices, key=left.__getitem__)[:2]
        right_two = sorted(indices, key=right.__getitem__)[:2]
        cost, a, b = min((left[a] + right[b], a, b)
                         for a in left_two for b in right_two if a != b)
        record["profile"].append([genes[a], genes[b], cost])
    return record


def verify(r, tsv):
    """Raise on the first disagreement, naming the read and Professor column."""
    expected = {key: str(r[key]) for key in _CALL_FIELDS}
    expected.update(read=r["id"], chimeric=str(int(r["chimeric"])),
                    missing=";".join(map(str, r["missing"])))
    if set(tsv) != set(_HEADER):
        raise ValueError(f"{r['id']!r}: invalid Professor TSV columns")
    for key in _HEADER:
        actual = tsv[key]
        if key in ("E_single", "E_split", "improvement") and actual is not None:
            try:
                matches = Decimal(actual) == Decimal(expected[key])
            except InvalidOperation:
                matches = False
        else:
            matches = actual == expected[key]
        if not matches:
            raise ValueError(f"{r['id']!r}: {key} expected {expected[key]!r}, TSV has {actual!r}")


def _init(ref, fragments):
    from scfvrecomb import detect

    class CapturingDetector(detect.Detector):
        def _intact(self, insert, strand, slot_dist):
            self.matrix = slot_dist
            return super()._intact(insert, strand, slot_dist)

        def _gapped(self, insert, strand, slot_dist, missing):
            self.matrix = slot_dist
            return super()._gapped(insert, strand, slot_dist, missing)

    global _DETECTOR, _CACHE
    _DETECTOR = CapturingDetector(ref, fragments)
    _CACHE = detect._CACHE


def _work(job):
    identifier, sequence = job
    _DETECTOR.matrix = None
    if len(_CACHE) > 40_000:
        _CACHE.clear()
    call = _DETECTOR.classify(sequence.decode("ascii"))
    row = build(call, _DETECTOR.genes, _DETECTOR.matrix)
    row.update(id=identifier, length=len(sequence))
    return row


def _pairs(reads, reference):
    seen = set()
    for read, tsv in zip_longest(reads, reference):
        if read is None or tsv is None:
            raise ValueError("FASTQ and Professor TSV counts differ")
        identifier = read.read_id
        if isinstance(identifier, bytes):
            identifier = identifier.decode("utf-8")
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError(f"empty or duplicate FASTQ ID {identifier!r}")
        seen.add(identifier)
        yield (identifier, read.sequence), tsv


def main(argv=None):
    from . import bp_walk_cli as old

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ref", "fragments", "fastq", "professor", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    inputs = (args.ref, args.fragments, args.fastq, args.professor)
    if args.out.exists() and any(path.samefile(args.out) for path in inputs):
        parser.error("--out must be separate from the input files")
    with ExitStack() as stack:
        stream = stack.enter_context(args.professor.open(encoding="utf-8", newline=""))
        reader = csv.DictReader(stream, delimiter="\t")
        if tuple(reader.fieldnames or ()) != _HEADER:
            raise ValueError("invalid Professor TSV header")
        initargs = (str(args.ref), str(args.fragments))
        if args.workers == 1:
            _init(*initargs)
            pool = None
        else:
            pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=args.workers, initializer=_init, initargs=initargs))
        write = stack.enter_context(old.cli._out(args.out))
        pairs = _pairs(old.iter_fastq(args.fastq), reader)
        while batch := list(islice(pairs, 4 * args.workers)):
            jobs, references = zip(*batch)
            rows = map(_work, jobs) if pool is None else pool.map(_work, jobs)
            for row, reference in zip(rows, references, strict=True):
                verify(row, reference)
                write(row)


if __name__ == "__main__":
    main()
