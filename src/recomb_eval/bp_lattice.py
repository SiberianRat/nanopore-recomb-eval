"""Global quality-aware mosaic alignment on oriented query and donor sequences."""

import ctypes as C
import math
import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path


_IP = C.POINTER(C.c_int)
_LIMIT = (1 << 31) - 1


@lru_cache(maxsize=1)
def _library(path):
    if not path or not Path(path).is_absolute():
        raise RuntimeError("Set BP_LATTICE_LIB to the absolute path of libbplattice.so")
    try:
        lib = C.CDLL(path)
        fun = lib.bp_lattice_solve
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"Cannot load bp_lattice_solve from {path!r}: {exc}") from exc
    fun.argtypes = [
        C.c_char_p, C.c_char_p, C.c_int, C.c_char_p, C.c_int,
        _IP, C.c_int, C.c_int, C.c_double, _IP, C.POINTER(C.c_double), _IP, _IP,
    ]
    fun.restype = C.c_int
    return fun


def _dna(value, label):
    if not isinstance(value, bytes) or not value:
        raise ValueError(f"{label} must be nonempty DNA bytes")
    value = value.upper()
    if value.translate(None, b"ACGTN"):
        raise ValueError(f"{label} contains a base outside ACGTN")
    return value


def solve(seq, qual, refs, donors, penalty):
    """Return minimum cost, donor runs, switch cuts and oriented deletion joins."""
    seq = _dna(seq, "seq")
    if not isinstance(qual, bytes) or len(qual) != len(seq):
        raise ValueError("qual must be bytes of the same length as seq")
    if min(qual) < 33 or max(qual) > 126:
        raise ValueError("qual must contain printable Phred+33 bytes")
    if isinstance(penalty, bool) or not isinstance(penalty, (int, float)):
        raise ValueError("penalty must be a positive finite number")
    penalty = float(penalty)
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("penalty must be a positive finite number")
    if not isinstance(refs, Mapping) or not isinstance(donors, (list, tuple)) or not donors:
        raise ValueError("supply a reference mapping and a nonempty ordered donor list")
    if any(not isinstance(d, str) for d in donors) or len(set(donors)) != len(donors):
        raise ValueError("donor IDs must be unique strings")

    parts, widths = [], []
    slots = None
    for name in donors:
        try:
            ref = refs[name]
            part = _dna(ref.full_seq, name)
            coords = ref.split_coords
        except (KeyError, AttributeError) as exc:
            raise ValueError(f"missing reference or reference fields for {name!r}") from exc
        if not isinstance(coords, (tuple, list)) or not coords:
            raise ValueError(f"missing aligned slots for {name!r}")
        if slots is None:
            slots = len(coords)
        if len(coords) != slots:
            raise ValueError("selected references must have the same number of slots")
        pos = 0
        for pair in coords:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"invalid slot coordinate pair for {name!r}")
            lo, hi = pair
            if type(lo) is not int or type(hi) is not int:
                raise ValueError("slot coordinates must be integers")
            if lo != pos or hi <= lo or hi > len(part):
                raise ValueError(f"invalid or noncontiguous slot for {name!r}")
            widths.append(hi - lo)
            pos = hi
        if pos != len(part):
            raise ValueError(f"slots do not cover {name!r}")
        parts.append(part)

    n = len(seq)
    bases = sum(map(len, parts))
    if n >= _LIMIT or bases + len(donors) >= _LIMIT:
        raise OverflowError("alignment exceeds native index range")
    fun = _library(os.environ.get("BP_LATTICE_LIB"))
    first = C.c_int()
    cost = C.c_double()
    events = (C.c_int * (5 * n))()
    loss = (C.c_int * (n + 1))()
    count = fun(
        seq, qual, n, b"".join(parts), bases, (C.c_int * len(widths))(*widths),
        len(donors), slots, penalty, C.byref(first), C.byref(cost), events, loss,
    )
    if count == -2:
        raise MemoryError("insufficient memory for the breakpoint lattice")
    if count < 0:
        raise RuntimeError(f"native breakpoint lattice failed with status {count}")
    runs = [donors[first.value]]
    out = []
    for k in reversed(range(count)):
        point, left, right, x, y = events[5 * k:5 * k + 5]
        out.append(dict(left=donors[left], right=donors[right], point=point, native=[x, y]))
        runs.append(donors[right])
    return dict(cost=cost.value, donors=runs, events=out,
                joins=[i for i, length in enumerate(loss) if length >= 8])
