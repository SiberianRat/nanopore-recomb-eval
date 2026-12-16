"""Global quality-aware mosaic alignment on oriented query and donor sequences."""

from array import array
import ctypes as C
import math
import os
import sys
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from statistics import fmean

from .error_profile import ErrorProfileV3, validate_error_profile_v3


_IP = C.POINTER(C.c_int)
_LIMIT = (1 << 31) - 1


# Only the package location is constant. Recheck overrides and file existence
# on every dispatch, including after a build in the same Python session.
@lru_cache(maxsize=1)
def _bundled_lib_path() -> Path:
    name = "bplattice.dll" if sys.platform == "win32" else "libbplattice.so"
    return Path(__file__).resolve().parent / "_native" / name


def _resolve_lib_path() -> str | None:
    if "BP_LATTICE_LIB" in os.environ:
        return os.environ["BP_LATTICE_LIB"] or None
    bundled = _bundled_lib_path()
    return str(bundled) if bundled.is_file() else None


def has_lattice_accel() -> bool:
    return _resolve_lib_path() is not None


def _library(path, extended=False):
    # Resolve before caching so an explicit opt-out also works after a load.
    return _load_lattice(_resolve_lib_path() if path is None else path, extended)


@lru_cache(maxsize=4)
def _load_lattice(path, extended):
    if not path or not Path(path).is_absolute():
        raise RuntimeError("Build the bundled native library or set BP_LATTICE_LIB to its absolute path")
    sym = "bp_lattice_solve_ex" if extended else "bp_lattice_solve"
    try:
        lib = C.CDLL(path)
        fun = getattr(lib, sym)
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"Cannot load {sym} from {path!r}: {exc}") from exc
    args = [
        C.c_char_p, C.c_char_p, C.c_int, C.c_char_p, C.c_int,
        _IP, C.c_int, C.c_int, C.c_double, _IP, C.POINTER(C.c_double), _IP, _IP,
    ]
    if extended:
        args.extend([C.c_double] * 6)
    fun.argtypes = args
    fun.restype = C.c_int
    return fun


def _dna(value, label):
    if not isinstance(value, bytes) or not value:
        raise ValueError(f"{label} must be nonempty DNA bytes")
    value = value.upper()
    if value.translate(None, b"ACGTN"):
        raise ValueError(f"{label} contains a base outside ACGTN")
    return value


_DP = C.POINTER(C.c_double)
_BP = C.POINTER(C.c_uint8)


def _hmm_library(path=None):
    return _load_hmm(_resolve_lib_path() if path is None else path)


@lru_cache(maxsize=4)
def _load_hmm(path):
    if not path or not Path(path).is_absolute():
        return None
    try:
        lib = C.CDLL(path)
    except OSError:
        return None
    arm = getattr(lib, "bp_hmm_arm_affine", None)
    score = getattr(lib, "bp_hmm_single_parent_score", None)
    if arm is None or score is None:
        return None
    common = [C.c_char_p, C.c_char_p, C.c_int, C.c_char_p, C.c_int, C.c_int] + [_DP] * 8
    arm.argtypes = common + [_DP, _IP, _IP, _DP, C.c_int]
    score.argtypes = common + [_DP] * 4
    arm.restype = score.restype = C.c_int
    window = getattr(lib, "bp_hmm_cut_window_affine", None)
    if window is not None:
        parent = [C.c_char_p, C.c_int, C.c_int, _DP, _IP, _BP, C.c_int]
        window.argtypes = ([C.c_char_p, C.c_char_p, C.c_int, C.c_int] + parent * 2
                           + [C.c_int] * 3 + [C.c_double] * 4 + [_DP] * 10
                           + [_DP, _BP, _IP, _IP, _BP, _BP, _DP, _DP, _DP, _IP, _IP])
        window.restype = C.c_int
    return arm, score, window


def has_hmm_window_accel() -> bool:
    lib = _hmm_library()
    return lib is not None and lib[2] is not None


def has_hmm_accel() -> bool:
    """Check both optional symbols, including after a change of library path."""
    return _hmm_library() is not None


@lru_cache(maxsize=8)
def _hmm_buffers(profile):
    validate_error_profile_v3(profile)

    def table(rows):
        values = [v for row in rows for v in row]
        return (C.c_double * len(values))(*values)

    return (table(profile.p_match), table(profile.p_sub), table(profile.p_ins_open),
            table([profile.p_ins_ext]), table([profile.p_del_open]), table([profile.p_del_ext]),
            table(profile.sub_matrix), table([profile.ins_base_probs]),
            table(profile.expected_nll), table(profile.var_nll))


def _hmm_args(seq, qual, parent, profile, drift):
    lib = _hmm_library()
    if lib is None:
        raise RuntimeError("No native Pair-HMM available")
    if not all(isinstance(x, bytes) for x in (seq, qual, parent)) or len(seq) != len(qual):
        raise ValueError("Expected DNA bytes and matching quality bytes")
    if type(drift) is not int or not 1 <= drift <= (_LIMIT - 1) // 2 or max(len(seq), len(parent)) >= _LIMIT:
        raise ValueError("Invalid Pair-HMM band or sequence length")
    return lib[:2], (seq, qual, len(seq), parent, len(parent), drift, *_hmm_buffers(profile))


def _check_hmm(status):
    if status == -2:
        raise MemoryError("Insufficient memory for native Pair-HMM")
    if status == -1:
        raise ValueError("Invalid native Pair-HMM input")
    if status:
        raise RuntimeError(f"Native Pair-HMM failed with status {status}")


def hmm_arm_affine_cpp(seq, qual, parent, profile, drift):
    """Return scaled prefix rows in the Python affine arm format."""
    (arm, _), args = _hmm_args(seq, qual, parent, profile, drift)
    rows, stride = len(seq) + 1, 2 * drift + 1
    scales = (C.c_double * rows)()
    lo, hi = (C.c_int * rows)(), (C.c_int * rows)()
    weights = (C.c_double * (rows * stride))()
    _check_hmm(arm(*args[:-2], scales, lo, hi, weights, stride))
    if not seq:  # The Python generator special-cases an empty arm.
        return [(0.0, {0: 1.0})]
    result = []
    for i in range(rows):
        start = i * stride
        row = weights[start:start + max(0, hi[i] - lo[i] + 1)]
        result.append((scales[i], {lo[i] + k: w for k, w in enumerate(row) if w > 0.0}))
    return result


def hmm_single_parent_score_cpp(seq, qual, parent, profile, drift=24):
    """Return log likelihood and goodness of fit using just two band rows."""
    (_, score), args = _hmm_args(seq, qual, parent, profile, drift)
    ll, z = C.c_double(), C.c_double()
    _check_hmm(score(*args, C.byref(ll), C.byref(z)))
    return ll.value, z.value


def hmm_cut_window_affine_cpp(seq, qual, drift, lp, origin, lc, lb_set, rp, limit, rc, rb_set,
                              lo_off, hi_off, kind, ret_t, skip_t, axis_factor, junction_hpd_mass, profile):
    """Return valid cut details keyed by window offset, GoF moments and native HPD flags."""
    lib = _hmm_library()
    if lib is None or lib[2] is None:
        raise RuntimeError("No native Pair-HMM window available")
    if (not all(isinstance(x, bytes) for x in (seq, qual, lp, rp)) or len(seq) != len(qual)
            or not 0 <= lo_off <= hi_off <= len(seq) or not 0 <= origin <= len(lp)
            or not 0 <= limit <= len(rp) or not 1 <= drift <= _LIMIT - len(seq)
            or max(len(lp), len(rp)) >= _LIMIT):
        raise ValueError("Invalid Pair-HMM window")

    def side(parent, start, step, coords, boundaries):
        span = min(len(seq) + drift, len(parent) - start if step == 1 else start)
        axis, offsets = zip(*(coords[start + step*j] for j in range(span + 1)))
        flags = (C.c_uint8 * (len(parent) + 1))()
        for pos in boundaries:
            if 0 < pos < len(parent):
                flags[pos] = 1
        return (parent, len(parent), start, (C.c_double * (span+1))(*axis),
                (C.c_int * (span+1))(*(-2**31 if d is None else d for d in offsets)), flags, span)

    size = hi_off - lo_off + 1
    lm, frac = (C.c_double * size)(), (C.c_double * size)()
    valid, coherent, boundary = ((C.c_uint8 * size)() for _ in range(3))
    lv, rv = (C.c_int * size)(), (C.c_int * size)()
    mu, var, bnd, internal = C.c_double(), C.c_double(), C.c_int(), C.c_int()
    _check_hmm(lib[2](
        seq, qual, len(seq), drift, *side(lp, origin, 1, lc, lb_set), *side(rp, limit, -1, rc, rb_set),
        lo_off, hi_off, {"return": -1, "ordered": 0, "skip": 1}[kind],
        ret_t, skip_t, axis_factor, junction_hpd_mass, *_hmm_buffers(profile),
        lm, valid, lv, rv, coherent, boundary, frac, C.byref(mu), C.byref(var),
        C.byref(bnd), C.byref(internal)))
    details = {
        lo_off + k: dict(log_mass=lm[k], native=[lv[k], rv[k]], coherent=bool(coherent[k]),
                         boundary=bool(boundary[k]), pure_j_frac=frac[k])
        for k in range(size) if valid[k]
    }
    return details, mu.value, var.value, bool(bnd.value), bool(internal.value)


@lru_cache(maxsize=4)
def _poa_library(path):
    if not path or not Path(path).is_absolute():
        return None
    try:
        align = C.CDLL(path).bp_poa_align_dag
    except (OSError, AttributeError):
        return None
    align.argtypes = ([C.c_int, C.c_int, C.c_char_p] + [_IP] * 7
                      + [C.c_int, C.c_char_p] + [C.c_int] * 5 + [_IP])
    align.restype = C.c_int
    return align


def has_poa_accel() -> bool:
    return _poa_library(_resolve_lib_path()) is not None


def poa_align_dag_cpp(bases, positions, columns, predecessors, ends, seq, band,
                      gap_pen=4, match_score=2, mismatch_pen=3):
    """Pack the graph in insertion order so ties match the Python traceback."""
    align = _poa_library(_resolve_lib_path())
    if align is None:
        raise RuntimeError("No native POA available")
    nodes = len(bases)
    if (len(positions) != nodes or len(predecessors) != nodes or not isinstance(seq, bytes)
            or max(nodes, len(seq)) >= _LIMIT or not 0 <= band <= _LIMIT):
        raise ValueError("Invalid POA dimensions")

    def ints(values):
        a = array("i", values)
        return (C.c_int * len(a)).from_buffer(a)

    def csr(groups):
        data, offsets = array("i"), array("i", [0])
        for group in groups:
            data.extend(group)
            offsets.append(len(data))
        return offsets, data

    offsets, vertices = csr(column.values() for column in columns)
    pred_offsets, preds = csr(predecessors)
    if len(vertices) != nodes - 1:
        raise ValueError("Invalid POA columns")
    col_ids = [0] * nodes
    for col, column in enumerate(columns):
        for v in column.values():
            col_ids[v] = col
    mapping = (C.c_int * len(seq))()
    status = align(nodes, len(columns), bytes(bases), ints(positions), ints(col_ids),
                   ints(offsets), ints(vertices), ints(pred_offsets), ints(preds), ints(ends),
                   len(ends), seq, len(seq), band, gap_pen, match_score, mismatch_pen, mapping)
    if status == -2:
        raise MemoryError("Insufficient memory for native POA")
    if status:
        raise ValueError(f"Invalid native POA alignment (status {status})")
    return [v if v >= 0 else None for v in mapping]


def derive_lattice_costs(profile: ErrorProfileV3) -> dict[str, float]:
    """Project the affine profile onto the six scalar lattice costs (nats).

    Use uniform means over the five contexts and 94 Q values (no exposure
    histogram is stored). With D = mean(del_open), S = (1-D)*mean(match),
    charge log(S/p) clamped to [1e-6, 40] for a transition of probability p.
    The shared gap pools insertion/deletion equally: p_open is the mean of
    (1-D)*mean(ins_open)/4 and D, p_extend the mean of ins_ext/4 and del_ext.
    The deletion-only loss uses the most persistent deletion context, with
    its opening probability weighted by the context prior 1/5. This is an
    approximation, since V3 has no separate structural loss process.
    Bound the Phred mismatch score by extrema over Q of log(3*M_q/Sub_q)
    using context means (common deletion survival cancels).
    """
    validate_error_profile_v3(profile)

    def cost(survival, probability):
        return max(1e-6, min(40., math.log(survival) - math.log(max(probability, 1e-300))))

    d = fmean(profile.p_del_open)
    survival = (1 - d) * fmean(map(fmean, profile.p_match))
    io = (1 - d) * fmean(map(fmean, profile.p_ins_open)) / 4
    ie = fmean(profile.p_ins_ext) / 4
    h = max(range(5), key=profile.p_del_ext.__getitem__)
    mismatches = [cost(fmean(m), fmean(s) / 3)
                  for m, s in zip(zip(*profile.p_match), zip(*profile.p_sub))]
    return dict(open_gap=cost(survival, (io + d) / 2),
                extend_gap=cost(survival, (ie + fmean(profile.p_del_ext)) / 2),
                open_loss=cost(survival, profile.p_del_open[h] / 5),
                extend_loss=cost(survival, profile.p_del_ext[h]),
                mismatch_min=min(mismatches), mismatch_max=max(mismatches))


_DEFAULT_COSTS = dict(open_gap=4.5, extend_gap=1.35, open_loss=11.0, extend_loss=0.045,
                      mismatch_min=2.0, mismatch_max=6.0)


def solve(
    seq,
    qual,
    refs,
    donors,
    penalty,
    *,
    open_gap=None,
    extend_gap=None,
    open_loss=None,
    extend_loss=None,
    mismatch_min=None,
    mismatch_max=None,
    profile=None,
):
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
    cost_params = (open_gap, extend_gap, open_loss, extend_loss, mismatch_min, mismatch_max)
    defaults = _DEFAULT_COSTS if profile is None else derive_lattice_costs(profile)
    cost_params = tuple(defaults[key] if v is None else v for key, v in zip(_DEFAULT_COSTS, cost_params))
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0
           for v in cost_params):
        raise ValueError("lattice gap and mismatch parameters must be positive finite numbers")
    open_gap, extend_gap, open_loss, extend_loss, mismatch_min, mismatch_max = map(float, cost_params)
    if mismatch_max < mismatch_min:
        raise ValueError("mismatch_max must be >= mismatch_min")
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
    extended = cost_params != tuple(_DEFAULT_COSTS.values())
    fun = _library(None, extended=extended)
    first = C.c_int()
    cost = C.c_double()
    events = (C.c_int * (5 * n))()
    loss = (C.c_int * (n + 1))()
    call_args = [
        seq, qual, n, b"".join(parts), bases, (C.c_int * len(widths))(*widths),
        len(donors), slots, penalty, C.byref(first), C.byref(cost), events, loss,
    ]
    if extended:
        call_args.extend([open_gap, extend_gap, open_loss, extend_loss, mismatch_min, mismatch_max])
    count = fun(*call_args)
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
