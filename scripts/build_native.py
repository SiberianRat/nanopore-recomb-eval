"""Build or check the bundled breakpoint kernels for the current platform."""

import argparse
import ctypes
import importlib.util
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "recomb_eval"
WINDOWS = sys.platform == "win32"
DEFAULT_OUT = PACKAGE / "_native" / ("bplattice.dll" if WINDOWS else "libbplattice.so")
SYMBOLS = (
    "bp_lattice_solve", "bp_lattice_solve_ex", "bp_hmm_arm_affine",
    "bp_hmm_single_parent_score", "bp_hmm_cut_window_affine", "bp_poa_align_dag",
)


def compiler():
    if WINDOWS:
        if zig := shutil.which("zig"):
            return [zig, "c++"]
        if importlib.util.find_spec("ziglang") is not None:
            return [sys.executable, "-m", "ziglang", "c++"]
    for name in ("g++", "clang++"):
        if path := shutil.which(name):
            return [path]
    raise RuntimeError("No C++ compiler found. Install g++/clang++ or ziglang on Windows.")


def build(out):
    flags = ["-O3", "-shared", "-std=c++17", "-Wall", "-Wextra", "-Werror",
             "-ffp-contract=off" if WINDOWS else "-fPIC"]
    out.parent.mkdir(parents=True, exist_ok=True)
    # Keep import libraries and debug sidecars out of the Python package.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        target = Path(tmp) / out.name
        cmd = [*compiler(), *flags, str(PACKAGE / "bp_lattice.cpp"), "-o", str(target)]
        print(subprocess.list2cmdline(cmd), flush=True)
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        if result.stdout:
            print(result.stdout, end="")
        result.check_returncode()
        # Some driver/linker diagnostics are unaffected by -Werror.
        if re.search(r"\bwarning(?:\s+\w+)?:", result.stdout, re.IGNORECASE):
            raise RuntimeError("Native build produced warnings")
        target.replace(out)
    print("Build succeeded with 0 warnings")


def check(out):
    lib = ctypes.CDLL(str(out))
    missing = [name for name in SYMBOLS if not hasattr(lib, name)]
    if missing:
        raise RuntimeError("Missing native symbols: " + ", ".join(missing))
    print(f"Verified {out} ({len(SYMBOLS)} symbols): {', '.join(SYMBOLS)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--check-only", action="store_true", help="Check an existing library without compiling")
    args = parser.parse_args()
    out = args.out.resolve()
    try:
        if not args.check_only:
            build(out)
        check(out)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
