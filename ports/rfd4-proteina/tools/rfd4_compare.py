"""Compare two directories of RFD4-Proteina output.

    rfd4_compare.py A B [--quiet]

RFD4-Proteina stamps the run's wall clock and the invoking user into every CIF it writes:

    _entry.date     2026-11-23
    _entry.time     06:34:58
    _entry.author   unknown_user

So two bitwise-identical designs NEVER match on raw bytes. A validation that compares image
output against native output byte for byte therefore fails 100 % of the time unless those
three fields are excluded -- which is the whole reason this tool exists rather than `cmp`.

The report gives both numbers, always:
  design  = sha256 of the file with those three lines removed  -- the question that matters
  raw     = sha256 of the file as written                      -- expected to differ

Exit status is 0 when every shared file matches on `design`, 1 otherwise.
"""

import hashlib
import pathlib
import sys

VOLATILE_PREFIXES = ("_entry.date", "_entry.time", "_entry.author")


def canonical_bytes(path: pathlib.Path) -> bytes:
    kept = [
        line
        for line in path.read_bytes().split(b"\n")
        if not any(line.startswith(p.encode()) for p in VOLATILE_PREFIXES)
    ]
    return b"\n".join(kept)


def design_digest(path: pathlib.Path) -> str:
    return hashlib.sha256(canonical_bytes(path)).hexdigest()


def raw_digest(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(root: pathlib.Path) -> dict[str, pathlib.Path]:
    """Generated CIFs under *root*, keyed by path relative to root."""
    found = {}
    for path in sorted(root.rglob("*.cif")):
        if path.is_file():
            found[str(path.relative_to(root))] = path
    return found


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    quiet = "--quiet" in sys.argv[1:]
    if len(args) != 2:
        print(__doc__)
        return 2
    a_root, b_root = pathlib.Path(args[0]), pathlib.Path(args[1])
    for root in (a_root, b_root):
        if not root.is_dir():
            print(f"not a directory: {root}")
            return 2

    a_files, b_files = collect(a_root), collect(b_root)
    shared = sorted(set(a_files) & set(b_files))
    only_a = sorted(set(a_files) - set(b_files))
    only_b = sorted(set(b_files) - set(a_files))

    if not shared:
        print(f"no CIF filenames in common ({len(a_files)} vs {len(b_files)} file(s))")
        return 1

    same_design = same_raw = 0
    for name in shared:
        a_d, b_d = design_digest(a_files[name]), design_digest(b_files[name])
        a_r, b_r = raw_digest(a_files[name]), raw_digest(b_files[name])
        ok = a_d == b_d
        same_design += ok
        same_raw += a_r == b_r
        if not ok and not quiet:
            print(f"  DIFFER {name}\n    A design={a_d[:16]}\n    B design={b_d[:16]}")

    for name in only_a:
        print(f"  only in A: {name}")
    for name in only_b:
        print(f"  only in B: {name}")

    print(f"design: {same_design}/{len(shared)} identical")
    print(f"raw bytes: {same_raw}/{len(shared)} identical "
          f"(the CIF header carries the run's date, time and user; differing here is expected)")
    verdict = same_design == len(shared) and not only_a and not only_b
    print("RESULT: IDENTICAL" if verdict else "RESULT: DIFFER")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
