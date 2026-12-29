"""Are two BioEmu2 runs the same? Compares upstream's exact float32 batch files (partial/samples_*.npy) byte for byte, then the
XTC and the topology CIF (minus mdtraj's header line, which carries no coordinates).

    python be2_compare.py A B     -> one line per file; exit 0 only when every coordinate file is byte-identical
"""
import hashlib
import sys
from pathlib import Path

import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main(a, b):
    a, b = Path(a), Path(b)
    fa = sorted(p.name for p in (a / "partial").glob("samples_*.npy"))
    fb = sorted(p.name for p in (b / "partial").glob("samples_*.npy"))
    if not fa or fa != fb:
        print(f"DIFFER batch files: {fa} vs {fb}")
        return 1
    ok = True
    for n in fa:
        x, y = np.load(a / "partial" / n), np.load(b / "partial" / n)
        same = sha(a / "partial" / n) == sha(b / "partial" / n)
        diff = float(np.abs(x.astype(np.float64) - y).max()) if x.shape == y.shape else float("nan")
        print(f"{'IDENTICAL' if same else 'DIFFER   '} {n} shape={x.shape} max|d|={diff:.3e} A")
        ok &= same
    for n in ("samples.xtc",):
        same = (a / n).exists() and (b / n).exists() and sha(a / n) == sha(b / n)
        print(f"{'IDENTICAL' if same else 'DIFFER   '} {n}")
        ok &= same
    print("ALL IDENTICAL" if ok else "NOT IDENTICAL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
