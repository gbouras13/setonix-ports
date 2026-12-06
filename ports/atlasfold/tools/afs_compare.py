#!/usr/bin/env python3
"""Compare two AtlasFold output directories (stock's layout: <out>/<target>/<target>_seed-<s>_sample-<k>_model.cif, ..._confidence.json,
<target>_ranked_*, <target>_summary.csv, optional *_confidence.npz / distogram npz, done.txt).

    python afs_compare.py A B [--quiet] [--json OUT]      exit 0 only if every file in A and B is byte-identical (done.txt excluded)

Per file present in both:
  bytes   sha256 equal -> identical
  cif     when it differs: the _atom_site loop parsed, coordinates compared atom by atom (max |d|), CA RMSD without superposition,
          CA RMSD after Kabsch superposition, and the B-factor column (pLDDT) max |d|
  json    numbers compared leaf by leaf (max |d|, first differing key)
  csv     cells compared; numeric max |d|
  npz     every array exactly, else max |d|
A summary line per target: n files, identical, max CA RMSD (Kabsch). Standard library + numpy only.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys

import numpy as np

SKIP = {"done.txt"}
TOK = re.compile(r"'[^']*'|\"[^\"]*\"|\S+")


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def atom_site(path):
    lines = open(path).read().splitlines()
    cols, rows, i = [], [], 0
    while i < len(lines):
        if lines[i].startswith("_atom_site."):
            while i < len(lines) and lines[i].startswith("_atom_site."):
                cols.append(lines[i].split(".", 1)[1].strip())
                i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "_", "loop_")):
                rows.append(TOK.findall(lines[i]))
                i += 1
            break
        i += 1
    return {c: [r[j] for r in rows] for j, c in enumerate(cols)}


def kabsch_rmsd(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    e = max((a * a).sum() + (b * b).sum() - 2 * s.sum(), 0.0)
    return float(np.sqrt(e / len(a)))


def cif_diff(pa, pb):
    A, B = atom_site(pa), atom_site(pb)
    if not A or len(A.get("Cartn_x", [])) != len(B.get("Cartn_x", [])):
        return {"atoms": "differ in count or no _atom_site"}
    xa = np.array([A[k] for k in ("Cartn_x", "Cartn_y", "Cartn_z")], float).T
    xb = np.array([B[k] for k in ("Cartn_x", "Cartn_y", "Cartn_z")], float).T
    ca = np.array([n == "CA" for n in A.get("label_atom_id", A.get("auth_atom_id", []))])
    na, nb = int((~np.isfinite(xa)).any(1).sum()), int((~np.isfinite(xb)).any(1).sum())
    if na or nb:
        return {"nan_atoms_a": na, "nan_atoms_b": nb, "n_atoms": len(xa), "ca_rmsd": float("nan")}
    out = {"max_abs_d": float(np.abs(xa - xb).max()), "n_atoms": len(xa)}
    if ca.any():
        out["ca_rmsd_raw"] = float(np.sqrt(((xa[ca] - xb[ca]) ** 2).sum(1).mean()))
        out["ca_rmsd"] = kabsch_rmsd(xa[ca], xb[ca])
    if "B_iso_or_equiv" in A:
        out["bfac_max_d"] = float(np.abs(np.array(A["B_iso_or_equiv"], float) - np.array(B["B_iso_or_equiv"], float)).max())
    other = [c for c in A if c not in ("Cartn_x", "Cartn_y", "Cartn_z", "B_iso_or_equiv") and A[c] != B.get(c)]
    if other:
        out["other_cols"] = other[:5]
    return out


def leaves(x, pre=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{pre}.{k}" if pre else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{pre}[{i}]")
    else:
        yield pre, x


def json_diff(pa, pb):
    la, lb = dict(leaves(json.load(open(pa)))), dict(leaves(json.load(open(pb))))
    if la.keys() != lb.keys():
        return {"keys": "differ"}
    md, first = 0.0, None
    for k in la:
        a, b = la[k], lb[k]
        if a == b:
            continue
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            d = abs(a - b)
            if d > md:
                md = d
            first = first or k
        else:
            first = first or k
            md = float("inf")
    return {"max_abs_d": md, "first": first}


def csv_diff(pa, pb):
    ra = list(csv.reader(open(pa)))
    rb = list(csv.reader(open(pb)))
    if len(ra) != len(rb):
        return {"rows": "differ"}
    md, cols = 0.0, set()
    hdr = ra[0] if ra else []
    for x, y in zip(ra[1:], rb[1:]):
        for j, (a, b) in enumerate(zip(x, y)):
            if a == b:
                continue
            cols.add(hdr[j] if j < len(hdr) else j)
            try:
                md = max(md, abs(float(a) - float(b)))
            except ValueError:
                md = float("inf")
    return {"max_abs_d": md, "cols": sorted(map(str, cols))[:6]}


def npz_diff(pa, pb):
    a, b = np.load(pa), np.load(pb)
    out = {}
    for k in sorted(set(a.files) | set(b.files)):
        if k not in a.files or k not in b.files:
            out[k] = "missing"
        elif a[k].shape != b[k].shape:
            out[k] = "shape"
        elif not np.array_equal(a[k], b[k]):
            out[k] = float(np.abs(a[k].astype(float) - b[k].astype(float)).max())
    return out


def files(root):
    out = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f in SKIP:
                continue
            p = os.path.join(dp, f)
            out[os.path.relpath(p, root)] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args()
    fa, fb = files(args.a), files(args.b)
    common = sorted(fa.keys() & fb.keys())
    only = sorted(fa.keys() ^ fb.keys())
    per_target, report = {}, []
    for rel in common:
        tgt = rel.split(os.sep)[0]
        t = per_target.setdefault(tgt, {"n": 0, "same": 0, "ca_max": 0.0})
        t["n"] += 1
        if sha(fa[rel]) == sha(fb[rel]):
            t["same"] += 1
            continue
        ext = rel.rsplit(".", 1)[-1]
        d = {"cif": cif_diff, "json": json_diff, "csv": csv_diff, "npz": npz_diff}.get(ext, lambda a, b: {})(fa[rel], fb[rel])
        if "ca_rmsd" in d:
            t["ca_max"] = d["ca_rmsd"] if not np.isfinite(d["ca_rmsd"]) else max(t["ca_max"], d["ca_rmsd"])
        if d.get("nan_atoms_a") or d.get("nan_atoms_b"):
            t["nan_files"] = t.get("nan_files", 0) + 1
        report.append((rel, d))
    n = sum(t["n"] for t in per_target.values())
    same = sum(t["same"] for t in per_target.values())
    ident_t = sum(1 for t in per_target.values() if t["n"] == t["same"])
    cas = [t["ca_max"] for t in per_target.values()]
    verdict = "IDENTICAL" if same == n and not only and n else "DIFFER"
    print(f"COMPARE {args.a} vs {args.b}: {verdict} files {same}/{n} identical, targets {ident_t}/{len(per_target)} identical, "
          f"only-in-one {len(only)}, NaN cif files {sum(t.get('nan_files', 0) for t in per_target.values())}" + (f", CA RMSD (Kabsch, per-target max) median {np.median(cas):.4f} max {max(cas):.4f} A" if cas and verdict != "IDENTICAL" else ""))
    if not args.quiet:
        for rel in only[:10]:
            print(f"  ONLY {rel} in {'A' if rel in fa else 'B'}")
        for rel, d in report[:40]:
            print(f"  DIFF {rel} {json.dumps(d, default=str)[:300]}")
    if args.json:
        json.dump({"verdict": verdict, "files": n, "same": same, "only": only, "targets": per_target,
                   "diffs": [{"file": r, **{k: (v if not isinstance(v, float) or np.isfinite(v) else str(v)) for k, v in d.items()}} for r, d in report]},
                  open(args.json, "w"), indent=1, default=str)
    return 0 if verdict == "IDENTICAL" else 1


if __name__ == "__main__":
    sys.exit(main())
