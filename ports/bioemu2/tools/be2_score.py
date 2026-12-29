"""Physical sanity and accuracy of a BioEmu2 output directory (samples.xtc + topology.cif, as save_frames writes them).

    python be2_score.py OUT [--ref REF.cif|.pdb] [--ref-chain A] [--json]

Per frame: CA RMSD to the reference after optimal superposition (residues paired by order within the chain; the reference keeps
altloc A / the first conformer only), consecutive CA-CA distances, heavy-atom clashes (pairs < 2.0 A more than three bonds apart
is approximated as: different residues not sequence-adjacent), and NaN/Inf. physicality.json's pass count when present.
"""
import argparse
import json
from pathlib import Path

import mdtraj as md
import numpy as np


def ca_coords_ref(path, chain):
    import biotite.structure as bs
    import biotite.structure.io as bsio

    arr = bsio.load_structure(str(path), model=1, altloc="first")
    arr = arr[(arr.atom_name == "CA") & bs.filter_amino_acids(arr)]
    if chain:
        arr = arr[arr.chain_id == chain]
    return arr.coord.astype(np.float64)


def kabsch_rmsd(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    e = (a**2).sum() + (b**2).sum() - 2 * s.sum()
    return float(np.sqrt(max(e, 0.0) / len(a)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--ref-chain")
    a = ap.parse_args()

    t = md.load(str(a.out / "samples.xtc"), top=str(a.out / "topology.cif"))
    xyz = t.xyz * 10.0
    r = {"frames": int(t.n_frames), "atoms": int(t.n_atoms), "finite": bool(np.isfinite(xyz).all())}
    ca = t.topology.select("name CA and protein")
    d = np.linalg.norm(np.diff(xyz[:, ca], axis=1), axis=-1)
    r["caca_median"] = float(np.median(d))
    r["caca_frac_3.6_4.0"] = float(((d > 3.6) & (d < 4.0)).mean())
    heavy = t.topology.select("not element H")
    res = np.array([t.topology.atom(i).residue.index for i in heavy])
    far = np.abs(res[:, None] - res[None, :]) > 1
    iu = np.triu_indices(len(heavy), 1)
    mask = far[iu]
    clashes = []
    for f in range(t.n_frames):
        p = xyz[f, heavy]
        dd = np.linalg.norm(p[:, None] - p[None, :], axis=-1)[iu][mask]
        clashes.append(int((dd < 2.0).sum()))
    r["clashes_per_frame"] = clashes
    if a.ref:
        ref = ca_coords_ref(a.ref, a.ref_chain)
        if len(ref) != len(ca):
            raise SystemExit(f"reference has {len(ref)} CA, samples {len(ca)}")
        r["ca_rmsd"] = [round(kabsch_rmsd(xyz[f, ca].astype(np.float64), ref), 3) for f in range(t.n_frames)]
        r["ca_rmsd_mean"] = float(np.mean(r["ca_rmsd"]))
    pj = a.out / "physicality.json"
    if pj.exists():
        p = json.loads(pj.read_text())
        frames = p["frames"] if isinstance(p, dict) and "frames" in p else p
        r["physicality"] = {s: sum(1 for x in frames if x.get("status") == s) for s in ("passed", "rejected", "not_checked")}
    print(json.dumps(r))


if __name__ == "__main__":
    main()
