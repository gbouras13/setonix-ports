"""Run stock BioEmu2 through its own Python API and keep what a byte comparison and a timing need.

    python be2_run.py --system X.yaml|--pdb-id ID --mode structure|equilibrium --num-samples N [--batch-size B] [--seed S]
                      [--precision bf16-mixed] [--matmul-precision high] [--compile-denoiser] [--warm] --out DIR

Upstream's EmuSession does the work (load_model -> embed -> sample); nothing of the model is reimplemented here. What this adds:
  - partial_dir=DIR/partial: upstream's own resumable-batch files, the exact float32 coordinates of every batch (samples_*.npy);
    the XTC that save_frames writes is quantised to 1e-3 nm and would hide a small difference;
  - save_frames(DIR): samples.xtc + topology.cif, as the CLI writes them; physicality.json from check_physicality;
  - timing.json: load, embed (trunk) and sampling seconds, per batch, and the peak device memory. With --warm, one extra unseeded
    1-sample, 2-step call runs first (outside the timings, outputs discarded) so the timed calls see warm kernels.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from bioemu2 import EmuSession, System, check_physicality, load_model, save_frames
from bioemu2.sampling import sampler_from_preset


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--system", type=Path)
    src.add_argument("--pdb-id")
    ap.add_argument("--mode", choices=["structure", "equilibrium"], default="structure")
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-steps", type=int)
    ap.add_argument("--precision", default="bf16-mixed")
    ap.add_argument("--matmul-precision", default="high")
    ap.add_argument("--compile-denoiser", action="store_true")
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--no-physicality", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=False)
    t = {}
    t0 = time.perf_counter()
    system = System.from_yaml(a.system) if a.system else System.from_pdb_id(a.pdb_id)
    t["system_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    model = load_model(precision=a.precision, matmul_precision=a.matmul_precision, compile_denoiser=a.compile_denoiser)
    _sync()
    t["load_s"] = time.perf_counter() - t0

    emu = EmuSession(system, model=model, mode=a.mode)
    t0 = time.perf_counter()
    _ = emu.msa
    t["msa_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    emu._get_embedding()
    _sync()
    t["embed_s"] = time.perf_counter() - t0

    sampler = sampler_from_preset("edm", mode=a.mode)
    if a.num_steps:
        sampler = sampler_from_preset("edm", mode=a.mode, num_steps=a.num_steps)
    if a.warm:
        t0 = time.perf_counter()
        emu.sample(1, sampler=sampler_from_preset("edm", mode=a.mode, num_steps=2), progress=False)
        _sync()
        t["warm_s"] = time.perf_counter() - t0

    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t0 = time.perf_counter()
    traj = emu.sample(a.num_samples, batch_size=a.batch_size, sampler=sampler, seed=a.seed, progress=False,
                      partial_dir=a.out / "partial")
    _sync()
    t["sample_s"] = time.perf_counter() - t0
    t["samples_per_hour_sampling"] = a.num_samples / t["sample_s"] * 3600.0
    if torch.cuda.is_available():
        t["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        t["device"] = torch.cuda.get_device_properties(0).gcnArchName if torch.version.hip else torch.cuda.get_device_name(0)

    xyz = np.asarray(traj.xyz)
    t["n_atoms"] = int(xyz.shape[1])
    t["n_frames"] = int(xyz.shape[0])
    t["finite"] = bool(np.isfinite(xyz).all())
    save_frames(traj, a.out)
    if not a.no_physicality:
        rep = check_physicality(traj, system=system)
        rep.save(a.out / "physicality.json")
    t["args"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    t["torch"] = torch.__version__
    (a.out / "timing.json").write_text(json.dumps(t, indent=2))
    print(json.dumps({k: v for k, v in t.items() if k != "args"}))


if __name__ == "__main__":
    main()
