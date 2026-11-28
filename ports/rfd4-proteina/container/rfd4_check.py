"""Self-check for the RFD4-Proteina Setonix image.

    rfd4-proteina check [--no-gpu] [--design]

Sections, each printed with a verdict; a failure anywhere exits non-zero:

  versions   the interpreter, torch, triton, and the upstream distribution at its pinned commit
  guards     THE CHECK THAT DEFINES THIS PORT. Every NVIDIA-only package must be ABSENT and every
             upstream fallback switched to torch. The port runs the base package with no CUDA
             extra; if cuequivariance or BioIR ever appear in the image, the numerics change
             silently and nothing else here would notice.
  entry      /usr/local/bin is first on PATH, so `rfd4-proteina` is this port's entry point and not
             the venv's upstream `rfd4-generate`. Two earlier images in this repository (opendde,
             protenix) shipped with a venv CLI shadowing the entry point; this section exists
             because of them.
  gpu        the GCDs, and where every GPU library was loaded from -- all must come from inside the
             image. Setonix's singularity binds the host ROCm only with --rocm, which this port
             must not be run with.
  design     (--design) one 100-residue monomer end to end, checking the backbone geometry of the
             result: median CA-CA near 3.8 A.
"""

import argparse
import importlib
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(os.environ.get("RFD4_ROOT", "/opt/rfd4"))

# Must NOT be importable: each is a CUDA-only package whose absence selects a torch fallback.
MUST_BE_ABSENT = [
    "cuequivariance_torch",
    "cuequivariance_ops_torch",
    "bionemo_ir",
    "apex",
]

failures: list[str] = []


def section(name: str) -> None:
    print(f"\n=== {name} ===")


def ok(msg: str) -> None:
    print(f"  OK   {msg}")


def bad(msg: str) -> None:
    print(f"  FAIL {msg}")
    failures.append(msg)


def check_versions() -> None:
    section("versions")
    print(f"  python {sys.version.split()[0]}")
    try:
        import torch

        print(f"  torch {torch.__version__}  hip {torch.version.hip}")
        if "rocm" not in torch.__version__:
            bad(f"torch is not a ROCm build: {torch.__version__}")
        else:
            ok(f"torch is a ROCm build ({torch.__version__})")
    except Exception as exc:  # noqa: BLE001
        bad(f"import torch: {type(exc).__name__}: {exc}")
    for mod in ("triton", "rfproteina", "atomworks", "biotite", "tmol"):
        try:
            m = importlib.import_module(mod)
            print(f"  {mod} {getattr(m, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001
            bad(f"import {mod}: {type(exc).__name__}: {exc}")
    for stamp in ("source.txt", "stock.txt"):
        p = ROOT / stamp
        if p.is_file():
            print(f"  {p.name}: {p.read_text().strip()}")
        else:
            bad(f"missing {p}")


def check_guards() -> None:
    section("guards: the CUDA-only packages must be absent")
    for mod in MUST_BE_ABSENT:
        try:
            importlib.import_module(mod)
            bad(f"{mod} IS INSTALLED -- this port runs the base package with no CUDA extra; "
                "its presence changes which kernels run")
        except ImportError:
            ok(f"{mod} absent")
        except Exception as exc:  # noqa: BLE001
            ok(f"{mod} unusable ({type(exc).__name__}) -- treated as absent, as upstream does")

    try:
        from rfproteina.nn.modules.pair_bias_attn import CUET_AVAILABLE
        from rfproteina.nn.modules.triangle import SHOULD_USE_CUEQUIVARIANCE

        if SHOULD_USE_CUEQUIVARIANCE:
            bad("SHOULD_USE_CUEQUIVARIANCE is True -- the fused triangle path would be used")
        else:
            ok("SHOULD_USE_CUEQUIVARIANCE False (vanilla torch triangle ops)")
        if CUET_AVAILABLE:
            bad("CUET_AVAILABLE is True -- the fused attention path would be used")
        else:
            ok("CUET_AVAILABLE False (SDPA attention)")
    except Exception as exc:  # noqa: BLE001
        bad(f"reading the cuEquivariance switches: {type(exc).__name__}: {exc}")

    # The lock must stay free of CUDA wheels; a drifted rebuild is caught here, not in a design run.
    lock = ROOT / "environment" / "image-freeze.txt"
    if lock.is_file():
        def is_cuda_package(line: str) -> bool:
            """True for a CUDA-only distribution line (comments and blanks are not lines here)."""
            name = line.lower().split("==")[0].strip()
            if name.startswith("cuda"):
                return True
            return any(k in name for k in ("nvidia", "cuequivariance", "tmol-ops", "bionemo"))

        badlines = [
            ln.strip()
            for ln in lock.read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#") and is_cuda_package(ln)
        ]
        if badlines:
            bad(f"CUDA packages in the image freeze: {badlines}")
        else:
            ok("image freeze carries no CUDA wheels")
    else:
        bad(f"missing {lock}")


def check_entry() -> None:
    section("entry point")
    found = subprocess.run(["sh", "-c", "command -v rfd4-proteina"], capture_output=True, text=True)
    path = found.stdout.strip()
    if path == "/usr/local/bin/rfd4-proteina":
        ok(f"rfd4-proteina resolves to {path}")
    else:
        bad(f"rfd4-proteina resolves to {path!r}, not /usr/local/bin/rfd4-proteina")
    gen = subprocess.run(["sh", "-c", "command -v rfd4-generate"], capture_output=True, text=True)
    print(f"  upstream rfd4-generate: {gen.stdout.strip() or '(not on PATH)'}")


def check_gpu() -> None:
    section("gpu")
    import torch

    if not torch.cuda.is_available():
        bad("torch reports no GPU (run the image on a GPU node, WITHOUT --rocm)")
        return
    n = torch.cuda.device_count()
    ok(f"{n} GCD(s) visible: {torch.cuda.get_device_name(0)}")
    for i in range(n):
        try:
            a = torch.randn(256, 256, device=f"cuda:{i}")
            torch.mm(a, a).sum().item()
            ok(f"matmul on cuda:{i}")
        except Exception as exc:  # noqa: BLE001
            bad(f"matmul on cuda:{i}: {type(exc).__name__}: {exc}")

    # Every GPU library must come from inside the image.
    try:
        maps = pathlib.Path("/proc/self/maps").read_text()
        outside = sorted({
            ln.split()[-1]
            for ln in maps.splitlines()
            if any(k in ln for k in ("libamdhip64", "librocblas", "libhipblas", "libMIOpen", "libhsa-runtime"))
            and not (ln.split()[-1].startswith("/opt/") or ln.split()[-1].startswith("/usr/local/"))
        })
        if outside:
            bad(f"GPU libraries loaded from OUTSIDE the image (do not pass --rocm): {outside}")
        else:
            ok("every GPU library loaded from inside the image")
    except Exception as exc:  # noqa: BLE001
        print(f"  (could not read /proc/self/maps: {type(exc).__name__}: {exc})")


def check_design(tmp: pathlib.Path) -> None:
    section("design: one 100-residue monomer end to end")
    stock = ROOT / "stock"
    inp = stock / "data/benchmarks/monomer/monomer-short.cif.zst"
    if not inp.is_file():
        bad(f"missing benchmark input {inp}")
        return
    out = tmp / "check_design"
    cmd = [
        str(ROOT / "venv/bin/rfd4-generate"),
        "inference_experiment=quickstart",
        f"inputs={inp}",
        "num_replicates=1",
        "seed=42",
        f"out_dir={out}",
    ]
    print(f"  running: rfd4-generate ... out_dir={out}")
    res = subprocess.run(cmd, cwd=stock, capture_output=True, text=True)
    if res.returncode != 0:
        bad(f"rfd4-generate exited {res.returncode}")
        print("  --- last lines of stderr")
        print("\n".join(res.stderr.splitlines()[-20:]))
        return
    cifs = sorted(out.rglob("*_generated.cif"))
    if not cifs:
        bad("rfd4-generate wrote no design")
        return
    ok(f"wrote {len(cifs)} design(s)")
    try:
        import numpy as np
        from biotite.structure.io.pdbx import CIFFile, get_structure

        struct = get_structure(CIFFile.read(str(cifs[0])), model=1)
        ca = struct[struct.atom_name == "CA"]
        d = np.linalg.norm(ca.coord[1:] - ca.coord[:-1], axis=-1)
        median = float(np.median(d))
        frac = float(((d > 3.6) & (d < 4.0)).mean())
        print(f"  n_CA={len(ca)} median CA-CA={median:.2f} A  fraction in 3.6-4.0 A={frac:.2f}")
        if 3.6 <= median <= 4.0 and frac > 0.9:
            ok("the design is protein-like")
        else:
            bad(f"backbone geometry is wrong (median {median:.2f} A, {frac:.2f} in range)")
    except Exception as exc:  # noqa: BLE001
        bad(f"checking the geometry: {type(exc).__name__}: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(add_help=True, description=__doc__)
    ap.add_argument("--no-gpu", action="store_true", help="skip the GPU sections (build time)")
    ap.add_argument("--design", action="store_true", help="also generate one design (needs weights)")
    args = ap.parse_args()

    check_versions()
    check_guards()
    check_entry()
    if not args.no_gpu:
        check_gpu()
        if args.design:
            import tempfile

            with tempfile.TemporaryDirectory(prefix="rfd4-check-") as tmp:
                check_design(pathlib.Path(tmp))

    print()
    if failures:
        print(f"CHECK FAILED ({len(failures)}):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("CHECK OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
