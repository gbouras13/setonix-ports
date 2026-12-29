"""Self-check for the BioEmu2 Setonix image.

    bioemu2 check [--no-gpu] [--sample]

Sections, each printed with a verdict; a failure anywhere exits non-zero:

  versions   the interpreter, torch, triton, and upstream's distribution at its pinned commit
  boot       THE SECTION THAT DEFINES THIS PORT. Both boot fixes must be ARMED and must have taken effect:
             `capgate` (the CUDA-only capability gate, which otherwise refuses every AMD card) and
             `trimul` (the checkpoint's cuEquivariance triangle kernel, which has no ROCm build and no
             upstream fallback). It also asserts that cuEquivariance is ABSENT -- were it ever installed,
             the checkpoint's `cueq` variant would bind the CUDA kernel and the boot fix would step
             aside, silently replacing the torch path this port validated.
  entry      /usr/local/bin is first on PATH, so `bioemu2` is this port's entry point and NOT the venv's
             own console script of the same name, which upstream's pyproject installs. Two earlier images
             in this repository (opendde, protenix) shipped with a venv CLI shadowing the entry point;
             here the names collide exactly, so this section is not optional.
  gpu        the GCDs, and where every GPU library was loaded from -- all must come from inside the image.
             Setonix's singularity binds the host ROCm only with --rocm, which this port must not use.
  sample     (--sample) chignolin end to end: finite coordinates, sane CA-CA geometry, no clashes.
             Needs a checkpoint: bind one and pass HF_HOME (bioemu2 fetch-weights).
"""

import argparse
import importlib
import importlib.metadata as metadata
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(os.environ.get("BIOEMU2_ROOT", "/opt/bioemu2"))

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
    for mod in ("triton", "bioemu2", "biotite", "mdtraj", "openmm", "rdkit"):
        try:
            m = importlib.import_module(mod)
            # bioemu2 exposes no __version__; its distribution does.
            v = getattr(m, "__version__", None) or metadata.version(mod)
            print(f"  {mod} {v}")
        except Exception as exc:  # noqa: BLE001
            bad(f"import {mod}: {type(exc).__name__}: {exc}")
    for stamp in ("source.txt", "stock.txt"):
        p = ROOT / stamp
        if p.is_file():
            print(f"  {p.name}: {p.read_text().strip()}")
        else:
            bad(f"missing {p}")


def check_boot() -> None:
    section("boot fixes: both must be armed and in effect")

    # sitecustomize must be the port's, reached through PYTHONPATH as the entry point sets it.
    try:
        import sitecustomize

        where = getattr(sitecustomize, "__file__", "?")
        if pathlib.Path(where).resolve() == (ROOT / "scripts/boot/sitecustomize.py").resolve():
            ok(f"sitecustomize is the port's ({where})")
        else:
            bad(f"sitecustomize came from {where}, not {ROOT}/scripts/boot/sitecustomize.py")
    except Exception as exc:  # noqa: BLE001
        bad(f"import sitecustomize: {type(exc).__name__}: {exc}")

    words = os.environ.get("BE2_BOOT")
    print(f"  BE2_BOOT={words!r} (unset = both fixes, which is the shipped default)")
    if words is not None and set(w.strip() for w in words.split(",") if w.strip()) != {"capgate", "trimul"}:
        bad(f"BE2_BOOT={words!r} does not select both fixes; the image's route is BE2_BOOT unset")

    # cuEquivariance must be absent: with it installed the checkpoint's `cueq` variant would bind the CUDA
    # kernel and the trimul fix would not apply at all.
    for mod in ("cuequivariance_torch", "cuequivariance_ops_torch", "cuequivariance_ops"):
        try:
            importlib.import_module(mod)
            bad(f"{mod} IS INSTALLED -- the checkpoint's `cueq` trimul variant would bind the CUDA kernel "
                "instead of the torch path this port validated")
        except ImportError:
            ok(f"{mod} absent")
        except Exception as exc:  # noqa: BLE001
            ok(f"{mod} unusable ({type(exc).__name__}) -- treated as absent, as upstream does")

    # trimul: the registry entry the checkpoint names must resolve to upstream's own full torch variant.
    try:
        from bioemu2.biomoa.ops import triangle_multiplication as tm

        if tm.HAS_CUEQ:
            bad("HAS_CUEQ is True -- the fused cuEquivariance kernel would run")
        else:
            entry = tm.REGISTRY[tm.TriMulVariant.CUEQ]
            if entry[1] == "TriangleMultiplicationFull":
                ok("trimul: `cueq` resolves to TriangleMultiplicationFull (upstream's torch einsum path)")
            else:
                bad(f"trimul: `cueq` resolves to {entry[1]}, not TriangleMultiplicationFull -- the boot fix did not apply")
    except Exception as exc:  # noqa: BLE001
        bad(f"reading the trimul registry: {type(exc).__name__}: {exc}")

    # capgate: the replaced gate must accept this ROCm build rather than raising on the arch list.
    try:
        import torch

        from bioemu2 import model as be2_model

        fn = be2_model._check_cuda_device_supported
        if getattr(fn, "_be2", False):
            ok("capgate: bioemu2.model._check_cuda_device_supported is the port's ROCm-aware check")
        else:
            bad("capgate: _check_cuda_device_supported is upstream's, which refuses every ROCm card")
        if torch.cuda.is_available():
            try:
                fn(torch.device("cuda:0"))
                ok(f"capgate: the gate accepts this device ({torch.cuda.get_device_properties(0).gcnArchName})")
            except Exception as exc:  # noqa: BLE001
                bad(f"capgate: the gate rejected this device: {exc}")
    except Exception as exc:  # noqa: BLE001
        bad(f"reading the capability gate: {type(exc).__name__}: {exc}")

    lock = ROOT / "environment" / "image-freeze.txt"
    if lock.is_file():
        badlines = [
            ln.strip()
            for ln in lock.read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
            and (ln.lower().startswith(("nvidia", "cuda", "cuequivariance")) or ln.startswith("triton=="))
        ]
        if badlines:
            bad(f"CUDA packages in the image freeze: {badlines}")
        else:
            ok("image freeze carries no CUDA wheels")
    else:
        bad(f"missing {lock}")


def check_entry() -> None:
    section("entry point")
    found = subprocess.run(["sh", "-c", "command -v bioemu2"], capture_output=True, text=True)
    path = found.stdout.strip()
    if path == "/usr/local/bin/bioemu2":
        ok(f"bioemu2 resolves to {path}")
    else:
        bad(f"bioemu2 resolves to {path!r}, not /usr/local/bin/bioemu2 -- upstream's venv console script "
            "has the SAME NAME and would shadow this port's entry point")
    venv_cli = ROOT / "venv/bin/bioemu2"
    print(f"  upstream's own console script: {venv_cli} ({'present' if venv_cli.exists() else 'absent'})")


def check_gpu() -> None:
    section("gpu")
    import torch

    if not torch.cuda.is_available():
        bad("torch reports no GPU (run the image on a GPU node, WITHOUT --rocm)")
        return
    n = torch.cuda.device_count()
    ok(f"{n} GCD(s) visible: {torch.cuda.get_device_properties(0).gcnArchName}")
    for i in range(n):
        try:
            a = torch.randn(256, 256, device=f"cuda:{i}")
            torch.mm(a, a).sum().item()
            ok(f"matmul on cuda:{i}")
        except Exception as exc:  # noqa: BLE001
            bad(f"matmul on cuda:{i}: {type(exc).__name__}: {exc}")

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


def check_sample(tmp: pathlib.Path) -> None:
    section("sample: chignolin (CLN025) end to end")
    system = ROOT / "inputs/chignolin.yaml"
    if not system.is_file():
        bad(f"missing {system}")
        return
    out = tmp / "check_sample"
    cmd = [sys.executable, str(ROOT / "tools/be2_run.py"), "--system", str(system),
           "--mode", "equilibrium", "--num-samples", "4", "--seed", "0", "--out", str(out)]
    print(f"  running: be2_run.py --system {system.name} --num-samples 4 --out {out}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        bad(f"the sampling run exited {res.returncode}")
        print("  --- last lines of stderr")
        print("\n".join(res.stderr.splitlines()[-20:]))
        return
    try:
        scored = subprocess.run([sys.executable, str(ROOT / "tools/be2_score.py"), str(out)],
                                capture_output=True, text=True, check=True)
        import json

        r = json.loads(scored.stdout.splitlines()[-1])
    except Exception as exc:  # noqa: BLE001
        bad(f"scoring the samples: {type(exc).__name__}: {exc}")
        return
    print(f"  {r}")
    if not r.get("finite"):
        bad("the samples contain NaN or Inf")
    else:
        ok("coordinates finite")
    caca = r.get("caca_median", 0.0)
    if 3.6 < caca < 4.0:
        ok(f"CA-CA median {caca:.3f} A")
    else:
        bad(f"CA-CA median {caca:.3f} A is not protein-like")
    clashes = sum(r.get("clashes_per_frame", []))
    if clashes == 0:
        ok("no heavy-atom clashes")
    else:
        bad(f"{clashes} heavy-atom clashes")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gpu", action="store_true", help="skip the GPU sections (used during the image build)")
    ap.add_argument("--sample", action="store_true", help="also sample chignolin end to end (needs a checkpoint)")
    a = ap.parse_args()

    check_versions()
    check_boot()
    check_entry()
    if not a.no_gpu:
        check_gpu()
        if a.sample:
            with tempfile.TemporaryDirectory(prefix="bioemu2-check-") as tmp:
                check_sample(pathlib.Path(tmp))

    print()
    if failures:
        print(f"CHECK FAILED ({len(failures)}):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
