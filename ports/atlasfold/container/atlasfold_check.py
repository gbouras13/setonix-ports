#!/usr/bin/env python
"""atlasfold_check.py -- is this image whole, is it running on its own libraries, and does `exact` still reproduce stock byte for byte?

    atlasfold check [--no-gpu] [--weights DIR] [--predict] [--keep DIR] [--gcds 0,1]

Sections, each PASS or FAIL, and a verdict line at the end:
  tree        the interpreter, torch (a ROCm build), numpy, the kit's commit, stock AtlasFold / atlasfold_opt / opt_core loaded from the
              image, cuEquivariance ABSENT (with it, stock's --kernel auto would pick a CUDA-only path), the nvidia-smi shim, the
              boot-fix directory, and DEBUG_CLR_GRAPH_PACKET_CAPTURE=0
  pins        the kit's own stock/check_pins.py: the vendored stock tree against its digest
  weights     (with weights) the kit's own weights check: the three files against stock/PINS.json (sha256)
  devices     the GCDs torch sees, their architecture, what the nvidia-smi shim reports, and a matmul on each against a CPU reference
  libraries   every loaded GPU library comes from inside the image. Singularity's --rocm binds the HOST's ROCm 6.3.0 over the image's
              7.2 (same sonames) and that is a silent wrong answer, so it is a failure here, not a warning
  predict     (--predict, needs weights) the barstar:barnase multimer (199 tokens, --det 1, stock defaults) through stock and the
              kit's exact route (scripts/afs.sh), compared byte for byte

Exit 0 when every section selected passes, 1 otherwise. Reads nothing outside the image but the weights and the --keep directory.
"""
import argparse
import importlib.metadata as md
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

W = os.environ.get("AFS_ROOT", "/opt/atlasfold")
KIT = os.path.join(W, "kit", "atlasfold")
EXAMPLE = os.path.join(W, "inputs", "smoke_1brs.fasta")
RESULTS = []


def say(*a):
    print(*a, flush=True)


def section(name, ok, *lines):
    RESULTS.append((name, bool(ok)))
    say("\n== %s: %s" % (name, "PASS" if ok else "FAIL"))
    for ln in lines:
        say("   " + str(ln))
    return ok


def read(path, default=""):
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return default


def run(cmd, timeout, env=None):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    return p.returncode, (p.stdout + p.stderr)


def inside(path):
    return bool(path) and os.path.realpath(path).startswith(os.path.realpath(W) + os.sep)


def kit_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = ":".join([os.path.join(KIT, "opt"), os.path.join(KIT, "stock", "src", "src"),
                                  os.path.join(W, "kit", "common", "opt_core"), env.get("PYTHONPATH", "")]).rstrip(":")
    return env


# ---------------------------------------------------------------------------------------------------------------- tree
def check_tree():
    import numpy
    lines = ["python %s (%s)" % (sys.version.split()[0], sys.executable),
             "numpy  %s" % numpy.__version__,
             read(os.path.join(W, "source.txt"), "source unknown"),
             read(os.path.join(W, "kit.txt"), "kit unknown")]
    ok = True
    try:
        import torch
        lines.append("torch  %s (hip %s, cuda %s)" % (torch.__version__, torch.version.hip, torch.version.cuda))
        if not torch.version.hip:
            lines.append("NOT a ROCm build of torch")
            ok = False
    except Exception as e:                                                  # noqa: BLE001
        lines.append("torch does not import: %r" % (e,))
        ok = False
    for want in ("atlasfold", "atlaslm", "atlasfold_opt", "opt_core"):
        spec = importlib.util.find_spec(want)
        origin = getattr(spec, "origin", None)
        lines.append("%-14s %s" % (want, origin or "ABSENT"))
        ok = ok and inside(origin)
    if importlib.util.find_spec("cuequivariance_torch") is not None:
        lines.append("cuequivariance_torch is INSTALLED: stock's --kernel auto would pick its CUDA-only triangle ops")
        ok = False
    else:
        lines.append("cuequivariance_torch absent: stock --kernel auto -> upstream's torch triangle path")
    smi = shutil.which("nvidia-smi")
    lines.append("nvidia-smi     %s" % (smi or "ABSENT"))
    if not inside(smi):
        lines.append("the shared core identifies the GPU with nvidia-smi: the port's shim must come first on PATH")
        ok = False
    boot = os.path.join(W, "scripts", "boot")
    if boot not in os.environ.get("PYTHONPATH", "").split(":"):
        lines.append("the boot-fix directory %s is not on PYTHONPATH (scripts/afs-env.sh puts it there)" % boot)
        ok = False
    for f in (EXAMPLE, os.path.join(KIT, "run.sh"), os.path.join(KIT, "stock", "PINS.json"), os.path.join(boot, "sitecustomize.py"),
              os.path.join(W, "scripts", "afs.sh"), os.path.join(W, "scripts", "fetch-weights.sh")):
        if not os.path.exists(f):
            lines.append("MISSING %s" % f)
            ok = False
    capture = os.environ.get("DEBUG_CLR_GRAPH_PACKET_CAPTURE")
    lines.append("DEBUG_CLR_GRAPH_PACKET_CAPTURE=%s" % capture)
    if capture != "0":
        lines.append("DEBUG_CLR_GRAPH_PACKET_CAPTURE must be 0 here (scripts/afs-env.sh)")
        ok = False
    return section("tree", ok, *lines)


# ---------------------------------------------------------------------------------------------------------------- pins
def check_pins():
    rc, out = run([sys.executable, "-I", os.path.join(KIT, "stock", "check_pins.py")], 300)
    tail = [ln.strip()[:200] for ln in out.splitlines() if ln.strip()][-2:]
    return section("pins", rc == 0, "the kit's stock/check_pins.py rc=%d" % rc, *tail)


# ---------------------------------------------------------------------------------------------------------------- weights
def check_weights():
    d = os.environ.get("AFS_WEIGHTS")
    t0 = time.time()
    rc, out = run([sys.executable, "-m", "atlasfold_opt", "install", "--weights", d], 3600, kit_env())
    tail = [ln.strip()[:200] for ln in out.splitlines() if ln.strip()][-2:]
    ok = rc == 0 and any("WEIGHTS present: 3/3" in ln for ln in out.splitlines())
    return section("weights", ok, "weights dir %s" % d, "the kit's weights check rc=%d (%.0f s)" % (rc, time.time() - t0), *tail)


# ---------------------------------------------------------------------------------------------------------------- devices
def check_devices(gcds):
    import torch
    if not torch.cuda.is_available():
        return section("devices", False, "torch.cuda.is_available() is False (no /dev/kfd, or no GPU in this job)")
    n = torch.cuda.device_count()
    want = [int(g) for g in gcds.split(",") if g.strip() != ""] if gcds else list(range(n))
    ok, lines = True, ["%d GCD(s) visible (ROCR_VISIBLE_DEVICES=%s)" % (n, os.environ.get("ROCR_VISIBLE_DEVICES", "unset"))]
    for i in want:
        if i >= n:
            lines.append("GCD %d: not visible" % i)
            ok = False
            continue
        p = torch.cuda.get_device_properties(i)
        a = torch.randn(512, 512, device="cuda:%d" % i, dtype=torch.float32)
        b = torch.randn(512, 512, device="cuda:%d" % i, dtype=torch.float32)
        d = float((a @ b - (a.cpu() @ b.cpu()).to("cuda:%d" % i)).abs().max())
        good = d < 1e-2 and p.gcnArchName.startswith("gfx90a")
        ok = ok and good
        lines.append("GCD %d  %-22s %-22s %5.1f GiB  matmul max|d| %.2e %s"
                     % (i, p.name, p.gcnArchName, p.total_memory / 2**30, d, "" if good else "<- WRONG"))
    rc, out = run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"], 60)
    shim = [ln for ln in out.splitlines() if ln.strip()]
    lines.append("nvidia-smi shim rc=%d: %d GPU line(s), e.g. %s" % (rc, len(shim), shim[0] if shim else "none"))
    if rc != 0 or len(shim) != n:
        lines.append("the shim must report every visible GCD: the shared core's GPU probe reads it")
        ok = False
    return section("devices", ok, *lines)


# ---------------------------------------------------------------------------------------------------------------- libraries
GPU_LIB = re.compile(r"lib(amdhip|hsa-runtime|rocblas|hipblaslt|MIOpen|rocrand|hiprand|rccl|amd_comgr|rocsolver|rocsparse|magma|"
                     r"torch_hip|aotriton|hiprtc|hipfft|rocfft|hipsolver|hipsparse|roctracer|rocprofiler)")


def check_libraries():
    """Every mapped GPU library must live inside the image. Singularity --rocm binds the host's ROCm 6.3.0 with the same sonames."""
    roots = tuple(os.path.realpath(p) + os.sep for p in (W, "/opt/rocm", "/opt/python", "/usr/lib", "/lib"))
    loaded, outside = [], []
    for line in read("/proc/self/maps").splitlines():
        parts = line.split()
        if len(parts) < 6 or not parts[-1].startswith("/"):
            continue
        path = os.path.realpath(parts[-1])
        if path in loaded or not GPU_LIB.search(os.path.basename(path)):
            continue
        loaded.append(path)
        if not path.startswith(roots):
            outside.append(path)
    lines = ["%d GPU libraries mapped, all from inside the image" % len(loaded)] if not outside else \
            ["LOADED FROM OUTSIDE THE IMAGE (run without --rocm):"] + outside
    lines.append("e.g. " + ", ".join(sorted(os.path.basename(p) for p in loaded)[:6]))
    return section("libraries", not outside and bool(loaded), *lines)


# ---------------------------------------------------------------------------------------------------------------- predict
def check_predict(keep=None):
    """barstar:barnase (199 tokens, --det 1, stock defaults) through stock and exact; the outputs compared byte for byte."""
    out = keep or tempfile.mkdtemp(prefix="afs-check-", dir=os.environ.get("AFS_LOCAL"))
    os.makedirs(out, exist_ok=True)
    lines, ok, dirs = [], True, {}
    for route in ("stock", "exact"):
        d = os.path.join(out, route)
        t0 = time.time()
        rc, text = run(["bash", os.path.join(W, "scripts", "afs.sh"), route, "--", "multimer", "--input-fasta", EXAMPLE,
                        "--out-dir", d, "--save-confidence-arrays"], 3600)
        with open(os.path.join(out, route + ".log"), "w") as fh:
            fh.write(text)
        dirs[route] = d
        phase = [ln for ln in text.splitlines() if ln.startswith("PHASE item=")]
        tail = phase[-1:] or [ln for ln in text.splitlines() if ln.strip()][-1:] or ["(no output)"]
        lines.append("%-6s rc=%d  %5.0f s  %s" % (route, rc, time.time() - t0, tail[0].strip()[:140]))
        ok = ok and rc == 0
    if ok:
        rc, text = run([sys.executable, os.path.join(W, "tools", "afs_compare.py"), dirs["stock"], dirs["exact"], "--quiet"], 600)
        lines += [ln.strip()[:170] for ln in text.splitlines() if ln.strip()][-1:]
        lines.append("exact is byte-identical to stock" if rc == 0 else "exact and stock DIFFER (or nothing was written)")
        ok = rc == 0
    if keep is None:
        shutil.rmtree(out, ignore_errors=True)
    else:
        lines.append("outputs and logs kept in " + out)
    return section("predict", ok, *lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gpu", action="store_true", help="tree and pins (and weights, if given) only: the build runs this")
    ap.add_argument("--predict", action="store_true", help="also fold barstar:barnase through stock and exact and compare the bytes")
    ap.add_argument("--gcds", default="", help="the GCD indices to test (default: all visible)")
    ap.add_argument("--keep", default=None, help="--predict: keep its outputs and logs in this directory")
    a = ap.parse_args()

    say("atlasfold check -- %s" % time.strftime("%Y-%m-%d %H:%M:%S"))
    check_tree()
    check_pins()
    have_weights = bool(os.environ.get("AFS_WEIGHTS"))
    if have_weights:
        check_weights()
    if not a.no_gpu:
        check_devices(a.gcds)
        check_libraries()
        if a.predict:
            if have_weights:
                check_predict(a.keep)
            else:
                section("predict", False, "--predict needs the weights: --weights DIR or AFS_WEIGHTS=DIR")

    bad = [n for n, ok in RESULTS if not ok]
    say("\n%s: %s" % ("CHECK FAILED" if bad else "CHECK PASS",
                      ", ".join("%s %s" % (n, "pass" if ok else "FAIL") for n, ok in RESULTS)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
