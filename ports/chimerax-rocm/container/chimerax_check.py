#!/usr/bin/env python
"""chimerax_check.py -- is this image whole, is it running on its own libraries, and does the GPU render what ChimeraX renders?

    chimerax-rocm check [--no-gpu] [--render PDB] [--keep DIR]

ChimeraX itself runs this script (`chimerax --script`), so `session` is ChimeraX's. Sections, each PASS or FAIL, and a verdict line:
  tree        ChimeraX's version and interpreter; the ChimeraX-ROCm bundle installed in ChimeraX's own site-packages (not a user
              directory) at the pinned version, its commands registered, libchxhip.so inside the image; the pinned source tree
  devices     the GCDs HIP sees (the ones Slurm gave this job, nothing else) and their architecture (gfx90a), and the HIP runtime's
              version (7.2)
  libraries   every loaded GPU library comes from the image's /opt/rocm-7.2.4. Singularity's --rocm binds the HOST's ROCm 6.3.0 (same
              sonames) and puts it on LD_LIBRARY_PATH; the entry point clears that, but anything that loads the host's copy anyway is a
              silent wrong answer, so it is a failure here, not a warning
  render      (--render PDB) the structure as a cartoon with `lighting full` (shadows and 64-direction ambient occlusion), saved by
              `rocm save` (GPU only: it cannot fall back) and by ChimeraX's own `save` on llvmpipe; both nonblank, PSNR >= 35 dB, and
              the GPU log line present. The upstream test suite (slurm/validate.sbatch) is the full comparison

Exit 0 when every section selected passes, 1 otherwise.
"""
import importlib.metadata as md
import math
import os
import re
import sys
import tempfile
import time

P = "/opt/chimerax-rocm"
ROCM = "/opt/rocm-7.2.4"
WANT_BUNDLE = "0.4.1"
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


def inside(path, root):
    return bool(path) and os.path.realpath(path).startswith(os.path.realpath(root) + os.sep)


def logged(cmd):
    """Run a ChimeraX command and return what it logged."""
    from chimerax.core.commands import run
    from chimerax.core.logger import StringPlainTextLog
    with StringPlainTextLog(session.logger) as log:                     # noqa: F821  (ChimeraX's session)
        run(session, cmd)                                               # noqa: F821
        return log.getvalue()


# ---------------------------------------------------------------------------------------------------------------- tree
def check_tree():
    from chimerax.core import version as cxver
    lines = ["ChimeraX %s, python %s (%s)" % (cxver, sys.version.split()[0], sys.executable),
             read(os.path.join(P, "chimerax.txt"), "chimerax.txt missing"),
             read(os.path.join(P, "chimerax-rocm.txt"), "chimerax-rocm.txt missing"),
             read(os.path.join(P, "source.txt"), "source.txt missing")]
    ok = True
    try:
        got = md.version("ChimeraX-ROCm")
        lines.append("bundle ChimeraX-ROCm %s" % got)
        ok = ok and got == WANT_BUNDLE
    except md.PackageNotFoundError:
        lines.append("bundle ChimeraX-ROCm is NOT installed")
        return section("tree", False, *lines)
    import chimerax.rocm
    from chimerax.rocm import renderer
    pkg, lib = chimerax.rocm.__file__, renderer.library_path()
    lines += ["package %s" % pkg, "library %s" % lib]
    if not inside(pkg, "/usr/lib/ucsf-chimerax"):
        lines.append("the bundle is not the image's (ChimeraX's site-packages): a user-installed copy was picked up")
        ok = False
    if not (inside(lib, "/usr/lib/ucsf-chimerax") and os.path.exists(lib)):
        lines.append("libchxhip.so is not the image's")
        ok = False
    usage = logged("usage rocm save")
    if "rocm save" not in usage:
        lines.append("the rocm commands are not registered")
        ok = False
    for f in ("LICENSE", "NOTICE", "hip/chxhip.hip", "hip/chimerax_shading.h", "tests/run_tests.slurm"):
        if not os.path.exists(os.path.join(P, "ChimeraX-ROCm", f)):
            lines.append("MISSING source %s (the LGPL-2.1-only library's corresponding source)" % f)
            ok = False
    return section("tree", ok, *lines)


# ---------------------------------------------------------------------------------------------------------------- devices
def check_devices():
    from chimerax.rocm import scene
    lines, ok = [], True
    try:
        info = scene.gpu_renderer().device_info()
    except Exception as e:                                              # noqa: BLE001
        return section("devices", False, "HIP did not start: %r" % (e,),
                       "on Setonix: run in a GPU job, with singularity/4.3.5-nohost (or 4.1.0-nohost), WITHOUT --rocm")
    lines.append(info)
    f = dict(kv.split("=", 1) for kv in info.split() if "=" in kv)
    n = int(f.get("devices", 0))
    vis = os.environ.get("ROCR_VISIBLE_DEVICES") or os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("GPU_DEVICE_ORDINAL")
    lines.append("ROCR_VISIBLE_DEVICES=%s SLURM_JOB_GPUS=%s SLURM_GPUS_ON_NODE=%s" % (
        os.environ.get("ROCR_VISIBLE_DEVICES"), os.environ.get("SLURM_JOB_GPUS"), os.environ.get("SLURM_GPUS_ON_NODE")))
    want = len(vis.split(",")) if vis else int(os.environ.get("SLURM_GPUS_ON_NODE") or 0)
    if want and n != want:
        lines.append("HIP sees %d device(s), the job was given %d" % (n, want))
        ok = False
    if not want:
        lines.append("(no Slurm GPU allocation in the environment: device count not checked)")
    if not f.get("arch", "").startswith("gfx90a"):
        lines.append("architecture %s, not gfx90a (MI250X): libchxhip.so is built for gfx90a only" % f.get("arch"))
        ok = False
    rt = int(f.get("hip_runtime", 0))
    if rt // 100000 != 702:
        lines.append("HIP runtime %d is not ROCm 7.2" % rt)
        ok = False
    return section("devices", ok, *lines)


# ---------------------------------------------------------------------------------------------------------------- libraries
GPU_LIB = re.compile(r"lib(amdhip64|hsa-runtime64|amd_comgr|rocprofiler-register|hiprtc|chxhip|drm_amdgpu|hsakmt)[^/]*\.so")


def check_libraries():
    seen = {}
    with open("/proc/self/maps") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 6 and GPU_LIB.search(parts[5]):
                seen[parts[5]] = True
    lines, ok = [], True
    for path in sorted(seen):
        real = os.path.realpath(path)
        name = os.path.basename(real)
        if "chxhip" in name:
            good = inside(real, "/usr/lib/ucsf-chimerax")
        elif "drm_amdgpu" in name:
            good = real.startswith("/usr/lib/") or inside(real, ROCM)
        else:
            good = inside(real, ROCM)
        lines.append("%s %s" % ("ok " if good else "BAD", real))
        ok = ok and good
    for needed in ("libamdhip64", "libhsa-runtime64"):
        if not any(needed in p for p in seen):
            lines.append("%s is not loaded" % needed)
            ok = False
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    if ld:
        lines.append("LD_LIBRARY_PATH=%s (the launcher clears it; --rocm sets it)" % ld)
        ok = False
    return section("libraries", ok, *lines)


# ---------------------------------------------------------------------------------------------------------------- render
def check_render(pdb, keep):
    from PIL import Image, ImageChops
    out = keep or tempfile.mkdtemp(prefix="chimerax-rocm-check-")
    os.makedirs(out, exist_ok=True)
    gpu, cpu = os.path.join(out, "gpu.png"), os.path.join(out, "cpu.png")
    lines, ok = ["output %s" % out], True
    logged("close session")
    logged("open %s" % pdb)
    logged("cartoon; hide atoms; view; lighting full")
    t = time.time()
    log = logged("rocm save %s width 512 height 512 supersample 3" % gpu)
    gl = [ln.strip() for ln in log.splitlines() if re.search(r"GPU [0-9.]+ ms", ln)]
    lines.append("rocm save %.2f s: %s" % (time.time() - t, gl[0][:200] if gl else "(no GPU line)"))
    if not re.search(r"GPU [0-9.]+ ms", log):
        lines.append("no GPU timing line: the image did not come from the GPU")
        ok = False
    t = time.time()
    logged("save %s width 512 height 512 supersample 3" % cpu)
    lines.append("CPU (llvmpipe) save %.2f s" % (time.time() - t))
    try:
        with Image.open(gpu) as g, Image.open(cpu) as c:
            g, c = g.convert("RGB"), c.convert("RGB")
            for name, im in (("gpu", g), ("cpu", c)):
                if im.size != (512, 512) or not any(lo != hi for lo, hi in im.getextrema()):
                    lines.append("%s image is blank or the wrong size %s" % (name, im.size))
                    ok = False
            h = ImageChops.difference(g, c).histogram()
            mse = sum((i % 256) ** 2 * n for i, n in enumerate(h)) / (512 * 512 * 3)
            psnr = float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)
            lines.append("GPU vs CPU PSNR %.2f dB (threshold 35)" % psnr)
            ok = ok and psnr >= 35
    except OSError as e:
        lines.append("cannot read the images: %r" % (e,))
        ok = False
    return section("render", ok, *lines)


def main(argv):
    no_gpu = "--no-gpu" in argv
    pdb = argv[argv.index("--render") + 1] if "--render" in argv else None
    keep = argv[argv.index("--keep") + 1] if "--keep" in argv else None
    if check_tree() and not no_gpu:
        if check_devices():
            check_libraries()
            if pdb:
                check_render(os.path.abspath(pdb), keep and os.path.abspath(keep))
    bad = [n for n, ok in RESULTS if not ok]
    say("\nCHIMERAX-ROCM CHECK %s%s" % ("PASSED" if not bad else "FAILED: " + ", ".join(bad),
                                         " (no GPU sections: --no-gpu)" if no_gpu and not bad else ""))
    return 0 if not bad else 1


try:
    code = main(sys.argv[1:])
except Exception as e:                                                  # noqa: BLE001
    import traceback
    traceback.print_exc()
    say("CHIMERAX-ROCM CHECK FAILED: %r" % (e,))
    code = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)   # ChimeraX's --exit would return 0 whatever the script found
