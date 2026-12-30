# chimerax-rocm: UCSF ChimeraX images and movies rendered on the GCD (private build)

Headless [UCSF ChimeraX](https://www.rbvi.ucsf.edu/chimerax/) on Setonix's MI250X GCDs, with every image rendered by
[ChimeraX-ROCm](https://github.com/linsalrob/ChimeraX-ROCm) 0.4.1 (doi:10.5281/zenodo.25008812). ChimeraX-ROCm is a HIP compute
rasteriser that reproduces ChimeraX's own lighting, shadows, 64-direction ambient occlusion, transparency and silhouettes. It needs
no OpenGL, EGL or Vulkan, which Setonix's GPUs do not offer. Ordinary ChimeraX scripts run unchanged: `save image.png` and movie
frames go through the GCD instead of Mesa's llvmpipe on the CPU.

**PRIVATE BUILD ONLY.** UCSF ChimeraX is licensed per user and site and may not be redistributed. This port is therefore a recipe:
- there is no GitHub Actions workflow and no ghcr.io image;
- you build the image yourself, on an authorised Podman host, from a ChimeraX installer you obtained from UCSF;
- you keep the OCI archive, the SIF and every layer in storage only you (or your licensed group) can read.

RBVI has confirmed that university shared HPC installations are allowed. Distribution across Pawsey projects still needs their
agreement.

- **Built and validated on Setonix (2026-12-10), but not yet from a UCSF `.deb`.** No Ubuntu 24.04 ChimeraX installer was at hand,
  and downloading one means accepting UCSF's licence, which only the licensee can do. The image (port `1234b19`, image ID
  `5ee31d50…`) was therefore built with `--base-sif` from an existing licensed image: ChimeraX 1.13 release candidate
  1.13rc202611192222, Ubuntu 26.04, Python 3.14.9.
  - **Validation (job 54482295, one GCD, `singularity/4.3.5-nohost`, no `--rocm`): every section passes.**
    - `check`: one GCD seen (the job's), gfx90a, HIP runtime 7.2. All GPU libraries were loaded from `/opt/rocm-7.2.4`. 1UBQ with
      `lighting full` scores 59.0 dB against llvmpipe.
    - The release's own tests: kernel exactness 0 mismatches, features 36/36, cache 17/17, asynchronous saving 14/14 and PHROG
      11/11 (≥ 40 dB).
    - Against the release's earlier validation on the host's ROCm 7.0.1 (job 54404848), 26 of the 32 feature PSNRs and 9 of the 11
      PHROG PSNRs are identical; the rest differ by ≤ 0.03 dB.
  - **Negative controls (job 54482294):**
    - `render` of a mesh-style surface is refused and exits 1, with no image written.
    - `render --fallback` writes it with llvmpipe and exits 0.
    - A supported scene renders on the GPU (512×512, supersample 3, 27,736 triangles, GPU 26 ms).
    - Under `--rocm`, ChimeraX run without the entry point picks up the host's ROCm and HIP fails to start (`undefined symbol:
      hsa_amd_ais_file_write`). The check reports that as a failure.
    - Through the entry point, which clears `LD_LIBRARY_PATH`, the same `--rocm` run uses the image's ROCm and passes.
- **Not yet done:**
  - a build from the numbered Ubuntu 24.04 `.deb` (ChimeraX 1.12 or a 1.13 release) with `--deb`, then this validation;
  - an independent build and test by a second person;
  - the experimental HIP RT mode, which is not included.

## What "correct" means here

Every other port in this repository is held to a route that is **byte-identical to stock**, because stock is the same model
arithmetic on another GPU. This port has no such reference. ChimeraX's own renderer is Mesa's llvmpipe on the CPU, a different
rasteriser; a GPU image that matched it bit for bit would be a coincidence, not a target. The bar here is therefore:

- **exact where exactness is defined.** The kernel tests compare triangle visibility and coverage against CPU ray casting and
  require **0 mismatches**; clip planes are exact; malformed input is refused.
- **a measured image difference everywhere else.** Renders are scored against llvmpipe by PSNR: 36/36 feature tests, 17/17 cache
  invalidation, 14/14 asynchronous saving, 11/11 PHROG renders at **>= 40 dB**, and 1UBQ with `lighting full` at **59.0 dB**.
- **no silent substitution.** Content the GPU path cannot reproduce exactly is an error, not a quietly different image
  (`--fallback` is the opt-in that lets llvmpipe take it, one log line each).
- **reproducible across ROCm.** Against the release's validation on the host's ROCm 7.0.1 (job 54404848), 26 of 32 feature PSNRs
  and 9 of 11 PHROG PSNRs are identical and the rest differ by <= 0.03 dB.

Read "validated" for this port in those terms, not as the byte-for-byte claim the other ports make.

## How it is built

Two stages, in `container/Dockerfile`:

| stage | from | what |
|---|---|---|
| `build` | `rocm/dev-ubuntu-24.04:7.2.4` (the digest every port pins) | ChimeraX-ROCm at its release commit; `libchxhip.so` compiled for gfx90a; the ROCm runtime libraries it loads (its `ldd` closure under `/opt/rocm`, plus `libamd_comgr`, which HIP opens at run time; a fraction of the 20 GB development image) |
| final | `CHIMERAX_BASE`: your licensed ChimeraX | the ROCm 7.2.4 runtime at `/opt/rocm-7.2.4`; the release's source tree at `/opt/chimerax-rocm/ChimeraX-ROCm` (corresponding source of the LGPL-2.1-only `libchxhip.so`, with its tests); the bundle's wheel, built by this ChimeraX's own interpreter and **installed into ChimeraX's own site-packages** |

Installing the bundle inside the image means:
- there is no per-user `toolshed install` and nothing is written to the read-only SIF;
- a user's own ChimeraX bundles cannot replace it, because the entry point points ChimeraX's per-user directories at a per-job directory.

`scripts/build-local.sh` makes the licensed base in one of two ways:
- **`--deb FILE --sha256 SUM`** (the normal build). The Ubuntu 24.04 `.deb` you downloaded from the
  [ChimeraX download page](https://www.cgl.ucsf.edu/chimerax/download.html) after accepting its licence, on the pinned
  `ubuntu:24.04` (`container/Dockerfile.chimerax-base`). 24.04 is the ROCm 7.2.4 image's release. ChimeraX publishes a separate
  `.deb` per Ubuntu release, so use the 24.04 one and prefer a numbered release over a daily or candidate build.
- **`--base-sif FILE`.** An existing Singularity image of an installed, licensed ChimeraX becomes the base as it is. This tests a
  ChimeraX and OS combination you already hold. ROCm 7.2's libraries run on Ubuntu 24.04 and later.

## Build (on setonix-podman01, not a login or compute node)

```bash
git clone https://github.com/gbouras13/setonix-ports.git && cd setonix-ports
module load singularityce/4.3.5            # to write the SIF as well as the OCI archive
D=/scratch/<project>/$USER/private/chimerax-rocm      # private: build-local.sh makes it mode 0700
bash ports/chimerax-rocm/scripts/build-local.sh --deb ~/ucsf-chimerax_<version>ubuntu24.04_amd64.deb --sha256 <sha256> --out $D --tag <version>
```

The script:
- checks the installer's sha256;
- builds in a private Podman store (`PODMAN_ROOT`, default under `$TMPDIR`);
- writes `chimerax-rocm-TAG.oci.tar`, `chimerax-rocm-TAG.sif` and `chimerax-rocm-TAG.build.txt` (the provenance: installer and its
  sha256, base and image IDs, ROCm image digest, port commit, versions, checksums) and the build log, all mode 0600;
- never pushes. Remove the store when done.

During the build:
- `chimerax-rocm check --no-gpu` must pass: the bundle installed in the image, its commands registered, and the source tree present;
- `libchxhip.so` must resolve every library, with the HIP ones from `/opt/rocm`.

## Use (in a GPU job; never `--rocm`)

```bash
module load singularity/4.3.5-nohost       # -nohost: the image's ROCm 7.2.4, not the host's
SIF=/scratch/<project>/$USER/private/chimerax-rocm/chimerax-rocm-<tag>.sif
singularity exec $SIF chimerax-rocm check --render 1ubq.pdb    # once per new image or node type
singularity exec $SIF chimerax-rocm render movie.cxc           # every image on the GCD; unsupported content is an error
singularity exec $SIF chimerax-rocm render --fallback figs.cxc # ... or rendered by llvmpipe instead, one log line each
singularity exec $SIF chimerax-rocm cpu movie.cxc              # ChimeraX's own CPU renderer, for comparison
```

`chimerax-rocm help` lists the commands. `render` starts the script with `rocm backend true fallback false`. Every `save x.png` and
`movie record` frame is then rendered on the GCD. Content the GPU path does not reproduce exactly (ChimeraX-ROCm's
`docs/COMPATIBILITY.md`) is refused with an error rather than producing a silently different image. `render` exits with status 1
if anything in the script failed; ChimeraX itself exits 0 after a failed command (`container/chimerax_render.py`). One GCD
(`--gres=gpu:1`) is enough: one ChimeraX process uses one GCD. To render many structures, run one process per GCD.

What the entry point does:
- sets `LC_ALL=C`, so ChimeraX's embedded Python starts in UTF-8 mode. Under `C.UTF-8` it does not: once opening a structure has
  set ChimeraX's C locale to `C`, Python reads a child process's output as ASCII and fails on the UTF-8 that ChimeraX prints.
  ChimeraX ignores `PYTHONUTF8`;
- clears the host's Python, loader, ROCm and Lmod variables. This includes `LD_LIBRARY_PATH=:/host_lib64` from the Pawsey
  singularity modules, whose empty first entry means the current directory;
- points ChimeraX's per-user directories at `CHIMERAX_ROCM_HOME` (default `$TMPDIR/chimerax-rocm-<user>-<job>`). Set this to a
  directory on `/scratch` to keep ChimeraX settings between jobs.

## Validate

```bash
singularity exec $SIF cat /opt/chimerax-rocm/ChimeraX-ROCm/tests/data/fetch_test_data.sh > fetch.sh
bash fetch.sh /scratch/<project>/$USER/chimerax-rocm-data   # login node: public RCSB and PHROG_structures inputs, sha256-checked
sbatch --account=<project>-gpu ports/chimerax-rocm/slurm/validate.sbatch SIF=$SIF OUT=/scratch/<project>/$USER/chimerax-rocm-validate \
       DATA=/scratch/<project>/$USER/chimerax-rocm-data
```

`slurm/validate.sbatch` runs on one GCD:
- `chimerax-rocm check --render`. It checks:
  - the job's single GCD, and no others;
  - every loaded GPU library comes from the image's `/opt/rocm-7.2.4`. `--rocm` binds the host's ROCm 6.3.0 and puts it on
    `LD_LIBRARY_PATH`. The entry point clears that variable, and the check fails if a host copy is loaded anyway.
  - 1UBQ with `lighting full` on the GPU against llvmpipe.
- ChimeraX-ROCm's own test suite from the release's `tests/`, inside the image and judged by the same conditions as its
  `tests/run_tests.slurm`:
  - kernel exactness against CPU ray casting;
  - 36 feature tests against llvmpipe;
  - 17 cache-invalidation steps;
  - 14 asynchronous-save cases;
  - 11 PHROG_structures renders at 40 dB or better.

The experimental HIP RT mode (`method rt`) is not in this image.

### Faults the first builds found (fixed here)

| fault | symptom | fix |
|---|---|---|
| rootless Podman on setonix-podman01 has no subordinate UIDs | unpacking the ROCm image failed at `lchown` (group 42); fuse-overlayfs 1.1.0 then crashed under apt ("Transport endpoint is not connected") | `build-local.sh` uses the vfs driver with `ignore_chown_errors`; apt runs with `APT::Sandbox::User=root` |
| short image names | Podman resolved `rocm/dev-ubuntu-24.04` to registry.suse.com | `docker.io/` names |
| HIP opens comgr at run time | `ldd` does not list `libamd_comgr.so.3`, so a closure copy omits it | copied explicitly, with its own closure |
| ChimeraX exits 0 after a failed command | a refused image left a batch job looking successful (job 54481720) | `render` runs through `chimerax_render.py` and exits 1 on any logged error (job 54482294) |
| the locale | started under `C.UTF-8`, ChimeraX's Python is not in UTF-8 mode; after its PDB reader sets `LC_CTYPE` to `C`, a child's output is decoded as ASCII, and the release's asynchronous-save test failed (jobs 54481443, 54481721, 54481998) | the entry point sets `LC_ALL=C`, which starts Python in UTF-8 mode (job 54482295) |

## Files

| file | what |
|---|---|
| `container/Dockerfile` | the port: ROCm 7.2.4 build stage, then the licensed ChimeraX base + runtime, source, bundle, entry point |
| `container/Dockerfile.chimerax-base` | the licensed base from a UCSF `.deb` (pinned `ubuntu:24.04`) |
| `container/chimerax-rocm` | entry point (POSIX sh): `render`, `cpu`, `chimerax`, `check`, `version`, `python`, `shell` |
| `container/chimerax_check.py` | the check, run by ChimeraX itself: tree, devices, libraries, render |
| `container/chimerax_render.py` | `render`'s wrapper, run by ChimeraX: backend on, the script, `rocm wait`; exit 1 on any logged error |
| `scripts/build-local.sh` | private build on a Podman host: base, image, OCI archive, SIF, provenance; never pushes |
| `slurm/validate.sbatch` | check + the release's test suite on one GCD |

## Licences

| item | licence |
|---|---|
| This port's files | Apache-2.0, like the rest of the repository |
| UCSF ChimeraX | its own UCSF licence; not included, not redistributable |
| ChimeraX-ROCm | MIT. Its three files translated from ChimeraX are LGPL-2.1-only, so the compiled `libchxhip.so` is too; the image carries the complete source of the pinned commit. Documentation CC BY 4.0; data CC0 |
| ROCm runtime libraries | AMD's own licences |

See `NOTICE`.
