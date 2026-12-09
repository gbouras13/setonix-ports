# ChimeraX on Setonix (local-build candidate)

Headless molecular images and movies using [ChimeraX-ROCm](https://github.com/linsalrob/ChimeraX-ROCm), pinned to v0.4.1 (f868c50f849498c10889fb09496fc46805738e44), on MI250X (gfx90a).

**Status: proposed recipe, not yet built or validated.** The upstream bundle was validated on ChimeraX 1.13 RC / Ubuntu 26.04 / ROCm 7.0.1 with host ROCm bindings. This port instead proposes a numbered ChimeraX Ubuntu 24.04 package (prefer 1.12 if offered for that OS), using the same pinned container ROCm 7.2.4 base as other setonix-ports. Both the changed ChimeraX/OS version and the container runtime/nohost device configuration require testing. Do not interpret upstream benchmark results as validation of this image.

## Licensing and build

ChimeraX itself is not freely redistributable. Download your own Ubuntu 24.04 amd64 deb from the [official ChimeraX download page](https://www.cgl.ucsf.edu/chimerax/download.html) after accepting its licence. Use only an installation and storage location authorised by RBVI and your institution. Shared national-facility distribution requires separate clarification. Do not commit the installer, distribute the SIF/OCI archive, publish it to GHCR, or upload it as a CI artifact. No GitHub image-publishing workflow is included intentionally. The public contribution consists of recipes, launcher and tests only.

On an authorised Podman build host (not a Setonix login or compute node), record the exact deb name/version and trusted SHA-256. From the repository root:

```bash
bash ports/chimerax/scripts/build-local.sh /private/path/chimerax.deb EXPECTED_SHA256 localhost/chimerax-setonix:local /private/path/chimerax-setonix.tar
```

Build with the actual matching Ubuntu package; if unavailable, stop and revise the base instead of forcing a mismatched deb. The recipe builds the rasteriser from pinned source with gfx90a and builds a wheel using the installed ChimeraX interpreter. The optional experimental HIP RT backend is not included. Convert the OCI archive into a SIF on an authorised host following Pawsey's local build procedure:

```bash
singularity build chimerax-setonix.sif oci-archive:///private/path/chimerax-setonix.tar
chmod 600 chimerax-setonix.sif
sha256sum chimerax-setonix.sif
```

Transfer only to authorised private storage. Record the deb SHA, base digest, source commit, build log and SIF SHA. Keep the build context, intermediate layers and OCI archive private.

## Check on an allocated GPU node

Use a local PDB (e.g. 1UBQ obtained from RCSB), not a network fetch inside the job. Install the bundle once per user before parallel renders. The wrapper isolates the writable per-user bundle state by installer hash and source commit; optionally override with CHIMERAX_PORT_DATA_HOME pointing to a writable bound directory.

```bash
sbatch --account=<project>-gpu ports/chimerax/slurm/test_gpu.sbatch SIF=/scratch/<project>/$USER/chimerax-setonix.sif PDB=/scratch/<project>/$USER/1ubq.pdb OUT=/scratch/<project>/$USER/chimerax-check
```

The test renders the same scene with explicit GPU and ordinary CPU saves, verifies nonblank 512x512 images, logs GPU execution and checks PSNR >=35 dB as a preliminary smoke threshold. Retain both images, logs and image provenance. Follow with the upstream full rasteriser regression suite adapted to this image's nohost runtime before marking the port validated; do not run the upstream test wrapper unchanged because it injects host ROCm. Check that all HIP libraries resolve from the image, and that only the allocated GCD is visible. If /dev/kfd is absent or HIP cannot enumerate devices under nohost, report that blocker; do not silently inject a different host ROCm version. The previous host-bound 7.0.1 setup is a separate tested configuration.

## Render

In an allocated job (after the explicit install):

```bash
module load singularity/4.3.5-nohost
singularity exec "$SIF" chimerax-setonix install
singularity exec "$SIF" chimerax-setonix render render.cxc
singularity exec "$SIF" chimerax-setonix cpu render.cxc
```

The GPU wrapper sets CHIMERAX_ROCM_BACKEND=1 and LIBGL_ALWAYS_SOFTWARE=1; supported existing scripts run unchanged. Unsupported content may fall back to llvmpipe with a log message. For GPU-required jobs put `rocm backend true fallback false` at the start of the script, or use explicit `rocm save`. This is not an interactive display port.

The recipe and wrapper use the setonix-ports Apache-2.0 licence; upstream ChimeraX-ROCm's original code is MIT, the derived graphics files and compiled compatible library are LGPL-2.1-only, documentation CC BY 4.0 and original benchmark data CC0. The pinned source tree and legal files remain in the private image for corresponding-source access. ChimeraX has its own UCSF licence.
