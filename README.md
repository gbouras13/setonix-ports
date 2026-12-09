# setonix-ports

Biomolecular structure-prediction models ported to Pawsey's **Setonix** GPU nodes (AMD Instinct MI250X, gfx90a; ROCm 7.2.4). Each port
keeps the upstream model and adds what it needs to run correctly and fast on these GPUs: patches, settings, launchers and a wrapper
that picks validated defaults by input size. Images cannot be built on Setonix, so GitHub Actions builds each port's container and
publishes it on ghcr.io. Setonix then pulls it as a Singularity image (SIF). The one exception is [`chimerax-rocm`](ports/chimerax-rocm/):
UCSF ChimeraX's licence does not allow redistribution, so that image is built privately and never published.

| port | model | in this repository |
|---|---|---|
| [`af3jax`](ports/af3jax/) | AlphaFold 3 (JAX), one GCD or a whole node | wrapper, launchers, checks, image `ghcr.io/gbouras13/setonix-ports/af3jax` (validated) |
| [`mmseqs2-hip`](ports/mmseqs2-hip/) | MMseqs2's GPU (HIP) build, for `colabfold_search` and any GPU search | image `ghcr.io/gbouras13/setonix-ports/mmseqs2-hip`, GPU test |
| [`colabfold`](ports/colabfold/) | ColabFold 1.6.3 with the kit's modes, plus `colabfold_search` on the GPU binary | image `ghcr.io/gbouras13/setonix-ports/colabfold`, validation job |
| [`proteinmpnn`](ports/proteinmpnn/) | ProteinMPNN inverse folding, byte-identical to stock and 11.6x faster per GCD | runner, boot patch, data-parallel driver, image `ghcr.io/gbouras13/setonix-ports/proteinmpnn`, validation job |
| [`boltz2`](ports/boltz2/) | Boltz-2 2.2.1 with every kit mode: `exact` byte-identical to stock, `big` 2.5x on one GCD, up to 15,785 tokens on a node | recipes, launcher, boot patch, weights fetch, image `ghcr.io/gbouras13/setonix-ports/boltz2`, validation job |
| [`protenix`](ports/protenix/) | Protenix v2 with the kit's `big` line: one GCD byte-identical to stock, or row-sharded over a node | launcher, checks, image `ghcr.io/gbouras13/setonix-ports/protenix` (validated in-image), validation job |
| [`opendde`](ports/opendde/) | OpenDDE 1.1.1 on the kit's big line, one GCD or row-sharded over a node: 2.45x stock at 4,096 tokens, complete to 9,216 | hook chain of eight opt-in fixes, self-check, image `ghcr.io/gbouras13/setonix-ports/opendde`, validation job (not yet run) |
| [`esmfold2`](ports/esmfold2/) | ESMFold2 and ESMFold2-Fast (Biohub esm 3.3.0) with the kit's modes: `exact` byte-identical to stock and 1.45x it, `fast` 1.93x | routes, boot fixes, weights fetch and stage, image `ghcr.io/gbouras13/setonix-ports/esmfold2` (validated), validation job |
| [`atlasfold`](ports/atlasfold/) | AtlasFold v1.0.0 (AtlasLM-3B + Pairformer + diffusion) with the kit's modes: `exact` byte-identical to stock, `fast` / `big` 1.17x within stock's seed spread | routes, three in-memory boot fixes (one for the shared core's PTX inline asm), weights fetch, image `ghcr.io/gbouras13/setonix-ports/atlasfold` (validated), validation job |
| [`rfd4-proteina`](ports/rfd4-proteina/) | RFD4-Proteina joint sequence + all-atom design, running **unpatched** on gfx90a at ~1,950 designs/hour per GCD (~15,600 per node); 14/14 self-consistent, median scRMSD 0.38 A | entry point, weights fetch, design comparison that ignores the CIF timestamp, image `ghcr.io/gbouras13/setonix-ports/rfd4-proteina`, validation job |
| [`openfold3`](ports/openfold3/) | OpenFold3 0.5.0 row-sharded over 2, 4 or 8 GCDs with the port's gfx90a defaults: 10.3x stock settings at 6,930 residues, the same accuracy on 12 recent PDB entries | launcher, patches, sources checked against the native port's digests, image `ghcr.io/gbouras13/setonix-ports/openfold3`, (validated), validation job |
| [`rfdiffusion3`](ports/rfdiffusion3/) | RFdiffusion3 backbone design, stock's designs at 1.37x per GCD (two interpreters; apex rebuilt for a 64-lane wavefront) | env, in-memory boot fix, comparison tools, image `ghcr.io/gbouras13/setonix-ports/rfdiffusion3`, validation job |
| [`chimerax-rocm`](ports/chimerax-rocm/) | UCSF ChimeraX headless images and movies rendered on the GCD by ChimeraX-ROCm 0.4.1 (HIP compute rasteriser) | **private build only** (ChimeraX's licence): recipe, entry point, check, validation job; no public image, no workflow. Validated on Setonix with a ChimeraX 1.13 RC base (job 54482295); the `.deb` build is pending |

## Using an image on Setonix

For ChimeraX, follow the [private-build instructions](ports/chimerax-rocm/) instead of the GHCR pull steps below.

1. Pull it as a SIF, in a compute job (Pawsey asks for pulls there, not on a login node):
   ```bash
   sbatch --account=<project> slurm/pull_image.sbatch ghcr.io/gbouras13/setonix-ports/af3jax:main /scratch/<project>/$USER/singularity
   ```
   The job re-compresses the SIF with lz4, which starts several processes at once faster than Singularity's own gzip (`--gzip` keeps
   that), and writes `<name>.provenance.txt` beside it: the image's digest, its source revision and the conversion. Singularity then
   prints an INFO line about lz4 each time the SIF starts; it is harmless, and `singularity -q` hides it.
2. Check it on a GPU node: `singularity exec $SIF af3jax check`. It lists the GPUs and checks that every GPU library was loaded from
   the image.
3. Run it through the port's entry point, for example `singularity exec $SIF af3jax predict ...` (see the port's README).

- Load `singularity/4.3.5-nohost`. It binds `/scratch`, `/software` and `/data/references` into the container.
- Never add `--rocm`. It binds the host's ROCm 6.3.0 libraries, whose sonames match the image's 7.2.4 ones.
- No weights are inside any image, except `proteinmpnn`, whose weights are part of the upstream repository (MIT). Bind your own.

## How the images are built

`.github/workflows/<port>-image.yml` builds on GitHub-hosted runners. A push to `main` that touches a port publishes `:main` and
`:sha-<commit>`. Pull requests build without publishing. The run's summary gives the image digest and the pull command. `checks.yml`
runs the fast checks (shell and Python syntax, ShellCheck, the Dockerfile build checks, each port's dry-run tests) on every push.

A release is not a rebuild. Once an image passes the port's checks on Setonix, and the port's README names its digest on a
"Validated on Setonix" line, `release.yml` gives that same image, with the same digest, its version tags, and tags its source commit
`<port>-v<version>`. Run it from the Actions tab, or with `gh workflow run release.yml -f port=<port> -f source=<sha-commit or digest>
-f version=<version>`. It is a dry run, checks and plan only, unless `dry_run` is set to false. A version is the upstream model's
version plus a port revision. `3.1.4-1` is the first release of `af3jax` on AlphaFold 3 3.1.4, and `3.1.4-2` would be a change to the
port on the same upstream release. Each release publishes three tags:
- `:<version>`, which never moves;
- `:<upstream version>`, the newest port revision of that release;
- `:latest`.

The `chimerax-rocm` port is a licensing exception: it has no public image or publishing workflow; see its own README for private build instructions.

The other images inherit this repository's public visibility, so Setonix pulls them without credentials (checked for `af3jax`). If a new
package shows as private, change its visibility in the package's settings on GitHub.

## Licence

The contents of this repository are licensed under Apache 2.0 (`LICENSE`). The images contain third-party software under its own
licences, and no model parameters: see `NOTICE`.
