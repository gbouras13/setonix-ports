# rfd4-proteina: RFD4-Proteina on Setonix, unpatched

RFD4-Proteina (`RosettaCommons/RFD4-Proteina` at `6306a210`, `v0.0.3-25-g6306a21`) on Setonix's MI250X GCDs: a flow-matching
foundation model that designs sequence and all-atom structure jointly. **It needs no gfx90a fixes at all** — no patched kernel, no
boot workaround, no capability override. The evidence is in `af3-setonix/RFD4_PORT.md`.

| | one GCD | one node (x8) |
|---|---|---|
| throughput at the plateau (100-residue monomers) | **~1,950 designs/hour** | **~15,600 designs/hour** |
| recommended default, `batch_size` 16-32 | ~1,800-1,873/hour at 5-9 GiB | ~14,400-15,000/hour |
| peak VRAM, `batch_size` 1 -> 128 | 2.6 -> 27.1 GiB of 64 | |

Design quality, through this repository's own ProteinMPNN and ColabFold images: **14/14 self-consistent, median best-of-8
scRMSD 0.38 A** (RFdiffusion3 on the same machine and the same route: 16/16, median 0.63 A).

## Why there is nothing to fix

Every other port in this repository exists because something had to be worked around. This one is the exception, and the reason is
upstream's own design:

- **Every NVIDIA-only dependency is optional and guarded.** cuEquivariance, the tmol CUDA operators, cutlass, cuda-python and BioIR
  all live in the `[all-cuda12]`/`[all-cuda13]` extras. Each is reached through a `try/except ImportError` that falls back to a
  torch path (`src/rfproteina/__init__.py:22`, `nn/modules/triangle.py:31`, `nn/modules/pair_bias_attn.py:57` — the last also
  catches `OSError`, i.e. a wrapper that imports but whose extension will not load). This image installs the **base package with no
  CUDA extra**, which is upstream's own `cpu` accelerator profile with the ROCm torch index in place of the CPU one.
- **Nothing branches on compute capability.** There is no `get_device_capability` anywhere in upstream's `src/`, so the `(9, 0)`
  problem — gfx90a reports H100's capability, and capability-keyed tables then hand an MI250X NVIDIA's tuning — has no analogue
  here. It cost the RFdiffusion3 port an entire phase.
- **apex is never bound.** The shipped config selects `norm_type: rmsnorm_torch_fused`, not `rmsnorm_apex`, so apex's layer-norm
  kernel — whose 32-lane warp assumption is silently wrong on a 64-lane wavefront, and which made RFdiffusion3 produce 0 of 16
  protein-like designs — never runs.

Because the port rests entirely on those packages being **absent**, `rfd4-proteina check` asserts it: every CUDA-only module must
fail to import, both cuEquivariance switches must read `False`, and the image's freeze must carry no CUDA wheel. If a rebuild ever
pulls one in, the numerics change silently and that section is the only thing that would notice.

**`torch.compile` is not optional here.** `rmsnorm_torch_fused` routes every trunk norm through
`torch.compile(fullgraph=True, dynamic=True)` on any device reporting `cuda`, ROCm included. It works on gfx90a with no graph
breaks and no fallbacks, and `compile_lengths` buckets compile lazily, so the 15-bucket default costs only the bucket a run uses.

## The image

`ghcr.io/gbouras13/setonix-ports/rfd4-proteina`, built by `.github/workflows/rfd4-proteina-image.yml`.

- **Tags.** `:main` is the newest build; `:6306a210-1` will be the first release (upstream commit plus port revision); `:6306a210`
  the newest port revision of that commit. A release is the validated image itself, with the same digest.
- **No weights.** `rfd4-proteina fetch-weights DIR` runs **upstream's own** `scripts/download_assets.sh`, which resolves the
  repository and revision from `configs/inference.yaml` rather than from a URL written here — so it cannot drift from the checkout
  the image carries. `model.safetensors`, ~1.7 GB, BSD-3, ungated: no token, no licence gate.
- **The benchmarks ship.** `data/benchmarks/` is inside the upstream checkout at `/opt/rfd4/stock`, so `check --design` and the
  examples below need no download.
- **Pruned to gfx90a**, as the other ports are: the torch 2.14.0+rocm7.2 wheel carries a complete ROCm user space, most of it
  kernels for other cards.
- **Licence**: BSD 3-Clause, for the code and the weights alike.

```bash
sbatch --account=<project> slurm/pull_image.sbatch ghcr.io/gbouras13/setonix-ports/rfd4-proteina:main /scratch/<project>/$USER/singularity
```

## Run

```bash
#!/bin/bash
#SBATCH --account=<project>-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
module load singularity/4.3.5-nohost
SIF=/scratch/<project>/$USER/singularity/rfd4-proteina_main.sif
W=/scratch/<project>/$USER/rfd4-weights

singularity exec -B $W:/weights $SIF env DATA_PATH=/weights \
  rfd4-proteina generate \
    inference_experiment=quickstart \
    inputs=data/benchmarks/monomer/monomer-short.cif.zst \
    num_replicates=256 batch_size=32 seed=42 \
    out_dir=/scratch/<project>/$USER/designs
```

Run **without** `--rocm`: it binds the host's ROCm 6.3.0 libraries, which share sonames with the image's 7.2 ones.
`rfd4-proteina check` fails if any GPU library was loaded from outside the image.

Upstream is Hydra, so every argument is `key=value` — never `--key value`.

- **`generate`** is upstream's `rfd4-generate`, run from the checkout so relative config and benchmark paths resolve.
- **`fetch-weights DIR`** downloads the pinned snapshot.
- **`check [--no-gpu] [--design]`** is the self-check; `--design` generates one 100-residue monomer and checks its backbone.
- **`compare A B`** compares two output directories (see the next section).

### Two things worth knowing before you run it

**Give one process a lot of work.** Startup — model load plus compilation — is ~140-200 s, against ~2 s per design. A 32-design job
therefore achieves 443-651 designs/hour end to end while the steady state is ~1,950. Anything that restarts the process per design
throws away most of the card. Use a large `num_replicates`.

**`batch_size` 16-32 is the sweet spot.** 16 gives ~1,800/hour at 5.5 GiB, 32 gives 1,873 at 8.6 GiB, and 128 gives 1,953 at
27.1 GiB. The curve is flat and the ceiling is compute, not memory, so there is no reason to pay for the last 4 %.

## Comparing outputs: why `cmp` does not work

RFD4-Proteina stamps the run's wall clock and the invoking user into every CIF it writes:

```
_entry.date     2026-11-23
_entry.time     06:34:58
_entry.author   unknown_user
```

So **two bitwise-identical designs never match on raw bytes**. Use `rfd4-proteina compare A B` (`tools/rfd4_compare.py`), which
strips exactly those three lines and reports both numbers — the `design` digest, which is the question that matters, and the raw
count, which is expected to differ. `slurm/validate.sbatch` compares the image against a native run this way; a plain byte
comparison there would fail 100 % of the time for a reason that has nothing to do with the image.

## What this port does not claim

There is **no kit** for RFD4-Proteina — `anthropics/uplifting-biomolecular-modeling` carries 36 of them, `rfdiffusion3` included,
but none for this model. So, unlike every other port here, there is no `off`/`exact`/`fast` mode table, no kit lock, no kit pin
check, and **no NVIDIA reference run anywhere in this project**.

One consequence is concrete and open: the compiled route and the eager route produce **different designs**, because upstream's
`compile_lengths` pads the trunk to a bucket (100 residues → 128 tokens). It is padding, not Inductor. Both routes are
deterministic, both are self-consistent, and both give good backbones — but which one an H100 reproduces is **unknown here**. No
"exact" or "byte-identical to upstream" claim is made for this port, and none would be founded.

`slurm/validate.sbatch` answers the question that *can* be answered: that the image reproduces the native port on this card,
design for design, on the eager route, the compiled route and at `batch_size` 16.
