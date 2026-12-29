# bioemu2: BioEmu2 on Setonix

BioEmu2 (`microsoft/bioemu2` at `8d4a2b72`, checkpoint `bioemu2-preview`) on Setonix's MI250X GCDs: Microsoft Research's
biomolecular emulator, which predicts folded structures, samples equilibrium ensembles and propagates structures through time.
Two boot fixes carry it onto this card; the measurements are in `af3-setonix/BIOEMU2_PORT.md`.

| one GCD, 200 denoising steps | batch 1 | batch 8 | batch 64 | peak VRAM |
|---|---|---|---|---|
| 6MRR, 68 aa | 262/hour | 1,754 | **2,338** | 3.3 GiB |
| 1AKE chain A, 214 aa | 267 | 660 | **790** | 6.1 GiB |
| 3PGK, 416 aa | 168 | 341 | **400** | 10.0 GiB |
| 1CGT, 684 aa | 93 | 190 | **218** (batch 32) | 9.3 GiB |

**One process per GCD fills the node almost perfectly**: eight at once hold 640 samples/hour each, **0.97x** the single-process
figure, for **~5,100 samples/hour per node** at 214 residues. BioEmu2 is compute-bound rather than bandwidth-bound here, so
unlike some ports in this repository there is nothing to tune about how the node is shared — run eight independent processes.

**Memory is never the limit**: the largest run here used 10 GiB of 64, so batch 64 fits at every length tested and the ceiling is
compute. The curve is flat past batch 8 — batch 64 buys only 20–35 % more — so **batch 8–16 is a sensible default**, and a large
batch is worth paying for only on short systems.

Accuracy, against the crystals, through this port: 6MRR 1.54–1.69 Å CA RMSD (mean 1.59), 1UBQ 0.68–0.88 Å (mean 0.77), chignolin
sampled in equilibrium mode 32/32 folded within 0.57–1.28 Å of 5AWL. No clashes and no non-finite coordinates anywhere;
upstream's own physicality filter passes every frame.

**It samples ensembles, not single structures, and the difference shows.** Sampled in equilibrium mode without its inhibitor,
adenylate kinase (1AKE chain A) lands 1.3–6.9 Å from the **open** crystal 4AKE (mean 2.8) and 2.9–9.9 Å from the **closed**
crystal 1AKE (mean 6.2), with 59 of 64 samples nearer the open form. That is the right answer for apo adenylate kinase, and it is
worth knowing before you score BioEmu2 output against one crystal: a large RMSD to a ligand-bound structure may be the model
doing its job.

## The two fixes, and why stock cannot run without them

Both are applied **at interpreter start** by `scripts/boot/sitecustomize.py`, so upstream's files are never edited and
`BE2_BOOT=none` puts stock back exactly — which is how you can watch each failure for yourself.

- **`capgate`** — `bioemu2.model._check_cuda_device_supported` reads `torch.cuda.get_arch_list()` and accepts only `sm_NN` or
  `compute_NN`. A ROCm build lists `gfx90a`, nothing matches, and `load_model()` **refuses every AMD card** before a kernel ever
  runs. Upstream wrote the check to turn a confusing late failure into an actionable message, which is good practice — it simply
  has no ROCm branch. The fix asks the same question of HIP: does this build carry kernels for the device's `gcnArchName`? It
  still raises when the answer is no.
- **`trimul`** — the checkpoint's own `config.yaml` selects `trimul_variant: cueq`, cuEquivariance's fused Triton kernel.
  cuEquivariance is CUDA-only; upstream imports it under a `try`/`except` (`HAS_CUEQ`) but provides **no fallback**, so the first
  trunk call dies on an undefined name. The fix points the `cueq` registry entry at upstream's own
  `TriangleMultiplicationFull` — same weights, same `state_dict`, the torch einsum path upstream documents as the reference
  implementation.

Because the second fix applies **only when cuEquivariance is absent**, its presence would silently restore the CUDA kernel and
change which path runs. `bioemu2 check` therefore asserts that absence, along with both fixes being armed and in effect.

## There is no fast route, and that is a result

Every other port in this repository ships an opt-in `fast` mode. This one does not, because upstream's own speed levers were
measured on this card and **none of them earns a mode** (all at 1AKE chain A, batch 8, against stock):

| lever | bytes | speed | verdict |
|---|---|---|---|
| `--matmul-precision highest` | **byte-identical** | unchanged | gfx90a has no TF32, so the shipped `high` is already a no-op here |
| `--compile-denoiser` | differs by 5.4e-4 Å | **571/hour vs 660** | slower *and* changes the samples — rejected |
| `--precision 32-true` | differs by 2.7 Å | 0.8 % slower | a different draw, for no gain |

So the image ships **one route, stock**, and `exact` means the shipped defaults. Worth knowing if you have run BioEmu2 on an
H100: there, `--matmul-precision high` and `--compile-denoiser` are real wins, and neither does anything for you here.

## The image

`ghcr.io/gbouras13/setonix-ports/bioemu2`, built by `.github/workflows/bioemu2-image.yml`.

**Validated on Setonix**: `sha256:7bf178ad6220930d6734812001dbd4af9bca978a62160c975bfdf0f20fe178f4`
(job 55689601, 2026-12-24). `bioemu2 check --sample` passed on a GCD, and all three byte comparisons against the native port
were **identical** — 6MRR in structure mode, 1AKE chain A in equilibrium mode and chignolin at batch 32, on upstream's exact
float32 batch files as well as the XTCs.

- **Tags.** `:main` is the newest build; `:8d4a2b72-1` will be the first release (upstream commit plus port revision);
  `:8d4a2b72` the newest port revision of that commit. A release is the validated image itself, with the same digest.
- **No weights.** `bioemu2 fetch-weights DIR` downloads the pinned checkpoint (~2 GB, MIT, ungated: no token, no licence gate).
  It pins the Hugging Face **revision** as well as the checkpoint name, because upstream's `SUPPORTED_CHECKPOINTS` names only the
  directory — a later commit to that repository could otherwise change the weights under the same name.
- **Example systems ship**, in `/opt/bioemu2/inputs` and in upstream's own `assets/examples/systems`.
- **Pruned to gfx90a**, as the other ports are: the torch 2.13.0+rocm7.2 wheel carries a complete ROCm user space, most of it
  kernels for other cards.
- **Licence**: MIT, for the code and the weights alike.

```bash
sbatch --account=<project> slurm/pull_image.sbatch ghcr.io/gbouras13/setonix-ports/bioemu2:main /scratch/<project>/$USER/singularity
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
SIF=/scratch/<project>/$USER/singularity/bioemu2_main.sif
W=/scratch/<project>/$USER/bioemu2-weights      # bioemu2 fetch-weights put the checkpoint here

singularity exec -B $W:/weights -B /scratch/<project>/$USER:/work $SIF env HF_HOME=/weights \
  bioemu2 sample-equilibrium \
    --system /opt/bioemu2/inputs/1ake_a.yaml \
    --num-samples 64 --batch-size 16 \
    --out /work/adk
```

Run **without** `--rocm`: it binds the host's ROCm 6.3.0 libraries, which share sonames with the image's 7.2 ones.
`bioemu2 check` fails if any GPU library was loaded from outside the image.

- **`sample-equilibrium` / `predict-structure` / `propagate`** are upstream's own CLI commands, with upstream's flags.
- **`run`** is this port's driver (`tools/be2_run.py`): one system, keeping the exact float32 batch files and a timing breakdown.
  It is what the byte comparison uses.
- **`fetch-weights DIR`** downloads the pinned checkpoint.
- **`check [--no-gpu] [--sample]`** is the self-check; `--sample` runs chignolin end to end.
- **`compare A B`** and **`score DIR`** compare and score output directories.

**The first run of a system fetches its MSA** from the public ColabFold server (`api.colabfold.com`) and caches it — 50 s for
214 residues, 357 s for 684. Compute nodes have outbound HTTPS, so this works, but bind `BIOEMU2_MSA_CACHE` to somewhere durable
if you will sample the same system again, and **do not start eight processes on a fresh cache at once**: they would each query the
server and race on the same file. Run one, then fill the node.

## Comparing outputs

Use `bioemu2 compare A B`. It compares upstream's **resumable-batch files** (`partial/samples_*.npy`, exact float32) *before* the
XTC, because the XTC is quantised to 1e-3 nm — a pass on the XTC alone would be weaker than it looks. Both numbers are printed.

Unlike the `rfd4-proteina` port, nothing has to be excused: BioEmu2 writes no timestamp into its outputs, so this is a true byte
comparison. Sampling is unseeded by default; pass `--seed` for a reproducible run, which on this card repeats bit for bit.

## What this port does not claim

There is **no kit** for BioEmu2 in `anthropics/uplifting-biomolecular-modeling`, so there is no NVIDIA reference run anywhere in
this project. More to the point, the checkpoint's cuEquivariance triangle kernel **cannot run on this card at all**, and the port
substitutes upstream's own torch variant for it. The two paths are the same mathematics on the same weights, but they are not the
same arithmetic, so **bit-for-bit agreement with an NVIDIA GPU is not possible here and is not claimed**.

What *is* claimed, and what `slurm/validate.sbatch` checks: the image reproduces the native port on this card, byte for byte, on
structure mode, equilibrium mode and a large batch. The accuracy figures above are the evidence that the substituted path is the
right one — 6MRR at 1.59 Å matches the 1.56 Å that `sokrypton/colabfold-cuda`'s independent CUDA implementation of BioEmu2
reports for the same target.
