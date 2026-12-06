# atlasfold — AtlasFold on Setonix (MI250X, gfx90a)

AtlasFold v1.0.0 (AtlasLM-3B language model + Pairformer trunk + diffusion; monomer and AtlasFold-M multimer) with the
[optimisation kit](https://github.com/anthropics/uplifting-biomolecular-modeling/tree/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/atlasfold)'s
modes, and the fixes that make them run correctly on an AMD MI250X GCD (ROCm 7.2.4, torch 2.14.0). The full measurements are in the
native port's report (`af3-setonix/ATLASFOLD_PORT.md`).

| route | what | numerics | one GCD, 48 PDB monomers (105-497 aa) |
|---|---|---|---|
| `stock` | upstream as released (`--mode off`) | upstream | 205 targets/h, peak 30 GiB |
| `exact` | the kit's `exact`, `atom_kdedup` off | **byte-identical to stock** (48/48 targets, three jobs; a multimer) | 215/h (1.05x), peak 20 GiB |
| `fast` | the kit's `fast` + `ptxasm`, denoiser graph off | own: median CA RMSD 0.04-0.06 A to stock; stock seed-to-seed 0.59 A | 240/h (1.17x) |
| `big` | the kit's `big` + `ptxasm` | as `fast` | 240/h (1.17x) |

TM-score against the deposited chains is the same on every route (ranked models: mean 0.958, median 0.978, 48/48 above 0.5).

## What is different on this card

- **No cuEquivariance.** Upstream's `--kernel auto` uses cuEquivariance's triangle kernels on CUDA; their PyTorch frontend has no fallback
  without the CUDA-only ops wheel, so neither is installed and `auto` runs upstream's own torch triangle path. That is "stock" here.
  The kit's pair-stack kernels compose over the cuEquivariance branch, so they cannot engage (the triangle-multiplication lever refuses
  to install: every kit route runs with `--allow-partial`, recorded on the `PARTIAL` line). The trunk is ~87 % of the fold time, which
  is why the kit's gains here are 1.05-1.17x and not the H100 numbers.
- **Three boot fixes, in memory, per run** (`scripts/boot/sitecustomize.py`, `AFS_BOOT`; no kit or upstream file is edited):
  `dotprec` and `smem` (from the ESMFold2 port: Triton's AMD backend rejects tf32 dot precisions; torch on ROCm has no
  `shared_memory_per_block_optin`), and `ptxasm`: the shared core's Triton kernels carry NVIDIA PTX inline assembly, which the AMD
  backend compiles into garbage — the kit's `fast` / `big` wrote all-NaN structures with exit 0. `ptxasm` swaps the known asm strings
  for the same operations in portable Triton ops.
- **`atom_kdedup` off in `exact`**: it evaluates the atom cross-attention keys per atom row instead of per window, which changes GEMM
  shapes and moves the last printed coordinate digit on gfx90a. Everything else in the kit's `exact` row is bitwise.
- **The denoiser CUDA graph off in `fast`**: HIP graph replay without `HIP_LAUNCH_BLOCKING=1` crashes (SIGSEGV) on ROCm 7.2, as in the
  ESMFold2 port; the graph gives no speed here.
- **Capacity on one GCD** (single chain): stock folds 896 tokens and runs out of memory at 1,024 (torch's default allocator);
  `exact` / `fast` / `big` fold 1,024; every route runs out at 1,152 (upstream's torch triangle attention materialises the logits of
  all heads in one tensor). Multi-GPU: the kit takes
  `--n_gpu 1`; stock's `--gpu-ids` target parallelism passes through.

## Use

```bash
sbatch --account=<project> slurm/pull_image.sbatch ghcr.io/gbouras13/setonix-ports/atlasfold:main /scratch/<project>/$USER/singularity
```

In a job (no `--rocm`):

```bash
module load singularity/4.3.5-nohost
S="singularity exec --bind /scratch $SIF atlasfold"
$S fetch-weights /scratch/<project>/$USER/atlasfold-weights          # once: 7.9 GB, every sha256 checked
$S pred exact --weights /scratch/<project>/$USER/atlasfold-weights -- monomer --input-fasta targets.fasta --out-dir out/
$S pred fast  --weights /scratch/<project>/$USER/atlasfold-weights -- multimer --input-fasta complexes.fasta --out-dir out_m/
```

Everything after `--` is stock AtlasFold's own command line (one FASTA record per target; a multimer's chains joined with `:`). One
process per GCD (`ROCR_VISIBLE_DEVICES`); start-up is ~150 s, so give each process many targets. `AFS_CACHE=/scratch/...` keeps the
compiled Triton kernels between jobs. `atlasfold check [--weights DIR] [--predict]` checks the image on the node it runs on.

## Validation

`slurm/validate.sbatch` runs the image against the native port on one node: `atlasfold check --predict`; the 48 bench monomers
through `stock`, `exact`, `fast` and `big`, each compared byte for byte with the native job's outputs; and `fetch-weights` against the
native copies. Not yet run.
