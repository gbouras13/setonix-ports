#!/bin/bash
#SBATCH --job-name=chimerax-check
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --output=chimerax-check.%j.out
set -euo pipefail
for a in "$@"; do
    case "$a" in
        SIF=*|PDB=*|OUT=*) export "$a" ;;
        *) echo "Unknown argument: $a" >&2; exit 2 ;;
    esac
done
: "${SIF:?SIF=<private image>}" "${PDB:?PDB=<local test PDB>}" "${OUT:?OUT=<private output directory>}"
SIF=$(realpath "$SIF")
PDB=$(realpath "$PDB")
mkdir -p "$OUT"
cd "$OUT"
module load singularity/4.3.5-nohost
echo "Node $(hostname), $(date -Is)"
sha256sum "$SIF" "$PDB"
# Match the other setonix-ports images: use the container ROCm runtime.
# Do not add --rocm; host libraries can shadow the pinned container runtime.
singularity exec "$SIF" chimerax-setonix install
singularity exec "$SIF" chimerax-setonix check "$PDB"
