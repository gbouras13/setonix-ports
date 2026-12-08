#!/bin/bash
# afs.sh -- run AtlasFold on a Setonix MI250X GCD by ROUTE, with this machine's settings for that route.
#
#   bash scripts/afs.sh <route> [--det 0|1] -- monomer|multimer --input-fasta X.fasta --out-dir DIR [any stock atlasfold flag]
#
# routes   stock   --mode off: upstream AtlasFold v1.0.0 as vendored by the kit; cuEquivariance is absent here, so `--kernel auto`
#                  runs upstream's own torch triangle path
#          exact   --mode exact, atom_kdedup off: BYTE-IDENTICAL to stock (bench48 48/48 in three jobs, the 1BRS multimer). atom_kdedup
#                  reshapes the atom-attention key GEMMs, which moves the last digit on gfx90a; the kit's other exact levers are bitwise.
#                  1.05x stock, peak 20 vs 30 GiB, folds 1,024 tokens where stock OOMs.
#          fast    --mode fast + boot word ptxasm, denoiser_graph off. ptxasm translates the shared core's NVIDIA PTX inline asm (which
#                  Triton's AMD backend turns into garbage: all-NaN structures, exit 0) into portable Triton ops; the denoiser's HIP
#                  graph replay crashes without HIP_LAUNCH_BLOCKING and buys nothing here. Own numerics: median CA 0.04-0.06 A to stock,
#                  TM vs deposited = stock's; 1.17x stock (valid3).
#          big     --mode big + ptxasm (fast without graphs by construction); numerics as fast, 1.17x stock.
# Every kit route also carries the boot words dotprec,smem (scripts/boot/sitecustomize.py) and --allow-partial: the kit's triangle-
# multiplication lever composes over cuEquivariance and cannot install here (stock_cuequivariance_missing), recorded on the PARTIAL line.
# Sources scripts/afs-env.sh when the caller has not. --det defaults to 1 (the kit's deterministic recipe; the byte checks used it).
set -uo pipefail
D=${AFS_ROOT:-/scratch/pawsey1018/gbouras/atlasfold-setonix}
route=${1:-}; shift || true
case "$route" in
  stock) boot="";                    off="";               mode=(--mode off) ;;
  exact) boot="dotprec,smem";        off="atom_kdedup";    mode=(--mode exact --allow-partial) ;;
  fast)  boot="dotprec,smem,ptxasm"; off="denoiser_graph"; mode=(--mode fast --allow-partial) ;;
  big)   boot="dotprec,smem,ptxasm"; off="";               mode=(--mode big --allow-partial) ;;
  *) sed -n '2,20p' "$0" >&2; exit 2 ;;
esac
[ -n "${VIRTUAL_ENV:-}" ] && [ "${VIRTUAL_ENV}" = "$D/venv" ] || source "$D/scripts/afs-env.sh" || exit 1
if [ -n "$boot" ]; then export AFS_BOOT="$boot"; else unset AFS_BOOT; fi
if [ -n "$off" ]; then export MODEL_OPT_LEVERS_OFF="$off"; else unset MODEL_OPT_LEVERS_OFF; fi
det=(--det 1); case " $* " in *" --det "*) det=() ;; esac
echo "[afs] route=$route AFS_BOOT=${boot:-none} MODEL_OPT_LEVERS_OFF=${off:-none} HIP_LAUNCH_BLOCKING=${HIP_LAUNCH_BLOCKING:-unset}" >&2
exec bash "$D/kit/atlasfold/run.sh" pred --config h100 "${mode[@]}" "${det[@]}" "$@"
