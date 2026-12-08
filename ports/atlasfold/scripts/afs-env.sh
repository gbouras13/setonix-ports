#!/bin/bash
# afs-env.sh -- per-job environment for the AtlasFold kit on Setonix MI250X (gfx90a, ROCm 7.2).
#
#   source scripts/afs-env.sh
#
# What it does NOT replace: configs/h100.env. Every value that file sets is `${VALUE:-default}`, so this file pre-sets the
# machine's words and the kit's config fills the rest (run.sh sources it). Own variables use the AFS_ prefix: the kit's stock
# subprocess drops every ATLASFOLD_OPT*, AFO_*, FPF_* and OPT_CORE_* name (stock/PINS.json "stock_environment"), so nothing of ours
# uses those names, and the kit's own AFO_* switches are set per run, never here.
#
# The venv's base interpreter is cray-python 3.11.7 (/opt/cray/pe/python, a system path the /scratch purge cannot touch);
# the venv itself lives on /scratch and is rebuilt by scripts/setup.sh (REBUILD.md). In the setonix-ports image the tree is
# /opt/atlasfold (AFS_ROOT), read-only: its entry point presets MODEL_OPT_JIT_ROOT and the weights root to writable places.

D=${AFS_ROOT:-/scratch/pawsey1018/gbouras/atlasfold-setonix}
if [ ! -x "$D/venv/bin/python" ] || [ ! -e "$D/venv/pyvenv.cfg" ]; then
  echo "[afs] NO VENV at $D/venv (rebuild: REBUILD.md)" >&2
  return 97 2>/dev/null || exit 97
fi

# --- ROCm 7.2.4 user space (tools; torch carries its own 7.2 runtime). The host default is 6.3.0. ----------------------------
module use /software/setonix/unsupported >/dev/null 2>&1 || true
module load rocm/7.2.4 >/dev/null 2>&1 || true

# --- the venv, and the nvidia-smi shim first on PATH ---------------------------------------------------------------------
# opt_core.gates / arch / jit_cache / mem.peak identify the GPU with nvidia-smi; scripts/bin/nvidia-smi answers those queries from
# the KFD topology in sysfs (name, memory, compute_cap 9.0 = what torch reports on gfx90a).
export VIRTUAL_ENV="$D/venv"
export PATH="$D/scripts/bin:$VIRTUAL_ENV/bin:$PATH"

# --- what configs/h100.env would otherwise fill ---------------------------------------------------------------------------
export ATLASFOLD_WEIGHTS_DIR="${ATLASFOLD_WEIGHTS_DIR:-$D/weights}"  # <root>/<repo>/weights/<file>.pth (scripts/setup.sh step 5)
# the JIT cache key is derived from torch.version.cuda, unset on ROCm: preset it (the earlier ports' key format)
export MODEL_OPT_STACK_KEY="${MODEL_OPT_STACK_KEY:-torch2.14.0-rocm7.2-gfx90a}"
export MODEL_OPT_JIT_ROOT="${MODEL_OPT_JIT_ROOT:-$D/cache/jit}"      # persistent Triton / extension caches (never $HOME: at quota)
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$MODEL_OPT_JIT_ROOT/$MODEL_OPT_STACK_KEY/triton}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$MODEL_OPT_JIT_ROOT/$MODEL_OPT_STACK_KEY/torch_extensions}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$MODEL_OPT_JIT_ROOT/$MODEL_OPT_STACK_KEY/inductor}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" 2>/dev/null || true
export HF_HUB_OFFLINE=1                                             # nothing is fetched at run time (weights come by path)
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED="${PYTHONHASHSEED:-0}"

# --- node-local NVMe for temporaries ---------------------------------------------------------------------------------------
: "${AFS_LOCAL:=/tmp/afs-$USER-${SLURM_JOB_ID:-nojob}}"
mkdir -p "$AFS_LOCAL"/{tmp,xdg,miopen}
export AFS_LOCAL TMPDIR="$AFS_LOCAL/tmp" XDG_CACHE_HOME="$AFS_LOCAL/xdg"
export MIOPEN_USER_DB_PATH="$AFS_LOCAL/miopen" MIOPEN_CUSTOM_CACHE_DIR="$AFS_LOCAL/miopen"
export TORCH_HOME="${TORCH_HOME:-$D/cache/torch}" PIP_CACHE_DIR="$AFS_LOCAL/pip"

# --- HIP graph packet capture (ROCm 7.2) -----------------------------------------------------------------------------------
# Repeated HIP graph replay corrupts the host heap / SIGSEGVs on ROCm 7.2 unless DEBUG_CLR_GRAPH_PACKET_CAPTURE=0 (ProteinMPNN,
# Boltz-2, RFdiffusion3, ESMFold2). The kit's fast mode captures the denoiser, so capture is off; AFS_GRAPH_PACKET_CAPTURE=1
# puts ROCm's default back for the A/B.
export DEBUG_CLR_GRAPH_PACKET_CAPTURE="${AFS_GRAPH_PACKET_CAPTURE:-${DEBUG_CLR_GRAPH_PACKET_CAPTURE:-0}}"
# launch blocking: off unless asked (ESMFold2 needed it for every crash; determinism repeats decide it here)
[ -z "${AFS_LAUNCH_BLOCKING:-}" ] || export HIP_LAUNCH_BLOCKING="$AFS_LAUNCH_BLOCKING"

# --- allocator: left as the kit sets it unless AFS_ALLOC says otherwise ---------------------------------------------------
# The kit's alloc_expandable lever exports expandable_segments:True (exact, big; fast steps aside beside its CUDA graph) and keeps an
# operator's own value; expandable segments leaked device memory on ROCm 7.2 in the ESMFold2 port. Stock runs torch's default.
case "${AFS_ALLOC:-}" in
  True|true)   export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" ;;
  False|false) export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False" ;;
esac

# --- start-up fixes applied in memory, never in the kit tree ------------------------------------------------------------
# AFS_BOOT names them (scripts/boot/sitecustomize.py), per RUN; unset = nothing is armed. The directory goes on PYTHONPATH
# unconditionally (the stock subprocess keeps PYTHONPATH minus opt/; with AFS_BOOT unset the file does nothing).
case ":${PYTHONPATH:-}:" in
  *":$D/scripts/boot:"*) ;;
  *) export PYTHONPATH="$D/scripts/boot${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

# --- threads: one Trento chiplet (8 cores) per GCD --------------------------------------------------------------------------
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}" NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-$OMP_NUM_THREADS}"

echo "[afs] venv=$VIRTUAL_ENV kit=$D/kit/atlasfold stack_key=$MODEL_OPT_STACK_KEY weights=$ATLASFOLD_WEIGHTS_DIR local=$AFS_LOCAL" \
     "GRAPH_PACKET_CAPTURE=$DEBUG_CLR_GRAPH_PACKET_CAPTURE LAUNCH_BLOCKING=${HIP_LAUNCH_BLOCKING:-unset}" \
     "ALLOC=${PYTORCH_CUDA_ALLOC_CONF:-unset(kit default)} BOOT=${AFS_BOOT:-none}"
