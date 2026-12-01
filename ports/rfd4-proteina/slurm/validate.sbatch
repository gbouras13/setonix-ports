#!/bin/bash
#SBATCH --job-name=rfd4-proteina-validate
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:50:00
#SBATCH --output=rfd4-proteina-validate.%j.out

# The rfd4-proteina image against the native port, on one Setonix MI250X GCD.
#   sbatch --account=<project>-gpu validate.sbatch SIF=<the .sif> OUT=<dir> NATIVE_D=<the native rfd4-setonix tree> \
#          [WEIGHTS=<default $NATIVE_D/weights>] [HF=<default $NATIVE_D/.cache/hf>] [PARTS=check,bytes,fetch]
#   (arguments, not variables: Setonix sets SBATCH_EXPORT=NONE). PARTS picks the sections, default check,bytes.
#
# 1. check  `rfd4-proteina check --design`: versions, THE GUARD SECTION (every CUDA-only package absent and both cuEquivariance
#           switches off -- the property this whole port rests on), the entry point not shadowed by upstream's rfd4-generate, the GCD,
#           every GPU library loaded from inside the image, and one 100-residue monomer end to end with its backbone geometry.
# 2. bytes  the same designs the native tree produced, run again inside the image and compared DESIGN FOR DESIGN. One GCD, seed 42,
#           three cases: the eager route (compile_lengths=null), the compiled route at batch 1, and the compiled route at batch 16.
#           Each against the native output.
#
#           THE COMPARISON IGNORES THREE CIF HEADER FIELDS, and must. RFD4-Proteina stamps _entry.date, _entry.time and
#           _entry.author (the invoking username) into every CIF it writes, so two bitwise-identical designs NEVER match on raw
#           bytes. A plain `cmp` here would fail 100 % of the time for a reason that has nothing to do with the image. tools/
#           rfd4_compare.py strips exactly those three lines and reports both numbers, so the distinction stays visible.
#
#           What this section actually asks: an interpreter built elsewhere (python-build-standalone 3.12.12, not cray-python
#           3.12.12), a venv built elsewhere from the same lock, and torch's ROCm kernels pruned to gfx90a must still produce the
#           native designs.
# 3. fetch  `rfd4-proteina fetch-weights` into node-local disk, then a byte comparison with the native copy. The image's answer to
#           the /scratch purge. Off by default: it re-downloads ~1.7 GB.
#
# NOTE ON WHAT IS **NOT** CLAIMED. There is no kit for RFD4-Proteina, so there is no NVIDIA reference run anywhere in this project.
# This job proves the IMAGE reproduces the NATIVE port on this card. It does not and cannot show that either reproduces an H100.
set -uo pipefail
for a in "$@"; do
  case "$a" in
    SIF=*|OUT=*|NATIVE_D=*|WEIGHTS=*|HF=*|PARTS=*) export "${a?}" ;;
    *) echo "unknown argument '$a': SIF= OUT= NATIVE_D= [WEIGHTS=] [HF=] [PARTS=]"; exit 2 ;;
  esac
done
PARTS=${PARTS:-check,bytes}
has() { case ",$PARTS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
: "${SIF:?SIF=}" "${OUT:?OUT=}" "${NATIVE_D:?NATIVE_D=}"
WEIGHTS=${WEIGHTS:-$NATIVE_D/weights}
HF=${HF:-$NATIVE_D/.cache/hf}
INPUT=data/benchmarks/monomer/monomer-short.cif.zst
O=$OUT/validate.${SLURM_JOB_ID:-local}
mkdir -p "$O" && cd "$O" || exit 3

for f in "$SIF" "$NATIVE_D/venv-stock/bin/activate" "$NATIVE_D/stock/RFD4-Proteina/$INPUT"; do
  [ -e "$f" ] || { echo "MISSING: $f"; exit 3; }
done
module load singularity/4.3.5-nohost > /dev/null 2>&1 || module load singularityce/4.3.5 > /dev/null 2>&1 \
  || { echo "ABORT: no singularity 4.3.5 module"; exit 3; }

export RFD4_TMP=/tmp/rfd4-$USER-${SLURM_JOB_ID:-local}
mkdir -p "$RFD4_TMP"
trap 'rm -rf "$RFD4_TMP"' EXIT
STOCK_BUCKETS='[128,160,192,224,256,288,320,352,384,448,512,640,768,896,1024]'
rc_all=0

# Run WITHOUT --rocm: the host's ROCm 6.3.0 libraries share sonames with the image's 7.2 ones.
SING="singularity exec -B $WEIGHTS:/weights -B $HF:/hf -B $RFD4_TMP:$RFD4_TMP $SIF"

if has check; then
  echo "######## 1. check --design"
  $SING env DATA_PATH=/weights HF_HOME=/hf RFD4_TMP="$RFD4_TMP" \
      rfd4-proteina check --design 2>&1 | tee "$O/check.log"
  rc=${PIPESTATUS[0]}
  echo "check rc=$rc"
  [ "$rc" -ne 0 ] && rc_all=1
fi

if has bytes; then
  echo
  echo "######## 2. image designs against native designs"

  run_native () {  # name  buckets  batch
    local name=$1 buckets=$2 batch=$3
    ( . "$NATIVE_D/venv-stock/bin/activate"
      cd "$NATIVE_D/stock/RFD4-Proteina"
      export DATA_PATH="$WEIGHTS" HF_HOME="$HF" DISABLE_CUEQUIVARIANCE=1 DEBUG_CLR_GRAPH_PACKET_CAPTURE=0
      export TORCHINDUCTOR_CACHE_DIR="$RFD4_TMP/ind-native-$name"
      rfd4-generate inference_experiment=quickstart inputs="$INPUT" seed=42 \
        num_replicates="$batch" batch_size="$batch" compile_lengths="$buckets" \
        out_dir="$O/native/$name" ) > "$O/native-$name.log" 2>&1
    echo $?
  }

  run_image () {  # name  buckets  batch
    local name=$1 buckets=$2 batch=$3
    $SING env DATA_PATH=/weights HF_HOME=/hf RFD4_TMP="$RFD4_TMP" \
        TORCHINDUCTOR_CACHE_DIR="$RFD4_TMP/ind-image-$name" \
        rfd4-proteina generate inference_experiment=quickstart inputs="$INPUT" seed=42 \
          num_replicates="$batch" batch_size="$batch" compile_lengths="$buckets" \
          out_dir="$O/image/$name" > "$O/image-$name.log" 2>&1
    echo $?
  }

  # name        compile_lengths   batch   what it covers
  # eager       null              1       the unpadded trunk
  # compiled    stock buckets     1       the default config's Inductor path
  # batch16     stock buckets     16      the recommended production setting
  for case in "eager:null:1" "compiled:$STOCK_BUCKETS:1" "batch16:$STOCK_BUCKETS:16"; do
    name=${case%%:*}; rest=${case#*:}; buckets=${rest%:*}; batch=${rest##*:}
    echo
    echo "---- $name (compile_lengths=$buckets batch_size=$batch)"
    rn=$(run_native "$name" "$buckets" "$batch")
    ri=$(run_image  "$name" "$buckets" "$batch")
    echo "  native rc=$rn  image rc=$ri"
    if [ "$rn" -ne 0 ] || [ "$ri" -ne 0 ]; then
      echo "  a run failed; tails follow"
      tail -20 "$O/native-$name.log" "$O/image-$name.log"
      rc_all=1
      continue
    fi
    $SING rfd4-proteina compare "$O/native/$name" "$O/image/$name" || rc_all=1
  done
fi

if has fetch; then
  echo
  echo "######## 3. fetch-weights into node-local disk"
  FW=$RFD4_TMP/fetched
  $SING env RFD4_TMP="$RFD4_TMP" rfd4-proteina fetch-weights "$FW" > "$O/fetch.log" 2>&1
  rc=$?
  echo "fetch rc=$rc"
  if [ "$rc" -eq 0 ]; then
    for f in $(cd "$FW" && find . -type f -size +100M 2>/dev/null); do
      if [ -f "$WEIGHTS/$f" ]; then
        if cmp -s "$FW/$f" "$WEIGHTS/$f"; then echo "  identical: $f"; else echo "  DIFFERS: $f"; rc_all=1; fi
      fi
    done
  else
    tail -20 "$O/fetch.log"; rc_all=1
  fi
fi

echo
if [ "$rc_all" -eq 0 ]; then echo "######## VALIDATE PASS"; else echo "######## VALIDATE FAIL"; fi
exit $rc_all
