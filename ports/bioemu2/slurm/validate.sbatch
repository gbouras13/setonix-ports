#!/bin/bash
#SBATCH --job-name=bioemu2-validate
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=01:40:00
#SBATCH --output=bioemu2-validate.%j.out

# The bioemu2 image against the native port, on one Setonix MI250X GCD.
#   sbatch --account=<project>-gpu validate.sbatch SIF=<the .sif> OUT=<dir> NATIVE_D=<the native bioemu2-setonix tree> \
#          [HF=<default $NATIVE_D/hf>] [MSA=<default $NATIVE_D/cache/msa>] [PARTS=check,bytes,fetch]
#   (arguments, not variables: Setonix sets SBATCH_EXPORT=NONE). PARTS picks the sections, default check,bytes.
#
# 1. check  `bioemu2 check --sample`: versions, THE BOOT SECTION (both fixes armed and in effect, cuEquivariance absent -- the
#           property this whole port rests on), the entry point not shadowed by upstream's console script OF THE SAME NAME, the
#           GCD, every GPU library loaded from inside the image, and chignolin end to end.
# 2. bytes  the same samples the native tree produced, run again inside the image and compared BYTE FOR BYTE. One GCD, seed 0,
#           three cases: 6MRR structure mode at batch 5, 1AKE-A equilibrium mode at batch 8, and chignolin equilibrium at batch 32.
#
#           WHAT IS COMPARED, AND WHY NOT THE XTC ALONE. tools/be2_compare.py compares upstream's OWN resumable-batch files
#           (partial/samples_*.npy), which hold the exact float32 coordinates, BEFORE it compares the XTC. The XTC is quantised to
#           1e-3 nm, so two runs differing in the last bits would still match there: a pass on the XTC alone would be weaker than
#           it looks. Both numbers are printed.
#
#           Unlike the rfd4-proteina port, no header field has to be excused here: BioEmu2's outputs carry no timestamp, so this
#           is a true byte comparison with nothing stripped.
#
#           What this section actually asks: an interpreter built elsewhere (python-build-standalone 3.12.12, not cray-python
#           3.12.12), a venv built elsewhere from the same lock, and torch's ROCm kernels pruned to gfx90a must still produce the
#           native samples, bit for bit.
# 3. fetch  `bioemu2 fetch-weights` into node-local disk, then a byte comparison with the native checkpoint. The image's answer to
#           the /scratch purge. Off by default: it re-downloads ~2 GB.
#
# WHAT IS **NOT** CLAIMED. There is no kit for BioEmu2 and no NVIDIA reference run in this project, and on this card the
# checkpoint's cuEquivariance triangle kernel cannot run at all -- the port substitutes upstream's own torch variant. So "exact"
# here means the native port on this card, NOT bit-for-bit agreement with an NVIDIA GPU, which would be impossible to claim.
set -uo pipefail
for a in "$@"; do
  case "$a" in
    SIF=*|OUT=*|NATIVE_D=*|HF=*|MSA=*|PARTS=*) export "${a?}" ;;
    *) echo "unknown argument '$a': SIF= OUT= NATIVE_D= [HF=] [MSA=] [PARTS=]"; exit 2 ;;
  esac
done
PARTS=${PARTS:-check,bytes}
has() { case ",$PARTS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
: "${SIF:?SIF=}" "${OUT:?OUT=}" "${NATIVE_D:?NATIVE_D=}"
HF=${HF:-$NATIVE_D/hf}
MSA=${MSA:-$NATIVE_D/cache/msa}
O=$OUT/validate.${SLURM_JOB_ID:-local}
mkdir -p "$O" && cd "$O" || exit 3

for f in "$SIF" "$NATIVE_D/venv/bin/python" "$NATIVE_D/inputs/6mrr.yaml" "$HF"; do
  [ -e "$f" ] || { echo "MISSING: $f"; exit 3; }
done
module load singularity/4.3.5-nohost > /dev/null 2>&1 || module load singularityce/4.3.5 > /dev/null 2>&1 \
  || { echo "ABORT: no singularity 4.3.5 module"; exit 3; }

export BE2_TMP=/tmp/bioemu2-$USER-${SLURM_JOB_ID:-local}
mkdir -p "$BE2_TMP"
trap 'rm -rf "$BE2_TMP"' EXIT
rc_all=0

# Warm the native venv's largest shared objects into the page cache before timing anything. /scratch has degraded to a few MB/s
# on this machine before now, and a cold `import triton` off Lustre can stall for many minutes with nothing in the log.
echo "pre-reading the native venv's large libraries ($(date +%T))"
find "$NATIVE_D/venv" -name '*.so*' -size +32M -exec cat {} + > /dev/null 2>&1 || true
echo "pre-read done ($(date +%T))"

# Run WITHOUT --rocm: the host's ROCm 6.3.0 libraries share sonames with the image's 7.2 ones.
# The MSA cache is bound read-only-in-effect: both sides read the same alignments, so neither queries ColabFold and the
# comparison cannot be confounded by two different MSAs.
SING="singularity exec -B $HF:/hf -B $MSA:/msa -B $BE2_TMP:$BE2_TMP -B $O:$O $SIF"
IMG_ENV="HF_HOME=/hf BIOEMU2_MSA_CACHE=/msa BE2_TMP=$BE2_TMP"

if has check; then
  echo "######## 1. check --sample"
  $SING env $IMG_ENV bioemu2 check --sample 2>&1 | tee "$O/check.log"
  rc=${PIPESTATUS[0]}
  echo "check rc=$rc"
  [ "$rc" -ne 0 ] && rc_all=1
fi

if has bytes; then
  echo
  echo "######## 2. image samples against native samples"

  run_native () {  # name  system  mode  n
    local name=$1 sys=$2 mode=$3 n=$4
    # scripts/be2-env.sh, not a hand-rolled environment: it puts the Triton, Inductor and MIOpen caches on node-local disk.
    # Without it they default under $HOME, which is a 1 GB quota on Setonix -- the native arm of the first validation run
    # (55664064) stalled during import and the job hit its time limit with only the first boot line written.
    ( cd "$NATIVE_D"
      # shellcheck disable=SC1091
      . "$NATIVE_D/scripts/be2-env.sh"
      export HF_HOME="$HF" HF_HUB_OFFLINE=1 BIOEMU2_MSA_CACHE="$MSA"
      "$NATIVE_D/venv/bin/python" "$NATIVE_D/tools/be2_run.py" --system "$NATIVE_D/inputs/$sys" \
        --mode "$mode" --num-samples "$n" --batch-size "$n" --seed 0 --out "$O/native/$name" ) > "$O/native-$name.log" 2>&1
    echo $?
  }

  run_image () {  # name  system  mode  n
    local name=$1 sys=$2 mode=$3 n=$4
    $SING env $IMG_ENV bioemu2 run --system "/opt/bioemu2/inputs/$sys" \
        --mode "$mode" --num-samples "$n" --batch-size "$n" --seed 0 --out "$O/image/$name" > "$O/image-$name.log" 2>&1
    echo $?
  }

  # name        system          mode          n    what it covers
  # 6mrr        6mrr.yaml       structure     5    structure mode, the fold the native port validated against its crystal
  # 1ake        1ake_a.yaml     equilibrium   8    equilibrium mode at a production length (214 aa), the trunk's torch trimul path
  # chignolin   chignolin.yaml  equilibrium  32    a large batch, the smallest system (batch effects, not length)
  for case in "6mrr:6mrr.yaml:structure:5" "1ake:1ake_a.yaml:equilibrium:8" "chignolin:chignolin.yaml:equilibrium:32"; do
    name=${case%%:*}; rest=${case#*:}; sys=${rest%%:*}; rest=${rest#*:}; mode=${rest%%:*}; n=${rest##*:}
    echo
    echo "---- $name ($sys, $mode, $n samples)"
    echo "  native start $(date +%T)"; rn=$(run_native "$name" "$sys" "$mode" "$n")
    echo "  image  start $(date +%T)"; ri=$(run_image  "$name" "$sys" "$mode" "$n")
    echo "  done $(date +%T): native rc=$rn  image rc=$ri"
    if [ "$rn" -ne 0 ] || [ "$ri" -ne 0 ]; then
      echo "  a run failed; tails follow"
      tail -20 "$O/native-$name.log" "$O/image-$name.log"
      rc_all=1
      continue
    fi
    $SING env $IMG_ENV bioemu2 compare "$O/native/$name" "$O/image/$name" || rc_all=1
  done
fi

if has fetch; then
  echo
  echo "######## 3. fetch-weights into node-local disk"
  FW=$BE2_TMP/fetched
  $SING env $IMG_ENV bioemu2 fetch-weights "$FW" > "$O/fetch.log" 2>&1
  rc=$?
  echo "fetch rc=$rc"
  if [ "$rc" -eq 0 ]; then
    n=0
    for f in $(cd "$FW" && find . -type f -size +100M 2>/dev/null); do
      native=$HF/${f#./}
      if [ -f "$native" ]; then
        n=$((n + 1))
        if cmp -s "$FW/$f" "$native"; then echo "  identical: $f"; else echo "  DIFFERS: $f"; rc_all=1; fi
      fi
    done
    [ "$n" -gt 0 ] || { echo "  no large file matched the native cache's layout"; rc_all=1; }
  else
    tail -20 "$O/fetch.log"; rc_all=1
  fi
fi

echo
if [ "$rc_all" -eq 0 ]; then echo "######## VALIDATE PASS"; else echo "######## VALIDATE FAIL"; fi
exit $rc_all
