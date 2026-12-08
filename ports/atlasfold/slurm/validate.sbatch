#!/bin/bash
#SBATCH --job-name=atlasfold-validate
#SBATCH --partition=gpu-highmem
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=atlasfold-validate.%j.out

# The atlasfold image against the native port, on one Setonix GPU node (8 MI250X GCDs).
#   sbatch --account=<project>-gpu validate.sbatch SIF=<the .sif> OUT=<dir> NATIVE_D=<the native atlasfold-setonix tree> \
#          [REF=<native outputs, default $NATIVE_D/out/valid3.54242569>] [WEIGHTS=<default $NATIVE_D/weights>] [PARTS=check,bytes,fetch]
#   (arguments, not variables: Setonix sets SBATCH_EXPORT=NONE). PARTS picks the sections, default all three.
#
# 1. check  `atlasfold check --predict`: versions, the kit's pin check, the weights through the kit's sha256 check, every GPU library
#           loaded from inside the image, a matmul on each GCD, the nvidia-smi shim, and the barstar:barnase multimer through stock and
#           exact inside the image, compared byte for byte.
# 2. bytes  the 48 bench monomers (105-497 residues), --det 1, stock defaults, the four routes as the native job valid3 (54242569) ran
#           them, one GCD each, side by side: stock (lane S), exact (X), fast (FN: ptxasm, denoiser graph off), big (BX: ptxasm). Each
#           against its native output, byte for byte: an interpreter built elsewhere (python-build-standalone 3.11.14, not cray-python
#           3.11.7), a venv built elsewhere from the same lock, and torch's ROCm kernels pruned to gfx90a must still give the native bytes.
# 3. fetch  `atlasfold fetch-weights` into node-local disk: the 9 files from Hugging Face at their pinned revisions, sha256 against the
#           pins, the kit's own check, then a byte comparison with the native copies. The image's answer to the /scratch purge.
set -uo pipefail
for a in "$@"; do
  case "$a" in
    SIF=*|OUT=*|NATIVE_D=*|REF=*|WEIGHTS=*|PARTS=*) export "${a?}" ;;
    *) echo "unknown argument '$a': SIF= OUT= NATIVE_D= [REF=] [WEIGHTS=] [PARTS=]"; exit 2 ;;
  esac
done
PARTS=${PARTS:-check,bytes,fetch}
has() { case ",$PARTS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
: "${SIF:?SIF=}" "${OUT:?OUT=}" "${NATIVE_D:?NATIVE_D=}"
REF=${REF:-$NATIVE_D/out/valid3.54242569}
WEIGHTS=${WEIGHTS:-$NATIVE_D/weights}
BENCH=$NATIVE_D/inputs/bench/bench48.fasta
O=$OUT/validate.${SLURM_JOB_ID:-local}
mkdir -p "$O" && cd "$O" || exit 3
for f in "$SIF" "$WEIGHTS/atlaslm-3b-base" "$BENCH" "$REF/S" "$REF/X" "$REF/FN" "$REF/BX"; do
  [ -e "$f" ] || { echo "MISSING: $f"; exit 3; }
done
module load singularity/4.3.5-nohost > /dev/null 2>&1 || module load singularity/4.1.0-nohost > /dev/null 2>&1 \
  || { echo "ABORT: no singularity/4.3.5-nohost (or 4.1.0-nohost) module"; exit 3; }
L=/tmp/afs-validate-$USER-${SLURM_JOB_ID:-$$}
mkdir -p "$L"
export SINGULARITY_CACHEDIR=$L/sing-cache APPTAINER_CACHEDIR=$L/sing-cache AFS_CACHE=$L/cache
trap 'rm -rf "$L"' EXIT
C=(singularity exec --bind "$L:$L" --bind "$O:$O" --bind "$NATIVE_D:$NATIVE_D" "$SIF" atlasfold)    # never --rocm
FAIL=0
note() { printf '\n######## %s\n' "$*"; }

echo "=== node $(hostname)  job ${SLURM_JOB_ID:-?}  $(date)  image $SIF ($(du -h "$SIF" | cut -f1)) ==="
"${C[@]}" version | sed 's/^/  /'
t0=$SECONDS; cat "$SIF" > /dev/null; echo "pre-read the image: $((SECONDS - t0)) s"

# ---------------------------------------------------------------------------------------------------- 3 (started first: network only)
FW=$L/weights-fetched
if has fetch; then
  ( AFS_LOCAL=$L/fetch-local "${C[@]}" fetch-weights "$FW" > "$O/fetch.log" 2>&1; echo "rc=$?" >> "$O/fetch.log" ) &
  FETCH_PID=$!
fi

# ---------------------------------------------------------------------------------------------------- 2. bytes (GCDs 0-3)
# started before the check so the lanes run side by side as natively; the check uses GCDs 4-7
RUNS=("S|0|stock" "X|1|exact" "FN|2|fast" "BX|3|big")
PIDS=()
if has bytes; then
  for r in "${RUNS[@]}"; do
    IFS='|' read -r tag gcd route <<< "$r"
    d=$O/bytes/$tag; mkdir -p "$d"
    (
      export ROCR_VISIBLE_DEVICES=$gcd AFS_LOCAL=$L/run-$tag
      t0=$SECONDS
      "${C[@]}" pred "$route" --weights "$WEIGHTS" -- monomer --input-fasta "$BENCH" --out-dir "$d/out" --save-confidence-arrays > "$d/run.log" 2>&1
      echo "RESULT tag=$tag gcd=$gcd route=$route rc=$? wall_s=$((SECONDS - t0))" > "$d/result.txt"
    ) &
    PIDS+=($!)
  done
fi

# ---------------------------------------------------------------------------------------------------- 1. check (GCDs 4-7)
if has check; then
  note "1. atlasfold check --predict (GCDs 4-7; barstar:barnase, stock vs exact inside the image)"
  ROCR_VISIBLE_DEVICES=4,5,6,7 AFS_LOCAL=$L/check "${C[@]}" check --weights "$WEIGHTS" --predict --keep "$O/check_predict" > check.log 2>&1; rc=$?
  sed 's/^/  /' check.log
  echo "check rc=$rc"; [ "$rc" -eq 0 ] || FAIL=1
fi

if has bytes; then
  wait "${PIDS[@]}"
  note "2. the bench set, --det 1: each route in the image against the native job valid3 (54242569)"
  for r in "${RUNS[@]}"; do
    IFS='|' read -r tag gcd route <<< "$r"
    res=$(cat "$O/bytes/$tag/result.txt" 2>/dev/null || echo "RESULT tag=$tag (none)")
    phases=$(grep "^PHASE item" "$O/bytes/$tag/run.log" | awk '{for(i=1;i<=NF;i++){split($i,a,"=");v[a[1]]=a[2]} f+=v["fwd_s"]} END{printf "fold sum %.0f s", f}')
    if [ -d "$O/bytes/$tag/out" ]; then
      cmp=$("${C[@]}" compare "$REF/$tag" "$O/bytes/$tag/out" --quiet 2>&1); crc=$?
      cmp=$(printf '%s\n' "$cmp" | tail -1)
      if [ "$crc" -eq 0 ]; then v=IDENTICAL; else v=DIFFER; FAIL=1; fi
    else
      v=MISSING; cmp="(no output)"; FAIL=1
    fi
    case "$res" in *" rc=0 "*) ;; *) FAIL=1 ;; esac
    echo "  $v  $res  $phases"
    echo "      ${cmp:0:240}"
  done
fi

# ---------------------------------------------------------------------------------------------------- 3. fetch
if has fetch; then
  wait "$FETCH_PID"
  note "3. atlasfold fetch-weights (Hugging Face, pinned revisions) against the native copies"
  grep -E "OK |MISMATCH|FAILED|fetched|transfer|WEIGHTS|rc=" "$O/fetch.log" | sed 's/^/  /'
  frc=$(sed -n 's/^rc=//p' "$O/fetch.log" | tail -1)
  same=0; n=0
  while read -r f; do
    n=$((n + 1)); cmp -s "$f" "$WEIGHTS/${f#"$FW"/}" && same=$((same + 1))
  done < <(find "$FW" -type f ! -name '*.part')
  echo "  fetched files byte-identical to the native copies: $same/$n"
  [ "$frc" = 0 ] && [ "$n" = 9 ] && [ "$same" = 9 ] || FAIL=1
fi

echo
[ "$FAIL" = 0 ] && echo "VALIDATE PASS" || echo "VALIDATE FAIL"
exit $FAIL
