#!/bin/bash
#SBATCH --job-name=chimerax-rocm-validate
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --output=chimerax-rocm-validate.%j.out

# The chimerax-rocm image on one Setonix GCD: the image's own check, then ChimeraX-ROCm's full test suite (tests/run_tests.slurm of
# the pinned release, which the image carries) run inside the image on the image's ROCm 7.2.4, WITHOUT --rocm.
#   sbatch --account=<project>-gpu validate.sbatch SIF=<the .sif> OUT=<dir> DATA=<test inputs> [PARTS=check,suite]
#   (arguments, not variables: Setonix sets SBATCH_EXPORT=NONE). DATA is the directory the release's tests/data/fetch_test_data.sh
#   filled (1UBQ, 1D3Z, 4V6X from RCSB and seven PHROG_structures oligomers, checked by sha256); fetch it once on a login node:
#     singularity exec <the .sif> cat /opt/chimerax-rocm/ChimeraX-ROCm/tests/data/fetch_test_data.sh > fetch.sh && bash fetch.sh DATA
#
# 1. check  `chimerax-rocm check --render DATA/1ubq.pdb`: versions, the bundle installed in the image, the one GCD this job was given
#           (and no other), every GPU library loaded from the image's /opt/rocm-7.2.4, and 1UBQ (`lighting full`) on the GPU against
#           ChimeraX's own llvmpipe image.
# 2. suite  the release's tests, each judged by the same report.json conditions as tests/run_tests.slurm:
#             kernel  exact triangle visibility against CPU ray casting, clip planes, refused malformed input
#             suite   36 features against ChimeraX's own (llvmpipe) images
#             cache   17 scene-cache invalidation steps
#             async   14 asynchronous-save cases
#             phrog   11 PHROG_structures renders >= 40 dB against llvmpipe
#           HIP RT (`method rt`) is not in this image and is not tested.
set -uo pipefail
for a in "$@"; do
  case "$a" in
    SIF=*|OUT=*|DATA=*|PARTS=*) export "${a?}" ;;
    *) echo "unknown argument '$a': SIF= OUT= DATA= [PARTS=]"; exit 2 ;;
  esac
done
PARTS=${PARTS:-check,suite}
has() { case ",$PARTS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
: "${SIF:?SIF=}" "${OUT:?OUT=}" "${DATA:?DATA=}"
SIF=$(readlink -f "$SIF"); DATA=$(readlink -f "$DATA"); OUT=$(readlink -m "$OUT")   # absolute: the job cds into OUT
O=$OUT/validate.${SLURM_JOB_ID:-local}
mkdir -p "$O" && cd "$O" || exit 3
for f in "$SIF" "$DATA/1ubq.pdb" "$DATA/phrog/pdb"; do
  [ -e "$f" ] || { echo "MISSING: $f"; exit 3; }
done
module load singularity/4.3.5-nohost > /dev/null 2>&1 || module load singularity/4.1.0-nohost > /dev/null 2>&1 \
  || { echo "ABORT: no singularity/4.3.5-nohost (or 4.1.0-nohost) module"; exit 3; }
L=/tmp/chimerax-rocm-validate-$USER-${SLURM_JOB_ID:-$$}
mkdir -p "$L"
trap 'rm -rf "$L"' EXIT
export SINGULARITY_CACHEDIR=$L/sing-cache APPTAINER_CACHEDIR=$L/sing-cache
echo "node $(hostname), $(date -Is); ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-unset}"
sha256sum "$SIF" | tee sif.sha256
# ChimeraX's per-user directories: node-local and per job, so no user-installed bundle can stand in for the image's.
X="singularity exec -B $O,$DATA --env CHIMERAX_ROCM_HOME=$L/home $SIF chimerax-rocm"
$X version | tee version.txt
T=/opt/chimerax-rocm/ChimeraX-ROCm/tests
rc=0

if has check; then
  echo "== check"
  $X check --render "$DATA/1ubq.pdb" --keep "$O/check" 2>&1 | tee check.log
  [ "${PIPESTATUS[0]}" = 0 ] || rc=1
fi

if has suite; then
  STAMP="$O/.run_started"; : > "$STAMP"
  judge() {   # judge NAME REPORT PYTHON-EXPRESSION-ON-r: the release's own pass conditions (tests/run_tests.slurm)
    python3 - "$2" "$STAMP" "$3" <<'PY' && echo "$1 PASSED" || { echo "$1 FAILED"; rc=1; }
import json, os, sys
rep, stamp, expr = sys.argv[1:]
if not os.path.exists(rep) or os.path.getmtime(rep) < os.path.getmtime(stamp):
    print(f"{rep}: missing or left over from an earlier run"); sys.exit(1)
r = json.load(open(rep))
sys.exit(0 if eval(expr) else 1)
PY
  }
  stage() {   # stage NAME FILTER COMMAND...
    local name=$1 filter=$2; shift 2
    "$@" > "$O/$name.log" 2>&1; local ec=$?
    grep -E "$filter" "$O/$name.log" | cut -c1-400
    [ $ec = 0 ] || { echo "$name exited with status $ec (log: $O/$name.log)"; rc=1; }
  }
  echo "== kernel"
  stage kernel "DEVICE|VALIDATION|BIG run 3|Error" $X python $T/test_kernel.py "$O/kernel"
  judge kernel "$O/kernel/report.json" "r['validation']['triangle_id_mismatch'] == 0 and r['validation']['coverage_mismatch'] == 0 and r['clip_validation']['coverage_mismatch'] <= 0.001 * r['clip_validation']['pixels'] and r['clip_validation']['coverage_cpu'] < r['clip_validation']['coverage_unclipped'] and r['input_validation']['all_refused'] and r['input_validation']['flat_arrays_identical']"
  echo "== suite"
  stage suite '^\{|SUITE|Traceback' $X chimerax --offscreen --exit --script "$T/test_suite.py $DATA/1ubq.pdb $O/suite"
  judge suite "$O/suite/report.json" "r['passed']"
  echo "== cache"
  stage cache '^\{|CACHE|Traceback' $X chimerax --offscreen --exit --script "$T/test_cache.py $DATA $O/cache"
  judge cache "$O/cache/report.json" "r['passed']"
  echo "== async"
  stage async '^\{|ASYNC|Traceback' $X chimerax --offscreen --exit --script "$T/test_async.py $DATA/1ubq.pdb $O/async chimerax"
  judge async "$O/async/report.json" "r['passed']"
  echo "== phrog"
  stage phrog 'REGRESSION|Traceback' $X chimerax --offscreen --exit --script "$T/regress.py $DATA/phrog/pdb $O/phrog 40"
  judge phrog "$O/phrog/report.json" "r['passed']"
fi
echo "CHIMERAX-ROCM VALIDATION $([ $rc = 0 ] && echo PASSED || echo FAILED) ($O)"
exit $rc
