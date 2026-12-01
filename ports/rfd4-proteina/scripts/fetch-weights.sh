#!/bin/bash
# fetch-weights.sh -- download the pinned RFD4-Proteina model snapshot.
#
#   rfd4-proteina fetch-weights DIR [extra args for upstream's downloader]
#
# This calls UPSTREAM'S OWN scripts/download_assets.sh rather than curling a URL, because that script
# resolves the repository and revision from configs/inference.yaml (via scripts/oracle_artifacts.sh),
# which is upstream's single source of truth for the pinned model revision. Hardcoding a URL here
# would silently drift from the checkout the image carries.
#
# --skip-of3 is passed by default: the OpenFold3 refolding oracle is a ~5 GB apptainer image used only
# for upstream's optional metrics, and it cannot run inside this container anyway. Pass --with-of3 to
# let the downloader try.
#
# The weights are BSD-3 and ungated -- no token, no licence click-through. HF_TOKEN is honoured if set,
# for rate limits only.
set -euo pipefail

DEST=${1:-}
if [ -z "$DEST" ] || [ "${DEST#-}" != "$DEST" ]; then
    echo "usage: rfd4-proteina fetch-weights DIR [--with-of3] [other download_assets.sh args]" >&2
    exit 2
fi
shift

W=${RFD4_ROOT:-/opt/rfd4}
STOCK=$W/stock
[ -x "$STOCK/scripts/download_assets.sh" ] || {
    echo "missing $STOCK/scripts/download_assets.sh -- the image's upstream checkout is incomplete" >&2
    exit 3
}

WITH_OF3=0
ARGS=()
for a in "$@"; do
    case "$a" in
        --with-of3) WITH_OF3=1 ;;
        *) ARGS+=("$a") ;;
    esac
done
[ "$WITH_OF3" = 0 ] && ARGS+=(--skip-of3)

mkdir -p "$DEST"
DEST=$(cd "$DEST" && pwd)
export DATA_PATH="$DEST"
# Keep the Hugging Face cache beside the destination unless the caller placed it: the default would be
# $HOME, which is 1 GB on Setonix.
export HF_HOME="${HF_HOME:-$DEST/.hf}"
mkdir -p "$HF_HOME"

echo "[fetch-weights] destination: $DEST"
echo "[fetch-weights] HF_HOME:     $HF_HOME"
echo "[fetch-weights] repository and revision come from configs/inference.yaml (upstream's pin)"
grep -nE "hf_ckpt_path|hf_ckpt_revision" "$STOCK/configs/inference.yaml" 2>/dev/null | sed 's/^/  /' || true

cd "$STOCK"
bash scripts/download_assets.sh "$DEST" "${ARGS[@]}"

echo "[fetch-weights] what landed:"
find "$DEST" "$HF_HOME" -type f -size +100M -printf '  %10s  %p\n' 2>/dev/null | sort -rn | head -10
echo "[fetch-weights] done. Pass it to a run as DATA_PATH=$DEST, or hf_ckpt_path=nvidia/RFD4-Proteina"
echo "                with HF_HOME=$HF_HOME to read the cached copy."
