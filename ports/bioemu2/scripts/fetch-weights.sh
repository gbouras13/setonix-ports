#!/bin/bash
# fetch-weights.sh -- download the pinned BioEmu2 checkpoint into a Hugging Face cache you own.
#
#   bioemu2 fetch-weights DIR [--revision REV]
#
# DIR becomes a Hugging Face cache (DIR/hub/models--microsoft--bioemu2/...). Pass it back to a run as HF_HOME=DIR, which is what
# upstream's own checkpoint resolution reads; with HF_HUB_OFFLINE=1 (the entry point's default) nothing then contacts the Hub.
#
# WHAT IS PINNED, AND WHY BY COMMIT. The image carries upstream at a fixed commit, and upstream's SUPPORTED_CHECKPOINTS names only
# the DIRECTORY (`bioemu2-preview`), not a repository revision -- so a later commit to the Hugging Face repository could change the
# files under that name without the code noticing. This script therefore pins the REVISION as well, to the one the native port
# validated. --revision overrides it, which is how you would adopt a new checkpoint deliberately.
#
# Only the two files the model needs are fetched (checkpoint.ckpt ~2 GB and config.yaml), not the whole repository. MIT, ungated:
# no token, no licence click-through. HF_TOKEN is honoured if set, for rate limits only.
set -euo pipefail

REVISION=dd4b0c1b69984b68edcb6200a544213be4d75242
DEST=""
while [ $# -gt 0 ]; do
    case "$1" in
        --revision) REVISION=$2; shift 2 ;;
        -*) echo "usage: bioemu2 fetch-weights DIR [--revision REV]" >&2; exit 2 ;;
        *) DEST=$1; shift ;;
    esac
done
[ -n "$DEST" ] || { echo "usage: bioemu2 fetch-weights DIR [--revision REV]" >&2; exit 2; }

mkdir -p "$DEST"
DEST=$(cd "$DEST" && pwd)
export HF_HOME="$DEST"

echo "[fetch-weights] destination (a Hugging Face cache): $DEST"
echo "[fetch-weights] microsoft/bioemu2 @ $REVISION, checkpoint directory bioemu2-preview"

python - "$REVISION" <<'EOF'
import hashlib
import sys

from huggingface_hub import hf_hub_download

rev = sys.argv[1]
for name in ("checkpoints/bioemu2-preview/config.yaml", "checkpoints/bioemu2-preview/checkpoint.ckpt"):
    path = hf_hub_download("microsoft/bioemu2", name, revision=rev)
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    print(f"  {name}\n    {path}\n    sha256 {h.hexdigest()}")
EOF

echo "[fetch-weights] done. Run with  HF_HOME=$DEST  (the entry point keeps HF_HUB_OFFLINE=1, so nothing is fetched again)."
