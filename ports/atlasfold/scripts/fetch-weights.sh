#!/bin/bash
# fetch-weights.sh DIR -- the three pinned AtlasFold weight repos (9 files, 7.9 GB, Hugging Face SeonghwanSeo: atlaslm-3b-base,
# atlasfold-260703, atlasfold-m-260725) into DIR/<repo>/..., by curl at the revisions stock/PINS.json pins, each file's sha256 checked
# against the pins, then the kit's own weights check (python -m atlasfold_opt install --weights DIR). Files already present at their
# pinned size are kept. Needs the network (Setonix compute nodes have outbound HTTPS). Exit 1 if any file is missing or off its pin.
set -uo pipefail
D=${AFS_ROOT:?source scripts/afs-env.sh first}
K=$D/kit/atlasfold
DIR=${1:?usage: fetch-weights.sh DIR}
mkdir -p "$DIR" || exit 1
list=$(python - "$K/stock/PINS.json" <<'PY'
import json, sys
for w in json.load(open(sys.argv[1]))["weights"]:
    print(w["repo"].split("/")[1], w["file"], w["bytes"], w["sha256"], w["url"], sep="\t")
PY
) || exit 1
t0=$SECONDS; bad=0
while IFS=$'\t' read -r repo name size sha url; do
  dest=$DIR/$repo/$name
  if [ ! -f "$dest" ] || [ "$(stat -c %s "$dest")" != "$size" ]; then
    mkdir -p "$(dirname "$dest")"
    t1=$SECONDS
    curl -fsSL --retry 5 --retry-delay 10 --retry-connrefused -C - --speed-limit 1048576 --speed-time 120 -o "$dest.part" "$url" \
      && mv -f "$dest.part" "$dest" || { echo "FAILED   $repo/$name"; bad=1; continue; }
    echo "fetched  $repo/$name $(stat -c %s "$dest") B in $((SECONDS - t1)) s"
  fi
  got=$(sha256sum "$dest" | cut -d' ' -f1)
  if [ "$got" = "$sha" ]; then echo "OK       $repo/$name"; else echo "MISMATCH $repo/$name ($got)"; bad=1; fi
done <<< "$list"
echo "transfer + sha256: $((SECONDS - t0)) s"
PYTHONPATH="$K/opt:$K/stock/src/src:$D/kit/common/opt_core${PYTHONPATH:+:$PYTHONPATH}" python -m atlasfold_opt install --weights "$DIR" || bad=1
exit $bad
