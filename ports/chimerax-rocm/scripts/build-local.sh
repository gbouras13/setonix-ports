#!/bin/bash
# Build the chimerax-rocm image PRIVATELY, on an authorised Podman host (on Setonix: setonix-podman01; not a login or compute node).
# UCSF ChimeraX may not be redistributed, so nothing here pushes, publishes or uses a shared cache: the Podman store, the OCI archive
# and the SIF stay in directories only you can read.
#
#   build-local.sh --deb CHIMERAX.deb --sha256 SHA256 --out DIR [--tag TAG]
#       the normal build: ChimeraX from the Ubuntu 24.04 .deb you downloaded from UCSF after accepting its licence (its sha256 as UCSF
#       or your own download recorded it), on the pinned ubuntu:24.04 (container/Dockerfile.chimerax-base)
#   build-local.sh --base-sif CHIMERAX.sif --out DIR [--tag TAG]
#       ChimeraX from an existing Singularity image of an installed, licensed ChimeraX (any Ubuntu release that runs ROCm 7.2's
#       libraries); its root file system becomes the base. For testing a ChimeraX/OS combination you already hold, without a .deb.
#
# Writes into DIR (mode 0700): chimerax-rocm-TAG.oci.tar, chimerax-rocm-TAG.sif (if `singularity` is on PATH: on setonix-podman01,
# `module load singularityce/4.3.5` first), chimerax-rocm-TAG.build.txt (provenance: inputs, digests, checksums) and the build log.
# Environment: PODMAN_STORAGE_OPTS (default: vfs with ignore_chown_errors, for rootless Podman without subordinate UIDs);
# PODMAN_ROOT (default ${TMPDIR:-/tmp}/chimerax-rocm-podman-$USER), the private store, kept between builds as a cache;
# remove it when done (`rm -rf` it, or `podman --root ... system reset`).
set -euo pipefail
umask 077
usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//' >&2; exit 2; }
deb="" sha="" sif="" out="" tag=local
while [ $# -gt 0 ]; do
  case "$1" in
    --deb) deb=$(realpath "$2"); shift 2 ;;
    --sha256) sha=$2; shift 2 ;;
    --base-sif) sif=$(realpath "$2"); shift 2 ;;
    --out) out=$(realpath -m "$2"); shift 2 ;;
    --tag) tag=$2; shift 2 ;;
    *) usage ;;
  esac
done
[ -n "$out" ] || usage
if [ -n "$deb" ]; then
  [ -z "$sif" ] && [ -f "$deb" ] && [[ "$sha" =~ ^[0-9a-fA-F]{64}$ ]] || usage
  echo "$sha  $deb" | sha256sum -c -
elif [ -n "$sif" ]; then
  [ -f "$sif" ] || usage
  command -v singularity > /dev/null || { echo "--base-sif needs singularity on PATH (module load singularityce/4.3.5)" >&2; exit 2; }
else
  usage
fi
command -v podman > /dev/null || { echo "no podman: run this on an authorised Podman build host" >&2; exit 2; }
port=$(cd "$(dirname "$0")/.." && pwd)
rev=$(git -C "$port" rev-parse HEAD 2>/dev/null || echo unknown)
[ -z "$(git -C "$port" status --porcelain -- . 2>/dev/null)" ] || rev="$rev+uncommitted"
mkdir -p "$out" && chmod 0700 "$out"
store=${PODMAN_ROOT:-${TMPDIR:-/tmp}/chimerax-rocm-podman-vfs-$USER}
mkdir -p "$store" && chmod 0700 "$store"
# setonix-podman01 runs rootless Podman with no subordinate UID range ("single mapping"): unpacking an image whose files belong to
# other users (the ROCm image's /etc/gshadow, group 42) fails at lchown, and its fuse-overlayfs (1.1.0) crashes under apt ("Transport
# endpoint is not connected"). The vfs driver with ignore_chown_errors works there (a full copy per layer: ~30 GB of $PODMAN_ROOT).
# PODMAN_STORAGE_OPTS replaces these options (e.g. "" to use your own containers/storage.conf).
if [ -z "${PODMAN_STORAGE_OPTS+x}" ]; then
  PODMAN_STORAGE_OPTS="--storage-driver vfs --storage-opt vfs.ignore_chown_errors=true"
fi
# shellcheck disable=SC2086  # PODMAN_STORAGE_OPTS is a list of options
pm() { podman --root "$store/root" --runroot "$store/run" ${PODMAN_STORAGE_OPTS:-} "$@"; }
work=$(mktemp -d "${TMPDIR:-/tmp}/chimerax-rocm-build.XXXXXX")
trap 'rm -rf "$work"' EXIT
log=$out/chimerax-rocm-$tag.build.log
exec > >(tee "$log") 2>&1
echo "chimerax-rocm private build, $(date -Is) on $(hostname); port $rev; store $store"

# 1. the licensed base
base=localhost/chimerax-base:$tag
if [ -n "$deb" ]; then
  source="deb $(basename "$deb") sha256 $sha"
  cp "$deb" "$work/chimerax.deb"
  cp "$port/container/Dockerfile.chimerax-base" "$work/Dockerfile"
  pm build --build-arg "CHIMERAX_DEB_SHA256=$sha" -t "$base" "$work"
  rm -f "$work/chimerax.deb"
else
  ssha=$(sha256sum "$sif" | cut -d' ' -f1)
  source="sif $(basename "$sif") sha256 $ssha"
  singularity build --sandbox "$work/rootfs" "$sif"
  # root-owned files, as in the image the SIF came from; Singularity's own metadata is not part of the OS
  tar --numeric-owner --owner=0 --group=0 --exclude=./.singularity.d --exclude=./.exec --exclude=./.run --exclude=./.shell \
      --exclude=./.test --exclude=./singularity --exclude=./environment -C "$work/rootfs" -c . \
    | pm import --change 'ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin' - "$base"
  chmod -R u+w "$work/rootfs" && rm -rf "$work/rootfs"
fi
echo "base: $source -> $base"

# 2. the port
img=localhost/chimerax-rocm:$tag
pm build -f "$port/container/Dockerfile" --build-arg "CHIMERAX_BASE=$base" --build-arg "CHIMERAX_SOURCE=$source" \
   --build-arg "SOURCE_REV=$rev" -t "$img" "$port"

# 3. private artefacts
oci=$out/chimerax-rocm-$tag.oci.tar
sifout=$out/chimerax-rocm-$tag.sif
rm -f "$oci" "$sifout"
pm save --format oci-archive -o "$oci" "$img"
if command -v singularity > /dev/null; then
  singularity build "$sifout" "oci-archive://$oci"
fi
chmod 0600 "$out"/chimerax-rocm-"$tag".*
{
  echo "built: $(date -Is) on $(hostname)"
  echo "port: $rev"
  echo "chimerax: $source"
  echo "image id: $(pm image inspect --format '{{.Id}}' "$img")"
  echo "base id: $(pm image inspect --format '{{.Id}}' "$base")"
  echo "rocm image: $(sed -n 's/^ARG ROCM_IMAGE=//p' "$port/container/Dockerfile")"
  pm run --rm "$img" version
  (cd "$out" && sha256sum "$(basename "$oci")" ${sifout:+$( [ -f "$sifout" ] && basename "$sifout")})
} > "$out/chimerax-rocm-$tag.build.txt"
chmod 0600 "$out/chimerax-rocm-$tag.build.txt"
cat "$out/chimerax-rocm-$tag.build.txt"
echo "PRIVATE: keep $out to yourself; do not push $img or publish the archive or the SIF."
