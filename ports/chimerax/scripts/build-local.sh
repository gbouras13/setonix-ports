#!/bin/bash
# Build on an authorised Podman host, not a Setonix login/compute node.
set -euo pipefail
umask 077
if [[ $# != 4 ]]; then
    echo "Usage: $0 LICENSED_UBUNTU_24_04_DEB SHA256 LOCAL_IMAGE_TAG OUTPUT_OCI_TAR" >&2
    exit 2
fi
deb=$(realpath "$1")
sha=$2
tag=$3
out=$(realpath -m "$4")
[[ "$sha" =~ ^[0-9a-fA-F]{64}$ ]] || { echo "Invalid SHA256" >&2; exit 2; }
[[ -f "$deb" && ! -e "$out" ]] || { echo "Missing installer or output already exists" >&2; exit 2; }
echo "$sha  $deb" | sha256sum -c -
port=$(cd "$(dirname "$0")/.." && pwd)
ctx=$(mktemp -d)
trap 'rm -rf "$ctx"' EXIT
cp "$deb" "$ctx/chimerax.deb"
cp "$port/container/Dockerfile.local" "$ctx/Dockerfile"
cp "$port/container/chimerax-setonix" "$ctx/chimerax-setonix"
# Do not push, export to a registry, or use shared build caches.
podman build --build-arg "CHIMERAX_DEB_SHA256=$sha" -t "$tag" "$ctx"
podman save --format oci-archive -o "$out" "$tag"
chmod 0600 "$out"
sha256sum "$out"
