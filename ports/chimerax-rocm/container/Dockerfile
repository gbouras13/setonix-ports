# syntax=docker/dockerfile:1.7
# ChimeraX-ROCm for Pawsey Setonix (AMD Instinct MI250X, gfx90a): headless UCSF ChimeraX whose images are rendered by a HIP compute
# rasteriser (https://github.com/linsalrob/ChimeraX-ROCm), on the ROCm 7.2.4 runtime of the other setonix-ports images.
#
# PRIVATE BUILD ONLY. UCSF ChimeraX is licensed per user/site and may not be redistributed, so this port has no GitHub Actions
# workflow and no public image: build it on an authorised Podman host with scripts/build-local.sh and keep the OCI archive, the SIF
# and every layer in private storage (README.md).
#
# Two stages:
#   build  the repository's pinned ROCm 7.2.4 image (the same digest as every other port). ChimeraX-ROCm at its pinned release commit;
#          libchxhip.so compiled for gfx90a; the ROCm runtime libraries libchxhip.so loads (its ldd closure under /opt/rocm and the
#          comgr library HIP opens at run time, a fraction of the 20 GB development image).
#   final  CHIMERAX_BASE: an image that already holds an installed, licensed ChimeraX. scripts/build-local.sh makes it, either from
#          the Ubuntu .deb you downloaded from UCSF (container/Dockerfile.chimerax-base) or, for testing, by importing an existing
#          ChimeraX SIF you are licensed to use. The port adds the ROCm runtime at /opt/rocm-7.2.4, the pinned source tree (the
#          corresponding source of the LGPL-2.1-only libchxhip.so) at /opt/chimerax-rocm/ChimeraX-ROCm, and installs the bundle
#          into ChimeraX's own site-packages, so nothing is installed per user and the read-only SIF is complete.
#
# Run on Setonix WITHOUT --rocm (it binds the host's ROCm 6.3.0 libraries, same sonames). `chimerax-rocm check` fails if any GPU
# library was loaded from outside the image. Context: ports/chimerax-rocm/.

ARG ROCM_IMAGE=docker.io/rocm/dev-ubuntu-24.04:7.2.4@sha256:bdc8e61026cbb844ede93d44d2c50055f51ebb2041906b60182bf3bee3139054
# CHIMERAX_BASE has no usable default: scripts/build-local.sh always passes the licensed base it has just made. The default is
# the same pinned ubuntu:24.04 as container/Dockerfile.chimerax-base only so that a base-less build resolves -- the repository's
# checks workflow runs `docker buildx build --check` over every port's Dockerfile, and a `localhost/...` default sends buildx to
# a registry on localhost that is not there. A build that reaches the final stage without a real base fails at once on the
# `command -v chimerax` below, which is the point: this image is nothing without a licensed ChimeraX.
ARG CHIMERAX_BASE=docker.io/library/ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391

# ------------------------------------------------------------------------------------------------ build: libchxhip.so + ROCm runtime
FROM ${ROCM_IMAGE} AS build
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8
# APT::Sandbox::User=root: rootless Podman without subordinate UIDs (setonix-podman01) cannot switch to apt's _apt user.
RUN apt-get -o APT::Sandbox::User=root update --quiet \
 && apt-get -o APT::Sandbox::User=root install --yes --quiet --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
ARG CHIMERAX_ROCM_REPO=https://github.com/linsalrob/ChimeraX-ROCm.git
ARG CHIMERAX_ROCM_COMMIT=f868c50f849498c10889fb09496fc46805738e44
ARG OFFLOAD_ARCH=gfx90a
# The release commit (v0.4.1), checked out clean; .git is dropped (the commit is recorded in source.txt).
RUN R=/opt/chimerax-rocm/ChimeraX-ROCm \
 && git clone --quiet --no-checkout "$CHIMERAX_ROCM_REPO" "$R" \
 && git -C "$R" -c advice.detachedHead=false checkout --quiet "$CHIMERAX_ROCM_COMMIT" \
 && test "$(git -C "$R" rev-parse HEAD)" = "$CHIMERAX_ROCM_COMMIT" \
 && test -z "$(git -C "$R" status --porcelain --untracked-files=no)" \
 && rm -rf "$R/.git" \
 && echo "ChimeraX-ROCm $CHIMERAX_ROCM_REPO @ $CHIMERAX_ROCM_COMMIT (offload arch $OFFLOAD_ARCH)" > /opt/chimerax-rocm/chimerax-rocm.txt
# libchxhip.so, with its run path /opt/rocm/lib; then the ROCm libraries it needs into rocm/lib, one file per soname (symlinks
# followed): its ldd closure under /opt/rocm, plus libamd_comgr.so.3 and its closure, which HIP opens at run time (dlopen: ldd does not
# list it). The system libraries they need besides (libnuma, libdrm, libelf, ...) come from the final base.
RUN cd /opt/chimerax-rocm/ChimeraX-ROCm \
 && ROCM=/opt/rocm OFFLOAD_ARCH="$OFFLOAD_ARCH" bash build_hip.sh \
 && R=$(readlink -f /opt/rocm) && V=$(cat "$R/.info/version") \
 && case "$V" in 7.2.4*) ;; *) echo "ROCm $V, not 7.2.4"; exit 1 ;; esac \
 && L=/opt/chimerax-rocm/rocm/lib && mkdir -p "$L" /opt/chimerax-rocm/rocm/.info \
 && cp "$R/.info/version" /opt/chimerax-rocm/rocm/.info/ \
 && cp -L "$R/lib/libamd_comgr.so.3" "$L/" \
 && { ldd src/lib/libchxhip.so; ldd "$R/lib/libamd_comgr.so.3"; } | tee /opt/chimerax-rocm/ldd-build.txt \
 && ! grep -q 'not found' /opt/chimerax-rocm/ldd-build.txt \
 && awk '$2 == "=>" && $3 ~ "^/opt/rocm" { print $1, $3 }' /opt/chimerax-rocm/ldd-build.txt | sort -u \
    | while read -r so path; do cp -L "$path" "$L/$so"; done \
 && for f in libamdhip64.so.7 libhsa-runtime64.so.1 libamd_comgr.so.3; do test -f "$L/$f"; done \
 && dpkg-query -W -f '${Package} ${Version}\n' rocm-core hip-runtime-amd hsa-rocr comgr > /opt/chimerax-rocm/rocm-packages.txt \
 && ls -l "$L" && du -sh "$L"

# ------------------------------------------------------------------------------------------------ final: licensed ChimeraX + the port
FROM ${CHIMERAX_BASE}
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8
# The ROCm runtime's system dependencies, and flock (util-linux) for the launcher: only those the base lacks are installed, so the
# licensed base's own packages are left as they are.
RUN command -v chimerax \
 && need=$(for p in libnuma1 libelf1t64 libdrm2 libdrm-amdgpu1 libzstd1 zlib1g util-linux; do \
             dpkg-query -W -f '${Status}' "$p" 2>/dev/null | grep -q 'ok installed' || echo "$p"; done) \
 && if [ -n "$need" ]; then \
      apt-get -o APT::Sandbox::User=root update --quiet \
      && apt-get -o APT::Sandbox::User=root install --yes --quiet --no-install-recommends --no-upgrade $need \
      && rm -rf /var/lib/apt/lists/* ; \
    fi
COPY --from=build /opt/chimerax-rocm /opt/chimerax-rocm
# /opt/rocm-7.2.4/lib: libchxhip.so's run path /opt/rocm/lib reaches it through the symlink, as in the build image.
RUN mkdir -p /opt/rocm-7.2.4 \
 && mv /opt/chimerax-rocm/rocm/lib /opt/chimerax-rocm/rocm/.info /opt/rocm-7.2.4/ \
 && rmdir /opt/chimerax-rocm/rocm \
 && ln -sfn /opt/rocm-7.2.4 /opt/rocm \
 && { ldd /opt/chimerax-rocm/ChimeraX-ROCm/src/lib/libchxhip.so; for f in /opt/rocm-7.2.4/lib/*.so*; do echo "$f:"; ldd "$f"; done; } \
      | tee /opt/chimerax-rocm/ldd-final.txt \
 && ! grep -q 'not found' /opt/chimerax-rocm/ldd-final.txt \
 && awk '$2 == "=>" && $1 ~ /amdhip|hsa-runtime|amd_comgr|rocprofiler/ && $3 !~ "^/opt/rocm" { bad = 1 } END { exit bad }' \
      /opt/chimerax-rocm/ldd-final.txt
# The wheel, built by this ChimeraX's own interpreter (its Python ABI), installed into ChimeraX's own site-packages: no per-user
# install, nothing written to the read-only SIF at run time, and no user-installed copy can be picked up instead (the launcher also
# points ChimeraX's per-user directories at a private per-job directory).
ARG CHIMERAX_SOURCE="unrecorded"
RUN cd /opt/chimerax-rocm/ChimeraX-ROCm \
 && export HOME=/tmp/chx-build XDG_DATA_HOME=/tmp/chx-build/data XDG_CACHE_HOME=/tmp/chx-build/cache XDG_CONFIG_HOME=/tmp/chx-build/config \
 && chimerax --nogui --exit --cmd "devel build /opt/chimerax-rocm/ChimeraX-ROCm" 2>&1 | tee /tmp/devel-build.log \
 && W=$(ls dist/chimerax_rocm-*.whl) && test "$(echo "$W" | wc -l)" = 1 \
 && PY=$(ls /usr/lib/ucsf-chimerax/bin/python3.* | grep -E 'python3\.[0-9]+$' | head -1) \
 && "$PY" -m pip install --quiet --no-deps --no-index --no-compile "$W" \
 && mkdir -p /opt/chimerax-rocm/wheel && cp "$W" /opt/chimerax-rocm/wheel/ \
 && rm -rf build dist ./*.egg-info /tmp/chx-build /tmp/devel-build.log \
 && "$PY" -c "import importlib.metadata as m; print('ChimeraX-ROCm', m.version('ChimeraX-ROCm'))" \
 && { echo "ChimeraX source: $CHIMERAX_SOURCE"; dpkg-query -W -f '${Package} ${Version}\n' ucsf-chimerax; \
      . /etc/os-release; echo "OS: $PRETTY_NAME"; echo "Python: $("$PY" -V 2>&1) ($PY)"; } > /opt/chimerax-rocm/chimerax.txt

# ------------------------------------------------------------------------------------------------ the port: entry point, check
# provenance, shown by `chimerax-rocm version` (build-local.sh passes the repository and the commit)
ARG SOURCE_URL=https://github.com/gbouras13/setonix-ports
ARG SOURCE_REV=unknown
COPY container/chimerax-rocm container/chimerax_check.py container/chimerax_render.py /opt/chimerax-rocm/container/
RUN install -m 0755 /opt/chimerax-rocm/container/chimerax-rocm /usr/local/bin/chimerax-rocm \
 && echo "source $SOURCE_URL @ $SOURCE_REV" > /opt/chimerax-rocm/source.txt \
 && chmod -R a+rX /opt/chimerax-rocm /opt/rocm-7.2.4
ENV PATH=/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin PYTHONDONTWRITEBYTECODE=1
RUN chimerax-rocm check --no-gpu \
 && chimerax-rocm help > /dev/null \
 && chimerax-rocm version
LABEL org.opencontainers.image.title="chimerax-rocm-setonix (private licensed build)" \
      org.opencontainers.image.description="UCSF ChimeraX with ChimeraX-ROCm v0.4.1 (HIP compute rasteriser) on AMD MI250X (gfx90a), ROCm 7.2.4 runtime. Contains licensed UCSF ChimeraX: do not redistribute." \
      org.opencontainers.image.source="${SOURCE_URL}" \
      org.opencontainers.image.revision="${SOURCE_REV}"
WORKDIR /opt/chimerax-rocm
ENTRYPOINT ["/usr/local/bin/chimerax-rocm"]
CMD ["help"]
