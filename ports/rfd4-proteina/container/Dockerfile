# syntax=docker/dockerfile:1.7
# RFD4-Proteina for Pawsey Setonix (AMD Instinct MI250X, gfx90a). The image IS the native port's tree, at /opt/rfd4:
#   stock/    the upstream checkout at its pinned commit, carried as released (it also carries data/benchmarks);
#   venv/     torch 2.14.0+rocm7.2 + triton-rocm 3.8.0 (download.pytorch.org/whl/rocm7.2) and the rest of the native venv's freeze,
#             pinned exactly by environment/requirements.lock and installed --no-deps, then rfd4-proteina itself from stock/;
#   scripts/  the weights downloader; tools/ the output comparison; container/ the entry point and the self-check.
#
# WHAT IS DIFFERENT ABOUT THIS PORT: there are NO gfx90a fixes, because none are needed. RFD4-Proteina runs correctly on this card
# unpatched -- no kernel fix, no boot workaround, no capability override (af3-setonix/RFD4_PORT.md). That is not luck:
#   - every NVIDIA-only dependency (cuEquivariance, the tmol CUDA operators, cutlass, cuda-python, BioIR) lives in upstream's
#     [all-cuda12]/[all-cuda13] extras, each reached through a try/except that falls back to a torch path;
#   - upstream's own Dockerfile already has a `cpu` accelerator profile -- no CUDA extra, torch from a non-CUDA index, then tmol and
#     posebusters installed directly -- and this image is that profile with the ROCm torch index in place of the CPU one. It is a
#     path upstream maintains, not one invented here;
#   - nothing in upstream's src/ branches on compute capability, so the `get_device_capability() == (9,0)` trap that cost the
#     RFdiffusion3 port a whole phase has no analogue;
#   - apex is never bound: the shipped config selects norm_type=rmsnorm_torch_fused, not rmsnorm_apex.
# The consequence is that the image must PROVE the CUDA packages are absent, since their presence would silently change which kernels
# run. `rfd4-proteina check` does exactly that, and the build runs it.
#
# NO KIT: unlike every other port in this repository, anthropics/uplifting-biomolecular-modeling has no kit for RFD4-Proteina, so
# there is no off/exact/fast mode table, no kit lock and no kit pin check. "Stock" here means upstream at the pinned commit, and the
# lock is the native venv's own freeze.
#
# NO WEIGHTS: `rfd4-proteina fetch-weights DIR` runs upstream's own downloader, which resolves the repository and revision from
# configs/inference.yaml (model.safetensors, ~1.7 GB, BSD-3, ungated). The validation benchmarks DO ship, inside stock/.
#
# Run on Setonix WITHOUT --rocm (it binds the host's ROCm 6.3.0 libraries, same sonames). Images cannot be built on Setonix; GitHub
# Actions builds this one (.github/workflows/rfd4-proteina-image.yml). Context: ports/rfd4-proteina/.

ARG BASE_IMAGE=rocm/dev-ubuntu-24.04:7.2.4@sha256:bdc8e61026cbb844ede93d44d2c50055f51ebb2041906b60182bf3bee3139054
FROM ${BASE_IMAGE}
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# ------------------------------------------------------------------------------------------------ 1. tools
# No ROCm math libraries are installed: the torch 2.14.0+rocm7.2 wheel carries its own complete ROCm 7.2 runtime in torch/lib, which
# is what the native port runs on too. git fetches the upstream checkout; curl the interpreter and, at run time, the weights;
# build-essential builds the lock's sdists, as natively. The lib* packages are OpenBabel's runtime dependencies, exactly as upstream's
# own Dockerfile installs them -- openbabel arrives as a prebuilt wheel, so no OpenBabel source build is needed.
RUN mkdir -p /opt/rfd4 \
 && apt-get update --quiet \
 && apt-get install --yes --quiet --no-install-recommends \
      git curl ca-certificates python3 build-essential libxrender1 libx11-6 libxext6 \
 && rm -rf /var/lib/apt/lists/* \
 && dpkg-query -W -f '${Package} ${Version}\n' rocm-core hip-runtime-amd hsa-rocr comgr \
      > /opt/rfd4/rocm-packages.txt

# ------------------------------------------------------------------------------------------------ 2. Python 3.12.12
# The native venv's base is cray-python 3.12.12; this is the same version from python-build-standalone (as the boltz2, colabfold and
# esmfold2 images use); x86_64_v3 covers Setonix's Trento (Zen 3). Upstream requires >=3.12,<3.15. The validation job proves the
# designs do not depend on which build of the interpreter this is.
ARG PYTHON_URL=https://github.com/astral-sh/python-build-standalone/releases/download/20260211/cpython-3.12.12%2B20260211-x86_64_v3-unknown-linux-gnu-install_only.tar.gz
ARG PYTHON_SHA256=e10e333796fab1a7793171ea5c2b8cadc6f9c5dfdcc06815fa402c05cbd76d81
RUN curl -fsSL -o /tmp/python.tar.gz "$PYTHON_URL" \
 && echo "$PYTHON_SHA256  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && mv /tmp/python /opt/python && rm -f /tmp/python.tar.gz \
 && /opt/python/bin/python3.12 -V

# ------------------------------------------------------------------------------------------------ 3. upstream, at its pin
ARG STOCK_REPO=https://github.com/RosettaCommons/RFD4-Proteina.git
ARG STOCK_COMMIT=6306a210dd17dcae8e4e0f381b5b74a719d9b30e
RUN git clone --quiet --filter=blob:none --no-checkout "$STOCK_REPO" /opt/rfd4/stock \
 && git -C /opt/rfd4/stock fetch --quiet --filter=blob:none origin "$STOCK_COMMIT" \
 && git -C /opt/rfd4/stock -c advice.detachedHead=false checkout --quiet "$STOCK_COMMIT" \
 && test "$(git -C /opt/rfd4/stock rev-parse HEAD)" = "$STOCK_COMMIT" \
 && test -z "$(git -C /opt/rfd4/stock status --porcelain --untracked-files=no)" \
 && echo "stock $STOCK_REPO @ $STOCK_COMMIT ($(git -C /opt/rfd4/stock describe --tags --always))" > /opt/rfd4/stock.txt \
 && rm -rf /opt/rfd4/stock/.git \
 && test -f /opt/rfd4/stock/data/benchmarks/monomer/monomer-short.cif.zst

# ------------------------------------------------------------------------------------------------ 4. the venv, pinned, pruned to gfx90a
# pip at the lock's version first; then every other line of the lock with --no-deps (torch / triton-rocm from the ROCm index, the rest
# from PyPI); then rfd4-proteina itself from the checkout with --no-deps, as the native tree installs it. Checks, any failure fails the
# build: the image's freeze equals the lock line for line, the distribution is importable, and NO CUDA package is present -- the last
# is the one that matters for this port, since cuequivariance or BioIR appearing here would change the numerics silently.
#
# Two details the first build got wrong, both about the freeze comparison rather than the image:
#   - the lock must carry a pip== line, because this compares against `pip freeze --all`, which lists pip while a plain `pip freeze`
#     does not. It pins the native venv's pip (26.3), so the image installs the same one;
#   - the exclusion pattern for the package itself must match `rfd4-proteina @ file:///opt/rfd4/stock`, which is how pip names a
#     distribution installed from a path, not just `rfd4-proteina==`.
#
# The prune: of the ~14 GiB in torch/, ~6 GiB are GPU kernels for cards that are not this one. It runs in the same layer as the
# install, so the layer never holds the unpruned tree.
ARG PRUNE_GPU_ARCH=gfx90a
ARG TORCH_INDEX=https://download.pytorch.org/whl/rocm7.2
COPY container/prune_rocm_arch.py /opt/rfd4/container/
COPY environment/requirements.lock /opt/rfd4/environment/
RUN /opt/python/bin/python3.12 -m venv /opt/rfd4/venv \
 && P=/opt/rfd4/venv/bin/python \
 && export CC=gcc CXX=g++ \
 && grep -v -E '^(#|$)' /opt/rfd4/environment/requirements.lock > /tmp/lock.txt \
 && grep -E '^pip==' /tmp/lock.txt > /tmp/pip.txt || true \
 && grep -v -E '^pip==' /tmp/lock.txt > /tmp/stack.txt \
 && if [ -s /tmp/pip.txt ]; then $P -m pip install --quiet --no-deps --no-compile -r /tmp/pip.txt; fi \
 && $P -m pip install --quiet --no-deps --no-compile \
      --index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple -r /tmp/stack.txt \
 && $P -m pip install --quiet --no-deps --no-compile /opt/rfd4/stock \
 && $P -m pip freeze --all > /opt/rfd4/environment/image-freeze.txt \
 && grep -v -E '^(-e |#|rfd4-proteina[ =@])' /opt/rfd4/environment/image-freeze.txt | sort > /tmp/got.txt \
 && sort /tmp/lock.txt > /tmp/want.txt \
 && { diff /tmp/want.txt /tmp/got.txt || { echo "the image's freeze differs from environment/requirements.lock"; exit 1; }; } \
 && { grep -i -E '^(nvidia|cuda|cuequivariance|tmol-ops|bionemo)' /opt/rfd4/environment/image-freeze.txt \
      && { echo "a CUDA package is installed: this port runs the base package with no CUDA extra"; exit 1; } \
      || echo "no CUDA packages (as intended)"; } \
 && rm -f /tmp/lock.txt /tmp/pip.txt /tmp/stack.txt /tmp/got.txt /tmp/want.txt \
 && L=$($P -c "import sysconfig; print(sysconfig.get_paths()['purelib'])") \
 && $P -c "import rfproteina, torch; print('rfproteina imported on torch', torch.__version__)" \
 && if [ -n "$PRUNE_GPU_ARCH" ]; then \
      python3 /opt/rfd4/container/prune_rocm_arch.py --keep "$PRUNE_GPU_ARCH" \
        "$L/torch/lib/hipblaslt" "$L/torch/lib/rocblas" "$L/torch/lib/aotriton.images" "$L/torch/share/miopen" \
        | tee /opt/rfd4/rocm-pruned.txt ; \
    fi \
 && du -sh "$L/torch" >> /opt/rfd4/rocm-pruned.txt

# ------------------------------------------------------------------------------------------------ 5. the port: scripts, tools, entry point
ARG SOURCE_URL=https://github.com/gbouras13/setonix-ports
ARG SOURCE_REV=unknown
COPY scripts/ /opt/rfd4/scripts/
COPY tools/ /opt/rfd4/tools/
COPY container/rfd4-proteina container/rfd4_check.py /opt/rfd4/container/
RUN chmod 0755 /opt/rfd4/scripts/*.sh \
 && install -m 0755 /opt/rfd4/container/rfd4-proteina /usr/local/bin/rfd4-proteina \
 && echo "source $SOURCE_URL @ $SOURCE_REV" > /opt/rfd4/source.txt \
 && mkdir -p /opt/rfd4/weights \
 && chmod -R a+rX /opt/rfd4 /opt/python

# /usr/local/bin first: `rfd4-proteina` must be this port's entry point whatever the venv's bin holds. The venv also installs
# upstream's own `rfd4-generate`; the opendde and protenix images both shipped once with a venv CLI shadowing the entry point, which
# is why the self-check asserts this explicitly.
ENV PATH=/usr/local/bin:/opt/rfd4/venv/bin:/opt/rocm/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 RFD4_ROOT=/opt/rfd4
RUN rfd4-proteina check --no-gpu \
 && rfd4-proteina help > /dev/null \
 && rfd4-proteina version
LABEL org.opencontainers.image.title="rfd4-proteina-setonix" \
      org.opencontainers.image.description="RFD4-Proteina (RosettaCommons, flow-matching joint sequence + all-atom design) on AMD MI250X (gfx90a), ROCm 7.2.4, torch 2.14.0. Runs unpatched: the base package with no CUDA extra, every NVIDIA-only path on its torch fallback. No weights: rfd4-proteina fetch-weights." \
      org.opencontainers.image.source="${SOURCE_URL}" \
      org.opencontainers.image.revision="${SOURCE_REV}" \
      org.opencontainers.image.licenses="BSD-3-Clause"
WORKDIR /opt/rfd4
ENTRYPOINT ["/usr/local/bin/rfd4-proteina"]
CMD ["help"]
