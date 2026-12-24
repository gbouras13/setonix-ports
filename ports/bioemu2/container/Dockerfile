# syntax=docker/dockerfile:1.7
# BioEmu2 for Pawsey Setonix (AMD Instinct MI250X, gfx90a). The image IS the native port's tree, at /opt/bioemu2:
#   stock/    microsoft/bioemu2 at its pinned commit, carried as released and NEVER edited;
#   venv/     torch 2.13.0+rocm7.2 + triton-rocm 3.7.1 (download.pytorch.org/whl/rocm7.2) and the rest of the native venv's freeze,
#             pinned exactly by environment/requirements.lock and installed --no-deps, then bioemu2 itself from stock/;
#   scripts/  the boot fixes (boot/sitecustomize.py) and the checkpoint downloader; tools/ the drivers and comparisons;
#             container/ the entry point and the self-check.
#
# THE TWO THINGS THAT MAKE IT RUN ON gfx90a, both applied at interpreter start by scripts/boot/sitecustomize.py, so upstream's files
# are untouched and `BE2_BOOT=none` puts stock back exactly (af3-setonix/BIOEMU2_PORT.md):
#   capgate  bioemu2.model._check_cuda_device_supported reads torch.cuda.get_arch_list() and accepts only `sm_NN` / `compute_NN`.
#            A ROCm build lists `gfx90a`, so nothing matches and load_model() REFUSES every AMD card before a kernel ever runs.
#            Replaced, on ROCm builds only, by the same question asked of HIP: does this build carry kernels for the device's
#            gcnArchName? It still raises when the answer is no.
#   trimul   the bioemu2-preview checkpoint's config.yaml selects trimul_variant `cueq`, cuEquivariance's fused Triton kernel.
#            cuEquivariance is CUDA-only (its ops ship as CUDA binaries); upstream imports it under a try/except but has NO
#            fallback, so the first trunk call dies on an undefined name. The `cueq` registry entry is pointed at upstream's own
#            TriangleMultiplicationFull -- same weights, same state_dict, the torch einsum path upstream documents as the
#            reference implementation. STOCK ON THIS CARD THEREFORE MEANS THAT PATH, which is what the native port validated.
#
# NO FAST ROUTE. Upstream's own speed levers were measured on this card and none earns a mode: `--matmul-precision highest` is
# byte-identical at the same speed (gfx90a has no TF32, so the shipped `high` is already a no-op here), `--compile-denoiser` is
# SLOWER and changes the samples, and `--precision 32-true` changes them for no gain. The image therefore ships one route, stock.
#
# NO WEIGHTS: `bioemu2 fetch-weights DIR` downloads the pinned checkpoint from Hugging Face (~2 GB, MIT, ungated).
#
# Run on Setonix WITHOUT --rocm (it binds the host's ROCm 6.3.0 libraries, same sonames). Images cannot be built on Setonix; GitHub
# Actions builds this one (.github/workflows/bioemu2-image.yml). Context: ports/bioemu2/.

ARG BASE_IMAGE=rocm/dev-ubuntu-24.04:7.2.4@sha256:bdc8e61026cbb844ede93d44d2c50055f51ebb2041906b60182bf3bee3139054
FROM ${BASE_IMAGE}
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# ------------------------------------------------------------------------------------------------ 1. tools
# No ROCm math libraries are installed: the torch 2.13.0+rocm7.2 wheel carries its own complete ROCm 7.2 runtime in torch/lib, which
# is what the native port runs on too. git fetches the upstream checkout; curl the interpreter and, at run time, the checkpoint.
# The lib* packages are RDKit's and mdtraj's runtime dependencies (both arrive as prebuilt wheels, so nothing is built from source).
RUN mkdir -p /opt/bioemu2 \
 && apt-get update --quiet \
 && apt-get install --yes --quiet --no-install-recommends \
      git curl ca-certificates python3 build-essential libxrender1 libx11-6 libxext6 \
 && rm -rf /var/lib/apt/lists/* \
 && dpkg-query -W -f '${Package} ${Version}\n' rocm-core hip-runtime-amd hsa-rocr comgr \
      > /opt/bioemu2/rocm-packages.txt

# ------------------------------------------------------------------------------------------------ 2. Python 3.12.12
# The native venv's base is cray-python 3.12.12; this is the same version from python-build-standalone (as the boltz2, colabfold,
# esmfold2 and rfd4-proteina images use); x86_64_v3 covers Setonix's Trento (Zen 3). Upstream requires >=3.12. The validation job
# proves the samples do not depend on which build of the interpreter this is.
ARG PYTHON_URL=https://github.com/astral-sh/python-build-standalone/releases/download/20260211/cpython-3.12.12%2B20260211-x86_64_v3-unknown-linux-gnu-install_only.tar.gz
ARG PYTHON_SHA256=e10e333796fab1a7793171ea5c2b8cadc6f9c5dfdcc06815fa402c05cbd76d81
RUN curl -fsSL -o /tmp/python.tar.gz "$PYTHON_URL" \
 && echo "$PYTHON_SHA256  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && mv /tmp/python /opt/python && rm -f /tmp/python.tar.gz \
 && /opt/python/bin/python3.12 -V

# ------------------------------------------------------------------------------------------------ 3. upstream, at its pin
ARG STOCK_REPO=https://github.com/microsoft/bioemu2.git
ARG STOCK_COMMIT=8d4a2b7238716a94543ceaf411dfe32f99c1ae7c
RUN git clone --quiet --filter=blob:none --no-checkout "$STOCK_REPO" /opt/bioemu2/stock \
 && git -C /opt/bioemu2/stock fetch --quiet --filter=blob:none origin "$STOCK_COMMIT" \
 && git -C /opt/bioemu2/stock -c advice.detachedHead=false checkout --quiet "$STOCK_COMMIT" \
 && test "$(git -C /opt/bioemu2/stock rev-parse HEAD)" = "$STOCK_COMMIT" \
 && test -z "$(git -C /opt/bioemu2/stock status --porcelain --untracked-files=no)" \
 && echo "stock $STOCK_REPO @ $STOCK_COMMIT ($(git -C /opt/bioemu2/stock describe --tags --always))" > /opt/bioemu2/stock.txt \
 && rm -rf /opt/bioemu2/stock/.git \
 && test -f /opt/bioemu2/stock/src/bioemu2/assets/examples/systems/chignolin.yaml

# ------------------------------------------------------------------------------------------------ 4. the venv, pinned, pruned to gfx90a
# pip at the lock's version first; then every other line with --no-deps (torch / triton-rocm from the ROCm index, the rest from
# PyPI); then bioemu2 itself from the checkout with --no-deps, as the native tree installs it. Checks, any failure fails the build:
# the image's freeze equals the lock line for line, the distribution imports, and NO CUDA package is present. The last matters here
# in a way it does not elsewhere: if cuequivariance ever resolved, the checkpoint's `cueq` trimul variant would bind the CUDA kernel
# instead of the torch path this port validated, and the boot fix would step aside (it applies only when HAS_CUEQ is False).
#
# The freeze comparison is case- and separator-insensitive on the LEFT of `==` only: pip reports distributions by their declared
# names (OpenMM, PDBeCif, PyYAML, pydantic_core), and normalising them would hide a real version change.
#
# The prune: of the ~14 GiB in torch/, several GiB are GPU kernels for cards that are not this one. It runs in the same layer as the
# install, so the layer never holds the unpruned tree.
ARG PRUNE_GPU_ARCH=gfx90a
ARG TORCH_INDEX=https://download.pytorch.org/whl/rocm7.2
COPY container/prune_rocm_arch.py /opt/bioemu2/container/
COPY environment/requirements.lock /opt/bioemu2/environment/
RUN /opt/python/bin/python3.12 -m venv /opt/bioemu2/venv \
 && P=/opt/bioemu2/venv/bin/python \
 && export CC=gcc CXX=g++ \
 && grep -v -E '^(#|$)' /opt/bioemu2/environment/requirements.lock > /tmp/lock.txt \
 && grep -E '^pip==' /tmp/lock.txt > /tmp/pip.txt || true \
 && grep -v -E '^pip==' /tmp/lock.txt > /tmp/stack.txt \
 && if [ -s /tmp/pip.txt ]; then $P -m pip install --quiet --no-deps --no-compile -r /tmp/pip.txt; fi \
 && $P -m pip install --quiet --no-deps --no-compile \
      --index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple -r /tmp/stack.txt \
 && $P -m pip install --quiet --no-deps --no-compile /opt/bioemu2/stock \
 && $P -m pip freeze --all > /opt/bioemu2/environment/image-freeze.txt \
 && norm() { sed -E 's/^([^=]+)==/\L\1\E==/; s/[-_.]+==/==/' "$1" | sort; } \
 && grep -v -E '^(-e |#|bioemu2[ =@])' /opt/bioemu2/environment/image-freeze.txt > /tmp/got.raw \
 && norm /tmp/got.raw > /tmp/got.txt && norm /tmp/lock.txt > /tmp/want.txt \
 && { diff /tmp/want.txt /tmp/got.txt || { echo "the image's freeze differs from environment/requirements.lock"; exit 1; }; } \
 && { grep -i -E '^(nvidia|cuda|cuequivariance|triton==)' /opt/bioemu2/environment/image-freeze.txt \
      && { echo "a CUDA package is installed: cuequivariance would silently replace the validated torch trimul path"; exit 1; } \
      || echo "no CUDA packages (as intended)"; } \
 && rm -f /tmp/lock.txt /tmp/pip.txt /tmp/stack.txt /tmp/got.raw /tmp/got.txt /tmp/want.txt \
 && L=$($P -c "import sysconfig; print(sysconfig.get_paths()['purelib'])") \
 && $P -c "import bioemu2, torch; print('bioemu2 imported on torch', torch.__version__)" \
 && if [ -n "$PRUNE_GPU_ARCH" ]; then \
      python3 /opt/bioemu2/container/prune_rocm_arch.py --keep "$PRUNE_GPU_ARCH" \
        "$L/torch/lib/hipblaslt" "$L/torch/lib/rocblas" "$L/torch/lib/aotriton.images" "$L/torch/share/miopen" \
        | tee /opt/bioemu2/rocm-pruned.txt ; \
    fi \
 && du -sh "$L/torch" >> /opt/bioemu2/rocm-pruned.txt

# ------------------------------------------------------------------------------------------------ 5. the port: scripts, tools, entry point
ARG SOURCE_URL=https://github.com/gbouras13/setonix-ports
ARG SOURCE_REV=unknown
COPY scripts/ /opt/bioemu2/scripts/
COPY tools/ /opt/bioemu2/tools/
COPY inputs/ /opt/bioemu2/inputs/
COPY container/bioemu2 container/bioemu2_check.py /opt/bioemu2/container/
RUN chmod 0755 /opt/bioemu2/scripts/*.sh \
 && install -m 0755 /opt/bioemu2/container/bioemu2 /usr/local/bin/bioemu2 \
 && echo "source $SOURCE_URL @ $SOURCE_REV" > /opt/bioemu2/source.txt \
 && chmod -R a+rX /opt/bioemu2 /opt/python

# /usr/local/bin first: `bioemu2` must be this port's entry point and not the venv's own `bioemu2` console script, which upstream's
# pyproject installs under the SAME NAME. That collision is certain here, not hypothetical -- the opendde and protenix images both
# shipped once with a venv CLI shadowing the entry point -- so the self-check asserts the resolution explicitly.
ENV PATH=/usr/local/bin:/opt/bioemu2/venv/bin:/opt/rocm/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 BIOEMU2_ROOT=/opt/bioemu2
RUN bioemu2 check --no-gpu \
 && bioemu2 help > /dev/null \
 && bioemu2 version
LABEL org.opencontainers.image.title="bioemu2-setonix" \
      org.opencontainers.image.description="BioEmu2 (Microsoft Research AI for Science; biomolecular structure, equilibrium ensembles and time propagation) on AMD MI250X (gfx90a), ROCm 7.2.4, torch 2.13.0. Two boot fixes carry it onto this card: the CUDA capability gate and the cuEquivariance triangle kernel. No weights: bioemu2 fetch-weights." \
      org.opencontainers.image.source="${SOURCE_URL}" \
      org.opencontainers.image.revision="${SOURCE_REV}" \
      org.opencontainers.image.licenses="MIT"
WORKDIR /opt/bioemu2
ENTRYPOINT ["/usr/local/bin/bioemu2"]
CMD ["help"]
