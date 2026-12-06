# syntax=docker/dockerfile:1.7
# AtlasFold for Pawsey Setonix (AMD Instinct MI250X, gfx90a), with the optimisation kit's modes and the gfx90a fixes that make them run
# (and `exact` byte-identical to stock). The image IS the native port's tree, at /opt/atlasfold:
#   venv/     torch 2.14.0+rocm7.2 + triton-rocm 3.8.0 (download.pytorch.org/whl/rocm7.2) and the rest of the kit's lock, pinned
#             exactly by environment/requirements.lock (the native venv's freeze) and installed --no-deps; no cuEquivariance (its
#             triangle ops are CUDA-only and have no torch fallback: with it installed, stock's `--kernel auto` would pick them and
#             fail); stock AtlasFold v1.0.0 (vendored by the kit), atlasfold_opt and opt_core editable, as the kit's `run.sh install` does;
#   kit/      the optimisation kit at its pinned commit (atlasfold/, common/);
#   scripts/  the port's environment, routes, weights fetch, boot fixes and nvidia-smi shim, verbatim from the native tree
#             (af3-setonix/atlasfold/); tools/ its output comparison; inputs/ the barstar:barnase example for `atlasfold check`.
# NO WEIGHTS: `atlasfold fetch-weights DIR` downloads the three pinned repos (7.9 GB, Hugging Face SeonghwanSeo) and checks every sha256.
#
# The gfx90a fixes (af3-setonix/ATLASFOLD_PORT.md), none of them an edit to a kit or upstream file:
#   - three boot words, applied in memory per run (scripts/boot/sitecustomize.py): `dotprec` (Triton's AMD backend rejects tf32 dot
#     precisions: mapped to ieee), `smem` (torch on ROCm has no shared_memory_per_block_optin, so the shared core assumed an H100's
#     227 KB: the card's own 64 KB), `ptxasm` (shared-core Triton kernels carry NVIDIA PTX inline asm, which the AMD backend turns into
#     garbage: fast / big wrote all-NaN structures with exit 0; the known asm strings are swapped for portable Triton ops);
#   - the kit's own ablation switch: `exact` without atom_kdedup (it moves the last digit on this card), `fast` without its denoiser
#     CUDA graph (graph replay crashes without HIP_LAUNCH_BLOCKING and buys nothing here); --allow-partial for the triangle-
#     multiplication lever, which composes over cuEquivariance and cannot install;
#   - DEBUG_CLR_GRAPH_PACKET_CAPTURE=0, the nvidia-smi shim, MODEL_OPT_STACK_KEY preset; all set by scripts/afs-env.sh and scripts/afs.sh.
#
# Run on Setonix WITHOUT --rocm (it binds the host's ROCm 6.3.0 libraries, same sonames). `atlasfold check` fails if any GPU library was
# loaded from outside the image. Images cannot be built on Setonix; GitHub Actions builds this one (.github/workflows/atlasfold-image.yml).
# Context: ports/atlasfold/.

ARG BASE_IMAGE=rocm/dev-ubuntu-24.04:7.2.4@sha256:bdc8e61026cbb844ede93d44d2c50055f51ebb2041906b60182bf3bee3139054
FROM ${BASE_IMAGE}
# Each build argument is declared just before the step that uses it, so a changed value re-runs only the steps from there on.
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# ------------------------------------------------------------------------------------------------ 1. tools
# No ROCm math libraries are installed: the torch 2.14.0+rocm7.2 wheel carries its own ROCm 7.2 runtime in torch/lib, as natively.
# git fetches the kit; curl the interpreter and (at run time, fetch-weights) the weights; build-essential gives Triton its C compiler.
RUN mkdir -p /opt/atlasfold \
 && apt-get update --quiet \
 && apt-get install --yes --quiet --no-install-recommends git curl ca-certificates python3 build-essential \
 && rm -rf /var/lib/apt/lists/* \
 && dpkg-query -W -f '${Package} ${Version}\n' rocm-core hip-runtime-amd hsa-rocr comgr \
      > /opt/atlasfold/rocm-packages.txt

# ------------------------------------------------------------------------------------------------ 2. Python 3.11
# The native venv's base is cray-python 3.11.7 (the kit's record is 3.11); python-build-standalone has no 3.11.7 build in its current
# release, so this is 3.11.14 from it (the boltz2 / esmfold2 images' source); x86_64_v3 covers Setonix's Trento (Zen 3). The validation
# job compares the image's outputs with the native port's byte for byte.
ARG PYTHON_URL=https://github.com/astral-sh/python-build-standalone/releases/download/20260211/cpython-3.11.14%2B20260211-x86_64_v3-unknown-linux-gnu-install_only.tar.gz
ARG PYTHON_SHA256=09fe6987211537e503f3f1e5adff582e2aee27846153aac7d5ab91fb309cd634
RUN curl -fsSL -o /tmp/python.tar.gz "$PYTHON_URL" \
 && echo "$PYTHON_SHA256  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && mv /tmp/python /opt/python && rm -f /tmp/python.tar.gz \
 && /opt/python/bin/python3.11 -V

# ------------------------------------------------------------------------------------------------ 3. the kit, at its pin (sparse)
ARG KIT_REPO=https://github.com/anthropics/uplifting-biomolecular-modeling.git
ARG KIT_COMMIT=f4f62fa6592ae4938d49b1757bea0cfeff9f468e
RUN git clone --quiet --filter=blob:none --no-checkout "$KIT_REPO" /opt/atlasfold/kit \
 && git -C /opt/atlasfold/kit sparse-checkout set --cone atlasfold common \
 && git -C /opt/atlasfold/kit fetch --quiet --filter=blob:none origin "$KIT_COMMIT" \
 && git -C /opt/atlasfold/kit -c advice.detachedHead=false checkout --quiet "$KIT_COMMIT" \
 && test "$(git -C /opt/atlasfold/kit rev-parse HEAD)" = "$KIT_COMMIT" \
 && test -z "$(git -C /opt/atlasfold/kit status --porcelain --untracked-files=no)" \
 && rm -rf /opt/atlasfold/kit/.git \
 && echo "kit $KIT_REPO @ $KIT_COMMIT" > /opt/atlasfold/kit.txt

# ------------------------------------------------------------------------------------------------ 4. the venv, pinned, pruned to gfx90a
# pip / setuptools / wheel at the lock's versions first; then every other line with --no-deps (torch / triton-rocm from the ROCm index,
# the rest from PyPI); then stock AtlasFold, atlasfold_opt and opt_core editable (atlasfold_opt with --no-build-isolation, as the kit's
# `run.sh install` does: its in-tree backend writes the ATLASFOLD_OPT autoload hook). Checks, any failure fails the build: the image's
# freeze equals the lock line for line (beside the three -e lines); the kit's own pin check (the vendored stock tree's digest);
# cuEquivariance absent and stock's `--kernel auto` resolving to torch.
# The prune: of the ~14 GiB in torch/, ~6 GiB are GPU kernels for other cards (hipBLASLt, rocBLAS, aotriton, MIOpen's databases); it
# runs in the same layer as the install, so the layer never holds the unpruned tree.
ARG PRUNE_GPU_ARCH=gfx90a
ARG TORCH_INDEX=https://download.pytorch.org/whl/rocm7.2
COPY container/prune_rocm_arch.py /opt/atlasfold/container/
COPY environment/requirements.lock /opt/atlasfold/environment/
RUN /opt/python/bin/python3.11 -m venv /opt/atlasfold/venv \
 && P=/opt/atlasfold/venv/bin/python \
 && K=/opt/atlasfold/kit \
 && export CC=gcc CXX=g++ \
 && grep -v -E '^(#|$)' /opt/atlasfold/environment/requirements.lock > /tmp/lock.txt \
 && grep -E '^(pip|setuptools|wheel)==' /tmp/lock.txt > /tmp/boot.txt \
 && grep -v -E '^(pip|setuptools|wheel)==' /tmp/lock.txt > /tmp/stack.txt \
 && $P -m pip install --quiet --no-deps --no-compile -r /tmp/boot.txt \
 && $P -m pip install --quiet --no-deps --no-compile \
      --index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple -r /tmp/stack.txt \
 && $P -m pip install --quiet --no-deps --no-compile -e $K/atlasfold/stock/src -e $K/common/opt_core \
 && $P -m pip install --quiet --no-deps --no-compile --no-build-isolation -e $K/atlasfold/opt \
 && $P -m pip freeze --all > /opt/atlasfold/environment/image-freeze.txt \
 && grep -v -E '^(-e |#)' /opt/atlasfold/environment/image-freeze.txt | sort > /tmp/got.txt \
 && sort /tmp/lock.txt > /tmp/want.txt \
 && { diff /tmp/want.txt /tmp/got.txt || { echo "the image's freeze differs from environment/requirements.lock"; exit 1; }; } \
 && test "$(grep -c -E '^-e ' /opt/atlasfold/environment/image-freeze.txt)" = 3 \
 && rm -f /tmp/lock.txt /tmp/boot.txt /tmp/stack.txt /tmp/got.txt /tmp/want.txt \
 && $P -I $K/atlasfold/stock/check_pins.py \
 && $P -c "import importlib.util as u; from atlasfold.utils.kernel import select_kernel_backend as s; \
assert u.find_spec('cuequivariance_torch') is None, 'cuequivariance_torch is installed'; assert s('auto', 'cuda') == 'torch'; \
print('stock --kernel auto -> torch')" \
 && L=$($P -c "import sysconfig; print(sysconfig.get_paths()['purelib'])") \
 && if [ -n "$PRUNE_GPU_ARCH" ]; then \
      python3 /opt/atlasfold/container/prune_rocm_arch.py --keep "$PRUNE_GPU_ARCH" \
        "$L/torch/lib/hipblaslt" "$L/torch/lib/rocblas" "$L/torch/lib/aotriton.images" "$L/torch/share/miopen" \
        | tee /opt/atlasfold/rocm-pruned.txt ; \
    fi \
 && du -sh "$L/torch" "$L/triton" >> /opt/atlasfold/rocm-pruned.txt

# ------------------------------------------------------------------------------------------------ 5. the port: scripts, tools, entry point
ARG SOURCE_URL=https://github.com/gbouras13/setonix-ports
ARG SOURCE_REV=unknown
COPY scripts/ /opt/atlasfold/scripts/
COPY tools/ /opt/atlasfold/tools/
COPY inputs/ /opt/atlasfold/inputs/
COPY container/atlasfold container/atlasfold_check.py /opt/atlasfold/container/
RUN chmod 0755 /opt/atlasfold/scripts/bin/nvidia-smi /opt/atlasfold/scripts/*.sh \
 && install -m 0755 /opt/atlasfold/container/atlasfold /usr/local/bin/atlasfold \
 && echo "source $SOURCE_URL @ $SOURCE_REV" > /opt/atlasfold/source.txt \
 && chmod -R a+rX /opt/atlasfold /opt/python

# /usr/local/bin first: `atlasfold` must be the port's entry point, not the venv's own `atlasfold` console script (stock's CLI, which
# the editable install puts in venv/bin). The entry point sets its own PATH inside. The checks run on this final PATH.
ENV PATH=/usr/local/bin:/opt/atlasfold/venv/bin:/opt/rocm/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 AFS_ROOT=/opt/atlasfold
RUN test "$(command -v atlasfold)" = /usr/local/bin/atlasfold \
 && atlasfold check --no-gpu \
 && atlasfold help > /dev/null \
 && atlasfold version
LABEL org.opencontainers.image.title="atlasfold-setonix" \
      org.opencontainers.image.description="AtlasFold v1.0.0 with the optimisation kit's modes (exact byte-identical to stock; fast; big) on AMD MI250X (gfx90a), ROCm 7.2.4, torch 2.14.0. No weights: atlasfold fetch-weights." \
      org.opencontainers.image.source="${SOURCE_URL}" \
      org.opencontainers.image.revision="${SOURCE_REV}" \
      org.opencontainers.image.licenses="MIT"
WORKDIR /opt/atlasfold
ENTRYPOINT ["/usr/local/bin/atlasfold"]
CMD ["help"]
