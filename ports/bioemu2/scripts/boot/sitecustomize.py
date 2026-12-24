"""Start-up fixes for stock BioEmu2 on Setonix MI250X (gfx90a, ROCm 7.2), applied in memory, never to upstream's files.

scripts/be2-env.sh puts this directory on PYTHONPATH; `site` imports this file at interpreter start. BE2_BOOT names the fixes (comma
list). Unset = both fixes below (stock cannot run on this card without them); BE2_BOOT=none = this file does nothing, for diagnosis.
Each fix hooks the module it changes by wrapping that module's real loader (a meta-path finder that never pre-imports the module), and
prints one [be2-boot] line when it is applied.

  capgate  bioemu2.model._check_cuda_device_supported parses torch.cuda.get_arch_list() for `sm_NN` / `compute_NN` only and RAISES
           when none of them covers the device. On ROCm the list holds `gfx90a`, `gfx942`, ...: nothing matches, so load_model()
           refuses every AMD card. The check is replaced, on ROCm builds only, by the equivalent question for HIP: does the build
           carry kernels for this device's gcnArchName? (It does; the fix still raises when it does not.)
  trimul   the bioemu2-preview checkpoint's config.yaml selects trimul_variant `cueq` (cuEquivariance's fused Triton kernel). There
           is no cuEquivariance on ROCm (its ops are CUDA binaries); upstream imports it in a try/except (HAS_CUEQ) but has no
           fallback, so the first trunk call dies on an undefined name. The `cueq` registry entry is pointed at upstream's own
           `full` variant (TriangleMultiplicationFull: same weights, same state_dict, the torch einsum path upstream documents as
           the reference). Only when HAS_CUEQ is False; `cueq_tiled` is left alone (it raises, as upstream would).
"""
import os
import sys

_RAW = os.environ.get("BE2_BOOT")
_WORDS = {"capgate", "trimul"} if _RAW is None else {w.strip() for w in _RAW.split(",") if w.strip()} - {"none"}


def _log(msg):
    sys.stderr.write(f"[be2-boot] {msg}\n")
    sys.stderr.flush()


# ---------------------------------------------------------------------------------------------------------------- capgate
def _patch_model(mod):
    import torch

    if not getattr(torch.version, "hip", None):
        return
    orig = mod._check_cuda_device_supported
    if getattr(orig, "_be2", False):
        return

    def _check_cuda_device_supported(device):
        if device.type != "cuda":
            return
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        built = [a.split(":")[0] for a in torch.cuda.get_arch_list()]
        if built and arch not in built:
            raise RuntimeError(f"{arch} is not among this ROCm torch build's targets ({', '.join(built)})")

    _check_cuda_device_supported._be2 = True
    mod._check_cuda_device_supported = _check_cuda_device_supported
    _log("capgate: bioemu2.model._check_cuda_device_supported checks the ROCm build's gfx targets")


# ---------------------------------------------------------------------------------------------------------------- trimul
def _patch_trimul(mod):
    if mod.HAS_CUEQ:
        _log("trimul: cuEquivariance IS importable -- left as upstream ships it")
        return
    mod.REGISTRY[mod.TriMulVariant.CUEQ] = (mod.__name__, "TriangleMultiplicationFull")
    _log("trimul: no cuEquivariance -> trimul_variant 'cueq' runs upstream's 'full' (TriangleMultiplicationFull)")


_PATCHES = {}
if "capgate" in _WORDS:
    _PATCHES["bioemu2.model"] = _patch_model
if "trimul" in _WORDS:
    _PATCHES["bioemu2.biomoa.ops.triangle_multiplication"] = _patch_trimul
_unknown = _WORDS - {"capgate", "trimul"}
if _unknown:
    _log(f"unknown BE2_BOOT word(s) {sorted(_unknown)} ignored")


class _Finder:
    """Wraps the real spec's exec_module for the hooked modules (patch after the module has run; never pre-import it)."""

    def find_spec(self, name, path=None, target=None):
        fn = _PATCHES.get(name)
        if fn is None:
            return None
        for f in sys.meta_path:
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(name, path, target)
            if spec is not None and spec.loader is not None:
                real = spec.loader.exec_module

                def exec_module(module, _real=real, _fn=fn):
                    _real(module)
                    _fn(module)

                spec.loader.exec_module = exec_module
                return spec
        return None


if _PATCHES:
    sys.meta_path.insert(0, _Finder())
