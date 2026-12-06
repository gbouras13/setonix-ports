"""Start-up fixes for the AtlasFold kit (carried over from the ESMFold2 port: the same shared core, opt_core at f4f62fa) on Setonix MI250X, applied in memory per RUN, never to the kit tree or upstream's files.

scripts/afs-env.sh puts this directory on PYTHONPATH; `site` imports this file at interpreter start. AFS_BOOT names the fixes for one run
(comma list); unset or empty = this file does nothing at all. Each fix hooks the module it changes by wrapping that module's real loader
(a meta-path finder that never pre-imports the module), and prints one [afs-boot] line when it is applied.

  dotprec  Triton's AMD backend accepts tl.dot input_precision 'ieee', 'bf16x3', 'bf16x6' only (gfx90a; 'tf32' on gfx942 alone).
           Upstream's fused backend asks for 'tf32x3' in its pair-bias kernel (fused_attention_pair_bias.py:146), so `--backend fused`
           -- the configuration `exact` reproduces -- cannot compile here (smoke2 50989775: CompilationError; smoke1 50947550 died with
           SIGSEGV at the same point) [ESMFold2 port]. Shared-core members (opt_core) ask for 'tf32' / 'tf32x3' too. 'tf32x3' means
           "fp32-faithful products on tensor cores"; MI250X has native fp32 matrix instructions, so the faithful translation is 'ieee'
           (true fp32 products, fp32 accumulation). This fix maps 'tf32' / 'tf32x3' to 'ieee' when (and only when) the backend's
           allowed list lacks them; every other value is passed through unchanged. AtlasFold's stock route (torch triangle path) compiles no Triton.
  smem     torch's ROCm build has no `shared_memory_per_block_optin` on its device properties (it reads None here). The kit and the shared
           core size their Triton tiles from that field, and where it is missing they assume an H100 from compute capability 9.0, which
           is what gfx90a reports: 227 KB (opt_core ln / transition / pair_fused / nvjit tables). This card has 64 KB of LDS per
           workgroup and no opt-in carve-out beyond it, so the field is made to read the device's own `shared_memory_per_block` (65,536).
  ptxasm   Several shared-core Triton kernels (opt_core: fpf_transition_v2, fpf_apb, exactln's triton_ln, fpf_triatt_pro, atom_window,
           trimul rows) carry NVIDIA PTX through tl.inline_asm_elementwise (cvt.rna.tf32.f32, add.rn.f32, ex2/rcp.approx, a Veltkamp bf16
           rounding, ...). Triton's AMD backend hands that text to LLVM as AMDGPU inline asm: it prints "could not allocate output register
           for constraint 'f'" and the kernel still runs, writing garbage (AtlasFold fast / big: every coordinate NaN, exit 0; smoke1
           54021325). This fix swaps the builtin, at trace time and only for asm strings it knows, for the same operation in portable
           Triton ops: tf32 round-to-nearest-away as the integer form (u + 0x1000) & 0xFFFFE000 (NaN kept), .rn add/sub/mul/fma as the
           plain ops, approx rcp/div/rsqrt/ex2-sigmoid/tanh as the fast math ops, the Veltkamp split as a bf16 round trip (RNE, the same
           value). Unknown asm passes through unchanged and is named once. TRITON_CACHE_DIR gets a /ptxasm suffix (Triton's cache key does
           not see a swapped builtin, so the broken binaries must not be reused).
"""
import os
import sys

_WORDS = {w.strip() for w in os.environ.get("AFS_BOOT", "").split(",") if w.strip()}
_KNOWN = {"smem", "dotprec", "ptxasm"}


def _log(msg):
    sys.stderr.write(f"[afs-boot] {msg}\n")
    sys.stderr.flush()


# ---------------------------------------------------------------------------------------------------------------- smem
class _Props:
    """A device-properties view: every attribute from torch's object, plus shared_memory_per_block_optin when torch leaves it unset."""
    __slots__ = ("_p", "_optin")

    def __init__(self, p):
        object.__setattr__(self, "_p", p)
        v = getattr(p, "shared_memory_per_block_optin", None)
        object.__setattr__(self, "_optin", int(v) if v else int(p.shared_memory_per_block))

    def __getattr__(self, k):
        if k == "shared_memory_per_block_optin":
            return self._optin
        return getattr(self._p, k)

    def __repr__(self):
        return repr(self._p)[:-1] + f", shared_memory_per_block_optin={self._optin} [afs-boot])"


def _patch_torch_cuda(mod):
    orig = mod.get_device_properties
    if getattr(orig, "_afs_smem", False):
        return

    def get_device_properties(device=None):
        return _Props(orig(device))

    get_device_properties._afs_smem = True
    get_device_properties.__doc__ = orig.__doc__
    mod.get_device_properties = get_device_properties
    _log("smem: torch.cuda.get_device_properties(...).shared_memory_per_block_optin now reads the device's shared_memory_per_block")


# ---------------------------------------------------------------------------------------------------------------- dotprec
_DOTPREC_SEEN = set()


def _patch_triton_semantic(mod):
    cls = getattr(mod, "TritonSemantic", None)
    if cls is None:
        _log("dotprec: triton.language.semantic has no TritonSemantic -- NOT applied")
        return
    orig = cls._str_to_dot_input_precision
    if getattr(orig, "_afs_dotprec", False):
        return

    def _str_to_dot_input_precision(self, input_precision):
        p = str(input_precision).lower()
        allowed = tuple(self.builder.options.allowed_dot_input_precisions)
        if p in ("tf32", "tf32x3") and p not in allowed and "ieee" in allowed:
            if p not in _DOTPREC_SEEN:
                _DOTPREC_SEEN.add(p)
                _log(f"dotprec: tl.dot input_precision '{p}' -> 'ieee' (this backend allows {allowed})")
            input_precision = "ieee"
        return orig(self, input_precision)

    _str_to_dot_input_precision._afs_dotprec = True
    cls._str_to_dot_input_precision = _str_to_dot_input_precision
    _log("dotprec: armed in triton.language.semantic.TritonSemantic")



# ---------------------------------------------------------------------------------------------------------------- ptxasm
_PTX_SEEN = set()


def _norm(a):
    return " ".join(str(a).replace("\n", " ").split())


def _ptx_table(tl):
    def rna_tf32(x, S):
        u = x.to(tl.uint32, bitcast=True, _semantic=S)
        r = u.__add__(0x1000, _semantic=S).__and__(0xFFFFE000, _semantic=S).to(tl.float32, bitcast=True, _semantic=S)
        return tl.where(x.__ne__(x, _semantic=S), x, r, _semantic=S)

    def sigmoid(x, S):
        e = tl.math.exp2(x.__mul__(-1.4426950408889634, _semantic=S), _semantic=S)
        return e.__add__(1.0, _semantic=S).__rtruediv__(1.0, _semantic=S)

    def tanh(x, S):  # tanh(y) = 2 / (1 + exp(-2y)) - 1
        e = tl.math.exp2(x.__mul__(-2.8853900817779268, _semantic=S), _semantic=S)
        return e.__add__(1.0, _semantic=S).__rtruediv__(2.0, _semantic=S).__sub__(1.0, _semantic=S)

    return {
        "cvt.rna.tf32.f32 $0, $1;": lambda a, S: rna_tf32(a[0], S),
        "add.rn.f32 $0, $1, $2;": lambda a, S: a[0].__add__(a[1], _semantic=S),
        "add.rn.ftz.f32 $0, $1, $2;": lambda a, S: a[0].__add__(a[1], _semantic=S),
        "sub.rn.ftz.f32 $0, $1, $2;": lambda a, S: a[0].__sub__(a[1], _semantic=S),
        "mul.rn.ftz.f32 $0, $1, $2;": lambda a, S: a[0].__mul__(a[1], _semantic=S),
        "fma.rn.ftz.f32 $0, $1, $2, $3;": lambda a, S: tl.math.fma(a[0], a[1], a[2], _semantic=S),
        "div.full.ftz.f32 $0, $1, $2;": lambda a, S: tl.math.fdiv(a[0], a[1], _semantic=S),
        "rcp.approx.ftz.f32 $0, $1;": lambda a, S: a[0].__rtruediv__(1.0, _semantic=S),
        "rsqrt.approx.ftz.f32 $0, $1;": lambda a, S: tl.math.rsqrt(a[0], _semantic=S),
        "tanh.approx.f32 $0, $1;": lambda a, S: tanh(a[0], S),
        _norm("{ .reg .f32 t, u; mul.rn.f32 t, $1, 0f47800080; sub.rn.f32 u, t, $1; sub.rn.f32 $0, t, u; }"):
            lambda a, S: a[0].to(tl.bfloat16, _semantic=S).to(tl.float32, _semantic=S),
        _norm("{ .reg .f32 t; mul.ftz.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; add.ftz.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 $0, t; }"):
            lambda a, S: sigmoid(a[0], S),
    }


def _patch_triton_core(mod):
    orig = getattr(mod, "inline_asm_elementwise", None)
    if orig is None or getattr(orig, "_afs_ptxasm", False):
        return
    import triton.language as tl
    table = _ptx_table(tl)

    @mod.builtin
    def inline_asm_elementwise(asm, constraints, args, dtype, is_pure, pack, _semantic=None):
        key = _norm(mod._unwrap_if_constexpr(asm))
        fn = table.get(key)
        p = mod._unwrap_if_constexpr(pack)
        if fn is not None and p == 1 and not isinstance(mod._unwrap_if_constexpr(dtype), (tuple, list)):
            if key not in _PTX_SEEN:
                _PTX_SEEN.add(key)
                _log(f"ptxasm: '{key[:60]}' -> portable Triton ops")
            xs = [a if isinstance(a, mod.tensor) else _semantic.to_tensor(a) for a in args]
            out = fn(xs, _semantic)
            want = mod._unwrap_if_constexpr(dtype)
            return out if out.dtype == want else out.to(want, _semantic=_semantic)
        if ("ptx:" + key) not in _PTX_SEEN:
            _PTX_SEEN.add("ptx:" + key)
            _log(f"ptxasm: UNKNOWN asm passed through: '{key[:80]}'")
        return orig(asm, constraints, args, dtype, is_pure, pack, _semantic=_semantic)

    inline_asm_elementwise.__module__ = orig.__module__        # Triton's dependency walk trusts builtins by their module
    inline_asm_elementwise._afs_ptxasm = True
    mod.inline_asm_elementwise = inline_asm_elementwise
    lang = sys.modules.get("triton.language")
    if lang is not None and getattr(lang, "inline_asm_elementwise", None) is orig:
        lang.inline_asm_elementwise = inline_asm_elementwise
    _log("ptxasm: armed in triton.language.core.inline_asm_elementwise")


def _patch_triton_language(mod):
    core = sys.modules.get("triton.language.core")
    if core is not None and getattr(core.inline_asm_elementwise, "_afs_ptxasm", False):
        mod.inline_asm_elementwise = core.inline_asm_elementwise


# ---------------------------------------------------------------------------------------------------------------- the hook
_PATCHES = {}
if "smem" in _WORDS:
    _PATCHES["torch.cuda"] = _patch_torch_cuda
if "dotprec" in _WORDS:
    _PATCHES["triton.language.semantic"] = _patch_triton_semantic
if "ptxasm" in _WORDS:
    _PATCHES["triton.language.core"] = _patch_triton_core
    _PATCHES["triton.language"] = _patch_triton_language
    if os.environ.get("TRITON_CACHE_DIR") and not os.environ["TRITON_CACHE_DIR"].endswith("/ptxasm"):
        os.environ["TRITON_CACHE_DIR"] = os.environ["TRITON_CACHE_DIR"].rstrip("/") + "/ptxasm"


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


if _WORDS:
    unknown = _WORDS - _KNOWN
    if unknown:
        _log(f"unknown AFS_BOOT word(s) {sorted(unknown)} (known: {sorted(_KNOWN)}); nothing armed")
    else:
        pending = {}
        for name, fn in _PATCHES.items():
            if name in sys.modules:
                fn(sys.modules[name])
            else:
                pending[name] = fn
        _PATCHES = pending
        if _PATCHES:
            sys.meta_path.insert(0, _Finder())
        _log(f"armed: {sorted(_WORDS)}")
