"""Own CUDA kernels of the fast learner, called through the XLA FFI (native/xmk.cpp, built by native/build.sh).

The library is optional: without it (or on the CPU) ``available()`` is False and fast_nets uses its JAX forms of the same
math. The handlers are registered as command-buffer compatible, so XLA records their kernel launches into its CUDA graphs.
"""

from __future__ import annotations

import ctypes
import os

import jax
import jax.numpy as jnp
import numpy as np

_LIB = None
_ERR = None
MODE = "none"
BARRIER = False


def _register_cmd_buffer(name: str, handler_addr: int) -> None:
    """Register an FFI handler for CUDA WITH the command-buffer trait. jaxlib 0.7.2's Python route refuses traits for the
    CUDA plugin ("The plugin does not support custom call traits"), but the plugin's PJRT FFI extension takes them: walk
    the extension list of GetPjrtApi() to the FFI extension (type 5: base + three function pointers) and call its
    register_handler (xla/pjrt/c/pjrt_c_api_ffi_extension.h, PJRT_FFI_Register_Handler_Args)."""
    import jax_plugins.xla_cuda12 as plug

    so = ctypes.CDLL(os.path.join(os.path.dirname(plug.__file__), "xla_cuda_plugin.so"))  # the handle JAX already holds
    so.GetPjrtApi.restype = ctypes.c_void_p
    api = so.GetPjrtApi()

    class Base(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_size_t), ("type", ctypes.c_int), ("next", ctypes.c_void_p)]

    class Args(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_size_t), ("target_name", ctypes.c_char_p), ("target_name_size", ctypes.c_size_t),
                    ("handler", ctypes.c_void_p), ("platform_name", ctypes.c_char_p), ("platform_name_size", ctypes.c_size_t),
                    ("traits", ctypes.c_uint32)]  # fmt: skip

    ext, seen = ctypes.cast(api + 8, ctypes.POINTER(ctypes.c_void_p))[0], []
    while ext:
        base = Base.from_address(ext)
        seen.append((base.type, base.struct_size))
        if base.type == 5 and base.struct_size == ctypes.sizeof(Base) + 3 * ctypes.sizeof(ctypes.c_void_p):
            break
        ext = base.next
    if not ext:
        raise RuntimeError(f"no PJRT FFI extension with register_handler (extensions: {seen})")
    fn = ctypes.cast(ext + ctypes.sizeof(Base) + 2 * ctypes.sizeof(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))[0]
    nm, pf = name.encode(), b"CUDA"
    args = Args(ctypes.sizeof(Args), nm, len(nm), handler_addr, pf, len(pf), 1)
    err = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.POINTER(Args))(fn)(ctypes.byref(args))
    if err:
        raise RuntimeError(f"PJRT register_handler returned an error for {name}")


def _load():
    global _LIB, _ERR, MODE
    if _LIB is not None or _ERR is not None:
        return
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.environ.get("XMIMIC_FFI_LIB") or os.path.join(root, "native", "bin", "libxmk.so")
    try:
        if jax.default_backend() != "gpu":  # also initializes the backends, so the CUDA plugin is loaded
            raise RuntimeError("backend " + jax.default_backend())
        lib = ctypes.CDLL(path)
        if os.environ.get("XMIMIC_FFI_NOCB", "0") == "1":
            jax.ffi.register_ffi_target("xm_ln_silu_bwd", jax.ffi.pycapsule(lib.XmLnSiluBwd), platform="CUDA")
            jax.ffi.register_ffi_target("xm_step_fwd", jax.ffi.pycapsule(lib.XmStepFwd), platform="CUDA")
            jax.ffi.register_ffi_target("xm_step_bwd", jax.ffi.pycapsule(lib.XmStepBwd), platform="CUDA")
            jax.ffi.register_ffi_target("xm_step_wm_fwd", jax.ffi.pycapsule(lib.XmStepWmFwd), platform="CUDA")
            jax.ffi.register_ffi_target("xm_step_wm_bwd", jax.ffi.pycapsule(lib.XmStepWmBwd), platform="CUDA")
            jax.ffi.register_ffi_target("xm_rms_silu_fwd", jax.ffi.pycapsule(lib.XmRmsSiluFwd), platform="CUDA")
            jax.ffi.register_ffi_target("xm_rms_silu_bwd", jax.ffi.pycapsule(lib.XmRmsSiluBwd), platform="CUDA")
            jax.ffi.register_ffi_target("xm_rms_silu_bwdg", jax.ffi.pycapsule(lib.XmRmsSiluBwdG), platform="CUDA")
            MODE = "plain"
        else:
            _register_cmd_buffer("xm_ln_silu_bwd", ctypes.cast(lib.XmLnSiluBwd, ctypes.c_void_p).value)
            _register_cmd_buffer("xm_step_fwd", ctypes.cast(lib.XmStepFwd, ctypes.c_void_p).value)
            _register_cmd_buffer("xm_step_bwd", ctypes.cast(lib.XmStepBwd, ctypes.c_void_p).value)
            _register_cmd_buffer("xm_step_wm_fwd", ctypes.cast(lib.XmStepWmFwd, ctypes.c_void_p).value)
            _register_cmd_buffer("xm_step_wm_bwd", ctypes.cast(lib.XmStepWmBwd, ctypes.c_void_p).value)
            _register_cmd_buffer("xm_rms_silu_fwd", ctypes.cast(lib.XmRmsSiluFwd, ctypes.c_void_p).value)
            _register_cmd_buffer("xm_rms_silu_bwd", ctypes.cast(lib.XmRmsSiluBwd, ctypes.c_void_p).value)
            _register_cmd_buffer("xm_rms_silu_bwdg", ctypes.cast(lib.XmRmsSiluBwdG, ctypes.c_void_p).value)
            MODE = "cmd_buffer"
        # generation 12: the same copy handler under a second name WITHOUT the command-buffer trait. XLA cannot record it
        # into a CUDA graph, so it ends the graph before it and a new one starts after it (fast_nets.cb_barrier).
        global BARRIER
        try:
            jax.ffi.register_ffi_target("xm_barrier", jax.ffi.pycapsule(lib.XmStack), platform="CUDA")
            BARRIER = True
        except Exception as e:  # noqa: BLE001  (the other kernels stay usable)
            BARRIER = False
            print(f"xm_barrier not registered: {e!r}", flush=True)
        _LIB = lib
        # compile the kernels now and load them into the CUDA context of EVERY card (the module is per context), in a
        # program too small for a CUDA graph (not inside a stream capture).
        # This loader runs WHILE A TRAINING PROGRAM IS TRACED (fast_nets.py calls available() under jit): without
        # ensure_compile_time_eval the small program is staged into that trace as dead code and never runs, and the first
        # training call compiles the kernel text with NVRTC and loads the module inside the clock.
        tiny = jax.jit(lambda *a: ln_silu_bwd(*a, rows_per_block=8, cpt=1))
        with jax.ensure_compile_time_eval():
            for dev in jax.devices():
                z = jax.device_put(jnp.zeros((8, 32), jnp.bfloat16), dev)
                v = jax.device_put(jnp.zeros((32,), jnp.float32), dev)
                jax.block_until_ready(tiny(z, z, v, v, v))
    except Exception as e:  # noqa: BLE001  (no library, no GPU: the JAX forms are used)
        _LIB, _ERR = None, repr(e)
        print(f"[xmimic.ffi_kernels] WARNING: FFI library disabled ({_ERR})", flush=True)


def available() -> bool:
    _load()
    return _LIB is not None and jax.default_backend() == "gpu"


def why_not() -> str:
    _load()
    return _ERR or ("ok, registered as " + MODE)


def pick_cpt(n: int, want: int | None = None) -> int:
    """Columns per thread for a layer of width n: the largest of 8, 4, 2, 1 (at most ``want``) that leaves whole warps.
    0 = the kernel does not take this width (the JAX form is used)."""
    want = want or int(os.environ.get("XMIMIC_FFI_CPT", "8"))
    for c in (8, 4, 2, 1):
        if c <= want and n % c == 0 and (n // c) % 32 == 0 and n // c <= 1024:
            return c
    return 0


def ln_silu_bwd(da, u, bd, g, lb, rows_per_block: int | None = None, cpt: int | None = None):
    """(dh bf16 (B,N), sums fp32 (3,N)) of native/xmk.cpp xm_ln_silu_bwd. sums = column sums of [bf16(dh), dy xh, dy]."""
    B, N = u.shape
    rb = rows_per_block or int(os.environ.get("XMIMIC_FFI_RB", "4"))
    nblk = -(-B // rb)
    out = (jax.ShapeDtypeStruct((B, N), jnp.bfloat16), jax.ShapeDtypeStruct((3, N), jnp.float32), jax.ShapeDtypeStruct((nblk, 3, N), jnp.float32))
    cpt = pick_cpt(N, cpt)  # columns per thread
    assert cpt > 0, f"xm_ln_silu_bwd does not take the width {N}"
    dh, sums, _ = jax.ffi.ffi_call("xm_ln_silu_bwd", out)(da, u, bd, g, lb, cpt=np.int32(cpt))
    return dh, sums


def can_rms(n: int) -> bool:
    """True when native/xmk.cpp xm_rms_silu_fwd / xm_rms_silu_bwd take a layer of width n (N=384 or multiple of 256)."""
    return (n == 384 or n % 256 == 0) and n <= 8192 and available()


def rms_silu_fwd(u, bd, g):
    """(a bf16 (B,N), rs fp32 (B)) of native/xmk.cpp xm_rms_silu_fwd: a = bf16(silu((f32(u) + bd) * rs * g)), rs = rsqrt(mean((u + bd)^2) + 1e-5)."""
    out = (jax.ShapeDtypeStruct(u.shape, jnp.bfloat16), jax.ShapeDtypeStruct(u.shape[:1], jnp.float32))
    return jax.ffi.ffi_call("xm_rms_silu_fwd", out)(u, bd, g)


def rms_silu_bwd(da, u, bd, g, rs):
    """dh bf16 (B,N) of native/xmk.cpp xm_rms_silu_bwd: the cotangent of u for the bf16 cotangent da of a."""
    return jax.ffi.ffi_call("xm_rms_silu_bwd", jax.ShapeDtypeStruct(u.shape, jnp.bfloat16))(da, u, bd, g, rs)


def rms_silu_bwdg(da, u, bd, g, rs):
    """(dh bf16 (B,N), dg fp32 (N)) of native/xmk.cpp xm_rms_silu_bwdg: the cotangent of u and the gain gradient for the bf16 cotangent da of a."""
    B, N = u.shape
    out = (jax.ShapeDtypeStruct((B, N), jnp.bfloat16), jax.ShapeDtypeStruct((N,), jnp.float32), jax.ShapeDtypeStruct(((B + 1) // 2, N), jnp.float32))
    dh, dg, _ = jax.ffi.ffi_call("xm_rms_silu_bwdg", out)(da, u, bd, g, rs)
    return dh, dg


STEP_J, STEP_X, STEP_Y, STEP_O, STEP_F, STEP_C = 29, 76, 70, 99, 71, 509


def can_stack(x) -> bool:
    """True when the copy handler XmStack of native/xmk.cpp takes arrays like ``x`` (library loaded, byte size a multiple of 16)."""
    return available() and x.size > 0 and (x.size * x.dtype.itemsize) % 16 == 0


def barrier_ok() -> bool:
    return available() and BARRIER


def barrier(x):
    """An identity copy of ``x`` that XLA cannot record into a CUDA graph (target xm_barrier, see _load). Bitwise the same
    values. Not differentiable (fast_nets.cb_barrier wraps it)."""
    out = jax.ShapeDtypeStruct((1,) + tuple(x.shape), x.dtype)
    return jax.ffi.ffi_call("xm_barrier", out)(x)[0]


def can_step(X, a) -> bool:
    """True when native/xmk.cpp xm_step_fwd / xm_step_bwd take this state layout (library loaded, 29 joints, one row axis)."""
    return available() and X.ndim == 2 and X.shape[-1] == STEP_X and a.shape[-1] == STEP_J and X.dtype == jnp.float32


def step_fwd(X, y, a, rr, nz, dq0, C):
    """(X1 (B,76), O (B,99), FT (B,71)) of native/xmk.cpp xm_step_fwd (see tools/gen_step_kernel.py for the block)."""
    B = X.shape[0]
    f32 = jnp.float32
    out = (jax.ShapeDtypeStruct((B, STEP_X), f32), jax.ShapeDtypeStruct((B, STEP_O), f32), jax.ShapeDtypeStruct((B, STEP_F), f32))
    return jax.ffi.ffi_call("xm_step_fwd", out)(X, y, a, rr, nz, dq0, C)


def step_bwd(X, y, rr, C, gX1, gO, gFT):
    """(dX (B,76), dy (B,70), da (B,29)): the reverse sweep of step_fwd for the cotangents of its three outputs."""
    B = X.shape[0]
    f32 = jnp.float32
    out = (jax.ShapeDtypeStruct((B, STEP_X), f32), jax.ShapeDtypeStruct((B, STEP_Y), f32), jax.ShapeDtypeStruct((B, STEP_J), f32))
    return jax.ffi.ffi_call("xm_step_bwd", out)(X, y, rr, C, gX1, gO, gFT)


def step_wm_fwd(X, y, C):
    """(X1 (B,76), FT (B,71)) of lightweight WM-only step kernel (zero O/RR/NZ/DQ0/A)."""
    B, f32 = X.shape[0], jnp.float32
    out = (jax.ShapeDtypeStruct((B, STEP_X), f32), jax.ShapeDtypeStruct((B, STEP_F), f32))
    return jax.ffi.ffi_call("xm_step_wm_fwd", out)(X, y, C)


def step_wm_bwd(X, y, C, gX1, gFT):
    """(dX (B,76), dy (B,70)) of lightweight WM-only step kernel."""
    B, f32 = X.shape[0], jnp.float32
    out = (jax.ShapeDtypeStruct((B, STEP_X), f32), jax.ShapeDtypeStruct((B, STEP_Y), f32))
    return jax.ffi.ffi_call("xm_step_wm_bwd", out)(X, y, C, gX1, gFT)
