"""Check and time the own FFI kernel of the LayerNorm + SiLU backward pass against its JAX form (TRACK LEARNER).

    python tools/ffi_check.py [--out DIR]

Prints: availability, the share of bitwise equal bf16 outputs and the relative errors for several rows-per-block values,
run-to-run equality, and the time of a program with 32 chained calls (distinct inputs) for both forms.
"""

from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import train  # noqa: E402

train.runtime_defaults()
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from xmimic import fast_nets as fn  # noqa: E402
from xmimic import ffi_kernels as ffk  # noqa: E402

OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
RES = {"available": ffk.available(), "why_not": ffk.why_not(), "xla_flags": os.environ.get("XLA_FLAGS", ""), "check": {}, "chain_ms": {}}
print("available", RES["available"], RES["why_not"], flush=True)
B, N, K = 2048, 1024, 32
k = jax.random.split(jax.random.PRNGKey(0), 5 + K)
da = (jax.random.normal(k[0], (B, N)) * 1e-3).astype(jnp.bfloat16)
bd = jax.random.normal(k[1], (N,)) * 0.05
g = 1 + 0.1 * jax.random.normal(k[2], (N,))
lb = 0.1 * jax.random.normal(k[3], (N,))
us = tuple((jax.random.normal(k[5 + i], (B, N)) * 1.3).astype(jnp.bfloat16) for i in range(K))
ref = jax.jit(fn._lsb_bwd_jax)
dh_r, s_r = ref(da, us[0], bd, g, lb)
a = np.asarray(dh_r.astype(jnp.float32))
rel = lambda x, y: float(np.linalg.norm(np.asarray(x, np.float64) - np.asarray(y, np.float64)) / max(np.linalg.norm(np.asarray(y, np.float64)), 1e-30))  # noqa: E731
if RES["available"]:
    for cpt, rb in ((1, 8), (4, 8), (8, 16)):
        f = jax.jit(lambda *x, rb=rb, cpt=cpt: ffk.ln_silu_bwd(*x, rows_per_block=rb, cpt=cpt))
        dh_f, s_f = f(da, us[0], bd, g, lb)
        dh_g, s_g = f(da, us[0], bd, g, lb)
        b = np.asarray(dh_f.astype(jnp.float32))
        r = {"dh_bitwise_equal_share": float((a == b).mean()), "dh_rel": rel(b, a), "sums_rel": [rel(s_f[i], s_r[i]) for i in range(3)],
             "rerun_bitwise": bool((np.asarray(dh_g.astype(jnp.float32)) == b).all() and (np.asarray(s_g) == np.asarray(s_f)).all()),
             "finite": bool(np.isfinite(b).all() and np.isfinite(np.asarray(s_f)).all())}
        RES["check"][f"c{cpt}_rb{rb}"] = r
        print("cpt", cpt, "rb", rb, r, flush=True)


def chain(bwd):
    def f(da, us, bd, g, lb):
        acc = jnp.zeros((3, N))
        for u in us:
            dh, s = bwd(da, u, bd, g, lb)
            acc = acc + s
            da = dh
        return da, acc

    return jax.jit(f)


def timeit(name, f):
    out = f(da, us, bd, g, lb)
    jax.block_until_ready(out)
    ts = []
    for _ in range(60):
        t = time.perf_counter()
        out = f(da, us, bd, g, lb)
        jax.block_until_ready(out)
        ts.append(time.perf_counter() - t)
    med = float(np.median(ts) * 1e3)
    RES["chain_ms"][name] = {"med_ms": med, "per_call_us": med * 1e3 / K}
    print(f"chain {name:10s} med {med:8.3f} ms = {med * 1e3 / K:7.2f} us per call", flush=True)
    return out


o_ref = timeit("jax", chain(fn._lsb_bwd_jax))
if RES["available"]:
    for cpt in (1, 2, 4, 8):
        for rb in (4, 8, 16):
            o = timeit(f"ffi_c{cpt}_rb{rb}", chain(lambda *x, rb=rb, cpt=cpt: ffk.ln_silu_bwd(*x, rows_per_block=rb, cpt=cpt)))
            RES["chain_ms"][f"ffi_c{cpt}_rb{rb}"]["acc_rel_vs_jax"] = rel(o[1], o_ref[1])
if RES["available"] and os.path.exists(os.path.join(ROOT, "native", "bin", "libxmcupti.so")) and OUT:
    import ctypes

    lib = ctypes.CDLL(os.path.join(ROOT, "native", "bin", "libxmcupti.so"))
    lib.xmc_stop.argtypes = [ctypes.c_char_p]
    os.makedirs(OUT, exist_ok=True)
    arms = {"jax": chain(fn._lsb_bwd_jax)}
    for cpt, rb in ((4, 8), (8, 4), (8, 8), (4, 4), (2, 8)):
        arms[f"ffi_c{cpt}_rb{rb}"] = chain(lambda *x, rb=rb, cpt=cpt: ffk.ln_silu_bwd(*x, rows_per_block=rb, cpt=cpt))
    for name, f in arms.items():
        jax.block_until_ready(f(da, us, bd, g, lb))
        lib.xmc_start()
        for _ in range(5):
            jax.block_until_ready(f(da, us, bd, g, lb))
        path = os.path.join(OUT, f"cupti_{name}.txt")
        lib.xmc_stop(path.encode())
        L = open(path).read().split("\n")
        print("CUPTI", name, "|", L[0].strip(), flush=True)
        for l in L[1:6]:
            print("   ", l.strip()[:110], flush=True)
if OUT:
    os.makedirs(OUT, exist_ok=True)
    json.dump(RES, open(os.path.join(OUT, "ffi_check.json"), "w"), indent=1, sort_keys=True)
print("FFI_CHECK_DONE", flush=True)
