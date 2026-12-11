"""Check and time the own step kernels (native/xmk_step.inc) against their JAX form fast_nets.step_glue_jax (TRACK LEARNER).

    python tools/step_check.py [--out DIR]

Prints: availability, the largest absolute and relative differences of the three outputs and of the three gradients (a
vector-Jacobian product with random cotangents), run-to-run equality, and the time of a program with 32 chained steps with
their backward pass for both forms.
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
from xmimic.rot import quat_to_mat  # noqa: E402

OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
RES = {"available": ffk.available(), "why_not": ffk.why_not(), "check": {}, "chain_ms": {}}
print("available", RES["available"], RES["why_not"], flush=True)
B, J, H = 2048, 29, 32
NX, NY, NO, NF = 18 + 2 * J, 12 + 2 * J, 3 * J + 12, 13 + 2 * J
k = jax.random.split(jax.random.PRNGKey(0), 24)
n = lambda i, shape, s=1.0: jax.random.normal(k[i], shape) * s  # noqa: E731
S = (n(0, (B, 3)), quat_to_mat(n(1, (B, 4))), n(2, (B, 3)), n(3, (B, 3), 2.0), n(4, (B, J), 0.5), n(5, (B, J), 3.0))
X = fn.pack_state(S)
y, a, rr, nz, dq0 = n(6, (B, NY)), n(7, (B, J)), quat_to_mat(n(8, (B, 4))).reshape(B, 9), n(9, (B, NO), 0.1), n(10, (B, J), 0.05)
C = fn.step_consts(jnp.abs(n(11, (NY,))) * 0.05 + 0.01, n(12, (NY,), 0.01), np.asarray(n(13, (J,), 0.3)), n(14, (NO,)), jnp.abs(n(15, (NO,))) + 0.5,
                   n(16, (NF + 62,)), jnp.abs(n(17, (NF + 62,))) + 0.5)  # fmt: skip
G = (n(18, (B, NX)), n(19, (B, NO)), n(20, (B, NF)))
# rows 0..7: a zero increment and zero angular velocity (the small-angle branch of so3_exp)
y0 = y.at[:8].set(0.0)
X0 = X.at[:8, 15:18].set(0.0)
C0 = C.at[NY : 2 * NY].set(0.0)


def both(f):
    def g(X, y, a, rr, nz, dq0, C, G):
        out, vjp = jax.vjp(lambda X, y, a: f(X, y, a, rr, nz, dq0, C), X, y, a)
        return out, vjp(G)

    return jax.jit(g)


def diff(x, r):
    x, r = np.asarray(x, np.float64), np.asarray(r, np.float64)
    return {"max_abs": float(np.abs(x - r).max()), "rel_l2": float(np.linalg.norm(x - r) / max(np.linalg.norm(r), 1e-30)), "finite": bool(np.isfinite(x).all())}


ref = both(fn.step_glue_jax)
if RES["available"]:
    ker = both(fn._step_glue_ffi)
    for name, args in (("random", (X, y, a, rr, nz, dq0, C, G)), ("small_angle_rows", (X0, y0, a, rr, nz, dq0, C0, G))):
        (o_r, g_r), (o_k, g_k), (o_k2, g_k2) = ref(*args), ker(*args), ker(*args)
        r = {nm: diff(xk, xr) for nm, xk, xr in zip(("X1", "O", "FT", "dX", "dy", "da"), o_k + g_k, o_r + g_r)}
        r["rerun_bitwise"] = bool(all((np.asarray(p) == np.asarray(q)).all() for p, q in zip(o_k + g_k, o_k2 + g_k2)))
        RES["check"][name] = r
        print(name, json.dumps(r), flush=True)


def chain(f):
    def loss(X, ys, a, G):
        acc = 0.0
        for t in range(H):
            X, O, FT = f(X, ys[t], a, rr, nz, dq0, C)
            acc = acc + (O * G[1]).sum() + (FT * G[2]).sum()
        return acc + (X * G[0]).sum()

    return jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))


ys = n(21, (H, B, NY))


def timeit(name, f):
    out = f(X, ys, a, G)
    jax.block_until_ready(out)
    ts = []
    for _ in range(60):
        t = time.perf_counter()
        out = f(X, ys, a, G)
        jax.block_until_ready(out)
        ts.append(time.perf_counter() - t)
    med = float(np.median(ts) * 1e3)
    RES["chain_ms"][name] = {"med_ms": med, "per_step_us": med * 1e3 / H}
    print(f"chain {name:6s} med {med:8.3f} ms = {med * 1e3 / H:7.2f} us per step (forward and backward)", flush=True)
    return out


o_ref = timeit("jax", chain(fn.step_glue_jax))
if RES["available"]:
    o_ker = timeit("ffi", chain(fn._step_glue_ffi))
    RES["chain_grad_rel"] = [diff(p, q)["rel_l2"] for p, q in zip(o_ker[1], o_ref[1])]
    RES["chain_loss"] = [float(o_ker[0]), float(o_ref[0])]
    print("chain of 32 steps: loss", RES["chain_loss"], "gradient rel diff (X, ys, a)", RES["chain_grad_rel"], flush=True)
if RES["available"] and os.path.exists(os.path.join(ROOT, "native", "bin", "libxmcupti.so")) and OUT:
    import ctypes

    lib = ctypes.CDLL(os.path.join(ROOT, "native", "bin", "libxmcupti.so"))
    lib.xmc_stop.argtypes = [ctypes.c_char_p]
    os.makedirs(OUT, exist_ok=True)
    for name, f in (("jax", chain(fn.step_glue_jax)), ("ffi", chain(fn._step_glue_ffi))):
        jax.block_until_ready(f(X, ys, a, G))
        lib.xmc_start()
        for _ in range(5):
            jax.block_until_ready(f(X, ys, a, G))
        path = os.path.join(OUT, f"cupti_{name}.txt")
        lib.xmc_stop(path.encode())
        L = open(path).read().split("\n")
        print("CUPTI", name, "|", L[0].strip(), flush=True)
        for l in L[1:5]:
            print("   ", l.strip()[:110], flush=True)
if OUT:
    os.makedirs(OUT, exist_ok=True)
    json.dump(RES, open(os.path.join(OUT, "step_check.json"), "w"), indent=1, sort_keys=True)
print("STEP_CHECK_DONE", flush=True)
