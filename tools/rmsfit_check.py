"""Check and time the kernel pair of the word ffiwmfit (RMSNorm + SiLU of a world-model layer in the fit: fast_nets.rms_silu_fit,
native/xmk.cpp xm_rms_silu_fwd / xm_rms_silu_bwdg) against nets.rms_norm + silu with autodiff.

    python tools/rmsfit_check.py

Prints per shape: the share of bitwise equal bf16 values of the output and of the cotangent of u, the largest difference of the gain
gradient relative to its largest value, run-to-run equality, and the time of 24 chained layers with their backward pass and gain
gradients (the three hidden layers of the eight window steps of one fit) for both forms.
"""

from __future__ import annotations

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
from xmimic import nets  # noqa: E402

BF16, F32 = jnp.bfloat16, jnp.float32
print("RMSFIT available", ffk.available(), ffk.why_not(), flush=True)
if not ffk.available():
    sys.exit(0)


def ref(u, bd, g):
    return jax.nn.silu(nets.rms_norm(u.astype(F32) + bd, g)).astype(BF16)


def both(block):
    def f(u, bd, g, da):
        a, vjp = jax.vjp(lambda v, gg: block(v, bd, gg), u, g)
        return (a,) + tuple(vjp(da))

    return jax.jit(f)


f_ref, f_own = both(ref), both(fn.rms_silu_fit)
for B, N in ((2048, 1024), (2047, 1024), (1024, 512), (37, 256)):
    k = jax.random.split(jax.random.PRNGKey(B + N), 4)
    u = (2.0 * jax.random.normal(k[0], (B, N))).astype(BF16)
    bd, g = 0.1 * jax.random.normal(k[1], (N,)), 1.0 + 0.2 * jax.random.normal(k[2], (N,))
    da = (0.01 * jax.random.normal(k[3], (B, N))).astype(BF16)
    r0, r1, r2 = f_ref(u, bd, g, da), f_own(u, bd, g, da), f_own(u, bd, g, da)
    line = f"RMSFIT check B {B} N {N}"
    for name, i in (("a", 0), ("du", 1), ("dg", 2)):
        x, y, z = (np.asarray(v[i].astype(F32)) for v in (r0, r1, r2))
        rel = np.abs(x - y).max() / max(np.abs(x).max(), 1e-30)
        line += f" | {name}: bit-equal {100 * (x == y).mean():.4f} percent, largest difference {rel:.2e} of the largest value, repeat equal {bool((y == z).all())}, finite {bool(np.isfinite(y).all())}"
    print(line, flush=True)

B, N, L = 2048, 1024, 24
k = jax.random.split(jax.random.PRNGKey(7), 4)
u0 = jax.random.normal(k[0], (B, N)).astype(BF16)
W = (jax.random.normal(k[1], (N, N)) / N**0.5).astype(BF16)
bd, g0 = 0.1 * jax.random.normal(k[2], (N,)), 1.0 + 0.2 * jax.random.normal(k[3], (N,))


def chain(block):
    def loss(x, g):
        for _ in range(L):
            x = block(jnp.dot(x, W, preferred_element_type=BF16), bd, g)
        return x.astype(F32).sum()

    return jax.jit(jax.grad(loss, argnums=(0, 1)))


def med(f):
    jax.block_until_ready(f(u0, g0))
    ts = []
    for _ in range(40):
        t = time.perf_counter()
        jax.block_until_ready(f(u0, g0))
        ts.append(time.perf_counter() - t)
    return float(np.sort(ts)[20]) * 1e3


arms = [("xla", ref), ("own", fn.rms_silu_fit)]
outs = {}
for name, block in arms + arms:
    fg = chain(block)
    tg = med(fg)
    outs[name] = np.asarray(fg(u0, g0)[1])
    print(f"RMSFIT chain {name}: {L} layers (GEMMs inside), forward and backward with the gain gradient {tg:.3f} ms = {1e3 * tg / L:.2f} us per layer", flush=True)
print(f"RMSFIT chain gain gradient: largest difference {np.abs(outs['own'] - outs['xla']).max() / max(np.abs(outs['xla']).max(), 1e-30):.2e} of the largest value", flush=True)
