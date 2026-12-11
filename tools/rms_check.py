"""Check and time the own kernels of the word ffiwm (RMSNorm + SiLU of a frozen world-model layer, native/xmk.cpp
xm_rms_silu_fwd / xm_rms_silu_bwd) against the reference nets.rms_norm + silu with autodiff (TRACK LEARNER).

    python tools/rms_check.py

Prints per shape: the share of bitwise equal bf16 outputs and the largest difference (forward and backward), run-to-run
equality, and the time of a program of 96 chained layers (bf16 GEMM + block, forward and backward) for both forms.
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
print("RMS available", ffk.available(), ffk.why_not(), flush=True)
if not ffk.available():
    sys.exit(0)


def ref(u, bd, g):
    return jax.nn.silu(nets.rms_norm(u.astype(F32) + bd, g)).astype(BF16)


def both(block):
    def f(u, bd, g, da):
        a, vjp = jax.vjp(lambda v: block(v, bd, g), u)
        return a, vjp(da)[0]

    return jax.jit(f)


f_ref, f_own = both(ref), both(fn.rms_silu_bf16)
for B, N in ((2048, 1024), (2046, 1024), (1024, 512), (37, 256)):
    k = jax.random.split(jax.random.PRNGKey(B + N), 4)
    u = (2.0 * jax.random.normal(k[0], (B, N))).astype(BF16)
    bd, g = 0.1 * jax.random.normal(k[1], (N,)), 1.0 + 0.2 * jax.random.normal(k[2], (N,))
    da = (0.01 * jax.random.normal(k[3], (B, N))).astype(BF16)
    (a0, d0), (a1, d1), (a2, d2) = f_ref(u, bd, g, da), f_own(u, bd, g, da), f_own(u, bd, g, da)
    line = f"RMS check B {B} N {N}"
    for name, x, y, z in (("fwd", a0, a1, a2), ("bwd", d0, d1, d2)):
        x, y, z = (np.asarray(v.astype(F32)) for v in (x, y, z))
        rel = np.abs(x - y).max() / max(np.abs(x).max(), 1e-30)
        line += f" | {name}: bit-equal {100 * (x == y).mean():.4f} percent, largest difference {rel:.2e} of the largest value, repeat equal {bool((y == z).all())}, finite {bool(np.isfinite(y).all())}"
    print(line, flush=True)

# the time of 96 chained layers (one bf16 GEMM 1024 x 1024 + the block each), forward and backward, B 2048
B, N, L = 2048, 1024, 96
k = jax.random.split(jax.random.PRNGKey(7), 4)
u0 = jax.random.normal(k[0], (B, N)).astype(BF16)
W = (jax.random.normal(k[1], (N, N)) / N**0.5).astype(BF16)
bd, g = 0.1 * jax.random.normal(k[2], (N,)), 1.0 + 0.2 * jax.random.normal(k[3], (N,))


def chain(block):
    def loss(x):
        for _ in range(L):
            x = block(jnp.dot(x, W, preferred_element_type=BF16), bd, g)
        return x.astype(F32).sum()

    return jax.jit(jax.grad(loss)), jax.jit(loss)


arms = [("xla", ref), ("own", fn.rms_silu_bf16)]


def med(f):
    jax.block_until_ready(f(u0))
    ts = []
    for _ in range(40):
        t = time.perf_counter()
        jax.block_until_ready(f(u0))
        ts.append(time.perf_counter() - t)
    return float(np.sort(ts)[20]) * 1e3


for name, block in arms + arms:
    fg, ff = chain(block)
    tg, tf = med(fg), med(ff)
    print(f"RMS chain {name}: {L} layers (GEMMs inside), forward and backward {tg:.3f} ms = {1e3 * tg / L:.2f} us per layer, forward alone {tf:.3f} ms = {1e3 * tf / L:.2f} us per layer", flush=True)
