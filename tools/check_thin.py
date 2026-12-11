"""Check of the thin physics call (--phys_call thin, xmimic/thin.py) against the MJX path, through the REAL collection step
(policy, physics, reward, resets). Needs one CUDA card. Run in the repository root: python tools/check_thin.py --out /tmp/chk
 (a) equality: K collection steps from the same start and keys. Per step the share of worlds whose qpos differs from the
     first mjx run by more than 1e-4. A second fresh mjx run gives the reference path's own repeat spread (the stock
     MuJoCo Warp solve is not bitwise repeatable). A thin variant passes when its share stays within that spread.
 (b) time: ms per collection step (T steps per program call, donated carry), median of the calls after the first.
Variants: mjx | thin:<graph>:<fuse>:<dense>[:<cull>]   (graph = staged | staged_ex | warp)
"""

import argparse
import gc
import json
import os
import sys
import time

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.45")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "xmimic", "jax"))
os.environ.setdefault("JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS", "false")

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.getcwd())
from xmimic.config import Config
from xmimic.fast import FastXMimic

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--num_envs", type=int, default=4096)
p.add_argument("--K", type=int, default=12)
p.add_argument("--T", type=int, default=50)
p.add_argument("--reps", type=int, default=7)
p.add_argument("--variants", default="mjx,mjx,thin:staged:0:0,thin:warp:0:0,thin:staged_ex:0:0,thin:staged:1:0,thin:staged:1:1,thin:staged:1:1:1")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
RES = {"args": vars(a), "jax": jax.__version__, "variants": {}}
T0 = time.time()


def save():
    json.dump(RES, open(os.path.join(a.out, "check_thin.json"), "w"), indent=1)


def say(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


key = jax.random.PRNGKey(1)
ref = None
for vi, v in enumerate(a.variants.split(",")):
    name = "%d_%s" % (vi, v)
    R = RES["variants"][name] = {}
    try:
        kw = {}
        if v.startswith("thin"):
            f = v.split(":") + ["0"]
            graph, fuse, dense, cl = f[1], f[2], f[3], f[4]
            kw = dict(phys_call="thin", phys_graph=graph, phys_fuse=int(fuse), phys_dense=int(dense), phys_cull=int(cl))
        t0 = time.time()
        cfg = Config(num_envs=a.num_envs, buffer_steps=40, log_dir=a.out, **kw)
        xm = FastXMimic(cfg, probes=False)
        consts, carry = xm.init(jax.random.PRNGKey(0))
        R["build_s"] = time.time() - t0

        def traj(consts, carry):
            def body(cr, i):
                cr, _ = xm.collect_step(consts, cr, jax.random.fold_in(key, i))
                return cr, (cr["env"]["data"].qpos, cr["env"]["data"].qvel)

            return jax.lax.scan(body, carry, jnp.arange(a.K))

        def run(consts, carry):
            return jax.lax.fori_loop(0, a.T, lambda i, cr: xm.collect_step(consts, cr, jax.random.fold_in(key, 1000 + i))[0], carry)

        t0 = time.time()
        carry, (q, vv) = jax.jit(traj, donate_argnums=(1,))(consts, carry)
        q, vv = np.asarray(q), np.asarray(vv)
        R["traj_first_call_s"] = time.time() - t0
        R["finite"] = bool(np.isfinite(q).all())
        if ref is None:
            ref = (q, vv)
        else:
            dq = np.abs(q - ref[0]).max(-1)  # (K, N)
            dv = np.abs(vv - ref[1]).max(-1)
            R["qpos_frac_gt_1e-4"] = [float((dq[k] > 1e-4).mean()) for k in range(a.K)]
            R["qpos_p50"] = [float(np.median(dq[k])) for k in range(a.K)]
            R["qpos_p99"] = [float(np.quantile(dq[k], 0.99)) for k in range(a.K)]
            R["qvel_p99"] = [float(np.quantile(dv[k], 0.99)) for k in range(a.K)]
            say(name, "qpos share > 1e-4 per step", ["%.4f" % x for x in R["qpos_frac_gt_1e-4"]])
            say(name, "qpos median per step", ["%.1e" % x for x in R["qpos_p50"]])
        run_j = jax.jit(run, donate_argnums=(1,))
        ts = []
        for r in range(a.reps):
            t = time.perf_counter()
            carry = run_j(consts, carry)
            jax.block_until_ready(carry["env"]["data"].qpos)
            ts.append(1e3 * (time.perf_counter() - t) / a.T)
        R["ms_per_collect_step"] = ts
        R["ms_median"] = float(np.median(ts[1:]))
        say(name, "ms per collection step", ["%.3f" % t for t in ts], "median", round(R["ms_median"], 3), "build s", round(R["build_s"], 1))
    except Exception as e:  # noqa: BLE001
        import traceback

        R["error"] = repr(e)[:800]
        say(name, "FAILED", repr(e)[:600])
        traceback.print_exc()
    save()
    xm = consts = carry = run_j = None
    gc.collect()
V = RES["variants"]
base = [r["qpos_frac_gt_1e-4"][-1] for n, r in V.items() if "_mjx" in n and "qpos_frac_gt_1e-4" in r]
lim = 3.0 * (max(base) if base else 0.0) + 0.002
bad = [n for n, r in V.items() if "thin" in n and ("error" in r or not r.get("finite") or r["qpos_frac_gt_1e-4"][-1] > lim)]
RES["limit_share"], RES["failed"] = lim, bad
say("check_thin:", "FAIL " + str(bad) if bad else "PASS", "(limit for the share of worlds above 1e-4 after %d steps: %.4f)" % (a.K, lim))
save()
