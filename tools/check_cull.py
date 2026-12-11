"""Check of ``--phys_cull 1`` (xmimic/cull.py): the SAME set of contacts with a shorter narrow phase. Needs one CUDA card.
Run in the repository root, one variant per process on one saved state (the stock run writes the state):
    python tools/check_cull.py --out /tmp/chk --state /tmp/chk/state.npz --mode stock
    python tools/check_cull.py --out /tmp/chk --state /tmp/chk/state.npz --mode cull      (plane filter on the geom's box)
    python tools/check_cull.py --out /tmp/chk --state /tmp/chk/state.npz --mode hull      (and hull walks from a start table)
Each run prints the pairs and contacts per world by geom type, the time of the collision stage and of the whole substep
(CUDA graphs, direct MuJoCo Warp), and for cull and hull: "contact rows" (rows of world, geoms, distance and position that
exist in only one of the two sets, compared bitwise: both counts must be 0) and a rollout of S control steps against the
stock rollout (the stock run prints its own repeat spread: the stock solve is not bitwise repeatable).
--warm_steps 10 is a collection-like state, --warm_steps 60 (no resets) a state with fallen robots.
"""

import argparse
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
import warp as wp

sys.path.insert(0, os.getcwd())
import mujoco.mjx.third_party.mujoco_warp as mjw
from mujoco.mjx.third_party.mujoco_warp._src import collision_core, collision_driver

from xmimic import cull
from xmimic.config import Config
from xmimic.fast import FastXMimic

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--reps", type=int, default=4)
p.add_argument("--num_envs", type=int, default=4096)
p.add_argument("--K", type=int, default=10)
p.add_argument("--warm_steps", type=int, default=10)
p.add_argument("--S", type=int, default=8)
p.add_argument("--mode", default="stock")
p.add_argument("--state", required=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
RES = {"args": vars(a), "warp": wp.__version__}


def save():
    with open(os.path.join(a.out, "p11_%s.json" % a.mode), "w") as f:
        json.dump(RES, f, indent=1, default=float)


def say(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


N = a.num_envs
T = a.warm_steps + a.S + 2
cfg = Config(num_envs=N, buffer_steps=40, log_dir=a.out)
xm = FastXMimic(cfg, probes=False)
sim = xm.sim
if a.mode != "stock":
    cull.install()
STOCK = a.mode == "stock"
consts, carry = xm.init(jax.random.PRNGKey(0)) if STOCK else (None, None)
key = jax.random.PRNGKey(1)
_phys = sim.physics


def record(consts, carry):
    def body(cr, i):
        rec = {}

        def phys(mb, d, tgt):
            rec["t"] = tgt
            return _phys(mb, d, tgt)

        sim.physics = phys
        cr, _ = xm.collect_step(consts, cr, jax.random.fold_in(key, i))
        sim.physics = _phys
        return cr, rec["t"]

    return jax.lax.scan(body, carry, jnp.arange(T))


if STOCK:
  _, targets = jax.jit(record)(consts, carry)
  data0 = carry["env"]["data"]
  S0 = {"q": np.asarray(data0.qpos, np.float32), "v": np.asarray(data0.qvel, np.float32), "w": np.asarray(data0.qacc_warmstart, np.float32),
        "c": np.asarray(data0.ctrl, np.float32), "tgt": np.asarray(targets, np.float32),
        "fr": np.asarray(consts["model"].geom_friction, np.float32), "ip": np.asarray(consts["model"].body_ipos, np.float32)}  # fmt: skip
if not STOCK:
    S0 = dict(np.load(a.state))
act_np = np.asarray(sim.act, np.int32)
NCON = xm.meta["sim"]["nconmax"]
mjm = xm.mj_model
gtype = np.asarray(mjm.geom_type)
TN = {0: "plane", 2: "sphere", 3: "capsule", 5: "cylinder", 6: "box", 7: "mesh"}
say("recorded", S0["tgt"].shape, "geoms", int(mjm.ngeom), "meshes", int(mjm.nmesh), "mesh verts", int(mjm.nmeshvert))
dev = wp.get_device("cuda:0")


@wp.kernel
def write_ctrl(tgt: wp.array3d(dtype=float), idx: wp.array(dtype=int), act: wp.array(dtype=int), ctrl: wp.array2d(dtype=float)):
    w, j = wp.tid()
    ctrl[w, act[j]] = tgt[idx[0], w, j]


@wp.kernel
def inc(idx: wp.array(dtype=int)):
    idx[0] = idx[0] + 1


with wp.ScopedDevice(dev):
    m = mjw.put_model(mjm, batch_sizes={"geom_friction": N, "body_ipos": N})
    d = mjw.make_data(mjm, nworld=N, naconmax=N * NCON, njmax=cfg.njmax)
    wp.copy(m.geom_friction, wp.array(S0["fr"], dtype=wp.vec3))
    wp.copy(m.body_ipos, wp.array(S0["ip"], dtype=wp.vec3))
    tgt = wp.array(S0["tgt"], dtype=float)
    act = wp.array(act_np, dtype=int)
    idx = wp.zeros(1, dtype=int)
    for k, arr in (("q", d.qpos), ("v", d.qvel), ("w", d.qacc_warmstart), ("c", d.ctrl)):
        wp.copy(arr, wp.array(S0[k], dtype=float))

    def control_step():
        wp.launch(write_ctrl, dim=(N, mjm.nu), inputs=[tgt, idx, act], outputs=[d.ctrl])
        for _ in range(4):
            mjw.step(m, d)
        wp.launch(inc, dim=1, inputs=[idx])

    if a.mode == "hull":
        say("hull tables for", cull.install_hull(m), "meshes")
    if STOCK:
        for t in range(a.warm_steps):
            control_step()
        wp.synchronize()
        S0.update(q=d.qpos.numpy(), v=d.qvel.numpy(), w=d.qacc_warmstart.numpy(), c=d.ctrl.numpy(), time=d.time.numpy())
        np.savez(a.state, **S0)
    else:
        wp.copy(d.time, wp.array(S0["time"], dtype=float))
    mjw.forward(m, d)
    wp.synchronize()
    sq, sv, sw, st, sc = wp.clone(d.qpos), wp.clone(d.qvel), wp.clone(d.qacc_warmstart), wp.clone(d.time), wp.clone(d.ctrl)

    def restore():
        wp.copy(d.qpos, sq)
        wp.copy(d.qvel, sv)
        wp.copy(d.qacc_warmstart, sw)
        wp.copy(d.time, st)
        wp.copy(d.ctrl, sc)

    # ---- model facts: is every mesh vertex inside its geom's box, and what are the boxes of the small geoms
    aabb = m.geom_aabb.numpy()[0]  # (ngeom, 2, 3): centre, half size
    viol = 0.0
    for g in range(mjm.ngeom):
        if gtype[g] == 7:
            mid = mjm.geom_dataid[g]
            v = np.asarray(mjm.mesh_vert[mjm.mesh_vertadr[mid]:mjm.mesh_vertadr[mid] + mjm.mesh_vertnum[mid]])
            viol = max(viol, float(np.max(np.abs(v - aabb[g, 0]) - aabb[g, 1])))
    RES["mesh_vert_outside_box_max"] = viol
    RES["hull_verts"] = [int(mjm.mesh_graph[mjm.mesh_graphadr[i]]) if mjm.mesh_graphadr[i] >= 0 else -1 for i in range(mjm.nmesh)]
    say("largest distance of a mesh vertex outside its geom box: %.2e (must be <= 0 up to rounding)" % viol)
    say("hull vertices per mesh:", RES["hull_verts"], "all vertices per mesh:", [int(x) for x in mjm.mesh_vertnum])

    def anatomy(tag):
        restore()
        mjw.forward(m, d)
        ctx = collision_core.create_collision_context(d.naconmax)
        d.ncollision.zero_()
        d.nacon.zero_()
        collision_driver.nxn_broadphase(m, d, ctx, None)
        collision_driver._narrowphase(m, d, ctx)
        wp.synchronize()
        nc, na = int(d.ncollision.numpy()[0]), int(d.nacon.numpy()[0])
        pr = ctx.collision_pair.numpy()[:nc]
        other = np.where(gtype[pr[:, 0]] == 0, pr[:, 1], pr[:, 0])
        cg = d.contact.geom.numpy()[:na]
        cother = np.where(gtype[cg[:, 0]] == 0, cg[:, 1], cg[:, 0])
        r = {"pairs_per_world": nc / N, "contacts_per_world": na / N,
             "pairs_by_type": {TN.get(int(t), str(t)): float(np.sum(gtype[other] == t)) / N for t in np.unique(gtype[other])},
             "contacts_by_type": {TN.get(int(t), str(t)): float(np.sum(gtype[cother] == t)) / N for t in np.unique(gtype[cother])},
             "nefc_mean": float(d.nefc.numpy().mean()), "nefc_max": int(d.nefc.numpy().max())}  # fmt: skip
        mesh_pairs_world = np.bincount(ctx.collision_worldid.numpy()[:nc][gtype[other] == 7], minlength=N)
        r["worlds_with_a_mesh_pair"] = float(np.mean(mesh_pairs_world > 0))
        RES.setdefault("anatomy", {})[tag] = r
        say("anatomy", tag, json.dumps(r))
        rec = np.concatenate([d.contact.worldid.numpy()[:na, None].astype(np.float64), cg.astype(np.float64),
                              d.contact.dist.numpy()[:na, None].astype(np.float64), d.contact.pos.numpy()[:na].astype(np.float64)], axis=1)  # fmt: skip
        return rec[np.lexsort(rec.T[::-1])]

    def bp_only():
        ctx = collision_core.create_collision_context(d.naconmax)
        d.ncollision.zero_()
        collision_driver.nxn_broadphase(m, d, ctx, None)

    def full_step():
        restore()
        mjw.step(m, d)

    def timing(tag):
        out = {}
        for name, fn in (("collision", lambda: collision_driver.collision(m, d)), ("broadphase", bp_only), ("step_with_restore", full_step),
                         ("restore_only", restore)):  # fmt: skip
            restore()
            mjw.forward(m, d)
            with wp.ScopedCapture() as cap:
                for _ in range(a.K):
                    fn()
            wp.synchronize()
            ts = []
            for _ in range(a.reps + 1):
                t = time.perf_counter()
                for _ in range(20):
                    wp.capture_launch(cap.graph)
                wp.synchronize()
                ts.append(1e3 * (time.perf_counter() - t) / (20 * a.K))
            out[name] = min(ts[1:])
            say("%-8s %-20s %.4f ms per call (%s)" % (tag, name, min(ts[1:]), ", ".join("%.4f" % x for x in ts[1:])))
        RES.setdefault("ms", {})[tag] = out
        save()

    def rollout():
        restore()
        idx.fill_(a.warm_steps)
        for _ in range(a.S):
            control_step()
        wp.synchronize()
        return d.qpos.numpy().copy(), d.qvel.numpy().copy(), d.nefc.numpy().copy()

    def cmp(tag, x, y):
        dq = np.max(np.abs(x[0] - y[0]), axis=1)
        dv = np.max(np.abs(x[1] - y[1]), axis=1)
        r = {"qpos_share_above_1e-4": float(np.mean(dq > 1e-4)), "qpos_max": float(dq.max()), "qpos_p99": float(np.percentile(dq, 99)),
             "qvel_share_above_1e-2": float(np.mean(dv > 1e-2)), "qvel_p99": float(np.percentile(dv, 99)),
             "nefc_equal_share": float(np.mean(x[2] == y[2]))}  # fmt: skip
        RES.setdefault("rollout", {})[tag] = r
        say("rollout", tag, json.dumps(r))

    # ------------------------------------------------------------------ this mode
    base = os.path.splitext(a.state)[0]
    con = anatomy(a.mode)
    timing(a.mode)
    r_a = rollout()
    if STOCK:
        con2 = anatomy("stock_again")
        RES["contact_set_stock_repeat_equal"] = bool(con.shape == con2.shape and np.array_equal(con, con2))
        r_b = rollout()
        cmp("stock_vs_stock", r_a, r_b)
        np.savez(base + "_stockres.npz", con=con, q=r_a[0], v=r_a[1], nefc=r_a[2])
    else:
        ref = np.load(base + "_stockres.npz")
        sa, sb = set(map(bytes, ref["con"])), set(map(bytes, con))
        RES["contact_rows"] = {"stock": len(sa), a.mode: len(sb), "only_in_stock": len(sa - sb), "only_in_" + a.mode: len(sb - sa)}
        say("contact rows", json.dumps(RES["contact_rows"]))
        cmp("stock_vs_" + a.mode, (ref["q"], ref["v"], ref["nefc"]), r_a)
save()
say("P11 done", a.mode)
