"""11-test harsh 500 Hz elliptic-contact MuJoCo sim2real stress suite for XMimic checkpoints.

Tests a checkpoint on full MuJoCo C physics at 500 Hz (dt=0.002, cone=ELLIPTIC, impratio=10,
iterations=100, ls_iterations=50, integrator=IMPLICITFAST) across latency (0-40 ms), friction (0.45-1.20),
mass (1.12x), PD gain mismatch (+-15%), +3 deg IMU bias + observation noise, and velocity pushes.
Automatically respects obs_mode (default vs tilt) and settled_starts from checkpoint metadata, and reports
survival, action smoothness (rms_da, rms_jerk), and peak passive geometry overlap (mm).

Usage:
    python tools/eval_sim2real.py path/to/ckpt.npz [--clip dance1_subject2] [--start_s 60.0] [--seconds 8.0] [--speed_limit 0]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from xmimic import nets
from xmimic.evaluate import load_ckpt
from xmimic.kin import Kinematics
from xmimic.mdp import MDP
from xmimic.model import load_model
from xmimic.motion import GOAL_Q_OFFSET, load_motion
from xmimic.rot import mat_to_quat, mv3, quat_to_mat
from xmimic.self_col import SelfCollision
from xmimic.sim import XiLayout, _motor_vmax

TESTS = [
    ("01_nominal_500hz_elliptic", dict(delay_ms=0, mu=0.8, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.0)),
    ("02_delay_10ms",             dict(delay_ms=10, mu=0.8, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.0)),
    ("03_delay_20ms",             dict(delay_ms=20, mu=0.8, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.0)),
    ("04_delay_40ms",             dict(delay_ms=40, mu=0.8, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.0)),
    ("05_low_mu_0.45",            dict(delay_ms=0, mu=0.45, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.0)),
    ("06_high_mu_1.20",           dict(delay_ms=0, mu=1.20, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.0)),
    ("07_mass_1.12x",             dict(delay_ms=0, mu=0.8, mass_s=1.12, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.0)),
    ("08_pd_plus_15pct",          dict(delay_ms=0, mu=0.8, mass_s=1.0, kp_s=1.15, kd_s=1.15, imu_deg=0.0, noise=False, push=0.0)),
    ("09_pd_minus_15pct",         dict(delay_ms=0, mu=0.8, mass_s=1.0, kp_s=0.85, kd_s=0.85, imu_deg=0.0, noise=False, push=0.0)),
    ("10_imu_3deg_plus_noise",    dict(delay_ms=0, mu=0.8, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=3.0, noise=True, push=0.0)),
    ("11_vel_push_0.5ms",         dict(delay_ms=0, mu=0.8, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.5)),
]


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def eval_ckpt(ckpt: str, clip: str = "dance1_subject2", start_s: float = 60.0, seconds: float = 8.0,
              motion_dir: str | None = None, speed_limit: int = 0) -> tuple[int, int]:
    params, bufs, meta_ck = load_ckpt(ckpt)
    a_cfg = meta_ck["args"]
    nets.configure(a_cfg)
    obs_mode = a_cfg.get("obs_mode", "default")
    settled_starts = bool(a_cfg.get("settled_starts", 0))
    m0, meta = load_model(trust_xml=bool(a_cfg.get("trust_xml", 0)))
    J = len(meta["joint_names"])
    kin = Kinematics(meta)
    # Build a CAD self-collision probe model (robot-robot mesh contacts enabled, non-adjacent tree dist >= 4)
    m_cad, _ = load_model(trust_xml=bool(a_cfg.get("trust_xml", 0)))
    for g in meta["robot_geom_ids"]:
        if m_cad.geom_contype[g] > 0 or m_cad.geom_conaffinity[g] > 0:
            m_cad.geom_contype[g] = 1
            m_cad.geom_conaffinity[g] = 1
            # This G1 model was compiled with the robot's collision type off.
            # Match the body-level broad-phase masks to the active geometry.
            owner = m_cad.geom_bodyid[g]
            m_cad.body_contype[owner] = 1
            m_cad.body_conaffinity[owner] = 1
    nb = m_cad.nbody
    bdist = np.full((nb, nb), 99, dtype=np.int32)
    for i in range(nb):
        bdist[i, i] = 0
        if m_cad.body_parentid[i] >= 0:
            p = int(m_cad.body_parentid[i])
            bdist[i, p] = bdist[p, i] = 1
    for k in range(nb):
        bdist = np.minimum(bdist, bdist[:, k : k + 1] + bdist[k : k + 1, :])
    d_cad = mujoco.MjData(m_cad)

    def cad_self_col_mm(qpos) -> float:
        d_cad.qpos[:] = qpos
        mujoco.mj_kinematics(m_cad, d_cad)
        mujoco.mj_collision(m_cad, d_cad)
        mx = 0.0
        for ci in range(d_cad.ncon):
            g1, g2 = int(d_cad.contact[ci].geom1), int(d_cad.contact[ci].geom2)
            if g1 == 0 or g2 == 0:
                continue
            if bdist[int(m_cad.geom_bodyid[g1]), int(m_cad.geom_bodyid[g2])] < 4:
                continue
            pen = -float(d_cad.contact[ci].dist) * 1000.0
            if pen > mx:
                mx = pen
        return mx

    # Positive control only for the bundled 29-joint G1. This pose is never
    # advanced by the simulator or used as an initial condition.
    if J == 29 and m_cad.nq == 36 and m_cad.njnt == 30:
        probe = m_cad.qpos0.copy()
        probe[2] = 1.0
        probe[7:] = np.random.default_rng(42).uniform(*m_cad.jnt_range[1:].T)
        overlap = cad_self_col_mm(probe)
        if not np.isfinite(overlap) or overlap < 1.0:
            raise RuntimeError("G1 self-collision probe failed its positive control")
        print(f"G1 positive-control overlap {overlap:.2f} mm")

    feet = [meta["tracked_bodies"].index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    mdir = motion_dir or a_cfg.get("motion_dir", "data/lafan1_g1")
    motion = load_motion(mdir, kin, feet)
    layout = XiLayout(meta)
    mdp = MDP(kin, meta["default_joint_pos"], feet, layout.dim, obs_mode=obs_mode)
    ref = (GOAL_Q_OFFSET, jnp.asarray(meta["default_joint_pos"], jnp.float32), jnp.asarray(meta["action_scale"], jnp.float32))
    qadr, dadr, act = np.asarray(meta["qpos_adr"]), np.asarray(meta["dof_adr"]), np.asarray(meta["actuator_of_joint"])
    fq, fd = meta["free_qpos_adr"], meta["free_dof_adr"]
    default_q, alpha = np.asarray(meta["default_joint_pos"], np.float64), np.asarray(meta["action_scale"], np.float64)
    kp0 = np.asarray(m0.actuator_gainprm[act, 0], np.float64)
    kd0 = np.asarray(-m0.actuator_biasprm[act, 2], np.float64)
    eff0 = np.asarray(m0.actuator_forcerange[act, 1], np.float64)
    vmax = np.asarray(meta["motor_vmax"], np.float64) if "motor_vmax" in meta else _motor_vmax(eff0).astype(np.float64)
    xi = jnp.zeros((1, layout.dim))

    @jax.jit
    def policy(hist, f):
        return nets.pi_apply(params, bufs, hist[None], motion.goal(f[None], a_cfg["goal_frames"]), ref)[0]

    @jax.jit
    def observe_and_check(qpos, qvel, a_prev, f, r_bias):
        R = quat_to_mat(qpos[None, fq + 3 : fq + 7])
        S = (qpos[None, fq : fq + 3], R, qvel[None, fd : fd + 3], mv3(R, qvel[None, fd + 3 : fd + 6]), qpos[None, qadr], qvel[None, dadr])
        R_obs = jnp.einsum("nij,jk->nik", R, r_bias)
        S_obs = (S[0], R_obs, S[2], mv3(R_obs, qvel[None, fd + 3 : fd + 6]), S[4], S[5])
        o = mdp.obs(motion, S_obs, a_prev[None], xi, f[None])[0]
        term = mdp.termination(motion, S, f[None])[0]
        return o, term

    c = motion.names.index(clip)
    cs, ce = int(motion.clip_start[c]), int(motion.clip_end[c])
    f_start = min(cs + int(round(start_s * 50)), ce - 1)
    p0, R0, v0, w0, q0, qd0 = (np.asarray(x[0], np.float64) for x in motion.ref_state(jnp.asarray([f_start])))

    print(f"\n=== XMIMIC 500Hz ELLIPTIC SIM2REAL SUITE: {os.path.basename(ckpt)} "
          f"(obs_mode={obs_mode}, settled={int(settled_starts)}, speed_lim={speed_limit}, {clip}@{start_s}s {seconds}s) ===")
    print('PASS means survival only. CAD overlap is measured separately at 500 Hz.')
    passed = 0
    for name, tc in TESTS:
        m, _ = load_model(trust_xml=bool(a_cfg.get("trust_xml", 0)))
        m.opt.timestep = 0.002
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        m.opt.impratio = 10.0
        m.opt.iterations = 100
        m.opt.ls_iterations = 50
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.geom_friction[np.asarray(meta["robot_geom_ids"]), 0] = tc["mu"]
        if len(meta.get("ground_geom_ids", [])) > 0:
            m.geom_friction[np.asarray(meta["ground_geom_ids"]), 0] = tc["mu"]
        m.body_mass[:] *= tc["mass_s"]
        m.body_inertia[:] *= tc["mass_s"]
        m.actuator_gainprm[:, 0] *= tc["kp_s"]
        m.actuator_biasprm[:, 1] *= tc["kp_s"]
        m.actuator_biasprm[:, 2] *= tc["kd_s"]
        d = mujoco.MjData(m)
        mujoco.mj_setConst(m, d)
        d.qpos[fq : fq + 3], d.qpos[fq + 3 : fq + 7], d.qpos[qadr] = p0, np.asarray(mat_to_quat(jnp.asarray(R0))), q0
        d.qvel[fd : fd + 3], d.qvel[fd + 3 : fd + 6], d.qvel[dadr] = v0, R0.T @ w0, qd0
        d.ctrl[act] = q0
        mujoco.mj_forward(m, d)

        r_bias = jnp.asarray(_rot_y(tc["imu_deg"]))
        rng = np.random.default_rng(0)
        delay_sub = int(round(tc["delay_ms"] / 2.0))
        q_buf = [q0.copy() for _ in range(delay_sub)]
        f = f_start
        a_init = (q0 - default_q) / alpha if settled_starts else np.zeros(J, np.float64)
        a_prev = jnp.asarray(a_init, jnp.float32)
        o, _ = observe_and_check(jnp.asarray(d.qpos, jnp.float32), jnp.asarray(d.qvel, jnp.float32), a_prev, jnp.int32(f), r_bias)
        hist = jnp.broadcast_to(o, (a_cfg["hist"], o.shape[-1]))
        alive, fail_t = True, -1
        steps = int(round(seconds * 50))
        acts, max_sc_mm = [], cad_self_col_mm(d.qpos)
        kp_cur, kd_cur = kp0 * tc["kp_s"], kd0 * tc["kd_s"]
        for t in range(steps):
            if t > 0:
                hist = jnp.concatenate((hist[1:], o[None]), 0)
            a_t = policy(hist, jnp.int32(f))
            a_np = np.asarray(a_t, np.float64)
            acts.append(a_np)
            tgt = default_q + alpha * a_np
            for sub in range(10):
                q_buf.append(tgt)
                q_cmd = q_buf.pop(0)
                if speed_limit:
                    q_now, qd_now = d.qpos[qadr], d.qvel[dadr]
                    tau = kp_cur * (q_cmd - q_now) - kd_cur * qd_now
                    vspan = 0.5 * vmax
                    lim_hi = eff0 * np.clip((vmax - qd_now) / vspan, 0.0, 1.0)
                    lim_lo = -eff0 * np.clip((vmax + qd_now) / vspan, 0.0, 1.0)
                    tau = np.clip(tau, lim_lo, lim_hi)
                    q_cmd = q_now + (tau + kd_cur * qd_now) / np.maximum(kp_cur, 1e-6)
                d.ctrl[act] = q_cmd
                if tc["push"] > 0 and t in (100, 250) and sub == 0:
                    d.qvel[fd : fd + 2] += [tc["push"], 0.3 * tc["push"]]
                mujoco.mj_step(m, d)
                if alive:
                    max_sc_mm = max(max_sc_mm, cad_self_col_mm(d.qpos))
            f = min(f + 1, ce - 1)
            a_prev = a_t
            o, term = observe_and_check(jnp.asarray(d.qpos, jnp.float32), jnp.asarray(d.qvel, jnp.float32), a_prev, jnp.int32(f), r_bias)
            if tc["noise"]:
                o = o + jnp.asarray(rng.uniform(-1, 1, size=o.shape) * mdp.obs_noise, jnp.float32)
            if bool(term) and alive:
                alive = False
                fail_t = t
        acts = np.asarray(acts)
        rms_da = float(np.sqrt(np.mean(np.diff(acts, axis=0) ** 2)))
        rms_dda = float(np.sqrt(np.mean(np.diff(acts, n=2, axis=0) ** 2)))
        passed += int(alive)
        print(f"  {name:26s}: {'PASS' if alive else f'FAIL@{fail_t / 50:.1f}s':10s} | "
              f"rms_da={rms_da:.3f} rms_jerk={rms_dda:.3f} cad_col={max_sc_mm:5.1f}mm")
    print(f"  TOTAL: {passed}/{len(TESTS)} PASS")
    return passed, len(TESTS)


def main():
    ap = argparse.ArgumentParser(description="11-test 500 Hz elliptic-contact MuJoCo sim2real stress suite for XMimic.")
    ap.add_argument("ckpt", help="Path to checkpoint .npz (or run directory; picks latest .npz)")
    ap.add_argument("--clip", default="dance1_subject2")
    ap.add_argument("--start_s", type=float, default=60.0)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--motion_dir", default=None)
    ap.add_argument("--speed_limit", type=int, default=0)
    args = ap.parse_args()
    p = Path(args.ckpt)
    if p.is_dir():
        cands = sorted(p.rglob("*.npz"))
        assert cands, f"no .npz checkpoints under {p}"
        p = cands[-1]
    passed, total = eval_ckpt(str(p), args.clip, args.start_s, args.seconds, args.motion_dir, args.speed_limit)
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
