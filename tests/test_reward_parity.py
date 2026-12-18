"""4-way parity test across all XMimic tracking reward paths (com6 §4):
mdp.reward, mdp.reward_soa, fast._reward_fk, fast._reward_soa_fk."""

from __future__ import annotations

import os
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from xmimic.config import Config
from xmimic.fast import FastXMimic
from xmimic.kin import Kinematics
from xmimic.mdp import MDP
from xmimic.motion import Motion
from xmimic.rot import quat_to_mat


def _rand_rot(rng, shape):
    q = rng.normal(size=shape + (4,)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return quat_to_mat(jnp.asarray(q))


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    xml_path = os.path.join(root, "assets", "g1", "scene.xml")
    if not os.path.exists(xml_path):
        print("SKIP: assets/g1/scene.xml not present locally")
        return
    from xmimic.model import load_model
    mjm, meta = load_model()
    kin = Kinematics(meta)
    J = len(meta["joint_names"])
    T_b = len(kin.tracked_idx)
    rng = np.random.default_rng(0)
    B, N = 32, 8

    # Synthetic Motion with valid FK body poses
    rp = jnp.asarray(rng.uniform(-1.0, 1.0, (N, 3)).astype(np.float32))
    rR = _rand_rot(rng, (N,))
    rv = jnp.asarray(rng.normal(0.0, 0.5, (N, 3)).astype(np.float32))
    rw = jnp.asarray(rng.normal(0.0, 0.5, (N, 3)).astype(np.float32))
    rq = jnp.asarray(rng.normal(0.0, 0.3, (N, J)).astype(np.float32))
    rqd = jnp.asarray(rng.normal(0.0, 0.5, (N, J)).astype(np.float32))
    bp_r, bR_r, bv_r, bw_r = kin.forward(rp, rR, rv, rw, rq, rqd)
    z1 = jnp.zeros((N,), jnp.int32)
    mo = Motion(
        root_p=rp, root_R=rR, root_v=rv, root_w=rw, q=rq, qd=rqd,
        body_p=bp_r, body_R=bR_r, body_v=bv_r, body_w=bw_r,
        root_v_local=rv, root_w_local=rw,
        clip_id=z1, clip_start=jnp.zeros((1,), jnp.int32), clip_end=jnp.asarray([N - 1], jnp.int32),
        bin_clip=jnp.zeros((1,), jnp.int32), bin_start=jnp.zeros((1,), jnp.int32),
        frame_bin=z1, ref_contact=jnp.asarray(rng.integers(0, 2, (N, 2)).astype(np.float32)),
        names=("syn",), num_frames=N, num_bins=1, num_joints=J,
    )

    default_q = np.asarray(meta["default_joint_pos"], np.float32)
    feet = [0, 1]
    xi_dim = 1 + J + 3
    mdp = MDP(kin, default_q, feet, xi_dim, obs_mode="default")

    stub = types.SimpleNamespace(
        cfg=Config(track_dense=0.0, w_q_track=0.0, w_action_jerk=0.0, w_qacc=0.0, w_torque_lim=0.0, w_self_col=0.0),
        mdp=mdp, kin=kin, self_col=None,
        sim=types.SimpleNamespace(kp=jnp.ones(J), kd=jnp.ones(J), default_q=default_q, alpha=jnp.ones(J), effort=jnp.ones(J) * 50.0),
    )
    stub._feet = FastXMimic._feet.__get__(stub, FastXMimic)

    p = jnp.asarray(rng.uniform(-1.0, 1.0, (B, 3)).astype(np.float32))
    R = _rand_rot(rng, (B,))
    v = jnp.asarray(rng.normal(0.0, 0.5, (B, 3)).astype(np.float32))
    w = jnp.asarray(rng.normal(0.0, 0.5, (B, 3)).astype(np.float32))
    q = jnp.asarray(rng.normal(0.0, 0.4, (B, J)).astype(np.float32))
    qd = jnp.asarray(rng.normal(0.0, 0.5, (B, J)).astype(np.float32))
    S = (p, R, v, w, q, qd)
    f = jnp.asarray(rng.integers(0, N, (B,)), jnp.int32)
    a = jnp.asarray(rng.normal(0.0, 0.5, (B, J)).astype(np.float32))
    ap = jnp.asarray(rng.normal(0.0, 0.5, (B, J)).astype(np.float32))

    # 1. w_contact = 0: all 4 paths must match
    r_mdp = mdp.reward(mo, S, f, a, ap, w_contact=0.0)
    r_soa = mdp.reward_soa(mo, S, f, a, ap)
    fk = kin.forward(p, R, v, w, q, qd)
    r_fk, _ = FastXMimic._reward_fk(stub, mo, S, f, a, ap, fk, w_contact=0.0)
    r_soafk, _, _ = FastXMimic._reward_soa_fk(stub, mo, S, f, a, ap, w_contact=0.0)

    e_soa = float(jnp.max(jnp.abs(r_mdp - r_soa)))
    e_fk = float(jnp.max(jnp.abs(r_mdp - r_fk)))
    e_soafk = float(jnp.max(jnp.abs(r_mdp - r_soafk)))
    assert max(e_soa, e_fk, e_soafk) < 1e-5, f"w_contact=0 mismatch: soa={e_soa}, fk={e_fk}, soafk={e_soafk}"

    # 2. w_contact = 0.25 + track_dense = 0.4 + w_q_track = 0.3: _reward_fk vs _reward_soa_fk
    stub.cfg.track_dense = 0.4
    stub.cfg.w_q_track = 0.3
    r_fk2, _ = FastXMimic._reward_fk(stub, mo, S, f, a, ap, fk, w_contact=0.25, td_scale=0.7)
    r_soafk2, _, _ = FastXMimic._reward_soa_fk(stub, mo, S, f, a, ap, w_contact=0.25, td_scale=0.7)
    e_shaped = float(jnp.max(jnp.abs(r_fk2 - r_soafk2)))
    assert e_shaped < 1e-5, f"shaped mismatch: {e_shaped}"

    # 3. Verify _reward_soa_fk guard rejects tilt mode
    stub.mdp = MDP(kin, default_q, feet, xi_dim, obs_mode="tilt")
    try:
        FastXMimic._reward_soa_fk(stub, mo, S, f, a, ap, w_contact=0.0)
        raise AssertionError("_reward_soa_fk should reject tilt mode")
    except AssertionError as exc:
        assert "default obs_mode" in str(exc)

    print(f"REWARD_PARITY_4WAY_OK | soa={e_soa:.2e} fk={e_fk:.2e} soafk={e_soafk:.2e} shaped={e_shaped:.2e}")


if __name__ == "__main__":
    main()
