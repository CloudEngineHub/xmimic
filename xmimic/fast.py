"""The fast learner: XMimic's world-model update, BPTT policy update and critic fit with fewer, larger GPU kernels on
the sequential paths. Same algorithm and hyperparameters as the reference (xmimic/algorithm.py); tests/test_fast_equiv.py
checks each piece against it on the CPU.

What changes, and how close it stays to the reference (exact = bitwise; fp32 = same math, another fp32 rounding order;
bf16 = bf16 roundings in other places, well inside the reference's own bf16 error):

Policy update
- start sampling   exact  draw 2B candidate starts, but gather states and histories only for the B kept ones.
- imagination      fp32   everything that does not depend on the imagined state is hoisted out of the 32-step recurrence:
                          the observation noise of all steps in one batched draw, reference rotations, the ref-skip term
                          of the policy, the goal of the last step. Each observation is normalized once when produced
                          (the reference renormalizes the 10-frame history every step), and the critic bootstrap reuses
                          the reward's forward kinematics.
- contact reward   exact  feet heights and slips by static slices (an index list is a gather, whose transpose scatters).
- decoder grads    bf16   weight and bias gradients of the policy decoder as one bf16 GEMM per layer over all H*B rows
                          after the backward recurrence, instead of per-step GEMMs inside it.
- Muon             bf16   Newton-Schulz of same-shape matrices as batched GEMMs.
- critic           fp32   inputs reuse the imagination's kinematics, are normalized and cast to bf16 once; the 5
                          permutations come from one batched sort; GAE and the 20 regression steps are unrolled.
- GEMM outputs     bf16   every learner GEMM returns bf16 (torch autocast's bf16 Linear), so JAX's own transpose runs all
                          backward GEMMs in bf16 instead of fp32 / TF32.
- no remat         exact  imagination activations are stored, not recomputed in the backward pass (more memory).
World model
- presampling      exact  the windows of all wm_batches updates are sampled and mirrored in one pass before the update
                          loop; target rotations and the error scale are computed once per iteration.
- weight grads     bf16   one bf16 GEMM per layer over the 8*B rows.
- rotations        fp32   an elementwise so3_log in the loss (no argmax, no scatter-add in the backward pass).
- LayerNorm        fp32   a hand-written backward pass (fast_nets.layer_norm).
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp

from . import buffer as rb
from . import fast_nets as fn
from . import nets, optim
from .algorithm import XMimic
from .mdp import BODY_ANGVEL_STD, BODY_LINVEL_STD, BODY_ORI_STD, BODY_POS_STD, CONTACT_Z, ROOT_ORI_STD, ROOT_POS_STD
from .mdp import W_ACTION_RATE, W_JOINT_LIMIT, flatten_state, invariant_features, unflatten_state
from .motion import CONTROL_DT
from .rot import mat_to_6d, mm3, mv3, rot_angle_sq, tr3, yaw_mat

BF16 = jnp.bfloat16
sg = jax.lax.stop_gradient

# TRACK NN generation 12 (MACH for --pi_sym 1 in the split and pair forms): XMIMIC_SYM_AT=grad projects the policy gradient onto the
# mirror-tied set at the end of policy_part (on every learner card) and not at the start of policy_apply. Same numbers up to
# fp32 summation order. Reason: with the projection inside the update stage the pair form lost 17 percent of its rate (H200,
# apply2 7.5 ms of host time against 1.3 ms). Default = apply (the behaviour of NN_05).
_SYM_AT_GRAD = os.environ.get("XMIMIC_SYM_AT", "apply") == "grad"


@jax.custom_vjp
def _gclip(carry, k):
    """TRACK OPT (ALGO): the identity. In the backward pass the cotangent of each rollout (row) of the imagined step carry is
    scaled down to at most k times the batch median of its norm, so a few diverging rollouts cannot set the policy gradient."""
    return carry


def _median(n):
    """jnp.median of a vector, bit by bit: the two middle values by rank counts (ties by index), NaN if any value is NaN. One
    pass over the (B, B) comparisons. jnp.median sorts, and XLA's sort is a chain of small kernels at every imagined step."""
    B = n.shape[0]
    i = jnp.arange(B)
    rank = ((n[None, :] < n[:, None]) | ((n[None, :] == n[:, None]) & (i[None, :] < i[:, None]))).sum(1)
    pick = lambda k: jnp.where(rank == k, n, 0.0).sum()  # noqa: E731
    return jnp.where(jnp.isnan(n).any(), jnp.nan, (pick((B - 1) // 2) + pick(B // 2)) * 0.5)


def _gclip_bwd(k, g):
    n = jnp.sqrt(sum(jnp.square(x.astype(jnp.float32)).reshape(x.shape[0], -1).sum(-1) for x in jax.tree.leaves(g)))
    s = jnp.minimum(1.0, k * _median(n) / (n + 1e-30))
    return jax.tree.map(lambda x: x * s.reshape((-1,) + (1,) * (x.ndim - 1)).astype(x.dtype), g), jnp.zeros_like(k)


_gclip.defvjp(lambda carry, k: (carry, k), _gclip_bwd)


def keyed_map(f, keys):
    """[f(k) for k in keys] stacked, as one vmapped computation (vmapped threefry draws are bitwise the per-key draws)."""
    return jax.vmap(f)(keys)


class FastXMimic(XMimic):
    # ------------------------------------------------------------------ helpers
    def _mlp(self, layers, x, act, **kw):
        return fn.mlp_apply(layers, x, act, **kw)

    def _wm_step(self, wm, wm_b, S, a, xi_n, taps=None, defer=False):
        """nets.wm_step; returns (S1, the bf16 inputs of the world-model layers)."""
        y, ins = self._mlp(wm["net"], nets.rn_apply(wm_b["in_norm"], nets.wm_inputs(S, a, xi_n)), nets.WM_ACT, taps=taps, defer=defer)
        return nets.wm_integrate(S, y * nets.rn_std(wm_b["out_norm"], 1e-4) + wm_b["out_norm"]["mean"], CONTROL_DT), ins

    def _critic_apply(self, params, x_n):
        """nets.critic_apply on inputs already normalized (and cast to bf16, which the first layer does anyway)."""
        return self._mlp(params["net"], x_n, nets.CRITIC_ACT)[0][..., 0]

    def _feet(self, x, comp):
        return jnp.stack([x[..., i, comp] for i in self.mdp.feet], -1)

    def _reward_fk(self, motion, S, f, a, a_prev, fk, w_contact):
        """mdp.reward from precomputed forward kinematics; also returns the anchored reference for the critic (exact)."""
        mdp = self.mdp
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = fk
        rp, rR, dR, ref_bp = mdp._anchored_ref(motion, p, R, f)
        ref_bR = mm3(dR[..., None, :, :], motion.body_R[f])
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((motion.body_v[f] - bv) ** 2).sum(-1).mean(-1)
        e_av = ((motion.body_w[f] - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        r_track = (jnp.exp(-e_pos / BODY_POS_STD**2) + jnp.exp(-e_ori / BODY_ORI_STD**2) + jnp.exp(-e_lv / BODY_LINVEL_STD**2)
                   + jnp.exp(-e_av / BODY_ANGVEL_STD**2) + 0.5 * jnp.exp(-e_rp / ROOT_POS_STD**2) + 0.5 * jnp.exp(-e_ro / ROOT_ORI_STD**2))  # fmt: skip
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (jax.nn.relu(q - mdp.soft_hi) + jax.nn.relu(mdp.soft_lo - q)).sum(-1)
        r = (r_track + W_ACTION_RATE * r_rate + W_JOINT_LIMIT * r_lim) * CONTROL_DT
        if w_contact > 0:
            fz, slip = self._feet(bp, 2), (self._feet(bv, 0) ** 2 + self._feet(bv, 1) ** 2)
            c_sim = jax.nn.sigmoid((CONTACT_Z - fz) / 0.005)
            c_ref = motion.ref_contact[f]
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * jnp.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        return r, (rp, rR, ref_bp)

    def _critic_features_fk(self, motion, S, f, xi_n, bp, anch):
        """mdp.critic_features with the forward kinematics and anchored reference given (exact)."""
        p, R, v, w, q, qd = S
        rp, rR, ref_bp = anch
        Ht = tr3(yaw_mat(R))
        e_body = mv3(Ht[..., None, :, :], ref_bp - bp).reshape(bp.shape[:-2] + (-1,))
        e_root = mv3(Ht, rp - p)
        rel = mat_to_6d(mm3(tr3(R), rR))
        return jnp.concatenate((invariant_features(S), motion.q[f] - q, e_body, e_root, rel, xi_n), -1)

    # ------------------------------------------------------------------ policy batch
    def _hard_mask(self):
        """TRACK-XSALGO (PRE): frames whose reference root is tilted (R22 below hard_r22) now or within the next hard_lead frames."""
        m = getattr(self, "_hard_np", None)
        if m is None:
            import numpy as np
            c = self.cfg
            low = np.asarray(self.motion.root_R)[:, 2, 2] < float(c.hard_r22)
            cs, n = np.cumsum(low.astype(np.int64)), len(low)
            end = np.asarray(self.motion.clip_end)[np.asarray(self.motion.clip_id)]  # the lead-in stays inside the frame's own clip
            m = (cs[np.minimum(np.arange(n) + int(c.hard_lead), end)] - cs + low) > 0
            self._hard_np = m
            print(f"XSALGO hard frames: {int(m.sum())} of {n} ({100 * m.mean():.2f} percent), R22 below {float(c.hard_r22)}, lead {int(c.hard_lead)}", flush=True)
        return jnp.asarray(m)

    def _follow_w(self, env):
        """TRACK-XSALGO generation 16 (--hard_follow): a weight per reset bin from the CURRENT failures. The reset rule's failure
        average bin_fail, spread over the 6 bins before the fall (as --fail_lead 6), divided by its largest value."""
        w = f = env["bin_fail"]
        for _ in range(6):
            w = jnp.zeros_like(w).at[self.sim.bin_prev].add(w)
            f = f + w
        return f / jnp.maximum(f.max(), 1e-9)

    def _hard_windows(self, buf, key, B, k, fw=None):
        """rb.sample_windows with Bh of the B windows drawn from 16 B candidates, windows that start on a hard frame first."""
        Bh = int(round(self.cfg.hard_slots * B))
        kt, ke, k1, k2, k3, k4 = jax.random.split(key, 6)
        N = buf["s"].shape[1]
        M = 16 * B
        t_h = rb._uniform_int(k1, buf["size"] - k + 1, M)
        e_h = jax.random.randint(k2, (M,), 0, N)
        f_h = buf["f"][rb._row(buf, t_h), e_h]
        hard = self._hard_mask()[f_h] & (jax.random.uniform(k3, (M,)) < self.cfg.hard_wm_p)
        if fw is not None:  # --hard_follow: windows that start in a bin where the policy fails NOW (over a tenth of the worst bin) count as hard too
            fb = self.motion.frame_bin[jnp.minimum(f_h, self.motion.num_frames - 1)]
            hard = hard | ((fw[fb] > 0.1) & (jax.random.uniform(jax.random.fold_in(k3, 1), (M,)) < self.cfg.hard_follow))
        ih = jnp.argsort((~hard).astype(jnp.int32), stable=True)[:Bh]
        perm = jax.random.permutation(k4, B)
        t0 = jnp.concatenate((t_h[ih], rb._uniform_int(kt, buf["size"] - k + 1, B - Bh)))[perm]
        env = jnp.concatenate((e_h[ih], jax.random.randint(ke, (B - Bh,), 0, N)))[perm]
        rows = rb._row(buf, t0[:, None] + jnp.arange(k))
        out = {name: buf[name][rows, env[:, None]] for name in ("s", "s1", "a", "a_prev", "xi", "cut")}
        d = out["cut"].astype(jnp.float32)
        out["mask"] = jnp.cumprod(jnp.concatenate((jnp.ones((B, 1)), 1 - d[:, :-1]), -1), -1)
        return out

    def sample_valid_starts(self, motion, buf, key, B):
        """rb.sample_starts(buf, key, 2B, hist) and the stable partition of the reference, but every field is gathered
        for the kept rows only (exact)."""
        H, hist = self.cfg.horizon, self.cfg.hist
        ka, ke = jax.random.split(key)
        N = buf["s"].shape[1]
        Bh = int(round(self.cfg.hard_slots * B))
        Bu = B - Bh
        age = rb._uniform_int(ka, buf["size"], 2 * Bu)
        env = jax.random.randint(ke, (2 * Bu,), 0, N)
        row = rb._row(buf, age)
        f = buf["f"][row, env]
        ok = f + H <= motion.clip_end[motion.clip_id[f]]
        idx = jnp.argsort((~ok).astype(jnp.int32), stable=True)[:Bu]
        age, env, row = age[idx], env[idx], row[idx]
        if Bh > 0:  # TRACK-XSALGO: Bh starts from 16 B candidates, hard frames first (each with chance hard_pi_p), then other valid ones
            k1, k2, k3, k4 = jax.random.split(jax.random.fold_in(key, 977), 4)
            M = 16 * B
            age_h = rb._uniform_int(k1, buf["size"], M)
            env_h = jax.random.randint(k2, (M,), 0, N)
            f_h = buf["f"][rb._row(buf, age_h), env_h]
            ok_h = f_h + H <= motion.clip_end[motion.clip_id[f_h]]
            hard = self._hard_mask()[f_h] & (jax.random.uniform(k3, (M,)) < self.cfg.hard_pi_p)
            ih = jnp.argsort(2 * (~ok_h).astype(jnp.int32) + (~hard).astype(jnp.int32), stable=True)[:Bh]
            perm = jax.random.permutation(k4, B)
            age = jnp.concatenate((age_h[ih], age))[perm]
            env = jnp.concatenate((env_h[ih], env))[perm]
            row = rb._row(buf, age)
        ep_step = buf["ep_step"][row, env]
        back = jnp.arange(hist - 1, -1, -1)
        back = jnp.minimum(back[None, :], ep_step[:, None])
        back = jnp.minimum(back, age[:, None])
        hrows = rb._row(buf, age[:, None] - back)
        henv = env[:, None]
        start = {k: buf[k][row, env] for k in ("s", "a_prev", "xi", "f")}
        hist_d = {k: buf[k][hrows, henv] for k in ("s", "a_prev", "xi", "f")}
        return start, hist_d

    # ------------------------------------------------------------------ imagination
    def _noise(self, keys, B):
        """mdp.add_noise's draws for every imagined step: one uniform(k, (B, D)) per step key, in one batch."""
        D = self.obs_dim
        u = keyed_map(lambda k: jax.random.uniform(k, (B, D)), keys)
        return (2 * u - 1) * self.mdp.obs_noise

    def imagine(self, pi, pi_b, wm, wm_b, critic, critic_b, motion, start, o_hist0, keys, taps=None, rows=None):
        """XMimic.imagine with the hoisting described in the module docstring. ``taps`` (zeros per decoder layer): defer
        the decoder's weight gradients (``policy_grads``). ``rows`` = (lo, hi, B_full): ``start`` and ``o_hist0`` are the
        rows lo:hi of a batch of B_full rollouts (a policy update split over GPUs); the observation noise is then the
        rows lo:hi of the full batch's draw, so every rollout sees the numbers it sees in the unsplit update."""
        c = self.cfg
        mdp, H, K, J, D = self.mdp, c.horizon, c.goal_frames, self.J, self.obs_dim
        defer = taps is not None
        S0, xi, f0, a_prev0 = unflatten_state(start["s"]), start["xi"], start["f"], start["a_prev"]
        B = f0.shape[0]
        xi_n = self.layout.normalize(xi)
        F_all = f0[None] + jnp.arange(H + 1, dtype=f0.dtype)[:, None]  # frames f0 .. f0+H
        F, F1 = F_all[:H], F_all[1:]
        G_all = motion.goal(F_all, K)
        G, g_H = G_all[:H], G_all[H]
        Z = jnp.tanh(self._mlp(pi["enc"], nets.rn_apply(pi_b["goal_norm"], G), nets.PI_ACT)[0])  # nets.pi_encode
        off, q0, alpha = self.ref
        GR = (G[..., off : off + J] - q0) / alpha  # ref-skip term of pi_apply
        RR = motion.root_R[F1]  # reference root rotation in mdp.obs at frame f+1
        NZ = self._noise(keys, B) if rows is None else self._noise(keys, rows[2])[:, rows[0] : rows[1]]  # mdp.add_noise for every step
        dq0 = xi[..., 1 : 1 + J]
        hn0 = nets.rn_apply(pi_b["obs_norm"], o_hist0).reshape(B, -1)  # normalized history, oldest first
        on = pi_b["obs_norm"]

        def obs(S, a_prev, rr):  # mdp.obs (exact), reference rotation given
            p, R, v, w, q, qd = S
            Rt = tr3(R)
            return jnp.concatenate((q - mdp.default_q - dq0, qd, mv3(Rt, w), -R[..., 2, :], a_prev, mat_to_6d(mm3(Rt, rr))), -1)

        clip = (lambda carry: _gclip(carry, jnp.float32(c.pi_gclip))) if c.pi_gclip > 0 else (lambda carry: carry)  # TRACK OPT: pi_gclip

        def step(carry, x):
            S, hn, a_prev = carry
            z, gr, rr, nz, tp = x
            a, ins = self._mlp(pi["dec"], jnp.concatenate((z, hn), -1), nets.PI_ACT, taps=tp, defer=defer)
            a = a + gr
            S1, _ = self._wm_step(wm, wm_b, S, a, xi_n)
            o1 = obs(S1, a, rr) + nz
            hn1 = jnp.concatenate((hn[:, D:], nets.rn_apply(on, o1)), -1)
            return clip((S1, hn1, a)), (S1, a, a_prev, ins if defer else None)

        if c.imag_remat == "dots":
            step = jax.checkpoint(step, policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable)
        elif c.imag_remat == "full":
            step = jax.checkpoint(step)
        if fn.opt("ffistep"):  # the state glue of a step as one block on a packed state (fn.step_glue)
            NF = 13 + 2 * J
            im, isd = wm_b["in_norm"]["mean"], nets.rn_std(wm_b["in_norm"])
            Cst = fn.step_consts(nets.rn_std(wm_b["out_norm"], 1e-4), wm_b["out_norm"]["mean"], mdp.default_q, on["mean"], nets.rn_std(on), im, isd)
            tail_m, tail_s = im[NF:], isd[NF:]
            ft0 = (invariant_features(S0) - im[:NF]) / isd[:NF]
            RR9 = RR.reshape(H, B, 9)

            def step_k(carry, x):
                X, ft, hn, a_prev = carry
                z, gr, rr, nz, tp = x
                a, ins = self._mlp(pi["dec"], jnp.concatenate((z, hn), -1), nets.PI_ACT, taps=tp, defer=defer)
                a = a + gr
                xw = jnp.concatenate((ft, (jnp.concatenate((a, xi_n), -1) - tail_m) / tail_s), -1)  # rn_apply(in_norm, wm_inputs(S, a, xi_n))
                y, _ = self._mlp(wm["net"], xw, nets.WM_ACT, frozen=True)  # the policy gradient needs no world-model weight gradient
                X1, o1n, ft1 = fn.step_glue(X, y, a, rr, nz, dq0, Cst)
                return clip((X1, ft1, jnp.concatenate((hn[:, D:], o1n), -1), a)), (X1, a, a_prev, ins if defer else None)

            xs = (Z, GR, RR9, NZ, tuple(taps) if defer else None)
            carry0 = (fn.pack_state(S0), ft0, hn0, a_prev0)
            CB = fn.cbsplit()
            if CB and H % CB == 0:  # groups of CB steps with a graph barrier on the state after each group (fn.cbsplit)
                def group(carry, xg):
                    (X, ft, hn, ap), ys = jax.lax.scan(step_k, carry, xg, unroll=True)
                    return (fn.cb_barrier(X), ft, hn, ap), ys

                xs_g = jax.tree.map(lambda x: x.reshape((H // CB, CB) + x.shape[1:]), xs)
                (X_H, _, _, _), ys = jax.lax.scan(group, carry0, xs_g, unroll=True)
                X_all, A, Ap, dec_in = jax.tree.map(lambda y: y.reshape((H,) + y.shape[2:]), ys)
            else:
                (X_H, _, _, _), (X_all, A, Ap, dec_in) = jax.lax.scan(step_k, carry0, xs, unroll=True)
            S_H, S_all = fn.unpack_state(X_H), fn.unpack_state(X_all)
        else:
            xs = (Z, GR, RR, NZ, tuple(taps) if defer else None)
            (S_H, _, _), (S_all, A, Ap, dec_in) = jax.lax.scan(step, (S0, hn0, a_prev0), xs, unroll=True)
        flat = lambda x: x.reshape((-1,) + x.shape[2:])  # noqa: E731
        Sf = tuple(flat(x) for x in S_all)
        F1f = flat(F1)
        fk = self.kin.forward(*Sf)
        r, anch = self._reward_fk(motion, Sf, F1f, flat(A), flat(Ap), fk, c.contact_reward)
        r = r.reshape(H, -1)
        d = mdp.soft_termination(motion, Sf, F1f, rot=c.term_rot).reshape(H, -1)
        # critic bootstrap on S_H from the same kinematics (the reference runs a second forward kinematics on S_H)
        unf = lambda x: x.reshape((H, -1) + x.shape[1:])  # noqa: E731
        bp_all = unf(fk[0])
        anch_all = tuple(unf(x) for x in anch)
        f_H = F_all[H]
        feat_H = self._critic_features_fk(motion, S_H, f_H, xi_n, bp_all[-1], tuple(x[-1] for x in anch_all))
        v_boot = self._critic_apply(critic, nets.rn_apply(critic_b["norm"], jnp.concatenate((feat_H, g_H), -1)))
        alive = jnp.cumprod(1 - d, 0)
        c_t = jnp.concatenate((jnp.ones_like(alive[:1]), alive[:-1]), 0)
        disc = (c.pi_gam or c.gamma) ** jnp.arange(H, dtype=jnp.float32)[:, None]  # TRACK OPT: the actor's own reward discount
        Jr = (disc * c_t * r).sum(0) + c.gamma**H * alive[-1] * v_boot
        aux = {"S0": S0, "S_all": S_all, "F": F, "G": G, "g_H": g_H, "xi_n": xi_n, "r": r, "d": d, "c_t": c_t, "surv": alive[-1],
               "F_all": F_all, "G_all": G_all, "bp_all": sg(bp_all), "anch_all": jax.tree.map(sg, anch_all)}  # fmt: skip
        if defer:
            aux["dec_in"] = dec_in
        return -Jr.mean(), aux

    # ------------------------------------------------------------------ critic
    def critic_features(self, motion, aux):
        """The state part of the critic inputs of the H+1 states (start and imagined), from the imagination's kinematics:
        X = concat(features, goals of the frames aux["F_all"])."""
        H = self.cfg.horizon
        S0, S_all = tuple(sg(x) for x in aux["S0"]), tuple(sg(x) for x in aux["S_all"])
        xi_n = aux["xi_n"]
        feat0 = self.mdp.critic_features(motion, S0, aux["F"][0], xi_n)
        feat = self._critic_features_fk(motion, S_all, aux["F_all"][1:], jnp.broadcast_to(xi_n, (H,) + xi_n.shape),
                                        aux["bp_all"], aux["anch_all"])  # fmt: skip
        return jnp.concatenate((feat0[None], feat), 0)

    def critic_fit(self, carry, X, rews, dones, k_c, lr):
        """The critic phase on its inputs X (H+1, B, D) and the imagined rewards and soft terminations (H, B): normalizer
        update, GAE(lambda) targets, epochs x minibatches of regression. ``carry`` holds critic, critic_b and opt_v."""
        c, H = self.cfg, self.cfg.horizon
        critic_b = {"norm": nets.rn_update(carry["critic_b"]["norm"], X)}
        Xn = nets.rn_apply(critic_b["norm"], X).astype(BF16)  # what the first critic layer computes from every row
        V = self._critic_apply(carry["critic"], Xn)
        R, tg = V[-1], [None] * H
        for t in range(H - 1, -1, -1):  # the GAE recursion, unrolled (the same expression per step)
            R = rews[t] + c.gamma * (1 - dones[t]) * ((1 - c.lam) * V[t + 1] + c.lam * R)
            tg[t] = R
        targets = jnp.stack(tg)
        # minibatch rows are drawn from range(H*B): the first H*B rows of the flattened (H+1, B, D) inputs are X[:-1], so
        # gather from the whole array instead of materializing the X[:-1] slice
        Xf, Yf = Xn.reshape(-1, X.shape[-1]), targets.reshape(-1)
        n = Yf.shape[0]
        mb = n // c.critic_minibatches
        P = keyed_map(lambda k: jax.random.permutation(k, n), jax.random.split(k_c, c.critic_epochs))
        perms = P[:, : mb * c.critic_minibatches].reshape(c.critic_epochs * c.critic_minibatches, mb)

        def critic_step(vc, idx):
            params, opt = vc
            l, g = jax.value_and_grad(lambda p: ((self._critic_apply(p, Xf[idx]) - Yf[idx]) ** 2).mean())(params)
            g, _ = optim.clip_by_global_norm(g, 1.0)
            params, opt = optim.step(params, g, opt, self.critic_mask, lr)
            return (params, opt), l

        (critic, opt_v), v_losses = jax.lax.scan(critic_step, (carry["critic"], carry["opt_v"]), perms, unroll=True)
        return critic, critic_b, opt_v, v_losses

    # ------------------------------------------------------------------ policy update
    def policy_grads(self, carry, motion, start, o_hist0, keys, rows=None):
        """(loss, aux, d loss / d pi) of the imagination, with the decoder's weight gradients deferred: bf16 zero taps on
        the decoder pre-activations collect the cotangents, ``fn.deferred_grads`` turns them into dW and db."""
        H = self.cfg.horizon
        B = start["f"].shape[0]
        args = (carry["pi_b"], carry["wm"], carry["wm_b"], carry["critic"], carry["critic_b"], motion, start, o_hist0, keys)
        taps0 = tuple(jnp.zeros((H, B, layer["w"].shape[1]), BF16) for layer in carry["pi"]["dec"])
        (loss, aux), (g_pi, g_taps) = jax.value_and_grad(lambda p, t: self.imagine(p, *args, taps=t, rows=rows), argnums=(0, 1),
                                                         has_aux=True)(carry["pi"], taps0)  # fmt: skip
        dg = fn.deferred_grads(aux["dec_in"], g_taps)  # w and b; the other leaves of a layer (norm gains) keep autodiff's gradient
        if fn.opt("stacksum"):  # the stacks' column sums as a program output (fn.stack_stat)
            aux["dx"] = fn.stack_stat(aux["dec_in"])
        return loss, aux, {"enc": g_pi["enc"], "dec": [{**gl, "w": d["w"], "b": d["b"]} for gl, d in zip(g_pi["dec"], dg)]}

    # ------------------------------------------------------------------ policy update split over GPUs (TRACK LAYOUT)
    def policy_part(self, consts, carry, key, batch, lo, hi):
        """The gradient stage of policy_update for the rows lo:hi of ``batch`` (same ``key`` on every GPU): the gradient of
        the mean loss over these rows, its statistics, and the critic inputs of these rows. The rollouts of a batch are
        independent, so the mean of the parts' gradients over equal parts is the gradient of the unsplit update (fp32
        summation order aside). ``carry`` holds pi, pi_b, wm, wm_b, critic, critic_b."""
        motion, H = consts["motion"], self.cfg.horizon
        k_s, k_n, k_i, k_c = jax.random.split(key, 4)
        start, o_hist0 = batch
        B = start["f"].shape[0]
        part = lambda t: jax.tree.map(lambda x: x[lo:hi], t)  # noqa: E731
        loss, aux, grads = self.policy_grads(carry, motion, part(start), part(o_hist0), jax.random.split(k_i, H), rows=(lo, hi, B))
        if _SYM_AT_GRAD:  # TRACK NN generation 12: the mirror projection inside the gradient program of each learner card
            grads = self._symg("pi", grads)
        rews = sg(aux["r"])
        stats = {"pi": loss, "ir": ((aux["c_t"] * rews).sum(0) / H / 0.1).mean(), "surv": aux["surv"].mean()}
        if "dx" in aux:
            stats["dx"] = aux["dx"]
        crit = {"feat": self.critic_features(motion, aux), "F": aux["F_all"], "r": rews, "d": sg(aux["d"])}
        return grads, stats, crit, k_c

    def policy_apply(self, carry, grads, pi_lr):
        """The update stage of policy_update on the gradient of the whole batch: clips, MuonAdam step, weight average.
        ``carry`` holds pi, pi_b, opt_pi, avg, avg_n, nonfinite. -> (the updated entries, gradient norm)."""
        c = self.cfg
        if not _SYM_AT_GRAD:  # (the projection is linear: projected parts give the projected mean)
            grads = self._symg("pi", grads)
        grads, gn = optim.clip_by_global_norm(grads, 1.0)
        if c.pi_clip_value > 0:
            grads = jax.tree.map(lambda g: jnp.clip(g, -c.pi_clip_value, c.pi_clip_value), grads)
        finite = jnp.isfinite(gn)
        grads = jax.tree.map(lambda g: jnp.where(finite, g, 0.0), grads)
        pi, opt_pi = fn.optim_step(carry["pi"], grads, carry["opt_pi"], self.pi_mask, pi_lr, betas=(c.pi_beta1, 0.95), ok=finite, unit=c.pi_unit)
        avg = optim.ema(carry["avg"], (pi, carry["pi_b"]), c.pi_ema, carry["avg_n"] == 0)
        return {"pi": pi, "opt_pi": opt_pi, "avg": avg, "avg_n": carry["avg_n"] + 1,
                "nonfinite": carry["nonfinite"] + (~finite).astype(jnp.int32)}, gn  # fmt: skip

    def policy_update(self, consts, carry, key, lr, pi_lr, batch=None, critic_out=False):
        """XMimic.policy_update. ``critic_out``: skip the critic phase and return its inputs instead, for a critic that runs
        on another GPU (AWL / AWLP with critic_offload) -> (carry, stats, {feat, F, r, d, k, lr}), the critic inputs being
        X = concat(feat, motion.goal(F))."""
        c, motion, H = self.cfg, consts["motion"], self.cfg.horizon
        k_s, k_n, k_i, k_c = jax.random.split(key, 4)
        start, o_hist0 = batch if batch is not None else self.sample_policy_batch(consts, carry["buf"], k_s)
        keys = jax.random.split(k_i, H)
        # XMIMIC_PI_DELAY=1 (TRACK LAYOUT, label ALGO, a test): the gradient is taken at the policy BEFORE the last update
        # (opt_pi["pi_old"]) and applied to the current policy. This is the update rule of two policy learner cards that
        # work half a period apart (each gradient is one update old). Off: the published update.
        # XMIMIC_PI_DELAY=2 (generation 6): only every second update (odd update count) takes the old policy. This is the
        # rule of two learner cards with the learner state on card 1: card 1 takes its gradient at the newest policy and
        # updates, card 2 works side by side on the policy before that update.
        delay = "pi_old" in carry["opt_pi"]
        g_carry = carry
        if delay:
            pi_g = carry["opt_pi"]["pi_old"]
            if os.environ.get("XMIMIC_PI_DELAY", "0") == "2":
                odd = (carry["avg_n"] % 2) == 1
                pi_g = jax.tree.map(lambda o, n: jnp.where(odd, o, n), pi_g, carry["pi"])
            g_carry = {**carry, "pi": pi_g}
        loss, aux, grads = self.policy_grads(g_carry, motion, start, o_hist0, keys)
        grads = self._symg("pi", grads)
        grads, gn = optim.clip_by_global_norm(grads, 1.0)
        if c.pi_clip_value > 0:
            grads = jax.tree.map(lambda g: jnp.clip(g, -c.pi_clip_value, c.pi_clip_value), grads)
        finite = jnp.isfinite(gn)
        grads = jax.tree.map(lambda g: jnp.where(finite, g, 0.0), grads)
        opt_in = {k: v for k, v in carry["opt_pi"].items() if k != "pi_old"}
        pi, opt_pi = fn.optim_step(carry["pi"], grads, opt_in, self.pi_mask, pi_lr, betas=(c.pi_beta1, 0.95), ok=finite, unit=c.pi_unit)
        if delay:
            opt_pi = {**opt_pi, "pi_old": jax.tree.map(lambda x: x + 0, carry["pi"])}
        avg = optim.ema(carry["avg"], (pi, carry["pi_b"]), c.pi_ema, carry["avg_n"] == 0)
        rews = sg(aux["r"])
        stats = {"pi": loss, "ir": ((aux["c_t"] * rews).sum(0) / H / 0.1).mean(), "gn": gn, "surv": aux["surv"].mean()}
        if "dx" in aux:
            stats["dx"] = aux["dx"]
        new = {"pi": pi, "opt_pi": opt_pi, "avg": avg, "avg_n": carry["avg_n"] + 1, "nonfinite": carry["nonfinite"] + (~finite).astype(jnp.int32)}
        if critic_out and os.environ.get("XMIMIC_CRIT_FEAT_W", "0") in ("1", "2"):
            # TRACK LAYOUT generation 5 (MACH candidate): the critic features of the H+1 states are needed only by the critic
            # fit, which runs on the world-model card (critic_offload). Send the imagination's kinematics instead, and let
            # that card call critic_features (multi_gpu.crit_learner). The policy card is the period of AWL and AWLP.
            kin = {"S0": tuple(sg(x) for x in aux["S0"]), "S_all": tuple(sg(x) for x in aux["S_all"]), "F_all": aux["F_all"],
                   "xi_n": sg(aux["xi_n"]), "bp_all": aux["bp_all"], "anch_all": aux["anch_all"]}  # fmt: skip
            crit = {"aux": kin, "F": aux["F_all"], "r": rews, "d": sg(aux["d"]), "k": k_c, "lr": lr}
            if os.environ.get("XMIMIC_CRIT_FEAT_W", "0") == "2":  # CHECK MODE: the features of this card travel too, the
                crit["feat"] = self.critic_features(motion, aux)  # world-model card compares them with the ones it builds
            return {**carry, **new}, stats, crit
        if critic_out:
            feat = self.critic_features(motion, aux)
            if os.environ.get("XMIMIC_CRIT_FEAT_ZERO", "0") == "1":
                # TRACK LAYOUT generation 5, a SPEED CELL, NOT a training mode: the policy program sends zeros instead of the
                # critic features, so XLA drops their kernels. The rate against the normal run is the upper bound of what
                # "critic features built on the world-model card" can give (the policy card is the period of AWLP and AWL).
                feat = jnp.zeros(feat.shape, feat.dtype)
            crit = {"feat": feat, "F": aux["F_all"], "r": rews, "d": sg(aux["d"]), "k": k_c, "lr": lr}
            return {**carry, **new}, stats, crit
        X = jnp.concatenate((self.critic_features(motion, aux), aux["G_all"]), -1)
        critic, critic_b, opt_v, v_losses = self.critic_fit(carry, X, rews, sg(aux["d"]), k_c, lr)
        stats = {"pi": loss, "v": v_losses[-1], **{k: stats[k] for k in ("ir", "gn", "surv", "dx") if k in stats}}
        return {**carry, **new, "critic": critic, "critic_b": critic_b, "opt_v": opt_v}, stats

    # ------------------------------------------------------------------ world model
    def sample_wm_batch(self, buf, key, fw=None):
        """rb.sample_windows plus the mirroring of the reference wm_update (exact)."""
        c, mir, n = self.cfg, self.mirror, self.n_mirror
        w = self._hard_windows(buf, key, c.wm_batch, c.wm_window, fw) if c.hard_slots > 0 else rb.sample_windows(buf, key, c.wm_batch, c.wm_window)
        if n > 0:
            ms = lambda x: flatten_state(mir.state(unflatten_state(x)))  # noqa: E731
            for k_, f_ in (("s", ms), ("s1", ms), ("a", mir.joints), ("a_prev", mir.joints), ("xi", mir.xi)):
                w[k_] = jnp.concatenate((f_(w[k_][:n]), w[k_][n:]))
        return w

    def _wm_targets(self, w, wm_b):
        """The world-model loss inputs that do not depend on its parameters (start state, targets, frames, error scale)."""
        S0 = unflatten_state(w["s"][:, 0])
        T = unflatten_state(w["s1"])
        p, R, v, wv, q, qd = T
        return {"S0": S0, "xi_n": self.layout.normalize(w["xi"]), "T": T, "Rt": tr3(R), "Ht": tr3(yaw_mat(R)),
                "std": jnp.maximum(nets.rn_std(wm_b["inc_norm"], 1e-4), self.err_floor)}  # fmt: skip

    def wm_loss(self, wm, wm_b, w, pre, taps):
        """XMimic.wm_loss from precomputed targets, with bf16 taps for deferred weight gradients; also returns the stacked
        (window, B, in) bf16 inputs of every layer."""
        c = self.cfg
        S, xi_n = pre["S0"], pre["xi_n"]
        preds, ins_all = [], []
        if fn.opt("ffistep"):  # the state glue of a window step as the kernel pair of the imagined steps (fn.step_glue on the packed state)
            J, B, D = self.J, w["a"].shape[0], self.obs_dim
            NF = 13 + 2 * J
            im, isd = wm_b["in_norm"]["mean"], nets.rn_std(wm_b["in_norm"])
            Cst = fn.step_consts(nets.rn_std(wm_b["out_norm"], 1e-4), wm_b["out_norm"]["mean"], self.mdp.default_q, jnp.zeros((D,)), jnp.ones((D,)), im, isd)
            rr, nz, dq0 = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32).reshape(9), (B, 9)), jnp.zeros((B, D)), jnp.zeros((B, J))  # the unused observation part
            X, ft = fn.pack_state(S), (invariant_features(S) - im[:NF]) / isd[:NF]
            for j in range(c.wm_window):
                xw = jnp.concatenate((ft, (jnp.concatenate((w["a"][:, j], xi_n[:, j]), -1) - im[NF:]) / isd[NF:]), -1)  # rn_apply(in_norm, wm_inputs(S, a, xi_n))
                y, ins = self._mlp(wm["net"], xw, nets.WM_ACT, taps=[t[j] for t in taps], defer=True)
                X, _, ft = fn.step_glue(X, y, w["a"][:, j], rr, nz, dq0, Cst)
                preds.append(X)
                ins_all.append(ins)
            ph, Rh, vh, wh, qh, qdh = fn.unpack_state(jnp.stack(preds, 1))
        else:
            for j in range(c.wm_window):
                S, ins = self._wm_step(wm, wm_b, S, w["a"][:, j], xi_n[:, j], taps=[t[j] for t in taps], defer=True)
                preds.append(S)
                ins_all.append(ins)
            ph, Rh, vh, wh, qh, qdh = tuple(jnp.stack([P[i] for P in preds], 1) for i in range(6))
        p, R, v, wv, q, qd = pre["T"]
        Rt = pre["Rt"]
        err = jnp.concatenate((mv3(pre["Ht"], ph - p), fn.so3_log(mm3(Rt, Rh)), mv3(Rt, vh - v), mv3(Rt, wh - wv), qh - q, qdh - qd), -1)
        e = ((err / pre["std"]) ** 2).mean(-1)
        loss = (e * w["mask"]).sum() / w["s"].shape[0]
        return loss, (e[:, -1], [jnp.stack([ins[i] for ins in ins_all]) for i in range(len(ins_all[0]))])

    def wm_update_presampled(self, carry, w, pre, lr):
        """XMimic.wm_update on presampled windows ``w`` and their targets ``pre``, with deferred weight gradients."""
        c = self.cfg
        wm, wm_b = carry["wm"], carry["wm_b"]
        taps0 = [jnp.zeros((c.wm_window, w["s"].shape[0], layer["w"].shape[1]), BF16) for layer in wm["net"]]
        (loss, (e_last, ins)), (g, g_taps) = jax.value_and_grad(lambda p, t: self.wm_loss(p, wm_b, w, pre, t),
                                                                argnums=(0, 1), has_aux=True)(wm, taps0)  # fmt: skip
        dg = fn.deferred_grads(ins, g_taps)
        fb = fn.opt("ffiln")  # the LayerNorm block returns the bias gradient of its layer itself
        grads = {"net": [{**gl, "w": d["w"], "b": gl["b"] if fb and "ln_g" in gl else d["b"]} for gl, d in zip(g["net"], dg)]}
        grads = self._symg("wm", grads)
        grads, _ = optim.clip_by_global_norm(grads, 1.0)
        wm, opt = fn.optim_step(wm, grads, carry["opt_wm"], self.wm_mask, lr, betas=(0.9, 0.999), unit=c.wm_unit)
        m = w["mask"][:, -1]
        return {**carry, "wm": wm, "opt_wm": opt}, {"wm": loss / c.wm_window, "wm8": (e_last * m).sum() / jnp.maximum(m.sum(), 1)}

    def wm_updates(self, carry, k_w, lr):
        """The iteration's wm_batches world-model updates; all windows sampled up front (keys as in the reference)."""
        keys = jax.random.split(k_w, self.cfg.wm_batches)
        fw = self._follow_w(carry["env"]) if self.cfg.hard_follow > 0 and self.cfg.hard_slots > 0 and "env" in carry else None  # one-card form only
        W = keyed_map(lambda k: self.sample_wm_batch(carry["buf"], k, fw), keys)
        PRE = jax.vmap(lambda w: self._wm_targets(w, carry["wm_b"]))(W)
        return jax.lax.scan(lambda cr, wp: self.wm_update_presampled(cr, wp[0], wp[1], lr), carry, (W, PRE))
