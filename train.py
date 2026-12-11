"""Train XMimic.

    python train.py                       # one GPU
    python train.py --layout AWLP         # four GPUs (layouts: 1GPU, FP1, FP, AL, ALP, AWL, AWLP)
    python train.py --form best1        # the fastest measured form on one GPU (best2, best3, best4: two to four GPUs, see FORMS and run_best.sh)

Every option of xmimic/config.py is a flag (--name value); the defaults are the published H100 configuration. Checkpoints,
train_log.csv and args.json go to --log_dir; evaluate them with python -m xmimic.evaluate <log_dir>.
"""

import os
import sys

# XLA's device description as a launch setting (TRACK LEARNER, native/xmdev.cpp). XMIMIC_XLA_DESC=<name> or a list
# "36=9001000,37=384" of CUDA device attributes (36 memory clock kHz, 37 memory bus bits, 13 clock kHz, 38 L2 bytes).
# XLA's fusion cost model reads these numbers. With the memory rate of an L40S ("bw") XLA fuses more on Hopper cards and
# every XLA program is a few percent faster there, with bitwise the same numbers. Default off.
XLA_DESCS = {"bw": {36: 9001000, 37: 384}, "bwclk": {36: 9001000, 37: 384, 13: 2520000}}


def xla_description():
    """XMIMIC_XLA_DESC: start this process again with native/bin/libxmdev.so preloaded (its dlsym hook hands XLA the changed
    attributes), and give the description its own persistent cache folder (JAX's cache key does not know the description,
    and a program compiled under one description must not be loaded under another)."""
    name = os.environ.get("XMIMIC_XLA_DESC", "")
    if name in ("", "none", "0"):
        return
    attrs = XLA_DESCS.get(name) or {int(k): int(v) for k, v in (kv.split("=") for kv in name.split(","))}
    tag = "desc" + "_".join(f"{k}-{v}" for k, v in sorted(attrs.items()))
    lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "bin", "libxmdev.so")
    if not os.path.exists(lib):
        print(f"XMIMIC_XLA_DESC={name}: {lib} is missing (bash native/build_xmk.sh), the card's own description is used", flush=True)
        return
    cache = os.environ.get("JAX_COMPILATION_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "xmimic", "jax"))
    if not cache.rstrip("/").endswith(tag):
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cache.rstrip("/") + "_" + tag
    if lib in os.environ.get("LD_PRELOAD", "") and os.environ.get("XM_CUATTR_ON") == "1":
        return
    env = dict(os.environ, LD_PRELOAD=(lib + " " + os.environ.get("LD_PRELOAD", "")).strip(), XM_CUATTR_ON="1")
    env.update({f"XM_CUATTR_{k}": str(v) for k, v in attrs.items()})
    sys.stdout.flush()
    os.execve(sys.executable, list(sys.orig_argv), env)


# THE MEASURED BEST FORMS AS ONE WORD (TRACK INTEGRATE): python train.py --form best4 [more flags]. A form word sets the layout, the
# flags and the switches (environment words) of one form. Every other flag of the command line wins (also one in front of the word). Environment words that are set
# already stay. best1 to best4 = the fastest forms on one to four cards (changed method: NablaEngine physics, mirror-tied policy,
# deficit source, rates x2 with the ramp 700 to 900, and the hold recipe _HOLD4 at 3.3 collection steps per update on one card,
# five on two and three cards, four on four cards). mach1 / mach4 = the fastest forms that keep the published
# algorithm (machinery only). The four-card forms need CUDA MPS over the four cards (run_best.sh starts it).
# --nabla_defs SPLIT_POST_MINB=16 (TRACK PHYSICS): NablaEngine's Newton kernel fitted to 16 worlds per SM. Bitwise the same states,
# minus 6 percent of the physics call on H200 (1.82 -> 1.71 ms per control step of 4096 worlds), no change on L40S.
_RECIPE = ("--physics nabla --probe_physics nabla --nabla_hull 1 --nabla_defer 0 --enc_hidden 1024,512,256 --wm_norm rms "
           "--wm_lr_mult 2 --critic_lr_mult 2 --pi_sym 1 --lr_decay_ret 5.0 --lr_decay_by 700 --lr_decay_len 200 "
           "--src_share 0.1 --src_cap 500 --fail_lead 6 --fail_decay 0.99 --def_share 0.8 --nabla_defs SPLIT_POST_MINB=16")
# TRACK ENGINEXM: the hold recipe of the four-card pair form (held from iteration 700 in 13 of 16 seeds, without it 1125).
# Four collection steps per update (--utd 0.25: the hold follows the control steps per iteration). Short episodes with a quarter
# of long ones and a sharper low-return part of the resets (cap 125, --soft_k 2). No source worlds and the published fall lead
# (they do not help at four steps), but the fast fall statistic of _RECIPE stays (--fail_decay 0.99: the failure resets follow
# where the policy falls NOW, which removes the last failed clips at 700 and 800). The short weight average (--pi_ema 0.99).
# World-model windows from tilted reference frames (--hard_slots 0.25). The training-only rotation termination (--term_rot 1.5:
# without it jumps1_subject2 fails late). The two estimator moves of TRACK OPT (--pi_gclip 2 --pi_gam 1.02: +0.02 to 0.03 of
# return from iteration 700 on, the fall statistic costs 0.01).
_HOLD4 = ("--utd 0.25 --soft_k 2 --max_episode_steps 125 --ep_long_share 0.25 --src_share 0 --fail_lead 1 --pi_ema 0.99 "
          "--hard_slots 0.25 --hard_pi_p 0 --term_rot 1.5 --pi_gclip 2 --pi_gam 1.02")
# goaltab (TRACK LEARNER): every goal is one row of a table built at set-up. ffiwm (TRACK LEARNER): in the imagined steps the tail of every
# hidden world-model layer, bf16(silu(rms_norm(u + bias, gain))), is one own CUDA kernel each way (the forms with the RMS norm, not mach1 / mach4).
_LEARN = "XMIMIC_FAST_OPTS=ffistep,stacksum,cbsplit4,goaltab,ffiwm XMIMIC_XLA_DESC=bw"
_COLLECT = "XMIMIC_RN_FUSE=1 XMIMIC_TAIL_LEAN=1 XMIMIC_KIN_SOA=1 XMIMIC_BIN_SAMPLER=icdf"  # the lean collection step (TRACK PHYSICS)
_LAY = "XMIMIC_DISPATCH_THREADS=1 XMIMIC_PACK_MSGS=1 XMIMIC_STATS_RIDE=1 XMIMIC_FLAT_CONSTS=1 XMIMIC_ACTOR_HOLD=3 XMIMIC_STATS_HOST=1"
_MJW = "--probe_physics nabla --phys_call thin --phys_fuse 3 --phys_dense 0 --phys_cull 1"
FORMS = {
    # One card: the hold recipe at the 3.3 collection steps of the one-card form (the last flag wins). One H200 card: held after
    # 26 s in 7 of 7 seeds of two pods (iteration 600 or 700), the word without the recipe after 35 to 39 s (iteration 900).
    "best1": ("1GPU", "XMIMIC_LOG_BG=1 XMIMIC_LEAN_SIM=1 " + _COLLECT + " " + _LEARN, _RECIPE + " " + _HOLD4 + " --utd 0.3 --hard_follow 1.0"),  # TRACK-XSALGO: the model windows also follow the bins where the policy fails NOW (one-card form), which keeps the hold of iteration 600
    # TRACK LEARNER: the pair form with persistent gradient stages (XMIMIC_PERSIST=1), a pass that dispatches its next stage
    # while the second update still runs (XMIMIC_PAIR_AHEAD=1) and an arena of 2048 MB (the temporary block of a stage must not fit).
    # TRACK LAYOUT: learner 2 takes its gradient at a predicted policy, theta + (theta - theta_before) (XMIMIC_PAIR_LWP=1: the
    # second gradient of a pass is one update old without it).
    "best4": ("AWLL", _LAY + " XMIMIC_PAIR=1 XMIMIC_PAIR_SERIAL=1 XMIMIC_CRIT_DEV=2,3 XMIMIC_ARENA_MB=2048 XMIMIC_TOUCH=1 "
              "XMIMIC_TOUCH_WM=1 XMIMIC_ROWS_BG=1 XMIMIC_LOG_BG=3 XMIMIC_LEAN_SIM=1 XMIMIC_PERSIST=1 XMIMIC_PAIR_AHEAD=1 XMIMIC_PAIR_LWP=1 " + _COLLECT + " " + _LEARN,
              _RECIPE + " --prober_gpu 0 " + _HOLD4),
    # TRACK LAYOUT: two and three cards. best3 = layout AWL (actor + prober process | world model + critic | policy) with the
    # layout set. best2 = layout AL with the last world-model update of an iteration on the learner card (XMIMIC_AL_WM_TAIL=1:
    # actor + 4 world-model updates + prober process | 1 world-model update + policy + critic), which evens out the two cards.
    # Both: the prober process shares the actor card (--prober_gpu 0: NablaEngine leaves room there). Both carry the hold recipe
    # of best4 with FIVE collection steps and the rate ramp from 500 (the last flags win): the policy card bounds their period,
    # so the fifth step costs little rate, and the hold follows the control steps (H200: three cards 10.7 against 18.4 s,
    # two cards 15.0 against 22.3 s).
    "best2": ("AL", "XMIMIC_AL_WM_TAIL=1 XMIMIC_FLAT_CONSTS=1 XMIMIC_ACTOR_HOLD=3 XMIMIC_LOG_BG=1 XMIMIC_LEAN_SIM=1 XMIMIC_SYM_AT=grad "
              + _COLLECT + " " + _LEARN, _RECIPE + " --prober_gpu 0 " + _HOLD4 + " --utd 0.2 --lr_decay_by 500"),
    # TRACK LAYOUT, best3 alone (three cards have no stale gradient and the policy card is their wall): SEVEN world-model fits per iteration with
    # the critic fit on the actor card (XMIMIC_CRIT_DEV=0: the world-model card has room for two more fits then, the actor card for the fit beside
    # five lean steps), the model and critic rates x3, the policy gradient clip of 1, the policy rate multiplier 6 (published 4) before the ramp
    # and the shorter weight average 0.98 (the last flags win). The same rate, return 0.823 / 0.840 at 400 / 500 against 0.750 / 0.814.
    "best3": ("AWL", _LAY + " XMIMIC_LOG_BG=1 XMIMIC_LEAN_SIM=1 XMIMIC_SYM_AT=grad XMIMIC_CRIT_DEV=0 " + _COLLECT + " " + _LEARN,
              _RECIPE + " --prober_gpu 0 " + _HOLD4 + " --utd 0.2 --lr_decay_by 500 --wm_batches 7 --wm_lr_mult 3 --critic_lr_mult 3 --pi_gclip 1 --pi_lr_mult 6 --pi_ema 0.98"),
    "mach1": ("1GPU", _LEARN, _MJW),  # without XMIMIC_LOG_BG: on one card with MuJoCo Warp its thread races the first graph capture
    "mach4": ("AWLP", _LAY + " XMIMIC_PROBER_PROC=1 XMIMIC_LOG_BG=1 " + _LEARN, _MJW),
}


def form(argv):
    """--form NAME: set the switches of the form (unless set already) and put its layout and flags in front of the other flags."""
    if "--form" not in argv:
        return argv
    i = argv.index("--form")
    layout, env, flags = FORMS[argv[i + 1]]
    for kv in env.split():
        k, v = kv.split("=", 1)
        os.environ.setdefault(k, v)
    print(f"form {argv[i + 1]}: layout {layout} | " + " ".join(f"{kv.split('=')[0]}={os.environ[kv.split('=')[0]]}" for kv in env.split()) + f" | {flags}", flush=True)
    # --iterations 100000: the forms stop by --max_minutes (the default of 3500 iterations would end a fast form after a minute)
    return ["--layout", layout, "--iterations", "100000"] + flags.split() + argv[:i] + argv[i + 2:]


def runtime_defaults():
    """XLA and JAX settings, unless set already (they must be in place before JAX starts, and spawned prober processes
    inherit them): cuBLAS for every GEMM (Triton GEMM fusions are slower for these sizes on Hopper), 90 % of the GPU memory
    preallocated, and a persistent compilation cache (with XLA's autotuning cache) so that later runs load their programs
    instead of compiling them. Python tracebacks are left out of the compiled programs' metadata, which halves cache loads."""
    xla_description()
    flags = os.environ.get("XLA_FLAGS", "")
    if "xla_gpu_enable_triton_gemm" not in flags:
        os.environ["XLA_FLAGS"] = (flags + " --xla_gpu_enable_triton_gemm=false").strip()
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "xmimic", "jax"))
    os.environ.setdefault("JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS", "false")


def main(argv=None):
    argv = form(sys.argv[1:] if argv is None else list(argv))
    runtime_defaults()
    from xmimic.config import parse_args

    cfg = parse_args(argv)
    if cfg.layout == "1GPU":
        from xmimic import single_gpu

        single_gpu.run(cfg)
    else:
        from xmimic import multi_gpu

        multi_gpu.run(cfg)


if __name__ == "__main__":
    main()
