"""Train XMimic.

    python train.py                       # one GPU
    python train.py --layout AWLP         # four GPUs (layouts: 1GPU, FP1, FP, AL, ALP, AWL, AWLP)
    python train.py --form best1        # the fastest measured form on one GPU (best2, best3, best4: two to four GPUs, see FORMS and run_best.sh)

Every option of xmimic/config.py is a flag (--name value); the defaults are the published H100 configuration. Checkpoints,
train_log.csv and args.json go to --log_dir; evaluate them with python -m xmimic.evaluate <log_dir>.
"""

import os
import sys

# XLA's device description as a launch setting (native/xmdev.cpp). XMIMIC_XLA_DESC=<name> or a list
# "36=9001000,37=384" of CUDA device attributes (36 memory clock kHz, 37 memory bus bits, 13 clock kHz, 38 L2 bytes).
# XLA's fusion cost model reads these numbers. With the memory bandwidth of an L40S ("bw"), XLA fuses more aggressively
# on Hopper GPUs and every XLA program runs a few percent faster with bitwise identical numerics. Default off.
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


# Named v2 presets (--form NAME): sets the layout, environment variables, and CLI flags for a measured configuration.
# Any explicit CLI flag overrides the preset (whether placed before or after --form), and already-set env vars are kept.
# best1..best4 = fastest v2 configurations on 1 to 4 GPUs (NablaEngine physics, custom FFI kernels, mirror-tied policy,
# RMSNorm world model, updated reset/hold recipe, and multi-GPU layouts). mach1 / mach4 = machinery-only presets that
# keep the exact v1 algorithm on MuJoCo Warp. Multi-GPU forms require CUDA MPS (started automatically by run_best.sh).
# --nabla_defs SPLIT_POST_MINB=16 fits NablaEngine's Newton kernel to 16 worlds per SM (bitwise identical states).
_RECIPE = ("--physics nabla --probe_physics nabla --nabla_hull 1 --nabla_defer 0 --enc_hidden 1024,512,256 --wm_norm rms "
           "--wm_lr_mult 2 --critic_lr_mult 2 --pi_sym 1 --lr_decay_ret 5.0 --lr_decay_by 700 --lr_decay_len 200 "
           "--src_share 0.1 --src_cap 500 --fail_lead 6 --fail_decay 0.99 --def_share 0.8 --nabla_defs SPLIT_POST_MINB=16")
# Hold recipe for the fast v2 forms: 4 collection steps per update (--utd 0.25), short episodes with 25% long episodes
# (cap 125, --soft_k 2), fast failure decay (--fail_decay 0.99), short policy EMA (--pi_ema 0.99), tilted-reference
# world-model windows (--hard_slots 0.25), training-only root-rotation termination (--term_rot 1.5), and clipped/scaled
# imagined gradients (--pi_gclip 2 --pi_gam 1.02).
_HOLD4 = ("--utd 0.25 --soft_k 2 --max_episode_steps 125 --ep_long_share 0.25 --src_share 0 --fail_lead 1 --pi_ema 0.99 "
          "--hard_slots 0.25 --hard_pi_p 0 --term_rot 1.5 --pi_gclip 2 --pi_gam 1.02")
# goaltab: precomputed per-frame goal lookup table. ffiwm / ffiwmfit: fused CUDA FFI kernels for bf16(silu(rms_norm(u + b, g))) in imagination and world-model fit.
_LEARN = "XMIMIC_FAST_OPTS=ffistep,stacksum,cbsplit4,goaltab,ffiwm XMIMIC_XLA_DESC=bw"
_LEARN_FIT = "XMIMIC_FAST_OPTS=ffistep,stacksum,cbsplit4,goaltab,ffiwm,ffiwmfit XMIMIC_XLA_DESC=bw"
_COLLECT = "XMIMIC_RN_FUSE=1 XMIMIC_TAIL_LEAN=1 XMIMIC_KIN_SOA=1 XMIMIC_BIN_SAMPLER=icdf"  # lean collection step
_LAY = "XMIMIC_DISPATCH_THREADS=1 XMIMIC_PACK_MSGS=1 XMIMIC_STATS_RIDE=1 XMIMIC_FLAT_CONSTS=1 XMIMIC_ACTOR_HOLD=3 XMIMIC_STATS_HOST=1"
_MJW = "--probe_physics nabla --phys_call thin --phys_fuse 3 --phys_dense 0 --phys_cull 1"
FORMS = {
    # 1 GPU: hold recipe at 3.3 collection steps per update (--utd 0.3), with hard-frame windows following current failures.
    "best1": ("1GPU", "XMIMIC_LOG_BG=1 XMIMIC_LEAN_SIM=1 " + _COLLECT + " " + _LEARN, _RECIPE + " " + _HOLD4 + " --utd 0.3 --hard_follow 1.0"),
    # 4 GPUs (AWLL pair layout: actor+prober | WM | learner 1 | learner 2) with persistent address-stable gradient stages
    # (XMIMIC_PERSIST=1), look-ahead dispatch (XMIMIC_PAIR_AHEAD=1), 2048 MB arena, predicted-policy second gradient
    # (XMIMIC_PAIR_LWP=1: learner 2 evaluates at theta + (theta - theta_prev)), and fused WM-fit RMSNorm+SiLU kernel (ffiwmfit).
    "best4": ("AWLL", _LAY + " XMIMIC_PAIR=1 XMIMIC_PAIR_SERIAL=1 XMIMIC_CRIT_DEV=2,3 XMIMIC_ARENA_MB=2048 XMIMIC_TOUCH=1 "
              "XMIMIC_TOUCH_WM=1 XMIMIC_ROWS_BG=1 XMIMIC_LOG_BG=3 XMIMIC_LEAN_SIM=1 XMIMIC_PERSIST=1 XMIMIC_PAIR_AHEAD=1 XMIMIC_PAIR_LWP=1 " + _COLLECT + " " + _LEARN_FIT,
              _RECIPE + " --prober_gpu 0 " + _HOLD4),
    # 2 GPUs (AL layout): moves the last WM fit onto GPU 1 (XMIMIC_AL_WM_TAIL=1) to balance both GPUs, prober on GPU 0,
    # 5 collection steps per update (--utd 0.2), and rate ramp from iteration 500.
    "best2": ("AL", "XMIMIC_AL_WM_TAIL=1 XMIMIC_FLAT_CONSTS=1 XMIMIC_ACTOR_HOLD=3 XMIMIC_LOG_BG=1 XMIMIC_LEAN_SIM=1 XMIMIC_SYM_AT=grad "
              + _COLLECT + " " + _LEARN, _RECIPE + " --prober_gpu 0 " + _HOLD4 + " --utd 0.2 --lr_decay_by 500"),
    # 3 GPUs (AWL layout: actor+critic+prober | world model | policy): 7 WM fits per iteration with critic on GPU 0
    # (XMIMIC_CRIT_DEV=0), 3x WM/critic rates, policy grad clip 1, policy lr mult 6, and shorter EMA 0.98.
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
