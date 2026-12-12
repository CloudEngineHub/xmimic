# XMimic

**Whole-body motion tracking for the Unitree G1, trained in 8.4 seconds.** XMimic v2 builds on the JAX + MuJoCo Warp
release (`v1` tag, `52 s` on 4 H100s) with faster training physics (NablaEngine), custom XLA FFI CUDA kernels, a
mirror-tied policy, an updated reset/hold recipe, and a two-learner 4-GPU pipeline. On four H100s it reaches BlinkMimic's
target in **8.4 seconds** (`6.2×` faster than published v1, `7.3×` faster than matched v1 on the same H100 SXM node, and
`22.8×` faster than BlinkMimic on one GPU); on a single H100 it reaches the target in **26.4 seconds** (`5.6×` faster than
published v1, `7.3×` faster than BlinkMimic). Same task, same 40 LAFAN1 clips, same untouched MuJoCo Warp evaluator.

Paper (v1): [XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute](https://arxiv.org/pdf/2611.20452)
(Nico Bohlinger, Jan Peters, 2026), which presents XMimic together with [XSoma](https://github.com/nico-bohlinger/xsoma), the
same recipe for locomotion on rough terrain. Please [cite it](#citation) if you use XMimic. For the original v1 release
(exact BlinkMimic algorithm match), see tag `v1` or run `python train.py` without `--form`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/time_to_target_dark.png">
  <img alt="Time to target on H100: BlinkMimic, InstantTrack v1.3, XMimic v1, and XMimic v2 on 1 to 4 GPUs" src="figures/time_to_target.png">
</picture>

## What XMimic is

[BlinkMimic](https://github.com/fuyichen0725/blinkmimic) trains one policy that tracks all 40 LAFAN1 motion clips on a
simulated Unitree G1. It follows SuperMimic: learn a world model of the robot, then improve the policy by backpropagating
through rollouts imagined in that model.

XMimic v1 reimplemented BlinkMimic's exact algorithm (`PRESET[main]`, commit `d264658`) in compiled JAX across 1–4 GPUs.
**XMimic v2** keeps the exact same task and untouched MuJoCo Warp evaluator, and adds both systems and method improvements
behind `--form best1`..`best4`:

- **NablaEngine training physics** (`--physics nabla --probe_physics nabla`) replaces MuJoCo Warp during training rollouts
  and probe sweeps (evaluation stays in MuJoCo Warp);
- **Custom XLA FFI CUDA kernels** fuse the imagined-step kinematics/integration tail (`ffistep`) and RMSNorm+SiLU layers
  in both imagination (`ffiwm`) and the world-model fit (`ffiwmfit` in `best4`), paired with Hopper XLA fusion tuning
  (`XMIMIC_XLA_DESC=bw`);
- **Mirror-tied policy & hold recipe** (`--pi_sym 1`, smaller `1024,512,256` encoder, RMSNorm world model, 2× WM/critic LRs
  with ramp decay, shorter episodes with fast failure decay and hard-frame WM windows);
- **Two-learner 4-GPU pipeline (`AWLL`)** with persistent address-stable gradient stages (`XMIMIC_PERSIST=1`), look-ahead
  dispatch, and predicted-policy second gradients (`XMIMIC_PAIR_LWP=1`).

<p align="center"><img src="figures/xmimic.gif" width="720" alt="XMimic: fast motion-tracking training on the Unitree G1"></p>
<p align="center"><sub>The G1 driven by an XMimic policy replayed in MuJoCo on a CPU.</sub></p>

## Results

Time to BlinkMimic's target on H100 GPUs. Every 100th checkpoint is evaluated on all 40 clips × 4 replicas in the untouched
MuJoCo Warp evaluator (`v1`).

| method | GPUs | runs | it/s | first ≥ 0.82 (s) | held ×3 (s) | speedup | GPU-min to target |
|---|---|---|---|---|---|---|---|
| BlinkMimic | 1 | 5 | 9.1 | 135.1 (116.4–150.7) | 191.4 (162.1–234.5) | 1.00× | 3.19 |
| InstantTrack v1.3 | 1 | 2 | 10.2 | 114.1 (108.8–119.5) | 198.8 (140.2–257.5) | 0.96× | 3.31 |
| XMimic v1, 1 GPU | 1 | 8 | 12.0 | 102.6 (92.3–118.7) | 147.9 (118.5–205.4) | 1.29× | 2.47 |
| XMimic v1, 4 GPUs | 4 | 4 | 38.8 | 42.1 (41.4–43.9) | 51.7 (46.4–57.0) | 3.70× | 3.45 |
| XMimic v2, 1 GPU | 1 | 8 | 23.5 | 24.0 (23.9–24.0) | 26.4 (23.9–39.5) | 7.25× | 0.44 |
| XMimic v2, 2 GPUs | 2 | 4 | 40.5 | 15.1 (14.4–16.8) | 19.7 (14.7–26.1) | 9.72× | 0.66 |
| XMimic v2, 3 GPUs | 3 | 4 | 55.7 | 7.5 (7.0–8.7) | 11.4 (8.7–13.3) | 16.7× | 0.57 |
| XMimic v2, 4 GPUs | 4 | 8 | 89.0 | 7.3 (6.8–7.9) | **8.4 (6.8–10.0)** | **22.8×** | 0.56 |

Times are means over runs (range in brackets), in seconds of training with compilation excluded (README clock).

- **The target** is BlinkMimic's: normalized evaluation return ≥ 0.82 with none of the 40 clips failing, held for three
  consecutive checkpoints ("held ×3"). "First ≥ 0.82" is the first checkpoint above 0.82, with failures allowed.
- **On one GPU**, XMimic v2 (`best1`) reaches the target in **26.4 s** (`7.25×` faster than BlinkMimic, `5.6×` faster than
  published v1) using only `0.44` GPU-minutes (more than `5×` less total GPU compute than v1).
- **On four GPUs**, XMimic v2 (`best4`) reaches the target in **8.4 s** (`6.8–10.0 s`, `22.8×` faster than BlinkMimic,
  `6.2×` faster than published v1 AWLP). Matched v1 controls re-run on the exact same H100 80 GB SXM hardware take `61.5 s`
  (`56.6–65.7 s`, 4 GPUs) and `174.8 s` (`141.2–211.4 s`, 1 GPU) — giving `7.3×` (4 GPUs) and `6.6×` (1 GPU) same-machine
  speedups over v1.
- **Higher 6.2-minute end quality.** Over the full 6.2-minute training budget, `best4` reaches `0.882` return within 1 minute
  (already above v1's 6.2-minute peak of `0.876`) and averages **`0.904`** in the last minute (peak `0.909`, `0.00` failed
  clips, `0` dips) vs `0.873` for matched v1 4-GPU. Even 1-GPU `best1` reaches **`0.893`** in the last minute (peak `0.898`,
  `0.00` failed clips) — `+0.020` higher than 4-GPU v1.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/learning_curves_dark.png">
  <img alt="Learning curves: evaluation return and failed clips against training time" src="figures/learning_curves.png">
</picture>

<details>
<summary><b>Every layout</b>: v1 and v2 from 1 to 4 GPUs</summary>

<br>

`--form best1`..`best4` select the v2 configurations; running `train.py` without `--form` runs the v1 layouts (`1GPU`,
`FP1`, `FP`, `AL`, `ALP`, `AWL`, `AWLP`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/time_to_target_all_dark.png">
  <img alt="Time to target of every layout (v1 and v2)" src="figures/time_to_target_all.png">
</picture>

| method | GPUs | runs | it/s | first ≥ 0.82 (s) | held ×3 (s) | speedup | GPU-min to target |
|---|---|---|---|---|---|---|---|
| BlinkMimic | 1 | 5 | 9.1 | 135.1 (116.4–150.7) | 191.4 (162.1–234.5) | 1.00× | 3.19 |
| InstantTrack v1.3 | 1 | 2 | 10.2 | 114.1 (108.8–119.5) | 198.8 (140.2–257.5) | 0.96× | 3.31 |
| XMimic v1, 1 GPU | 1 | 8 | 12.0 | 102.6 (92.3–118.7) | 147.9 (118.5–205.4) | 1.29× | 2.47 |
| v1, 1 GPU + probe process (FP1) | 1 | 4 | 11.8 | 109.9 (104.4–114.6) | 145.2 (115.6–182.6) | 1.32× | 2.42 |
| v1, 2 GPUs: trainer \| prober (FP) | 2 | 4 | 16.0 | 95.5 (94.9–96.1) | 126.2 (113.3–139.1) | 1.52× | 4.21 |
| v1, 2 GPUs: actor \| learner (AL) | 2 | 4 | 25.2 | 56.0 (50.3–61.9) | 83.6 (69.8–108.9) | 2.29× | 2.79 |
| v1, 3 GPUs: actor \| learner \| prober (ALP) | 3 | 2 | 25.8 | 54.1 (52.0–56.3) | 76.8 (60.1–93.4) | 2.49× | 3.84 |
| v1, 3 GPUs: actor \| world model \| policy (AWL) | 3 | 4 | 36.4 | 42.4 (40.3–43.3) | 65.7 (56.8–84.3) | 2.91× | 3.28 |
| v1, 4 GPUs: actor \| world model \| policy \| prober (AWLP) | 4 | 4 | 38.8 | 42.1 (41.4–43.9) | 51.7 (46.4–57.0) | 3.70× | 3.45 |
| v2, 1 GPU (best1) | 1 | 8 | 23.5 | 24.0 (23.9–24.0) | 26.4 (23.9–39.5) | 7.25× | 0.44 |
| v2, 2 GPUs: AL + WM tail (best2) | 2 | 4 | 40.5 | 15.1 (14.4–16.8) | 19.7 (14.7–26.1) | 9.72× | 0.66 |
| v2, 3 GPUs: AWL + 7 WM fits (best3) | 3 | 4 | 55.7 | 7.5 (7.0–8.7) | 11.4 (8.7–13.3) | 16.7× | 0.57 |
| v2, 4 GPUs: 2-learner pair AWLL (best4) | 4 | 8 | 89.0 | 7.3 (6.8–7.9) | **8.4 (6.8–10.0)** | **22.8×** | 0.56 |

</details>

<details>
<summary><b>How we measured</b></summary>

<br>

- **Hardware.** v2 runs and matched v1 controls (`xmimic_v1_*_h100`) ran on NVIDIA H100 80 GB SXM GPUs connected by NVLink
  on the same cluster. Published v1 and baseline files (H100 NVL) remain in `results/` for direct comparison.
- **Training budget & grid.** Checkpoints every 100 iterations (identical to BlinkMimic and v1). v2 speed cohorts run
  0.8–1.6 minutes (`best4`–`best1`), plus full 6.2-minute runs (`xmimic_v2_4gpu_long`, `xmimic_v2_1gpu_long`) for the
  6-minute learning curves and end-of-budget quality checks.
- **Evaluation.** BlinkMimic's protocol: each of the 40 clips is played once from frame 0 per replica (4 replicas), friction
  1.0, no randomization, no noise. Every v2 checkpoint is evaluated in the untouched `v1` MuJoCo Warp evaluator
  (`python -m xmimic.evaluate <run> --reps 4 --group 25`).
- **Training time.** XMimic compiles before its training clock starts (README clock). BlinkMimic and InstantTrack compile
  inside their training loop; that one-time cost is subtracted via [`tools/exclude_compile.py`](tools/exclude_compile.py).
- **Baselines.** BlinkMimic `d264658` (`PRESET[main]`) and InstantTrack v1.3 `9474e74`, unmodified.
- **Data.** Every number and figure is generated from [`results/`](results/) by [`tools/make_figures.py`](tools/make_figures.py).

</details>

## What changed in v2

1. **NablaEngine training physics (`xmimic/nabla_fast.py`, `xmimic/sim.py`).** Replaces MuJoCo Warp during collection and
   probe sweeps (`--physics nabla --probe_physics nabla --nabla_hull 1 --nabla_defer 0 --nabla_defs SPLIT_POST_MINB=16`),
   with cube-map start tables for plane-vs-mesh contact queries and SoA lean collection steps (`XMIMIC_RN_FUSE=1`,
   `XMIMIC_TAIL_LEAN=1`, `XMIMIC_KIN_SOA=1`, `XMIMIC_BIN_SAMPLER=icdf`). Evaluation always runs on MuJoCo Warp.
2. **Custom XLA FFI CUDA kernels (`native/xmk.cpp`, `native/xmdev.cpp`, `tools/gen_step_kernel.py`).** Compiles the
   imagined-step kinematics/integration glue (`ffistep`, ~2.1× faster per step on H100) and RMSNorm+SiLU forward/backward
   layers in imagination (`ffiwm`, ~1.23×) and world-model fit (`ffiwmfit`, +19.7% chain speedup on H100, enabled in `best4`)
   into custom CUDA kernels registered as XLA command buffers, combined with deferred weight-gradient stacking (`stacksum`),
   4-graph splitting (`cbsplit4`), frame-indexed goal tables (`goaltab`), and Hopper fusion tuning (`XMIMIC_XLA_DESC=bw`).
3. **Mirror-tied policy (`xmimic/sym.py`, `--pi_sym 1`).** Projects policy parameters and gradients onto the left-right
   mirror-equivariant subspace of the Unitree G1 so both body sides learn from every rollout.
4. **Network & hold recipe.** Smaller motion encoder (`1024,512,256`), RMSNorm world model (`--wm_norm rms`), 2× world-model
   and critic learning rates with early ramp decay, shorter episodes (`125` steps + 25% long, `--soft_k 2`), fast failure
   decay (`--fail_decay 0.99`), tilted-reference world-model windows (`--hard_slots 0.25`, `--hard_follow 1.0` on 1 GPU),
   training-only root-rotation termination (`--term_rot 1.5`), robust imagined gradient clipping (`--pi_gclip 2 --pi_gam 1.02`),
   and shorter policy EMA (`--pi_ema 0.99`).
5. **Multi-GPU layouts (`best2`–`best4`).**
   - `best4` (`AWLL`, 4 GPUs): `actor + prober | world model | policy learner 1 | policy learner 2` under CUDA MPS, with
     persistent address-stable gradient stages (`XMIMIC_PERSIST=1`), look-ahead dispatch (`XMIMIC_PAIR_AHEAD=1`), a
     predicted-policy second gradient (`XMIMIC_PAIR_LWP=1`), and the fused world-model fit kernel (`ffiwmfit`).
   - `best3` (`AWL`, 3 GPUs): `actor + critic + prober | world model (7 fits/iter) | policy`.
   - `best2` (`AL`, 2 GPUs): moves the final world-model fit onto GPU 1 (`XMIMIC_AL_WM_TAIL=1`) to balance both cards.
   - `mach1` / `mach4`: machinery-only presets that keep the exact v1 algorithm on MuJoCo Warp.

## How to run

Linux with NVIDIA GPUs and CUDA 12. Warp's PyPI wheel needs an NVIDIA driver ≥ 580; on driver 570 install
`warp_lang-1.19.0+cu12` from [NVIDIA Warp releases](https://github.com/NVIDIA/warp/releases).

**1. Evaluation & v1 baseline environment (Python 3.11):**

```bash
pip install -r requirements.txt
bash tools/download_data.sh        # 40 G1 LAFAN1 clips and G1 meshes, verified against tools/data_sha256.txt
```

**2. v2 fast training environment (Python 3.12 + NablaEngine 1.0.5 + nvcc 12.8):**

```bash
. tools/fast_env.sh                               # builds once under ~/.xm_fast and exports PY_TRAIN
bash run_best.sh best1 runs/b1_warm 0 0.5         # warm up compilation caches once
bash run_best.sh best1 runs/b1 0 1.6              # 1 GPU: train with v2, evaluate in MuJoCo Warp
bash run_best.sh best4 runs/b4_warm 0 0.5         # warm up 4-GPU pair layout
bash run_best.sh best4 runs/b4 0 0.8              # 4 GPUs (manages local CUDA MPS automatically)
bash run_best.sh best3 runs/b3 0 1.0              # 3 GPUs (best2: 2 GPUs)
```

`run_best.sh` builds `native/bin/libxmk.so` and `native/bin/libxmdev.so` automatically if missing, launches a local CUDA
MPS daemon in `$TMPDIR` for multi-GPU forms, trains in `$PY_TRAIN`, and evaluates every checkpoint in the pinned Python 3.11
MuJoCo Warp environment (`--reps 4 --group 25`). On GPUs with < 60 GB VRAM, it automatically sets
`XMIMIC_TRAINER_MEM_FRACTION=0.5`.

**To reproduce v1 (exact BlinkMimic algorithm):** run `python train.py` without `--form` (or check out tag `v1`):

```bash
python train.py --log_dir runs/1gpu
python train.py --layout AWLP --log_dir runs/awlp
python -m xmimic.evaluate runs/awlp
```

Other tools and verification scripts:

```bash
python tools/make_figures.py                     # regenerate README figures and tables from results/
JAX_PLATFORMS=cpu python tests/test_fast_equiv.py  # fast learner vs reference (CPU)
$PY_TRAIN tools/gen_step_kernel.py --check       # verify generated FFI step kernel
$PY_TRAIN tools/step_check.py                    # verify & time step FFI kernel (GPU)
$PY_TRAIN tools/rms_check.py                     # verify & time RMSNorm+SiLU FFI kernel (GPU)
$PY_TRAIN tools/rmsfit_check.py                  # verify & time world-model fit FFI kernel (GPU)
python tools/rollout_cpu.py runs/b4/ckpt_002000.npz --out rollout.npz
python tools/render_gif.py rollout.npz
```

## Faithfulness and caveats

- **Training vs evaluation physics (v2).** v2 trains with NablaEngine 1.0.5 and training-only `--term_rot 1.5`, whereas
  every reported evaluation score is measured in the untouched `v1` MuJoCo Warp evaluator with the published termination
  rule and 500 constraint rows.
- **Exact algorithm match (v1).** Running `train.py` without `--form` (or tag `v1`) reproduces BlinkMimic's exact algorithm
  and hyperparameters on MuJoCo Warp.
- **Warm compilation cache.** The first run of any form compiles NablaEngine, Warp, NVRTC, and XLA programs; run a short
  warm-up once before timing.
- **Seed variance.** Single-run held ×3 times vary with the last hard acrobatic clips; compare multi-seed means.
- **Hardware.** Headline numbers are from H100 GPUs; custom FFI and XLA fusion gains target Hopper/Ada GPUs.

## Repository

```
train.py                 entry point (--form best1..best4 / mach1 / mach4, or v1 --layout)
run_best.sh              end-to-end v2 launcher (builds FFI kernels, manages local MPS, trains & evaluates)
native/                  custom CUDA XLA FFI kernels (xmk.cpp, xmdev.cpp, build_xmk.sh)
xmimic/                  trainer, NablaEngine & MuJoCo Warp sim, symmetry (sym.py), FFI bindings, fast learner,
                         multi-GPU layouts, evaluator
assets/g1/               G1 scene and metadata (meshes downloaded via tools/download_data.sh)
results/                 per-run evaluation files behind every number and figure
figures/                 light & dark figures and the GIF
tools/                   fast_env.sh, data download, figures, FFI kernel generator & checks, rollout, GIF
tests/                   equivalence tests of the fast learner
```

## Acknowledgements

XMimic stands on other people's work:

- **[BlinkMimic](https://github.com/fuyichen0725/blinkmimic)** by Fuyi Chen: the algorithm, hyperparameters, robot setup
  and evaluation protocol that XMimic reimplements; much of XMimic is a port of its code.
- **[InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack)** by Huy-Quang-Dao, which BlinkMimic builds on and which
  is our second baseline, and **[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)** by Chong Zhang (ETH
  Zurich), the reimplementation both started from.
- **SuperMimic** (Liao et al., arXiv:2610.28480) for the method. XMimic is an independent work, not affiliated with or
  endorsed by the SuperMimic authors.
- **InstantMimic** (Choi, Leem, Won, arXiv:2609.09821) for the idea of a training loop that lives on the GPU.
- **[NablaEngine](https://github.com/sailab-ai/NablaEngine)** (Apache-2.0) for fast GPU rigid-body physics in v2, alongside
  [MuJoCo](https://mujoco.org), [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp),
  [NVIDIA Warp](https://github.com/NVIDIA/warp), [JAX](https://github.com/jax-ml/jax) and
  [mjlab](https://github.com/mujocolab/mjlab).
- **Data.** LAFAN1 motions by Ubisoft La Forge (Harvey et al., SIGGRAPH 2020; CC BY-NC-ND 4.0) and the Unitree G1
  description (BSD-3-Clause), via the Hugging Face dataset `lvhaidong/LAFAN1_Retargeting_Dataset`. Neither is
  redistributed here. The GIF and trained checkpoints derive from LAFAN1: non-commercial use only.

Licenses and notices of the code XMimic derives from: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

If you use XMimic in your research, please cite:

```bibtex
@misc{bohlinger2026xmimicxsoma,
  title  = {XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute},
  author = {Bohlinger, Nico and Peters, Jan},
  year   = {2026},
  url    = {https://arxiv.org/pdf/2611.20452}
}
```

XMimic reimplements BlinkMimic and SuperMimic, so please also cite them (see [Acknowledgements](#acknowledgements)).

## License

XMimic is released under the [MIT License](LICENSE). The code it derives from (BlinkMimic, InstantTrack,
supermimic_vibed) is MIT-licensed as well; their notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The
LAFAN1 motions are not part of the repository, and anything derived from them (the GIF, trained checkpoints) is under
CC BY-NC-ND 4.0: non-commercial use only.
