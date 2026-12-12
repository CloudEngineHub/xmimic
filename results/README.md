# Results

The evaluation files behind every number and figure in the README, one file per training run. `runs.csv` lists them: method,
label, GPUs, seed and file. `python tools/make_figures.py` turns them into the light and dark figures and tables.

Each file has one row per evaluated checkpoint (every 100 iterations): the iteration, the training time in hours
(`train_wall_h`, compilation excluded), the normalized evaluation return and the number of failed clips (both averaged
over 4 replicas of all 40 clips), and the names of the clips that failed in any replica.

- `xmimic_v2_*`: XMimic v2 runs (`--form best1`..`best4`) trained on NVIDIA H100 80 GB SXM GPUs (NVLink) and evaluated on
  every saved checkpoint in the untouched `v1` MuJoCo Warp evaluator (`python -m xmimic.evaluate <run> --reps 4 --group 25`).
  `xmimic_v2_1gpu` (8 runs), `xmimic_v2_2gpu` (4 runs), `xmimic_v2_3gpu` (4 runs) and `xmimic_v2_4gpu` (8 runs, with
  `ffiwmfit`) measure time to target; `xmimic_v2_1gpu_long` (2 runs) and `xmimic_v2_4gpu_long` (1 run) train for 6.2 minutes
  for the learning-curve figure and end-of-budget quality check.
- `xmimic_v1_1gpu_h100`, `xmimic_v1_4gpu_h100`: matched v1 controls (`--layout 1GPU` and `--layout AWLP`, 4 runs each)
  re-run on the exact same H100 80 GB SXM cluster node as v2.
- `xmimic_*` (published v1): original v1 release runs on H100 NVL GPUs, scored by `python -m xmimic.evaluate <run> --reps 4`.
  `xmimic_1gpu`, `xmimic_al_mps`, `xmimic_awl_mps`, `xmimic_awlp` and `instanttrack` train for at least 6 minutes;
  `xmimic_fp1`, `xmimic_fp` and `xmimic_alp` train 3500 iterations.
- `blinkmimic`, `instanttrack`: the baselines on H100 NVL, scored by their own `tools/eval_batch.py --reps 4`. They compile
  inside their training loop; `seed*.csv` have that one-time cost removed by `tools/exclude_compile.py` from `raw/`.
