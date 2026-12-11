#!/bin/bash
# One measured best form of xmimic from start to score (TRACK INTEGRATE). use: bash run_best.sh FORM LOG_DIR [SEED] [MINUTES] [more train.py flags]
#   FORM best1 | best2 | best3 | best4 | mach1 | mach4 (train.py, FORMS). best1 and mach1 use the first card, the forms for N cards
#   (best2, best3, best4, mach4) the cards 0 to N - 1 under CUDA MPS.
#   Every form uses NablaEngine (best1 and best4 for the physics, all four for the probe sweeps): source tools/fast_env.sh first, it
#   builds that environment once and sets PY_TRAIN. The evaluator runs in the pinned environment of the README (python).
#   The first run of a form compiles its kernels inside the clock: run it twice, the second run counts.
#   A new LOG_DIR each time (an old folder is refused: two runs in one folder mix their checkpoints). XM_PRISTINE=<clone of the
#   upstream commit> runs the evaluator of that clone instead of this tree's copy (the pinned evaluator of a comparison).
set -u
P=${1:?form}; LOG=${2:?log dir}; SEED=${3:-0}; MIN=${4:-1.6}; PY=${PY_TRAIN:-python}
for a in "${@:5}"; do case $a in --form|--form=*|--log_dir|--log_dir=*|--seed|--seed=*|--iterations|--iterations=*|--max_minutes|--max_minutes=*)
  echo "run_best.sh: $a is set by FORM LOG_DIR SEED MINUTES (the evaluator reads LOG_DIR)"; exit 2 ;; esac; done
case $LOG in /*) ;; *) LOG=$PWD/$LOG ;; esac
[ -e "$LOG" ] && { echo "run_best.sh: $LOG exists, give a new folder"; exit 2; }
cd "$(dirname "$0")" || exit 9
[ -f native/bin/libxmk.so ] || bash native/build_xmk.sh "$($PY -c 'import sys; print(sys.prefix)')" > /dev/null 2>&1 || { echo "run_best.sh: native/build_xmk.sh failed (the forms need the native kernels)"; exit 3; }
case $P in
  best[234]|mach4)
    N=${P: -1}; ALL=0,1,2,3; ALL=${ALL:0:$((2 * N - 1))}   # the first N cards
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$ALL} CUDA_MPS_PIPE_DIRECTORY=$LOG.mps/pipe CUDA_MPS_LOG_DIRECTORY=$LOG.mps/log
    CARDS=$CUDA_VISIBLE_DEVICES; mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
    nvidia-cuda-mps-control -d || { echo "run_best.sh: the CUDA MPS daemon did not start"; exit 3; }
    # cards below 60 GB (L40S: 46 GB): the trainer takes half of each card, else the prober process on the first card has no
    # room and the run dies at its first probe sweep (iteration 1000). Cards of 80 GB and more keep the default share of 0.8.
    M=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i ${CARDS%%,*} | head -1)
    [ "${M:-99999}" -lt 60000 ] && export XMIMIC_TRAINER_MEM_FRACTION=${XMIMIC_TRAINER_MEM_FRACTION:-0.5}
    CUDA_VISIBLE_DEVICES=$ALL ;;   # under the daemon the clients count its cards from 0
  *) export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; CARDS=$CUDA_VISIBLE_DEVICES ;;
esac
$PY train.py --form $P --iterations 100000 --max_minutes $MIN --seed $SEED --log_dir $LOG "${@:5}"; rc=$?
case $P in best[234]|mach4) echo quit | nvidia-cuda-mps-control; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY ;; esac
export CUDA_VISIBLE_DEVICES=${CARDS%%,*}   # the evaluator runs on the first card of the allocation
[ $rc = 0 ] && ( cd ${XM_PRISTINE:-.} && python -m xmimic.evaluate $LOG --reps 4 )
