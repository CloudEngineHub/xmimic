#!/bin/bash
# Run one XMimic form from training to evaluation:
#   bash run_best.sh FORM LOG_DIR [SEED] [MINUTES] [extra train.py flags]
#
#   FORM: best1 | best2 | best3 | best4 | mach1 | mach4 | sim2real1 | sim2real4 (defined in train.py, FORMS).
#   Multi-GPU forms (best2, best3, best4, mach4, sim2real4) use the first N cards of CUDA_VISIBLE_DEVICES
#   (default 0..N-1) under a dedicated local CUDA MPS daemon.
#   Source tools/fast_env.sh first to prepare the NablaEngine training environment (sets PY_TRAIN).
#   Evaluation runs afterwards in the pinned environment (python in PATH) on MuJoCo Warp.
#   The first run of a form compiles its kernels inside the clock: run once to warm caches, then measure.
#   Pass a fresh LOG_DIR each time; set XM_PRISTINE=<path> to evaluate using a separate checkout.
set -u
P=${1:?form}; LOG=${2:?log dir}; SEED=${3:-0}; MIN=${4:-1.6}; PY=${PY_TRAIN:-python}
for a in "${@:5}"; do case "$a" in --form|--form=*|--log_dir|--log_dir=*|--seed|--seed=*|--iterations|--iterations=*|--max_minutes|--max_minutes=*)
  echo "run_best.sh: $a is set by FORM LOG_DIR SEED MINUTES (the evaluator reads LOG_DIR)"; exit 2 ;; esac; done
case "$LOG" in /*) ;; *) LOG="$PWD/$LOG" ;; esac
[ -e "$LOG" ] && { echo "run_best.sh: $LOG exists, give a new folder"; exit 2; }
cd "$(dirname "$0")" || exit 9
[ -f native/bin/libxmk.so ] && [ -f native/bin/libxmdev.so ] || bash native/build_xmk.sh "$("$PY" -c 'import sys; print(sys.prefix)')" > /dev/null 2>&1 || { echo "run_best.sh: native/build_xmk.sh failed (the forms need the native kernels)"; exit 3; }

MPS_DIR=""
cleanup_mps() {
  if [ -n "$MPS_DIR" ]; then
    timeout 20 bash -c 'echo quit | nvidia-cuda-mps-control' >/dev/null 2>&1 || true
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    rm -rf "$MPS_DIR"
    MPS_DIR=""
  fi
}
trap cleanup_mps EXIT

case "$P" in
  best[234]|mach4|sim2real4)
    N=${P: -1}; ALL=0,1,2,3; ALL=${ALL:0:$((2 * N - 1))}
    CARDS=${CUDA_VISIBLE_DEVICES:-$ALL}
    # Slice the first N visible cards for the MPS daemon so clients see exactly 0..N-1.
    SLICE=$(echo "$CARDS" | cut -d, -f1-"$N")
    NV=$(echo "$CARDS" | awk -F, '{ print NF }')
    [ "$NV" -ge "$N" ] || { echo "run_best.sh: $P needs $N cards, CUDA_VISIBLE_DEVICES names $NV"; exit 2; }
    # Local short path in TMPDIR avoids NFS socket issues and Linux's 108-byte sun_path limit.
    MPS_DIR=$(mktemp -d "${TMPDIR:-/tmp}/xmimic_mps.XXXXXX")
    export CUDA_VISIBLE_DEVICES="$SLICE"
    export CUDA_MPS_PIPE_DIRECTORY="$MPS_DIR/pipe" CUDA_MPS_LOG_DIRECTORY="$MPS_DIR/log"
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d || { echo "run_best.sh: the CUDA MPS daemon did not start"; exit 3; }
    # Cards below 60 GB (e.g. L40S / RTX 6000 Ada): cap trainer preallocation so the prober process fits on GPU 0.
    M=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${CARDS%%,*}" | head -1)
    [ "${M:-99999}" -lt 60000 ] && export XMIMIC_TRAINER_MEM_FRACTION=${XMIMIC_TRAINER_MEM_FRACTION:-0.5}
    export CUDA_VISIBLE_DEVICES="$ALL" ;;
  best1|mach1|sim2real1)
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    CARDS="$CUDA_VISIBLE_DEVICES" ;;
  *)
    echo "run_best.sh: unknown form $P (best1, best2, best3, best4, mach1, mach4, sim2real1, sim2real4)"; exit 2 ;;
esac

"$PY" train.py --form "$P" --iterations 100000 --max_minutes "$MIN" --seed "$SEED" --log_dir "$LOG" "${@:5}"; rc=$?
cleanup_mps
export CUDA_VISIBLE_DEVICES="${CARDS%%,*}"
[ "$rc" = 0 ] && ( cd "${XM_PRISTINE:-.}" && python -m xmimic.evaluate "$LOG" --reps 4 --group 25 )
