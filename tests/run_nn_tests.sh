#!/bin/bash
# TRACK NN: the repository's equality test (fast learner against the reference) for the default networks and for variants,
# one after the other on the visible GPU (no memory preallocation). use (from the work copy root):
#   bash tests/run_nn_tests.sh OUT_DIR "pi_norm=ln/pi_norm=rms1:pi_act=silu"     (arms split by /, Config fields of an arm by :)
OUT=$1; ARMS=$2; mkdir -p $OUT; : > $OUT/tests_rc.txt; N=0
for ARM in default $(echo "$ARMS" | tr '/' ' '); do
  N=$((N + 1)); F=""; [ "$ARM" = default ] || F="$ARM"
  XM_TEST_FLAGS="$F" XLA_PYTHON_CLIENT_PREALLOCATE=false python tests/test_fast_equiv.py > $OUT/test_$N.log 2>&1; echo "TEST $N [$ARM] rc $?" >> $OUT/tests_rc.txt
  tail -2 $OUT/test_$N.log | cut -c1-300
done
cat $OUT/tests_rc.txt
