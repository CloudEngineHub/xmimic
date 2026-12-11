#!/bin/bash
# Build native/bin/libxmk.so (the own CUDA kernels of the fast learner, xmimic/ffi_kernels.py) with g++ and the CUDA wheels of
# the Python environment. No nvcc needed: the kernels are compiled by NVRTC at the first call.
# use: bash native/build_xmk.sh [VENV]    (VENV default: the environment of the python in PATH)
VENV=${1:-$(python -c "import sys; print(sys.prefix)")}
V=$(ls -d $VENV/lib/python3.*/site-packages/nvidia | head -1)
J=$(ls -d $VENV/lib/python3.*/site-packages/jaxlib | head -1)
cd "$(dirname "$0")" || exit 9
mkdir -p bin
$VENV/bin/python ../tools/gen_step_kernel.py | cut -c1-200  # writes xmk_step.inc (the step kernels of the switch ffistep)
g++ -O2 -std=c++17 -shared -fPIC xmk.cpp -o bin/libxmk.so -I$J/include -I$V/cuda_runtime/include -I$V/cuda_nvrtc/include -I$V/cuda_nvcc/include -I$V/cuda_cccl/include \
  $V/cuda_nvrtc/lib/libnvrtc.so.12 -Wl,-rpath,$V/cuda_nvrtc/lib -lcuda && echo BUILD_OK libxmk || exit 3
# the dlsym hook for XLA's device description (XMIMIC_XLA_DESC, train.xla_description)
g++ -O2 -std=c++17 -shared -fPIC xmdev.cpp -o bin/libxmdev.so -ldl && echo BUILD_OK libxmdev || exit 3
