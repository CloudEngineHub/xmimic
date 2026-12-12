#!/bin/bash
# Build native/bin/libxmk.so (custom CUDA kernels for the fast learner, xmimic/ffi_kernels.py) and
# native/bin/libxmdev.so (XLA device-description preload hook, XMIMIC_XLA_DESC) with g++ and the CUDA
# wheels of the Python environment. No nvcc needed: kernels are compiled by NVRTC on first call.
# Usage: bash native/build_xmk.sh [VENV]    (VENV default: sys.prefix of python in PATH)
set -u
VENV=${1:-$(python -c "import sys; print(sys.prefix)")}
V=$(ls -d "$VENV"/lib/python3.*/site-packages/nvidia | head -1)
J=$(ls -d "$VENV"/lib/python3.*/site-packages/jaxlib | head -1)
cd "$(dirname "$0")" || exit 9
mkdir -p bin

# On headless login nodes without an NVIDIA driver, fall back to libcuda stubs for link time only (no RPATH).
CUDA_LINK="-lcuda"
if ! ldconfig -p 2>/dev/null | grep -q 'libcuda\.so' && ! g++ -x c++ - -shared -o /dev/null -lcuda </dev/null 2>/dev/null; then
  for d in \
    "${CUDA_STUB_DIR:-}" \
    "$(dirname "$VENV")/cuda/targets/x86_64-linux/lib/stubs" \
    "$(dirname "$(command -v nvcc 2>/dev/null || echo /nonexistent)")/../targets/x86_64-linux/lib/stubs" \
    "${CUDA_HOME:-/nonexistent}/lib64/stubs" \
    /usr/local/cuda/lib64/stubs; do
    if [ -n "$d" ] && [ -f "$d/libcuda.so" ]; then
      CUDA_LINK="-L$d -lcuda"
      break
    fi
  done
fi

"$VENV/bin/python" ../tools/gen_step_kernel.py | cut -c1-200
g++ -O2 -std=c++17 -shared -fPIC xmk.cpp -o bin/libxmk.so \
  -I"$J/include" -I"$V/cuda_runtime/include" -I"$V/cuda_nvrtc/include" -I"$V/cuda_nvcc/include" -I"$V/cuda_cccl/include" \
  "$V/cuda_nvrtc/lib/libnvrtc.so.12" -Wl,-rpath,"$V/cuda_nvrtc/lib" $CUDA_LINK && echo BUILD_OK libxmk || exit 3
g++ -O2 -std=c++17 -shared -fPIC xmdev.cpp -o bin/libxmdev.so -ldl && echo BUILD_OK libxmdev || exit 3
