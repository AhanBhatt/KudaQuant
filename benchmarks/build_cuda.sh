#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
out=$(realpath -m "${1:?usage: build_cuda.sh BUILD_DIR}")
cuda=${CUDA_HOME:-/usr/local/cuda}
mkdir -p "$out"
"${CC:-cc}" -O2 -I"$root/llm/include" -c "$root/llm/libs/gguf/src/gguf.c" -o "$out/gguf.o"
ops="$root/kuda/libs/kuda/ops"
"$cuda/bin/nvcc" -O3 -std=c++17 -arch="${CUDA_ARCH:-sm_120}" \
    -I"$root/llm/include" "$root/benchmarks/packed_gemv.cu" \
    "$ops"/{gemv,q8_0_gemv,q5k_gemv,q5k_row}.cu "$out/gguf.o" \
    -L"${CUDA_DRIVER_LIB:-/usr/lib/wsl/lib}" -lcuda -lcublas -o "$out/packed_gemv"
