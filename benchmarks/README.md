# Reproduce KudaQuant

Run these commands in Ubuntu 24.04 on WSL2, from the KudaQuant checkout. CUDA 13.3 and the Windows NVIDIA driver provide the native `sm_120` toolchain. The host engine build uses GCC and the pinned EwokOS sources. QEMU also needs `qemu-system-arm`, `e2fsprogs` and the Arm GNU AArch64 bare-metal toolchain. [NVIDIA WSL setup](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) · [Arm GNU toolchains](https://developer.arm.com/downloads/-/arm-gnu-toolchain-downloads)

## Setup

```bash
sudo apt-get update
sudo apt-get install -y build-essential curl git python3 qemu-system-arm e2fsprogs

export KQ_DATA="$HOME/kudaquant-data"
export EWOKOS_ROOT="$KQ_DATA/ewokos"
export CUDA_HOME=/usr/local/cuda
export NVCC="$CUDA_HOME/bin/nvcc"
mkdir -p "$KQ_DATA"

git clone https://github.com/MisaZhu/ewokos.git "$EWOKOS_ROOT"
git -C "$EWOKOS_ROOT" checkout 5ffa3824be53c7690e6395b3bee1ef1069c65390
git -C "$EWOKOS_ROOT" submodule update --init hardwares

export KQ_MODEL="$KQ_DATA/Qwen3.5-2B-Q4_K_M.gguf"
revision=e05864f8066d874d5f85aaff007ae57a2a7d1efe
curl --fail --location --retry 3 \
  "https://huggingface.co/unsloth/Qwen3.5-2B-MTP-GGUF/resolve/$revision/Qwen3.5-2B-Q4_K_M.gguf" \
  -o "$KQ_MODEL"
printf '%s  %s\n' 18c92228fc1498a02506f64593f7cc8cc02f406f732a217c6ba99ad1254d4f0b "$KQ_MODEL" \
  | sha256sum --check
```

## Native CUDA

```bash
bash benchmarks/build_cuda.sh "$KQ_DATA/cuda"
"$KQ_DATA/cuda/packed_gemv" --selftest
"$CUDA_HOME/bin/compute-sanitizer" --tool memcheck --error-exitcode 1 \
  "$KQ_DATA/cuda/packed_gemv" --selftest
"$KQ_DATA/cuda/packed_gemv" "$KQ_MODEL" > "$KQ_DATA/samples.csv" 2> "$KQ_DATA/device.txt"
python3 benchmarks/report.py "$KQ_DATA/samples.csv" "$KQ_DATA/report.html"
```

The runner reads the MTP projection and layer 0 delta output from the GGUF. For the FFN up and down shapes, it uses fixed-seed Q8_0 and Q5_K blocks because those model tensors use other quantizations. All three paths use identical packed data or the FP32 expansion of those same blocks. The upstream CUDA `gemv` runs with two warps per block as used by libllm. The tuned baseline is cuBLAS SGEMV in pedantic FP32 mode. This is single-vector GEMV, with 31 samples per path and shape after 32 warm-up launches. Each sample is the CUDA-event time of a sequence of 32 launches divided by 32. The 32 MiB L2 and repeated matrices affect these timings.

`cuMemGetAddressRange` reports the device buffer allocation. The runner shares activation and output buffers across paths and reports their allocation separately. Packed and FP32 inputs remain resident during timing and the two FP32 paths share the same buffer. The reported allocation refers to one path's weights and excludes context or library workspace. Error uses an independent GGUF decoder and a double-precision dot product. Relative L2 is the residual L2 norm divided by the reference L2 norm.

The report uses the [primary capture](results/rtx5070-wsl2/samples.csv). The [repeat capture](results/rtx5070-wsl2/samples-repeat.csv) uses identical GPU machine code. The demo records a separate run.

## Host engine and older modules

```bash
KQ_REPO="$PWD"
mkdir -p "$KQ_DATA/host" "$KQ_DATA/baseline"
git clone -b upstream-baseline https://github.com/AhanBhatt/KudaQuant.git "$KQ_DATA/baseline-src"
git -C "$KQ_DATA/baseline-src" rev-parse HEAD

# Use the current compiler/runner with both source versions.
cp llm/scripts/build_host_llm.sh "$KQ_DATA/baseline-src/llm/scripts/"
cp kuda/scripts/build_cubins.sh "$KQ_DATA/baseline-src/kuda/scripts/"
sh "$KQ_DATA/baseline-src/llm/scripts/build_host_llm.sh" "$KQ_DATA/baseline/llm"
sh "$KQ_DATA/baseline-src/kuda/scripts/build_cubins.sh" "$KQ_DATA/baseline"
sh llm/scripts/build_host_llm.sh "$KQ_DATA/host/llm"
sh kuda/scripts/build_cubins.sh "$KQ_DATA/host"

bash kuda/scripts/build_packed_test.sh "$KQ_DATA/host/packed_ops"
"$KQ_DATA/host/packed_ops"
"$KQ_DATA/host/packed_ops" "$KQ_DATA/host/ops.cubin"
"$KQ_DATA/host/packed_ops" "$KQ_DATA/host/ops.fatbin"

cd "$KQ_DATA/host"
# The pinned suites exit 1 for the same nine inherited failures.
LLM_SIM_OPS=1 ../baseline/llm --selftest ../baseline/ops.cubin > baseline.log
LLM_SIM_OPS=1 ./llm --selftest ./ops.cubin > descriptor.log
./llm --selftest ./ops.cubin > cubin.log
./llm --selftest ./ops.fatbin > fatbin.log
./llm --selftest ../baseline/ops.cubin > older-module.log
LLM_SIM_OPS=1 LLM_PACKED_GEMV=0 ./llm --selftest ./ops.cubin > fp32-fallback.log
for log in descriptor cubin fatbin older-module fp32-fallback; do
  diff <(grep '\[FAIL\]' baseline.log) <(grep '\[FAIL\]' "$log.log")
done

args=(--raw "$KQ_MODEL" --prompt 'The capital of France is' --ctx 64 --tokens 18 --temp 0)
LLM_SIM_OPS=1 ../baseline/llm "${args[@]}" --cubin ../baseline/ops.cubin > qwen-baseline.log
LLM_SIM_OPS=1 ./llm "${args[@]}" --cubin ./ops.cubin > qwen-packed.log
LLM_SIM_OPS=1 LLM_PACKED_GEMV=0 ./llm "${args[@]}" --cubin ./ops.cubin > qwen-fp32.log
LLM_SIM_OPS=1 LLM_SPEC=mtp LLM_SPEC_K=2 LLM_SPEC_FORCE=1 \
  ./llm "${args[@]}" --cubin ./ops.cubin > qwen-mtp.log
for mode in baseline fp32 mtp; do
  diff <(sed -n '/^ Paris/,/^\[/p' qwen-packed.log | sed '$d') \
       <(sed -n '/^ Paris/,/^\[/p' "qwen-$mode.log" | sed '$d')
done
grep 'spec draft' qwen-mtp.log
cd "$KQ_REPO"
```

## EwokOS guest

```bash
toolchain=arm-gnu-toolchain-14.3.rel1-x86_64-aarch64-none-elf
curl --fail --location --retry 3 \
  "https://armkeil.blob.core.windows.net/developer/Files/downloads/gnu/14.3.rel1/binrel/$toolchain.tar.xz" \
  -o "$KQ_DATA/$toolchain.tar.xz"
tar -xf "$KQ_DATA/$toolchain.tar.xz" -C "$KQ_DATA"
export PATH="$KQ_DATA/$toolchain/bin:$PATH"

make -C "$EWOKOS_ROOT/porting.qemu/kernel" -j8 QEMU_MEM=1024
make -C "$EWOKOS_ROOT/porting.qemu/system" -j8 basic
python3 benchmarks/qemu_smoke.py "$EWOKOS_ROOT" "$KQ_DATA/qemu-smoke.log"
```

The QEMU helper cross-links the production KUDA core and SIM descriptor with the EwokOS SDK. It stages a disposable disk image, boots AArch64 virt under TCG, and requires all six test cases to finish in the guest. The real GGUF runs in the host engine, separately from the guest smoke test.

## Architecture

GGUF supplies block size and serialized bytes. Q8_0 uses 34 bytes per 32 weights, including a binary16 scale. Q5_K uses 176 bytes per 256 weights, with two binary16 multipliers, eight scale/minimum pairs, a high-bit plane, and low nibbles. Device row offsets use the effective resident type. With a tied output head, the same compressed table feeds GEMV and the token-row decoder. Qwen's interleaved query/gate rows are regrouped before upload and sliced using their resident row stride.

The CUDA kernels assign one warp to a row. Q8_0 splits each warp into four eight-lane groups that consume consecutive blocks. Q5_K visits the eight 32-weight groups, reusing each lane's high bits. Both accumulate and reduce in FP32. SIM uses scalar C twins registered with the same kernel parameter ABI. Existing batched engine paths call the single-column kernels per activation when they lack a fused operator for that format. [GGML reference decoder](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c)

The engine resolves optional kernels before upload. If a GEMV entry point is absent, or a tied table lacks its row entry point, it uses FP32 for that tensor. Gemma4's Q5_K per-layer embedding table keeps its dedicated row path. The `LLM_PACKED_GEMV=0` switch forces the same FP32 fallback for the new GEMVs.

## Validation

| Surface | Verified outcome |
| --- | --- |
| WSL2, RTX 5070 Laptop GPU | Native `sm_120` CUDA, 6/6 synthetic cases and zero Compute Sanitizer errors. Four benchmark shapes ran all three paths. |
| WSL2, KUDA CPU simulator | 6/6 focused cases each via descriptor, rebuilt `sm_87` cubin, and fatbin. Full CLI totals 1,172/9 via the descriptor and 1,171/9 via cubin/fatbin. The older module and forced FP32 run have the same failures. |
| WSL2, Qwen3.5-2B-MTP Q4_K_M | Packed and fallback output matched. Actual uploaded packed tensors use 8,912,896 Q8_0 bytes and 51,904,512 Q5_K bytes. The MTP run accepted 11/14 drafts and matched the 18-token plain continuation. |
| EwokOS AArch64 virt, QEMU 8.2.2 TCG | Guest boot and 6/6 KUDA ABI tests. |
| Jetson Orin Nano / GA10B | NVIDIA `sm_87` cubin and fatbin build verified. The in-house compiler's full SM87 build hits an inherited `attention_decode` codegen limit. No physical runtime validation. |
| Qualcomm 8gen3 / Adreno | Code generation and Q8B module build verified with the Linux-host workarounds below. No physical runtime validation. |
| SpacemiT, XuanTie and other backends | FP32 fallback checked in host simulation with an older image. No board runtime validation. |

Baseline failures are the same in each checked mode. Quantized Qwen2 fails two `pair==incr` checks, quantized Qwen3 fails six, and quantized Gemma4 fails one token-versus-reference argmax. The 144 added checks cover Q8_0 and Q5_K tied embedding/head reads, fused query/gate slices, logits against the engine's double reference, and batch/incremental agreement. Separate kernel tests use the independent unpacker. [Verification evidence](results/verification.txt)

### Optional Adreno module build on x86-64 WSL2

Use a separate EwokOS checkout or its empty `projects` submodule directory. The staged Mesa change below removes an ARM-only file from the Linux-host compiler build. The compiler wrappers select portable BLAKE3 and enable the host's `sysconf`.

```bash
sudo apt-get install -y clang bison flex
# The setup above leaves this submodule directory empty.
git archive v1.0 make.inc kudacc kuda opengl | tar -x -C "$EWOKOS_ROOT/projects"
frontend="$EWOKOS_ROOT/projects/opengl/libs/gles/pglcompiler/Makefile"
sed -i 's@ \$(S)/util/blake3/blake3_neon.c@@' "$frontend"
for compiler in clang clang++; do
  printf '#!/bin/sh\nexec %s -DHAVE_SYSCONF=1 -DBLAKE3_USE_NEON=0 -DBLAKE3_NO_SSE2 -DBLAKE3_NO_SSE41 -DBLAKE3_NO_AVX2 -DBLAKE3_NO_AVX512 "$@"\n' \
    "$compiler" > "$KQ_DATA/host-$compiler"
  chmod +x "$KQ_DATA/host-$compiler"
done
make -C "$EWOKOS_ROOT/projects/kudacc" -j8 bin/kudacc bin/kudacc-qc \
  CFLAGS='-std=gnu99 -O2 -Wall' HOST_CC="$KQ_DATA/host-clang" HOST_CXX="$KQ_DATA/host-clang++"
"$EWOKOS_ROOT/projects/kudacc/bin/kudacc" --target qcom8gen3 \
  -o "$KQ_DATA/ops.q8b" "$EWOKOS_ROOT/projects/kuda/scripts/ops_all.cu"
```
