# KudaQuant project state

- Project baseline tag `upstream-baseline` points to [ewokos.projects aa3f0950](https://github.com/MisaZhu/ewokos.projects/commit/aa3f0950dbe1b706a0bb88994633d80e05d470ce). [EwokOS 5ffa3824](https://github.com/MisaZhu/ewokos/commit/5ffa3824be53c7690e6395b3bee1ef1069c65390) pins that same projects revision and hardware revision `ac511befbb13769a5d7ef3b46d5ecce7c5b5158e`.
- Public fork [AhanBhatt/KudaQuant](https://github.com/AhanBhatt/KudaQuant). The `upstream` remote remains MisaZhu's repository. Its history and license are preserved.
- Upstream PR [#6](https://github.com/MisaZhu/ewokos.projects/pull/6) was merged as `9ae7d16e`. It supplies Qwen3.5 and MTP. Open PRs [#15](https://github.com/MisaZhu/ewokos.projects/pull/15), [#17](https://github.com/MisaZhu/ewokos.projects/pull/17), and [#18](https://github.com/MisaZhu/ewokos.projects/pull/18) cover Qwen tokenizer marks, stop buffering, and the K3 backend respectively. The baseline uses upstream `main` without stacking those open changes.
- The pinned model is [Unsloth Qwen3.5-2B-MTP Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-2B-MTP-GGUF/tree/e05864f8066d874d5f85aaff007ae57a2a7d1efe), SHA-256 `18c92228fc1498a02506f64593f7cc8cc02f406f732a217c6ba99ad1254d4f0b`.
- On Ubuntu 24.04 WSL2 with GCC 13, baseline host simulation returned 1,028 passes / 9 failures with the C descriptor and 1,027 passes / 9 failures with a newly built CUDA 13.3 `sm_87` cubin. The latter skips one check for an unavailable optional operator. Baseline raw Qwen inference generated 12 tokens beginning with “ Paris.” with 335 device tensors occupying 1.48 GiB as reported by the engine.
- On QEMU 8.2 AArch64 virt (TCG), the pinned EwokOS boots to its serial login prompt using Arm GNU 14.3 Rel1 and 1 GiB guest RAM.

Local WSL artifacts are in `~/kudaquant-data`. The model, pinned EwokOS checkout, toolchain, modules, executables, and transient logs live there. The checked-out project is `/mnt/d/Projects/KudaQuant` in WSL.

The portable NVIDIA module builder and host CLI builder now accept external output paths. Use them to reproduce the `sm_87` image ABI and to build the same host binary against the pinned EwokOS BSP and libc sources.

The packed GEMV and row lookup tests passed in the host descriptor, through the NVIDIA cubin and fatbin loaders, on native CUDA, and in an EwokOS AArch64 QEMU guest. All 144 added tied-embedding and fused Q/gate checks passed. The full suites reproduced nine inherited failures across Qwen2, Qwen3, and Gemma4. Model storage fell from 1.48 to 1.23 GiB, with the same 18-token continuation on baseline, packed, forced-FP32 and MTP runs. MTP accepted 11 of 14 drafts. CUDA samples are in `benchmarks/results/rtx5070-wsl2`.

The packed source now has a portable device path for kudacc. The Adreno Q8B build emits all three new symbols with local Linux-host build workarounds. The full kudacc SM87 build fails in upstream `attention_decode` on both trees. NVIDIA nvcc successfully builds the same full module for SM87. Physical EwokOS GPU runtime validation remains open.

Upstream changes are in [PR #19](https://github.com/MisaZhu/ewokos.projects/pull/19) and [PR #20](https://github.com/MisaZhu/ewokos.projects/pull/20). The [v1.0 release](https://github.com/AhanBhatt/KudaQuant/releases/tag/v1.0) is the distribution point for the rendered report, raw samples, and 42-second demo. [Reproduction commands and validation scope](benchmarks/README.md)
