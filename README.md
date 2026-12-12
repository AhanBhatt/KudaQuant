# KudaQuant

KudaQuant adds packed Q8_0 and Q5_K matrix-vector multiplication to the EwokOS KUDA inference engine. It keeps supported GGUF weights compressed on device, decodes them inside GEMV, and expands them to FP32 at load time when a backend lacks the matching operators.

[Visual benchmark report](https://github.com/AhanBhatt/KudaQuant/releases/download/v1.0/report.html) · [Raw CUDA samples](benchmarks/results/rtx5070-wsl2/samples.csv) · [42-second demo](https://github.com/AhanBhatt/KudaQuant/releases/download/v1.0/kudaquant-demo.mp4) · [Reproduce the results](benchmarks/README.md)

## Measured on an RTX 5070 Laptop GPU

Windows 11, Ubuntu WSL2, CUDA 13.3. Each backend received the same quantized weights, with one-time FP32 expansion for the two baselines.

| Qwen3.5-2B shape, rows × columns | Weight source | Weight MiB, packed / FP32 | Median µs, packed / upstream FP32 / cuBLAS |
| --- | --- | ---: | ---: |
| MTP projection, 2,048 × 4,096 | Q8_0 GGUF tensor | 8.50 / 32.00 | 17.19 / 23.93 / 25.08 |
| Delta output, 2,048 × 2,048 | Q5_K GGUF tensor | 2.75 / 16.00 | 14.20 / 12.98 / 14.90 |
| FFN up, 6,144 × 2,048 | Synthetic Q8_0 | 12.75 / 48.00 | 19.93 / 155.37 / 152.42 |
| FFN down, 2,048 × 6,144 | Synthetic Q5_K | 8.25 / 48.00 | 34.65 / 144.98 / 148.80 |

Packed weights used 73.4% less device weight memory for Q8_0 and 82.8% less for Q5_K. The smaller Q5_K projection was slightly slower than upstream FP32 in this run and near a tie on repeat. Across the four packed cases, the largest relative L2 error was 2.06 × 10⁻⁷ against an independent FP64 dot product.

## Verification

- **Native CUDA** · Six synthetic cases passed. Compute Sanitizer reported zero errors.
- **WSL2 host KUDA simulator** · All 144 added engine checks passed. The full suite reproduced nine inherited failures with the descriptor, rebuilt modules, and FP32 fallback. Qwen3.5-2B-MTP produced the same continuation and reduced reported resident weights from 1.48 to 1.23 GiB. The 18-token MTP run accepted 11 of 14 drafts.
- **EwokOS AArch64 virt, QEMU TCG** · Six packed GEMV and row-lookup cases passed through the guest KUDA API.
- **Physical EwokOS GPU boards** · Runtime validation is pending. See the [backend build and validation matrix](benchmarks/README.md#validation) for the exact coverage.

## Upstream

KudaQuant is a public fork of Misa.Z's EwokOS projects, with the upstream Apache-2.0 license and history preserved. The baseline is tagged as `upstream-baseline`. The focused changes are submitted as [build tooling PR #19](https://github.com/MisaZhu/ewokos.projects/pull/19) and [packed GEMV PR #20](https://github.com/MisaZhu/ewokos.projects/pull/20). [EwokOS](https://github.com/MisaZhu/ewokos) · [EwokOS projects](https://github.com/MisaZhu/ewokos.projects) · [Qwen3.5/MTP integration](https://github.com/MisaZhu/ewokos.projects/pull/6)
