#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "gguf.h"
__global__ void gemv(const float *, const float *, const float *, float *, int, int);
__global__ void q8_0_gemv(const uint8_t *, const float *, float *, int, int);
__global__ void q5k_gemv(const uint8_t *, const float *, float *, int, int);
__global__ void q8_0_row(const uint8_t *, float *, int, int);
__global__ void q5k_row(const uint8_t *, float *, int, int);
}
#include "../kuda/tests/packed_ref.h"

#define CHECK(call) do { \
    int rc = (call); \
    if (rc) { \
        std::fprintf(stderr, "%s failed: %d\n", #call, rc); \
        std::exit(1); \
    } \
} while (0)

struct Shape {
    const char *label;
    const char *tensor;
    int type, n, k;
};

static const char *format(int type)
{
    return type == REF_Q8_0 ? "Q8_0" : "Q5_K";
}

template<class T>
static size_t allocate(T **p, size_t count)
{
    CHECK(cudaMalloc(p, count * sizeof(T)));
    size_t bytes;
    CHECK(cuMemGetAddressRange(nullptr, &bytes, (CUdeviceptr)*p));
    return bytes;
}

static void run(const Shape &s, const gguf_context *gguf, cublasHandle_t blas,
                cudaStream_t stream, bool measure)
{
    int width = ref_block_width(s.type), block_bytes = ref_block_bytes(s.type);
    const gguf_tensor_info *tensor = s.tensor ? gguf_tensor_find(gguf, s.tensor) : nullptr;
    if (s.tensor && (!tensor || tensor->n_dims != 2 || (int)tensor->type != s.type)) {
        std::fprintf(stderr, "Missing or incompatible tensor %s\n", s.tensor);
        std::exit(1);
    }
    int n = tensor ? (int)tensor->dims[1] : s.n;
    int k = tensor ? (int)tensor->dims[0] : s.k;
    if (n <= 0 || k <= 0 || k % width)
        std::exit(1);
    size_t blocks = (size_t)n * k / width;
    std::vector<uint8_t> packed((blocks + 1) * block_bytes);
    std::vector<float> full((size_t)n * k), x(k), y(n);
    std::vector<double> reference(n), magnitude(n);
    uint32_t seed = 0x6293babe;
    ref_fill(s.type, packed.data(), 1, &seed);
    uint8_t *weights = packed.data() + block_bytes;
    if (tensor) {
        if (gguf_tensor_read(gguf, tensor, 0, weights, blocks * block_bytes))
            std::exit(1);
    } else {
        ref_fill(s.type, weights, blocks, &seed);
    }
    for (auto &value : x)
        value = ref_input(&seed);
    for (size_t b = 0; b < blocks; b++)
        ref_unpack(s.type, weights + b * block_bytes, full.data() + b * width);
    double norm = 0;
    for (int r = 0; r < n; r++) {
        for (int j = 0; j < k; j++) {
            double q = (double)full[(size_t)r * k + j] * x[j];
            reference[r] += q;
            magnitude[r] += std::fabs(q);
        }
        norm += reference[r] * reference[r];
    }

    uint8_t *dp;
    float *df, *dx, *dy;
    /* Only synthetic correctness tests carry a leading canary block. */
    size_t prefix = measure ? 0 : block_bytes;
    size_t pa = allocate(&dp, packed.size() - block_bytes + prefix);
    size_t fa = allocate(&df, full.size());
    size_t xa = allocate(&dx, x.size());
    size_t ya = allocate(&dy, measure ? n : (size_t)(n > k ? n : k) + 1);
    CHECK(cudaMemcpy(dp, weights - prefix, packed.size() - block_bytes + prefix,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(df, full.data(), full.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    const float one = 1, zero = 0;
    auto launch = [&](int path) {
        if (path == 0) {
            if (s.type == REF_Q8_0)
                q8_0_gemv<<<(n + 3) / 4, 128, 0, stream>>>(dp + prefix, dx, dy, n, k);
            else
                q5k_gemv<<<(n + 3) / 4, 128, 0, stream>>>(dp + prefix, dx, dy, n, k);
        } else if (path == 1) {
            gemv<<<(n + 1) / 2, 64, 0, stream>>>(df, dx, nullptr, dy, n, k);
        } else {
            // cuBLAS sees row-major [N,K] as a column-major [K,N] matrix.
            CHECK(cublasSgemv(blas, CUBLAS_OP_T, k, n, &one, df, k, dx, 1, &zero, dy, 1));
        }
    };
    const char *paths[] = {"packed", "upstream_fp32", "cublas_sgemv"};
    double max_abs[3] = {}, rel_l2[3] = {};
    for (int path = 0; path < 3; path++) {
        float guard = 12345.0f, actual;
        if (!measure)
            CHECK(cudaMemcpy(dy + n, &guard, sizeof(guard), cudaMemcpyHostToDevice));
        launch(path);
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (!measure) {
            CHECK(cudaMemcpy(&actual, dy + n, sizeof(actual), cudaMemcpyDeviceToHost));
            if (actual != guard)
                std::exit(1);
        }
        double square = 0;
        for (int r = 0; r < n; r++) {
            double err = std::fabs(y[r] - reference[r]);
            if (!(err <= 1e-6 + 1e-5 * magnitude[r])) {
                std::fprintf(stderr, "%s %s row %d error %.9g\n", s.label, paths[path], r, err);
                std::exit(1);
            }
            if (err > max_abs[path])
                max_abs[path] = err;
            square += err * err;
        }
        rel_l2[path] = norm ? std::sqrt(square / norm) : 0;
    }

    if (!measure) {
        std::vector<float> row(k + 1);
        float sentinel = 12345;
        CHECK(cudaMemcpy(dy + k, &sentinel, sizeof(float), cudaMemcpyHostToDevice));
        if (s.type == REF_Q8_0)
            q8_0_row<<<(k + 63) / 64, 64, 0, stream>>>(dp + prefix, dy, n - 1, k);
        else
            q5k_row<<<(k / width + 63) / 64, 64, 0, stream>>>(dp + prefix, dy, n - 1, k);
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemcpy(row.data(), dy, row.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (row[k] != sentinel ||
            std::memcmp(row.data(), full.data() + (size_t)(n - 1) * k, k * sizeof(float))) {
            std::fprintf(stderr, "%s row lookup mismatch\n", s.label);
            std::exit(1);
        }
        std::fprintf(stderr, "PASS CUDA %s N=%d K=%d\n", format(s.type), n, k);
    } else {
        constexpr int samples = 31, batch = 32, warmup = 32;
        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        for (int path = 0; path < 3; path++)
            for (int i = 0; i < warmup; i++)
                launch(path);
        CHECK(cudaStreamSynchronize(stream));
        for (int trial = 0; trial < samples; trial++) {
            for (int j = 0; j < 3; j++) {
                int path = (trial + j) % 3;
                CHECK(cudaEventRecord(start, stream));
                for (int i = 0; i < batch; i++)
                    launch(path);
                CHECK(cudaEventRecord(stop, stream));
                CHECK(cudaEventSynchronize(stop));
                float ms;
                CHECK(cudaEventElapsedTime(&ms, start, stop));
                size_t logical = path ? full.size() * sizeof(float) : packed.size() - block_bytes;
                size_t allocated = path ? fa : pa;
                std::printf("%s,%s,%s,%d,%d,%s,%d,%d,%zu,%zu,%zu,%.6f,%.9g,%.9g\n",
                            s.label, s.tensor ? s.tensor : "synthetic", format(s.type),
                            n, k, paths[path], trial + 1, batch, logical, allocated,
                            xa + ya, ms * 1000 / batch, max_abs[path], rel_l2[path]);
            }
        }
        CHECK(cudaEventDestroy(stop));
        CHECK(cudaEventDestroy(start));
    }
    CHECK(cudaFree(dy));
    CHECK(cudaFree(dx));
    CHECK(cudaFree(df));
    CHECK(cudaFree(dp));
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf | --selftest\n", argv[0]);
        return 2;
    }
    CHECK(cudaSetDevice(0));
    cudaDeviceProp prop;
    int driver, runtime;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    CHECK(cudaDriverGetVersion(&driver));
    CHECK(cudaRuntimeGetVersion(&runtime));
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cublasHandle_t blas;
    CHECK(cublasCreate(&blas));
    CHECK(cublasSetStream(blas, stream));
    CHECK(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
    int blas_version;
    CHECK(cublasGetVersion(blas, &blas_version));
    std::fprintf(stderr, "%s | SM %d.%d | VRAM %zu B | L2 %d B | CUDA driver/runtime %d/%d | cuBLAS %d\n",
                 prop.name, prop.major, prop.minor, prop.totalGlobalMem, prop.l2CacheSize,
                 driver, runtime, blas_version);

    if (!std::strcmp(argv[1], "--selftest")) {
        for (int type : {REF_Q8_0, REF_Q5_K}) {
            int width = ref_block_width(type);
            run({"one-block", nullptr, type, 1, width}, nullptr, blas, stream, false);
            run({"odd-rows", nullptr, type, 7, width * 3}, nullptr, blas, stream, false);
            run({"tail-warp", nullptr, type, 133, width * 7}, nullptr, blas, stream, false);
        }
    } else {
        gguf_context *gguf = gguf_open(argv[1]);
        if (!gguf) {
            std::fprintf(stderr, "Cannot open %s\n", argv[1]);
            return 1;
        }
        const Shape shapes[] = {
            {"MTP projection", "blk.24.nextn.eh_proj.weight", REF_Q8_0, 0, 0},
            {"Delta output", "blk.0.ssm_out.weight", REF_Q5_K, 0, 0},
            {"FFN up", nullptr, REF_Q8_0, 6144, 2048},
            {"FFN down", nullptr, REF_Q5_K, 2048, 6144},
        };
        std::puts("shape,tensor,format,rows,cols,backend,sample,launches,weight_bytes,"
                  "weight_allocation_bytes,io_allocation_bytes,latency_us,max_abs,relative_l2");
        for (const auto &shape : shapes)
            run(shape, gguf, blas, stream, true);
        gguf_close(gguf);
    }
    CHECK(cublasDestroy(blas));
    CHECK(cudaStreamDestroy(stream));
}
