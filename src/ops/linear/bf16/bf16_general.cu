#include "ops/linear/bf16/bf16_general.cuh"
#include "core/device_launch.h"
#include "ops/common/device_route_lookup.h"
#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/bf16_simt.cuh"
#include "ops/linear/bf16/bf16_vector.h"
#include "ops/common/bf16_lt.h"

#include <cublas_v2.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

// From this width a runtime-shape product takes cuBLAS's tensor-core BF16 GEMM (FP32 accumulator)
// instead of the SIMT tile below; narrower ones, the widths decode graphs capture, keep the kernels
// of this file.
constexpr std::int32_t kCublasMinTokens = 64;

cublasHandle_t blas_handle() {
    static std::array<cublasHandle_t, 16> handles{};
    static std::array<std::once_flag, 16> once;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= int(handles.size())) {
        throw std::invalid_argument("bf16 linear: device ordinal out of range");
    }
    std::call_once(once[device], [&] {
        // The first product may come inside a stream capture: a DSpine drafter's bridge at eight
        // rows of eight or more columns. The handle allocates its workspace as it is created,
        // which the capture's global mode forbids, so this thread relaxes the mode for the call;
        // captured products then use that workspace and allocate nothing.
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
        const cublasStatus_t created = cublasCreate(&handles[device]);
        CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
        if (created != CUBLAS_STATUS_SUCCESS) {
            // Degrade instead of dying: the SIMT tile path below covers the same shapes, just
            // slower. The null handle is sticky (call_once will not retry), which is right:
            // the headroom that failed the workspace will not reappear mid-run.
            handles[device] = nullptr;
            std::fprintf(stderr,
                         "ninfer: bf16 linear: cublasCreate failed (device %d, %d: %s); wide "
                         "prefill GEMMs fall back to the SIMT tile path - a smaller "
                         "CUBLAS_WORKSPACE_CONFIG or more free VRAM would restore cuBLAS\n",
                         device, int(created), cublasGetStatusString(created));
        }
    });
    return handles[device];
}

// out[T, N] = x[T, K] * weight[N, K]^T: column-major, the weight is a K x N matrix read
// transposed, x a K x T one and out an N x T one, BF16 or FP32.
// True when the product ran through cuBLASLt or cuBLAS; false when blas_handle could not
// create one (VRAM headroom exhausted at first use), leaving the caller the SIMT tile path.
bool bf16_cublas_gemm(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (bf16_lt::try_projection(x.data, weight.qdata, out.data, x.ne[1], weight.n,
                                    weight.k, weight.n,
                                    out.dtype == DType::FP32 ? CUDA_R_32F : CUDA_R_16BF,
                                    stream)) {
        return true;
    }
    const cublasHandle_t blas = blas_handle();
    if (blas == nullptr) { return false; }
    if (cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("bf16 linear: cublasSetStream failed");
    }
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t status = cublasGemmEx(
        blas, CUBLAS_OP_T, CUBLAS_OP_N, weight.n, x.ne[1], weight.k, &alpha, weight.qdata,
        CUDA_R_16BF, weight.k, x.data, CUDA_R_16BF, weight.k, &beta, out.data,
        out.dtype == DType::FP32 ? CUDA_R_32F : CUDA_R_16BF, weight.n, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("bf16 linear: cublasGemmEx failed");
    }
    return true;
}

template <int T, class Out>
void launch_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const std::int32_t N = weight.n;
    bf16_general_gemv_kernel<T, Out>
        <<<static_cast<unsigned>((N + kGemvWarps - 1) / kGemvWarps), kGemvWarps * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.qdata), static_cast<Out*>(out.data), N,
            weight.k);
    CUDA_CHECK(cudaGetLastError());
}

template <int T>
void launch_gemv_together(const Tensor& x, const GemvProducts& products,
                          std::int32_t blocks, cudaStream_t stream) {
    bf16_general_gemv_together_kernel<T>
        <<<static_cast<unsigned>(blocks), kGemvWarps * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), products, x.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

// HYV3's BF16 row-reuse kernels: one warp computes RowReuse rows of one projection while each
// phase's activation packs are read once for all of them. They keep the general GEMV's single
// FP32 accumulation chain and XOR reduction, so every output keeps that GEMV's bits. The profile
// keys name the shape family; bands select the widths whose measured Op timings win.
constexpr int kRowReuseMaxTokens = 12;
constexpr int kRowReuseWarps     = 4;
constexpr int kRowReuseRows      = 4;
constexpr int kRowReuseColumns   = kRowReuseWarps * kRowReuseRows;
// The profile keys of the four measured shapes: only a card whose profile names them takes these
// kernels; every other card and every unselected width keeps the GEMV/tile launches above.
constexpr std::string_view kRowReuseSingleKey    = "bf16_fp32_rows/12/2048x768";
constexpr std::string_view kRowReusePairKey      = "bf16_fp32_rows/12/768x2048";
constexpr std::string_view kRowReuseDensePairKey = "bf16_fp32_rows/12/6912x2048";
constexpr std::string_view kRowReuseDenseDownKey = "bf16_bf16_rows/12/2048x6912";

struct Fp32RowsLaunchCounts {
    std::uint64_t down      = 0;
    std::uint64_t pair      = 0;
    std::uint64_t bf16_down = 0;
};
thread_local Fp32RowsLaunchCounts fp32_rows_launch_counts;

static_assert((768 % kRowReuseColumns) == 0 && (2048 % kRowReuseColumns) == 0 &&
              (6912 % kRowReuseColumns) == 0);

// P is 1 (one weight) or 2 (two weights of one activation, one launch: gate and up).
template <int P, int N, int K, int W, int R, int Tokens, class Out>
__global__ __launch_bounds__(W * 32) void bf16_general_row_reuse_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w0,
    const __nv_bfloat16* __restrict__ w1, Out* __restrict__ out0, Out* __restrict__ out1) {
    using G = Bf16Geometry<N, K>;
    using S = Bf16SimtSchedule<W, 1, R, 8, 1, 4, Bf16SimtActivationAccess::WarpPacked,
                               Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 1, 1>;
    static_assert((P == 1 || P == 2) && (N % (W * R)) == 0 && (K % 256) == 0);
    constexpr int kBlocksPerProduct = N / (W * R);
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int row0  = ((static_cast<int>(blockIdx.x) % kBlocksPerProduct) * W + warp) * R;
    const bool second = (P == 2 && static_cast<int>(blockIdx.x) >= kBlocksPerProduct);
    const auto* weight = second ? w1 : w0;
    Out* out           = second ? out1 : out0;
    float accumulators[R][Tokens][1] = {};
    bf16_simt_compute_rows<G, Tokens, S>(x, weight, row0, 0, lane, accumulators);
#pragma unroll
    for (int row = 0; row < R; ++row) {
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            float value = accumulators[row][token][0];
#pragma unroll
            for (int offset = 16; offset; offset >>= 1) {
                value += __shfl_xor_sync(0xffffffffu, value, offset);
            }
            if (lane == 0) {
                Out* destination = out + static_cast<std::int64_t>(token) * N + row0 + row;
                if constexpr (std::is_same_v<Out, float>) {
                    *destination = value;
                } else {
                    *destination = __float2bfloat16_rn(value);
                }
            }
        }
    }
}

template <int P, int N, int K, int W, int R, class Out, int T = 1>
bool launch_row_reuse_width(std::int32_t tokens, const Tensor& x, const void* w0, const void* w1,
                            void* out0, void* out1, cudaStream_t stream) {
    if constexpr (T < kRowReuseMaxTokens) {
        if (tokens != T) {
            return launch_row_reuse_width<P, N, K, W, R, Out, T + 1>(tokens, x, w0, w1, out0, out1,
                                                                     stream);
        }
    }
    constexpr int kBlocks = P * N / (W * R);
    bf16_general_row_reuse_kernel<P, N, K, W, R, T, Out>
        <<<kBlocks, W * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(w0),
            static_cast<const __nv_bfloat16*>(w1), static_cast<Out*>(out0),
            static_cast<Out*>(out1));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// The shared down projection (N=2048, K=768): a full FP32 result.
bool launch_fp32_rows_single(std::int32_t tokens, const Tensor& x, const Weight& weight,
                             Tensor& out, cudaStream_t stream) {
    if (device_route_schedule(kRowReuseSingleKey, tokens) != "rows") { return false; }
    if (tokens < 1 || tokens > kRowReuseMaxTokens || out.dtype != DType::FP32 || weight.n != 2048 ||
        weight.k != 768 || out.ne[0] != 2048 || out.ne[1] != tokens) {
        return false;
    }
    const bool launched = launch_row_reuse_width<1, 2048, 768, kRowReuseWarps, kRowReuseRows,
                                                  float>(
        tokens, x, weight.qdata, nullptr, out.data, nullptr, stream);
    if (launched) { ++fp32_rows_launch_counts.down; }
    return launched;
}

// The dense0 down projection (N=2048, K=6912): a BF16 result.
bool launch_bf16_rows_single(std::int32_t tokens, const Tensor& x, const Weight& weight,
                             Tensor& out, cudaStream_t stream) {
    if (device_route_schedule(kRowReuseDenseDownKey, tokens) != "rows") { return false; }
    if (tokens < 1 || tokens > kRowReuseMaxTokens || out.dtype != DType::BF16 || weight.n != 2048 ||
        weight.k != 6912 || out.ne[0] != 2048 || out.ne[1] != tokens) {
        return false;
    }
    const bool launched =
        launch_row_reuse_width<1, 2048, 6912, kRowReuseWarps, kRowReuseRows, __nv_bfloat16>(
            tokens, x, weight.qdata, nullptr, out.data, nullptr, stream);
    if (launched) { ++fp32_rows_launch_counts.bf16_down; }
    return launched;
}

// The gate/up pairs (two weights into two FP32 tensors, one launch): shared N=768,K=2048 and
// dense0 N=6912,K=2048.
bool launch_fp32_rows_pair(const Tensor& x, std::span<const Bf16VectorProduct> products,
                           cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (tokens < 1 || tokens > kRowReuseMaxTokens || products.size() != 2) { return false; }
    const Bf16VectorProduct& first  = products[0];
    const Bf16VectorProduct& second = products[1];
    const auto full_fp32 = [&](const Bf16VectorProduct& product, std::int32_t n) {
        return product.weight != nullptr && product.out != nullptr && product.row == 0 &&
               product.out->dtype == DType::FP32 && product.weight->n == n &&
               product.weight->k == 2048 && product.out->ne[0] == n &&
               product.out->ne[1] == tokens;
    };
    if (device_route_schedule(kRowReusePairKey, tokens) == "rows" && full_fp32(first, 768) &&
        full_fp32(second, 768)) {
        const bool launched = launch_row_reuse_width<2, 768, 2048, kRowReuseWarps, kRowReuseRows,
                                                       float>(
            tokens, x, first.weight->qdata, second.weight->qdata, first.out->data,
            second.out->data, stream);
        if (launched) { ++fp32_rows_launch_counts.pair; }
        return launched;
    }
    if (device_route_schedule(kRowReuseDensePairKey, tokens) == "rows" &&
        full_fp32(first, 6912) && full_fp32(second, 6912)) {
        const bool launched = launch_row_reuse_width<2, 6912, 2048, kRowReuseWarps, kRowReuseRows,
                                                       float>(
            tokens, x, first.weight->qdata, second.weight->qdata, first.out->data,
            second.out->data, stream);
        if (launched) { ++fp32_rows_launch_counts.pair; }
        return launched;
    }
    return false;
}

// The GEMV form at a runtime width 1..kGemvMaxTokens, each width its own instantiation.
template <class Out, int T = 1>
void launch_gemv_width(std::int32_t tokens, const Tensor& x, const Weight& weight, Tensor& out,
                       cudaStream_t stream) {
    if constexpr (T < kGemvMaxTokens) {
        if (tokens != T) { return launch_gemv_width<Out, T + 1>(tokens, x, weight, out, stream); }
    }
    launch_gemv<T, Out>(x, weight, out, stream);
}

template <int T = 1>
void launch_gemv_together_width(std::int32_t tokens, const Tensor& x,
                                const GemvProducts& products, std::int32_t blocks,
                                cudaStream_t stream) {
    if constexpr (T < kGemvMaxTokens) {
        if (tokens != T) {
            return launch_gemv_together_width<T + 1>(tokens, x, products, blocks, stream);
        }
    }
    launch_gemv_together<T>(x, products, blocks, stream);
}

bool aligned16(const void* pointer) { return reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0; }

// Runtime-shape bf16 GEMM used for every linear projection the specialised bf16 kernels do not
// tile and every FP32 result. x is [tokens, k], weight is [n, k] row-major, and out is [tokens, n]
// token-major, matching the contiguous layout the specialised kernels produce.
template <class Out>
void bf16_general_gemm_as(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const std::int32_t N = weight.n;
    const std::int32_t K = weight.k;
    const std::int32_t T = x.ne[1];
    // cuBLAS while a handle exists; without one, fall through to the SIMT tile kernel below.
    if (T >= kCublasMinTokens && bf16_cublas_gemm(x, weight, out, stream)) { return; }
    if (T <= kGemvMaxTokens && K % 8 == 0 && aligned16(x.data) && aligned16(weight.qdata)) {
        if constexpr (std::is_same_v<Out, float>) {
            if (launch_fp32_rows_single(T, x, weight, out, stream)) { return; }
        } else {
            if (launch_bf16_rows_single(T, x, weight, out, stream)) { return; }
        }
        return launch_gemv_width<Out>(T, x, weight, out, stream);
    }
    const dim3 grid(static_cast<unsigned>((N + kTileN - 1) / kTileN),
                    static_cast<unsigned>((T + kTileT - 1) / kTileT));
    bf16_general_gemm_kernel<Out><<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.qdata),
        static_cast<Out*>(out.data), N, K, T);
    CUDA_CHECK(cudaGetLastError());
}

void bf16_general_gemm(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (out.dtype == DType::FP32) { return bf16_general_gemm_as<float>(x, weight, out, stream); }
    bf16_general_gemm_as<__nv_bfloat16>(x, weight, out, stream);
}

} // namespace

std::uint64_t bf16_fp32_rows_launch_count(Bf16Fp32RowsKernel kernel) noexcept {
    switch (kernel) {
    case Bf16Fp32RowsKernel::Down: return fp32_rows_launch_counts.down;
    case Bf16Fp32RowsKernel::Pair: return fp32_rows_launch_counts.pair;
    case Bf16Fp32RowsKernel::Bf16Down: return fp32_rows_launch_counts.bf16_down;
    }
    return 0;
}

void reset_bf16_fp32_rows_launch_counts() noexcept { fp32_rows_launch_counts = {}; }

bool bf16_general_vector(const Tensor& x, const Weight& weight) {
    const std::int32_t T = x.ne[1];
    return T < kCublasMinTokens && T <= kGemvMaxTokens && weight.k % 8 == 0 &&
           aligned16(x.data) && aligned16(weight.qdata);
}

bool bf16_general_vector_columns(const Weight& weight, std::int32_t columns) {
    return columns < kCublasMinTokens && columns <= kGemvMaxTokens && weight.k % 8 == 0 &&
           aligned16(weight.qdata);
}

void bf16_general_vector_together(const Tensor& x, std::span<const Bf16VectorProduct> products,
                                  cudaStream_t stream) {
    if (products.empty()) { return; }
    for (const Bf16VectorProduct& product : products) {
        if ((product.out->dtype != DType::BF16 && product.out->dtype != DType::FP32) ||
            product.row < 0 || product.row > product.out->ne[0] ||
            product.weight->n > product.out->ne[0] - product.row || product.weight->k != x.ne[0] ||
            !bf16_general_vector(x, *product.weight)) {
            throw std::invalid_argument("bf16 vector products: a product outside the GEMV form");
        }
    }
    if (launch_fp32_rows_pair(x, products, stream)) { return; }
    for (std::size_t first = 0; first < products.size(); first += kGemvTogether) {
        GemvProducts launch{};
        std::int32_t blocks = 0;
        for (std::size_t i = first; i < products.size() && launch.count < kGemvTogether; ++i) {
            const Bf16VectorProduct& product = products[i];
            launch.weight[launch.count] = static_cast<const __nv_bfloat16*>(product.weight->qdata);
            launch.out[launch.count] = static_cast<std::byte*>(product.out->data) +
                                       std::size_t(product.row) * dtype_size(product.out->dtype);
            launch.fp32[launch.count] = product.out->dtype == DType::FP32;
            launch.n[launch.count]      = product.weight->n;
            launch.out_stride[launch.count]  = product.out->ne[0];
            launch.first_block[launch.count] = blocks;
            blocks += (product.weight->n + kGemvWarps - 1) / kGemvWarps;
            ++launch.count;
        }
        launch_gemv_together_width(x.ne[1], x, launch, blocks, stream);
    }
}

[[nodiscard]] Bf16Launch select_bf16_general_launch(std::int32_t tokens) {
    (void)tokens;
    return &bf16_general_gemm;
}

} // namespace ninfer::ops::detail
