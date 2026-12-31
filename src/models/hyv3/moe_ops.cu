#include "models/hyv3/moe_ops.h"
#include "ops/common/device_route_lookup.h"
#include "ops/common/math.cuh"
#include "ops/linear/gguf/matrix_activation.cuh"
#include "ops/linear/gguf/moe_sort_body.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::models::hyv3 {
namespace {
// One warp owns a token. Keep four scores per lane and remove just the
// winning entry each round. Only the ordering uses the correction bias.
__device__ __forceinline__ void route_token(int token, int lane, const float* logits,
                                            const float* bias, float scaling,
                                            std::int32_t* ids, float* weights) {
    constexpr unsigned all = 0xffffffffU;
    float probability[4], selection[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e         = lane + 32 * i;
        const float x       = logits[e + std::int64_t(token) * 128];
        const float sigmoid = 1.0F / (1.0F + expf(-x));
        // The deployed CUDA sigmoid flushes subnormal probabilities to zero.
        probability[i] = sigmoid < 0x1p-126F ? 0.0F : sigmoid;
        selection[i]   = fmaxf(probability[i] + bias[e], -FLT_MAX);
    }
    float sum = 0.0F, chosen = 0.0F;
    int index = 0;
    for (int rank = 0; rank < 8; ++rank) {
        int best      = lane;
        float maximum = selection[0];
#pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (selection[i] > maximum) {
                maximum = selection[i];
                best    = lane + 32 * i;
            }
        }
#pragma unroll
        for (int stride = 16; stride; stride /= 2) {
            const auto other = __shfl_xor_sync(all, maximum, stride);
            const auto id    = __shfl_xor_sync(all, best, stride);
            if (other > maximum || (other == maximum && id < best)) {
                maximum = other;
                best    = id;
            }
        }
        float value = 0.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (best == lane + 32 * i) {
                value        = probability[i];
                selection[i] = -CUDART_INF_F;
            }
        }
        value = __shfl_sync(all, value, best & 31);
        sum += value;
        if (lane == rank) {
            chosen = value;
            index  = best;
        }
    }
    // Any positive mass is normalized, including tiny nonzero sigmoid tails.
    if (lane < 8) {
        const auto offset = std::int64_t(token) * 8 + lane;
        ids[offset]       = index;
        weights[offset]   = chosen / (sum > 0.0F ? sum : 1.0F) * scaling;
    }
}

__global__ void route_kernel(const float* logits, const float* bias, float scaling,
                             std::int32_t* ids, float* weights) {
    route_token(blockIdx.x, threadIdx.x, logits, bias, scaling, ids, weights);
}

// Decode widths whose route phase fits the fused block: 12 warps cover 12 tokens in one pass.
constexpr int kFusedRouteTokens  = 12;
constexpr int kFusedRouteThreads = 384;

// One block: the first `tokens` warps run route_token, then the whole block groups the pairs by
// expert into the caller's routing workspace. The sort body is ggml_bridge's own (shared through
// moe_sort_body.cuh). This vector-only path does not materialize matrix tiles.
__launch_bounds__(kFusedRouteThreads) __global__
    void fused_route_sort_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                 float scaling, int tokens, std::int32_t* __restrict__ ids,
                                 float* __restrict__ weights, int experts, int pairs,
                                 ops::gguf::MoeRouting routing) {
    constexpr int Warps = kFusedRouteThreads / 32;
    const int warp      = int(threadIdx.x) >> 5;
    const int lane      = int(threadIdx.x) & 31;
    for (int token = warp; token < tokens; token += Warps) {
        route_token(token, lane, logits, bias, scaling, ids, weights);
    }
    __syncthreads();
    ops::gguf::detail::moe_sort_body<kFusedRouteThreads, false>(
        ids, pairs, experts, const_cast<std::int32_t*>(routing.bounds),
        const_cast<std::int32_t*>(routing.sorted), const_cast<std::int32_t*>(routing.active),
        const_cast<std::int32_t*>(routing.active_count),
        nullptr, nullptr, 0, -1, nullptr, nullptr, nullptr, nullptr);
}

bool shaped(const Tensor& t, DType type, int x, int y) {
    return t.dtype == type && t.data && t.is_contiguous() && t.ne[0] == x && t.ne[1] == y &&
           t.ne[2] == 1 && t.ne[3] == 1;
}
} // namespace

bool route_moe(const Tensor& logits, const Tensor& bias, std::int32_t top_k, float router_scaling,
               Tensor& ids, Tensor& weights, void* routing, cudaStream_t stream) {
    const int experts = logits.ne[0], tokens = logits.ne[1];
    if (!shaped(logits, DType::FP32, experts, tokens) || !shaped(bias, DType::FP32, experts, 1) ||
        tokens <= 0 || experts != 128 || top_k != 8 || !shaped(ids, DType::I32, top_k, tokens) ||
        !shaped(weights, DType::FP32, top_k, tokens) || !std::isfinite(router_scaling) ||
        router_scaling <= 0)
        throw std::invalid_argument(
            "HYV3 route_moe expects 128 experts, top-8, FP32 logits/bias/weights and I32 IDs");
    if (routing != nullptr && tokens <= kFusedRouteTokens) {
        const int pairs = tokens * 8;
        const auto view = ops::gguf::moe_sorted_routes(routing, pairs, experts);
        fused_route_sort_kernel<<<1, kFusedRouteThreads, 2 * experts * sizeof(int), stream>>>(
            static_cast<const float*>(logits.data), static_cast<const float*>(bias.data),
            router_scaling, tokens, static_cast<std::int32_t*>(ids.data),
            static_cast<float*>(weights.data), experts, pairs, view);
        return true;
    }
    route_kernel<<<tokens, 32, 0, stream>>>(
        static_cast<const float*>(logits.data), static_cast<const float*>(bias.data),
        router_scaling, static_cast<std::int32_t*>(ids.data), static_cast<float*>(weights.data));
    return false;
}

namespace {
__global__ void logits_kernel(const __nv_bfloat16* x, const float* router, int hidden, int experts,
                              float* out) {
    const int expert = blockIdx.x, token = blockIdx.y;
    float sum = 0.0F;
    for (int k = threadIdx.x; k < hidden; k += blockDim.x) {
        sum = fmaf(__bfloat162float(x[k + std::int64_t(token) * hidden]),
                   router[k + std::int64_t(expert) * hidden], sum);
    }
    __shared__ float sums[128];
    sums[threadIdx.x] = sum;
    __syncthreads();
    // Preserve the original stride-halving FP32 reduction tree in one warp.
    if (threadIdx.x < 32) {
        const int x0 = threadIdx.x;
        sum          = (sums[x0] + sums[x0 + 64]) + (sums[x0 + 32] + sums[x0 + 96]);
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffffU, sum, offset);
        }
        if (x0 == 0) { out[expert + std::int64_t(token) * experts] = sum; }
    }
}

#include "router_tile.cuh"

// The routed experts' middle values, read straight from the gate/up product: work.rows holds one
// pair's 2*width FP32 values as gate at d and up at width + d. Each value is rounded once to
// BF16, as the two-pass path did when it wrote the middle plane, so the activation that follows
// keeps the same bytes. This is the matrix route's SiLU; the vector route uses
// gguf::moe_vector_swiglu.
struct RoutedSwiGLU {
    const float* __restrict__ gate_up;
    int width;

    __device__ __forceinline__ float one(float gate, float up) const {
        return __bfloat162float(__float2bfloat16_rn(ops::silu(gate) * up));
    }
    __device__ __forceinline__ float4 operator()(int pair, int i0) const {
        const float* row = gate_up + std::int64_t(pair) * 2 * width;
        const float4 g   = *reinterpret_cast<const float4*>(row + i0);
        const float4 u   = *reinterpret_cast<const float4*>(row + width + i0);
        return make_float4(one(g.x, u.x), one(g.y, u.y), one(g.z, u.z), one(g.w, u.w));
    }
};

__global__ void residual_kernel(const unsigned long long* fixed, const float* shared,
                                std::int64_t count, __nv_bfloat16* residual) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float routed = float(static_cast<long long>(fixed[i])) * 0x1p-32F;
        residual[i] = __float2bfloat16_rn(__bfloat162float(residual[i]) + (routed + shared[i]));
    }
}
} // namespace

void router_logits(const Tensor& input, const Tensor& router, Tensor& logits, cudaStream_t stream) {
    const int hidden = input.ne[0], tokens = input.ne[1], experts = router.ne[1];
    if (!shaped(input, DType::BF16, hidden, tokens) ||
        !shaped(router, DType::FP32, hidden, experts) || hidden != 2048 || experts != 128 ||
        tokens <= 0 || tokens > 2048 || !shaped(logits, DType::FP32, experts, tokens)) {
        throw std::invalid_argument(
            "HYV3 router requires BF16 [2048,T], FP32 [2048,128] and [128,T]");
    }
    // The device profile names the tile from the measured crossover on that part; other
    // devices, and widths below it, keep the one-token-per-block kernel.
    if (ops::device_route_schedule(kRouterRouteKey, tokens) == kRouterTileSchedule) {
        launch_logits_tile<4>(input, router, logits, stream);
    } else {
        logits_kernel<<<dim3(experts, tokens), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input.data),
            static_cast<const float*>(router.data), hidden, experts,
            static_cast<float*>(logits.data));
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("HYV3 router logits launch failed: ") +
                                 cudaGetErrorString(error));
    }
}

void expert_middle_activation(ops::gguf::GgmlType down_type, const ops::gguf::MoeRouting& routing,
                              const float* gate_up, std::int32_t width, std::int32_t pairs,
                              void* activation, cudaStream_t stream) {
    if (!gate_up || !activation || width != 768 || pairs <= 0) {
        throw std::invalid_argument(
            "HYV3 routed middle activation requires width 768 and positive pairs");
    }
    // The plan matches the one moe_matrix_product selects for the down product (a4 = false).
    ops::gguf::quantize_moe_glu_activation(
        ops::gguf::moe_matrix_activation(down_type, width, false), routing, pairs,
        RoutedSwiGLU{gate_up, width}, activation, stream);
}

void ffn_residual(const void* routed_fixed, const Tensor& shared, Tensor& residual,
                  cudaStream_t stream) {
    if (!routed_fixed || residual.ne[0] != 2048 ||
        !shaped(residual, DType::BF16, residual.ne[0], residual.ne[1]) ||
        !shaped(shared, DType::FP32, residual.ne[0], residual.ne[1])) {
        throw std::invalid_argument(
            "HYV3 MoE residual requires fixed [2048,T], FP32 shared and BF16 residual");
    }
    const auto count = residual.numel();
    residual_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<const unsigned long long*>(routed_fixed),
        static_cast<const float*>(shared.data), count, static_cast<__nv_bfloat16*>(residual.data));
}
} // namespace ninfer::models::hyv3
