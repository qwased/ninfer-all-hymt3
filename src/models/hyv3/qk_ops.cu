#include "models/hyv3/qk_ops.h"

#include "core/device_launch.h"
#include "ops/kernel/rmsnorm.cuh"
#include "ops/kernel/rope.cuh"

#include <cstdint>

namespace ninfer::models::hyv3 {
namespace {

constexpr int kHeadDim    = 128;
constexpr int kHalf       = kHeadDim / 2;
constexpr int kQueryHeads = 32;
constexpr int kKvHeads    = 4;
constexpr int kRows       = kQueryHeads + kKvHeads;
// The RoPE table's 64 pairs take half a block; the row work takes all four warps.
constexpr int kBlock      = 128;
constexpr int kWarps      = kBlock / 32;
constexpr unsigned kFull  = 0xffffffffu;
// Decode-sized launches split the 36 rows over this many head groups, one warp a row. Each block
// repeats the 64-angle preparation, which a token's few rows amortize poorly once the batch is
// wide; the dispatcher keeps the one-block-per-token kernel past kSplitMaxTokens. Measured on
// sm_120a, the split kernel is 0.88x the original at 256 tokens and 1.16x at 512.
constexpr int kSplitHeadGroup = 6;
constexpr int kSplitBlock     = kSplitHeadGroup * 32;
constexpr int kSplitMaxTokens = 256;

// One (head, token) row of the query or key projection: the normed row as the BF16 values
// ops::rmsnorm would store, rotated by the token's angles. The sum is the generic norm kernel's:
// one slot per element (the upper half of its 256 slots hold zero) folded by 128, 64, 32, ..., so a
// warp's four elements a lane fold the same terms in the same order -- (x[i]^2 + x[i+64]^2) +
// (x[i+32]^2 + x[i+96]^2) -- and the shuffle halving over 16, 8, 4, 2, 1 is that same tree over
// lanes. Both lanes of a rotated pair hold their two members, so the rotation stays in the warp.
__device__ __forceinline__ void norm_and_rotate(const __nv_bfloat16* __restrict__ in,
                                                __nv_bfloat16* __restrict__ out,
                                                const float* __restrict__ weight, float epsilon,
                                                int lane, const float* cos_cache,
                                                const float* sin_cache) {
    const float x0 = __bfloat162float(in[lane]);
    const float x1 = __bfloat162float(in[lane + 32]);
    const float x2 = __bfloat162float(in[lane + 64]);
    const float x3 = __bfloat162float(in[lane + 96]);
    float sum = (x0 * x0 + x2 * x2) + (x1 * x1 + x3 * x3);
    sum += __shfl_down_sync(kFull, sum, 16);
    sum += __shfl_down_sync(kFull, sum, 8);
    sum += __shfl_down_sync(kFull, sum, 4);
    sum += __shfl_down_sync(kFull, sum, 2);
    sum += __shfl_down_sync(kFull, sum, 1);
    const float inv =
        __shfl_sync(kFull, rsqrtf(sum / static_cast<float>(kHeadDim) + epsilon), 0);
    const auto normed = [&](int index, float x) {
        return __bfloat162float(__float2bfloat16_rn(
            ops::rmsnorm_epilogue<ops::RmsEpilogue::Plain>(x, inv, weight[index], 0.0F)));
    };
    {
        const float first  = normed(lane, x0);
        const float second = normed(lane + kHalf, x2);
        const float c      = cos_cache[lane];
        const float s      = sin_cache[lane];
        out[lane]          = __float2bfloat16_rn(first * c - second * s);
        out[lane + kHalf]  = __float2bfloat16_rn(second * c + first * s);
    }
    {
        const float first     = normed(lane + 32, x1);
        const float second    = normed(lane + 32 + kHalf, x3);
        const float c         = cos_cache[lane + 32];
        const float s         = sin_cache[lane + 32];
        out[lane + 32]        = __float2bfloat16_rn(first * c - second * s);
        out[lane + 32 + kHalf] = __float2bfloat16_rn(second * c + first * s);
    }
}

struct Arguments {
    const std::int32_t* positions;
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const float* q_weight;
    const float* k_weight;
    __nv_bfloat16* normalized_q;
    __nv_bfloat16* normalized_k;
    std::int64_t q_token_stride;
    std::int64_t k_token_stride;
    float epsilon;
    float theta;
    int tokens;
};

__global__ __launch_bounds__(kBlock) void prepare_qk_kernel(Arguments args) {
    const int token = static_cast<int>(blockIdx.x);
    if (token >= args.tokens) { return; }
    __shared__ float cos_cache[ops::kRopeMaxHalf];
    __shared__ float sin_cache[ops::kRopeMaxHalf];
    if (threadIdx.x < static_cast<unsigned>(kHalf)) {
        const int pair = static_cast<int>(threadIdx.x);
        ops::text1d_rope_sincos(args.positions, args.tokens, token, pair, kHeadDim, kHeadDim,
                                args.theta, &sin_cache[pair], &cos_cache[pair]);
    }
    __syncthreads();
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    for (int combined = warp; combined < kRows; combined += kWarps) {
        const bool is_q        = combined < kQueryHeads;
        const int head         = is_q ? combined : combined - kQueryHeads;
        const std::int64_t row = static_cast<std::int64_t>(token) *
                                     (is_q ? args.q_token_stride : args.k_token_stride) +
                                 static_cast<std::int64_t>(head) * kHeadDim;
        norm_and_rotate(is_q ? args.q + row : args.k + row,
                        is_q ? args.normalized_q + row : args.normalized_k + row,
                        is_q ? args.q_weight : args.k_weight, args.epsilon, lane, cos_cache,
                        sin_cache);
    }
}

// One block per (token, group of HeadsPerBlock rows): the grid is kGroups * tokens blocks, block 0
// of a token taking rows [0, HeadsPerBlock). A row is still one warp with the same reduction and
// rotation, so every output byte is the one prepare_qk_kernel writes. The group is the fastest
// grid dimension so a token's groups land on neighbouring multiprocessors.
template <int HeadsPerBlock>
__global__ __launch_bounds__(HeadsPerBlock * 32) void prepare_qk_split_kernel(Arguments args) {
    constexpr int kGroups = (kRows + HeadsPerBlock - 1) / HeadsPerBlock;
    const int token       = static_cast<int>(blockIdx.x) / kGroups;
    const int head_group  = static_cast<int>(blockIdx.x) % kGroups;
    if (token >= args.tokens) { return; }
    __shared__ float cos_cache[ops::kRopeMaxHalf];
    __shared__ float sin_cache[ops::kRopeMaxHalf];
    if (threadIdx.x < static_cast<unsigned>(kHalf)) {
        const int pair = static_cast<int>(threadIdx.x);
        ops::text1d_rope_sincos(args.positions, args.tokens, token, pair, kHeadDim, kHeadDim,
                                args.theta, &sin_cache[pair], &cos_cache[pair]);
    }
    __syncthreads();
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int local_head = static_cast<int>(threadIdx.x) >> 5;
    const int combined   = head_group * HeadsPerBlock + local_head;
    if (local_head >= HeadsPerBlock || combined >= kRows) { return; }
    const bool is_q        = combined < kQueryHeads;
    const int head         = is_q ? combined : combined - kQueryHeads;
    const std::int64_t row = static_cast<std::int64_t>(token) *
                                 (is_q ? args.q_token_stride : args.k_token_stride) +
                             static_cast<std::int64_t>(head) * kHeadDim;
    norm_and_rotate(is_q ? args.q + row : args.k + row,
                    is_q ? args.normalized_q + row : args.normalized_k + row,
                    is_q ? args.q_weight : args.k_weight, args.epsilon, lane, cos_cache,
                    sin_cache);
}

} // namespace

void prepare_qk_rows(const Tensor& positions, float epsilon, float theta, const Tensor& q,
                     const Tensor& k, const Tensor& q_norm, const Tensor& k_norm,
                     Tensor& normalized_q, Tensor& normalized_k, cudaStream_t stream) {
    Arguments args{
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const float*>(q_norm.data),
        static_cast<const float*>(k_norm.data),
        static_cast<__nv_bfloat16*>(normalized_q.data),
        static_cast<__nv_bfloat16*>(normalized_k.data),
        static_cast<std::int64_t>(q.ne[0]) * q.ne[1],
        static_cast<std::int64_t>(k.ne[0]) * k.ne[1],
        epsilon,
        theta,
        static_cast<int>(positions.ne[0])};
    if (args.tokens <= kSplitMaxTokens) {
        constexpr int kGroups = (kRows + kSplitHeadGroup - 1) / kSplitHeadGroup;
        prepare_qk_split_kernel<kSplitHeadGroup>
            <<<static_cast<unsigned>(kGroups * args.tokens), kSplitBlock, 0, stream>>>(args);
    } else {
        prepare_qk_kernel<<<static_cast<unsigned>(args.tokens), kBlock, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::hyv3