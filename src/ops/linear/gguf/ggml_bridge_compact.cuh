#pragma once

#include "../../common/device_tier.h"
#include "ggml_bridge_vec.cuh"

namespace ninfer::ops::gguf::detail {

inline constexpr char kSinglePairQ3KUpRoute[] = "gguf_moe_gate_up/q3_k/768x2048";

// A warp takes R gate/up pairs (2 by default, or 4 for single-request T=1 to halve redundant
// activation loads) or four down rows. Two columns can share a decode of each block. Keep a
// 768-wide down row in lanes 0..23 (the 2048-wide up row uses all 32 lanes) to avoid the shuffles
// that redistribute slices across rows in the generic kernel. `Up` selects the fused gate/up path
// or the weighted down path; it is explicit so a type can be used on either side (Q3_K and IQ2_S
// occur as routed gate/up and as routed down).
// `MinBlocks` is the kernel's minimum blocks per SM. Q3_K gate/up takes 6 (80 registers, no
// spill) so the 127-register form's 4 blocks/SM becomes 6: the kernel is latency-bound, not
// bandwidth-bound (ncu on an RTX 5070 Ti at 7 tokens: DRAM 58.7%, long scoreboard 51.7%), and the
// occupancy cut measured 10-19% faster on every 7/8-token scenario at bit-identical outputs.
// Other instantiations keep the compiler's choice (1).
template <ggml_type type, bool Up, int R = (Up ? 2 : 4), int T = 2, int MinBlocks = 1>
__launch_bounds__(128, MinBlocks) __global__ void compact_expert_kernel(MoeVecArgs p) {
    ninfer::pdl::arch_enter();
    using D = vec::Decoder<type>;
    static_assert(D::kBlockElems == 256);
    static_assert(D::kBlockBytes % 2 == 0);
    static_assert(Up ? (R == 2 || R == 4) : R == 4);
    static_assert(T == 1 || T == 2);
    constexpr int W = 4;
    constexpr int K = Up ? 2048 : 768, N = Up ? 768 : 2048, RB = K / 256 * D::kBlockBytes,
                  S = K / 32, H = Up ? 2 : 1;
    static_assert(K % D::kBlockElems == 0);
    if (int(blockIdx.y) >= *p.active_count) return;
    const unsigned* grid = D::table();
    const int expert = p.active[blockIdx.y], last = p.bounds[expert + 1], lane = threadIdx.x % 32;
    const int row              = (blockIdx.x * W + threadIdx.x / 32) * R;
    const unsigned char* first = p.first[expert] + row * RB;
    const unsigned char* second = nullptr;
    if constexpr (Up) { second = p.second[expert] + row * RB; }
    for (int start = p.bounds[expert]; start < last; start += T) {
        const int n = min(T, last - start);
        int pair[T], col[T];
#pragma unroll
        for (int j = 0; j < T; j++) {
            pair[j] = p.sorted[start + min(j, n - 1)];
            col[j]  = Up ? pair[j] / 8 : pair[j];
        }
        // Preserve the vector product's reduction tree and its BF16 and fixed-point stores.
        float sums[R * H][T] = {};
#pragma unroll
        for (int it = 0; it < (S + 31) / 32; it++) {
            const int s = lane + 32 * it;
            if (s < S) {
                int a[T][8];
                float2 ds[T];
#pragma unroll
                for (int j = 0; j < T; j++) {
                    if (j >= n) break;
                    const int idx = col[j] * S + s;
                    ds[j]         = __half22float2(p.ds[idx]);
                    auto x        = reinterpret_cast<const int4*>(p.qs + 32 * idx);
                    const int4 a0 = x[0], a1 = x[1];
                    a[j][0] = a0.x;
                    a[j][1] = a0.y;
                    a[j][2] = a0.z;
                    a[j][3] = a0.w;
                    a[j][4] = a1.x;
                    a[j][5] = a1.y;
                    a[j][6] = a1.z;
                    a[j][7] = a1.w;
                }
#pragma unroll
                for (int r = 0; r < R * H; r++) {
                    vec::Slice sl;
                    D::decode(((r % H) ? second : first) + r / H * RB + s / 8 * D::kBlockBytes,
                              s % 8, grid, sl);
#pragma unroll
                    for (int j = 0; j < T; j++) {
                        if (j >= n) break;
                        sums[r][j] += D::dot(sl, a[j], ds[j].x, ds[j].y);
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < T; j++) {
            if (j >= n) break;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
                for (int r = 0; r < R * H; r++)
                    sums[r][j] += __shfl_xor_sync(0xffffffffu, sums[r][j], o);
            }
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < R; r++) {
                    if constexpr (Up)
                        p.out_bf16[pair[j] * N + row + r] = __float2bfloat16(
                            vec_gate(sums[2 * r][j], p.activation) * sums[2 * r + 1][j]);
                    else
                        atomicAdd(p.weighted + pair[j] / 8 * N + row + r,
                                  static_cast<unsigned long long>(
                                      ninfer::ops::fixed_product(sums[r][j], p.weights[pair[j]])));
                }
            }
        }
    }
}

// Down-projection specialization for K=768 (S=24 slices): three warps (96 threads) pack four rows
// of 24 slices with zero idle lanes, processing G=8 row groups (32 rows) per block. Partial sums
// reduce in shared memory with the exact 16->8->4->2->1 butterfly tree of the 32-lane warp shuffle
// (with lanes 24..31 treated as zero), preserving bit-exact parity with gguf_expert_cpu.
// Scalarize pair0/pair1 so the runtime reduction loop does not spill pair[2] to local memory.
// High-pair IQ3_S batches can stage the raw 2 KiB iq3s_grid LUT in shared memory (zero unpack).
template <ggml_type type, bool UseSmemLut = false>
__launch_bounds__(96) __global__ void compact_expert_down_3w_kernel(MoeVecArgs p) {
    ninfer::pdl::arch_enter();
    using D           = vec::Decoder<type>;
    constexpr int T = 2, G = 8, Rows = 4 * G;
    static_assert(T == 2);
    static_assert(D::kBlockElems == 256);
    static_assert(D::kBlockBytes % 2 == 0);
    static_assert(!UseSmemLut || (type == GGML_TYPE_IQ3_S && D::kTableWords == 512));
    constexpr int K = 768, N = 2048, RB = K / 256 * D::kBlockBytes, S = K / 32;
    static_assert(K % D::kBlockElems == 0);
    static_assert(S == 24);
    if (int(blockIdx.y) >= *p.active_count) return;
    const int tid        = threadIdx.x;
    const unsigned* grid = D::table();
    if constexpr (UseSmemLut) {
        __shared__ unsigned s_grid[D::kTableWords];
        for (int idx = tid; idx < D::kTableWords; idx += 96) { s_grid[idx] = grid[idx]; }
        __syncthreads();
        grid = s_grid;
    }
    const int r_loc = tid / S, s = tid % S;
    const int expert = p.active[blockIdx.y], last = p.bounds[expert + 1];
    const int row_base         = int(blockIdx.x) * Rows;
    const unsigned char* first = p.first[expert] + (row_base + r_loc) * RB;
    __shared__ float s_red[T][Rows][S];
    for (int start = p.bounds[expert]; start < last; start += T) {
        const int n = min(T, last - start);
        int pair0 = 0, pair1 = 0, a[T][8];
        float2 ds[T];
#pragma unroll
        for (int j = 0; j < T; j++) {
            const int pj = p.sorted[start + min(j, n - 1)];
            if (j == 0) {
                pair0 = pj;
            } else {
                pair1 = pj;
            }
            if (j < n) {
                const int idx = pj * S + s;
                ds[j]         = __half22float2(p.ds[idx]);
                auto x        = reinterpret_cast<const int4*>(p.qs + 32 * idx);
                const int4 a0 = x[0], a1 = x[1];
                a[j][0] = a0.x;
                a[j][1] = a0.y;
                a[j][2] = a0.z;
                a[j][3] = a0.w;
                a[j][4] = a1.x;
                a[j][5] = a1.y;
                a[j][6] = a1.z;
                a[j][7] = a1.w;
            }
        }
#pragma unroll
        for (int g = 0; g < G; g++) {
            vec::Slice sl;
            D::decode(first + (g * 4) * RB + s / 8 * D::kBlockBytes, s % 8, grid, sl);
#pragma unroll
            for (int j = 0; j < T; j++) {
                if (j >= n) break;
                s_red[j][g * 4 + r_loc][s] = D::dot(sl, a[j], ds[j].x, ds[j].y);
            }
        }
        __syncthreads();
        for (int idx = tid; idx < Rows * n; idx += 96) {
            const int j        = idx / Rows;
            const int r        = idx % Rows;
            const int pj       = (j == 0) ? pair0 : pair1;
            const float* row_s = s_red[j][r];
            float v[8];
#pragma unroll
            for (int i = 0; i < 8; i++) v[i] = (row_s[i] + row_s[i + 16]) + row_s[i + 8];
#pragma unroll
            for (int i = 0; i < 4; i++) v[i] += v[i + 4];
            v[0] += v[2];
            v[1] += v[3];
            v[0] += v[1];
            atomicAdd(p.weighted + pj / 8 * N + row_base + r,
                      static_cast<unsigned long long>(
                          ninfer::ops::fixed_product(v[0], p.weights[pj])));
        }
        __syncthreads();
    }
}

template <ggml_type Type, int Rows>
__device__ __forceinline__ void single_pair_rows(MoeVecArgs p, int expert, int pair, int row) {
    using D = vec::Decoder<Type>;
    constexpr int row_bytes = 8 * D::kBlockBytes;
    const int lane = threadIdx.x % 32;
    float sum[Rows][2] = {};
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int slice = lane + 32 * pass;
        const auto scale = __half22float2(p.ds[slice]);
        const auto* values = reinterpret_cast<const int4*>(p.qs) + 2 * slice;
        const auto low = values[0], high = values[1];
        const int packed[] = {low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w};
#pragma unroll
        for (int inner = 0; inner < Rows; ++inner) {
            const int offset = (row + inner) * row_bytes + slice / 8 * D::kBlockBytes;
            vec::Slice decoded;
            D::decode(p.first[expert] + offset, slice % 8, D::table(), decoded);
            sum[inner][0] += D::dot(decoded, packed, scale.x, scale.y);
            D::decode(p.second[expert] + offset, slice % 8, D::table(), decoded);
            sum[inner][1] += D::dot(decoded, packed, scale.x, scale.y);
        }
    }
#pragma unroll
    for (int stride = 16; stride; stride /= 2)
#pragma unroll
        for (int inner = 0; inner < Rows; ++inner) {
            sum[inner][0] += __shfl_xor_sync(0xffffffff, sum[inner][0], stride);
            sum[inner][1] += __shfl_xor_sync(0xffffffff, sum[inner][1], stride);
        }
    if (!lane)
#pragma unroll
        for (int inner = 0; inner < Rows; ++inner)
            p.out_bf16[pair * 768 + row + inner] = __float2bfloat16(vec_gate(sum[inner][0], p.activation) * sum[inner][1]);
}

template <ggml_type Type, int Rows>
__device__ __noinline__ void repeat_pair_rows(MoeVecArgs p, int expert, int first, int last,
                                             int row) {
    for (int offset = first; offset < last; ++offset) {
        single_pair_rows<Type, Rows>(p, expert, p.sorted[offset], row);
    }
}

template <ggml_type Type, int Warps, int Rows>
__launch_bounds__(Warps * 32) __global__ void single_pair_up(MoeVecArgs p) {
    ninfer::pdl::arch_enter();
    if (int(blockIdx.y) >= *p.active_count) return;
    const int expert = p.active[blockIdx.y];
    const int first = p.bounds[expert], last = p.bounds[expert + 1];
    const int row = (blockIdx.x * Warps + threadIdx.x / 32) * Rows;
    if (first + 1 == last) {
        single_pair_rows<Type, Rows>(p, expert, p.sorted[first], row);
    } else {
        repeat_pair_rows<Type, Rows>(p, expert, first, last, row);
    }
}

inline bool compact_expert_product(GgmlType type, const MoeVecArgs& p, int active, int chunk,
                                   cudaStream_t stream) {
    if (p.pairs > 16 * 8 || active < 1 || active > 128 || (chunk != 1 && chunk != 2)) {
        return false;
    }
    // Each block has four warps, each taking R rows of one expert: R == 2 is two gate/up pairs,
    // R == 4 is four down rows (or four gate/up pairs in the single-token T == 1 form). p.rows
    // must therefore be a multiple of 4 * R. The expert banks are 16-byte aligned where the model
    // binds them (model.cpp checks every bank's first byte and size); the decoders need 2-byte
    // (Q3_K, IQ2_S) or 4-byte (Q4_K, IQ3_S) block alignment, which that base and these block/row
    // strides keep.
    const auto run_up = [&]<ggml_type Type>() {
        using D = vec::Decoder<Type>;
        if (p.row_bytes != p.k / 256 * D::kBlockBytes) { return false; }
        // p.pairs <= 8 guards single-token callers when non-HYV3 paths or tests pass chunk == 1
        // with pairs > 8, where T == 1 (<4, 1>) is much slower than <2, 2>.
        if (chunk == 1 && p.pairs <= 8) {
            static_assert(768 % (4 * 4) == 0);
            if (p.rows % (4 * 4) != 0) { return false; }
            ninfer::pdl::launch_arch(dim3(p.rows / (4 * 4), active), 128, 0, stream,
                                     compact_expert_kernel<Type, true, 4, 1>, p);
        } else {
            static_assert(768 % (4 * 2) == 0);
            if (p.rows % (4 * 2) != 0) { return false; }
            constexpr int kMinBlocks = Type == GGML_TYPE_Q3_K ? 6 : 1;
            ninfer::pdl::launch_arch(dim3(p.rows / (4 * 2), active), 128, 0, stream,
                                     compact_expert_kernel<Type, true, 2, 2, kMinBlocks>, p);
        }
        check(cudaGetLastError(), "compact expert product launch");
        return true;
    };
    if (p.second && p.k == 2048 && p.rows == 768 && p.column_group == 8) {
        switch (type) {
        case GgmlType::IQ2_S: return run_up.template operator()<GGML_TYPE_IQ2_S>();
        case GgmlType::Q3_K:
            if (chunk == 1 && p.pairs <= 8) {
                if (p.pairs != 8 || p.per_token != 1 ||
                    p.row_bytes != 8 * vec::Decoder<GGML_TYPE_Q3_K>::kBlockBytes ||
                    !current_device_blackwell() ||
                    device_route_schedule(kSinglePairQ3KUpRoute, 1) != "single_pair") {
                    return false;
                }
                ninfer::pdl::launch_arch(dim3(192, active), 128, 0, stream,
                                         single_pair_up<GGML_TYPE_Q3_K, 4, 1>, p);
                check(cudaGetLastError(), "single pair Q3_K gate/up launch");
                return true;
            }
            return run_up.template operator()<GGML_TYPE_Q3_K>();
        default: break;
        }
        // Q4_K gate/up is parity-validated but not dispatched: on the RTX 5070 Ti it was 2-10%
        // slower than the generic vector kernel at one to twelve tokens, unlike its down form
        // (10-22% faster). The generic fallback stays for it.
    }
    const auto run_down = [&]<ggml_type Type, bool UseSmemLut = false>() {
        if (p.row_bytes != p.k / 256 * vec::Decoder<Type>::kBlockBytes) { return false; }
        static_assert(2048 % (4 * 8) == 0);
        if (p.rows % (4 * 8) != 0) { return false; }
        ninfer::pdl::launch_arch(dim3(p.rows / (4 * 8), active), 96, 0, stream,
                                 compact_expert_down_3w_kernel<Type, UseSmemLut>, p);
        check(cudaGetLastError(), "compact expert product launch");
        return true;
    };
    if (p.weighted && !p.gate && p.k == 768 && p.rows == 2048 && p.per_token == 8 &&
        p.column_group == 1) {
        switch (type) {
        case GgmlType::IQ3_S:
            return p.pairs >= 96 ? run_down.template operator()<GGML_TYPE_IQ3_S, true>()
                                 : run_down.template operator()<GGML_TYPE_IQ3_S, false>();
        case GgmlType::Q4_K: return run_down.template operator()<GGML_TYPE_Q4_K>();
        case GgmlType::Q3_K: return run_down.template operator()<GGML_TYPE_Q3_K>();
        case GgmlType::IQ2_S: return run_down.template operator()<GGML_TYPE_IQ2_S>();
        default: break;
        }
    }
    return false;
}

} // namespace ninfer::ops::gguf::detail
