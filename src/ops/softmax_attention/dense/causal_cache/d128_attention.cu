#include "ops/softmax_attention/dense/causal_cache/d128_attention.h"

#include "core/device_launch.h"
#include "core/paged_kv_view.h"
#include "core/tensor.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/softmax_attention/common/bf16_attention.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int D = 128;
constexpr int Group = 8;
constexpr int Page = kPagedKVPageSize;
constexpr std::size_t packed_scale_offset(std::size_t rows) { return rows * D; }

struct Arguments {
    const __nv_bfloat16* q;
    const int* positions;
    const int* valid;
    const int* tables;
    const int* table_rows;
    const char* keys;
    const char* values;
    const __half* k_scales;
    const __half* v_scales;
    int table_stride;
    int kv_heads;
    int width;
    float scale;
    D128Plan plan;
    float* partial;
    __nv_bfloat16* out;
    char* packed;
    float* packed_scales;

    __device__ int live(int batch) const { return valid ? valid[batch] : width; }

    __device__ std::int64_t row(int batch, int token, int kv, int head) const {
        return ((static_cast<std::int64_t>(batch) * width + token) * kv_heads + kv) * Group + head;
    }
};

// Swizzle successive 16-byte vectors in each set of eight rows for ldmatrix. K is read
// as rows of the transposed right operand, V as columns via ldmatrix.trans.
template <int RowBytes>
__device__ __forceinline__ int offset(int row, int column) {
    return row * RowBytes + (column ^ ((row & 7) * 16));
}

__global__ void prequantize_query(Arguments args) {
    const int lane = threadIdx.x;
    const int row = blockIdx.x;
    const int batch = row / (args.kv_heads * Group);
    if (args.live(batch) == 0) {
        if (lane < 2) args.packed_scales[row * 2 + lane] = 0.0f;
#pragma unroll
        for (int column = 0; column < D / 32; ++column) {
            args.packed[row * D + column * 32 + lane] = 0;
        }
        return;
    }
    float values[4];
    const auto query_index = args.row(batch, 0,
                                      (row / Group) % args.kv_heads, row % Group);
#pragma unroll
    for (int column = 0; column < 4; ++column) {
        values[column] = __bfloat162float(args.q[query_index * D + column * 32 + lane]);
    }
    normalized_hadamard_d128_inplace(values, lane);
#pragma unroll
    for (int group = 0; group < 2; ++group) {
        const float peak = warp_max(fmaxf(fabsf(values[group * 2]), fabsf(values[group * 2 + 1])));
        const auto params = kv_cache_int8_quant_params(peak);
        if (lane == 0) args.packed_scales[row * 2 + group] = __half2float(params.scale);
#pragma unroll
        for (int column = 0; column < 2; ++column) {
            args.packed[row * D + group * 64 + column * 32 + lane] =
                kv_cache_int8_quant_code(values[group * 2 + column], params.inverse_scale);
        }
    }
}

__device__ __forceinline__ void stage_prequantized_query(const Arguments& args, int batch, int kv,
                                                         char* shared, float* scales) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int group = 0; group < Group; ++group) {
        const int row = (batch * args.kv_heads + kv) * Group + group;
#pragma unroll
        for (int column = 0; column < D / 32; ++column) {
            const int offset_bytes = column * 32 + lane;
            shared[offset<D>(group, offset_bytes)] = args.packed[row * D + offset_bytes];
        }
        if (lane < 2) scales[group * 2 + lane] = args.packed_scales[row * 2 + lane];
    }
}

// A warp holds the eight queries of two tokens in the two halves of m16n8. Rotate and
// quantize Q once, before iterating over any key pages. The first K/V staging area is
// available for this transpose until every warp has picked up its Q fragments.
template <bool Int8, int Warps, bool Prequantized = false>
__device__ __forceinline__ void load_query(const Arguments& args, int kv, int first, int live,
                                          char* shared, float* scales, unsigned (&q)[Int8 ? 4 : 8][4],
                                          float (&q_scale)[2][2]) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    constexpr int Bytes = Int8 ? D : D * 2;
    if constexpr (Prequantized) {
        static_assert(Int8 && Warps == 1);
        stage_prequantized_query(args, blockIdx.z, kv, shared, scales);
#pragma unroll
        for (int row = Group; row < 16; ++row) {
            if (lane < 2) scales[row * 2 + lane] = 0.0f;
#pragma unroll
            for (int column = 0; column < D / 32; ++column) {
                shared[offset<D>(row, column * 32 + lane)] = 0;
            }
        }
    } else if constexpr (Int8) {
#pragma unroll 1
        for (int i = 0; i < 16; i++) {
            const int row = warp * 16 + i;
            const int token = first + row / Group;
            if (token >= live) {
                if (lane == 0) {
                    scales[row * 2 + 0] = 0.0f;
                    scales[row * 2 + 1] = 0.0f;
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) { shared[offset<Bytes>(row, c * 32 + lane)] = 0; }
                continue;
            }
            float v[4]{};
            const auto index = args.row(blockIdx.z, token, kv, i % Group);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                v[c] = __bfloat162float(args.q[index * D + c * 32 + lane]);
            }
            normalized_hadamard_d128_inplace(v, lane);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const float amax = warp_max(fmaxf(fabsf(v[g * 2]), fabsf(v[g * 2 + 1])));
                const auto p = kv_cache_int8_quant_params(amax);
                if (lane == 0) { scales[row * 2 + g] = __half2float(p.scale); }
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    shared[offset<Bytes>(row, lane + g * 64 + c * 32)] =
                        kv_cache_int8_quant_code(v[g * 2 + c], p.inverse_scale);
                }
            }
        }
    } else {
#pragma unroll
        for (int i = threadIdx.x; i < Warps * 16 * 16; i += Warps * 32) {
            const int row = i / 16;
            const int token = first + row / Group;
            const auto index = args.row(blockIdx.z, min(token, args.width - 1), kv, row % Group);
            cp_async_zfill<16>(shared + offset<Bytes>(row, i % 16 * 16),
                               args.q + index * D + i % 16 * 8, token < live ? 16 : 0);
        }
        cp_commit();
        cp_wait<0>();
    }
    if constexpr (Warps > 1) { __syncthreads(); } else { __syncwarp(); }
#pragma unroll
    for (int k = 0; k < Bytes / 32; ++k) {
        const int off = offset<Bytes>(warp * 16 + lane % 16, k * 32 + (lane / 16) * 16);
        ldmatrix_x4(q[k][0], q[k][1], q[k][2], q[k][3], smem_addr(shared + off));
    }
    if constexpr (Int8) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                q_scale[h][g] = scales[(warp * 16 + lane / 4 + h * 8) * 2 + g];
            }
        }
    }
    if constexpr (Warps > 1) { __syncthreads(); } else { __syncwarp(); }
}

template <int Tile, int Warps, int VRowBytes = D>
__device__ __forceinline__ void issue_kv_int8(const Arguments& args, std::int64_t start, int count,
                                              char* k, char* v, __half* ks, __half* vs) {
    constexpr int Threads = Warps * 32;
    const int tid = Warps == 1 ? (threadIdx.x % 32) : threadIdx.x;
#pragma unroll
    for (int r = tid; r < Tile; r += Threads) {
        cp_async_zfill<4>(ks + r * 2, args.k_scales + (start + r) * 2, r < count ? 4 : 0);
        cp_async_zfill<4>(vs + r * 2, args.v_scales + (start + r) * 2, r < count ? 4 : 0);
    }
#pragma unroll
    for (int i = tid; i < Tile * D / 16; i += Threads) {
        const int r = i / (D / 16);
        const int col = i % (D / 16) * 16;
        const std::int64_t src = start * D + i * 16;
        cp_async_zfill<16, Cache::cg>(k + offset<D>(r, col), args.keys + src, r < count ? 16 : 0);
        cp_async_zfill<16, Cache::cg>(v + r * VRowBytes + col, args.values + src,
                                      r < count ? 16 : 0);
    }
    cp_commit();
}

template <int Tile, int Warps>
__device__ __forceinline__ void unpack_v_int8(const char* v_src, const __half* vs, char* v_dst) {
    constexpr int Threads = Warps * 32;
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = tid; i < Tile * D / 8; i += Threads) {
        const int r = i / 16;
        const int col = i % 16 * 8;
        const auto* codes = reinterpret_cast<const std::int8_t*>(v_src + i * 8);
        const float scale = __half2float(vs[r * 2 + col / 64]);
        store_vec(v_dst + offset<D * 2>(r, col * 2),
                  kv_cache_int8_dequant_f16x8_from(codes, scale));
    }
}

template <bool Int8, int Tile, int Warps>
__device__ __forceinline__ void stage_kv(const Arguments& args, std::int64_t start, int count,
                                         char* k, char* v, __half* ks, __half* vs) {
    if constexpr (Int8) {
        issue_kv_int8<Tile, Warps>(args, start, count, k, v, ks, vs);
        cp_wait<0>();
        if constexpr (Warps > 1) { __syncthreads(); } else { __syncwarp(); }
        unpack_v_int8<Tile, Warps>(v, vs, v + Tile * D);
    } else {
        constexpr int Bytes = D * 2;
        constexpr int Threads = Warps * 32;
        const int tid = threadIdx.x;
#pragma unroll
        for (int i = tid; i < Tile * Bytes / 16; i += Threads) {
            const int r = i / (Bytes / 16);
            const int col = i % (Bytes / 16) * 16;
            const std::int64_t src = start * Bytes + i * 16;
            const int dst = offset<Bytes>(r, col);
            cp_async_zfill<16, Cache::cg>(k + dst, args.keys + src, r < count ? 16 : 0);
            cp_async_zfill<16, Cache::cg>(v + dst, args.values + src, r < count ? 16 : 0);
        }
        cp_commit();
        cp_wait<0>();
        if constexpr (Warps > 1) { __syncthreads(); } else { __syncwarp(); }
    }
}

template <bool Int8, int Tile, bool SingleToken = false>
__device__ __forceinline__ void query_key(const unsigned (&q)[Int8 ? 4 : 8][4],
                                          const float (&q_scale)[2][2], const char* k,
                                          const __half* ks, float (&scores)[Tile / 8][4]) {
    constexpr int Bytes = Int8 ? D : D * 2;
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int n = 0; n < Tile / 8; ++n) {
        const int r = n * 8 + lane % 8;
        const int half = (lane / 8 % 2) * 16;
        if constexpr (Int8) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                int dot[4]{};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int ki = g * 2 + j;
                    unsigned b0, b1;
                    ldmatrix_x2(b0, b1, smem_addr(k + offset<Bytes>(r, 32 * ki + half)));
                    mma_s8(dot[0], dot[1], dot[2], dot[3], q[ki][0], q[ki][1], q[ki][2], q[ki][3],
                           b0, b1);
                }
                constexpr int Rows = SingleToken ? 2 : 4;
#pragma unroll
                for (int i = 0; i < Rows; ++i) {
                    const int key = n * 8 + lane % 4 * 2 + i % 2;
                    const float scale = q_scale[i / 2][g] * __half2float(ks[key * 2 + g]);
                    scores[n][i] += static_cast<float>(dot[i]) * scale;
                }
            }
        } else {
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                unsigned b0, b1;
                ldmatrix_x2(b0, b1, smem_addr(k + offset<Bytes>(r, 32 * ki + half)));
                mma_bf16(scores[n][0], scores[n][1], scores[n][2], scores[n][3], q[ki][0], q[ki][1],
                         q[ki][2], q[ki][3], b0, b1);
            }
        }
    }
}

// Single-token INT8 decode accumulator: reads int8 V directly from shared memory in registers and
// multiplies by the stored FP16 group scales with the exact same rounding as
// kv_cache_int8_dequant_f16x8_from, eliminating the 4 KiB FP16 V staging buffer and unpack barrier.
template <int Tile, int VRowBytes = D>
__device__ __forceinline__ void accumulate_decode_regv(float (&scores)[Tile / 8][4],
                                                       const char* v_int8, const __half* vs,
                                                       int begin, int limit0, float scale,
                                                       float& max0, float& sum0,
                                                       float (&acc)[D / 8][4]) {
    const int lane = threadIdx.x % 32;
    unsigned p[Tile / 16][4];
    float largest = -CUDART_INF_F;
#pragma unroll
    for (int n = 0; n < Tile / 8; ++n) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int key = begin + n * 8 + lane % 4 * 2 + c;
            auto& s = scores[n][c];
            s = key < limit0 ? s * scale : -CUDART_INF_F;
            largest = fmaxf(largest, s);
        }
    }
    largest = fmaxf(max0, warp_max<4>(largest));
    const float safe = largest == -CUDART_INF_F ? 0.0f : largest;
    const float alpha = exp2_approx(max0 - safe);
    max0 = largest;
    float subtotal = 0.0f;
#pragma unroll
    for (int n = 0; n < Tile / 8; ++n) {
        const float x = exp2_approx(scores[n][0] - safe);
        const float y = exp2_approx(scores[n][1] - safe);
        subtotal += x + y;
        p[n / 2][(n % 2) * 2] = pack_f16x2(x, y);
        p[n / 2][(n % 2) * 2 + 1] = 0;
    }
    sum0 = sum0 * alpha + warp_sum<4>(subtotal);
#pragma unroll
    for (int n = 0; n < D / 8; ++n) {
        acc[n][0] *= alpha;
        acc[n][1] *= alpha;
    }
    const int col_in = lane / 4;
    const int k0 = (lane % 4) * 2;
    const auto* v8 = reinterpret_cast<const std::int8_t*>(v_int8);
#pragma unroll
    for (int k = 0; k < Tile / 16; ++k) {
        const int r0 = k * 16 + k0;
        const int r1 = r0 + 8;
        const float s0a_0 = __half2float(vs[r0 * 2 + 0]);
        const float s0b_0 = __half2float(vs[(r0 + 1) * 2 + 0]);
        const float s1a_0 = __half2float(vs[r1 * 2 + 0]);
        const float s1b_0 = __half2float(vs[(r1 + 1) * 2 + 0]);
        const float s0a_1 = __half2float(vs[r0 * 2 + 1]);
        const float s0b_1 = __half2float(vs[(r0 + 1) * 2 + 1]);
        const float s1a_1 = __half2float(vs[r1 * 2 + 1]);
        const float s1b_1 = __half2float(vs[(r1 + 1) * 2 + 1]);
        const auto* vr0 = v8 + r0 * VRowBytes + col_in;
        const auto* vr0b = vr0 + VRowBytes;
        const auto* vr1 = vr0 + 8 * VRowBytes;
        const auto* vr1b = vr1 + VRowBytes;
#pragma unroll
        for (int n = 0; n < D / 8; ++n) {
            const bool g1 = n >= D / 16;
            const unsigned b0 =
                pack_f16x2(static_cast<float>(vr0[n * 8]) * (g1 ? s0a_1 : s0a_0),
                           static_cast<float>(vr0b[n * 8]) * (g1 ? s0b_1 : s0b_0));
            const unsigned b1 =
                pack_f16x2(static_cast<float>(vr1[n * 8]) * (g1 ? s1a_1 : s1a_0),
                           static_cast<float>(vr1b[n * 8]) * (g1 ? s1b_1 : s1b_0));
            auto& c = acc[n];
            mma_f16(c[0], c[1], c[2], c[3], p[k][0], p[k][1], p[k][2], p[k][3], b0, b1);
        }
    }
}

// The four neighboring lanes of each MMA row own a pair of keys each. Keep the
// denominator and running numerator in FP32, rounding probabilities only for the PV MMA.
template <bool Int8, int Tile, int Warps = 4>
__device__ __forceinline__ void accumulate(float (&scores)[Tile / 8][4], const char* v, int begin,
                                           const int (&limit)[2], float scale, float (&maxima)[2],
                                           float (&sum)[2], float (&acc)[D / 8][4]) {
    const int lane = threadIdx.x % 32;
    unsigned p[Tile / 16][4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (limit[h] == 0) {
#pragma unroll
            for (int n = 0; n < Tile / 8; ++n) { p[n / 2][(n % 2) * 2 + h] = 0; }
            continue;
        }
        float largest = -CUDART_INF_F;
#pragma unroll
        for (int n = 0; n < Tile / 8; ++n) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int key = begin + n * 8 + lane % 4 * 2 + c;
                auto& s = scores[n][h * 2 + c];
                s = key < limit[h] ? s * scale : -CUDART_INF_F;
                largest = fmaxf(largest, s);
            }
        }
        largest = fmaxf(maxima[h], warp_max<4>(largest));
        const float safe = largest == -CUDART_INF_F ? 0.0f : largest;
        const float alpha = exp2_approx(maxima[h] - safe);
        maxima[h] = largest;
        float subtotal = 0.0f;
#pragma unroll
        for (int n = 0; n < Tile / 8; ++n) {
            const float x = exp2_approx(scores[n][h * 2] - safe);
            const float y = exp2_approx(scores[n][h * 2 + 1] - safe);
            subtotal += x + y;
            p[n / 2][(n % 2) * 2 + h] = Int8 ? pack_f16x2(x, y) : pack_attention_p(x, y);
        }
        sum[h] = sum[h] * alpha + warp_sum<4>(subtotal);
#pragma unroll
        for (int n = 0; n < D / 8; ++n) {
            acc[n][2 * h] *= alpha;
            acc[n][2 * h + 1] *= alpha;
        }
    }
    if constexpr (Int8) {
        if constexpr (Warps > 1) { __syncthreads(); } else { __syncwarp(); }
    }
#pragma unroll
    for (int k = 0; k < Tile / 16; ++k) {
#pragma unroll
        for (int n = 0; n < D / 8; ++n) {
            unsigned b0, b1;
            const int off = offset<D * 2>(k * 16 + lane % 16, n * 16);
            ldmatrix_x2_t(b0, b1, smem_addr(v + off));
            auto& c = acc[n];
            if constexpr (Int8) {
                mma_f16(c[0], c[1], c[2], c[3], p[k][0], p[k][1], p[k][2], p[k][3], b0, b1);
            } else {
                attention_pv_mma(c[0], c[1], c[2], c[3], p[k][0], p[k][1], p[k][2], p[k][3],
                                 b0, b1);
            }
        }
    }
}

// Single-token, low-batch (batch <= 2) cooperative INT8 decode kernel: Warps warps split each
// segment into Page-sized double-buffered chunks with 144 B padded V rows and register-V MMA,
// multiplying active warps per SM on 1-lane / 2-lane decode where few KV splits are live.
template <int Tile, int Warps>
__global__ void d128_attention_decode_4w(Arguments args) {
    static_assert(Page % Tile == 0 && Tile == 16 && Warps == 4);
    constexpr int VRowBytes = D + 16;
    constexpr int BufBytes = Tile * (D + VRowBytes);
    constexpr int WarpBytes = 2 * BufBytes;
    constexpr int WarpScales = Tile * 8;
    __shared__ __align__(16) char base[Warps * WarpBytes];
    __shared__ float q_scales[Warps * Group * 2];
    __shared__ __half scales[Warps * WarpScales];
    __shared__ float red_ms[Warps * Group * 2];

    const int batch = blockIdx.z;
    const int split = blockIdx.y / args.kv_heads;
    const int kv = blockIdx.y % args.kv_heads;
    const int live = args.live(batch);
    const auto* positions = args.positions + batch * args.width;
    const int visible = live > 0 ? positions[0] + 1 : 0;
    const int segment = args.plan.segment_keys;
    if (args.partial && split * segment >= visible) { return; }

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    char* const wb = base + warp * WarpBytes;
    float* const wqs = q_scales + warp * Group * 2;
    __half* const ws = scales + warp * WarpScales;

    if (args.packed) {
        stage_prequantized_query(args, batch, kv, wb, wqs);
    } else if (live > 0) {
#pragma unroll 1
        for (int i = 0; i < Group; ++i) {
            float v[4]{};
            const auto index = args.row(batch, 0, kv, i);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                v[c] = __bfloat162float(args.q[index * D + c * 32 + lane]);
            }
            normalized_hadamard_d128_inplace(v, lane);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const float amax = warp_max(fmaxf(fabsf(v[g * 2]), fabsf(v[g * 2 + 1])));
                const auto p = kv_cache_int8_quant_params(amax);
                if (lane == 0) { wqs[i * 2 + g] = __half2float(p.scale); }
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    wb[offset<D>(i, lane + g * 64 + c * 32)] =
                        kv_cache_int8_quant_code(v[g * 2 + c], p.inverse_scale);
                }
            }
        }
    } else {
        for (int i = 0; i < Group; ++i) {
            if (lane == 0) {
                wqs[i * 2 + 0] = 0.0f;
                wqs[i * 2 + 1] = 0.0f;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) { wb[offset<D>(i, c * 32 + lane)] = 0; }
        }
    }
    // ldmatrix_x4 loads 16 rows while only rows 0..Group-1 carry active queries.
#pragma unroll
    for (int i = Group; i < 16; ++i) {
#pragma unroll
        for (int c = 0; c < 4; ++c) { wb[offset<D>(i, c * 32 + lane)] = 0; }
    }
    __syncwarp();
    unsigned q[4][4];
    float q_scale[2][2]{};
#pragma unroll
    for (int k = 0; k < D / 32; ++k) {
        const int off = offset<D>(lane % 16, k * 32 + (lane / 16) * 16);
        ldmatrix_x4(q[k][0], q[k][1], q[k][2], q[k][3], smem_addr(wb + off));
    }
#pragma unroll
    for (int g = 0; g < 2; ++g) { q_scale[0][g] = wqs[(lane / 4) * 2 + g]; }
    __syncwarp();

    float max0 = -CUDART_INF_F;
    float sum0 = 0.0f;
    float acc[D / 8][4]{};
    char* const k0 = wb;
    char* const v0 = wb + Tile * D;
    char* const k1 = wb + BufBytes;
    char* const v1 = k1 + Tile * D;
    __half* const ks0 = ws;
    __half* const vs0 = ws + 2 * Tile;
    __half* const ks1 = ws + 4 * Tile;
    __half* const vs1 = ws + 6 * Tile;

    const int table = args.table_rows ? args.table_rows[batch] : 0;
    const int* pages = args.tables + table * args.table_stride;
    for (int seg_start = split * segment; seg_start < visible;
         seg_start += D128Plan::MaxSplits * segment) {
        const int seg_end = min(seg_start + segment, visible);
        for (int start = seg_start + warp * Page; start < seg_end; start += Warps * Page) {
            const int end = min(start + Page, seg_end);
            int cur = 0;
            const auto page0 = static_cast<std::int64_t>(pages[start / Page]);
            const auto row0 = (page0 * args.kv_heads + kv) * Page + start % Page;
            issue_kv_int8<Tile, 1, VRowBytes>(args, row0, end - start, k0, v0, ks0, vs0);
            for (int begin = start; begin < end; begin += Tile) {
                cp_wait<0>();
                __syncwarp();
                char* const kc = cur ? k1 : k0;
                char* const vc = cur ? v1 : v0;
                __half* const ksc = cur ? ks1 : ks0;
                __half* const vsc = cur ? vs1 : vs0;
                const int next_begin = begin + Tile;
                if (next_begin < end) {
                    const auto next_page = static_cast<std::int64_t>(pages[next_begin / Page]);
                    const auto next_row = (next_page * args.kv_heads + kv) * Page + next_begin % Page;
                    issue_kv_int8<Tile, 1, VRowBytes>(args, next_row, end - next_begin,
                                                      cur ? k0 : k1, cur ? v0 : v1,
                                                      cur ? ks0 : ks1, cur ? vs0 : vs1);
                }
                float scores[Tile / 8][4]{};
                query_key<true, Tile, true>(q, q_scale, kc, ksc, scores);
                accumulate_decode_regv<Tile, VRowBytes>(scores, vc, vsc, begin, visible, args.scale,
                                                        max0, sum0, acc);
                cur ^= 1;
            }
        }
    }

    __syncthreads();
    static_assert(Warps * WarpBytes >= Warps * (D / 8) * 2 * 32 * sizeof(float));
    auto* red_acc = reinterpret_cast<float*>(base);
    if (lane % 4 == 0) {
        const int qh = lane / 4;
        red_ms[(warp * Group + qh) * 2 + 0] = max0;
        red_ms[(warp * Group + qh) * 2 + 1] = sum0;
    }
#pragma unroll
    for (int n = 0; n < D / 8; ++n) {
        const int off = ((warp * (D / 8) + n) * 2) * 32 + lane;
        red_acc[off] = acc[n][0];
        red_acc[off + 32] = acc[n][1];
    }
    __syncthreads();

    const int qh = lane / 4;
    if ((qh >> 1) == warp) {
        float best = -CUDART_INF_F;
#pragma unroll
        for (int w = 0; w < Warps; ++w) { best = fmaxf(best, red_ms[(w * Group + qh) * 2 + 0]); }
        const float safe = best == -CUDART_INF_F ? 0.0f : best;
        float w_wt[Warps];
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) {
            const float m = red_ms[(w * Group + qh) * 2 + 0];
            const float s = red_ms[(w * Group + qh) * 2 + 1];
            const float wt = m == -CUDART_INF_F ? 0.0f : exp2_approx(m - safe);
            w_wt[w] = wt;
            total += wt * s;
        }
        const auto index = args.row(batch, 0, kv, qh);
        const float inv = total > 0.0f ? 1.0f / total : 0.0f;
        if (args.partial) {
            float* dst = args.partial + (index * args.plan.splits + split) * D128Plan::PartialFloats;
#pragma unroll
            for (int n = 0; n < D / 8; ++n) {
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (int w = 0; w < Warps; ++w) {
                    const int off = ((w * (D / 8) + n) * 2) * 32 + lane;
                    a0 += w_wt[w] * red_acc[off];
                    a1 += w_wt[w] * red_acc[off + 32];
                }
                store_vec(dst + n * 8 + (lane % 4) * 2, make_float2(a0, a1));
            }
            if (lane % 4 == 0) { store_vec(dst + D, make_float2(best, total)); }
        } else {
#pragma unroll
            for (int n = 0; n < D / 8; ++n) {
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (int w = 0; w < Warps; ++w) {
                    const int off = ((w * (D / 8) + n) * 2) * 32 + lane;
                    a0 += w_wt[w] * red_acc[off];
                    a1 += w_wt[w] * red_acc[off + 32];
                }
                store_vec(args.out + index * D + n * 8 + (lane % 4) * 2,
                          pack_bf16x2(a0 * inv, a1 * inv));
            }
        }
    }
}

template <bool Int8, int Tile, int Warps, bool SingleToken = false, bool Prequantized = false>
__global__ void d128_attention(Arguments args) {
    static_assert(Page % Tile == 0 && Tile % 16 == 0 && Warps * 16 <= Tile * 2);
    static_assert(!SingleToken || (Int8 && Warps == 1));
    constexpr int Bytes = Int8 ? D : D * 2;
    constexpr bool DoubleBuf = Int8 && Warps == 1;
    constexpr bool RegV = SingleToken;
    constexpr int VRowBytes = RegV ? D + 16 : D;
    __shared__ __align__(16) char staging[RegV ? Tile * (D + VRowBytes) : Tile * D * 4];
    __shared__ __align__(16) char kv_extra[DoubleBuf ? Tile * (D + VRowBytes) : 1];
    __shared__ float q_scales[Int8 ? Warps * 16 * 2 : 1];
    __shared__ __half scales[Int8 ? Tile * (DoubleBuf ? 8 : 4) : 1];
    const int batch = blockIdx.z;
    const int first = blockIdx.x * Warps * 2;
    const int split = blockIdx.y / args.kv_heads;
    const int kv = blockIdx.y % args.kv_heads;
    const int live = args.live(batch);
    const int last = min(live, first + Warps * 2) - 1;
    const auto* positions = args.positions + batch * args.width;
    const int visible = first <= last ? positions[last] + 1 : 0;
    const int segment = args.plan.segment_keys;
    if (args.partial && split * segment >= visible) { return; }
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int token = first + warp * 2;
    const int limit[2] = {token < live ? positions[token] + 1 : 0,
                          (!SingleToken && token + 1 < live) ? positions[token + 1] + 1 : 0};
    const int table = args.table_rows ? args.table_rows[batch] : 0;
    const int* pages = args.tables + table * args.table_stride;
    unsigned q[Int8 ? 4 : 8][4];
    float q_scale[2][2];
    load_query<Int8, Warps, Prequantized>(args, kv, first, live, staging, q_scales, q, q_scale);
    float maxima[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float sum[2]{};
    float acc[D / 8][4]{};
    auto* const v = staging + Tile * Bytes;
    for (int start = split * segment; start < visible; start += D128Plan::MaxSplits * segment) {
        const int end = min(start + segment, visible);
        if constexpr (DoubleBuf) {
            char* const k0 = staging;
            char* const v0 = staging + Tile * D;
            char* const k1 = kv_extra;
            char* const v1 = kv_extra + Tile * D;
            __half* const ks0 = scales;
            __half* const vs0 = scales + 2 * Tile;
            __half* const ks1 = scales + 4 * Tile;
            __half* const vs1 = scales + 6 * Tile;
            char* const v_fp16 = RegV ? nullptr : (staging + 2 * Tile * D);
            int cur = 0;
            if (start < end) {
                const auto page0 = static_cast<std::int64_t>(pages[start / Page]);
                const auto row0 = (page0 * args.kv_heads + kv) * Page + start % Page;
                issue_kv_int8<Tile, Warps, VRowBytes>(args, row0, end - start, k0, v0, ks0, vs0);
            }
            for (int begin = start; begin < end; begin += Tile) {
                cp_wait<0>();
                __syncwarp();
                char* const kc = cur ? k1 : k0;
                char* const vc = cur ? v1 : v0;
                __half* const ksc = cur ? ks1 : ks0;
                __half* const vsc = cur ? vs1 : vs0;
                const int next_begin = begin + Tile;
                if (next_begin < end) {
                    const auto next_page = static_cast<std::int64_t>(pages[next_begin / Page]);
                    const auto next_row = (next_page * args.kv_heads + kv) * Page + next_begin % Page;
                    issue_kv_int8<Tile, Warps, VRowBytes>(args, next_row, end - next_begin,
                                                          cur ? k0 : k1, cur ? v0 : v1,
                                                          cur ? ks0 : ks1, cur ? vs0 : vs1);
                }
                if constexpr (!RegV) { unpack_v_int8<Tile, Warps>(vc, vsc, v_fp16); }
                float scores[Tile / 8][4]{};
                query_key<true, Tile, SingleToken>(q, q_scale, kc, ksc, scores);
                if constexpr (RegV) {
                    accumulate_decode_regv<Tile, VRowBytes>(scores, vc, vsc, begin, limit[0],
                                                            args.scale, maxima[0], sum[0], acc);
                } else {
                    accumulate<true, Tile, Warps>(scores, v_fp16, begin, limit, args.scale, maxima,
                                                  sum, acc);
                }
                cur ^= 1;
            }
        } else {
            for (int begin = start; begin < end; begin += Tile) {
                const auto page = static_cast<std::int64_t>(pages[begin / Page]);
                const auto row = (page * args.kv_heads + kv) * Page + begin % Page;
                stage_kv<Int8, Tile, Warps>(args, row, end - begin, staging, v, scales,
                                            scales + 2 * Tile);
                float scores[Tile / 8][4]{};
                query_key<Int8, Tile>(q, q_scale, staging, scales, scores);
                accumulate<Int8, Tile, Warps>(scores, v + (Int8 ? Tile * D : 0), begin, limit,
                                              args.scale, maxima, sum, acc);
                if constexpr (Warps > 1) { __syncthreads(); } else { __syncwarp(); }
            }
        }
    }
    constexpr int OutTokens = SingleToken ? 1 : 2;
#pragma unroll
    for (int h = 0; h < OutTokens; ++h) {
        if (token + h >= args.width) { continue; }
        const auto index = args.row(batch, token + h, kv, lane / 4);
        const float inv = sum[h] > 0.0f ? 1.0f / sum[h] : 0.0f;
        if (args.partial) {
            float* dst = args.partial + (index * args.plan.splits + split) * D128Plan::PartialFloats;
#pragma unroll
            for (int n = 0; n < D / 8; ++n) {
                store_vec(dst + n * 8 + lane % 4 * 2, make_float2(acc[n][2 * h], acc[n][2 * h + 1]));
            }
            if (lane % 4 == 0) { store_vec(dst + D, make_float2(maxima[h], sum[h])); }
        } else {
#pragma unroll
            for (int n = 0; n < D / 8; ++n) {
                store_vec(args.out + index * D + n * 8 + lane % 4 * 2,
                          pack_bf16x2(acc[n][2 * h] * inv, acc[n][2 * h + 1] * inv));
            }
        }
    }
}

// Only read splits that intersect this row. In particular a replay at a smaller position
// can leave arbitrary earlier contents in the remainder of the workspace.
__global__ void d128_reduce(Arguments args) {
    const int batch = blockIdx.z;
    const int token = blockIdx.x;
    const int head = blockIdx.y;
    const int lane = threadIdx.x;
    const auto index = args.row(batch, token, 0, head);
    const auto* src = args.partial + index * args.plan.splits * D128Plan::PartialFloats;
    const int active = token < args.live(batch)
                         ? min(D128Plan::MaxSplits,
                               args.positions[batch * args.width + token] / args.plan.segment_keys + 1)
                         : 0;
    float largest = -CUDART_INF_F;
    for (int i = lane; i < active; i += 32) {
        largest = fmaxf(largest, src[i * D128Plan::PartialFloats + D]);
    }
    largest = warp_max(largest);
    float total = 0.0f;
    float4 acc{};
    for (int i = 0; i < active; ++i) {
        const float* p = src + i * D128Plan::PartialFloats;
        const float2 norm = load_vec<float2>(p + D);
        const float w = exp2_approx(norm.x - largest);
        const float4 x = load_vec<float4>(p + lane * 4);
        total += w * norm.y;
        acc.x += w * x.x;
        acc.y += w * x.y;
        acc.z += w * x.z;
        acc.w += w * x.w;
    }
    const float inv = total > 0.0f ? 1.0f / total : 0.0f;
    store_vec(args.out + index * D + lane * 4,
              make_uint2(pack_bf16x2(acc.x * inv, acc.y * inv), pack_bf16x2(acc.z * inv, acc.w * inv)));
}

template <bool Int8, int Tile, int Warps, bool SingleToken = false, bool Prequantized = false>
void launch(Arguments args, int batch, cudaStream_t stream) {
    const dim3 grid(div_up(args.width, 2 * Warps), args.kv_heads * args.plan.splits, batch);
    d128_attention<Int8, Tile, Warps, SingleToken, Prequantized><<<grid, Warps * 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void causal_attention_d128_launch(const Tensor& q, const Tensor& positions,
                                  const Tensor* valid_columns, const Tensor* table_rows,
                                  float scale, const PagedKVBatchLayerView& cache,
                                  D128Plan plan, float* partial, Tensor& out, cudaStream_t stream,
                                  void* packed_query) {
    const int batch = static_cast<int>(q.ne[3]);
    Arguments args{
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const int*>(positions.data),
        valid_columns ? static_cast<const int*>(valid_columns->data) : nullptr,
        static_cast<const int*>(cache.block_tables.data),
        table_rows ? static_cast<const int*>(table_rows->data) : nullptr,
        static_cast<const char*>(cache.k_pages.data),
        static_cast<const char*>(cache.v_pages.data),
        static_cast<const __half*>(cache.k_scale_pages.data),
        static_cast<const __half*>(cache.v_scale_pages.data),
        static_cast<int>(cache.block_tables.ne[0]),
        static_cast<int>(cache.num_kv_heads),
        static_cast<int>(q.ne[2]), scale * kLog2e, plan, partial,
        static_cast<__nv_bfloat16*>(out.data), nullptr, nullptr};
    if (packed_query) {
        args.packed = static_cast<char*>(packed_query);
        args.packed_scales = reinterpret_cast<float*>(
            args.packed + packed_scale_offset(static_cast<std::size_t>(batch) * args.kv_heads * Group));
        prequantize_query<<<batch * args.kv_heads * Group, 32, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    }
    const bool narrow = args.width <= D128Plan::NarrowTokens;
    if (cache.storage == KvCacheStorage::Int8Group64) {
        if (args.width == 1 && batch <= 2 && args.plan.segment_keys >= Page &&
            args.plan.segment_keys % Page == 0) {
            const dim3 grid(1, args.kv_heads * args.plan.splits, batch);
            d128_attention_decode_4w<16, 4><<<grid, 4 * 32, 0, stream>>>(args);
            CUDA_CHECK(cudaGetLastError());
        } else if (args.width == 1) {
            if (args.packed) { launch<true, 16, 1, true, true>(args, batch, stream); }
            else { launch<true, 16, 1, true>(args, batch, stream); }
        } else if (narrow) { launch<true, 16, 1>(args, batch, stream); }
        else { launch<true, 32, 4>(args, batch, stream); }
    } else {
        if (narrow) { launch<false, 16, 1>(args, batch, stream); }
        else { launch<false, 32, 4>(args, batch, stream); }
    }
    if (partial) {
        d128_reduce<<<dim3(args.width, args.kv_heads * Group, batch), 32, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::detail
