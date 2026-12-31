#include "router_tile_probe.h"

#include "layer_bank_burn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kHidden  = 2048;
constexpr int kExperts = 128;
constexpr int kThreads = 128;

struct DeviceBufferLike {
    void* data;
    std::size_t bytes;
};

void cuda_check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
}

float bf16_to_float_host(__nv_bfloat16 value) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t fp32 = static_cast<std::uint32_t>(bits) << 16;
    float out                = 0.0F;
    std::memcpy(&out, &fp32, sizeof(out));
    return out;
}

// Production tile-4 accumulation: the same 16 fmaf steps per thread and the same
// stride-halving reduction tree, generalised to Columns columns per block. Four warps
// reduce Columns = 4 directly; for Columns = 8 each warp handles two columns.
template <int Columns>
__global__ void tile_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ router,
                            int tokens, float* __restrict__ out) {
    static_assert(Columns == 4 || Columns == 8);
    const int expert = blockIdx.x, first = blockIdx.y * Columns;
    const int tid = threadIdx.x;
    float partial[Columns]{};
    int row[Columns];
#pragma unroll
    for (int i = 0; i < Columns; ++i) { row[i] = min(first + i, tokens - 1) * kHidden; }
#pragma unroll
    for (int step = 0; step < 16; ++step) {
        const int k   = tid + step * 128;
        const float w = router[expert * kHidden + k];
#pragma unroll
        for (int i = 0; i < Columns; ++i) {
            partial[i] = fmaf(__bfloat162float(x[row[i] + k]), w, partial[i]);
        }
    }
    __shared__ float sums[Columns][kThreads];
#pragma unroll
    for (int i = 0; i < Columns; ++i) { sums[i][tid] = partial[i]; }
    __syncthreads();
    const int warp = tid / 32, lane = tid % 32;
    for (int column = warp; column < Columns; column += 4) {
        if (first + column < tokens) {
            const auto* s = sums[column];
            float sum     = (s[lane] + s[lane + 64]) + (s[lane + 32] + s[lane + 96]);
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                sum += __shfl_down_sync(0xffffffffU, sum, offset);
            }
            if (lane == 0) { out[expert + (first + column) * kExperts] = sum; }
        }
    }
}

// Prefill: one block owns Columns tokens and ExpertsPerBlock experts. The token tile is
// staged in shared memory once, then each expert runs the production accumulation and
// reduction tree over that staged copy. Outputs are bitwise identical to tile_kernel.
template <int Columns, int ExpertsPerBlock>
__global__ void multi_expert_kernel(const __nv_bfloat16* __restrict__ x,
                                    const float* __restrict__ router, int tokens,
                                    float* __restrict__ out) {
    static_assert(Columns == 4 || Columns == 8);
    static_assert(ExpertsPerBlock > 0 && kExperts % ExpertsPerBlock == 0);
    const int first   = blockIdx.y * Columns;
    const int expert0 = blockIdx.x * ExpertsPerBlock;
    const int tid     = threadIdx.x;
    __shared__ __nv_bfloat16 staged[Columns][kHidden];
    __shared__ float sums[Columns][kThreads];
    int row[Columns];
#pragma unroll
    for (int i = 0; i < Columns; ++i) { row[i] = min(first + i, tokens - 1) * kHidden; }
#pragma unroll
    for (int step = 0; step < 16; ++step) {
        const int k = tid + step * 128;
#pragma unroll
        for (int i = 0; i < Columns; ++i) { staged[i][k] = x[row[i] + k]; }
    }
    __syncthreads();
    const int warp = tid / 32, lane = tid % 32;
    for (int e = 0; e < ExpertsPerBlock; ++e) {
        const int expert = expert0 + e;
        float partial[Columns]{};
#pragma unroll
        for (int step = 0; step < 16; ++step) {
            const int k   = tid + step * 128;
            const float w = router[expert * kHidden + k];
#pragma unroll
            for (int i = 0; i < Columns; ++i) {
                partial[i] = fmaf(__bfloat162float(staged[i][k]), w, partial[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < Columns; ++i) { sums[i][tid] = partial[i]; }
        __syncthreads();
        for (int column = warp; column < Columns; column += 4) {
            if (first + column < tokens) {
                const auto* s = sums[column];
                float sum     = (s[lane] + s[lane + 64]) + (s[lane + 32] + s[lane + 96]);
#pragma unroll
                for (int offset = 16; offset > 0; offset /= 2) {
                    sum += __shfl_down_sync(0xffffffffU, sum, offset);
                }
                if (lane == 0) { out[expert + (first + column) * kExperts] = sum; }
            }
        }
        __syncthreads();
    }
}

struct Variant {
    const char* name;
    int columns;
    int experts_per_block; // 0 selects the plain tile kernel
};

constexpr Variant kVariants[] = {
    {"tile4", 4, 0},       {"tile8", 8, 0},       {"multi<4,4>", 4, 4},
    {"multi<4,8>", 4, 8},  {"multi<4,16>", 4, 16}, {"multi<4,32>", 4, 32},
    {"multi<8,4>", 8, 4},  {"multi<8,8>", 8, 8},
};

void launch_variant(int id, const __nv_bfloat16* x, const float* router, int tokens, float* out,
                    cudaStream_t stream) {
    const Variant& v = kVariants[id];
    if (v.experts_per_block == 0) {
        const dim3 grid(kExperts, (tokens + v.columns - 1) / v.columns);
        if (v.columns == 4) {
            tile_kernel<4><<<grid, kThreads, 0, stream>>>(x, router, tokens, out);
        } else {
            tile_kernel<8><<<grid, kThreads, 0, stream>>>(x, router, tokens, out);
        }
        return;
    }
    const dim3 grid(kExperts / v.experts_per_block, (tokens + v.columns - 1) / v.columns);
#define LAUNCH_MULTI(C, E)                                                                       \
    multi_expert_kernel<C, E><<<grid, kThreads, 0, stream>>>(x, router, tokens, out)
    if (v.columns == 4 && v.experts_per_block == 4) { LAUNCH_MULTI(4, 4); }
    else if (v.columns == 4 && v.experts_per_block == 8) { LAUNCH_MULTI(4, 8); }
    else if (v.columns == 4 && v.experts_per_block == 16) { LAUNCH_MULTI(4, 16); }
    else if (v.columns == 4 && v.experts_per_block == 32) { LAUNCH_MULTI(4, 32); }
    else if (v.columns == 8 && v.experts_per_block == 4) { LAUNCH_MULTI(8, 4); }
    else if (v.columns == 8 && v.experts_per_block == 8) { LAUNCH_MULTI(8, 8); }
    else { throw std::runtime_error("unhandled router variant"); }
#undef LAUNCH_MULTI
}

double measure(int id, const __nv_bfloat16* x, const float* router, int tokens, float* out,
               const DeviceBufferLike& burn_src, const DeviceBufferLike& burn_dst,
               cudaStream_t stream) {
    constexpr int kRepeats = 8;
    for (int pass = 0; pass < 4; ++pass) {
        ninfer_layer_bank_burn(burn_src.data, burn_src.bytes, burn_dst.data, stream);
    }
    cudaEvent_t start = nullptr, stop = nullptr;
    cuda_check(cudaEventCreate(&start), "router probe event create");
    cuda_check(cudaEventCreate(&stop), "router probe event create");
    cuda_check(cudaEventRecord(start, stream), "router probe record");
    for (int repeat = 0; repeat < kRepeats; ++repeat) {
        launch_variant(id, x, router, tokens, out, stream);
    }
    cuda_check(cudaEventRecord(stop, stream), "router probe record");
    cuda_check(cudaEventSynchronize(stop), "router probe sync");
    float ms = 0;
    cuda_check(cudaEventElapsedTime(&ms, start, stop), "router probe elapsed");
    cuda_check(cudaEventDestroy(start), "router probe event destroy");
    cuda_check(cudaEventDestroy(stop), "router probe event destroy");
    return static_cast<double>(ms) * 1000.0 / kRepeats;
}

struct Stats {
    double p10 = 0, median = 0, p90 = 0, min = 0, max = 0;
};

Stats stats(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto pick = [&](double q) {
        const double k = (values.size() - 1) * q;
        const auto f   = static_cast<std::size_t>(k);
        return f + 1 >= values.size() ? values[f]
                                      : values[f] + (values[f + 1] - values[f]) * (k - f);
    };
    return {pick(0.10), pick(0.50), pick(0.90), values.front(), values.back()};
}

struct Outcome {
    double baseline_us = 0, variant_us = 0;
    Stats delta_pct;
    int wins = 0;
    int rounds = 0;
};

Outcome paired(int variant, const __nv_bfloat16* x, const float* router, int tokens, float* out,
               const DeviceBufferLike& burn_src, const DeviceBufferLike& burn_dst,
               cudaStream_t stream, int rounds) {
    Outcome result;
    std::vector<double> baseline, candidate;
    for (int round = 0; round < rounds; ++round) {
        const bool reverse = (round & 1) != 0;
        if (!reverse) {
            baseline.push_back(measure(0, x, router, tokens, out, burn_src, burn_dst, stream));
            candidate.push_back(
                measure(variant, x, router, tokens, out, burn_src, burn_dst, stream));
        } else {
            candidate.push_back(
                measure(variant, x, router, tokens, out, burn_src, burn_dst, stream));
            baseline.push_back(measure(0, x, router, tokens, out, burn_src, burn_dst, stream));
        }
    }
    std::vector<double> delta;
    for (std::size_t i = 0; i < baseline.size(); ++i) {
        delta.push_back((candidate[i] - baseline[i]) / baseline[i] * 100.0);
        if (candidate[i] < baseline[i]) { ++result.wins; }
    }
    result.rounds      = rounds;
    result.delta_pct   = stats(delta);
    result.baseline_us = stats(baseline).median;
    result.variant_us  = stats(candidate).median;
    return result;
}

double oracle_max_rel(const std::vector<__nv_bfloat16>& x, const std::vector<float>& router,
                      const std::vector<float>& gpu, int tokens, int token) {
    double max_rel = 0.0, l2_err = 0.0, l2_ref = 0.0;
    for (int expert = 0; expert < kExperts; ++expert) {
        double reference = 0.0;
        for (int k = 0; k < kHidden; ++k) {
            reference += static_cast<double>(bf16_to_float_host(x[std::size_t(token) * kHidden + k])) *
                         static_cast<double>(router[std::size_t(expert) * kHidden + k]);
        }
        const double got = gpu[std::size_t(expert) + std::size_t(token) * kExperts];
        const double err = std::abs(got - reference);
        max_rel          = std::max(max_rel, err / std::max(std::abs(reference), 1e-3));
        l2_err += err * err;
        l2_ref += reference * reference;
    }
    return std::max(max_rel, std::sqrt(l2_err / std::max(l2_ref, 1e-30)));
}

} // namespace

int ninfer_router_tile_probe(const float* router_device, cudaStream_t stream) {
    std::printf("== HYV3 router tile probe (candidate 7) ==\n");
    constexpr int kMaxTokens = 2048;
    std::vector<__nv_bfloat16> host_x(std::size_t(kHidden) * kMaxTokens);
    std::mt19937 generator(20261229U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (auto& value : host_x) {
        value = __float2bfloat16_rn(normal(generator));
    }
    std::vector<float> host_router(std::size_t(kExperts) * kHidden);
    cuda_check(cudaMemcpy(host_router.data(), router_device,
                          host_router.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "router probe copy router");

    __nv_bfloat16* device_x = nullptr;
    float* device_out       = nullptr;
    float* device_ref       = nullptr;
    cuda_check(cudaMalloc(&device_x, host_x.size() * sizeof(__nv_bfloat16)), "router probe x");
    cuda_check(cudaMalloc(&device_out, std::size_t(kExperts) * kMaxTokens * sizeof(float)),
               "router probe out");
    cuda_check(cudaMalloc(&device_ref, std::size_t(kExperts) * kMaxTokens * sizeof(float)),
               "router probe ref");
    cuda_check(cudaMemcpy(device_x, host_x.data(), host_x.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice),
               "router probe upload x");
    DeviceBufferLike burn_src{nullptr, std::size_t(256) << 20};
    DeviceBufferLike burn_dst{nullptr, std::size_t(256) << 20};
    cuda_check(cudaMalloc(&burn_src.data, burn_src.bytes), "router probe burn src");
    cuda_check(cudaMalloc(&burn_dst.data, burn_dst.bytes), "router probe burn dst");
    cuda_check(cudaMemset(burn_src.data, 0x3c, burn_src.bytes), "router probe burn fill");
    cuda_check(cudaMemset(burn_dst.data, 0, burn_dst.bytes), "router probe burn fill");

    int failures = 0;
    const int rounds = 25;
    std::vector<int> decode_widths;
    for (int t = 1; t <= 12; ++t) { decode_widths.push_back(t); }
    const std::vector<int> prefill_widths = {805, 1239, 1433, 2048};

    // Correctness: every variant against the production tile-4 bytes, every decode width
    // and every prefill width. Also FP64 oracle on selected tokens.
    int tile8_worst = 8; // highest decode width where tile8 stays bitwise identical
    for (int tokens : decode_widths) {
        launch_variant(0, device_x, router_device, tokens, device_ref, stream);
        launch_variant(1, device_x, router_device, tokens, device_out, stream);
        cuda_check(cudaStreamSynchronize(stream), "router probe compare sync");
        std::vector<float> ref(std::size_t(kExperts) * tokens), got(ref.size());
        cuda_check(cudaMemcpy(ref.data(), device_ref, ref.size() * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "router probe read ref");
        cuda_check(cudaMemcpy(got.data(), device_out, got.size() * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "router probe read out");
        const bool equal = std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0;
        if (!equal) {
            ++failures;
            tile8_worst = std::min(tile8_worst, tokens - 1);
            std::printf("[FAIL] T=%d tile8 bitwise differs from tile4\n", tokens);
        }
        if (tokens == 7 || tokens == 8 || tokens == 12) {
            const double rel = oracle_max_rel(host_x, host_router, ref, tokens, 0);
            std::printf("[oracle] T=%d tile4 max_rel=%.3e %s\n", tokens, rel,
                        rel < 1e-3 ? "OK" : "FAIL");
            if (rel >= 1e-3) { ++failures; }
        }
    }
    for (int tokens : prefill_widths) {
        launch_variant(0, device_x, router_device, tokens, device_ref, stream);
        for (int id = 2; id < static_cast<int>(sizeof(kVariants) / sizeof(kVariants[0])); ++id) {
            launch_variant(id, device_x, router_device, tokens, device_out, stream);
            cuda_check(cudaStreamSynchronize(stream), "router probe compare sync");
            std::vector<float> ref(std::size_t(kExperts) * tokens), got(ref.size());
            cuda_check(cudaMemcpy(ref.data(), device_ref, ref.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost),
                       "router probe read ref");
            cuda_check(cudaMemcpy(got.data(), device_out, got.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost),
                       "router probe read out");
            if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
                ++failures;
                std::printf("[FAIL] T=%d %s bitwise differs from tile4\n", tokens,
                            kVariants[id].name);
            }
        }
        // Oracle coverage on the first, middle and last token.
        std::vector<float> ref(std::size_t(kExperts) * tokens);
        cuda_check(cudaMemcpy(ref.data(), device_ref, ref.size() * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "router probe read ref");
        for (int token : {0, tokens / 2, tokens - 1}) {
            const double rel = oracle_max_rel(host_x, host_router, ref, tokens, token);
            std::printf("[oracle] T=%d token=%d tile4 max_rel=%.3e %s\n", tokens, token, rel,
                        rel < 1e-3 ? "OK" : "FAIL");
            if (rel >= 1e-3) { ++failures; }
        }
    }

    // Decode: tile8 against tile4 at every width; primary T=7/8.
    std::printf("-- decode: tile8 vs tile4 (cold L2, %d AB/BA rounds) --\n", rounds);
    std::vector<Outcome> decode_outcomes;
    for (int tokens : decode_widths) {
        const Outcome o = paired(1, device_x, router_device, tokens, device_out, burn_src, burn_dst,
                                 stream, rounds);
        decode_outcomes.push_back(o);
        std::printf("[time] T=%d tile4 %.2f us | tile8 %.2f us | delta p10 %+.1f%% p50 %+.1f%% "
                    "p90 %+.1f%% min %+.1f%% max %+.1f%% wins %d/%d\n",
                    tokens, o.baseline_us, o.variant_us, o.delta_pct.p10, o.delta_pct.median,
                    o.delta_pct.p90, o.delta_pct.min, o.delta_pct.max, o.wins, o.rounds);
    }

    // Prefill: all multi variants on the two primary widths, then the best one on coverage.
    std::printf("-- prefill: multi-expert/x-reuse vs tile4 (cold L2, %d AB/BA rounds) --\n",
                rounds);
    struct PrefillOutcome {
        int variant;
        int tokens;
        Outcome outcome;
    };
    std::vector<PrefillOutcome> prefill;
    for (int tokens : {1433, 2048}) {
        for (int id = 2; id < static_cast<int>(sizeof(kVariants) / sizeof(kVariants[0])); ++id) {
            const Outcome o = paired(id, device_x, router_device, tokens, device_out, burn_src,
                                     burn_dst, stream, rounds);
            prefill.push_back({id, tokens, o});
            std::printf("[time] T=%d %s %.2f us vs tile4 %.2f us | delta p10 %+.1f%% p50 %+.1f%% "
                        "p90 %+.1f%% min %+.1f%% max %+.1f%% wins %d/%d\n",
                        tokens, kVariants[id].name, o.variant_us, o.baseline_us,
                        o.delta_pct.p10, o.delta_pct.median, o.delta_pct.p90, o.delta_pct.min,
                        o.delta_pct.max, o.wins, o.rounds);
        }
    }
    for (int tokens : {805, 1239}) {
        for (int id = 2; id < static_cast<int>(sizeof(kVariants) / sizeof(kVariants[0])); ++id) {
            if (kVariants[id].columns == 4 && kVariants[id].experts_per_block == 16) {
                const Outcome o = paired(id, device_x, router_device, tokens, device_out, burn_src,
                                         burn_dst, stream, rounds);
                std::printf("[time] T=%d %s %.2f us vs tile4 %.2f us | delta p10 %+.1f%% p50 "
                            "%+.1f%% p90 %+.1f%% min %+.1f%% max %+.1f%% wins %d/%d\n",
                            tokens, kVariants[id].name, o.variant_us, o.baseline_us,
                            o.delta_pct.p10, o.delta_pct.median, o.delta_pct.p90,
                            o.delta_pct.min, o.delta_pct.max, o.wins, o.rounds);
            }
        }
    }

    // Verdict per the candidate-7 Go gate: median and p90 negative and at least 20%.
    auto gate = [](const Outcome& o) {
        return o.delta_pct.median <= -20.0 && o.delta_pct.p90 < 0.0;
    };
    for (int index : {6, 7}) { // T=7 and T=8 in decode_widths
        const Outcome& o = decode_outcomes[index];
        std::printf("[gate] decode T=%d tile8: p50 %+.1f%% p90 %+.1f%% saving %.2f us -> %s\n",
                    index + 1, o.delta_pct.median, o.delta_pct.p90, o.baseline_us - o.variant_us,
                    gate(o) ? "PASS" : "NO-GO");
    }
    for (const auto& entry : prefill) {
        if (entry.tokens != 1433 && entry.tokens != 2048) { continue; }
        if (entry.outcome.delta_pct.median > -20.0) { continue; }
        std::printf("[gate] prefill T=%d %s: p50 %+.1f%% p90 %+.1f%% -> %s\n", entry.tokens,
                    kVariants[entry.variant].name, entry.outcome.delta_pct.median,
                    entry.outcome.delta_pct.p90, gate(entry.outcome) ? "PASS" : "NO-GO");
    }

    cuda_check(cudaFree(burn_dst.data), "router probe free");
    cuda_check(cudaFree(burn_src.data), "router probe free");
    cuda_check(cudaFree(device_ref), "router probe free");
    cuda_check(cudaFree(device_out), "router probe free");
    cuda_check(cudaFree(device_x), "router probe free");
    std::printf("%s HYV3 router tile probe\n", failures ? "FAIL" : "PASS");
    return failures;
}
