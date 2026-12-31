#include "bf16_rows_probe.h"

#include "core/qtype.h"
#include "core/weight.h"
#include "layer_bank_burn.h"
#include "models/hyv3/parameters.h"
#include "ops/linear/bf16/bf16_general.cuh"
#include "ops/linear/bf16/bf16_simt.cuh"
#include "ops/linear/bf16/bf16_vector.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::ops::detail;
using ninfer::test::ReductionCriterion;
using ninfer::test::bf16_to_f32;
using ninfer::test::cuda_check;
using ninfer::test::verify_reduction;

constexpr int kMaxTokens = 12;
constexpr int kRowsW = 4;
constexpr int kRowsR = 4;

struct ShapeCase {
    const char* name;
    int shape_id;
    int N;
    int K;
    int P;
    const Weight* weight[2];
    bool bf16_output;
    bool full_oracle;
};

struct InputSet {
    int K = 0;
    std::vector<float> host;
    __nv_bfloat16* device = nullptr;
};

template <class Fn, int T = 1>
void dispatch_tokens(int tokens, const Fn& fn) {
    if constexpr (T < kMaxTokens) {
        if (tokens != T) {
            dispatch_tokens<Fn, T + 1>(tokens, fn);
            return;
        }
    }
    fn(std::integral_constant<int, T>{});
}

template <int P, int N, int K, int W, int R, int Tokens, class Out>
__global__ __launch_bounds__(W * 32) void rows_probe_kernel(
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

template <int P, int N, int K, int Tokens, class Out>
void launch_rows(const __nv_bfloat16* x, const __nv_bfloat16* w0,
                 const __nv_bfloat16* w1, Out* out0, Out* out1, cudaStream_t stream) {
    constexpr int blocks = P * N / (kRowsW * kRowsR);
    rows_probe_kernel<P, N, K, kRowsW, kRowsR, Tokens, Out>
        <<<blocks, kRowsW * 32, 0, stream>>>(x, w0, w1, out0, out1);
}

void launch_candidate(const ShapeCase& shape, int tokens, const InputSet& input, void* out,
                      cudaStream_t stream) {
    const auto* x = input.device;
    dispatch_tokens(tokens, [&](auto token_tag) {
        constexpr int T = decltype(token_tag)::value;
        switch (shape.shape_id) {
        case 0: {
            auto* out0 = static_cast<float*>(out);
            auto* out1 = out0 + std::size_t(shape.N) * T;
            launch_rows<2, 768, 2048, T, float>(
                x, static_cast<const __nv_bfloat16*>(shape.weight[0]->qdata),
                static_cast<const __nv_bfloat16*>(shape.weight[1]->qdata), out0, out1, stream);
            break;
        }
        case 1: {
            auto* out0 = static_cast<float*>(out);
            launch_rows<1, 2048, 768, T, float>(
                x, static_cast<const __nv_bfloat16*>(shape.weight[0]->qdata), nullptr, out0,
                nullptr, stream);
            break;
        }
        case 2: {
            auto* out0 = static_cast<float*>(out);
            auto* out1 = out0 + std::size_t(shape.N) * T;
            launch_rows<2, 6912, 2048, T, float>(
                x, static_cast<const __nv_bfloat16*>(shape.weight[0]->qdata),
                static_cast<const __nv_bfloat16*>(shape.weight[1]->qdata), out0, out1, stream);
            break;
        }
        case 3: {
            auto* out0 = static_cast<__nv_bfloat16*>(out);
            launch_rows<1, 2048, 6912, T, __nv_bfloat16>(
                x, static_cast<const __nv_bfloat16*>(shape.weight[0]->qdata), nullptr, out0,
                nullptr, stream);
            break;
        }
        default: throw std::runtime_error("BF16 rows probe: unknown shape");
        }
    });
}

void launch_baseline(const ShapeCase& shape, int tokens, const InputSet& input, void* out,
                     cudaStream_t stream) {
    const auto* x = input.device;
    dispatch_tokens(tokens, [&](auto token_tag) {
        constexpr int T = decltype(token_tag)::value;
        if (shape.P == 2) {
            auto* out0 = static_cast<float*>(out);
            auto* out1 = out0 + std::size_t(shape.N) * T;
            GemvProducts products{};
            products.weight[0] = static_cast<const __nv_bfloat16*>(shape.weight[0]->qdata);
            products.weight[1] = static_cast<const __nv_bfloat16*>(shape.weight[1]->qdata);
            products.out[0]    = out0;
            products.out[1]    = out1;
            products.fp32[0]   = true;
            products.fp32[1]   = true;
            products.n[0]      = shape.N;
            products.n[1]      = shape.N;
            products.out_stride[0] = shape.N;
            products.out_stride[1] = shape.N;
            products.first_block[0] = 0;
            products.first_block[1] = shape.N / kGemvWarps;
            products.count          = 2;
            const int blocks        = 2 * shape.N / kGemvWarps;
            bf16_general_gemv_together_kernel<T>
                <<<blocks, kGemvWarps * 32, 0, stream>>>(x, products, shape.K);
        } else if (shape.bf16_output) {
            const int blocks = (shape.N + kGemvWarps - 1) / kGemvWarps;
            bf16_general_gemv_kernel<T, __nv_bfloat16>
                <<<blocks, kGemvWarps * 32, 0, stream>>>(
                    x, static_cast<const __nv_bfloat16*>(shape.weight[0]->qdata),
                    static_cast<__nv_bfloat16*>(out), shape.N, shape.K);
        } else {
            const int blocks = (shape.N + kGemvWarps - 1) / kGemvWarps;
            bf16_general_gemv_kernel<T, float>
                <<<blocks, kGemvWarps * 32, 0, stream>>>(
                    x, static_cast<const __nv_bfloat16*>(shape.weight[0]->qdata),
                    static_cast<float*>(out), shape.N, shape.K);
        }
    });
}

InputSet make_input(int K) {
    InputSet input;
    input.K = K;
    input.host.resize(std::size_t(K) * kMaxTokens);
    std::mt19937 generator(20261230U + static_cast<unsigned>(K));
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (float& value : input.host) {
        const auto bits = ninfer::test::f32_to_bf16(normal(generator));
        value           = bf16_to_f32(bits);
    }
    cuda_check(cudaMalloc(&input.device, input.host.size() * sizeof(float)), "rows probe x alloc");
    return input;
}

void upload_input(InputSet& input, cudaStream_t stream) {
    std::vector<std::uint16_t> bits(input.host.size());
    for (std::size_t i = 0; i < input.host.size(); ++i) {
        bits[i] = ninfer::test::f32_to_bf16(input.host[i]);
    }
    cuda_check(cudaMemcpyAsync(input.device, bits.data(), bits.size() * sizeof(std::uint16_t),
                               cudaMemcpyHostToDevice, stream),
               "rows probe x upload");
    cuda_check(cudaStreamSynchronize(stream), "rows probe x upload sync");
}

std::vector<float> weight_to_host(const Weight& weight, cudaStream_t stream) {
    std::vector<std::uint16_t> raw(std::size_t(weight.n) * weight.k);
    cuda_check(cudaMemcpyAsync(raw.data(), weight.qdata, raw.size() * sizeof(std::uint16_t),
                               cudaMemcpyDeviceToHost, stream),
               "rows probe weight copy");
    cuda_check(cudaStreamSynchronize(stream), "rows probe weight copy sync");
    std::vector<float> values(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) { values[i] = bf16_to_f32(raw[i]); }
    return values;
}

int oracle_check(const ShapeCase& shape, int tokens, const InputSet& input, const void* out,
                 const std::vector<std::vector<float>>& host_weights) {
    const std::size_t out_elements_per_product =
        std::size_t(shape.N) * tokens * (shape.bf16_output ? sizeof(std::uint16_t) : sizeof(float));
    std::vector<double> actual;
    std::vector<double> expected;
    const int sample_rows = shape.full_oracle ? shape.N : std::min(shape.N, 64);
    std::vector<int> rows;
    rows.reserve(sample_rows);
    for (int i = 0; i < sample_rows; ++i) {
        rows.push_back(shape.full_oracle
                           ? i
                           : static_cast<int>(std::int64_t(i) * shape.N / sample_rows));
    }
    const ReductionCriterion criterion =
        shape.bf16_output ? ReductionCriterion{1.0 / 256, 1.0e-6, 2.0 / 256}
                          : ReductionCriterion{1.0e-5, 1.0e-6, 2.0e-5};
    int failures = 0;
    for (int p = 0; p < shape.P; ++p) {
        const auto& host_weight = host_weights[p];
        std::vector<std::uint8_t> raw(out_elements_per_product);
        cuda_check(cudaMemcpy(raw.data(),
                              static_cast<const std::uint8_t*>(out) +
                                  p * out_elements_per_product,
                              raw.size(), cudaMemcpyDeviceToHost),
                   "rows probe out copy");
        for (int t = 0; t < tokens; ++t) {
            const float* x_row = input.host.data() + std::size_t(t) * shape.K;
            for (int r : rows) {
                double sum = 0.0;
                const float* w_row = host_weight.data() + std::size_t(r) * shape.K;
                for (int k = 0; k < shape.K; ++k) {
                    sum += static_cast<double>(w_row[k]) * static_cast<double>(x_row[k]);
                }
                expected.push_back(sum);
                const std::size_t local_index = std::size_t(t) * shape.N + r;
                if (shape.bf16_output) {
                    std::uint16_t bits = 0;
                    std::memcpy(&bits, raw.data() + local_index * sizeof(std::uint16_t),
                                sizeof(bits));
                    actual.push_back(bf16_to_f32(bits));
                } else {
                    float value = 0.0F;
                    std::memcpy(&value, raw.data() + local_index * sizeof(float), sizeof(value));
                    actual.push_back(value);
                }
            }
        }
    }
    const std::string label = std::string("BF16 rows oracle ") + shape.name + " T=" +
                              std::to_string(tokens) +
                              (shape.full_oracle ? " full" : " rows=64");
    failures += verify_reduction(label, actual, expected, criterion);
    return failures;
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

struct Burn {
    void* src = nullptr;
    void* dst = nullptr;
    std::size_t bytes = std::size_t(256) << 20;
};

Burn make_burn() {
    Burn burn;
    cuda_check(cudaMalloc(&burn.src, burn.bytes), "rows probe burn src");
    cuda_check(cudaMalloc(&burn.dst, burn.bytes), "rows probe burn dst");
    cuda_check(cudaMemset(burn.src, 0x3c, burn.bytes), "rows probe burn fill");
    cuda_check(cudaMemset(burn.dst, 0, burn.bytes), "rows probe burn fill");
    cuda_check(cudaDeviceSynchronize(), "rows probe burn sync");
    return burn;
}

double measure(const ShapeCase& shape, int tokens, const InputSet& input, void* out,
               const Burn& burn, cudaStream_t stream, bool candidate) {
    constexpr int kRepeats = 8;
    for (int pass = 0; pass < 4; ++pass) {
        ninfer_layer_bank_burn(burn.src, burn.bytes, burn.dst, stream);
    }
    cudaEvent_t start = nullptr, stop = nullptr;
    cuda_check(cudaEventCreate(&start), "rows probe event create");
    cuda_check(cudaEventCreate(&stop), "rows probe event create");
    cuda_check(cudaEventRecord(start, stream), "rows probe record");
    for (int repeat = 0; repeat < kRepeats; ++repeat) {
        if (candidate) {
            launch_candidate(shape, tokens, input, out, stream);
        } else {
            launch_baseline(shape, tokens, input, out, stream);
        }
    }
    cuda_check(cudaEventRecord(stop, stream), "rows probe record");
    cuda_check(cudaEventSynchronize(stop), "rows probe sync");
    cuda_check(cudaGetLastError(), "rows probe launch");
    float ms = 0.0F;
    cuda_check(cudaEventElapsedTime(&ms, start, stop), "rows probe elapsed");
    cuda_check(cudaEventDestroy(start), "rows probe destroy");
    cuda_check(cudaEventDestroy(stop), "rows probe destroy");
    return static_cast<double>(ms) * 1000.0 / kRepeats;
}

struct Outcome {
    double base_us = 0, cand_us = 0;
    Stats delta_pct;
    int wins = 0;
    int rounds = 0;
};

Outcome paired(const ShapeCase& shape, int tokens, const InputSet& input, void* base_out,
               void* cand_out, const Burn& burn, cudaStream_t stream, int rounds) {
    Outcome result;
    std::vector<double> base, cand;
    for (int round = 0; round < rounds; ++round) {
        double b = 0.0, c = 0.0;
        if ((round & 1) == 0) {
            b = measure(shape, tokens, input, base_out, burn, stream, false);
            c = measure(shape, tokens, input, cand_out, burn, stream, true);
        } else {
            c = measure(shape, tokens, input, cand_out, burn, stream, true);
            b = measure(shape, tokens, input, base_out, burn, stream, false);
        }
        base.push_back(b);
        cand.push_back(c);
    }
    std::vector<double> delta;
    for (std::size_t i = 0; i < base.size(); ++i) {
        delta.push_back((cand[i] - base[i]) / base[i] * 100.0);
        if (cand[i] < base[i]) { ++result.wins; }
    }
    result.rounds    = rounds;
    result.delta_pct = stats(delta);
    result.base_us   = stats(base).median;
    result.cand_us   = stats(cand).median;
    return result;
}

} // namespace

int ninfer_bf16_rows_probe(const ninfer::models::hyv3::Parameters& parameters,
                           cudaStream_t stream) {
    std::printf("== HYV3 BF16 rows coverage probe (N1) ==\n");
    if (parameters.blocks.empty() || !parameters.blocks.at(0).dense.has_value()) {
        std::printf("FAIL HYV3 BF16 rows probe: no dense block\n");
        return 1;
    }
    const auto& dense  = *parameters.blocks.at(0).dense;
    const ninfer::models::hyv3::MoeParameters* moe = nullptr;
    for (const auto& block : parameters.blocks) {
        if (block.moe.has_value()) {
            moe = &*block.moe;
            break;
        }
    }
    if (moe == nullptr) {
        std::printf("FAIL HYV3 BF16 rows probe: no MoE block\n");
        return 1;
    }
    const auto& shared = moe->shared;
    const ShapeCase shapes[] = {
        {"shared pair 768x2048", 0, 768, 2048, 2, {&shared.gate, &shared.up}, false, true},
        {"shared down 2048x768", 1, 2048, 768, 1, {&shared.down, nullptr}, false, true},
        {"dense0 pair 6912x2048", 2, 6912, 2048, 2, {&dense.gate, &dense.up}, false, false},
        {"dense0 down 2048x6912", 3, 2048, 6912, 1, {&dense.down, nullptr}, true, false},
    };
    std::vector<ShapeCase> active;
    for (const auto& shape : shapes) {
        bool bf16 = true;
        for (int p = 0; p < shape.P; ++p) {
            bf16 = bf16 && shape.weight[p] != nullptr && shape.weight[p]->qtype == QType::BF16 &&
                   shape.weight[p]->n == shape.N && shape.weight[p]->k == shape.K &&
                   shape.weight[p]->qdata != nullptr;
        }
        if (!bf16) {
            std::printf("[skip] %s: weights are not BF16 in this artifact\n", shape.name);
            continue;
        }
        active.push_back(shape);
    }
    if (active.empty()) {
        std::printf("PASS HYV3 BF16 rows probe (no BF16 shared/dense shapes in artifact)\n");
        return 0;
    }

    InputSet input768  = make_input(768);
    InputSet input2048 = make_input(2048);
    InputSet input6912 = make_input(6912);
    upload_input(input768, stream);
    upload_input(input2048, stream);
    upload_input(input6912, stream);
    const auto input_for = [&](int K) -> const InputSet& {
        if (K == 768) return input768;
        if (K == 2048) return input2048;
        return input6912;
    };

    std::size_t max_out_bytes = 0;
    for (const auto& shape : active) {
        const std::size_t out_bytes = std::size_t(shape.P) * shape.N * kMaxTokens *
                                      (shape.bf16_output ? sizeof(std::uint16_t) : sizeof(float));
        max_out_bytes = std::max(max_out_bytes, out_bytes);
    }
    void* base_out = nullptr;
    void* cand_out = nullptr;
    cuda_check(cudaMalloc(&base_out, max_out_bytes), "rows probe base out");
    cuda_check(cudaMalloc(&cand_out, max_out_bytes), "rows probe cand out");
    const Burn burn = make_burn();

    int failures = 0;
    const int rounds = 25;
    for (const auto& shape : active) {
        const auto& input = input_for(shape.K);
        std::printf("-- %s --\n", shape.name);
        std::vector<std::vector<float>> host_weights(shape.P);
        for (int p = 0; p < shape.P; ++p) {
            host_weights[p] = weight_to_host(*shape.weight[p], stream);
        }
        for (int tokens = 1; tokens <= kMaxTokens; ++tokens) {
            const std::size_t out_bytes = std::size_t(shape.P) * shape.N * tokens *
                                          (shape.bf16_output ? sizeof(std::uint16_t) : sizeof(float));
            cuda_check(cudaMemset(base_out, 0xcd, out_bytes), "rows probe base clear");
            cuda_check(cudaMemset(cand_out, 0xcd, out_bytes), "rows probe cand clear");
            launch_baseline(shape, tokens, input, base_out, stream);
            launch_candidate(shape, tokens, input, cand_out, stream);
            cuda_check(cudaStreamSynchronize(stream), "rows probe compare sync");
            cuda_check(cudaGetLastError(), "rows probe compare launch");
            std::vector<std::uint8_t> base_bytes(out_bytes), cand_bytes(out_bytes);
            cuda_check(cudaMemcpy(base_bytes.data(), base_out, out_bytes, cudaMemcpyDeviceToHost),
                       "rows probe read base");
            cuda_check(cudaMemcpy(cand_bytes.data(), cand_out, out_bytes, cudaMemcpyDeviceToHost),
                       "rows probe read cand");
            const bool equal = base_bytes == cand_bytes;
            if (!equal) {
                std::size_t first = 0;
                while (first < base_bytes.size() && base_bytes[first] == cand_bytes[first]) {
                    ++first;
                }
                std::printf("[FAIL] %s T=%d candidate differs from GEMV at byte %zu\n", shape.name,
                            tokens, first);
                ++failures;
            } else {
                std::printf("[bits] %s T=%d diffs=0\n", shape.name, tokens);
            }
            failures += oracle_check(shape, tokens, input, cand_out, host_weights);
            const Outcome o = paired(shape, tokens, input, base_out, cand_out, burn, stream, rounds);
            const char* verdict =
                tokens == kMaxTokens ? "CONTROL" : (o.delta_pct.median < 0.0 && o.delta_pct.p90 < 0.0)
                                                         ? "WIN"
                                                         : "NO-GO";
            std::printf("[time] %s T=%d base %.2f us | cand %.2f us | delta p10 %+.1f%% p50 "
                        "%+.1f%% p90 %+.1f%% min %+.1f%% max %+.1f%% wins %d/%d -> %s\n",
                        shape.name, tokens, o.base_us, o.cand_us, o.delta_pct.p10,
                        o.delta_pct.median, o.delta_pct.p90, o.delta_pct.min, o.delta_pct.max,
                        o.wins, o.rounds, verdict);
        }
    }

    cuda_check(cudaFree(burn.dst), "rows probe free");
    cuda_check(cudaFree(burn.src), "rows probe free");
    cuda_check(cudaFree(cand_out), "rows probe free");
    cuda_check(cudaFree(base_out), "rows probe free");
    cuda_check(cudaFree(input6912.device), "rows probe free");
    cuda_check(cudaFree(input2048.device), "rows probe free");
    cuda_check(cudaFree(input768.device), "rows probe free");
    std::printf("%s HYV3 BF16 rows probe\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
