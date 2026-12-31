#include "norm_q8_probe.h"

#include "layer_bank_burn.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/op_tester.h"
#include "ninfer/ops/rmsnorm.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr int kD         = 2048;
constexpr int kMaxTokens = 12;
constexpr int kRepeats   = 16;

float bf16_value(std::uint16_t bits) {
    const std::uint32_t word = std::uint32_t(bits) << 16;
    float value;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

// Independent host encoding of the planar q8_1 activation read as [k, rows] (row r at
// r * k + i): d = amax / 127, q = round(x / d), sum the unquantized values in the kernel's
// xor-tree order, all in FP32 from the stored BF16 values.
std::vector<std::uint8_t> host_q8(const std::vector<std::uint16_t>& values, int rows) {
    const int k                 = kD;
    const std::size_t scales    = ops::gguf::vector_activation_scales_offset(k, rows);
    std::vector<std::uint8_t> out(ops::gguf::vector_activation_bytes(k, rows), 0);
    for (int column = 0; column < rows; ++column) {
        for (int block = 0; block < k / 32; ++block) {
            float x[32];
            float amax = 0.0F;
            for (int i = 0; i < 32; ++i) {
                x[i]   = bf16_value(values[std::size_t(column) * k + 32 * block + i]);
                amax   = std::max(amax, std::fabs(x[i]));
            }
            const float d = amax / 127.0F;
            for (int i = 0; i < 32; ++i) {
                const auto q =
                    amax == 0.0F ? 0 : static_cast<std::int8_t>(std::roundf(x[i] / d));
                out[std::size_t(column) * k + 32 * block + i] =
                    static_cast<std::uint8_t>(q);
            }
            float sum[32];
            std::copy(x, x + 32, sum);
            for (int offset = 16; offset > 0; offset >>= 1) {
                float next[32];
                for (int i = 0; i < 32; ++i) { next[i] = sum[i] + sum[i ^ offset]; }
                std::copy(next, next + 32, sum);
            }
            const half2 pair = __halves2half2(__float2half(d), __float2half(sum[0]));
            std::memcpy(out.data() + scales +
                            (std::size_t(column) * (k / 32) + block) * sizeof(pair),
                        &pair, sizeof(pair));
        }
    }
    return out;
}

int ordered_bf16(std::uint16_t bits) {
    const int magnitude = static_cast<int>(bits & 0x7fffU);
    return (bits & 0x8000U) != 0 ? -magnitude : magnitude;
}

struct OracleError {
    double relative_l2 = 0.0;
    int max_ulp        = 0;
};

OracleError against_oracle(const std::vector<std::uint16_t>& actual,
                           const std::vector<double>& expected) {
    double difference = 0.0, reference = 0.0;
    int max_ulp = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double a = bf16_value(actual[i]);
        difference += (a - expected[i]) * (a - expected[i]);
        reference += expected[i] * expected[i];
        const int ulp = std::abs(ordered_bf16(f32_to_bf16(static_cast<float>(a))) -
                                 ordered_bf16(f32_to_bf16(static_cast<float>(expected[i]))));
        max_ulp = std::max(max_ulp, ulp);
    }
    // An all-zero expected row has no relative scale; its only acceptable error is zero.
    const double relative =
        reference > 0.0 ? std::sqrt(difference / reference)
                        : (difference == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
    return {relative, max_ulp};
}

std::vector<double> rmsnorm_oracle(const std::vector<std::uint16_t>& input,
                                   const std::vector<float>& weight, int tokens, float eps) {
    std::vector<double> output(std::size_t(kD) * tokens);
    for (int row = 0; row < tokens; ++row) {
        const std::size_t base = std::size_t(row) * kD;
        double sum_squares     = 0.0;
        for (int d = 0; d < kD; ++d) {
            const double value = bf16_value(input[base + d]);
            sum_squares += value * value;
        }
        const double inverse = 1.0 / std::sqrt(sum_squares / double(kD) + double(eps));
        for (int d = 0; d < kD; ++d) {
            output[base + d] =
                double(bf16_value(input[base + d])) * inverse * double(weight[d]);
        }
    }
    return output;
}

struct Burn {
    void* src  = nullptr;
    void* dst  = nullptr;
    std::size_t bytes = std::size_t(256) << 20;
};

Burn make_burn() {
    Burn burn;
    cuda_check(cudaMalloc(&burn.src, burn.bytes), "norm q8 probe burn src");
    cuda_check(cudaMalloc(&burn.dst, burn.bytes), "norm q8 probe burn dst");
    cuda_check(cudaMemset(burn.src, 0x3c, burn.bytes), "norm q8 probe burn fill");
    cuda_check(cudaMemset(burn.dst, 0, burn.bytes), "norm q8 probe burn fill");
    cuda_check(cudaDeviceSynchronize(), "norm q8 probe burn sync");
    return burn;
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

double measure_two(const Tensor& tx, const Tensor& tw, float eps, Tensor& out, void* q8,
                   int tokens, const Burn& burn, cudaStream_t stream) {
    for (int pass = 0; pass < 4; ++pass) {
        ninfer_layer_bank_burn(burn.src, burn.bytes, burn.dst, stream);
    }
    cudaEvent_t start = nullptr, stop = nullptr;
    cuda_check(cudaEventCreate(&start), "norm q8 probe event create");
    cuda_check(cudaEventCreate(&stop), "norm q8 probe event create");
    cuda_check(cudaEventRecord(start, stream), "norm q8 probe event record");
    for (int repeat = 0; repeat < kRepeats; ++repeat) {
        ops::rmsnorm(tx, tw, eps, false, out, stream);
        ops::gguf::quantize_vector_activation(
            static_cast<const __nv_bfloat16*>(out.data), kD, tokens, nullptr, q8, stream, false);
    }
    cuda_check(cudaEventRecord(stop, stream), "norm q8 probe event record");
    cuda_check(cudaEventSynchronize(stop), "norm q8 probe event sync");
    float ms = 0.0F;
    cuda_check(cudaEventElapsedTime(&ms, start, stop), "norm q8 probe event elapsed");
    cuda_check(cudaEventDestroy(start), "norm q8 probe event destroy");
    cuda_check(cudaEventDestroy(stop), "norm q8 probe event destroy");
    return static_cast<double>(ms) * 1000.0 / kRepeats;
}

double measure_fused(const Tensor& tx, const Tensor& tw, float eps, Tensor& out, void* q8,
                     const Burn& burn, cudaStream_t stream) {
    for (int pass = 0; pass < 4; ++pass) {
        ninfer_layer_bank_burn(burn.src, burn.bytes, burn.dst, stream);
    }
    cudaEvent_t start = nullptr, stop = nullptr;
    cuda_check(cudaEventCreate(&start), "norm q8 probe event create");
    cuda_check(cudaEventCreate(&stop), "norm q8 probe event create");
    cuda_check(cudaEventRecord(start, stream), "norm q8 probe event record");
    for (int repeat = 0; repeat < kRepeats; ++repeat) {
        ops::rmsnorm_quantize(tx, tw, eps, false, nullptr, out, q8, kD, stream, false);
    }
    cuda_check(cudaEventRecord(stop, stream), "norm q8 probe event record");
    cuda_check(cudaEventSynchronize(stop), "norm q8 probe event sync");
    float ms = 0.0F;
    cuda_check(cudaEventElapsedTime(&ms, start, stop), "norm q8 probe event elapsed");
    cuda_check(cudaEventDestroy(start), "norm q8 probe event destroy");
    cuda_check(cudaEventDestroy(stop), "norm q8 probe event destroy");
    return static_cast<double>(ms) * 1000.0 / kRepeats;
}

} // namespace

int ninfer_norm_q8_probe(const float* norm_weight, float eps, cudaStream_t stream) {
    std::printf("== HYV3 D=2048 plain RMSNorm + q8_1 fusion probe (N2) ==\n");
    if (norm_weight == nullptr) { throw std::runtime_error("norm q8 probe: null weight"); }

    std::vector<float> host_weight(kD);
    cuda_check(cudaMemcpy(host_weight.data(), norm_weight, kD * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "norm q8 probe copy weight");

    std::mt19937 generator(20261231U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<std::uint16_t> host_time(std::size_t(kD) * kMaxTokens);
    for (auto& bits : host_time) { bits = f32_to_bf16(normal(generator)); }

    std::vector<std::uint16_t> host_func = host_time;
    // Row 0: all +0; row 1: all -0; row 2: zero blocks and one outlier; row 3: mixed signed
    // zero blocks beside normal values. Rows 4..11 are ordinary BF16 normal values.
    std::fill(host_func.begin(), host_func.begin() + kD, std::uint16_t(0x0000));
    std::fill(host_func.begin() + kD, host_func.begin() + 2 * kD, std::uint16_t(0x8000));
    for (int i = 64; i < 96; ++i) { host_func[2 * kD + i] = 0x0000; }
    host_func[2 * kD + 200] = f32_to_bf16(3000.0F);
    for (int i = 64; i < 96; ++i) {
        host_func[3 * kD + i] = ((i & 1) == 0) ? 0x0000 : 0x8000;
    }

    float* device_weight = nullptr;
    bool allocated_weight = false;
    if ((reinterpret_cast<std::uintptr_t>(norm_weight) & (alignof(float2) - 1)) != 0) {
        cuda_check(cudaMalloc(&device_weight, kD * sizeof(float)), "norm q8 probe weight");
        allocated_weight = true;
        cuda_check(cudaMemcpyAsync(device_weight, norm_weight, kD * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream),
                   "norm q8 probe weight copy");
        cuda_check(cudaStreamSynchronize(stream), "norm q8 probe weight sync");
    } else {
        device_weight = const_cast<float*>(norm_weight);
    }

    const std::size_t max_elems = std::size_t(kD) * kMaxTokens;
    const std::size_t max_q8    = ops::gguf::vector_activation_bytes(kD, kMaxTokens);
    std::uint16_t* device_x_func  = nullptr;
    std::uint16_t* device_x_time  = nullptr;
    std::uint16_t* device_out_ref = nullptr;
    std::uint16_t* device_out_fused = nullptr;
    std::uint8_t* device_q8_ref   = nullptr;
    std::uint8_t* device_q8_fused = nullptr;
    cuda_check(cudaMalloc(&device_x_func, max_elems * sizeof(std::uint16_t)),
               "norm q8 probe x func");
    cuda_check(cudaMalloc(&device_x_time, max_elems * sizeof(std::uint16_t)),
               "norm q8 probe x time");
    cuda_check(cudaMalloc(&device_out_ref, max_elems * sizeof(std::uint16_t)),
               "norm q8 probe out ref");
    cuda_check(cudaMalloc(&device_out_fused, max_elems * sizeof(std::uint16_t)),
               "norm q8 probe out fused");
    cuda_check(cudaMalloc(&device_q8_ref, max_q8), "norm q8 probe q8 ref");
    cuda_check(cudaMalloc(&device_q8_fused, max_q8), "norm q8 probe q8 fused");
    cuda_check(cudaMemcpyAsync(device_x_func, host_func.data(),
                               max_elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice,
                               stream),
               "norm q8 probe upload func");
    cuda_check(cudaMemcpyAsync(device_x_time, host_time.data(),
                               max_elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice,
                               stream),
               "norm q8 probe upload time");
    cuda_check(cudaStreamSynchronize(stream), "norm q8 probe upload sync");

    const Tensor tw(device_weight, DType::FP32, {kD});
    int failures = 0;
    for (int tokens = 1; tokens <= kMaxTokens; ++tokens) {
        const std::size_t count    = std::size_t(kD) * tokens;
        const std::size_t q8_bytes = ops::gguf::vector_activation_bytes(kD, tokens);
        cuda_check(cudaMemsetAsync(device_q8_fused, 0xff, q8_bytes, stream),
                   "norm q8 probe q8 clear");
        const Tensor tx_func(device_x_func, DType::BF16, {kD, tokens});
        Tensor tout_ref(device_out_ref, DType::BF16, {kD, tokens});
        Tensor tout_fused(device_out_fused, DType::BF16, {kD, tokens});
        ops::rmsnorm(tx_func, tw, eps, false, tout_ref, stream);
        ops::gguf::quantize_vector_activation(
            reinterpret_cast<const __nv_bfloat16*>(device_out_ref), kD, tokens, nullptr,
            device_q8_ref, stream, false);
        ops::rmsnorm_quantize(tx_func, tw, eps, false, nullptr, tout_fused, device_q8_fused, kD,
                              stream, false);
        cuda_check(cudaStreamSynchronize(stream), "norm q8 probe functional sync");

        std::vector<std::uint16_t> out_ref(count), out_fused(count);
        std::vector<std::uint8_t> q8_ref(q8_bytes), q8_fused(q8_bytes);
        cuda_check(cudaMemcpy(out_ref.data(), device_out_ref, count * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost),
                   "norm q8 probe read ref out");
        cuda_check(cudaMemcpy(out_fused.data(), device_out_fused, count * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost),
                   "norm q8 probe read fused out");
        cuda_check(cudaMemcpy(q8_ref.data(), device_q8_ref, q8_bytes, cudaMemcpyDeviceToHost),
                   "norm q8 probe read ref q8");
        cuda_check(cudaMemcpy(q8_fused.data(), device_q8_fused, q8_bytes,
                              cudaMemcpyDeviceToHost),
                   "norm q8 probe read fused q8");

        const bool out_equal = out_ref == out_fused;
        const bool q8_equal  = q8_ref == q8_fused;
        const auto host_enc  = host_q8(out_fused, tokens);
        const bool host_equal = host_enc == q8_fused;
        if (!out_equal) {
            std::size_t first = 0;
            while (first < out_ref.size() && out_ref[first] == out_fused[first]) { ++first; }
            std::printf("[FAIL] T=%d out differs at %zu ref=%04x fused=%04x\n", tokens, first,
                        out_ref[first], out_fused[first]);
            ++failures;
        }
        if (!q8_equal) {
            std::size_t first = 0;
            while (first < q8_ref.size() && q8_ref[first] == q8_fused[first]) { ++first; }
            std::printf("[FAIL] T=%d q8 differs at %zu ref=%02x fused=%02x\n", tokens, first,
                        q8_ref[first], q8_fused[first]);
            ++failures;
        }
        if (!host_equal) {
            std::size_t first = 0;
            while (first < host_enc.size() && host_enc[first] == q8_fused[first]) { ++first; }
            std::printf("[FAIL] T=%d host q8 differs at %zu host=%02x fused=%02x\n", tokens,
                        first, host_enc[first], q8_fused[first]);
            ++failures;
        }
        const auto expected = rmsnorm_oracle(host_func, host_weight, tokens, eps);
        const auto oracle_error = against_oracle(out_fused, expected);
        // BF16 storage can lose up to 2^-8 relative per element; max_ulp additionally requires
        // the kernel to match the correctly rounded oracle within one storage step.
        constexpr double kStorageRelativeBound = 0x1p-8;
        const bool oracle_ok =
            oracle_error.relative_l2 <= kStorageRelativeBound && oracle_error.max_ulp <= 1;
        if (!out_equal || !q8_equal || !host_equal || !oracle_ok) {
            std::printf("[oracle] T=%d rel_l2=%.3e max_ulp=%d rel_l2=%s ulp=%s\n", tokens,
                        oracle_error.relative_l2, oracle_error.max_ulp,
                        oracle_error.relative_l2 <= kStorageRelativeBound ? "OK" : "FAIL",
                        oracle_error.max_ulp <= 1 ? "OK" : "FAIL");
            if (!oracle_ok) { ++failures; }
        } else {
            std::printf("[bits] T=%d out_diffs=0 q8_diffs=0 host_q8_diffs=0 | oracle rel_l2=%.3e "
                        "max_ulp=%d OK\n",
                        tokens, oracle_error.relative_l2, oracle_error.max_ulp);
        }
    }

    const Burn burn = make_burn();
    std::printf("-- fused norm+q8 vs rmsnorm + quantize_vector (cold L2, 25 AB/BA rounds) --\n");
    int win_count = 0, no_go_count = 0;
    for (int tokens = 1; tokens <= kMaxTokens; ++tokens) {
        const Tensor tx(device_x_time, DType::BF16, {kD, tokens});
        Tensor out_ref(device_out_ref, DType::BF16, {kD, tokens});
        Tensor out_fused(device_out_fused, DType::BF16, {kD, tokens});
        std::vector<double> base, fused;
        for (int round = 0; round < 25; ++round) {
            double b = 0.0, f = 0.0;
            if ((round & 1) == 0) {
                b = measure_two(tx, tw, eps, out_ref, device_q8_ref, tokens, burn, stream);
                f = measure_fused(tx, tw, eps, out_fused, device_q8_fused, burn, stream);
            } else {
                f = measure_fused(tx, tw, eps, out_fused, device_q8_fused, burn, stream);
                b = measure_two(tx, tw, eps, out_ref, device_q8_ref, tokens, burn, stream);
            }
            base.push_back(b);
            fused.push_back(f);
        }
        std::vector<double> delta;
        int wins = 0;
        for (std::size_t i = 0; i < base.size(); ++i) {
            delta.push_back((fused[i] - base[i]) / base[i] * 100.0);
            if (fused[i] < base[i]) { ++wins; }
        }
        const auto b = stats(base), f = stats(fused), d = stats(delta);
        const bool win = d.median < 0.0 && d.p90 < 0.0;
        if (win) {
            ++win_count;
        } else {
            ++no_go_count;
        }
        std::printf("[time] T=%d two %.2f us | fused %.2f us | delta p10 %+.1f%% p50 %+.1f%% "
                    "p90 %+.1f%% min %+.1f%% max %+.1f%% wins %d/25 -> %s\n",
                    tokens, b.median, f.median, d.p10, d.median, d.p90, d.min, d.max, wins,
                    win ? "WIN" : "NO-GO");
    }
    std::printf("[gate] widths WIN=%d/%d NO-GO=%d/%d\n", win_count, kMaxTokens, no_go_count,
                kMaxTokens);
    cuda_check(cudaFree(device_q8_fused), "norm q8 probe free");
    cuda_check(cudaFree(device_q8_ref), "norm q8 probe free");
    cuda_check(cudaFree(device_out_fused), "norm q8 probe free");
    cuda_check(cudaFree(device_out_ref), "norm q8 probe free");
    cuda_check(cudaFree(device_x_time), "norm q8 probe free");
    cuda_check(cudaFree(device_x_func), "norm q8 probe free");
    cuda_check(cudaFree(burn.dst), "norm q8 probe free");
    cuda_check(cudaFree(burn.src), "norm q8 probe free");
    if (allocated_weight) { cuda_check(cudaFree(device_weight), "norm q8 probe free"); }
    std::printf("%s HYV3 norm q8 probe\n", failures ? "FAIL" : "PASS");
    return failures;
}
