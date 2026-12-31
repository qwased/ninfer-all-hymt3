#include "core/arena.h"
#include "core/paged_kv_view.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <bit>
#include <cstring>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr int D = 128;
constexpr int QH = 32;
constexpr int KVH = 4;
constexpr int GROUP = 64;
constexpr int PAGE = kPagedKVPageSize;
constexpr float SCALE = 0.08838834764831845f;

// Attention acceptance uses normalized RMS error and a separate pointwise cap so an isolated
// corrupted element cannot disappear in the reduction. Non-finite output or reference values fail.
constexpr double kAttentionRmsAbsTolerance = 0.001;
constexpr double kAttentionRmsRelativeTolerance = 0.01;
constexpr double kAttentionGrossPointwiseCap = 0.05;

enum class AttentionStress { Typical, Zero, TinyScales, ExtremeQuery, Replay };

struct Replay {
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;

    ~Replay() {
        if (exec) { cudaGraphExecDestroy(exec); }
        if (graph) { cudaGraphDestroy(graph); }
        if (stream) { cudaStreamDestroy(stream); }
    }
};

struct AttentionError {
    double rms = 0.0;
    double reference_rms = 0.0;
    double max_abs = 0.0;
    bool finite = true;
};

AttentionError attention_error(const std::vector<double>& actual,
                              const std::vector<double>& expected) {
    AttentionError error{};
    if (actual.size() != expected.size() || actual.empty()) {
        error.finite = false;
        return error;
    }
    long double squared_error = 0.0L;
    long double squared_reference = 0.0L;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double got = actual[i];
        const double ref = expected[i];
        if (!std::isfinite(got) || !std::isfinite(ref)) {
            error.finite = false;
            return error;
        }
        const double delta = std::abs(got - ref);
        error.max_abs = std::max(error.max_abs, delta);
        squared_error += static_cast<long double>(delta) * delta;
        squared_reference += static_cast<long double>(ref) * ref;
    }
    const long double count = static_cast<long double>(expected.size());
    error.rms = std::sqrt(static_cast<double>(squared_error / count));
    error.reference_rms = std::sqrt(static_cast<double>(squared_reference / count));
    return error;
}

bool attention_error_accepted(const AttentionError& error) {
    return error.finite && error.max_abs <= kAttentionGrossPointwiseCap &&
           error.rms <= kAttentionRmsAbsTolerance +
                            kAttentionRmsRelativeTolerance * error.reference_rms;
}

std::uint16_t f32_to_f16_bits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t exp  = (bits >> 23) & 0xffu;
    std::uint32_t mantissa   = bits & 0x007fffffu;
    if (exp == 0xffu) {
        return static_cast<std::uint16_t>(sign | (mantissa == 0 ? 0x7c00u : 0x7e00u));
    }

    const int half_exp = static_cast<int>(exp) - 127 + 15;
    if (half_exp >= 31) { return static_cast<std::uint16_t>(sign | 0x7c00u); }
    if (half_exp <= 0) {
        if (half_exp < -10) { return static_cast<std::uint16_t>(sign); }
        mantissa |= 0x00800000u;
        const int shift             = 14 - half_exp;
        std::uint32_t half_mantissa = mantissa >> shift;
        const std::uint32_t halfway = 1u << (shift - 1);
        const std::uint32_t tail    = mantissa & ((1u << shift) - 1u);
        if (tail > halfway || (tail == halfway && (half_mantissa & 1u) != 0u)) { ++half_mantissa; }
        return static_cast<std::uint16_t>(sign | half_mantissa);
    }

    std::uint32_t half_mantissa = mantissa >> 13;
    const std::uint32_t tail    = mantissa & 0x1fffu;
    std::uint32_t rounded_exp   = static_cast<std::uint32_t>(half_exp);
    if (tail > 0x1000u || (tail == 0x1000u && (half_mantissa & 1u) != 0u)) {
        ++half_mantissa;
        if (half_mantissa == 0x400u) {
            half_mantissa = 0;
            ++rounded_exp;
            if (rounded_exp >= 31) { return static_cast<std::uint16_t>(sign | 0x7c00u); }
        }
    }
    return static_cast<std::uint16_t>(sign | (rounded_exp << 10) | half_mantissa);
}

float f16_bits_to_f32(std::uint16_t bits) {
    const bool negative = (bits & 0x8000u) != 0;
    const int exp       = (bits >> 10) & 0x1f;
    const int mantissa  = bits & 0x03ff;
    float magnitude     = 0.0f;
    if (exp == 0) {
        magnitude = std::ldexp(static_cast<float>(mantissa), -24);
    } else if (exp == 31) {
        magnitude = mantissa == 0 ? std::numeric_limits<float>::infinity()
                                  : std::numeric_limits<float>::quiet_NaN();
    } else {
        magnitude = std::ldexp(1.0f + static_cast<float>(mantissa) / 1024.0f, exp - 15);
    }
    return negative ? -magnitude : magnitude;
}

std::int32_t round_even_to_i32(float value) {
    const float lower_f  = std::floor(value);
    const float fraction = value - lower_f;
    std::int32_t lower   = static_cast<std::int32_t>(lower_f);
    if (fraction < 0.5f) return lower;
    if (fraction > 0.5f) return lower + 1;
    return (lower & 1) == 0 ? lower : lower + 1;
}

std::size_t code_offset(int page, int head, int token, int d) {
    return static_cast<std::size_t>(d + D * (token + PAGE * (head + KVH * page)));
}

std::size_t scale_offset(int page, int head, int token, int group) {
    return static_cast<std::size_t>(group + 2 * (token + PAGE * (head + KVH * page)));
}

void hadamard128(std::array<double, D>& x) {
    for (int stride = 1; stride < D; stride *= 2) {
        for (int base = 0; base < D; base += 2 * stride) {
            for (int i = 0; i < stride; ++i) {
                const double lo = x[static_cast<std::size_t>(base + i)];
                const double hi = x[static_cast<std::size_t>(base + i + stride)];
                x[static_cast<std::size_t>(base + i)] = lo + hi;
                x[static_cast<std::size_t>(base + i + stride)] = lo - hi;
            }
        }
    }
    for (double& value : x) { value /= std::sqrt(static_cast<double>(D)); }
}

// The oracle works in the represented coordinates of the stored keys. For INT8 this is
// equivalent to inverse-rotating every dequantized key. Neither transient Q quantization
// nor the PV kernel's FP16/BF16 rounding belongs to the mathematical reference.
struct History {
    std::vector<std::int8_t> key_codes, value_codes;
    std::vector<std::uint16_t> key_scales, value_scales;
    std::vector<float> k, v;

    bool quantized() const { return !key_codes.empty(); }
};

std::vector<double> reference_attention(const std::vector<float>& q,
                                        const std::vector<std::int32_t>& positions,
                                        const std::vector<std::int32_t>& tables,
                                        const History& cache, int tokens, int batch, int pages,
                                        const std::vector<std::int32_t>& valid) {
    std::vector<double> result(static_cast<std::size_t>(D * QH * tokens * batch), 0.0);
    for (int b = 0; b < batch; ++b) {
        for (int token = 0; token < valid[b]; ++token) {
            const int last = positions[token + tokens * b];
            for (int head = 0; head < QH; ++head) {
                const auto base = static_cast<std::size_t>(D * (head + QH * (token + tokens * b)));
                std::array<double, D> query{};
                std::copy_n(q.begin() + base, D, query.begin());
                if (cache.quantized()) { hadamard128(query); }
                std::vector<double> scores(last + 1);
                const int kv = head / (QH / KVH);
                double maximum = -std::numeric_limits<double>::infinity();
                for (int key = 0; key <= last; ++key) {
                    const int page = tables[key / PAGE + pages * b];
                    const auto row = code_offset(page, kv, key % PAGE, 0);
                    double dot = 0.0;
                    if (cache.quantized()) {
                        for (int g = 0; g < D / GROUP; ++g) {
                            const auto si = scale_offset(page, kv, key % PAGE, g);
                            const double scale = f16_bits_to_f32(cache.key_scales[si]);
                            for (int d = g * GROUP; d < (g + 1) * GROUP; ++d) {
                                dot += query[d] * (cache.key_codes[row + d] * scale);
                            }
                        }
                    } else {
                        for (int d = 0; d < D; ++d) { dot += query[d] * cache.k[row + d]; }
                    }
                    scores[key] = dot * SCALE;
                    maximum = std::max(maximum, scores[key]);
                }
                double denominator = 0.0;
                for (int key = 0; key <= last; ++key) {
                    const double weight = std::exp(scores[key] - maximum);
                    denominator += weight;
                    const int page = tables[key / PAGE + pages * b];
                    const auto row = code_offset(page, kv, key % PAGE, 0);
                    if (cache.quantized()) {
                        for (int g = 0; g < D / GROUP; ++g) {
                            const auto si = scale_offset(page, kv, key % PAGE, g);
                            const double scale = f16_bits_to_f32(cache.value_scales[si]);
                            for (int d = g * GROUP; d < (g + 1) * GROUP; ++d) {
                                result[base + d] += weight * (cache.value_codes[row + d] * scale);
                            }
                        }
                    } else {
                        for (int d = 0; d < D; ++d) { result[base + d] += weight * cache.v[row + d]; }
                    }
                }
                for (int d = 0; d < D; ++d) { result[base + d] /= denominator; }
            }
        }
    }
    return result;
}

void reference_append(const std::vector<float>& keys, const std::vector<float>& values,
                      const std::vector<std::int32_t>& positions,
                      const std::vector<std::int32_t>& tables,
                      const std::vector<std::int32_t>& valid, int tokens, int batch,
                      int logical_pages, History& cache) {
    auto& [key_codes, value_codes, key_scales, value_scales, k, v] = cache;
    for (int b = 0; b < batch; ++b) {
        for (int t = 0; t < valid[b]; ++t) {
            const int position = positions[t + tokens * b];
            const int page = tables[position / PAGE + logical_pages * b];
            const int offset = position % PAGE;
            for (int h = 0; h < KVH; ++h) {
                const auto input = static_cast<std::size_t>(D * (h + KVH * (t + tokens * b)));
                if (!cache.quantized()) {
                    const auto dst = code_offset(page, h, offset, 0);
                    std::copy_n(keys.begin() + input, D, k.begin() + dst);
                    std::copy_n(values.begin() + input, D, v.begin() + dst);
                    continue;
                }
                std::array<double, D> transformed{};
                // Dense Sylvester matrix is independent of the production warp butterfly.
                for (int row = 0; row < D; ++row) {
                    for (int col = 0; col < D; ++col) {
                        transformed[row] += (std::popcount(static_cast<unsigned>(row & col)) & 1)
                                                ? -keys[input + col] : keys[input + col];
                    }
                    transformed[row] /= std::sqrt(static_cast<double>(D));
                }
                for (int group = 0; group < 2; ++group) {
                    double key_max = 0.0, value_max = 0.0;
                    for (int d = group * GROUP; d < (group + 1) * GROUP; ++d) {
                        key_max = std::max(key_max, std::abs(transformed[d]));
                        value_max = std::max(value_max, std::abs(static_cast<double>(values[input+d])));
                    }
                    const auto si = scale_offset(page, h, offset, group);
                    key_scales[si] = f32_to_f16_bits(static_cast<float>(key_max / 127.0));
                    value_scales[si] = f32_to_f16_bits(static_cast<float>(value_max / 127.0));
                    const float ks = f16_bits_to_f32(key_scales[si]);
                    const float vs = f16_bits_to_f32(value_scales[si]);
                    for (int d = group * GROUP; d < (group + 1) * GROUP; ++d) {
                        const auto ci = code_offset(page, h, offset, d);
                        key_codes[ci] = static_cast<std::int8_t>(ks == 0.0f ? 0 : std::clamp(
                            round_even_to_i32(static_cast<float>(transformed[d]) * (1.0f/ks)), -127, 127));
                        value_codes[ci] = static_cast<std::int8_t>(vs == 0.0f ? 0 : std::clamp(
                            round_even_to_i32(values[input+d] * (1.0f/vs)), -127, 127));
                    }
                }
            }
        }
    }
}

int run_d128_attention_case(KvCacheStorage storage, int TOKENS, int BATCH, int base,
                            bool masked = false,
                            AttentionStress stress = AttentionStress::Typical) {
    const int LOGICAL_PAGES = (base + TOKENS + PAGE - 1) / PAGE;
    const int PHYSICAL_PAGES = LOGICAL_PAGES * BATCH + 2;
    if (cuda_unavailable()) { return 77; }
    std::vector<float> q(static_cast<std::size_t>(D * QH * TOKENS * BATCH));
    std::uint32_t random = 0x91e10da5u;
    auto next = [&]() {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        return static_cast<float>(static_cast<int>(random & 0xffffu) - 32768) / 32768.0f;
    };
    for (float& value : q) value = next() * 0.4f;
    if (stress == AttentionStress::Zero) {
        std::fill(q.begin(), q.end(), 0.0f);
    } else if (stress == AttentionStress::ExtremeQuery) {
        for (std::size_t i = 0; i < q.size(); ++i) {
            q[i] = (i & 1u) == 0 ? 8.0f : -8.0f;
        }
    }
    round_to_bf16(q);

    History cache;
    const auto elements = static_cast<std::size_t>(D * PAGE * KVH * PHYSICAL_PAGES);
    auto& [key_codes, value_codes, key_scales, value_scales, k, v] = cache;
    const bool quantized = storage == KvCacheStorage::Int8Group64;
    if (quantized) {
        key_codes.resize(elements);
        value_codes.resize(elements);
        key_scales.resize(elements / GROUP);
        value_scales.resize(elements / GROUP);
        const std::uint16_t key_scale_bits = f32_to_f16_bits(
            stress == AttentionStress::TinyScales ? std::ldexp(1.0f, -24) : 0.0078125f);
        const std::uint16_t value_scale_bits = f32_to_f16_bits(
            stress == AttentionStress::TinyScales ? std::ldexp(1.0f, -24) : 0.01171875f);
        for (std::size_t i = 0; i < key_codes.size(); ++i) {
            key_codes[i] = static_cast<std::int8_t>(static_cast<int>(random = random * 1664525u + 1013904223u,
                                                                    (random >> 24) % 31) - 15);
            value_codes[i] = static_cast<std::int8_t>(static_cast<int>(random = random * 1664525u + 1013904223u,
                                                                      (random >> 24) % 31) - 15);
        }
        std::fill(key_scales.begin(), key_scales.end(), key_scale_bits);
        std::fill(value_scales.begin(), value_scales.end(), value_scale_bits);

        if (stress == AttentionStress::Zero) {
            std::fill(key_codes.begin(), key_codes.end(), 0);
            std::fill(value_codes.begin(), value_codes.end(), 0);
            std::fill(key_scales.begin(), key_scales.end(), 0);
            std::fill(value_scales.begin(), value_scales.end(), 0);
        } else if (stress == AttentionStress::ExtremeQuery) {
            for (std::size_t i = 0; i < key_codes.size(); ++i) {
                key_codes[i] = (i & 1u) == 0 ? 127 : -127;
                value_codes[i] = (i & 1u) == 0 ? 127 : -127;
            }
            std::fill(key_scales.begin(), key_scales.end(), f32_to_f16_bits(0.5f));
            std::fill(value_scales.begin(), value_scales.end(), f32_to_f16_bits(0.125f));
        }
    } else {
        k.resize(elements);
        v.resize(elements);
        for (float& value : k) { value = next() * 0.9f; }
        for (float& value : v) { value = next() * 0.9f; }
        round_to_bf16(k);
        round_to_bf16(v);
    }

    std::vector<std::int32_t> table_values(LOGICAL_PAGES * BATCH);
    for (int i = 0; i < static_cast<int>(table_values.size()); ++i) {
        table_values[i] = PHYSICAL_PAGES - i - 1;
    }
    const std::vector<std::int32_t> direct_table_values(table_values.begin(),
                                                       table_values.begin() + LOGICAL_PAGES);
    std::vector<std::int32_t> row_values(BATCH), positions(TOKENS * BATCH), valid(BATCH, TOKENS);
    for (int b = 0; b < BATCH; ++b) {
        row_values[b] = b;
        if (masked) valid[b] = b == BATCH - 1 ? 0 : std::max(1, TOKENS - 1);
        for (int t = 0; t < TOKENS; ++t) {
            positions[t + TOKENS * b] = valid[b] == 0 ? 0 : base + std::min(t, valid[b] - 1);
        }
    }
    DeviceBuffer q_device = to_device_bf16(q);
    DeviceBuffer key_device = quantized ? to_device(key_codes) : to_device_bf16(k);
    DeviceBuffer value_device = quantized ? to_device(value_codes) : to_device_bf16(v);
    DeviceBuffer key_scale_device = quantized ? to_device(key_scales) : DeviceBuffer{};
    DeviceBuffer value_scale_device = quantized ? to_device(value_scales) : DeviceBuffer{};
    std::vector<std::int32_t> device_tables(table_values.size());
    for (int b = 0; b < BATCH; ++b) {
        row_values[b] = BATCH - 1 - b;
        std::copy_n(table_values.begin() + b * LOGICAL_PAGES, LOGICAL_PAGES,
                    device_tables.begin() + row_values[b] * LOGICAL_PAGES);
    }
    DeviceBuffer table_device = to_device(device_tables);
    DeviceBuffer direct_table_device = to_device(direct_table_values);
    DeviceBuffer rows_device = to_device(row_values);
    DeviceBuffer positions_device = to_device(positions);
    DeviceBuffer output_device(static_cast<std::size_t>(D * QH * TOKENS * BATCH * sizeof(std::uint16_t)));

    Tensor tq(q_device.p, DType::BF16, {D, QH, TOKENS, BATCH});
    Tensor tpositions(positions_device.p, DType::I32, {TOKENS, BATCH});
    Tensor tout(output_device.p, DType::BF16, {D, QH, TOKENS, BATCH});
    PagedKVBatchLayerView batch_cache{};
    const auto dtype = quantized ? DType::I8 : DType::BF16;
    batch_cache.k_pages = Tensor(key_device.p, dtype, {D, PAGE, KVH, PHYSICAL_PAGES});
    batch_cache.v_pages = Tensor(value_device.p, dtype, {D, PAGE, KVH, PHYSICAL_PAGES});
    if (quantized) {
        batch_cache.k_scale_pages = Tensor(key_scale_device.p, DType::FP16,
                                           {2, PAGE, KVH, PHYSICAL_PAGES});
        batch_cache.v_scale_pages = Tensor(value_scale_device.p, DType::FP16,
                                           {2, PAGE, KVH, PHYSICAL_PAGES});
    }
    batch_cache.block_tables = Tensor(table_device.p, DType::I32, {LOGICAL_PAGES, BATCH});
    batch_cache.head_dim = D;
    batch_cache.num_kv_heads = KVH;
    batch_cache.storage = storage;

    // Read the prepopulated history through the public cached interface, then append new
    // rows and attend through the public batched interface with reversed table-row selection.
    DeviceBuffer direct_output(static_cast<std::size_t>(D * QH * TOKENS * sizeof(std::uint16_t)));
    Tensor tdirect_out(direct_output.p, DType::BF16, {D, QH, TOKENS, 1});
    PagedKVLayerView direct{};
    direct.k_pages = batch_cache.k_pages;
    direct.v_pages = batch_cache.v_pages;
    direct.k_scale_pages = batch_cache.k_scale_pages;
    direct.v_scale_pages = batch_cache.v_scale_pages;
    direct.block_table = Tensor(direct_table_device.p, DType::I32, {LOGICAL_PAGES, 1, 1, 1});
    direct.head_dim = D;
    direct.num_kv_heads = KVH;
    direct.storage = storage;
    Tensor direct_q = tq.slice(3, 0, 1);
    std::vector<std::int32_t> direct_position_values(TOKENS);
    for (int i = 0; i < TOKENS; ++i) { direct_position_values[i] = base + i; }
    DeviceBuffer direct_position_device = to_device(direct_position_values);
    Tensor direct_positions(direct_position_device.p, DType::I32, {TOKENS, 1, 1, 1});
    ops::CausalAttentionExecutionEnvelope envelope{1, static_cast<std::uint32_t>(base + TOKENS)};
    const auto direct_envelope = envelope;
    const auto max_scratch = ops::causal_softmax_attention_workspace_capacity_bytes(
        {D, QH, KVH}, storage, envelope, BATCH, TOKENS, TOKENS);
    WorkspaceArena workspace(std::max<std::size_t>(1, max_scratch));
    ops::causal_softmax_attention_cached(direct_q, direct_positions, {D, QH, KVH}, SCALE,
                                         direct, direct_envelope, workspace, tdirect_out, nullptr);
    if (workspace.used() != 0) {
        std::cerr << "D128 cached attention failed to restore the workspace\n";
        return 1;
    }

    const auto direct_expected = reference_attention(
        q, direct_position_values, direct_table_values, cache, TOKENS, 1, LOGICAL_PAGES, {TOKENS});
    std::vector<float> keys(static_cast<std::size_t>(D * KVH * TOKENS * BATCH));
    std::vector<float> values(keys.size());
    for (float& x : keys) x = next() * 0.4f;
    for (float& x : values) x = next() * 0.4f;
    round_to_bf16(keys);
    round_to_bf16(values);
    auto keys_device = to_device_bf16(keys);
    auto values_device = to_device_bf16(values);
    Tensor tk(keys_device.p, DType::BF16, {D, KVH, TOKENS, BATCH});
    Tensor tv(values_device.p, DType::BF16, {D, KVH, TOKENS, BATCH});
    Tensor trows(rows_device.p, DType::I32, {BATCH});
    DeviceBuffer valid_device = to_device(valid);
    Tensor tvalid(valid_device.p, DType::I32, {BATCH});
    ops::causal_softmax_attention(tq, tk, tv, tpositions, masked ? tvalid : Tensor{}, trows,
        {D, QH, KVH}, SCALE, batch_cache, envelope, workspace, tout, nullptr);
    if (workspace.used() != 0) {
        std::cerr << "D128 causal attention failed to restore the workspace\n";
        return 1;
    }
    reference_append(keys, values, positions, table_values, valid, TOKENS, BATCH, LOGICAL_PAGES,
                     cache);
    const auto expected = reference_attention(q, positions, table_values, cache,
                                              TOKENS, BATCH, LOGICAL_PAGES, valid);
    cuda_synchronize();
    const auto batched = from_device_bf16(output_device, expected.size());
    const auto direct_values = from_device_bf16(direct_output,
                                                static_cast<std::size_t>(D * QH * TOKENS));
    if (masked) {
        const auto bits = from_device<std::uint16_t>(output_device, expected.size());
        for (int b = 0; b < BATCH; ++b) {
            const auto begin = bits.begin() + (b * TOKENS + valid[b]) * D * QH;
            const auto end = bits.begin() + (b + 1) * TOKENS * D * QH;
            if (std::any_of(begin, end, [](auto word) { return word != 0; })) {
                std::cerr << "D128 masked tail was not exactly zero\n";
                return 1;
            }
        }
    }
    // Compare all BF16 bytes, including the unaddressed pages and masked tails.
    if (!quantized && base < 1024) {
        const auto check_plane = [&](const DeviceBuffer& device, const std::vector<float>& plane) {
            const auto bits = from_device<std::uint16_t>(device, plane.size());
            return std::equal(bits.begin(), bits.end(), plane.begin(),
                              [](auto word, float x) { return word == f32_to_bf16(x); });
        };
        if (!check_plane(key_device, k) || !check_plane(value_device, v)) {
            std::cerr << "D128 BF16 persistent cache byte mismatch\n";
            return 1;
        }
    }
    const AttentionError batched_error = attention_error(batched, expected);
    const AttentionError direct_error = attention_error(direct_values, direct_expected);
    std::cout << "D128 " << (quantized ? "int8" : "bf16") << " B=" << BATCH << " W=" << TOKENS << " base=" << base
              << " masked=" << masked << " stress=" << static_cast<int>(stress)
              << " rms=" << batched_error.rms << " ref_rms=" << batched_error.reference_rms
              << " max_abs=" << batched_error.max_abs
              << " finite=" << batched_error.finite
              << " direct_rms=" << direct_error.rms
              << " direct_ref_rms=" << direct_error.reference_rms
              << " direct_max_abs=" << direct_error.max_abs
              << " direct_finite=" << direct_error.finite << '\n';
    if (!attention_error_accepted(batched_error) || !attention_error_accepted(direct_error)) {
        std::cerr << "D128 causal attention oracle mismatch\n";
        return 1;
    }
    if (stress == AttentionStress::Replay) {
        // Capture a long two-row decode. Replay with swapped, differently sized histories,
        // then shrink the window to one live split after writing several partials. Compare
        // each replay to both the independent oracle and an eager call with a tight bound.
        Replay replay;
        cuda_check(cudaStreamCreateWithFlags(&replay.stream, cudaStreamNonBlocking), "create");
        const auto issue = [&](const ops::CausalAttentionExecutionEnvelope& bounds) {
            ops::causal_softmax_attention(tq, tk, tv, tpositions, tvalid, trows, {D, QH, KVH},
                                          SCALE, batch_cache, bounds, workspace, tout, replay.stream);
        };
        cuda_check(cudaStreamBeginCapture(replay.stream, cudaStreamCaptureModeThreadLocal), "begin");
        issue(envelope);
        cuda_check(cudaStreamEndCapture(replay.stream, &replay.graph), "end");
        std::size_t nodes = 0;
        cuda_check(cudaGraphGetNodes(replay.graph, nullptr, &nodes), "count D128 graph nodes");
        const int extra_launches = ops::causal_softmax_attention_small_t_launches(
            {D, QH, KVH}, storage, envelope, BATCH, TOKENS);
        constexpr int append_and_attention_launches = 2;
        const auto planned_nodes = static_cast<std::size_t>(append_and_attention_launches + extra_launches);
        if (nodes != planned_nodes) {
            std::cerr << "D128 graph launch count mismatch: captured " << nodes
                      << ", planned " << planned_nodes << '\n';
            return 1;
        }
        cuda_check(cudaGraphInstantiate(&replay.exec, replay.graph, 0), "instantiate");
        for (int limit : {513, 257, 256, 255, 1, 512}) {
            positions[0] = limit - 1;
            positions[1] = limit / 3;
            valid[1] = limit == 256 || limit == 1 ? 0 : 1;
            valid_device.copy_from_host(valid.data(), valid_device.bytes);
            for (float& value : q) value = -value;
            const auto changed_q = to_device_bf16(q);
            cuda_check(cudaMemcpy(q_device.p, changed_q.p, q_device.bytes, cudaMemcpyDeviceToDevice),
                       "update replay queries");
            std::swap(row_values[0], row_values[1]);
            std::swap_ranges(table_values.begin(), table_values.begin() + LOGICAL_PAGES,
                             table_values.begin() + LOGICAL_PAGES);
            positions_device.copy_from_host(positions.data(), positions_device.bytes);
            rows_device.copy_from_host(row_values.data(), rows_device.bytes);
            cuda_check(cudaMemsetAsync(tout.data, 0xff, output_device.bytes, replay.stream), "fill");
            cuda_check(cudaGraphLaunch(replay.exec, replay.stream), "replay");
            cuda_synchronize(replay.stream);
            const auto captured = from_device<std::uint16_t>(output_device, expected.size());
            reference_append(keys, values, positions, table_values, valid, TOKENS, BATCH,
                             LOGICAL_PAGES, cache);
            const auto ref = reference_attention(q, positions, table_values, cache,
                                                 TOKENS, BATCH, LOGICAL_PAGES, valid);
            const auto error = attention_error(from_device_bf16(output_device, ref.size()), ref);
            issue({1, static_cast<std::uint32_t>(limit)});
            cuda_synchronize(replay.stream);
            if (!attention_error_accepted(error) || workspace.used() != 0 ||
                captured != from_device<std::uint16_t>(output_device, ref.size())) {
                std::cerr << "D128 graph mismatch at " << limit << " keys, max_abs=" << error.max_abs
                          << " rms=" << error.rms << '\n';
                return 1;
            }
        }
    }
    return 0;
}

} // namespace

int run_softmax_attention_d128_tests() {
    if (cuda_unavailable()) return 77;
    int failures = 0;
    for (auto storage : {KvCacheStorage::Int8Group64, KvCacheStorage::BFloat16}) {
        failures += run_d128_attention_case(storage, 1, 1, 0);
        failures += run_d128_attention_case(storage, 129, 1, 0);
        failures += run_d128_attention_case(storage, 2, 2, 63);
        failures += run_d128_attention_case(storage, 8, 8, 127);
        failures += run_d128_attention_case(storage, 1, 64, 128);
        failures += run_d128_attention_case(storage, 4, 2, 63, true);
        failures += run_d128_attention_case(storage, 16, 2, 241, true);
        failures += run_d128_attention_case(storage, 17, 1, 255);
        failures += run_d128_attention_case(storage, 1, 2, 512, false, AttentionStress::Replay);
        failures += run_d128_attention_case(storage, 1, 1, 20479);
        failures += run_d128_attention_case(storage, 1, 1, 32768);
    }
    constexpr auto int8 = KvCacheStorage::Int8Group64;
    failures += run_d128_attention_case(int8, 1, 2, 63, true);
    failures += run_d128_attention_case(int8, 1, 7, 255, true);
    failures += run_d128_attention_case(int8, 1, 1, 0, false, AttentionStress::Zero);
    failures += run_d128_attention_case(int8, 1, 1, 63, false, AttentionStress::TinyScales);
    failures += run_d128_attention_case(int8, 1, 1, 127, false, AttentionStress::ExtremeQuery);
    return failures;
}
