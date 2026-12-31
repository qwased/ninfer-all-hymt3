#include "ops/common/device_route.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/qtype.h"
#include "ops/common/device_tier.h"
#include "ops/direct_bf16_weight.h"
#include "ops/linear/bf16/bf16_vector.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace ninfer::test {
// Implemented by bf16_gemv_reference.cu: the production GEMV launch for the FP32 down shape.
void launch_bf16_gemv_12_fp32_reference(const void* x, const void* weight, void* out,
                                        std::int32_t n, std::int32_t k, cudaStream_t stream);
}

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;

constexpr ReductionCriterion kA16Tolerance{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
// An FP32 result keeps the FP32 accumulation unrounded: its reduction-order error only.
constexpr ReductionCriterion kFp32Tolerance{1.0e-5, 1.0e-6, 2.0e-5};

std::int64_t ulp_key(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    return (bits & 0x80000000u) ? std::int64_t(0x80000000u) - std::int64_t(bits)
                                : std::int64_t(bits) + std::int64_t(0x80000000u);
}

void print_p1_stats(std::string_view label, const std::vector<float>& got,
                    const std::vector<double>& ref) {
    double squares = 0.0, reference_squares = 0.0, maximum_abs = 0.0, maximum_rel = 0.0;
    std::int64_t maximum_ulp = 0;
    std::size_t maximum_index = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double difference = double(got[i]) - ref[i];
        squares += difference * difference;
        reference_squares += ref[i] * ref[i];
        const double absolute = std::fabs(difference);
        if (absolute > maximum_abs) {
            maximum_abs   = absolute;
            maximum_index = i;
        }
        maximum_rel = std::max(maximum_rel, absolute / std::max(std::fabs(ref[i]), 1.0e-30));
        maximum_ulp = std::max(maximum_ulp, std::llabs(ulp_key(got[i]) - ulp_key(float(ref[i]))));
    }
    std::printf("P1_STATS %.*s count=%zu rel_l2=%.17g max_abs=%.17g max_rel=%.17g max_ulp=%lld "
                "max_index=%zu actual=%.9g reference=%.17g\n",
                static_cast<int>(label.size()), label.data(), got.size(),
                std::sqrt(squares / std::max(reference_squares, 1.0e-30)), maximum_abs, maximum_rel,
                static_cast<long long>(maximum_ulp), maximum_index, got[maximum_index],
                ref[maximum_index]);
}

std::vector<std::uint16_t> make_activation_bits(std::int32_t hidden, std::int32_t tokens) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(hidden) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t column = 0; column < hidden; ++column) {
            const int centered = ((column * 29 + token * 71 + 17) & 0xff) - 128;
            result[static_cast<std::size_t>(token) * hidden + column] =
                f32_to_bf16(static_cast<float>(centered) * (1.0F / 512.0F));
        }
    }
    return result;
}

std::vector<float> materialize(std::span<const std::uint16_t> bits) {
    std::vector<float> result(bits.size());
    for (std::size_t index = 0; index < bits.size(); ++index) {
        result[index] = bf16_to_f32(bits[index]);
    }
    return result;
}

std::vector<double> oracle_all_rows(const HostWeight& weight, std::span<const float> activation) {
    std::vector<double> result(static_cast<std::size_t>(weight.n));
    const unsigned available   = std::max(1U, std::thread::hardware_concurrency());
    const std::int32_t threads = std::min(weight.n, static_cast<std::int32_t>(available));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (std::int32_t thread = 0; thread < threads; ++thread) {
        const std::int32_t begin =
            static_cast<std::int32_t>((static_cast<std::int64_t>(weight.n) * thread) / threads);
        const std::int32_t end = static_cast<std::int32_t>(
            (static_cast<std::int64_t>(weight.n) * (thread + 1)) / threads);
        workers.emplace_back([&, begin, end] {
            for (std::int32_t row = begin; row < end; ++row) {
                result[static_cast<std::size_t>(row)] = dot_fp64(weight, row, activation);
            }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
    return result;
}

std::vector<std::int32_t> sampled_rows(std::int32_t rows) {
    std::vector<std::int32_t> result{0, 1, rows / 4, rows / 2, (3 * rows) / 4, rows - 2, rows - 1};
    if (rows == 14336) {
        result.insert(result.end(), {1023, 6143, 6144, 7167, 7168, 13311, 13312});
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

std::vector<std::int32_t> sampled_tokens(std::int32_t tokens) {
    if (tokens <= 32) {
        std::vector<std::int32_t> result(static_cast<std::size_t>(tokens));
        for (std::int32_t token = 0; token < tokens; ++token) {
            result[static_cast<std::size_t>(token)] = token;
        }
        return result;
    }
    std::vector<std::int32_t> result{0, 1, tokens / 2, tokens - 2, tokens - 1};
    if (tokens > 8192) { result.insert(result.end(), {8191, 8192}); }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

int verify_row_reuse_launches(std::uint64_t down, std::uint64_t pair, std::uint64_t bf16_down,
                              std::string_view label) {
    const std::uint64_t actual_down =
        ops::detail::bf16_fp32_rows_launch_count(ops::detail::Bf16Fp32RowsKernel::Down);
    const std::uint64_t actual_pair =
        ops::detail::bf16_fp32_rows_launch_count(ops::detail::Bf16Fp32RowsKernel::Pair);
    const std::uint64_t actual_bf16_down =
        ops::detail::bf16_fp32_rows_launch_count(ops::detail::Bf16Fp32RowsKernel::Bf16Down);
    if (actual_down == down && actual_pair == pair && actual_bf16_down == bf16_down) { return 0; }
    std::cerr << label << ": rows launch witness down=" << actual_down << "/" << down
              << " pair=" << actual_pair << "/" << pair << " bf16_down=" << actual_bf16_down
              << "/" << bf16_down << " (actual/expected)\n";
    return 1;
}

int verify_fp32_rows_launches(std::uint64_t down, std::uint64_t pair, std::string_view label) {
    return verify_row_reuse_launches(down, pair, 0, label);
}

void reset_fp32_rows_launches() { ops::detail::reset_bf16_fp32_rows_launch_counts(); }

int run_bf16_linear_case(DeviceWeight& weight, std::int32_t tokens, bool replay = false,
                         bool fp32 = false, bool eager_first = true) {
    const std::int32_t rows                    = weight.host.n;
    const std::int32_t hidden                  = weight.host.k;
    std::vector<std::uint16_t> activation_bits = make_activation_bits(hidden, tokens);
    std::vector<float> activation              = materialize(activation_bits);
    DeviceBuffer device_activation             = to_device(activation_bits);
    const std::size_t element                  = fp32 ? sizeof(float) : sizeof(std::uint16_t);
    GuardedDeviceBuffer guarded_output(static_cast<std::size_t>(rows) * tokens * element);
    guarded_output.fill(0xff);

    Tensor x(device_activation.p, DType::BF16, {hidden, tokens});
    Tensor output(guarded_output.data(), fp32 ? DType::FP32 : DType::BF16, {rows, tokens});
    // The A16 routes hold no workspace except sm_70's wide route (ops/linear/sm70).
    DeviceArena workspace(std::max<std::size_t>(
        256, ops::linear_workspace_capacity_bytes(QType::BF16, rows, hidden,
                                                  ops::LinearPolicy::A16Only, tokens, tokens)));
    if (eager_first) {
        ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, workspace, nullptr);
        cuda_synchronize();
    }

    if (replay) {
        DeviceContext context;
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        definition.capture(context.stream, [&] {
            ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, workspace,
                        context.stream);
        });
        graph.instantiate(definition);
        graph.launch(context.stream);
        cuda_synchronize();
        for (auto& bits : activation_bits) bits ^= 0x8000;
        activation = materialize(activation_bits);
        device_activation.copy_from_host(activation_bits.data(), device_activation.bytes);
        guarded_output.fill(0xff);
        cuda_synchronize();
        graph.launch(context.stream);
        cuda_synchronize();
    }
    const std::string suffix = " T=" + std::to_string(tokens) + (replay ? " graph" : " eager") +
                               (fp32 ? " fp32" : "");
    int failures             = guarded_output.verify_guards("BF16_A16 Linear output" + suffix);
    const std::size_t count  = static_cast<std::size_t>(rows) * tokens;
    std::vector<float> output_values(count);
    if (fp32) {
        output_values = from_device<float>(guarded_output.data(), count);
    } else {
        const auto bits = from_device<std::uint16_t>(guarded_output.data(), count);
        for (std::size_t index = 0; index < count; ++index) {
            output_values[index] = bf16_to_f32(bits[index]);
        }
    }
    for (std::size_t index = 0; index < output_values.size(); ++index) {
        if (!std::isfinite(output_values[index])) {
            std::cerr << "BF16_A16 Linear output" << suffix << " element " << index
                      << " is not finite\n";
            ++failures;
            break;
        }
    }

    std::vector<double> actual;
    std::vector<double> expected;
    if (tokens == 1) {
        const std::vector<double> complete =
            oracle_all_rows(weight.host, std::span<const float>(activation));
        actual.assign(output_values.begin(), output_values.end());
        expected = complete;
    } else {
        const std::vector<std::int32_t> sampled       = sampled_rows(rows);
        const std::vector<std::int32_t> token_samples = sampled_tokens(tokens);
        actual.reserve(sampled.size() * token_samples.size());
        expected.reserve(actual.capacity());
        for (const std::int32_t row : sampled) {
            for (const std::int32_t token : token_samples) {
                actual.push_back(output_values[static_cast<std::size_t>(token) * rows + row]);
                expected.push_back(dot_fp64(
                    weight.host, row,
                    std::span<const float>(
                        activation.data() + static_cast<std::size_t>(token) * hidden, hidden)));
            }
        }
    }
    failures += verify_reduction("BF16_A16 Linear [" + std::to_string(rows) + "," +
                                     std::to_string(hidden) + "]" + suffix,
                                 actual, expected, fp32 ? kFp32Tolerance : kA16Tolerance);
    const std::vector<std::uint16_t> activation_after =
        from_device<std::uint16_t>(device_activation, activation_bits.size());
    if (activation_after != activation_bits) {
        std::cerr << "BF16_A16 Linear" << suffix << " modified its activation\n";
        ++failures;
    }
    failures += weight.verify_preserved("BF16_A16 Linear weight" + suffix);
    return failures;
}

int run_selector_linear() {
    constexpr int n = 256, k = 5120, max_t = 2048;
    DeviceWeight weight(make_patterned(n, k, 419U));
    const auto bits       = make_activation_bits(k, max_t);
    const auto activation = materialize(bits);
    std::vector<double> oracle(n * max_t);
    std::vector<std::thread> workers;
    const int threads = std::min(32U, std::max(1U, std::thread::hardware_concurrency()));
    for (int worker = 0; worker < threads; ++worker)
        workers.emplace_back([&, worker] {
            for (int index = worker; index < n * max_t; index += threads) {
                const int token = index / n, row = index % n;
                oracle[index] = dot_fp64(weight.host, row,
                                         std::span<const float>(activation.data() + token * k, k));
            }
        });
    for (auto& worker : workers) worker.join();
    DeviceBuffer input = to_device(bits);
    auto negative      = bits;
    for (auto& value : negative) value ^= 0x8000;
    DeviceContext context;
    int failures   = 0;
    const auto run = [&](int tokens, bool replay) {
        const auto capacity = ops::linear_workspace_capacity_bytes(
            QType::BF16, n, k, ops::LinearPolicy::A16Only, tokens, tokens);
        DeviceArena scratch(std::max<std::size_t>(capacity, 256));
        GuardedDeviceBuffer output_buffer(static_cast<std::size_t>(n) * tokens * 2);
        Tensor x(input.p, DType::BF16, {k, tokens});
        Tensor output(output_buffer.data(), DType::BF16, {n, tokens});
        const auto launch = [&] {
            ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, scratch,
                        context.stream);
        };
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        cuda_synchronize();
        if (replay) {
            definition.capture(context.stream, launch);
            graph.instantiate(definition);
        }
        const std::string label =
            "BF16 selector T=" + std::to_string(tokens) + (replay ? " graph" : " eager");
        for (int phase = 0; phase < (replay ? 2 : 1); ++phase) {
            const auto& represented = phase == 0 ? bits : negative;
            if (phase) input.copy_from_host(represented.data(), input.bytes);
            output_buffer.fill(0xff);
            cuda_synchronize();
            if (replay)
                graph.launch(context.stream);
            else
                launch();
            cuda_synchronize(context.stream);
            failures += output_buffer.verify_guards(label);
            if (scratch.peak_used() > capacity || scratch.used() != 0) {
                std::cerr << label << ": workspace query/scope mismatch\n";
                ++failures;
            }
            const auto actual_bits = from_device<std::uint16_t>(output_buffer.data(), n * tokens);
            std::vector<double> actual(actual_bits.size()),
                expected(oracle.begin(), oracle.begin() + n * tokens);
            for (std::size_t i = 0; i < actual.size(); ++i) actual[i] = bf16_to_f32(actual_bits[i]);
            if (phase)
                for (auto& value : expected) value = -value;
            failures += verify_reduction(label, actual, expected, kA16Tolerance);
            if (from_device<std::uint16_t>(input, bits.size()) != represented) {
                std::cerr << label << ": modified input\n";
                ++failures;
            }
        }
        if (replay) input.copy_from_host(bits.data(), input.bytes);
    };
    for (int tokens = 1; tokens <= 120; ++tokens) run(tokens, false);
    for (int tokens : {121, 127, 128,  129,  159,  160,  161,  162,  256,  639,  640,
                       641, 642, 1023, 1024, 1025, 1026, 1279, 1280, 1281, 1282, 2048})
        run(tokens, false);
    for (int tokens : {1,   7,   8,   15,  16,  63,  64,  65,   76,   77,   80,   81,
                       119, 120, 129, 160, 161, 640, 641, 1024, 1025, 1280, 1281, 2048})
        run(tokens, true);
    failures += weight.verify_preserved("BF16 selector weight");
    return failures;
}

int run_general_bf16_linear() {
    // Shapes outside the specialised table (14336/5120, 5120/6144, 256/5120) route to the general
    // runtime-shape GEMM: its GEMV form up to 16 tokens when K is a multiple of 8, the SIMT tile
    // below 64 tokens and cuBLAS's tensor-core GEMM from 64 on. Cover the minimal tile,
    // non-tile-aligned extents (the row/column boundary guards), multi-tile grids, the QAT
    // full-precision vocab head's real shape, Qwen3.8-Flash-Next's BF16 projections (the Gated
    // DeltaNet a/b rows and the sparse-attention indexer), the Gemma 4 vision tower's (the
    // patch projection, a block's Q/K/V, [gate; up] and down, the projection into the text model)
    // and a DSpine drafter's code bridge (read, projection, write), with BF16 results and, through
    // every form of the GEMM, FP32 ones.
    int failures = 0;
    const std::vector<std::pair<int, int>> shapes = {
        {32, 32},   // exactly one 32x32 tile
        {50, 70},   // not a multiple of 32 in either extent; K not a multiple of 8 (no GEMV)
        {63, 33},   // odd extents
        {128, 256}, // multiple tiles
        {32, 2560},     // Flash-Next GDN a / b
        {640, 2560},    // Flash-Next indexer q/k
        {248320, 5120},  // QAT bf16 lm_head [vocab, hidden]
        {1152, 768},     // Gemma 4 vision patch projection
        {3456, 1152},    // Gemma 4 vision Q/K/V
        {8608, 1152},    // Gemma 4 vision [gate; up]
        {1152, 4304},    // Gemma 4 vision down
        {2816, 1152},    // Gemma 4 vision projection into the text model
        {1024, 5120},    // DSpine bridge read
        {1536, 1024},    // DSpine bridge projection
        {5120, 512},     // DSpine bridge write
    };
    for (const auto& [n, k] : shapes) {
        DeviceWeight weight(make_patterned(n, k, 421U));
        // The vocab head's host reference is costly, so it covers decode widths only; the vision
        // shapes take a few tower widths (a 70-token frame has 630 patches).
        const std::vector<int> widths =
            n > 4096 && k > 4096 ? std::vector<int>{1, 2}
            : k == 1152 || k == 768 || k == 4304 ? std::vector<int>{9, 63, 64, 70, 630}
                                                 : std::vector<int>{1, 2, 3, 7, 8, 9, 12, 15, 16,
                                                                    17, 32, 33, 128};
        for (int tokens : widths) { failures += run_bf16_linear_case(weight, tokens); }
        // FP32 results: the vision tower's projections at its widths and the small shapes at the
        // GEMV, SIMT and cuBLAS widths.
        if (n <= 4096 || k <= 4096) {
            for (int tokens : k == 1152 || k == 768 || k == 4304 ? std::vector<int>{9, 64, 630}
                                                                 : std::vector<int>{1, 8, 9, 16, 17, 33,
                                                                                    128}) {
                failures += run_bf16_linear_case(weight, tokens, false, true);
            }
        }
    }
    // A Qwen3.5 Vision item of 16,384 tokens projects 65,536 patches at once; sm_70's wide route
    // takes such a call in passes of kWideColumns columns. Two passes, the second partial.
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{{4304, 1152}, {1152, 4304}}) {
        DeviceWeight weight(make_patterned(n, k, 425U));
        failures += run_bf16_linear_case(weight, 8192 + 263);
    }
    // A registered shape with an FP32 result takes the runtime-shape GEMM.
    DeviceWeight registered(make_patterned(256, 5120, 423U));
    for (int tokens : {1, 33, 64}) {
        failures += run_bf16_linear_case(registered, tokens, false, true);
    }
    return failures;
}

// The GEMV form gives each column the bits a one-token call on that column gives it, at every
// width it takes (1..16), into BF16 and FP32 outputs: a verification's columns and a decode step
// read the same products. Pre-Turing cards take BF16 projections on their own route
// (ops/linear/sm70).
int run_gemv_column_identity() {
    int failures = 0;
    if (ops::current_device_pre_turing()) { return 0; }
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{{1024, 5120}, {5120, 512}, {640, 2560}}) {
        DeviceWeight weight(make_patterned(n, k, 433U));
        // The caller's question (ops::linear_columns_alone) has the answer this case checks.
        if (!ops::linear_columns_alone(weight.view(), 8) ||
            !ops::linear_columns_alone(weight.view(), 15) ||
            ops::linear_columns_alone(weight.view(), 0)) {
            std::cerr << "BF16 GEMV [" << n << "," << k
                      << "]: linear_columns_alone refuses the widths the form takes\n";
            ++failures;
        }
        for (const bool fp32 : {false, true}) {
            const std::size_t element = fp32 ? sizeof(float) : sizeof(std::uint16_t);
            const DType dtype         = fp32 ? DType::FP32 : DType::BF16;
            for (const std::int32_t tokens : {2, 8, 9, 15, 16}) {
                const auto bits    = make_activation_bits(k, tokens);
                DeviceBuffer input = to_device(bits);
                Tensor x(input.p, DType::BF16, {k, tokens});
                DeviceArena workspace(std::max<std::size_t>(
                    256, ops::linear_workspace_capacity_bytes(QType::BF16, n, k,
                                                              ops::LinearPolicy::A16Only, 1,
                                                              tokens)));
                GuardedDeviceBuffer wide(std::size_t(n) * std::size_t(tokens) * element);
                Tensor wide_out(wide.data(), dtype, {n, tokens});
                ops::linear(x, weight.view(), wide_out, ops::LinearPolicy::A16Only, workspace,
                            nullptr);
                cuda_synchronize();
                const auto all = from_device<std::uint8_t>(wide.data(), wide.bytes());
                for (std::int32_t column = 0; column < tokens; ++column) {
                    Tensor one_x(static_cast<std::byte*>(input.p) +
                                     std::size_t(column) * std::size_t(k) * sizeof(std::uint16_t),
                                 DType::BF16, {k, 1});
                    GuardedDeviceBuffer single(std::size_t(n) * element);
                    Tensor one_out(single.data(), dtype, {n, 1});
                    ops::linear(one_x, weight.view(), one_out, ops::LinearPolicy::A16Only,
                                workspace, nullptr);
                    cuda_synchronize();
                    const auto one = from_device<std::uint8_t>(single.data(), single.bytes());
                    const auto* begin = all.data() + std::size_t(column) * one.size();
                    if (!std::equal(one.begin(), one.end(), begin)) {
                        std::cerr << "BF16 GEMV [" << n << "," << k << "] T=" << tokens
                                  << (fp32 ? " fp32" : "") << " column " << column
                                  << " differs from its one-token call\n";
                        ++failures;
                    }
                }
            }
        }
    }
    return failures;
}

// linear_together writes into every output the bytes of that output's own linear call: the
// GEMV-form BF16 problems in shared launches (six of them at K=2560: two launches), a registered
// shape, an FP32 result and the widths past the GEMV form, eager and in a
// captured graph.
int run_linear_together() {
    // Keep the pair route active throughout: only the two-FP32-product case at T=1..12 may
    // advance its witness; every width past 12, mixed-dtype and product-count control must not.
    const ops::DeviceRouteForce force("bf16_fp32_rows/12/768x2048", "rows");
    struct Problem {
        std::int32_t rows = 0;
        bool fp32         = false;
    };
    struct Case {
        std::int32_t k = 0;
        std::vector<Problem> problems;
    };
    const std::vector<Case> cases = {
        {2048, {{768, true}, {768, true}}},
        {2048, {{768, true}, {768}}},
        {2048, {{768, true}, {768, true}, {768, true}}},
        {2048, {{6912}, {6912}}},
        // HYV3's shared expert gate/up (768 x 2048, FP32 results, twelve columns) beside its
        // dense layer's pair (6912 x 2048, BF16 result).
        {2048, {{768, true}, {768, true}, {6912}}},
        // Flash-Next's Gated DeltaNet a and b and its indexer, odd row counts, an FP32 result.
        {2560, {{32}, {32}, {640}, {50}, {32, true}, {7}, {33}}},
        // A registered shape beside two that take the GEMV form.
        {5120, {{256}, {48}, {32}}},
    };
    DeviceContext context;
    int failures       = 0;
    std::uint32_t seed = 431U;
    for (const Case& c : cases) {
        std::vector<std::unique_ptr<DeviceWeight>> weights;
        std::vector<Weight> views;
        for (const Problem& problem : c.problems) {
            weights.push_back(
                std::make_unique<DeviceWeight>(make_patterned(problem.rows, c.k, seed++)));
            views.push_back(weights.back()->view());
        }
        const bool exact_pair = c.k == 2048 && c.problems.size() == 2 &&
                                c.problems[0].rows == 768 && c.problems[0].fp32 &&
                                c.problems[1].rows == 768 && c.problems[1].fp32;
        for (const std::int32_t tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 33}) {
            const auto bits    = make_activation_bits(c.k, tokens);
            DeviceBuffer input = to_device(bits);
            Tensor x(input.p, DType::BF16, {c.k, tokens});
            std::size_t capacity = 256;
            for (const Problem& problem : c.problems) {
                capacity = std::max(capacity, ops::linear_workspace_capacity_bytes(
                                                  QType::BF16, problem.rows, c.k,
                                                  ops::LinearPolicy::A16Only, tokens, tokens));
            }
            DeviceArena scratch(capacity);
            std::vector<std::unique_ptr<GuardedDeviceBuffer>> own, together;
            std::vector<Tensor> own_out, together_out;
            std::vector<std::size_t> bytes;
            for (const Problem& problem : c.problems) {
                bytes.push_back(std::size_t(problem.rows) * std::size_t(tokens) *
                                (problem.fp32 ? sizeof(float) : sizeof(std::uint16_t)));
                const DType dtype = problem.fp32 ? DType::FP32 : DType::BF16;
                own.push_back(std::make_unique<GuardedDeviceBuffer>(bytes.back()));
                together.push_back(std::make_unique<GuardedDeviceBuffer>(bytes.back()));
                own.back()->fill(0xff);
                own_out.push_back(Tensor(own.back()->data(), dtype, {problem.rows, tokens}));
                together_out.push_back(
                    Tensor(together.back()->data(), dtype, {problem.rows, tokens}));
            }
            std::vector<ops::LinearInto> list;
            for (std::size_t i = 0; i < c.problems.size(); ++i) {
                ops::linear(x, views[i], own_out[i], ops::LinearPolicy::A16Only, scratch,
                            context.stream);
                list.push_back({.weight = &views[i],
                                .out    = &together_out[i],
                                .policy = ops::LinearPolicy::A16Only});
            }
            cuda_synchronize(context.stream);
            const std::string label =
                "BF16 linear_together K=" + std::to_string(c.k) + " T=" + std::to_string(tokens);
            const bool pair_launch =
                exact_pair && tokens >= 1 && tokens <= 12 && !ops::current_device_pre_turing();
            for (const bool replay : {false, true}) {
                reset_fp32_rows_launches();
                for (auto& buffer : together) { buffer->fill(0xff); }
                if (replay) {
                    DecodeGraphDefinition definition;
                    DecodeGraphExecutable graph;
                    definition.capture(context.stream, [&] {
                        ops::linear_together(x, list, scratch, context.stream);
                    });
                    failures += verify_fp32_rows_launches(0, pair_launch ? 1 : 0,
                                                          label + " pair capture");
                    graph.instantiate(definition);
                    graph.launch(context.stream);
                } else {
                    ops::linear_together(x, list, scratch, context.stream);
                }
                cuda_synchronize(context.stream);
                failures += verify_fp32_rows_launches(0, pair_launch ? 1 : 0,
                                                      label + (replay ? " pair replay"
                                                                      : " pair eager"));
                if (scratch.used() != 0) {
                    std::cerr << label << ": workspace scope mismatch\n";
                    ++failures;
                }
                for (std::size_t i = 0; i < c.problems.size(); ++i) {
                    const std::string what = label + (replay ? " graph" : " eager") +
                                             " rows=" + std::to_string(c.problems[i].rows) +
                                             (c.problems[i].fp32 ? " fp32" : "");
                    failures += together[i]->verify_guards(what);
                    failures += own[i]->verify_guards(what + " own call");
                    if (from_device<std::uint8_t>(together[i]->data(), bytes[i]) !=
                        from_device<std::uint8_t>(own[i]->data(), bytes[i])) {
                        std::cerr << what << ": differs from its own linear call\n";
                        ++failures;
                    }
                }
            }
            if (from_device<std::uint16_t>(input, bits.size()) != bits) {
                std::cerr << label << ": modified input\n";
                ++failures;
            }
        }
        for (const auto& weight : weights) {
            failures += weight->verify_preserved("BF16 linear_together weight");
        }
    }
    return failures;
}

int run_partial_rows() {
    constexpr int k = 2048, pitch = 207, first = 3, second = 138;
    // One power of two per row makes the FP64 dot exactly representable in both result types.
    auto sparse = [](int rows, int phase) {
        HostWeight w{rows, k, std::vector<std::uint16_t>(std::size_t(rows) * k)};
        for (int r = 0; r < rows; ++r) {
            w.bits[std::size_t(r) * k + ((17 * r + phase) % k)] =
                f32_to_bf16((r + phase) % 2 ? 2.0F : -4.0F);
        }
        return w;
    };
    DeviceWeight left(sparse(128, 7)), right(sparse(64, 46));
    const Weight a = left.view(), b = right.view();
    DeviceContext context;
    int failures = 0;
    for (const int tokens : {1, 3, 8, 16, 17}) {
        const auto bits = make_activation_bits(k, tokens);
        const auto values = materialize(bits);
        DeviceBuffer input = to_device(bits);
        Tensor x(input.p, DType::BF16, {k, tokens});
        const auto capacity = [&](int n) {
            return ops::linear_workspace_capacity_bytes(QType::BF16, n, k,
                        ops::LinearPolicy::A16Only, tokens, tokens);
        };
        // The individual fallback may allocate a packed result before its own workspace.
        DeviceArena scratch(std::size_t(a.n) * tokens * sizeof(float) + 256 +
                            std::max(capacity(a.n), capacity(b.n)));
        const auto cells = std::size_t(pitch) * tokens;
        GuardedDeviceBuffer bf16(cells * 2), fp32(cells * 4);
        Tensor out16(bf16.data(), DType::BF16, {pitch, tokens});
        Tensor out32(fp32.data(), DType::FP32, {pitch, tokens});
        const ops::LinearInto products[] = {{&a, &out16, ops::LinearPolicy::A16Only, first},
                                            {&a, &out32, ops::LinearPolicy::A16Only, first},
                                            {&b, &out16, ops::LinearPolicy::A16Only, second},
                                            {&b, &out32, ops::LinearPolicy::A16Only, second}};
        std::vector<std::uint16_t> expected16(cells, 0xa5a5);
        std::vector<std::uint32_t> expected32(cells, 0xa5a5a5a5U);
        for (int t = 0; t < tokens; ++t) {
            const auto column = std::span(values).subspan(std::size_t(t) * k, k);
            for (const auto* weight : {&left.host, &right.host}) {
                const int start = weight == &left.host ? first : second;
                for (int r = 0; r < weight->n; ++r) {
                    const auto index = std::size_t(t) * pitch + start + r;
                    const float dot = static_cast<float>(dot_fp64(*weight, r, column));
                    expected16[index] = f32_to_bf16(dot);
                    expected32[index] = std::bit_cast<std::uint32_t>(dot);
                }
            }
        }
        const auto run = [&] { ops::linear_together(x, products, scratch, context.stream); };
        for (const bool replay : {false, true}) {
            bf16.fill(0xa5);
            fp32.fill(0xa5);
            if (replay) {
                DecodeGraphDefinition definition;
                DecodeGraphExecutable graph;
                definition.capture(context.stream, run);
                graph.instantiate(definition);
                graph.launch(context.stream);
            } else {
                run();
            }
            cuda_synchronize(context.stream);
            failures += bf16.verify_guards("BF16 partial rows");
            failures += fp32.verify_guards("FP32 partial rows");
            if (from_device<std::uint16_t>(bf16.data(), cells) != expected16 ||
                from_device<std::uint32_t>(fp32.data(), cells) != expected32) {
                std::cerr << "Partial rows differ from FP64 or changed a gap at T=" << tokens
                          << " graph=" << replay << '\n';
                ++failures;
            }
        }
        if (tokens == 3) {
            auto reject = [&](Tensor shape, int row) {
                const ops::LinearInto invalid{&a, &shape, ops::LinearPolicy::A16Only, row};
                try {
                    ops::linear_together(x, {&invalid, 1}, scratch, context.stream);
                } catch (const std::invalid_argument&) {
                    return;
                }
                std::cerr << "Partial rows accepted an invalid output\n";
                ++failures;
            };
            reject(Tensor(out16.data, out16.dtype, {pitch, 2}), first);
            GuardedDeviceBuffer extra_plane(out16.bytes() * 2);
            reject(Tensor(extra_plane.data(), out16.dtype, {pitch, tokens, 2}), first);
            reject(out16, -1);
            reject(out16, pitch - a.n + 1);
        }
    }
    return failures;
}

// The HYV3 shared expert's down projection at the exact reuse width: the production GEMV's bits
// from the multi-row warp when its profile key selects it, the FP64 oracle over the whole output,
// and the shapes that must stay on the old route (BF16 output, a legal 8-byte-aligned weight).
int run_fp32_rows() {
    int failures = 0;
    DeviceWeight weight(make_patterned(2048, 768, 437U));
    constexpr std::int32_t kTokens = 12;
    if (!ops::device_route_schedule("bf16_fp32_rows/12/2048x768", kTokens).empty()) {
        std::cerr << "BF16 FP32 rows: a profile is installed in the bare Op test\n";
        ++failures;
    }
    {
        // Every existing width and dtype control keeps its oracle, now with the down route active.
        const ops::DeviceRouteForce force("bf16_fp32_rows/12/2048x768", "rows");
        const std::vector<std::int32_t> widths = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                                                  12, 13, 14, 15, 16, 17, 63, 64, 65};
        for (const std::int32_t tokens : widths) {
            reset_fp32_rows_launches();
            failures += run_bf16_linear_case(weight, tokens, false, true);
            failures += verify_fp32_rows_launches(
                tokens >= 1 && tokens <= 12 && !ops::current_device_pre_turing() ? 1 : 0, 0,
                "BF16 FP32 rows down width T=" + std::to_string(tokens));
        }
        reset_fp32_rows_launches();
        failures += run_bf16_linear_case(weight, kTokens, false, false);
        failures += verify_fp32_rows_launches(0, 0, "BF16 rows down BF16 output control");
    }
    {
        const auto bits    = make_activation_bits(768, kTokens);
        DeviceBuffer input = to_device(bits);
        Tensor x(input.p, DType::BF16, {768, kTokens});
        GuardedDeviceBuffer expected(std::size_t(2048) * kTokens * 4);
        expected.fill(0xcd);
        // The former launch site: one warp per row, eight warps per block.
        ninfer::test::launch_bf16_gemv_12_fp32_reference(
            x.data, weight.view().qdata, expected.data(), 2048, 768, nullptr);
        cuda_synchronize();
        failures += expected.verify_guards("BF16 FP32 rows down reference");
        const auto reference = from_device<std::uint8_t>(expected.data(), expected.bytes());
        const auto compare   = [&](GuardedDeviceBuffer& got, std::string_view name) {
            failures += got.verify_guards(std::string("BF16 FP32 rows down ") + std::string(name));
            const auto actual_bytes = from_device<std::uint8_t>(got.data(), got.bytes());
            if (actual_bytes != reference) {
                std::size_t first = 0;
                while (first < actual_bytes.size() && actual_bytes[first] == reference[first]) {
                    ++first;
                }
                std::cerr << "BF16 FP32 rows down " << name
                          << " differs from the production GEMV at byte " << first << '\n';
                ++failures;
            } else {
                std::printf("P1_BITS BF16 FP32 rows down %.*s diffs=0\n",
                            static_cast<int>(name.size()), name.data());
            }
        };
        const auto run = [&](GuardedDeviceBuffer& got, bool replay, bool routed,
                             std::string_view name) {
            reset_fp32_rows_launches();
            got.fill(0xcd);
            Tensor out(got.data(), DType::FP32, {2048, kTokens});
            DeviceArena workspace(256);
            DeviceContext context;
            const auto launch = [&] {
                ops::linear(x, weight.view(), out, ops::LinearPolicy::A16Only, workspace,
                            context.stream);
            };
            cuda_synchronize();
            if (replay) {
                DecodeGraphDefinition definition;
                DecodeGraphExecutable graph;
                definition.capture(context.stream, launch);
                failures += verify_fp32_rows_launches(routed ? 1 : 0, 0,
                                                      std::string(name) + " capture");
                graph.instantiate(definition);
                graph.launch(context.stream);
            } else {
                launch();
            }
            cuda_synchronize();
            failures += verify_fp32_rows_launches(routed ? 1 : 0, 0,
                                                  std::string(name) +
                                                      (replay ? " replay" : " eager"));
        };
        GuardedDeviceBuffer got(std::size_t(2048) * kTokens * 4);
        run(got, false, false, "compiled eager");
        compare(got, "compiled eager");
        run(got, true, false, "compiled graph");
        compare(got, "compiled graph");
        {
            const ops::DeviceRouteForce force("bf16_fp32_rows/12/2048x768", "rows");
            if (ops::device_route_schedule("bf16_fp32_rows/12/2048x768", kTokens) != "rows") {
                std::cerr << "BF16 FP32 rows: the forced down route did not answer\n";
                ++failures;
            }
            run(got, false, !ops::current_device_pre_turing(), "forced eager");
            compare(got, "forced eager");
            run(got, true, !ops::current_device_pre_turing(), "forced graph");
            compare(got, "forced graph");

            const auto actual       = from_device<float>(got.data(), std::size_t(2048) * kTokens);
            const auto values        = materialize(bits);
            std::vector<double> oracle_values;
            for (std::int32_t t = 0; t < kTokens; ++t) {
                const auto column =
                    std::span<const float>(values).subspan(std::size_t(t) * 768, 768);
                const auto row_values = oracle_all_rows(weight.host, column);
                oracle_values.insert(oracle_values.end(), row_values.begin(), row_values.end());
            }
            print_p1_stats("BF16 FP32 rows down T=12", actual, oracle_values);
            const std::vector<double> actual_values(actual.begin(), actual.end());
            failures += verify_reduction("BF16 FP32 rows down T=12 full oracle", actual_values,
                                         oracle_values, kFp32Tolerance);
        }
    }
    {
        // A legal 8-byte-aligned weight cannot take a 16-byte GEMV load; the original SIMT tile
        // route must still produce the FP64 answer with the down route active.
        const ops::DeviceRouteForce force("bf16_fp32_rows/12/2048x768", "rows");
        const HostWeight host = make_patterned(2048, 768, 439U);
        DeviceBuffer storage(host.bits.size() * sizeof(std::uint16_t) + 16);
        cuda_check(cudaMemcpy(static_cast<std::byte*>(storage.p) + 8, host.bits.data(),
                             host.bits.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
                   "copy misaligned weight");
        Weight misaligned = host.device_weight(static_cast<std::byte*>(storage.p) + 8);
        if (reinterpret_cast<std::uintptr_t>(misaligned.qdata) % 16 != 8) {
            std::cerr << "BF16 FP32 rows: unaligned-weight control is not 8-byte aligned\n";
            ++failures;
        }
        constexpr std::int32_t kTokens = 12;
        const auto bits                = make_activation_bits(768, kTokens);
        const auto values              = materialize(bits);
        DeviceBuffer input             = to_device(bits);
        Tensor x(input.p, DType::BF16, {768, kTokens});
        GuardedDeviceBuffer got(std::size_t(2048) * kTokens * 4);
        got.fill(0xff);
        Tensor out(got.data(), DType::FP32, {2048, kTokens});
        DeviceArena workspace(256);
        reset_fp32_rows_launches();
        ops::linear(x, misaligned, out, ops::LinearPolicy::A16Only, workspace, nullptr);
        cuda_synchronize();
        failures += verify_fp32_rows_launches(0, 0, "BF16 FP32 rows unaligned weight route");
        failures += got.verify_guards("BF16 FP32 rows unaligned weight");
        const auto actual = from_device<float>(got.data(), std::size_t(2048) * kTokens);
        const std::vector<double> actual_values(actual.begin(), actual.end());
        std::vector<double> expected_values;
        for (std::int32_t t = 0; t < kTokens; ++t) {
            const auto column = std::span<const float>(values).subspan(std::size_t(t) * 768, 768);
            for (std::int32_t row = 0; row < 2048; ++row) {
                expected_values.push_back(dot_fp64(host, row, column));
            }
        }
        failures += verify_reduction("BF16 FP32 rows unaligned weight", actual_values,
                                     expected_values, kFp32Tolerance);
    }
    return failures;
}

// The HYV3 shared expert's gate/up pair: with its profile key forced to `rows`, one launch over
// both FP32 projections keeps the bytes of the two separate GEMV calls; without the key the
// together launch keeps its old route.
int run_fp32_rows_pair_routes() {
    int failures = 0;
    constexpr std::int32_t kTokens = 12;
    DeviceWeight gate(make_patterned(768, 2048, 445U));
    DeviceWeight up(make_patterned(768, 2048, 447U));
    const Weight gate_view = gate.view(), up_view = up.view();
    const auto bits    = make_activation_bits(2048, kTokens);
    DeviceBuffer input = to_device(bits);
    Tensor x(input.p, DType::BF16, {2048, kTokens});
    if (!ops::device_route_schedule("bf16_fp32_rows/12/768x2048", kTokens).empty()) {
        std::cerr << "BF16 FP32 rows pair: a profile is installed in the bare Op test\n";
        ++failures;
    }
    const std::size_t capacity = std::max<std::size_t>(
        256, ops::linear_workspace_capacity_bytes(QType::BF16, 768, 2048,
                                                  ops::LinearPolicy::A16Only, kTokens, kTokens));
    GuardedDeviceBuffer ref_gate(std::size_t(768) * kTokens * 4);
    GuardedDeviceBuffer ref_up(std::size_t(768) * kTokens * 4);
    GuardedDeviceBuffer got_gate(std::size_t(768) * kTokens * 4);
    GuardedDeviceBuffer got_up(std::size_t(768) * kTokens * 4);
    ref_gate.fill(0xcd);
    ref_up.fill(0xcd);
    DeviceArena reference_workspace(capacity);
    {
        Tensor gate_out(ref_gate.data(), DType::FP32, {768, kTokens});
        Tensor up_out(ref_up.data(), DType::FP32, {768, kTokens});
        ops::linear(x, gate_view, gate_out, ops::LinearPolicy::A16Only, reference_workspace,
                    nullptr);
        ops::linear(x, up_view, up_out, ops::LinearPolicy::A16Only, reference_workspace, nullptr);
        cuda_synchronize();
    }
    failures += ref_gate.verify_guards("BF16 FP32 rows pair reference gate");
    failures += ref_up.verify_guards("BF16 FP32 rows pair reference up");
    const auto ref_gate_bytes = from_device<std::uint8_t>(ref_gate.data(), ref_gate.bytes());
    const auto ref_up_bytes   = from_device<std::uint8_t>(ref_up.data(), ref_up.bytes());
    const auto compare        = [&](GuardedDeviceBuffer& gate_out, GuardedDeviceBuffer& up_out,
                                    std::string_view name) {
        failures += gate_out.verify_guards(std::string("BF16 FP32 rows pair gate ") +
                                           std::string(name));
        failures += up_out.verify_guards(std::string("BF16 FP32 rows pair up ") +
                                         std::string(name));
        const bool same = from_device<std::uint8_t>(gate_out.data(), gate_out.bytes()) ==
                              ref_gate_bytes &&
                          from_device<std::uint8_t>(up_out.data(), up_out.bytes()) == ref_up_bytes;
        if (!same) {
            std::cerr << "BF16 FP32 rows pair " << name
                      << " differs from its two linear calls\n";
            ++failures;
        } else {
            std::printf("P1_BITS BF16 FP32 rows pair %.*s diffs=0\n",
                        static_cast<int>(name.size()), name.data());
        }
    };
    const auto run = [&](bool replay, bool routed, std::string_view name) {
        reset_fp32_rows_launches();
        got_gate.fill(0xcd);
        got_up.fill(0xcd);
        Tensor gate_out(got_gate.data(), DType::FP32, {768, kTokens});
        Tensor up_out(got_up.data(), DType::FP32, {768, kTokens});
        const ops::LinearInto products[] = {{&gate_view, &gate_out, ops::LinearPolicy::A16Only},
                                            {&up_view, &up_out, ops::LinearPolicy::A16Only}};
        DeviceArena workspace(capacity);
        DeviceContext context;
        const auto launch = [&] {
            ops::linear_together(x, products, workspace, context.stream);
        };
        cuda_synchronize();
        if (replay) {
            DecodeGraphDefinition definition;
            DecodeGraphExecutable graph;
            definition.capture(context.stream, launch);
            failures += verify_fp32_rows_launches(0, routed ? 1 : 0,
                                                  std::string(name) + " capture");
            graph.instantiate(definition);
            graph.launch(context.stream);
        } else {
            launch();
        }
        cuda_synchronize();
        failures += verify_fp32_rows_launches(0, routed ? 1 : 0,
                                              std::string(name) +
                                                  (replay ? " replay" : " eager"));
    };
    run(false, false, "compiled eager");
    compare(got_gate, got_up, "compiled eager");
    run(true, false, "compiled graph");
    compare(got_gate, got_up, "compiled graph");
    {
        const ops::DeviceRouteForce force("bf16_fp32_rows/12/768x2048", "rows");
        if (ops::device_route_schedule("bf16_fp32_rows/12/768x2048", kTokens) != "rows") {
            std::cerr << "BF16 FP32 rows pair: the forced route did not answer\n";
            ++failures;
        }
        run(false, !ops::current_device_pre_turing(), "forced eager");
        compare(got_gate, got_up, "forced eager");
        run(true, !ops::current_device_pre_turing(), "forced graph");
        compare(got_gate, got_up, "forced graph");

        // The public Linear contract rejects an 8-byte-aligned activation before dispatch. The
        // forced route must not weaken that validation or launch its kernel.
        DeviceBuffer storage(bits.size() * sizeof(std::uint16_t) + 16);
        void* misaligned_data = static_cast<std::byte*>(storage.p) + 8;
        cuda_check(cudaMemcpy(misaligned_data, bits.data(), bits.size() * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice),
                   "copy misaligned pair activation");
        if (reinterpret_cast<std::uintptr_t>(misaligned_data) % 16 != 8) {
            std::cerr << "BF16 FP32 rows pair: unaligned-input control is not 8-byte aligned\n";
            ++failures;
        }
        Tensor misaligned_x(misaligned_data, DType::BF16, {2048, kTokens});
        got_gate.fill(0xcd);
        got_up.fill(0xcd);
        reset_fp32_rows_launches();
        bool rejected = false;
        try {
            Tensor gate_out(got_gate.data(), DType::FP32, {768, kTokens});
            Tensor up_out(got_up.data(), DType::FP32, {768, kTokens});
            const ops::LinearInto products[] = {
                {&gate_view, &gate_out, ops::LinearPolicy::A16Only},
                {&up_view, &up_out, ops::LinearPolicy::A16Only}};
            DeviceArena workspace(capacity);
            ops::linear_together(misaligned_x, products, workspace, nullptr);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected) {
            std::cerr << "BF16 FP32 rows pair accepted an unaligned public input\n";
            ++failures;
        }
        failures += verify_fp32_rows_launches(0, 0, "BF16 FP32 rows pair unaligned input route");
        failures += got_gate.verify_guards("BF16 FP32 rows pair unaligned input gate");
        failures += got_up.verify_guards("BF16 FP32 rows pair unaligned input up");
    }
    failures += gate.verify_preserved("BF16 FP32 rows pair gate weight");
    failures += up.verify_preserved("BF16 FP32 rows pair up weight");
    if (from_device<std::uint16_t>(input, bits.size()) != bits) {
        std::cerr << "BF16 FP32 rows pair: modified its activation\n";
        ++failures;
    }
    return failures;
}

// The shapes around the two entries that must stay on their original launches: the full vocab
// head (120832 rows, 15104 GEMV blocks) and a two-product list with one partial-row write.
int run_fp32_row_controls() {
    int failures = 0;
    DeviceWeight head(make_patterned(120832, 2048, 441U));
    {
        const ops::DeviceRouteForce force("bf16_fp32_rows/12/2048x768", "rows");
        reset_fp32_rows_launches();
        failures += run_bf16_linear_case(head, 12, false, true);
        failures += verify_fp32_rows_launches(0, 0, "BF16 FP32 rows full head control");
    }
    {
        constexpr std::int32_t kTokens = 12, kRows = 768, kPitch = 800, kFirst = 13;
        const ops::DeviceRouteForce force("bf16_fp32_rows/12/768x2048", "rows");
        DeviceWeight weight(make_patterned(kRows, 2048, 443U));
        const auto bits    = make_activation_bits(2048, kTokens);
        DeviceBuffer input = to_device(bits);
        Tensor x(input.p, DType::BF16, {2048, kTokens});
        DeviceArena workspace(256);
        GuardedDeviceBuffer pitched(std::size_t(kPitch) * kTokens * 4);
        GuardedDeviceBuffer compact(std::size_t(kRows) * kTokens * 4);
        GuardedDeviceBuffer full(std::size_t(kRows) * kTokens * 4);
        pitched.fill(0xa5);
        compact.fill(0xa5);
        full.fill(0xa5);
        Tensor wide(pitched.data(), DType::FP32, {kPitch, kTokens});
        Tensor own(compact.data(), DType::FP32, {kRows, kTokens});
        Tensor full_out(full.data(), DType::FP32, {kRows, kTokens});
        reset_fp32_rows_launches();
        ops::linear(x, weight.view(), own, ops::LinearPolicy::A16Only, workspace, nullptr);
        const Weight view = weight.view();
        const ops::LinearInto products[] = {
            {&view, &wide, ops::LinearPolicy::A16Only, kFirst},
            {&view, &full_out, ops::LinearPolicy::A16Only}};
        ops::linear_together(x, products, workspace, nullptr);
        cuda_synchronize();
        failures += verify_fp32_rows_launches(0, 0, "BF16 FP32 rows partial write route");
        failures += pitched.verify_guards("BF16 FP32 rows partial write");
        failures += full.verify_guards("BF16 FP32 rows partial-write companion");
        const auto got  = from_device<std::uint8_t>(pitched.data(), pitched.bytes());
        const auto ref  = from_device<std::uint8_t>(compact.data(), compact.bytes());
        if (from_device<std::uint8_t>(full.data(), full.bytes()) != ref) {
            std::cerr << "BF16 FP32 rows partial-write companion differs from its own call\n";
            ++failures;
        }
        bool same       = true;
        for (std::int32_t t = 0; t < kTokens && same; ++t) {
            for (std::int32_t row = 0; row < kRows; ++row) {
                const std::size_t from = (std::size_t(t) * kPitch + kFirst + row) * sizeof(float);
                const std::size_t to   = (std::size_t(t) * kRows + row) * sizeof(float);
                if (!std::equal(ref.begin() + to, ref.begin() + to + sizeof(float),
                                got.begin() + from)) {
                    std::cerr << "BF16 FP32 rows partial write differs at token " << t
                              << " row " << row << "\n";
                    same = false;
                    break;
                }
            }
        }
        failures += same ? 0 : 1;
    }
    return failures;
}

// N1 coverage: dense0's 6912x2048 FP32 gate/up pair and 2048x6912 BF16 down route at the
// widths 1..12, with 13 falling back; each result keeps the bytes of its unforced linear path.
int run_n1_row_reuse_shapes() {
    int failures = 0;
    if (ops::current_device_pre_turing()) { return 0; }
    DeviceContext context;
    const std::vector<std::int32_t> widths = {1, 2, 11, 12, 13};
    {
        DeviceWeight gate(make_patterned(6912, 2048, 451U));
        DeviceWeight up(make_patterned(6912, 2048, 453U));
        const Weight gate_view = gate.view(), up_view = up.view();
        for (const std::int32_t tokens : widths) {
            const auto bits    = make_activation_bits(2048, tokens);
            DeviceBuffer input = to_device(bits);
            Tensor x(input.p, DType::BF16, {2048, tokens});
            const std::size_t bytes = std::size_t(6912) * tokens * sizeof(float);
            GuardedDeviceBuffer ref_gate(bytes), ref_up(bytes), got_gate(bytes), got_up(bytes);
            ref_gate.fill(0xcd);
            ref_up.fill(0xcd);
            got_gate.fill(0xcd);
            got_up.fill(0xcd);
            Tensor rg(ref_gate.data(), DType::FP32, {6912, tokens});
            Tensor ru(ref_up.data(), DType::FP32, {6912, tokens});
            Tensor gg(got_gate.data(), DType::FP32, {6912, tokens});
            Tensor gu(got_up.data(), DType::FP32, {6912, tokens});
            DeviceArena workspace(std::max<std::size_t>(
                256, ops::linear_workspace_capacity_bytes(QType::BF16, 6912, 2048,
                                                          ops::LinearPolicy::A16Only, tokens,
                                                          tokens)));
            const ops::LinearInto reference_products[] = {
                {&gate_view, &rg, ops::LinearPolicy::A16Only},
                {&up_view, &ru, ops::LinearPolicy::A16Only}};
            ops::linear_together(x, reference_products, workspace, context.stream);
            const ops::LinearInto got_products[] = {
                {&gate_view, &gg, ops::LinearPolicy::A16Only},
                {&up_view, &gu, ops::LinearPolicy::A16Only}};
            {
                const ops::DeviceRouteForce force("bf16_fp32_rows/12/6912x2048", "rows");
                reset_fp32_rows_launches();
                ops::linear_together(x, got_products, workspace, context.stream);
                cuda_synchronize(context.stream);
                failures += verify_row_reuse_launches(0, tokens <= 12 ? 1 : 0, 0,
                                                      "N1 dense0 pair T=" +
                                                          std::to_string(tokens));
            }
            const auto ref_b = from_device<std::uint8_t>(ref_gate.data(), bytes);
            const auto got_b = from_device<std::uint8_t>(got_gate.data(), bytes);
            if (ref_b != got_b ||
                from_device<std::uint8_t>(ref_up.data(), bytes) !=
                    from_device<std::uint8_t>(got_up.data(), bytes)) {
                std::cerr << "N1 dense0 pair T=" << tokens
                          << " differs from the compiled pair path\n";
                ++failures;
            }
        }
    }
    {
        DeviceWeight down(make_patterned(2048, 6912, 455U));
        const Weight down_view = down.view();
        for (const std::int32_t tokens : widths) {
            const auto bits    = make_activation_bits(6912, tokens);
            DeviceBuffer input = to_device(bits);
            Tensor x(input.p, DType::BF16, {6912, tokens});
            const std::size_t bytes = std::size_t(2048) * tokens * sizeof(std::uint16_t);
            GuardedDeviceBuffer ref(bytes), got(bytes);
            ref.fill(0xcd);
            got.fill(0xcd);
            Tensor r(ref.data(), DType::BF16, {2048, tokens});
            Tensor g(got.data(), DType::BF16, {2048, tokens});
            DeviceArena workspace(std::max<std::size_t>(
                256, ops::linear_workspace_capacity_bytes(QType::BF16, 2048, 6912,
                                                          ops::LinearPolicy::A16Only, tokens,
                                                          tokens)));
            ops::linear(x, down_view, r, ops::LinearPolicy::A16Only, workspace, context.stream);
            {
                const ops::DeviceRouteForce force("bf16_bf16_rows/12/2048x6912", "rows");
                reset_fp32_rows_launches();
                ops::linear(x, down_view, g, ops::LinearPolicy::A16Only, workspace, context.stream);
                cuda_synchronize(context.stream);
                failures += verify_row_reuse_launches(0, 0, tokens <= 12 ? 1 : 0,
                                                      "N1 dense0 down T=" +
                                                          std::to_string(tokens));
            }
            if (from_device<std::uint8_t>(ref.data(), bytes) !=
                from_device<std::uint8_t>(got.data(), bytes)) {
                std::cerr << "N1 dense0 down T=" << tokens
                          << " differs from the compiled GEMV path\n";
                ++failures;
            }
        }
    }
    return failures;
}

int run_bf16_linear() {
    int failures = 0;
    {
        // The process's first cuBLAS product inside a stream capture (it creates the handle
        // there): a DSpine drafter's bridge read over eight rows of sixteen block columns. Runs
        // before every other case, which would create the handle eagerly.
        DeviceWeight bridge_read(make_patterned(1024, 5120, 427U));
        failures += run_bf16_linear_case(bridge_read, 128, true, false, false);
    }
    DeviceWeight attention_weight(make_patterned(14336, 5120, 401U));
    DeviceWeight output_weight(make_patterned(5120, 6144, 409U));
    for (DeviceWeight* weight : {&attention_weight, &output_weight}) {
        for (int tokens = 1; tokens <= 33; ++tokens) {
            failures += run_bf16_linear_case(*weight, tokens);
        }
        for (int tokens :
             {63, 64, 65, 66, 95, 96, 97, 98, 127, 128, 129, 130, 191, 192, 193, 194, 1024, 1536}) {
            failures += run_bf16_linear_case(*weight, tokens);
        }
        for (int tokens : {3, 7, 13, 19, 23, 25, 29, 33, 64, 65, 97, 129, 193}) {
            failures += run_bf16_linear_case(*weight, tokens, true);
        }
    }
    failures += run_selector_linear();
    failures += run_general_bf16_linear();
    failures += run_fp32_rows();
    failures += run_fp32_rows_pair_routes();
    failures += run_fp32_row_controls();
    failures += run_n1_row_reuse_shapes();
    {
        DeviceWeight vision(make_patterned(1152, 768, 422U));
        const ops::DeviceRouteForce force("bf16_projection/bf16/1152x768/1152", "lt");
        failures += run_bf16_linear_case(vision, 64);
    }
    {
        DeviceWeight indexer(make_patterned(640, 2560, 426U));
        const ops::DeviceRouteForce force("bf16_projection/fp32/640x2560/640", "lt");
        failures += run_bf16_linear_case(indexer, 129, false, true);
    }
    failures += run_gemv_column_identity();
    failures += run_linear_together();
    failures += run_partial_rows();
    return failures;
}

} // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    try {
        const int failures = run_bf16_linear();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " BF16_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "BF16_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
