// The two-parent LinearSwiGLU over BF16 and row-split parents: a tensor-parallel rank's rows of gate
// and up, two device objects at a shape outside the tuned tables. Oracle: silu(G x) * (U x) in FP64
// from the independently decoded weights; the output is rounded once to BF16.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/qtype.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/silu_mul.h"
#include "ops/common/device_route.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace ninfer;
namespace qw  = test::quantized_weight;
namespace bfw = test::direct_bf16_weight;

// One BF16 storage step for the whole tensor and two for its worst element: both products are FP32
// and SwiGLU rounds once.
constexpr test::ReductionCriterion kCriterion{1.0 / 256.0, 0.0, test::kBf16GrossRelativeFloor};
// The integer route quantises x to int8 per token and 64-k group: the A8 activation allowance of
// the Linear suites.
constexpr test::ReductionCriterion kA8Criterion{0.04, 0.0, 0.06};

// A host matrix with its FP64 decode and a device copy.
struct Parent {
    std::vector<std::uint8_t> payload;
    std::vector<double> logical; // [n, k]
    Weight weight{};
    DeviceBuffer device{};

    Parent(QType qtype, std::int32_t n, std::int32_t k, std::uint32_t seed) {
        logical.resize(static_cast<std::size_t>(n) * k);
        if (qtype == QType::BF16) {
            const bfw::HostWeight host = bfw::make_patterned(n, k, seed);
            payload.resize(host.bits.size() * sizeof(std::uint16_t));
            std::copy_n(reinterpret_cast<const std::uint8_t*>(host.bits.data()), payload.size(),
                        payload.begin());
            for (std::size_t i = 0; i < host.bits.size(); ++i) {
                logical[i] = test::bf16_to_f32(host.bits[i]);
            }
            device = DeviceBuffer(payload.size());
            device.copy_from_host(payload.data(), payload.size());
            weight = host.device_weight(device.p);
            return;
        }
        const qw::PackedWeight host = qw::make_patterned_weight(
            qtype, n, k, seed, {qw::RowSplitScalePattern::Small, qw::RowSplitCodePattern::Hashed});
        for (std::int32_t row = 0; row < n; ++row) {
            for (std::int32_t column = 0; column < k; ++column) {
                logical[static_cast<std::size_t>(row) * k + column] =
                    qw::logical_weight_fp64(host, row, column);
            }
        }
        payload = host.payload;
        device  = DeviceBuffer(payload.size());
        device.copy_from_host(payload.data(), payload.size());
        weight = host.device_weight(device.p);
    }
};

double silu(double value) { return value / (1.0 + std::exp(-value)); }

std::int64_t ulp_key(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    return (bits & 0x80000000u) ? std::int64_t(0x80000000u) - std::int64_t(bits)
                                : std::int64_t(bits) + std::int64_t(0x80000000u);
}

void print_bf16_stats(std::string_view label, const std::vector<double>& got,
                      const std::vector<double>& ref) {
    double squares = 0.0, reference_squares = 0.0, maximum_abs = 0.0, maximum_rel = 0.0;
    std::int64_t maximum_ulp = 0;
    std::size_t maximum_index = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double difference = got[i] - ref[i];
        squares += difference * difference;
        reference_squares += ref[i] * ref[i];
        const double absolute = std::fabs(difference);
        if (absolute > maximum_abs) {
            maximum_abs   = absolute;
            maximum_index = i;
        }
        maximum_rel = std::max(maximum_rel, absolute / std::max(std::fabs(ref[i]), 1.0e-30));
        maximum_ulp = std::max(maximum_ulp, std::llabs(ulp_key(float(got[i])) - ulp_key(float(ref[i]))));
    }
    std::printf("P1_STATS %.*s count=%zu rel_l2=%.17g max_abs=%.17g max_rel=%.17g max_ulp=%lld "
                "max_index=%zu actual=%.9g reference=%.17g\n",
                static_cast<int>(label.size()), label.data(), got.size(),
                std::sqrt(squares / std::max(reference_squares, 1.0e-30)), maximum_abs, maximum_rel,
                static_cast<long long>(maximum_ulp), maximum_index, got[maximum_index],
                ref[maximum_index]);
}

const char* format(QType qtype) {
    switch (qtype) {
    case QType::BF16:
        return "BF16";
    case QType::Q4_G64_FP16:
        return "Q4";
    case QType::Q5_G64_FP16:
        return "Q5";
    case QType::Q6_G64_FP16:
        return "Q6";
    case QType::Q8_G32_FP16:
        return "Q8";
    case QType::T2_G128_FP16:
        return "T2";
    default:
        return "?";
    }
}

int run_pair(QType gate_qtype, QType up_qtype, std::int32_t n, std::int32_t k, std::uint32_t seed,
             ops::LinearPolicy policy = ops::LinearPolicy::A16Only) {
    const bool a8           = policy != ops::LinearPolicy::A16Only;
    const std::string label = std::string("LinearSwiGLU pair ") + format(gate_qtype) + "/" +
                              format(up_qtype) + " [" + std::to_string(n) + "," +
                              std::to_string(k) + "]" + (a8 ? " A8" : "");
    constexpr std::int32_t kWidths[] = {1, 2, 5, 9, 12, 17, 33, 65, 129};
    constexpr std::int32_t kMaxT     = 129;
    const Parent gate(gate_qtype, n, k, seed);
    const Parent up(up_qtype, n, k, seed + 1);

    std::vector<std::uint16_t> x_bits(static_cast<std::size_t>(k) * kMaxT);
    for (std::size_t i = 0; i < x_bits.size(); ++i) {
        const std::uint64_t mixed = qw::detail::mix64((std::uint64_t{seed} << 32) | i);
        x_bits[i] = test::f32_to_bf16(static_cast<float>(static_cast<int>(mixed & 0xffU) - 128) *
                                      (1.0F / 512.0F));
    }
    std::vector<double> reference(static_cast<std::size_t>(n) * kMaxT);
    for (std::int32_t t = 0; t < kMaxT; ++t) {
        for (std::int32_t row = 0; row < n; ++row) {
            double g = 0.0;
            double u = 0.0;
            for (std::int32_t column = 0; column < k; ++column) {
                const double x = test::bf16_to_f32(x_bits[static_cast<std::size_t>(t) * k + column]);
                g += gate.logical[static_cast<std::size_t>(row) * k + column] * x;
                u += up.logical[static_cast<std::size_t>(row) * k + column] * x;
            }
            reference[static_cast<std::size_t>(t) * n + row] = silu(g) * u;
        }
    }

    DeviceBuffer x_device(x_bits.size() * sizeof(std::uint16_t));
    x_device.copy_from_host(x_bits.data(), x_device.bytes);
    DeviceBuffer out_device(static_cast<std::size_t>(n) * kMaxT * sizeof(std::uint16_t));
    const std::size_t capacity = ops::linear_swiglu_pair_workspace_capacity_bytes(
        gate_qtype, up_qtype, n, k, policy, 1, kMaxT);
    WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));

    int failures = 0;
    for (const std::int32_t t : kWidths) {
        for (const bool replay : {false, true}) {
            const std::string case_label =
                label + " T=" + std::to_string(t) + (replay ? " graph" : "");
            Tensor x(x_device.p, DType::BF16, {k, t});
            Tensor out(out_device.p, DType::BF16, {n, t});
            workspace.reset();
            workspace.reset_peak();
            DeviceContext context;
            const auto launch = [&] {
                ops::linear_swiglu(x, gate.weight, up.weight, out, policy, workspace,
                                   context.stream);
            };
            test::cuda_check(cudaMemset(out_device.p, 0xff, out_device.bytes), "poison output");
            test::cuda_check(cudaDeviceSynchronize(), "finish setup");
            if (replay) {
                DecodeGraphDefinition definition;
                DecodeGraphExecutable graph;
                definition.capture(context.stream, launch);
                graph.instantiate(definition);
                graph.launch(context.stream);
            } else {
                launch();
            }
            test::cuda_check(cudaStreamSynchronize(context.stream), "run pair");
            const std::size_t exact = ops::linear_swiglu_pair_workspace_capacity_bytes(
                gate_qtype, up_qtype, n, k, policy, t, t);
            if (workspace.used() != 0 || workspace.peak_used() > exact) {
                std::cerr << case_label << ": workspace query/execution mismatch\n";
                ++failures;
            }
            std::vector<std::uint16_t> got_bits(static_cast<std::size_t>(n) * t);
            out_device.copy_to_host(got_bits.data(), got_bits.size() * sizeof(std::uint16_t));
            std::vector<double> got(got_bits.size());
            for (std::size_t i = 0; i < got.size(); ++i) { got[i] = test::bf16_to_f32(got_bits[i]); }
            failures += test::verify_reduction(
                case_label, got, std::span<const double>(reference.data(), got.size()),
                a8 ? kA8Criterion : kCriterion);
            if (n == 768 && k == 2048 && t == 12) {
                print_bf16_stats(case_label, got,
                                 std::vector<double>(reference.begin(), reference.begin() + got.size()));
            }
        }
    }
    std::cout << (failures == 0 ? "OK " : "FAIL ") << label << '\n';
    return failures;
}

// The two-parent BF16 form writes the bytes of its own parts: the gate and up linear calls it names
// and silu_mul over them. FP32 parents, FP32 intermediate results, one rounding. The shapes are
// HYV3's shared expert (768 x 2048), its dense layer (6912 x 2048) and the GEMV form's last width
// beside the matrix route's first.
int run_pair_bits(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    const std::string label = std::string("LinearSwiGLU pair bits BF16 [") + std::to_string(n) +
                              "," + std::to_string(k) + "]";
    const Parent gate(QType::BF16, n, k, seed);
    const Parent up(QType::BF16, n, k, seed + 1);
    constexpr std::int32_t kWidths[] = {1, 8, 12, 16, 17, 33};
    constexpr std::int32_t kMaxT     = 33;

    std::vector<std::uint16_t> x_bits(static_cast<std::size_t>(k) * kMaxT);
    for (std::size_t i = 0; i < x_bits.size(); ++i) {
        const std::uint64_t mixed = qw::detail::mix64((std::uint64_t{seed} << 32) | i);
        x_bits[i] = test::f32_to_bf16(static_cast<float>(static_cast<int>(mixed & 0xffU) - 128) *
                                      (1.0F / 512.0F));
    }
    DeviceBuffer x_device(x_bits.size() * sizeof(std::uint16_t));
    x_device.copy_from_host(x_bits.data(), x_device.bytes);
    const std::size_t out_bytes = static_cast<std::size_t>(n) * kMaxT * sizeof(std::uint16_t);
    DeviceBuffer fused(out_bytes);
    DeviceBuffer parts(out_bytes);
    const std::size_t capacity = ops::linear_swiglu_pair_workspace_capacity_bytes(
        QType::BF16, QType::BF16, n, k, ops::LinearPolicy::A16Only, 1, kMaxT);

    int failures = 0;
    for (const std::int32_t t : kWidths) {
        for (const bool replay : {false, true}) {
            const std::string case_label =
                label + " T=" + std::to_string(t) + (replay ? " graph" : "");
            DeviceContext context;
            WorkspaceArena fused_ws(std::max<std::size_t>(capacity, 256));
            WorkspaceArena parts_ws(std::max<std::size_t>(capacity, 256));
            Tensor x(x_device.p, DType::BF16, {k, t});
            Tensor fused_out(fused.p, DType::BF16, {n, t});
            Tensor parts_out(parts.p, DType::BF16, {n, t});
            const auto fused_launch = [&] {
                fused_ws.reset();
                fused_ws.reset_peak();
                ops::linear_swiglu(x, gate.weight, up.weight, fused_out,
                                   ops::LinearPolicy::A16Only, fused_ws, context.stream);
            };
            const auto parts_launch = [&] {
                parts_ws.reset();
                parts_ws.reset_peak();
                auto scope = parts_ws.scope();
                Tensor g = parts_ws.alloc(DType::FP32, {n, t});
                Tensor u = parts_ws.alloc(DType::FP32, {n, t});
                ops::linear(x, gate.weight, g, ops::LinearPolicy::A16Only, parts_ws,
                            context.stream);
                ops::linear(x, up.weight, u, ops::LinearPolicy::A16Only, parts_ws,
                            context.stream);
                ops::silu_mul(g, u, parts_out, context.stream);
            };
            test::cuda_check(cudaMemset(fused.p, 0xff, out_bytes), "poison fused output");
            test::cuda_check(cudaMemset(parts.p, 0xff, out_bytes), "poison parts output");
            test::cuda_check(cudaDeviceSynchronize(), "finish setup");
            if (replay) {
                DecodeGraphDefinition fused_definition;
                DecodeGraphExecutable fused_graph;
                fused_definition.capture(context.stream, fused_launch);
                fused_graph.instantiate(fused_definition);
                fused_graph.launch(context.stream);
                DecodeGraphDefinition parts_definition;
                DecodeGraphExecutable parts_graph;
                parts_definition.capture(context.stream, parts_launch);
                parts_graph.instantiate(parts_definition);
                parts_graph.launch(context.stream);
            } else {
                fused_launch();
                parts_launch();
            }
            test::cuda_check(cudaStreamSynchronize(context.stream), "run pair bits");
            std::vector<std::uint16_t> got_fused(static_cast<std::size_t>(n) * t);
            std::vector<std::uint16_t> got_parts(got_fused.size());
            fused.copy_to_host(got_fused.data(), got_fused.size() * sizeof(std::uint16_t));
            parts.copy_to_host(got_parts.data(), got_parts.size() * sizeof(std::uint16_t));
            if (got_fused != got_parts) {
                std::size_t first = 0;
                while (first < got_fused.size() && got_fused[first] == got_parts[first]) {
                    ++first;
                }
                std::cerr << case_label
                          << ": differs from its own linear and silu_mul calls at " << first
                          << " (" << got_fused[first] << " against " << got_parts[first]
                          << ")\n";
                ++failures;
            } else if (n == 768 && k == 2048 && t == 12 && !replay) {
                std::printf("P1_BITS %s fused_vs_parts diffs=0\n", case_label.c_str());
            }
            if (fused_ws.used() != 0 || parts_ws.used() != 0 ||
                parts_ws.peak_used() > std::max<std::size_t>(capacity, 256)) {
                std::cerr << case_label << ": workspace scope mismatch (" << fused_ws.used()
                          << ", " << parts_ws.used() << ", " << parts_ws.peak_used() << " over "
                          << capacity << ")\n";
                ++failures;
            }
        }
    }
    std::cout << (failures == 0 ? "OK " : "FAIL ") << label << '\n';
    return failures;
}

} // namespace

int main() {
    if (test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        int failures = 0;
        for (const QType qtype : {QType::BF16, QType::Q4_G64_FP16, QType::Q5_G64_FP16,
                                  QType::Q6_G64_FP16, QType::Q8_G32_FP16, QType::T2_G128_FP16}) {
            failures += run_pair(qtype, qtype, 640, 5120, 701U);
        }
        // A recipe may store the two halves in different formats; and a small K.
        failures += run_pair(QType::Q4_G64_FP16, QType::Q8_G32_FP16, 384, 1536, 709U);
        failures += run_pair(QType::Q6_G64_FP16, QType::BF16, 384, 1536, 719U);
        // Q4's one-column kernel at a row count that leaves its last block part empty.
        failures += run_pair(QType::Q4_G64_FP16, QType::Q4_G64_FP16, 330, 3072, 727U);
        // Ternary rows on the integer route: one launch for both inside the small-T band, the
        // prefill tile past it at whole 128-row blocks, the A16 route past it otherwise.
        failures += run_pair(QType::T2_G128_FP16, QType::T2_G128_FP16, 640, 5120, 733U,
                             ops::LinearPolicy::AllowA8Int);
        failures += run_pair(QType::T2_G128_FP16, QType::T2_G128_FP16, 1056, 5120, 739U,
                             ops::LinearPolicy::AllowA8Int);
        // The bytes the two parts write, at HYV3's shapes.
        failures += run_pair_bits(768, 2048, 743U);
        failures += run_pair_bits(6912, 2048, 751U);
        // The shared expert's gate/up at FP64: both FP32 products and the single BF16 rounding.
        failures += run_pair(QType::BF16, QType::BF16, 768, 2048, 757U);
        // The same shape through the P1 profile key: only T=12 takes the joint row-reuse launch,
        // every other width stays on the together GEMV even while the key is forced.
        {
            const ninfer::ops::DeviceRouteForce force("bf16_fp32_rows/12/768x2048", "rows");
            failures += run_pair(QType::BF16, QType::BF16, 768, 2048, 758U);
        }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "LinearSwiGLU pair: " << error.what() << '\n';
        return 1;
    }
}
