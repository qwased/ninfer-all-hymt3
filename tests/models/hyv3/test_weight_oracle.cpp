// End-to-end projection and FFN checks for the HY-MT3 IQ2 release. The oracle reads
// the artifact's logical bindings, decodes the stored blocks on the host and evaluates
// the formulas in FP64. GPU products, activation quantizers and expert tables are never
// used to derive expected values. The vendored GGML tables supply only the IQ codebooks.
#include "artifact/reader.h"
#include "bf16_rows_probe.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/qtype.h"
#include "layer_bank_burn.h"
#include "norm_q8_probe.h"
#include "residual_rmsnorm_probe.h"
#include "router_tile_probe.h"
#include "models/hyv3/experts.h"
#include "models/hyv3/model.h"
#include "models/hyv3/moe_ops.h"
#include "models/hyv3/parameters.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/silu_mul.h"
#include "ops/common/device_route.h"
#include "ops/op_tester.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::test;
using artifact::Reader;
namespace hy          = models::hyv3;
using Values          = std::vector<double>;
using Input           = std::span<const double>;
constexpr int kHidden = 2048, kWidth = 768, kExperts = 128, kTop = 8, kVocab = 120832;
constexpr int kColumns = 9; // Distinct columns on both sides of the eight-token boundary.
constexpr int kWide    = 512;
constexpr auto kPolicy = ops::LinearPolicy::A16Only;

// The existing GGUF linear and MoE suites allow 2% and 4% respectively for the
// q8_1 input quantization of one projection and of a SwiGLU/down chain. Direct
// BF16 chains have only storage rounding and FP32 summation. Every comparison
// rejects non-finite values and caps individual errors as well as relative L2.
constexpr ReductionCriterion kGgufProjection{0.02, 0.0, 0.08};
constexpr ReductionCriterion kRoutedChain{0.04, 0.0, 0.16};
constexpr ReductionCriterion kBf16Projection{1.0 / 256, 1.0e-6, kBf16GrossRelativeFloor};
// The FP32 gate/up arrays before SwiGLU: FP32 accumulation of BF16 products, no storage round.
constexpr ReductionCriterion kFp32Projection{1.0e-5, 1.0e-6, 2.0e-5};
constexpr ReductionCriterion kBf16Chain{0.006, 1.0e-6, 0.02};
constexpr ReductionCriterion kRouter{2.0e-6, 1.0e-6, 5.0e-6};
constexpr ReductionCriterion kProbability{6.0e-6, 1.0e-7, 8.0e-6};
// The trace keeps expert counts, not per-pair weights; the probe gives every pair 1/8. At T=1 the
// eight single-pair contributions can cancel, so the exact-FP64 comparison sits just above the
// general 4% routed band while the max-relative criterion (16%) still passes. The product's own
// Experts::run on the same trace routes is compared bit for bit in verify_product_chain().
constexpr ReductionCriterion kProbeRouted{0.05, 0.0, 0.16};

// Each binding selected here consists of one whole matrix or one contiguous range,
// as with the shared gate and up in the same BF16 object. Offsets are in elements.
struct Format {
    std::string_view name;
    int elements, bytes;
};

constexpr Format kBf16{"bf16", 1, 2}, kFp32{"fp32", 1, 4};
constexpr Format kIq2{"gguf_iq2_s", 256, 82}, kIq3{"gguf_iq3_s", 256, 110};
constexpr Format kQ3{"gguf_q3_k", 256, 110}, kQ4{"gguf_q4_k", 256, 144},
                 kQ5{"gguf_q5_k", 256, 176}, kQ6{"gguf_q6_k", 256, 210},
                 kQ8{"gguf_q8_0", 32, 34};

// The stored format of one logical parameter: the release decides it, layer range by layer range.
Format format_of(const Reader& source, const std::string& name) {
    const auto& binding = source.directory().bindings.at(name);
    if (binding.parts.size() != 1) {
        throw std::runtime_error(name + ": expected one stored part in the HYV3 oracle");
    }
    const auto& object = source.directory().tensor(binding.parts.front().object);
    for (const auto& format : {kBf16, kFp32, kIq2, kIq3, kQ3, kQ4, kQ5, kQ6, kQ8}) {
        if (object.format == format.name) { return format; }
    }
    throw std::runtime_error(name + ": unsupported HYV3 stored format " +
                             std::string(object.format));
}

std::vector<std::uint8_t> read(const Reader& source, const std::string& name, Format format,
                               std::size_t begin, std::size_t elements) {
    const auto& binding = source.directory().bindings.at(name);
    const auto& part    = binding.parts.at(0);
    const auto& object  = source.directory().tensor(part.object);
    if (binding.parts.size() != 1 || object.format != format.name ||
        (part.begin + begin) % format.elements || elements % format.elements ||
        begin + elements > binding.elements) {
        throw std::runtime_error("unexpected HYV3 fixture binding or range for " + name);
    }
    const auto offset = object.offset + (part.begin + begin) / format.elements * format.bytes;
    std::vector<std::uint8_t> bytes(elements / format.elements * format.bytes);
    source.read_into(offset, std::as_writable_bytes(std::span(bytes)));
    return bytes;
}

template <typename T>
T scalar(const std::uint8_t* p) {
    T result;
    std::memcpy(&result, p, sizeof(result));
    return result;
}

double binary16(const std::uint8_t* p) {
    const auto bits    = scalar<std::uint16_t>(p);
    const int exponent = (bits >> 10) & 31, fraction = bits & 1023;
    if (exponent == 31) { throw std::runtime_error("non-finite GGUF scale"); }
    const double v =
        exponent ? std::ldexp(1024.0 + fraction, exponent - 25) : std::ldexp(double(fraction), -24);
    return (bits & 0x8000) ? -v : v;
}

// Decode one packed block according to ggml-common.h. IQ2_S has one 10-bit grid
// index per eight values, IQ3_S two 9-bit indices. Signs are independent of both.
void unpack(Format format, const std::uint8_t* p, double* out) {
    if (format.name == kQ8.name) {
        const double d = binary16(p);
        for (int i = 0; i < 32; ++i) { out[i] = d * std::bit_cast<std::int8_t>(p[2 + i]); }
    } else if (format.name == kQ6.name) {
        const double d = binary16(p + 208);
        for (int i = 0; i < 256; ++i) {
            const int half = i / 128, quarter = (i / 32) % 4, lane = i % 32;
            const int low  = (p[half * 64 + i % 64] >> (quarter / 2 * 4)) & 15;
            const int high = (p[128 + half * 32 + lane] >> (quarter * 2)) & 3;
            out[i] = d * std::bit_cast<std::int8_t>(p[192 + i / 16]) * (low + 16 * high - 32);
        }
    } else if (format.name == kQ4.name) {
        const double d = binary16(p), minimum = binary16(p + 2);
        const auto* scales = p + 4;
        for (int group = 0; group < 8; ++group) {
            const int s = group < 4 ? scales[group] & 63
                                    : (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
            const int m = group < 4 ? scales[group + 4] & 63
                                    : (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
            for (int j = 0; j < 32; ++j) {
                const int code      = (p[16 + 32 * (group / 2) + j] >> (4 * (group % 2))) & 15;
                out[group * 32 + j] = d * s * code - minimum * m;
            }
        }
    } else if (format.name == kQ3.name) {
        const double d = binary16(p + 108);
        // ggml's 12 packed 6-bit scales expand to 16 int8 entries, 32-centred at use.
        std::uint32_t aux[4] = {};
        std::memcpy(aux, p + 96, 12);
        constexpr std::uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
        const std::uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        std::int8_t scales[16];
        std::memcpy(scales, aux, 16);
        const std::uint8_t* hm = p;
        int is = 0;
        std::uint8_t m = 1;
        for (int n = 0; n < 256; n += 128) {
            const std::uint8_t* q = p + 32 + n / 128 * 32;
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const double dl = d * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    out[n + 32 * j + l] =
                        dl * (((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                }
                const double dh = d * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    out[n + 32 * j + 16 + l] =
                        dh * (((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                }
                shift += 2;
                m = std::uint8_t(m << 1);
            }
        }
    } else if (format.name == kQ5.name) {
        const double d = binary16(p), minimum = binary16(p + 2);
        const auto* scales = p + 4;
        const auto* qh       = p + 16;
        const auto* ql       = p + 48;
        const auto scale_min = [&](int j, int& sc, int& mn) {
            if (j < 4) {
                sc = scales[j] & 63;
                mn = scales[j + 4] & 63;
            } else {
                sc = (scales[j + 4] & 15) | ((scales[j - 4] >> 6) << 4);
                mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
            }
        };
        int is = 0;
        std::uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            int sc = 0, mn = 0;
            scale_min(is + 0, sc, mn);
            const double d1 = d * sc, m1 = minimum * mn;
            scale_min(is + 1, sc, mn);
            const double d2 = d * sc, m2 = minimum * mn;
            for (int l = 0; l < 32; ++l) {
                out[j + l] = d1 * ((ql[l] & 15) + ((qh[l] & u1) ? 16 : 0)) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                out[j + 32 + l] =
                    d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
            }
            ql += 32;
            is += 2;
            u1 = std::uint8_t(u1 << 2);
            u2 = std::uint8_t(u2 << 2);
        }
    } else if (format.name == kIq2.name) {
        const double d = binary16(p);
        for (int g = 0; g < 32; ++g) {
            const int code      = p[2 + g] | (((p[66 + g / 4] >> (2 * (g % 4))) & 3) << 8);
            const int scale     = (p[74 + g / 4] >> (4 * ((g / 2) % 2))) & 15;
            const double factor = d * (2 * scale + 1) / 8;
            for (int i = 0; i < 8; ++i) {
                const int level = (iq2s_grid[code] >> (8 * i)) & 255;
                out[8 * g + i]  = ((p[34 + g] >> i) & 1 ? -factor : factor) * level;
            }
        }
    } else if (format.name == kIq3.name) {
        const double d = binary16(p);
        for (int g = 0; g < 64; ++g) {
            const int code      = p[2 + g] | (((p[66 + g / 8] >> (g % 8)) & 1) << 8);
            const int scale     = (p[106 + g / 16] >> (4 * ((g / 8) % 2))) & 15;
            const double factor = d * (2 * scale + 1);
            for (int i = 0; i < 4; ++i) {
                const int level = (iq3s_grid[code] >> (8 * i)) & 255;
                const int bit   = 4 * (g % 2) + i;
                out[4 * g + i]  = ((p[74 + g / 2] >> bit) & 1 ? -factor : factor) * level;
            }
        }
    } else {
        throw std::runtime_error("unknown packed format in HYV3 oracle");
    }
}

// Stream weight rows to keep CPU memory bounded even for the 120832-row head.
Values project(const Reader& source, const std::string& name, Format format, int n, int k, Input x,
               int first_row = 0) {
    if (x.empty() || x.size() % k) { throw std::runtime_error("wrong HYV3 oracle input size"); }
    const int columns = static_cast<int>(x.size() / k);
    Values y(std::size_t(n) * columns), row(k);
    const auto stride  = k / format.elements * format.bytes;
    constexpr int tile = 1024;
    for (int start = 0; start < n; start += tile) {
        const int count = std::min(tile, n - start);
        const auto bytes =
            read(source, name, format, std::size_t(first_row + start) * k, std::size_t(count) * k);
        for (int r = 0; r < count; ++r) {
            const auto* p = bytes.data() + r * stride;
            if (format.name == kBf16.name) {
                for (int i = 0; i < k; ++i) {
                    row[i] = bf16_to_f32(scalar<std::uint16_t>(p + i * 2));
                }
            } else if (format.name == kFp32.name) {
                for (int i = 0; i < k; ++i) { row[i] = scalar<float>(p + i * 4); }
            } else {
                for (int i = 0; i < k; i += format.elements, p += format.bytes) {
                    unpack(format, p, row.data() + i);
                }
            }
            for (int c = 0; c < columns; ++c) {
                y[c * n + start + r] =
                    std::inner_product(row.begin(), row.end(), x.begin() + c * k, 0.0);
            }
        }
    }
    return y;
}

// Nine exact BF16 inputs ensure the reference does not depend on a production output.
// Repeating them at large T exercises multiple tiles per expert while bounding host work.
Values inputs(int width) {
    std::mt19937 generator(3407);
    Values x(kColumns * width);
    for (auto& v : x) { v = (static_cast<int>(generator() % 255) - 127) / 128.0; }
    return x;
}

template <typename T>
std::vector<T> repeat(const std::vector<T>& x, int width, int tokens) {
    std::vector<T> values(std::size_t(width) * tokens);
    for (std::size_t i = 0; i < values.size(); ++i) { values[i] = x[i % x.size()]; }
    return values;
}

DeviceBuffer activation(Input x) {
    std::vector<std::uint16_t> bits(x.size());
    std::transform(x.begin(), x.end(), bits.begin(),
                   [](double value) { return f32_to_bf16(static_cast<float>(value)); });
    return to_device(bits);
}

void swiglu(Values& gate, Input up) {
    for (std::size_t i = 0; i < gate.size(); ++i) {
        gate[i] = gate[i] * up[i] / (1.0 + std::exp(-gate[i]));
    }
}

struct Ffn {
    Values gate, up, middle, output;
};

Ffn dense_ref(const Reader& source, const std::string& prefix, int width, Input x) {
    const auto gate = project(source, prefix + "gate", format_of(source, prefix + "gate"), width,
                              kHidden, x);
    const auto up   = project(source, prefix + "up", format_of(source, prefix + "up"), width,
                              kHidden, x);
    auto middle = gate;
    swiglu(middle, up);
    auto y = project(source, prefix + "down", format_of(source, prefix + "down"), kHidden, width,
                     middle);
    return {std::move(gate), std::move(up), std::move(middle), std::move(y)};
}

struct Routed {
    Values scores, weights;
    std::vector<int> ids;
    Values output;
};

Routed routed_ref(const Reader& source, const std::string& prefix, Input x) {
    Routed ref;
    ref.scores      = project(source, prefix + "router", kFp32, kExperts, kHidden, x);
    const auto bias = read(source, prefix + "router_bias", kFp32, 0, kExperts);
    const auto gate_up_format = format_of(source, prefix + "gate_up");
    const auto down_format    = format_of(source, prefix + "down");
    ref.output.resize(kColumns * kHidden);
    for (int t = 0; t < kColumns; ++t) {
        std::array<double, kExperts> probability, corrected;
        std::array<int, kExperts> order;
        std::iota(order.begin(), order.end(), 0);
        for (int e = 0; e < kExperts; ++e) {
            probability[e] = 1.0 / (1.0 + std::exp(-ref.scores[t * kExperts + e]));
            corrected[e]   = probability[e] + scalar<float>(bias.data() + e * 4);
        }
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return corrected[a] > corrected[b]; });
        double sum = 0;
        for (int j = 0; j < kTop; ++j) { sum += probability[order[j]]; }
        for (int j = 0; j < kTop; ++j) {
            const int e = order[j];
            ref.ids.push_back(e);
            const double weight = 2.826 * probability[e] / sum;
            ref.weights.push_back(weight);
            const auto gu = project(source, prefix + "gate_up", gate_up_format, 2 * kWidth, kHidden,
                                    x.subspan(t * kHidden, kHidden), e * 2 * kWidth);
            Values middle(gu.begin(), gu.begin() + kWidth);
            swiglu(middle, Input(gu).subspan(kWidth));
            const auto y =
                project(source, prefix + "down", down_format, kHidden, kWidth, middle, e * kHidden);
            for (int d = 0; d < kHidden; ++d) { ref.output[t * kHidden + d] += weight * y[d]; }
        }
    }
    return ref;
}

std::size_t projection_bytes(const Weight& w, int count) {
    return ops::linear_workspace_capacity_bytes(w.qtype, w.n, w.k, kPolicy, 1, count);
}

std::int64_t ulp_key(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    return (bits & 0x80000000u) ? std::int64_t(0x80000000u) - std::int64_t(bits)
                                : std::int64_t(bits) + std::int64_t(0x80000000u);
}

// Supplementary P1 report: FP32 arrays against the FP64 oracle, including the elementwise
// maximum relative error, the float ULP distance and where the largest absolute error lives.
void print_p1_stats(std::string_view label, const std::vector<double>& got,
                    const std::vector<double>& ref) {
    double squares = 0.0, reference_squares = 0.0, maximum_abs = 0.0, maximum_rel = 0.0;
    std::int64_t maximum_ulp = 0;
    std::size_t maximum_index = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double difference = double(got[i]) - ref[i];
        squares += difference * difference;
        reference_squares += ref[i] * ref[i];
        const double absolute = std::fabs(difference);
        const double relative = absolute / std::max(std::fabs(ref[i]), 1.0e-30);
        if (absolute > maximum_abs) {
            maximum_abs    = absolute;
            maximum_index  = i;
        }
        maximum_rel = std::max(maximum_rel, relative);
        maximum_ulp = std::max(maximum_ulp, std::llabs(ulp_key(got[i]) - ulp_key(float(ref[i]))));
    }
    const double rel_l2 = std::sqrt(squares / std::max(reference_squares, 1.0e-30));
    std::printf("P1_STATS %.*s count=%zu rel_l2=%.17g max_abs=%.17g max_rel=%.17g max_ulp=%lld "
                "max_index=%zu actual=%.9g reference=%.17g\n",
                static_cast<int>(label.size()), label.data(), got.size(), rel_l2, maximum_abs,
                maximum_rel, static_cast<long long>(maximum_ulp), maximum_index, got[maximum_index],
                ref[maximum_index]);
}

std::size_t ffn_bytes(const hy::DenseParameters& d, int count) {
    return std::max({std::size_t(256), projection_bytes(d.down, count),
                     ops::linear_swiglu_pair_workspace_capacity_bytes(
                         d.gate.qtype, d.up.qtype, d.gate.n, d.gate.k, kPolicy, 1, count)});
}

// The block-zero MLP stores BF16. The always-on shared MLP supplies an FP32
// result to the routed sum. Both consume a BF16 SwiGLU intermediate.
int check_ffn(DeviceContext& device, const std::string& label, const hy::DenseParameters& dense,
              const Tensor& x, const Ffn& ref, Tensor& output, DeviceArena& workspace) {
    // Exercise the P1 row-reuse entries this test reports on: only the exact T=12 shapes take them.
    struct RestoreProfile {
        std::shared_ptr<const ops::DeviceRouteProfile> saved =
            ops::installed_device_route_profile();
        ~RestoreProfile() { ops::install_device_route_profile(saved); }
    } restore;
    {
        auto table = std::make_shared<ops::DeviceRouteProfile>();
        table->routes["bf16_fp32_rows/12/2048x768"] = {{12, "rows"}};
        table->routes["bf16_fp32_rows/12/768x2048"] = {{12, "rows"}};
        table->routes["bf16_fp32_rows/12/6912x2048"] = {{12, "rows"}};
        table->routes["bf16_bf16_rows/12/2048x6912"] = {{12, "rows"}};
        ops::install_device_route_profile(table);
    }
    const int width = dense.gate.n, tokens = x.ne[1];
    DeviceBuffer tmp(std::size_t(width) * tokens * 2);
    DeviceBuffer tmp_parts(std::size_t(width) * tokens * 2);
    DeviceBuffer gate_buf(std::size_t(width) * tokens * 4);
    DeviceBuffer up_buf(std::size_t(width) * tokens * 4);
    Tensor middle(tmp.p, DType::BF16, {width, tokens});
    Tensor middle_parts(tmp_parts.p, DType::BF16, {width, tokens});
    Tensor gate(gate_buf.p, DType::FP32, {width, tokens});
    Tensor up(up_buf.p, DType::FP32, {width, tokens});
    ops::linear_swiglu(x, dense.gate, dense.up, middle, kPolicy, workspace, device.stream);
    ops::linear(x, dense.gate, gate, kPolicy, workspace, device.stream);
    ops::linear(x, dense.up, up, kPolicy, workspace, device.stream);
    ops::silu_mul(gate, up, middle_parts, device.stream);
    ops::linear(middle, dense.down, output, kPolicy, workspace, device.stream);
    device.synchronize();
    const auto actual = output.dtype == DType::FP32
                            ? from_device<float>(output.data, output.numel())
                            : std::vector<float>{};
    auto y            = output.dtype == DType::FP32 ? Values(actual.begin(), actual.end())
                                                    : from_device_bf16(output.data, output.numel());
    int failures      = 0;
    // A GGUF projection quantises its activation to ggml's q8_1; a BF16 weight does not. The
    // criteria follow the stored formats: the oracle reference itself is the exact arithmetic.
    const bool gguf_gate = is_gguf(dense.gate.qtype), gguf_down = is_gguf(dense.down.qtype);
    const auto projection_criterion = gguf_gate ? kGgufProjection : kFp32Projection;
    const auto chain_criterion      = gguf_gate ? kRoutedChain : kBf16Chain;
    const auto down_criterion       = gguf_down ? kRoutedChain : kBf16Chain;
    // Both FP32 projections before SwiGLU, then the one BF16 rounding of the product.
    failures += verify_reduction(label + " gate FP32",
                                 from_device_f32(gate_buf, std::size_t(width) * tokens),
                                 repeat(ref.gate, width, tokens), projection_criterion);
    failures += verify_reduction(label + " up FP32",
                                 from_device_f32(up_buf, std::size_t(width) * tokens),
                                 repeat(ref.up, width, tokens), projection_criterion);
    failures += verify_reduction(label + " SwiGLU", from_device_bf16(tmp, middle.numel()),
                                 repeat(ref.middle, width, tokens), chain_criterion);
    failures += verify_reduction(label + " SwiGLU parts",
                                 from_device_bf16(tmp_parts, middle_parts.numel()),
                                 repeat(ref.middle, width, tokens), chain_criterion);
    if (width == 768 && tokens == 12) {
        print_p1_stats(label + " gate FP32", from_device_f32(gate_buf, std::size_t(width) * tokens),
                       repeat(ref.gate, width, tokens));
        print_p1_stats(label + " up FP32", from_device_f32(up_buf, std::size_t(width) * tokens),
                       repeat(ref.up, width, tokens));
        print_p1_stats(label + " middle BF16", from_device_bf16(tmp, middle.numel()),
                       repeat(ref.middle, width, tokens));
        print_p1_stats(label + " down BF16", y, repeat(ref.output, kHidden, tokens));
    }
    if (from_device<std::uint8_t>(tmp, middle.numel() * 2) !=
        from_device<std::uint8_t>(tmp_parts, middle_parts.numel() * 2)) {
        if (gguf_gate) {
            // A GGUF pair's fused kernel may keep a different reduction tree than two standalone
            // products; require the same numbers, not the same bytes.
            failures += verify_reduction(
                label + " SwiGLU fused vs parts", from_device_bf16(tmp, middle.numel()),
                from_device_bf16(tmp_parts, middle_parts.numel()), kGgufProjection);
        } else {
            std::cerr << label << " SwiGLU: the fused pair and the two parts differ\n";
            ++failures;
        }
    }
    failures +=
        verify_reduction(label + " down", y, repeat(ref.output, kHidden, tokens), down_criterion);
    return failures;
}

int check_dense(const Reader& source, const hy::Parameters& p, DeviceContext& device,
                const Values& x) {
    const auto& dense = p.blocks.at(0).dense.value();
    const auto ref    = dense_ref(source, "text/layers/0/mlp/", 6912, x);
    DeviceArena workspace(ffn_bytes(dense, kWide));
    int failures = 0;
    for (int n : {1, 8, 9, 12, 16, 17, kWide}) {
        auto input = activation(repeat(x, kHidden, n));
        DeviceBuffer output(kHidden * n * 2);
        Tensor hidden(input.p, DType::BF16, {kHidden, n}),
            result(output.p, DType::BF16, {kHidden, n});
        failures += check_ffn(device, "HYV3 dense T=" + std::to_string(n), dense, hidden, ref,
                              result, workspace);
    }
    return failures;
}

int check_moe(const Reader& source, const hy::Parameters& p, DeviceContext& device,
              hy::Experts& experts, int layer, const Values& x) {
    const auto& m     = p.blocks.at(layer).moe.value();
    const auto prefix = "text/layers/" + std::to_string(layer) + "/moe/";
    const auto ref    = routed_ref(source, prefix, x);
    const auto shared = dense_ref(source, prefix + "shared_", kWidth, x);
    auto whole        = ref.output;
    for (std::size_t i = 0; i < whole.size(); ++i) { whole[i] += shared.output[i] + x[i]; }
    DeviceArena workspace(
        std::max(ffn_bytes(m.shared, kWide), hy::Experts::workspace_bytes(kWide)));
    int failures = 0;
    for (const int n : {1, 2, 3, 7, 8, 9, 12, 16, 17, 32, kWide}) {
        const auto label = "HYV3 layer " + std::to_string(layer) + " T=" + std::to_string(n);
        auto input       = activation(repeat(x, kHidden, n));
        DeviceBuffer scores(kExperts * n * 4), ids(kTop * n * 4), weights(kTop * n * 4);
        DeviceBuffer routing(ops::gguf::moe_routing_bytes(kExperts, kTop * n));
        DeviceBuffer branch(kHidden * n * 4), output(kHidden * n * 2);
        Tensor hidden(input.p, DType::BF16, {kHidden, n}),
            logits(scores.p, DType::FP32, {kExperts, n});
        Tensor chosen(ids.p, DType::I32, {kTop, n}), scales(weights.p, DType::FP32, {kTop, n});
        Tensor side(branch.p, DType::FP32, {kHidden, n}),
            result(output.p, DType::BF16, {kHidden, n});
        hy::router_logits(hidden, m.router, logits, device.stream);
        const bool routes_sorted = hy::route_moe(logits, m.bias, kTop,
                                                 p.config.router_scaling_factor, chosen, scales,
                                                 routing.p, device.stream);
        device.synchronize();
        failures += verify_reduction(label + " router", from_device_f32(scores, kExperts * n),
                                     repeat(ref.scores, kExperts, n), kRouter);
        const auto expected_ids = repeat(ref.ids, kTop, n);
        const auto actual_ids   = from_device_i32(ids, kTop * n);
        if (actual_ids != expected_ids) {
            const auto index =
                std::mismatch(actual_ids.begin(), actual_ids.end(), expected_ids.begin()).first -
                actual_ids.begin();
            throw std::runtime_error(label + " expert ID at pair " + std::to_string(index) +
                                     " was " + std::to_string(actual_ids[index]) + ", expected " +
                                     std::to_string(expected_ids[index]));
        }
        failures += verify_reduction(label + " routing weights", from_device_f32(weights, kTop * n),
                                     repeat(ref.weights, kTop, n), kProbability);
        // Isolate the routed path so a large residual or shared branch cannot hide a bad expert.
        cuda_check(cudaMemsetAsync(side.data, 0, branch.bytes, device.stream), "zero shared");
        cuda_check(cudaMemsetAsync(result.data, 0, output.bytes, device.stream), "zero residual");
        experts.run(layer, hidden, chosen, scales, side, result, routing.p, routes_sorted,
                    workspace);
        device.synchronize();
        experts.check();
        failures += verify_reduction(label + " routed", from_device_bf16(output, kHidden * n),
                                     repeat(ref.output, kHidden, n), kRoutedChain);
        failures += check_ffn(device, label + " shared", m.shared, hidden, shared, side, workspace);
        cuda_check(cudaMemcpyAsync(result.data, hidden.data, output.bytes, cudaMemcpyDeviceToDevice,
                                   device.stream),
                   "set residual");
        experts.run(layer, hidden, chosen, scales, side, result, routing.p, routes_sorted,
                    workspace);
        device.synchronize();
        experts.check();
        failures += verify_reduction(label + " sum", from_device_bf16(output, kHidden * n),
                                     repeat(whole, kHidden, n), kRoutedChain);
    }
    return failures;
}

int check_projections(const Reader& source, const hy::Parameters& p, DeviceContext& device,
                      const Values& x, int layer) {
    const auto& b            = p.blocks.at(layer);
    const std::string prefix = "text/layers/" + std::to_string(layer) + "/attention/";
    const auto query         = project(source, prefix + "query", format_of(source, prefix + "query"),
                               4096, kHidden, x);
    const auto key           = project(source, prefix + "key", format_of(source, prefix + "key"), 512,
                               kHidden, x);
    const auto value         = project(source, prefix + "value", format_of(source, prefix + "value"),
                               512, kHidden, x);
    const auto a             = inputs(4096);
    auto sum = project(source, prefix + "output", format_of(source, prefix + "output"), kHidden, 4096,
                       a);
    for (std::size_t i = 0; i < sum.size(); ++i) { sum[i] += x[i]; }
    DeviceArena workspace(
        std::max({projection_bytes(b.query, kWide), projection_bytes(b.key, kWide),
                  projection_bytes(b.value, kWide),
                  ops::linear_add_workspace_capacity_bytes(b.output.qtype, b.output.n, b.output.k,
                                                           kPolicy, 1, kWide)}));
    int failures = 0;
    for (const int n : {1, 7, 8, 9, 32, kWide}) {
        const auto label = "HYV3 attention T=" + std::to_string(n);
        auto input = activation(repeat(x, kHidden, n)), attention = activation(repeat(a, 4096, n));
        DeviceBuffer q(4096 * n * 2), k(512 * n * 2), v(512 * n * 2);
        Tensor hidden(input.p, DType::BF16, {kHidden, n}),
            feats(attention.p, DType::BF16, {4096, n});
        Tensor qt(q.p, DType::BF16, {4096, n}), kt(k.p, DType::BF16, {512, n}),
            vt(v.p, DType::BF16, {512, n});
        const std::array<ops::LinearInto, 3> projections{
            {{&b.query, &qt}, {&b.key, &kt}, {&b.value, &vt}}};
        ops::linear_together(hidden, projections, workspace, device.stream);
        ops::linear_add(feats, b.output, hidden, kPolicy, workspace, device.stream);
        device.synchronize();
        failures += verify_reduction(label + " Q", from_device_bf16(q, 4096 * n),
                                     repeat(query, 4096, n), kGgufProjection);
        failures += verify_reduction(label + " K", from_device_bf16(k, 512 * n),
                                     repeat(key, 512, n), kGgufProjection);
        failures += verify_reduction(label + " V", from_device_bf16(v, 512 * n),
                                     repeat(value, 512, n), kGgufProjection);
        failures += verify_reduction(label + " O residual", from_device_bf16(input, kHidden * n),
                                     repeat(sum, kHidden, n), kGgufProjection);
    }
    return failures;
}

int check_embedding(const Reader& source, const hy::Parameters& p, DeviceContext& device) {
    const std::vector<int> tokens{120000, 0, 42, 120025, 120817, 42};
    const int n    = static_cast<int>(tokens.size());
    const auto fmt = format_of(source, "text/token_embedding");
    auto ids       = to_device_i32(tokens);
    DeviceBuffer out(kHidden * n * 2);
    Tensor indices(ids.p, DType::I32, {n}), hidden(out.p, DType::BF16, {kHidden, n});
    ops::embedding(indices, p.token_embedding, hidden, device.stream);
    device.synchronize();
    const auto actual = from_device<std::uint8_t>(out, out.bytes);
    const auto values = from_device_bf16(out, kHidden * n);
    int failures      = 0;
    for (int t = 0; t < n; ++t) {
        const auto stored = read(source, "text/token_embedding", fmt, tokens[t] * kHidden, kHidden);
        if (fmt.name == kBf16.name) {
            if (!std::equal(stored.begin(), stored.end(), actual.begin() + t * kHidden * 2)) {
                std::cerr << "HYV3 embedding mismatch for token " << tokens[t] << '\n';
                ++failures;
            }
            continue;
        }
        Values row(kHidden);
        if (fmt.name == kFp32.name) {
            for (int i = 0; i < kHidden; ++i) { row[i] = scalar<float>(stored.data() + 4 * i); }
        } else {
            const auto* p = stored.data();
            for (int i = 0; i < kHidden; i += fmt.elements, p += fmt.bytes) {
                unpack(fmt, p, row.data() + i);
            }
        }
        // The GGUF gather casts its exact dequantized FP32 words to BF16. The oracle decodes in
        // FP64; allow the storage rounding and the last FP32 step, not a wrong value.
        for (int i = 0; i < kHidden; ++i) {
            const double want = row[i], got = values[std::size_t(t) * kHidden + i];
            if (std::fabs(got - want) > 2.0 / 128 * std::max(std::fabs(want), 1.0e-6)) {
                std::cerr << "HYV3 embedding mismatch for token " << tokens[t] << " column " << i
                          << ": " << got << " against " << want << '\n';
                ++failures;
                break;
            }
        }
    }
    return failures;
}

int check_head(const Reader& source, const hy::Parameters& p, DeviceContext& device,
               const Values& x) {
    const auto gain = read(source, "text/final_norm", kFp32, 0, kHidden);
    Values norm(x.size());
    for (int t = 0; t < kColumns; ++t) {
        const auto begin     = x.begin() + t * kHidden;
        const double squares = std::inner_product(begin, begin + kHidden, begin, 0.0);
        const double inverse = 1.0 / std::sqrt(squares / kHidden + 1.0e-5);
        for (int i = 0; i < kHidden; ++i) {
            norm[t * kHidden + i] =
                x[t * kHidden + i] * inverse * scalar<float>(gain.data() + 4 * i);
        }
    }
    const auto logits = project(source, "text/output_head", format_of(source, "text/output_head"),
                                kVocab, kHidden, norm);
    const bool gguf_head = is_gguf(p.output_head.qtype);
    const auto head_criterion = gguf_head ? kGgufProjection : kBf16Chain;
    constexpr int max_sequences = 64;
    DeviceArena workspace(
        std::max(std::size_t(256), projection_bytes(p.output_head, max_sequences)));
    int failures = 0;
    for (const int n : {1, 8, kColumns, 16, 17, max_sequences}) {
        const auto label = "HYV3 T=" + std::to_string(n);
        auto input       = activation(repeat(x, kHidden, n));
        DeviceBuffer normalized(kHidden * n * 2), output(kVocab * n * sizeof(float));
        Tensor hidden(input.p, DType::BF16, {kHidden, n}),
            final(normalized.p, DType::BF16, {kHidden, n}), y(output.p, DType::FP32, {kVocab, n});
        ops::rmsnorm(hidden, p.final_norm, p.config.rms_norm_eps, false, final, device.stream);
        ops::linear(final, p.output_head, y, kPolicy, workspace, device.stream);
        device.synchronize();
        failures +=
            verify_reduction(label + " final norm", from_device_bf16(normalized, kHidden * n),
                             repeat(norm, kHidden, n), kBf16Projection);
        failures += verify_reduction(label + " logits", from_device_f32(output, kVocab * n),
                                     repeat(logits, kVocab, n), head_criterion);
    }
    return failures;
}

// ---------------------------------------------------------------------------
// Temporary layer-bank probe (2026-12-29). Enabled only by NINFER_HYV3_LAYER_BANK_PROBE;
// it exercises the shared expert beside the router/routed chain on the real artifact and
// leaves every product path untouched.
// ---------------------------------------------------------------------------

struct TraceRecord {
    std::uint32_t layer = 0, tokens = 0, pairs = 0, sequence = 0;
    std::int32_t active_count = 0;
    std::array<std::int32_t, 129> bounds{};
    std::array<std::int32_t, 128> active{};
};

template <class T>
T trace_scalar(const std::uint8_t* p) {
    T value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

std::vector<TraceRecord> load_route_trace(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open HYV3 route trace " + path); }
    in.seekg(0, std::ios::end);
    const auto bytes = static_cast<std::size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    constexpr std::size_t record_bytes = 4 * 4 + 4 + 129 * 4 + 128 * 4 + 2 * 4;
    if (bytes % record_bytes != 0) { throw std::runtime_error("HYV3 route trace is not whole records"); }
    std::vector<TraceRecord> records(bytes / record_bytes);
    std::array<std::uint8_t, record_bytes> raw{};
    for (auto& record : records) {
        in.read(reinterpret_cast<char*>(raw.data()), raw.size());
        if (!in) { throw std::runtime_error("HYV3 route trace ended early"); }
        record.layer        = trace_scalar<std::uint32_t>(raw.data() + 0);
        record.tokens       = trace_scalar<std::uint32_t>(raw.data() + 4);
        record.pairs        = trace_scalar<std::uint32_t>(raw.data() + 8);
        record.sequence     = trace_scalar<std::uint32_t>(raw.data() + 12);
        record.active_count = trace_scalar<std::int32_t>(raw.data() + 16);
        std::memcpy(record.bounds.data(), raw.data() + 20, 129 * 4);
        std::memcpy(record.active.data(), raw.data() + 20 + 129 * 4, 128 * 4);
    }
    return records;
}

const TraceRecord* select_trace_record(const std::vector<TraceRecord>& records, int layer,
                                       int tokens) {
    std::vector<const TraceRecord*> candidates;
    for (const auto& record : records) {
        if (record.layer == static_cast<std::uint32_t>(layer) &&
            record.tokens == static_cast<std::uint32_t>(tokens)) {
            if (record.pairs != std::uint32_t(tokens * kTop) || record.active_count < 0 ||
                record.active_count > kExperts || record.bounds[128] != record.pairs) {
                throw std::runtime_error("HYV3 route trace record is inconsistent");
            }
            candidates.push_back(&record);
        }
    }
    if (candidates.empty()) { return nullptr; }
    std::sort(candidates.begin(), candidates.end(), [](const TraceRecord* a, const TraceRecord* b) {
        return a->active_count < b->active_count;
    });
    return candidates[candidates.size() / 2];
}

// The trace stores each expert's pair count but not which pair slot belongs to which token.
// Rebuild a valid top-8 assignment: exact expert counts, no expert twice in a token where the
// remaining counts allow it, ties to the lower id. The per-pair weights are absent from the
// trace, so every pair carries 1/8.
std::vector<std::int32_t> trace_ids(const TraceRecord& record) {
    std::vector<std::int32_t> ids(record.pairs, -1);
    std::vector<int> remaining(kExperts, 0);
    for (int j = 0; j < record.active_count; ++j) {
        const int e = record.active[j];
        if (e < 0 || e >= kExperts) { throw std::runtime_error("HYV3 route trace has a bad expert"); }
        remaining[e] += record.bounds[e + 1] - record.bounds[e];
    }
    std::int64_t total = 0;
    for (int e = 0; e < kExperts; ++e) { total += remaining[e]; }
    if (total != record.pairs) { throw std::runtime_error("HYV3 route trace counts do not sum"); }
    for (int t = 0; t < int(record.tokens); ++t) {
        std::vector<char> used(kExperts, 0);
        for (int slot = 0; slot < kTop; ++slot) {
            int best = -1;
            for (int e = 0; e < kExperts; ++e) {
                if (remaining[e] > 0 && !used[e] && (best < 0 || remaining[e] > remaining[best])) {
                    best = e;
                }
            }
            if (best < 0) {
                for (int e = 0; e < kExperts; ++e) {
                    if (remaining[e] > 0 && (best < 0 || remaining[e] > remaining[best])) { best = e; }
                }
            }
            if (best < 0) { throw std::runtime_error("HYV3 route trace pair assignment failed"); }
            ids[t * kTop + slot] = best;
            --remaining[best];
            used[best] = 1;
        }
    }
    return ids;
}

Values probe_columns(int variant, double scale, int shift) {
    const auto base = inputs(kHidden);
    Values out(base.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double value = base[(i + std::size_t(shift)) % base.size()];
        out[i] = (variant ? -value : value) * scale;
    }
    return out;
}

std::vector<std::uint16_t> bf16_bits(const Values& columns, int width, int tokens) {
    std::vector<std::uint16_t> bits(std::size_t(width) * tokens);
    for (std::size_t i = 0; i < bits.size(); ++i) {
        bits[i] = f32_to_bf16(static_cast<float>(columns[i % columns.size()]));
    }
    return bits;
}

Values values_from_bits(const std::vector<std::uint16_t>& bits) {
    Values values(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) { values[i] = bf16_to_f32(bits[i]); }
    return values;
}

std::vector<double> f32_doubles(const void* data, std::size_t count) {
    const auto values = from_device<float>(data, count);
    return std::vector<double>(values.begin(), values.end());
}

std::vector<int> i32_host(const void* data, std::size_t count) {
    return from_device<int>(data, count);
}

std::int64_t probe_row_bytes(QType type, int k) {
    const auto block = gguf_block_shape(type);
    if (!block.elements || k % block.elements) {
        throw std::runtime_error("HYV3 expert row is not a whole GGML block");
    }
    return std::int64_t(k / block.elements) * block.bytes;
}

struct ProbeTables {
    ops::gguf::GgmlType gate_up_type{}, down_type{};
    std::int64_t gate_up_row_bytes = 0, down_row_bytes = 0;
    ops::gguf::MoeTable gate, up, gate_up, down;
    DeviceBuffer pointers;

    explicit ProbeTables(const hy::ResidentExpertParameters& resident) {
        gate_up_type = ops::detail::gguf_type(resident.gate_up.qtype);
        down_type    = ops::detail::gguf_type(resident.down.qtype);
        if (resident.gate_up.n != kExperts * 2 * kWidth || resident.gate_up.k != kHidden ||
            resident.down.n != kExperts * kHidden || resident.down.k != kWidth) {
            throw std::runtime_error("HYV3 probe resident expert geometry mismatch");
        }
        gate_up_row_bytes = probe_row_bytes(resident.gate_up.qtype, kHidden);
        down_row_bytes    = probe_row_bytes(resident.down.qtype, kWidth);
        const auto* gu    = static_cast<const std::byte*>(resident.gate_up.qdata);
        const auto* dn    = static_cast<const std::byte*>(resident.down.qdata);
        if (reinterpret_cast<std::uintptr_t>(gu) % 16 ||
            reinterpret_cast<std::uintptr_t>(dn) % 16) {
            throw std::runtime_error("HYV3 probe resident expert is not 16-byte aligned");
        }
        std::vector<const void*> host(3 * kExperts);
        for (int e = 0; e < kExperts; ++e) {
            host[e]                    = gu + e * (2 * kWidth * gate_up_row_bytes);
            host[kExperts + e]         = gu + (2 * e + 1) * kWidth * gate_up_row_bytes;
            host[2 * kExperts + e]     = dn + e * kHidden * down_row_bytes;
        }
        pointers = DeviceBuffer(host.size() * sizeof(void*));
        pointers.copy_from_host(host.data(), pointers.bytes);
        const auto* table = static_cast<const void* const*>(pointers.p);
        gate     = {table, gate_up_row_bytes, kWidth, kHidden, true};
        up       = {table + kExperts, gate_up_row_bytes, kWidth, kHidden, true};
        gate_up  = {table, gate_up_row_bytes, 2 * kWidth, kHidden, true};
        down     = {table + 2 * kExperts, down_row_bytes, kHidden, kWidth, true};
    }
};

struct RoutedPointers {
    unsigned long long* fixed = nullptr;
    __nv_bfloat16* middle     = nullptr;
};

struct TimingStats {
    double median = 0, minimum = 0, p90 = 0, maximum = 0;
};

TimingStats timing_stats(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto at = [&](double q) {
        const auto position = q * (values.size() - 1);
        const auto lo       = std::size_t(position);
        const auto hi       = std::min(values.size() - 1, lo + 1);
        return values[lo] + (values[hi] - values[lo]) * (position - double(lo));
    };
    return {at(0.5), values.front(), at(0.9), values.back()};
}

void probe_debug(const char* text) {
    if (std::getenv("NINFER_HYV3_PROBE_DEBUG")) {
        std::fprintf(stderr, "PROBE_DBG %s\n", text);
        std::fflush(stderr);
    }
}

enum class ProbeMode { Serial, Parallel, SharedOnly, RoutedOnly };

class LayerBankCase {
public:
    LayerBankCase(const Reader& source, const hy::Parameters& params, DeviceContext& device,
                  hy::Experts& experts, int layer, int tokens, int max_tokens,
                  std::vector<std::int32_t> ids, std::string label)
        : source_(source), params_(params), device_(device), experts_(experts), layer_(layer),
          tokens_(tokens), max_tokens_(max_tokens), moe_(params.blocks.at(layer).moe.value()),
          tables_(moe_.resident.value()), label_(std::move(label)), ids_host_(std::move(ids)),
          shared_ws_(ffn_bytes(moe_.shared, max_tokens)),
          routed_ws_(hy::Experts::workspace_bytes(max_tokens)),
          serial_ws_(std::max(ffn_bytes(moe_.shared, max_tokens),
                              hy::Experts::workspace_bytes(max_tokens))) {
        if (int(ids_host_.size()) != tokens_ * kTop) {
            throw std::runtime_error("HYV3 probe route size mismatch");
        }
        const int pairs = tokens_ * kTop;
        std::array<char, kExperts> seen{};
        for (int id : ids_host_) {
            if (id >= 0 && id < kExperts) { seen[id] = 1; }
        }
        active_count_ = 0;
        for (char value : seen) { active_count_ += value != 0; }
        trace_ids_      = to_device_i32(ids_host_);
        weights_host_.assign(pairs, 1.0F / kTop);
        trace_weights_ = to_device(weights_host_);
        trace_routing_ = DeviceBuffer(ops::gguf::moe_routing_bytes(kExperts, pairs));
        (void)ops::gguf::moe_sort_routes(static_cast<const std::int32_t*>(trace_ids_.p), pairs,
                                         kExperts, trace_routing_.p, device_.stream);
        const std::size_t hidden_bytes = std::size_t(kHidden) * tokens_ * 2;
        const std::size_t float_bytes  = std::size_t(kHidden) * tokens_ * 4;
        norm_          = DeviceBuffer(hidden_bytes);
        residual_in_   = DeviceBuffer(hidden_bytes);
        residual_a_    = DeviceBuffer(hidden_bytes);
        residual_b_    = DeviceBuffer(hidden_bytes);
        product_residual_ = DeviceBuffer(hidden_bytes);
        shared_a_      = DeviceBuffer(float_bytes);
        shared_b_      = DeviceBuffer(float_bytes);
        shared_only_   = DeviceBuffer(float_bytes);
        shared_mid_a_  = DeviceBuffer(std::size_t(kWidth) * tokens_ * 2);
        shared_mid_b_  = DeviceBuffer(std::size_t(kWidth) * tokens_ * 2);
        router_logits_ = DeviceBuffer(std::size_t(kExperts) * tokens_ * 4);
        router_ids_    = DeviceBuffer(std::size_t(kTop) * tokens_ * 4);
        router_weights_ = DeviceBuffer(std::size_t(kTop) * tokens_ * 4);
        router_routing_ = DeviceBuffer(ops::gguf::moe_routing_bytes(kExperts, pairs));
        cuda_check(cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking), "probe side stream");
        cuda_check(cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming), "probe fork event");
        cuda_check(cudaEventCreateWithFlags(&join_, cudaEventDisableTiming), "probe join event");

        norm_bits_[0]     = bf16_bits(probe_columns(0, 1.0, 0), kHidden, tokens_);
        norm_bits_[1]     = bf16_bits(probe_columns(1, 1.0, 37), kHidden, tokens_);
        residual_bits_[0] = bf16_bits(probe_columns(0, 0.5, 11), kHidden, tokens_);
        residual_bits_[1] = bf16_bits(probe_columns(1, 0.5, 53), kHidden, tokens_);
        std::printf("PROBE_META %s layer=%d T=%d gate_up=%d down=%d shared_gate=%d "
                    "shared_down=%d shared_ws=%zu routed_ws=%zu serial_ws=%zu\n",
                    label_.c_str(), layer_, tokens_, int(tables_.gate_up_type),
                    int(tables_.down_type), int(moe_.shared.gate.qtype),
                    int(moe_.shared.down.qtype), shared_ws_.capacity(), routed_ws_.capacity(),
                    serial_ws_.capacity());
        norm_.copy_from_host(norm_bits_[0].data(), norm_bits_[0].size() * 2);
        residual_in_.copy_from_host(residual_bits_[0].data(), residual_bits_[0].size() * 2);
        copy_residuals(device_.stream);
        device_.synchronize();
    }

    ~LayerBankCase() {
        (void)cudaStreamSynchronize(device_.stream);
        if (side_ != nullptr) {
            (void)cudaStreamSynchronize(side_);
            (void)cudaStreamDestroy(side_);
        }
        if (fork_ != nullptr) { (void)cudaEventDestroy(fork_); }
        if (join_ != nullptr) { (void)cudaEventDestroy(join_); }
    }

    const std::string& label() const noexcept { return label_; }
    int layer() const noexcept { return layer_; }
    int tokens() const noexcept { return tokens_; }

    int run(int rounds, const DeviceBuffer& burn_src, const DeviceBuffer& burn_dst) {
        build_graphs();
        int failures = verify_outputs();
        failures += time_modes(rounds, burn_src, burn_dst);
        return failures;
    }

private:
    Tensor tensor(void* data, DType type, int rows) const { return Tensor(data, type, {rows, tokens_}); }
    Tensor norm_tensor() const { return tensor(norm_.p, DType::BF16, kHidden); }
    Tensor residual(DeviceBuffer& buffer) const { return tensor(buffer.p, DType::BF16, kHidden); }
    Tensor shared(DeviceBuffer& buffer) const { return tensor(buffer.p, DType::FP32, kHidden); }
    Tensor shared_middle(DeviceBuffer& buffer) const { return tensor(buffer.p, DType::BF16, kWidth); }

    void router_and_route(cudaStream_t stream) {
        auto logits  = tensor(router_logits_.p, DType::FP32, kExperts);
        auto ids     = tensor(router_ids_.p, DType::I32, kTop);
        auto weights = tensor(router_weights_.p, DType::FP32, kTop);
        hy::router_logits(norm_tensor(), moe_.router, logits, stream);
        (void)hy::route_moe(logits, moe_.bias, kTop, params_.config.router_scaling_factor, ids,
                            weights, router_routing_.p, stream);
    }

    void copy_residuals(cudaStream_t stream) {
        const std::size_t bytes = std::size_t(kHidden) * tokens_ * 2;
        cuda_check(cudaMemcpyAsync(residual_a_.p, residual_in_.p, bytes, cudaMemcpyDeviceToDevice,
                                   stream),
                   "probe residual A copy");
        cuda_check(cudaMemcpyAsync(residual_b_.p, residual_in_.p, bytes, cudaMemcpyDeviceToDevice,
                                   stream),
                   "probe residual B copy");
    }

    void upload_input(int variant, cudaStream_t stream, bool synchronize) {
        const std::size_t bytes = std::size_t(kHidden) * tokens_ * 2;
        cuda_check(cudaMemcpyAsync(norm_.p, norm_bits_[variant].data(), bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "probe norm upload");
        cuda_check(cudaMemcpyAsync(residual_in_.p, residual_bits_[variant].data(), bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "probe residual upload");
        copy_residuals(stream);
        if (synchronize) { cuda_check(cudaStreamSynchronize(stream), "probe input sync"); }
    }

    void shared_chain(const Tensor& x, Tensor& middle, Tensor& out, DeviceArena& workspace,
                      cudaStream_t stream) {
        ops::linear_swiglu(x, moe_.shared.gate, moe_.shared.up, middle, kPolicy, workspace, stream);
        ops::linear(middle, moe_.shared.down, out, kPolicy, workspace, stream);
    }

    RoutedPointers routed_chain(DeviceArena& workspace, cudaStream_t stream) {
        const int pairs = tokens_ * kTop;
        auto scope      = workspace.scope();
        auto* fixed = static_cast<unsigned long long*>(
            workspace.alloc_bytes(std::size_t(tokens_) * kHidden * sizeof(unsigned long long)).data);
        auto* middle = static_cast<__nv_bfloat16*>(
            workspace.alloc_bytes(std::size_t(pairs) * kWidth * sizeof(__nv_bfloat16)).data);
        void* activation =
            workspace.alloc_bytes(ops::gguf::vector_activation_bytes(kHidden, tokens_)).data;
        void* middle_activation =
            workspace.alloc_bytes(ops::gguf::vector_activation_bytes(kWidth, pairs)).data;
        const auto routing = ops::gguf::moe_sorted_routes(trace_routing_.p, pairs, kExperts);
        cuda_check(cudaMemsetAsync(fixed, 0,
                                   std::size_t(tokens_) * kHidden * sizeof(unsigned long long),
                                   stream),
                   "probe fixed zero");
        ops::gguf::quantize_vector_activation(
            static_cast<const __nv_bfloat16*>(norm_.p), kHidden, tokens_, nullptr, activation, stream);
        const int active = std::min(pairs, kExperts);
        const int chunk  = tokens_ <= 1 ? 1 : 2;
        ops::gguf::moe_vector_swiglu(tables_.gate_up_type, tables_.gate, tables_.up, routing, active,
                                     kTop, activation, tokens_, middle, chunk, stream);
        ops::gguf::quantize_vector_activation(middle, kWidth, pairs, nullptr, middle_activation,
                                              stream);
        ops::gguf::MoeOutput output;
        output.weighted = fixed;
        output.weights  = static_cast<const float*>(trace_weights_.p);
        ops::gguf::moe_vector_product(tables_.down_type, tables_.down, routing, active, 1, kTop,
                                      middle_activation, pairs, output, chunk, stream);
        return {fixed, middle};
    }

    RoutedPointers body_serial(cudaStream_t stream) {
        auto norm = norm_tensor();
        auto residual_a = residual(residual_a_);
        auto shared_a   = shared(shared_a_);
        auto shared_mid = shared_middle(shared_mid_a_);
        router_and_route(stream);
        shared_chain(norm, shared_mid, shared_a, serial_ws_, stream);
        serial_result_ = routed_chain(serial_ws_, stream);
        hy::ffn_residual(serial_result_.fixed, shared_a, residual_a, stream);
        return serial_result_;
    }

    RoutedPointers body_parallel(cudaStream_t stream) {
        auto norm = norm_tensor();
        auto residual_b = residual(residual_b_);
        auto shared_b   = shared(shared_b_);
        auto shared_mid = shared_middle(shared_mid_b_);
        cuda_check(cudaEventRecord(fork_, stream), "probe fork record");
        cuda_check(cudaStreamWaitEvent(side_, fork_, 0), "probe fork wait");
        shared_chain(norm, shared_mid, shared_b, shared_ws_, side_);
        cuda_check(cudaEventRecord(join_, side_), "probe join record");
        router_and_route(stream);
        parallel_result_ = routed_chain(routed_ws_, stream);
        cuda_check(cudaStreamWaitEvent(stream, join_, 0), "probe join wait");
        hy::ffn_residual(parallel_result_.fixed, shared_b, residual_b, stream);
        return parallel_result_;
    }

    void body_shared(cudaStream_t stream) {
        auto norm = norm_tensor();
        auto out  = shared(shared_only_);
        auto mid  = shared_middle(shared_mid_b_);
        shared_chain(norm, mid, out, shared_ws_, stream);
    }

    RoutedPointers body_routed(cudaStream_t stream) {
        router_and_route(stream);
        routed_only_result_ = routed_chain(routed_ws_, stream);
        return routed_only_result_;
    }

    RoutedPointers run_eager(ProbeMode mode) {
        switch (mode) {
        case ProbeMode::Serial: return body_serial(device_.stream);
        case ProbeMode::Parallel: return body_parallel(device_.stream);
        case ProbeMode::SharedOnly: body_shared(device_.stream); return {};
        case ProbeMode::RoutedOnly: return body_routed(device_.stream);
        }
        throw std::logic_error("HYV3 probe mode");
    }

    void build_graphs() {
        probe_debug("build_graphs eager");
        run_eager(ProbeMode::Serial);
        run_eager(ProbeMode::Parallel);
        run_eager(ProbeMode::SharedOnly);
        run_eager(ProbeMode::RoutedOnly);
        device_.synchronize();
        cuda_check(cudaStreamSynchronize(side_), "probe side warmup");
        probe_debug("capture A");
        capture(def_a_, exe_a_, [&] { (void)body_serial(device_.stream); });
        probe_debug("capture B");
        capture(def_b_, exe_b_, [&] { (void)body_parallel(device_.stream); });
        capture(def_s_, exe_s_, [&] { body_shared(device_.stream); });
        capture(def_r_, exe_r_, [&] { (void)body_routed(device_.stream); });
        device_.synchronize();
    }

    template <class Body>
    void capture(DecodeGraphDefinition& definition, DecodeGraphExecutable& executable, Body&& body) {
        cuda_check(cudaStreamSynchronize(side_), "probe capture side idle");
        definition.capture(device_.stream, body);
        executable.instantiate(definition);
        executable.upload(device_.stream);
        executable.launch(device_.stream);
        cuda_check(cudaStreamSynchronize(device_.stream), "probe captured launch");
    }

    void launch(ProbeMode mode) {
        DecodeGraphExecutable* executable = nullptr;
        switch (mode) {
        case ProbeMode::Serial: executable = &exe_a_; break;
        case ProbeMode::Parallel: executable = &exe_b_; break;
        case ProbeMode::SharedOnly: executable = &exe_s_; break;
        case ProbeMode::RoutedOnly: executable = &exe_r_; break;
        }
        executable->launch(device_.stream);
    }

    std::vector<std::uint8_t> bytes(const void* data, std::size_t count) const {
        return from_device<std::uint8_t>(data, count);
    }

    int compare(const char* field, const void* a, const void* b, std::size_t count) const {
        const auto got = bytes(a, count), expected = bytes(b, count);
        if (got == expected) { return 0; }
        const auto at = std::mismatch(got.begin(), got.end(), expected.begin());
        std::cerr << label_ << " A/B " << field << " differ at byte "
                  << (at.first - got.begin()) << '\n';
        return 1;
    }

    int compare_outputs() const {
        const std::size_t hidden_bf16 = std::size_t(kHidden) * tokens_ * 2;
        const std::size_t hidden_f32  = std::size_t(kHidden) * tokens_ * 4;
        const std::size_t middle_bf16 = std::size_t(kWidth) * tokens_ * kTop * 2;
        int failures = 0;
        failures += compare("shared FP32", shared_a_.p, shared_b_.p, hidden_f32);
        failures += compare("fixed uint64", serial_result_.fixed, parallel_result_.fixed,
                            std::size_t(kHidden) * tokens_ * 8);
        if (active_count_ != 0) {
            failures += compare("routed middle BF16", serial_result_.middle, parallel_result_.middle,
                                middle_bf16);
        }
        failures += compare("residual BF16", residual_a_.p, residual_b_.p, hidden_bf16);
        return failures;
    }

    int verify_oracles(const Values& x, bool with_router) const {
        int failures = 0;
        const auto prefix = "text/layers/" + std::to_string(layer_) + "/moe/";
        const auto shared_ref = dense_ref(source_, prefix + "shared_", kWidth, x);
        const auto shared_criterion = is_gguf(moe_.shared.down.qtype) ? kRoutedChain : kBf16Chain;
        failures += verify_reduction(label_ + " shared FP64",
                                     f32_doubles(shared_a_.p, std::size_t(kHidden) * tokens_),
                                     shared_ref.output, shared_criterion);

        const auto ref_routed = routed_ref_trace(x);
        if (std::getenv("NINFER_HYV3_PROBE_DEBUG")) {
            const auto device_ids = i32_host(trace_ids_.p, std::size_t(tokens_) * kTop);
            std::fprintf(stderr, "PROBE_IDS layer=%d T=%d host:", layer_, tokens_);
            for (int id : ids_host_) { std::fprintf(stderr, " %d", id); }
            std::fprintf(stderr, " device:");
            for (int id : device_ids) { std::fprintf(stderr, " %d", id); }
            std::fprintf(stderr, "\n");
        }
        const auto fixed = from_device<unsigned long long>(
            serial_result_.fixed, std::size_t(kHidden) * tokens_);
        std::vector<double> routed(fixed.size());
        for (std::size_t i = 0; i < fixed.size(); ++i) {
            routed[i] = double(static_cast<long long>(fixed[i])) * 0x1p-32;
        }
        if (std::getenv("NINFER_HYV3_PROBE_DEBUG")) {
            std::fprintf(stderr, "PROBE_ROUTED layer=%d T=%d actual:", layer_, tokens_);
            for (int i = 0; i < std::min<int>(8, int(routed.size())); ++i) {
                std::fprintf(stderr, " %.6f", routed[i]);
            }
            std::fprintf(stderr, " ref:");
            for (int i = 0; i < std::min<int>(8, int(ref_routed.size())); ++i) {
                std::fprintf(stderr, " %.6f", ref_routed[i]);
            }
            std::fprintf(stderr, "\n");
        }
        failures += verify_reduction(label_ + " routed FP64", routed, ref_routed, kProbeRouted);

        if (with_router) {
            const auto scores_ref = project(source_, prefix + "router", kFp32, kExperts, kHidden, x);
            failures += verify_reduction(label_ + " router FP64",
                                         f32_doubles(router_logits_.p, std::size_t(kExperts) * tokens_),
                                         scores_ref, kRouter);
            const auto ids = i32_host(router_ids_.p, std::size_t(kTop) * tokens_);
            const auto weights = f32_doubles(router_weights_.p, std::size_t(kTop) * tokens_);
            const auto expected = router_ref(x);
            if (ids != expected.ids) {
                std::cerr << label_ << " router ids differ\n";
                ++failures;
            }
            failures += verify_reduction(label_ + " router weights", weights, expected.weights,
                                         kProbability);
        }
        failures += verify_residual();
        return failures;
    }

    struct RouterReference { std::vector<int> ids; Values weights; };

    RouterReference router_ref(const Values& x) const {
        const auto prefix = "text/layers/" + std::to_string(layer_) + "/moe/";
        const auto scores = project(source_, prefix + "router", kFp32, kExperts, kHidden, x);
        const auto bias   = read(source_, prefix + "router_bias", kFp32, 0, kExperts);
        RouterReference ref;
        for (int t = 0; t < tokens_; ++t) {
            std::array<double, kExperts> probability{}, corrected{};
            std::array<int, kExperts> order{};
            std::iota(order.begin(), order.end(), 0);
            for (int e = 0; e < kExperts; ++e) {
                probability[e] = 1.0 / (1.0 + std::exp(-scores[t * kExperts + e]));
                corrected[e] = probability[e] + scalar<float>(bias.data() + e * 4);
            }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return corrected[a] > corrected[b];
            });
            double sum = 0;
            for (int j = 0; j < kTop; ++j) { sum += probability[order[j]]; }
            for (int j = 0; j < kTop; ++j) {
                ref.ids.push_back(order[j]);
                ref.weights.push_back(params_.config.router_scaling_factor * probability[order[j]] /
                                      (sum > 0 ? sum : 1.0));
            }
        }
        return ref;
    }

    Values routed_ref_trace(const Values& x) const {
        const auto prefix = "text/layers/" + std::to_string(layer_) + "/moe/";
        const auto gu_format = format_of(source_, prefix + "gate_up");
        const auto down_format = format_of(source_, prefix + "down");
        Values output(std::size_t(kHidden) * tokens_, 0.0);
        for (int p = 0; p < tokens_ * kTop; ++p) {
            const int expert = ids_host_[p];
            if (expert < 0) { continue; }
            const int token = p / kTop;
            const auto gu = project(source_, prefix + "gate_up", gu_format, 2 * kWidth, kHidden,
                                    Input(x).subspan(token * kHidden, kHidden),
                                    expert * 2 * kWidth);
            Values middle(gu.begin(), gu.begin() + kWidth);
            swiglu(middle, Input(gu).subspan(kWidth));
            // The vector SwiGLU writes its middle as BF16; the down product quantizes that
            // stored value, so the oracle applies the same semantic cast before its FP64 dot.
            for (auto& value : middle) {
                value = bf16_to_f32(f32_to_bf16(static_cast<float>(value)));
            }
            const auto y = project(source_, prefix + "down", down_format, kHidden, kWidth, middle,
                                   expert * kHidden);
            const double weight = 1.0 / kTop;
            for (int d = 0; d < kHidden; ++d) { output[token * kHidden + d] += weight * y[d]; }
        }
        return output;
    }

    int verify_product_chain() {
        cuda_check(cudaMemcpyAsync(product_residual_.p, residual_in_.p,
                                   std::size_t(kHidden) * tokens_ * 2, cudaMemcpyDeviceToDevice,
                                   device_.stream),
                   "probe product residual copy");
        auto product_residual = residual(product_residual_);
        experts_.run(layer_, norm_tensor(), tensor(trace_ids_.p, DType::I32, kTop),
                     tensor(trace_weights_.p, DType::FP32, kTop), shared(shared_a_),
                     product_residual, trace_routing_.p, true, routed_ws_);
        device_.synchronize();
        return compare("product chain residual", product_residual_.p, residual_a_.p,
                       std::size_t(kHidden) * tokens_ * 2);
    }

    int verify_residual() const {
        const std::size_t count = std::size_t(kHidden) * tokens_;
        const auto fixed  = from_device<unsigned long long>(serial_result_.fixed, count);
        const auto shared = from_device<float>(shared_a_.p, count);
        const auto before = from_device<std::uint16_t>(residual_in_.p, count);
        const auto after  = from_device<std::uint16_t>(residual_a_.p, count);
        for (std::size_t i = 0; i < count; ++i) {
            const float routed = static_cast<float>(static_cast<long long>(fixed[i])) * 0x1p-32F;
            const float value  = bf16_to_f32(before[i]) + (routed + shared[i]);
            if (after[i] != f32_to_bf16(value)) {
                std::cerr << label_ << " residual reconstruction differs at " << i << '\n';
                return 1;
            }
        }
        return 0;
    }

    int verify_outputs() {
        upload_input(0, device_.stream, true);
        (void)run_eager(ProbeMode::Serial);
        (void)run_eager(ProbeMode::Parallel);
        device_.synchronize();
        int failures = compare_outputs();
        const auto x0 = values_from_bits(norm_bits_[0]);
        failures += verify_oracles(x0, true);
        failures += verify_product_chain();

        upload_input(0, device_.stream, true);
        launch(ProbeMode::Serial);
        launch(ProbeMode::Parallel);
        device_.synchronize();
        failures += compare_outputs();

        upload_input(1, device_.stream, true);
        launch(ProbeMode::Serial);
        launch(ProbeMode::Parallel);
        device_.synchronize();
        failures += compare_outputs();

        return failures;
    }

    double measure(ProbeMode mode, const DeviceBuffer& burn_src, const DeviceBuffer& burn_dst) {
        // The burn is outside the event window; the repeated launches inside it amortize the
        // device's clock-state changes and the single graph-launch overhead.
        constexpr int kRepeats = 16;
        for (int pass = 0; pass < 16; ++pass) {
            ninfer_layer_bank_burn(burn_src.p, burn_src.bytes, burn_dst.p, device_.stream);
        }
        cuda_check(cudaStreamSynchronize(device_.stream), "probe L2 burn sync");
        copy_residuals(device_.stream);
        cudaEvent_t start = nullptr, stop = nullptr;
        cuda_check(cudaEventCreate(&start), "probe start event");
        cuda_check(cudaEventCreate(&stop), "probe stop event");
        cuda_check(cudaEventRecord(start, device_.stream), "probe start record");
        for (int repeat = 0; repeat < kRepeats; ++repeat) { launch(mode); }
        cuda_check(cudaEventRecord(stop, device_.stream), "probe stop record");
        cuda_check(cudaEventSynchronize(stop), "probe stop sync");
        float ms = 0;
        cuda_check(cudaEventElapsedTime(&ms, start, stop), "probe elapsed");
        cuda_check(cudaEventDestroy(start), "probe start destroy");
        cuda_check(cudaEventDestroy(stop), "probe stop destroy");
        return double(ms) * 1000.0 / kRepeats;
    }

    int time_modes(int rounds, const DeviceBuffer& burn_src, const DeviceBuffer& burn_dst) {
        if (rounds <= 0) { return 0; }
        std::vector<double> serial, parallel, shared_only, routed_only;
        for (int round = 0; round < rounds; ++round) {
            const bool reverse = (round & 1) != 0;
            if (!reverse) {
                serial.push_back(measure(ProbeMode::Serial, burn_src, burn_dst));
                parallel.push_back(measure(ProbeMode::Parallel, burn_src, burn_dst));
            } else {
                parallel.push_back(measure(ProbeMode::Parallel, burn_src, burn_dst));
                serial.push_back(measure(ProbeMode::Serial, burn_src, burn_dst));
            }
            if (round % 3 == 0) {
                shared_only.push_back(measure(ProbeMode::SharedOnly, burn_src, burn_dst));
                routed_only.push_back(measure(ProbeMode::RoutedOnly, burn_src, burn_dst));
            }
        }
        const auto s = timing_stats(serial), p = timing_stats(parallel);
        std::vector<double> delta;
        int wins = 0;
        for (std::size_t i = 0; i < serial.size(); ++i) {
            delta.push_back(parallel[i] - serial[i]);
            if (parallel[i] < serial[i]) { ++wins; }
        }
        const auto d = timing_stats(delta);
        double worst = 0.0;
        for (double value : delta) { worst = std::max(worst, value); }
        std::printf("PROBE_TIME %s layer=%d T=%d serial_us=%.3f [%.3f,%.3f] p90=%.3f "
                    "parallel_us=%.3f [%.3f,%.3f] p90=%.3f wins=%d/%zu "
                    "delta_med_us=%.3f delta_p90_us=%.3f worst_us=%.3f delta_pct=%.3f\n",
                    label_.c_str(), layer_, tokens_, s.median, s.minimum, s.maximum, s.p90,
                    p.median, p.minimum, p.maximum, p.p90, wins, serial.size(), d.median, d.p90,
                    worst, 100.0 * d.median / s.median);
        if (!shared_only.empty()) {
            const auto so = timing_stats(shared_only), ro = timing_stats(routed_only);
            std::printf("PROBE_SPLIT %s layer=%d T=%d shared_us=%.3f routed_us=%.3f "
                        "max_us=%.3f serial_us=%.3f\n",
                        label_.c_str(), layer_, tokens_, so.median, ro.median,
                        std::max(so.median, ro.median), s.median);
        }
        return 0;
    }

    const Reader& source_;
    const hy::Parameters& params_;
    DeviceContext& device_;
    hy::Experts& experts_;
    int layer_, tokens_, max_tokens_, active_count_ = 0;
    const hy::MoeParameters& moe_;
    ProbeTables tables_;
    std::string label_;
    std::vector<std::int32_t> ids_host_;
    std::vector<float> weights_host_;
    DeviceBuffer trace_ids_, trace_weights_, trace_routing_;
    DeviceBuffer norm_, residual_in_, residual_a_, residual_b_, product_residual_;
    DeviceBuffer shared_a_, shared_b_, shared_only_;
    DeviceBuffer shared_mid_a_, shared_mid_b_;
    DeviceBuffer router_logits_, router_ids_, router_weights_, router_routing_;
    std::array<std::vector<std::uint16_t>, 2> norm_bits_, residual_bits_;
    DeviceArena shared_ws_, routed_ws_, serial_ws_;
    RoutedPointers serial_result_, parallel_result_, routed_only_result_;
    cudaStream_t side_ = nullptr;
    cudaEvent_t fork_ = nullptr, join_ = nullptr;
    DecodeGraphDefinition def_a_, def_b_, def_s_, def_r_;
    DecodeGraphExecutable exe_a_, exe_b_, exe_s_, exe_r_;
};

struct ProbeSpec {
    int layer = 0, tokens = 0;
    std::vector<std::int32_t> ids;
    std::string label;
};

std::vector<int> env_ints(const char* name, std::vector<int> fallback) {
    const char* value = std::getenv(name);
    if (!value || !*value) { return fallback; }
    std::vector<int> out;
    std::string text(value);
    std::size_t begin = 0;
    while (begin <= text.size()) {
        const auto end = text.find(',', begin);
        out.push_back(std::stoi(text.substr(begin, end == std::string::npos ? end : end - begin)));
        if (end == std::string::npos) { break; }
        begin = end + 1;
    }
    return out;
}

int run_layer_bank_probe(const Reader& source, const hy::Parameters& parameters,
                         DeviceContext& device, const std::string& artifact_name) {
    probe_debug("enter");
    const char* trace_path = std::getenv("NINFER_HYV3_ROUTE_TRACE");
    if (!trace_path || !*trace_path) {
        throw std::runtime_error("NINFER_HYV3_ROUTE_TRACE is required for the layer-bank probe");
    }
    const auto trace = load_route_trace(trace_path);
    probe_debug("trace loaded");
    const auto layers = env_ints("NINFER_HYV3_PROBE_LAYERS", {1, 20});
    const auto widths = env_ints("NINFER_HYV3_PROBE_WIDTHS", {1, 7, 8, 12});
    int rounds = 25;
    if (const char* value = std::getenv("NINFER_HYV3_PROBE_ROUNDS"); value && *value) {
        rounds = std::stoi(value);
    }
    int max_tokens = 0;
    for (int width : widths) { max_tokens = std::max(max_tokens, width); }
    std::vector<ProbeSpec> specs;
    for (int layer : layers) {
        for (int width : widths) {
            probe_debug("select record");
            const auto* record = select_trace_record(trace, layer, width);
            if (!record) {
                throw std::runtime_error("HYV3 route trace lacks layer " + std::to_string(layer) +
                                         " T=" + std::to_string(width));
            }
            probe_debug("build ids");
            auto ids = trace_ids(*record);
            probe_debug("push spec");
            specs.push_back({layer, width, std::move(ids),
                             artifact_name + ":L" + std::to_string(layer) + " T=" +
                                 std::to_string(width) + " active=" +
                                 std::to_string(record->active_count)});
        }
    }
    const bool boundary = !std::getenv("NINFER_HYV3_PROBE_SKIP_BOUNDARY");
    if (boundary && !specs.empty()) {
        const ProbeSpec base = specs.front();
        const int pairs = base.tokens * kTop;
        specs.push_back({base.layer, base.tokens, std::vector<std::int32_t>(pairs, -1),
                         artifact_name + ":empty L" + std::to_string(base.layer)});
        specs.push_back({base.layer, base.tokens, std::vector<std::int32_t>(pairs, 42),
                         artifact_name + ":skew L" + std::to_string(base.layer)});
        auto duplicate = base.ids;
        for (int t = 0; t < base.tokens; ++t) { duplicate[t * kTop + 1] = duplicate[t * kTop]; }
        specs.push_back({base.layer, base.tokens, std::move(duplicate),
                         artifact_name + ":duplicate L" + std::to_string(base.layer)});
        auto permuted = base.ids;
        for (int t = 0; t < base.tokens; ++t) {
            std::reverse(permuted.begin() + t * kTop, permuted.begin() + (t + 1) * kTop);
        }
        specs.push_back({base.layer, base.tokens, std::move(permuted),
                         artifact_name + ":permuted L" + std::to_string(base.layer)});
    }
    probe_debug("specs ready");
    DeviceBuffer burn_src(256ULL << 20), burn_dst(256ULL << 20);
    burn_src.fill(0x3c);
    burn_dst.fill(0);
    for (int pass = 0; pass < 64; ++pass) {
        ninfer_layer_bank_burn(burn_src.p, burn_src.bytes, burn_dst.p, device.stream);
    }
    device.synchronize();
    probe_debug("burn ready");
    hy::Experts experts(parameters, device, max_tokens);
    int failures = 0;
    for (const auto& spec : specs) {
        probe_debug("construct case");
        LayerBankCase probe(source, parameters, device, experts, spec.layer, spec.tokens,
                            max_tokens, spec.ids, spec.label);
        probe_debug("case constructed");
        const int local = probe.run(rounds, burn_src, burn_dst);
        if (local != 0) {
            std::printf("PROBE_FAIL %s failures=%d\n", spec.label.c_str(), local);
            failures += local;
        }
    }
    return failures ? 1 : 0;
}

} // namespace

int main() {
    try {
        const char* path = std::getenv("NINFER_HYV3_ARTIFACT");
        if (!path || !*path || cuda_unavailable()) {
            std::cout << "SKIP HYV3 weight oracle needs NINFER_HYV3_ARTIFACT and CUDA\n";
            return 77;
        }
        DeviceContext device(0);
        device.bind_to_current_thread();
        const Reader source(path);
        auto model = hy::load_model(source, device);
        const hy::Parameters parameters(*model);
        device.synchronize();
        if (const char* probe = std::getenv("NINFER_HYV3_BF16_ROWS_PROBE"); probe && *probe) {
            const int failures = ninfer_bf16_rows_probe(parameters, device.stream);
            std::cout << (failures ? "FAIL" : "PASS") << " HYV3 BF16 rows probe\n";
            return failures ? 1 : 0;
        }
        if (const char* probe = std::getenv("NINFER_HYV3_NORM_Q8_PROBE"); probe && *probe) {
            const hy::BlockParameters* moe_block = nullptr;
            for (const auto& block : parameters.blocks) {
                if (block.moe) {
                    moe_block = &block;
                    break;
                }
            }
            if (!moe_block) { throw std::runtime_error("HYV3 artifact has no MoE block"); }
            if (moe_block->input_norm.dtype != DType::FP32) {
                throw std::runtime_error("HYV3 input norm gain is not FP32");
            }
            const int failures = ninfer_norm_q8_probe(
                static_cast<const float*>(moe_block->input_norm.data),
                parameters.config.rms_norm_eps, device.stream);
            std::cout << (failures ? "FAIL" : "PASS") << " HYV3 norm q8 probe\n";
            return failures ? 1 : 0;
        }
        if (const char* probe = std::getenv("NINFER_HYV3_RESIDUAL_RMSNORM_PROBE"); probe && *probe) {
            const hy::BlockParameters* moe_block = nullptr;
            for (const auto& block : parameters.blocks) {
                if (block.moe) {
                    moe_block = &block;
                    break;
                }
            }
            if (!moe_block) { throw std::runtime_error("HYV3 artifact has no MoE block"); }
            if (moe_block->input_norm.dtype != DType::FP32) {
                throw std::runtime_error("HYV3 input norm gain is not FP32");
            }
            const int failures = ninfer_residual_rmsnorm_probe(
                static_cast<const float*>(moe_block->input_norm.data), parameters.config.rms_norm_eps,
                device.stream);
            std::cout << (failures ? "FAIL" : "PASS") << " HYV3 residual RMSNorm probe\n";
            return failures ? 1 : 0;
        }
        if (const char* probe = std::getenv("NINFER_HYV3_ROUTER_TILE_PROBE"); probe && *probe) {
            const float* router = nullptr;
            for (const auto& block : parameters.blocks) {
                if (block.moe) {
                    router = static_cast<const float*>(block.moe->router.data);
                    break;
                }
            }
            if (!router) { throw std::runtime_error("HYV3 artifact has no MoE router"); }
            const int failures = ninfer_router_tile_probe(router, device.stream);
            std::cout << (failures ? "FAIL" : "PASS") << " HYV3 router tile probe\n";
            return failures ? 1 : 0;
        }
        if (const char* probe = std::getenv("NINFER_HYV3_LAYER_BANK_PROBE"); probe && *probe) {
            const std::filesystem::path artifact(path);
            const int failures = run_layer_bank_probe(source, parameters, device,
                                                      artifact.filename().string());
            std::cout << (failures ? "FAIL" : "PASS") << " HYV3 layer-bank probe\n";
            return failures ? 1 : 0;
        }
        const auto x = inputs(kHidden);
        int failures = check_embedding(source, parameters, device);
        // Layer 0 and layer 10 keep the oracle on each release's dense and quantised blocks:
        // IQ2 keeps BF16/Q6_K/Q8_0, APEX adds Q3_K/Q4_K/Q5_K/Q6_K rows.
        failures += check_projections(source, parameters, device, x, 0);
        failures += check_projections(source, parameters, device, x, 10);
        failures += check_dense(source, parameters, device, x);
        hy::Experts experts(parameters, device, kWide);
        // The layer set covers every routed format the three releases store: IQ2_S, IQ3_S and
        // Q4_K (IQ2), and Q3_K/Q4_K (APEX).
        for (const int layer : {1, 4, 10, 45}) {
            failures += check_moe(source, parameters, device, experts, layer, x);
        }
        failures += check_head(source, parameters, device, x);
        std::cout << (failures ? "FAIL" : "PASS")
                  << " HYV3 real-weight embedding, Q/K/V/O, dense, routed and shared FFN, logits\n";
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << "HYV3 weight oracle: " << error.what() << '\n';
        return 1;
    }
}
