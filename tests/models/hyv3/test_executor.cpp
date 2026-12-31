#include "core/device_buffer.h"
#include "models/hyv3/executor.h"
#include "models/hyv3/moe_ops.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/silu_mul.h"
#include "ops/common/device_route.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/op_tester.h"
#include "runtime/engine/device_profile.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {
constexpr int kD        = 128;
constexpr int kQ        = 32;
constexpr int kKV       = 4;
constexpr double kEps   = 1.0e-5;
constexpr double kTheta = 11158840.0;
// Compare the complete formula to FP64. The BF16 norm and rotation stores and FP32
// trigonometry at the 20K context boundary are part of the error budget.
constexpr ReductionCriterion kHyv3QkCriterion{3.3e-3, 5.0e-3, kBf16GrossRelativeFloor};

std::vector<std::uint16_t> make_bf16(int count, int phase) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        const float value                = std::sin(float(i * 13 + phase) * 0.017F) * 1.5F;
        out[static_cast<std::size_t>(i)] = f32_to_bf16(value);
    }
    return out;
}

std::vector<double> qk_oracle(const std::vector<std::uint16_t>& x, const std::vector<float>& gain,
                              int heads, std::span<const std::int32_t> positions,
                              double theta = kTheta) {
    std::vector<double> result(x.size());
    for (std::size_t head = 0; head < positions.size() * heads; ++head) {
        const auto base = head * kD;
        double squares  = 0.0;
        for (int d = 0; d < kD; ++d) {
            const double v = bf16_to_f32(x[base + d]);
            squares += v * v;
        }
        const double inv = 1.0 / std::sqrt(squares / kD + kEps);
        for (int pair = 0; pair < kD / 2; ++pair) {
            const double angle = positions[head / heads] * std::pow(theta, -2.0 * pair / kD);
            const double c = std::cos(angle), s = std::sin(angle);
            const double a      = bf16_to_f32(x[base + pair]) * inv * gain[pair];
            const double b      = bf16_to_f32(x[base + pair + kD / 2]) * inv * gain[pair + kD / 2];
            result[base + pair] = a * c - b * s;
            result[base + pair + kD / 2] = b * c + a * s;
        }
    }
    return result;
}

constexpr int kHidden        = 2048;
constexpr int kExperts       = 128;
constexpr int kTop           = 8;
constexpr int kWidth         = 768;
constexpr float kRouterScale = 2.826F;
// FP32 dot products reduce 2048 inputs. Bound cancellation by the norm and a gross cap.
constexpr ReductionCriterion kRouterDot{2.0e-6, 1.0e-6, 5.0e-6};
// Eight FP32 probabilities, normalization and scaling, including tiny expf inputs.
constexpr ReductionCriterion kRouterWeights{6.0e-6, 1.0e-7, 8.0e-6};
// One final BF16 round costs <= 2^-8 relative. The absolute term covers FP32 cancellation.
constexpr PointwiseCriterion kExpertOutput{1.0e-6, 4.0e-3};

int check_router_logits(int tokens) {
    const auto input = make_bf16(tokens * kHidden, 37);
    std::vector<float> router(kExperts * kHidden);
    fill_uniform(router, 93, -0.03125F, 0.03125F);
    std::vector<double> expected(tokens * kExperts);
    for (int t = 0; t < tokens; ++t) {
        for (int e = 0; e < kExperts; ++e) {
            double sum = 0.0;
            for (int i = 0; i < kHidden; ++i) {
                sum += double(bf16_to_f32(input[t * kHidden + i])) * router[e * kHidden + i];
            }
            expected[t * kExperts + e] = sum;
        }
    }
    auto x = to_device(input), w = to_device(router);
    DeviceBuffer output(expected.size() * sizeof(float));
    Tensor hidden(x.p, DType::BF16, {kHidden, tokens});
    Tensor matrix(w.p, DType::FP32, {kHidden, kExperts});
    Tensor logits(output.p, DType::FP32, {kExperts, tokens});
    models::hyv3::router_logits(hidden, matrix, logits, nullptr);
    cuda_synchronize();
    return verify_reduction("HYV3 router logits", from_device_f32(output, expected.size()),
                            expected, kRouterDot);
}

// The router logits of `tokens` tokens as raw FP32 words: the same input and weights every call, so
// two schedules' outputs are comparable byte for byte. Each schedule writes a payload surrounded by
// device canaries; verify_guards reads both canary regions back instead of merely initializing them.
struct RouterLogitsResult {
    std::vector<float> words;
    int guard_failures;
};

RouterLogitsResult router_logits_words(int tokens, std::string_view route) {
    const auto input = make_bf16(tokens * kHidden, 37);
    std::vector<float> router(kExperts * kHidden);
    fill_uniform(router, 93, -0.03125F, 0.03125F);
    auto x = to_device(input), w = to_device(router);
    const auto count = std::size_t(tokens) * kExperts;
    GuardedDeviceBuffer output(count * sizeof(float));
    Tensor hidden(x.p, DType::BF16, {kHidden, tokens});
    Tensor matrix(w.p, DType::FP32, {kHidden, kExperts});
    Tensor logits(output.data(), DType::FP32, {kExperts, tokens});
    models::hyv3::router_logits(hidden, matrix, logits, nullptr);
    cuda_synchronize();
    const std::string label = "HYV3 router " + std::string(route) + " T=" +
                              std::to_string(tokens);
    return {from_device<float>(output.data(), count), output.verify_guards(label)};
}

constexpr const char* kRtX5070Ti = "nvidia-geforce-rtx-5070-ti-sm120";

// The compiled table's side of the router's contract: its RTX 5070 Ti entry must name the key the
// Op's dispatch names (moe_ops.h) with the Op's tile schedule over every width up to 2,048 columns.
// A key or schedule renamed on either side lands here, so the table and the kernel cannot drift
// apart.
int check_router_profile_entry() {
    const auto compiled = runtime::compiled_device_route_profile(kRtX5070Ti, 70);
    if (!compiled) {
        std::cerr << "HYV3 router: the compiled RTX 5070 Ti profile is missing\n";
        return 1;
    }
    const auto found = compiled->routes.find(models::hyv3::kRouterRouteKey);
    if (found == compiled->routes.end()) {
        std::cerr << "HYV3 router: the compiled RTX 5070 Ti profile has no \""
                  << models::hyv3::kRouterRouteKey << "\"\n";
        return 1;
    }
    const std::vector<ops::DeviceRouteBand> expected{
        {2048, std::string(models::hyv3::kRouterTileSchedule)}};
    if (found->second.size() != expected.size()) {
        std::cerr << "HYV3 router: \"" << models::hyv3::kRouterRouteKey << "\" has "
                  << found->second.size() << " bands, expected " << expected.size() << '\n';
        return 1;
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (found->second[i].last != expected[i].last ||
            found->second[i].schedule != expected[i].schedule) {
            std::cerr << "HYV3 router: band " << i << " of \"" << models::hyv3::kRouterRouteKey
                      << "\" is [" << found->second[i].last << ", \"" << found->second[i].schedule
                      << "\"], expected [" << expected[i].last << ", \"" << expected[i].schedule
                      << "\"]\n";
            return 1;
        }
    }
    return 0;
}

// The compiled table's entry for the RTX 5070 Ti, reduced to the router's key: no other route of
// that card changes what this test computes.
std::shared_ptr<const ops::DeviceRouteProfile> hyv3_router_profile() {
    const auto compiled = runtime::compiled_device_route_profile(kRtX5070Ti, 70);
    if (!compiled) { return nullptr; }
    const auto found = compiled->routes.find(models::hyv3::kRouterRouteKey);
    if (found == compiled->routes.end()) { return nullptr; }
    ops::DeviceRouteProfile profile;
    profile.hardware_class  = compiled->hardware_class;
    profile.multiprocessors = compiled->multiprocessors;
    profile.origin          = compiled->origin;
    profile.routes[std::string(models::hyv3::kRouterRouteKey)] = found->second;
    return std::make_shared<const ops::DeviceRouteProfile>(std::move(profile));
}

// The tile route against the compiled one-token-per-block kernel. With the profile installed the
// Op's own query must answer the tile from the first column, including the twelve-token decode, and
// every column of every width must keep the default kernel's bits. The widths that fit an FP64
// oracle run with the profile still installed, so the kernel is checked against the oracle on the
// route the profile selects.
int check_router_tile_route() {
    int failures = check_router_profile_entry();
    const auto profile = hyv3_router_profile();
    if (!profile) {
        std::cerr << "HYV3 router: the compiled RTX 5070 Ti profile has no \""
                  << models::hyv3::kRouterRouteKey << "\"\n";
        return failures + 1;
    }
    const struct {
        int tokens;
        std::string_view schedule;
    } cases[] = {{1, models::hyv3::kRouterTileSchedule},
                 {2, models::hyv3::kRouterTileSchedule},
                 {12, models::hyv3::kRouterTileSchedule},
                 {14, models::hyv3::kRouterTileSchedule},
                 {31, models::hyv3::kRouterTileSchedule},
                 {32, models::hyv3::kRouterTileSchedule},
                 {33, models::hyv3::kRouterTileSchedule},
                 {34, models::hyv3::kRouterTileSchedule},
                 {2048, models::hyv3::kRouterTileSchedule}};
    for (const auto& band : cases) {
        ops::install_device_route_profile(nullptr);
        const auto base = router_logits_words(band.tokens, "default");
        failures += base.guard_failures;
        ops::install_device_route_profile(profile);
        const std::string_view routed =
            ops::device_route_schedule(models::hyv3::kRouterRouteKey, band.tokens);
        if (routed != band.schedule) {
            std::cerr << "HYV3 router: " << band.tokens << " columns route to '" << routed
                      << "', expected '" << band.schedule << "'\n";
            ++failures;
            continue;
        }
        const auto tiled = router_logits_words(band.tokens, "tile4");
        failures += tiled.guard_failures;
        if (base.words.size() != tiled.words.size() ||
            std::memcmp(base.words.data(), tiled.words.data(), base.words.size() * sizeof(float)) !=
                0) {
            std::cerr << "HYV3 router: the tile-4 route changed the logits at " << band.tokens
                      << " columns\n";
            ++failures;
        }
    }
    failures += check_router_logits(32);
    failures += check_router_logits(33);
    // Full tiles followed by the two-column tail, checked independently of the default kernel.
    failures += check_router_logits(34);
    ops::install_device_route_profile(nullptr);
    if (!ops::device_route_schedule(models::hyv3::kRouterRouteKey, 32).empty()) {
        std::cerr << "HYV3 router: the default route did not return when the profile was removed\n";
        ++failures;
    }
    return failures;
}

// Exercise the matrix route's per-pair FP32 outputs and its signed, 2^-32 fixed sum.
int check_expert_sum(const DeviceBuffer& ids, const DeviceBuffer& weights, int tokens) {
    const int count          = tokens * kHidden;
    const auto route_weights = from_device<float>(weights, tokens * kTop);
    std::vector<float> rows(count * kTop), shared(count);
    fill_uniform(rows, 123, -1.0F, 1.0F);
    fill_uniform(shared, 234, -0.5F, 0.5F);
    const auto residual = make_bf16(count, 23);
    std::vector<std::int64_t> sums(count);
    std::vector<double> expected(count);
    for (int i = 0; i < count; ++i) {
        for (int k = 0; k < kTop; ++k) {
            const int p          = (i / kHidden) * kTop + k;
            const double product = double(rows[p * kHidden + i % kHidden]) * route_weights[p];
            sums[i] += static_cast<std::int64_t>(std::nearbyint(std::ldexp(product, 32)));
        }
        expected[i] = std::ldexp(double(sums[i]), -32) + shared[i] + bf16_to_f32(residual[i]);
    }
    auto input = to_device(rows), branch = to_device(shared), output = to_device(residual);
    DeviceBuffer fixed(count * sizeof(std::int64_t));
    ops::gguf::moe_weighted_rows(static_cast<const float*>(input.p),
                                 static_cast<const std::int32_t*>(ids.p),
                                 static_cast<const float*>(weights.p), tokens, kTop, kHidden,
                                 static_cast<unsigned long long*>(fixed.p), nullptr);
    Tensor shared_tensor(branch.p, DType::FP32, {kHidden, tokens});
    Tensor residual_tensor(output.p, DType::BF16, {kHidden, tokens});
    models::hyv3::ffn_residual(fixed.p, shared_tensor, residual_tensor, nullptr);
    cuda_synchronize();
    const auto actual = from_device<std::int64_t>(fixed, count);
    for (int i = 0; i < count; ++i) {
        if (actual[i] != sums[i]) {
            std::cerr << "HYV3 fixed sum mismatch at " << i << ": got " << actual[i]
                      << ", expected " << sums[i] << '\n';
            return 1;
        }
    }
    const int failures = verify_pointwise("HYV3 expert residual", from_device_bf16(output, count),
                                          expected, kExpertOutput);
    // The exact public contract: one BF16 rounding at the very end, after both FP32 adds.
    const auto got_bits = from_device<std::uint16_t>(output, count);
    int exact_failures  = 0;
    for (int i = 0; i < count; ++i) {
        const float routed   = std::ldexp(static_cast<float>(sums[i]), -32);
        const float combined = bf16_to_f32(residual[i]) + (routed + shared[i]);
        if (got_bits[std::size_t(i)] != f32_to_bf16(combined)) {
            std::cerr << "HYV3 expert residual bits at " << i << ": got "
                      << got_bits[std::size_t(i)] << ", expected " << f32_to_bf16(combined)
                      << '\n';
            ++exact_failures;
            break;
        }
    }
    if (exact_failures == 0) {
        std::printf("P1_RESIDUAL T=%d exact_bf16_diffs=0 count=%d\n", tokens, count);
    }
    return failures + exact_failures;
}

// Opposite-sign cancellation: routing -1 and a +2^-20 shared value leave +2^-20 after the residual,
// which a rounded intermediate would lose. Also checks signed zero and exact small sums.
int check_ffn_residual_rounding() {
    constexpr int count = kHidden;
    std::vector<std::int64_t> fixed(count, 0);
    std::vector<float> shared(count, 0.0F);
    std::vector<std::uint16_t> residual(count, 0);
    const auto set = [&](int i, std::int64_t f, float s, std::uint16_t r) {
        fixed[std::size_t(i)]    = f;
        shared[std::size_t(i)]   = s;
        residual[std::size_t(i)] = r;
    };
    set(0, -std::int64_t(1) << 32, 0x1p-20F, f32_to_bf16(1.0F));
    set(1, std::int64_t(1) << 32, -0x1p-20F, f32_to_bf16(-1.0F));
    set(2, 0, -1.0F, f32_to_bf16(1.0F));
    set(3, 0, 1.0F, f32_to_bf16(-1.0F));
    set(4, std::int64_t(1) << 33, 0.5F, f32_to_bf16(1.0F));
    set(5, -(std::int64_t(1) << 33), -0.5F, f32_to_bf16(1.0F));
    set(6, 0, 0x1p-20F, 0x0000);
    set(7, 0, 0.0F, 0x8000);

    auto fixed_dev = to_device(fixed), shared_dev = to_device(shared), output = to_device(residual);
    Tensor shared_tensor(shared_dev.p, DType::FP32, {kHidden, 1});
    Tensor residual_tensor(output.p, DType::BF16, {kHidden, 1});
    models::hyv3::ffn_residual(fixed_dev.p, shared_tensor, residual_tensor, nullptr);
    cuda_synchronize();
    const auto got = from_device<std::uint16_t>(output, count);
    int failures   = 0;
    for (int i = 0; i < count; ++i) {
        const float routed   = std::ldexp(static_cast<float>(fixed[std::size_t(i)]), -32);
        const float combined = bf16_to_f32(residual[std::size_t(i)]) + (routed + shared[std::size_t(i)]);
        if (got[std::size_t(i)] != f32_to_bf16(combined)) {
            std::cerr << "HYV3 residual rounding at " << i << ": got " << got[std::size_t(i)]
                      << ", expected " << f32_to_bf16(combined) << '\n';
            ++failures;
        }
    }
    if (failures == 0) { std::printf("P1_RESIDUAL cancellation diffs=0 count=%d\n", count); }
    return failures;
}

// The routing arrays a moe_sort_routes of `ids` must produce, derived on the host from the ids
// alone: the bounds, the ascending active list, and each width's tile list. `sorted` is checked as
// a per-expert multiset because its intra-bucket order comes from atomicAdd.
int check_routing_arrays(int tokens, const DeviceBuffer& ids, void* routing, bool routes_sorted) {
    const int pairs = tokens * kTop;
    const auto indices = from_device_i32(ids, pairs);
    DeviceBuffer reference(ops::gguf::moe_routing_bytes(kExperts, pairs));
    const auto expected_routing = ops::gguf::moe_sort_routes(
        static_cast<const std::int32_t*>(ids.p), pairs, kExperts, reference.p, nullptr);
    ops::gguf::MoeRouting actual_routing;
    if (routes_sorted) {
        actual_routing = ops::gguf::moe_sorted_routes(routing, pairs, kExperts);
    } else {
        actual_routing = ops::gguf::moe_sort_routes(static_cast<const std::int32_t*>(ids.p), pairs,
                                                    kExperts, routing, nullptr);
    }
    cuda_synchronize();

    std::vector<int> count(kExperts, 0);
    for (const int e : indices) { ++count[std::size_t(e)]; }
    std::vector<std::int32_t> bounds(kExperts + 1, 0), active;
    for (int e = 0; e < kExperts; ++e) { bounds[std::size_t(e) + 1] = bounds[std::size_t(e)] + count[std::size_t(e)]; }
    for (int e = 0; e < kExperts; ++e) {
        if (count[std::size_t(e)] != 0) { active.push_back(e); }
    }
    std::array<int, 4> tile_count{};
    std::array<std::vector<std::int32_t>, 4> tiles;
    for (int w = 0; w < 4; ++w) {
        const int width = 16 << w;
        for (int e = 0; e < kExperts; ++e) {
            const int n = (count[std::size_t(e)] + width - 1) / width;
            tile_count[std::size_t(w)] += n;
            for (int tile = 0; tile < n; ++tile) {
                tiles[std::size_t(w)].push_back(e | tile << 16);
            }
        }
    }

    int failures = 0;
    const auto actual_bounds = from_device<std::int32_t>(actual_routing.bounds, kExperts + 1);
    const auto actual_active = from_device<std::int32_t>(actual_routing.active, kExperts);
    const auto actual_active_count = from_device<std::int32_t>(actual_routing.active_count, 1)[0];
    if (actual_bounds != bounds) {
        std::cerr << "HYV3 routing T=" << tokens << " bounds differ from the ids-derived prefix\n";
        ++failures;
    }
    if (std::vector<std::int32_t>(actual_active.begin(), actual_active.begin() + actual_active_count) !=
        active) {
        std::cerr << "HYV3 routing T=" << tokens << " active list differs\n";
        ++failures;
    }
    if (actual_active_count != int(active.size())) {
        std::cerr << "HYV3 routing T=" << tokens << " active_count " << actual_active_count
                  << " != " << active.size() << '\n';
        ++failures;
    }
    const auto actual_tile_count = routes_sorted ? std::vector<std::int32_t>{}
        : from_device<std::int32_t>(actual_routing.tile_count, 4);
    for (int w = 0; !routes_sorted && w < 4; ++w) {
        if (actual_tile_count[std::size_t(w)] != tile_count[std::size_t(w)]) {
            std::cerr << "HYV3 routing T=" << tokens << " tile_count[" << w << "] differs\n";
            ++failures;
        }
        const auto actual_tiles = from_device<std::int32_t>(
            actual_routing.tiles + std::int64_t(w) * actual_routing.tile_capacity,
            tile_count[std::size_t(w)]);
        if (actual_tiles != tiles[std::size_t(w)]) {
            std::cerr << "HYV3 routing T=" << tokens << " tiles[" << w << "] differ\n";
            ++failures;
        }
    }
    for (int e = 0; e < kExperts; ++e) {
        std::vector<std::int32_t> expected_pairs;
        for (int p = 0; p < pairs; ++p) {
            if (indices[std::size_t(p)] == e) { expected_pairs.push_back(p); }
        }
        const auto actual_pairs = from_device<std::int32_t>(
            actual_routing.sorted + actual_bounds[std::size_t(e)],
            actual_bounds[std::size_t(e) + 1] - actual_bounds[std::size_t(e)]);
        auto sorted_pairs = actual_pairs;
        std::sort(sorted_pairs.begin(), sorted_pairs.end());
        if (sorted_pairs != expected_pairs) {
            std::cerr << "HYV3 routing T=" << tokens << " expert " << e
                      << " bucket multiset differs\n";
            ++failures;
            break;
        }
    }
    // The fused vector route and the full sort must agree on the expert bounds.
    const auto reference_bounds = from_device<std::int32_t>(expected_routing.bounds, kExperts + 1);
    if (actual_bounds != reference_bounds) {
        std::cerr << "HYV3 routing T=" << tokens << " differs from moe_sort_routes\n";
        ++failures;
    }
    return failures;
}

int check_routes(int tokens) {
    std::vector<float> logits(tokens * kExperts), bias(kExperts);
    // Promote an otherwise weak expert and demote the strongest one for token zero.
    bias[0]            = 1.125F;
    bias[kExperts - 1] = -1.125F;
    for (int t = 0; t < tokens; ++t) {
        for (int e = 0; e < kExperts; ++e) {
            float x = float((e + 31 * t) % kExperts - 64) / 16.0F;
            if (t == 1) { x = 0.0F; }    // Exact tie at the top-8 cutoff.
            if (t == 2) { x -= 60.0F; }  // Positive sum below 1e-20.
            if (t == 3) { x = -120.0F; } // Every sigmoid underflows.
            if (t == 4) { x = -88.0F; }  // Subnormal sigmoid flushes to zero.
            logits[t * kExperts + e] = x;
        }
    }
    auto scores = to_device(logits), correction = to_device(bias);
    DeviceBuffer ids(tokens * kTop * sizeof(std::int32_t)), weights(tokens * kTop * sizeof(float));
    DeviceBuffer routing(ops::gguf::moe_routing_bytes(kExperts, tokens * kTop));
    Tensor input(scores.p, DType::FP32, {kExperts, tokens});
    Tensor selection_bias(correction.p, DType::FP32, {kExperts});
    Tensor chosen(ids.p, DType::I32, {kTop, tokens});
    Tensor routed(weights.p, DType::FP32, {kTop, tokens});
    const bool routes_sorted = models::hyv3::route_moe(input, selection_bias, kTop, kRouterScale,
                                                       chosen, routed, routing.p, nullptr);
    cuda_synchronize();
    if (routes_sorted != (tokens <= 12)) {
        std::cerr << "HYV3 route_moe T=" << tokens << " fused=" << routes_sorted
                  << ", expected " << (tokens <= 12) << '\n';
        return 1;
    }
    const auto indices = from_device_i32(ids, tokens * kTop);
    const auto actual  = from_device_f32(weights, tokens * kTop);
    std::vector<double> expected(tokens * kTop);
    for (int t = 0; t < tokens; ++t) {
        std::array<double, kExperts> probability{};
        std::array<int, kExperts> rank{};
        std::iota(rank.begin(), rank.end(), 0);
        for (int e = 0; e < kExperts; ++e) {
            const double p = 1.0 / (1.0 + std::exp(-double(logits[t * kExperts + e])));
            probability[e] = p < std::numeric_limits<float>::min() ? 0.0 : p;
        }
        std::stable_sort(rank.begin(), rank.end(), [&](int a, int b) {
            return probability[a] + bias[a] > probability[b] + bias[b];
        });
        double sum = 0.0;
        for (int k = 0; k < kTop; ++k) {
            if (indices[t * kTop + k] != rank[k]) {
                std::cerr << "HYV3 token " << t << " slot " << k << " got expert "
                          << indices[t * kTop + k] << ", expected " << rank[k] << '\n';
                return 1;
            }
            sum += probability[rank[k]];
        }
        for (int k = 0; k < kTop; ++k) {
            expected[t * kTop + k] = sum == 0.0 ? 0.0 : kRouterScale * probability[rank[k]] / sum;
        }
    }
    const int failed = verify_reduction("HYV3 top-8 weights", actual, expected, kRouterWeights);
    if (failed) { return failed; }
    const int routing_failed = check_routing_arrays(tokens, ids, routing.p, routes_sorted);
    if (routing_failed) { return routing_failed; }
    // The expert-sum oracle is unrelated to routing; keep it at the widths that exercise its
    // vector and matrix branches without materialising a 2048-token pair plane.
    return tokens <= 32 ? check_expert_sum(ids, weights, tokens) : 0;
}

int check_qk(const std::vector<std::int32_t>& position_host,
             float theta = static_cast<float>(kTheta)) {
    const auto tokens = static_cast<int>(position_host.size());
    auto q_host       = make_bf16(kD * kQ * tokens, 0);
    auto k_host       = make_bf16(kD * kKV * tokens, 23);
    // Low-energy heads distinguish the checkpoint's epsilon from the common 1e-6.
    for (auto* data : {&q_host, &k_host}) {
        for (int i = 0; i < kD; ++i) {
            (*data)[i] = f32_to_bf16(bf16_to_f32((*data)[i]) * 0x1p-9F);
        }
    }
    std::vector<float> q_gain(kD), k_gain(kD);
    for (int i = 0; i < kD; ++i) {
        q_gain[static_cast<std::size_t>(i)] = 0.75F + float(i % 17) * 0.015F;
        k_gain[static_cast<std::size_t>(i)] = 0.85F + float(i % 13) * 0.012F;
    }
    DeviceBuffer q_device = to_device(q_host), k_device = to_device(k_host);
    DeviceBuffer qg_device = to_device(q_gain), kg_device = to_device(k_gain);
    DeviceBuffer pos_device = to_device(position_host);
    DeviceBuffer qout_device(q_host.size() * sizeof(std::uint16_t));
    DeviceBuffer kout_device(k_host.size() * sizeof(std::uint16_t));
    Tensor q(q_device.p, DType::BF16, {kD, kQ, tokens});
    Tensor k(k_device.p, DType::BF16, {kD, kKV, tokens});
    Tensor qg(qg_device.p, DType::FP32, {kD});
    Tensor kg(kg_device.p, DType::FP32, {kD});
    Tensor positions(pos_device.p, DType::I32, {tokens});
    Tensor qout(qout_device.p, DType::BF16, {kD, kQ, tokens});
    Tensor kout(kout_device.p, DType::BF16, {kD, kKV, tokens});
    models::hyv3::TextConfig config;
    config.head_dim            = kD;
    config.num_attention_heads = kQ;
    config.num_key_value_heads = kKV;
    config.rms_norm_eps        = static_cast<float>(kEps);
    config.rope_theta          = theta;
    models::hyv3::prepare_qk(config, positions, q, k, qg, kg, qout, kout, nullptr);
    cuda_synchronize();
    const auto label = " at T=" + std::to_string(tokens);
    int failures =
        verify_reduction("HYV3 Q 32 heads" + label, from_device_bf16(qout_device, q_host.size()),
                         qk_oracle(q_host, q_gain, kQ, position_host, theta), kHyv3QkCriterion);
    failures +=
        verify_reduction("HYV3 K 4 heads" + label, from_device_bf16(kout_device, k_host.size()),
                         qk_oracle(k_host, k_gain, kKV, position_host, theta), kHyv3QkCriterion);
    if (failures != 0) { return failures; }
    // The separate Ops are the reference the fused launch must reproduce byte for byte: the normed
    // row's BF16 values are the same, and the rotation reads and writes those same bytes.
    DeviceBuffer qref_device(q_host.size() * sizeof(std::uint16_t));
    DeviceBuffer kref_device(k_host.size() * sizeof(std::uint16_t));
    Tensor qref(qref_device.p, DType::BF16, {kD, kQ, tokens});
    Tensor kref(kref_device.p, DType::BF16, {kD, kKV, tokens});
    ops::rmsnorm(q, qg, config.rms_norm_eps, false, qref, nullptr);
    ops::rmsnorm(k, kg, config.rms_norm_eps, false, kref, nullptr);
    ops::rope(positions, kD, config.rope_theta, qref, kref, nullptr);
    cuda_synchronize();
    const auto fused_q    = from_device<std::uint16_t>(qout_device.p, q_host.size());
    const auto separate_q = from_device<std::uint16_t>(qref_device.p, q_host.size());
    const auto fused_k    = from_device<std::uint16_t>(kout_device.p, k_host.size());
    const auto separate_k = from_device<std::uint16_t>(kref_device.p, k_host.size());
    for (const auto& row :
         {std::tuple{"query", &fused_q, &separate_q}, std::tuple{"key", &fused_k, &separate_k}}) {
        const bool same = *std::get<1>(row) == *std::get<2>(row);
        if (same) { continue; }
        const auto first = std::mismatch(std::get<1>(row)->begin(), std::get<1>(row)->end(),
                                         std::get<2>(row)->begin());
        std::cerr << "HYV3 fused " << std::get<0>(row) << " at T=" << tokens
                  << " differs from the separate Ops at element "
                  << (first.first - std::get<1>(row)->begin()) << " of "
                  << std::get<1>(row)->size() << '\n';
        ++failures;
    }
    return failures;
}
} // namespace

// Deterministic routing -> moe_sort_routes -> expert_middle_activation integration test.
// Verifies the fused matrix-route SwiGLU + quantize path at the tokens=16/17 boundary, with
// empty and hot experts produced by real route_moe + ties/bias, reproduces the explicit unfused
// FP32 ops::silu_mul -> BF16 middle -> quantize_moe_matrix_activation bytes exactly.
int check_expert_middle_activation(int tokens) {
    const int pairs = tokens * kTop;
    std::vector<float> logits(tokens * kExperts, -8.0F), bias(kExperts, 0.0F);
    // Force heavy concentration on a few experts, ties at the top-8 cutoff, and many empty experts.
    for (int e = 0; e < 4; ++e) { bias[e] = 2.0F; }
    for (int t = 0; t < tokens; ++t) {
        if (t % 3 == 0) {
            // Identical scores across experts 4..19 to trigger deterministic tie breaking.
            for (int e = 4; e < 20; ++e) { logits[t * kExperts + e] = 0.25F; }
        } else {
            for (int e = 0; e < 12; ++e) {
                logits[t * kExperts + ((e + t) % 24)] = 0.5F - 0.05F * float(e);
            }
        }
    }
    auto scores     = to_device(logits);
    auto correction = to_device(bias);
    DeviceBuffer ids(pairs * sizeof(std::int32_t));
    DeviceBuffer weights(pairs * sizeof(float));
    Tensor input(scores.p, DType::FP32, {kExperts, tokens});
    Tensor selection_bias(correction.p, DType::FP32, {kExperts});
    Tensor chosen(ids.p, DType::I32, {kTop, tokens});
    Tensor routed(weights.p, DType::FP32, {kTop, tokens});
    models::hyv3::route_moe(input, selection_bias, kTop, kRouterScale, chosen, routed, nullptr,
                            nullptr);

    DeviceBuffer routing_buf(ops::gguf::moe_routing_bytes(kExperts, pairs));
    const auto routing = ops::gguf::moe_sort_routes(static_cast<const std::int32_t*>(ids.p), pairs,
                                                    kExperts, routing_buf.p, nullptr);
    cuda_synchronize();

    // Confirm the deterministic fixture actually exercised both empty and hot experts.
    const auto active_count = from_device<std::int32_t>(routing.active_count, 1)[0];
    const auto bounds       = from_device<std::int32_t>(routing.bounds, kExperts + 1);
    int max_bucket          = 0;
    for (int e = 0; e < kExperts; ++e) {
        max_bucket = std::max(max_bucket, bounds[e + 1] - bounds[e]);
    }
    if (active_count <= 0 || active_count >= kExperts || max_bucket < 2) {
        std::cerr << "HYV3 middle activation fixture at T=" << tokens
                  << " did not produce empty+hot experts (active=" << active_count
                  << ", max_bucket=" << max_bucket << ")\n";
        return 1;
    }

    // Build interleaved [pairs][2 * kWidth] FP32 gate/up plus split contiguous gate/up planes.
    std::vector<float> gate_up(std::size_t(pairs) * 2 * kWidth);
    std::vector<float> gate_plane(std::size_t(pairs) * kWidth);
    std::vector<float> up_plane(std::size_t(pairs) * kWidth);
    fill_uniform(gate_up, 409 + tokens, -6.0F, 6.0F);
    for (int p = 0; p < pairs; ++p) {
        // Inject zeros and wider magnitudes on the first few entries of each pair.
        gate_up[std::size_t(p) * 2 * kWidth + 0]          = 0.0F;
        gate_up[std::size_t(p) * 2 * kWidth + kWidth + 0] = 3.5F;
        gate_up[std::size_t(p) * 2 * kWidth + 1]          = -20.0F;
        gate_up[std::size_t(p) * 2 * kWidth + kWidth + 1] = 1.25F;
        std::copy_n(gate_up.data() + std::size_t(p) * 2 * kWidth, kWidth,
                    gate_plane.data() + std::size_t(p) * kWidth);
        std::copy_n(gate_up.data() + std::size_t(p) * 2 * kWidth + kWidth, kWidth,
                    up_plane.data() + std::size_t(p) * kWidth);
    }
    auto gate_up_d    = to_device(gate_up);
    auto gate_plane_d = to_device(gate_plane);
    auto up_plane_d   = to_device(up_plane);
    DeviceBuffer middle_d(std::size_t(pairs) * kWidth * sizeof(std::uint16_t));
    Tensor gate_t(gate_plane_d.p, DType::FP32, {kWidth, pairs});
    Tensor up_t(up_plane_d.p, DType::FP32, {kWidth, pairs});
    Tensor middle_t(middle_d.p, DType::BF16, {kWidth, pairs});
    ops::silu_mul(gate_t, up_t, middle_t, nullptr);

    const std::size_t act_bytes = ops::gguf::moe_matrix_activation_bytes(kWidth, pairs);
    DeviceBuffer fused_d(act_bytes), ref_d(act_bytes);
    int failures = 0;
    for (const auto type :
         {ops::gguf::GgmlType::IQ2_S, ops::gguf::GgmlType::IQ3_S, ops::gguf::GgmlType::Q4_K}) {
        fused_d.fill(0);
        ref_d.fill(0);
        models::hyv3::expert_middle_activation(type, routing,
                                               static_cast<const float*>(gate_up_d.p), kWidth,
                                               pairs, fused_d.p, nullptr);
        const auto plan = ops::gguf::moe_matrix_activation(type, kWidth, false);
        ops::gguf::quantize_moe_matrix_activation(
            plan, static_cast<const __nv_bfloat16*>(middle_d.p), routing, pairs, 1, ref_d.p,
            nullptr);
        cuda_synchronize();
        const auto fused = from_device<std::uint8_t>(fused_d, act_bytes);
        const auto ref   = from_device<std::uint8_t>(ref_d, act_bytes);
        if (fused != ref) {
            const auto first = std::mismatch(fused.begin(), fused.end(), ref.begin());
            std::cerr << "HYV3 expert_middle_activation mismatch for ggml_type=" << int(type)
                      << " at T=" << tokens << " byte " << (first.first - fused.begin()) << " of "
                      << act_bytes << '\n';
            ++failures;
        }
    }
    return failures;
}

int main() {
    if (cuda_unavailable()) {
        std::cout << "hyv3 executor: SKIP (CUDA unavailable)\n";
        return 77;
    }
    int failures = check_qk({37});
    // Mixed lanes may reset or repeat a position within a compact prefill.
    failures += check_qk({63, 64, 65, 0, 2047, 2048, 64, 20479});
    // Twelve lanes, the decode batch, across the angle table's range.
    failures += check_qk({20479, 20479, 3, 2047, 100, 100, 0, 1, 2, 4095, 4096, 8192});
    // Every fused branch on both sides of the split dispatch threshold: the decode batches below
    // 256 tokens take the group blocks, 256 is the last split shape, and 257/2048 the original.
    {
        const std::vector<std::int32_t> boundary{0,    1,    2,    2047, 2048, 20479, 3,
                                                 4095, 4096, 8192, 20479, 5,   7};
        for (const int tokens : {1, 2, 3, 6, 11, 12, 13, 64, 256, 257, 2048}) {
            std::vector<std::int32_t> positions;
            positions.reserve(static_cast<std::size_t>(tokens));
            for (int i = 0; i < tokens; ++i) {
                positions.push_back(
                    i < static_cast<int>(boundary.size())
                        ? boundary[static_cast<std::size_t>(i)]
                        : static_cast<std::int32_t>((i * 131 + 17) % 20480));
            }
            failures += check_qk(positions);
        }
    }
    // The fused kernel's other table branch: the fixed 1e7 angles ops::rope uses at that theta.
    failures += check_qk({20479, 5, 1000, 3}, 1.0e7F);
    for (const int tokens : {1, 7, 8, 9, 32}) { failures += check_router_logits(tokens); }
    // The fused route+sort (<=12) and both two-kernel sorts (256 up to 32 tokens, 1024 wider)
    // across their boundaries, including the 13- and 33-token edges.
    for (const int tokens : {1, 2, 12, 13, 32, 33, 257, 2048}) {
        failures += check_routes(tokens);
    }
    for (const int tokens : {16, 17}) { failures += check_expert_middle_activation(tokens); }
    failures += check_router_tile_route();
    failures += check_ffn_residual_rounding();
    return failures == 0 ? 0 : 1;
}
