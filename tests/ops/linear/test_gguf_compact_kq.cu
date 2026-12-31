// The compact vector expert kernels' new routed formats: Q3_K and Q4_K gate/up, Q3_K and IQ2_S
// down, beside the existing IQ2_S gate/up and IQ3_S/Q4_K down. The compact products must be the
// generic vector MoE kernels' bytes for byte at HYV3's expert shapes (gate/up 768 x 2048, down
// 2048 x 768), at chunks 1 and 2, with per-expert pair counts that leave partial T-pair visits and
// with the active experts in an order the sort did not produce.
//
// Q4_K gate/up is not dispatched by compact_expert_product: on the RTX 5070 Ti it measured slower
// than the generic vector kernel at 2-12 tokens (see ggml_bridge_compact.cuh). The kernel is still
// checked here directly so the template stays parity-validated. Q3_K also has a separate
// profiled Blackwell single-token route, including a fallback for repeated experts.

#include "core/device_buffer.h"
#include "ops/common/device_route.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/ggml_bridge_compact.cuh"
#include "ops/linear/gguf/ggml_bridge_vec_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace gguf = ninfer::ops::gguf;
namespace detail = ninfer::ops::gguf::detail;
namespace vec = ninfer::ops::gguf::detail::vec;
using ninfer::DeviceBuffer;

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
}

void require(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

template <class T>
T* device(std::size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return p;
}

void fill_blocks(std::vector<std::uint8_t>& bytes, std::uint32_t seed, std::size_t block_bytes,
                 std::size_t d_offset, bool has_dmin) {
    for (std::uint8_t& b : bytes) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        b = static_cast<std::uint8_t>(seed >> 16);
    }
    for (std::size_t at = 0; at + block_bytes <= bytes.size(); at += block_bytes) {
        const __half d = __float2half(0.0003f + 0.000001f * (bytes[at] % 97));
        std::memcpy(bytes.data() + at + d_offset, &d, sizeof(d));
        if (has_dmin) {
            const __half dmin = __float2half(0.0001f);
            std::memcpy(bytes.data() + at + 2, &dmin, sizeof(dmin));
        }
    }
}

enum class RoutingMode { Uniform, SkewedOddTail, SingleExpert };

const char* mode_name(RoutingMode mode) {
    switch (mode) {
    case RoutingMode::Uniform: return "uniform";
    case RoutingMode::SkewedOddTail: return "skewed_odd";
    case RoutingMode::SingleExpert: return "single_expert";
    }
    return "unknown";
}

struct Routing {
    std::vector<std::int32_t> bounds, sorted, active, active_count;
};

Routing routing_for(int pairs, int experts, RoutingMode mode, std::mt19937& rng) {
    std::vector<int> counts(std::size_t(experts), 0);
    if (mode == RoutingMode::Uniform) {
        for (int p = 0; p < pairs; ++p) { counts[std::size_t(p % experts)]++; }
    } else if (mode == RoutingMode::SingleExpert) {
        counts[0] = pairs;
        std::shuffle(counts.begin(), counts.end(), rng);
    } else {
        const int heavy = std::min(pairs, (pairs / 2) | 1);
        counts[0] = heavy;
        int rem = pairs - heavy;
        int next_odd = 1;
        for (int e = 1; e < experts && rem > 0; ++e) {
            const int take = (e + 1 == experts) ? rem : std::min(rem, next_odd);
            counts[std::size_t(e)] = take;
            rem -= take;
            next_odd += 2;
        }
        if (rem > 0) { counts[0] += rem; }
        std::shuffle(counts.begin(), counts.end(), rng);
    }

    std::vector<int> pair_ids(static_cast<std::size_t>(pairs));
    std::iota(pair_ids.begin(), pair_ids.end(), 0);
    std::shuffle(pair_ids.begin(), pair_ids.end(), rng);

    Routing r;
    r.bounds.resize(std::size_t(experts) + 1);
    r.sorted.resize(std::size_t(pairs));
    int at = 0;
    for (int expert = 0; expert < experts; ++expert) {
        r.bounds[std::size_t(expert)] = at;
        for (int i = 0; i < counts[std::size_t(expert)]; ++i) {
            r.sorted[std::size_t(at)] = pair_ids[std::size_t(at)];
            ++at;
        }
        if (counts[std::size_t(expert)] > 0) { r.active.push_back(expert); }
    }
    r.bounds[std::size_t(experts)] = at;
    std::shuffle(r.active.begin(), r.active.end(), rng);
    r.active_count.push_back(int(r.active.size()));
    return r;
}

struct Tables {
    std::vector<std::vector<std::uint8_t>> blocks;
    std::vector<DeviceBuffer> banks;
    DeviceBuffer pointers;
};

Tables make_tables(int experts, std::size_t per_expert_bytes, std::size_t block_bytes,
                   std::size_t d_offset, bool has_dmin, std::uint32_t seed) {
    Tables t;
    t.blocks.resize(std::size_t(experts));
    t.banks.reserve(std::size_t(experts));
    std::vector<const void*> table(static_cast<std::size_t>(experts));
    for (int e = 0; e < experts; ++e) {
        t.blocks[std::size_t(e)].resize(per_expert_bytes);
        fill_blocks(t.blocks[std::size_t(e)], seed + std::uint32_t(e) * 7919u, block_bytes, d_offset,
                    has_dmin);
        t.banks.emplace_back(per_expert_bytes);
        t.banks.back().copy_from_host(t.blocks[std::size_t(e)].data(), per_expert_bytes);
        table[std::size_t(e)] = t.banks.back().p;
    }
    t.pointers = DeviceBuffer(std::size_t(experts) * sizeof(void*));
    t.pointers.copy_from_host(table.data(), table.size() * sizeof(void*));
    return t;
}

template <class T>
void compare(const char* name, const std::vector<T>& compact, const std::vector<T>& generic) {
    require(compact.size() == generic.size(), std::string(name) + ": size differs");
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < compact.size(); ++i) {
        wrong += std::memcmp(&compact[i], &generic[i], sizeof(T)) != 0 ? 1 : 0;
    }
    std::printf("  %s: %zu of %zu values differ\n", name, wrong, compact.size());
    require(wrong == 0, std::string(name) + " differs from the generic kernel");
}

const char* type_name(gguf::GgmlType type) {
    switch (type) {
    case gguf::GgmlType::IQ2_S: return "IQ2_S";
    case gguf::GgmlType::IQ3_S: return "IQ3_S";
    case gguf::GgmlType::Q3_K: return "Q3_K";
    case gguf::GgmlType::Q4_K: return "Q4_K";
    default: return "?";
    }
}

template <ggml_type device_type>
constexpr std::size_t d_offset() {
    return device_type == GGML_TYPE_Q3_K ? 108 : 0;
}

template <ggml_type device_type>
constexpr bool has_dmin() {
    return device_type == GGML_TYPE_Q4_K;
}

std::vector<std::int8_t> make_activation(int k, int columns, std::mt19937& rng) {
    const std::size_t bytes = (std::size_t(k) * columns + 15) / 16 * 16 +
                              std::size_t(columns) * (k / 32) * 4;
    std::vector<std::int8_t> qs(bytes);
    for (std::int8_t& v : qs) { v = static_cast<std::int8_t>(int(rng() % 255) - 127); }
    for (std::size_t i = 0; i < std::size_t(columns) * (k / 32); ++i) {
        const __half2 scale = __floats2half2_rn(0.004f + 0.0001f * float(rng() % 10),
                                                float(int(rng() % 99) - 49) * 0.05f);
        std::memcpy(qs.data() + std::size_t(columns) * k + i * 4, &scale, 4);
    }
    return qs;
}

// The fused gate/up product at HYV3's 768 x 2048 experts: `tokens` q8 activation columns, eight
// routed pairs a token. Check dispatch admission even when the compact schedule is unavailable.
template <ggml_type device_type>
void up_case(gguf::GgmlType type, int tokens, int experts, int chunk, RoutingMode mode,
             bool expect_compact = true) {
    using D = vec::Decoder<device_type>;
    constexpr int kRows = 768, kK = 2048, kPerToken = 8;
    const std::int64_t row_bytes = std::int64_t(kK / 256) * D::kBlockBytes;
    const std::int64_t per_expert = std::int64_t(kRows) * row_bytes;
    const int pairs = tokens * kPerToken;

    std::mt19937 rng(0xC0FFEEu + std::uint32_t(tokens) * 31u + std::uint32_t(chunk) +
                     std::uint32_t(mode) * 101u);
    Tables first = make_tables(experts, per_expert, D::kBlockBytes, d_offset<device_type>(),
                               has_dmin<device_type>(), 0x1234u);
    Tables second = make_tables(experts, per_expert, D::kBlockBytes, d_offset<device_type>(),
                                has_dmin<device_type>(), 0x9ABCu);
    const Routing routing = routing_for(pairs, experts, mode, rng);

    DeviceBuffer bounds(routing.bounds.size() * 4), sorted(routing.sorted.size() * 4),
        active(routing.active.size() * 4), count(4);
    bounds.copy_from_host(routing.bounds.data(), routing.bounds.size() * 4);
    sorted.copy_from_host(routing.sorted.data(), routing.sorted.size() * 4);
    active.copy_from_host(routing.active.data(), routing.active.size() * 4);
    count.copy_from_host(routing.active_count.data(), 4);

    const auto activation = make_activation(kK, tokens, rng);
    DeviceBuffer act(activation.size());
    act.copy_from_host(activation.data(), activation.size());

    detail::MoeVecArgs args{};
    args.first        = static_cast<const std::uint8_t* const*>(first.pointers.p);
    args.second       = static_cast<const std::uint8_t* const*>(second.pointers.p);
    args.row_bytes    = row_bytes;
    args.rows         = kRows;
    args.k            = kK;
    args.bounds       = static_cast<const std::int32_t*>(bounds.p);
    args.sorted       = static_cast<const std::int32_t*>(sorted.p);
    args.active       = static_cast<const std::int32_t*>(active.p);
    args.active_count = static_cast<const std::int32_t*>(count.p);
    args.column_group = kPerToken;
    args.per_token    = 1;
    args.pairs        = pairs;
    args.qs           = static_cast<const std::int8_t*>(act.p);
    args.ds = reinterpret_cast<const half2*>(static_cast<const std::int8_t*>(act.p) +
                                             std::size_t(tokens) * kK);
    args.activation = static_cast<int>(gguf::GateActivation::Silu);

    DeviceBuffer compact(std::size_t(pairs) * kRows * 2), generic(compact.bytes);
    args.out_bf16 = static_cast<__nv_bfloat16*>(compact.p);
    compact.fill(0xff);
    generic.fill(0);
    const bool admitted = detail::compact_expert_product(type, args, experts, chunk, nullptr);
    require(admitted == expect_compact, std::string(type_name(type)) + " gate/up admission mismatch");
    if (!admitted) {
        if constexpr (device_type == GGML_TYPE_Q4_K) {
            ninfer::pdl::launch_arch(dim3(kRows / 8, experts), 128, 0, nullptr,
                                     detail::compact_expert_kernel<device_type, true>, args);
        } else {
            return;
        }
    }
    check(cudaGetLastError(), "compact gate/up launch");
    args.out_bf16 = static_cast<__nv_bfloat16*>(generic.p);
    detail::moe_launch<device_type>(args, experts, chunk, true, nullptr);
    check(cudaDeviceSynchronize(), "gate/up products");

    std::vector<__nv_bfloat16> got(std::size_t(pairs) * kRows), want(got.size());
    compact.copy_to_host(got.data(), got.size() * 2);
    generic.copy_to_host(want.data(), want.size() * 2);
    compare(("gate/up " + std::string(type_name(type)) + " tokens " + std::to_string(tokens) +
             " chunk " + std::to_string(chunk) + " " + mode_name(mode))
                .c_str(),
            got, want);
}

// The weighted down product at HYV3's 2048 x 768 experts: `tokens` q8 activation columns, eight
// routed pairs a token.
template <ggml_type device_type>
void down_case(gguf::GgmlType type, int tokens, int experts, int chunk, RoutingMode mode) {
    using D = vec::Decoder<device_type>;
    constexpr int kRows = 2048, kK = 768;
    const std::int64_t row_bytes = std::int64_t(kK / 256) * D::kBlockBytes;
    const std::int64_t per_expert = std::int64_t(kRows) * row_bytes;
    const int pairs = tokens * 8;

    std::mt19937 rng(0xD00Du + std::uint32_t(tokens) * 37u + std::uint32_t(chunk) +
                     std::uint32_t(mode) * 101u);
    Tables table = make_tables(experts, per_expert, D::kBlockBytes, d_offset<device_type>(),
                               has_dmin<device_type>(), 0x5678u);
    const Routing routing = routing_for(pairs, experts, mode, rng);

    DeviceBuffer bounds(routing.bounds.size() * 4), sorted(routing.sorted.size() * 4),
        active(routing.active.size() * 4), count(4);
    bounds.copy_from_host(routing.bounds.data(), routing.bounds.size() * 4);
    sorted.copy_from_host(routing.sorted.data(), routing.sorted.size() * 4);
    active.copy_from_host(routing.active.data(), routing.active.size() * 4);
    count.copy_from_host(routing.active_count.data(), 4);

    const auto activation = make_activation(kK, pairs, rng);
    DeviceBuffer act(activation.size());
    act.copy_from_host(activation.data(), activation.size());

    std::vector<float> weights(static_cast<std::size_t>(pairs));
    for (float& w : weights) { w = 0.01f + 0.002f * float(rng() % 100); }
    DeviceBuffer device_weights(weights.size() * 4);
    device_weights.copy_from_host(weights.data(), weights.size() * 4);

    detail::MoeVecArgs args{};
    args.first        = static_cast<const std::uint8_t* const*>(table.pointers.p);
    args.second       = nullptr;
    args.row_bytes    = row_bytes;
    args.rows         = kRows;
    args.k            = kK;
    args.bounds       = static_cast<const std::int32_t*>(bounds.p);
    args.sorted       = static_cast<const std::int32_t*>(sorted.p);
    args.active       = static_cast<const std::int32_t*>(active.p);
    args.active_count = static_cast<const std::int32_t*>(count.p);
    args.column_group = 1;
    args.per_token    = 8;
    args.pairs        = pairs;
    args.qs           = static_cast<const std::int8_t*>(act.p);
    args.ds = reinterpret_cast<const half2*>(static_cast<const std::int8_t*>(act.p) +
                                             std::size_t(pairs) * kK);
    args.weights    = static_cast<const float*>(device_weights.p);
    args.activation = 0;

    DeviceBuffer compact(std::size_t(tokens) * kRows * 8), generic(compact.bytes);
    compact.fill(0);
    generic.fill(0);
    args.weighted = static_cast<unsigned long long*>(compact.p);
    require(detail::compact_expert_product(type, args, experts, chunk, nullptr),
            "the compact down kernel declined its shape");
    check(cudaGetLastError(), "compact down launch");
    args.weighted = static_cast<unsigned long long*>(generic.p);
    detail::moe_launch<device_type>(args, experts, chunk, false, nullptr);
    check(cudaDeviceSynchronize(), "down products");

    std::vector<unsigned long long> got(std::size_t(tokens) * kRows), want(got.size());
    compact.copy_to_host(got.data(), got.size() * 8);
    generic.copy_to_host(want.data(), want.size() * 8);
    compare(("down " + std::string(type_name(type)) + " tokens " + std::to_string(tokens) +
             " chunk " + std::to_string(chunk) + " " + mode_name(mode))
                .c_str(),
            got, want);
}

void run_suite(int tokens, int experts, int chunk, RoutingMode mode) {
    // The existing paths stay on their compact kernels.
    up_case<GGML_TYPE_IQ2_S>(gguf::GgmlType::IQ2_S, tokens, experts, chunk, mode);
    down_case<GGML_TYPE_IQ3_S>(gguf::GgmlType::IQ3_S, tokens, experts, chunk, mode);
    down_case<GGML_TYPE_Q4_K>(gguf::GgmlType::Q4_K, tokens, experts, chunk, mode);
    up_case<GGML_TYPE_Q3_K>(gguf::GgmlType::Q3_K, tokens, experts, chunk, mode,
                          tokens > 1 || chunk == 2);
    up_case<GGML_TYPE_Q4_K>(gguf::GgmlType::Q4_K, tokens, experts, chunk, mode, false);
    // New down paths.
    down_case<GGML_TYPE_Q3_K>(gguf::GgmlType::Q3_K, tokens, experts, chunk, mode);
    down_case<GGML_TYPE_IQ2_S>(gguf::GgmlType::IQ2_S, tokens, experts, chunk, mode);
}

} // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::printf("gguf_compact_kq: no CUDA device, skipped\n");
            return 77;
        }
        for (const int chunk : {1, 2}) {
            run_suite(1, 8, chunk, RoutingMode::Uniform);
            run_suite(12, 16, chunk, RoutingMode::Uniform);
            run_suite(16, 16, chunk, RoutingMode::Uniform);
        }
        run_suite(12, 16, 2, RoutingMode::SkewedOddTail);
        run_suite(16, 16, 2, RoutingMode::SkewedOddTail);
        run_suite(12, 16, 2, RoutingMode::SingleExpert);
        run_suite(16, 16, 2, RoutingMode::SingleExpert);
        const ninfer::ops::DeviceRouteForce single_pair(detail::kSinglePairQ3KUpRoute, "single_pair");
        for (const auto mode : {RoutingMode::Uniform, RoutingMode::SkewedOddTail, RoutingMode::SingleExpert}) {
            up_case<GGML_TYPE_Q3_K>(gguf::GgmlType::Q3_K, 1, 16, 1, mode,
                                  ninfer::ops::current_device_blackwell());
        }
        std::printf("gguf_compact_kq: OK\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "gguf_compact_kq: %s\n", error.what());
        return 1;
    }
}
