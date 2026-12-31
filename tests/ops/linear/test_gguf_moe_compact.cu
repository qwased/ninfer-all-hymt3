// The compact vector expert kernels (ops/linear/gguf/ggml_bridge_compact.cuh) at HYV3's expert
// shapes (IQ2_S gate/up 768 x 2048, IQ3_S and Q4_K down 2048 x 768), against the generic vector
// MoE kernels they replace: the gated BF16 middles and the weighted fixed-point sums must be the
// generic kernels' bytes for byte at chunks 1 and 2, with per-expert pair counts that leave partial
// T-pair visits, and with the experts listed in an order the sort did not produce.

#include "core/device_buffer.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/ggml_bridge_compact.cuh"
#include "ops/linear/gguf/ggml_bridge_vec_launch.cuh"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/moe_experts/gguf_expert_cpu.h"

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
namespace ops = ninfer::ops;
using ninfer::DeviceBuffer;
using ninfer::QType;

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

void fill_blocks(std::vector<std::uint8_t>& bytes, std::uint32_t seed, std::size_t block_bytes) {
    for (std::uint8_t& b : bytes) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        b = static_cast<std::uint8_t>(seed >> 16);
    }
    // The block's binary16 factors stay small and positive, as a quantizer writes them: d of every
    // block, and Q4_K's dmin in bytes 2-3.
    for (std::size_t at = 0; at + block_bytes <= bytes.size(); at += block_bytes) {
        const __half d = __float2half(0.0003f + 0.000001f * (bytes[at] % 97));
        std::memcpy(bytes.data() + at, &d, sizeof(d));
        if (block_bytes == 144) {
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

// Bounds are indexed by expert [0..experts] as consumed by compact_expert_kernel; active lists
// only non-empty experts in shuffled order so inactive CTAs and mid-T odd tails are both tested.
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

Tables make_tables(std::size_t experts, std::size_t per_expert_bytes, std::size_t block_bytes,
                  std::uint32_t seed) {
    Tables t;
    t.blocks.resize(experts);
    t.banks.reserve(experts);
    std::vector<const void*> table(experts);
    for (std::size_t e = 0; e < experts; ++e) {
        t.blocks[e].resize(per_expert_bytes);
        fill_blocks(t.blocks[e], seed + std::uint32_t(e) * 7919u, block_bytes);
        t.banks.emplace_back(per_expert_bytes);
        t.banks.back().copy_from_host(t.blocks[e].data(), per_expert_bytes);
        table[e] = t.banks.back().p;
    }
    t.pointers = DeviceBuffer(experts * sizeof(void*));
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

// The expert that serves each global pair, as the sorted routing grouped them.
std::vector<int> expert_of(const Routing& routing, int pairs) {
    std::vector<int> owner(std::size_t(pairs), -1);
    for (std::size_t e = 0; e + 1 < routing.bounds.size(); ++e) {
        for (int at = routing.bounds[e]; at < routing.bounds[e + 1]; ++at) {
            owner[std::size_t(routing.sorted[std::size_t(at)])] = int(e);
        }
    }
    return owner;
}

// The fused gate/up product at HYV3's 768 x 2048 experts: `tokens` q8 activation columns, eight
// routed pairs a token.
void up_case(int tokens, int experts, int chunk, RoutingMode mode) {
    using D = vec::Decoder<GGML_TYPE_IQ2_S>;
    constexpr int kRows = 768, kK = 2048, kPerToken = 8;
    const std::int64_t row_bytes = std::int64_t(kK / 256) * D::kBlockBytes;
    const std::int64_t per_expert = std::int64_t(kRows) * row_bytes;
    const int pairs = tokens * kPerToken;

    std::mt19937 rng(0xC0FFEEu + std::uint32_t(tokens) * 31u + std::uint32_t(chunk) +
                     std::uint32_t(mode) * 101u);
    Tables first  = make_tables(experts, per_expert, D::kBlockBytes, 0x1234u);
    Tables second = make_tables(experts, per_expert, D::kBlockBytes, 0x9ABCu);
    const Routing routing = routing_for(pairs, experts, mode, rng);

    DeviceBuffer bounds(routing.bounds.size() * 4), sorted(routing.sorted.size() * 4),
        active(routing.active.size() * 4), count(4);
    bounds.copy_from_host(routing.bounds.data(), routing.bounds.size() * 4);
    sorted.copy_from_host(routing.sorted.data(), routing.sorted.size() * 4);
    active.copy_from_host(routing.active.data(), routing.active.size() * 4);
    count.copy_from_host(routing.active_count.data(), 4);

    const std::size_t activation_bytes = gguf::vector_activation_bytes(kK, tokens);
    std::vector<std::int8_t> qs(activation_bytes);
    for (auto& v : qs) { v = static_cast<std::int8_t>(int(rng() % 255) - 127); }
    for (std::size_t i = 0; i < std::size_t(tokens) * (kK / 32); ++i) {
        const __half2 scale = __floats2half2_rn(0.004f + 0.0001f * float(rng() % 10),
                                                float(int(rng() % 99) - 49) * 0.05f);
        std::memcpy(qs.data() + tokens * kK + i * 4, &scale, 4);
    }
    DeviceBuffer activation(activation_bytes);
    activation.copy_from_host(qs.data(), activation_bytes);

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
    args.qs           = static_cast<const std::int8_t*>(activation.p);
    args.ds = reinterpret_cast<const half2*>(static_cast<const std::int8_t*>(activation.p) +
                                             tokens * kK);
    args.activation = static_cast<int>(gguf::GateActivation::Silu);

    DeviceBuffer compact(std::size_t(pairs) * kRows * 2), generic(compact.bytes);
    args.out_bf16 = static_cast<__nv_bfloat16*>(compact.p);
    require(detail::compact_expert_product(gguf::GgmlType::IQ2_S, args, experts, chunk, nullptr),
            "the compact gate/up kernel declined its shape");
    check(cudaGetLastError(), "compact gate/up launch");
    args.out_bf16 = static_cast<__nv_bfloat16*>(generic.p);
    detail::moe_launch<GGML_TYPE_IQ2_S>(args, experts, chunk, true, nullptr);
    check(cudaDeviceSynchronize(), "gate/up products");

    std::vector<__nv_bfloat16> got(std::size_t(pairs) * kRows), want(got.size());
    compact.copy_to_host(got.data(), got.size() * 2);
    generic.copy_to_host(want.data(), want.size() * 2);
    compare(("gate/up tokens " + std::to_string(tokens) + " chunk " + std::to_string(chunk) +
             " " + mode_name(mode))
                .c_str(),
            got, want);

    // The CPU's scalar rows of the same quantized activation are the independent oracle; the
    // compact kernel must produce their SWIGLU bits for every checked pair.
    const std::vector<int> owner = expert_of(routing, pairs);
    const auto* scales = reinterpret_cast<const std::uint16_t*>(
        qs.data() + gguf::vector_activation_scales_offset(kK, tokens));
    for (int p = 0; p < pairs; ++p) {
        const int column = p / kPerToken;
        ops::GgufCpuActivation in(1, kK);
        in.load_q8_1(QType::GGUF_IQ2_S, qs.data(), scales, std::vector<int>{column});
        const auto& bank = first.blocks[std::size_t(owner[std::size_t(p)])];
        const auto& up_bank = second.blocks[std::size_t(owner[std::size_t(p)])];
        std::vector<float> g(kRows), u(kRows);
        ops::gguf_cpu_rows({QType::GGUF_IQ2_S, bank.data(), row_bytes, kRows, kK}, in, 0, kRows,
                           g.data(), kRows, ops::GgufCpuBackend::Scalar);
        ops::gguf_cpu_rows({QType::GGUF_IQ2_S, up_bank.data(), row_bytes, kRows, kK}, in, 0, kRows,
                           u.data(), kRows, ops::GgufCpuBackend::Scalar);
        std::vector<std::uint16_t> mb(kRows);
        ops::gguf_cpu_swiglu_bf16(g.data(), u.data(), kRows, mb.data(), ops::GgufCpuBackend::Scalar);
        require(std::memcmp(&got[std::size_t(p) * kRows], mb.data(), std::size_t(kRows) * 2) == 0,
                "a compact gate/up pair differs from the CPU's SWIGLU");
    }
}

// The weighted down product at HYV3's 2048 x 768 experts: `pairs` q8 activation columns, their
// fixed-point sums accumulated by token.
template <ggml_type device_type>
void down_case(gguf::GgmlType type, int tokens, int experts, int chunk, RoutingMode mode) {
    using D = vec::Decoder<device_type>;
    constexpr int kRows = 2048, kK = 768;
    const std::int64_t row_bytes = std::int64_t(kK / 256) * D::kBlockBytes;
    const std::int64_t per_expert = std::int64_t(kRows) * row_bytes;
    const int pairs = tokens * 8;

    std::mt19937 rng(0xD00Du + std::uint32_t(tokens) * 37u + std::uint32_t(chunk) +
                     std::uint32_t(mode) * 101u);
    Tables table = make_tables(experts, per_expert, D::kBlockBytes, 0x5678u);
    const Routing routing = routing_for(pairs, experts, mode, rng);

    DeviceBuffer bounds(routing.bounds.size() * 4), sorted(routing.sorted.size() * 4),
        active(routing.active.size() * 4), count(4);
    bounds.copy_from_host(routing.bounds.data(), routing.bounds.size() * 4);
    sorted.copy_from_host(routing.sorted.data(), routing.sorted.size() * 4);
    active.copy_from_host(routing.active.data(), routing.active.size() * 4);
    count.copy_from_host(routing.active_count.data(), 4);

    const std::size_t activation_bytes = gguf::vector_activation_bytes(kK, pairs);
    std::vector<std::int8_t> qs(activation_bytes);
    for (auto& v : qs) { v = static_cast<std::int8_t>(int(rng() % 255) - 127); }
    for (std::size_t i = 0; i < std::size_t(pairs) * (kK / 32); ++i) {
        const __half2 scale = __floats2half2_rn(0.004f + 0.0001f * float(rng() % 10),
                                                float(int(rng() % 99) - 49) * 0.05f);
        std::memcpy(qs.data() + pairs * kK + i * 4, &scale, 4);
    }
    DeviceBuffer activation(activation_bytes);
    activation.copy_from_host(qs.data(), activation_bytes);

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
    args.qs           = static_cast<const std::int8_t*>(activation.p);
    args.ds = reinterpret_cast<const half2*>(static_cast<const std::int8_t*>(activation.p) +
                                             pairs * kK);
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
    compare(("down tokens " + std::to_string(tokens) + " chunk " + std::to_string(chunk) +
             " " + mode_name(mode))
                .c_str(),
            got, want);

    // The CPU's scalar down rows and weighted fixed-point sums, from the same quantized activation.
    const std::vector<int> owner = expert_of(routing, pairs);
    const auto* scales = reinterpret_cast<const std::uint16_t*>(
        qs.data() + gguf::vector_activation_scales_offset(kK, pairs));
    std::vector<unsigned long long> oracle(got.size(), 0);
    const QType cpu_format = type == gguf::GgmlType::IQ3_S ? QType::GGUF_IQ3_S : QType::GGUF_Q4_K;
    for (int p = 0; p < pairs; ++p) {
        ops::GgufCpuActivation in(1, kK);
        in.load_q8_1(cpu_format, qs.data(), scales, std::vector<int>{p});
        const auto& bank = table.blocks[std::size_t(owner[std::size_t(p)])];
        std::vector<float> u(kRows);
        ops::gguf_cpu_rows({cpu_format, bank.data(), row_bytes, kRows, kK}, in, 0, kRows, u.data(),
                           kRows, ops::GgufCpuBackend::Scalar);
        for (int r = 0; r < kRows; ++r) {
            oracle[std::size_t(p / 8) * kRows + r] += ops::fixed_product(
                u[std::size_t(r)], weights[std::size_t(p)]);
        }
    }
    require(std::memcmp(got.data(), oracle.data(), got.size() * 8) == 0,
            "a compact down product differs from the CPU's weighted rows");
}

void run_suite(int tokens, int experts, int chunk, RoutingMode mode) {
    up_case(tokens, experts, chunk, mode);
    down_case<GGML_TYPE_IQ3_S>(gguf::GgmlType::IQ3_S, tokens, experts, chunk, mode);
    down_case<GGML_TYPE_Q4_K>(gguf::GgmlType::Q4_K, tokens, experts, chunk, mode);
}

} // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::printf("gguf_moe_compact: no CUDA device, skipped\n");
            return 0;
        }
        // Eleven, twelve and sixteen lanes cover pairs=88 just below the IQ3_S pairs>=96 gate,
        // pairs=96 and the p.pairs == 128 compact ceiling; one lane exercises the
        // chunk == 1 && p.pairs <= 8 branch. 128 experts at 16 tokens fill active_count == 128.
        for (const int chunk : {1, 2}) {
            run_suite(11, 16, chunk, RoutingMode::Uniform);
            run_suite(12, 16, chunk, RoutingMode::Uniform);
            run_suite(16, 16, chunk, RoutingMode::Uniform);
            run_suite(1, 8, chunk, RoutingMode::Uniform);
        }
        run_suite(16, 128, 2, RoutingMode::Uniform);
        run_suite(12, 16, 2, RoutingMode::SkewedOddTail);
        run_suite(16, 16, 1, RoutingMode::SkewedOddTail);
        run_suite(12, 16, 2, RoutingMode::SingleExpert);
        run_suite(16, 16, 2, RoutingMode::SingleExpert);
        std::printf("gguf_moe_compact: OK\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "gguf_moe_compact: %s\n", error.what());
        return 1;
    }
}
