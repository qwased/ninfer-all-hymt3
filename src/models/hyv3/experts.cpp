#include "models/hyv3/experts.h"

#include "core/layout.h"
#include "models/hyv3/moe_ops.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninfer::models::hyv3 {
namespace {
namespace gguf = ops::gguf;

constexpr int kHidden = 2048, kWidth = 768, kExperts = 128, kTopK = 8;
constexpr int kPointers = 3 * kExperts;

void require_width(int tokens) {
    if (tokens < 1 || tokens > 2048) {
        throw std::invalid_argument("HYV3 expert workspace requires 1..2048 tokens");
    }
}

void require_matrix(const Tensor& t, DType type, int n, int tokens) {
    if (!t.data || t.dtype != type || !t.is_contiguous() || t.ne[0] != n || t.ne[1] != tokens ||
        t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument("HYV3 expert input shape or type mismatch");
    }
}

std::int64_t row_bytes(QType type, int k) {
    const auto block = gguf_block_shape(type);
    if (!block.elements || k % block.elements) {
        throw std::invalid_argument("HYV3 expert row must contain whole GGML blocks");
    }
    return std::int64_t(k / block.elements) * block.bytes;
}

// Identical dry runs and allocations for the vector and matrix routes. Separate structs make each
// route's buffers non-nullable and unaddressable from the other path. Matrix products are serial:
// the two activations can share storage, as can the gate/up and down FP32 results.
struct VectorScratch {
    __nv_bfloat16* middle;
    unsigned long long* fixed;
    void* activation;
    void* middle_activation;

    template <class Arena>
    VectorScratch(Arena& arena, int tokens) {
        const int pairs  = tokens * kTopK;
        const auto alloc = [&](std::size_t n) { return arena.alloc_bytes(n).data; };
        fixed =
            static_cast<unsigned long long*>(alloc(std::size_t(tokens) * kHidden * sizeof(*fixed)));
        middle = static_cast<__nv_bfloat16*>(
            alloc(std::size_t(pairs) * kWidth * sizeof(__nv_bfloat16)));
        activation        = alloc(gguf::vector_activation_bytes(kHidden, tokens));
        middle_activation = alloc(gguf::vector_activation_bytes(kWidth, pairs));
    }
};

struct MatrixScratch {
    unsigned long long* fixed;
    void* activation;
    float* rows;

    template <class Arena>
    MatrixScratch(Arena& arena, int tokens) {
        const int pairs  = tokens * kTopK;
        const auto alloc = [&](std::size_t n) { return arena.alloc_bytes(n).data; };
        fixed =
            static_cast<unsigned long long*>(alloc(std::size_t(tokens) * kHidden * sizeof(*fixed)));
        // The matrix route reads the middle values inside the gate/up product's rows, so it writes
        // no plane.
        activation = alloc(std::max(gguf::moe_matrix_activation_bytes(kHidden, pairs),
                                    gguf::moe_matrix_activation_bytes(kWidth, pairs)));
        rows       = static_cast<float*>(
            alloc(std::size_t(pairs) * std::max(kHidden, 2 * kWidth) * sizeof(float)));
    }
};

} // namespace

struct Experts::Layer {
    gguf::GgmlType gate_up_type, down_type;
    gguf::MoeTable gate, up, gate_up, down;
    bool matrix;
};

std::size_t Experts::workspace_bytes(int max_tokens) {
    require_width(max_tokens);
    WorkspaceLayoutBuilder layout;
    {
        auto scope = layout.scope();
        (void)VectorScratch(layout, max_tokens);
    }
    if (max_tokens > gguf::kMaxVectorColumns) { (void)MatrixScratch(layout, max_tokens); }
    return layout.peak_bytes();
}

std::size_t Experts::table_bytes(const Parameters& p) {
    if (p.expert_residency != ExpertResidency::Device) { return 0; }
    return (p.blocks.size() - p.config.dense_layers) * kPointers * sizeof(void*);
}

Experts::Experts(const Parameters& p, DeviceContext& device, int max_tokens,
                 ExpertDeliveryOptions options)
    : stream_(device.stream), dense_layers_(p.config.dense_layers), max_tokens_(max_tokens) {
    require_width(max_tokens);
    if (device.size() != 1 || p.blocks.size() <= dense_layers_ || p.config.hidden_size != kHidden ||
        p.config.moe_intermediate_size != kWidth || p.config.num_experts != kExperts ||
        p.config.top_k_experts != kTopK || options.cpu.products) {
        throw std::invalid_argument("HYV3 requires 128 experts of width 768 on one GPU");
    }
    const auto count    = p.blocks.size() - dense_layers_;
    const bool streamed = p.expert_residency != ExpertResidency::Device;
    if (p.expert_banks.size() != (streamed ? count : 0)) {
        throw std::invalid_argument("HYV3 expert banks do not match their placement");
    }

    std::vector<const void*> resident;
    if (streamed) {
        std::vector<ExpertDeliveryLayer> sources;
        sources.reserve(count);
        for (const auto& bank : p.expert_banks) { sources.push_back(bank.source); }
        options.pair_capacity = max_tokens * kTopK;
        options.top_k         = kTopK;
        options.device_waits  = false; // Host and disk use eager execution.
        delivery_             = std::make_unique<ExpertDelivery>(
            device.rank(0),
            std::vector<std::filesystem::path>(p.expert_files.begin(), p.expert_files.end()),
            std::move(sources), options);
    } else {
        if (options.cache_bytes) {
            throw std::invalid_argument("HYV3 expert cache requires host or disk residency");
        }
        tables_ = DeviceBuffer(table_bytes(p));
        resident.resize(count * kPointers);
    }

    layers_.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& block = p.blocks[i + dense_layers_];
        if (!block.moe || block.moe->resident.has_value() == streamed) {
            throw std::invalid_argument("HYV3 incomplete routed expert binding");
        }
        const auto& bank     = block.moe->resident;
        const auto gu        = bank ? bank->gate_up.qtype : p.expert_banks[i].gate_up;
        const auto dn        = bank ? bank->down.qtype : p.expert_banks[i].down;
        const auto gu_stride = row_bytes(gu, kHidden), dn_stride = row_bytes(dn, kWidth);
        const auto gu_type = ops::detail::gguf_type(gu), dn_type = ops::detail::gguf_type(dn);
        const void* const* table = nullptr;
        if (bank) {
            const auto* gate_up = static_cast<const std::byte*>(bank->gate_up.qdata);
            const auto* down    = static_cast<const std::byte*>(bank->down.qdata);
            if (bank->gate_up.n != kExperts * 2 * kWidth || bank->gate_up.k != kHidden ||
                bank->down.n != kExperts * kHidden || bank->down.k != kWidth ||
                reinterpret_cast<std::uintptr_t>(gate_up) % 16 ||
                reinterpret_cast<std::uintptr_t>(down) % 16) {
                throw std::invalid_argument("HYV3 resident expert geometry or alignment mismatch");
            }
            auto* pointers = resident.data() + i * kPointers;
            for (int e = 0; e < kExperts; ++e) {
                pointers[e]                = gate_up + e * (2 * kWidth * gu_stride);
                pointers[kExperts + e]     = gate_up + (2 * e + 1) * kWidth * gu_stride;
                pointers[2 * kExperts + e] = down + e * kHidden * dn_stride;
            }
            table = static_cast<const void* const*>(tables_.p) + i * kPointers;
        } else {
            table = delivery_->tables(i);
            for (int alias = 0; alias < 3; ++alias) {
                if (!delivery_->alias_aligned(i, alias, 16)) {
                    throw std::invalid_argument("HYV3 streamed expert alignment mismatch");
                }
            }
        }
        layers_.push_back({gu_type,
                           dn_type,
                           {table, gu_stride, kWidth, kHidden, true},
                           {table + kExperts, gu_stride, kWidth, kHidden, true},
                           {table, gu_stride, 2 * kWidth, kHidden, true},
                           {table + 2 * kExperts, dn_stride, kHidden, kWidth, true},
                           gguf::moe_matrix_supported(gu_type, 2 * kWidth, kHidden, false, false) &&
                               gguf::moe_matrix_supported(dn_type, kHidden, kWidth, false, false)});
    }
    if (!streamed) { tables_.copy_from_host(resident.data(), tables_.bytes); }
}

Experts::~Experts() = default;

void Experts::begin(std::size_t layer, const Tensor& ids) {
    if (!delivery_) { return; }
    if (pending_ || layer < dense_layers_ || layer - dense_layers_ >= layers_.size() ||
        ids.ne[1] < 1 || ids.ne[1] > max_tokens_) {
        throw std::invalid_argument("HYV3 invalid expert delivery request");
    }
    require_matrix(ids, DType::I32, kTopK, ids.ne[1]);
    pending_ =
        Pending{layer, ids.data, ids.ne[1],
                delivery_->begin(layer - dense_layers_, static_cast<const std::int32_t*>(ids.data),
                                 ids.ne[1] * kTopK, stream_)};
}

void Experts::run(std::size_t layer, const Tensor& input, const Tensor& ids, const Tensor& weights,
                  const Tensor& shared, Tensor& residual, void* routing_workspace,
                  bool routes_sorted, DeviceArena& workspace, const void* quantized_input) {
    const int tokens = input.ne[1];
    if (layer < dense_layers_ || layer - dense_layers_ >= layers_.size() || tokens < 1 ||
        tokens > max_tokens_) {
        throw std::invalid_argument("HYV3 invalid expert layer or token count");
    }
    if (routing_workspace == nullptr) {
        throw std::invalid_argument("HYV3 expert routing workspace is missing");
    }
    require_matrix(input, DType::BF16, kHidden, tokens);
    require_matrix(ids, DType::I32, kTopK, tokens);
    require_matrix(weights, DType::FP32, kTopK, tokens);
    require_matrix(shared, DType::FP32, kHidden, tokens);
    require_matrix(residual, DType::BF16, kHidden, tokens);
    if (delivery_ && !pending_) { begin(layer, ids); }
    if (pending_ &&
        (pending_->layer != layer || pending_->ids != ids.data || pending_->tokens != tokens)) {
        throw std::logic_error("HYV3 expert delivery and execution disagree");
    }

    const auto& p     = layers_[layer - dense_layers_];
    // Each expert sees only a fraction of the batch. A vector pass can take
    // multiple chunks of a sorted expert's rows before advancing to the next one.
    const bool matrix = tokens > 16 && p.matrix;
    const int pairs = tokens * kTopK, active = std::min(pairs, kExperts);
    const auto* x      = static_cast<const __nv_bfloat16*>(input.data);
    const auto* routes = static_cast<const std::int32_t*>(ids.data);
    const auto* scales = static_cast<const float*>(weights.data);
    auto scope         = workspace.scope();
    unsigned long long* fixed = nullptr;
    if (matrix) {
        MatrixScratch work(workspace, tokens);
        fixed = work.fixed;
        const auto routing = gguf::moe_sort_routes(routes, pairs, kExperts, routing_workspace,
                                                   stream_);
        gguf::quantize_moe_matrix_activation(
            gguf::moe_matrix_activation(p.gate_up_type, kHidden, false), x, routing, pairs, kTopK,
            work.activation, stream_);
        if (delivery_) { delivery_->await(stream_); }
        gguf::moe_matrix_product(p.gate_up_type, p.gate_up, routing, active, pairs, false,
                                 work.activation, work.rows, stream_);
        expert_middle_activation(p.down_type, routing, work.rows, kWidth, pairs, work.activation,
                                 stream_);
        gguf::moe_matrix_product(p.down_type, p.down, routing, active, pairs, false,
                                 work.activation, work.rows, stream_);
        gguf::moe_weighted_rows(work.rows, routes, scales, tokens, kTopK, kHidden, work.fixed,
                                stream_);
    } else {
        VectorScratch work(workspace, tokens);
        fixed = work.fixed;
        const auto routing = routes_sorted
                                 ? gguf::moe_sorted_routes(routing_workspace, pairs, kExperts)
                                 : gguf::moe_sort_routes(routes, pairs, kExperts,
                                                         routing_workspace, stream_);
        CUDA_CHECK(cudaMemsetAsync(work.fixed, 0,
                                   std::size_t(tokens) * kHidden * sizeof(*work.fixed), stream_));
        void* vector_activation = work.activation;
        if (quantized_input != nullptr) {
            vector_activation = const_cast<void*>(quantized_input);
        } else {
            gguf::quantize_vector_activation(x, kHidden, tokens, nullptr, work.activation, stream_);
        }
        gguf::MoeOutput output;
        output.weighted    = work.fixed;
        output.weights     = scales;
        const int chunk    = tokens <= 1 ? 1 : 2;
        const auto project = [&](const gguf::MoeRouting& part) {
            gguf::moe_vector_swiglu(p.gate_up_type, p.gate, p.up, part, active, kTopK,
                                    vector_activation, tokens, work.middle, chunk, stream_);
            gguf::quantize_vector_activation(work.middle, kWidth, pairs, nullptr,
                                             work.middle_activation, stream_);
            gguf::moe_vector_product(p.down_type, p.down, part, active, 1, kTopK,
                                     work.middle_activation, pairs, output, chunk, stream_);
        };
        if (delivery_) {
            // Partition by expert only. Each active list borrows the full sort's
            // per-expert bounds, so the two stages add each signed term once.
            const auto stage = [&](const std::int32_t* list) {
                auto part         = routing;
                part.active_count = list;
                part.active       = list + 1;
                project(part);
            };
            // Quantization reads the entire middle, including pairs yet to arrive.
            CUDA_CHECK(cudaMemsetAsync(
                work.middle, 0, std::size_t(pairs) * kWidth * sizeof(*work.middle), stream_));
            stage(pending_->call.cached_experts);
            delivery_->await(stream_);
            stage(pending_->call.missing_experts);
        } else {
            project(routing);
        }
    }
    pending_.reset();
    ffn_residual(fixed, shared, residual, stream_);
}

ExpertDeliveryMemory Experts::memory() const noexcept {
    return delivery_ ? delivery_->memory() : ExpertDeliveryMemory{};
}

ExpertDeliveryStats Experts::stats() const {
    return delivery_ ? delivery_->stats() - start_ : ExpertDeliveryStats{};
}

void Experts::check() const {
    if (delivery_) { delivery_->check(); }
}

void Experts::prime() {
    if (delivery_) {
        delivery_->prime(nullptr);
        start_ = delivery_->stats();
    }
}

} // namespace ninfer::models::hyv3
