#include "models/hyv3/program.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device_launch.h"
#include "core/pinned_memory.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/qtype.h"
#include "models/hyv3/executor.h"
#include "models/hyv3/moe_ops.h"
#include "models/hyv3/experts.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/softmax_attention.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::hyv3 {
namespace {
constexpr std::uint32_t kShortContext = 256;
constexpr auto kPolicy                = ops::LinearPolicy::A16Only;

std::uint32_t pages(std::uint32_t tokens) {
    return tokens / kPagedKVPageSize + (tokens % kPagedKVPageSize != 0);
}

Tensor heads(const Tensor& x, int begin, int count, int nheads) {
    return Tensor(static_cast<std::byte*>(x.data) + std::size_t(begin) * 128 * nheads * 2,
                  DType::BF16, {128, nheads, count});
}

ops::GgufVectorInput dense_vector_input_form(const DenseParameters& d, int tokens) {
    const auto form = ops::gguf_vector_input(d.gate, tokens);
    if (form == ops::GgufVectorInput::None) { return form; }
    return ops::gguf_vector_input(d.up, tokens) == form ? form : ops::GgufVectorInput::None;
}

struct Scratch {
    TensorRegion inputs, residual, norm, norm_q8, query, key, value, nq, nk, attention, middle,
        shared, routes, route_weights, routing, router, last, final, logits;
    std::size_t bytes = 0;

    Scratch(const TextConfig& c, const ProgramOptions& o) {
        LayoutBuilder b;
        const int t = std::max(o.prefill_chunk, o.sequences), h = c.hidden_size;
        const auto tensor = [&](DType type, std::initializer_list<int> shape, const char* label) {
            return b.add_tensor(type, shape, 256, label);
        };
        inputs        = tensor(DType::I32, {2 * t + int(o.sequences)},
                               "HYV3 token, position and table row staging");
        residual      = tensor(DType::BF16, {h, t}, "HYV3 residual");
        norm          = tensor(DType::BF16, {h, t}, "HYV3 normalized input");
        norm_q8 = b.add_tensor(
            DType::I32,
            {static_cast<std::int32_t>(
                ops::gguf::vector_activation_bytes(h, static_cast<int>(o.sequences)) / 4)},
            256, "HYV3 normalized input q8");
        query         = tensor(DType::BF16, {128, 32, t}, "HYV3 Q");
        key           = tensor(DType::BF16, {128, 4, t}, "HYV3 K");
        value         = tensor(DType::BF16, {128, 4, t}, "HYV3 V");
        nq            = tensor(DType::BF16, {128, 32, t}, "HYV3 normalized Q");
        nk            = tensor(DType::BF16, {128, 4, t}, "HYV3 normalized K");
        attention     = tensor(DType::BF16, {128, 32, t}, "HYV3 attention");
        middle        = tensor(DType::BF16, {int(c.intermediate_size), t}, "HYV3 FFN middle");
        shared        = tensor(DType::FP32, {h, t}, "HYV3 shared expert");
        router        = tensor(DType::FP32, {128, t}, "HYV3 router logits");
        routes        = tensor(DType::I32, {8, t}, "HYV3 expert ids");
        route_weights = tensor(DType::FP32, {8, t}, "HYV3 expert weights");
        routing       = tensor(DType::I32, {int(ops::gguf::moe_routing_bytes(128, 8 * t) / 4)},
                               "HYV3 expert routing");
        last          = tensor(DType::BF16, {h, int(o.sequences)}, "HYV3 output rows");
        final         = tensor(DType::BF16, {h, int(o.sequences)}, "HYV3 final norm");
        // The release's enable_lm_head_fp32 keeps the FP32 sum of the BF16 operands
        // through greedy selection, logprobs and causal scoring.
        logits        = tensor(DType::FP32, {int(c.vocab_size), int(o.sequences)}, "HYV3 logits");
        bytes         = b.finish(256);
    }
};

std::size_t workspace_capacity(const Parameters& p, const ProgramOptions& o) {
    const int tokens  = std::max(o.prefill_chunk, o.sequences);
    std::size_t bytes = Experts::workspace_bytes(tokens);
    for (std::uint32_t width = 1; width <= o.sequences; ++width) {
        const auto attention = ops::causal_softmax_attention_workspace_capacity_bytes(
            {128, 32, 4}, o.storage, {1, o.max_context}, width, 1,
            width == 1 ? o.prefill_chunk : 1);
        bytes = std::max(bytes, attention);
    }
    const auto linear = [&](const Weight& w) {
        bytes = std::max(
            bytes, ops::linear_workspace_capacity_bytes(w.qtype, w.n, w.k, kPolicy, 1, tokens));
    };
    const auto dense = [&](const DenseParameters& d) {
        bytes =
            std::max(bytes, ops::linear_swiglu_pair_workspace_capacity_bytes(
                                d.gate.qtype, d.up.qtype, d.gate.n, d.gate.k, kPolicy, 1, tokens));
        linear(d.down);
    };
    // The vocabulary projection only processes the last token of each completed piece.
    bytes = std::max(bytes, ops::linear_workspace_capacity_bytes(p.output_head.qtype,
                                                                 p.output_head.n, p.output_head.k,
                                                                 kPolicy, 1, o.sequences));
    for (const auto& b : p.blocks) {
        for (const auto* w : {&b.query, &b.key, &b.value, &b.output}) { linear(*w); }
        if (b.dense) { dense(*b.dense); }
        if (b.moe) { dense(b.moe->shared); }
    }
    return bytes;
}

ProgramOptions validate(ProgramOptions o, const Parameters& p) {
    if (o.max_context == 0 || o.max_context > p.config.max_position_embeddings ||
        o.kv_capacity < kPagedKVPageSize || o.prefill_chunk == 0 || o.prefill_chunk > 2048 ||
        o.sequences == 0 || o.sequences > 64 || p.blocks.size() != 48 ||
        (o.storage != KvCacheStorage::Int8Group64 && o.storage != KvCacheStorage::BFloat16)) {
        throw std::invalid_argument("HYV3 Program requires context within training bounds, "
                                    "positive KV capacity, chunk 1..2048, sequences 1..64");
    }
    if (o.cuda_graphs && p.expert_residency != ExpertResidency::Device) {
        throw std::invalid_argument("HYV3 CUDA Graphs require device-resident experts");
    }
    if (o.kv_capacity % kPagedKVPageSize) {
        throw std::invalid_argument("HYV3 physical KV capacity must be a whole number of pages");
    }
    const auto pool_pages    = pages(o.kv_capacity);
    const auto context_pages = pages(o.max_context);
    if (o.prefix_cache_pages > pool_pages ||
        pool_pages - o.prefix_cache_pages < context_pages) {
        const auto active_pages = pool_pages - std::min(pool_pages, o.prefix_cache_pages);
        throw std::invalid_argument(
            "HYV3 KV capacity must leave one complete max-context sequence after the prefix "
            "reservation (needs " + std::to_string(context_pages) + " active pages, has " +
            std::to_string(active_pages) + ")");
    }
    return o;
}

struct KVLayout {
    DeviceKVPagePoolLayout pool;
    KVExecutionTableLayout table;
    std::size_t bytes;

    KVLayout(const Parameters& p, const ProgramOptions& options) {
        LayoutBuilder layout;
        KVPageGeometry geometry;
        const auto storage = paged_kv_storage_layout(options.storage, 128);
        for (std::size_t l = 0; l < p.blocks.size(); ++l) {
            for (const auto v : {storage.key, storage.value}) {
                geometry.planes.push_back({v.data_dtype, v.data_leading_extent, 4});
                if (v.has_scale()) {
                    geometry.planes.push_back({v.scale_dtype, v.scale_leading_extent, 4});
                }
            }
        }
        pool = plan_device_kv_page_pool(layout, {pages(options.kv_capacity), geometry});
        table =
            plan_kv_execution_tables(layout, {pages(options.max_context), int(options.sequences)});
        bytes = layout.finish(256);
    }
};
} // namespace

struct Program::Impl {
    struct Sequence {
        DeviceKVPageReservation reservation;
        KVExecutionRowLease row;
        std::vector<DeviceKVPageLease> pages;
        std::uint32_t position = 0, limit = 0;
        // The adopted prefix, below which truncate may not roll back.
        std::uint32_t prefix = 0;
    };

    // One cached prefix of whole 64-token page groups from position 0. Entries live in the
    // Program's KV pool; eviction returns their pages to the cache reservation.
    struct PrefixEntry {
        std::vector<TokenId> tokens;
        std::vector<DeviceKVPageLease> pages;
        std::uint64_t last_use = 0;
    };

    const Parameters& p;
    DeviceContext& device;
    const ProgramOptions options;
    Scratch scratch_layout;
    DeviceArena scratch, workspace;
    KVLayout kv_layout;
    DeviceArena kv;
    std::unique_ptr<DeviceKVPagePool> pool;
    std::unique_ptr<KVExecutionTablePool> tables;
    std::unique_ptr<Experts> experts;
    std::vector<Sequence> sequences;
    // The cache reservation is taken once at construction, so entry materialization can never
    // fail for lack of pool capacity; total entry pages stay within it.
    DeviceKVPageReservation prefix_reservation;
    std::vector<PrefixEntry> prefix_entries;
    std::uint64_t prefix_clock = 0;
    std::size_t pending_prefix = static_cast<std::size_t>(-1);
    PinnedHostBuffer input_staging;
    CudaCompletionEvent inputs_uploaded;
    std::uint32_t output_rows = 0;
    std::vector<DecodeGraphExecutable> graphs;

    Impl(const Parameters& operands, DeviceContext& d, ProgramOptions requested,
         std::unique_ptr<Experts> delivery)
        : p(operands), device(d), options(validate(requested, p)),
          scratch_layout(p.config, options), scratch(scratch_layout.bytes),
          workspace(workspace_capacity(p, options)), kv_layout(p, options), kv(kv_layout.bytes),
          experts(std::move(delivery)), sequences(options.sequences),
          input_staging(bind(scratch_layout.inputs).numel() * sizeof(std::int32_t)),
          inputs_uploaded(d) {
        if (device.size() != 1) { throw std::invalid_argument("HYV3 Program requires one GPU"); }
        const DeviceSpan backing{kv.base(), kv.capacity()};
        pool   = std::make_unique<DeviceKVPagePool>(backing, kv_layout.pool);
        tables = std::make_unique<KVExecutionTablePool>(backing, kv_layout.table, *pool);
        if (options.prefix_cache_pages != 0) {
            auto reservation = pool->reserve(options.prefix_cache_pages);
            if (!reservation) {
                throw std::invalid_argument("HYV3 prefix cache cannot reserve its KV pages");
            }
            prefix_reservation = std::move(*reservation);
            prefix_entries.reserve(options.prefix_cache_pages);
        }
        if (!experts) {
            if (p.expert_residency != ExpertResidency::Device) {
                throw std::invalid_argument(
                    "HYV3 offloaded experts require planned delivery buffers");
            }
            experts = std::make_unique<Experts>(p, device,
                                                std::max(options.prefill_chunk, options.sequences));
        }
    }

    ~Impl() { (void)cudaStreamSynchronize(device.stream); }

    Tensor bind(const TensorRegion& r) const {
        return r.bind({scratch.base(), scratch.capacity()});
    }

    Tensor flat(const TensorRegion& r, int rows, int tokens) const {
        return Tensor(bind(r).data, r.dtype, {rows, tokens});
    }

    Sequence& sequence(std::uint32_t s) { return sequences.at(s); }

    void dense(const DenseParameters& d, const Tensor& x, Tensor& middle, Tensor& out,
               const void* vector_input = nullptr) {
        ops::linear_swiglu(x, d.gate, d.up, middle, kPolicy, workspace, device.stream,
                           vector_input);
        ops::linear(middle, d.down, out, kPolicy, workspace, device.stream);
    }

    PagedKVBatchLayerView batch_cache(std::size_t layer) const {
        const bool scaled = options.storage == KvCacheStorage::Int8Group64;
        const auto k = layer * (scaled ? 4 : 2), v = k + (scaled ? 2 : 1);
        return {pool->plane(k),
                pool->plane(v),
                scaled ? pool->plane(k + 1) : Tensor{},
                scaled ? pool->plane(v + 1) : Tensor{},
                tables->matrix(),
                128,
                4,
                options.storage};
    }

    // In a compact decode every row has one token and requests a logit. All varying
    // values, including the execution-row indirection, are already on the device.
    void compute(int t, std::span<const PromptPiece> pieces, std::uint32_t visible_bound) {
        const bool compact_decode = pieces.empty();
        // A decode-shaped batch (every row one token, with or without Graphs) keeps one route,
        // so eager and Graph replay of the same width compute the same public logits.
        const bool decode_batch   = compact_decode || static_cast<int>(pieces.size()) == t;
        auto* input               = static_cast<std::int32_t*>(bind(scratch_layout.inputs).data);
        Tensor ids(input, DType::I32, {t}), pos(input + t, DType::I32, {t});
        auto residual = flat(scratch_layout.residual, 2048, t),
             norm     = flat(scratch_layout.norm, 2048, t);
        void* norm_q8 = bind(scratch_layout.norm_q8).data;
        ops::embedding(ids, p.token_embedding, residual, device.stream);
        for (std::size_t l = 0; l < p.blocks.size(); ++l) {
            const auto& b = p.blocks[l];
            const auto qkv_form = ops::gguf_vector_input(b.query, t);
            const bool input_q8 =
                t <= static_cast<int>(options.sequences) &&
                qkv_form != ops::GgufVectorInput::None &&
                ops::gguf_vector_input(b.key, t) == qkv_form &&
                ops::gguf_vector_input(b.value, t) == qkv_form &&
                ops::rmsnorm_quantize_supported(b.input_norm, false, false);
            if (input_q8) {
                ops::rmsnorm_quantize(
                    residual, b.input_norm, p.config.rms_norm_eps, false, nullptr, norm, norm_q8,
                    2048, device.stream, qkv_form == ops::GgufVectorInput::Transposed);
            } else {
                ops::rmsnorm(residual, b.input_norm, p.config.rms_norm_eps, false, norm,
                             device.stream);
            }
            const void* const input_vector = input_q8 ? norm_q8 : nullptr;
            auto q = flat(scratch_layout.query, 4096, t), k = flat(scratch_layout.key, 512, t),
                 v = flat(scratch_layout.value, 512, t);
            if (decode_batch && t > 8 && t <= 12) {
                // At 9..12 columns the K/V products read the vector kernel's wide form: every
                // column keeps the bits of the <= 8-column vector kernel, the weight row comes
                // from memory once, and one launch covers both products. The matrix kernel at
                // this width pays a stream-K fixup launch per product.
                const std::array<ops::LinearInto, 1> query{{{&b.query, &q}}};
                ops::linear_together(norm, query, workspace, device.stream, input_vector);
                const std::array<ops::LinearInto, 2> kv{{{&b.key, &k}, {&b.value, &v}}};
                const ops::detail::GgufColumnsAlone alone(true);
                ops::linear_together(norm, kv, workspace, device.stream, input_vector);
            } else {
                const std::array<ops::LinearInto, 3> products{
                    {{&b.query, &q}, {&b.key, &k}, {&b.value, &v}}};
                ops::linear_together(norm, products, workspace, device.stream, input_vector);
            }
            auto qh = q.reshape({128, 32, t}), kh = k.reshape({128, 4, t}),
                 vh = v.reshape({128, 4, t});
            auto nq = heads(bind(scratch_layout.nq), 0, t, 32),
                 nk = heads(bind(scratch_layout.nk), 0, t, 4);
            prepare_qk(p.config, pos, qh, kh, b.query_norm, b.key_norm, nq, nk, device.stream);
            auto attention  = flat(scratch_layout.attention, 4096, t);
            const auto view = batch_cache(l);
            if (compact_decode) {
                const Tensor table_rows(input + 2 * t, DType::I32, {t});
                auto result = attention.reshape({128, 32, 1, t});
                ops::causal_softmax_attention(
                    nq.reshape({128, 32, 1, t}), nk.reshape({128, 4, 1, t}),
                    vh.reshape({128, 4, 1, t}), pos.reshape({1, t}), Tensor{}, table_rows,
                    {128, 32, 4}, 1.0F / std::sqrt(128.0F), view, {1, visible_bound}, workspace,
                    result, device.stream);
            } else {
                int begin = 0;
                for (const auto& piece : pieces) {
                    const int n = piece.tokens.size();
                    auto one_q = heads(nq, begin, n, 32), one_k = heads(nk, begin, n, 4),
                         one_v   = heads(vh, begin, n, 4);
                    auto one_out = heads(attention, begin, n, 32);
                    auto one_pos =
                        Tensor(static_cast<std::int32_t*>(pos.data) + begin, DType::I32, {n});
                    const auto& s = sequence(piece.sequence);
                    const PagedKVLayerView one_cache{view.k_pages,
                                                     view.v_pages,
                                                     view.k_scale_pages,
                                                     view.v_scale_pages,
                                                     tables->row(s.row.handle()),
                                                     128,
                                                     4,
                                                     options.storage};
                    d128_attention_step(p.config, one_pos, one_q, one_k, one_v, one_cache,
                                        s.position + n, workspace, one_out, device.stream);
                    begin += n;
                }
            }
            ops::linear_add(attention, b.output, residual, kPolicy, workspace, device.stream);
            const bool ffn_supported =
                ops::rmsnorm_quantize_supported(b.ffn_norm, false, false);
            const ops::GgufVectorInput shared_form =
                b.dense ? dense_vector_input_form(*b.dense, t)
                        : dense_vector_input_form(b.moe->shared, t);
            const bool ffn_route_q8 = b.moe &&
                                      t <= static_cast<int>(options.sequences) && t <= 16 &&
                                      ffn_supported;
            const bool ffn_shared_q8 =
                t <= static_cast<int>(options.sequences) && ffn_supported &&
                (b.dense ? shared_form != ops::GgufVectorInput::None
                         : shared_form == ops::GgufVectorInput::Planar);
            const bool ffn_q8 = ffn_route_q8 || ffn_shared_q8;
            if (ffn_q8) {
                ops::rmsnorm_quantize(
                    residual, b.ffn_norm, p.config.rms_norm_eps, false, nullptr, norm, norm_q8,
                    2048, device.stream,
                    b.dense && shared_form == ops::GgufVectorInput::Transposed);
            } else {
                ops::rmsnorm(residual, b.ffn_norm, p.config.rms_norm_eps, false, norm,
                             device.stream);
            }
            const void* const shared_vector = ffn_shared_q8 ? norm_q8 : nullptr;
            if (b.dense) {
                auto middle = flat(scratch_layout.middle, b.dense->gate.n, t);
                // The BF16 2048 x 6912 down projection uses the general linear route.
                // Its normalized input is dead once SwiGLU has consumed it.
                dense(*b.dense, norm, middle, norm, shared_vector);
                ops::residual_add(norm, residual, device.stream);
            } else {
                const auto& m = *b.moe;
                auto router   = flat(scratch_layout.router, 128, t),
                     route    = flat(scratch_layout.routes, 8, t),
                     weights  = flat(scratch_layout.route_weights, 8, t),
                     routing  = bind(scratch_layout.routing);
                router_logits(norm, m.router, router, device.stream);
                const bool routes_sorted = route_moe(
                    router, m.bias, 8, p.config.router_scaling_factor, route, weights, routing.data,
                    device.stream);
                auto middle = flat(scratch_layout.middle, 768, t),
                     shared = flat(scratch_layout.shared, 2048, t);
                experts->begin(l, route);
                dense(m.shared, norm, middle, shared, shared_vector);
                experts->run(l, norm, route, weights, shared, residual, routing.data, routes_sorted,
                             workspace, ffn_route_q8 ? norm_q8 : nullptr);
            }
        }
        if (output_rows) {
            Tensor selected = residual;
            if (!compact_decode) {
                selected        = flat(scratch_layout.last, 2048, output_rows);
                std::size_t end = 0, row = 0;
                for (const auto& piece : pieces) {
                    end += piece.tokens.size();
                    if (!piece.logits) { continue; }
                    constexpr std::size_t bytes = 2048 * sizeof(std::uint16_t);
                    CUDA_CHECK(
                        cudaMemcpyAsync(static_cast<std::byte*>(selected.data) + row * bytes,
                                        static_cast<std::byte*>(residual.data) + (end - 1) * bytes,
                                        bytes, cudaMemcpyDeviceToDevice, device.stream));
                    ++row;
                }
            }
            auto final = flat(scratch_layout.final, 2048, output_rows),
                 out   = flat(scratch_layout.logits, p.config.vocab_size, output_rows);
            ops::rmsnorm(selected, p.final_norm, p.config.rms_norm_eps, false, final,
                         device.stream);
            ops::linear(final, p.output_head, out, kPolicy, workspace, device.stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    std::uint32_t prefix_pages() const {
        return static_cast<std::uint32_t>(prefix_entries.size());
    }

    void evict_prefix() {
        if (prefix_entries.empty()) { throw std::logic_error("HYV3 prefix cache is empty"); }
        auto oldest = std::min_element(
            prefix_entries.begin(), prefix_entries.end(),
            [](const PrefixEntry& a, const PrefixEntry& b) { return a.last_use < b.last_use; });
        pool->dematerialize(prefix_reservation, 0, oldest->pages);
        prefix_entries.erase(oldest);
    }

    void run(std::span<const PromptPiece> pieces) {
        if (pieces.empty() || pieces.size() > options.sequences) {
            throw std::invalid_argument("HYV3 requires one or more pieces within the lane count");
        }
        std::uint64_t seen = 0;
        std::uint32_t t = 0, rows = 0, visible = 0;
        for (const auto& piece : pieces) {
            const auto& s  = sequence(piece.sequence);
            const auto bit = std::uint64_t{1} << piece.sequence;
            if ((seen & bit) || piece.tokens.empty() || !s.row.valid() ||
                piece.tokens.size() > s.limit - s.position) {
                throw std::invalid_argument("HYV3 pieces require distinct reserved sequences and "
                                            "tokens within their reservation");
            }
            seen |= bit;
            t += static_cast<std::uint32_t>(piece.tokens.size());
            rows += piece.logits;
            visible =
                std::max(visible, s.position + static_cast<std::uint32_t>(piece.tokens.size()));
            for (auto token : piece.tokens) {
                if (token < 0 || static_cast<std::uint32_t>(token) >= p.public_token_count) {
                    throw std::invalid_argument("HYV3 token outside the tokenizer domain");
                }
            }
        }
        const bool compact = t == pieces.size() && rows == t;
        if (!compact && t > options.prefill_chunk) {
            throw std::invalid_argument("HYV3 compact prefill exceeds the planned width");
        }
        // Only the completed transfer must precede reuse of the pinned staging area.
        // Page publication and every model launch are ordered on the compute stream.
        inputs_uploaded.synchronize();
        auto* host       = static_cast<std::int32_t*>(input_staging.data());
        std::uint32_t at = 0;
        for (const auto& piece : pieces) {
            auto& s          = sequence(piece.sequence);
            const auto prior = s.pages.size();
            pool->materialize(s.reservation, pages(s.position + piece.tokens.size()), s.pages);
            if (s.pages.size() > prior) {
                tables->publish(s.row.handle(), prior,
                                std::span<const DeviceKVPageLease>(s.pages).subspan(prior),
                                RankStreams(device.stream));
            }
            if (compact) { host[2 * t + at] = s.row.handle().row_index(); }
            std::uint32_t pos = s.position;
            for (auto token : piece.tokens) {
                host[at]     = token;
                host[t + at] = pos++;
                ++at;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(bind(scratch_layout.inputs).data, host,
                                   (compact ? 3 : 2) * t * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        inputs_uploaded.record(device.stream);
        output_rows = rows;
        if (!compact) {
            compute(t, pieces, visible);
        } else {
            const bool wide  = visible > kShortContext;
            const auto index = (wide ? options.sequences : 0U) + t - 1;
            if (index < graphs.size() && graphs[index].ready()) {
                graphs[index].launch(device.stream);
            } else {
                compute(t, {}, visible);
            }
        }
        for (const auto& piece : pieces) {
            sequence(piece.sequence).position += piece.tokens.size();
        }
    }
};

Program::Program(const Parameters& p, DeviceContext& d, ProgramOptions o)
    : Program(p, d, o, nullptr) {}

Program::Program(const Parameters& p, DeviceContext& d, ProgramOptions o,
                 std::unique_ptr<Experts> experts)
    : impl_(std::make_unique<Impl>(p, d, o, std::move(experts))) {}

Program::~Program() = default;

const ProgramOptions& Program::options() const noexcept { return impl_->options; }

ProgramMemory Program::plan_memory(const Parameters& p, ProgramOptions requested) {
    const auto options = validate(requested, p);
    const KVLayout layout(p, options);
    const auto workspace = workspace_capacity(p, options);
    const auto tables    = Experts::table_bytes(p);
    const auto payload   = layout.pool.payload_bytes();
    return {payload,
            layout.bytes - payload,
            Scratch(p.config, options).bytes + workspace + tables,
            pages(options.kv_capacity),
            0,
            0};
}

std::size_t Program::graph_allowance_bytes(const ProgramOptions& options) {
    return std::size_t(options.sequences) * (options.max_context > kShortContext ? 2U : 1U) *
           (8ULL << 20);
}

ProgramMemory Program::memory() const noexcept {
    const auto& i      = *impl_;
    const auto payload = i.kv_layout.pool.payload_bytes();
    return {payload,
            i.kv.capacity() - payload,
            i.scratch.capacity() + i.workspace.capacity() + Experts::table_bytes(i.p),
            i.pool->capacity_pages(),
            i.pool->allocated_pages(),
            i.pool->reserved_pages()};
}

ExpertDeliveryMemory Program::expert_memory() const noexcept { return impl_->experts->memory(); }

ExpertDeliveryStats Program::expert_stats() const { return impl_->experts->stats(); }

void Program::check_delivery() const { impl_->experts->check(); }

std::uint32_t Program::prepare_graphs() {
    auto& i = *impl_;
    if (!i.options.cuda_graphs) { return 0; }
    if (!i.graphs.empty() || i.pool->allocated_pages() ||
        i.pool->reserved_pages() != i.options.prefix_cache_pages) {
        throw std::logic_error("HYV3 graph preparation needs an unused Program");
    }
    const auto active_pages = i.pool->capacity_pages() - i.options.prefix_cache_pages;
    const auto width        = std::min(i.options.sequences, active_pages);
    const auto ranges = i.options.max_context > kShortContext ? 2U : 1U;
    i.graphs.resize(i.options.sequences * ranges);
    std::vector<std::uint32_t> lanes;
    std::vector<std::int32_t> tokens;
    for (std::uint32_t n = 1; n <= width; ++n) {
        if (!reserve(n - 1, 1)) {
            throw std::logic_error("HYV3 graph warmup failed to reserve a page");
        }
        lanes.push_back(n - 1);
        tokens.push_back(0);
        // Launch once before capture to load the actual kernels for this batch size.
        decode(lanes, tokens);
        i.device.synchronize();
        for (std::uint32_t r = 0; r < ranges; ++r) {
            const auto bound =
                r ? i.options.max_context : std::min(i.options.max_context, kShortContext);
            DecodeGraphDefinition definition;
            definition.capture(i.device.stream, [&] { i.compute(n, {}, bound); });
            auto& graph = i.graphs[r * i.options.sequences + n - 1];
            graph.instantiate(definition);
            graph.upload(i.device.stream);
            graph.launch(i.device.stream);
        }
        i.device.synchronize();
        for (auto lane : lanes) { truncate(lane, 0); }
    }
    for (auto lane : lanes) { reset(lane); }
    i.output_rows = 0;
    return width * ranges;
}

bool Program::reserve(std::uint32_t sequence, std::uint32_t final_tokens) {
    auto& i = *impl_;
    auto& s = i.sequence(sequence);
    if (s.row.valid() || final_tokens == 0 || final_tokens > i.options.max_context) {
        throw std::invalid_argument(
            "HYV3 reserve requires an idle lane and a valid final frontier");
    }
    auto reservation = i.pool->reserve(pages(final_tokens));
    if (!reservation) { return false; }
    auto row      = i.tables->acquire(sequence);
    s.reservation = std::move(*reservation);
    s.row         = std::move(row);
    s.position    = 0;
    s.limit       = final_tokens;
    s.prefix      = 0;
    s.pages.reserve(pages(final_tokens));
    return true;
}

void Program::reset(std::uint32_t sequence) {
    auto& s = impl_->sequence(sequence);
    s.pages.clear();
    s.row.release();
    s.reservation.release();
    s.position = 0;
    s.limit    = 0;
    s.prefix   = 0;
}

std::uint32_t Program::position(std::uint32_t sequence) const {
    return impl_->sequences.at(sequence).position;
}

void Program::truncate(std::uint32_t sequence, std::uint32_t position) {
    auto& s = impl_->sequence(sequence);
    if (!s.row.valid() || position > s.position) {
        throw std::invalid_argument("HYV3 truncate exceeds sequence frontier");
    }
    // The adopted prefix is a read-only copy of cached KV. A rollback below it would need the
    // prefill to recompute the page the cache supplied, so the prefix is the floor.
    position = std::max(position, s.prefix);
    impl_->pool->dematerialize(s.reservation, pages(position), s.pages);
    s.position = position;
}

std::uint32_t Program::find_prefix(std::span<const TokenId> tokens) {
    auto& i          = *impl_;
    i.pending_prefix = static_cast<std::size_t>(-1);
    if (i.options.prefix_cache_pages == 0 || tokens.size() <= kPagedKVPageSize) { return 0; }
    // At least the last prompt token must still run to produce its logits.
    const std::uint32_t max_prefix =
        static_cast<std::uint32_t>((tokens.size() - 1) / kPagedKVPageSize) * kPagedKVPageSize;
    std::uint32_t best = 0;
    for (std::size_t e = 0; e < i.prefix_entries.size(); ++e) {
        const auto& entry = i.prefix_entries[e];
        const auto size   = static_cast<std::uint32_t>(entry.tokens.size());
        if (size > max_prefix || size <= best) { continue; }
        if (!std::equal(entry.tokens.begin(), entry.tokens.end(), tokens.begin())) { continue; }
        best             = size;
        i.pending_prefix = e;
    }
    if (best != 0) { i.prefix_entries[i.pending_prefix].last_use = ++i.prefix_clock; }
    return best;
}

void Program::adopt_prefix(std::uint32_t sequence, std::uint32_t prefix_tokens) {
    auto& i = *impl_;
    auto& s = i.sequence(sequence);
    if (!s.row.valid() || prefix_tokens == 0 || prefix_tokens % kPagedKVPageSize != 0 ||
        prefix_tokens > s.limit || s.position != 0) {
        throw std::invalid_argument("HYV3 adopt_prefix requires an idle reserved lane and a "
                                    "whole-page prefix within its frontier");
    }
    if (i.pending_prefix == static_cast<std::size_t>(-1)) {
        throw std::logic_error("HYV3 adopt_prefix has no pinned lookup result");
    }
    auto& entry = i.prefix_entries.at(i.pending_prefix);
    if (entry.tokens.size() != prefix_tokens || entry.pages.size() * kPagedKVPageSize !=
                                                    prefix_tokens) {
        throw std::logic_error("HYV3 adopt_prefix cache entry does not match the lookup");
    }
    const auto target_pages = prefix_tokens / kPagedKVPageSize;
    i.pool->materialize(s.reservation, target_pages, s.pages);
    if (s.pages.size() != target_pages) {
        throw std::logic_error("HYV3 adopt_prefix did not materialize the prefix pages");
    }
    for (std::uint32_t p = 0; p < target_pages; ++p) {
        i.pool->copy_page(entry.pages[p].handle(), s.pages[p].handle(),
                          RankStreams(i.device.stream));
    }
    i.tables->publish(s.row.handle(), 0, s.pages, RankStreams(i.device.stream));
    s.position       = prefix_tokens;
    s.prefix         = prefix_tokens;
    i.pending_prefix = static_cast<std::size_t>(-1);
}

void Program::cache_prefix(std::uint32_t sequence, std::span<const TokenId> tokens) {
    auto& i = *impl_;
    if (i.options.prefix_cache_pages == 0 || tokens.size() < kPagedKVPageSize) { return; }
    auto& s = i.sequence(sequence);
    if (!s.row.valid() || s.position < kPagedKVPageSize || s.pages.empty()) { return; }
    const auto first = tokens.first(kPagedKVPageSize);
    for (const auto& entry : i.prefix_entries) {
        if (std::equal(entry.tokens.begin(), entry.tokens.end(), first.begin())) { return; }
    }
    if (i.prefix_pages() == i.options.prefix_cache_pages) { i.evict_prefix(); }
    Impl::PrefixEntry entry;
    entry.tokens.assign(first.begin(), first.end());
    entry.pages.reserve(1);
    i.pool->materialize(i.prefix_reservation, 1, entry.pages);
    i.pool->copy_page(s.pages.front().handle(), entry.pages.front().handle(),
                      RankStreams(i.device.stream));
    entry.last_use = ++i.prefix_clock;
    i.prefix_entries.push_back(std::move(entry));
}

void Program::forward(std::uint32_t sequence, std::span<const std::int32_t> tokens, bool logits) {
    const PromptPiece one{sequence, tokens, logits};
    impl_->run(std::span(&one, 1));
}

void Program::forward_pieces(std::span<const PromptPiece> pieces) { impl_->run(pieces); }

void Program::decode(std::span<const std::uint32_t> sequences,
                     std::span<const std::int32_t> tokens) {
    if (sequences.size() != tokens.size()) {
        throw std::invalid_argument("HYV3 decode lane/token mismatch");
    }
    if (sequences.size() > impl_->options.sequences) {
        throw std::invalid_argument("HYV3 excess decode rows");
    }
    std::array<PromptPiece, 64> pieces;
    for (std::size_t k = 0; k < sequences.size(); ++k) {
        pieces[k] = {sequences[k], tokens.subspan(k, 1), true};
    }
    impl_->run({pieces.data(), sequences.size()});
}

Tensor Program::logits(std::uint32_t rows) const {
    if (!rows || rows > impl_->output_rows) {
        throw std::invalid_argument("HYV3 logits exceeds last pass's output rows");
    }
    return impl_->flat(impl_->scratch_layout.logits, impl_->p.config.vocab_size, rows);
}

cudaStream_t Program::stream() const noexcept { return impl_->device.stream; }
} // namespace ninfer::models::hyv3
