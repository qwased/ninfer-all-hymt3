#include "models/hyv3/parameters.h"

#include "core/weight_view.h"
#include "ninfer/ops/weight_input.h"
#include "ops/linear/gguf/gguf_linear.h"

namespace ninfer::models::hyv3 {
Parameters::Parameters(const Model& model)
    : config(model.config()), public_token_count(model.resources().public_token_count),
      expert_residency(model.expert_residency()), expert_banks(model.expert_banks()),
      expert_files(model.expert_files()) {
    const auto matrix = [&](WeightId id) {
        return ops::prepare_linear_weight(model.input(id)).weight;
    };
    const auto tensor = [&](WeightId id, std::int32_t n) {
        return weight_tensor(model.weight(id).view, {n});
    };
    const auto& w   = model.weights();
    token_embedding = native_weight(model.weight(w.token_embedding).view);
    output_head     = matrix(w.output_head);
    final_norm      = tensor(w.final_norm, config.hidden_size);
    for (const auto& layer : w.layers) {
        const auto& a = layer.attention;
        BlockParameters b;
        b.input_norm     = tensor(layer.input_norm, config.hidden_size);
        b.ffn_norm       = tensor(layer.ffn_norm, config.hidden_size);
        b.query_norm     = tensor(a.query_norm, config.head_dim);
        b.key_norm       = tensor(a.key_norm, config.head_dim);
        b.query          = matrix(a.query);
        b.key            = matrix(a.key);
        b.value          = matrix(a.value);
        b.output         = matrix(a.output);
        const auto dense = [&](const DenseWeights& d) {
            return DenseParameters{matrix(d.gate), matrix(d.up), matrix(d.down)};
        };
        if (layer.dense) { b.dense = dense(*layer.dense); }
        if (layer.moe) {
            const auto& m = *layer.moe;
            MoeParameters p;
            p.router =
                weight_tensor(model.weight(m.router).view,
                              {std::int32_t(config.hidden_size), std::int32_t(config.num_experts)});
            p.bias = tensor(m.router_bias, config.num_experts);
            if (m.resident) {
                p.resident =
                    ResidentExpertParameters{matrix(m.resident->gate_up), matrix(m.resident->down)};
                ops::detail::require_gguf(p.resident->gate_up, "HYV3 routed gate/up");
                ops::detail::require_gguf(p.resident->down, "HYV3 routed down");
            }
            p.shared = dense(m.shared);
            b.moe    = std::move(p);
        }
        blocks.push_back(std::move(b));
    }
}
} // namespace ninfer::models::hyv3
