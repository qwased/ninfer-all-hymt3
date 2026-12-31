#pragma once

#include "artifact/schema.h"

#include <cstdint>

namespace ninfer::models::hyv3 {

// Text geometry supported by HYV3ForCausalLM. The shipped IQ2 GGUF has one dense
// layer followed by sigmoid-routed SwiGLU MoE layers.
struct TextConfig {
    std::uint32_t hidden_size              = 0;
    std::uint32_t vocab_size               = 0;
    std::uint32_t num_hidden_layers        = 0;
    std::uint32_t max_position_embeddings  = 0;
    std::uint32_t intermediate_size        = 0;
    std::uint32_t num_attention_heads      = 0;
    std::uint32_t num_key_value_heads      = 0;
    std::uint32_t head_dim                 = 0;
    std::uint32_t dense_layers             = 0;
    std::uint32_t num_experts              = 0;
    std::uint32_t top_k_experts            = 0;
    std::uint32_t moe_intermediate_size    = 0;
    std::uint32_t shared_intermediate_size = 0;
    std::uint32_t eos_token_id             = 0;
    float rms_norm_eps                     = 0;
    float rope_theta                       = 0;
    float router_scaling_factor            = 0;

    [[nodiscard]] bool moe(std::uint32_t layer) const noexcept { return layer >= dense_layers; }
};

[[nodiscard]] TextConfig parse_text_config(const artifact::Json& value);

} // namespace ninfer::models::hyv3
