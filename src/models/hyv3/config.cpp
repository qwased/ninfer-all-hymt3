#include "models/hyv3/config.h"

#include <cmath>
#include <limits>
#include <string>

namespace ninfer::models::hyv3 {
namespace {
using artifact::ArtifactError;
using artifact::Json;

std::uint32_t positive_u32(const Json& value, const char* key) {
    if (!value.contains(key)) { throw ArtifactError(std::string("HYV3 config missing ") + key); }
    const auto n = artifact::require_u64(value.at(key), key);
    if (n == 0 || n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string("HYV3 config out of range: ") + key);
    }
    return static_cast<std::uint32_t>(n);
}

float positive_f32(const Json& value, const char* key) {
    if (!value.contains(key) || !value.at(key).is_number()) {
        throw ArtifactError(std::string("HYV3 config missing number ") + key);
    }
    const float n = value.at(key).get<float>();
    if (!std::isfinite(n) || n <= 0.0F) {
        throw ArtifactError(std::string("HYV3 config value must be positive: ") + key);
    }
    return n;
}
} // namespace

TextConfig parse_text_config(const Json& value) {
    if (!value.is_object() || !value.contains("architectures") ||
        !value.at("architectures").is_array() || value.at("architectures").size() != 1 ||
        value.at("architectures")[0] != "HYV3ForCausalLM" ||
        value.value("model_type", "") != "hy_v3") {
        throw ArtifactError("expected HYV3ForCausalLM / hy_v3 text config");
    }
    TextConfig c;
    c.hidden_size              = positive_u32(value, "hidden_size");
    c.vocab_size               = positive_u32(value, "vocab_size");
    c.num_hidden_layers        = positive_u32(value, "num_hidden_layers");
    c.max_position_embeddings  = positive_u32(value, "max_position_embeddings");
    c.intermediate_size        = positive_u32(value, "intermediate_size");
    c.num_attention_heads      = positive_u32(value, "num_attention_heads");
    c.num_key_value_heads      = positive_u32(value, "num_key_value_heads");
    c.head_dim                 = positive_u32(value, "head_dim");
    c.dense_layers             = positive_u32(value, "first_k_dense_replace");
    c.num_experts              = positive_u32(value, "num_experts");
    c.top_k_experts            = positive_u32(value, "num_experts_per_tok");
    c.moe_intermediate_size    = positive_u32(value, "moe_intermediate_size");
    c.shared_intermediate_size = positive_u32(value, "expert_hidden_dim");
    c.eos_token_id             = positive_u32(value, "eos_token_id");
    c.rms_norm_eps             = positive_f32(value, "rms_norm_eps");
    if (!value.contains("rope_parameters") || !value.at("rope_parameters").is_object()) {
        throw ArtifactError("HYV3 rope_parameters must be an object");
    }
    c.rope_theta            = positive_f32(value.at("rope_parameters"), "rope_theta");
    c.router_scaling_factor = positive_f32(value, "router_scaling_factor");
    if (value.value("num_shared_experts", 0U) != 1U || !value.value("route_norm", false) ||
        !value.contains("rope_parameters") ||
        value.at("rope_parameters").value("rope_type", "") != "default") {
        throw ArtifactError(
            "HYV3 requires one shared expert, normalized routing, and default RoPE");
    }
    if (!value.contains("mlp_layer_types") || !value.at("mlp_layer_types").is_array() ||
        value.at("mlp_layer_types").size() != c.num_hidden_layers ||
        value.at("mlp_layer_types")[0] != "dense") {
        throw ArtifactError("HYV3 mlp_layer_types must start with the dense layer");
    }
    for (std::uint32_t i = 1; i < c.num_hidden_layers; ++i) {
        if (value.at("mlp_layer_types")[i] != "sparse") {
            throw ArtifactError("HYV3 mlp_layer_types must mark remaining layers sparse");
        }
    }
    if (value.value("hidden_act", "") != "silu" || value.value("tie_word_embeddings", true) ||
        value.value("attention_bias", true) || !value.value("qk_norm", false) ||
        !value.value("moe_router_use_sigmoid", false) ||
        !value.value("moe_router_enable_expert_bias", false)) {
        throw ArtifactError(
            "HYV3 requires untied SwiGLU, bias-free QKV, QK norm, sigmoid biased routing");
    }
    // HYV3 has a 2048-wide residual stream and 32 attention query heads of width 128.
    // The Q projection is therefore wider than the residual stream (4096 rows).
    if (c.num_attention_heads % c.num_key_value_heads != 0 ||
        c.dense_layers >= c.num_hidden_layers || c.top_k_experts > c.num_experts) {
        throw ArtifactError("HYV3 attention or MoE geometry is invalid");
    }
    if (c.head_dim != 128 || c.num_hidden_layers != 48 || c.hidden_size != 2048 ||
        c.intermediate_size != 6912 || c.max_position_embeddings != 262144 ||
        c.num_attention_heads != 32 || c.num_key_value_heads != 4 || c.dense_layers != 1 ||
        c.num_experts != 128 || c.top_k_experts != 8 || c.moe_intermediate_size != 768 ||
        c.shared_intermediate_size != 768 || c.eos_token_id != 120025 || c.vocab_size != 120832) {
        throw ArtifactError("HYV3 geometry outside the implemented artifact");
    }
    return c;
}
} // namespace ninfer::models::hyv3
