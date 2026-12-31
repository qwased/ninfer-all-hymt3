#include "models/hyv3/config.h"

#include <iostream>
#include <string>

namespace {
using ninfer::artifact::Json;
using ninfer::models::hyv3::parse_text_config;

Json config() {
    Json layers = Json::array({"dense"});
    for (int i = 1; i < 48; ++i) { layers.push_back("sparse"); }
    return Json{{"architectures", {"HYV3ForCausalLM"}},
                {"model_type", "hy_v3"},
                {"hidden_size", 2048},
                {"vocab_size", 120832},
                {"num_hidden_layers", 48},
                {"max_position_embeddings", 262144},
                {"intermediate_size", 6912},
                {"num_attention_heads", 32},
                {"num_key_value_heads", 4},
                {"head_dim", 128},
                {"first_k_dense_replace", 1},
                {"num_experts", 128},
                {"num_experts_per_tok", 8},
                {"moe_intermediate_size", 768},
                {"expert_hidden_dim", 768},
                {"eos_token_id", 120025},
                {"rms_norm_eps", 1e-5},
                {"rope_parameters", {{"rope_theta", 11158840.0}, {"rope_type", "default"}}},
                {"router_scaling_factor", 2.826},
                {"hidden_act", "silu"},
                {"tie_word_embeddings", false},
                {"attention_bias", false},
                {"qk_norm", true},
                {"moe_router_use_sigmoid", true},
                {"moe_router_enable_expert_bias", true},
                {"num_shared_experts", 1},
                {"route_norm", true},
                {"mlp_layer_types", std::move(layers)}};
}
} // namespace

int main() {
    try {
        const auto parsed = parse_text_config(config());
        if (parsed.moe(0) || !parsed.moe(1) || parsed.eos_token_id != 120025) {
            std::cerr << "HYV3 config normalization mismatch\n";
            return 1;
        }
        for (const auto* field : {"eos_token_id", "intermediate_size", "max_position_embeddings"}) {
            auto malformed   = config();
            malformed[field] = malformed.at(field).get<int>() + 1;
            try {
                (void)parse_text_config(malformed);
                std::cerr << "accepted incompatible " << field << '\n';
                return 1;
            } catch (const ninfer::artifact::ArtifactError&) {}
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
