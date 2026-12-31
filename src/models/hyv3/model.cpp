#include "models/hyv3/model.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "core/qtype.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/load/bindings.h"

#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::hyv3 {
namespace {
using qwen3_5::loading::Bindings;

struct ExpertRegion {
    artifact::ObjectHandle object;
    QType format;
    std::uint64_t first_byte, expert_bytes;
};

// All three placements use the same whole GGML rows. The gate and up matrices of
// an expert are consecutive in one projection, followed by those of the next expert.
ExpertRegion expert_region(const artifact::Reader& reader,
                           const artifact::ParameterReference& reference, std::uint64_t experts,
                           bool gate_up) {
    const auto& parts = reference.binding.parts;
    if (parts.size() != 1) {
        throw artifact::ArtifactError(reference.name + ": expected one contiguous expert bank");
    }
    const auto& part     = parts.front();
    const auto& g        = reader.geometry(part.object);
    // The IQ2 release mixes IQ2_S/IQ3_S/Q4_K; the APEX builds use Q3_K/Q4_K gate/up and Q3_K
    // down, and may keep either bank in any of these quant types.
    const bool supported =
        gate_up ? g.format == QType::GGUF_IQ2_S || g.format == QType::GGUF_Q3_K ||
                      g.format == QType::GGUF_Q4_K || g.format == QType::GGUF_Q5_K ||
                      g.format == QType::GGUF_Q6_K
                : g.format == QType::GGUF_IQ2_S || g.format == QType::GGUF_IQ3_S ||
                      g.format == QType::GGUF_Q3_K || g.format == QType::GGUF_Q4_K ||
                      g.format == QType::GGUF_Q5_K || g.format == QType::GGUF_Q6_K;
    const auto rows = reference.shape[0], k = reference.shape[1];
    if (!supported || g.layout != QuantLayout::GgufBlocks || g.shape.size() != 2 ||
        g.shape[1] != k || part.begin % k || part.end - part.begin != rows * k ||
        part.end > g.elements || rows % experts) {
        throw artifact::ArtifactError(reference.name + ": unsupported HYV3 expert format or rows");
    }
    const auto block  = gguf_block_shape(g.format);
    const auto stride = k / block.elements * block.bytes;
    const auto first  = part.begin / k * stride;
    const auto bytes  = rows / experts * stride;
    if (k % block.elements || stride != g.code_bytes_per_row || first % 16 || bytes % 16 ||
        (gate_up && (bytes / 2) % 16)) {
        throw artifact::ArtifactError(reference.name + ": invalid GGML row stride or alignment");
    }
    reader.validate_object(part.object);
    return {part.object, g.format, first, bytes};
}

ExpertBlob expert_blob(const artifact::Reader& reader,
                       const artifact::MaterializedArtifact& backing, const ExpertRegion& region,
                       std::size_t expert) {
    ExpertBlob blob;
    blob.bytes        = region.expert_bytes;
    const auto offset = region.first_byte + expert * region.expert_bytes;
    if (backing.pinned(region.object)) {
        const auto* parent = backing.pinned_parent(region.object).data;
        blob.pinned        = parent + offset;
        blob.pinned_device = backing.pinned_device_alias(blob.pinned, blob.bytes);
        blob.pinned_region = reinterpret_cast<std::uintptr_t>(parent);
    } else {
        const auto logical = reader.directory().tensor(region.object).offset + offset;
        for (const auto& segment : reader.segments(logical, blob.bytes)) {
            blob.extents.push_back({segment.file_index, segment.file_offset, segment.bytes});
        }
    }
    // Both K dimensions (2048 and 768) consist of whole 256-value matrix steps.
    return blob;
}

FrontendResources bind_resources(artifact::Binder& binder, const TextConfig& config) {
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("tokenizer.json");
    out.tokenizer_config_json  = resource("tokenizer_config.json");
    out.chat_template_jinja    = resource("chat_template.jinja");
    out.generation_config_json = resource("generation_config.json");
    out.tokenizer =
        std::make_shared<const qwen3_5::frontend::Tokenizer>(qwen3_5::frontend::TokenizerResources{
            out.tokenizer_json, out.tokenizer_config_json, out.generation_config_json});
    const auto count = out.tokenizer->vocab_size();
    if (count != 120818 || count > config.vocab_size ||
        !out.tokenizer->has_exact_token_domain(count) ||
        out.tokenizer->default_stop_token_ids() != std::vector<int>{120025}) {
        throw artifact::ArtifactError("HYV3 tokenizer domain or EOS differs from the release");
    }
    out.public_token_count = static_cast<std::uint32_t>(count);
    return out;
}
} // namespace

Model::Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound,
             FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), weights_(std::move(weights)),
      bound_(std::move(bound)), resources_(std::move(resources)), info_(std::move(info)) {}

Model::~Model() = default;

ops::WeightInput Model::input(WeightId id) const {
    const auto& weight = this->weight(id);
    if (weight.uses.size() != 1) {
        throw std::invalid_argument(weight.name + ": weight input must have one use");
    }
    const auto& use = weight.uses.front();
    return {weight.view, use.policy, use.activation_input_divisor};
}

bool is_hyv3(const artifact::Reader& reader) {
    const auto text = reader.directory().components.find("text");
    if (text == reader.directory().components.end()) { return false; }
    const auto& config = text->second.config;
    return config.is_object() && config.contains("architectures") &&
           config.at("architectures").is_array() && config.at("architectures").size() == 1 &&
           config.at("architectures")[0] == "HYV3ForCausalLM";
}

std::unique_ptr<Model> load_model(const artifact::Reader& reader, DeviceContext& device,
                                  const StartupObserver* observer, LoadOptions options) {
    if (!is_hyv3(reader)) {
        throw artifact::ArtifactError("the artifact text component is not HYV3ForCausalLM");
    }
    TextConfig config   = parse_text_config(reader.directory().component("text").config);
    const bool streamed = options.experts != ExpertResidency::Device;
    if (streamed && options.artifact.empty()) {
        throw std::invalid_argument("HYV3 host and disk experts need their artifact path");
    }
    if (options.expert_host_bytes && options.experts != ExpertResidency::Host) {
        throw std::invalid_argument("HYV3 expert host budget requires host residency");
    }
    artifact::Binder binder(reader);
    FrontendResources resources = bind_resources(binder, config);
    Bindings b(binder);
    TextWeights weights;
    std::vector<std::array<ExpertRegion, 2>> banks;
    const auto require_input = [&](const std::string& name, const std::string& input, bool gguf) {
        const auto& use = binder.use(name, input);
        if (!use.activation_policy || !use.auxiliaries.empty()) {
            throw artifact::ArtifactError(
                name + ": HYV3 requires an activation policy and no auxiliaries");
        }
        if (gguf && *use.activation_policy == artifact::ActivationPolicy::A16Only) {
            throw artifact::ArtifactError(name + ": HYV3 GGML products require A8 permission");
        }
    };
    // A projection's format is whatever its release stored: the A8 requirement follows the
    // stored geometry, not a format the loader names up front.
    const auto stored_gguf = [&](WeightId id) {
        const auto& pending = b.at(id);
        if (pending.reference.binding.parts.empty()) {
            throw artifact::ArtifactError(pending.reference.name +
                                          ": the parameter has no stored object");
        }
        bool gguf = false;
        for (const auto& part : pending.reference.binding.parts) {
            gguf = gguf || is_gguf(reader.geometry(part.object).format);
        }
        return gguf;
    };
    const auto projection = [&](const std::string& name, artifact::Shape shape,
                                const std::string& input) {
        const auto id = b.parameter(name, std::move(shape), {input});
        require_input(name, input, stored_gguf(id));
        return id;
    };
    const std::uint64_t h = config.hidden_size, d = config.head_dim;
    const std::uint64_t q   = std::uint64_t(config.num_attention_heads) * d;
    const std::uint64_t kv  = std::uint64_t(config.num_key_value_heads) * d;
    weights.token_embedding = b.parameter("text/token_embedding", {config.vocab_size, h});
    weights.output_head = projection("text/output_head", {config.vocab_size, h}, "text/final_hidden");
    weights.final_norm = b.direct("text/final_norm", {h}, QType::FP32);
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        const std::string a = p + "attention/";
        LayerWeights layer;
        layer.input_norm = b.direct(p + "input_norm", {h}, QType::FP32);
        layer.ffn_norm   = b.direct(p + "ffn_norm", {h}, QType::FP32);
        layer.attention.query =
            projection(a + "query", {q, h}, p + "mixer_input");
        layer.attention.key = projection(a + "key", {kv, h}, p + "mixer_input");
        layer.attention.value =
            projection(a + "value", {kv, h}, p + "mixer_input");
        layer.attention.output =
            projection(a + "output", {h, q}, p + "attention_output");
        layer.attention.query_norm = b.direct(a + "query_norm", {d}, QType::FP32);
        layer.attention.key_norm   = b.direct(a + "key_norm", {d}, QType::FP32);
        if (!config.moe(i)) {
            const auto w = config.intermediate_size;
            layer.dense =
                DenseWeights{projection(p + "mlp/gate", {w, h}, p + "mlp_input"),
                             projection(p + "mlp/up", {w, h}, p + "mlp_input"),
                             projection(p + "mlp/down", {h, w}, p + "mlp_product")};
        } else {
            const auto e = config.num_experts, w = config.moe_intermediate_size;
            const auto s        = config.shared_intermediate_size;
            const std::string m = p + "moe/";
            MoeWeights moe;
            moe.router      = b.direct(m + "router", {e, h}, QType::FP32);
            moe.router_bias = b.direct(m + "router_bias", {e}, QType::FP32);
            moe.shared      = {projection(m + "shared_gate", {s, h}, m + "input"),
                               projection(m + "shared_up", {s, h}, m + "input"),
                               projection(m + "shared_down", {h, s}, m + "shared_product")};
            ResidentExpertWeights resident;
            const auto bind_bank = [&](bool gate_up, WeightId& id) {
                const auto name  = m + (gate_up ? "gate_up" : "down");
                const auto input = m + (gate_up ? "input" : "product");
                const artifact::Shape shape =
                    gate_up ? artifact::Shape{e * 2 * w, h} : artifact::Shape{e * h, w};
                require_input(name, input, true);
                if (!streamed) {
                    id = b.parameter(name, shape, {input});
                    return expert_region(reader, b.at(id).reference, e, gate_up);
                }
                const auto residency = options.experts == ExpertResidency::Host
                                           ? artifact::Residency::PinnedOrFiles
                                           : artifact::Residency::Values;
                return expert_region(reader, binder.parameter(name, shape, residency), e, gate_up);
            };
            const auto gate_up = bind_bank(true, resident.gate_up);
            const auto down    = bind_bank(false, resident.down);
            if (streamed) {
                banks.push_back({gate_up, down});
            } else {
                moe.resident = resident;
            }
            layer.moe = std::move(moe);
        }
        weights.layers.push_back(std::move(layer));
    }
    InstanceInfo info;
    info.name            = reader.directory().metadata.value("name", std::string("HY-MT3-30B-A3B"));
    info.metadata_json   = reader.directory().metadata.dump();
    info.provenance_json = reader.directory().provenance.dump();
    info.artifact_id     = reader.artifact_id();
    auto pending         = std::move(b.weights);
    auto materialization = std::move(binder).finish();
    auto backing         = artifact::materialize(
        reader, std::move(materialization), device, observer, nullptr,
        {.files_after_bytes    = options.expert_host_bytes,
                 .device_shortage_hint = qwen3_5::loading::device_experts_hint(options.experts, true)});
    auto bound = qwen3_5::loading::resolve_weights(std::move(pending), backing);
    auto model = std::unique_ptr<Model>(new Model(std::move(config), std::move(weights),
                                                  std::move(bound), std::move(resources),
                                                  std::move(info), std::move(backing)));
    model->expert_residency_ = options.experts;
    for (const auto& pair : banks) {
        StreamedExpertBank bank{pair[0].format, pair[1].format, {}};
        bank.source.aliases = {{0, 0}, {0, pair[0].expert_bytes / 2}, {1, 0}};
        bank.source.experts.resize(model->config_.num_experts);
        for (std::size_t e = 0; e < bank.source.experts.size(); ++e) {
            auto& blobs = bank.source.experts[e];
            blobs.reserve(2);
            for (const auto& region : pair) {
                auto blob = expert_blob(reader, model->backing_, region, e);
                (blob.pinned ? model->pinned_bytes_ : model->file_bytes_) += blob.bytes;
                blobs.push_back(std::move(blob));
            }
        }
        model->banks_.push_back(std::move(bank));
    }
    if (model->file_bytes_) {
        for (const auto& file : reader.directory().files) {
            model->files_.push_back(file.path ? options.artifact.parent_path() / *file.path
                                              : options.artifact);
        }
    }
    return model;
}
} // namespace ninfer::models::hyv3
