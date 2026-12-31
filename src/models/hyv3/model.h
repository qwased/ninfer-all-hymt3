#pragma once

#include "artifact/materializer.h"
#include "core/device.h"
#include "core/expert_delivery.h"
#include "core/qtype.h"
#include "core/startup.h"
#include "models/hyv3/config.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/weights.h"
#include "ninfer/model_enums.h"
#include "ninfer/ops/weight_input.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::hyv3 {
using qwen3_5::BoundWeight;
using qwen3_5::FrontendResources;
using qwen3_5::InstanceInfo;
using qwen3_5::WeightId;

struct LoadOptions {
    std::filesystem::path artifact;
    ExpertResidency experts = ExpertResidency::Device;
    std::optional<std::uint64_t> expert_host_bytes;
};

struct AttentionWeights {
    WeightId query, key, value, output, query_norm, key_norm;
};

struct DenseWeights {
    WeightId gate, up, down;
};

struct ResidentExpertWeights {
    WeightId gate_up, down;
};

struct MoeWeights {
    WeightId router, router_bias;
    DenseWeights shared;
    std::optional<ResidentExpertWeights> resident;
};

struct LayerWeights {
    WeightId input_norm, ffn_norm;
    AttentionWeights attention;
    std::optional<DenseWeights> dense;
    std::optional<MoeWeights> moe;
};

struct TextWeights {
    WeightId token_embedding, output_head, final_norm;
    std::vector<LayerWeights> layers;
};

// Stored banks are in MoE-layer order. A disk extent and a pinned range describe
// the same bytes as the resident projection, including its original GGML scales.
struct StreamedExpertBank {
    QType gate_up, down;
    ExpertDeliveryLayer source;
};

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;

    [[nodiscard]] const TextConfig& config() const noexcept { return config_; }

    [[nodiscard]] const TextWeights& weights() const noexcept { return weights_; }

    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }

    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return bound_; }

    [[nodiscard]] ops::WeightInput input(WeightId id) const;

    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }

    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }

    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }

    [[nodiscard]] ExpertResidency expert_residency() const noexcept { return expert_residency_; }

    [[nodiscard]] std::span<const StreamedExpertBank> expert_banks() const noexcept {
        return banks_;
    }

    [[nodiscard]] std::span<const std::filesystem::path> expert_files() const noexcept {
        return files_;
    }

    [[nodiscard]] std::uint64_t expert_pinned_bytes() const noexcept { return pinned_bytes_; }

    [[nodiscard]] std::uint64_t expert_file_bytes() const noexcept { return file_bytes_; }
private:
    friend std::unique_ptr<Model> load_model(const artifact::Reader&, DeviceContext&,
                                             const StartupObserver*, LoadOptions);
    Model(TextConfig, TextWeights, std::vector<BoundWeight>, FrontendResources, InstanceInfo,
          artifact::MaterializedArtifact);
    artifact::MaterializedArtifact backing_;
    TextConfig config_;
    TextWeights weights_;
    std::vector<BoundWeight> bound_;
    FrontendResources resources_;
    InstanceInfo info_;
    ExpertResidency expert_residency_ = ExpertResidency::Device;
    std::vector<StreamedExpertBank> banks_;
    std::vector<std::filesystem::path> files_;
    std::uint64_t pinned_bytes_ = 0, file_bytes_ = 0;
};

[[nodiscard]] bool is_hyv3(const artifact::Reader& reader);
[[nodiscard]] std::unique_ptr<Model> load_model(const artifact::Reader& reader,
                                                DeviceContext& device,
                                                const StartupObserver* observer = nullptr,
                                                LoadOptions options             = {});
} // namespace ninfer::models::hyv3
