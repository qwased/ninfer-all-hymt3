#pragma once

#include "models/hyv3/model.h"
#include "core/weight.h"

#include <optional>
#include <vector>

namespace ninfer::models::hyv3 {

struct DenseParameters {
    Weight gate, up, down;
};

struct ResidentExpertParameters {
    Weight gate_up, down;
};

struct MoeParameters {
    Tensor router, bias;
    std::optional<ResidentExpertParameters> resident;
    DenseParameters shared;
};

struct BlockParameters {
    Tensor input_norm, ffn_norm, query_norm, key_norm;
    Weight query, key, value, output;
    std::optional<DenseParameters> dense;
    std::optional<MoeParameters> moe;
};

// Native operands borrowed from one immutable HYV3 Model. Preparation performs no
// allocation, packing or upload. Program owns every writable buffer and table.
struct Parameters {
    TextConfig config;
    std::uint32_t public_token_count;
    Weight token_embedding, output_head;
    Tensor final_norm;
    std::vector<BlockParameters> blocks;
    ExpertResidency expert_residency;
    std::span<const StreamedExpertBank> expert_banks;
    std::span<const std::filesystem::path> expert_files;
    explicit Parameters(const Model& model);
};
} // namespace ninfer::models::hyv3
