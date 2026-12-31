#pragma once

#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/expert_delivery.h"
#include "models/hyv3/parameters.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer::models::hyv3 {

// Owned by one Program. The operands and files of its immutable Model outlive the
// device tables, delivery service and any graphs which read the tables.
class Experts {
public:
    Experts(const Parameters& parameters, DeviceContext& device, int max_tokens,
            ExpertDeliveryOptions options = {});
    ~Experts();
    Experts(const Experts&)            = delete;
    Experts& operator=(const Experts&) = delete;

    [[nodiscard]] static std::size_t workspace_bytes(int max_tokens);
    // Resident tables only. For streamed weights memory() includes the tables.
    [[nodiscard]] static std::size_t table_bytes(const Parameters& parameters);

    // Queue delivery after routing so copies can run alongside the shared MLP.
    // An independent call to run() also works, starting delivery on entry.
    void begin(std::size_t layer, const Tensor& ids);
    // `routing` holds moe_routing_bytes(128, 8 * max_tokens). When `routes_sorted` is true
    // (route_moe's fused decode path), it already holds this call's grouping; otherwise run
    // groups `ids` into it itself.
    // `quantized_input`, when given for the vector route, is input's planar q8_1 activation
    // (rmsnorm_quantize's output); without it run quantizes input itself.
    void run(std::size_t layer, const Tensor& input, const Tensor& ids, const Tensor& weights,
             const Tensor& shared, Tensor& residual, void* routing, bool routes_sorted,
             DeviceArena& workspace, const void* quantized_input = nullptr);

    [[nodiscard]] ExpertDeliveryMemory memory() const noexcept;
    [[nodiscard]] ExpertDeliveryStats stats() const;
    void check() const;
    void prime();

private:
    struct Layer;

    struct Pending {
        std::size_t layer;
        const void* ids;
        int tokens;
        ExpertDelivery::Call call;
    };

    cudaStream_t stream_;
    std::size_t dense_layers_;
    int max_tokens_;
    std::vector<Layer> layers_;
    DeviceBuffer tables_;
    std::unique_ptr<ExpertDelivery> delivery_;
    std::optional<Pending> pending_;
    ExpertDeliveryStats start_;
};

} // namespace ninfer::models::hyv3
