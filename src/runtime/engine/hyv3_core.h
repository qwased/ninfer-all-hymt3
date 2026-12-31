#pragma once

#include "models/qwen3_5/frontend/frontend.h"
#include "ninfer/engine_options.h"
#include "ninfer/observability/resources.h"
#include "ninfer/observability/snapshot.h"
#include "runtime/contract/request.h"

#include <chrono>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer {
struct DeviceContext;

namespace runtime {

[[nodiscard]] bool is_hyv3_artifact(const std::filesystem::path& path);

// Eager HYV3 has no retained checkpoints. A lane holds a single Program reservation
// from admission to terminal settlement. Scheduler selects prefill and decode work.
class Hyv3Core {
    struct Request;
    struct Impl;
    std::unique_ptr<Impl> impl_;

public:
    using Clock = std::chrono::steady_clock;

    struct GroupMember {
        models::qwen3_5::PreparedPrompt prompt;
        PromptSummary prompt_summary;
        double prepare_seconds = 0;
        ResolvedRequestOptions options;
        OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;
        GenerationObservationOptions observation;
        Clock::time_point pending_deadline;
    };

    class Submission {
    public:
        Submission(Submission&&) noexcept = default;
        Submission(const Submission&)     = delete;
        ~Submission();
        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation);

        [[nodiscard]] std::optional<std::uint32_t> effective_thinking_budget() const noexcept {
            return std::nullopt;
        }

    private:
        friend class Hyv3Core;

        explicit Submission(std::shared_ptr<Request> request) : request_(std::move(request)) {}

        std::shared_ptr<Request> request_;
    };

    Hyv3Core(EngineOptions& options, DeviceContext& device, LoadSummary& load,
             ModelMetadata& metadata);
    ~Hyv3Core();
    [[nodiscard]] const models::qwen3_5::Frontend& frontend() const noexcept;
    [[nodiscard]] std::vector<Submission> submit_group(std::vector<GroupMember> group);
    [[nodiscard]] std::vector<float> score(models::qwen3_5::PreparedPrompt prompt,
                                           std::uint32_t first_target);
    [[nodiscard]] MemorySummary memory_summary() const;
    // One lane's fair share of the active pages after the fixed prefix reservation; an over-share
    // prompt keeps its remaining context, matching the public Engine contract.
    [[nodiscard]] std::uint32_t concurrent_output_budget(std::uint32_t prompt_tokens) const noexcept;
    [[nodiscard]] RuntimeStats runtime_stats() const;
    [[nodiscard]] bool is_available() const;
    [[nodiscard]] bool has_failed() const;

    void reset_memory_peaks() noexcept {}

    void stop() noexcept;
};

} // namespace runtime
} // namespace ninfer
