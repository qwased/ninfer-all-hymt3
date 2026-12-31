#pragma once

#include "core/device.h"
#include "models/hyv3/parameters.h"

#include <cstdint>
#include <memory>
#include <span>

namespace ninfer::models::hyv3 {
class Experts;

struct ProgramOptions {
    std::uint32_t max_context   = 20480;
    std::uint32_t kv_capacity   = 24576;
    std::uint32_t prefill_chunk = 2048;
    std::uint32_t sequences     = 8;
    KvCacheStorage storage      = KvCacheStorage::BFloat16;
    bool cuda_graphs            = false;
    // Pages of the shared KV pool held for prefix entries. Each entry caches the complete
    // 64-token page groups from position 0; 0 disables the cache.
    std::uint32_t prefix_cache_pages = 0;
};

struct ProgramMemory {
    std::uint64_t kv_bytes = 0, table_bytes = 0, workspace_bytes = 0;
    std::uint32_t physical_pages = 0, allocated_pages = 0, reserved_pages = 0;
};

struct PromptPiece {
    std::uint32_t sequence = 0;
    std::span<const std::int32_t> tokens;
    bool logits = false;
};

// One mutable execution instance. Every sequence borrows pages from one common
// physical paged pool. A successful reservation covers its complete requested
// frontier, and pages materialize only as the sequence consumes tokens.
class Program {
public:
    Program(const Parameters& parameters, DeviceContext& device, ProgramOptions options);
    Program(const Parameters&, DeviceContext&, ProgramOptions, std::unique_ptr<Experts>);
    ~Program();
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;
    [[nodiscard]] const ProgramOptions& options() const noexcept;
    [[nodiscard]] static ProgramMemory plan_memory(const Parameters&, ProgramOptions);
    [[nodiscard]] static std::size_t graph_allowance_bytes(const ProgramOptions&);
    [[nodiscard]] ProgramMemory memory() const noexcept;
    [[nodiscard]] ExpertDeliveryMemory expert_memory() const noexcept;
    [[nodiscard]] ExpertDeliveryStats expert_stats() const;
    void check_delivery() const;
    // Capture and replay every eligible compact width before admitting requests.
    [[nodiscard]] std::uint32_t prepare_graphs();
    [[nodiscard]] bool reserve(std::uint32_t sequence, std::uint32_t final_tokens);
    void reset(std::uint32_t sequence);
    [[nodiscard]] std::uint32_t position(std::uint32_t sequence) const;
    void truncate(std::uint32_t sequence, std::uint32_t position);
    // Longest cached complete-page prefix of `tokens`, in tokens (0 without a hit). The hit
    // stays pinned for the immediately following adopt_prefix call.
    [[nodiscard]] std::uint32_t find_prefix(std::span<const TokenId> tokens);
    // Materialize the pinned prefix's page groups on an idle, reserved lane, copy them from the
    // cache, publish the lane's execution row and start the lane at the prefix frontier.
    void adopt_prefix(std::uint32_t sequence, std::uint32_t prefix_tokens);
    // Copy the lane's complete first page group into the cache once prefill has produced it.
    void cache_prefix(std::uint32_t sequence, std::span<const TokenId> tokens);
    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens, bool logits = true);
    void forward_pieces(std::span<const PromptPiece> pieces);
    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens);
    // FP32 [vocab, rows], one row per piece requesting logits, in piece order.
    [[nodiscard]] Tensor logits(std::uint32_t rows) const;
    [[nodiscard]] cudaStream_t stream() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ninfer::models::hyv3
