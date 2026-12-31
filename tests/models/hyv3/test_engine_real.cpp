#include "ninfer/engine.h"

#include <cuda_runtime_api.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace ninfer;
using Clock = std::chrono::steady_clock;

void require(bool ok, const char* reason) {
    if (!ok) { throw std::runtime_error(reason); }
}

template <class Call>
void request_error(RequestErrorKind expected, Call&& call) {
    try {
        call();
    } catch (const RequestError& error) {
        if (error.kind() == expected) { return; }
        throw;
    }
    throw std::runtime_error("missing HYV3 request rejection");
}

EngineOptions settings(const char* path) {
    EngineOptions options;
    options.artifact_path         = path;
    options.max_context           = 512;
    options.max_concurrency       = 8;
    options.prefill_chunk         = 64;
    options.kv_capacity           = KvCapacityPolicy::explicit_capacity(512);
    options.kv_cache              = KvCacheStorage::Int8Group64;
    options.kv_cache_automatic    = false;
    options.cuda_graph_mode       = CudaGraphMode::Off;
    options.max_pending_requests  = 2;
    options.context_cache.enabled = false;
    return options;
}

RequestOptions request(unsigned limit, bool allow_prefix = true) {
    RequestOptions result;
    result.execution.requested_output_tokens = limit;
    result.execution.sampling.temperature    = 0.0F;
    result.execution.allow_prefix_reuse      = allow_prefix;
    return result;
}

std::vector<TokenId> prompt(unsigned count) {
    std::vector<TokenId> tokens(count, 42);
    tokens.front() = 120000;
    return tokens;
}

std::vector<TokenId> prefix_prompt(unsigned count, unsigned seed) {
    auto tokens = prompt(count);
    for (unsigned i = 1; i < count; ++i) {
        tokens[i] = 100 + static_cast<TokenId>((i * 37 + seed * 101) % 1000);
    }
    return tokens;
}

void empty(const Engine& engine) {
    const auto stats = engine.runtime_stats();
    require(!engine.has_failed() && !stats.waiting_requests && !stats.running_requests &&
                !stats.device_main_kv_occupied_pages && !stats.device_main_kv_lease_pages &&
                stats.active_kv && !stats.active_kv->tokens,
            "HYV3 did not return a request's pages and reservation");
}

struct Cancel final : OutputSink {
    unsigned starts = 0, processed = 0;
    bool abort = false;

    void start(GenerationStart) override { ++starts; }

    void progress(PromptProgress event) override {
        require(event.processed_prompt_tokens >= processed &&
                    event.processed_prompt_tokens <= event.total_prompt_tokens,
                "invalid progress frontier");
        processed = event.processed_prompt_tokens;
        abort |= processed > 0 && processed < event.total_prompt_tokens;
    }

    void timing(GenerationTimingObservation) override {}

    void publish(OutputDelta) override {}
};

void queue(const char* path) {
    Engine engine(settings(path));
    const auto memory = engine.memory_summary();
    require(memory.kv_capacity == 512 && memory.kv_capacity_page_groups == 8 &&
                memory.kv_payload_bytes == 512 * 50688,
            "explicit KV budget changed");
    auto make = [&](unsigned n) { return engine.prepare_tokens(prompt(n), false); };
    require(engine.concurrent_output_budget(make(63)) == 2 &&
                engine.concurrent_output_budget(make(64)) == 1 &&
                engine.concurrent_output_budget(make(65)) == 448 &&
                engine.concurrent_output_budget(make(512)) == 1,
            "incorrect per-lane or over-share generation allowance");
    const auto baseline = engine.generate(make(31), request(4));
    empty(engine);
    require(!baseline.generated_token_ids.empty(), "empty greedy response");
    const auto first = *engine.runtime_stats().active_kv;
    require(first.peak_requests == 1 && first.peak_occupied_pages == 1 &&
                first.peak_tokens == 31 + baseline.generated_token_ids.size() - 1,
            "peak included padding, leases or the last unconsumed output");

    // A full-window request owns all eight leases. A second request fits a
    // free lane, but must remain queued while the first one is prefilling.
    std::vector<GenerationSubmission> group;
    group.push_back(
        {make(481), request(32), OutputConsumerMode::Streaming, {.prompt_progress = true}});
    group.push_back({make(31), request(4)});
    group.push_back({make(7), request(1)});
    auto handles        = engine.submit_group(std::move(group));
    const auto deadline = Clock::now() + std::chrono::seconds(30);
    RuntimeStats held;
    do {
        held = engine.runtime_stats();
        if (held.running_requests) { break; }
        std::this_thread::yield();
    } while (Clock::now() < deadline);
    require(held.running_requests == 1 && held.waiting_requests == 2 &&
                held.device_main_kv_occupied_pages == 8 && held.device_main_kv_lease_pages > 0,
            "KV pressure failed to queue behind a complete lease");
    handles[2] = GenerationHandle{};
    Cancel sink;
    const auto cancelled = handles[0].wait(&sink, CancellationView([&] { return sink.abort; }));
    require(sink.starts == 1 && sink.abort && cancelled.finish_reason == FinishReason::Cancelled,
            "incomplete prefill cancellation did not arrive");
    const auto recovered = handles[1].wait();
    require(recovered.generated_token_ids == baseline.generated_token_ids,
            "queued request changed after prefill cancellation");
    empty(engine);
    const auto cancelled_stats = engine.runtime_stats();
    require(cancelled_stats.cancelled_prefills == 1 &&
                cancelled_stats.cancelled_prefill_computed_tokens &&
                cancelled_stats.waiting_cancelled_requests == 1,
            "missing cancellation counters");
    auto expired = engine.submit(make(12), request(3), OutputConsumerMode::Aggregate, {},
                                 Clock::now() - std::chrono::seconds(1));
    request_error(RequestErrorKind::QueueTimeout, [&] { (void)expired.wait(); });
    require(engine.runtime_stats().waiting_expired_requests == 1, "expired head remained queued");
    empty(engine);
    std::vector<GenerationSubmission> excess;
    for (unsigned i = 0; i < 11; ++i) { excess.push_back({make(4), request(1)}); }
    request_error(RequestErrorKind::Overloaded,
                  [&] { (void)engine.submit_group(std::move(excess)); });
    empty(engine);

    // The same pool admits all eight shorter requests. Seven rows finish
    // together while the eighth spans another prompt pass.
    std::vector<GenerationSubmission> compact;
    for (unsigned i = 0; i < 8; ++i) { compact.push_back({make(6 + i), request(5)}); }
    auto short_batch = engine.submit_group(std::move(compact));
    unsigned high    = 0;
    const auto until = Clock::now() + std::chrono::seconds(30);
    while (high < 8 && Clock::now() < until) {
        const auto stats = engine.runtime_stats();
        high             = std::max(high, stats.running_requests);
        require(stats.device_main_kv_occupied_pages <= 8, "overbooked KV");
        if (!stats.waiting_requests && !stats.running_requests) { break; }
        std::this_thread::yield();
    }
    for (auto& h : short_batch) {
        const auto result = h.wait();
        require(!result.generated_token_ids.empty() && result.generated_token_ids.size() <= 5,
                "invalid compact result length");
    }
    empty(engine);
    const auto done = engine.runtime_stats();
    require(high == 8 && done.shared_prefill_passes && done.decode_row_rounds > done.decode_rounds,
            "the eight-way workload never formed a compact batch");
    require(done.active_kv->peak_requests == 8 && done.active_kv->peak_occupied_pages == 8 &&
                done.active_kv->peak_tokens >= 64 && done.active_kv->peak_tokens <= 76 + 8 * 4,
            "invalid mixed batch frontier");
    (void)engine.generate(make(7), request(1));
    empty(engine);
    const auto last = *engine.runtime_stats().active_kv;
    require(last.peak_requests == 1 && last.peak_tokens == 7 && last.peak_occupied_pages == 1,
            "a new busy period kept the previous peak or missed a terminal prefill");
    std::cout << "PASS HYV3 admission: lanes=" << high
              << " full-window queued=" << held.waiting_requests
              << " pages=" << held.device_main_kv_occupied_pages
              << " cancelled frontier=" << done.cancelled_prefill_computed_tokens
              << " decode rows/rounds=" << done.decode_row_rounds << '/' << done.decode_rounds
              << " pages after=" << done.device_main_kv_occupied_pages << std::endl;
}

void prefix_contract(const char* path) {
    auto options                    = settings(path);
    options.kv_capacity             = KvCapacityPolicy::explicit_capacity(576);
    options.hyv3_prefix_cache_mib   = 1;
    Engine engine(options);
    const auto memory               = engine.memory_summary();
    const auto page_bytes           = memory.kv_payload_bytes / memory.kv_capacity_page_groups;
    constexpr std::uint64_t kPrefixBytes = std::uint64_t{1} << 20;
    const auto prefix_pages = (kPrefixBytes + page_bytes - 1) / page_bytes;
    require(memory.kv_capacity_page_groups == 9 && prefix_pages == 1,
            "HYV3 prefix fixture did not reserve its one page");
    auto make = [&](unsigned n) { return engine.prepare_tokens(prompt(n), false); };
    // Eight active pages leave one whole page per lane. An over-share prompt receives the
    // remaining context instead of an immediate zero-output submission.
    require(engine.concurrent_output_budget(make(31)) == 34 &&
                engine.concurrent_output_budget(make(63)) == 2 &&
                engine.concurrent_output_budget(make(65)) == 448 &&
                engine.concurrent_output_budget(make(500)) == 13,
            "prefix reservation was not deducted from the concurrent output budget");

    const auto idle = [&] {
        const auto stats = engine.runtime_stats();
        require(!engine.has_failed() && !stats.waiting_requests && !stats.running_requests &&
                    stats.active_kv && !stats.active_kv->tokens &&
                    stats.device_main_kv_occupied_pages == prefix_pages &&
                    stats.device_main_kv_lease_pages <= prefix_pages,
                "HYV3 prefix cache did not return to its fixed idle footprint");
    };
    const auto run = [&](const std::vector<TokenId>& tokens, bool reuse) {
        auto result = engine.generate(engine.prepare_tokens(tokens, false), request(1, reuse));
        require(!result.generated_token_ids.empty(), "prefix request returned no output");
        idle();
        return result;
    };
    const auto a = prefix_prompt(80, 1);
    const auto b = prefix_prompt(80, 2);
    require(run(a, true).reused_prompt_tokens == 0, "cold prefix A unexpectedly hit");
    require(run(a, true).reused_prompt_tokens == 64, "warm prefix A did not hit");
    require(run(a, false).reused_prompt_tokens == 0, "disabled request read prefix A");
    require(run(b, false).reused_prompt_tokens == 0, "disabled request read prefix B");
    // The one-entry cache still holds A: the disabled B neither filled nor evicted an entry.
    require(run(a, true).reused_prompt_tokens == 64,
            "disabled request B changed the existing prefix entry");
    require(run(b, true).reused_prompt_tokens == 0,
            "disabled request B published a prefix entry");
    const auto stats = engine.runtime_stats();
    require(stats.prefix_cache_hits == 2 && stats.prefix_cache_reused_tokens == 128,
            "prefix hit accounting includes a disabled request or lost an enabled hit");

    std::vector<GenerationSubmission> fair;
    for (unsigned i = 0; i < 8; ++i) {
        fair.push_back(
            {engine.prepare_tokens(prefix_prompt(63, 30 + i), false), request(2)});
    }
    auto handles = engine.submit_group(std::move(fair));
    for (auto& handle : handles) {
        require(handle.wait().generated_token_ids.size() == 2,
                "a fair-share request did not receive its complete output");
    }
    idle();
    require(engine.runtime_stats().active_kv->peak_requests == 8,
            "the derived fair-share entitlement did not admit all eight lanes");
    std::cout << "PASS HYV3 prefix request contract: one reserved page, disabled read/write "
                 "bypassed, two enabled hits, eight fair-share lanes\n";
}

void prefix_capacity(const char* path) {
    {
        auto automatic                  = settings(path);
        automatic.max_context           = 64;
        automatic.max_concurrency       = 32;
        automatic.kv_capacity           = KvCapacityPolicy::automatic();
        automatic.hyv3_prefix_cache_mib = 64;
        Engine engine(automatic);
        const auto memory = engine.memory_summary();
        require(memory.kv_capacity == 3392 && memory.kv_capacity_page_groups == 53 &&
                    memory.kv_capacity_max_page_groups == 53,
                "automatic KV capacity did not include the 21-page prefix reservation");
    }

    auto invalid                  = settings(path);
    invalid.max_context           = 128;
    invalid.max_concurrency       = 32;
    invalid.kv_capacity           = KvCapacityPolicy::explicit_capacity(1408);
    invalid.hyv3_prefix_cache_mib = 64;
    invalid.cuda_graph_mode       = CudaGraphMode::On;
    bool rejected                 = false;
    try {
        Engine engine(invalid);
    } catch (const std::invalid_argument& error) {
        rejected = std::string(error.what()).find("complete max-context sequence") !=
                   std::string::npos;
    }
    require(rejected, "HYV3 accepted a prefix reservation without one complete context");

    auto options                  = settings(path);
    options.max_context           = 64;
    options.max_concurrency       = 32;
    options.max_pending_requests  = 4;
    options.kv_capacity           = KvCapacityPolicy::explicit_capacity(1408);
    options.hyv3_prefix_cache_mib = 64;
    options.cuda_graph_mode       = CudaGraphMode::On;
    Engine engine(options);
    const auto memory             = engine.memory_summary();
    require(memory.kv_capacity_page_groups == 22,
            "near-full prefix fixture did not retain one active page");
    std::vector<GenerationSubmission> group;
    for (unsigned i = 0; i < 4; ++i) {
        group.push_back({engine.prepare_tokens(prefix_prompt(64, 10 + i), false), request(1)});
    }
    auto handles = engine.submit_group(std::move(group));
    for (auto& handle : handles) {
        const auto result = handle.wait();
        require(!result.generated_token_ids.empty() && result.finish_reason != FinishReason::None,
                "near-full prefix request did not finish normally");
    }
    const auto stats = engine.runtime_stats();
    require(!engine.has_failed() && !stats.waiting_requests && !stats.running_requests &&
                stats.device_main_kv_occupied_pages == 21 && stats.active_kv &&
                !stats.active_kv->tokens,
            "one-active-page graph Engine failed or leaked a request frontier");
    std::cout << "PASS HYV3 prefix capacity: automatic pool includes prefix, invalid startup "
                 "rejected, four requests completed with one active page and CUDA Graphs\n";
}

// With the exact same input, chunking, KV encoding and operators, delivery may
// change addresses only. The scores must agree bit for bit, including cache misses.
std::vector<float> scores(const char* path, ExpertResidency placement, bool split = false) {
    auto options             = settings(path);
    options.purpose          = EnginePurpose::CausalScoring;
    options.max_concurrency  = 1;
    options.expert_residency = placement;
    if (placement != ExpertResidency::Device) {
        options.expert_cache_bytes = 512ULL << 20;
        if (split) { options.hybrid_experts.host_bytes = 512ULL << 20; }
    }
    Engine engine(std::move(options));
    auto tokens      = prompt(69);
    tokens[64]       = 314;
    tokens[65]       = 2718;
    const auto first = engine.score_tokens(tokens, 65);
    require(first.size() == 4, "wrong score window");
    for (const auto value : first) { require(std::isfinite(value) && value <= 0, "invalid score"); }
    const auto second = engine.score_tokens(tokens, 65);
    require(first == second, "replaying a score window changed the result");
    empty(engine);
    const auto stats = engine.runtime_stats().experts;
    if (placement != ExpertResidency::Device) {
        require(stats.routes == 2ULL * 68 * 47 * 8 && stats.hits && stats.hits < stats.routes &&
                    !stats.cpu_routes && stats.transferred_bytes && stats.slots,
                "missing expert cache hit, miss, or transfer accounting");
    }
    std::cout << "PASS HYV3 scoring "
              << (split                                ? "mixed"
                  : placement == ExpertResidency::Host ? "host"
                  : placement == ExpertResidency::Disk ? "disk"
                                                       : "device")
              << " routes=" << stats.routes << " hits=" << stats.hits
              << " transferred=" << stats.transferred_bytes << std::endl;
    return first;
}
} // namespace

int main() {
    const char* path = std::getenv("NINFER_HYV3_ARTIFACT");
    int count        = 0;
    if (!path || cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { return 77; }
    try {
        queue(path);
        prefix_contract(path);
        prefix_capacity(path);
        const auto reference = scores(path, ninfer::ExpertResidency::Device);
        require(scores(path, ninfer::ExpertResidency::Host) == reference, "host changed scores");
        require(scores(path, ninfer::ExpertResidency::Disk) == reference, "disk changed scores");
        require(scores(path, ninfer::ExpertResidency::Host, true) == reference,
                "mixed changed scores");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
