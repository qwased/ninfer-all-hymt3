#include "runtime/engine/hyv3_core.h"

#include "artifact/reader.h"
#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/device_wait.h"
#include "core/paged_kv_page.h"
#include "core/pinned_memory.h"
#include "core/startup.h"
#include "models/hyv3/experts.h"
#include "models/hyv3/program.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/program/planning/output_budget.h"
#include "ninfer/ops/logprob_topk.h"
#include "ninfer/ops/readout_logprobs.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/target_logprobs.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/effective_thinking_budget.h"
#include "runtime/engine/generation_budget.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/scheduler.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <deque>
#include <future>
#include <limits>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <variant>

namespace ninfer::runtime {
namespace {
namespace hy = models::hyv3;
using Clock  = Hyv3Core::Clock;
using Event =
    std::variant<GenerationStart, PromptProgress, GenerationTimingObservation, OutputDelta>;

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

std::uint64_t elapsed_ns(Clock::time_point from, Clock::time_point to) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count());
}

std::size_t free_bytes() {
    std::size_t available = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&available, &total));
    return available;
}

void validate(EngineOptions& options, const DeviceContext& device) {
    if (device.size() != 1 || options.tensor_parallel || options.enable_vision) {
        throw std::invalid_argument("HYV3 runs text on one GPU");
    }
    const auto& hybrid  = options.hybrid_experts;
    const bool streamed = options.expert_residency != ExpertResidency::Device;
    if (hybrid.experts_per_token || hybrid.token_alpha || hybrid.cpu_threads ||
        (hybrid.dma_share && (!streamed || *hybrid.dma_share != 1.0F)) || hybrid.mapped_misses ||
        hybrid.tail_skip_rank || hybrid.route_bias != 0 || hybrid.route_bias_prompts ||
        hybrid.adaptive_cache || !hybrid.record_profile.empty() ||
        !hybrid.routing_profile.empty() ||
        (!streamed && (options.expert_cache_bytes || hybrid.prefill_buffers))) {
        throw std::invalid_argument(
            "HYV3 uses the trained top eight and computes every expert on the GPU. "
            "Host and disk support staged copies with --expert-dma-share 1");
    }
    if ((options.kv_cache != KvCacheStorage::Int8Group64 &&
         options.kv_cache != KvCacheStorage::BFloat16) ||
        options.max_context == 0 || options.prefill_chunk > 2048 ||
        options.pending_timeout_ms == 0 || options.kv_page_budget_mib ||
        options.kv_resident_positions) {
        throw std::invalid_argument(
            "HYV3 requires --kv-dtype bf16 or int8, --kv-capacity, a positive "
            "context and queue timeout, and a prefill chunk of at most 2048");
    }
    if (options.speculative.lookup_ngram ||
        options.speculative.backend != SpeculativeBackend::None ||
        options.speculative.ngram_draft_tokens || options.rope_yarn ||
        options.rope_yarn_factor != 1.0F || options.rope_scaling_factor != 1.0F ||
        options.prefill_stall_budget_ms || options.fast_prefill_kernel ||
        !options.ngram_table.path.empty() || options.ngram_table.disabled) {
        throw std::invalid_argument(
            "HYV3 requires native RoPE, ordinary decoding and fixed prefill chunks");
    }
    if (streamed && options.cuda_graph_mode == CudaGraphMode::On) {
        throw std::invalid_argument("HYV3 host and disk delivery require eager execution");
    }
    options.speculative.automatic = false;
}

void report_model(const artifact::Reader& reader, const hy::Model& model, LoadSummary& load,
                  ModelMetadata& metadata) {
    const auto& stats         = model.storage_stats();
    load.architecture         = models::architecture_name(models::Architecture::Hyv3);
    load.model_name           = model.info().name;
    load.prefill_signature    = "hyv3";
    load.upload_seconds       = stats.upload_seconds;
    load.artifact_bytes_read  = stats.read_bytes;
    load.host_to_device_bytes = stats.h2d_bytes;
    load.peak_staging_bytes   = stats.peak_staging_bytes;
    load.pinned_weight_bytes  = stats.pinned_bytes;
    load.device_object_count  = stats.device_object_count;
    load.host_object_count    = stats.host_object_count;
    load.rope.native_context  = model.config().max_position_embeddings;
    metadata.model_id         = load.model_name;
    metadata.native_context   = load.rope.native_context;
    metadata.vocab_size       = model.resources().public_token_count;
    metadata.embedding_size   = model.config().hidden_size;
    std::set<std::string> formats;
    for (const auto& object : reader.directory().objects) {
        if (const auto* tensor = std::get_if<artifact::TensorObject>(&object)) {
            std::uint64_t elements = 1;
            for (const auto extent : tensor->shape) { elements *= extent; }
            metadata.parameters += elements;
            metadata.weight_bytes += tensor->bytes;
            formats.emplace(tensor->format);
        }
    }
    load.weight_formats.assign(formats.begin(), formats.end());
    for (const auto& name : formats) {
        if (!metadata.weights_id.empty()) { metadata.weights_id += "+"; }
        metadata.weights_id += name;
    }
}

// All rows share one sampling launch. The count plane stays indexed by sequence,
// while sampling configs, logits and output records follow the compact batch.
struct Sampler {
    const std::int32_t domain;
    DeviceBuffer configs, positions, draws, counts, ids, values, lse, flag, read_ids, read_values;
    PinnedHostBuffer staging, logprobs, readout;
    WorkspaceArena scratch;

    Sampler(std::int32_t tokens, std::size_t rows)
        : domain(tokens), configs(rows * sizeof(ops::SamplingConfig)),
          positions(rows * sizeof(TokenId)), draws(positions.bytes),
          counts(rows * tokens * sizeof(TokenId)),
          ids(rows * kMaximumTokenLogprobs * sizeof(TokenId)), values(ids.bytes),
          lse(rows * sizeof(float)), flag(sizeof(int)),
          read_ids(rows * kMaximumReadoutTokens * sizeof(TokenId)), read_values(read_ids.bytes),
          staging(configs.bytes + positions.bytes + draws.bytes),
          logprobs(ids.bytes + values.bytes), readout(read_ids.bytes + read_values.bytes),
          scratch(std::max<std::size_t>(
              {256, ops::sampling_workspace_capacity_bytes(tokens, 1, static_cast<int>(rows)),
               ops::logprob_topk_workspace_capacity_bytes(tokens, static_cast<int>(rows))})) {
        const int enabled = 1;
        flag.copy_from_host(&enabled, sizeof(enabled));
    }

    std::size_t bytes() const {
        return configs.bytes + positions.bytes + draws.bytes + counts.bytes + ids.bytes +
               values.bytes + lse.bytes + flag.bytes + read_ids.bytes + read_values.bytes +
               scratch.capacity();
    }

    void gather(const Tensor& logits, int n, cudaStream_t stream) {
        Tensor indices(ids.p, DType::I32, {ops::kLogprobTopK, 1, n});
        Tensor scores(values.p, DType::FP32, {ops::kLogprobTopK, 1, n});
        Tensor normalizer(lse.p, DType::FP32, {1, n});
        const Tensor enabled(flag.p, DType::I32, {1});
        auto scope = scratch.scope();
        ops::logprob_topk(logits.view({logits.ne[0], 1, n}),
                          static_cast<const ops::SamplingConfig*>(configs.p), nullptr, domain,
                          indices, scores, normalizer, enabled, scratch, stream);
        auto* dst        = static_cast<std::byte*>(logprobs.data());
        const auto bytes = n * kMaximumTokenLogprobs * sizeof(TokenId);
        CUDA_CHECK(cudaMemcpyAsync(dst, ids.p, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(dst + ids.bytes, values.p, bytes, cudaMemcpyDeviceToHost, stream));
    }

    void read(const Tensor& logits, int row, std::span<const TokenId> tokens, cudaStream_t stream) {
        const auto offset = row * kMaximumReadoutTokens;
        auto* source      = static_cast<TokenId*>(readout.data()) + offset;
        auto* dest =
            reinterpret_cast<float*>(static_cast<std::byte*>(readout.data()) + read_ids.bytes) +
            offset;
        std::copy(tokens.begin(), tokens.end(), source);
        Tensor indices(static_cast<TokenId*>(read_ids.p) + offset, DType::I32,
                       {static_cast<int>(kMaximumReadoutTokens)});
        Tensor results(static_cast<float*>(read_values.p) + offset, DType::FP32,
                       {static_cast<int>(kMaximumReadoutTokens)});
        CUDA_CHECK(cudaMemcpyAsync(indices.data, source, tokens.size_bytes(),
                                   cudaMemcpyHostToDevice, stream));
        ops::readout_logprobs(logits.slice(1, row, 1), indices, static_cast<int>(tokens.size()),
                              domain, results, stream);
        CUDA_CHECK(cudaMemcpyAsync(dest, results.data, tokens.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
    }

    RawTokenLogprob record(int row, TokenId token, std::uint32_t reads) {
        RawTokenLogprob out{.id = token, .logprob = kLogprobSentinel};
        const auto* indices = static_cast<TokenId*>(logprobs.data());
        const auto* scores =
            reinterpret_cast<float*>(static_cast<std::byte*>(logprobs.data()) + ids.bytes);
        for (std::size_t k = 0; k < kMaximumTokenLogprobs; ++k) {
            const auto index  = row * kMaximumTokenLogprobs + k;
            out.top_ids[k]    = indices[index];
            out.top_values[k] = scores[index];
            if (indices[index] == token) { out.logprob = scores[index]; }
        }
        out.readout_count = reads;
        const auto* data =
            reinterpret_cast<float*>(static_cast<std::byte*>(readout.data()) + read_ids.bytes);
        std::copy_n(data + row * kMaximumReadoutTokens, reads, out.readout_values.begin());
        return out;
    }
};
} // namespace

bool is_hyv3_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) { return false; }
    try {
        return hy::is_hyv3(artifact::Reader(path));
    } catch (const std::exception&) { return false; }
}

struct Hyv3Core::Request {
    using SequenceHandle = std::uint32_t;
    GroupMember member;
    std::uint64_t id = 0;
    std::optional<SequenceHandle> sequence;
    std::optional<GenerationBudget> budget;
    static constexpr bool capture_pending = false, lease_hold = false;
    std::uint32_t frontier = 0;
    // Prompt tokens this request adopted from the Program's prefix cache.
    std::uint32_t reused = 0;
    TokenId feed         = 0;
    models::qwen3_5::OutputSession output;
    GenerationResult result;
    Clock::time_point submitted, admitted, prefill_end, first, last;
    std::atomic<bool> cancelled{false};
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<Event> events;
    bool done = false;
    std::exception_ptr error;

    bool is_decode_ready() const { return prefill_end != Clock::time_point{}; }

    bool streaming() const { return member.consumer_mode == OutputConsumerMode::Streaming; }

    void publish(Event event) {
        if (!streaming()) { return; }
        {
            std::lock_guard lock(mutex);
            events.push_back(std::move(event));
        }
        cv.notify_one();
    }

    void commit() {
        auto deltas  = output.commit_preview();
        auto records = output.take_content_logprobs();
        if (streaming() && !records.empty()) {
            OutputDelta* content = nullptr;
            for (auto& delta : deltas) {
                if (delta.channel == OutputChannel::Content) { content = &delta; }
            }
            if (!content) {
                deltas.push_back(OutputDelta{.channel = OutputChannel::Content});
                content = &deltas.back();
            }
            content->logprobs = records;
        }
        result.content_logprobs.insert(result.content_logprobs.end(),
                                       std::make_move_iterator(records.begin()),
                                       std::make_move_iterator(records.end()));
        for (auto& delta : deltas) {
            (delta.channel == OutputChannel::Reasoning ? result.reasoning : result.content) +=
                delta.text;
            publish(std::move(delta));
        }
    }

    void finish(FinishReason reason) {
        const auto now             = Clock::now();
        result.finish_reason       = reason;
        result.tool_calls          = output.take_tool_calls();
        result.tool_call_parse     = output.tool_call_parse_diagnostics();
        result.matched_stop_string = output.matched_stop_string();
        result.reasoning_tokens    = output.reasoning_tokens();
        result.thinking            = output.thinking_stats();
        auto& times                = result.timings;
        times.prepare_seconds      = member.prepare_seconds;
        times.total_seconds        = times.prepare_seconds + seconds(submitted, now);
        if (admitted == Clock::time_point{}) { return; }
        times.prefill_seconds = seconds(admitted, is_decode_ready() ? prefill_end : now);
        result.reused_prompt_tokens = reused;
        if (reused != 0) { result.prefix_reuse_path = PrefixReusePath::SharedStablePrefix; }
        if (first == Clock::time_point{}) { return; }
        times.decode_seconds      = seconds(prefill_end, last);
        times.first_token_seconds = times.prepare_seconds + seconds(submitted, first);
        if (member.observation.phase_timings) {
            times.prompt_wall_seconds     = seconds(admitted, first);
            times.generation_wall_seconds = seconds(first, last);
        }
    }

    void complete(std::exception_ptr failure = {}) {
        {
            std::lock_guard lock(mutex);
            error = std::move(failure);
            done  = true;
        }
        cv.notify_one();
    }
};

struct Hyv3Core::Impl {
    using Ptr        = std::shared_ptr<Request>;
    using Scheduling = Scheduler<Request>;
    DeviceContext& device;
    const EngineOptions& options;
    std::unique_ptr<hy::Model> model;
    std::unique_ptr<hy::Parameters> params;
    std::optional<models::qwen3_5::Frontend> frontend;
    std::unique_ptr<hy::Program> program;
    std::unique_ptr<Sampler> sampler;
    MemorySummary memory;
    RuntimeStats working, published;
    Scheduling scheduler;
    std::vector<Ptr> slots;
    std::deque<Ptr> pending;
    std::mutex mutex;
    std::condition_variable cv;
    std::uint64_t next_id   = 1;
    std::size_t outstanding = 0;
    bool stopping = false, failed = false;
    bool reset_peaks = false;
    std::thread worker;
    std::uint32_t decode_run = 0;

    Impl(EngineOptions& settings, DeviceContext& context, LoadSummary& load,
         ModelMetadata& metadata)
        : device(context), options(settings), slots(options.max_concurrency) {
        const auto start = Clock::now();
        validate(settings, device);
        StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
        const artifact::Reader reader(options.artifact_path);
        inspect.complete();
        install_device_route_profile_for(options, device);
        StartupPhaseScope target(options.startup_observer, StartupPhase::TargetPlan);
        model  = hy::load_model(reader, device, &options.startup_observer,
                                {.artifact          = options.artifact_path,
                                 .experts           = options.expert_residency,
                                 .expert_host_bytes = options.hybrid_experts.host_bytes});
        params = std::make_unique<hy::Parameters>(*model);
        device.synchronize();
        memory.available_after_weights_bytes = free_bytes();
        report_model(reader, *model, load, metadata);
        target.complete();
        StartupPhaseScope front(options.startup_observer, StartupPhase::FrontendInitialize);
        frontend.emplace(models::qwen3_5::make_frontend(
            model->resources(), {.chat_template_path = options.chat_template_path,
                                 .architecture       = models::Architecture::Hyv3,
                                 .vision_enabled     = false,
                                 .max_context        = options.max_context}));
        front.complete();
        StartupPhaseScope init(options.startup_observer, StartupPhase::ProgramInitialize);
        initialize_program(settings);
        init.complete();
        StartupPhaseScope warm(options.startup_observer, StartupPhase::CudaGraphPrepare);
        const auto before   = free_bytes();
        const auto profiles = program->prepare_graphs();
        device.synchronize();
        memory.available_after_startup_bytes = free_bytes();
        if (profiles) {
            const auto after = memory.available_after_startup_bytes;
            if (before >= after) {
                memory.cuda_graph_measured_bytes = before - after;
            } else {
                memory.cuda_graph_measured_bytes.reset();
            }
        }
        warm.complete();
        report_program(profiles);
        StartupPhaseScope finalize(options.startup_observer, StartupPhase::EngineFinalize);
        scheduler.allow_concurrent_prefill(options.concurrent_prefill);
        working.active_kv.emplace();
        scheduler.configure_decode_rounds(options.decode_rounds_per_prefill
                                              ? options.decode_rounds_per_prefill
                                              : std::max(1U, options.prefill_chunk / 64),
                                          options.prefill_chunk);
        publish_locked();
        if (options.purpose == EnginePurpose::Generation) { start_worker(); }
        load.load_seconds = seconds(start, Clock::now());
        finalize.complete();
    }

    void initialize_program(EngineOptions& settings) {
        const auto domain            = static_cast<int>(model->resources().public_token_count);
        const auto lanes             = options.max_concurrency;
        constexpr std::uint32_t page = kPagedKVPageSize;
        if (options.max_context > model->config().max_position_embeddings) {
            throw std::invalid_argument("HYV3 context exceeds the native window");
        }
        const auto window      = (options.max_context + page - 1) / page;
        const auto prefix_mib  = options.hyv3_prefix_cache_mib;
        const bool resident    = options.expert_residency == ExpertResidency::Device;
        const bool auto_graphs = options.cuda_graph_mode == CudaGraphMode::Auto;
        const bool auto_chunk  = options.prefill_chunk == 0;
        hy::ProgramOptions plan{options.max_context,
                                window * page,
                                auto_chunk ? std::min(options.max_context, 2048U)
                                           : options.prefill_chunk,
                                lanes,
                                options.kv_cache,
                                resident && resolve_cuda_graphs(options, false)};
        sampler = std::make_unique<Sampler>(domain, lanes);
        const auto base = hy::Program::plan_memory(*params, plan);
        const auto page_group_bytes = base.kv_bytes / base.physical_pages;
        if (prefix_mib != 0) {
            const auto bytes = std::uint64_t(prefix_mib) << 20;
            const auto count = (bytes + page_group_bytes - 1) / page_group_bytes;
            const auto maximum    = std::uint64_t(window) * lanes;
            const auto page_limit = std::numeric_limits<std::uint32_t>::max() / page;
            if (maximum > page_limit || count > page_limit - maximum) {
                throw std::invalid_argument("--prefix-cache-mib is too large");
            }
            plan.prefix_cache_pages = std::max(1U, static_cast<std::uint32_t>(count));
        }
        SequenceCapacityCurve curve;
        curve.main_page_tokens = page;
        curve.minimum_main_page_groups = window + plan.prefix_cache_pages;
        curve.maximum_main_page_groups = window * lanes + plan.prefix_cache_pages;
        plan.kv_capacity = curve.minimum_main_page_groups * page;
        if (options.kv_capacity.mode == KvCapacityMode::Explicit &&
            options.kv_capacity.explicit_tokens != 0) {
            const auto total =
                1ULL + (static_cast<std::uint64_t>(options.kv_capacity.explicit_tokens) - 1ULL) /
                           page;
            if (total < curve.minimum_main_page_groups) {
                throw std::invalid_argument(
                    "HYV3 explicit KV capacity must leave one complete max-context sequence "
                    "after the prefix reservation (needs " +
                    std::to_string(curve.minimum_main_page_groups) + " total pages, has " +
                    std::to_string(total) + ")");
            }
        }
        // Fit the requested pool before allocating any Program storage. On a tight device
        // keep decode graphs if a smaller automatic prompt chunk buys enough room. A user
        // supplied chunk or graph mode is binding. The resolver reports infeasible budgets.
        for (;;) {
            const auto minimum                     = hy::Program::plan_memory(*params, plan);
            const auto allowance                   = options.cuda_graph_allowance_bytes
                                                         ? options.cuda_graph_allowance_bytes
                                                         : hy::Program::graph_allowance_bytes(plan);
            memory.cuda_graph_allowance_bytes      = plan.cuda_graphs ? allowance : 0;
            curve.minimum_device_reservation_bytes = minimum.kv_bytes + minimum.table_bytes +
                                                     minimum.workspace_bytes + sampler->bytes() +
                                                     memory.cuda_graph_allowance_bytes;
            curve.bytes_per_additional_main_page_group = page_group_bytes;
            if (kv_capacity_fits(options.kv_capacity, curve,
                                 memory.available_after_weights_bytes)) {
                break;
            }
            if (auto_chunk && plan.prefill_chunk > 128) {
                plan.prefill_chunk = std::bit_floor(plan.prefill_chunk - 1);
            } else if (auto_graphs && plan.cuda_graphs) {
                plan.cuda_graphs = false;
                if (auto_chunk) { plan.prefill_chunk = std::min(options.max_context, 2048U); }
                publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                                   "HYV3: reserving the requested KV pool leaves too little "
                                   "memory for CUDA Graphs, using eager decode");
            } else {
                break;
            }
        }
        settings.prefill_chunk   = plan.prefill_chunk;
        settings.cuda_graph_mode = resolved_cuda_graph_mode(plan.cuda_graphs);
        std::unique_ptr<hy::Experts> experts;
        if (options.expert_residency != ExpertResidency::Device) {
            // The automatic expert cache may fill only what remains after one complete context,
            // its prefix reservation (or the explicit pool), Program buffers and driver headroom.
            // The sampler was already allocated when delivery queries free memory.
            const auto floor     = resolve_kv_capacity(options.kv_capacity, curve,
                                                       memory.available_after_weights_bytes);
            const auto requested = floor.mode == KvCapacityMode::Explicit
                                       ? floor.runtime_reservation_bytes
                                       : curve.minimum_device_reservation_bytes;
            const auto& hybrid   = options.hybrid_experts;
            ExpertDeliveryOptions delivery;
            delivery.cache_bytes = options.expert_cache_bytes;
            delivery.keep_free_bytes =
                requested - sampler->bytes() +
                std::max<std::size_t>(floor.automatic_headroom_bytes, 512ULL << 20);
            delivery.banks =
                hybrid.prefill_buffers ? hybrid.prefill_buffers : (delivery.cache_bytes ? 1U : 2U);
            delivery.disk = {hybrid.mirror, hybrid.direct};
            experts       = std::make_unique<hy::Experts>(*params, device,
                                                          std::max(plan.prefill_chunk, lanes), delivery);
            experts->prime();
            const auto staged = experts->memory();
            curve.minimum_device_reservation_bytes +=
                staged.cache_bytes + staged.bank_bytes + staged.metadata_bytes;
        }
        const auto resolved =
            resolve_kv_capacity(options.kv_capacity, curve, memory.available_after_weights_bytes);
        plan.kv_capacity = resolved.resolved_tokens;
        program = std::make_unique<hy::Program>(*params, device, plan, std::move(experts));
        device.synchronize();
        const auto actual   = program->memory();
        const auto& storage = model->storage_stats();
        auto arena    = [](std::size_t bytes) { return ArenaMemorySummary{bytes, bytes, bytes}; };
        memory.device = device.rank(0).device;
        memory.max_context                       = plan.max_context;
        memory.kv_cache                          = options.kv_cache;
        memory.kv_capacity_mode                  = resolved.mode;
        memory.kv_capacity                       = plan.kv_capacity;
        memory.kv_capacity_page_groups           = actual.physical_pages;
        memory.kv_capacity_max_page_groups       = resolved.maximum_main_page_groups;
        memory.kv_capacity_increment_bytes       = resolved.bytes_per_additional_main_page_group;
        memory.kv_capacity_headroom_bytes        = resolved.automatic_headroom_bytes;
        memory.minimum_runtime_reservation_bytes = resolved.minimum_runtime_reservation_bytes;
        memory.planned_slack_bytes               = resolved.planned_slack_bytes;
        memory.weights                           = arena(storage.device_capacity_by_rank.at(0));
        memory.sequence                          = arena(actual.kv_bytes + actual.table_bytes);
        const auto staged                        = program->expert_memory();
        memory.workspace = arena(actual.workspace_bytes + sampler->bytes() + staged.bank_bytes +
                                 staged.metadata_bytes);
        memory.expert_cache_bytes = staged.cache_bytes;
        memory.kv_payload_bytes   = actual.kv_bytes;
        memory.runtime_reservation_bytes =
            memory.sequence.capacity_bytes + memory.workspace.capacity_bytes +
            memory.expert_cache_bytes + memory.cuda_graph_allowance_bytes;
    }

    void report_program(std::uint32_t profiles) const {
        const auto& plan      = program->options();
        const auto actual     = program->memory();
        const auto staged     = program->expert_memory();
        const auto mib        = [](std::size_t n) { return double(n) / 1048576; };
        const char* placement = options.expert_residency == ExpertResidency::Device ? "device"
                                : options.expert_residency == ExpertResidency::Host ? "host"
                                                                                    : "disk";
        const std::string prefix =
            plan.prefix_cache_pages == 0
                ? "no prefix retention"
                : std::to_string(plan.prefix_cache_pages) + "-page prefix cache";
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "HYV3: %u lanes, context %u, prefill %u, %s experts, %s, %s, "
            "%s pool %u tokens (%u pages), weights %.1f MiB, KV %.1f MiB, tables %.2f MiB, "
            "workspace including sampler and banks %.1f MiB, free %.1f MiB",
            plan.sequences, plan.max_context, plan.prefill_chunk, placement,
            profiles ? "CUDA Graphs" : "eager", prefix.c_str(),
            plan.storage == KvCacheStorage::Int8Group64 ? "INT8-G64" : "BF16", plan.kv_capacity,
            actual.physical_pages, mib(memory.weights.capacity_bytes), mib(actual.kv_bytes),
            mib(actual.table_bytes), mib(memory.workspace.capacity_bytes),
            mib(memory.available_after_startup_bytes));
        if (profiles) {
            publish_diagnostic(
                options.diagnostic_observer, DiagnosticLevel::Info,
                "HYV3: %u compact decode graphs, allowance %.1f MiB, free memory change %.1f MiB",
                profiles, mib(memory.cuda_graph_allowance_bytes),
                memory.cuda_graph_measured_bytes ? mib(*memory.cuda_graph_measured_bytes) : -1.0);
        }
        if (options.expert_residency != ExpertResidency::Device) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "HYV3: staged GPU experts, %u banks %.1f MiB, cache %u slots %.1f "
                               "MiB, metadata %.1f MiB, "
                               "pinned delivery %.1f MiB, pinned expert sources %.1f MiB, "
                               "file-backed experts %.1f MiB",
                               staged.banks, mib(staged.bank_bytes), staged.cache_slots,
                               mib(staged.cache_bytes), mib(staged.metadata_bytes),
                               mib(staged.pinned_bytes), mib(model->expert_pinned_bytes()),
                               mib(model->expert_file_bytes()));
        }
    }

    void start_worker() {
        std::promise<void> ready;
        auto started = ready.get_future();
        worker       = std::thread([this, ready = std::move(ready)]() mutable {
            bool bound = false;
            try {
                DeviceWaitWatch watch(device, "HYV3 Engine worker");
                device.bind_to_current_thread();
                ready.set_value();
                bound = true;
                while (boundary()) { step(); }
                drain(std::make_exception_ptr(
                          RequestError(RequestErrorKind::Unavailable, "HYV3 Engine stopped")),
                            false);
            } catch (...) {
                if (!bound) {
                    ready.set_exception(std::current_exception());
                } else {
                    drain(std::current_exception(), true);
                }
            }
        });
        try {
            started.get();
        } catch (...) {
            worker.join();
            throw;
        }
    }

    // Snapshots are taken by the sole Program owner, never by the stats reader.
    void publish_locked() {
        const auto kv                         = program->memory();
        working.device_main_kv_occupied_pages = kv.allocated_pages + kv.reserved_pages;
        working.device_main_kv_lease_pages    = kv.reserved_pages;
        working.running_requests              = 0;
        working.prefilling_requests           = 0;
        auto& usage                           = *working.active_kv;
        usage.tokens                          = 0;
        for (std::uint32_t lane = 0; lane < slots.size(); ++lane) {
            const auto& request = slots[lane];
            if (!request) { continue; }
            usage.tokens += program->position(lane);
            ++working.running_requests;
            if (!request->is_decode_ready()) { ++working.prefilling_requests; }
        }
        working.decode_ready_requests = working.running_requests - working.prefilling_requests;
        usage.peak_requests           = std::max(usage.peak_requests, working.running_requests);
        usage.peak_occupied_pages =
            std::max(usage.peak_occupied_pages, working.device_main_kv_occupied_pages);
        if (options.expert_residency != ExpertResidency::Device) {
            const auto stats   = program->expert_stats();
            const auto buffers = program->expert_memory();
            working.experts    = {.routes            = stats.pairs,
                                  .hits              = stats.pair_hits,
                                  .cpu_routes        = stats.cpu_pairs,
                                  .admitted          = stats.admissions + stats.lent_admissions,
                                  .transferred_bytes = stats.copied_bytes,
                                  .slots             = buffers.cache_slots + buffers.lent_slots};
        }
        published = working;
    }

    void release(std::uint32_t lane) {
        if (scheduler.owns_prefill_lane(lane)) { scheduler.clear_prefill_lane(lane); }
        program->reset(lane);
        slots[lane].reset();
    }

    void settle(std::uint32_t lane, FinishReason reason, std::exception_ptr error = {}) {
        auto request = slots[lane];
        if (!error) { request->finish(reason); }
        release(lane);
        {
            std::lock_guard lock(mutex);
            --outstanding;
            publish_locked();
        }
        request->complete(error);
    }

    void drain(std::exception_ptr cause, bool fatal) {
        if (fatal) {
            try {
                device.synchronize();
            } catch (...) {}
        }
        std::lock_guard lock(mutex);
        failed   = fatal;
        stopping = true;
        for (std::uint32_t lane = 0; lane < slots.size(); ++lane) {
            if (auto request = slots[lane]) {
                release(lane);
                request->complete(cause);
            }
        }
        for (auto& request : pending) { request->complete(cause); }
        pending.clear();
        outstanding = 0;
        publish_locked();
    }

    bool boundary() {
        for (std::uint32_t lane = 0; lane < slots.size(); ++lane) {
            if (auto r = slots[lane]; r && r->cancelled.load()) {
                if (!r->is_decode_ready()) {
                    ++working.cancelled_prefills;
                    working.cancelled_prefill_computed_tokens += program->position(lane);
                }
                (void)r->output.preview_terminal(FinishReason::Cancelled);
                r->commit();
                settle(lane, FinishReason::Cancelled);
            }
        }
        std::unique_lock lock(mutex);
        for (;;) {
            if (!outstanding) { publish_locked(); }
            cv.wait(lock, [&] { return stopping || outstanding != 0; });
            if (stopping) { return false; }
            if (reset_peaks) {
                working.active_kv.emplace();
                reset_peaks = false;
            }
            const auto now = Clock::now();
            for (auto it = pending.begin(); it != pending.end();) {
                auto& r = **it;
                if (r.cancelled.load()) {
                    ++working.waiting_cancelled_requests;
                    r.finish(FinishReason::Cancelled);
                    r.complete();
                } else if (now >= r.member.pending_deadline) {
                    ++working.waiting_expired_requests;
                    r.complete(std::make_exception_ptr(
                        RequestError(RequestErrorKind::QueueTimeout, "request expired in queue")));
                } else {
                    ++it;
                    continue;
                }
                working.waiting_abandoned_seconds += seconds(r.submitted, now);
                --outstanding;
                it = pending.erase(it);
            }
            publish_locked();
            if (outstanding) { break; }
        }
        for (std::uint32_t lane = 0; lane < slots.size() && !pending.empty(); ++lane) {
            if (slots[lane]) { continue; }
            if (!scheduler.should_attempt_admission(true, true, working.decode_ready_requests != 0,
                                                    decode_run, false)) {
                break;
            }
            auto request = pending.front();
            // Preserve the head when its complete lease is blocked. An active lane
            // already owns every page it can need, so it can always make progress.
            if (!program->reserve(lane, request->frontier)) {
                if (outstanding == pending.size()) {
                    throw std::logic_error("HYV3 cannot reserve a single context on an empty pool");
                }
                break;
            }
            const auto prefix = request->member.options.execution.allow_prefix_reuse
                                    ? program->find_prefix(request->member.prompt.token_ids())
                                    : 0U;
            if (prefix != 0) {
                program->adopt_prefix(lane, prefix);
                request->reused = prefix;
                ++working.prefix_cache_hits;
                working.prefix_cache_reused_tokens += prefix;
                working.reused_prompt_tokens += prefix;
            }
            slots[lane] = request;
            pending.pop_front();
            request->sequence = lane;
            request->admitted = Clock::now();
            scheduler.set_prefill_lane(lane);
            request->publish(GenerationStart{.prompt = request->member.prompt_summary,
                                             .reused_prompt_tokens = request->reused});
        }
        publish_locked();
        return true;
    }

    // The boundary snapshot includes every live lane before the forward pass. Count
    // its input rows before sampling can release any of them, including a terminal prefill.
    void record_growth(std::uint32_t rows) {
        auto& kv       = *working.active_kv;
        kv.peak_tokens = std::max(kv.peak_tokens, kv.tokens + rows);
    }

    void step() {
        const auto start     = Clock::now();
        const auto batch     = scheduler.build_round_membership(slots, options.max_concurrency);
        const auto remaining = [&](std::uint32_t lane) {
            return slots[lane]->member.prompt_summary.prompt_tokens - program->position(lane);
        };
        const auto lead =
            scheduler.select_runnable_prefill_lane(options.max_concurrency, remaining);
        const auto chunk = options.prefill_chunk;
        const auto action =
            scheduler.choose_execution(!batch.empty(), lead.has_value(), decode_run,
                                       lead ? std::min(remaining(*lead), chunk) : 0U);
        if (action == Scheduling::ExecutionAction::Decode) {
            std::array<TokenId, kMaximumConcurrency> tokens;
            for (std::size_t i = 0; i < batch.size; ++i) {
                tokens[i] = slots[batch.lanes[i]]->feed;
            }
            program->decode(batch.sequence_span(), {tokens.data(), batch.size});
            record_growth(batch.size);
            ++working.decode_rounds;
            working.decode_row_rounds += batch.size;
            ++decode_run;
            sample(batch.lane_span(), false);
            working.decode_seconds_total += seconds(start, Clock::now());
            return;
        }
        if (!lead) { throw std::logic_error("HYV3 active queue has no runnable work"); }
        decode_run = 0;
        std::array<hy::PromptPiece, kMaximumConcurrency> pieces;
        std::array<std::uint32_t, kMaximumConcurrency> ready;
        std::size_t count = 0, rows = 0;
        std::uint64_t ran  = 0;
        std::uint32_t room = chunk;
        const auto append  = [&](std::uint32_t lane) {
            const auto left   = remaining(lane);
            const auto n      = std::min(room, left);
            const auto tokens = slots[lane]->member.prompt.token_ids();
            pieces[count++]   = {lane, tokens.subspan(program->position(lane), n), n == left};
            if (n == left) { ready[rows++] = lane; }
            room -= n;
            ran |= 1ULL << lane;
        };
        append(*lead);
        for (std::uint32_t lane = 0; room && lane < slots.size(); ++lane) {
            if (lane != *lead && scheduler.owns_prefill_lane(lane)) { append(lane); }
        }
        program->forward_pieces({pieces.data(), count});
        for (std::size_t i = 0; i < count; ++i) {
            const auto lane = pieces[i].sequence;
            if (slots[lane]->member.options.execution.allow_prefix_reuse) {
                program->cache_prefix(lane, slots[lane]->member.prompt.token_ids());
            }
        }
        record_growth(chunk - room);
        scheduler.record_prefill_units(ran);
        if (count > 1) {
            ++working.shared_prefill_passes;
            working.shared_prefill_requests += count;
        }
        working.computed_prefill_tokens += chunk - room;
        if (!rows) {
            CUDA_CHECK(ninfer::wait_for_stream(program->stream()));
            program->check_delivery();
        }
        for (std::size_t i = 0; i < count; ++i) {
            const auto lane = pieces[i].sequence;
            auto& r         = *slots[lane];
            if (r.member.observation.prompt_progress) {
                r.publish(
                    PromptProgress{.total_prompt_tokens     = r.member.prompt_summary.prompt_tokens,
                                   .reused_prompt_tokens    = r.reused,
                                   .processed_prompt_tokens = program->position(lane),
                                   .elapsed_ns = elapsed_ns(r.admitted, Clock::now())});
            }
            if (pieces[i].logits) { scheduler.clear_prefill_lane(lane); }
        }
        if (rows) { sample({ready.data(), rows}, true); }
        working.prefill_seconds_total += seconds(start, Clock::now());
    }

    void sample(std::span<const std::uint32_t> lanes, bool prefill) {
        auto& s           = *sampler;
        const auto stream = program->stream();
        const auto width  = static_cast<int>(lanes.size());
        const auto logits = program->logits(static_cast<std::uint32_t>(width));
        auto* configs     = static_cast<ops::SamplingConfig*>(s.staging.data());
        auto* positions   = reinterpret_cast<TokenId*>(configs + slots.size());
        auto* output      = positions + slots.size();
        bool gather       = false;
        for (int i = 0; i < width; ++i) {
            const auto lane       = lanes[i];
            auto& r               = *slots[lane];
            const auto& exec      = r.member.options.execution;
            const auto& params    = exec.post_thinking_sampling && r.output.reasoning_closed()
                                        ? *exec.post_thinking_sampling
                                        : exec.sampling;
            auto& cfg             = configs[i];
            cfg                   = {};
            cfg.temperature       = params.temperature;
            cfg.top_k             = params.top_k;
            cfg.top_p             = params.top_p;
            cfg.min_p             = params.min_p;
            cfg.presence_penalty  = params.presence_penalty;
            cfg.frequency_penalty = params.frequency_penalty;
            cfg.draw = params.gumbel ? ops::kSampleDrawGumbel : ops::kSampleDrawInverseCdf;
            cfg.seed = params.seed;
            if (params.presence_penalty || params.frequency_penalty ||
                exec.post_thinking_sampling) {
                cfg.token_counts = static_cast<TokenId*>(s.counts.p) + std::size_t(lane) * s.domain;
                if (prefill) {
                    CUDA_CHECK(
                        cudaMemsetAsync(cfg.token_counts, 0, s.domain * sizeof(TokenId), stream));
                }
            }
            if (r.output.in_tool_call()) { cfg.presence_penalty = cfg.frequency_penalty = 0; }
            positions[i] = static_cast<TokenId>(program->position(lane));
            gather |= exec.logprobs;
            if (prefill && !exec.readout_tokens.empty()) {
                s.read(logits, i, exec.readout_tokens, stream);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(s.configs.p, configs, width * sizeof(*configs),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(s.positions.p, positions, width * sizeof(TokenId),
                                   cudaMemcpyHostToDevice, stream));
        if (gather) { s.gather(logits, width, stream); }
        Tensor draws(s.draws.p, DType::I32, {width});
        const Tensor logical(s.positions.p, DType::I32, {width});
        {
            auto scope = s.scratch.scope();
            ops::sample(logits, draws, s.domain,
                        static_cast<const ops::SamplingConfig*>(s.configs.p), logical,
                        prefill ? ops::kSamplePurposePrefill : ops::kSamplePurposeDecode, s.scratch,
                        stream);
        }
        CUDA_CHECK(cudaMemcpyAsync(output, draws.data, width * sizeof(TokenId),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        program->check_delivery();
        const auto now = Clock::now();
        for (int i = 0; i < width; ++i) {
            const auto lane = lanes[i];
            auto& r         = *slots[lane];
            if (r.cancelled.load()) {
                (void)r.output.preview_terminal(FinishReason::Cancelled);
                r.commit();
                settle(lane, FinishReason::Cancelled);
                continue;
            }
            const TokenId token = output[i];
            if (token < 0 || token >= s.domain) {
                settle(lane, FinishReason::None,
                       std::make_exception_ptr(RequestError(RequestErrorKind::NumericalFailure,
                                                            "HYV3 sampled an invalid token")));
                continue;
            }
            if (prefill) { r.first = r.prefill_end = now; }
            r.last           = now;
            const auto& exec = r.member.options.execution;
            RawTokenLogprob record;
            if (exec.logprobs) {
                record =
                    s.record(i, token,
                             prefill ? static_cast<std::uint32_t>(exec.readout_tokens.size()) : 0U);
            }
            const auto decision =
                r.output.preview_model({&token, 1}, r.budget->remaining(), r.budget->limit_reason(),
                                       {&record, exec.logprobs ? 1U : 0U});
            if (decision.accepted_tokens) {
                r.result.generated_token_ids.push_back(token);
                r.budget->commit(1);
                if (!prefill) { ++working.committed_decode_tokens; }
            }
            if (r.member.observation.live_timings) {
                r.publish(GenerationTimingObservation{
                    .generated_tokens =
                        static_cast<std::uint32_t>(r.result.generated_token_ids.size()),
                    .prompt_elapsed_ns     = elapsed_ns(r.admitted, r.first),
                    .generation_elapsed_ns = elapsed_ns(r.first, now)});
            }
            r.commit();
            if (decision.finished()) {
                settle(lane, decision.finish_reason);
            } else if (decision.continuation != ContinuationAction::Decode) {
                settle(lane, FinishReason::None,
                       std::make_exception_ptr(std::invalid_argument(
                           "HYV3 does not support forced reasoning control")));
            } else {
                r.feed = token;
            }
        }
    }

    Ptr prepare(GroupMember member) const {
        const auto n     = member.prompt_summary.prompt_tokens;
        const auto& exec = member.options.execution;
        if (n == 0 || n != member.prompt.token_ids().size() || n > options.max_context ||
            models::qwen3_5::PreparedPromptAccess::view(member.prompt).has_media()) {
            throw std::invalid_argument(
                "HYV3 requires a nonempty text prompt in the context window");
        }
        if (exec.branches || exec.thinking.budget || !exec.bad_words.empty() ||
            !exec.banned_scripts.empty() ||
            exec.structured_output.kind != StructuredOutputKind::None) {
            throw std::invalid_argument("HYV3 does not support branches, thinking budgets, banned "
                                        "words or scripts, or constrained generation");
        }
        for (const auto id : exec.readout_tokens) {
            if (id < 0 || id >= sampler->domain) {
                throw std::invalid_argument("HYV3 readout token outside tokenizer domain");
            }
        }
        auto r    = std::make_shared<Request>();
        r->output = frontend->make_output_session(member.prompt, member.options.stop,
                                                  member.options.output, exec.thinking);
        if (r->output.grammar_state()) {
            throw std::invalid_argument("HYV3 does not support constrained generation");
        }
        const auto capacity =
            effective_output_capacity(exec.requested_output_tokens, options.max_context, n);
        r->budget.emplace(capacity, exec.requested_output_tokens <= capacity
                                        ? FinishReason::OutputLimit
                                        : FinishReason::ContextCapacity);
        r->frontier  = n + capacity - 1;
        r->submitted = Clock::now();
        if (member.pending_deadline == Clock::time_point{}) {
            member.pending_deadline =
                r->submitted + std::chrono::milliseconds(options.pending_timeout_ms);
        }
        r->result.prompt = member.prompt_summary;
        r->member        = std::move(member);
        return r;
    }
};

Hyv3Core::Hyv3Core(EngineOptions& options, DeviceContext& device, LoadSummary& load,
                   ModelMetadata& metadata)
    : impl_(std::make_unique<Impl>(options, device, load, metadata)) {}

Hyv3Core::~Hyv3Core() {
    stop();
    if (impl_->worker.joinable()) { impl_->worker.join(); }
}

const models::qwen3_5::Frontend& Hyv3Core::frontend() const noexcept { return *impl_->frontend; }

std::vector<Hyv3Core::Submission> Hyv3Core::submit_group(std::vector<GroupMember> group) {
    std::vector<Submission> handles;
    handles.reserve(group.size());
    for (auto& member : group) { handles.push_back(Submission(impl_->prepare(std::move(member)))); }
    {
        std::lock_guard lock(impl_->mutex);
        if (impl_->stopping) {
            throw RequestError(RequestErrorKind::Unavailable, "HYV3 inference engine unavailable");
        }
        const auto capacity = impl_->slots.size() + impl_->options.max_pending_requests;
        if (impl_->outstanding + handles.size() > capacity) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        const auto before = impl_->pending.size();
        try {
            for (auto& handle : handles) {
                handle.request_->id = impl_->next_id++;
                impl_->pending.push_back(handle.request_);
            }
        } catch (...) {
            while (impl_->pending.size() > before) { impl_->pending.pop_back(); }
            throw;
        }
        if (!impl_->outstanding && !handles.empty()) { impl_->reset_peaks = true; }
        impl_->outstanding += handles.size();
    }
    impl_->cv.notify_one();
    return handles;
}

Hyv3Core::Submission::~Submission() {
    if (request_) { request_->cancelled.store(true); }
}

GenerationResult Hyv3Core::Submission::wait(OutputSink* sink,
                                            const CancellationView& cancellation) {
    if (!request_) { throw std::logic_error("empty HYV3 submission"); }
    auto r = std::move(request_);
    if (r->streaming() != (sink != nullptr)) {
        r->cancelled.store(true);
        throw std::invalid_argument("wait sink does not match the submitted consumer mode");
    }
    std::exception_ptr caller_error;
    std::vector<Event> events;
    for (;;) {
        bool done;
        {
            std::unique_lock lock(r->mutex);
            r->cv.wait_for(lock, std::chrono::milliseconds(10),
                           [&] { return r->done || !r->events.empty(); });
            done = r->done;
            events.swap(r->events);
        }
        if (!caller_error) {
            try {
                if (cancellation.requested()) { r->cancelled.store(true); }
                if (sink) {
                    for (auto& event : events) {
                        if (auto* start = std::get_if<GenerationStart>(&event)) {
                            sink->start(std::move(*start));
                        } else if (auto* progress = std::get_if<PromptProgress>(&event)) {
                            sink->progress(std::move(*progress));
                        } else if (auto* timing =
                                       std::get_if<GenerationTimingObservation>(&event)) {
                            sink->timing(std::move(*timing));
                        } else {
                            sink->publish(std::move(std::get<OutputDelta>(event)));
                        }
                    }
                }
            } catch (...) {
                caller_error = std::current_exception();
                r->cancelled.store(true);
            }
        }
        events.clear();
        if (done) { break; }
    }
    if (caller_error) { std::rethrow_exception(caller_error); }
    if (r->error) { std::rethrow_exception(r->error); }
    return std::move(r->result);
}

// A scoring Engine has one sequence and no generation worker. Program produces
// one logit row per piece, so only the prefix before the first score is chunked.
std::vector<float> Hyv3Core::score(models::qwen3_5::PreparedPrompt prompt,
                                   std::uint32_t first_target) {
    std::lock_guard lock(impl_->mutex);
    if (impl_->stopping) { throw RequestError(RequestErrorKind::Unavailable, "Engine stopped"); }
    impl_->device.bind_to_current_thread();
    auto& program     = *impl_->program;
    const auto tokens = prompt.token_ids();
    std::vector<float> scores(tokens.size() - first_target);
    if (!program.reserve(0, static_cast<std::uint32_t>(tokens.size() - 1))) {
        throw std::logic_error("HYV3 scoring could not reserve its context");
    }
    try {
        auto& s = *impl_->sampler;
        const Tensor target(s.positions.p, DType::I32, {1});
        Tensor result(s.draws.p, DType::FP32, {1});
        const auto stream = program.stream();
        for (std::size_t pos = 0; pos + 1 < tokens.size();) {
            const std::size_t count =
                pos < first_target
                    ? std::min<std::size_t>(first_target - pos, impl_->options.prefill_chunk)
                    : 1;
            program.forward(0, tokens.subspan(pos, count), pos + count >= first_target);
            pos += count;
            if (pos < first_target) { continue; }
            CUDA_CHECK(cudaMemcpyAsync(target.data, tokens.data() + pos, sizeof(TokenId),
                                       cudaMemcpyHostToDevice, stream));
            ops::target_logprobs(program.logits(1), target, s.domain, result, stream);
            CUDA_CHECK(cudaMemcpyAsync(scores.data() + pos - first_target, result.data,
                                       sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        impl_->program->check_delivery();
    } catch (...) {
        try {
            impl_->device.synchronize();
        } catch (...) {}
        program.reset(0);
        impl_->publish_locked();
        throw;
    }
    program.reset(0);
    impl_->publish_locked();
    return scores;
}

MemorySummary Hyv3Core::memory_summary() const { return impl_->memory; }

std::uint32_t Hyv3Core::concurrent_output_budget(std::uint32_t prompt_tokens) const noexcept {
    const auto& plan   = impl_->program->options();
    const auto actual  = impl_->program->memory();
    const auto active  = actual.physical_pages - plan.prefix_cache_pages;
    const auto share   = active / plan.sequences;
    const auto shape  = models::qwen3_5::detail::KVEntitlementShape{
        .capacity = plan.max_context, .backend = SpeculativeBackend::None};
    return models::qwen3_5::detail::concurrent_output_budget(shape, share, 0, prompt_tokens, {});
}

RuntimeStats Hyv3Core::runtime_stats() const {
    std::lock_guard lock(impl_->mutex);
    auto stats             = impl_->published;
    stats.waiting_requests = static_cast<std::uint32_t>(impl_->pending.size());
    const auto now         = Clock::now();
    for (const auto& request : impl_->pending) {
        if (stats.queue_entries == RuntimeStats::kQueueReportCap) { break; }
        stats.queue[stats.queue_entries++] = RuntimeStats::QueueEntry{
            .request_id = request->id, .wait_seconds = seconds(request->submitted, now)};
    }
    return stats;
}

bool Hyv3Core::is_available() const {
    std::lock_guard lock(impl_->mutex);
    return !impl_->stopping;
}

bool Hyv3Core::has_failed() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->failed;
}

void Hyv3Core::stop() noexcept {
    {
        std::lock_guard lock(impl_->mutex);
        impl_->stopping = true;
    }
    impl_->cv.notify_one();
}

} // namespace ninfer::runtime
