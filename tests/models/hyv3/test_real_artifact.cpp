#include "artifact/reader.h"
#include "core/device.h"
#include "models/hyv3/model.h"
#include "models/hyv3/parameters.h"
#include "models/hyv3/program.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "runtime/engine/device_profile.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::models::hyv3;
using Rows = std::vector<std::uint32_t>;

void require(bool ok, const char* reason) {
    if (!ok) { throw std::runtime_error(reason); }
}

template <class Call>
void reject(Call&& call) {
    try {
        call();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("HYV3 accepted an invalid request");
}

// Read every public logit (excluding the output head's padding). The FP32 output is
// an observable boundary, so replays at the same shape must agree bit for bit.
Rows read(Program& program, unsigned count, unsigned domain) {
    const auto logits = program.logits(count);
    require(logits.dtype == DType::FP32, "HYV3 rounded public logits before sampling");
    Rows data(std::size_t(count) * domain);
    const auto size = domain * sizeof(data.front());
    CUDA_CHECK(cudaMemcpy2DAsync(data.data(), size, logits.data,
                                 logits.ne[0] * sizeof(data.front()), size, count,
                                 cudaMemcpyDeviceToHost, program.stream()));
    CUDA_CHECK(cudaStreamSynchronize(program.stream()));
    for (auto value : data) {
        require((value & 0x7f800000U) != 0x7f800000U, "nonfinite HYV3 logit");
    }
    return data;
}

std::vector<Rows> run(const Parameters& parameters, DeviceContext& device, KvCacheStorage storage,
                      bool graphs) {
    const ProgramOptions options{.max_context   = 320,
                                 .kv_capacity   = 384,
                                 .prefill_chunk = 96,
                                 .sequences     = 3,
                                 .storage       = storage,
                                 .cuda_graphs   = graphs};
    const auto plan = Program::plan_memory(parameters, options);
    Program program(parameters, device, options);
    require(program.prepare_graphs() == (graphs ? 6U : 0U), "missing compact graph profile");
    const auto actual = program.memory();
    require(actual.kv_bytes == plan.kv_bytes && actual.table_bytes == plan.table_bytes &&
                actual.workspace_bytes == plan.workspace_bytes && actual.physical_pages == 6 &&
                !actual.allocated_pages && !actual.reserved_pages,
            "HYV3 allocation differs from the startup plan or graph capture leaked pages");
    const auto token_bytes = storage == KvCacheStorage::BFloat16 ? 98304U : 50688U;
    require(plan.kv_bytes == token_bytes * options.kv_capacity, "wrong HYV3 KV planes");
    const auto domain = parameters.public_token_count;
    reject([&] { (void)program.reserve(0, 0); });
    require(program.reserve(2, 320) && !program.reserve(0, 65) && program.reserve(0, 64),
            "HYV3 overcommitted the shared pool or lost an unused page");
    require(program.memory().allocated_pages == 0 && program.memory().reserved_pages == 6,
            "reservation should not materialize pages");
    const std::int32_t invalid[]{static_cast<std::int32_t>(domain)};
    const std::int32_t next[]{314, 2718};
    const std::uint32_t duplicate[]{2, 2};
    reject([&] { program.forward(2, invalid); });
    reject([&] { program.decode(duplicate, next); });
    reject([&] { program.truncate(2, 1); });
    require(!program.memory().allocated_pages && !program.position(2), "bad input grew KV");
    const std::int32_t short_prompt[]{120000, 42, 314, 2718};
    std::vector<std::int32_t> long_prompt(63, 42);
    long_prompt.front() = 120000;
    const PromptPiece prompts[]{{0, short_prompt, true}, {2, long_prompt, true}};
    program.forward_pieces(prompts);
    std::vector<Rows> results{read(program, 2, domain)};
    require(program.memory().allocated_pages == 2 && program.position(0) == 4,
            "compact prefill did not grow pages on demand");
    const std::uint32_t reversed[]{2, 0}, forward[]{0, 2};
    program.decode(reversed, next);
    results.push_back(read(program, 2, domain));
    require(program.position(2) == 64 && program.memory().allocated_pages == 2,
            "frontier 64 acquired a page early");
    program.decode(forward, next);
    results.push_back(read(program, 2, domain));
    require(program.position(2) == 65 && program.position(0) == 6 &&
                program.memory().allocated_pages == 3,
            "compact decode crossed a page incorrectly");
    program.truncate(2, 64);
    program.truncate(0, 5);
    require(program.memory().allocated_pages == 2 && program.memory().reserved_pages == 4,
            "truncate did not return a page to its reservation");
    program.decode(forward, next);
    require(read(program, 2, domain) == results.back(), "page reuse changed public logits");
    std::vector<std::int32_t> tail(96, 23);
    program.forward(2, tail, false);
    reject([&] { (void)program.logits(1); });
    tail.resize(95);
    program.forward(2, tail, false);
    require(program.position(2) == 256 && program.memory().allocated_pages == 5,
            "chunked prefill grew the wrong frontier");
    program.decode(reversed, next);
    results.push_back(read(program, 2, domain));
    require(program.position(2) == 257 && program.memory().allocated_pages == 6,
            "missing long-range page");
    program.reset(0);
    const std::uint32_t one[]{2};
    program.decode(one, std::span(next, 1));
    results.push_back(read(program, 1, domain));
    program.reset(2);
    require(program.reserve(1, 1), "could not reuse released pages in another lane");
    program.decode(std::array<std::uint32_t, 1>{1}, std::span(next, 1));
    results.push_back(read(program, 1, domain));
    reject([&] { program.forward(1, short_prompt); });
    program.reset(1);
    require(!program.memory().allocated_pages && !program.memory().reserved_pages,
            "mixed decode leaked a lease or reservation");
    return results;
}

// A twelve-lane compact decode takes the K/V products through the vector kernel's wide form; the
// eager Program and the captured Graph must publish the same logits at every width the wide route
// covers (9 to 12 rows). The route probe asserts that the branch is actually selected at 9, 10, 11
// and 12 and not at 8 (or at 13 in run_thirteen): an eager decode increments the wide-path counter
// once per layer, and a Graph capture does so while capturing each width, so a changed condition
// fails here rather than only changing the sums silently. The branch's own numbers are covered at
// the operator layer by tests/ops/linear/test_gguf_vector_rows.cpp, whose K/V pair case fails when
// GgufColumnsAlone is off.
std::vector<Rows> run_wide(const Parameters& parameters, DeviceContext& device,
                           KvCacheStorage storage, bool graphs) {
    const ProgramOptions options{.max_context   = 64,
                                 .kv_capacity   = 768,
                                 .prefill_chunk = 64,
                                 .sequences     = 12,
                                 .storage       = storage,
                                 .cuda_graphs   = graphs};
    if (graphs) { ops::detail::reset_gguf_wide_vector_calls(); }
    Program program(parameters, device, options);
    require(program.prepare_graphs() == (graphs ? 12U : 0U), "missing wide graph profile");
    if (graphs) {
        for (std::int32_t width = 9; width <= 12; ++width) {
            require(ops::detail::gguf_wide_vector_calls(width) > 0,
                    "graph capture did not select the wide K/V route at 9..12");
        }
        require(ops::detail::gguf_wide_vector_calls(8) == 0,
                "graph capture selected the wide K/V route at width 8");
    }
    for (std::uint32_t lane = 0; lane < 12; ++lane) {
        require(program.reserve(lane, 64), "wide reservation failed");
    }
    const std::int32_t prompt[]{120000, 42, 314, 2718};
    std::vector<PromptPiece> pieces;
    for (std::uint32_t lane = 0; lane < 12; ++lane) {
        pieces.push_back({lane, std::span<const std::int32_t>(prompt), true});
    }
    program.forward_pieces(pieces);
    std::vector<Rows> results{read(program, 12, parameters.public_token_count)};
    const std::array<std::uint32_t, 12> lanes{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    const std::array<std::int32_t, 12> next{2718, 2718, 2718, 2718, 2718, 2718,
                                            2718, 2718, 2718, 2718, 2718, 2718};
    // Width 8 is the last width below the wide route.
    if (!graphs) { ops::detail::reset_gguf_wide_vector_calls(); }
    program.decode(std::span(lanes).first(8), std::span(next).first(8));
    results.push_back(read(program, 8, parameters.public_token_count));
    if (!graphs) {
        require(ops::detail::gguf_wide_vector_calls(8) == 0,
                "eager decode selected the wide K/V route at width 8");
    }
    // One decode step at each width of the wide route, reading only that step's rows.
    for (std::size_t n = 9; n <= 12; ++n) {
        if (!graphs) { ops::detail::reset_gguf_wide_vector_calls(); }
        program.decode(std::span(lanes).first(n), std::span(next).first(n));
        results.push_back(read(program, static_cast<unsigned>(n), parameters.public_token_count));
        if (!graphs) {
            require(ops::detail::gguf_wide_vector_calls(static_cast<std::int32_t>(n)) > 0,
                    "eager decode did not select the wide K/V route at 9..12");
        }
    }
    return results;
}

// A thirteen-lane compact decode leaves the wide vector route at once (9 to 12 rows are its
// widths); the eager Program and the captured Graph must publish the same logits there too.
std::vector<Rows> run_thirteen(const Parameters& parameters, DeviceContext& device,
                               KvCacheStorage storage, bool graphs) {
    const ProgramOptions options{.max_context   = 64,
                                 .kv_capacity   = 896,
                                 .prefill_chunk = 64,
                                 .sequences     = 13,
                                 .storage       = storage,
                                 .cuda_graphs   = graphs};
    if (graphs) { ops::detail::reset_gguf_wide_vector_calls(); }
    Program program(parameters, device, options);
    require(program.prepare_graphs() == (graphs ? 13U : 0U), "missing thirteen-lane graph profile");
    if (graphs) {
        // The same capture selects the wide route at 12 and not at the thirteenth lane.
        require(ops::detail::gguf_wide_vector_calls(12) > 0,
                "thirteen-lane capture lost the twelve-lane wide K/V route");
        require(ops::detail::gguf_wide_vector_calls(13) == 0,
                "graph capture selected the wide K/V route at width 13");
    }
    for (std::uint32_t lane = 0; lane < 13; ++lane) {
        require(program.reserve(lane, 64), "thirteen-lane reservation failed");
    }
    const std::int32_t prompt[]{120000, 42, 314, 2718};
    std::vector<PromptPiece> pieces;
    for (std::uint32_t lane = 0; lane < 13; ++lane) {
        pieces.push_back({lane, std::span<const std::int32_t>(prompt), true});
    }
    program.forward_pieces(pieces);
    std::vector<Rows> results{read(program, 13, parameters.public_token_count)};
    std::array<std::uint32_t, 13> lanes{};
    std::array<std::int32_t, 13> next{};
    for (std::uint32_t lane = 0; lane < 13; ++lane) { lanes[lane] = lane; }
    next.fill(2718);
    if (!graphs) { ops::detail::reset_gguf_wide_vector_calls(); }
    program.decode(lanes, next);
    results.push_back(read(program, 13, parameters.public_token_count));
    if (!graphs) {
        require(ops::detail::gguf_wide_vector_calls(13) == 0,
                "eager decode selected the wide K/V route at width 13");
    }
    return results;
}

// One piece of twelve tokens in a one-lane pass is a prompt chunk, not a decode batch: run()
// classifies a pass by pieces.size() == t, so this pass keeps the matrix K/V route instead of the
// wide vector route a twelve-lane compact decode takes. The route probe observes decode-shaped
// widths only, so this case guards what is observable: the pass is accepted, it advances the
// frontier by the whole piece, and the same twelve tokens delivered in two pieces publish the same
// greedy token with logits inside a batch width's own scatter.
std::vector<Rows> run_one_piece(const Parameters& parameters, DeviceContext& device,
                                KvCacheStorage storage) {
    const ProgramOptions options{.max_context   = 64,
                                 .kv_capacity   = 128,
                                 .prefill_chunk = 64,
                                 .sequences     = 2,
                                 .storage       = storage,
                                 .cuda_graphs   = false};
    Program program(parameters, device, options);
    require(program.reserve(0, 64) && program.reserve(1, 64), "one-piece reservation failed");
    const std::int32_t prompt[]{120000, 42, 314, 2718};
    const std::int32_t piece[]{2718, 314, 42, 2718, 314, 42, 2718, 314, 42, 2718, 314, 42};
    program.forward(0, prompt);
    program.forward(1, prompt);
    program.forward(0, piece);
    std::vector<Rows> results{read(program, 1, parameters.public_token_count)};
    program.forward(1, std::span(piece).first(8), false);
    program.forward(1, std::span(piece).subspan(8));
    results.push_back(read(program, 1, parameters.public_token_count));
    require(program.position(0) == 16 && program.position(1) == 16,
            "the twelve-token piece did not advance its frontier by twelve");
    return results;
}

// The prefix cache copies complete 64-token page groups. A cached replay is a different prefill
// width from the full pass, so its public logits need not be bit-identical (run_one_piece measures
// the width's scatter); what must hold is that the copied KV pages give the same greedy token and
// no grossly different logits. The same test also checks that reset keeps the entry, that
// find_prefix rejects a different first page and that truncate clamps at the adopted prefix.
std::vector<Rows> run_prefix(const Parameters& parameters, DeviceContext& device,
                             KvCacheStorage storage) {
    const ProgramOptions options{.max_context        = 320,
                                 .kv_capacity        = 448,
                                 .prefill_chunk      = 160,
                                 .sequences          = 3,
                                 .storage            = storage,
                                 .cuda_graphs        = false,
                                 .prefix_cache_pages = 2};
    Program program(parameters, device, options);
    require(program.memory().reserved_pages == 2,
            "prefix cache did not hold its configured page reservation");
    const auto domain = parameters.public_token_count;
    std::vector<std::int32_t> prompt(130);
    prompt[0] = 120000;
    for (std::size_t i = 1; i < prompt.size(); ++i) {
        prompt[i] = 100 + static_cast<std::int32_t>((i * 37) % 1000);
    }
    require(program.reserve(0, 130), "prefix reference reservation failed");
    program.forward(0, prompt, true);
    const auto reference = read(program, 1, domain);
    program.reset(0);

    require(program.reserve(0, 130), "prefix fill reservation failed");
    program.forward(0, std::span(prompt).first(64), false);
    program.cache_prefix(0, prompt);
    program.reset(0);
    require(program.reserve(0, 130), "prefix hit reservation failed");
    require(program.find_prefix(prompt) == 64, "cache entry did not survive reset");
    program.adopt_prefix(0, 64);
    require(program.position(0) == 64, "adopt_prefix did not advance to the prefix");
    program.truncate(0, 0);
    require(program.position(0) == 64, "truncate rolled back below the adopted prefix");
    auto other = prompt;
    other[5] ^= 1;
    require(program.find_prefix(other) == 0, "cache matched a different first page");
    program.forward(0, std::span(prompt).subspan(64), true);
    const auto cached = read(program, 1, domain);
    program.reset(0);

    std::size_t differing = 0, reference_top = 0, cached_top = 0;
    double largest = 0.0, scale = 0.0, reference_best = -1.0e30, cached_best = -1.0e30;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const float a = std::bit_cast<float>(reference[i]);
        const float b = std::bit_cast<float>(cached[i]);
        differing += a != b ? 1 : 0;
        largest = std::max(largest, double(std::fabs(a - b)));
        scale   = std::max(scale, double(std::fabs(a)));
        if (a > reference_best) { reference_best = a, reference_top = i; }
        if (b > cached_best) { cached_best = b, cached_top = i; }
    }
    std::cout << "  prefix cache: " << differing << " of " << reference.size()
              << " logits differ from the full pass, largest |difference| " << largest
              << " against largest |logit| " << scale << ", greedy " << reference_top
              << " against " << cached_top << "\n";
    require(cached_top == reference_top, "prefix adoption changed the greedy token");
    require(largest <= 0.25 * scale, "prefix adoption moved its logits far beyond a width's scatter");
    return {reference, cached};
}

constexpr std::uint32_t kPrefixPage = 64;

std::vector<std::int32_t> make_prefix_prompt(std::size_t size, std::uint32_t seed) {
    std::vector<std::int32_t> prompt(size);
    prompt[0] = 120000;
    for (std::size_t i = 1; i < size; ++i) {
        prompt[i] = 100 + static_cast<std::int32_t>((i * 37 + seed * 101) % 1000);
    }
    return prompt;
}

void fill_prefix_entry(Program& program, std::span<const std::int32_t> tokens) {
    require(program.reserve(0, static_cast<std::uint32_t>(tokens.size())),
            "prefix fill reservation failed");
    program.forward(0, tokens.first(kPrefixPage), false);
    program.cache_prefix(0, tokens);
    program.reset(0);
}

// 63/64 are shorter than a page and must miss; a 65-token prompt whose first page matches
// hits exactly one page. Flipping the 64th token changes the cached page, while the 65th
// token is outside it. adopt_prefix pins truncate at the adopted page.
void run_prefix_boundaries(const Parameters& parameters, DeviceContext& device,
                           KvCacheStorage storage) {
    const ProgramOptions options{.max_context        = 320,
                                 .kv_capacity        = 512,
                                 .prefill_chunk      = 160,
                                 .sequences          = 2,
                                 .storage            = storage,
                                 .cuda_graphs        = false,
                                 .prefix_cache_pages = 3};
    Program program(parameters, device, options);
    require(program.memory().reserved_pages == 3,
            "three-page prefix cache did not reserve three pages");
    auto prompt = make_prefix_prompt(130, 1);
    fill_prefix_entry(program, prompt);

    require(program.find_prefix(std::span(prompt).first(63)) == 0,
            "a 63-token prompt matched the prefix cache");
    require(program.find_prefix(std::span(prompt).first(64)) == 0,
            "a 64-token prompt matched instead of needing at least one suffix token");
    require(program.find_prefix(std::span(prompt).first(65)) == 64,
            "a 65-token prompt did not match its complete first page");

    auto flipped_page = prompt;
    flipped_page[63] ^= 1;
    require(program.find_prefix(std::span(flipped_page).first(65)) == 0,
            "the cache matched a page whose 64th token differed");

    auto changed_suffix = prompt;
    changed_suffix[64] ^= 1;
    require(program.find_prefix(std::span(changed_suffix).first(65)) == 64,
            "changing only the 65th token broke the first-page hit");

    require(program.reserve(0, 130), "prefix boundary reservation failed");
    require(program.find_prefix(prompt) == 64, "prefix boundary entry did not hit");
    program.adopt_prefix(0, 64);
    require(program.position(0) == 64, "adopt_prefix did not advance to the page frontier");
    program.truncate(0, 0);
    require(program.position(0) == 64, "truncate rolled back below the adopted prefix at 0");
    program.truncate(0, 63);
    require(program.position(0) == 64, "truncate rolled back below the adopted prefix at 63");
    program.reset(0);
    require(program.find_prefix(prompt) == 64, "reset dropped the cached prefix");
    std::cout << "  prefix boundaries: 63/64 miss, 65 hit, page flip miss, suffix change hit, "
                 "truncate floors at 64\n";
}

// Three entries A/B/C; touching A and then filling D must evict B (least recently used).
void run_prefix_lru(const Parameters& parameters, DeviceContext& device, KvCacheStorage storage) {
    const ProgramOptions options{.max_context        = 320,
                                 .kv_capacity        = 512,
                                 .prefill_chunk      = 160,
                                 .sequences          = 2,
                                 .storage            = storage,
                                 .cuda_graphs        = false,
                                 .prefix_cache_pages = 3};
    Program program(parameters, device, options);
    auto a = make_prefix_prompt(80, 11);
    auto b = make_prefix_prompt(80, 22);
    auto c = make_prefix_prompt(80, 33);
    auto d = make_prefix_prompt(80, 44);
    fill_prefix_entry(program, a);
    fill_prefix_entry(program, b);
    fill_prefix_entry(program, c);
    require(program.find_prefix(a) == 64, "LRU fixture lost A");
    fill_prefix_entry(program, d);
    require(program.find_prefix(b) == 0, "filling D did not evict the least-recently-used B");
    require(program.find_prefix(a) == 64, "filling D evicted the touched A");
    require(program.find_prefix(c) == 64, "filling D evicted C");
    require(program.find_prefix(d) == 64, "filling D did not retain D");
    std::cout << "  prefix LRU: A/B/C retained, A touched, D evicted B\n";
}

// An empty one-page cache makes A, B and A three separate cold lookups.
void run_prefix_one_page_cold(const Parameters& parameters, DeviceContext& device,
                              KvCacheStorage storage) {
    const ProgramOptions options{.max_context        = 320,
                                 .kv_capacity        = 384,
                                 .prefill_chunk      = 160,
                                 .sequences          = 2,
                                 .storage            = storage,
                                 .cuda_graphs        = false,
                                 .prefix_cache_pages = 1};
    Program program(parameters, device, options);
    require(program.memory().reserved_pages == 1, "one-page prefix cache reserved the wrong size");
    auto a = make_prefix_prompt(80, 55);
    auto b = make_prefix_prompt(80, 66);
    require(program.find_prefix(a) == 0, "an empty cache reported a hit");
    fill_prefix_entry(program, a);
    require(program.find_prefix(a) == 64, "A did not hit after being cached");
    require(program.find_prefix(b) == 0, "B hit without ever being cached");
    fill_prefix_entry(program, b);
    require(program.find_prefix(b) == 64, "B did not hit after being cached");
    require(program.find_prefix(a) == 0, "one-page cache kept A after B was cached");
    fill_prefix_entry(program, a);
    require(program.find_prefix(a) == 64, "A did not hit after a second cold fill");
    std::cout << "  prefix one-page cold: A/B/A all cold before their fill\n";
}

// The cache copies the first 64-token page group. A program that prefills 64 tokens and then
// runs a suffix uses the same arithmetic as one that adopts the copied page and runs the same
// suffix, so its public logits must agree bit for bit. Raw KV bytes are not exposed by the
// Program API; any copied-page bit difference is observable in these suffix logits.
void run_prefix_kv_copy(const Parameters& parameters, DeviceContext& device,
                        KvCacheStorage storage) {
    const auto domain = parameters.public_token_count;
    auto prompt       = make_prefix_prompt(130, 77);
    const std::span<const std::int32_t> suffix(prompt.data() + 64, 4);
    Rows reference;
    {
        const ProgramOptions options{.max_context   = 320,
                                     .kv_capacity   = 384,
                                     .prefill_chunk = 160,
                                     .sequences     = 2,
                                     .storage       = storage,
                                     .cuda_graphs   = false};
        Program program(parameters, device, options);
        require(program.reserve(0, 130), "prefix reference reservation failed");
        program.forward(0, std::span(prompt).first(64), false);
        program.forward(0, suffix, true);
        require(program.position(0) == 68, "reference prefix frontier is wrong");
        reference = read(program, 1, domain);
    }
    {
        const ProgramOptions options{.max_context        = 320,
                                     .kv_capacity        = 448,
                                     .prefill_chunk      = 160,
                                     .sequences          = 2,
                                     .storage            = storage,
                                     .cuda_graphs        = false,
                                     .prefix_cache_pages = 2};
        Program program(parameters, device, options);
        fill_prefix_entry(program, prompt);
        require(program.reserve(0, 130), "prefix copy reservation failed");
        require(program.find_prefix(prompt) == 64, "prefix copy lookup did not hit");
        program.adopt_prefix(0, 64);
        require(program.position(0) == 64, "prefix copy did not start at 64");
        program.forward(0, suffix, true);
        require(program.position(0) == 68, "prefix copy suffix advanced the wrong frontier");
        const auto cached = read(program, 1, domain);
        require(cached == reference, "adopted prefix KV changed suffix logits bitwise");
        program.reset(0);
        require(program.find_prefix(prompt) == 64, "reset dropped the cached page for replay");
        require(program.reserve(0, 130), "prefix copy replay reservation failed");
        program.adopt_prefix(0, 64);
        program.forward(0, suffix, true);
        require(read(program, 1, domain) == reference,
                "reset/re-adopt changed suffix logits bitwise");
    }
    std::cout << "  prefix KV copy: " << reference.size()
              << " suffix logits bitwise equal after adopt and after reset/re-adopt\n";
}

// A prefix reservation is outside the active pool. The smallest useful configuration still fits
// one complete context and captures only the widths that pool can reserve; a configuration that
// cannot fit one complete context is rejected before graph warmup or request admission.
void run_prefix_capacity(const Parameters& parameters, DeviceContext& device,
                         KvCacheStorage storage) {
    reject([&] {
        const ProgramOptions invalid{.max_context        = 128,
                                     .kv_capacity        = 128,
                                     .prefill_chunk      = 64,
                                     .sequences          = 4,
                                     .storage            = storage,
                                     .cuda_graphs        = true,
                                     .prefix_cache_pages = 1};
        Program program(parameters, device, invalid);
    });
    reject([&] {
        const ProgramOptions invalid{.max_context   = 128,
                                     .kv_capacity   = 64,
                                     .prefill_chunk = 64,
                                     .sequences     = 1,
                                     .storage       = storage,
                                     .cuda_graphs   = false};
        Program program(parameters, device, invalid);
    });

    const ProgramOptions options{.max_context        = 64,
                                 .kv_capacity        = 128,
                                 .prefill_chunk      = 64,
                                 .sequences          = 4,
                                 .storage            = storage,
                                 .cuda_graphs        = true,
                                 .prefix_cache_pages = 1};
    Program program(parameters, device, options);
    require(program.prepare_graphs() == 1,
            "one active page did not narrow graph warmup to one compact row");
    require(program.memory().physical_pages == 2 && program.memory().reserved_pages == 1 &&
                !program.memory().allocated_pages,
            "near-full graph warmup changed the prefix reservation");
    require(program.reserve(0, 64) && !program.reserve(1, 1),
            "one active page did not admit exactly one complete context");
    auto prompt = make_prefix_prompt(64, 91);
    program.forward(0, prompt, true);
    (void)read(program, 1, parameters.public_token_count);
    program.reset(0);
    require(program.reserve(1, 1), "the single active page was not reusable on another lane");
    program.reset(1);
    require(!program.memory().allocated_pages && program.memory().reserved_pages == 1,
            "near-full prefix Program leaked a page or reservation");
    std::cout << "  prefix capacity: invalid plans rejected, one-page graph warmup and lifecycle "
                 "passed\n";
}
} // namespace

int main() {
    using namespace ninfer;
    const char* path = std::getenv("NINFER_HYV3_ARTIFACT");
    if (!path) {
        std::cout << "SKIP HYV3 real artifact, NINFER_HYV3_ARTIFACT unset\n";
        return 77;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { return 77; }
    try {
        DeviceContext device(0);
        device.bind_to_current_thread();
        const artifact::Reader reader(path);
        auto model = models::hyv3::load_model(reader, device);
        const models::hyv3::Parameters parameters(*model);
        for (auto type : {KvCacheStorage::Int8Group64, KvCacheStorage::BFloat16}) {
            const auto eager  = run(parameters, device, type, false);
            const auto graphs = run(parameters, device, type, true);
            require(eager == graphs, "HYV3 CUDA Graph replay changed public logits");
            const auto wide_eager  = run_wide(parameters, device, type, false);
            const auto wide_graphs = run_wide(parameters, device, type, true);
            require(wide_eager == wide_graphs, "HYV3 twelve-lane graph replay changed public logits");
            const auto& gpu = device.rank(0).props;
            if (std::string_view(gpu.name) == "NVIDIA GeForce RTX 5070 Ti" && gpu.major == 12 &&
                gpu.minor == 0 && gpu.multiProcessorCount == 70) {
                auto profile = runtime::compiled_device_route_profile(
                    "nvidia-geforce-rtx-5070-ti-sm120", 70);
                require(profile.has_value(), "RTX 5070 Ti compiled route profile is missing");
                ops::install_device_route_profile(
                    std::make_shared<const ops::DeviceRouteProfile>(std::move(*profile)));
                const auto profiled_eager  = run_wide(parameters, device, type, false);
                const auto profiled_graphs = run_wide(parameters, device, type, true);
                ops::install_device_route_profile(nullptr);
                require(profiled_eager == wide_eager && profiled_graphs == wide_graphs,
                        "P1/P4 profile routes changed whole-model public logits");
                std::cout << "  RTX 5070 Ti profile: P1/P4 eager and Graph logits match the "
                             "default whole-model routes bitwise\n";
            }
            const auto thirteen_eager  = run_thirteen(parameters, device, type, false);
            const auto thirteen_graphs = run_thirteen(parameters, device, type, true);
            require(thirteen_eager == thirteen_graphs,
                    "HYV3 thirteen-lane graph replay changed public logits");
            (void)run_prefix(parameters, device, type);
            run_prefix_boundaries(parameters, device, type);
            run_prefix_lru(parameters, device, type);
            run_prefix_one_page_cold(parameters, device, type);
            run_prefix_kv_copy(parameters, device, type);
            run_prefix_capacity(parameters, device, type);
            const auto one_piece = run_one_piece(parameters, device, type);
            std::size_t differing = 0, single_top = 0, split_top = 0;
            double largest = 0.0, scale = 0.0;
            std::vector<float> single_logits(one_piece[0].size()), split_logits(one_piece[1].size());
            for (std::size_t i = 0; i < single_logits.size(); ++i) {
                single_logits[i] = std::bit_cast<float>(one_piece[0][i]);
                split_logits[i]  = std::bit_cast<float>(one_piece[1][i]);
            }
            const auto margin = [](const std::vector<float>& logits, std::size_t& top) {
                double best = -1.0e30, second = -1.0e30;
                for (std::size_t i = 0; i < logits.size(); ++i) {
                    if (logits[i] > best) {
                        second = best, best = logits[i], top = i;
                    } else if (logits[i] > second) {
                        second = logits[i];
                    }
                }
                return best - second;
            };
            const double single_margin = margin(single_logits, single_top);
            const double split_margin  = margin(split_logits, split_top);
            for (std::size_t i = 0; i < single_logits.size(); ++i) {
                differing += single_logits[i] != split_logits[i] ? 1 : 0;
                largest   = std::max(largest, double(std::fabs(single_logits[i] - split_logits[i])));
                scale     = std::max(scale, double(std::fabs(single_logits[i])));
            }
            std::cout << "  single-piece twelve-token pass: " << differing << " of "
                      << single_logits.size() << " logits differ from the two-piece pass, "
                      << "largest |difference| " << largest << " against largest |logit| " << scale
                      << ", greedy " << single_top << " (margin " << single_margin << ") against "
                      << split_top << " (margin " << split_margin << ")\n";
            // A coarse guard, not a precision criterion: the two deliveries compute the same
            // sentence at different batch widths, and a width reorders the sums, so every logit moves
            // (all 120,818 differ) by at most 4.4% of the largest one (0.0408 and 0.0433 measured).
            // A quarter of the largest logit therefore catches gross faults only -- another mask,
            // another position base, a garbage read -- and leaves room for another host's rounding;
            // the greedy token must survive, and its margin is about eight times the move. This
            // prompt-shaped pass is not a decode batch, so its route is not what run_wide probes.
            require(largest <= 0.25 * scale,
                    "a single-piece twelve-token pass moved its logits far beyond a batch width's "
                    "scatter");
            require(single_top == split_top,
                    "a single-piece twelve-token pass lost the two-piece pass's greedy token");
            std::cout << "PASS HYV3 " << (type == KvCacheStorage::BFloat16 ? "BF16" : "INT8-G64")
                      << " mixed pages and graph parity, public logits per row "
                      << parameters.public_token_count << ", twelve- and thirteen-lane decode"
                      << " parity, single-piece prefill parity" << std::endl;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
