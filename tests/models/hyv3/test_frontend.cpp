#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/hy4_output.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "models/registry.h"
#include <nlohmann/json.hpp>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef NINFER_SOURCE_DIR
#    error "NINFER_SOURCE_DIR is required"
#endif

namespace {
namespace fi = ninfer::models::qwen3_5::frontend;
using Json   = nlohmann::json;
int failures = 0;

void expect(bool ok, const std::string& text) {
    if (!ok) {
        std::cerr << "FAIL " << text << '\n';
        ++failures;
    }
}

std::string read(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

std::string read_fixture(const std::string& path) {
    return read(std::string(NINFER_SOURCE_DIR) + "/" + path);
}

void test_registry() {
    using ninfer::models::Architecture;
    expect(ninfer::models::resolve_architecture("HYV3ForCausalLM", "hy_v3") == Architecture::Hyv3,
           "HYV3 architecture/config pair");
    expect(ninfer::models::architecture_name(Architecture::Hyv3) == "HYV3ForCausalLM",
           "HYV3 architecture name");
}

void test_tool_parser() {
    auto contract = std::make_shared<const fi::ToolCallOutputContract>();
    constexpr std::string_view call =
        "<tool_call>get_weather<tool_sep>\n<arg_key>city</arg_key>"
        "<arg_value>Tokyo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>";
    std::vector<ninfer::GeneratedToolCall> parsed;
    ninfer::ToolCallParseDiagnostics diag;
    expect(fi::parse_hy4_calls(call, *contract, parsed, diag, true), "HYV3 call parses");
    expect(parsed.size() == 1 && parsed[0].name == "get_weather" &&
               parsed[0].arguments_json.find("\"city\":\"Tokyo\"") != std::string::npos &&
               parsed[0].arguments_json.find("\"days\":3") != std::string::npos,
           "HYV3 args normalize");
    fi::Hy4ToolCallDecoder decoder(contract, true);
    const std::string stream = "Checking.\n<tool_calls>" + std::string(call) + "</tool_calls>";
    std::string content;
    for (char byte : stream) content += decoder.feed(std::string_view(&byte, 1));
    auto tail = decoder.finish();
    content += tail.content;
    expect(content == "Checking.\n" && tail.tool_calls.size() == 1 &&
               tail.tool_calls[0].name == "get_weather",
           "HYV3 streaming decoder");
    constexpr std::string_view hy4 =
        "<tool_call:opensource>weather"
        "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Osaka"
        "</arg_value:opensource></tool_call:opensource>";
    parsed.clear();
    expect(fi::parse_hy4_calls(hy4, *contract, parsed, diag), "Hy4 default parser remains active");
    expect(parsed.size() == 1 && parsed[0].name == "weather" &&
               parsed[0].arguments_json.find("Osaka") != std::string::npos,
           "Hy4 parse semantics");
}

void test_release_sidecars() {
    const char* path = std::getenv("NINFER_HYV3_TEST_DIR");
    if (!path || !*path) {
        std::cout << "SKIP release sidecars; set NINFER_HYV3_TEST_DIR\n";
        return;
    }
    const std::string root(path);
    const std::string tj = read(root + "/tokenizer.json");
    const std::string tc = read(root + "/tokenizer_config.json");
    const std::string gj = read(root + "/generation_config.json");
    fi::Tokenizer tokenizer({tj, tc, gj});
    expect(tokenizer.vocab_size() == 120818, "HYV3 public domain excludes model padding rows");
    expect(tokenizer.default_stop_token_ids() == std::vector<int>{120025}, "HYV3 release EOS");
    for (const auto& item : Json::parse(read_fixture("tests/fixtures/hyv3/token_ids.json"))) {
        const auto text = item.at("text").get<std::string>();
        expect(tokenizer.encode(text) == item.at("ids").get<std::vector<int>>(),
               "Tokenizers reference IDs for " + text);
    }
    const std::size_t markers[] = {5, 7, 13};
    const auto windows = tokenizer.encode_with_boundaries("Hello\r\n你好", markers);
    expect(windows.input_ids == std::vector<int>{16883, 185, 17687} &&
               windows.boundaries[0].exact_frontier == 1 &&
               windows.boundaries[1].exact_frontier == 2 &&
               windows.boundaries[1].stable_frontier == 2 &&
               windows.boundaries[2].exact_frontier == 3,
           "CRLF preserves byte boundaries in the original input");
    expect(tokenizer.encode("\r\nHello", {.max_tokens = 1}) == std::vector<int>{185},
           "discarded CR consumes no token budget");
    const auto templ = fi::CompiledChatTemplate::resolve(
        read(root + "/chat_template.jinja"), "HYV3 release template",
        Json{{"bos_token", "<｜hy_begin▁of▁sentence｜>"}, {"eos_token", "<eos:6124c78e>"}});
    std::vector<fi::ChatMessage> messages{
        {.role = ninfer::ChatRole::System, .parts = {fi::ChatPart::text_part("S1")}},
        {.role = ninfer::ChatRole::System, .parts = {fi::ChatPart::text_part("S2")}},
        {.role = ninfer::ChatRole::User, .parts = {fi::ChatPart::text_part("Q")}},
    };
    fi::ChatRenderOptions opt;
    opt.tool_call_syntax = fi::ToolCallSyntax::Hyv3;
    opt.reasoning_effort = ninfer::ReasoningEffort::Low;
    auto rendered        = templ.render(messages, opt);
    const std::string expected =
        "<｜hy_begin▁of▁sentence｜>S1S2<｜reasoning_mode｜>reasoning_effort:low"
        "<｜hy_User｜>Q<｜hy_Assistant｜><think>";
    expect(rendered.text == expected, "release template joins system prompts and opens reasoning");
    expect(!rendered.model_opens_reasoning, "HYV3 prompt itself opens reasoning");
    opt.reasoning_effort = ninfer::ReasoningEffort::None;
    expect(templ.render(messages, opt).text.ends_with("<｜hy_Assistant｜><think></think>"),
           "release template closes no_think generation prefix");
    expect(tokenizer.encode("<｜hy_begin▁of▁sentence｜>").size() == 1 &&
               tokenizer.encode("<eos:6124c78e>").size() == 1,
           "BOS/EOS are individual added tokens");
}
} // namespace

int main() {
    test_registry();
    test_tool_parser();
    try {
        test_release_sidecars();
    } catch (const std::exception& e) {
        std::cerr << "FAIL sidecars: " << e.what() << '\n';
        ++failures;
    }
    if (failures) return 1;
    const char* release = std::getenv("NINFER_HYV3_TEST_DIR");
    if (!release || !*release) { return 77; }
    std::cout << "HYV3 frontend checks passed\n";
    return 0;
}
