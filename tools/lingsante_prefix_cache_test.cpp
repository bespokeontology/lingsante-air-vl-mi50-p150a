// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Offline Unit Test for ChatPrefixCache & Frontend Outer Request Validation.
// Covers cold miss, exact_repeat hit, multi-turn delta_hit, tail_msgs system guard,
// empty messages rejection, and multimodal image bypass. Zero GPU/Python.

#include "ls_chat_prefix_cache.hpp"
#include "ls_json.hpp"
#include "ls_tokenizer.hpp"

#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace lingsante;

struct TempDirGuard {
    fs::path dir;
    ~TempDirGuard() {
        std::error_code ec;
        if (!dir.empty()) fs::remove_all(dir, ec);
    }
};

bool write_minimal_bpe_dir(const fs::path& dir) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return false;

    bool direct[256]{};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    JsonValue vocab = JsonValue::make_object();
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = direct[b] ? uint32_t(b) : uint32_t(256 + n++);
        std::string u8;
        if (cp <= 0x7Fu) {
            u8.push_back(char(cp));
        } else {
            u8.push_back(char(0xC0u | (cp >> 6)));
            u8.push_back(char(0x80u | (cp & 0x3Fu)));
        }
        vocab.set(u8, JsonValue::make_int(b));
    }

    JsonValue merges = JsonValue::make_array();
    merges.arr_val.push_back(JsonValue::make_string("h i"));
    vocab.set("hi", JsonValue::make_int(256));

    JsonValue model = JsonValue::make_object();
    model.set("type", JsonValue::make_string("BPE"));
    model.set("vocab", std::move(vocab));
    model.set("merges", std::move(merges));

    const std::vector<std::pair<std::string, int64_t>> specials = {
        {"<|startoftext|>", kBosId},
        {"<|endoftext|>", kEosId},
        {"<|role_end|>", kRoleEndId},
        {"<tool_call>", kToolCallStartId},
        {"</tool_call>", kToolCallEndId},
        {"<think>", kThinkStartId},
        {"</think>", kThinkEndId},
        {"<role>", kRoleStartId},
        {"</role>", kRoleTagEndId},
        {"<|image_pad|>", kImagePadId},
        {"<|vision_start|>", kVisionStartId},
        {"<|vision_end|>", kVisionEndId},
    };
    JsonValue added = JsonValue::make_array();
    for (const auto& sp : specials) {
        JsonValue item = JsonValue::make_object();
        item.set("id", JsonValue::make_int(sp.second));
        item.set("content", JsonValue::make_string(sp.first));
        item.set("special", JsonValue::make_bool(true));
        added.arr_val.push_back(std::move(item));
    }

    JsonValue tok_root = JsonValue::make_object();
    tok_root.set("version", JsonValue::make_string("1.0"));
    tok_root.set("model", std::move(model));
    tok_root.set("added_tokens", std::move(added));

    {
        std::ofstream ofs(dir / "tokenizer.json", std::ios::binary);
        if (!ofs) return false;
        ofs << tok_root.dumps_compact();
    }
    {
        JsonValue cfg = JsonValue::make_object();
        cfg.set("chat_template", JsonValue::make_string("ling3"));
        std::ofstream ofs(dir / "tokenizer_config.json", std::ios::binary);
        if (!ofs) return false;
        ofs << cfg.dumps_compact();
    }
    return true;
}

} // namespace

int main() {
    TempDirGuard tmp;
    tmp.dir = fs::path("/tmp") / ("ls_pc_test_" + std::to_string(::getpid()));
    if (!write_minimal_bpe_dir(tmp.dir)) {
        std::cerr << "FAIL: unable to write minimal tokenizer fixture\n";
        return 1;
    }

    LsTokenizer tok;
    tok.load((tmp.dir / "tokenizer.json").string(), (tmp.dir / "tokenizer_config.json").string());
    if (!tok.loaded()) {
        std::cerr << "FAIL: tokenizer failed to load\n";
        return 1;
    }

    ChatPrefixCache cache;
    ChatPrefixCache cold_ref;

    const std::string body_turn1 =
        "{\"model\":\"lingsante-3.1-air-vl\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"hi ocular check\"}],"
        "\"max_tokens\":64,\"temperature\":0.0}";

    // 1. Cold miss
    ChatPrefixParsedRequest r1_miss;
    if (!cache.parse_and_tokenize(body_turn1, tok, r1_miss)) {
        std::cerr << "FAIL: turn1 cold miss returned false\n";
        return 1;
    }
    if (r1_miss.delta_hit ||
        !r1_miss.outer_json.get("messages").is_array() ||
        r1_miss.outer_json.get("messages").arr_val.size() != 1u ||
        !is_valid_chat_outer_request(r1_miss)) {
        std::cerr << "FAIL: turn1 cold miss state unexpected\n";
        return 1;
    }

    // 2. Exact repeat hit (outer_json["messages"] is stripped to [] by ChatPrefixCache)
    ChatPrefixParsedRequest r1_repeat;
    if (!cache.parse_and_tokenize(body_turn1, tok, r1_repeat)) {
        std::cerr << "FAIL: turn1 exact repeat returned false\n";
        return 1;
    }
    if (!r1_repeat.delta_hit ||
        !r1_repeat.outer_json.get("messages").is_array() ||
        !r1_repeat.outer_json.get("messages").arr_val.empty() ||
        r1_repeat.prompt_ids != r1_miss.prompt_ids ||
        !is_valid_chat_outer_request(r1_repeat)) {
        std::cerr << "FAIL: turn1 exact repeat validation or prompt_ids mismatch\n";
        return 1;
    }

    // 3. Multi-turn text-only delta_hit
    const std::string body_turn2 =
        "{\"model\":\"lingsante-3.1-air-vl\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"hi ocular check\"},"
        "{\"role\":\"assistant\",\"content\":\"ready\"},"
        "{\"role\":\"user\",\"content\":\"summarize findings\"}],"
        "\"max_tokens\":64,\"temperature\":0.0}";
    ChatPrefixParsedRequest r2_warm;
    ChatPrefixParsedRequest r2_cold;
    if (!cache.parse_and_tokenize(body_turn2, tok, r2_warm) ||
        !cold_ref.parse_and_tokenize(body_turn2, tok, r2_cold)) {
        std::cerr << "FAIL: turn2 parse failed\n";
        return 1;
    }
    if (!r2_warm.delta_hit ||
        !r2_warm.outer_json.get("messages").arr_val.empty() ||
        r2_warm.prompt_ids != r2_cold.prompt_ids ||
        !is_valid_chat_outer_request(r2_warm)) {
        std::cerr << "FAIL: turn2 warm delta_hit parity or validation failed\n";
        return 1;
    }

    // 4. tail_msgs system guard: prefix with user + tail starting with system must fall back cleanly
    //    and match fresh full render (where i > 0 emits <role>SYSTEM</role>).
    const std::string body_tail_sys =
        "{\"model\":\"lingsante-3.1-air-vl\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"hi ocular check\"},"
        "{\"role\":\"system\",\"content\":\"extra policy\"},"
        "{\"role\":\"user\",\"content\":\"next step\"}],"
        "\"max_tokens\":64}";
    ChatPrefixCache cache_sys;
    ChatPrefixParsedRequest tmp_seed;
    if (!cache_sys.parse_and_tokenize(body_turn1, tok, tmp_seed)) {
        std::cerr << "FAIL: cache_sys seed failed\n";
        return 1;
    }
    ChatPrefixParsedRequest r_sys_warm;
    ChatPrefixParsedRequest r_sys_cold;
    cold_ref.clear();
    if (!cache_sys.parse_and_tokenize(body_tail_sys, tok, r_sys_warm) ||
        !cold_ref.parse_and_tokenize(body_tail_sys, tok, r_sys_cold)) {
        std::cerr << "FAIL: tail system parse failed\n";
        return 1;
    }
    if (r_sys_warm.delta_hit || r_sys_warm.prompt_ids != r_sys_cold.prompt_ids ||
        !is_valid_chat_outer_request(r_sys_warm)) {
        std::cerr << "FAIL: tail_msgs starting with system did not bypass delta_hit safely\n";
        return 1;
    }

    // 5. Empty messages rejection (T2-F08-02 path)
    bool threw_empty = false;
    try {
        ChatPrefixParsedRequest r_empty;
        (void)cache.parse_and_tokenize("{\"messages\":[]}", tok, r_empty);
    } catch (const std::exception&) {
        threw_empty = true;
    }
    if (!threw_empty) {
        std::cerr << "FAIL: empty messages array was not rejected\n";
        return 1;
    }
    ChatPrefixParsedRequest fake_empty;
    fake_empty.outer_json = parse_json("{\"messages\":[]}");
    fake_empty.delta_hit = false;
    fake_empty.prompt_ids = {1};
    if (is_valid_chat_outer_request(fake_empty)) {
        std::cerr << "FAIL: is_valid_chat_outer_request accepted cold empty messages\n";
        return 1;
    }
    ChatPrefixParsedRequest fake_no_tokens;
    fake_no_tokens.outer_json = parse_json("{\"messages\":[]}");
    fake_no_tokens.delta_hit = true;
    if (is_valid_chat_outer_request(fake_no_tokens)) {
        std::cerr << "FAIL: is_valid_chat_outer_request accepted empty prompt_ids\n";
        return 1;
    }

    // 6. Multimodal image bypass
    const std::string body_img =
        "{\"model\":\"lingsante-3.1-air-vl\","
        "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AAAA\"}},{\"type\":\"text\",\"text\":\"describe\"}]}]}";
    ChatPrefixParsedRequest r_img;
    if (!cache.parse_and_tokenize(body_img, tok, r_img)) {
        std::cerr << "FAIL: image request parse failed\n";
        return 1;
    }
    if (r_img.delta_hit || r_img.image_urls.size() != 1u ||
        r_img.image_urls[0] != "data:image/png;base64,AAAA" ||
        !is_valid_chat_outer_request(r_img)) {
        std::cerr << "FAIL: image bypass check failed\n";
        return 1;
    }

    // 7. Ling3StreamParser XML <arg_value>"..."</arg_value> quote unwrapping (both streaming & ls_coerce_param)
    {
        const JsonValue tools = parse_json(
            "[{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{"
            "\"type\":\"object\",\"properties\":{\"file_path\":{\"type\":\"string\"},\"cmd\":{\"type\":\"string\"}}}}}]");
        Ling3StreamParser sp(true, &tools, nullptr);
        std::vector<StreamToolCallDelta> deltas;
        std::string r_d, c_d;
        const std::string xml_stream =
            "</think>\n<tool_call>Read\n<arg_key>file_path</arg_key>\n"
            "<arg_value>\"receipts/ocular_baseline_profiles.json\"</arg_value>\n</tool_call>";
        for (size_t pos = 0; pos < xml_stream.size(); pos += 3u) {
            sp.feed_stream(xml_stream.substr(pos, 3u), r_d, c_d, deltas);
        }
        sp.flush_stream(r_d, c_d, deltas);
        std::string fn_name;
        std::string args_json;
        for (const auto& tc : deltas) {
            if (!tc.name.empty()) fn_name = tc.name;
            args_json += tc.arguments_delta;
        }
        JsonValue parsed_args;
        if (fn_name != "read" || !JsonParser::try_parse(args_json, parsed_args) ||
            !parsed_args.is_object() ||
            parsed_args.get("file_path").as_string() != "receipts/ocular_baseline_profiles.json") {
            std::cerr << "FAIL: quoted arg_value stream unwrapping broken: fn=" << fn_name
                      << " args=" << args_json << "\n";
            return 1;
        }
        // Multi-quote shell string must remain untouched.
        const JsonValue cmd_schema = parse_json("{\"type\":\"string\"}");
        const JsonValue multi_q = ls_coerce_param("\"echo\" \"hi\"", &cmd_schema, nullptr);
        if (!multi_q.is_string() || multi_q.as_string() != "\"echo\" \"hi\"") {
            std::cerr << "FAIL: multi-quote string was unexpectedly altered: " << multi_q.dump() << "\n";
            return 1;
        }
    }

    // 8. Stray </think>, leading newline flood, and hallucinated XML closing tags (</file_path>, </custom_id>, unclosed <arg_value>)
    {
        const JsonValue tools = parse_json(
            "[{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{"
            "\"type\":\"object\",\"properties\":{\"file_path\":{\"type\":\"string\"},\"custom_id\":{\"type\":\"string\"}}}}}]");

        // 8a. Exact session-ddd1906d Turn 2 Step 1 malformed XML stream (3-byte chunks + parse_complete)
        const std::string xml_malformed =
            "</think>\n"
            "<tool_call>read\n"
            "<arg_key>file_path</arg_key>\n"
            "<arg_value>/app/receipts/ocular_baseline_profiles.json</file_path>\n"
            "<arg_key>custom_id</arg_key>\n"
            "<arg_value>29415653-tool-read</custom_id>\n"
            "</arg_value>\n"
            "</tool_call>";

        Ling3StreamParser sp(true, &tools, nullptr);
        std::vector<StreamToolCallDelta> deltas;
        std::string r_d, c_d;
        for (size_t pos = 0; pos < xml_malformed.size(); pos += 3u) {
            sp.feed_stream(xml_malformed.substr(pos, 3u), r_d, c_d, deltas);
        }
        sp.flush_stream(r_d, c_d, deltas);
        std::string fn_name, args_json;
        for (const auto& tc : deltas) {
            if (!tc.name.empty()) fn_name = tc.name;
            args_json += tc.arguments_delta;
        }
        JsonValue parsed_args;
        if (fn_name != "read" || !JsonParser::try_parse(args_json, parsed_args) || !parsed_args.is_object() ||
            parsed_args.get("file_path").as_string() != "/app/receipts/ocular_baseline_profiles.json" ||
            parsed_args.get("custom_id").as_string() != "29415653-tool-read") {
            std::cerr << "FAIL: 8a malformed XML stream: fn=" << fn_name << " args=" << args_json << "\n";
            return 1;
        }
        const auto cr = Ling3StreamParser::parse_complete(xml_malformed, &tools, true, true);
        JsonValue cr_args;
        if (cr.tool_calls.size() != 1u || cr.tool_calls[0].name != "read" ||
            !JsonParser::try_parse(cr.tool_calls[0].arguments_json, cr_args) ||
            cr_args.get("file_path").as_string() != "/app/receipts/ocular_baseline_profiles.json" ||
            cr_args.get("custom_id").as_string() != "29415653-tool-read") {
            std::cerr << "FAIL: 8a parse_complete malformed XML\n";
            return 1;
        }

        // 8b. Stray </think> + 24 leading newlines + second stray </think>
        const std::string nl24(24u, '\n');
        const std::string stray_think = "</think>" + nl24 + "</think>";
        Ling3StreamParser sp_nl(true, &tools, nullptr);
        std::vector<StreamToolCallDelta> d_nl;
        std::string r_nl, c_nl;
        for (size_t pos = 0; pos < stray_think.size(); pos += 3u) {
            sp_nl.feed_stream(stray_think.substr(pos, 3u), r_nl, c_nl, d_nl);
        }
        sp_nl.flush_stream(r_nl, c_nl, d_nl);
        const auto cr_nl = Ling3StreamParser::parse_complete(stray_think, &tools, true, true);
        if (!c_nl.empty() || !cr_nl.content.empty()) {
            std::cerr << "FAIL: 8b stray think / newline flood leaked: stream='" << c_nl
                      << "' complete='" << cr_nl.content << "'\n";
            return 1;
        }

        // 8c. Unclosed <arg_value> directly before <arg_key> and </tool_call>
        const std::string unclosed_av =
            "<tool_call>read\n<arg_key>file_path</arg_key>\n<arg_value>/tmp/a.json\n"
            "<arg_key>custom_id</arg_key>\n<arg_value>id-7\n</tool_call>";
        Ling3StreamParser sp_u(false, &tools, nullptr);
        std::vector<StreamToolCallDelta> d_u;
        std::string r_u, c_u;
        for (size_t pos = 0; pos < unclosed_av.size(); pos += 3u) {
            sp_u.feed_stream(unclosed_av.substr(pos, 3u), r_u, c_u, d_u);
        }
        sp_u.flush_stream(r_u, c_u, d_u);
        std::string args_u;
        for (const auto& tc : d_u) args_u += tc.arguments_delta;
        JsonValue parsed_u;
        if (!JsonParser::try_parse(args_u, parsed_u) ||
            parsed_u.get("file_path").as_string() != "/tmp/a.json" ||
            parsed_u.get("custom_id").as_string() != "id-7") {
            std::cerr << "FAIL: 8c unclosed arg_value: args=" << args_u << "\n";
            return 1;
        }

        // 8d. feed_token_stream receiving think_end_id while already in State::kContent
        LsSpecialTokenIds sp_ids;
        Ling3StreamParser sp_tok(false, &tools, &sp_ids);
        std::vector<StreamToolCallDelta> d_tok;
        std::string r_tok, c_tok;
        sp_tok.feed_token_stream(sp_ids.think_end_id, "</think>", r_tok, c_tok, d_tok);
        sp_tok.flush_stream(r_tok, c_tok, d_tok);
        if (!c_tok.empty()) {
            std::cerr << "FAIL: 8d feed_token_stream leaked </think> in kContent: " << c_tok << "\n";
            return 1;
        }
    }

    std::cout << "[LS-PREFIX-CACHE-TEST] cold_miss=1 exact_repeat=1 multiturn_delta=1 "
              << "tail_sys_guard=1 empty_reject=1 image_bypass=1 arg_unquote=1 "
              << "stray_think_and_malformed_xml=1 status=PASS\n";
    return 0;
}
