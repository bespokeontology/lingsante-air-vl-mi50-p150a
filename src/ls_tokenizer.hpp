// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure-C++17 Exact LingSante-3.1-air-VL ByteLevel BPE Tokenizer,
// Segment-Safe ling3 Chat Template Renderer, and <think> / <tool_call><arg_key><arg_value> Streaming Parser.
// Zero Python anywhere. Links libpcre2-8.

#include "ls_config.hpp"
#include "ls_json.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lingsante {

struct ChatSegment {
    std::string text;
    bool allow_special = false;
};

struct ChatMessage {
    struct ContentPart {
        enum Kind { kText, kImage };
        Kind kind = kText;
        std::string text;
        std::string image_url;
    };
    struct ToolCall {
        std::string id;
        std::string name;
        std::string arguments_json;
    };

    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::string name;
    std::vector<ContentPart> parts; // populated when multimodal content array is used
    std::vector<ToolCall> tool_calls;
};

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct StreamToolCallDelta {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments_delta;
};

struct LsSpecialTokenIds {
    int32_t bos_id             = kBosId;
    int32_t eos_id             = kEosId;
    int32_t pad_id             = kPadId;
    int32_t role_start_id      = kRoleStartId;
    int32_t role_tag_end_id    = kRoleTagEndId;
    int32_t role_end_id        = kRoleEndId;
    int32_t tool_call_start_id = kToolCallStartId;
    int32_t tool_call_end_id   = kToolCallEndId;
    int32_t think_start_id     = kThinkStartId;
    int32_t think_end_id       = kThinkEndId;
    int32_t image_pad_id       = kImagePadId;
    int32_t vision_start_id    = kVisionStartId;
    int32_t vision_end_id      = kVisionEndId;
};

bool is_ls_thinking_enabled(const JsonValue* req_json, const JsonValue* chat_template_kwargs) noexcept;
JsonValue ls_coerce_param(const std::string& raw_value, const JsonValue* prop_schema, const JsonValue* root_schema);

// Streaming & complete ling3 parser:
//   <think>...</think> -> reasoning_content
//   <tool_call>{fn}\n<arg_key>{k}</arg_key>\n<arg_value>{v}</arg_value>\n</tool_call> -> tool_calls
class Ling3StreamParser {
public:
    explicit Ling3StreamParser(bool thinking_enabled = true,
                               const JsonValue* tools = nullptr,
                               const LsSpecialTokenIds* special_ids = nullptr);
    void reset(bool thinking_enabled = true,
               const JsonValue* tools = nullptr,
               const LsSpecialTokenIds* special_ids = nullptr);

    void set_parallel_tool_calls(bool v) noexcept { parallel_tool_calls_ = v; }

    void feed(const std::string& piece,
              std::string& out_reasoning_delta,
              std::string& out_content_delta,
              std::vector<ParsedToolCall>& out_tool_calls);

    void feed_token(int32_t token_id,
                    const std::string& piece,
                    std::string& out_reasoning_delta,
                    std::string& out_content_delta,
                    std::vector<ParsedToolCall>& out_tool_calls);

    void flush(std::string& out_reasoning_delta,
               std::string& out_content_delta,
               std::vector<ParsedToolCall>& out_tool_calls);

    void feed_token_stream(int32_t token_id,
                           const std::string& piece,
                           std::string& out_reasoning_delta,
                           std::string& out_content_delta,
                           std::vector<StreamToolCallDelta>& out_tool_deltas);

    void feed_stream(const std::string& piece,
                     std::string& out_reasoning_delta,
                     std::string& out_content_delta,
                     std::vector<StreamToolCallDelta>& out_tool_deltas);

    void flush_stream(std::string& out_reasoning_delta,
                      std::string& out_content_delta,
                      std::vector<StreamToolCallDelta>& out_tool_deltas);

    struct CompleteResult {
        std::string reasoning;
        std::string content;
        std::vector<ParsedToolCall> tool_calls;
    };
    static CompleteResult parse_complete(const std::string& text,
                                         const JsonValue* tools = nullptr,
                                         bool thinking_enabled = true,
                                         bool parallel_tool_calls = true);

    static bool is_null_word_prefix(const std::string& partial_val) noexcept;

private:
    enum class State { kReasoning, kContent, kToolCall };
    enum class ToolSubState { kSeekFnName, kSeekArgKey, kReadArgKey, kSeekArgVal, kStreamStringVal, kBufferParamVal, kSkipRest };
    State state_ = State::kReasoning;
    ToolSubState tool_sub_ = ToolSubState::kSeekFnName;
    bool thinking_enabled_ = true;
    bool parallel_tool_calls_ = true;
    LsSpecialTokenIds specials_{};
    const JsonValue* tools_ = nullptr;
    std::string buf_;
    std::string tool_buf_;
    int call_counter_ = 0;

    int cur_call_idx_ = -1;
    bool cur_invoke_open_ = false;
    int cur_param_count_ = 0;
    std::string cur_fname_;
    const JsonValue* cur_root_schema_ = nullptr;
    std::string cur_pname_;
    const JsonValue* cur_prop_schema_ = nullptr;
    std::string param_buf_;
    bool str_param_opened_ = false;
    bool content_has_non_ws_ = false;

    const JsonValue* find_tool_params(const std::string& name) const;
    void append_content_filtered(std::string& dst, const char* data, size_t len) noexcept;
    void parse_tool_block(const std::string& body, std::vector<ParsedToolCall>& out_calls);
    void process_tool_stream(std::vector<StreamToolCallDelta>& out_deltas, bool eof_block);
};

class LsTokenizer {
public:
    LsTokenizer();
    ~LsTokenizer();
    LsTokenizer(const LsTokenizer&) = delete;
    LsTokenizer& operator=(const LsTokenizer&) = delete;

    void load(const std::string& tokenizer_json_path, const std::string& tokenizer_config_path = "");

    bool loaded() const noexcept;
    int vocab_size() const noexcept;
    bool has_chat_template() const noexcept;

    int32_t pad_id() const noexcept { return specials_.pad_id; }
    int32_t bos_id() const noexcept { return specials_.bos_id; }
    int32_t eos_id() const noexcept { return specials_.eos_id; }
    int32_t role_end_id() const noexcept { return specials_.role_end_id; }
    LsSpecialTokenIds special_ids() const noexcept { return specials_; }
    int32_t token_to_id_opt(const std::string& tok) const noexcept;
    bool is_eos_token(int32_t id) const noexcept;
    const std::vector<uint8_t>& rep_exempt_mask() const noexcept;

    std::vector<int32_t> encode(const std::string& text, bool allow_special = false) const;
    std::vector<int32_t> encode_segments(const std::vector<ChatSegment>& segs) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const;
    std::string decode_single(int32_t id, bool skip_special = false) const;

    void cache_stats(uint64_t& hits, uint64_t& misses, size_t& bytes) const noexcept;
    void clear_cache() const;

    // Exact ling3 chat_template.jinja renderer
    std::vector<ChatSegment> render_chat_segments(
        const std::vector<ChatMessage>& messages,
        const JsonValue* tools = nullptr,
        bool enable_thinking = true,
        bool add_generation_prompt = true,
        bool preserve_thinking = true) const;

    std::vector<ChatSegment> render_chat_tail_segments(
        const std::vector<ChatMessage>& tail_messages,
        bool enable_thinking = true,
        bool add_generation_prompt = true,
        bool preserve_thinking = true) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    LsSpecialTokenIds specials_{};
};

} // namespace lingsante
