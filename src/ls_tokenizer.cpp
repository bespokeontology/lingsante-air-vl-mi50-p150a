// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Exact LingSante-3.1-air-VL ByteLevel BPE Tokenizer,
// ling3 Chat Renderer (<role>SYSTEM/HUMAN/ASSISTANT/OBSERVATION</role>), and
// <think> / <tool_call>{fn}\n<arg_key>...\n<arg_value>...\n</tool_call> Streaming Parser.
// Zero Python anywhere. Links libpcre2-8 with PCRE2_UTF | PCRE2_UCP.

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include "ls_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <list>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace lingsante {
namespace {

struct ByteLevelTables {
    std::array<std::string, 256> byte_to_utf8;
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    ByteLevelTables() {
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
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
            byte_to_utf8[b] = u8;
            cp_to_byte[cp] = uint8_t(b);
        }
    }
};

const ByteLevelTables& byte_tables() {
    static const ByteLevelTables t;
    return t;
}

uint32_t next_utf8_cp(const std::string& s, size_t& i) {
    const size_t n = s.size();
    const uint8_t b0 = uint8_t(s[i]);
    if (b0 < 0x80u) { ++i; return b0; }
    if (b0 >= 0xC2u && b0 <= 0xDFu && i + 1 < n) {
        uint32_t cp = ((uint32_t(b0 & 0x1Fu) << 6) | uint32_t(uint8_t(s[i + 1]) & 0x3Fu));
        i += 2;
        return cp;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu && i + 2 < n) {
        uint32_t cp = (uint32_t(b0 & 0x0Fu) << 12) |
                      (uint32_t(uint8_t(s[i + 1]) & 0x3Fu) << 6) |
                      uint32_t(uint8_t(s[i + 2]) & 0x3Fu);
        i += 3;
        return cp;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u && i + 3 < n) {
        uint32_t cp = (uint32_t(b0 & 0x07u) << 18) |
                      (uint32_t(uint8_t(s[i + 1]) & 0x3Fu) << 12) |
                      (uint32_t(uint8_t(s[i + 2]) & 0x3Fu) << 6) |
                      uint32_t(uint8_t(s[i + 3]) & 0x3Fu);
        i += 4;
        return cp;
    }
    ++i;
    return 0xFFFDu;
}

std::string bytelevel_encode(const std::string& raw) {
    const auto& tbl = byte_tables();
    std::string out;
    out.reserve(raw.size() * 2u);
    for (unsigned char c : raw) out += tbl.byte_to_utf8[c];
    return out;
}

std::string bytelevel_decode(const std::string& tok) {
    const auto& tbl = byte_tables();
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        const size_t start = i;
        const uint32_t cp = next_utf8_cp(tok, i);
        auto it = tbl.cp_to_byte.find(cp);
        if (it != tbl.cp_to_byte.end()) out.push_back(char(it->second));
        else out.append(tok, start, i - start);
    }
    return out;
}

struct Pcre2Step {
    pcre2_code* re = nullptr;
    ~Pcre2Step() { if (re) pcre2_code_free(re); }
    Pcre2Step() = default;
    Pcre2Step(const Pcre2Step&) = delete;
    Pcre2Step& operator=(const Pcre2Step&) = delete;
    Pcre2Step(Pcre2Step&& o) noexcept : re(o.re) { o.re = nullptr; }
};

pcre2_code* compile_pcre2(const std::string& pat) {
    int errcode = 0;
    PCRE2_SIZE erroff = 0;
    pcre2_code* re = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(pat.c_str()), pat.size(),
        PCRE2_UTF | PCRE2_UCP, &errcode, &erroff, nullptr);
    if (!re) {
        PCRE2_UCHAR msg[256];
        pcre2_get_error_message(errcode, msg, sizeof(msg));
        throw std::runtime_error("PCRE2 compile failed at " + std::to_string(erroff) + ": " +
                                 reinterpret_cast<const char*>(msg));
    }
    (void)pcre2_jit_compile(re, PCRE2_JIT_COMPLETE);
    return re;
}

uint64_t xxh64_rotl(uint64_t x, int r) noexcept { return (x << r) | (x >> (64 - r)); }
uint64_t xxh64_round(uint64_t acc, uint64_t input) noexcept {
    constexpr uint64_t kP1 = 11400714785074694791ULL;
    constexpr uint64_t kP2 = 14029467366897019727ULL;
    acc += input * kP2;
    acc = xxh64_rotl(acc, 31);
    return acc * kP1;
}
uint64_t xxh64_merge_round(uint64_t acc, uint64_t val) noexcept {
    constexpr uint64_t kP1 = 11400714785074694791ULL;
    constexpr uint64_t kP4 = 9650029242287828579ULL;
    acc ^= xxh64_round(0ULL, val);
    return acc * kP1 + kP4;
}
uint64_t xxh64_bytes(const void* data, size_t len, uint64_t seed = 0ULL) noexcept {
    constexpr uint64_t kP1 = 11400714785074694791ULL;
    constexpr uint64_t kP2 = 14029467366897019727ULL;
    constexpr uint64_t kP3 = 1609587929392839161ULL;
    constexpr uint64_t kP4 = 9650029242287828579ULL;
    constexpr uint64_t kP5 = 2870177450012600261ULL;
    const auto* p = static_cast<const uint8_t*>(data);
    const uint8_t* const end = p + len;
    uint64_t h = 0ULL;
    if (len >= 32u) {
        const uint8_t* const lim = end - 32;
        uint64_t v1 = seed + kP1 + kP2, v2 = seed + kP2, v3 = seed, v4 = seed - kP1;
        do {
            uint64_t k1, k2, k3, k4;
            std::memcpy(&k1, p + 0, 8); std::memcpy(&k2, p + 8, 8);
            std::memcpy(&k3, p + 16, 8); std::memcpy(&k4, p + 24, 8);
            v1 = xxh64_round(v1, k1); v2 = xxh64_round(v2, k2);
            v3 = xxh64_round(v3, k3); v4 = xxh64_round(v4, k4);
            p += 32;
        } while (p <= lim);
        h = xxh64_rotl(v1, 1) + xxh64_rotl(v2, 7) + xxh64_rotl(v3, 12) + xxh64_rotl(v4, 18);
        h = xxh64_merge_round(h, v1); h = xxh64_merge_round(h, v2);
        h = xxh64_merge_round(h, v3); h = xxh64_merge_round(h, v4);
    } else {
        h = seed + kP5;
    }
    h += uint64_t(len);
    while (p + 8 <= end) {
        uint64_t k1 = 0ULL; std::memcpy(&k1, p, 8);
        h ^= xxh64_round(0ULL, k1); h = xxh64_rotl(h, 27) * kP1 + kP4; p += 8;
    }
    if (p + 4 <= end) {
        uint32_t k1 = 0u; std::memcpy(&k1, p, 4);
        h ^= uint64_t(k1) * kP1; h = xxh64_rotl(h, 23) * kP2 + kP3; p += 4;
    }
    while (p < end) {
        h ^= uint64_t(*p) * kP5; h = xxh64_rotl(h, 11) * kP1; ++p;
    }
    h ^= h >> 33; h *= kP2; h ^= h >> 29; h *= kP3; h ^= h >> 32;
    return h;
}

void split_isolated_piece_md(pcre2_code* re, pcre2_match_data* md,
                             const char* data, size_t n, std::vector<std::string>& out) {
    if (n == 0u) return;
    PCRE2_SIZE off = 0;
    while (off < n) {
        int rc = pcre2_match(re, reinterpret_cast<PCRE2_SPTR>(data), n, off, 0, md, nullptr);
        if (rc == PCRE2_ERROR_NOMATCH) {
            out.emplace_back(data + off, n - off);
            break;
        }
        if (rc < 0) {
            const PCRE2_SIZE bad = pcre2_get_startchar(md);
            if (bad > off && bad < n) {
                split_isolated_piece_md(re, md, data + off, size_t(bad - off), out);
                out.emplace_back(data + bad, 1u);
                off = bad + 1;
                continue;
            }
            out.emplace_back(data + off, 1u);
            ++off;
            continue;
        }
        PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
        const PCRE2_SIZE m0 = ov[0], m1 = ov[1];
        if (m0 > off) out.emplace_back(data + off, size_t(m0 - off));
        if (m1 > m0) {
            out.emplace_back(data + m0, size_t(m1 - m0));
            off = m1;
        } else {
            const uint8_t b0 = uint8_t(data[off]);
            size_t adv = 1u;
            if (b0 >= 0xC2u && b0 <= 0xDFu && off + 2u <= n) adv = 2u;
            else if (b0 >= 0xE0u && b0 <= 0xEFu && off + 3u <= n) adv = 3u;
            else if (b0 >= 0xF0u && b0 <= 0xF4u && off + 4u <= n) adv = 4u;
            out.emplace_back(data + off, adv);
            off += adv;
        }
    }
}

std::string trim_ws_edges(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string lower_trim(const std::string& s) {
    std::string r = trim_ws_edges(s);
    for (char& c : r) c = char(std::tolower(static_cast<unsigned char>(c)));
    return r;
}

size_t safe_utf8_prefix_len(const std::string& s, size_t max_emit) noexcept {
    const size_t n = std::min(max_emit, s.size());
    if (n == 0) return 0;
    size_t i = n;
    while (i > 0 && (uint8_t(s[i - 1]) & 0xC0u) == 0x80u) --i;
    if (i == 0) return 0;
    const uint8_t lead = uint8_t(s[i - 1]);
    size_t need = 1;
    if ((lead & 0x80u) == 0x00u)      need = 1;
    else if ((lead & 0xE0u) == 0xC0u) need = 2;
    else if ((lead & 0xF0u) == 0xE0u) need = 3;
    else if ((lead & 0xF8u) == 0xF0u) need = 4;
    else return n;
    return ((i - 1) + need > n) ? (i - 1) : n;
}

std::string json_escape_contents(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + 8);
    for (unsigned char c : raw) {
        if (c == '"')       out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\b') out += "\\b";
        else if (c == '\f') out += "\\f";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) { char h[8]; std::snprintf(h, sizeof(h), "\\u%04x", c); out += h; }
        else                out.push_back(char(c));
    }
    return out;
}

const JsonValue* lookup_json_pointer(const JsonValue* root, const std::string& ref) {
    if (!root || ref.size() < 2 || ref[0] != '#' || ref[1] != '/') return nullptr;
    const JsonValue* node = root;
    size_t pos = 2;
    while (pos <= ref.size() && node != nullptr) {
        size_t slash = ref.find('/', pos);
        std::string part = (slash == std::string::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
        std::string dec;
        for (size_t i = 0; i < part.size(); ++i) {
            if (part[i] == '~' && i + 1 < part.size()) {
                if (part[i + 1] == '1') { dec.push_back('/'); ++i; continue; }
                if (part[i + 1] == '0') { dec.push_back('~'); ++i; continue; }
            }
            dec.push_back(part[i]);
        }
        if (node->is_object()) node = node->find(dec);
        else if (node->is_array()) {
            bool all_dig = !dec.empty();
            for (char c : dec) if (!std::isdigit(static_cast<unsigned char>(c))) { all_dig = false; break; }
            if (!all_dig) return nullptr;
            size_t idx = size_t(std::strtoull(dec.c_str(), nullptr, 10));
            node = (idx < node->arr_val.size()) ? &node->arr_val[idx] : nullptr;
        } else return nullptr;
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    return node;
}

void collect_schema_types(const JsonValue* schema, const JsonValue* root,
                          std::vector<std::string>& out_types, std::vector<std::string>& seen_refs) {
    if (!schema || !schema->is_object()) return;
    if (const JsonValue* rv = schema->find("$ref"); rv && rv->is_string()) {
        const std::string& ref = rv->as_string();
        if (!ref.empty() && ref[0] == '#' &&
            std::find(seen_refs.begin(), seen_refs.end(), ref) == seen_refs.end()) {
            seen_refs.push_back(ref);
            collect_schema_types(lookup_json_pointer(root, ref), root, out_types, seen_refs);
        }
    }
    if (const JsonValue* tv = schema->find("type")) {
        if (tv->is_string()) out_types.push_back(lower_trim(tv->as_string()));
        else if (tv->is_array()) {
            for (const auto& item : tv->arr_val) {
                if (item.is_string()) out_types.push_back(lower_trim(item.as_string()));
            }
        }
    }
    for (const char* ck : {"anyOf", "oneOf", "allOf"}) {
        if (const JsonValue* arr = schema->find(ck); arr && arr->is_array()) {
            for (const auto& sub : arr->arr_val) collect_schema_types(&sub, root, out_types, seen_refs);
        }
    }
}

const JsonValue* find_schema_property(const JsonValue* schema, const std::string& pname,
                                      const JsonValue* root, std::vector<std::string>& seen_refs) {
    if (!schema || !schema->is_object()) return nullptr;
    if (const JsonValue* props = schema->find("properties"); props && props->is_object()) {
        if (const JsonValue* p = props->find(pname)) return p;
    }
    if (const JsonValue* rv = schema->find("$ref"); rv && rv->is_string()) {
        const std::string& ref = rv->as_string();
        if (!ref.empty() && ref[0] == '#' &&
            std::find(seen_refs.begin(), seen_refs.end(), ref) == seen_refs.end()) {
            seen_refs.push_back(ref);
            if (const JsonValue* r = find_schema_property(lookup_json_pointer(root, ref), pname, root, seen_refs)) return r;
        }
    }
    for (const char* ck : {"anyOf", "oneOf", "allOf"}) {
        if (const JsonValue* arr = schema->find(ck); arr && arr->is_array()) {
            for (const auto& sub : arr->arr_val) {
                if (const JsonValue* r = find_schema_property(&sub, pname, root, seen_refs)) return r;
            }
        }
    }
    return nullptr;
}

bool is_strictly_string_schema(const JsonValue* prop_schema, const JsonValue* root_schema) {
    if (!prop_schema) return false;
    std::vector<std::string> types, seen;
    collect_schema_types(prop_schema, root_schema, types, seen);
    if (types.empty()) return false;
    bool has_str = false;
    for (const auto& t : types) {
        if (t == "string" || t == "str") has_str = true;
        else if (t == "null") continue;
        else return false;
    }
    return has_str;
}

void push_tool_delta(std::vector<StreamToolCallDelta>& out, int idx,
                     const std::string& id, const std::string& name, const std::string& arg_frag) {
    if (id.empty() && name.empty() && arg_frag.empty()) return;
    if (id.empty() && name.empty() && !out.empty() &&
        out.back().index == idx && out.back().id.empty() && out.back().name.empty()) {
        out.back().arguments_delta += arg_frag;
        return;
    }
    out.push_back(StreamToolCallDelta{idx, id, name, arg_frag});
}

std::string strip_outer_newlines_str(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && s[a] == '\n') ++a;
    while (b > a && s[b - 1] == '\n') --b;
    return s.substr(a, b - a);
}

std::string lstrip_newlines_str(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && s[a] == '\n') ++a;
    return s.substr(a);
}

bool has_non_ws(const std::string& s) {
    for (unsigned char c : s) if (c > ' ') return true;
    return false;
}

} // namespace

bool is_ls_thinking_enabled(const JsonValue* req_json, const JsonValue* chat_template_kwargs) noexcept {
    if (req_json) {
        if (req_json->has("enable_thinking") && req_json->get("enable_thinking").is_bool()) {
            return req_json->get("enable_thinking").as_bool();
        }
        if (req_json->has("reasoning_effort") && req_json->get("reasoning_effort").is_string()) {
            const std::string e = lower_trim(req_json->get("reasoning_effort").as_string());
            if (e == "none" || e == "off" || e == "false" || e == "0") return false;
            return true;
        }
    }
    if (chat_template_kwargs && chat_template_kwargs->is_object()) {
        if (chat_template_kwargs->has("enable_thinking") && chat_template_kwargs->get("enable_thinking").is_bool()) {
            return chat_template_kwargs->get("enable_thinking").as_bool();
        }
    }
    return true;
}

JsonValue ls_coerce_param(const std::string& raw_value, const JsonValue* prop_schema, const JsonValue* root_schema) {
    const std::string lv = lower_trim(raw_value);
    if (prop_schema && prop_schema->is_object()) {
        std::vector<std::string> types, seen;
        collect_schema_types(prop_schema, root_schema, types, seen);
        auto has_t = [&](const char* k) {
            return std::find(types.begin(), types.end(), std::string(k)) != types.end();
        };
        if (has_t("null") && (lv == "null" || lv == "none" || lv == "nil")) {
            return JsonValue::make_null();
        }
        if (has_t("boolean") || has_t("bool")) {
            if (lv == "true" || lv == "1" || lv == "yes" || lv == "on") return JsonValue::make_bool(true);
            if (lv == "false" || lv == "0" || lv == "no" || lv == "off") return JsonValue::make_bool(false);
        }
        if (has_t("integer") || has_t("int")) {
            char* endp = nullptr;
            const long long v = std::strtoll(trim_ws_edges(raw_value).c_str(), &endp, 10);
            if (endp && *endp == '\0' && endp != trim_ws_edges(raw_value).c_str()) return JsonValue::make_int(int64_t(v));
        }
        if (has_t("number") || has_t("float")) {
            char* endp = nullptr;
            const double v = std::strtod(trim_ws_edges(raw_value).c_str(), &endp);
            if (endp && *endp == '\0' && endp != trim_ws_edges(raw_value).c_str()) return JsonValue::make_double(v);
        }
        if (has_t("object") || has_t("array") || has_t("dict") || has_t("list")) {
            JsonValue parsed;
            if (JsonParser::try_parse(raw_value, parsed) && (parsed.is_object() || parsed.is_array())) return parsed;
        }
        if (has_t("string") || has_t("str")) {
            const std::string tr = trim_ws_edges(raw_value);
            JsonValue parsed;
            if (tr.size() >= 2u && tr.front() == '"' && tr.back() == '"' &&
                JsonParser::try_parse(tr, parsed) && parsed.is_string()) {
                return parsed;
            }
            return JsonValue::make_string(raw_value);
        }
        return JsonValue::make_string(raw_value);
    }
    if (lv == "true") return JsonValue::make_bool(true);
    if (lv == "false") return JsonValue::make_bool(false);
    if (lv == "null") return JsonValue::make_null();
    JsonValue parsed;
    const std::string tr = trim_ws_edges(raw_value);
    if (!tr.empty() && (tr.front() == '{' || tr.front() == '[' || tr.front() == '"' ||
                        tr.front() == '-' || std::isdigit(static_cast<unsigned char>(tr.front()))) &&
        JsonParser::try_parse(tr, parsed)) {
        return parsed;
    }
    return JsonValue::make_string(raw_value);
}

namespace {

struct ArgValEndMatch {
    size_t pos = std::string::npos;
    size_t consume_len = 0u;
    bool trim_trailing_nl = false;
};

ArgValEndMatch find_arg_val_end(const std::string& s, size_t start, const std::string& pname) {
    ArgValEndMatch best;
    auto consider = [&](size_t p, size_t clen, bool tnl) {
        if (p == std::string::npos) return;
        if (best.pos == std::string::npos || p < best.pos || (p == best.pos && clen > best.consume_len)) {
            best.pos = p;
            best.consume_len = clen;
            best.trim_trailing_nl = tnl;
        }
    };
    consider(s.find("</arg_value>", start), 12u, false);
    if (!pname.empty()) {
        const std::string p_close = "</" + pname + ">";
        consider(s.find(p_close, start), p_close.size(), false);
    }
    consider(s.find("<arg_key>", start), 0u, true);
    consider(s.find("</tool_call>", start), 0u, true);
    return best;
}

void trim_trailing_newlines(std::string& s) noexcept {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) {
        s.pop_back();
    }
}

} // namespace

bool Ling3StreamParser::is_null_word_prefix(const std::string& partial_val) noexcept {
    if (partial_val.empty()) return true;
    const std::string lv = lower_trim(partial_val);
    static constexpr const char* kNullWords[3] = {"null", "none", "nil"};
    for (const char* w : kNullWords) {
        if (std::strncmp(w, lv.c_str(), lv.size()) == 0) return true;
    }
    return false;
}

Ling3StreamParser::Ling3StreamParser(bool thinking_enabled,
                                     const JsonValue* tools,
                                     const LsSpecialTokenIds* special_ids) {
    reset(thinking_enabled, tools, special_ids);
}

void Ling3StreamParser::reset(bool thinking_enabled,
                              const JsonValue* tools,
                              const LsSpecialTokenIds* special_ids) {
    thinking_enabled_ = thinking_enabled;
    tools_ = tools;
    if (special_ids) specials_ = *special_ids;
    state_ = thinking_enabled ? State::kReasoning : State::kContent;
    tool_sub_ = ToolSubState::kSeekFnName;
    buf_.clear();
    tool_buf_.clear();
    call_counter_ = 0;
    cur_call_idx_ = -1;
    cur_invoke_open_ = false;
    cur_param_count_ = 0;
    cur_fname_.clear();
    cur_root_schema_ = nullptr;
    cur_pname_.clear();
    cur_prop_schema_ = nullptr;
    param_buf_.clear();
    str_param_opened_ = false;
    content_has_non_ws_ = false;
}

void Ling3StreamParser::append_content_filtered(std::string& dst, const char* data, size_t len) noexcept {
    size_t i = 0u;
    if (!content_has_non_ws_) {
        while (i < len && (data[i] == '\n' || data[i] == '\r')) {
            ++i;
        }
        if (i < len) {
            content_has_non_ws_ = true;
        }
    }
    if (i < len) {
        dst.append(data + i, len - i);
    }
}

const JsonValue* Ling3StreamParser::find_tool_params(const std::string& name) const {
    if (!tools_ || !tools_->is_array()) return nullptr;
    for (const auto& t : tools_->arr_val) {
        if (!t.is_object()) continue;
        const JsonValue* fn = t.find("function");
        const JsonValue* obj = (fn && fn->is_object()) ? fn : &t;
        const JsonValue* nm = obj->find("name");
        if (nm && nm->is_string() && nm->as_string() == name) return obj->find("parameters");
    }
    const std::string lq = lower_trim(name);
    const JsonValue* ci_params = nullptr;
    int ci_hits = 0;
    for (const auto& t : tools_->arr_val) {
        if (!t.is_object()) continue;
        const JsonValue* fn = t.find("function");
        const JsonValue* obj = (fn && fn->is_object()) ? fn : &t;
        const JsonValue* nm = obj->find("name");
        if (nm && nm->is_string() && lower_trim(nm->as_string()) == lq) {
            ci_params = obj->find("parameters");
            ++ci_hits;
        }
    }
    return (ci_hits == 1) ? ci_params : nullptr;
}

static std::string canonicalize_tool_name(const JsonValue* tools, const std::string& name) {
    if (!tools || !tools->is_array()) return name;
    for (const auto& t : tools->arr_val) {
        if (!t.is_object()) continue;
        const JsonValue* fn = t.find("function");
        const JsonValue* obj = (fn && fn->is_object()) ? fn : &t;
        const JsonValue* nm = obj->find("name");
        if (nm && nm->is_string() && nm->as_string() == name) return name;
    }
    const std::string lq = lower_trim(name);
    std::string matched;
    int hits = 0;
    for (const auto& t : tools->arr_val) {
        if (!t.is_object()) continue;
        const JsonValue* fn = t.find("function");
        const JsonValue* obj = (fn && fn->is_object()) ? fn : &t;
        const JsonValue* nm = obj->find("name");
        if (nm && nm->is_string() && lower_trim(nm->as_string()) == lq) {
            matched = nm->as_string();
            ++hits;
        }
    }
    return (hits == 1) ? matched : name;
}

// Parse <tool_call>{fn}\n<arg_key>{k}</arg_key>\n<arg_value>{v}</arg_value>\n</tool_call>
void Ling3StreamParser::parse_tool_block(const std::string& body, std::vector<ParsedToolCall>& out_calls) {
    const size_t first_key = body.find("<arg_key>");
    const size_t nl = body.find('\n');
    size_t fn_end = std::min(first_key, nl);
    if (fn_end == std::string::npos) fn_end = body.size();
    const std::string raw_fname = trim_ws_edges(body.substr(0, fn_end));
    if (raw_fname.empty()) return;
    const std::string fname = canonicalize_tool_name(tools_, raw_fname);

    const JsonValue* root_schema = find_tool_params(fname);
    JsonValue args = JsonValue::make_object();
    size_t pos = fn_end;
    while (pos < body.size()) {
        const size_t ak0 = body.find("<arg_key>", pos);
        if (ak0 == std::string::npos) break;
        const size_t ak1 = body.find("</arg_key>", ak0 + 9u);
        if (ak1 == std::string::npos) break;
        const std::string kname = trim_ws_edges(body.substr(ak0 + 9u, ak1 - (ak0 + 9u)));

        const size_t av0 = body.find("<arg_value>", ak1 + 10u);
        if (av0 == std::string::npos) break;
        const ArgValEndMatch m = find_arg_val_end(body, av0 + 11u, kname);
        const size_t raw_end = (m.pos == std::string::npos) ? body.size() : m.pos;
        std::string raw_val = body.substr(av0 + 11u, raw_end - (av0 + 11u));
        if (m.trim_trailing_nl || m.pos == std::string::npos) {
            trim_trailing_newlines(raw_val);
        }
        if (!kname.empty()) {
            std::vector<std::string> seen;
            const JsonValue* prop_schema = find_schema_property(root_schema, kname, root_schema, seen);
            args.set(kname, ls_coerce_param(raw_val, prop_schema, root_schema));
        }
        pos = (m.pos == std::string::npos) ? body.size() : (m.pos + m.consume_len);
    }

    static std::atomic<uint64_t> g_ls_call_seq{0};
    ParsedToolCall tc;
    tc.id = "call_ls_" + std::to_string(g_ls_call_seq.fetch_add(1, std::memory_order_relaxed) + 1u);
    ++call_counter_;
    tc.name = fname;
    tc.arguments_json = args.dump();
    out_calls.push_back(std::move(tc));
}

void Ling3StreamParser::feed_token(int32_t token_id,
                                   const std::string& piece,
                                   std::string& out_reasoning_delta,
                                   std::string& out_content_delta,
                                   std::vector<ParsedToolCall>& out_tool_calls) {
    if (specials_.think_end_id >= 0 && token_id == specials_.think_end_id) {
        if (state_ == State::kReasoning) {
            out_reasoning_delta += buf_;
            buf_.clear();
            state_ = State::kContent;
        }
        return;
    }
    if (specials_.think_start_id >= 0 && token_id == specials_.think_start_id && state_ != State::kToolCall) {
        return;
    }
    if (specials_.tool_call_start_id >= 0 && token_id == specials_.tool_call_start_id &&
        (state_ == State::kContent || (!thinking_enabled_ && state_ == State::kReasoning))) {
        if (state_ == State::kReasoning) out_reasoning_delta += buf_;
        else                             append_content_filtered(out_content_delta, buf_.data(), buf_.size());
        buf_.clear();
        tool_buf_.clear();
        state_ = State::kToolCall;
        return;
    }
    if (specials_.tool_call_end_id >= 0 && token_id == specials_.tool_call_end_id && state_ == State::kToolCall) {
        tool_buf_ += buf_;
        buf_.clear();
        parse_tool_block(tool_buf_, out_tool_calls);
        tool_buf_.clear();
        state_ = State::kContent;
        return;
    }
    feed(piece, out_reasoning_delta, out_content_delta, out_tool_calls);
}

void Ling3StreamParser::feed(const std::string& piece,
                             std::string& out_reasoning_delta,
                             std::string& out_content_delta,
                             std::vector<ParsedToolCall>& out_tool_calls) {
    buf_ += piece;
    constexpr const char* kThinkStart = "<think>";
    constexpr const char* kThinkEnd   = "</think>";
    constexpr const char* kToolStart  = "<tool_call>";
    constexpr const char* kToolEnd    = "</tool_call>";

    while (!buf_.empty()) {
        if (state_ == State::kReasoning) {
            const size_t p_te = buf_.find(kThinkEnd);
            const size_t p_ts = thinking_enabled_ ? std::string::npos : buf_.find(kToolStart);
            if (p_te != std::string::npos && (p_ts == std::string::npos || p_te <= p_ts)) {
                out_reasoning_delta.append(buf_, 0, p_te);
                buf_.erase(0, p_te + std::strlen(kThinkEnd));
                state_ = State::kContent;
                continue;
            }
            if (p_ts != std::string::npos) {
                out_reasoning_delta.append(buf_, 0, p_ts);
                buf_.erase(0, p_ts + std::strlen(kToolStart));
                tool_buf_.clear();
                state_ = State::kToolCall;
                continue;
            }
            const size_t max_tag = thinking_enabled_
                ? std::strlen(kThinkEnd)
                : std::max(std::strlen(kThinkEnd), std::strlen(kToolStart));
            const size_t keep = std::min(buf_.size(), max_tag - 1);
            if (buf_.size() > keep) {
                const size_t emit = safe_utf8_prefix_len(buf_, buf_.size() - keep);
                if (emit > 0) { out_reasoning_delta.append(buf_, 0, emit); buf_.erase(0, emit); }
            }
            break;
        } else if (state_ == State::kContent) {
            const size_t p_ts = buf_.find(kToolStart);
            const size_t p_te = buf_.find(kThinkEnd);
            const size_t p_tb = buf_.find(kThinkStart);
            const size_t p_min = std::min(p_ts, std::min(p_te, p_tb));
            if (p_min != std::string::npos) {
                append_content_filtered(out_content_delta, buf_.data(), p_min);
                if (p_min == p_ts) {
                    buf_.erase(0, p_min + std::strlen(kToolStart));
                    tool_buf_.clear();
                    state_ = State::kToolCall;
                } else if (p_min == p_te) {
                    buf_.erase(0, p_min + std::strlen(kThinkEnd));
                } else {
                    buf_.erase(0, p_min + std::strlen(kThinkStart));
                }
                continue;
            }
            const size_t keep = std::min(buf_.size(), std::strlen(kToolStart) - 1);
            if (buf_.size() > keep) {
                const size_t emit = safe_utf8_prefix_len(buf_, buf_.size() - keep);
                if (emit > 0) {
                    append_content_filtered(out_content_delta, buf_.data(), emit);
                    buf_.erase(0, emit);
                }
            }
            break;
        } else {
            const size_t p = buf_.find(kToolEnd);
            if (p != std::string::npos) {
                tool_buf_.append(buf_, 0, p);
                parse_tool_block(tool_buf_, out_tool_calls);
                tool_buf_.clear();
                buf_.erase(0, p + std::strlen(kToolEnd));
                state_ = State::kContent;
                continue;
            }
            const size_t keep = std::min(buf_.size(), std::strlen(kToolEnd) - 1);
            if (buf_.size() > keep) {
                tool_buf_.append(buf_, 0, buf_.size() - keep);
                buf_.erase(0, buf_.size() - keep);
            }
            break;
        }
    }
}

void Ling3StreamParser::flush(std::string& out_reasoning_delta,
                              std::string& out_content_delta,
                              std::vector<ParsedToolCall>& out_tool_calls) {
    if (state_ == State::kReasoning) out_reasoning_delta += buf_;
    else if (state_ == State::kContent) append_content_filtered(out_content_delta, buf_.data(), buf_.size());
    else {
        tool_buf_ += buf_;
        parse_tool_block(tool_buf_, out_tool_calls);
        tool_buf_.clear();
    }
    buf_.clear();
}

void Ling3StreamParser::process_tool_stream(std::vector<StreamToolCallDelta>& out_deltas, bool eof_block) {
    constexpr const char* kToolEnd   = "</tool_call>";
    constexpr const char* kArgKeyBeg = "<arg_key>";
    constexpr const char* kArgKeyEnd = "</arg_key>";
    constexpr const char* kArgValBeg = "<arg_value>";
    constexpr size_t kArgValEndLen   = 12u;

    while (state_ == State::kToolCall) {
        if (tool_sub_ == ToolSubState::kSeekFnName) {
            const size_t p_nl  = buf_.find('\n');
            const size_t p_ak  = buf_.find(kArgKeyBeg);
            const size_t p_end = buf_.find(kToolEnd);
            size_t cut = std::min(p_nl, std::min(p_ak, p_end));
            if (cut == std::string::npos && !eof_block) break;
            if (cut == std::string::npos) cut = buf_.size();
            const std::string raw_fname = trim_ws_edges(buf_.substr(0, cut));
            if (cut == p_nl) buf_.erase(0, cut + 1u);
            else             buf_.erase(0, cut);
            if (!raw_fname.empty()) {
                const std::string fname = canonicalize_tool_name(tools_, raw_fname);
                static std::atomic<uint64_t> g_ls_stream_call_seq{0};
                const uint64_t uid = g_ls_stream_call_seq.fetch_add(1, std::memory_order_relaxed) + 1u;
                cur_call_idx_ = call_counter_++;
                cur_fname_ = fname;
                cur_root_schema_ = find_tool_params(fname);
                cur_param_count_ = 0;
                cur_invoke_open_ = true;
                push_tool_delta(out_deltas, cur_call_idx_,
                                "call_ls_" + std::to_string(uid),
                                cur_fname_, "{");
                tool_sub_ = ToolSubState::kSeekArgKey;
                continue;
            }
            if (cut == p_end) {
                buf_.erase(0, std::min(buf_.size(), std::strlen(kToolEnd)));
                state_ = State::kContent;
                return;
            }
            if (eof_block) break;
        } else if (tool_sub_ == ToolSubState::kSeekArgKey) {
            const size_t p_ak  = buf_.find(kArgKeyBeg);
            const size_t p_end = buf_.find(kToolEnd);
            if (p_end != std::string::npos && (p_ak == std::string::npos || p_end < p_ak)) {
                buf_.erase(0, p_end + std::strlen(kToolEnd));
                if (cur_invoke_open_) {
                    push_tool_delta(out_deltas, cur_call_idx_, "", "", "}");
                    cur_invoke_open_ = false;
                }
                state_ = State::kContent;
                return;
            }
            if (p_ak != std::string::npos) {
                buf_.erase(0, p_ak + 9u);
                tool_sub_ = ToolSubState::kReadArgKey;
                continue;
            }
            const size_t keep = std::min(buf_.size(), std::strlen(kToolEnd) - 1u);
            if (buf_.size() > keep) buf_.erase(0, buf_.size() - keep);
            break;
        } else if (tool_sub_ == ToolSubState::kReadArgKey) {
            const size_t p_ake = buf_.find(kArgKeyEnd);
            if (p_ake == std::string::npos) break;
            cur_pname_ = trim_ws_edges(buf_.substr(0, p_ake));
            buf_.erase(0, p_ake + 10u);
            std::vector<std::string> seen;
            cur_prop_schema_ = cur_pname_.empty()
                ? nullptr
                : find_schema_property(cur_root_schema_, cur_pname_, cur_root_schema_, seen);
            tool_sub_ = ToolSubState::kSeekArgVal;
            continue;
        } else if (tool_sub_ == ToolSubState::kSeekArgVal) {
            const size_t p_av  = buf_.find(kArgValBeg);
            const size_t p_end = buf_.find(kToolEnd);
            if (p_end != std::string::npos && (p_av == std::string::npos || p_end < p_av)) {
                buf_.erase(0, p_end + std::strlen(kToolEnd));
                if (cur_invoke_open_) {
                    push_tool_delta(out_deltas, cur_call_idx_, "", "", "}");
                    cur_invoke_open_ = false;
                }
                state_ = State::kContent;
                return;
            }
            if (p_av != std::string::npos) {
                buf_.erase(0, p_av + 11u);
                param_buf_.clear();
                str_param_opened_ = false;
                tool_sub_ = (!cur_pname_.empty() && is_strictly_string_schema(cur_prop_schema_, cur_root_schema_))
                    ? ToolSubState::kStreamStringVal
                    : ToolSubState::kBufferParamVal;
                continue;
            }
            break;
        } else if (tool_sub_ == ToolSubState::kStreamStringVal) {
            const ArgValEndMatch m = find_arg_val_end(buf_, 0u, cur_pname_);
            const size_t keep_len = std::max<size_t>(kArgValEndLen, cur_pname_.empty() ? 0u : (cur_pname_.size() + 3u));
            if (m.pos != std::string::npos) {
                if (!str_param_opened_) {
                    param_buf_.append(buf_, 0, m.pos);
                    if (m.trim_trailing_nl) trim_trailing_newlines(param_buf_);
                    buf_.erase(0, m.pos + m.consume_len);
                    const std::string dumped = ls_coerce_param(param_buf_, cur_prop_schema_, cur_root_schema_).dump();
                    std::string frag = (cur_param_count_++ > 0 ? "," : "");
                    frag += JsonValue::make_string(cur_pname_).dump();
                    frag += ":";
                    frag += dumped;
                    push_tool_delta(out_deltas, cur_call_idx_, "", "", frag);
                } else {
                    std::string rem = buf_.substr(0, m.pos);
                    if (m.trim_trailing_nl) trim_trailing_newlines(rem);
                    buf_.erase(0, m.pos + m.consume_len);
                    std::string frag = json_escape_contents(rem);
                    frag.push_back('"');
                    push_tool_delta(out_deltas, cur_call_idx_, "", "", frag);
                }
                param_buf_.clear();
                str_param_opened_ = false;
                tool_sub_ = ToolSubState::kSeekArgKey;
                continue;
            }
            if (buf_.size() > keep_len) {
                const size_t emit = safe_utf8_prefix_len(buf_, buf_.size() - keep_len);
                if (emit > 0) {
                    if (!str_param_opened_) {
                        param_buf_.append(buf_, 0, emit);
                        buf_.erase(0, emit);
                        const auto starts_with_quote = [](const std::string& s) noexcept {
                            size_t i = 0;
                            while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) {
                                ++i;
                            }
                            return i < s.size() && s[i] == '"';
                        };
                        if (!is_null_word_prefix(param_buf_) &&
                            !(starts_with_quote(param_buf_) && param_buf_.size() < 4096u)) {
                            std::string frag = (cur_param_count_++ > 0 ? "," : "");
                            frag += JsonValue::make_string(cur_pname_).dump();
                            frag += ":\"";
                            frag += json_escape_contents(param_buf_);
                            push_tool_delta(out_deltas, cur_call_idx_, "", "", frag);
                            param_buf_.clear();
                            str_param_opened_ = true;
                        }
                    } else {
                        const std::string chunk = buf_.substr(0, emit);
                        buf_.erase(0, emit);
                        push_tool_delta(out_deltas, cur_call_idx_, "", "", json_escape_contents(chunk));
                    }
                }
            }
            break;
        } else if (tool_sub_ == ToolSubState::kBufferParamVal) {
            const ArgValEndMatch m = find_arg_val_end(buf_, 0u, cur_pname_);
            const size_t keep_len = std::max<size_t>(kArgValEndLen, cur_pname_.empty() ? 0u : (cur_pname_.size() + 3u));
            if (m.pos != std::string::npos) {
                param_buf_.append(buf_, 0, m.pos);
                if (m.trim_trailing_nl) trim_trailing_newlines(param_buf_);
                buf_.erase(0, m.pos + m.consume_len);
                if (!cur_pname_.empty()) {
                    const std::string dumped = ls_coerce_param(param_buf_, cur_prop_schema_, cur_root_schema_).dump();
                    std::string frag = (cur_param_count_++ > 0 ? "," : "");
                    frag += JsonValue::make_string(cur_pname_).dump();
                    frag += ":";
                    frag += dumped;
                    push_tool_delta(out_deltas, cur_call_idx_, "", "", frag);
                }
                param_buf_.clear();
                tool_sub_ = ToolSubState::kSeekArgKey;
                continue;
            }
            if (buf_.size() > keep_len) {
                const size_t move_n = buf_.size() - keep_len;
                param_buf_.append(buf_, 0, move_n);
                buf_.erase(0, move_n);
            }
            break;
        } else {
            const size_t p_end = buf_.find(kToolEnd);
            if (p_end != std::string::npos) {
                buf_.erase(0, p_end + std::strlen(kToolEnd));
                state_ = State::kContent;
                return;
            }
            const size_t keep = std::min(buf_.size(), std::strlen(kToolEnd) - 1u);
            if (buf_.size() > keep) buf_.erase(0, buf_.size() - keep);
            break;
        }
    }

    if (eof_block && state_ == State::kToolCall) {
        if (tool_sub_ == ToolSubState::kStreamStringVal) {
            if (str_param_opened_) {
                std::string frag = json_escape_contents(buf_);
                frag.push_back('"');
                push_tool_delta(out_deltas, cur_call_idx_, "", "", frag);
                str_param_opened_ = false;
            } else if (!cur_pname_.empty() && (!param_buf_.empty() || !buf_.empty())) {
                param_buf_ += buf_;
                const std::string dumped = ls_coerce_param(param_buf_, cur_prop_schema_, cur_root_schema_).dump();
                std::string frag = (cur_param_count_++ > 0 ? "," : "");
                frag += JsonValue::make_string(cur_pname_).dump();
                frag += ":";
                frag += dumped;
                push_tool_delta(out_deltas, cur_call_idx_, "", "", frag);
            }
            param_buf_.clear();
        } else if (tool_sub_ == ToolSubState::kBufferParamVal && !cur_pname_.empty()) {
            param_buf_ += buf_;
            if (!param_buf_.empty()) {
                const std::string dumped = ls_coerce_param(param_buf_, cur_prop_schema_, cur_root_schema_).dump();
                std::string frag = (cur_param_count_++ > 0 ? "," : "");
                frag += JsonValue::make_string(cur_pname_).dump();
                frag += ":";
                frag += dumped;
                push_tool_delta(out_deltas, cur_call_idx_, "", "", frag);
            }
            param_buf_.clear();
        }
        if (cur_invoke_open_) {
            push_tool_delta(out_deltas, cur_call_idx_, "", "", "}");
            cur_invoke_open_ = false;
        }
        buf_.clear();
        tool_sub_ = ToolSubState::kSeekFnName;
        state_ = State::kContent;
    }
}

void Ling3StreamParser::feed_token_stream(int32_t token_id,
                                          const std::string& piece,
                                          std::string& out_reasoning_delta,
                                          std::string& out_content_delta,
                                          std::vector<StreamToolCallDelta>& out_tool_deltas) {
    if (specials_.think_end_id >= 0 && token_id == specials_.think_end_id) {
        if (state_ == State::kReasoning) {
            out_reasoning_delta += buf_;
            buf_.clear();
            state_ = State::kContent;
        }
        return;
    }
    if (specials_.think_start_id >= 0 && token_id == specials_.think_start_id && state_ != State::kToolCall) {
        return;
    }
    if (specials_.tool_call_start_id >= 0 && token_id == specials_.tool_call_start_id &&
        (state_ == State::kContent || (!thinking_enabled_ && state_ == State::kReasoning))) {
        if (state_ == State::kReasoning) out_reasoning_delta += buf_;
        else                             append_content_filtered(out_content_delta, buf_.data(), buf_.size());
        buf_.clear();
        tool_sub_ = ToolSubState::kSeekFnName;
        cur_invoke_open_ = false;
        state_ = State::kToolCall;
        return;
    }
    if (specials_.tool_call_end_id >= 0 && token_id == specials_.tool_call_end_id && state_ == State::kToolCall) {
        process_tool_stream(out_tool_deltas, true);
        return;
    }
    feed_stream(piece, out_reasoning_delta, out_content_delta, out_tool_deltas);
}

void Ling3StreamParser::feed_stream(const std::string& piece,
                                    std::string& out_reasoning_delta,
                                    std::string& out_content_delta,
                                    std::vector<StreamToolCallDelta>& out_tool_deltas) {
    buf_ += piece;
    constexpr const char* kThinkStart = "<think>";
    constexpr const char* kThinkEnd   = "</think>";
    constexpr const char* kToolStart  = "<tool_call>";

    while (!buf_.empty()) {
        if (state_ == State::kReasoning) {
            const size_t p_te = buf_.find(kThinkEnd);
            const size_t p_ts = thinking_enabled_ ? std::string::npos : buf_.find(kToolStart);
            if (p_te != std::string::npos && (p_ts == std::string::npos || p_te <= p_ts)) {
                out_reasoning_delta.append(buf_, 0, p_te);
                buf_.erase(0, p_te + std::strlen(kThinkEnd));
                state_ = State::kContent;
                continue;
            }
            if (p_ts != std::string::npos) {
                out_reasoning_delta.append(buf_, 0, p_ts);
                buf_.erase(0, p_ts + std::strlen(kToolStart));
                tool_sub_ = ToolSubState::kSeekFnName;
                cur_invoke_open_ = false;
                state_ = State::kToolCall;
                continue;
            }
            const size_t max_tag = thinking_enabled_
                ? std::strlen(kThinkEnd)
                : std::max(std::strlen(kThinkEnd), std::strlen(kToolStart));
            const size_t keep = std::min(buf_.size(), max_tag - 1);
            if (buf_.size() > keep) {
                const size_t emit = safe_utf8_prefix_len(buf_, buf_.size() - keep);
                if (emit > 0) { out_reasoning_delta.append(buf_, 0, emit); buf_.erase(0, emit); }
            }
            break;
        } else if (state_ == State::kContent) {
            const size_t p_ts = buf_.find(kToolStart);
            const size_t p_te = buf_.find(kThinkEnd);
            const size_t p_tb = buf_.find(kThinkStart);
            const size_t p_min = std::min(p_ts, std::min(p_te, p_tb));
            if (p_min != std::string::npos) {
                append_content_filtered(out_content_delta, buf_.data(), p_min);
                if (p_min == p_ts) {
                    buf_.erase(0, p_min + std::strlen(kToolStart));
                    tool_sub_ = ToolSubState::kSeekFnName;
                    cur_invoke_open_ = false;
                    state_ = State::kToolCall;
                } else if (p_min == p_te) {
                    buf_.erase(0, p_min + std::strlen(kThinkEnd));
                } else {
                    buf_.erase(0, p_min + std::strlen(kThinkStart));
                }
                continue;
            }
            const size_t keep = std::min(buf_.size(), std::strlen(kToolStart) - 1);
            if (buf_.size() > keep) {
                const size_t emit = safe_utf8_prefix_len(buf_, buf_.size() - keep);
                if (emit > 0) {
                    append_content_filtered(out_content_delta, buf_.data(), emit);
                    buf_.erase(0, emit);
                }
            }
            break;
        } else {
            const size_t prev_sz = buf_.size();
            const ToolSubState prev_sub = tool_sub_;
            process_tool_stream(out_tool_deltas, false);
            if (state_ == State::kToolCall && buf_.size() == prev_sz && tool_sub_ == prev_sub) break;
        }
    }
}

void Ling3StreamParser::flush_stream(std::string& out_reasoning_delta,
                                     std::string& out_content_delta,
                                     std::vector<StreamToolCallDelta>& out_tool_deltas) {
    if (state_ == State::kReasoning) { out_reasoning_delta += buf_; buf_.clear(); }
    else if (state_ == State::kContent) { append_content_filtered(out_content_delta, buf_.data(), buf_.size()); buf_.clear(); }
    else { process_tool_stream(out_tool_deltas, true); }
}

Ling3StreamParser::CompleteResult Ling3StreamParser::parse_complete(
    const std::string& text,
    const JsonValue* tools,
    bool thinking_enabled,
    bool parallel_tool_calls)
{
    Ling3StreamParser p(thinking_enabled, tools, nullptr);
    p.parallel_tool_calls_ = parallel_tool_calls;
    CompleteResult res;
    p.feed(text, res.reasoning, res.content, res.tool_calls);
    p.flush(res.reasoning, res.content, res.tool_calls);
    if (!res.tool_calls.empty()) res.content = trim_ws_edges(res.content);
    return res;
}

// ---- LsTokenizer Implementation ----
struct LsTokenizer::Impl {
    static constexpr size_t kMaxCacheBytes      = 64ULL * 1024ULL * 1024ULL;
    static constexpr size_t kMaxCacheEntryBytes = 16ULL * 1024ULL * 1024ULL;
    static constexpr size_t kOmpMinBytes        = 32768u;

    struct PlainCacheEntry {
        uint64_t hash = 0ULL;
        std::string text;
        std::vector<int32_t> tokens;
        size_t bytes = 0u;
    };

    bool is_loaded = false;
    bool has_chat_tpl = false;
    std::vector<std::string> id_to_token;
    std::vector<uint8_t> id_is_special;
    std::vector<uint8_t> rep_exempt;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> added_token_to_id;
    std::vector<std::pair<std::string, int32_t>> added_sorted_desc;
    std::unordered_map<std::string, uint32_t> merge_ranks;
    std::vector<Pcre2Step> pretok_steps;
    std::vector<int32_t> eos_ids = {kEosId, kRoleEndId};

    mutable std::mutex cache_mtx;
    mutable std::list<PlainCacheEntry> lru_list;
    mutable std::unordered_multimap<uint64_t, std::list<PlainCacheEntry>::iterator> lru_index;
    mutable size_t cache_bytes = 0u;
    mutable std::atomic<uint64_t> cache_hits{0ULL};
    mutable std::atomic<uint64_t> cache_misses{0ULL};

    std::vector<std::string> run_pretokenizer_slice(const char* data, size_t len) const {
        std::vector<std::string> cur;
        if (len == 0u) return cur;
        cur.emplace_back(data, len);
        std::vector<std::string> next;
        for (const auto& step : pretok_steps) {
            next.clear();
            pcre2_match_data* md = pcre2_match_data_create_from_pattern(step.re, nullptr);
            for (const auto& piece : cur) {
                split_isolated_piece_md(step.re, md, piece.data(), piece.size(), next);
            }
            pcre2_match_data_free(md);
            cur.swap(next);
        }
        return cur;
    }

    void bpe_encode_piece(const std::string& raw_piece, std::vector<int32_t>& out) const {
        if (raw_piece.empty()) return;
        const std::string bl = bytelevel_encode(raw_piece);
        auto direct_it = token_to_id.find(bl);
        if (direct_it != token_to_id.end()) {
            out.push_back(direct_it->second);
            return;
        }
        std::vector<std::string> syms;
        size_t i = 0;
        while (i < bl.size()) {
            const size_t s0 = i;
            (void)next_utf8_cp(bl, i);
            syms.push_back(bl.substr(s0, i - s0));
        }
        while (syms.size() >= 2) {
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            size_t best_pos = std::string::npos;
            for (size_t k = 0; k + 1 < syms.size(); ++k) {
                std::string key;
                key.reserve(syms[k].size() + 1 + syms[k + 1].size());
                key += syms[k];
                key.push_back('\x01');
                key += syms[k + 1];
                auto it = merge_ranks.find(key);
                if (it != merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = k;
                }
            }
            if (best_pos == std::string::npos) break;
            syms[best_pos] += syms[best_pos + 1];
            syms.erase(syms.begin() + ptrdiff_t(best_pos + 1));
        }
        for (const auto& sym : syms) {
            auto it = token_to_id.find(sym);
            if (it != token_to_id.end()) out.push_back(it->second);
        }
    }

    void encode_plain_serial(const char* data, size_t len, std::vector<int32_t>& out) const {
        if (len == 0u) return;
        for (const auto& piece : run_pretokenizer_slice(data, len)) {
            bpe_encode_piece(piece, out);
        }
    }

    void encode_plain_parallel(const char* data, size_t len, std::vector<int32_t>& out) const {
        if (len == 0u) return;
#ifdef _OPENMP
        int n_thr = std::min(omp_get_max_threads(), 8);
        if (len >= kOmpMinBytes && n_thr > 1 && !omp_in_parallel()) {
            const int max_chunks = std::min(n_thr * 2, int(len / 16384u));
            if (max_chunks >= 2) {
                std::vector<size_t> cuts;
                cuts.reserve(size_t(max_chunks) + 1u);
                cuts.push_back(0u);
                const size_t stride = len / size_t(max_chunks);
                for (int c = 1; c < max_chunks; ++c) {
                    const size_t target = size_t(c) * stride;
                    const size_t lo = std::max(cuts.back() + 1u, (target > stride / 2u) ? (target - stride / 2u) : 1u);
                    const size_t hi = std::min(len - 1u, target + stride / 2u);
                    size_t best = 0u;
                    for (size_t p = target; p <= hi; ++p) {
                        const unsigned char nxt = static_cast<unsigned char>(data[p]);
                        if (data[p - 1u] == '\n' && nxt >= 0x21u && nxt <= 0x7Eu) { best = p; break; }
                    }
                    if (best == 0u) {
                        for (size_t p = target; p > lo; --p) {
                            const unsigned char nxt = static_cast<unsigned char>(data[p]);
                            if (data[p - 1u] == '\n' && nxt >= 0x21u && nxt <= 0x7Eu) { best = p; break; }
                        }
                    }
                    if (best > cuts.back() && best < len) cuts.push_back(best);
                }
                cuts.push_back(len);
                const int n_chunks = int(cuts.size()) - 1;
                if (n_chunks >= 2) {
                    std::vector<std::vector<int32_t>> partials(static_cast<size_t>(n_chunks));
                    const int use_thr = std::min(n_thr, n_chunks);
                    #pragma omp parallel for num_threads(use_thr) schedule(dynamic, 1)
                    for (int ci = 0; ci < n_chunks; ++ci) {
                        const size_t b0 = cuts[size_t(ci)];
                        const size_t b1 = cuts[size_t(ci) + 1u];
                        partials[size_t(ci)].reserve((b1 - b0) / 3u + 16u);
                        encode_plain_serial(data + b0, b1 - b0, partials[size_t(ci)]);
                    }
                    size_t tot = 0u;
                    for (const auto& pv : partials) tot += pv.size();
                    out.reserve(out.size() + tot);
                    for (const auto& pv : partials) out.insert(out.end(), pv.begin(), pv.end());
                    return;
                }
            }
        }
#endif
        encode_plain_serial(data, len, out);
    }

    void encode_plain_cached(const std::string& plain_buf, std::vector<int32_t>& out) const {
        if (plain_buf.empty()) return;
        const uint64_t h = xxh64_bytes(plain_buf.data(), plain_buf.size());
        {
            std::lock_guard<std::mutex> lk(cache_mtx);
            auto range = lru_index.equal_range(h);
            for (auto it = range.first; it != range.second; ++it) {
                auto lit = it->second;
                if (lit->text.size() == plain_buf.size() &&
                    std::memcmp(lit->text.data(), plain_buf.data(), plain_buf.size()) == 0) {
                    lru_list.splice(lru_list.begin(), lru_list, lit);
                    out.insert(out.end(), lit->tokens.begin(), lit->tokens.end());
                    cache_hits.fetch_add(1ULL, std::memory_order_relaxed);
                    return;
                }
            }
        }
        cache_misses.fetch_add(1ULL, std::memory_order_relaxed);
        std::vector<int32_t> toks;
        toks.reserve(plain_buf.size() / 3u + 16u);
        encode_plain_parallel(plain_buf.data(), plain_buf.size(), toks);
        out.insert(out.end(), toks.begin(), toks.end());

        const size_t entry_bytes = plain_buf.size() + toks.size() * sizeof(int32_t) + sizeof(PlainCacheEntry) + 64u;
        if (entry_bytes > kMaxCacheEntryBytes) return;

        std::lock_guard<std::mutex> lk(cache_mtx);
        while (!lru_list.empty() && cache_bytes + entry_bytes > kMaxCacheBytes) {
            auto last = std::prev(lru_list.end());
            auto er = lru_index.equal_range(last->hash);
            for (auto it = er.first; it != er.second; ++it) {
                if (it->second == last) { lru_index.erase(it); break; }
            }
            cache_bytes -= last->bytes;
            lru_list.erase(last);
        }
        if (cache_bytes + entry_bytes <= kMaxCacheBytes) {
            lru_list.push_front(PlainCacheEntry{h, plain_buf, std::move(toks), entry_bytes});
            lru_index.emplace(h, lru_list.begin());
            cache_bytes += entry_bytes;
        }
    }
};

LsTokenizer::LsTokenizer() : impl_(std::make_unique<Impl>()) {}
LsTokenizer::~LsTokenizer() = default;

bool LsTokenizer::loaded() const noexcept { return impl_->is_loaded; }
int LsTokenizer::vocab_size() const noexcept { return int(impl_->id_to_token.size()); }
bool LsTokenizer::has_chat_template() const noexcept { return impl_->has_chat_tpl; }

bool LsTokenizer::is_eos_token(int32_t id) const noexcept {
    for (int32_t e : impl_->eos_ids) if (e == id) return true;
    return false;
}

const std::vector<uint8_t>& LsTokenizer::rep_exempt_mask() const noexcept {
    return impl_->rep_exempt;
}

void LsTokenizer::load(const std::string& tokenizer_json_path,
                       const std::string& tokenizer_config_path) {
    JsonValue root = JsonParser::parse_file(tokenizer_json_path);
    const auto& model = root.get("model");
    const auto& vocab = model.get("vocab");
    int max_id = -1;
    for (const auto& kv : vocab.obj_val) {
        const int id = int(kv.second.as_int());
        if (id > max_id) max_id = id;
    }
    if (root.has("added_tokens") && root.get("added_tokens").is_array()) {
        for (const auto& at : root.get("added_tokens").arr_val) {
            const int id = int(at.get("id").as_int());
            if (id > max_id) max_id = id;
        }
    }
    if (max_id < 0) throw std::runtime_error("LsTokenizer: empty vocab");

    impl_->id_to_token.assign(size_t(max_id + 1), "");
    impl_->id_is_special.assign(size_t(max_id + 1), 0u);
    impl_->token_to_id.clear();
    impl_->token_to_id.reserve(size_t(max_id + 1) * 2u);
    for (const auto& kv : vocab.obj_val) {
        const int32_t id = int32_t(kv.second.as_int());
        impl_->id_to_token[size_t(id)] = kv.first;
        impl_->token_to_id.emplace(kv.first, id);
    }

    impl_->added_token_to_id.clear();
    impl_->added_sorted_desc.clear();
    if (root.has("added_tokens") && root.get("added_tokens").is_array()) {
        for (const auto& at : root.get("added_tokens").arr_val) {
            const int32_t id = int32_t(at.get("id").as_int());
            const std::string content = at.get("content").as_string();
            const bool special = at.has("special") && at.get("special").as_bool();
            impl_->id_to_token[size_t(id)] = content;
            impl_->id_is_special[size_t(id)] = special ? 1u : 0u;
            impl_->token_to_id[content] = id;
            impl_->added_token_to_id[content] = id;
            impl_->added_sorted_desc.emplace_back(content, id);
        }
        std::sort(impl_->added_sorted_desc.begin(), impl_->added_sorted_desc.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    }

    auto find_added = [&](const char* tok, int32_t def) -> int32_t {
        auto it = impl_->added_token_to_id.find(tok);
        return (it != impl_->added_token_to_id.end()) ? it->second : def;
    };
    specials_.bos_id             = find_added("<|startoftext|>", kBosId);
    specials_.eos_id             = find_added("<|endoftext|>",   kEosId);
    specials_.pad_id             = find_added("<|endoftext|>",   kPadId);
    specials_.role_end_id        = find_added("<|role_end|>",    kRoleEndId);
    specials_.tool_call_start_id = find_added("<tool_call>",     kToolCallStartId);
    specials_.tool_call_end_id   = find_added("</tool_call>",    kToolCallEndId);
    specials_.think_start_id     = find_added("<think>",         kThinkStartId);
    specials_.think_end_id       = find_added("</think>",        kThinkEndId);
    specials_.role_start_id      = find_added("<role>",          kRoleStartId);
    specials_.role_tag_end_id    = find_added("</role>",         kRoleTagEndId);
    specials_.image_pad_id       = find_added("<|image_pad|>",   kImagePadId);
    specials_.vision_start_id    = find_added("<|vision_start|>",kVisionStartId);
    specials_.vision_end_id      = find_added("<|vision_end|>",  kVisionEndId);
    impl_->eos_ids = {specials_.eos_id, specials_.role_end_id};

    impl_->merge_ranks.clear();
    const auto& merges = model.get("merges").arr_val;
    impl_->merge_ranks.reserve(merges.size() * 2u);
    for (size_t rank = 0; rank < merges.size(); ++rank) {
        std::string key;
        if (merges[rank].is_string()) {
            const std::string& s = merges[rank].as_string();
            size_t sp = s.find(' ');
            if (sp == std::string::npos) continue;
            key.reserve(s.size());
            key.append(s, 0, sp);
            key.push_back('\x01');
            key.append(s, sp + 1, std::string::npos);
        } else if (merges[rank].is_array() && merges[rank].arr_val.size() == 2) {
            const std::string& a = merges[rank].arr_val[0].as_string();
            const std::string& b = merges[rank].arr_val[1].as_string();
            key.reserve(a.size() + 1 + b.size());
            key += a; key.push_back('\x01'); key += b;
        }
        if (!key.empty()) impl_->merge_ranks.emplace(std::move(key), uint32_t(rank));
    }

    impl_->pretok_steps.clear();
    if (root.has("pre_tokenizer") && root.get("pre_tokenizer").is_object()) {
        const auto& pt = root.get("pre_tokenizer");
        auto add_pt = [&](const JsonValue& item) {
            const std::string tp = item.get("type").as_string();
            if (tp == "Split") {
                const auto& pat = item.get("pattern");
                if (pat.has("Regex")) {
                    Pcre2Step st;
                    st.re = compile_pcre2(pat.get("Regex").as_string());
                    impl_->pretok_steps.push_back(std::move(st));
                }
            } else if (tp == "Digits") {
                const bool indiv = item.has("individual_digits") && item.get("individual_digits").as_bool();
                Pcre2Step st;
                st.re = compile_pcre2(indiv ? "\\p{Nd}" : "\\p{Nd}+");
                impl_->pretok_steps.push_back(std::move(st));
            }
        };
        if (pt.get("type").as_string() == "Sequence" && pt.has("pretokenizers")) {
            for (const auto& item : pt.get("pretokenizers").arr_val) add_pt(item);
        } else {
            add_pt(pt);
        }
    }
    if (impl_->pretok_steps.empty()) {
        Pcre2Step st;
        st.re = compile_pcre2(
            "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}|"
            " ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+");
        impl_->pretok_steps.push_back(std::move(st));
    }

    impl_->has_chat_tpl = false;
    std::string cfg_path = tokenizer_config_path;
    if (cfg_path.empty()) {
        std::filesystem::path p(tokenizer_json_path);
        auto cand = p.parent_path() / "tokenizer_config.json";
        if (std::filesystem::exists(cand)) cfg_path = cand.string();
    }
    if (!cfg_path.empty() && std::filesystem::exists(cfg_path)) {
        JsonValue cj;
        if (JsonParser::try_parse_file(cfg_path, cj) && cj.has("chat_template")) {
            impl_->has_chat_tpl = true;
        }
        std::filesystem::path p(cfg_path);
        if (std::filesystem::exists(p.parent_path() / "chat_template.jinja")) impl_->has_chat_tpl = true;
    }
    impl_->rep_exempt.assign(impl_->id_to_token.size(), 0u);
    for (size_t tid = 0; tid < impl_->id_to_token.size(); ++tid) {
        if (impl_->id_is_special[tid] || int32_t(tid) >= specials_.bos_id) {
            impl_->rep_exempt[tid] = 1u;
            continue;
        }
        const std::string dec = decode_single(int32_t(tid), false);
        if (dec.empty()) {
            impl_->rep_exempt[tid] = 1u;
            continue;
        }
        for (unsigned char ch : dec) {
            if (ch == '\n' || ch == '\r' || (ch >= '0' && ch <= '9') ||
                ch == '{' || ch == '}' || ch == '[' || ch == ']' ||
                ch == ':' || ch == ',' || ch == '"') {
                impl_->rep_exempt[tid] = 1u;
                break;
            }
        }
    }
    impl_->is_loaded = true;
}

std::vector<int32_t> LsTokenizer::encode(const std::string& text, bool allow_special) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;
    if (!allow_special || impl_->added_sorted_desc.empty()) {
        impl_->encode_plain_parallel(text.data(), text.size(), out);
        return out;
    }
    size_t pos = 0, plain_start = 0;
    while (pos < text.size()) {
        bool matched = false;
        for (const auto& kv : impl_->added_sorted_desc) {
            const auto& tok = kv.first;
            if (tok.size() <= text.size() - pos && text.compare(pos, tok.size(), tok) == 0) {
                if (pos > plain_start) impl_->encode_plain_parallel(text.data() + plain_start, pos - plain_start, out);
                out.push_back(kv.second);
                pos += tok.size();
                plain_start = pos;
                matched = true;
                break;
            }
        }
        if (!matched) ++pos;
    }
    if (plain_start < text.size()) impl_->encode_plain_parallel(text.data() + plain_start, text.size() - plain_start, out);
    return out;
}

std::vector<int32_t> LsTokenizer::encode_segments(const std::vector<ChatSegment>& segs) const {
    std::vector<int32_t> out;
    if (!impl_) return out;
    std::string plain_buf;
    auto flush_plain = [&]() {
        if (plain_buf.empty()) return;
        impl_->encode_plain_cached(plain_buf, out);
        plain_buf.clear();
    };
    for (const auto& seg : segs) {
        if (seg.text.empty()) continue;
        if (!seg.allow_special) { plain_buf += seg.text; continue; }
        size_t pos = 0;
        while (pos < seg.text.size()) {
            bool matched = false;
            for (const auto& kv : impl_->added_sorted_desc) {
                const auto& tok = kv.first;
                if (tok.size() <= seg.text.size() - pos && seg.text.compare(pos, tok.size(), tok) == 0) {
                    flush_plain();
                    out.push_back(kv.second);
                    pos += tok.size();
                    matched = true;
                    break;
                }
            }
            if (!matched) plain_buf.push_back(seg.text[pos++]);
        }
    }
    flush_plain();
    return out;
}

std::string LsTokenizer::decode_single(int32_t id, bool skip_special) const {
    if (id < 0 || size_t(id) >= impl_->id_to_token.size()) return "";
    if (skip_special && (impl_->id_is_special[size_t(id)] || id == specials_.pad_id)) return "";
    if (impl_->added_token_to_id.find(impl_->id_to_token[size_t(id)]) != impl_->added_token_to_id.end()) {
        return impl_->id_to_token[size_t(id)];
    }
    return bytelevel_decode(impl_->id_to_token[size_t(id)]);
}

std::string LsTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) out += decode_single(id, skip_special);
    return out;
}

void LsTokenizer::cache_stats(uint64_t& hits, uint64_t& misses, size_t& bytes) const noexcept {
    if (!impl_) { hits = 0; misses = 0; bytes = 0; return; }
    hits   = impl_->cache_hits.load(std::memory_order_relaxed);
    misses = impl_->cache_misses.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(impl_->cache_mtx);
    bytes  = impl_->cache_bytes;
}

void LsTokenizer::clear_cache() const {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->cache_mtx);
    impl_->lru_index.clear();
    impl_->lru_list.clear();
    impl_->cache_bytes = 0u;
    impl_->cache_hits.store(0ULL, std::memory_order_relaxed);
    impl_->cache_misses.store(0ULL, std::memory_order_relaxed);
}

int32_t LsTokenizer::token_to_id_opt(const std::string& tok) const noexcept {
    if (!impl_) return -1;
    auto it = impl_->added_token_to_id.find(tok);
    if (it != impl_->added_token_to_id.end()) return it->second;
    auto it2 = impl_->token_to_id.find(tok);
    return (it2 != impl_->token_to_id.end()) ? it2->second : -1;
}

namespace {

void append_message_content(const ChatMessage& m, std::vector<ChatSegment>& out) {
    if (!m.parts.empty()) {
        for (const auto& p : m.parts) {
            if (p.kind == ChatMessage::ContentPart::kImage) {
                out.push_back({"<|vision_start|><|image_pad|><|vision_end|>", true});
            } else if (!p.text.empty()) {
                out.push_back({p.text, false});
            }
        }
    } else if (!m.content.empty()) {
        out.push_back({m.content, false});
    }
}

void render_body_messages(const std::vector<ChatMessage>& messages,
                          size_t start_idx,
                          size_t last_query_index,
                          bool preserve_thinking,
                          std::vector<ChatSegment>& out)
{
    for (size_t i = start_idx; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m.role == "user") {
            out.push_back({"<role>HUMAN</role>", true});
            append_message_content(m, out);
            out.push_back({"<|role_end|>", true});
        } else if (m.role == "system") {
            if (i > 0) {
                out.push_back({"<role>SYSTEM</role>", true});
                append_message_content(m, out);
                out.push_back({"<|role_end|>", true});
            }
        } else if (m.role == "assistant") {
            std::string reasoning = m.reasoning_content;
            std::string content   = m.content;
            if (reasoning.empty()) {
                const size_t te = content.rfind("</think>");
                if (te != std::string::npos) {
                    const size_t ts = content.rfind("<think>", te);
                    const size_t r0 = (ts != std::string::npos) ? (ts + 7u) : 0u;
                    reasoning = strip_outer_newlines_str(content.substr(r0, te - r0));
                    content   = lstrip_newlines_str(content.substr(te + 8u));
                }
            }
            if ((preserve_thinking || i > last_query_index) && has_non_ws(reasoning)) {
                out.push_back({"<role>ASSISTANT</role>\n<think>", true});
                out.push_back({strip_outer_newlines_str(reasoning), false});
                out.push_back({"</think>", true});
                out.push_back({lstrip_newlines_str(content), false});
            } else {
                out.push_back({"<role>ASSISTANT</role>\n<think></think>", true});
                out.push_back({content, false});
            }
            if (!m.tool_calls.empty()) {
                for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                    const auto& tc = m.tool_calls[ti];
                    if ((ti == 0 && !content.empty()) || ti > 0) out.push_back({"\n", false});
                    out.push_back({"<tool_call>", true});
                    out.push_back({tc.name, false});
                    JsonValue aj;
                    if (JsonParser::try_parse(tc.arguments_json, aj) && aj.is_object()) {
                        for (const auto& kv : aj.obj_val) {
                            out.push_back({"\n", false});
                            out.push_back({"<arg_key>", true});
                            out.push_back({kv.first, false});
                            out.push_back({"</arg_key>", true});
                            out.push_back({"\n", false});
                            out.push_back({"<arg_value>", true});
                            out.push_back({kv.second.is_string() ? kv.second.as_string() : kv.second.dumps_compact(), false});
                            out.push_back({"</arg_value>", true});
                        }
                    }
                    out.push_back({"\n", false});
                    out.push_back({"</tool_call>", true});
                }
            }
            out.push_back({"<|role_end|>", true});
        } else if (m.role == "tool") {
            if (i == 0 || messages[i - 1].role != "tool") {
                out.push_back({"<role>OBSERVATION</role>", true});
            }
            out.push_back({"\n", false});
            out.push_back({"<tool_response>", true});
            out.push_back({"\n", false});
            append_message_content(m, out);
            out.push_back({"\n", false});
            out.push_back({"</tool_response>", true});
            if (i + 1 == messages.size() || messages[i + 1].role != "tool") {
                out.push_back({"<|role_end|>", true});
            }
        } else {
            out.push_back({"<role>", true});
            out.push_back({m.role, false});
            out.push_back({"</role>", true});
            append_message_content(m, out);
            out.push_back({"<|role_end|>", true});
        }
    }
}

} // namespace

std::vector<ChatSegment> LsTokenizer::render_chat_segments(
    const std::vector<ChatMessage>& messages,
    const JsonValue* tools,
    bool enable_thinking,
    bool add_generation_prompt,
    bool preserve_thinking) const
{
    const bool has_tools = (tools && tools->is_array() && !tools->arr_val.empty());
    std::vector<ChatSegment> out;
    out.push_back({"<role>SYSTEM</role>", true});

    bool has_thinking_instr = false;
    if (!messages.empty() && messages[0].role == "system") {
        std::string sys_txt = messages[0].content;
        if (sys_txt.find("detailed thinking on") != std::string::npos ||
            sys_txt.find("detailed thinking off") != std::string::npos) {
            has_thinking_instr = true;
        }
        out.push_back({sys_txt, false});
        if ((has_tools || !has_thinking_instr) && !sys_txt.empty() && sys_txt.back() != '\n') {
            out.push_back({"\n", false});
        }
    }
    if (has_tools) {
        out.push_back({"# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                       "You are provided with function signatures within <tools></tools> XML tags:\n<tools>", false});
        for (const auto& t : tools->arr_val) {
            out.push_back({"\n" + t.dumps_py(), false});
        }
        out.push_back({"\n</tools>\n\nIf none of the functions can be used, point it out. "
                       "If the given question lacks the parameters required by the function, also point it out.\n"
                       "If you need to use a function, for each function call, output the function name and arguments within the following XML format:\n", false});
        out.push_back({"<tool_call>", true});
        out.push_back({"{function-name}\n", false});
        out.push_back({"<arg_key>", true}); out.push_back({"{arg-key-1}", false}); out.push_back({"</arg_key>", true}); out.push_back({"\n", false});
        out.push_back({"<arg_value>", true}); out.push_back({"{arg-value-1}", false}); out.push_back({"</arg_value>", true}); out.push_back({"\n", false});
        out.push_back({"<arg_key>", true}); out.push_back({"{arg-key-2}", false}); out.push_back({"</arg_key>", true}); out.push_back({"\n", false});
        out.push_back({"<arg_value>", true}); out.push_back({"{arg-value-2}", false}); out.push_back({"</arg_value>", true}); out.push_back({"\n...\n", false});
        out.push_back({"</tool_call>", true});
        out.push_back({"\n", false});
    }
    if (!has_thinking_instr) {
        out.push_back({enable_thinking ? "detailed thinking on" : "detailed thinking off", false});
    }
    out.push_back({"<|role_end|>", true});

    size_t last_query_index = messages.empty() ? 0 : (messages.size() - 1);
    for (size_t i = messages.size(); i > 0; --i) {
        const auto& m = messages[i - 1];
        if (m.role == "user") {
            const std::string& uc = m.content;
            if (!(uc.rfind("<tool_response>", 0) == 0 && uc.size() >= 16 &&
                  uc.compare(uc.size() - 16, 16, "</tool_response>") == 0)) {
                last_query_index = i - 1;
                break;
            }
        }
    }

    const size_t body_start = (!messages.empty() && messages[0].role == "system") ? 1u : 0u;
    render_body_messages(messages, body_start, last_query_index, preserve_thinking, out);

    if (add_generation_prompt) {
        out.push_back({"<role>ASSISTANT</role>", true});
        if (enable_thinking) {
            out.push_back({"\n", false});
            out.push_back({"<think>", true});
        } else {
            out.push_back({"\n", false});
            out.push_back({"<think></think>", true});
        }
    }
    return out;
}

std::vector<ChatSegment> LsTokenizer::render_chat_tail_segments(
    const std::vector<ChatMessage>& tail_messages,
    bool enable_thinking,
    bool add_generation_prompt,
    bool preserve_thinking) const
{
    std::vector<ChatSegment> out;
    if (!tail_messages.empty()) {
        render_body_messages(tail_messages, 0u, tail_messages.size() - 1u, preserve_thinking, out);
    }
    if (add_generation_prompt) {
        out.push_back({"<role>ASSISTANT</role>", true});
        out.push_back({"\n", false});
        out.push_back({enable_thinking ? "<think>" : "<think></think>", true});
    }
    return out;
}

} // namespace lingsante
