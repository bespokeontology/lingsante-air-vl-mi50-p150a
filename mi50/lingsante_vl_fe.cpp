// SPDX-License-Identifier: Apache-2.0
#include "ls_chat_prefix_cache.hpp"
#include "ls_config.hpp"
#include "ls_json.hpp"
#include "ls_live_progress.hpp"
#include "ls_runtime.hpp"
#include "ls_sse_keepalive.hpp"

#include <arpa/inet.h>
#include <execinfo.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace lingsante;

std::atomic<bool> g_stop{false};
std::atomic<uint64_t> g_req_seq{1};

void on_sig_info(int sig, siginfo_t* info, void*) {
    char buf[128];
    int pid = info ? int(info->si_pid) : -1;
    int len = std::snprintf(buf, sizeof(buf), "\n[SIGNAL] sig=%d si_pid=%d stopping\n", sig, pid);
    if (len > 0) {
        ssize_t wr = ::write(STDERR_FILENO, buf, size_t(len));
        (void)wr;
    }
    g_stop.store(true, std::memory_order_release);
}

void on_crash_sig(int sig) {
    char buf[96];
    int len = std::snprintf(buf, sizeof(buf), "\n[FATAL CRASH SIGNAL] sig=%d backtrace:\n", sig);
    if (len > 0) {
        ssize_t wr = ::write(STDERR_FILENO, buf, size_t(len));
        (void)wr;
    }
    void* frames[32];
    int n = ::backtrace(frames, 32);
    ::backtrace_symbols_fd(frames, n, STDERR_FILENO);
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}

void on_terminate() {
    std::cerr << "\n[FATAL std::terminate] ";
    if (auto ep = std::current_exception()) {
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception& ex) {
            std::cerr << "exception: " << ex.what() << "\n";
        } catch (...) {
            std::cerr << "unknown exception\n";
        }
    } else {
        std::cerr << "no active exception\n";
    }
    void* frames[32];
    int n = ::backtrace(frames, 32);
    ::backtrace_symbols_fd(frames, n, STDERR_FILENO);
    std::abort();
}

bool parse_strict_int(const std::string& s, long long& out) {
    if (s.empty()) return false;
    char* endp = nullptr;
    out = std::strtoll(s.c_str(), &endp, 10);
    return endp && *endp == '\0';
}

struct CliConfig {
    std::string host = "127.0.0.1";
    int port = 8058;
    std::string model_dir = "/data/uveitis-triad-20261203/lingsante-air-vl/upstream";
    std::string packed_dir;
    std::string kvblk_shm_dir = "/dev/shm/lingsante_kvblk";
    std::string kvblk_nvme_dir = "/tmp/lingsante_kvblk";
    std::string mode = "tp4";
    int max_seq_len = 131072;
};

void print_usage(const char* argv0) {
    std::cout
        << "Usage: " << argv0 << " [OPTIONS]\n"
        << "  --host <addr>           Bind IP (default 127.0.0.1)\n"
        << "  --port <1..65535>       Bind TCP port (default 8058)\n"
        << "  --model-dir <dir>       Path to LingSante-3.1-air-VL model directory\n"
        << "  --packed-dir <dir>      Optional WHT128-HLUT4 packed weights directory\n"
        << "  --mode <tp4|tp3|mi50>   MI50 topology mode (default tp4, skips 0000:05:00.0)\n"
        << "  --max-seq-len / --max-kv <int> Max MLA KV sequence length (default 131072)\n"
        << "  --kvblk-shm-dir <dir>   RAM /dev/shm kvblk tier\n"
        << "  --kvblk-nvme-dir <dir>  NVMe kvblk tier\n"
        << "  --help, -h              Show this help and exit\n";
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += size_t(n);
    }
    return true;
}

bool send_http_json(int fd, int code, const std::string& status, const JsonValue& body) {
    std::string payload = body.dumps_compact();
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << payload.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n";
    // Opt-in regulated deployment flag (--ca-statutory-headers / BESPOKE_CA_STATUTORY_HEADERS=1):
    // California AB 3030 (HSC 1339.75), AB 489, SB 1120 (HSC 1367.01) & Bus. & Prof. 17940 / SB 243 signaling
    if (SseKeepaliveSession::ca_statutory_headers_flag()) {
        oss << "X-CA-NonHuman-Automated-System: true\r\n"
            << "X-CA-AB489-Licensed-Practitioner: false\r\n"
            << "X-CA-AB3030-Human-Review-Required: true\r\n"
            << "X-CA-SB1120-Autonomous-Denial-Prohibited: true\r\n";
    }
    oss << "Connection: close\r\n\r\n"
        << payload;
    std::string resp = oss.str();
    return send_all(fd, resp.data(), resp.size());
}

JsonValue make_error_json(const std::string& msg, const std::string& type = "invalid_request_error") {
    JsonValue e = JsonValue::make_object();
    e.set("message", JsonValue::make_string(msg));
    e.set("type", JsonValue::make_string(type));
    JsonValue wrap = JsonValue::make_object();
    wrap.set("error", std::move(e));
    return wrap;
}

bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, size_t(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 64 * 1024 * 1024) return false;
    }

    std::string hdr = raw.substr(0, hdr_end);
    body = raw.substr(hdr_end + 4);

    size_t line_end = hdr.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdr : hdr.substr(0, line_end);
    std::istringstream iss(req_line);
    std::string ver;
    iss >> method >> path >> ver;
    if (method.empty() || path.empty()) return false;
    size_t qmark = path.find('?');
    if (qmark != std::string::npos) path = path.substr(0, qmark);

    size_t content_len = 0;
    bool chunked = false;
    std::istringstream hss(hdr);
    std::string line;
    std::getline(hss, line);
    while (std::getline(hss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t col = line.find(':');
        if (col == std::string::npos) continue;
        std::string k = line.substr(0, col);
        for (char& ch : k) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        std::string v = line.substr(col + 1);
        size_t s0 = v.find_first_not_of(" \t");
        if (s0 != std::string::npos) v = v.substr(s0);
        if (k == "content-length") {
            content_len = size_t(std::strtoull(v.c_str(), nullptr, 10));
        } else if (k == "transfer-encoding" && v.find("chunked") != std::string::npos) {
            chunked = true;
        }
    }

    if (!chunked) {
        while (body.size() < content_len) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            body.append(buf, size_t(n));
            if (body.size() > 64 * 1024 * 1024) return false;
        }
        if (body.size() > content_len) body.resize(content_len);
    }
    return true;
}

void handle_client(int fd, LsRuntime* rt, ChatPrefixCache* prefix_cache) {
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    std::string method, path, body;
    if (!read_http_request(fd, method, path, body)) {
        ::close(fd);
        return;
    }
    if (path != "/health" && path != "/healthz" && path != "/v1/metrics") {
        std::cerr << "[TRACE] http_req method=" << method << " path=" << path << " bytes=" << body.size() << "\n" << std::flush;
    }

    if (method == "OPTIONS") {
        std::string pre = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                          "Access-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET,POST,OPTIONS\r\n"
                          "Connection: close\r\n\r\n";
        (void)send_all(fd, pre.data(), pre.size());
        ::close(fd);
        return;
    }

    if (method == "GET" && (path == "/health" || path == "/healthz")) {
        auto m = rt->metrics();
        JsonValue j = JsonValue::make_object();
        j.set("status", JsonValue::make_string(rt->is_ready() ? "ok" : "loading"));
        j.set("model", JsonValue::make_string("lingsante-3.1-air-vl"));
        j.set("tp_world", JsonValue::make_int(m.tp_world));
        JsonValue buses = JsonValue::make_array();
        for (const auto& b : m.active_pci_buses) buses.arr_val.push_back(JsonValue::make_string(b));
        j.set("active_pci_buses", std::move(buses));
        (void)send_http_json(fd, 200, "OK", j);
        ::close(fd);
        return;
    }

    if (method == "GET" && path == "/v1/models") {
        JsonValue item = JsonValue::make_object();
        item.set("id", JsonValue::make_string("lingsante-3.1-air-vl"));
        item.set("object", JsonValue::make_string("model"));
        item.set("owned_by", JsonValue::make_string("bespoke-ontology"));
        JsonValue data = JsonValue::make_array();
        data.arr_val.push_back(std::move(item));
        JsonValue wrap = JsonValue::make_object();
        wrap.set("object", JsonValue::make_string("list"));
        wrap.set("data", std::move(data));
        (void)send_http_json(fd, 200, "OK", wrap);
        ::close(fd);
        return;
    }

    if (method == "GET" && path == "/v1/metrics") {
        auto m = rt->metrics();
        JsonValue j = JsonValue::make_object();
        j.set("requests_total", JsonValue::make_int(int64_t(m.requests_total)));
        j.set("requests_ok", JsonValue::make_int(int64_t(m.requests_ok)));
        j.set("prompt_tokens_total", JsonValue::make_int(int64_t(m.prompt_tokens_total)));
        j.set("completion_tokens_total", JsonValue::make_int(int64_t(m.completion_tokens_total)));
        j.set("kv_hits", JsonValue::make_int(int64_t(m.kv_hits)));
        j.set("kv_misses", JsonValue::make_int(int64_t(m.kv_misses)));
        j.set("active_seq_len", JsonValue::make_int(int64_t(m.active_seq_len)));
        j.set("avg_decode_tps", JsonValue::make_double(m.avg_decode_tps));
        j.set("tp_world", JsonValue::make_int(m.tp_world));
        (void)send_http_json(fd, 200, "OK", j);
        ::close(fd);
        return;
    }

    if (method == "POST" && path == "/v1/kv/save") {
        JsonValue req;
        bool parsed_ok = true;
        try { req = parse_json(body); } catch (...) { parsed_ok = false; }
        if (!parsed_ok || !req.is_object() || !req.has("path") || !req.get("path").is_string()) {
            (void)send_http_json(fd, 400, "Bad Request", make_error_json("Missing string field 'path'"));
            ::close(fd);
            return;
        }
        std::string kpath = req.get("path").as_string();
        if (kpath.empty()) {
            (void)send_http_json(fd, 400, "Bad Request", make_error_json("Empty kvblk path"));
            ::close(fd);
            return;
        }
        std::string kerr;
        if (!rt->save_kv_state(kpath, kerr)) {
            (void)send_http_json(fd, 500, "Internal Server Error", make_error_json(kerr, "server_error"));
        } else {
            JsonValue okj = JsonValue::make_object();
            okj.set("ok", JsonValue::make_bool(true));
            okj.set("path", JsonValue::make_string(kpath));
            (void)send_http_json(fd, 200, "OK", okj);
        }
        ::close(fd);
        return;
    }

    if (method == "POST" && path == "/v1/kv/load") {
        JsonValue req;
        bool parsed_ok = true;
        try { req = parse_json(body); } catch (...) { parsed_ok = false; }
        if (!parsed_ok || !req.is_object() || !req.has("path") || !req.get("path").is_string()) {
            (void)send_http_json(fd, 400, "Bad Request", make_error_json("Missing string field 'path'"));
            ::close(fd);
            return;
        }
        std::string kpath = req.get("path").as_string();
        std::string kerr;
        if (!rt->load_kv_state(kpath, kerr)) {
            (void)send_http_json(fd, 400, "Bad Request", make_error_json(kerr));
        } else {
            JsonValue okj = JsonValue::make_object();
            okj.set("ok", JsonValue::make_bool(true));
            okj.set("path", JsonValue::make_string(kpath));
            (void)send_http_json(fd, 200, "OK", okj);
        }
        ::close(fd);
        return;
    }

    if (method == "POST" && path == "/v1/kv/reset") {
        rt->reset_kv_state();
        JsonValue okj = JsonValue::make_object();
        okj.set("ok", JsonValue::make_bool(true));
        (void)send_http_json(fd, 200, "OK", okj);
        ::close(fd);
        return;
    }

    if (method == "POST" && path == "/v1/shutdown") {
        std::cerr << "[SHUTDOWN_HTTP] /v1/shutdown called\n" << std::flush;
        JsonValue okj = JsonValue::make_object();
        okj.set("ok", JsonValue::make_bool(true));
        (void)send_http_json(fd, 200, "OK", okj);
        g_stop.store(true, std::memory_order_release);
        ::close(fd);
        return;
    }

    if (method == "POST" && path == "/v1/chat/completions") {
        std::cerr << "[TRACE] http_chat body_bytes=" << body.size() << "\n" << std::flush;
        ChatPrefixParsedRequest parsed;
        bool parse_ok = false;
        std::string parse_err = "Invalid JSON or missing messages array";
        try {
            parse_ok = prefix_cache->parse_and_tokenize(body, rt->tokenizer(), parsed);
        } catch (const std::exception& ex) {
            parse_ok = false;
            parse_err = ex.what();
        } catch (...) {
            parse_ok = false;
        }
        if (!parse_ok) {
            (void)send_http_json(fd, 400, "Bad Request", make_error_json(parse_err));
            ::close(fd);
            return;
        }
        const JsonValue& j = parsed.outer_json;
        if (!is_valid_chat_outer_request(parsed)) {
            (void)send_http_json(fd, 400, "Bad Request", make_error_json("Request 'messages' must be a non-empty array"));
            ::close(fd);
            return;
        }

        LsGenerateRequest g_req;
        const uint64_t rnum = g_req_seq.fetch_add(1, std::memory_order_relaxed);
        g_req.request_id = "chatcmpl-ls-" + std::to_string(rnum);
        g_req.prompt_ids = std::move(parsed.prompt_ids);
        g_req.image_urls = std::move(parsed.image_urls);
        g_req.tools = j.has("tools") ? &j.get("tools") : nullptr;
        g_req.enable_thinking = parsed.enable_thinking;
        g_req.parallel_tool_calls = parsed.parallel_tc;
        g_req.reasoning_effort = parsed.reasoning_effort;
        g_req.stream = j.has("stream") && j.get("stream").is_bool() && j.get("stream").as_bool();

        if (j.has("max_tokens") && j.get("max_tokens").is_number()) {
            g_req.max_tokens = std::max(1, int(j.get("max_tokens").as_int()));
        } else if (j.has("max_completion_tokens") && j.get("max_completion_tokens").is_number()) {
            g_req.max_tokens = std::max(1, int(j.get("max_completion_tokens").as_int()));
        }
        if (j.has("temperature") && j.get("temperature").is_number()) {
            g_req.sampling.temperature = float(j.get("temperature").as_double());
        }
        if (j.has("top_p") && j.get("top_p").is_number()) {
            g_req.sampling.top_p = float(j.get("top_p").as_double());
        }
        if (j.has("top_k") && j.get("top_k").is_number()) {
            g_req.sampling.top_k = int(j.get("top_k").as_int());
        }
        if (j.has("repetition_penalty") && j.get("repetition_penalty").is_number()) {
            const double rp = j.get("repetition_penalty").as_double();
            g_req.sampling.repetition_penalty = (std::isfinite(rp) && rp > 0.0) ? float(rp) : 1.0f;
        }
        if (j.has("seed") && j.get("seed").is_number()) {
            g_req.sampling.seed = uint64_t(j.get("seed").as_int());
        }
        if (g_req.enable_thinking) {
            if (g_req.sampling.temperature < 0.2f) g_req.sampling.temperature = 0.2f;
            if (g_req.sampling.top_k == 1) g_req.sampling.top_k = 0;
            if (g_req.sampling.top_p <= 0.0f || g_req.sampling.top_p > 1.0f) g_req.sampling.top_p = 0.95f;
        }

        LsLiveProgress prog;
        if (g_req.stream) {
            SseKeepaliveSession sse(fd, g_req.request_id, int64_t(std::time(nullptr)),
                                    "lingsante-3.1-air-vl", &prog, &g_stop);
            if (!sse.start()) {
                ::close(fd);
                return;
            }
            auto on_delta = [&](const std::string& c_delta,
                                const std::string& r_delta,
                                const std::vector<StreamToolCallDelta>& tc_deltas,
                                const JsonValue& prog_j) {
                (void)sse.emit_delta(c_delta, r_delta, tc_deltas, prog_j);
            };

            auto res = rt->generate_chat(g_req, on_delta, &prog, sse.cancel_ptr());
            sse.join_keepalive();
            if (!sse.io_ok()) {
                ::close(fd);
                return;
            }
            if (!res.ok) {
                const bool is_client_err = (res.error.rfind("Image decode error:", 0) == 0) ||
                                           (res.error.rfind("Prompt token count", 0) == 0) ||
                                           (res.error.find("exceeds") != std::string::npos);
                JsonValue ej = make_error_json(res.error, is_client_err ? "invalid_request_error" : "server_error");
                ej.set("http_status", JsonValue::make_int(is_client_err ? 400 : 500));
                sse.finish_error(ej);
                ::close(fd);
                return;
            }

            sse.finish_success(res.finish_reason, res.prompt_tokens, res.completion_tokens, res.vision_tokens);
            ::close(fd);
            return;
        }

        auto res = rt->generate_chat(g_req, nullptr, &prog, &g_stop);
        if (!res.ok) {
            const bool is_client_err =
                (res.error.rfind("Image decode error:", 0) == 0) ||
                (res.error.rfind("Prompt token count", 0) == 0);
            if (is_client_err) {
                (void)send_http_json(fd, 400, "Bad Request", make_error_json(res.error, "invalid_request_error"));
            } else {
                (void)send_http_json(fd, 500, "Internal Server Error", make_error_json(res.error, "server_error"));
            }
            ::close(fd);
            return;
        }

        JsonValue msg = JsonValue::make_object();
        msg.set("role", JsonValue::make_string("assistant"));
        msg.set("content", JsonValue::make_string(res.content));
        if (!res.reasoning_content.empty()) msg.set("reasoning_content", JsonValue::make_string(res.reasoning_content));
        if (!res.tool_calls.empty()) {
            JsonValue tarr = JsonValue::make_array();
            for (const auto& tc : res.tool_calls) {
                JsonValue tco = JsonValue::make_object();
                tco.set("id", JsonValue::make_string(tc.id));
                tco.set("type", JsonValue::make_string("function"));
                JsonValue fn = JsonValue::make_object();
                fn.set("name", JsonValue::make_string(tc.name));
                fn.set("arguments", JsonValue::make_string(tc.arguments_json));
                tco.set("function", std::move(fn));
                tarr.arr_val.push_back(std::move(tco));
            }
            msg.set("tool_calls", std::move(tarr));
        }

        JsonValue ch = JsonValue::make_object();
        ch.set("index", JsonValue::make_int(0));
        ch.set("message", std::move(msg));
        ch.set("finish_reason", JsonValue::make_string(res.finish_reason));
        JsonValue choices = JsonValue::make_array();
        choices.arr_val.push_back(std::move(ch));

        JsonValue usage = JsonValue::make_object();
        usage.set("prompt_tokens", JsonValue::make_int(res.prompt_tokens));
        usage.set("completion_tokens", JsonValue::make_int(res.completion_tokens));
        usage.set("total_tokens", JsonValue::make_int(res.prompt_tokens + res.completion_tokens));
        if (res.vision_tokens > 0) usage.set("vision_tokens", JsonValue::make_int(res.vision_tokens));

        JsonValue out = JsonValue::make_object();
        out.set("id", JsonValue::make_string(g_req.request_id));
        out.set("object", JsonValue::make_string("chat.completion"));
        out.set("model", JsonValue::make_string("lingsante-3.1-air-vl"));
        out.set("choices", std::move(choices));
        out.set("usage", std::move(usage));
        if (res.vision_tokens > 0) out.set("x_vision_tokens", JsonValue::make_int(res.vision_tokens));
        out.set("ttft_ms", JsonValue::make_double(res.ttft_ms));
        out.set("elapsed_ms", JsonValue::make_double(res.elapsed_ms));
        (void)send_http_json(fd, 200, "OK", out);
        ::close(fd);
        return;
    }

    (void)send_http_json(fd, 404, "Not Found", make_error_json("Unknown endpoint: " + path));
    ::close(fd);
}

} // namespace

int main(int argc, char** argv) {
    CliConfig cfg;
    // Validate ALL CLI arguments strictly BEFORE any GPU/HIP/runtime initialization.
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](std::string& val) -> bool {
            if (i + 1 >= argc) {
                std::cerr << "Error: missing value for " << a << "\n";
                return false;
            }
            val = argv[++i];
            return true;
        };

        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--host") {
            if (!need_val(cfg.host)) return 2;
        } else if (a == "--port") {
            std::string pv;
            long long pnum = 0;
            if (!need_val(pv) || !parse_strict_int(pv, pnum) || pnum < 1 || pnum > 65535) {
                std::cerr << "Error: invalid --port '" << pv << "' (expected 1..65535)\n";
                return 2;
            }
            cfg.port = int(pnum);
        } else if (a == "--ca-statutory-headers") {
            SseKeepaliveSession::ca_statutory_headers_flag() = true;
        } else if (a == "--model-dir") {
            if (!need_val(cfg.model_dir)) return 2;
            std::error_code ec;
            if (cfg.model_dir.empty() || !std::filesystem::exists(cfg.model_dir, ec) ||
                !std::filesystem::is_directory(cfg.model_dir, ec)) {
                std::cerr << "Error: --model-dir '" << cfg.model_dir << "' is not an existing directory\n";
                return 2;
            }
        } else if (a == "--packed-dir") {
            if (!need_val(cfg.packed_dir)) return 2;
            std::error_code ec;
            if (cfg.packed_dir.empty() || !std::filesystem::exists(cfg.packed_dir, ec) ||
                !std::filesystem::is_directory(cfg.packed_dir, ec)) {
                std::cerr << "Error: --packed-dir '" << cfg.packed_dir
                          << "' is not an existing directory (WHT128-HLUT4 packed shard directory required)\n";
                return 2;
            }
        } else if (a == "--kvblk-shm-dir") {
            if (!need_val(cfg.kvblk_shm_dir)) return 2;
        } else if (a == "--kvblk-nvme-dir") {
            if (!need_val(cfg.kvblk_nvme_dir)) return 2;
        } else if (a == "--mode") {
            if (!need_val(cfg.mode)) return 2;
            if (cfg.mode != "tp4" && cfg.mode != "tp3" && cfg.mode != "mi50") {
                std::cerr << "Error: invalid --mode '" << cfg.mode << "' (expected tp4|tp3|mi50)\n";
                return 2;
            }
        } else if (a == "--max-seq-len" || a == "--max-kv") {
            std::string sv;
            long long snum = 0;
            if (!need_val(sv) || !parse_strict_int(sv, snum) || snum < 128 || snum > 262144) {
                std::cerr << "Error: invalid --max-seq-len '" << sv << "'\n";
                return 2;
            }
            cfg.max_seq_len = int(snum);
        } else {
            std::cerr << "Error: unknown argument '" << a << "'\n";
            return 2;
        }
    }

    {
        std::error_code ec;
        if (cfg.model_dir.empty() || !std::filesystem::exists(cfg.model_dir, ec) ||
            !std::filesystem::is_directory(cfg.model_dir, ec)) {
            std::cerr << "Error: --model-dir '" << cfg.model_dir << "' is not an existing directory\n";
            return 2;
        }
    }

    static char alt_stack_mem[65536];
    stack_t ss{};
    ss.ss_sp = alt_stack_mem;
    ss.ss_size = sizeof(alt_stack_mem);
    ss.ss_flags = 0;
    (void)::sigaltstack(&ss, nullptr);

    struct sigaction sa_term{};
    sa_term.sa_sigaction = on_sig_info;
    sigemptyset(&sa_term.sa_mask);
    sa_term.sa_flags = SA_SIGINFO;
    (void)::sigaction(SIGINT, &sa_term, nullptr);
    (void)::sigaction(SIGTERM, &sa_term, nullptr);
    std::signal(SIGPIPE, SIG_IGN);

    struct sigaction sa_crash{};
    sa_crash.sa_handler = on_crash_sig;
    sigemptyset(&sa_crash.sa_mask);
    sa_crash.sa_flags = SA_ONSTACK;
    (void)::sigaction(SIGSEGV, &sa_crash, nullptr);
    (void)::sigaction(SIGABRT, &sa_crash, nullptr);
    (void)::sigaction(SIGFPE, &sa_crash, nullptr);
    (void)::sigaction(SIGBUS, &sa_crash, nullptr);
    std::set_terminate(on_terminate);

    LsRuntimeOptions rt_opt;
    rt_opt.model_dir = cfg.model_dir;
    rt_opt.packed_dir = cfg.packed_dir;
    rt_opt.kvblk_shm_dir = cfg.kvblk_shm_dir;
    rt_opt.kvblk_nvme_dir = cfg.kvblk_nvme_dir;
    rt_opt.mode = cfg.mode;
    rt_opt.max_seq_len = cfg.max_seq_len;

    LsRuntime rt;
    std::string err;
    bool init_ok = false;
    try {
        init_ok = rt.init(rt_opt, err);
    } catch (const std::exception& ex) {
        err = ex.what();
        init_ok = false;
    } catch (...) {
        err = "unknown exception during LsRuntime::init";
        init_ok = false;
    }
    if (!init_ok) {
        std::cerr << "Fatal: LsRuntime::init failed: " << err << "\n";
        return 1;
    }

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        std::cerr << "Fatal: socket() failed\n";
        return 1;
    }
    int optval = 1;
    (void)::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &optval, sizeof(optval));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(cfg.port));
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        std::cerr << "Fatal: invalid bind host " << cfg.host << "\n";
        ::close(srv);
        return 2;
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(srv, 64) != 0) {
        std::cerr << "Fatal: bind/listen failed on " << cfg.host << ":" << cfg.port << "\n";
        ::close(srv);
        return 1;
    }

    std::cout << "lingsante_vl_fe listening on http://" << cfg.host << ":" << cfg.port
              << " (mode=" << cfg.mode << ", tp_world=" << rt.tp_world() << ")\n" << std::flush;

    ChatPrefixCache prefix_cache;
    while (!g_stop.load(std::memory_order_acquire)) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv, &rfds);
        timeval tv{0, 250000};
        int sel = ::select(srv + 1, &rfds, nullptr, nullptr, &tv);
        if (sel <= 0) continue;
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(srv, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) continue;
        std::thread([cfd, &rt, &prefix_cache]() {
            try {
                handle_client(cfd, &rt, &prefix_cache);
            } catch (const std::exception& ex) {
                std::cerr << "[CLIENT THREAD ERROR] " << ex.what() << "\n" << std::flush;
                ::close(cfd);
            } catch (...) {
                std::cerr << "[CLIENT THREAD ERROR] unknown exception\n" << std::flush;
                ::close(cfd);
            }
        }).detach();
    }

    std::cerr << "[SHUTDOWN] lingsante_vl_fe exiting main loop\n" << std::flush;
    ::close(srv);
    rt.shutdown();
    return 0;
}
