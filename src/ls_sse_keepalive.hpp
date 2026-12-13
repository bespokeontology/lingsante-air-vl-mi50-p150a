// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure-C++17 Thread-Safe SSE Keepalive, Native x_flash_progress & Disconnect Abort Controller
// for LingSante-3.1-air-VL (:8058). Zero Python anywhere.

#include "ls_json.hpp"
#include "ls_live_progress.hpp"
#include "ls_tokenizer.hpp"

#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace lingsante {

inline bool sse_send_all(int fd, const char* data, size_t len) noexcept {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += size_t(n);
    }
    return true;
}

inline bool sse_send_str(int fd, const std::string& s) noexcept {
    return sse_send_all(fd, s.data(), s.size());
}

inline bool sse_client_socket_closed(int fd) noexcept {
    if (fd < 0) return true;
    char probe = 0;
    const ssize_t pk = ::recv(fd, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
    if (pk == 0) return true;
    if (pk < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
}

inline int64_t sse_steady_ms() noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct SseKeepaliveConfig {
    int poll_interval_ms = 200;
    int progress_interval_ms = 500;
    int keepalive_interval_ms = 2000;
};

class SseKeepaliveSession {
public:
    SseKeepaliveSession(int client_fd,
                        std::string req_id,
                        int64_t created_ts,
                        std::string model_id,
                        LsLiveProgress* prog,
                        std::atomic<bool>* ext_cancel = nullptr,
                        SseKeepaliveConfig cfg = {})
        : fd_(client_fd),
          req_id_(std::move(req_id)),
          created_ts_(created_ts),
          model_id_(std::move(model_id)),
          prog_(prog),
          ext_cancel_(ext_cancel),
          cfg_(cfg) {}

    ~SseKeepaliveSession() {
        join_keepalive();
    }

    SseKeepaliveSession(const SseKeepaliveSession&) = delete;
    SseKeepaliveSession& operator=(const SseKeepaliveSession&) = delete;

    static bool& ca_statutory_headers_flag() {
        static bool enabled = []() {
            const char* env_ca = std::getenv("BESPOKE_CA_STATUTORY_HEADERS");
            return env_ca != nullptr && std::strcmp(env_ca, "1") == 0;
        }();
        return enabled;
    }

    bool start() {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n";
        // Opt-in regulated deployment flag (--ca-statutory-headers / BESPOKE_CA_STATUTORY_HEADERS=1):
        // California AB 3030 (HSC 1339.75), AB 489, SB 1120 (HSC 1367.01) & Bus. & Prof. 17940 / SB 243 signaling
        if (ca_statutory_headers_flag()) {
            hdr += "X-CA-NonHuman-Automated-System: true\r\n"
                   "X-CA-AB489-Licensed-Practitioner: false\r\n"
                   "X-CA-AB3030-Human-Review-Required: true\r\n"
                   "X-CA-SB1120-Autonomous-Denial-Prohibited: true\r\n";
        }
        hdr += "Connection: close\r\n\r\n";
        if (!sse_send_all(fd_, hdr.data(), hdr.size())) {
            mark_dead();
            return false;
        }

        // Emit opening assistant role chunk immediately under sse_mtx_.
        {
            JsonValue delta = JsonValue::make_object();
            delta.set("role", JsonValue::make_string("assistant"));
            delta.set("content", JsonValue::make_string(""));

            JsonValue ch = JsonValue::make_object();
            ch.set("index", JsonValue::make_int(0));
            ch.set("delta", std::move(delta));
            ch.set("finish_reason", JsonValue::make_null());

            JsonValue choices = JsonValue::make_array();
            choices.arr_val.push_back(std::move(ch));

            JsonValue open_ev = JsonValue::make_object();
            open_ev.set("id", JsonValue::make_string(req_id_));
            open_ev.set("object", JsonValue::make_string("chat.completion.chunk"));
            open_ev.set("created", JsonValue::make_int(created_ts_));
            open_ev.set("model", JsonValue::make_string(model_id_));
            open_ev.set("choices", std::move(choices));

            const std::string line = "data: " + open_ev.dumps_compact() + "\n\n";
            std::lock_guard<std::mutex> lk(sse_mtx_);
            if (!sse_send_str(fd_, line)) {
                mark_dead();
                return false;
            }
            const int64_t now = sse_steady_ms();
            last_send_ms_.store(now, std::memory_order_relaxed);
            last_progress_ms_.store(now, std::memory_order_relaxed);
        }

        ka_thr_ = std::thread([this]() { run_keepalive_loop(); });
        return true;
    }

    bool io_ok() const noexcept { return io_ok_.load(std::memory_order_acquire); }
    bool cancelled() const noexcept { return cancel_flag_.load(std::memory_order_acquire); }
    const std::atomic<bool>* cancel_ptr() const noexcept { return &cancel_flag_; }
    std::atomic<bool>* cancel_ptr() noexcept { return &cancel_flag_; }

    bool emit_progress_frame(bool is_final) {
        if (!io_ok_.load(std::memory_order_acquire)) return false;
        if (!prog_) return true;
        if (!is_final &&
            (!prog_->input_ready.load(std::memory_order_acquire) ||
             prog_->gen_count.load(std::memory_order_acquire) != 0)) {
            return true;
        }

        JsonValue pj = prog_->sample(req_id_, is_final);
        JsonValue pev = JsonValue::make_object();
        pev.set("id", JsonValue::make_string(req_id_));
        pev.set("object", JsonValue::make_string("chat.completion.chunk"));
        pev.set("created", JsonValue::make_int(created_ts_));
        pev.set("model", JsonValue::make_string(model_id_));
        pev.set("choices", JsonValue::make_array());
        if (pj.has("input_tokens_total")) {
            const int64_t p_tot = pj.get("input_tokens_total").as_int(0);
            const int64_t c_toks = pj.get("generated_tokens").as_int(0);
            JsonValue usage = JsonValue::make_object();
            usage.set("prompt_tokens", JsonValue::make_int(p_tot));
            usage.set("completion_tokens", JsonValue::make_int(c_toks));
            usage.set("total_tokens", JsonValue::make_int(p_tot + c_toks));
            pev.set("usage", std::move(usage));
        }
        pev.set("x_flash_progress", std::move(pj));

        const std::string line = "data: " + pev.dumps_compact() + "\n\n";
        std::lock_guard<std::mutex> lk(sse_mtx_);
        if (sse_done_.load(std::memory_order_acquire) && !is_final) return true;
        if (!io_ok_.load(std::memory_order_acquire)) return false;
        if (!sse_send_str(fd_, line)) {
            mark_dead();
            return false;
        }
        const int64_t now = sse_steady_ms();
        last_send_ms_.store(now, std::memory_order_relaxed);
        last_progress_ms_.store(now, std::memory_order_relaxed);
        return true;
    }

    bool emit_delta(const std::string& c_delta,
                    const std::string& r_delta,
                    const std::vector<StreamToolCallDelta>& tc_deltas,
                    const JsonValue& prog_j) {
        if (!io_ok_.load(std::memory_order_acquire) || sse_client_socket_closed(fd_)) {
            mark_dead();
            return false;
        }
        if (c_delta.empty() && r_delta.empty() && tc_deltas.empty()) {
            const int64_t now = sse_steady_ms();
            if (now - last_send_ms_.load(std::memory_order_relaxed) >= cfg_.keepalive_interval_ms) {
                std::lock_guard<std::mutex> lk(sse_mtx_);
                if (!io_ok_.load(std::memory_order_acquire)) return false;
                if (sse_steady_ms() - last_send_ms_.load(std::memory_order_relaxed) >= cfg_.keepalive_interval_ms) {
                    static constexpr const char kKeep[] = ": keepalive\n\n";
                    if (!sse_send_all(fd_, kKeep, sizeof(kKeep) - 1)) {
                        mark_dead();
                        return false;
                    }
                    last_send_ms_.store(sse_steady_ms(), std::memory_order_relaxed);
                }
            }
            return true;
        }

        JsonValue delta = JsonValue::make_object();
        if (!c_delta.empty()) delta.set("content", JsonValue::make_string(c_delta));
        if (!r_delta.empty()) delta.set("reasoning_content", JsonValue::make_string(r_delta));
        if (!tc_deltas.empty()) {
            JsonValue tarr = JsonValue::make_array();
            for (const auto& td : tc_deltas) {
                JsonValue tco = JsonValue::make_object();
                tco.set("index", JsonValue::make_int(td.index));
                if (!td.id.empty()) {
                    tco.set("id", JsonValue::make_string(td.id));
                    tco.set("type", JsonValue::make_string("function"));
                }
                JsonValue fn = JsonValue::make_object();
                if (!td.name.empty()) fn.set("name", JsonValue::make_string(td.name));
                if (!td.arguments_delta.empty()) fn.set("arguments", JsonValue::make_string(td.arguments_delta));
                tco.set("function", std::move(fn));
                tarr.arr_val.push_back(std::move(tco));
            }
            delta.set("tool_calls", std::move(tarr));
        }

        JsonValue ch = JsonValue::make_object();
        ch.set("index", JsonValue::make_int(0));
        ch.set("delta", std::move(delta));
        ch.set("finish_reason", JsonValue::make_null());

        JsonValue choices = JsonValue::make_array();
        choices.arr_val.push_back(std::move(ch));

        JsonValue ev = JsonValue::make_object();
        ev.set("id", JsonValue::make_string(req_id_));
        ev.set("object", JsonValue::make_string("chat.completion.chunk"));
        ev.set("created", JsonValue::make_int(created_ts_));
        ev.set("model", JsonValue::make_string(model_id_));
        ev.set("choices", std::move(choices));
        if (!prog_j.is_null()) ev.set("x_flash_progress", prog_j);

        const std::string line = "data: " + ev.dumps_compact() + "\n\n";
        std::lock_guard<std::mutex> lk(sse_mtx_);
        if (!io_ok_.load(std::memory_order_acquire)) return false;
        if (!sse_send_str(fd_, line)) {
            mark_dead();
            return false;
        }
        last_send_ms_.store(sse_steady_ms(), std::memory_order_relaxed);
        return true;
    }

    void join_keepalive() {
        sse_done_.store(true, std::memory_order_release);
        if (ka_thr_.joinable()) {
            ka_thr_.join();
        }
    }

    void finish_success(const std::string& finish_reason, int prompt_tokens, int completion_tokens, int vision_tokens = 0) {
        join_keepalive();
        if (!io_ok_.load(std::memory_order_acquire)) return;

        JsonValue ch = JsonValue::make_object();
        ch.set("index", JsonValue::make_int(0));
        ch.set("delta", JsonValue::make_object());
        ch.set("finish_reason", JsonValue::make_string(finish_reason));

        JsonValue choices = JsonValue::make_array();
        choices.arr_val.push_back(std::move(ch));

        JsonValue usage = JsonValue::make_object();
        usage.set("prompt_tokens", JsonValue::make_int(prompt_tokens));
        usage.set("completion_tokens", JsonValue::make_int(completion_tokens));
        usage.set("total_tokens", JsonValue::make_int(prompt_tokens + completion_tokens));
        if (vision_tokens > 0) usage.set("vision_tokens", JsonValue::make_int(vision_tokens));

        JsonValue fin = JsonValue::make_object();
        fin.set("id", JsonValue::make_string(req_id_));
        fin.set("object", JsonValue::make_string("chat.completion.chunk"));
        fin.set("created", JsonValue::make_int(created_ts_));
        fin.set("model", JsonValue::make_string(model_id_));
        fin.set("choices", std::move(choices));
        fin.set("usage", std::move(usage));
        if (vision_tokens > 0) fin.set("x_vision_tokens", JsonValue::make_int(vision_tokens));
        if (prog_) fin.set("x_flash_progress", prog_->sample(req_id_, true));

        const std::string tail = "data: " + fin.dumps_compact() + "\n\ndata: [DONE]\n\n";
        std::lock_guard<std::mutex> lk(sse_mtx_);
        if (!sse_send_str(fd_, tail)) {
            mark_dead();
        }
    }

    void finish_error(const JsonValue& err_obj) {
        join_keepalive();
        if (!io_ok_.load(std::memory_order_acquire)) return;
        const std::string line = "data: " + err_obj.dumps_compact() + "\n\ndata: [DONE]\n\n";
        std::lock_guard<std::mutex> lk(sse_mtx_);
        if (!sse_send_str(fd_, line)) {
            mark_dead();
        }
    }

private:
    void mark_dead() noexcept {
        io_ok_.store(false, std::memory_order_release);
        cancel_flag_.store(true, std::memory_order_release);
    }

    void run_keepalive_loop() {
        while (!sse_done_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.poll_interval_ms));
            if (sse_done_.load(std::memory_order_acquire)) break;

            if (ext_cancel_ && ext_cancel_->load(std::memory_order_acquire)) {
                cancel_flag_.store(true, std::memory_order_release);
            }

            if (sse_client_socket_closed(fd_)) {
                mark_dead();
                break;
            }

            const int64_t now = sse_steady_ms();
            if (prog_ &&
                prog_->input_ready.load(std::memory_order_acquire) &&
                prog_->gen_count.load(std::memory_order_acquire) == 0 &&
                (now - last_progress_ms_.load(std::memory_order_relaxed) >= cfg_.progress_interval_ms)) {
                if (!emit_progress_frame(false)) break;
            }

            const int64_t now2 = sse_steady_ms();
            if (now2 - last_send_ms_.load(std::memory_order_relaxed) >= cfg_.keepalive_interval_ms) {
                std::lock_guard<std::mutex> lk(sse_mtx_);
                if (sse_done_.load(std::memory_order_acquire) || !io_ok_.load(std::memory_order_acquire)) break;
                if (sse_steady_ms() - last_send_ms_.load(std::memory_order_relaxed) >= cfg_.keepalive_interval_ms) {
                    static constexpr const char kKeep[] = ": keepalive\n\n";
                    if (!sse_send_all(fd_, kKeep, sizeof(kKeep) - 1)) {
                        mark_dead();
                        break;
                    }
                    last_send_ms_.store(sse_steady_ms(), std::memory_order_relaxed);
                }
            }
        }
    }

    int fd_ = -1;
    std::string req_id_;
    int64_t created_ts_ = 0;
    std::string model_id_;
    LsLiveProgress* prog_ = nullptr;
    std::atomic<bool>* ext_cancel_ = nullptr;
    SseKeepaliveConfig cfg_;

    std::mutex sse_mtx_;
    std::atomic<bool> sse_done_{false};
    std::atomic<bool> io_ok_{true};
    std::atomic<bool> cancel_flag_{false};
    std::atomic<int64_t> last_send_ms_{0};
    std::atomic<int64_t> last_progress_ms_{0};
    std::thread ka_thr_;
};

} // namespace lingsante
