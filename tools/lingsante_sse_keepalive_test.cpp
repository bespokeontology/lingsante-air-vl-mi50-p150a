// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Offline Loopback Test for :8058 SSE Keepalive, x_flash_progress,
// Client Disconnect Cancel Flag, and --packed-dir CLI Hardening. Zero GPU/Python.

#include "ls_json.hpp"
#include "ls_live_progress.hpp"
#include "ls_sse_keepalive.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace lingsante;

bool make_loopback_pair(int& srv_fd, int& cli_fd) {
    srv_fd = -1;
    cli_fd = -1;
    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) return false;
    int one = 1;
    (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(0);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(lfd, 4) != 0) {
        ::close(lfd);
        return false;
    }

    socklen_t alen = sizeof(addr);
    if (::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) != 0) {
        ::close(lfd);
        return false;
    }

    cli_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (cli_fd < 0) {
        ::close(lfd);
        return false;
    }
    if (::connect(cli_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(cli_fd);
        ::close(lfd);
        cli_fd = -1;
        return false;
    }

    sockaddr_in peer{};
    socklen_t plen = sizeof(peer);
    srv_fd = ::accept(lfd, reinterpret_cast<sockaddr*>(&peer), &plen);
    ::close(lfd);
    if (srv_fd < 0) {
        ::close(cli_fd);
        cli_fd = -1;
        return false;
    }
    return true;
}

struct CmdResult {
    int exit_code = -1;
    std::string stdout_str;
    std::string stderr_str;
};

CmdResult run_exec(const std::string& exe, const std::vector<std::string>& args) {
    CmdResult res;
    int out_pipe[2]{-1, -1};
    int err_pipe[2]{-1, -1};
    if (::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) return res;

    pid_t pid = ::fork();
    if (pid == 0) {
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);

        std::vector<char*> argv;
        argv.push_back(const_cast<char*>(exe.c_str()));
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execv(exe.c_str(), argv.data());
        ::_exit(127);
    }

    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    auto drain = [](int fd, std::string& dst) {
        char buf[1024];
        for (;;) {
            ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n <= 0) break;
            dst.append(buf, size_t(n));
        }
        ::close(fd);
    };
    drain(out_pipe[0], res.stdout_str);
    drain(err_pipe[0], res.stderr_str);

    int status = 0;
    (void)::waitpid(pid, &status, 0);
    if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
    return res;
}

bool test_stalled_vit_prefill_quiet_decode() {
    int srv_fd = -1, cli_fd = -1;
    if (!make_loopback_pair(srv_fd, cli_fd)) {
        std::cerr << "FAIL: make_loopback_pair failed\n";
        return false;
    }

    LsLiveProgress prog;
    std::atomic<bool> ext_cancel{false};
    const std::string req_id = "chatcmpl-ls-keepalive-test";

    std::thread srv_thr([&]() {
        SseKeepaliveSession sse(srv_fd, req_id, 1700000000, "lingsante-3.1-air-vl", &prog, &ext_cancel);
        if (!sse.start()) {
            ::close(srv_fd);
            return;
        }

        // Phase A: 2.6s stalled exec_mtx_ / 27L ViT encoding (input_ready == false) -> expects : keepalive\n\n
        std::this_thread::sleep_for(std::chrono::milliseconds(2600));

        // Phase B: 3.0s stalled chunked prefill (input_ready == true, gen_count == 0) -> expects x_flash_progress
        prog.configure_input(4096, 0, LsLiveProgress::now_ns(), "none", 0.0);
        for (int c = 1; c <= 3; ++c) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1000));
            prog.observe_prefill(size_t(c) * 512u, 1000.0);
        }

        // Phase C: 2.3s quiet decode interval (gen_count > 0, no deltas) -> expects : keepalive\n\n
        prog.observe_decode_tokens(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(2300));

        // Phase D: emit final token and finish cleanly
        (void)sse.emit_delta("ok", "", {}, prog.sample(req_id, false));
        prog.finish(1);
        sse.finish_success("stop", 4096, 1);
        ::close(srv_fd);
    });

    std::string raw_stream;
    std::vector<int64_t> recv_times_ms;
    char buf[4096];
    const int64_t t_start = sse_steady_ms();
    for (;;) {
        pollfd pfd{cli_fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, 15000);
        if (pr <= 0) {
            std::cerr << "FAIL: client poll timeout/error\n";
            ::close(cli_fd);
            srv_thr.join();
            return false;
        }
        ssize_t n = ::recv(cli_fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        recv_times_ms.push_back(sse_steady_ms());
        raw_stream.append(buf, size_t(n));
    }
    ::close(cli_fd);
    srv_thr.join();

    if (raw_stream.find("HTTP/1.1 200 OK") == std::string::npos ||
        raw_stream.find("Content-Type: text/event-stream") == std::string::npos) {
        std::cerr << "FAIL: missing SSE HTTP headers\n";
        return false;
    }

    int64_t max_gap_ms = 0;
    for (size_t i = 1; i < recv_times_ms.size(); ++i) {
        max_gap_ms = std::max(max_gap_ms, recv_times_ms[i] - recv_times_ms[i - 1]);
    }
    const int64_t total_ms = sse_steady_ms() - t_start;
    if (max_gap_ms > 2350) {
        std::cerr << "FAIL: inter-frame SSE gap exceeded 2350ms: max_gap_ms=" << max_gap_ms << "\n";
        return false;
    }

    size_t hdr_end = raw_stream.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        std::cerr << "FAIL: malformed HTTP response\n";
        return false;
    }
    std::string sse_body = raw_stream.substr(hdr_end + 4);

    int keepalive_count = 0;
    int progress_frames = 0;
    bool saw_open_role = false;
    bool saw_ok_delta = false;
    bool saw_finish_stop = false;
    bool saw_done = false;

    size_t pos = 0;
    while (pos < sse_body.size()) {
        size_t sep = sse_body.find("\n\n", pos);
        std::string frame = (sep == std::string::npos)
                                ? sse_body.substr(pos)
                                : sse_body.substr(pos, sep - pos);
        pos = (sep == std::string::npos) ? sse_body.size() : (sep + 2);
        if (frame.empty()) continue;
        if (frame == ": keepalive") {
            ++keepalive_count;
            continue;
        }
        if (frame.rfind("data: ", 0) == 0) {
            std::string payload = frame.substr(6);
            if (payload == "[DONE]") {
                saw_done = true;
                continue;
            }
            JsonValue obj;
            try {
                obj = parse_json(payload);
            } catch (...) {
                std::cerr << "FAIL: invalid JSON SSE frame: " << payload << "\n";
                return false;
            }
            if (obj.get("id").as_string() != req_id) {
                std::cerr << "FAIL: mismatched chunk id: " << obj.get("id").as_string() << "\n";
                return false;
            }
            const auto& choices = obj.get("choices");
            if (choices.is_array() && choices.arr_val.empty() && obj.has("x_flash_progress")) {
                const auto& xp = obj.get("x_flash_progress");
                if (xp.get("version").as_int() == 1 &&
                    xp.get("request_id").as_string() == req_id &&
                    xp.get("phase").as_string() == "prefill") {
                    ++progress_frames;
                }
            } else if (choices.is_array() && !choices.arr_val.empty()) {
                const auto& ch0 = choices.arr_val[0];
                const auto& d = ch0.get("delta");
                if (d.get("role").as_string() == "assistant" && d.get("content").as_string().empty()) {
                    saw_open_role = true;
                }
                if (d.get("content").as_string() == "ok") {
                    saw_ok_delta = true;
                }
                if (ch0.get("finish_reason").as_string() == "stop") {
                    saw_finish_stop = true;
                }
            }
        }
    }

    if (!saw_open_role || keepalive_count < 2 || progress_frames < 3 ||
        !saw_ok_delta || !saw_finish_stop || !saw_done) {
        std::cerr << "FAIL: missing SSE events: open_role=" << saw_open_role
                  << " keepalive=" << keepalive_count
                  << " progress=" << progress_frames
                  << " ok_delta=" << saw_ok_delta
                  << " finish=" << saw_finish_stop
                  << " done=" << saw_done << "\n";
        return false;
    }

    std::cout << "[LS-SSE-TEST-1] stall_ms=" << total_ms
              << " max_gap_ms=" << max_gap_ms
              << " keepalives=" << keepalive_count
              << " x_flash_progress_frames=" << progress_frames
              << " status=PASS\n";
    return true;
}

bool test_client_disconnect_abort() {
    int srv_fd = -1, cli_fd = -1;
    if (!make_loopback_pair(srv_fd, cli_fd)) {
        std::cerr << "FAIL: make_loopback_pair failed in disconnect test\n";
        return false;
    }

    LsLiveProgress prog;
    std::atomic<bool> ext_cancel{false};
    std::atomic<bool> saw_cancel{false};
    std::atomic<int64_t> cancel_latency_ms{-1};

    std::thread srv_thr([&]() {
        SseKeepaliveSession sse(srv_fd, "chatcmpl-ls-abort", 1700000001,
                                "lingsante-3.1-air-vl", &prog, &ext_cancel);
        if (!sse.start()) {
            ::close(srv_fd);
            return;
        }
        const int64_t t0 = sse_steady_ms();
        while (sse_steady_ms() - t0 < 3000) {
            if (sse.cancelled() && !sse.io_ok()) {
                saw_cancel.store(true, std::memory_order_release);
                cancel_latency_ms.store(sse_steady_ms() - t0, std::memory_order_release);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        sse.join_keepalive();
        ::close(srv_fd);
    });

    // Read headers + opening role chunk, then close client socket immediately.
    char buf[2048];
    pollfd pfd{cli_fd, POLLIN, 0};
    if (::poll(&pfd, 1, 2000) > 0) {
        (void)::recv(cli_fd, buf, sizeof(buf), 0);
    }
    ::close(cli_fd);
    srv_thr.join();

    if (!saw_cancel.load(std::memory_order_acquire) ||
        cancel_latency_ms.load(std::memory_order_acquire) > 1000) {
        std::cerr << "FAIL: client disconnect did not flip cancel_flag promptly: saw="
                  << saw_cancel.load() << " latency_ms=" << cancel_latency_ms.load() << "\n";
        return false;
    }

    std::cout << "[LS-SSE-TEST-2] disconnect_cancel=1 cancel_latency_ms="
              << cancel_latency_ms.load() << " status=PASS\n";
    return true;
}

bool test_cli_packed_dir_hardening(const std::string& fe_bin) {
    if (!fs::exists(fe_bin)) {
        std::cerr << "FAIL: missing binary " << fe_bin << "\n";
        return false;
    }

    auto h = run_exec(fe_bin, {"--help"});
    if (h.exit_code != 0 ||
        h.stdout_str.find("--packed-dir <dir>") == std::string::npos ||
        h.stdout_str.find("--packed-dir <file>") != std::string::npos) {
        std::cerr << "FAIL: --help did not advertise --packed-dir <dir>: exit=" << h.exit_code << "\n";
        return false;
    }

    const std::string missing_path = "/tmp/ls_missing_packed_dir_" + std::to_string(::getpid());
    auto m = run_exec(fe_bin, {"--packed-dir", missing_path});
    if (m.exit_code == 0 || m.stderr_str.find("not an existing directory") == std::string::npos) {
        std::cerr << "FAIL: missing --packed-dir did not fail loudly: exit=" << m.exit_code
                  << " stderr=" << m.stderr_str << "\n";
        return false;
    }

    const fs::path reg_file = fs::path("/tmp") / ("ls_not_a_dir_" + std::to_string(::getpid()) + ".safetensors");
    {
        std::ofstream ofs(reg_file);
        ofs << "dummy\n";
    }
    auto rf = run_exec(fe_bin, {"--packed-dir", reg_file.string()});
    fs::remove(reg_file);
    if (rf.exit_code == 0 || rf.stderr_str.find("not an existing directory") == std::string::npos) {
        std::cerr << "FAIL: regular file passed to --packed-dir did not fail loudly: exit=" << rf.exit_code
                  << " stderr=" << rf.stderr_str << "\n";
        return false;
    }

    std::cout << "[LS-SSE-TEST-3] help_packed_dir=1 non_dir_reject=1 status=PASS\n";
    return true;
}

bool test_cli_model_dir_hardening(const std::string& fe_bin) {
    if (!fs::exists(fe_bin)) {
        std::cerr << "FAIL: missing binary " << fe_bin << "\n";
        return false;
    }

    const std::string missing_model = "/tmp/ls_missing_model_dir_" + std::to_string(::getpid());
    auto res = run_exec(fe_bin, {"--model-dir", missing_model, "--port", "59999"});
    if (res.exit_code != 2 || res.stderr_str.find("not an existing directory") == std::string::npos) {
        std::cerr << "FAIL: missing --model-dir did not exit cleanly with 2: exit=" << res.exit_code
                  << " stderr=" << res.stderr_str << "\n";
        return false;
    }

    std::cout << "[LS-SSE-TEST-4] missing_model_dir_exit=" << res.exit_code << " status=PASS\n";
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string fe_bin = "./bin/lingsante_vl_fe";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--fe-bin") {
            fe_bin = argv[i + 1];
        }
    }

    if (!test_stalled_vit_prefill_quiet_decode()) return 1;
    if (!test_client_disconnect_abort()) return 1;
    if (!test_cli_packed_dir_hardening(fe_bin)) return 1;
    if (!test_cli_model_dir_hardening(fe_bin)) return 1;

    std::cout << "[LS-SSE-KEEPALIVE-TEST] ALL 4 SUITES PASSED\n";
    return 0;
}
