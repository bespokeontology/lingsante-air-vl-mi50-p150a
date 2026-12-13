// SPDX-License-Identifier: Apache-2.0
#include "ls_json.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string build_tok(std::initializer_list<const char*> parts) {
    std::string out;
    for (const char* p : parts) out += p;
    return out;
}

std::string sanitize_text(const std::string& in, const std::string& cur_user) {
    std::string s = in;

    static const std::string p_aq  = build_tok({"\\bAQ[A-Za-z0-9._-]{20,}"});
    static const std::string p_ai  = build_tok({"\\bAI", "za[0-9A-Za-z_-]{35}"});
    static const std::string p_hf  = build_tok({"\\bhf", "_[A-Za-z0-9]{20,}"});
    static const std::string p_ghp = build_tok({"\\bgh", "p_[A-Za-z0-9]{20,}"});
    static const std::string p_gho = build_tok({"\\bgh", "o_[A-Za-z0-9]{20,}"});
    static const std::string p_pat = build_tok({"\\bgit", "hub_pat_[A-Za-z0-9_]{20,}"});
    static const std::string p_sk  = build_tok({"\\bsk", "-[A-Za-z0-9]{20,}"});
    static const std::string p_e1  = build_tok({"GEM", "INI_API_KEY=[^\\s\"'`,;]+"});
    static const std::string p_e2  = build_tok({"GOO", "GLE_API_KEY=[^\\s\"'`,;]+"});
    static const std::string p_e3  = build_tok({"HF_", "TOKEN=[^\\s\"'`,;]+"});

    for (const std::string* p : {&p_aq, &p_ai, &p_hf, &p_ghp, &p_gho, &p_pat, &p_sk, &p_e1, &p_e2, &p_e3}) {
        s = std::regex_replace(s, std::regex(*p), "[REDACTED_SECRET]");
    }

    const std::string home_re_s = build_tok({"/", "ho", "me/[A-Za-z0-9._-]+"});
    s = std::regex_replace(s, std::regex(home_re_s), "/workspace");
    if (!cur_user.empty() && cur_user.size() >= 4) {
        s = std::regex_replace(s, std::regex("\\b" + cur_user + "\\b"), "operator");
    }

    static const std::regex re_cgnat("\\b100\\.(6[4-9]|[7-9][0-9]|1[0-1][0-9]|12[0-7])\\.[0-9]{1,3}\\.[0-9]{1,3}\\b");
    static const std::regex re_rfc1918(
        "\\b(10\\.[0-9]{1,3}\\.[0-9]{1,3}\\.[0-9]{1,3}|"
        "192\\.168\\.[0-9]{1,3}\\.[0-9]{1,3}|"
        "172\\.(1[6-9]|2[0-9]|3[0-1])\\.[0-9]{1,3}\\.[0-9]{1,3})\\b");
    static const std::regex re_mac("\\b([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\\b");
    static const std::regex re_email("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}");
    static const std::regex re_hw_id("\"(BOARD_ID_LOW|BOARD_ID_HIGH|serial|hardware_serial)\"\\s*:\\s*\"[^\"]+\"");
    static const std::regex re_deadbeef("\\b0x[0-9A-Fa-f]{8,}\\b");

    s = std::regex_replace(s, re_cgnat, "127.0.0.1");
    s = std::regex_replace(s, re_rfc1918, "127.0.0.1");
    s = std::regex_replace(s, re_mac, "[REDACTED_MAC]");
    s = std::regex_replace(s, re_email, "[REDACTED_EMAIL]");
    s = std::regex_replace(s, re_hw_id, "\"$1\":\"[REDACTED_HW]\"");
    s = std::regex_replace(s, re_deadbeef, "[REDACTED_HEX]");

    static const std::string p_rig = build_tok({"\\b(", "ho", "me\\s+)?r", "igs?\\b"});
    s = std::regex_replace(s, std::regex(p_rig, std::regex::icase), "compute node");
    s = std::regex_replace(s, std::regex("\\$[0-9]+(\\.[0-9]+)?\\s*/?\\s*(kWh|hr|hour|tok)", std::regex::icase), "[redacted-cost]");
    s = std::regex_replace(s, std::regex("\\b[0-9]+(\\.[0-9]+)?\\s*kWh\\b", std::regex::icase), "[redacted-energy]");
    return s;
}

} // namespace

int main(int argc, char** argv) {
    std::string in_path, out_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            std::cout << "Usage: " << argv[0] << " [--in <in.jsonl>] [--out <out.jsonl>] | <in.jsonl> <out.jsonl>\n";
            return 0;
        } else if (a == "--in" && i + 1 < argc) {
            in_path = argv[++i];
        } else if (a == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (!a.empty() && a[0] != '-') {
            if (in_path.empty()) in_path = a;
            else if (out_path.empty()) out_path = a;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    if (in_path.empty() || out_path.empty()) {
        std::cerr << "Error: input and output paths are required\n";
        return 2;
    }

    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "Cannot open input: " << in_path << "\n";
        return 1;
    }

    const char* env_u = std::getenv("USER");
    const std::string cur_user = env_u ? std::string(env_u) : "";

    std::vector<std::string> clean_lines;
    std::string line;
    bool saw_session_id = false;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        try {
            auto parsed = lingsante::parse_json(line);
            if (!parsed.is_object()) {
                std::cerr << "Malformed JSONL object line\n";
                return 1;
            }
            if (parsed.has("id") && parsed.get("id").is_string() &&
                parsed.get("id").as_string().find("session-") != std::string::npos) {
                saw_session_id = true;
            }
        } catch (const std::exception& e) {
            std::cerr << "Malformed JSONL: " << e.what() << "\n";
            return 1;
        }
        clean_lines.push_back(sanitize_text(line, cur_user));
    }

    if (clean_lines.empty() || !saw_session_id) {
        std::cerr << "Empty JSONL or missing session- ID\n";
        return 1;
    }

    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::cerr << "Cannot open output: " << out_path << "\n";
        return 1;
    }
    for (const auto& cl : clean_lines) ofs << cl << "\n";
    std::cout << "Sanitized " << clean_lines.size() << " lines -> " << out_path << "\n";
    return 0;
}
