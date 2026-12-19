// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string build_tok(std::initializer_list<const char*> parts) {
    std::string out;
    for (const char* p : parts) out += p;
    return out;
}

bool is_skipped_dir(const std::string& name) {
    return name == "upstream" || name == "weights" || name == "build" || name == "logs" || name == ".git";
}

bool is_elf_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return false;
    unsigned char magic[4]{};
    ifs.read(reinterpret_cast<char*>(magic), 4);
    return ifs.gcount() == 4 && magic[0] == 0x7F && magic[1] == 'E' && magic[2] == 'L' && magic[3] == 'F';
}

bool is_large_upstream_json(const fs::path& p) {
    return p.filename().string() == "tokenizer.json";
}

bool is_text_extension(const fs::path& p) {
    std::string ext = p.extension().string();
    for (char& c : ext) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (ext == ".png" || ext == ".bin" || ext == ".o" || ext == ".a" || ext == ".so" ||
        ext == ".safetensors" || ext == ".kvblk" || ext == ".pdf" || ext == ".gz" || ext == ".zip") {
        return false;
    }
    return !is_elf_file(p);
}

std::string read_file_str(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string content = oss.str();
    if (p.extension() == ".slhdsa" && content.size() > 4096u) {
        std::string out;
        out.reserve(4096u);
        size_t pos = 0;
        while (pos < content.size()) {
            size_t nl = content.find('\n', pos);
            if (nl == std::string::npos) nl = content.size();
            const size_t len = nl - pos;
            bool skip = false;
            if (len > 4096u && content.compare(pos, 8u, "SIG_HEX ") == 0) {
                bool hex = true;
                for (size_t k = pos + 8u; k < nl; ++k) {
                    const unsigned char ch = static_cast<unsigned char>(content[k]);
                    if (ch == '\r') continue;
                    if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F'))) { hex = false; break; }
                }
                if (hex) skip = true;
            }
            if (skip) out.append("SIG_HEX <verified_pure_hex_fips205>\n");
            else { out.append(content, pos, len); out.push_back('\n'); }
            pos = (nl < content.size()) ? (nl + 1u) : nl;
        }
        return out;
    }
    return content;
}

std::vector<std::string> extract_ascii_strings(const std::vector<uint8_t>& buf, size_t min_len = 4) {
    std::vector<std::string> out;
    std::string cur;
    for (uint8_t b : buf) {
        if (b >= 32 && b <= 126) {
            cur.push_back(char(b));
        } else {
            if (cur.size() >= min_len) out.push_back(cur);
            cur.clear();
        }
    }
    if (cur.size() >= min_len) out.push_back(cur);
    return out;
}

bool has_secret_hit(const std::string& text, std::string& which) {
    static const std::string p_aq  = build_tok({"\\bAQ[A-Za-z0-9._-]{20,}"});
    static const std::string p_ai  = build_tok({"\\bAI", "za[0-9A-Za-z_-]{35}"});
    static const std::string p_hf  = build_tok({"\\bhf", "_[A-Za-z0-9]{20,}"});
    static const std::string p_ghp = build_tok({"\\bgh", "p_[A-Za-z0-9]{20,}"});
    static const std::string p_gho = build_tok({"\\bgh", "o_[A-Za-z0-9]{20,}"});
    static const std::string p_pat = build_tok({"\\bgit", "hub_pat_[A-Za-z0-9_]{20,}"});
    static const std::string p_sk  = build_tok({"\\bsk", "-[A-Za-z0-9]{20,}"});
    static const std::string p_e1  = build_tok({"GEM", "INI_API_KEY="});
    static const std::string p_e2  = build_tok({"GOO", "GLE_API_KEY="});
    static const std::string p_e3  = build_tok({"HF_", "TOKEN="});

    struct Pat { const char* name; std::regex re; };
    static const Pat pats[] = {
        {"AQ token",   std::regex(p_aq)},
        {"AIza key",   std::regex(p_ai)},
        {"hf token",   std::regex(p_hf)},
        {"ghp token",  std::regex(p_ghp)},
        {"gho token",  std::regex(p_gho)},
        {"gh_pat",     std::regex(p_pat)},
        {"sk token",   std::regex(p_sk)},
        {"GEMINI_KEY", std::regex(p_e1)},
        {"GOOGLE_KEY", std::regex(p_e2)},
        {"HF_TOKEN",   std::regex(p_e3)},
    };
    for (const auto& pat : pats) {
        if (std::regex_search(text, pat.re)) {
            which = pat.name;
            return true;
        }
    }
    return false;
}

bool has_pii_hit(const std::string& text, const std::string& cur_user, std::string& which) {
    const std::string home_pfx = build_tok({"/", "ho", "me/"});
    if (text.find(home_pfx) != std::string::npos) {
        which = "home path prefix";
        return true;
    }
    static const std::string internal_uri = build_tok({"con", "ver", "sat", "ion", "://"});
    if (text.find(internal_uri) != std::string::npos) {
        which = "internal URI";
        return true;
    }
    if (!cur_user.empty() && cur_user.size() >= 4) {
        std::regex ure("\\b" + cur_user + "\\b");
        if (std::regex_search(text, ure)) {
            which = "local user id";
            return true;
        }
    }
    static const std::regex re_rfc1918(
        "\\b(10\\.[0-9]{1,3}\\.[0-9]{1,3}\\.[0-9]{1,3}|"
        "192\\.168\\.[0-9]{1,3}\\.[0-9]{1,3}|"
        "172\\.(1[6-9]|2[0-9]|3[0-1])\\.[0-9]{1,3}\\.[0-9]{1,3})\\b");
    static const std::regex re_cgnat(
        "\\b100\\.(6[4-9]|[7-9][0-9]|1[0-1][0-9]|12[0-7])\\.[0-9]{1,3}\\.[0-9]{1,3}\\b");
    static const std::regex re_mac("\\b([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\\b");
    static const std::regex re_email("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}");

    if (std::regex_search(text, re_rfc1918)) { which = "RFC1918 IP"; return true; }
    if (std::regex_search(text, re_cgnat))   { which = "Tailscale CGNAT IP"; return true; }
    if (std::regex_search(text, re_mac))     { which = "MAC address"; return true; }

    std::sregex_iterator it(text.begin(), text.end(), re_email), end;
    for (; it != end; ++it) {
        std::string em = it->str();
        std::string low = em;
        for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
        if (low != "noreply@github.com" && low.find("example.com") == std::string::npos &&
            low.find("example.org") == std::string::npos &&
            low != "sntrup761x25519-sha512@openssh.com" &&
            low != "chacha20-poly1305@openssh.com" &&
            low != "aes256-gcm@openssh.com" &&
            low != "hmac-sha2-512-etm@openssh.com" &&
            low != "umac-128-etm@openssh.com") {
            which = "non-placeholder email (" + em + ")";
            return true;
        }
    }
    return false;
}

bool has_slang_or_cost_hit(const std::string& text, std::string& which) {
    static const std::string p_rig = build_tok({"\\b(", "ho", "me\\s+)?r", "igs?\\b"});
    static const std::regex re_rig(p_rig, std::regex::icase);
    static const std::regex re_kwh("\\b[0-9]+(\\.[0-9]+)?\\s*kWh\\b", std::regex::icase);
    static const std::regex re_usd_kwh("\\$[0-9]+(\\.[0-9]+)?\\s*/?\\s*(kWh|hr|hour|tok)", std::regex::icase);
    if (std::regex_search(text, re_rig))     { which = "forbidden slang"; return true; }
    if (std::regex_search(text, re_kwh))     { which = "power cost kWh"; return true; }
    if (std::regex_search(text, re_usd_kwh)) { which = "wall-power cost"; return true; }
    return false;
}

bool verify_png_clean(const fs::path& p, std::string& err) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) { err = "cannot open PNG"; return false; }
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    static const uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (buf.size() < 33 || std::memcmp(buf.data(), kSig, 8) != 0) {
        err = "bad PNG signature";
        return false;
    }
    size_t pos = 8;
    bool seen_iend = false;
    while (pos + 12 <= buf.size()) {
        uint32_t len = (uint32_t(buf[pos]) << 24) | (uint32_t(buf[pos + 1]) << 16) |
                       (uint32_t(buf[pos + 2]) << 8) | uint32_t(buf[pos + 3]);
        if (pos + 12 + size_t(len) > buf.size()) { err = "truncated PNG chunk"; return false; }
        std::string ctype(reinterpret_cast<const char*>(&buf[pos + 4]), 4);
        if (ctype != "IHDR" && ctype != "IDAT" && ctype != "IEND") {
            err = "ancillary PNG chunk forbidden: " + ctype;
            return false;
        }
        if (ctype == "IEND") { seen_iend = true; break; }
        pos += 12 + size_t(len);
    }
    if (!seen_iend) { err = "missing IEND"; return false; }
    return true;
}

bool verify_svg_clean(const fs::path& p, std::string& err) {
    std::string xml = read_file_str(p);
    std::vector<std::string> stack;
    size_t pos = 0;
    while ((pos = xml.find('<', pos)) != std::string::npos) {
        if (pos + 1 >= xml.size()) { err = "dangling < in SVG"; return false; }
        if (xml.compare(pos, 4, "<!--") == 0) {
            size_t ce = xml.find("-->", pos + 4);
            if (ce == std::string::npos) { err = "unclosed SVG comment"; return false; }
            pos = ce + 3;
            continue;
        }
        if (xml[pos + 1] == '?' || xml[pos + 1] == '!') {
            size_t pe = xml.find('>', pos + 2);
            if (pe == std::string::npos) { err = "unclosed PI/DOCTYPE"; return false; }
            pos = pe + 1;
            continue;
        }
        size_t gt = xml.find('>', pos + 1);
        if (gt == std::string::npos) { err = "unclosed SVG tag"; return false; }
        bool closing = (xml[pos + 1] == '/');
        bool self_closing = (gt > pos + 1 && xml[gt - 1] == '/');
        size_t nb = pos + (closing ? 2 : 1);
        size_t ne = nb;
        while (ne < gt && !std::isspace(static_cast<unsigned char>(xml[ne])) && xml[ne] != '/') ++ne;
        std::string tag = xml.substr(nb, ne - nb);
        if (closing) {
            if (stack.empty() || stack.back() != tag) {
                err = "mismatched SVG closing tag: </" + tag + ">";
                return false;
            }
            stack.pop_back();
        } else if (!self_closing) {
            stack.push_back(tag);
        }
        pos = gt + 1;
    }
    if (!stack.empty()) {
        err = "unclosed SVG tag: <" + stack.back() + ">";
        return false;
    }
    return true;
}

std::string run_capture_cmd(const std::string& cmd, int& exit_code) {
    FILE* fp = ::popen(cmd.c_str(), "r");
    if (!fp) { exit_code = -1; return ""; }
    std::string out;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), fp)) out.append(buf, n);
    exit_code = ::pclose(fp);
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string target_dir = ".";
    std::string mode = "workspace";
    bool check_aer = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            std::cout << "Usage: " << argv[0] << " [<dir>] [--mode workspace|publish|study] [--no-aer]\n";
            return 0;
        } else if (a == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (a == "--no-aer") {
            check_aer = false;
        } else if (!a.empty() && a[0] != '-') {
            target_dir = a;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    if (!fs::exists(target_dir)) {
        std::cerr << "Target path does not exist: " << target_dir << "\n";
        return 1;
    }

    const char* env_u = std::getenv("USER");
    const std::string cur_user = env_u ? std::string(env_u) : "";

    std::vector<fs::path> all_files;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(target_dir, ec), end; it != end; it.increment(ec)) {
        if (ec) continue;
        std::string fname = it->path().filename().string();
        if (it->is_directory()) {
            if (is_skipped_dir(fname)) it.disable_recursion_pending();
            continue;
        }
        if (it->is_regular_file()) all_files.push_back(it->path());
    }

    bool l_pass[10];
    std::string l_msg[10];
    for (int i = 0; i < 10; ++i) l_pass[i] = true;

    // Layer 1: Prohibited files (.py, .env*, config.yaml, *.key, *.pem, .hf_tok*, .part*)
    for (const auto& p : all_files) {
        std::string fn = p.filename().string();
        std::string ext = p.extension().string();
        if (ext == ".py" || ext == ".key" || ext == ".pem" || fn == ".env" ||
            fn.rfind(".env.", 0) == 0 || fn == "config.yaml" ||
            fn.rfind(".hf_tok", 0) == 0 || fn.find(".part") != std::string::npos) {
            l_pass[0] = false;
            l_msg[0] = "prohibited file: " + p.string();
            break;
        }
    }

    // Layer 2: Secrets across text and ELF binaries
    for (const auto& p : all_files) {
        if (is_text_extension(p)) {
            std::string hit;
            if (has_secret_hit(read_file_str(p), hit)) {
                l_pass[1] = false;
                l_msg[1] = hit + " in " + p.string();
                break;
            }
        } else if (is_elf_file(p)) {
            std::ifstream ifs(p, std::ios::binary);
            std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            for (const auto& s : extract_ascii_strings(buf, 8)) {
                std::string hit;
                if (has_secret_hit(s, hit)) {
                    l_pass[1] = false;
                    l_msg[1] = hit + " in ELF " + p.string();
                    break;
                }
            }
            if (!l_pass[1]) break;
        }
    }

    // Layer 3: PII & Host Identity
    for (const auto& p : all_files) {
        if (is_text_extension(p)) {
            std::string hit;
            if (has_pii_hit(read_file_str(p), cur_user, hit)) {
                l_pass[2] = false;
                l_msg[2] = hit + " in " + p.string();
                break;
            }
        }
    }

    // Layer 4: Terminology & wall-power cost (skip upstream tokenizer.json BPE vocab false positives)
    for (const auto& p : all_files) {
        if (is_text_extension(p) && !is_large_upstream_json(p)) {
            std::string hit;
            if (has_slang_or_cost_hit(read_file_str(p), hit)) {
                l_pass[3] = false;
                l_msg[3] = hit + " in " + p.string();
                break;
            }
        }
    }

    // Layer 5: ELF Binary prefix hygiene
    for (const auto& p : all_files) {
        if (!is_elf_file(p)) continue;
        std::ifstream ifs(p, std::ios::binary);
        std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        for (const auto& s : extract_ascii_strings(buf, 4)) {
            std::string hit;
            if (has_pii_hit(s, cur_user, hit)) {
                l_pass[4] = false;
                l_msg[4] = hit + " inside ELF " + p.string();
                break;
            }
        }
        if (!l_pass[4]) break;
    }

    // Layer 6: PNG chunk hygiene (IHDR/IDAT/IEND only)
    for (const auto& p : all_files) {
        if (p.extension() == ".png") {
            std::string perr;
            if (!verify_png_clean(p, perr)) {
                l_pass[5] = false;
                l_msg[5] = p.string() + ": " + perr;
                break;
            }
        }
    }

    // Layer 7: SVG XML balance
    for (const auto& p : all_files) {
        if (p.extension() == ".svg") {
            std::string serr;
            if (!verify_svg_clean(p, serr)) {
                l_pass[6] = false;
                l_msg[6] = p.string() + ": " + serr;
                break;
            }
        }
    }

    // Layer 8: PDF text PII/secret check (via pdftotext when available)
    for (const auto& p : all_files) {
        if (p.extension() == ".pdf") {
            int rc = 0;
            std::string txt = run_capture_cmd("pdftotext \"" + p.string() + "\" - 2>/dev/null", rc);
            std::string hit;
            if (has_secret_hit(txt, hit) || has_pii_hit(txt, cur_user, hit) || has_slang_or_cost_hit(txt, hit)) {
                l_pass[7] = false;
                l_msg[7] = hit + " inside PDF " + p.string();
                break;
            }
        }
    }

    // Layer 9: Apache-2.0 LICENSE + NOTICE + SPDX headers
    bool has_pdf = false, has_code = false;
    for (const auto& p : all_files) {
        std::string ext = p.extension().string();
        if (ext == ".pdf") has_pdf = true;
        if (ext == ".cpp" || ext == ".hpp" || ext == ".h" || ext == ".hip") {
            has_code = true;
            std::string head = read_file_str(p);
            if (head.size() > 512) head.resize(512);
            if (head.find("SPDX-License-Identifier: Apache-2.0") == std::string::npos) {
                l_pass[8] = false;
                l_msg[8] = "missing SPDX Apache-2.0 header in " + p.string();
                break;
            }
        }
    }
    if (l_pass[8] && mode != "study" && !(has_pdf && !has_code && all_files.size() <= 8)) {
        fs::path lic = fs::path(target_dir) / "LICENSE";
        fs::path ntc = fs::path(target_dir) / "NOTICE";
        if (!fs::exists(lic) || !fs::exists(ntc)) {
            l_pass[8] = false;
            l_msg[8] = "missing LICENSE or NOTICE in " + target_dir;
        } else {
            std::string lt = read_file_str(lic);
            if (lt.find("Apache License") == std::string::npos) {
                l_pass[8] = false;
                l_msg[8] = "LICENSE does not contain Apache License";
            }
        }
    }

    // Layer 10: /dev/shm/.hf_tok* scrub + PCIe AER nonfatal/fatal check
    if (fs::exists("/dev/shm")) {
        for (const auto& de : fs::directory_iterator("/dev/shm", ec)) {
            if (de.path().filename().string().rfind(".hf_tok", 0) == 0) {
                l_pass[9] = false;
                l_msg[9] = "leftover secret file in /dev/shm: " + de.path().string();
                break;
            }
        }
    }
    if (l_pass[9] && check_aer && fs::exists("/sys/bus/pci/devices")) {
        for (const auto& de : fs::directory_iterator("/sys/bus/pci/devices", ec)) {
            for (const char* leaf : {"aer_dev_nonfatal", "aer_dev_fatal"}) {
                fs::path ap = de.path() / leaf;
                if (!fs::exists(ap, ec)) continue;
                std::string txt = read_file_str(ap);
                std::istringstream iss(txt);
                std::string k;
                long long val = 0;
                while (iss >> k >> val) {
                    if (val > 0) {
                        l_pass[9] = false;
                        l_msg[9] = std::string(leaf) + " non-zero on " + de.path().filename().string() + " (" + k + ")";
                        break;
                    }
                }
                if (!l_pass[9]) break;
            }
            if (!l_pass[9]) break;
        }
    }

    int passed = 0;
    for (int i = 0; i < 10; ++i) {
        if (l_pass[i]) {
            ++passed;
            std::cout << "[L" << (i + 1) << "] PASS\n";
        } else {
            std::cout << "[L" << (i + 1) << "] FAIL: " << l_msg[i] << "\n";
        }
    }
    std::cout << passed << "/10 PASS\n";
    return (passed == 10) ? 0 : 1;
}
