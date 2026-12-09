// SPDX-License-Identifier: Apache-2.0
#include "ls_json.hpp"

#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::string in_path, out_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            std::cout << "Usage: " << argv[0] << " [--in <in.jsonl>] [--out <out.md>] | <in.jsonl> <out.md>\n";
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
        std::cerr << "Error: input JSONL and output Markdown paths are required\n";
        return 2;
    }

    std::ifstream ifs(in_path);
    if (!ifs) {
        std::cerr << "Cannot open input: " << in_path << "\n";
        return 1;
    }
    std::ofstream ofs(out_path, std::ios::trunc);
    if (!ofs) {
        std::cerr << "Cannot open output: " << out_path << "\n";
        return 1;
    }

    ofs << "# LingSante-3.1-air-VL Session Replay\n\n";
    std::string line;
    int turn = 0;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        lingsante::JsonValue obj;
        try {
            obj = lingsante::parse_json(line);
        } catch (...) {
            continue;
        }
        if (!obj.is_object()) continue;

        auto emit_msg = [&](const std::string& role, const std::string& reasoning, const std::string& content) {
            ++turn;
            ofs << "## Turn " << turn << " (" << (role.empty() ? "message" : role) << ")\n\n";
            if (!reasoning.empty()) {
                ofs << "### Reasoning\n\n" << reasoning << "\n\n";
            }
            if (!content.empty()) {
                ofs << content << "\n\n";
            }
        };

        if (obj.has("messages") && obj.get("messages").is_array()) {
            for (const auto& m : obj.get("messages").arr_val) {
                if (!m.is_object()) continue;
                std::string r = m.has("role") ? m.get("role").as_string() : "user";
                std::string rc = m.has("reasoning_content") ? m.get("reasoning_content").as_string() : "";
                std::string c = m.has("content") ? (m.get("content").is_string() ? m.get("content").as_string() : m.get("content").dumps_compact()) : "";
                emit_msg(r, rc, c);
            }
        } else {
            std::string r = obj.has("role") ? obj.get("role").as_string() : (obj.has("type") ? obj.get("type").as_string() : "turn");
            std::string rc = obj.has("reasoning_content") ? obj.get("reasoning_content").as_string() : "";
            std::string c = obj.has("content") ? obj.get("content").as_string()
                           : (obj.has("text") ? obj.get("text").as_string() : obj.dumps_compact());
            emit_msg(r, rc, c);
        }
    }
    return 0;
}
