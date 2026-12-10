// SPDX-License-Identifier: Apache-2.0
#include "ls_config.hpp"
#include "ls_json.hpp"
#include "ls_safetensors.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    std::string target = "/data/uveitis-triad-20261203/lingsante-air-vl/upstream";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            std::cout << "Usage: " << argv[0] << " [--model-dir <dir_or_shard> | <dir_or_shard>]\n";
            return 0;
        } else if (a == "--model-dir" && i + 1 < argc) {
            target = argv[++i];
        } else if (!a.empty() && a[0] != '-') {
            target = a;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    if (!fs::exists(target)) {
        std::cerr << "Model path does not exist: " << target << "\n";
        return 1;
    }

    const bool is_file = fs::is_regular_file(target);
    const std::string cfg_dir = is_file ? fs::path(target).parent_path().string() : target;

    lingsante::LsModelConfig cfg;
    std::string cfg_err;
    if (!lingsante::LsModelConfig::load_from_dir(cfg_dir, cfg, cfg_err)) {
        std::cerr << "Config parse failed: " << cfg_err << "\n";
        return 1;
    }

    std::vector<std::unique_ptr<lingsante::SafeTensorsFile>> opened_shards;
    int skipped_shards = 0;

    auto try_open_shard = [&](const std::string& path, int idx) {
        auto sf = std::make_unique<lingsante::SafeTensorsFile>();
        try {
            sf->open(path, idx);
            opened_shards.push_back(std::move(sf));
        } catch (const std::exception& e) {
            ++skipped_shards;
            std::cerr << "Skipping incomplete/unreadable shard " << path << ": " << e.what() << "\n";
        }
    };

    if (is_file) {
        try_open_shard(target, 0);
    } else {
        const fs::path idx_path = fs::path(target) / "model.safetensors.index.json";
        if (fs::exists(idx_path)) {
            try {
                const lingsante::JsonValue idx = lingsante::JsonParser::parse_file(idx_path.string());
                const auto& wm = idx.at("weight_map").obj_val;
                std::vector<std::string> shard_names;
                for (const auto& kv : wm) {
                    const std::string& fn = kv.second.as_string();
                    if (!fn.empty() && std::find(shard_names.begin(), shard_names.end(), fn) == shard_names.end()) {
                        shard_names.push_back(fn);
                    }
                }
                std::sort(shard_names.begin(), shard_names.end());
                for (size_t i = 0; i < shard_names.size(); ++i) {
                    const fs::path sp = fs::path(target) / shard_names[i];
                    if (!fs::exists(sp)) {
                        ++skipped_shards;
                        continue;
                    }
                    try_open_shard(sp.string(), int(i));
                }
            } catch (const std::exception& e) {
                std::cerr << "Index parse failed: " << e.what() << "\n";
                return 1;
            }
        } else {
            const fs::path spine_p = fs::path(target) / "model_spine_bf16.safetensors";
            const fs::path single_p = fs::path(target) / "model.safetensors";
            if (fs::exists(spine_p)) {
                try_open_shard(spine_p.string(), 0);
            } else if (fs::exists(single_p)) {
                try_open_shard(single_p.string(), 0);
            } else {
                std::vector<std::string> files;
                for (const auto& de : fs::directory_iterator(target)) {
                    if (!de.is_regular_file()) continue;
                    const std::string fn = de.path().filename().string();
                    if (de.path().extension() == ".safetensors" && fn.find(".part") == std::string::npos) {
                        files.push_back(de.path().string());
                    }
                }
                std::sort(files.begin(), files.end());
                for (size_t i = 0; i < files.size(); ++i) {
                    try_open_shard(files[i], int(i));
                }
            }
        }
    }

    if (opened_shards.empty()) {
        std::cerr << "Safetensors inspect failed: no complete .safetensors shards found in " << target << "\n";
        return 1;
    }

    size_t total_tensors = 0;
    int kda_hits = 0, kda_g_hits = 0, kda_lora_hits = 0;
    int mla_hits = 0, moe_hits = 0, vit_hits = 0, proj_hits = 0, lm_head_hits = 0;
    for (const auto& sf : opened_shards) {
        total_tensors += sf->num_tensors();
        for (const auto& kv : sf->all()) {
            const std::string& name = kv.first;
            if (name.find("f_proj.weight") != std::string::npos) ++kda_hits;
            if (name.find("g_proj.weight") != std::string::npos &&
                (name.find("q_conv1d") == std::string::npos)) {
                // Note: MLA layers also have attention.g_proj.weight [32, 2560]; distinguish KDA [4096, 2560]
                if (!kv.second.shape.empty() && kv.second.shape[0] == lingsante::kKdaProjDim) ++kda_g_hits;
            }
            if (name.find("f_a_proj") != std::string::npos) ++kda_lora_hits;
            if (name.find("kv_a_proj_with_mqa") != std::string::npos) ++mla_hits;
            if (name.find("mlp.experts.") != std::string::npos) ++moe_hits;
            if (name.find("model.visual.") != std::string::npos ||
                name.find("visual.") != std::string::npos ||
                name.find("vision_tower.") != std::string::npos) {
                ++vit_hits;
            }
            if (name.find("linear_proj.") != std::string::npos ||
                name.find("merger.linear_fc") != std::string::npos) {
                ++proj_hits;
            }
            if (name == "lm_head.weight" || name == "model.lm_head.weight") {
                ++lm_head_hits;
            }
        }
    }

    const int active_kda_hits = cfg.no_kda_lora ? kda_hits : kda_lora_hits;
    std::cout << "lingsante_inspect: OK\n"
              << "  model_dir : " << target << "\n"
              << "  shards    : " << opened_shards.size() << " (skipped " << skipped_shards << ")\n"
              << "  tensors   : " << total_tensors << "\n"
              << "  no_kda_lora : " << (cfg.no_kda_lora ? "true" : "false")
              << " (kda_lower_bound=" << cfg.kda_lower_bound
              << ", tie_word_embeddings=" << (cfg.tie_word_embeddings ? "true" : "false")
              << ", disable_merger_proj=" << (cfg.disable_merger_proj ? "true" : "false") << ")\n"
              << "  kda_hits  : " << active_kda_hits << " (f_proj=" << kda_hits
              << ", g_proj_4096=" << kda_g_hits
              << ", lora=" << kda_lora_hits
              << ", expected " << lingsante::kNumKdaLayers << ")\n"
              << "  mla_hits  : " << mla_hits << " (expected " << lingsante::kNumMlaLayers << ")\n"
              << "  moe_tens  : " << moe_hits << "\n"
              << "  vit_tens  : " << vit_hits << " (proj_tens=" << proj_hits << ")\n"
              << "  lm_head   : " << lm_head_hits << "\n";
    return 0;
}
