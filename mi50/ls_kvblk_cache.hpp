// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ls_config.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace lingsante {

inline uint32_t crc32c_compute(const void* data, size_t len, uint32_t seed = 0) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t crc = ~seed;
    for (size_t i = 0; i < len; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return ~crc;
}

#pragma pack(push, 1)
struct KvBlkHeader {
    char     magic[8];          // "LSKVBLK1"
    uint32_t version;           // 1
    uint32_t flags;
    uint32_t seq_len;
    uint32_t num_mla_layers;    // 7
    uint32_t num_kda_layers;    // 35
    uint32_t mla_kv_dim;        // 576
    uint32_t kda_heads;         // 32
    uint32_t kda_head_dim;      // 128
    uint32_t kda_conv_dim;      // 4096
    uint32_t kda_conv_k;        // 4
    uint32_t rope_pos_t;
    uint32_t rope_pos_h;
    uint32_t rope_pos_w;
    uint64_t prefix_hash;
    uint64_t payload_bytes;
    uint32_t payload_crc32c;
    uint32_t header_crc32c;
};
#pragma pack(pop)

struct HybridKvSnapshot {
    uint32_t seq_len = 0;
    uint32_t rope_pos_t = 0;
    uint32_t rope_pos_h = 0;
    uint32_t rope_pos_w = 0;
    uint64_t prefix_hash = 0;
    std::vector<int32_t> tokens;

    // 7 MLA layers: each [seq_len * 576] uint16_t FP16
    std::vector<std::vector<uint16_t>> mla_kv_f16;

    // 35 KDA layers:
    //   state: [32 * 128 * 128] float FP32
    //   conv_{q,k,v}: [4096 * 4] uint16_t BF16
    std::vector<std::vector<float>>    kda_state_f32;
    std::vector<std::vector<uint16_t>> kda_conv_q_bf16;
    std::vector<std::vector<uint16_t>> kda_conv_k_bf16;
    std::vector<std::vector<uint16_t>> kda_conv_v_bf16;

    void allocate_for_model(uint32_t target_seq_len) {
        seq_len = target_seq_len;
        mla_kv_f16.assign(kNumMlaLayers, std::vector<uint16_t>(size_t(target_seq_len) * size_t(kMlaKvLatentDim), 0));
        kda_state_f32.assign(kNumKdaLayers, std::vector<float>(size_t(kKdaHeads) * size_t(kKdaHeadDim) * size_t(kKdaHeadDim), 0.0f));
        kda_conv_q_bf16.assign(kNumKdaLayers, std::vector<uint16_t>(size_t(kKdaProjDim) * size_t(kKdaConvKernel), 0));
        kda_conv_k_bf16.assign(kNumKdaLayers, std::vector<uint16_t>(size_t(kKdaProjDim) * size_t(kKdaConvKernel), 0));
        kda_conv_v_bf16.assign(kNumKdaLayers, std::vector<uint16_t>(size_t(kKdaProjDim) * size_t(kKdaConvKernel), 0));
    }
};

inline uint64_t hash_tokens_fnv1a(const std::vector<int32_t>& toks) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t t : toks) {
        uint32_t u = static_cast<uint32_t>(t);
        for (int b = 0; b < 4; ++b) {
            h ^= (u >> (b * 8)) & 0xFFu;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

inline bool save_kvblk_file(const std::string& path, const HybridKvSnapshot& snap, std::string& err) {
    if (snap.mla_kv_f16.size() != kNumMlaLayers || snap.kda_state_f32.size() != kNumKdaLayers ||
        snap.kda_conv_q_bf16.size() != kNumKdaLayers || snap.kda_conv_k_bf16.size() != kNumKdaLayers ||
        snap.kda_conv_v_bf16.size() != kNumKdaLayers) {
        err = "HybridKvSnapshot dimensions do not match 7 MLA + 35 KDA layers";
        return false;
    }

    std::vector<uint8_t> payload;
    auto append_bytes = [&](const void* ptr, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(ptr);
        payload.insert(payload.end(), p, p + n);
    };

    uint32_t tok_cnt = uint32_t(snap.tokens.size());
    append_bytes(&tok_cnt, sizeof(tok_cnt));
    if (tok_cnt > 0) append_bytes(snap.tokens.data(), size_t(tok_cnt) * sizeof(int32_t));

    for (size_t i = 0; i < kNumMlaLayers; ++i) {
        size_t need = size_t(snap.seq_len) * size_t(kMlaKvLatentDim);
        if (snap.mla_kv_f16[i].size() < need) {
            err = "MLA KV layer truncated during save";
            return false;
        }
        if (need > 0) append_bytes(snap.mla_kv_f16[i].data(), need * sizeof(uint16_t));
    }
    for (size_t i = 0; i < kNumKdaLayers; ++i) {
        size_t s_need = size_t(kKdaHeads) * size_t(kKdaHeadDim) * size_t(kKdaHeadDim);
        size_t c_need = size_t(kKdaProjDim) * size_t(kKdaConvKernel);
        if (snap.kda_state_f32[i].size() != s_need || snap.kda_conv_q_bf16[i].size() != c_need ||
            snap.kda_conv_k_bf16[i].size() != c_need || snap.kda_conv_v_bf16[i].size() != c_need) {
            err = "KDA state size mismatch during save";
            return false;
        }
        append_bytes(snap.kda_state_f32[i].data(), s_need * sizeof(float));
        append_bytes(snap.kda_conv_q_bf16[i].data(), c_need * sizeof(uint16_t));
        append_bytes(snap.kda_conv_k_bf16[i].data(), c_need * sizeof(uint16_t));
        append_bytes(snap.kda_conv_v_bf16[i].data(), c_need * sizeof(uint16_t));
    }

    KvBlkHeader hdr{};
    std::memcpy(hdr.magic, "LSKVBLK1", 8);
    hdr.version        = 1;
    hdr.flags          = 0;
    hdr.seq_len        = snap.seq_len;
    hdr.num_mla_layers = kNumMlaLayers;
    hdr.num_kda_layers = kNumKdaLayers;
    hdr.mla_kv_dim     = kMlaKvLatentDim;
    hdr.kda_heads      = kKdaHeads;
    hdr.kda_head_dim   = kKdaHeadDim;
    hdr.kda_conv_dim   = kKdaProjDim;
    hdr.kda_conv_k     = kKdaConvKernel;
    hdr.rope_pos_t     = snap.rope_pos_t;
    hdr.rope_pos_h     = snap.rope_pos_h;
    hdr.rope_pos_w     = snap.rope_pos_w;
    hdr.prefix_hash    = snap.prefix_hash;
    hdr.payload_bytes  = payload.size();
    hdr.payload_crc32c = crc32c_compute(payload.data(), payload.size());
    hdr.header_crc32c  = 0;
    hdr.header_crc32c  = crc32c_compute(&hdr, sizeof(hdr) - sizeof(uint32_t));

    std::error_code ec;
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        err = "Failed opening kvblk for write: " + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!payload.empty()) ofs.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
    ofs.flush();
    if (!ofs) {
        err = "Failed writing kvblk payload: " + path;
        return false;
    }
    return true;
}

inline bool load_kvblk_file(const std::string& path, HybridKvSnapshot& snap, std::string& err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        err = "Cannot open kvblk file: " + path;
        return false;
    }
    std::streamsize total = ifs.tellg();
    if (total < std::streamsize(sizeof(KvBlkHeader))) {
        err = "kvblk file smaller than header";
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    KvBlkHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        err = "Failed reading kvblk header";
        return false;
    }
    if (std::memcmp(hdr.magic, "LSKVBLK1", 8) != 0 || hdr.version != 1) {
        err = "Invalid kvblk magic or version";
        return false;
    }
    uint32_t expect_hcrc = crc32c_compute(&hdr, sizeof(hdr) - sizeof(uint32_t));
    if (expect_hcrc != hdr.header_crc32c) {
        err = "kvblk header CRC32C mismatch";
        return false;
    }
    if (hdr.num_mla_layers != kNumMlaLayers || hdr.num_kda_layers != kNumKdaLayers ||
        hdr.mla_kv_dim != kMlaKvLatentDim || hdr.kda_heads != kKdaHeads ||
        hdr.kda_head_dim != kKdaHeadDim || hdr.kda_conv_dim != kKdaProjDim || hdr.kda_conv_k != kKdaConvKernel) {
        err = "kvblk model geometry mismatch";
        return false;
    }
    if (uint64_t(total) != sizeof(hdr) + hdr.payload_bytes) {
        err = "kvblk file length mismatch";
        return false;
    }

    std::vector<uint8_t> payload(hdr.payload_bytes);
    if (hdr.payload_bytes > 0 && !ifs.read(reinterpret_cast<char*>(payload.data()), std::streamsize(hdr.payload_bytes))) {
        err = "Failed reading kvblk payload";
        return false;
    }
    uint32_t expect_pcrc = crc32c_compute(payload.data(), payload.size());
    if (expect_pcrc != hdr.payload_crc32c) {
        err = "kvblk payload CRC32C mismatch";
        return false;
    }

    size_t off = 0;
    auto read_bytes = [&](void* dst, size_t n) -> bool {
        if (off + n > payload.size()) return false;
        if (n > 0) std::memcpy(dst, payload.data() + off, n);
        off += n;
        return true;
    };

    uint32_t tok_cnt = 0;
    if (!read_bytes(&tok_cnt, sizeof(tok_cnt)) || tok_cnt > 1048576u) {
        err = "Invalid kvblk token count";
        return false;
    }
    snap.tokens.resize(tok_cnt);
    if (tok_cnt > 0 && !read_bytes(snap.tokens.data(), size_t(tok_cnt) * sizeof(int32_t))) {
        err = "Truncated kvblk token list";
        return false;
    }

    snap.seq_len     = hdr.seq_len;
    snap.rope_pos_t  = hdr.rope_pos_t;
    snap.rope_pos_h  = hdr.rope_pos_h;
    snap.rope_pos_w  = hdr.rope_pos_w;
    snap.prefix_hash = hdr.prefix_hash;
    snap.mla_kv_f16.resize(kNumMlaLayers);
    for (size_t i = 0; i < kNumMlaLayers; ++i) {
        size_t need = size_t(snap.seq_len) * size_t(kMlaKvLatentDim);
        snap.mla_kv_f16[i].resize(need);
        if (need > 0 && !read_bytes(snap.mla_kv_f16[i].data(), need * sizeof(uint16_t))) {
            err = "Truncated kvblk MLA cache";
            return false;
        }
    }
    snap.kda_state_f32.resize(kNumKdaLayers);
    snap.kda_conv_q_bf16.resize(kNumKdaLayers);
    snap.kda_conv_k_bf16.resize(kNumKdaLayers);
    snap.kda_conv_v_bf16.resize(kNumKdaLayers);
    const size_t s_need = size_t(kKdaHeads) * size_t(kKdaHeadDim) * size_t(kKdaHeadDim);
    const size_t c_need = size_t(kKdaProjDim) * size_t(kKdaConvKernel);
    for (size_t i = 0; i < kNumKdaLayers; ++i) {
        snap.kda_state_f32[i].resize(s_need);
        snap.kda_conv_q_bf16[i].resize(c_need);
        snap.kda_conv_k_bf16[i].resize(c_need);
        snap.kda_conv_v_bf16[i].resize(c_need);
        if (!read_bytes(snap.kda_state_f32[i].data(), s_need * sizeof(float)) ||
            !read_bytes(snap.kda_conv_q_bf16[i].data(), c_need * sizeof(uint16_t)) ||
            !read_bytes(snap.kda_conv_k_bf16[i].data(), c_need * sizeof(uint16_t)) ||
            !read_bytes(snap.kda_conv_v_bf16[i].data(), c_need * sizeof(uint16_t))) {
            err = "Truncated kvblk KDA state";
            return false;
        }
    }
    return true;
}

class KvBlkCacheManager {
public:
    void configure(const std::string& shm_dir, const std::string& nvme_dir) {
        shm_dir_ = shm_dir;
        nvme_dir_ = nvme_dir;
    }

    std::string key_path_shm(uint64_t prefix_hash) const {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "/%016llx.kvblk", static_cast<unsigned long long>(prefix_hash));
        return shm_dir_ + buf;
    }

    std::string key_path_nvme(uint64_t prefix_hash) const {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "/%016llx.kvblk", static_cast<unsigned long long>(prefix_hash));
        return nvme_dir_ + buf;
    }

    bool store_tiered(const HybridKvSnapshot& snap, std::string& err) const {
        if (!shm_dir_.empty()) {
            std::string e2;
            if (save_kvblk_file(key_path_shm(snap.prefix_hash), snap, e2)) return true;
        }
        if (!nvme_dir_.empty()) {
            return save_kvblk_file(key_path_nvme(snap.prefix_hash), snap, err);
        }
        err = "No kvblk tier configured";
        return false;
    }

    bool load_tiered(uint64_t prefix_hash, HybridKvSnapshot& snap, std::string& err) const {
        if (!shm_dir_.empty()) {
            std::string p = key_path_shm(prefix_hash);
            if (std::filesystem::exists(p) && load_kvblk_file(p, snap, err)) return true;
        }
        if (!nvme_dir_.empty()) {
            std::string p = key_path_nvme(prefix_hash);
            if (std::filesystem::exists(p)) return load_kvblk_file(p, snap, err);
        }
        err = "kvblk cache miss";
        return false;
    }

private:
    std::string shm_dir_ = "/dev/shm/lingsante_kvblk";
    std::string nvme_dir_ = "/tmp/lingsante_kvblk";
};

} // namespace lingsante
