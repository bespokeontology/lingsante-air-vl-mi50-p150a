// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure-C++17 Streaming & Multi-Shard Unsplit Safetensors Writer + SHA-256 Digest
// for LingSante-3.1-air-VL. Zero Python anywhere. Writes standard HuggingFace Safetensors v1
// with 64-byte aligned tensor payloads for zero-copy mmap loading.

#include "ls_json.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace lingsante {

struct SafetensorsOutEntry {
    std::string name;
    std::string dtype;              // "BF16", "F32", "F16", "U8", "U16", "U32", "U64", "I32", "I64"
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

class LsSafetensorsWriter {
public:
    void add_tensor(std::string name, std::string dtype, std::vector<int64_t> shape,
                    const void* bytes, size_t nbytes) {
        SafetensorsOutEntry e;
        e.name = std::move(name);
        e.dtype = std::move(dtype);
        e.shape = std::move(shape);
        e.data.resize(nbytes);
        if (nbytes > 0) std::memcpy(e.data.data(), bytes, nbytes);
        aligned_payload_bytes_ += (uint64_t(nbytes) + 63ULL) & ~63ULL;
        raw_payload_bytes_ += uint64_t(nbytes);
        entries_.push_back(std::move(e));
    }

    void add_f32(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& v) {
        add_tensor(name, "F32", shape, v.data(), v.size() * sizeof(float));
    }

    void add_bf16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint16_t>& v) {
        add_tensor(name, "BF16", shape, v.data(), v.size() * sizeof(uint16_t));
    }

    void add_f16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint16_t>& v) {
        add_tensor(name, "F16", shape, v.data(), v.size() * sizeof(uint16_t));
    }

    void add_u16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint16_t>& v) {
        add_tensor(name, "U16", shape, v.data(), v.size() * sizeof(uint16_t));
    }

    void add_u32(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint32_t>& v) {
        add_tensor(name, "U32", shape, v.data(), v.size() * sizeof(uint32_t));
    }

    void add_u64(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint64_t>& v) {
        add_tensor(name, "U64", shape, v.data(), v.size() * sizeof(uint64_t));
    }

    void add_u8(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint8_t>& v) {
        add_tensor(name, "U8", shape, v.data(), v.size());
    }

    void clear() noexcept {
        entries_.clear();
        aligned_payload_bytes_ = 0;
        raw_payload_bytes_ = 0;
    }

    size_t count() const noexcept { return entries_.size(); }
    uint64_t payload_bytes() const noexcept { return aligned_payload_bytes_; }
    uint64_t raw_bytes() const noexcept { return raw_payload_bytes_; }
    const std::vector<SafetensorsOutEntry>& entries() const noexcept { return entries_; }

    void write_atomic(const std::string& out_path) const {
        JsonValue hdr = JsonValue::make_object();
        uint64_t offset = 0;
        for (const auto& e : entries_) {
            JsonValue meta = JsonValue::make_object();
            meta.set("dtype", JsonValue::make_string(e.dtype));
            JsonValue sh = JsonValue::make_array();
            for (int64_t d : e.shape) sh.arr_val.push_back(JsonValue::make_int(d));
            meta.set("shape", std::move(sh));
            JsonValue offs = JsonValue::make_array();
            const uint64_t start = offset;
            const uint64_t end = start + uint64_t(e.data.size());
            offs.arr_val.push_back(JsonValue::make_int(int64_t(start)));
            offs.arr_val.push_back(JsonValue::make_int(int64_t(end)));
            meta.set("data_offsets", std::move(offs));
            hdr.set(e.name, std::move(meta));
            offset = (end + 63ULL) & ~63ULL;
        }
        std::string hdr_json = hdr.dumps_compact();
        while ((8ULL + hdr_json.size()) % 64ULL != 0ULL) hdr_json.push_back(' ');
        const uint64_t hdr_len = uint64_t(hdr_json.size());

        const std::string tmp_path = out_path + ".tmp";
        const int fd = ::open(tmp_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (fd < 0) throw std::runtime_error("Cannot create safetensors file: " + tmp_path);

        auto write_all = [&](const void* p, size_t n) {
            const uint8_t* bp = static_cast<const uint8_t*>(p);
            size_t done = 0;
            while (done < n) {
                const ssize_t w = ::write(fd, bp + done, n - done);
                if (w <= 0) {
                    ::close(fd);
                    ::unlink(tmp_path.c_str());
                    throw std::runtime_error("Short write to safetensors file: " + tmp_path);
                }
                done += size_t(w);
            }
        };

        write_all(&hdr_len, sizeof(hdr_len));
        write_all(hdr_json.data(), hdr_json.size());

        const uint8_t zeros[64]{};
        uint64_t cur = 0;
        for (const auto& e : entries_) {
            write_all(e.data.data(), e.data.size());
            cur += uint64_t(e.data.size());
            const uint64_t aligned = (cur + 63ULL) & ~63ULL;
            if (aligned > cur) {
                write_all(zeros, size_t(aligned - cur));
                cur = aligned;
            }
        }
        (void)::fdatasync(fd);
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
        if (::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            throw std::runtime_error("Atomic rename failed: " + out_path);
        }
    }

private:
    std::vector<SafetensorsOutEntry> entries_;
    uint64_t aligned_payload_bytes_ = 0;
    uint64_t raw_payload_bytes_ = 0;
};

class LsShardedSafetensorsExporter {
public:
    static constexpr uint64_t kDefaultMaxShardBytes = 4500ULL * 1024ULL * 1024ULL; // <= 4.5 GiB unsplit shard

    explicit LsShardedSafetensorsExporter(std::string out_dir, uint64_t max_shard_bytes = kDefaultMaxShardBytes)
        : out_dir_(std::move(out_dir)), max_shard_bytes_(max_shard_bytes) {
        std::filesystem::create_directories(out_dir_);
    }

    void add_tensor(std::string name, std::string dtype, std::vector<int64_t> shape,
                    const void* bytes, size_t nbytes) {
        const uint64_t aligned = (uint64_t(nbytes) + 63ULL) & ~63ULL;
        if (writer_.count() > 0 && (writer_.payload_bytes() + aligned > max_shard_bytes_)) {
            flush_current_shard();
        }
        pending_names_.push_back(name);
        writer_.add_tensor(std::move(name), std::move(dtype), std::move(shape), bytes, nbytes);
        total_raw_bytes_ += uint64_t(nbytes);
    }

    std::vector<std::string> finalize(bool always_indexed = true) {
        if (writer_.count() > 0) flush_current_shard();

        const size_t n_shards = staged_files_.size();
        std::vector<std::string> final_names;
        final_names.reserve(n_shards);

        if (n_shards == 1 && !always_indexed) {
            const std::string fn = "model.safetensors";
            const std::string dst = out_dir_ + "/" + fn;
            if (::rename(staged_files_[0].c_str(), dst.c_str()) != 0) {
                throw std::runtime_error("LsShardedSafetensorsExporter: rename failed for " + dst);
            }
            final_names.push_back(fn);
            return final_names;
        }

        char buf[64];
        for (size_t i = 0; i < n_shards; ++i) {
            std::snprintf(buf, sizeof(buf), "model-%05zu-of-%05zu.safetensors", i + 1, n_shards);
            const std::string fn(buf);
            const std::string dst = out_dir_ + "/" + fn;
            if (::rename(staged_files_[i].c_str(), dst.c_str()) != 0) {
                throw std::runtime_error("LsShardedSafetensorsExporter: rename failed for " + dst);
            }
            final_names.push_back(fn);
        }

        JsonValue root = JsonValue::make_object();
        JsonValue meta = JsonValue::make_object();
        meta.set("total_size", JsonValue::make_int(int64_t(total_raw_bytes_)));
        meta.set("format", JsonValue::make_string("wht128_hlut4_soa"));
        root.set("metadata", std::move(meta));

        JsonValue wmap = JsonValue::make_object();
        for (const auto& kv : tensor_to_shard_idx_) {
            wmap.set(kv.first, JsonValue::make_string(final_names[kv.second]));
        }
        root.set("weight_map", std::move(wmap));

        const std::string idx_path = out_dir_ + "/model.safetensors.index.json";
        const std::string tmp_idx = idx_path + ".tmp";
        {
            std::ofstream ofs(tmp_idx, std::ios::binary | std::ios::trunc);
            if (!ofs) throw std::runtime_error("Cannot create " + tmp_idx);
            const std::string s = root.dumps_compact() + "\n";
            ofs.write(s.data(), std::streamsize(s.size()));
            if (!ofs) throw std::runtime_error("Write failed for " + tmp_idx);
        }
        if (::rename(tmp_idx.c_str(), idx_path.c_str()) != 0) {
            throw std::runtime_error("Rename failed for " + idx_path);
        }
        staged_files_.clear();
        return final_names;
    }

    uint64_t total_raw_bytes() const noexcept { return total_raw_bytes_; }
    size_t num_tensors() const noexcept { return tensor_to_shard_idx_.size() + pending_names_.size(); }

private:
    void flush_current_shard() {
        const size_t idx = staged_files_.size();
        char buf[64];
        std::snprintf(buf, sizeof(buf), ".shard_tmp_%05zu.safetensors", idx);
        const std::string tmp_file = out_dir_ + "/" + buf;
        writer_.write_atomic(tmp_file);
        staged_files_.push_back(tmp_file);
        for (const auto& nm : pending_names_) {
            tensor_to_shard_idx_.emplace_back(nm, idx);
        }
        pending_names_.clear();
        writer_.clear();
    }

    std::string out_dir_;
    uint64_t max_shard_bytes_;
    LsSafetensorsWriter writer_;
    std::vector<std::string> pending_names_;
    std::vector<std::string> staged_files_;
    std::vector<std::pair<std::string, size_t>> tensor_to_shard_idx_;
    uint64_t total_raw_bytes_ = 0;
};

// Pure-C++17 streaming SHA-256 hex digest (zero external dependencies)
inline std::string sha256_file_hex(const std::string& path) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    auto rotr = [](uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); };
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    uint8_t blk[64]{};
    size_t blk_len = 0;
    uint64_t total_bits = 0;

    auto compress = [&](const uint8_t* p) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(p[i * 4]) << 24) | (uint32_t(p[i * 4 + 1]) << 16) |
                   (uint32_t(p[i * 4 + 2]) << 8) | uint32_t(p[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    };

    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("sha256_file_hex: cannot open " + path);
    std::vector<uint8_t> io(1u << 20);
    for (;;) {
        const ssize_t n = ::read(fd, io.data(), io.size());
        if (n < 0) { ::close(fd); throw std::runtime_error("sha256_file_hex: read error on " + path); }
        if (n == 0) break;
        total_bits += uint64_t(n) * 8ULL;
        size_t off = 0;
        if (blk_len > 0) {
            const size_t need = 64u - blk_len;
            const size_t take = std::min(need, size_t(n));
            std::memcpy(blk + blk_len, io.data(), take);
            blk_len += take;
            off += take;
            if (blk_len == 64u) { compress(blk); blk_len = 0; }
        }
        while (off + 64u <= size_t(n)) {
            compress(io.data() + off);
            off += 64u;
        }
        if (off < size_t(n)) {
            blk_len = size_t(n) - off;
            std::memcpy(blk, io.data() + off, blk_len);
        }
    }
    ::close(fd);

    blk[blk_len++] = 0x80;
    if (blk_len > 56u) {
        std::memset(blk + blk_len, 0, 64u - blk_len);
        compress(blk);
        blk_len = 0;
    }
    std::memset(blk + blk_len, 0, 56u - blk_len);
    for (int i = 0; i < 8; ++i) {
        blk[56 + i] = uint8_t((total_bits >> ((7 - i) * 8)) & 0xFFu);
    }
    compress(blk);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int b = 0; b < 8; ++b) {
            out[size_t(i * 8 + b)] = kHex[(h[i] >> ((7 - b) * 4)) & 0xFu];
        }
    }
    return out;
}

} // namespace lingsante
