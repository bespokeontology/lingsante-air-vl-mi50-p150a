// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure-C++17 Bounds-Checked Zero-Copy mmap Safetensors Loader (Single & Multi-Shard)
// for inclusionAI/LingSante-3.1-air-VL. Zero Python anywhere.

#include "ls_json.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace lingsante {

struct TensorView {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t offset_in_payload = 0;
    size_t nbytes = 0;
    int shard_idx = 0;

    int64_t numel() const noexcept {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
    const uint16_t* as_bf16() const {
        if (dtype != "BF16") throw std::runtime_error("Tensor " + name + " is not BF16 (" + dtype + ")");
        return reinterpret_cast<const uint16_t*>(data);
    }
    const uint16_t* as_f16() const {
        if (dtype != "F16") throw std::runtime_error("Tensor " + name + " is not F16 (" + dtype + ")");
        return reinterpret_cast<const uint16_t*>(data);
    }
    const float* as_f32() const {
        if (dtype != "F32") throw std::runtime_error("Tensor " + name + " is not F32 (" + dtype + ")");
        return reinterpret_cast<const float*>(data);
    }
    const int64_t* as_i64() const {
        if (dtype != "I64") throw std::runtime_error("Tensor " + name + " is not I64 (" + dtype + ")");
        return reinterpret_cast<const int64_t*>(data);
    }
    const uint8_t* as_u8() const {
        if (dtype != "U8") throw std::runtime_error("Tensor " + name + " is not U8 (" + dtype + ")");
        return data;
    }
    const uint16_t* as_u16() const {
        if (dtype != "U16") throw std::runtime_error("Tensor " + name + " is not U16 (" + dtype + ")");
        return reinterpret_cast<const uint16_t*>(data);
    }
    const uint32_t* as_u32() const {
        if (dtype != "U32") throw std::runtime_error("Tensor " + name + " is not U32 (" + dtype + ")");
        return reinterpret_cast<const uint32_t*>(data);
    }
    const uint64_t* as_u64() const {
        if (dtype != "U64") throw std::runtime_error("Tensor " + name + " is not U64 (" + dtype + ")");
        return reinterpret_cast<const uint64_t*>(data);
    }
};

class SafeTensorsFile {
public:
    SafeTensorsFile() = default;
    ~SafeTensorsFile() { close(); }
    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;

    void open(const std::string& path, int shard_idx = 0) {
        close();
        path_ = path;
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("SafeTensorsFile: failed to open " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 10) {
            close();
            throw std::runtime_error("SafeTensorsFile: invalid stat on " + path);
        }
        file_bytes_ = size_t(st.st_size);
        void* p = ::mmap(nullptr, file_bytes_, PROT_READ, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) {
            close();
            throw std::runtime_error("SafeTensorsFile: mmap failed on " + path);
        }
        base_ = static_cast<const uint8_t*>(p);
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base_, sizeof(hdr_len));
        if (hdr_len < 2u || hdr_len > 64ULL * 1024ULL * 1024ULL || hdr_len > file_bytes_ - 8u) {
            close();
            throw std::runtime_error("SafeTensorsFile: bad header length on " + path);
        }
        hdr_len_ = size_t(hdr_len);
        payload_off_ = 8u + hdr_len_;
        const JsonValue hdr = JsonParser::parse(reinterpret_cast<const char*>(base_ + 8u), hdr_len_);
        if (!hdr.is_object()) {
            close();
            throw std::runtime_error("SafeTensorsFile: header is not JSON object");
        }
        tensors_.reserve(hdr.obj_val.size());
        for (const auto& kv : hdr.obj_val) {
            if (kv.first == "__metadata__") continue;
            const JsonValue& info = kv.second;
            if (!info.is_object() || !info.has("dtype") || !info.has("shape") || !info.has("data_offsets")) {
                close();
                throw std::runtime_error("SafeTensorsFile: malformed tensor entry " + kv.first);
            }
            TensorView tv;
            tv.name = kv.first;
            tv.dtype = info.at("dtype").as_string();
            for (const auto& d : info.at("shape").arr_val) tv.shape.push_back(d.as_int());
            const auto& offs = info.at("data_offsets").arr_val;
            if (offs.size() != 2 || !offs[0].is_int() || !offs[1].is_int()) {
                close();
                throw std::runtime_error("SafeTensorsFile: bad data_offsets for " + kv.first);
            }
            const int64_t s0 = offs[0].as_int(-1);
            const int64_t s1 = offs[1].as_int(-1);
            if (s0 < 0 || s1 < s0 || uint64_t(s1) > file_bytes_ - payload_off_) {
                close();
                throw std::runtime_error("SafeTensorsFile: out-of-range offsets for " + kv.first);
            }
            tv.offset_in_payload = size_t(s0);
            tv.nbytes = size_t(s1 - s0);
            tv.data = base_ + payload_off_ + size_t(s0);
            tv.shard_idx = shard_idx;
            tensors_.emplace(tv.name, std::move(tv));
        }
    }

    void close() noexcept {
        tensors_.clear();
        if (base_ != nullptr) { ::munmap(const_cast<uint8_t*>(base_), file_bytes_); base_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        file_bytes_ = 0;
        hdr_len_ = 0;
        payload_off_ = 0;
    }

    bool has(const std::string& name) const noexcept { return tensors_.find(name) != tensors_.end(); }
    const TensorView& at(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("SafeTensorsFile: missing tensor " + name);
        return it->second;
    }
    const uint8_t* tensor_bytes(const std::string& name) const { return at(name).data; }
    const std::unordered_map<std::string, TensorView>& all() const noexcept { return tensors_; }
    size_t num_tensors() const noexcept { return tensors_.size(); }
    size_t file_bytes() const noexcept { return file_bytes_; }
    size_t hdr_len() const noexcept { return hdr_len_; }
    const std::string& path() const noexcept { return path_; }

private:
    std::string path_;
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t file_bytes_ = 0;
    size_t hdr_len_ = 0;
    size_t payload_off_ = 0;
    std::unordered_map<std::string, TensorView> tensors_;
};

class SafeTensorsShards {
public:
    SafeTensorsShards() = default;
    ~SafeTensorsShards() { close(); }
    SafeTensorsShards(const SafeTensorsShards&) = delete;
    SafeTensorsShards& operator=(const SafeTensorsShards&) = delete;

    void open_dir(const std::string& dir) {
        close();
        dir_ = dir;
        const std::string idx_path = dir + "/model.safetensors.index.json";
        struct stat st{};
        if (::stat(idx_path.c_str(), &st) == 0) {
            const JsonValue idx = JsonParser::parse_file(idx_path);
            const auto& wm = idx.at("weight_map").obj_val;
            std::vector<std::string> shard_names;
            for (const auto& kv : wm) {
                const std::string& fn = kv.second.as_string();
                if (std::find(shard_names.begin(), shard_names.end(), fn) == shard_names.end()) {
                    shard_names.push_back(fn);
                }
            }
            std::sort(shard_names.begin(), shard_names.end());
            for (size_t i = 0; i < shard_names.size(); ++i) {
                auto sf = std::make_unique<SafeTensorsFile>();
                sf->open(dir + "/" + shard_names[i], int(i));
                for (const auto& kv : sf->all()) {
                    index_.emplace(kv.first, &kv.second);
                }
                total_bytes_ += sf->file_bytes();
                shards_.push_back(std::move(sf));
            }
        } else {
            const std::string spine_path = dir + "/model_spine_bf16.safetensors";
            const std::string single_path = dir + "/model.safetensors";
            if (::stat(spine_path.c_str(), &st) == 0) {
                auto sf = std::make_unique<SafeTensorsFile>();
                sf->open(spine_path, 0);
                for (const auto& kv : sf->all()) index_.emplace(kv.first, &kv.second);
                total_bytes_ = sf->file_bytes();
                shards_.push_back(std::move(sf));
            } else if (::stat(single_path.c_str(), &st) == 0) {
                auto sf = std::make_unique<SafeTensorsFile>();
                sf->open(single_path, 0);
                for (const auto& kv : sf->all()) index_.emplace(kv.first, &kv.second);
                total_bytes_ = sf->file_bytes();
                shards_.push_back(std::move(sf));
            } else {
                std::vector<std::string> files;
                std::error_code ec;
                for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
                    if (!de.is_regular_file()) continue;
                    const std::string fn = de.path().filename().string();
                    if (de.path().extension() == ".safetensors" && fn.find(".part") == std::string::npos) {
                        files.push_back(de.path().string());
                    }
                }
                std::sort(files.begin(), files.end());
                if (files.empty()) {
                    throw std::runtime_error("SafeTensorsShards: no .safetensors files found in " + dir);
                }
                for (size_t i = 0; i < files.size(); ++i) {
                    auto sf = std::make_unique<SafeTensorsFile>();
                    sf->open(files[i], int(i));
                    for (const auto& kv : sf->all()) index_.emplace(kv.first, &kv.second);
                    total_bytes_ += sf->file_bytes();
                    shards_.push_back(std::move(sf));
                }
            }
        }
    }

    void close() noexcept {
        index_.clear();
        shards_.clear();
        total_bytes_ = 0;
    }

    bool has(const std::string& name) const noexcept { return index_.find(name) != index_.end(); }
    const TensorView& at(const std::string& name) const {
        auto it = index_.find(name);
        if (it == index_.end()) throw std::runtime_error("SafeTensorsShards: missing tensor " + name);
        return *(it->second);
    }
    const uint8_t* tensor_bytes(const std::string& name) const { return at(name).data; }
    const std::unordered_map<std::string, const TensorView*>& all() const noexcept { return index_; }
    size_t num_tensors() const noexcept { return index_.size(); }
    size_t num_shards() const noexcept { return shards_.size(); }
    size_t total_bytes() const noexcept { return total_bytes_; }
    const std::string& dir() const noexcept { return dir_; }

private:
    std::string dir_;
    std::vector<std::unique_ptr<SafeTensorsFile>> shards_;
    std::unordered_map<std::string, const TensorView*> index_;
    size_t total_bytes_ = 0;
};

} // namespace lingsante
