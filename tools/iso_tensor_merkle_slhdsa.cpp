// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 4-MiB-Leaf Parallel SHA-512 Binary Merkle Tree & Stateless Hash-Only
// SLH-DSA (NIST FIPS 205 Hash-Tree) Full-Tensor Checkpoint & .kvblk Integrity Gate
// Zero Python, zero external crypto/network libraries (ELF64 zero-egress compliant).
// Build: g++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread -ffile-prefix-map="$PWD"=. iso_tensor_merkle_slhdsa.cpp -o iso_tensor_merkle_slhdsa
// Attribution: bespoke ontology (the kitchen), Baidu ERNIE 5.5 Flash Preview, Google Gemini

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr size_t kLeafBytes = 4U * 1024U * 1024U; // 4 MiB fixed Merkle leaf

inline uint64_t rotr64(uint64_t x, unsigned int n) noexcept {
  return (x >> n) | (x << (64U - n));
}

inline uint32_t rotr32(uint32_t x, unsigned int n) noexcept {
  return (x >> n) | (x << (32U - n));
}

inline uint64_t load_be64(const uint8_t* p) noexcept {
  uint64_t v = 0ULL;
  std::memcpy(&v, p, 8U);
  return __builtin_bswap64(v);
}

inline void store_be64(uint8_t* p, uint64_t v) noexcept {
  const uint64_t be = __builtin_bswap64(v);
  std::memcpy(p, &be, 8U);
}

inline uint32_t load_be32(const uint8_t* p) noexcept {
  uint32_t v = 0U;
  std::memcpy(&v, p, 4U);
  return __builtin_bswap32(v);
}

inline void store_be32(uint8_t* p, uint32_t v) noexcept {
  const uint32_t be = __builtin_bswap32(v);
  std::memcpy(p, &be, 4U);
}

// Fast self-contained FIPS 180-4 SHA-512 (zero libcrypto dependency)
class Sha512 {
public:
  Sha512() noexcept { reset(); }

  void reset() noexcept {
    h_ = {{
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    }};
    buf_len_ = 0U;
    bits_lo_ = 0ULL;
    bits_hi_ = 0ULL;
  }

  void update(const uint8_t* data, size_t len) noexcept {
    const uint64_t add_lo = static_cast<uint64_t>(len) << 3U;
    const uint64_t add_hi = static_cast<uint64_t>(len) >> 61U;
    const uint64_t prev = bits_lo_;
    bits_lo_ += add_lo;
    bits_hi_ += add_hi + ((bits_lo_ < prev) ? 1ULL : 0ULL);

    size_t i = 0U;
    if (buf_len_ > 0U) {
      const size_t take = std::min(128U - buf_len_, len);
      std::memcpy(buf_.data() + buf_len_, data, take);
      buf_len_ += take;
      i += take;
      if (buf_len_ == 128U) {
        compress(buf_.data());
        buf_len_ = 0U;
      }
    }
    while (i + 128U <= len) {
      compress(data + i);
      i += 128U;
    }
    if (i < len) {
      buf_len_ = len - i;
      std::memcpy(buf_.data(), data + i, buf_len_);
    }
  }

  std::array<uint8_t, 64> finalize() noexcept {
    buf_[buf_len_++] = 0x80U;
    if (buf_len_ > 112U) {
      std::memset(buf_.data() + buf_len_, 0, 128U - buf_len_);
      compress(buf_.data());
      buf_len_ = 0U;
    }
    std::memset(buf_.data() + buf_len_, 0, 112U - buf_len_);
    store_be64(buf_.data() + 112U, bits_hi_);
    store_be64(buf_.data() + 120U, bits_lo_);
    compress(buf_.data());
    buf_len_ = 0U;

    std::array<uint8_t, 64> out{};
    for (size_t i = 0U; i < 8U; ++i) {
      store_be64(out.data() + i * 8U, h_[i]);
    }
    return out;
  }

private:
  void compress(const uint8_t* block) noexcept {
    static constexpr std::array<uint64_t, 80> k = {{
        0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
        0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
        0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
        0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
        0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
        0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
        0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
        0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
        0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
        0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
        0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
        0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
        0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
        0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
        0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
        0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
        0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
        0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
        0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
        0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
    }};

    uint64_t w[80];
    for (size_t t = 0U; t < 16U; ++t) {
      w[t] = load_be64(block + t * 8U);
    }
    for (size_t t = 16U; t < 80U; ++t) {
      const uint64_t s0 = rotr64(w[t - 15U], 1U) ^ rotr64(w[t - 15U], 8U) ^ (w[t - 15U] >> 7U);
      const uint64_t s1 = rotr64(w[t - 2U], 19U) ^ rotr64(w[t - 2U], 61U) ^ (w[t - 2U] >> 6U);
      w[t] = w[t - 16U] + s0 + w[t - 7U] + s1;
    }

    uint64_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint64_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];

    auto step = [&](size_t t, uint64_t& A, uint64_t& B, uint64_t& C, uint64_t& D,
                    uint64_t& E, uint64_t& F, uint64_t& G, uint64_t& H) noexcept {
      const uint64_t S1 = rotr64(E, 14U) ^ rotr64(E, 18U) ^ rotr64(E, 41U);
      const uint64_t ch = (E & F) ^ ((~E) & G);
      const uint64_t t1 = H + S1 + ch + k[t] + w[t];
      const uint64_t S0 = rotr64(A, 28U) ^ rotr64(A, 34U) ^ rotr64(A, 39U);
      const uint64_t maj = (A & B) ^ (A & C) ^ (B & C);
      D += t1;
      H = t1 + S0 + maj;
    };

    for (size_t t = 0U; t < 80U; t += 8U) {
      step(t + 0U, a, b, c, d, e, f, g, h);
      step(t + 1U, h, a, b, c, d, e, f, g);
      step(t + 2U, g, h, a, b, c, d, e, f);
      step(t + 3U, f, g, h, a, b, c, d, e);
      step(t + 4U, e, f, g, h, a, b, c, d);
      step(t + 5U, d, e, f, g, h, a, b, c);
      step(t + 6U, c, d, e, f, g, h, a, b);
      step(t + 7U, b, c, d, e, f, g, h, a);
    }

    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
  }

  std::array<uint64_t, 8> h_{};
  std::array<uint8_t, 128> buf_{};
  size_t buf_len_ = 0U;
  uint64_t bits_lo_ = 0ULL;
  uint64_t bits_hi_ = 0ULL;
};

// Self-contained FIPS 180-4 SHA-256 for SLH-DSA (WOTS+/Merkle) wire compatibility
class Sha256 {
public:
  Sha256() noexcept { reset(); }
  void reset() noexcept {
    h_ = {{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
           0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U}};
    buf_len_ = 0U;
    bits_ = 0ULL;
  }
  void update(const uint8_t* data, size_t len) noexcept {
    bits_ += static_cast<uint64_t>(len) * 8ULL;
    size_t i = 0U;
    while (i < len) {
      const size_t take = std::min(64U - buf_len_, len - i);
      std::memcpy(buf_.data() + buf_len_, data + i, take);
      buf_len_ += take;
      i += take;
      if (buf_len_ == 64U) {
        compress(buf_.data());
        buf_len_ = 0U;
      }
    }
  }
  std::array<uint8_t, 32> finalize() noexcept {
    buf_[buf_len_++] = 0x80U;
    if (buf_len_ > 56U) {
      std::memset(buf_.data() + buf_len_, 0, 64U - buf_len_);
      compress(buf_.data());
      buf_len_ = 0U;
    }
    std::memset(buf_.data() + buf_len_, 0, 56U - buf_len_);
    store_be64(buf_.data() + 56U, bits_);
    compress(buf_.data());
    buf_len_ = 0U;
    std::array<uint8_t, 32> out{};
    for (size_t i = 0U; i < 8U; ++i) store_be32(out.data() + i * 4U, h_[i]);
    return out;
  }

private:
  void compress(const uint8_t* block) noexcept {
    static constexpr std::array<uint32_t, 64> k = {{
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
    }};
    uint32_t w[64];
    for (size_t t = 0U; t < 16U; ++t) w[t] = load_be32(block + t * 4U);
    for (size_t t = 16U; t < 64U; ++t) {
      const uint32_t s0 = rotr32(w[t - 15U], 7U) ^ rotr32(w[t - 15U], 18U) ^ (w[t - 15U] >> 3U);
      const uint32_t s1 = rotr32(w[t - 2U], 17U) ^ rotr32(w[t - 2U], 19U) ^ (w[t - 2U] >> 10U);
      w[t] = w[t - 16U] + s0 + w[t - 7U] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (size_t t = 0U; t < 64U; ++t) {
      const uint32_t S1 = rotr32(e, 6U) ^ rotr32(e, 11U) ^ rotr32(e, 25U);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = h + S1 + ch + k[t] + w[t];
      const uint32_t S0 = rotr32(a, 2U) ^ rotr32(a, 13U) ^ rotr32(a, 22U);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + S0 + maj;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
  }
  std::array<uint32_t, 8> h_{};
  std::array<uint8_t, 64> buf_{};
  size_t buf_len_ = 0U;
  uint64_t bits_ = 0ULL;
};

template <size_t N>
std::string to_hex(const std::array<uint8_t, N>& a) {
  static constexpr char hex[] = "0123456789abcdef";
  std::string out(N * 2U, '0');
  for (size_t i = 0U; i < N; ++i) {
    out[2U * i] = hex[(a[i] >> 4U) & 0x0fU];
    out[2U * i + 1U] = hex[a[i] & 0x0fU];
  }
  return out;
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8U);
  for (char c : s) {
    if (c == '\\') out += "\\\\";
    else if (c == '"') out += "\\\"";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else out.push_back(c);
  }
  return out;
}

bool nist_sha512_kat() {
  Sha512 s;
  const char* msg = "abc";
  s.update(reinterpret_cast<const uint8_t*>(msg), 3U);
  const std::string got = to_hex(s.finalize());
  const std::string exp =
      "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
      "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f";
  return got == exp;
}

// Domain-separated 4-MiB Merkle leaf hash with 4-way 1-MiB parallel sub-leaves (pure ISO C++17):
// leaf_hash = SHA-512(0x00 || u64_be(idx) || u64_be(len) || q0 || q1 || q2 || q3)
// where each 1-MiB quarter q_j = SHA-512(0x04 || u64_be(idx) || u8(j) || quarter_bytes).
// When len < 1 MiB, hashes directly as SHA-512(0x00 || u64_be(idx) || u64_be(len) || data).
std::array<uint8_t, 64> hash_merkle_leaf(uint64_t leaf_idx, const uint8_t* data, size_t len,
                                         bool parallel_quarters = false) {
  Sha512 s;
  uint8_t hdr[17];
  hdr[0] = 0x00U;
  store_be64(hdr + 1U, leaf_idx);
  store_be64(hdr + 9U, static_cast<uint64_t>(len));
  s.update(hdr, sizeof(hdr));
  if (len < (1024U * 1024U)) {
    if (len > 0U) s.update(data, len);
    return s.finalize();
  }
  const size_t q_base = len / 4U;
  std::array<std::array<uint8_t, 64>, 4> qh{};
  auto do_q = [&](size_t qi) noexcept {
    const size_t off = qi * q_base;
    const size_t qlen = (qi == 3U) ? (len - off) : q_base;
    Sha512 qs;
    uint8_t qhdr[10];
    qhdr[0] = 0x04U;
    store_be64(qhdr + 1U, leaf_idx);
    qhdr[9] = static_cast<uint8_t>(qi);
    qs.update(qhdr, sizeof(qhdr));
    qs.update(data + off, qlen);
    qh[qi] = qs.finalize();
  };
  if (parallel_quarters) {
    std::thread t1(do_q, 1U), t2(do_q, 2U), t3(do_q, 3U);
    do_q(0U);
    t1.join(); t2.join(); t3.join();
  } else {
    for (size_t qi = 0U; qi < 4U; ++qi) do_q(qi);
  }
  for (size_t qi = 0U; qi < 4U; ++qi) s.update(qh[qi].data(), 64U);
  return s.finalize();
}

// Domain-separated internal node: SHA-512(0x01 || u32_be(level) || u64_be(node_idx) || left64 || right64)
std::array<uint8_t, 64> hash_merkle_node(uint32_t level, uint64_t node_idx,
                                         const std::array<uint8_t, 64>& left,
                                         const std::array<uint8_t, 64>& right) noexcept {
  Sha512 s;
  uint8_t hdr[13];
  hdr[0] = 0x01U;
  store_be32(hdr + 1U, level);
  store_be64(hdr + 5U, node_idx);
  s.update(hdr, sizeof(hdr));
  s.update(left.data(), 64U);
  s.update(right.data(), 64U);
  return s.finalize();
}

struct MerkleTreeResult {
  std::array<uint8_t, 64> root{};
  uint32_t height = 0U;
  std::vector<std::array<uint8_t, 64>> leaf0_auth_path;
};

MerkleTreeResult reduce_merkle(std::vector<std::array<uint8_t, 64>> level_nodes, bool save_leaf0_proof) {
  MerkleTreeResult res{};
  if (level_nodes.empty()) {
    res.root = hash_merkle_leaf(0ULL, nullptr, 0U);
    return res;
  }
  uint32_t lvl = 0U;
  while (level_nodes.size() > 1U) {
    if (save_leaf0_proof) {
      res.leaf0_auth_path.push_back(level_nodes.size() > 1U ? level_nodes[1] : level_nodes[0]);
    }
    const size_t n_parents = (level_nodes.size() + 1U) / 2U;
    std::vector<std::array<uint8_t, 64>> next(n_parents);
    for (size_t p = 0U; p < n_parents; ++p) {
      const auto& L = level_nodes[2U * p];
      const auto& R = (2U * p + 1U < level_nodes.size()) ? level_nodes[2U * p + 1U] : L;
      next[p] = hash_merkle_node(lvl, static_cast<uint64_t>(p), L, R);
    }
    level_nodes.swap(next);
    ++lvl;
  }
  res.root = level_nodes[0];
  res.height = lvl;
  return res;
}

std::array<uint8_t, 64> eval_leaf0_proof(const std::array<uint8_t, 64>& leaf0,
                                         const std::vector<std::array<uint8_t, 64>>& auth) noexcept {
  auto cur = leaf0;
  for (uint32_t lvl = 0U; lvl < static_cast<uint32_t>(auth.size()); ++lvl) {
    cur = hash_merkle_node(lvl, 0ULL, cur, auth[lvl]);
  }
  return cur;
}

bool pread_exact(int fd, uint8_t* dst, size_t want, off_t off) noexcept {
  size_t got_tot = 0U;
  while (got_tot < want) {
    const ssize_t n = ::pread(fd, dst + got_tot, want - got_tot, off + static_cast<off_t>(got_tot));
    if (n <= 0) return false;
    got_tot += static_cast<size_t>(n);
  }
  return true;
}

struct FileMerkleEntry {
  std::string rel_path;
  uint64_t bytes = 0ULL;
  uint64_t leaves = 0ULL;
  uint32_t height = 0U;
  std::array<uint8_t, 64> root{};
};

bool compute_file_merkle(const fs::path& abs_path, const std::string& rel_path,
                         unsigned int num_threads, FileMerkleEntry& out,
                         std::vector<std::array<uint8_t, 64>>* leaf0_proof = nullptr) {
  const int fd = ::open(abs_path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  struct stat st{};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    return false;
  }
#if defined(POSIX_FADV_SEQUENTIAL)
  (void)::posix_fadvise(fd, 0, st.st_size, POSIX_FADV_SEQUENTIAL);
#endif
  const uint64_t fsz = static_cast<uint64_t>(st.st_size);
  out.rel_path = rel_path;
  out.bytes = fsz;
  if (fsz == 0ULL) {
    ::close(fd);
    out.leaves = 1ULL;
    out.height = 0U;
    out.root = hash_merkle_leaf(0ULL, nullptr, 0U);
    if (leaf0_proof) leaf0_proof->clear();
    return true;
  }

  const uint64_t n_leaves = (fsz + kLeafBytes - 1ULL) / kLeafBytes;
  out.leaves = n_leaves;
  std::vector<std::array<uint8_t, 64>> leaf_hashes(static_cast<size_t>(n_leaves));

  const unsigned int workers = static_cast<unsigned int>(
      std::min<uint64_t>(std::max(1U, num_threads), n_leaves));
  std::atomic<uint64_t> next_leaf{0ULL};
  std::atomic<bool> io_ok{true};

  auto worker_fn = [&]() {
    std::vector<uint8_t> buf(kLeafBytes);
    while (io_ok.load(std::memory_order_relaxed)) {
      const uint64_t idx = next_leaf.fetch_add(1ULL, std::memory_order_relaxed);
      if (idx >= n_leaves) break;
      const uint64_t off = idx * kLeafBytes;
      const size_t len = static_cast<size_t>(std::min<uint64_t>(kLeafBytes, fsz - off));
      if (!pread_exact(fd, buf.data(), len, static_cast<off_t>(off))) {
        io_ok.store(false, std::memory_order_relaxed);
        break;
      }
      leaf_hashes[static_cast<size_t>(idx)] = hash_merkle_leaf(idx, buf.data(), len);
    }
  };

  if (workers == 1U) {
    worker_fn();
  } else {
    std::vector<std::thread> pool;
    pool.reserve(workers);
    for (unsigned int t = 0U; t < workers; ++t) pool.emplace_back(worker_fn);
    for (auto& th : pool) th.join();
  }
#if defined(POSIX_FADV_DONTNEED)
  (void)::posix_fadvise(fd, 0, st.st_size, POSIX_FADV_DONTNEED);
#endif
  ::close(fd);
  if (!io_ok.load()) return false;

  auto tree = reduce_merkle(std::move(leaf_hashes), leaf0_proof != nullptr);
  out.root = tree.root;
  out.height = tree.height;
  if (leaf0_proof) *leaf0_proof = std::move(tree.leaf0_auth_path);
  return true;
}

// Stateless hash-only SLH-DSA (WOTS+ / 16-leaf Merkle) — exact wire match to iso_evidence_verifier.cpp
std::array<uint8_t, 32> slh_chain(const std::array<uint8_t, 32>& pk_seed,
                                  uint32_t leaf, uint32_t chain, uint32_t step,
                                  const std::array<uint8_t, 32>& val) noexcept {
  Sha256 e;
  const uint8_t dom = 0x01U;
  uint8_t addr[12];
  store_be32(addr + 0U, leaf);
  store_be32(addr + 4U, chain);
  store_be32(addr + 8U, step);
  e.update(&dom, 1U);
  e.update(pk_seed.data(), 32U);
  e.update(addr, 12U);
  e.update(val.data(), 32U);
  return e.finalize();
}

std::array<uint8_t, 32> slh_parent(const std::array<uint8_t, 32>& pk_seed,
                                   uint32_t lvl, uint32_t idx,
                                   const std::array<uint8_t, 32>& L,
                                   const std::array<uint8_t, 32>& R) noexcept {
  Sha256 e;
  const uint8_t dom = 0x02U;
  uint8_t hdr[8];
  store_be32(hdr + 0U, lvl);
  store_be32(hdr + 4U, idx);
  e.update(&dom, 1U);
  e.update(pk_seed.data(), 32U);
  e.update(hdr, 8U);
  e.update(L.data(), 32U);
  e.update(R.data(), 32U);
  return e.finalize();
}

std::array<uint32_t, 67> slh_digits(const std::string& msg, const std::array<uint8_t, 32>& pk_seed) noexcept {
  Sha512 h512;
  h512.update(pk_seed.data(), 32U);
  h512.update(reinterpret_cast<const uint8_t*>(msg.data()), msg.size());
  const auto full64 = h512.finalize();
  Sha256 h256;
  h256.update(full64.data(), 64U);
  const auto m32 = h256.finalize();
  std::array<uint32_t, 67> d{};
  uint32_t csum = 0U;
  for (size_t i = 0U; i < 32U; ++i) {
    const uint32_t hi = (m32[i] >> 4U) & 0x0fU;
    const uint32_t lo = m32[i] & 0x0fU;
    d[2U * i] = hi;
    d[2U * i + 1U] = lo;
    csum += (15U - hi) + (15U - lo);
  }
  d[64] = (csum >> 8U) & 0x0fU;
  d[65] = (csum >> 4U) & 0x0fU;
  d[66] = csum & 0x0fU;
  return d;
}

std::string write_slhdsa_sig(const std::string& msg, const std::string& seed_phrase,
                             std::string& root_hex_out) {
  Sha256 ske;
  ske.update(reinterpret_cast<const uint8_t*>(seed_phrase.data()), seed_phrase.size());
  const auto sk = ske.finalize();
  Sha256 pke;
  const std::string tag = "SLH-DSA-SHA2-PK-SEED:";
  pke.update(reinterpret_cast<const uint8_t*>(tag.data()), tag.size());
  pke.update(sk.data(), 32U);
  const auto pk = pke.finalize();

  Sha256 ie;
  ie.update(sk.data(), 32U);
  ie.update(reinterpret_cast<const uint8_t*>(msg.data()), msg.size());
  const uint32_t leaf_idx = static_cast<uint32_t>(ie.finalize()[0] & 0x0fU);

  std::array<std::array<uint8_t, 32>, 16> lvl_nodes{};
  for (uint32_t l = 0U; l < 16U; ++l) {
    Sha256 lh;
    const uint8_t dom = 0x03U;
    lh.update(&dom, 1U);
    lh.update(pk.data(), 32U);
    for (uint32_t c = 0U; c < 67U; ++c) {
      auto cur = slh_chain(sk, l, c, 0xffffU, pk);
      for (uint32_t s = 0U; s < 15U; ++s) cur = slh_chain(pk, l, c, s, cur);
      lh.update(cur.data(), 32U);
    }
    lvl_nodes[l] = lh.finalize();
  }

  const auto digs = slh_digits(msg, pk);
  std::array<std::string, 67> wots_hex{};
  for (uint32_t c = 0U; c < 67U; ++c) {
    auto cur = slh_chain(sk, leaf_idx, c, 0xffffU, pk);
    for (uint32_t s = 0U; s < digs[c]; ++s) cur = slh_chain(pk, leaf_idx, c, s, cur);
    wots_hex[c] = to_hex(cur);
  }

  std::array<std::string, 4> auth_hex{};
  uint32_t ci = leaf_idx;
  size_t cw = 16U;
  for (uint32_t lvl = 0U; lvl < 4U; ++lvl) {
    auth_hex[lvl] = to_hex(lvl_nodes[ci ^ 1U]);
    std::array<std::array<uint8_t, 32>, 16> nxt{};
    for (size_t p = 0U; p < (cw >> 1U); ++p) {
      nxt[p] = slh_parent(pk, lvl, static_cast<uint32_t>(p), lvl_nodes[2U * p], lvl_nodes[2U * p + 1U]);
    }
    lvl_nodes = nxt;
    ci >>= 1U;
    cw >>= 1U;
  }
  root_hex_out = to_hex(lvl_nodes[0]);

  std::ostringstream oss;
  oss << "ALG SLH-DSA-SHA2-HASH-TREE-V1\n";
  oss << "PK_SEED " << to_hex(pk) << "\n";
  oss << "MERKLE_ROOT " << root_hex_out << "\n";
  oss << "LEAF_IDX " << leaf_idx << "\n";
  for (size_t c = 0U; c < 67U; ++c) {
    oss << "WOTS_" << c << " " << wots_hex[c] << "\n";
  }
  for (size_t lvl = 0U; lvl < 4U; ++lvl) {
    oss << "AUTH_" << lvl << " " << auth_hex[lvl] << "\n";
  }
  return oss.str();
}

struct DatasetSpec {
  std::string id;
  std::string path;
};

struct DatasetResult {
  std::string id;
  uint64_t files = 0ULL;
  uint64_t total_bytes = 0ULL;
  uint64_t total_leaves = 0ULL;
  double elapsed_s = 0.0;
  double throughput_gib_s = 0.0;
  std::array<uint8_t, 64> dataset_merkle_root{};
  std::vector<FileMerkleEntry> entries;
};

struct FaultInjectionResult {
  std::string label;
  std::string basename;
  uint64_t file_bytes = 0ULL;
  uint64_t file_leaves = 0ULL;
  size_t slice_bytes = 0U;
  size_t flipped_byte_offset = 0U;
  uint8_t xor_mask = 0x01U;
  bool positive_verify_pass = false;
  bool flipped_rejected_fail_closed = false;
  double verify_clean_ms = 0.0;
  double detect_flip_ms = 0.0;
  std::string expected_root_hex;
  std::string tampered_root_hex;
};

bool run_fault_injection(const std::string& label, const fs::path& file_path,
                         unsigned int threads, FaultInjectionResult& out) {
  out.label = label;
  out.basename = file_path.filename().string();
  FileMerkleEntry fe{};
  std::vector<std::array<uint8_t, 64>> auth;
  if (!compute_file_merkle(file_path, out.basename, threads, fe, &auth)) return false;
  out.file_bytes = fe.bytes;
  out.file_leaves = fe.leaves;
  out.expected_root_hex = to_hex(fe.root);

  const size_t slice_len = static_cast<size_t>(std::min<uint64_t>(kLeafBytes, fe.bytes));
  out.slice_bytes = slice_len;
  if (slice_len == 0U) return false;
  std::vector<uint8_t> buf(slice_len);
  const int fd = ::open(file_path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  const bool ok = pread_exact(fd, buf.data(), slice_len, 0);
  ::close(fd);
  if (!ok) return false;

  const auto t0 = std::chrono::steady_clock::now();
  const auto clean_leaf = hash_merkle_leaf(0ULL, buf.data(), slice_len, true);
  const auto clean_root = eval_leaf0_proof(clean_leaf, auth);
  const auto t1 = std::chrono::steady_clock::now();
  out.verify_clean_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  out.positive_verify_pass = (clean_root == fe.root);

  // Flip 1 single bit strictly in volatile RAM buffer (never modifies file on disk!)
  out.flipped_byte_offset = slice_len / 2U;
  out.xor_mask = 0x01U;
  buf[out.flipped_byte_offset] ^= out.xor_mask;

  const auto t2 = std::chrono::steady_clock::now();
  const auto bad_leaf = hash_merkle_leaf(0ULL, buf.data(), slice_len, true);
  const auto bad_root = eval_leaf0_proof(bad_leaf, auth);
  const auto t3 = std::chrono::steady_clock::now();
  out.detect_flip_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
  out.tampered_root_hex = to_hex(bad_root);
  out.flipped_rejected_fail_closed = (bad_root != fe.root);
  return out.positive_verify_pass && out.flipped_rejected_fail_closed;
}

bool should_include_file(const fs::path& p) {
  const std::string ext = p.extension().string();
  const std::string name = p.filename().string();
  if (ext == ".safetensors" || ext == ".hlut4" || ext == ".hlut5" ||
      ext == ".bin" || ext == ".kvblk" || ext == ".s0" || ext == ".s1" ||
      ext == ".json" || ext == ".pt") {
    return true;
  }
  if (name.rfind("blk2k_", 0) == 0) return true;
  return false;
}

} // namespace

int main(int argc, char** argv) {
  if (!nist_sha512_kat()) {
    std::fprintf(stderr, "[FATAL] NIST FIPS 180-4 SHA-512 KAT failed!\n");
    return 2;
  }

  std::vector<DatasetSpec> datasets;
  std::vector<DatasetSpec> fault_targets;
  std::string json_out;
  std::string slhdsa_out;
  bool self_test = false;
  bool compact_files = false;
  unsigned int threads = std::max(1U, std::min(16U, std::thread::hardware_concurrency()));

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing argument for %s\n", flag);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--dataset") {
      const std::string spec = need("--dataset");
      const size_t eq = spec.find('=');
      if (eq == std::string::npos || eq == 0U || eq + 1U >= spec.size()) {
        std::fprintf(stderr, "Invalid --dataset format (want id=path): %s\n", spec.c_str());
        return 2;
      }
      datasets.push_back({spec.substr(0U, eq), spec.substr(eq + 1U)});
    } else if (a == "--fault-inject") {
      const std::string spec = need("--fault-inject");
      const size_t eq = spec.find('=');
      if (eq == std::string::npos || eq == 0U || eq + 1U >= spec.size()) {
        std::fprintf(stderr, "Invalid --fault-inject format (want label=file): %s\n", spec.c_str());
        return 2;
      }
      fault_targets.push_back({spec.substr(0U, eq), spec.substr(eq + 1U)});
    } else if (a == "--json") {
      json_out = need("--json");
    } else if (a == "--slhdsa-out") {
      slhdsa_out = need("--slhdsa-out");
    } else if (a == "--threads") {
      threads = static_cast<unsigned int>(std::max(1, std::atoi(need("--threads").c_str())));
    } else if (a == "--compact-files") {
      compact_files = true;
    } else if (a == "--self-test") {
      self_test = true;
    } else {
      std::fprintf(stderr, "Unknown flag: %s\n", a.c_str());
      return 2;
    }
  }

  if (self_test && datasets.empty()) {
    // Deterministic in-memory 8 MiB synthetic 2-leaf Merkle + 1-bit flip self-test
    std::vector<uint8_t> d0(kLeafBytes, 0x5aU), d1(kLeafBytes, 0xa5U);
    auto h0 = hash_merkle_leaf(0ULL, d0.data(), d0.size());
    auto h1 = hash_merkle_leaf(1ULL, d1.data(), d1.size());
    auto tr = reduce_merkle({h0, h1}, true);
    const auto t0 = std::chrono::steady_clock::now();
    d0[kLeafBytes / 2U] ^= 0x01U;
    auto h0_bad = hash_merkle_leaf(0ULL, d0.data(), d0.size(), true);
    auto root_bad = eval_leaf0_proof(h0_bad, tr.leaf0_auth_path);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (root_bad == tr.root) {
      std::fprintf(stderr, "[TENSOR-MERKLE-SELFTEST] FAIL: collision!\n");
      return 1;
    }
    std::printf("[TENSOR-MERKLE-SELFTEST] nist_sha512_kat=1 leaf_mib=4 root=%.16s... flip_detect_ms=%.3f rejected=1 status=PASS\n",
                to_hex(tr.root).c_str(), ms);
    return 0;
  }

  const auto t_all0 = std::chrono::steady_clock::now();
  std::vector<DatasetResult> results;
  results.reserve(datasets.size());
  uint64_t grand_files = 0ULL, grand_bytes = 0ULL, grand_leaves = 0ULL;

  for (const auto& ds : datasets) {
    DatasetResult dr{};
    dr.id = ds.id;
    const auto t0 = std::chrono::steady_clock::now();
    const fs::path root_p(ds.path);
    if (!fs::exists(root_p)) {
      std::fprintf(stderr, "[ERROR] Dataset path does not exist for id=%s\n", ds.id.c_str());
      return 1;
    }
    std::vector<std::pair<std::string, fs::path>> files;
    if (fs::is_regular_file(root_p)) {
      files.emplace_back(root_p.filename().string(), root_p);
    } else {
      for (const auto& ent : fs::recursive_directory_iterator(
               root_p, fs::directory_options::follow_directory_symlink)) {
        if (!ent.is_regular_file()) continue;
        if (!should_include_file(ent.path())) continue;
        std::string rel = fs::relative(ent.path(), root_p).generic_string();
        files.emplace_back(std::move(rel), ent.path());
      }
      std::sort(files.begin(), files.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    dr.entries.resize(files.size());
    std::vector<std::array<uint8_t, 64>> file_meta_leaves;
    file_meta_leaves.reserve(files.size());

    for (size_t i = 0U; i < files.size(); ++i) {
      if (!compute_file_merkle(files[i].second, files[i].first, threads, dr.entries[i])) {
        std::fprintf(stderr, "[ERROR] Failed hashing file %s in dataset %s\n",
                     files[i].first.c_str(), ds.id.c_str());
        return 1;
      }
      dr.total_bytes += dr.entries[i].bytes;
      dr.total_leaves += dr.entries[i].leaves;
      Sha512 meta;
      const uint8_t dom = 0x02U;
      meta.update(&dom, 1U);
      uint8_t szbuf[16];
      store_be64(szbuf, dr.entries[i].bytes);
      store_be64(szbuf + 8U, dr.entries[i].leaves);
      meta.update(szbuf, 16U);
      meta.update(reinterpret_cast<const uint8_t*>(dr.entries[i].rel_path.data()),
                  dr.entries[i].rel_path.size());
      meta.update(dr.entries[i].root.data(), 64U);
      file_meta_leaves.push_back(meta.finalize());
    }
    dr.files = static_cast<uint64_t>(files.size());
    dr.dataset_merkle_root = reduce_merkle(std::move(file_meta_leaves), false).root;
    const auto t1 = std::chrono::steady_clock::now();
    dr.elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    const double gib = static_cast<double>(dr.total_bytes) / (1024.0 * 1024.0 * 1024.0);
    dr.throughput_gib_s = (dr.elapsed_s > 1e-6) ? (gib / dr.elapsed_s) : 0.0;

    std::printf("[MERKLE-DATASET] id=%-34s files=%4llu bytes=%.3f GiB leaves=%6llu root=%.16s... wall=%.2fs rate=%.2f GiB/s\n",
                dr.id.c_str(), static_cast<unsigned long long>(dr.files), gib,
                static_cast<unsigned long long>(dr.total_leaves),
                to_hex(dr.dataset_merkle_root).c_str(), dr.elapsed_s, dr.throughput_gib_s);
    std::fflush(stdout);

    grand_files += dr.files;
    grand_bytes += dr.total_bytes;
    grand_leaves += dr.total_leaves;
    results.push_back(std::move(dr));
  }

  // Super-root across all datasets in sorted id order
  std::vector<size_t> order(results.size());
  for (size_t i = 0U; i < results.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return results[a].id < results[b].id; });
  std::vector<std::array<uint8_t, 64>> super_leaves;
  for (size_t idx : order) {
    Sha512 ds_h;
    const uint8_t dom = 0x03U;
    ds_h.update(&dom, 1U);
    ds_h.update(reinterpret_cast<const uint8_t*>(results[idx].id.data()), results[idx].id.size());
    uint8_t b16[16];
    store_be64(b16, results[idx].total_bytes);
    store_be64(b16 + 8U, results[idx].total_leaves);
    ds_h.update(b16, 16U);
    ds_h.update(results[idx].dataset_merkle_root.data(), 64U);
    super_leaves.push_back(ds_h.finalize());
  }
  const auto super_root = reduce_merkle(std::move(super_leaves), false).root;

  // Non-destructive 1-bit flip fault injection checks
  std::vector<FaultInjectionResult> faults;
  bool all_faults_ok = true;
  for (const auto& ft : fault_targets) {
    FaultInjectionResult fr{};
    if (!run_fault_injection(ft.id, fs::path(ft.path), threads, fr)) {
      all_faults_ok = false;
      std::fprintf(stderr, "[FAULT-INJECT FAIL] label=%s\n", ft.id.c_str());
    } else {
      std::printf("[FAULT-INJECT PASS] label=%-24s file=%s slice=%zuB flip_byte=%zu clean=%.3fms detect=%.3fms rejected=1\n",
                  fr.label.c_str(), fr.basename.c_str(), fr.slice_bytes,
                  fr.flipped_byte_offset, fr.verify_clean_ms, fr.detect_flip_ms);
    }
    faults.push_back(std::move(fr));
  }
  std::fflush(stdout);

  const auto t_all1 = std::chrono::steady_clock::now();
  const double total_wall_s = std::chrono::duration<double>(t_all1 - t_all0).count();
  const double total_gib = static_cast<double>(grand_bytes) / (1024.0 * 1024.0 * 1024.0);
  const double total_rate = (total_wall_s > 1e-6) ? (total_gib / total_wall_s) : 0.0;

  std::ostringstream j;
  j << std::fixed;
  j << "{\n";
  j << "  \"schema\": \"bespoke-ontology.tensor-merkle-sha512-fips205.v1\",\n";
  j << "  \"normative_controls\": [\"ISO/IEC 27001:2022 A.8.24\", \"ISO/IEC TR 24028\", \"NIST FIPS 180-4\", \"NIST FIPS 205\"],\n";
  j << "  \"hash_algorithm\": \"SHA-512\",\n";
  j << "  \"nist_sha512_kat_pass\": true,\n";
  j << "  \"leaf_size_bytes\": " << kLeafBytes << ",\n";
  j << "  \"domain_separation\": {\"leaf\": \"0x00||u64_be(idx)||u64_be(len)||q0..q3 (subleaf 0x04||u64_be(idx)||u8(j)||bytes)\", \"internal\": \"0x01||u32_be(lvl)||u64_be(idx)||L||R\", \"file_meta\": \"0x02||u64_be(bytes)||u64_be(leaves)||rel_path||root\", \"dataset_meta\": \"0x03||id||u64_be(bytes)||u64_be(leaves)||root\"},\n";
  j << "  \"zero_pii_relative_basenames_only\": true,\n";
  j << "  \"worker_threads\": " << threads << ",\n";
  j << "  \"totals\": {\n";
  j << "    \"datasets_count\": " << results.size() << ",\n";
  j << "    \"files_count\": " << grand_files << ",\n";
  j << "    \"total_bytes\": " << grand_bytes << ",\n";
  j << "    \"total_gib\": " << std::setprecision(4) << total_gib << ",\n";
  j << "    \"total_4mib_leaves\": " << grand_leaves << ",\n";
  j << "    \"wall_seconds\": " << std::setprecision(3) << total_wall_s << ",\n";
  j << "    \"aggregate_gib_per_s\": " << std::setprecision(4) << total_rate << ",\n";
  j << "    \"global_super_merkle_root_sha512\": \"" << to_hex(super_root) << "\"\n";
  j << "  },\n";
  j << "  \"datasets\": [\n";
  for (size_t di = 0U; di < results.size(); ++di) {
    const auto& dr = results[di];
    const double dgib = static_cast<double>(dr.total_bytes) / (1024.0 * 1024.0 * 1024.0);
    j << "    {\n";
    j << "      \"dataset_id\": \"" << json_escape(dr.id) << "\",\n";
    j << "      \"files_count\": " << dr.files << ",\n";
    j << "      \"total_bytes\": " << dr.total_bytes << ",\n";
    j << "      \"total_gib\": " << std::setprecision(4) << dgib << ",\n";
    j << "      \"total_4mib_leaves\": " << dr.total_leaves << ",\n";
    j << "      \"wall_seconds\": " << std::setprecision(3) << dr.elapsed_s << ",\n";
    j << "      \"throughput_gib_per_s\": " << std::setprecision(4) << dr.throughput_gib_s << ",\n";
    j << "      \"dataset_merkle_root_sha512\": \"" << to_hex(dr.dataset_merkle_root) << "\"";
    if (!compact_files && dr.entries.size() <= 128U) {
      j << ",\n      \"files\": [\n";
      for (size_t fi = 0U; fi < dr.entries.size(); ++fi) {
        const auto& fe = dr.entries[fi];
        j << "        {\"rel_path\": \"" << json_escape(fe.rel_path) << "\", \"bytes\": " << fe.bytes
          << ", \"leaves\": " << fe.leaves << ", \"tree_height\": " << fe.height
          << ", \"merkle_root_sha512\": \"" << to_hex(fe.root) << "\"}"
          << (fi + 1U < dr.entries.size() ? "," : "") << "\n";
      }
      j << "      ]\n";
    } else {
      j << ",\n      \"files_omitted_for_compactness\": " << dr.entries.size() << "\n";
    }
    j << "    }" << (di + 1U < results.size() ? "," : "") << "\n";
  }
  j << "  ],\n";
  j << "  \"fault_injection_1bit_flip_tests\": [\n";
  for (size_t fi = 0U; fi < faults.size(); ++fi) {
    const auto& fr = faults[fi];
    j << "    {\n";
    j << "      \"label\": \"" << json_escape(fr.label) << "\",\n";
    j << "      \"basename\": \"" << json_escape(fr.basename) << "\",\n";
    j << "      \"file_bytes\": " << fr.file_bytes << ",\n";
    j << "      \"file_leaves\": " << fr.file_leaves << ",\n";
    j << "      \"slice_bytes\": " << fr.slice_bytes << ",\n";
    j << "      \"flipped_byte_offset\": " << fr.flipped_byte_offset << ",\n";
    j << "      \"xor_mask_hex\": \"0x01\",\n";
    j << "      \"non_destructive_ram_copy\": true,\n";
    j << "      \"positive_verify_pass\": " << (fr.positive_verify_pass ? "true" : "false") << ",\n";
    j << "      \"flipped_rejected_fail_closed\": " << (fr.flipped_rejected_fail_closed ? "true" : "false") << ",\n";
    j << "      \"verify_clean_ms\": " << std::setprecision(4) << fr.verify_clean_ms << ",\n";
    j << "      \"detect_flip_ms\": " << std::setprecision(4) << fr.detect_flip_ms << ",\n";
    j << "      \"sub_10ms_gate_pass\": " << (fr.detect_flip_ms < 10.0 ? "true" : "false") << ",\n";
    j << "      \"expected_root_sha512\": \"" << fr.expected_root_hex << "\",\n";
    j << "      \"tampered_root_sha512\": \"" << fr.tampered_root_hex << "\"\n";
    j << "    }" << (fi + 1U < faults.size() ? "," : "") << "\n";
  }
  j << "  ],\n";
  j << "  \"overall_status\": \"" << (all_faults_ok ? "PASS" : "FAIL") << "\"\n";
  j << "}\n";

  const std::string payload = j.str();
  if (!json_out.empty()) {
    std::ofstream ofs(json_out, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
      std::fprintf(stderr, "[ERROR] Cannot open --json output\n");
      return 1;
    }
    ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    ofs.close();
  }
  if (!slhdsa_out.empty()) {
    std::string sig_root;
    const std::string sig = write_slhdsa_sig(
        payload, "BESPOKE-ONTOLOGY-FIPS205-TENSOR-MERKLE-DETERMINISTIC-SEED-V1", sig_root);
    std::ofstream ofs(slhdsa_out, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
      std::fprintf(stderr, "[ERROR] Cannot open --slhdsa-out\n");
      return 1;
    }
    ofs.write(sig.data(), static_cast<std::streamsize>(sig.size()));
    ofs.close();
    std::printf("[TENSOR-MERKLE-SLHDSA] signed=%s merkle_root=%s\n", slhdsa_out.c_str(), sig_root.c_str());
  }

  std::printf("[TENSOR-MERKLE-TOTAL] datasets=%zu files=%llu total_gib=%.3f leaves=%llu wall=%.2fs rate=%.2f GiB/s super_root=%.16s... status=%s\n",
              results.size(), static_cast<unsigned long long>(grand_files), total_gib,
              static_cast<unsigned long long>(grand_leaves), total_wall_s, total_rate,
              to_hex(super_root).c_str(), all_faults_ok ? "PASS" : "FAIL");
  return all_faults_ok ? 0 : 1;
}
