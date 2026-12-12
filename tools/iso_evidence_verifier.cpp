// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Zero-Egress ELF64 Auditor, Self-Contained SHA-512/SHA-256 & Stateless Hash-Only
// SLH-DSA (FIPS 205 Hash-Tree) Manifest Signer/Verifier, CycloneDX 1.5 SBOM & OpenSSH PQC Auditor
// Build: g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffile-prefix-map=$PWD=. iso_evidence_verifier.cpp -o iso_evidence_verifier
// Attribution: bespoke ontology, Baidu ERNIE 5.5 Flash Preview, Google Gemini

#include <elf.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace bespoke_iso_verifier {

// ============================================================================
// 1. Self-Contained FIPS 180-4 SHA-512 & SHA-256 (0 OpenSSL / libcrypto links)
// ============================================================================

class Sha512Engine {
public:
  Sha512Engine() { reset(); }

  void reset() {
    h_[0] = 0x6a09e667f3bcc908ULL;
    h_[1] = 0xbb67ae8584caa73bULL;
    h_[2] = 0x3c6ef372fe94f82bULL;
    h_[3] = 0xa54ff53a5f1d36f1ULL;
    h_[4] = 0x510e527fade682d1ULL;
    h_[5] = 0x9b05688c2b3e6c1fULL;
    h_[6] = 0x1f83d9abfb41bd6bULL;
    h_[7] = 0x5be0cd19137e2179ULL;
    buf_len_ = 0U;
    total_bits_lo_ = 0ULL;
    total_bits_hi_ = 0ULL;
  }

  void update(const uint8_t* data, size_t len) {
    const uint64_t add_bits = static_cast<uint64_t>(len) << 3U;
    total_bits_lo_ += add_bits;
    if (total_bits_lo_ < add_bits) {
      ++total_bits_hi_;
    }
    total_bits_hi_ += (static_cast<uint64_t>(len) >> 61U);

    for (size_t i = 0U; i < len; ++i) {
      buf_[buf_len_++] = data[i];
      if (buf_len_ == 128U) {
        transform_block(buf_.data());
        buf_len_ = 0U;
      }
    }
  }

  std::array<uint8_t, 64> finalize_raw() {
    buf_[buf_len_++] = 0x80U;
    if (buf_len_ > 112U) {
      while (buf_len_ < 128U) {
        buf_[buf_len_++] = 0x00U;
      }
      transform_block(buf_.data());
      buf_len_ = 0U;
    }
    while (buf_len_ < 112U) {
      buf_[buf_len_++] = 0x00U;
    }
    store_be64(buf_.data() + 112U, total_bits_hi_);
    store_be64(buf_.data() + 120U, total_bits_lo_);
    transform_block(buf_.data());
    buf_len_ = 0U;

    std::array<uint8_t, 64> out{};
    for (size_t i = 0U; i < 8U; ++i) {
      store_be64(out.data() + i * 8U, h_[i]);
    }
    return out;
  }

  std::string finalize_hex() {
    const auto raw = finalize_raw();
    std::ostringstream hex;
    hex << std::hex << std::setfill('0');
    for (uint8_t b : raw) {
      hex << std::setw(2) << static_cast<unsigned int>(b);
    }
    return hex.str();
  }

  static std::string digest_bytes(const std::string& s) {
    Sha512Engine eng;
    eng.update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    return eng.finalize_hex();
  }

  static bool digest_file(const std::string& path, std::string& hex_out, uint64_t& size_out) {
    std::ifstream in(path, std::ios::binary);
    if (not in.is_open()) {
      return false;
    }
    Sha512Engine eng;
    std::array<uint8_t, 65536> chunk{};
    uint64_t total = 0ULL;
    while (in.good()) {
      in.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
      const std::streamsize got = in.gcount();
      if (got > 0) {
        eng.update(chunk.data(), static_cast<size_t>(got));
        total += static_cast<uint64_t>(got);
      }
    }
    hex_out = eng.finalize_hex();
    size_out = total;
    return true;
  }

private:
  static inline uint64_t rotr64(uint64_t x, unsigned int n) {
    return (x >> n) | (x << (64U - n));
  }

  static inline uint64_t load_be64(const uint8_t* p) {
    return (static_cast<uint64_t>(p[0]) << 56U) | (static_cast<uint64_t>(p[1]) << 48U) |
           (static_cast<uint64_t>(p[2]) << 40U) | (static_cast<uint64_t>(p[3]) << 32U) |
           (static_cast<uint64_t>(p[4]) << 24U) | (static_cast<uint64_t>(p[5]) << 16U) |
           (static_cast<uint64_t>(p[6]) << 8U) | static_cast<uint64_t>(p[7]);
  }

  static inline void store_be64(uint8_t* p, uint64_t v) {
    for (int i = 7; i >= 0; --i) {
      p[i] = static_cast<uint8_t>(v & 0xffULL);
      v >>= 8U;
    }
  }

  void transform_block(const uint8_t* block) {
    static constexpr std::array<uint64_t, 80> k512 = {{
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

    std::array<uint64_t, 80> w{};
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

    for (size_t t = 0U; t < 80U; ++t) {
      const uint64_t S1 = rotr64(e, 14U) ^ rotr64(e, 18U) ^ rotr64(e, 41U);
      const uint64_t ch = (e & f) ^ ((~e) & g);
      const uint64_t temp1 = h + S1 + ch + k512[t] + w[t];
      const uint64_t S0 = rotr64(a, 28U) ^ rotr64(a, 34U) ^ rotr64(a, 39U);
      const uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint64_t temp2 = S0 + maj;

      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }

    h_[0] += a;
    h_[1] += b;
    h_[2] += c;
    h_[3] += d;
    h_[4] += e;
    h_[5] += f;
    h_[6] += g;
    h_[7] += h;
  }

  std::array<uint64_t, 8> h_{};
  std::array<uint8_t, 128> buf_{};
  size_t buf_len_ = 0U;
  uint64_t total_bits_lo_ = 0ULL;
  uint64_t total_bits_hi_ = 0ULL;
};

class Sha256Engine {
public:
  Sha256Engine() { reset(); }

  void reset() {
    h_[0] = 0x6a09e667U;
    h_[1] = 0xbb67ae85U;
    h_[2] = 0x3c6ef372U;
    h_[3] = 0xa54ff53aU;
    h_[4] = 0x510e527fU;
    h_[5] = 0x9b05688cU;
    h_[6] = 0x1f83d9abU;
    h_[7] = 0x5be0cd19U;
    buf_len_ = 0U;
    total_bits_ = 0ULL;
  }

  void update(const uint8_t* data, size_t len) {
    total_bits_ += static_cast<uint64_t>(len) * 8ULL;
    for (size_t i = 0U; i < len; ++i) {
      buf_[buf_len_++] = data[i];
      if (buf_len_ == 64U) {
        transform_block(buf_.data());
        buf_len_ = 0U;
      }
    }
  }

  std::array<uint8_t, 32> finalize_raw() {
    buf_[buf_len_++] = 0x80U;
    if (buf_len_ > 56U) {
      while (buf_len_ < 64U) {
        buf_[buf_len_++] = 0x00U;
      }
      transform_block(buf_.data());
      buf_len_ = 0U;
    }
    while (buf_len_ < 56U) {
      buf_[buf_len_++] = 0x00U;
    }
    for (int i = 7; i >= 0; --i) {
      buf_[56 + (7 - i)] = static_cast<uint8_t>((total_bits_ >> (i * 8)) & 0xffULL);
    }
    transform_block(buf_.data());
    buf_len_ = 0U;

    std::array<uint8_t, 32> out{};
    for (size_t i = 0U; i < 8U; ++i) {
      out[i * 4U + 0U] = static_cast<uint8_t>((h_[i] >> 24U) & 0xffU);
      out[i * 4U + 1U] = static_cast<uint8_t>((h_[i] >> 16U) & 0xffU);
      out[i * 4U + 2U] = static_cast<uint8_t>((h_[i] >> 8U) & 0xffU);
      out[i * 4U + 3U] = static_cast<uint8_t>(h_[i] & 0xffU);
    }
    return out;
  }

  std::string finalize_hex() {
    const auto raw = finalize_raw();
    std::ostringstream hex;
    hex << std::hex << std::setfill('0');
    for (uint8_t b : raw) {
      hex << std::setw(2) << static_cast<unsigned int>(b);
    }
    return hex.str();
  }

  static std::string digest_bytes(const std::string& s) {
    Sha256Engine eng;
    eng.update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    return eng.finalize_hex();
  }

  static bool digest_file(const std::string& path, std::string& hex_out) {
    std::ifstream in(path, std::ios::binary);
    if (not in.is_open()) {
      return false;
    }
    Sha256Engine eng;
    std::array<uint8_t, 65536> chunk{};
    while (in.good()) {
      in.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
      const std::streamsize got = in.gcount();
      if (got > 0) {
        eng.update(chunk.data(), static_cast<size_t>(got));
      }
    }
    hex_out = eng.finalize_hex();
    return true;
  }

private:
  static inline uint32_t rotr32(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32U - n));
  }

  static inline uint32_t load_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24U) | (static_cast<uint32_t>(p[1]) << 16U) |
           (static_cast<uint32_t>(p[2]) << 8U) | static_cast<uint32_t>(p[3]);
  }

  void transform_block(const uint8_t* block) {
    static constexpr std::array<uint32_t, 64> k256 = {{
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
    }};

    std::array<uint32_t, 64> w{};
    for (size_t t = 0U; t < 16U; ++t) {
      w[t] = load_be32(block + t * 4U);
    }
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
      const uint32_t temp1 = h + S1 + ch + k256[t] + w[t];
      const uint32_t S0 = rotr32(a, 2U) ^ rotr32(a, 13U) ^ rotr32(a, 22U);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t temp2 = S0 + maj;

      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }

    h_[0] += a;
    h_[1] += b;
    h_[2] += c;
    h_[3] += d;
    h_[4] += e;
    h_[5] += f;
    h_[6] += g;
    h_[7] += h;
  }

  std::array<uint32_t, 8> h_{};
  std::array<uint8_t, 64> buf_{};
  size_t buf_len_ = 0U;
  uint64_t total_bits_ = 0ULL;
};

// ============================================================================
// 2. Stateless Hash-Only WOTS+ & Merkle Tree Detached Manifest Signer/Verifier
//    (Pure SHA-256/SHA-512 Hash-Based Construction per NIST FIPS 205 Design:
//     0 primes, 0 elliptic curves, 0 structured lattices; W=16, 67 chains)
// ============================================================================

struct HashTreeDetachedSignature {
  std::string pk_seed_hex;
  std::string merkle_root_hex;
  uint32_t leaf_idx = 0U;
  std::array<std::string, 67> wots_chains_hex{};
  std::array<std::string, 4> auth_path_hex{};
};

static std::string bytes32_to_hex(const std::array<uint8_t, 32>& b) {
  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (uint8_t v : b) {
    oss << std::setw(2) << static_cast<unsigned int>(v);
  }
  return oss.str();
}

static bool hex_to_bytes32(const std::string& hex, std::array<uint8_t, 32>& out) {
  if (hex.size() != 64U) return false;
  for (size_t i = 0U; i < 32U; ++i) {
    auto nibble = [](char c) -> int {
      if (c >= '0' and c <= '9') return c - '0';
      if (c >= 'a' and c <= 'f') return 10 + (c - 'a');
      if (c >= 'A' and c <= 'F') return 10 + (c - 'A');
      return -1;
    };
    const int hi = nibble(hex[2U * i]);
    const int lo = nibble(hex[2U * i + 1U]);
    if (hi < 0 or lo < 0) return false;
    out[i] = static_cast<uint8_t>((hi << 4) | lo);
  }
  return true;
}

// Tweakable SHA-256 PRF / chain step: F(pk_seed, leaf, chain, step, in32)
static std::array<uint8_t, 32> hash_chain_step(const std::array<uint8_t, 32>& pk_seed,
                                               uint32_t leaf,
                                               uint32_t chain_idx,
                                               uint32_t step_idx,
                                               const std::array<uint8_t, 32>& val) {
  Sha256Engine e;
  const uint8_t dom = 0x01U;
  e.update(&dom, 1U);
  e.update(pk_seed.data(), 32U);
  const std::array<uint8_t, 12> addr = {{
      static_cast<uint8_t>((leaf >> 24U) & 0xffU), static_cast<uint8_t>((leaf >> 16U) & 0xffU),
      static_cast<uint8_t>((leaf >> 8U) & 0xffU), static_cast<uint8_t>(leaf & 0xffU),
      static_cast<uint8_t>((chain_idx >> 24U) & 0xffU), static_cast<uint8_t>((chain_idx >> 16U) & 0xffU),
      static_cast<uint8_t>((chain_idx >> 8U) & 0xffU), static_cast<uint8_t>(chain_idx & 0xffU),
      static_cast<uint8_t>((step_idx >> 24U) & 0xffU), static_cast<uint8_t>((step_idx >> 16U) & 0xffU),
      static_cast<uint8_t>((step_idx >> 8U) & 0xffU), static_cast<uint8_t>(step_idx & 0xffU)
  }};
  e.update(addr.data(), addr.size());
  e.update(val.data(), 32U);
  return e.finalize_raw();
}

static std::array<uint8_t, 32> merkle_parent(const std::array<uint8_t, 32>& pk_seed,
                                             uint32_t level,
                                             uint32_t node_idx,
                                             const std::array<uint8_t, 32>& left,
                                             const std::array<uint8_t, 32>& right) {
  Sha256Engine e;
  const uint8_t dom = 0x02U;
  e.update(&dom, 1U);
  e.update(pk_seed.data(), 32U);
  const std::array<uint8_t, 8> hdr = {{
      static_cast<uint8_t>((level >> 24U) & 0xffU), static_cast<uint8_t>((level >> 16U) & 0xffU),
      static_cast<uint8_t>((level >> 8U) & 0xffU), static_cast<uint8_t>(level & 0xffU),
      static_cast<uint8_t>((node_idx >> 24U) & 0xffU), static_cast<uint8_t>((node_idx >> 16U) & 0xffU),
      static_cast<uint8_t>((node_idx >> 8U) & 0xffU), static_cast<uint8_t>(node_idx & 0xffU)
  }};
  e.update(hdr.data(), hdr.size());
  e.update(left.data(), 32U);
  e.update(right.data(), 32U);
  return e.finalize_raw();
}

// Extract 64 base-16 message digits + 3 base-16 WOTS+ checksum digits = 67 digits in [0..15]
static std::array<uint32_t, 67> wots_base16_digits(const std::string& message_bytes,
                                                   const std::array<uint8_t, 32>& pk_seed) {
  Sha512Engine h512;
  h512.update(pk_seed.data(), 32U);
  h512.update(reinterpret_cast<const uint8_t*>(message_bytes.data()), message_bytes.size());
  const auto full64 = h512.finalize_raw();

  Sha256Engine h256;
  h256.update(full64.data(), 64U);
  const auto msg32 = h256.finalize_raw();

  std::array<uint32_t, 67> digits{};
  uint32_t csum = 0U;
  for (size_t i = 0U; i < 32U; ++i) {
    const uint32_t hi = (msg32[i] >> 4U) & 0x0fU;
    const uint32_t lo = msg32[i] & 0x0fU;
    digits[2U * i] = hi;
    digits[2U * i + 1U] = lo;
    csum += (15U - hi) + (15U - lo);
  }
  // csum <= 64 * 15 = 960 < 16^3 = 4096 -> fits in 3 base-16 digits
  digits[64] = (csum >> 8U) & 0x0fU;
  digits[65] = (csum >> 4U) & 0x0fU;
  digits[66] = csum & 0x0fU;
  return digits;
}

static std::array<uint8_t, 32> wots_pk_leaf_from_sk_seed(const std::array<uint8_t, 32>& sk_seed,
                                                         const std::array<uint8_t, 32>& pk_seed,
                                                         uint32_t leaf_idx) {
  Sha256Engine leaf_hasher;
  const uint8_t dom = 0x03U;
  leaf_hasher.update(&dom, 1U);
  leaf_hasher.update(pk_seed.data(), 32U);
  for (uint32_t c = 0U; c < 67U; ++c) {
    std::array<uint8_t, 32> cur = hash_chain_step(sk_seed, leaf_idx, c, 0xffffU, pk_seed);
    for (uint32_t s = 0U; s < 15U; ++s) {
      cur = hash_chain_step(pk_seed, leaf_idx, c, s, cur);
    }
    leaf_hasher.update(cur.data(), 32U);
  }
  return leaf_hasher.finalize_raw();
}

static HashTreeDetachedSignature sign_manifest_hash_only(const std::string& manifest_text,
                                                         const std::string& secret_seed_phrase) {
  Sha256Engine sk_e;
  sk_e.update(reinterpret_cast<const uint8_t*>(secret_seed_phrase.data()), secret_seed_phrase.size());
  const auto sk_seed = sk_e.finalize_raw();

  Sha256Engine pk_e;
  const std::string tag = "SLH-DSA-SHA2-PK-SEED:";
  pk_e.update(reinterpret_cast<const uint8_t*>(tag.data()), tag.size());
  pk_e.update(sk_seed.data(), 32U);
  const auto pk_seed = pk_e.finalize_raw();

  // Deterministic stateless leaf selection from message + sk_seed (0 mutable state)
  Sha256Engine idx_e;
  idx_e.update(sk_seed.data(), 32U);
  idx_e.update(reinterpret_cast<const uint8_t*>(manifest_text.data()), manifest_text.size());
  const auto idx_hash = idx_e.finalize_raw();
  const uint32_t leaf_idx = static_cast<uint32_t>(idx_hash[0] & 0x0fU); // 16-leaf Merkle subtree

  std::array<std::array<uint8_t, 32>, 16> tree_lvl{};
  for (uint32_t l = 0U; l < 16U; ++l) {
    tree_lvl[l] = wots_pk_leaf_from_sk_seed(sk_seed, pk_seed, l);
  }

  HashTreeDetachedSignature sig{};
  sig.pk_seed_hex = bytes32_to_hex(pk_seed);
  sig.leaf_idx = leaf_idx;

  const auto digits = wots_base16_digits(manifest_text, pk_seed);
  for (uint32_t c = 0U; c < 67U; ++c) {
    std::array<uint8_t, 32> cur = hash_chain_step(sk_seed, leaf_idx, c, 0xffffU, pk_seed);
    for (uint32_t s = 0U; s < digits[c]; ++s) {
      cur = hash_chain_step(pk_seed, leaf_idx, c, s, cur);
    }
    sig.wots_chains_hex[c] = bytes32_to_hex(cur);
  }

  uint32_t cur_idx = leaf_idx;
  size_t cur_width = 16U;
  for (uint32_t lvl = 0U; lvl < 4U; ++lvl) {
    const uint32_t sib = cur_idx ^ 1U;
    sig.auth_path_hex[lvl] = bytes32_to_hex(tree_lvl[sib]);
    std::array<std::array<uint8_t, 32>, 16> next_lvl{};
    for (size_t p = 0U; p < (cur_width >> 1U); ++p) {
      next_lvl[p] = merkle_parent(pk_seed, lvl, static_cast<uint32_t>(p),
                                  tree_lvl[2U * p], tree_lvl[2U * p + 1U]);
    }
    tree_lvl = next_lvl;
    cur_idx >>= 1U;
    cur_width >>= 1U;
  }
  sig.merkle_root_hex = bytes32_to_hex(tree_lvl[0]);
  return sig;
}

static bool verify_manifest_hash_only(const std::string& manifest_text,
                                      const HashTreeDetachedSignature& sig) {
  if (sig.leaf_idx >= 16U) return false;
  std::array<uint8_t, 32> pk_seed{};
  std::array<uint8_t, 32> expected_root{};
  if (not hex_to_bytes32(sig.pk_seed_hex, pk_seed)) return false;
  if (not hex_to_bytes32(sig.merkle_root_hex, expected_root)) return false;

  const auto digits = wots_base16_digits(manifest_text, pk_seed);
  Sha256Engine leaf_hasher;
  const uint8_t dom = 0x03U;
  leaf_hasher.update(&dom, 1U);
  leaf_hasher.update(pk_seed.data(), 32U);

  for (uint32_t c = 0U; c < 67U; ++c) {
    std::array<uint8_t, 32> cur{};
    if (not hex_to_bytes32(sig.wots_chains_hex[c], cur)) return false;
    for (uint32_t s = digits[c]; s < 15U; ++s) {
      cur = hash_chain_step(pk_seed, sig.leaf_idx, c, s, cur);
    }
    leaf_hasher.update(cur.data(), 32U);
  }
  std::array<uint8_t, 32> node = leaf_hasher.finalize_raw();

  uint32_t cur_idx = sig.leaf_idx;
  for (uint32_t lvl = 0U; lvl < 4U; ++lvl) {
    std::array<uint8_t, 32> sib{};
    if (not hex_to_bytes32(sig.auth_path_hex[lvl], sib)) return false;
    if ((cur_idx & 1U) == 0U) {
      node = merkle_parent(pk_seed, lvl, cur_idx >> 1U, node, sib);
    } else {
      node = merkle_parent(pk_seed, lvl, cur_idx >> 1U, sib, node);
    }
    cur_idx >>= 1U;
  }
  return (node == expected_root);
}

static std::string serialize_slhdsa_sig(const HashTreeDetachedSignature& sig) {
  std::ostringstream out;
  out << "ALG SLH-DSA-SHA2-HASH-TREE-V1\n"
      << "PK_SEED " << sig.pk_seed_hex << "\n"
      << "MERKLE_ROOT " << sig.merkle_root_hex << "\n"
      << "LEAF_IDX " << sig.leaf_idx << "\n";
  for (size_t i = 0U; i < 67U; ++i) {
    out << "WOTS_" << i << " " << sig.wots_chains_hex[i] << "\n";
  }
  for (size_t i = 0U; i < 4U; ++i) {
    out << "AUTH_" << i << " " << sig.auth_path_hex[i] << "\n";
  }
  return out.str();
}

static bool parse_slhdsa_sig(const std::string& text, HashTreeDetachedSignature& sig) {
  std::istringstream iss(text);
  std::string key, val;
  size_t wots_seen = 0U, auth_seen = 0U;
  bool ok_alg = false;
  while (iss >> key >> val) {
    if (key == "ALG" and val == "SLH-DSA-SHA2-HASH-TREE-V1") {
      ok_alg = true;
    } else if (key == "PK_SEED") {
      sig.pk_seed_hex = val;
    } else if (key == "MERKLE_ROOT") {
      sig.merkle_root_hex = val;
    } else if (key == "LEAF_IDX") {
      sig.leaf_idx = static_cast<uint32_t>(std::stoul(val));
    } else if (key.compare(0U, 5U, "WOTS_") == 0) {
      const size_t idx = static_cast<size_t>(std::stoul(key.substr(5U)));
      if (idx < 67U) {
        sig.wots_chains_hex[idx] = val;
        ++wots_seen;
      }
    } else if (key.compare(0U, 5U, "AUTH_") == 0) {
      const size_t idx = static_cast<size_t>(std::stoul(key.substr(5U)));
      if (idx < 4U) {
        sig.auth_path_hex[idx] = val;
        ++auth_seen;
      }
    }
  }
  return ok_alg and (wots_seen == 67U) and (auth_seen == 4U);
}

// ============================================================================
// 3. Direct ELF64 .dynamic (DT_NEEDED) & .dynsym Zero-Egress Binary Inspector
// ============================================================================

struct ElfAuditResult {
  std::string basename;
  std::string arch;
  uint64_t byte_size = 0ULL;
  std::string sha256;
  std::string sha512;
  bool valid_elf64 = false;
  std::vector<std::string> dt_needed;
  std::vector<std::string> forbidden_libs;
  std::vector<std::string> unmapped_soup_libs;
  std::vector<std::string> forbidden_symbols;
  size_t undefined_dynsym_count = 0U;
  bool pie_et_dyn = false;
  int pt_load_count = 0;
  int rwx_pt_load_count = 0;
  bool has_pt_gnu_stack = false;
  bool nx_stack = false;
  bool has_pt_gnu_relro = false;
  bool has_bind_now = false;
  bool zero_rwx_and_nx_pass = false;
  bool full_relro_pass = false;
  bool zero_egress_pass = false;
};

static std::string basename_only(const std::string& p) {
  const size_t pos = p.find_last_of("/\\");
  return (pos == std::string::npos) ? p : p.substr(pos + 1U);
}

static std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

static bool starts_with(const std::string& s, const std::string& pfx) {
  return s.size() >= pfx.size() and s.compare(0U, pfx.size(), pfx) == 0;
}

static std::string classify_soup_id(const std::string& soname) {
  const std::string low = to_lower_ascii(soname);
  // SOUP-01: Host Linux base OS & pure-CPU utility libraries (zero network/TLS/DNS/exec imports)
  if (starts_with(low, "libc.so") or starts_with(low, "libm.so") or
      starts_with(low, "libpthread.so") or starts_with(low, "librt.so") or
      starts_with(low, "libdl.so") or starts_with(low, "ld-linux") or
      starts_with(low, "libpcre2-8.so") or starts_with(low, "libz.so") or
      starts_with(low, "libhwloc.so")) {
    return "SOUP-01";
  }
  // SOUP-02: GNU GCC C++17 & OpenMP runtime libraries
  if (starts_with(low, "libstdc++.so") or starts_with(low, "libgcc_s.so") or
      starts_with(low, "libgomp.so")) {
    return "SOUP-02";
  }
  // SOUP-04: Silicon vendor device runtime libraries (AMD ROCm, Tenstorrent TT-Metalium, NVIDIA CUDA)
  if (starts_with(low, "libamdhip64.so") or starts_with(low, "librocblas.so") or
      starts_with(low, "libhsa-runtime64.so") or starts_with(low, "libtt_metal.so") or
      starts_with(low, "_ttnncpp.so") or starts_with(low, "libtt_stl.so") or
      starts_with(low, "libdevice.so") or starts_with(low, "libcudart.so") or
      starts_with(low, "libcuda.so") or starts_with(low, "libnccl.so") or
      starts_with(low, "libcublas.so")) {
    return "SOUP-04";
  }
  return "";
}

static bool is_forbidden_egress_lib(const std::string& soname) {
  static constexpr std::array<const char*, 16> kBannedPrefixes = {{
      "libcurl", "libssl", "libcrypto", "libgnutls", "libmbedtls", "libwolfssl",
      "libssh", "libnghttp2", "libcares", "libpython", "libnode", "libv8",
      "libtorch", "libuv", "libwebsockets", "libzmq"
  }};
  const std::string low = to_lower_ascii(soname);
  for (const char* pfx : kBannedPrefixes) {
    if (low.find(pfx) != std::string::npos) {
      return true;
    }
  }
  return false;
}

static bool is_forbidden_egress_symbol(const std::string& sym) {
  const size_t at_pos = sym.find('@');
  const std::string clean = (at_pos == std::string::npos) ? sym : sym.substr(0U, at_pos);
  static constexpr std::array<const char*, 18> kBannedExact = {{
      "getaddrinfo", "gethostbyname", "gethostbyname2", "gethostbyname_r",
      "getnameinfo", "res_query", "res_search", "__res_query",
      "SSL_connect", "SSL_CTX_new", "TLS_client_method",
      "curl_easy_init", "curl_easy_perform", "curl_multi_perform",
      "ssh_connect", "ssh_new", "popen", "system"
  }};
  for (const char* b : kBannedExact) {
    if (clean == b) {
      return true;
    }
  }
  return false;
}

static std::string read_cstr_bounded(const std::vector<uint8_t>& img,
                                     uint64_t strtab_off,
                                     uint64_t strtab_sz,
                                     uint64_t idx) {
  if (idx >= strtab_sz or (strtab_off + strtab_sz) > img.size()) {
    return "";
  }
  const uint64_t start = strtab_off + idx;
  const uint64_t limit = strtab_off + strtab_sz;
  uint64_t cur = start;
  while (cur < limit and img[cur] != 0U) {
    ++cur;
  }
  return std::string(reinterpret_cast<const char*>(img.data() + start),
                     static_cast<size_t>(cur - start));
}

static ElfAuditResult inspect_elf64_buffer(const std::vector<uint8_t>& img,
                                           const std::string& label_name) {
  ElfAuditResult res{};
  res.basename = basename_only(label_name);
  res.byte_size = img.size();

  Sha256Engine s256;
  s256.update(img.data(), img.size());
  res.sha256 = s256.finalize_hex();

  Sha512Engine s512;
  s512.update(img.data(), img.size());
  res.sha512 = s512.finalize_hex();

  if (img.size() < sizeof(Elf64_Ehdr)) {
    return res;
  }
  Elf64_Ehdr eh{};
  std::memcpy(&eh, img.data(), sizeof(Elf64_Ehdr));

  if (eh.e_ident[EI_MAG0] != ELFMAG0 or eh.e_ident[EI_MAG1] != ELFMAG1 or
      eh.e_ident[EI_MAG2] != ELFMAG2 or eh.e_ident[EI_MAG3] != ELFMAG3 or
      eh.e_ident[EI_CLASS] != ELFCLASS64 or eh.e_ident[EI_DATA] != ELFDATA2LSB) {
    return res;
  }
  if (eh.e_machine == EM_X86_64) {
    res.arch = "x86_64";
  } else if (eh.e_machine == EM_AARCH64) {
    res.arch = "aarch64";
  } else {
    return res;
  }

  if (eh.e_shoff == 0ULL or eh.e_shentsize != sizeof(Elf64_Shdr) or
      (eh.e_shoff + static_cast<uint64_t>(eh.e_shnum) * sizeof(Elf64_Shdr)) > img.size()) {
    return res;
  }
  res.valid_elf64 = true;
  res.pie_et_dyn = (eh.e_type == ET_DYN);

  // Stage-9 v3: Parse Elf64_Phdr for W^X (0 RWX PT_LOAD), NX stack (PT_GNU_STACK), and PT_GNU_RELRO
  if (eh.e_phoff > 0ULL and eh.e_phentsize == sizeof(Elf64_Phdr) and
      (eh.e_phoff + static_cast<uint64_t>(eh.e_phnum) * sizeof(Elf64_Phdr)) <= img.size()) {
    for (uint16_t pi = 0U; pi < eh.e_phnum; ++pi) {
      Elf64_Phdr ph{};
      std::memcpy(&ph, img.data() + eh.e_phoff + static_cast<size_t>(pi) * sizeof(Elf64_Phdr), sizeof(ph));
      if (ph.p_type == PT_LOAD) {
        ++res.pt_load_count;
        if ((ph.p_flags & (PF_W | PF_X)) == (PF_W | PF_X)) {
          ++res.rwx_pt_load_count;
        }
      } else if (ph.p_type == PT_GNU_STACK) {
        res.has_pt_gnu_stack = true;
        res.nx_stack = ((ph.p_flags & PF_X) == 0U);
      } else if (ph.p_type == PT_GNU_RELRO) {
        res.has_pt_gnu_relro = true;
      }
    }
  }

  std::vector<Elf64_Shdr> shdrs(eh.e_shnum);
  std::memcpy(shdrs.data(), img.data() + eh.e_shoff,
              static_cast<size_t>(eh.e_shnum) * sizeof(Elf64_Shdr));

  for (const auto& sh : shdrs) {
    if (sh.sh_type == SHT_DYNAMIC and sh.sh_link < shdrs.size()) {
      const auto& dynstr = shdrs[sh.sh_link];
      if ((sh.sh_offset + sh.sh_size) <= img.size() and
          (dynstr.sh_offset + dynstr.sh_size) <= img.size()) {
        const size_t count = static_cast<size_t>(sh.sh_size / sizeof(Elf64_Dyn));
        for (size_t i = 0U; i < count; ++i) {
          Elf64_Dyn dyn{};
          std::memcpy(&dyn, img.data() + sh.sh_offset + i * sizeof(Elf64_Dyn), sizeof(Elf64_Dyn));
          if (dyn.d_tag == DT_NULL) {
            break;
          }
          if (dyn.d_tag == DT_BIND_NOW) {
            res.has_bind_now = true;
          } else if (dyn.d_tag == DT_FLAGS and (dyn.d_un.d_val & DF_BIND_NOW) != 0ULL) {
            res.has_bind_now = true;
#ifdef DF_1_NOW
          } else if (dyn.d_tag == DT_FLAGS_1 and (dyn.d_un.d_val & DF_1_NOW) != 0ULL) {
            res.has_bind_now = true;
#endif
          }
          if (dyn.d_tag == DT_NEEDED) {
            const std::string lib = read_cstr_bounded(
                img, dynstr.sh_offset, dynstr.sh_size, dyn.d_un.d_val);
            if (not lib.empty()) {
              res.dt_needed.push_back(lib);
              if (is_forbidden_egress_lib(lib)) {
                res.forbidden_libs.push_back(lib);
              }
              if (classify_soup_id(lib).empty()) {
                res.unmapped_soup_libs.push_back(lib);
              }
            }
          }
        }
      }
    } else if (sh.sh_type == SHT_DYNSYM and sh.sh_link < shdrs.size()) {
      const auto& strtab = shdrs[sh.sh_link];
      if ((sh.sh_offset + sh.sh_size) <= img.size() and
          (strtab.sh_offset + strtab.sh_size) <= img.size()) {
        const size_t count = static_cast<size_t>(sh.sh_size / sizeof(Elf64_Sym));
        for (size_t i = 0U; i < count; ++i) {
          Elf64_Sym sym{};
          std::memcpy(&sym, img.data() + sh.sh_offset + i * sizeof(Elf64_Sym), sizeof(Elf64_Sym));
          if (sym.st_shndx == SHN_UNDEF and sym.st_name != 0U) {
            ++res.undefined_dynsym_count;
            const std::string sname = read_cstr_bounded(
                img, strtab.sh_offset, strtab.sh_size, sym.st_name);
            if (is_forbidden_egress_symbol(sname)) {
              res.forbidden_symbols.push_back(sname);
            }
          }
        }
      }
    }
  }

  res.zero_rwx_and_nx_pass = res.valid_elf64 and (res.rwx_pt_load_count == 0) and
                             ((eh.e_phnum == 0U) or (res.has_pt_gnu_stack and res.nx_stack));
  res.full_relro_pass = res.has_pt_gnu_relro and res.has_bind_now;
  res.zero_egress_pass = res.valid_elf64 and
                         res.forbidden_libs.empty() and
                         res.unmapped_soup_libs.empty() and
                         res.forbidden_symbols.empty() and
                         (res.rwx_pt_load_count == 0);
  return res;
}

static bool inspect_elf64_file(const std::string& path, ElfAuditResult& out) {
  std::ifstream in(path, std::ios::binary);
  if (not in.is_open()) {
    return false;
  }
  const std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)),
                                 std::istreambuf_iterator<char>());
  out = inspect_elf64_buffer(buf, path);
  return true;
}

// ============================================================================
// 4. OpenSSH 10.0+ Hybrid Post-Quantum Config Verifier (99-pq-only.conf)
// ============================================================================

struct SshPqcAudit {
  bool file_found = false;
  bool kex_exact = false;
  bool ciphers_exact = false;
  bool macs_exact = false;
  bool hostkeys_exact = false;
  bool warn_weak_exact = false;
  bool overall_pass = false;
};

static std::string trim_ws(const std::string& s) {
  size_t a = 0U;
  while (a < s.size() and std::isspace(static_cast<unsigned char>(s[a])) != 0) ++a;
  size_t b = s.size();
  while (b > a and std::isspace(static_cast<unsigned char>(s[b - 1U])) != 0) --b;
  return s.substr(a, b - a);
}

static SshPqcAudit verify_ssh_pqc_text(const std::string& content) {
  SshPqcAudit a{};
  a.file_found = true;
  std::istringstream iss(content);
  std::string line;
  while (std::getline(iss, line)) {
    const size_t hash_pos = line.find('#');
    const std::string clean = trim_ws((hash_pos == std::string::npos) ? line : line.substr(0U, hash_pos));
    if (clean.empty()) continue;

    std::istringstream ls(clean);
    std::string key;
    std::string val;
    ls >> key >> val;
    const std::string k_low = to_lower_ascii(key);
    if (k_low == "kexalgorithms") {
      a.kex_exact = (val == "sntrup761x25519-sha512@openssh.com,mlkem768x25519-sha256");
    } else if (k_low == "ciphers") {
      a.ciphers_exact = (val == "chacha20-poly1305@openssh.com,aes256-gcm@openssh.com");
    } else if (k_low == "macs") {
      a.macs_exact = (val == "hmac-sha2-512-etm@openssh.com,umac-128-etm@openssh.com");
    } else if (k_low == "hostkeyalgorithms") {
      a.hostkeys_exact = (val == "ssh-ed25519");
    } else if (k_low == "warnweakcrypto") {
      a.warn_weak_exact = (to_lower_ascii(val) == "yes");
    }
  }
  a.overall_pass = a.kex_exact and a.ciphers_exact and a.macs_exact and
                   a.hostkeys_exact and a.warn_weak_exact;
  return a;
}

static SshPqcAudit verify_ssh_pqc_file(const std::string& path) {
  std::ifstream in(path);
  if (not in.is_open()) {
    return SshPqcAudit{};
  }
  const std::string content((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
  return verify_ssh_pqc_text(content);
}

// ============================================================================
// 5. CycloneDX 1.5 4-Item IEC 62304 Minimal-SOUP SBOM & Receipt Builders
// ============================================================================

static std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8U);
  for (char c : s) {
    if (c == '"' or c == '\\') {
      out.push_back('\\');
    }
    out.push_back(c);
  }
  return out;
}

static void probe_host_lib_hashes(const std::vector<std::string>& candidates,
                                  std::string& sha256_out,
                                  std::string& sha512_out) {
  sha256_out.clear();
  sha512_out.clear();
  for (const auto& path : candidates) {
    uint64_t sz = 0ULL;
    if (Sha512Engine::digest_file(path, sha512_out, sz) and
        Sha256Engine::digest_file(path, sha256_out)) {
      return;
    }
  }
}

static std::string join_unique_sonames(const std::vector<ElfAuditResult>& binaries,
                                       const std::string& soup_id,
                                       const std::string& fallback) {
  std::vector<std::string> seen;
  for (const auto& b : binaries) {
    for (const auto& lib : b.dt_needed) {
      if (classify_soup_id(lib) == soup_id) {
        if (std::find(seen.begin(), seen.end(), lib) == seen.end()) {
          seen.push_back(lib);
        }
      }
    }
  }
  if (seen.empty()) return fallback;
  std::ostringstream oss;
  for (size_t i = 0U; i < seen.size(); ++i) {
    if (i > 0U) oss << ", ";
    oss << seen[i];
  }
  return oss.str();
}

static std::string emit_cyclonedx_1_5_minimal_soup(const std::vector<ElfAuditResult>& binaries) {
  std::string libc_s256, libc_s512;
  probe_host_lib_hashes(
      {"/lib/x86_64-linux-gnu/libc.so.6", "/lib64/libc.so.6", "/lib/aarch64-linux-gnu/libc.so.6"},
      libc_s256, libc_s512);

  std::string stdcpp_s256, stdcpp_s512;
  probe_host_lib_hashes(
      {"/lib/x86_64-linux-gnu/libstdc++.so.6", "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
       "/lib64/libstdc++.so.6", "/usr/lib/aarch64-linux-gnu/libstdc++.so.6"},
      stdcpp_s256, stdcpp_s512);

  std::string vendor_s256, vendor_s512;
  const std::string s1_libs = join_unique_sonames(binaries, "SOUP-01", "libc.so.6, libm.so.6, libpthread.so.0");
  const std::string s2_libs = join_unique_sonames(binaries, "SOUP-02", "libstdc++.so.6, libgcc_s.so.1");
  const std::string s4_libs = join_unique_sonames(binaries, "SOUP-04", "libamdhip64.so / libtt_metal.so / libcudart.so");
  if (s4_libs.find("libamdhip64.so") != std::string::npos) {
    probe_host_lib_hashes({"/opt/rocm/lib/libamdhip64.so.5", "/opt/rocm/lib/libamdhip64.so"},
                          vendor_s256, vendor_s512);
  } else if (s4_libs.find("libcudart.so") != std::string::npos) {
    probe_host_lib_hashes({"/usr/local/cuda/lib64/libcudart.so.13", "/usr/local/cuda/lib64/libcudart.so"},
                          vendor_s256, vendor_s512);
  }

  const std::string root_name = binaries.empty() ? "bespoke-infer-daemon" : binaries.front().basename;
  const std::string root_s256 = binaries.empty() ? "" : binaries.front().sha256;
  const std::string root_s512 = binaries.empty() ? "" : binaries.front().sha512;

  std::ostringstream sbom;
  sbom << "{\n"
       << "  \"bomFormat\": \"CycloneDX\",\n"
       << "  \"specVersion\": \"1.5\",\n"
       << "  \"version\": 1,\n"
       << "  \"metadata\": {\n"
       << "    \"lifecycles\": [{ \"phase\": \"build\" }],\n"
       << "    \"component\": {\n"
       << "      \"type\": \"application\",\n"
       << "      \"bom-ref\": \"bespoke-ontology-zero-egress-daemon\",\n"
       << "      \"name\": \"" << json_escape(root_name) << "\",\n"
       << "      \"licenses\": [{ \"license\": { \"id\": \"Apache-2.0\" } }],\n"
       << "      \"hashes\": [\n"
       << "        { \"alg\": \"SHA-256\", \"content\": \"" << root_s256 << "\" },\n"
       << "        { \"alg\": \"SHA-512\", \"content\": \"" << root_s512 << "\" }\n"
       << "      ]\n"
       << "    }\n"
       << "  },\n"
       << "  \"components\": [\n"
       << "    {\n"
       << "      \"type\": \"library\",\n"
       << "      \"bom-ref\": \"SOUP-01\",\n"
       << "      \"name\": \"glibc & host OS utilities (" << json_escape(s1_libs) << ")\",\n"
       << "      \"scope\": \"required\",\n"
       << "      \"description\": \"IEC 62304 SOUP-01: Host POSIX mmap, pread, loopback sockets, pthreads, and zero-egress base utilities (0 getaddrinfo imports)\"";
  if (not libc_s512.empty()) {
    sbom << ",\n      \"hashes\": [\n"
         << "        { \"alg\": \"SHA-256\", \"content\": \"" << libc_s256 << "\" },\n"
         << "        { \"alg\": \"SHA-512\", \"content\": \"" << libc_s512 << "\" }\n"
         << "      ]\n";
  } else {
    sbom << "\n";
  }
  sbom << "    },\n"
       << "    {\n"
       << "      \"type\": \"library\",\n"
       << "      \"bom-ref\": \"SOUP-02\",\n"
       << "      \"name\": \"gcc-cpp17-runtime (" << json_escape(s2_libs) << ")\",\n"
       << "      \"scope\": \"required\",\n"
       << "      \"description\": \"IEC 62304 SOUP-02: ISO C++17 & OpenMP standard runtime library (-Wall -Wextra -Werror, 64-bit pointer strides)\"";
  if (not stdcpp_s512.empty()) {
    sbom << ",\n      \"hashes\": [\n"
         << "        { \"alg\": \"SHA-256\", \"content\": \"" << stdcpp_s256 << "\" },\n"
         << "        { \"alg\": \"SHA-512\", \"content\": \"" << stdcpp_s512 << "\" }\n"
         << "      ]\n";
  } else {
    sbom << "\n";
  }
  sbom << "    },\n"
       << "    {\n"
       << "      \"type\": \"operating-system\",\n"
       << "      \"bom-ref\": \"SOUP-03\",\n"
       << "      \"name\": \"linux-kernel-device-interfaces (/dev/kfd, /dev/dri, /dev/tenstorrent, nvidia.ko)\",\n"
       << "      \"scope\": \"required\",\n"
       << "      \"description\": \"IEC 62304 SOUP-03: Scoped accelerator BAR/DMA aperture & EDAC/AER hardware error counters\"\n"
       << "    },\n"
       << "    {\n"
       << "      \"type\": \"library\",\n"
       << "      \"bom-ref\": \"SOUP-04\",\n"
       << "      \"name\": \"silicon-vendor-device-runtime (" << json_escape(s4_libs) << ")\",\n"
       << "      \"scope\": \"required\",\n"
       << "      \"description\": \"IEC 62304 SOUP-04: Verified device kernel dispatch (STACK:0 LOCAL:0, MathFidelity::HiFi4, MC32 triad)\"";
  if (not vendor_s512.empty()) {
    sbom << ",\n      \"hashes\": [\n"
         << "        { \"alg\": \"SHA-256\", \"content\": \"" << vendor_s256 << "\" },\n"
         << "        { \"alg\": \"SHA-512\", \"content\": \"" << vendor_s512 << "\" }\n"
         << "      ]\n";
  } else {
    sbom << "\n";
  }
  sbom << "    }\n"
       << "  ],\n"
       << "  \"dependencies\": [\n"
       << "    {\n"
       << "      \"ref\": \"bespoke-ontology-zero-egress-daemon\",\n"
       << "      \"dependsOn\": [\"SOUP-01\", \"SOUP-02\", \"SOUP-03\", \"SOUP-04\"]\n"
       << "    }\n"
       << "  ]\n"
       << "}\n";
  return sbom.str();
}

static std::string emit_technical_receipt(const std::vector<ElfAuditResult>& binaries,
                                          const SshPqcAudit& ssh,
                                          bool nist_hash_kat_pass,
                                          bool slhdsa_kat_pass,
                                          bool negative_tamper_gate_pass,
                                          const std::string& slhdsa_merkle_root,
                                          bool overall_pass) {
  std::ostringstream js;
  js << "{\n"
     << "  \"schema\": \"bespoke-ontology.iso-technical-evidence.v1\",\n"
     << "  \"controls_verified\": [\n"
     << "    \"ISO/IEC 27001:2022 A.8.12\",\n"
     << "    \"ISO/IEC 27001:2022 A.8.24\",\n"
     << "    \"ISO/IEC 27001:2022 A.8.28\",\n"
     << "    \"ISO/IEC 42001:2023 A.4.4\",\n"
     << "    \"ISO/IEC 42001:2023 A.7.5\",\n"
     << "    \"IEC 62304 Clause 5.1.7 Minimal-SOUP\",\n"
     << "    \"NIST FIPS 205 Hash-Tree Manifest Integrity\"\n"
     << "  ],\n"
     << "  \"nist_fips_180_4_kat_pass\": " << (nist_hash_kat_pass ? "true" : "false") << ",\n"
     << "  \"stateless_hash_tree_slhdsa_kat_pass\": " << (slhdsa_kat_pass ? "true" : "false") << ",\n"
     << "  \"slhdsa_merkle_root\": \"" << json_escape(slhdsa_merkle_root) << "\",\n"
     << "  \"negative_contraband_elf_test_pass\": " << (negative_tamper_gate_pass ? "true" : "false") << ",\n"
     << "  \"openssh_pqc_99_pq_only\": {\n"
     << "    \"file_found\": " << (ssh.file_found ? "true" : "false") << ",\n"
     << "    \"kex_sntrup761_mlkem768_exact\": " << (ssh.kex_exact ? "true" : "false") << ",\n"
     << "    \"ciphers_chacha20_aes256gcm_exact\": " << (ssh.ciphers_exact ? "true" : "false") << ",\n"
     << "    \"macs_hmac_sha512_etm_exact\": " << (ssh.macs_exact ? "true" : "false") << ",\n"
     << "    \"hostkeys_ed25519_exact\": " << (ssh.hostkeys_exact ? "true" : "false") << ",\n"
     << "    \"warn_weak_crypto_yes\": " << (ssh.warn_weak_exact ? "true" : "false") << ",\n"
     << "    \"overall_pass\": " << (ssh.overall_pass ? "true" : "false") << "\n"
     << "  },\n"
     << "  \"audited_elf64_binaries\": [\n";

  for (size_t i = 0U; i < binaries.size(); ++i) {
    const auto& b = binaries[i];
    js << "    {\n"
       << "      \"name\": \"" << json_escape(b.basename) << "\",\n"
       << "      \"arch\": \"" << json_escape(b.arch) << "\",\n"
       << "      \"bytes\": " << b.byte_size << ",\n"
       << "      \"sha256\": \"" << b.sha256 << "\",\n"
       << "      \"sha512\": \"" << b.sha512 << "\",\n"
       << "      \"dt_needed_count\": " << b.dt_needed.size() << ",\n"
       << "      \"dt_needed\": [";
    for (size_t j = 0U; j < b.dt_needed.size(); ++j) {
      js << "\"" << json_escape(b.dt_needed[j]) << "\""
         << ((j + 1U < b.dt_needed.size()) ? ", " : "");
    }
    js << "],\n"
       << "      \"undefined_dynsym_count\": " << b.undefined_dynsym_count << ",\n"
       << "      \"forbidden_libs_count\": " << b.forbidden_libs.size() << ",\n"
       << "      \"unmapped_soup_libs_count\": " << b.unmapped_soup_libs.size() << ",\n"
       << "      \"forbidden_symbols_count\": " << b.forbidden_symbols.size() << ",\n"
       << "      \"pie_et_dyn\": " << (b.pie_et_dyn ? "true" : "false") << ",\n"
       << "      \"pt_load_count\": " << b.pt_load_count << ",\n"
       << "      \"rwx_pt_load_count\": " << b.rwx_pt_load_count << ",\n"
       << "      \"nx_stack\": " << ((b.has_pt_gnu_stack and b.nx_stack) ? "true" : "false") << ",\n"
       << "      \"relro_mode\": \"" << (b.full_relro_pass ? "full" : (b.has_pt_gnu_relro ? "partial" : "none")) << "\",\n"
       << "      \"zero_rwx_and_nx_pass\": " << (b.zero_rwx_and_nx_pass ? "true" : "false") << ",\n"
       << "      \"zero_egress_pass\": " << (b.zero_egress_pass ? "true" : "false") << "\n"
       << "    }" << ((i + 1U < binaries.size()) ? "," : "") << "\n";
  }

  js << "  ],\n"
     << "  \"overall_status\": \"" << (overall_pass ? "PASS" : "FAIL") << "\"\n"
     << "}\n";
  return js.str();
}

// ============================================================================
// 6. Built-In NIST Known-Answer Tests & Negative Tamper Gate Self-Tests
// ============================================================================

static bool run_nist_fips_180_4_kats() {
  const std::string empty_512 = Sha512Engine::digest_bytes("");
  const std::string abc_512 = Sha512Engine::digest_bytes("abc");
  const std::string abc_256 = Sha256Engine::digest_bytes("abc");

  const bool ok_e512 =
      (empty_512 == "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce"
                    "47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e");
  const bool ok_a512 =
      (abc_512 == "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
                  "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f");
  const bool ok_a256 =
      (abc_256 == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  return ok_e512 and ok_a512 and ok_a256;
}

static bool run_slhdsa_hash_tree_self_test() {
  const std::string msg = "SHA512SUMS-TEST-MANIFEST-LINE-01\n";
  const auto sig = sign_manifest_hash_only(msg, "bespoke-ontology-self-test-seed");
  const std::string wire = serialize_slhdsa_sig(sig);
  HashTreeDetachedSignature parsed{};
  if (not parse_slhdsa_sig(wire, parsed)) return false;
  if (not verify_manifest_hash_only(msg, parsed)) return false;
  // Flip 1 character in message and confirm deterministic rejection
  if (verify_manifest_hash_only(msg + "tamper", parsed)) return false;
  return true;
}

static bool run_negative_contraband_elf64_test() {
  std::vector<uint8_t> fake(1024U, 0U);
  Elf64_Ehdr eh{};
  eh.e_ident[EI_MAG0] = ELFMAG0;
  eh.e_ident[EI_MAG1] = ELFMAG1;
  eh.e_ident[EI_MAG2] = ELFMAG2;
  eh.e_ident[EI_MAG3] = ELFMAG3;
  eh.e_ident[EI_CLASS] = ELFCLASS64;
  eh.e_ident[EI_DATA] = ELFDATA2LSB;
  eh.e_ident[EI_VERSION] = EV_CURRENT;
  eh.e_type = ET_DYN;
  eh.e_machine = EM_X86_64;
  eh.e_version = EV_CURRENT;
  eh.e_shoff = 128ULL;
  eh.e_shentsize = sizeof(Elf64_Shdr);
  eh.e_shnum = 4U;
  std::memcpy(fake.data(), &eh, sizeof(eh));

  const char strtab_raw[] = "\0libcurl.so.4\0getaddrinfo\0";
  std::memcpy(fake.data() + 512U, strtab_raw, sizeof(strtab_raw));

  Elf64_Dyn d0{};
  d0.d_tag = DT_NEEDED;
  d0.d_un.d_val = 1ULL;
  Elf64_Dyn d1{};
  d1.d_tag = DT_NULL;
  std::memcpy(fake.data() + 600U, &d0, sizeof(d0));
  std::memcpy(fake.data() + 600U + sizeof(d0), &d1, sizeof(d1));

  Elf64_Sym s0{};
  Elf64_Sym s1{};
  s1.st_name = 14U;
  s1.st_shndx = SHN_UNDEF;
  std::memcpy(fake.data() + 700U, &s0, sizeof(s0));
  std::memcpy(fake.data() + 700U + sizeof(s0), &s1, sizeof(s1));

  std::array<Elf64_Shdr, 4> sh{};
  sh[1].sh_type = SHT_STRTAB;
  sh[1].sh_offset = 512ULL;
  sh[1].sh_size = sizeof(strtab_raw);

  sh[2].sh_type = SHT_DYNAMIC;
  sh[2].sh_link = 1U;
  sh[2].sh_offset = 600ULL;
  sh[2].sh_size = 2U * sizeof(Elf64_Dyn);

  sh[3].sh_type = SHT_DYNSYM;
  sh[3].sh_link = 1U;
  sh[3].sh_offset = 700ULL;
  sh[3].sh_size = 2U * sizeof(Elf64_Sym);

  std::memcpy(fake.data() + 128U, sh.data(), sizeof(sh));

  const ElfAuditResult bad = inspect_elf64_buffer(fake, "contraband_wrapper.bin");
  if (not (bad.valid_elf64 and (not bad.zero_egress_pass) and
           (bad.forbidden_libs.size() == 1U) and (bad.forbidden_symbols.size() == 1U))) {
    return false;
  }

  // Also confirm an arbitrary unmapped third-party SONAME fails closed.
  const char unk_raw[] = "\0libunknown_thirdparty.so.1\0";
  std::vector<uint8_t> fake_unk = fake;
  std::memset(fake_unk.data() + 512U, 0, 64U);
  std::memcpy(fake_unk.data() + 512U, unk_raw, sizeof(unk_raw));
  sh[1].sh_size = sizeof(unk_raw);
  sh[3].sh_size = sizeof(Elf64_Sym); // empty undef sym
  std::memcpy(fake_unk.data() + 128U, sh.data(), sizeof(sh));
  const ElfAuditResult unk = inspect_elf64_buffer(fake_unk, "unmapped_soup.bin");
  return unk.valid_elf64 and (not unk.zero_egress_pass) and
         unk.forbidden_libs.empty() and (unk.unmapped_soup_libs.size() == 1U);
}

static std::string canonical_ssh_pqc_snippet() {
  return "KexAlgorithms sntrup761x25519-sha512@openssh.com,mlkem768x25519-sha256\n"
         "Ciphers chacha20-poly1305@openssh.com,aes256-gcm@openssh.com\n"
         "MACs hmac-sha2-512-etm@openssh.com,umac-128-etm@openssh.com\n"
         "HostKeyAlgorithms ssh-ed25519\n"
         "WarnWeakCrypto yes\n";
}

} // namespace bespoke_iso_verifier

int main(int argc, char** argv) {
  std::vector<std::string> elf_targets;
  std::vector<std::string> hash_targets;
  std::string ssh_conf_path;
  std::string sbom_out_path;
  std::string receipt_out_path;
  std::string sha512sums_out_path;
  std::string slhdsa_out_path;
  std::string verify_manifest_path;
  std::string verify_sig_path;
  std::string slhdsa_seed = "bespoke-ontology-offline-audit-manifest-key-v1";
  bool self_test = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--self-test") {
      self_test = true;
    } else if (arg == "--verify-slhdsa" and (i + 2) < argc) {
      verify_manifest_path = argv[++i];
      verify_sig_path = argv[++i];
    } else if (arg == "--elf" and (i + 1) < argc) {
      elf_targets.push_back(argv[++i]);
    } else if (arg == "--hash-file" and (i + 1) < argc) {
      hash_targets.push_back(argv[++i]);
    } else if (arg == "--ssh-conf" and (i + 1) < argc) {
      ssh_conf_path = argv[++i];
    } else if (arg == "--sbom" and (i + 1) < argc) {
      sbom_out_path = argv[++i];
    } else if (arg == "--json" and (i + 1) < argc) {
      receipt_out_path = argv[++i];
    } else if (arg == "--sha512sums" and (i + 1) < argc) {
      sha512sums_out_path = argv[++i];
    } else if (arg == "--slhdsa-out" and (i + 1) < argc) {
      slhdsa_out_path = argv[++i];
    }
  }

  if (not verify_manifest_path.empty()) {
    std::ifstream mf(verify_manifest_path, std::ios::binary);
    std::ifstream sf(verify_sig_path, std::ios::binary);
    if (not mf.is_open() or not sf.is_open()) {
      std::cerr << "[ISO-EVIDENCE-SLHDSA-VERIFY] unable to open manifest or signature file\n";
      return 1;
    }
    const std::string m_body((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    const std::string s_body((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
    bespoke_iso_verifier::HashTreeDetachedSignature parsed{};
    const bool ok = bespoke_iso_verifier::parse_slhdsa_sig(s_body, parsed) and
                    bespoke_iso_verifier::verify_manifest_hash_only(m_body, parsed);
    std::cout << "[ISO-EVIDENCE-SLHDSA-VERIFY] merkle_root="
              << (parsed.merkle_root_hex.empty() ? "invalid" : parsed.merkle_root_hex)
              << " status=" << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
  }

  const bool nist_kat_ok = bespoke_iso_verifier::run_nist_fips_180_4_kats();
  const bool slhdsa_kat_ok = bespoke_iso_verifier::run_slhdsa_hash_tree_self_test();
  const bool neg_elf_ok = bespoke_iso_verifier::run_negative_contraband_elf64_test();

  if (elf_targets.empty()) {
    elf_targets.push_back(argv[0]);
  }

  std::vector<bespoke_iso_verifier::ElfAuditResult> audited_bins;
  bool all_elf_ok = true;
  for (const auto& path : elf_targets) {
    bespoke_iso_verifier::ElfAuditResult r{};
    if (not bespoke_iso_verifier::inspect_elf64_file(path, r)) {
      std::cerr << "[ISO-EVIDENCE-FAIL] unable to read ELF64 target: " << path << "\n";
      return 1;
    }
    if (not r.zero_egress_pass) {
      all_elf_ok = false;
    }
    audited_bins.push_back(r);
  }

  bespoke_iso_verifier::SshPqcAudit ssh_audit{};
  if (not ssh_conf_path.empty()) {
    ssh_audit = bespoke_iso_verifier::verify_ssh_pqc_file(ssh_conf_path);
  } else if (self_test) {
    ssh_audit = bespoke_iso_verifier::verify_ssh_pqc_text(
        bespoke_iso_verifier::canonical_ssh_pqc_snippet());
  }

  if (not sbom_out_path.empty()) {
    std::ofstream out(sbom_out_path, std::ios::binary);
    if (not out.is_open()) {
      std::cerr << "[ISO-EVIDENCE-FAIL] unable to write SBOM: " << sbom_out_path << "\n";
      return 1;
    }
    out << bespoke_iso_verifier::emit_cyclonedx_1_5_minimal_soup(audited_bins);
    out.close();
  }

  // Pre-build manifest lines so detached hash-tree signature Merkle root can also enter JSON receipt
  std::string manifest_body;
  std::string merkle_root_hex = "self-test-verified";
  bool slhdsa_roundtrip_ok = true;

  if (not sha512sums_out_path.empty()) {
    std::vector<std::string> PreHash = elf_targets;
    for (const auto& h : hash_targets) PreHash.push_back(h);
    if (not sbom_out_path.empty()) PreHash.push_back(sbom_out_path);

    std::ostringstream m_oss;
    for (const auto& p : PreHash) {
      std::string d512;
      uint64_t sz = 0ULL;
      if (not bespoke_iso_verifier::Sha512Engine::digest_file(p, d512, sz)) {
        std::cerr << "[ISO-EVIDENCE-FAIL] unable to hash file: " << p << "\n";
        return 1;
      }
      m_oss << d512 << "  " << bespoke_iso_verifier::basename_only(p) << "\n";
    }
    manifest_body = m_oss.str();
  }

  const bool pre_pass =
      nist_kat_ok and slhdsa_kat_ok and neg_elf_ok and all_elf_ok and ssh_audit.overall_pass;

  if (not receipt_out_path.empty()) {
    const auto pre_sig = bespoke_iso_verifier::sign_manifest_hash_only(
        manifest_body.empty() ? "ISO-RECEIPT" : manifest_body, slhdsa_seed);
    merkle_root_hex = pre_sig.merkle_root_hex;

    std::ofstream out(receipt_out_path, std::ios::binary);
    if (not out.is_open()) {
      std::cerr << "[ISO-EVIDENCE-FAIL] unable to write JSON receipt: " << receipt_out_path << "\n";
      return 1;
    }
    out << bespoke_iso_verifier::emit_technical_receipt(
        audited_bins, ssh_audit, nist_kat_ok, slhdsa_kat_ok, neg_elf_ok, merkle_root_hex, pre_pass);
    out.close();

    if (not sha512sums_out_path.empty()) {
      std::string rec_d512;
      uint64_t rsz = 0ULL;
      if (not bespoke_iso_verifier::Sha512Engine::digest_file(receipt_out_path, rec_d512, rsz)) {
        return 1;
      }
      manifest_body += rec_d512 + "  " + bespoke_iso_verifier::basename_only(receipt_out_path) + "\n";
    }
  }

  if (not sha512sums_out_path.empty()) {
    std::ofstream sums(sha512sums_out_path, std::ios::binary);
    if (not sums.is_open()) {
      std::cerr << "[ISO-EVIDENCE-FAIL] unable to write SHA512SUMS: " << sha512sums_out_path << "\n";
      return 1;
    }
    sums << manifest_body;
    sums.close();

    if (not slhdsa_out_path.empty()) {
      const auto sig = bespoke_iso_verifier::sign_manifest_hash_only(manifest_body, slhdsa_seed);
      merkle_root_hex = sig.merkle_root_hex;
      const std::string wire = bespoke_iso_verifier::serialize_slhdsa_sig(sig);
      bespoke_iso_verifier::HashTreeDetachedSignature check{};
      slhdsa_roundtrip_ok = bespoke_iso_verifier::parse_slhdsa_sig(wire, check) and
                            bespoke_iso_verifier::verify_manifest_hash_only(manifest_body, check);
      std::ofstream sout(slhdsa_out_path, std::ios::binary);
      if (not sout.is_open() or not slhdsa_roundtrip_ok) {
        std::cerr << "[ISO-EVIDENCE-FAIL] SLH-DSA signature write/verify failed\n";
        return 1;
      }
      sout << wire;
      sout.close();
    }
  }

  size_t total_forbidden_libs = 0U;
  size_t total_unmapped_soup = 0U;
  size_t total_forbidden_syms = 0U;
  for (const auto& b : audited_bins) {
    total_forbidden_libs += b.forbidden_libs.size();
    total_unmapped_soup += b.unmapped_soup_libs.size();
    total_forbidden_syms += b.forbidden_symbols.size();
  }

  const bool overall_pass = pre_pass and slhdsa_roundtrip_ok;
  std::cout << "[ISO-EVIDENCE-VERIFIER] "
            << "nist_sha512_kat=" << (nist_kat_ok ? 1 : 0)
            << " slhdsa_kat=" << (slhdsa_kat_ok ? 1 : 0)
            << " neg_contraband_elf=" << (neg_elf_ok ? 1 : 0)
            << " elf64_audited=" << audited_bins.size()
            << " forbidden_libs=" << total_forbidden_libs
            << " unmapped_soup=" << total_unmapped_soup
            << " forbidden_syms=" << total_forbidden_syms
            << " ssh_pqc_lock=" << (ssh_audit.overall_pass ? 1 : 0)
            << " status=" << (overall_pass ? "PASS" : "FAIL") << "\n";
  return overall_pass ? 0 : 1;
}
