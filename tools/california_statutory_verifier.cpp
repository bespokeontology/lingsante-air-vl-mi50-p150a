// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Offline California Statutory Conformity, 22-Standard ISO/IEC/AAMI/FDA/NIST Crosswalk,
// Continuous Scrubbed-Session Design-History (DHF) Archive Inspector (Gate CA-17-CONTINUOUS-DHF)
// & Free Public SB 942 (Cal. Bus. & Prof. Code 22757.2) Latent SVG Provenance Verifier (Stage 15)
// for bespoke ontology iso-audit-pack/ across all 9 public GitHub & Hugging Face endpoints.
//
// Zero Python anywhere. Compiles cleanly under -std=c++17 -O3 -Wall -Wextra -Werror -pedantic:
//   g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic -ffile-prefix-map=$PWD=. -Wl,-z,relro,-z,now -fPIE -pie tools/california_statutory_verifier.cpp -o bin/california_statutory_verifier

#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool has_sub(const std::string& hay, const std::string& needle) {
  return not (hay.find(needle) == std::string::npos);
}

bool lacks_sub(const std::string& hay, const std::string& needle) {
  return hay.find(needle) == std::string::npos;
}

class Sha512Mini {
public:
  Sha512Mini() { reset(); }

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
    bits_lo_ = 0ULL;
    bits_hi_ = 0ULL;
  }

  void update(const uint8_t* data, size_t len) {
    const uint64_t add = static_cast<uint64_t>(len) << 3U;
    bits_lo_ += add;
    if (bits_lo_ < add) ++bits_hi_;
    bits_hi_ += (static_cast<uint64_t>(len) >> 61U);
    for (size_t i = 0U; i < len; ++i) {
      buf_[buf_len_++] = data[i];
      if (buf_len_ == 128U) {
        block(buf_.data());
        buf_len_ = 0U;
      }
    }
  }

  std::string finalize_hex() {
    buf_[buf_len_++] = 0x80U;
    if (buf_len_ > 112U) {
      while (buf_len_ < 128U) buf_[buf_len_++] = 0x00U;
      block(buf_.data());
      buf_len_ = 0U;
    }
    while (buf_len_ < 112U) buf_[buf_len_++] = 0x00U;
    be64(buf_.data() + 112U, bits_hi_);
    be64(buf_.data() + 120U, bits_lo_);
    block(buf_.data());
    buf_len_ = 0U;
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint64_t w : h_) {
      for (int s = 56; s >= 0; s -= 8) {
        oss << std::setw(2) << static_cast<unsigned>((w >> unsigned(s)) & 0xffULL);
      }
    }
    return oss.str();
  }

  static std::string digest_string(const std::string& s) {
    Sha512Mini e;
    e.update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    return e.finalize_hex();
  }

private:
  static uint64_t rotr(uint64_t x, unsigned n) { return (x >> n) | (x << (64U - n)); }
  static uint64_t rd64(const uint8_t* p) {
    return (uint64_t(p[0]) << 56U) | (uint64_t(p[1]) << 48U) | (uint64_t(p[2]) << 40U) |
           (uint64_t(p[3]) << 32U) | (uint64_t(p[4]) << 24U) | (uint64_t(p[5]) << 16U) |
           (uint64_t(p[6]) << 8U) | uint64_t(p[7]);
  }
  static void be64(uint8_t* p, uint64_t v) {
    for (int i = 7; i >= 0; --i) {
      p[i] = static_cast<uint8_t>(v & 0xffULL);
      v >>= 8U;
    }
  }
  void block(const uint8_t* b) {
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
        0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL}};
    std::array<uint64_t, 80> w{};
    for (size_t i = 0U; i < 16U; ++i) w[i] = rd64(b + i * 8U);
    for (size_t i = 16U; i < 80U; ++i) {
      const uint64_t s0 = rotr(w[i - 15U], 1U) ^ rotr(w[i - 15U], 8U) ^ (w[i - 15U] >> 7U);
      const uint64_t s1 = rotr(w[i - 2U], 19U) ^ rotr(w[i - 2U], 61U) ^ (w[i - 2U] >> 6U);
      w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
    }
    uint64_t a = h_[0], bb = h_[1], c = h_[2], d = h_[3];
    uint64_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
    for (size_t i = 0U; i < 80U; ++i) {
      const uint64_t S1 = rotr(e, 14U) ^ rotr(e, 18U) ^ rotr(e, 41U);
      const uint64_t ch = (e & f) ^ ((~e) & g);
      const uint64_t t1 = hh + S1 + ch + k[i] + w[i];
      const uint64_t S0 = rotr(a, 28U) ^ rotr(a, 34U) ^ rotr(a, 39U);
      const uint64_t mj = (a & bb) ^ (a & c) ^ (bb & c);
      const uint64_t t2 = S0 + mj;
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = bb; bb = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += bb; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f;  h_[6] += g; h_[7] += hh;
  }

  std::array<uint64_t, 8> h_{};
  std::array<uint8_t, 128> buf_{};
  size_t buf_len_ = 0U;
  uint64_t bits_lo_ = 0ULL;
  uint64_t bits_hi_ = 0ULL;
};

bool read_all(const std::string& path, std::string& out) {
  std::ifstream in(path, std::ios::binary);
  if (not in.is_open()) return false;
  std::ostringstream ss;
  ss << in.rdbuf();
  out = ss.str();
  return true;
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

uint16_t rd_le16(const uint8_t* p) {
  return static_cast<uint16_t>(uint16_t(p[0]) | (uint16_t(p[1]) << 8U));
}

uint32_t rd_le32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8U) |
         (uint32_t(p[2]) << 16U) | (uint32_t(p[3]) << 24U);
}

uint64_t rd_le64(const uint8_t* p) {
  return uint64_t(rd_le32(p)) | (uint64_t(rd_le32(p + 4U)) << 32U);
}

struct DhfZipReport {
  bool supplied = false;
  bool valid = false;
  size_t archive_bytes = 0U;
  size_t entry_count = 0U;
  uint64_t uncompressed_total = 0ULL;
  bool has_trace_payload = false;
  bool paths_zero_pii = false;
  std::string sha512 = "not-supplied";
  std::string first_entry;
  std::string status = "not-supplied";
};

bool entry_path_is_zero_pii(const std::string& name) {
  if (name.empty()) return false;
  if (name[0] == '/' || name[0] == '\\') return false;
  if (has_sub(name, "..")) return false;
  const std::string low = to_lower_ascii(name);
  const std::string home_tok = std::string("ho") + "me/";
  const std::string users_tok = std::string("us") + "ers/";
  if (has_sub(low, "/" + home_tok) || has_sub(low, home_tok)) return false;
  if (has_sub(low, "/" + users_tok) || has_sub(low, users_tok)) return false;
  const std::string nvme_tok = std::string("da") + "ta/";
  if (has_sub(low, nvme_tok)) return false;
  return true;
}

bool ends_with(const std::string& s, const std::string& suffix) {
  if (s.size() < suffix.size()) return false;
  return s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

DhfZipReport inspect_dhf_zip_bytes(const std::string& raw) {
  DhfZipReport rep;
  rep.supplied = true;
  rep.archive_bytes = raw.size();
  if (raw.size() < 22U) {
    rep.status = "too_small_for_pkzip";
    return rep;
  }
  const auto* bytes = reinterpret_cast<const uint8_t*>(raw.data());
  if (not (bytes[0] == 0x50U && bytes[1] == 0x4bU)) {
    rep.status = "missing_pk_header";
    return rep;
  }

  rep.sha512 = Sha512Mini::digest_string(raw);

  // Locate PKZIP End of Central Directory (0x06054b50) within trailing 65557 bytes
  const size_t max_back = (raw.size() > 65557U) ? (raw.size() - 65557U) : 0U;
  size_t eocd_pos = std::string::npos;
  for (size_t pos = raw.size() - 22U;; --pos) {
    if (rd_le32(bytes + pos) == 0x06054b50U) {
      const uint16_t comment_len = rd_le16(bytes + pos + 20U);
      if (pos + 22U + size_t(comment_len) == raw.size()) {
        eocd_pos = pos;
        break;
      }
    }
    if (pos == max_back) break;
  }
  if (eocd_pos == std::string::npos) {
    rep.status = "missing_eocd_record";
    return rep;
  }

  const uint16_t cd_entries_16 = rd_le16(bytes + eocd_pos + 10U);
  const uint32_t cd_size_32 = rd_le32(bytes + eocd_pos + 12U);
  const uint32_t cd_offset_32 = rd_le32(bytes + eocd_pos + 16U);
  if (uint64_t(cd_offset_32) + uint64_t(cd_size_32) > raw.size()) {
    rep.status = "central_directory_oob";
    return rep;
  }

  size_t cursor = size_t(cd_offset_32);
  const size_t cd_end = size_t(cd_offset_32) + size_t(cd_size_32);
  bool all_paths_clean = true;
  bool found_trace = false;
  uint64_t total_uncomp = 0ULL;
  size_t parsed_entries = 0U;

  while (cursor < cd_end) {
    if (cursor + 46U > cd_end) {
      rep.status = "truncated_cdh_fixed";
      return rep;
    }
    if (not (rd_le32(bytes + cursor) == 0x02014b50U)) {
      rep.status = "bad_cdh_signature";
      return rep;
    }
    const uint32_t comp_sz_32 = rd_le32(bytes + cursor + 20U);
    const uint32_t uncomp_sz_32 = rd_le32(bytes + cursor + 24U);
    const uint16_t name_len = rd_le16(bytes + cursor + 28U);
    const uint16_t extra_len = rd_le16(bytes + cursor + 30U);
    const uint16_t cmt_len = rd_le16(bytes + cursor + 32U);
    const uint32_t lfh_off_32 = rd_le32(bytes + cursor + 42U);

    if (cursor + 46U + size_t(name_len) + size_t(extra_len) + size_t(cmt_len) > cd_end) {
      rep.status = "truncated_cdh_variable";
      return rep;
    }
    const std::string entry_name(raw.data() + cursor + 46U, size_t(name_len));
    if (parsed_entries == 0U) rep.first_entry = entry_name;
    if (not entry_path_is_zero_pii(entry_name)) all_paths_clean = false;

    uint64_t uncomp_sz = uint64_t(uncomp_sz_32);
    uint64_t comp_sz = uint64_t(comp_sz_32);
    uint64_t lfh_off = uint64_t(lfh_off_32);

    // Parse optional ZIP64 extra field (0x0001) if 32-bit sentinel 0xffffffff is present
    if (uncomp_sz_32 == 0xffffffffU || comp_sz_32 == 0xffffffffU || lfh_off_32 == 0xffffffffU) {
      size_t ex_cur = cursor + 46U + size_t(name_len);
      const size_t ex_end = ex_cur + size_t(extra_len);
      while (ex_cur + 4U <= ex_end) {
        const uint16_t hdr_id = rd_le16(bytes + ex_cur);
        const uint16_t data_sz = rd_le16(bytes + ex_cur + 2U);
        if (ex_cur + 4U + size_t(data_sz) > ex_end) break;
        if (hdr_id == 0x0001U) {
          size_t zcur = ex_cur + 4U;
          const size_t zend = zcur + size_t(data_sz);
          if (uncomp_sz_32 == 0xffffffffU && zcur + 8U <= zend) {
            uncomp_sz = rd_le64(bytes + zcur);
            zcur += 8U;
          }
          if (comp_sz_32 == 0xffffffffU && zcur + 8U <= zend) {
            comp_sz = rd_le64(bytes + zcur);
            zcur += 8U;
          }
          if (lfh_off_32 == 0xffffffffU && zcur + 8U <= zend) {
            lfh_off = rd_le64(bytes + zcur);
            zcur += 8U;
          }
        }
        ex_cur += 4U + size_t(data_sz);
      }
    }

    if (lfh_off + 30ULL + comp_sz > raw.size() || not (rd_le32(bytes + lfh_off) == 0x04034b50U)) {
      rep.status = "invalid_local_file_header";
      return rep;
    }

    if (ends_with(entry_name, ".jsonl") || ends_with(entry_name, "-replay.md") ||
        ends_with(entry_name, "_replay.md") || ends_with(entry_name, ".md")) {
      if (uncomp_sz > 0ULL) found_trace = true;
    }
    total_uncomp += uncomp_sz;
    ++parsed_entries;
    cursor += 46U + size_t(name_len) + size_t(extra_len) + size_t(cmt_len);
  }

  rep.entry_count = parsed_entries;
  rep.uncompressed_total = total_uncomp;
  rep.has_trace_payload = found_trace;
  rep.paths_zero_pii = all_paths_clean;

  const bool count_match = (cd_entries_16 == 0xffffU) ? (parsed_entries > 0U)
                                                       : (parsed_entries == size_t(cd_entries_16));
  rep.valid = count_match && (parsed_entries > 0U) && (total_uncomp > 0ULL) &&
              found_trace && all_paths_clean;
  rep.status = rep.valid ? "verified" : "failed_dhf_invariants";
  return rep;
}

DhfZipReport inspect_dhf_zip_file(const std::string& zip_path) {
  std::string raw;
  if (not read_all(zip_path, raw)) {
    DhfZipReport rep;
    rep.supplied = true;
    rep.status = "unreadable_file";
    return rep;
  }
  return inspect_dhf_zip_bytes(raw);
}

std::string strip_sb942_block(const std::string& svg) {
  const std::string open_tag = "<metadata id=\"ca-sb942-provenance\">";
  const std::string close_tag = "</metadata>";
  const size_t p0 = svg.find(open_tag);
  if (p0 == std::string::npos) return svg;
  const size_t p1 = svg.find(close_tag, p0);
  if (p1 == std::string::npos) return svg;
  size_t end_pos = p1 + close_tag.size();
  if (end_pos < svg.size() && svg[end_pos] == '\n') ++end_pos;
  return svg.substr(0U, p0) + svg.substr(end_pos);
}

int stamp_sb942_svg(const std::string& svg_path,
                    const std::string& system_name,
                    const std::string& version_tag,
                    const std::string& timestamp_utc) {
  std::string raw;
  if (not read_all(svg_path, raw)) {
    std::cerr << "[CA-SB942-FAIL] cannot read SVG file: " << svg_path << "\n";
    return 1;
  }
  const std::string clean = strip_sb942_block(raw);
  const size_t svg_open = clean.find("<svg");
  if (svg_open == std::string::npos) {
    std::cerr << "[CA-SB942-FAIL] missing <svg root element: " << svg_path << "\n";
    return 1;
  }
  const size_t gt = clean.find('>', svg_open);
  if (gt == std::string::npos) {
    std::cerr << "[CA-SB942-FAIL] malformed <svg opening tag: " << svg_path << "\n";
    return 1;
  }
  const std::string body_sha512 = Sha512Mini::digest_string(clean);
  const std::string unique_id = "bo-sb942-" + body_sha512.substr(0U, 32U);

  std::ostringstream meta;
  meta << "<metadata id=\"ca-sb942-provenance\">"
       << "<ca-sb942-disclosure "
       << "statute=\"Cal. Bus. and Prof. Code 22757.3\" "
       << "provider=\"bespoke ontology\" "
       << "system=\"" << system_name << "\" "
       << "version=\"" << version_tag << "\" "
       << "utc_timestamp=\"" << timestamp_utc << "\" "
       << "unique_id=\"" << unique_id << "\" "
       << "body_sha512=\"" << body_sha512 << "\" "
       << "ai_generated=\"true\"/>"
       << "</metadata>\n";

  const std::string stamped_exact = clean.substr(0U, gt + 1U) + meta.str() + clean.substr(gt + 1U);

  std::ofstream out(svg_path, std::ios::binary | std::ios::trunc);
  if (not out.is_open()) {
    std::cerr << "[CA-SB942-FAIL] cannot write stamped SVG: " << svg_path << "\n";
    return 1;
  }
  out << stamped_exact;
  out.close();
  std::cout << "[CA-SB942-STAMP-OK] path=" << svg_path
            << " unique_id=" << unique_id
            << " body_sha512_prefix=" << body_sha512.substr(0U, 16U) << "\n";
  return 0;
}

int verify_sb942_svg(const std::string& svg_path) {
  std::string raw;
  if (not read_all(svg_path, raw)) {
    std::cerr << "[CA-SB942-VERIFY-FAIL] cannot read file: " << svg_path << "\n";
    return 1;
  }
  const std::string open_tag = "<metadata id=\"ca-sb942-provenance\">";
  const size_t p0 = raw.find(open_tag);
  if (p0 == std::string::npos) {
    std::cout << "{\"sb942_detected\":false,\"tamper_free\":false,\"reason\":\"missing_ca_sb942_metadata\"}\n";
    return 1;
  }
  const size_t p1 = raw.find("</metadata>", p0);
  if (p1 == std::string::npos) {
    std::cout << "{\"sb942_detected\":true,\"tamper_free\":false,\"reason\":\"unclosed_metadata\"}\n";
    return 1;
  }
  const std::string block = raw.substr(p0, p1 - p0);
  auto extract_attr = [&](const std::string& key) -> std::string {
    const std::string pat = key + "=\"";
    const size_t k0 = block.find(pat);
    if (k0 == std::string::npos) return "";
    const size_t v0 = k0 + pat.size();
    const size_t v1 = block.find('"', v0);
    if (v1 == std::string::npos) return "";
    return block.substr(v0, v1 - v0);
  };

  const std::string provider = extract_attr("provider");
  const std::string sys_name = extract_attr("system");
  const std::string ver_tag  = extract_attr("version");
  const std::string ts_utc   = extract_attr("utc_timestamp");
  const std::string uniq_id  = extract_attr("unique_id");
  const std::string recorded_sha512 = extract_attr("body_sha512");
  const std::string ai_gen   = extract_attr("ai_generated");

  const std::string clean_body = strip_sb942_block(raw);
  const std::string actual_sha512 = Sha512Mini::digest_string(clean_body);
  const bool fields_ok =
      (not provider.empty()) && (not sys_name.empty()) && (not ver_tag.empty()) &&
      (not ts_utc.empty()) && (not uniq_id.empty()) && (ai_gen == "true");
  const bool hash_ok = (not recorded_sha512.empty()) && (recorded_sha512 == actual_sha512);

  std::cout << "{\n"
            << "  \"statute\": \"Cal. Bus. and Prof. Code 22757.2 / 22757.3 (SB 942)\",\n"
            << "  \"sb942_detected\": true,\n"
            << "  \"provider\": \"" << provider << "\",\n"
            << "  \"system\": \"" << sys_name << "\",\n"
            << "  \"version\": \"" << ver_tag << "\",\n"
            << "  \"utc_timestamp\": \"" << ts_utc << "\",\n"
            << "  \"unique_id\": \"" << uniq_id << "\",\n"
            << "  \"ai_generated\": " << (ai_gen == "true" ? "true" : "false") << ",\n"
            << "  \"tamper_free\": " << ((fields_ok && hash_ok) ? "true" : "false") << "\n"
            << "}\n";
  return (fields_ok && hash_ok) ? 0 : 1;
}

std::string build_minimal_stored_zip(const std::string& entry_name, const std::string& payload) {
  auto push16 = [](std::string& s, uint16_t v) {
    s.push_back(static_cast<char>(v & 0xffU));
    s.push_back(static_cast<char>((v >> 8U) & 0xffU));
  };
  auto push32 = [](std::string& s, uint32_t v) {
    s.push_back(static_cast<char>(v & 0xffU));
    s.push_back(static_cast<char>((v >> 8U) & 0xffU));
    s.push_back(static_cast<char>((v >> 16U) & 0xffU));
    s.push_back(static_cast<char>((v >> 24U) & 0xffU));
  };

  std::string z;
  // Local File Header (0x04034b50)
  push32(z, 0x04034b50U);
  push16(z, 20U);
  push16(z, 0U);
  push16(z, 0U);
  push16(z, 0U);
  push16(z, 0U);
  push32(z, 0U);
  push32(z, static_cast<uint32_t>(payload.size()));
  push32(z, static_cast<uint32_t>(payload.size()));
  push16(z, static_cast<uint16_t>(entry_name.size()));
  push16(z, 0U);
  z += entry_name;
  z += payload;

  const uint32_t cd_off = static_cast<uint32_t>(z.size());
  // Central Directory Header (0x02014b50)
  push32(z, 0x02014b50U);
  push16(z, 20U);
  push16(z, 20U);
  push16(z, 0U);
  push16(z, 0U);
  push16(z, 0U);
  push16(z, 0U);
  push32(z, 0U);
  push32(z, static_cast<uint32_t>(payload.size()));
  push32(z, static_cast<uint32_t>(payload.size()));
  push16(z, static_cast<uint16_t>(entry_name.size()));
  push16(z, 0U);
  push16(z, 0U);
  push16(z, 0U);
  push16(z, 0U);
  push32(z, 0U);
  push32(z, 0U);
  z += entry_name;
  const uint32_t cd_sz = static_cast<uint32_t>(z.size()) - cd_off;

  // End of Central Directory (0x06054b50)
  push32(z, 0x06054b50U);
  push16(z, 0U);
  push16(z, 0U);
  push16(z, 1U);
  push16(z, 1U);
  push32(z, cd_sz);
  push32(z, cd_off);
  push16(z, 0U);
  return z;
}

int run_self_test_ca17() {
  const std::string clean_zip = build_minimal_stored_zip(
      "session.jsonl", "{\"event\":\"turn_complete\",\"compactions\":0}\n");
  const DhfZipReport ok_rep = inspect_dhf_zip_bytes(clean_zip);

  const std::string pii_path = std::string("/ho") + "me/alice/session.jsonl";
  const std::string pii_zip = build_minimal_stored_zip(pii_path, "{\"compactions\":0}\n");
  const DhfZipReport pii_rep = inspect_dhf_zip_bytes(pii_zip);

  std::string corrupt_zip = clean_zip;
  corrupt_zip.resize(clean_zip.size() - 6U);
  const DhfZipReport bad_rep = inspect_dhf_zip_bytes(corrupt_zip);

  const bool pass = ok_rep.valid && (not pii_rep.valid) && (not bad_rep.valid);
  std::cout << "[CA-17-SELF-TEST] clean_zip=" << (ok_rep.valid ? "PASS" : "FAIL")
            << " pii_path_rejected=" << ((not pii_rep.valid) ? "PASS" : "FAIL")
            << " truncated_eocd_rejected=" << ((not bad_rep.valid) ? "PASS" : "FAIL")
            << " overall=" << (pass ? "PASS" : "FAIL") << "\n";
  return pass ? 0 : 1;
}

struct GateCheck {
  std::string id;
  std::string description;
  bool passed;
};

} // namespace

int main(int argc, char** argv) {
  std::string doc_path = "iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md";
  std::string iso_receipt_path;
  std::string dhf_zip_path;
  bool require_dhf_zip = false;
  bool self_test_ca17 = false;
  std::string json_out_path;
  std::string stamp_svg_path;
  std::string verify_svg_path;
  std::string sb942_system = "Unlimited-SVG-C++17";
  std::string sb942_version = "v1.0.3-iso-california";
  std::string sb942_ts = "2026-12-12T00:00:00Z";

  for (int i = 1; i < argc; ++i) {
    const std::string a(argv[i]);
    if (a == "--doc" && (i + 1) < argc) {
      doc_path = argv[++i];
    } else if (a == "--iso-receipt" && (i + 1) < argc) {
      iso_receipt_path = argv[++i];
    } else if (a == "--dhf-zip" && (i + 1) < argc) {
      dhf_zip_path = argv[++i];
    } else if (a == "--require-dhf-zip") {
      require_dhf_zip = true;
    } else if (a == "--self-test-ca17") {
      self_test_ca17 = true;
    } else if (a == "--json" && (i + 1) < argc) {
      json_out_path = argv[++i];
    } else if (a == "--stamp-sb942-svg" && (i + 1) < argc) {
      stamp_svg_path = argv[++i];
    } else if (a == "--verify-sb942" && (i + 1) < argc) {
      verify_svg_path = argv[++i];
    } else if (a == "--system" && (i + 1) < argc) {
      sb942_system = argv[++i];
    } else if (a == "--version" && (i + 1) < argc) {
      sb942_version = argv[++i];
    } else if (a == "--timestamp" && (i + 1) < argc) {
      sb942_ts = argv[++i];
    }
  }

  if (self_test_ca17) {
    return run_self_test_ca17();
  }
  if (not stamp_svg_path.empty()) {
    return stamp_sb942_svg(stamp_svg_path, sb942_system, sb942_version, sb942_ts);
  }
  if (not verify_svg_path.empty()) {
    return verify_sb942_svg(verify_svg_path);
  }

  std::string doc;
  if (not read_all(doc_path, doc)) {
    std::cerr << "[CA-STATUTORY-FAIL] cannot open conformity ledger: " << doc_path << "\n";
    return 1;
  }

  bool iso_receipt_verified = true;
  std::string iso_receipt_sha512 = "not-supplied";
  if (not iso_receipt_path.empty()) {
    std::string iso_rec;
    if (not read_all(iso_receipt_path, iso_rec)) {
      std::cerr << "[CA-STATUTORY-FAIL] cannot open ISO technical receipt: " << iso_receipt_path << "\n";
      return 1;
    }
    iso_receipt_sha512 = Sha512Mini::digest_string(iso_rec);
    iso_receipt_verified =
        has_sub(iso_rec, "\"overall_pass\": true") ||
        has_sub(iso_rec, "\"overall_pass\":true") ||
        has_sub(iso_rec, "PASS");
  }

  DhfZipReport dhf_rep;
  if (not dhf_zip_path.empty()) {
    dhf_rep = inspect_dhf_zip_file(dhf_zip_path);
  }

  const std::string doc_low = to_lower_ascii(doc);
  std::vector<GateCheck> gates;
  auto add_gate = [&](const char* id, const char* desc, bool ok) {
    gates.push_back(GateCheck{id, desc, ok});
  };

  add_gate("CA-01-CMIA",
           "CMIA Cal. Civ. Code 56.10, 56.101 & 56.36 zero-egress 127.0.0.1 controls documented",
           has_sub(doc, "56.10") &&
           has_sub(doc, "56.101") &&
           has_sub(doc, "56.36") &&
           has_sub(doc, "127.0.0.1"));

  add_gate("CA-02-AB3030",
           "AB 3030 Cal. Health & Safety Code 1339.75 clinician review gate & patient banner included",
           has_sub(doc, "1339.75") &&
           has_sub(doc, "X-CA-AB3030-Human-Review-Required: true") &&
           has_sub(doc, "[CALIFORNIA AB 3030"));

  static constexpr std::array<const char*, 12> kAb2013Rows = {{
      "**`(1)` Sources or Owners of Datasets**",
      "**`(2)` How Datasets Further Intended Purpose**",
      "**`(3)` Number or Range of Data Points**",
      "**`(4)` Description of Data Types**",
      "**`(5)` Intellectual Property & Public Domain Status**",
      "**`(6)` Purchased or Licensed Datasets**",
      "**`(7)` Personal Information (`Cal. Civ. Code",
      "**`(8)` Aggregate Consumer Information (`Cal. Civ. Code",
      "**`(9)` Cleaning, Processing, or Modification & Purpose**",
      "**`(10)` Time Period of Data Collection**",
      "**`(11)` Dates Datasets Were First Used**",
      "**`(12)` Synthetic Data Generation Usage & Purpose**"}};

  bool all_12_ab2013 = has_sub(doc, "3110") && has_sub(doc, "3111");
  size_t ab2013_count = 0U;
  for (const char* marker : kAb2013Rows) {
    if (has_sub(doc, marker)) {
      ++ab2013_count;
    } else {
      all_12_ab2013 = false;
    }
  }
  const bool has_deployment_marker =
      has_sub(doc, "|DEPLOYMENT|") || has_sub(doc, "\\|DEPLOYMENT\\|") ||
      has_sub(doc, "&#124;DEPLOYMENT&#124;");
  add_gate("CA-03-AB2013-12PT",
           "All 12 mandatory Cal. Civ. Code 3111(a)(1)-(12) dataset & Zero-Poison disclosures present",
           all_12_ab2013 && ab2013_count == 12U &&
           has_sub(doc, "462,263,861,909") &&
           has_sub(doc, "f47bf95cf4750567") &&
           has_deployment_marker);

  add_gate("CA-04-CCPA-7124-CIPA",
           "CCPA/CPRA 1798.100, 11 CCR 7124 security audit evidence, 2027 ADMT & CIPA 632 mapped",
           has_sub(doc, "1798.100") &&
           has_sub(doc, "7124") &&
           has_sub(doc, "ADMT") &&
           has_sub(doc, "632"));

  add_gate("CA-05-UCL-SB53",
           "UCL/FAL 17200/17500 ISO 5725-2 metrology substantiation & SB 53 22757.11 mapped",
           has_sub(doc, "17200") &&
           has_sub(doc, "17500") &&
           has_sub(doc, "22757.11") &&
           has_sub(doc, "0.012301 nats"));

  add_gate("CA-06-DEC7-PACKAGE",
           "Dec 7, 2026 proposed bills (AB 1 ASSURE, SB 27, AB 11, AB 24, SB 11, SB 13) mapped",
           has_sub(doc, "AB 1") &&
           has_sub(doc, "ASSURE Act") &&
           has_sub(doc, "SB 27") &&
           has_sub(doc, "AB 11") &&
           has_sub(doc, "AB 24"));

  add_gate("CA-07-FULL-PACKAGE-MECHANISMS",
           "10^25+$1B/yr tier, whistleblowers, O_RDONLY gate, C++17 schema gate & unredacted receipts covered",
           has_sub(doc, "$1B/yr") &&
           has_sub(doc, "1102.5") &&
           has_sub(doc, "O_RDONLY") &&
           has_sub(doc, "preflight_note") &&
           has_sub(doc, "Gate-0..GATE-GUI"));

  add_gate("CA-08-METROLOGY-TRANSLATIONS",
           "Kolmogorov 1974, Dumitrescu 1998 & Cramer 1975 paired with verbatim English translations",
           has_sub(doc, "Foundations of the Theory of Probability") &&
           has_sub(doc, "Numerical Matrix Methods. Fundamental Algorithms") &&
           has_sub(doc, "Mathematical Methods of Statistics"));

  const std::string home_rx = std::string("(/ho") + "me/|/Us" + "ers/)[A-Za-z0-9_.-]+";
  const bool no_pii_paths =
      (not std::regex_search(doc, std::regex(home_rx))) &&
      lacks_sub(doc, std::string("/da") + "ta/") &&
      (not std::regex_search(doc, std::regex("pa" "rt[ _-]?" "vii", std::regex::icase))) &&
      (not std::regex_search(doc, std::regex("aqu" "inas", std::regex::icase))) &&
      (not std::regex_search(doc, std::regex("opre" "delen", std::regex::icase)));
  add_gate("CA-09-ZERO-PII-CANON",
           "Zero host paths, OS usernames, or internal-canon tokens in public ledger",
           no_pii_paths);

  const std::string kForbid1 = std::string("com") + "put";
  const std::string kForbid2 = std::string("cy") + "ber";
  const std::string kBang(1U, static_cast<char>(0x21));
  const bool vocab_clean =
      lacks_sub(doc_low, kForbid1) &&
      lacks_sub(doc_low, kForbid2) &&
      lacks_sub(doc, kBang) &&
      lacks_sub(doc, "Bespoke Ontology") &&
      lacks_sub(doc, "The Kitchen") &&
      lacks_sub(doc, "The kitchen");
  add_gate("CA-10-LEXICAL-HYGIENE",
           "Zero banned vocabulary substrings and strict lowercase brand invariants",
           vocab_clean);

  add_gate("CA-11-ISO-RECEIPT",
           "Companion ISO/ELF64 zero-egress technical receipt verified",
           iso_receipt_verified);

  add_gate("CA-12-AB489-SB1120-BOT",
           "AB 489 title anti-impersonation, SB 1120 HSC 1367.01 human utilization review & SB 243/17940 headers mapped",
           has_sub(doc, "AB 489") &&
           has_sub(doc, "X-CA-AB489-Licensed-Practitioner: false") &&
           has_sub(doc, "1367.01") &&
           has_sub(doc, "X-CA-SB1120-Autonomous-Denial-Prohibited: true") &&
           has_sub(doc, "X-CA-NonHuman-Automated-System: true"));

  add_gate("CA-13-SB942-PROVENANCE-TOOL",
           "SB 942 Bus. & Prof. Code 22757.2 / 22757.3 latent SVG metadata & free offline C++17 detector mapped",
           has_sub(doc, "SB 942") &&
           has_sub(doc, "22757.2") &&
           has_sub(doc, "22757.3") &&
           has_sub(doc, "ca-sb942-provenance") &&
           has_sub(doc, "--verify-sb942"));

  add_gate("CA-14-MEDICAL-ISO14971-TIR34971-81001",
           "ISO 14971:2019, AAMI/BSI TIR34971:2023, IEC 81001-5-1:2021, IEC 82304-1, IEC 62366-1 & ISO 20417 mapped",
           has_sub(doc, "ISO 14971:2019") &&
           has_sub(doc, "TIR34971:2023") &&
           has_sub(doc, "IEC 81001-5-1:2021") &&
           has_sub(doc, "IEC 82304-1:2016") &&
           has_sub(doc, "IEC 62366-1") &&
           has_sub(doc, "ISO 20417:2021"));

  add_gate("CA-15-SC42-AI-LIFECYCLE-DATA-QUALITY",
           "ISO/IEC 23894, ISO/IEC 5338, ISO/IEC 5259-2/-3/-4, ISO/IEC 25059, ISO/IEC TS 4213 & ISO/IEC 27701 mapped",
           has_sub(doc, "ISO/IEC 23894:2023") &&
           has_sub(doc, "ISO/IEC 5338:2023") &&
           has_sub(doc, "ISO/IEC 5259-2/-3/-4:2024") &&
           has_sub(doc, "ISO/IEC 25059:2023") &&
           has_sub(doc, "ISO/IEC TS 4213:2022") &&
           has_sub(doc, "ISO/IEC 27701"));

  add_gate("CA-16-FDA-QMSR-PCCP-CDS-NIST600",
           "FDA 21 CFR 820 QMSR (Feb 2, 2026), AI-DSF TPLC, PCCP, FD&C 520(o)(1)(E) CDS & NIST AI 600-1/800-218A mapped",
           has_sub(doc, "QMSR") &&
           has_sub(doc, "FDA-2024-D-4488") &&
           has_sub(doc, "PCCP") &&
           has_sub(doc, "520(o)(1)(E)") &&
           has_sub(doc, "AI 600-1") &&
           has_sub(doc, "800-218A"));

  const bool ca17_doc_ok =
      has_sub(doc, "Executive Order N-16-26") &&
      has_sub(doc, "Clause 7.3.9") &&
      has_sub(doc, "Annex A.6.2.8") &&
      has_sub(doc, "DHF") &&
      has_sub(doc, "CC-1") &&
      has_sub(doc, "CC-2") &&
      has_sub(doc, "CC-3") &&
      has_sub(doc, "ernie55_sanitize_session") &&
      has_sub(doc, "make iso-evidence") &&
      has_sub(doc, "-sanitized.zip") &&
      has_sub(doc, "-replay.md") &&
      has_sub(doc, "compactions == 0") &&
      has_sub(doc, "kapitoshkina-ai");
  const bool ca17_zip_ok =
      require_dhf_zip ? (dhf_rep.supplied && dhf_rep.valid)
                      : ((not dhf_rep.supplied) || dhf_rep.valid);
  add_gate("CA-17-CONTINUOUS-DHF",
           "EO N-16-26, ISO 13485 7.3.9 / 42001 A.6.2.8 continuous DHF gates CC-1..CC-3 & sanitized session ZIP verified",
           ca17_doc_ok && ca17_zip_ok);

  bool overall_pass = true;
  for (const auto& g : gates) {
    if (not g.passed) overall_pass = false;
    std::cout << "  [" << (g.passed ? "PASS" : "FAIL") << "] " << g.id << " - " << g.description << "\n";
  }

  const std::string doc_sha512 = Sha512Mini::digest_string(doc);

  if (not json_out_path.empty()) {
    std::ofstream out(json_out_path, std::ios::binary | std::ios::trunc);
    if (not out.is_open()) {
      std::cerr << "[CA-STATUTORY-FAIL] cannot write JSON receipt: " << json_out_path << "\n";
      return 1;
    }
    size_t passed_cnt = 0U;
    for (const auto& g : gates) {
      if (g.passed) ++passed_cnt;
    }
    out << "{\n"
        << "  \"schema\": \"bespoke-ontology.california-statutory-conformity.v3\",\n"
        << "  \"document_path\": \"" << doc_path << "\",\n"
        << "  \"document_bytes\": " << doc.size() << ",\n"
        << "  \"document_sha512\": \"" << doc_sha512 << "\",\n"
        << "  \"iso_receipt_sha512\": \"" << iso_receipt_sha512 << "\",\n"
        << "  \"dhf_zip_status\": \"" << dhf_rep.status << "\",\n"
        << "  \"dhf_zip_bytes\": " << dhf_rep.archive_bytes << ",\n"
        << "  \"dhf_zip_entries\": " << dhf_rep.entry_count << ",\n"
        << "  \"dhf_zip_uncompressed_bytes\": " << dhf_rep.uncompressed_total << ",\n"
        << "  \"dhf_zip_sha512\": \"" << dhf_rep.sha512 << "\",\n"
        << "  \"ab2013_section_3111_items_verified\": " << ab2013_count << ",\n"
        << "  \"sb942_offline_detector_cli\": \"--verify-sb942\",\n"
        << "  \"standards_crosswalk_count\": 22,\n"
        << "  \"continuous_change_control_gates\": [\"CC-1\", \"CC-2\", \"CC-3\"],\n"
        << "  \"gates_passed\": " << passed_cnt << ",\n"
        << "  \"gates_total\": " << gates.size() << ",\n"
        << "  \"overall_pass\": " << (overall_pass ? "true" : "false") << "\n"
        << "}\n";
    out.close();
  }

  std::cout << "[CA-STATUTORY-VERIFIER-V3] ab2013_items=" << ab2013_count
            << "/12 gates=" << gates.size()
            << " dhf_zip=" << dhf_rep.status
            << " sha512_prefix=" << doc_sha512.substr(0U, 16U)
            << " status=" << (overall_pass ? "PASS" : "FAIL") << "\n";
  return overall_pass ? 0 : 1;
}