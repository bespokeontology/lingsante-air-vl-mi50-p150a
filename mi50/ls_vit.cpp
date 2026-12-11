// SPDX-License-Identifier: Apache-2.0
#include "ls_vit.hpp"

#include "ls_safetensors.hpp"

#include <omp.h>
#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace lingsante {

namespace {

inline float vit_bf16_to_f32(uint16_t u) {
    uint32_t b = uint32_t(u) << 16;
    float f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

inline uint16_t vit_f32_to_bf16(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    uint32_t r = 0x7FFFu + ((b >> 16) & 1u);
    return uint16_t((b + r) >> 16);
}

inline uint32_t read_be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

inline uint16_t read_le16(const uint8_t* p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

inline uint32_t read_le32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline int paeth_predictor(int a, int b, int c) {
    int p = a + b - c;
    int pa = std::abs(p - a);
    int pb = std::abs(p - b);
    int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

bool decode_base64_str(const std::string& in, std::vector<uint8_t>& out) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char ch : in) {
        if (std::isspace(ch)) continue;
        if (ch == '=') break;
        int8_t d = T[ch];
        if (d < 0) return false;
        val = (val << 6) + uint32_t(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(uint8_t((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return !out.empty();
}

bool decode_png(const std::vector<uint8_t>& raw, DecodedImageRgb& out, std::string& err) {
    static const uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (raw.size() < 33 || std::memcmp(raw.data(), kSig, 8) != 0) {
        err = "Invalid PNG signature";
        return false;
    }

    uint32_t w = 0, h = 0;
    uint8_t bit_depth = 0, color_type = 0, interlace = 0;
    bool got_ihdr = false;
    std::vector<uint8_t> idat;
    std::vector<uint8_t> palette;

    size_t pos = 8;
    while (pos + 12 <= raw.size()) {
        uint32_t len = read_be32(&raw[pos]);
        if (pos + 12 + size_t(len) > raw.size()) break;
        const char* type = reinterpret_cast<const char*>(&raw[pos + 4]);
        const uint8_t* payload = &raw[pos + 8];

        if (std::memcmp(type, "IHDR", 4) == 0 && len >= 13) {
            w = read_be32(payload);
            h = read_be32(payload + 4);
            bit_depth = payload[8];
            color_type = payload[9];
            interlace = payload[12];
            got_ihdr = true;
        } else if (std::memcmp(type, "PLTE", 4) == 0) {
            palette.assign(payload, payload + len);
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            idat.insert(idat.end(), payload, payload + len);
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            break;
        }
        pos += 12 + size_t(len);
    }

    if (!got_ihdr || w == 0 || h == 0 || w > 16384 || h > 16384 || idat.empty()) {
        err = "Unsupported or corrupt PNG IHDR/IDAT";
        return false;
    }
    if (interlace != 0) {
        err = "Interlaced Adam7 PNG not supported";
        return false;
    }
    if (bit_depth != 8 && bit_depth != 16) {
        err = "PNG bit depth must be 8 or 16";
        return false;
    }

    int spp = 0;
    switch (color_type) {
        case 0: spp = 1; break;
        case 2: spp = 3; break;
        case 3: spp = 1; break;
        case 4: spp = 2; break;
        case 6: spp = 4; break;
        default: err = "Unsupported PNG color type"; return false;
    }

    const int bpp = spp * (bit_depth / 8);
    const size_t stride = size_t(w) * size_t(bpp);
    const size_t expected = size_t(h) * (1 + stride);
    std::vector<uint8_t> inflated(expected);

    z_stream zs{};
    if (inflateInit(&zs) != Z_OK) {
        err = "zlib inflateInit failed";
        return false;
    }
    zs.next_in = idat.data();
    zs.avail_in = uInt(idat.size());
    zs.next_out = inflated.data();
    zs.avail_out = uInt(inflated.size());
    int zrc = inflate(&zs, Z_FINISH);
    inflateEnd(&zs);
    if (zrc != Z_STREAM_END && zs.total_out < expected) {
        err = "PNG zlib inflate failed";
        return false;
    }

    std::vector<uint8_t> recon(size_t(h) * stride);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* src = &inflated[size_t(y) * (1 + stride)];
        uint8_t f = src[0];
        const uint8_t* row_in = src + 1;
        uint8_t* row_out = &recon[size_t(y) * stride];
        const uint8_t* prev = (y > 0) ? &recon[size_t(y - 1) * stride] : nullptr;

        for (size_t i = 0; i < stride; ++i) {
            int x = row_in[i];
            int a = (i >= size_t(bpp)) ? row_out[i - bpp] : 0;
            int b = prev ? prev[i] : 0;
            int c = (prev && i >= size_t(bpp)) ? prev[i - bpp] : 0;
            int v = 0;
            switch (f) {
                case 0: v = x; break;
                case 1: v = x + a; break;
                case 2: v = x + b; break;
                case 3: v = x + ((a + b) >> 1); break;
                case 4: v = x + paeth_predictor(a, b, c); break;
                default: err = "Unknown PNG filter type"; return false;
            }
            row_out[i] = uint8_t(v & 0xFF);
        }
    }

    out.width = int(w);
    out.height = int(h);
    out.rgb.resize(size_t(w) * size_t(h) * 3);
    const int step = (bit_depth == 16) ? 2 : 1;
    for (size_t p = 0; p < size_t(w) * size_t(h); ++p) {
        const uint8_t* px = &recon[p * size_t(bpp)];
        uint8_t* dst = &out.rgb[p * 3];
        if (color_type == 0) {
            dst[0] = dst[1] = dst[2] = px[0];
        } else if (color_type == 2) {
            dst[0] = px[0 * step];
            dst[1] = px[1 * step];
            dst[2] = px[2 * step];
        } else if (color_type == 3) {
            size_t idx = size_t(px[0]) * 3;
            if (idx + 2 < palette.size()) {
                dst[0] = palette[idx + 0];
                dst[1] = palette[idx + 1];
                dst[2] = palette[idx + 2];
            } else {
                dst[0] = dst[1] = dst[2] = 0;
            }
        } else if (color_type == 4) {
            dst[0] = dst[1] = dst[2] = px[0];
        } else {
            dst[0] = px[0 * step];
            dst[1] = px[1 * step];
            dst[2] = px[2 * step];
        }
    }
    return true;
}

bool decode_bmp(const std::vector<uint8_t>& raw, DecodedImageRgb& out, std::string& err) {
    if (raw.size() < 54 || raw[0] != 'B' || raw[1] != 'M') {
        err = "Invalid BMP header";
        return false;
    }
    uint32_t offset = read_le32(&raw[10]);
    int32_t w = int32_t(read_le32(&raw[18]));
    int32_t h_raw = int32_t(read_le32(&raw[22]));
    uint16_t bpp = read_le16(&raw[28]);
    uint32_t comp = read_le32(&raw[30]);
    if (w <= 0 || h_raw == 0 || comp != 0 || (bpp != 24 && bpp != 32)) {
        err = "Unsupported BMP format";
        return false;
    }
    bool top_down = (h_raw < 0);
    int h = std::abs(h_raw);
    size_t row_bytes = ((size_t(w) * bpp + 31) / 32) * 4;
    if (size_t(offset) + size_t(h) * row_bytes > raw.size()) {
        err = "Truncated BMP pixel data";
        return false;
    }
    out.width = w;
    out.height = h;
    out.rgb.resize(size_t(w) * size_t(h) * 3);
    int ch = bpp / 8;
    for (int y = 0; y < h; ++y) {
        int src_y = top_down ? y : (h - 1 - y);
        const uint8_t* s = &raw[size_t(offset) + size_t(src_y) * row_bytes];
        uint8_t* d = &out.rgb[size_t(y) * size_t(w) * 3];
        for (int x = 0; x < w; ++x) {
            d[x * 3 + 0] = s[x * ch + 2];
            d[x * 3 + 1] = s[x * ch + 1];
            d[x * 3 + 2] = s[x * ch + 0];
        }
    }
    return true;
}

bool decode_ppm(const std::vector<uint8_t>& raw, DecodedImageRgb& out, std::string& err) {
    if (raw.size() < 9 || raw[0] != 'P' || (raw[1] != '6' && raw[1] != '3')) {
        err = "Invalid PPM header";
        return false;
    }
    bool is_bin = (raw[1] == '6');
    size_t pos = 2;
    auto next_tok = [&](std::string& tok) -> bool {
        tok.clear();
        while (pos < raw.size()) {
            if (raw[pos] == '#') {
                while (pos < raw.size() && raw[pos] != '\n') ++pos;
            } else if (std::isspace(raw[pos])) {
                ++pos;
            } else {
                break;
            }
        }
        while (pos < raw.size() && !std::isspace(raw[pos]) && raw[pos] != '#') {
            tok.push_back(char(raw[pos++]));
        }
        return !tok.empty();
    };
    std::string sw, sh, smax;
    if (!next_tok(sw) || !next_tok(sh) || !next_tok(smax)) {
        err = "Incomplete PPM header";
        return false;
    }
    int w = std::atoi(sw.c_str());
    int h = std::atoi(sh.c_str());
    int maxv = std::atoi(smax.c_str());
    if (w <= 0 || h <= 0 || maxv <= 0 || maxv > 255) {
        err = "Invalid PPM dimensions";
        return false;
    }
    if (pos < raw.size() && std::isspace(raw[pos])) ++pos;
    out.width = w;
    out.height = h;
    out.rgb.resize(size_t(w) * size_t(h) * 3);
    if (is_bin) {
        if (pos + out.rgb.size() > raw.size()) {
            err = "Truncated P6 PPM payload";
            return false;
        }
        std::memcpy(out.rgb.data(), &raw[pos], out.rgb.size());
    } else {
        std::string tv;
        for (size_t i = 0; i < out.rgb.size(); ++i) {
            if (!next_tok(tv)) {
                err = "Truncated P3 PPM payload";
                return false;
            }
            out.rgb[i] = uint8_t(std::atoi(tv.c_str()) & 0xFF);
        }
    }
    return true;
}

inline float gelu_tanh_approx(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

inline float gelu_exact(float x) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
}

void layernorm_cpu(const float* x, const float* w, const float* b, float* y, int M, int D, float eps) {
    #pragma omp parallel for schedule(static) if(M > 4)
    for (int m = 0; m < M; ++m) {
        const float* xr = x + size_t(m) * size_t(D);
        float* yr = y + size_t(m) * size_t(D);
        double sum = 0.0;
        for (int d = 0; d < D; ++d) sum += xr[d];
        float mean = float(sum / double(D));
        double var = 0.0;
        for (int d = 0; d < D; ++d) {
            float df = xr[d] - mean;
            var += double(df) * double(df);
        }
        float inv_std = 1.0f / std::sqrt(float(var / double(D)) + eps);
        for (int d = 0; d < D; ++d) {
            yr[d] = (xr[d] - mean) * inv_std * w[d] + b[d];
        }
    }
}

void linear_cpu(const float* x, const float* w_nk, const float* bias, float* y, int M, int N, int K) {
    vit_linear_cpu(x, w_nk, bias, y, M, N, K);
}

bool load_tensor_f32_opt(const SafeTensorsShards& dir, const std::string& name, std::vector<float>& out, bool required, std::string& err) {
    if (!dir.has(name)) {
        if (required) err = "Missing ViT tensor: " + name;
        return !required;
    }
    const TensorView& tv = dir.at(name);
    const size_t n = size_t(tv.numel());
    out.resize(n);
    if (tv.dtype == "F32") {
        std::memcpy(out.data(), tv.as_f32(), n * sizeof(float));
    } else if (tv.dtype == "BF16") {
        const uint16_t* p = tv.as_bf16();
        for (size_t i = 0; i < n; ++i) out[i] = vit_bf16_to_f32(p[i]);
    } else if (tv.dtype == "F16") {
        const uint16_t* p = tv.as_f16();
        for (size_t i = 0; i < n; ++i) {
            uint16_t u = p[i];
            uint32_t sign = uint32_t(u & 0x8000u) << 16;
            uint32_t exp = (u >> 10) & 0x1Fu;
            uint32_t mant = u & 0x03FFu;
            uint32_t fbits = 0;
            if (exp == 0) {
                if (mant != 0) {
                    int e = -14;
                    while ((mant & 0x0400u) == 0) { mant <<= 1; --e; }
                    mant &= 0x03FFu;
                    fbits = sign | (uint32_t(e + 127) << 23) | (mant << 13);
                } else {
                    fbits = sign;
                }
            } else if (exp == 31) {
                fbits = sign | 0x7F800000u | (mant << 13);
            } else {
                fbits = sign | ((exp + 112u) << 23) | (mant << 13);
            }
            std::memcpy(&out[i], &fbits, sizeof(float));
        }
    } else {
        err = "Unsupported dtype " + tv.dtype + " for ViT tensor " + name;
        return false;
    }
    return true;
}

bool load_first_match_f32(const SafeTensorsShards& dir, const std::string& a, const std::string& b,
                          std::vector<float>& out, bool required, std::string& err) {
    if (dir.has(a)) return load_tensor_f32_opt(dir, a, out, true, err);
    if (dir.has(b)) return load_tensor_f32_opt(dir, b, out, true, err);
    if (required) err = "Missing ViT tensor: " + a + " (or " + b + ")";
    return !required;
}

inline double bicubic_keys_kernel(double x) {
    x = std::abs(x);
    constexpr double a = -0.5;
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    }
    if (x < 2.0) {
        return (((a * x - 5.0 * a) * x + 8.0 * a) * x) - 4.0 * a;
    }
    return 0.0;
}

inline double bilinear_tent_kernel(double x) {
    x = std::abs(x);
    return (x < 1.0) ? (1.0 - x) : 0.0;
}

struct ResampleTapRun {
    int start = 0;
    std::vector<float> weights;
};

std::vector<ResampleTapRun> build_resample_runs(int src_len, int dst_len, int resample) {
    std::vector<ResampleTapRun> runs(static_cast<size_t>(dst_len));
    if (src_len <= 0 || dst_len <= 0) return runs;

    const double scale = double(src_len) / double(dst_len);
    if (resample == kVitResampleNearest) {
        for (int i = 0; i < dst_len; ++i) {
            const double center = (double(i) + 0.5) * scale;
            const int sx = std::clamp(int(std::floor(center)), 0, src_len - 1);
            runs[size_t(i)].start = sx;
            runs[size_t(i)].weights.assign(1, 1.0f);
        }
        return runs;
    }

    const bool is_bilinear = (resample == kVitResampleBilinear);
    const double support = is_bilinear ? 1.0 : 2.0;
    const double filterscale = std::max(1.0, scale);
    const double eff_support = support * filterscale;
    const double inv_fs = 1.0 / filterscale;

    for (int i = 0; i < dst_len; ++i) {
        const double center = (double(i) + 0.5) * scale;
        const int xmin = std::max(0, int(std::floor(center - eff_support + 0.5)));
        const int xmax = std::min(src_len, int(std::floor(center + eff_support + 0.5)));
        auto& run = runs[size_t(i)];
        if (xmax <= xmin) {
            run.start = std::clamp(int(std::floor(center)), 0, src_len - 1);
            run.weights.assign(1, 1.0f);
            continue;
        }
        run.start = xmin;
        run.weights.resize(size_t(xmax - xmin));
        double wsum = 0.0;
        for (int sx = xmin; sx < xmax; ++sx) {
            const double d = (double(sx) + 0.5 - center) * inv_fs;
            const double w = is_bilinear ? bilinear_tent_kernel(d) : bicubic_keys_kernel(d);
            run.weights[size_t(sx - xmin)] = float(w);
            wsum += w;
        }
        if (std::abs(wsum) > 1e-12) {
            const float inv_wsum = float(1.0 / wsum);
            for (float& w : run.weights) w *= inv_wsum;
        } else {
            run.start = std::clamp(int(std::floor(center)), 0, src_len - 1);
            run.weights.assign(1, 1.0f);
        }
    }
    return runs;
}

} // namespace

bool decode_image_bytes(const std::vector<uint8_t>& raw, DecodedImageRgb& out, std::string& err) {
    if (raw.size() >= 8 && raw[0] == 137 && raw[1] == 'P' && raw[2] == 'N' && raw[3] == 'G') {
        return decode_png(raw, out, err);
    }
    if (raw.size() >= 2 && raw[0] == 'B' && raw[1] == 'M') {
        return decode_bmp(raw, out, err);
    }
    if (raw.size() >= 2 && raw[0] == 'P' && (raw[1] == '6' || raw[1] == '3')) {
        return decode_ppm(raw, out, err);
    }
    err = "Unsupported image encoding (supported pure-C++ formats: PNG, BMP, PPM)";
    return false;
}

bool decode_image_url_or_data_uri(const std::string& url, DecodedImageRgb& out, std::string& err) {
    if (url.empty()) {
        err = "Empty image_url";
        return false;
    }
    if (url.rfind("data:", 0) == 0) {
        size_t comma = url.find(',');
        if (comma == std::string::npos) {
            err = "Malformed data URI (missing comma)";
            return false;
        }
        std::vector<uint8_t> raw;
        if (!decode_base64_str(url.substr(comma + 1), raw)) {
            err = "Invalid base64 payload in data URI";
            return false;
        }
        return decode_image_bytes(raw, out, err);
    }
    std::string path = url;
    if (path.rfind("file://", 0) == 0) path = path.substr(7);
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        err = "Cannot open image path/URL: " + url;
        return false;
    }
    std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz > 64 * 1024 * 1024) {
        err = "Image file size out of range";
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
        err = "Failed reading image file";
        return false;
    }
    return decode_image_bytes(raw, out, err);
}

void smart_resize_hw(int h, int w, int factor, int min_pixels, int max_pixels, int& out_h, int& out_w) {
    if (h <= 0) h = factor;
    if (w <= 0) w = factor;
    auto round_mul = [&](double v) -> int {
        int r = int(std::llround(v / double(factor))) * factor;
        return std::max(factor, r);
    };
    int hb = round_mul(double(h));
    int wb = round_mul(double(w));
    long long area = static_cast<long long>(hb) * static_cast<long long>(wb);
    if (area > max_pixels) {
        double beta = std::sqrt(double(h) * double(w) / double(max_pixels));
        hb = std::max(factor, int(std::floor(double(h) / beta / double(factor))) * factor);
        wb = std::max(factor, int(std::floor(double(w) / beta / double(factor))) * factor);
    } else if (area < min_pixels) {
        double beta = std::sqrt(double(min_pixels) / (double(h) * double(w)));
        hb = std::max(factor, int(std::ceil(double(h) * beta / double(factor))) * factor);
        wb = std::max(factor, int(std::ceil(double(w) * beta / double(factor))) * factor);
    }
    out_h = hb;
    out_w = wb;
}

void resize_rgb_f32(const uint8_t* src_rgb, int src_h, int src_w, int dst_h, int dst_w, int resample,
                    std::vector<float>& out_rgb) {
    if (!src_rgb || src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0) {
        out_rgb.clear();
        return;
    }
    const size_t dst_elems = size_t(dst_h) * size_t(dst_w) * 3;
    out_rgb.resize(dst_elems);
    if (src_h == dst_h && src_w == dst_w) {
        for (size_t i = 0; i < dst_elems; ++i) {
            out_rgb[i] = float(src_rgb[i]);
        }
        return;
    }

    const auto x_runs = build_resample_runs(src_w, dst_w, resample);
    const auto y_runs = build_resample_runs(src_h, dst_h, resample);

    // Separable Pass 1: Horizontal [src_h, src_w, 3] -> [src_h, dst_w, 3]
    std::vector<float> tmp(size_t(src_h) * size_t(dst_w) * 3);
    #pragma omp parallel for schedule(static) if(src_h * dst_w > 4096)
    for (int y = 0; y < src_h; ++y) {
        const uint8_t* srow = src_rgb + size_t(y) * size_t(src_w) * 3;
        float* drow = tmp.data() + size_t(y) * size_t(dst_w) * 3;
        for (int dx = 0; dx < dst_w; ++dx) {
            const auto& run = x_runs[size_t(dx)];
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (size_t k = 0; k < run.weights.size(); ++k) {
                const float w = run.weights[k];
                const size_t off = size_t(run.start + int(k)) * 3;
                r += w * float(srow[off + 0]);
                g += w * float(srow[off + 1]);
                b += w * float(srow[off + 2]);
            }
            drow[size_t(dx) * 3 + 0] = r;
            drow[size_t(dx) * 3 + 1] = g;
            drow[size_t(dx) * 3 + 2] = b;
        }
    }

    // Separable Pass 2: Vertical [src_h, dst_w, 3] -> [dst_h, dst_w, 3], clamped to [0, 255]
    #pragma omp parallel for schedule(static) if(dst_h * dst_w > 4096)
    for (int dy = 0; dy < dst_h; ++dy) {
        const auto& run = y_runs[size_t(dy)];
        float* drow = out_rgb.data() + size_t(dy) * size_t(dst_w) * 3;
        for (int dx = 0; dx < dst_w; ++dx) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (size_t k = 0; k < run.weights.size(); ++k) {
                const float w = run.weights[k];
                const float* srow = tmp.data() + (size_t(run.start + int(k)) * size_t(dst_w) + size_t(dx)) * 3;
                r += w * srow[0];
                g += w * srow[1];
                b += w * srow[2];
            }
            drow[size_t(dx) * 3 + 0] = std::clamp(r, 0.0f, 255.0f);
            drow[size_t(dx) * 3 + 1] = std::clamp(g, 0.0f, 255.0f);
            drow[size_t(dx) * 3 + 2] = std::clamp(b, 0.0f, 255.0f);
        }
    }
}

void vit_linear_cpu(const float* x, const float* w_nk, const float* bias, float* y, int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        #pragma omp parallel for schedule(static) if(M * N > 256)
        for (int m = 0; m < M; ++m) {
            float* yr = y + size_t(m) * size_t(N);
            for (int n = 0; n < N; ++n) yr[n] = bias ? bias[n] : 0.0f;
        }
        return;
    }

    const int MC = (M >= 64) ? 16 : 4;
    const int NC = (N >= 128) ? 32 : 8;
    constexpr int KC = 256;
    const int m_tiles = (M + MC - 1) / MC;
    const int n_tiles = (N + NC - 1) / NC;

    #pragma omp parallel for collapse(2) schedule(static) if(M * N > 64)
    for (int mt = 0; mt < m_tiles; ++mt) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int m0 = mt * MC;
            const int m1 = std::min(m0 + MC, M);
            const int n0 = nt * NC;
            const int n1 = std::min(n0 + NC, N);

            for (int m = m0; m < m1; ++m) {
                float* yr = y + size_t(m) * size_t(N);
                if (bias) {
                    for (int n = n0; n < n1; ++n) yr[n] = bias[n];
                } else {
                    for (int n = n0; n < n1; ++n) yr[n] = 0.0f;
                }
            }

            for (int k0 = 0; k0 < K; k0 += KC) {
                const int klen = std::min(KC, K - k0);
                int m = m0;
                for (; m + 4 <= m1; m += 4) {
                    const float* x0 = x + size_t(m + 0) * size_t(K) + size_t(k0);
                    const float* x1 = x + size_t(m + 1) * size_t(K) + size_t(k0);
                    const float* x2 = x + size_t(m + 2) * size_t(K) + size_t(k0);
                    const float* x3 = x + size_t(m + 3) * size_t(K) + size_t(k0);
                    float* y0 = y + size_t(m + 0) * size_t(N);
                    float* y1 = y + size_t(m + 1) * size_t(N);
                    float* y2 = y + size_t(m + 2) * size_t(N);
                    float* y3 = y + size_t(m + 3) * size_t(N);

                    int n = n0;
                    for (; n + 2 <= n1; n += 2) {
                        const float* w0 = w_nk + size_t(n + 0) * size_t(K) + size_t(k0);
                        const float* w1 = w_nk + size_t(n + 1) * size_t(K) + size_t(k0);
                        float s00 = 0.0f, s01 = 0.0f;
                        float s10 = 0.0f, s11 = 0.0f;
                        float s20 = 0.0f, s21 = 0.0f;
                        float s30 = 0.0f, s31 = 0.0f;
                        #pragma omp simd reduction(+:s00,s01,s10,s11,s20,s21,s30,s31)
                        for (int k = 0; k < klen; ++k) {
                            const float xv0 = x0[k], xv1 = x1[k], xv2 = x2[k], xv3 = x3[k];
                            const float wv0 = w0[k], wv1 = w1[k];
                            s00 += xv0 * wv0; s01 += xv0 * wv1;
                            s10 += xv1 * wv0; s11 += xv1 * wv1;
                            s20 += xv2 * wv0; s21 += xv2 * wv1;
                            s30 += xv3 * wv0; s31 += xv3 * wv1;
                        }
                        y0[n + 0] += s00; y0[n + 1] += s01;
                        y1[n + 0] += s10; y1[n + 1] += s11;
                        y2[n + 0] += s20; y2[n + 1] += s21;
                        y3[n + 0] += s30; y3[n + 1] += s31;
                    }
                    for (; n < n1; ++n) {
                        const float* w0 = w_nk + size_t(n) * size_t(K) + size_t(k0);
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        #pragma omp simd reduction(+:s0,s1,s2,s3)
                        for (int k = 0; k < klen; ++k) {
                            const float wv = w0[k];
                            s0 += x0[k] * wv;
                            s1 += x1[k] * wv;
                            s2 += x2[k] * wv;
                            s3 += x3[k] * wv;
                        }
                        y0[n] += s0; y1[n] += s1; y2[n] += s2; y3[n] += s3;
                    }
                }
                for (; m < m1; ++m) {
                    const float* xm = x + size_t(m) * size_t(K) + size_t(k0);
                    float* ym = y + size_t(m) * size_t(N);
                    int n = n0;
                    for (; n + 2 <= n1; n += 2) {
                        const float* w0 = w_nk + size_t(n + 0) * size_t(K) + size_t(k0);
                        const float* w1 = w_nk + size_t(n + 1) * size_t(K) + size_t(k0);
                        float s0 = 0.0f, s1 = 0.0f;
                        #pragma omp simd reduction(+:s0,s1)
                        for (int k = 0; k < klen; ++k) {
                            const float xv = xm[k];
                            s0 += xv * w0[k];
                            s1 += xv * w1[k];
                        }
                        ym[n + 0] += s0;
                        ym[n + 1] += s1;
                    }
                    for (; n < n1; ++n) {
                        const float* w0 = w_nk + size_t(n) * size_t(K) + size_t(k0);
                        float s = 0.0f;
                        #pragma omp simd reduction(+:s)
                        for (int k = 0; k < klen; ++k) s += xm[k] * w0[k];
                        ym[n] += s;
                    }
                }
            }
        }
    }
}

void LsVisionEncoder::compute_image_grid(int src_h, int src_w, int& merged_h, int& merged_w, int& num_merged) {
    int rh = 0, rw = 0;
    smart_resize_hw(src_h, src_w, kVitPatch * kVitMerge, kVitMinPixels, kVitMaxPixels, rh, rw);
    int gh = rh / kVitPatch;
    int gw = rw / kVitPatch;
    merged_h = gh / kVitMerge;
    merged_w = gw / kVitMerge;
    num_merged = merged_h * merged_w;
}

void LsVisionEncoder::compute_image_grid_for_encoder(int src_h, int src_w, int& merged_h, int& merged_w, int& num_merged) const {
    int rh = 0, rw = 0;
    smart_resize_hw(src_h, src_w, patch_ * merge_, min_pixels_, max_pixels_, rh, rw);
    int gh = rh / patch_;
    int gw = rw / patch_;
    merged_h = gh / merge_;
    merged_w = gw / merge_;
    num_merged = merged_h * merged_w;
}

bool LsVisionEncoder::load_preprocessor_config(const std::string& model_dir, std::string& err) {
    LsModelConfig cfg;
    if (!LsModelConfig::load_from_dir(model_dir, cfg, err)) {
        return false;
    }
    min_pixels_ = cfg.vit_min_pixels;
    max_pixels_ = cfg.vit_max_pixels;
    resample_ = cfg.vit_resample;
    patch_ = cfg.vit_patch_size;
    t_patch_ = cfg.vit_temporal_patch_size;
    merge_ = cfg.vit_merge_size;
    return true;
}

bool LsVisionEncoder::load_from_safetensors(const std::string& model_dir, std::string& err) {
    loaded_ = false;
    LsModelConfig cfg;
    if (!LsModelConfig::load_from_dir(model_dir, cfg, err)) {
        return false;
    }
    min_pixels_ = cfg.vit_min_pixels;
    max_pixels_ = cfg.vit_max_pixels;
    resample_ = cfg.vit_resample;
    patch_ = cfg.vit_patch_size;
    t_patch_ = cfg.vit_temporal_patch_size;
    merge_ = cfg.vit_merge_size;

    SafeTensorsShards dir;
    try {
        dir.open_dir(model_dir);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    std::string pfx = "visual.";
    if (dir.has("model.visual.patch_embed.proj.weight")) {
        pfx = "model.visual.";
    } else if (dir.has("visual.patch_embed.proj.weight")) {
        pfx = "visual.";
    } else if (dir.has("vision_tower.patch_embed.proj.weight")) {
        pfx = "vision_tower.";
    }

    if (!load_tensor_f32_opt(dir, pfx + "patch_embed.proj.weight", patch_proj_w_, true, err)) return false;
    if (!load_tensor_f32_opt(dir, pfx + "patch_embed.proj.bias", patch_proj_b_, false, err)) return false;
    if (patch_proj_b_.empty()) patch_proj_b_.assign(size_t(hidden_), 0.0f);
    if (!load_tensor_f32_opt(dir, pfx + "pos_embed.weight", pos_embed_, true, err)) return false;

    blocks_.clear();
    blocks_.resize(size_t(depth_));
    for (int i = 0; i < depth_; ++i) {
        auto& blk = blocks_[size_t(i)];
        std::string bp = pfx + "blocks." + std::to_string(i) + ".";
        if (!load_tensor_f32_opt(dir, bp + "norm1.weight", blk.norm1_w, true, err)) return false;
        if (!load_tensor_f32_opt(dir, bp + "norm1.bias",   blk.norm1_b, true, err)) return false;
        if (!load_tensor_f32_opt(dir, bp + "attn.qkv.weight", blk.qkv_w, true, err)) return false;
        if (!load_tensor_f32_opt(dir, bp + "attn.qkv.bias",   blk.qkv_b, true, err)) return false;
        if (!load_tensor_f32_opt(dir, bp + "attn.proj.weight", blk.proj_w, true, err)) return false;
        if (!load_tensor_f32_opt(dir, bp + "attn.proj.bias",   blk.proj_b, true, err)) return false;
        if (!load_tensor_f32_opt(dir, bp + "norm2.weight", blk.norm2_w, true, err)) return false;
        if (!load_tensor_f32_opt(dir, bp + "norm2.bias",   blk.norm2_b, true, err)) return false;
        if (!load_first_match_f32(dir, bp + "mlp.linear_fc1.weight", bp + "mlp.fc1.weight", blk.fc1_w, true, err)) return false;
        if (!load_first_match_f32(dir, bp + "mlp.linear_fc1.bias",   bp + "mlp.fc1.bias",   blk.fc1_b, true, err)) return false;
        if (!load_first_match_f32(dir, bp + "mlp.linear_fc2.weight", bp + "mlp.fc2.weight", blk.fc2_w, true, err)) return false;
        if (!load_first_match_f32(dir, bp + "mlp.linear_fc2.bias",   bp + "mlp.fc2.bias",   blk.fc2_b, true, err)) return false;
        if (i == 0 && !blk.fc1_b.empty()) {
            inter_ = int(blk.fc1_b.size());
        }
    }

    if (!load_tensor_f32_opt(dir, pfx + "merger.norm.weight", merger_norm_w_, true, err)) return false;
    if (!load_tensor_f32_opt(dir, pfx + "merger.norm.bias",   merger_norm_b_, true, err)) return false;
    merger_norm_dim_ = int(merger_norm_w_.size());

    // When disable_merger_proj == true (or merger.linear_fc1/fc2 absent), load top-level
    // linear_proj.{0,2}.{weight,bias} (nn.Sequential(Linear, nn.GELU(), Linear) -> gelu_exact).
    const bool use_linear_proj = cfg.has_config_json
                                     ? (cfg.disable_merger_proj || !dir.has(pfx + "merger.linear_fc1.weight"))
                                     : !dir.has(pfx + "merger.linear_fc1.weight");
    if (use_linear_proj) {
        if (!load_tensor_f32_opt(dir, "linear_proj.0.weight", merger_fc1_w_, true, err)) return false;
        if (!load_tensor_f32_opt(dir, "linear_proj.0.bias",   merger_fc1_b_, true, err)) return false;
        if (!load_tensor_f32_opt(dir, "linear_proj.2.weight", merger_fc2_w_, true, err)) return false;
        if (!load_tensor_f32_opt(dir, "linear_proj.2.bias",   merger_fc2_b_, true, err)) return false;
    } else {
        if (!load_tensor_f32_opt(dir, pfx + "merger.linear_fc1.weight", merger_fc1_w_, true, err)) return false;
        if (!load_tensor_f32_opt(dir, pfx + "merger.linear_fc1.bias",   merger_fc1_b_, true, err)) return false;
        if (!load_tensor_f32_opt(dir, pfx + "merger.linear_fc2.weight", merger_fc2_w_, true, err)) return false;
        if (!load_tensor_f32_opt(dir, pfx + "merger.linear_fc2.bias",   merger_fc2_b_, true, err)) return false;
    }
    merger_mid_dim_ = int(merger_fc1_b_.size());
    merger_out_dim_ = int(merger_fc2_b_.size());

    loaded_ = true;
    return true;
}

bool LsVisionEncoder::encode_image(const DecodedImageRgb& img, VitImageTokens& out, std::string& err,
                                   const std::atomic<bool>* cancel_flag) const {
    if (!loaded_) {
        err = "LsVisionEncoder is not loaded";
        return false;
    }
    if (img.width <= 0 || img.height <= 0 || img.rgb.size() < size_t(img.width) * size_t(img.height) * 3) {
        err = "Invalid DecodedImageRgb input";
        return false;
    }

    int rh = 0, rw = 0;
    smart_resize_hw(img.height, img.width, patch_ * merge_, min_pixels_, max_pixels_, rh, rw);
    const int gh = rh / patch_;
    const int gw = rw / patch_;
    const int mh_cnt = gh / merge_;
    const int mw_cnt = gw / merge_;
    const int N = gh * gw;
    const int M_merged = mh_cnt * mw_cnt;

    out.grid_t = 1;
    out.grid_h = gh;
    out.grid_w = gw;
    out.merged_h = mh_cnt;
    out.merged_w = mw_cnt;
    out.num_merged_tokens = M_merged;

    // 1. Bicubic (resample=3, Catmull-Rom / Keys a=-0.5) resize clamped to [0, 255] + CLIP normalize -> CHW [3, rh, rw]
    std::vector<float> resized_rgb;
    resize_rgb_f32(img.rgb.data(), img.height, img.width, rh, rw, resample_, resized_rgb);
    std::vector<float> chw(size_t(3) * size_t(rh) * size_t(rw));
    const size_t plane = size_t(rh) * size_t(rw);
    #pragma omp parallel for schedule(static) if(plane > 4096)
    for (size_t p = 0; p < plane; ++p) {
        for (int c = 0; c < 3; ++c) {
            const float v = std::clamp(resized_rgb[p * 3 + size_t(c)], 0.0f, 255.0f);
            chw[size_t(c) * plane + p] = ((v / 255.0f) - kClipMean[c]) / kClipStd[c];
        }
    }

    // 2. Conv3d(t=2, p=16) unfold in exact 2x2 merge order [bh, bw, mh, mw] -> [N, 1536]
    const int kFlat = 3 * t_patch_ * patch_ * patch_;
    std::vector<float> patches(size_t(N) * size_t(kFlat));
    std::vector<int> patch_h_idx(static_cast<size_t>(N));
    std::vector<int> patch_w_idx(static_cast<size_t>(N));
    for (int bh = 0; bh < mh_cnt; ++bh) {
        for (int bw = 0; bw < mw_cnt; ++bw) {
            for (int mh = 0; mh < merge_; ++mh) {
                for (int mw = 0; mw < merge_; ++mw) {
                    const int idx = ((bh * mw_cnt + bw) * merge_ + mh) * merge_ + mw;
                    const int py = bh * merge_ + mh;
                    const int px = bw * merge_ + mw;
                    patch_h_idx[idx] = py;
                    patch_w_idx[idx] = px;
                    float* dst = &patches[size_t(idx) * size_t(kFlat)];
                    int off = 0;
                    for (int c = 0; c < 3; ++c) {
                        for (int tp = 0; tp < t_patch_; ++tp) {
                            (void)tp;
                            for (int iy = 0; iy < patch_; ++iy) {
                                int gy = py * patch_ + iy;
                                for (int ix = 0; ix < patch_; ++ix) {
                                    int gx = px * patch_ + ix;
                                    dst[off++] = chw[size_t(c) * size_t(rh) * size_t(rw) + size_t(gy) * size_t(rw) + size_t(gx)];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    std::vector<float> x(size_t(N) * size_t(hidden_));
    linear_cpu(patches.data(), patch_proj_w_.data(), patch_proj_b_.data(), x.data(), N, hidden_, kFlat);

    // 3. Bilinear interpolated 48x48 pos_embed added in merged patch order
    const int PG = pos_grid_;
    for (int idx = 0; idx < N; ++idx) {
        float hy = (gh > 1) ? (float(patch_h_idx[idx]) * float(PG - 1) / float(gh - 1)) : 0.0f;
        float wx = (gw > 1) ? (float(patch_w_idx[idx]) * float(PG - 1) / float(gw - 1)) : 0.0f;
        int y0 = int(std::floor(hy)), y1 = std::min(y0 + 1, PG - 1);
        int x0 = int(std::floor(wx)), x1 = std::min(x0 + 1, PG - 1);
        float dy = hy - float(y0), dx = wx - float(x0);
        const float* e00 = &pos_embed_[size_t(y0 * PG + x0) * size_t(hidden_)];
        const float* e01 = &pos_embed_[size_t(y0 * PG + x1) * size_t(hidden_)];
        const float* e10 = &pos_embed_[size_t(y1 * PG + x0) * size_t(hidden_)];
        const float* e11 = &pos_embed_[size_t(y1 * PG + x1) * size_t(hidden_)];
        float* xr = &x[size_t(idx) * size_t(hidden_)];
        for (int d = 0; d < hidden_; ++d) {
            float pe = (e00[d] * (1.0f - dx) + e01[d] * dx) * (1.0f - dy)
                     + (e10[d] * (1.0f - dx) + e11[d] * dx) * dy;
            xr[d] += pe;
        }
    }

    // 4. 2D RoPE cos/sin table [N, head_dim_] (h_freqs + w_freqs, doubled)
    const int rot_half = head_dim_ / 2;   // 36
    const int rot_qtr  = rot_half / 2;    // 18
    std::vector<float> inv_freq(static_cast<size_t>(rot_qtr));
    for (int i = 0; i < rot_qtr; ++i) {
        inv_freq[i] = 1.0f / std::pow(10000.0f, float(2 * i) / float(rot_half));
    }
    std::vector<float> rope_cos(size_t(N) * size_t(head_dim_));
    std::vector<float> rope_sin(size_t(N) * size_t(head_dim_));
    for (int n = 0; n < N; ++n) {
        float hpos = float(patch_h_idx[n]);
        float wpos = float(patch_w_idx[n]);
        float* cptr = &rope_cos[size_t(n) * size_t(head_dim_)];
        float* sptr = &rope_sin[size_t(n) * size_t(head_dim_)];
        for (int i = 0; i < rot_qtr; ++i) {
            float ah = hpos * inv_freq[i];
            float aw = wpos * inv_freq[i];
            cptr[i]              = std::cos(ah);
            cptr[i + rot_qtr]    = std::cos(aw);
            cptr[i + rot_half]   = cptr[i];
            cptr[i + rot_half + rot_qtr] = cptr[i + rot_qtr];
            sptr[i]              = std::sin(ah);
            sptr[i + rot_qtr]    = std::sin(aw);
            sptr[i + rot_half]   = sptr[i];
            sptr[i + rot_half + rot_qtr] = sptr[i + rot_qtr];
        }
    }

    auto apply_2d_rope = [&](std::vector<float>& buf, int stride_3h, int offset_h) {
        #pragma omp parallel for collapse(2) schedule(static)
        for (int n = 0; n < N; ++n) {
            for (int h = 0; h < heads_; ++h) {
                float* vec = &buf[size_t(n) * size_t(stride_3h) + size_t(offset_h + h * head_dim_)];
                const float* cs = &rope_cos[size_t(n) * size_t(head_dim_)];
                const float* sn = &rope_sin[size_t(n) * size_t(head_dim_)];
                for (int i = 0; i < rot_half; ++i) {
                    float x0 = vec[i];
                    float x1 = vec[i + rot_half];
                    vec[i]            = x0 * cs[i] - x1 * sn[i];
                    vec[i + rot_half] = x1 * cs[i + rot_half] + x0 * sn[i + rot_half];
                }
            }
        }
    };

    // 5. 27 ViT Transformer Blocks
    std::vector<float> ln_buf(size_t(N) * size_t(hidden_));
    std::vector<float> qkv(size_t(N) * size_t(3 * hidden_));
    std::vector<float> attn_out(size_t(N) * size_t(hidden_));
    std::vector<float> proj_out(size_t(N) * size_t(hidden_));
    std::vector<float> mlp_mid(size_t(N) * size_t(inter_));
    std::vector<float> mlp_out(size_t(N) * size_t(hidden_));
    const float attn_scale = 1.0f / std::sqrt(float(head_dim_));
    const int n_threads = std::max(1, omp_get_max_threads());
    const size_t scores_stride = ((static_cast<size_t>(N) + 15u) / 16u) * 16u;
    std::vector<float> attn_scores_buf(static_cast<size_t>(n_threads) * scores_stride);

    for (int l = 0; l < depth_; ++l) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            err = "ViT encoding cancelled by client disconnect";
            return false;
        }
        const auto& blk = blocks_[size_t(l)];
        layernorm_cpu(x.data(), blk.norm1_w.data(), blk.norm1_b.data(), ln_buf.data(), N, hidden_, 1e-6f);
        linear_cpu(ln_buf.data(), blk.qkv_w.data(), blk.qkv_b.data(), qkv.data(), N, 3 * hidden_, hidden_);
        apply_2d_rope(qkv, 3 * hidden_, 0);
        apply_2d_rope(qkv, 3 * hidden_, hidden_);

        #pragma omp parallel num_threads(n_threads)
        {
            const int tid = omp_get_thread_num();
            float* scores = attn_scores_buf.data() + static_cast<size_t>(tid) * scores_stride;
            #pragma omp for collapse(2) schedule(static)
            for (int n = 0; n < N; ++n) {
                for (int h = 0; h < heads_; ++h) {
                    const float* qvec = &qkv[size_t(n) * size_t(3 * hidden_) + size_t(h * head_dim_)];
                    float max_s = -1e38f;
                    for (int m = 0; m < N; ++m) {
                        const float* kvec = &qkv[size_t(m) * size_t(3 * hidden_) + size_t(hidden_ + h * head_dim_)];
                        float s = 0.0f;
                        #pragma omp simd reduction(+:s)
                        for (int d = 0; d < head_dim_; ++d) s += qvec[d] * kvec[d];
                        s *= attn_scale;
                        scores[m] = s;
                        if (s > max_s) max_s = s;
                    }
                    float sum_e = 0.0f;
                    for (int m = 0; m < N; ++m) {
                        scores[m] = std::exp(scores[m] - max_s);
                        sum_e += scores[m];
                    }
                    float inv = 1.0f / (sum_e + 1e-12f);
                    float* ovec = &attn_out[size_t(n) * size_t(hidden_) + size_t(h * head_dim_)];
                    std::fill(ovec, ovec + head_dim_, 0.0f);
                    for (int m = 0; m < N; ++m) {
                        float w_sm = scores[m] * inv;
                        const float* vvec = &qkv[size_t(m) * size_t(3 * hidden_) + size_t(2 * hidden_ + h * head_dim_)];
                        #pragma omp simd
                        for (int d = 0; d < head_dim_; ++d) ovec[d] += w_sm * vvec[d];
                    }
                }
            }
        }

        linear_cpu(attn_out.data(), blk.proj_w.data(), blk.proj_b.data(), proj_out.data(), N, hidden_, hidden_);
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];

        layernorm_cpu(x.data(), blk.norm2_w.data(), blk.norm2_b.data(), ln_buf.data(), N, hidden_, 1e-6f);
        linear_cpu(ln_buf.data(), blk.fc1_w.data(), blk.fc1_b.data(), mlp_mid.data(), N, inter_, hidden_);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < mlp_mid.size(); ++i) mlp_mid[i] = gelu_tanh_approx(mlp_mid[i]);
        linear_cpu(mlp_mid.data(), blk.fc2_w.data(), blk.fc2_b.data(), mlp_out.data(), N, hidden_, inter_);
        for (size_t i = 0; i < x.size(); ++i) x[i] += mlp_out[i];
    }

    // 6. Merger: norm (either pre-concat [N, 1152] or post-concat [M_merged, 4608]) -> fc1 -> GELU -> fc2 [M_merged, 2560]
    const int merge_in_dim = hidden_ * (merge_ * merge_); // 4608
    std::vector<float> merged_in(size_t(M_merged) * size_t(merge_in_dim));
    if (merger_norm_dim_ == hidden_) {
        std::vector<float> normed(x.size());
        layernorm_cpu(x.data(), merger_norm_w_.data(), merger_norm_b_.data(), normed.data(), N, hidden_, 1e-6f);
        std::memcpy(merged_in.data(), normed.data(), merged_in.size() * sizeof(float));
    } else {
        layernorm_cpu(x.data(), merger_norm_w_.data(), merger_norm_b_.data(), merged_in.data(), M_merged, merge_in_dim, 1e-6f);
    }

    std::vector<float> merger_mid(size_t(M_merged) * size_t(merger_mid_dim_));
    linear_cpu(merged_in.data(), merger_fc1_w_.data(), merger_fc1_b_.data(), merger_mid.data(), M_merged, merger_mid_dim_, merge_in_dim);
    for (float& v : merger_mid) v = gelu_exact(v);

    std::vector<float> merger_out(size_t(M_merged) * size_t(merger_out_dim_));
    linear_cpu(merger_mid.data(), merger_fc2_w_.data(), merger_fc2_b_.data(), merger_out.data(), M_merged, merger_out_dim_, merger_mid_dim_);

    out.embeddings_bf16.resize(merger_out.size());
    for (size_t i = 0; i < merger_out.size(); ++i) {
        out.embeddings_bf16[i] = vit_f32_to_bf16(merger_out[i]);
    }
    return true;
}

} // namespace lingsante
