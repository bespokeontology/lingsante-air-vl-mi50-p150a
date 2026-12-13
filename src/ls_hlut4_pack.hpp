// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure-C++17 WHT128-HLUT4 (4.125 bpw) Quantizer, SwiGLU + Per-Layer Clamp Helpers,
// Lloyd-Max 16 Solver, M-RoPE Inv-Freq Builder, and Castagnoli CRC32C for LingSante-3.1-air-VL.
// Zero Python anywhere.

#include "ls_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lingsante {

inline constexpr int kTileRows     = 32;
inline constexpr int kTileCols     = 32;
inline constexpr int kTileWeights  = 1024;
inline constexpr int kScaleGroups  = 8;
inline constexpr int kGroupWeights = 128;

inline uint32_t crc32c_update(uint32_t crc, const void* data, size_t len) noexcept {
    static const std::array<uint32_t, 256> tbl = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return ~c;
}

inline uint16_t f32_to_bf16_rne(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = uint32_t(b) << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, 4);
    return x;
}

inline uint16_t f32_to_fp16_rne(float x) noexcept {
    uint32_t f = 0;
    std::memcpy(&f, &x, 4);
    const uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = int32_t((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t h = mant >> shift;
        if ((mant & mask) > half_bit || ((mant & mask) == half_bit && (h & 1u))) ++h;
        return uint16_t(sign | h);
    }
    if (exp >= 31) return uint16_t(sign | 0x7BFFu);
    uint32_t h = uint32_t(exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
        ++h;
        if ((h & 0x7C00u) == 0x7C00u) return uint16_t(sign | 0x7BFFu);
    }
    return uint16_t(sign | h);
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sgn = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (man == 0u) u = sgn;
        else {
            uint32_t m = man, e = 113u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            u = sgn | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        u = sgn | 0x7F800000u | (man << 13);
    } else {
        u = sgn | ((exp + 112u) << 23) | (man << 13);
    }
    float x = 0.0f;
    std::memcpy(&x, &u, 4);
    return x;
}

// Exact LingSante-3.1-air-VL SwiGLU with per-layer swiglu_limit clamping
inline float ls_swiglu_clamp(float g, float u, float swiglu_limit) noexcept {
    float g_val = g / (1.0f + std::exp(-g)); // silu(g)
    float u_val = u;
    if (swiglu_limit > 0.0f) {
        g_val = std::fmin(g_val, swiglu_limit);
        u_val = std::fmax(-swiglu_limit, std::fmin(u_val, swiglu_limit));
    }
    return g_val * u_val;
}

inline std::vector<uint64_t> make_wht_signs(int K, uint64_t seed) {
    const int nblk = K / kWhtBlock;
    std::vector<uint64_t> s(size_t(nblk) * 2u, 0ULL);
    uint64_t st = seed;
    auto splitmix64 = [&]() -> uint64_t {
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    for (size_t i = 0; i < s.size(); ++i) s[i] = splitmix64();
    return s;
}

inline void wht128_block(float* v, const uint64_t* signs_2u64) noexcept {
    constexpr float kInvSqrt128 = 0.08838834764831844655f;
    if (signs_2u64 != nullptr) {
        const uint64_t s0 = signs_2u64[0], s1 = signs_2u64[1];
        for (int i = 0; i < 64; ++i) if ((s0 >> i) & 1ULL) v[i] = -v[i];
        for (int i = 0; i < 64; ++i) if ((s1 >> i) & 1ULL) v[64 + i] = -v[64 + i];
    }
    for (int len = 1; len < 128; len <<= 1) {
        const int step = len << 1;
        for (int base = 0; base < 128; base += step) {
            for (int j = 0; j < len; ++j) {
                const float a = v[base + j];
                const float b = v[base + j + len];
                v[base + j] = a + b;
                v[base + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) v[i] *= kInvSqrt128;
}

inline void wht128_rows(const float* in, float* out, int rows, int K,
                        const std::vector<uint64_t>& signs) {
    const int nblk = K / 128;
    #pragma omp parallel for schedule(static) if(rows >= 16)
    for (int r = 0; r < rows; ++r) {
        const float* xr = in + size_t(r) * size_t(K);
        float* yr = out + size_t(r) * size_t(K);
        if (yr != xr) std::memcpy(yr, xr, size_t(K) * sizeof(float));
        for (int b = 0; b < nblk; ++b) wht128_block(yr + b * 128, &signs[size_t(b) * 2]);
    }
}

struct LloydMax16Solution {
    std::array<double, 8> levels{};
    std::array<double, 7> thresholds{};
    double mse = 0.0;
};

inline const LloydMax16Solution& hlut4_lloyd_max() {
    static const LloydMax16Solution sol = []() {
        auto gpdf = [](double x) noexcept -> double {
            static const double kInvSqrt2Pi = 1.0 / std::sqrt(2.0 * std::acos(-1.0));
            return kInvSqrt2Pi * std::exp(-0.5 * x * x);
        };
        auto gcdf = [](double x) noexcept -> double { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
        auto pos_q = [&](double p) noexcept -> double {
            const double target = 0.5 * (1.0 + p);
            double lo = 0.0, hi = 1.0;
            while (gcdf(hi) < target) hi *= 2.0;
            for (int it = 0; it < 256; ++it) {
                double mid = 0.5 * (lo + hi);
                if (gcdf(mid) < target) lo = mid; else hi = mid;
                if (hi - lo <= 1e-15) break;
            }
            return 0.5 * (lo + hi);
        };
        LloydMax16Solution s;
        for (int i = 0; i < 8; ++i) s.levels[size_t(i)] = pos_q((double(i) + 0.5) / 8.0);
        for (int it = 0; it < 4000; ++it) {
            for (int i = 0; i < 7; ++i) s.thresholds[size_t(i)] = 0.5 * (s.levels[size_t(i)] + s.levels[size_t(i + 1)]);
            double max_delta = 0.0;
            for (int i = 0; i < 8; ++i) {
                const double a = (i == 0) ? 0.0 : s.thresholds[size_t(i - 1)];
                const bool inf_b = (i == 7);
                const double b = inf_b ? 1e308 : s.thresholds[size_t(i)];
                const double pb = inf_b ? 1.0 : gcdf(b);
                const double fb = inf_b ? 0.0 : gpdf(b);
                const double pa = gcdf(a);
                const double fa = gpdf(a);
                const double mass = 2.0 * (pb - pa);
                const double first = 2.0 * (fa - fb);
                const double c = (mass > 1e-30) ? (first / mass) : s.levels[size_t(i)];
                max_delta = std::max(max_delta, std::abs(c - s.levels[size_t(i)]));
                s.levels[size_t(i)] = c;
            }
            if (max_delta <= 1e-13) break;
        }
        for (int i = 0; i < 7; ++i) s.thresholds[size_t(i)] = 0.5 * (s.levels[size_t(i)] + s.levels[size_t(i + 1)]);
        double sq = 0.0;
        for (int i = 0; i < 8; ++i) {
            const double a = (i == 0) ? 0.0 : s.thresholds[size_t(i - 1)];
            const bool inf_b = (i == 7);
            const double b = inf_b ? 1e308 : s.thresholds[size_t(i)];
            const double pb = inf_b ? 1.0 : gcdf(b);
            const double pa = gcdf(a);
            const double mass = 2.0 * (pb - pa);
            sq += mass * s.levels[size_t(i)] * s.levels[size_t(i)];
        }
        s.mse = 1.0 - sq;
        return s;
    }();
    return sol;
}

// Planar SoA Block Layout (64-byte cacheline / Tensix / Wave64 aligned, 1x128 row-block scales):
struct alignas(64) PackedBlockIndices64 {
    uint32_t nibbles[16];  // 16 * 8 = 128 monotonic 0..15 indices; Wave64 lane k reads nibbles[k & 15] coalesced
};
static_assert(sizeof(PackedBlockIndices64) == kPackedBlockBytes, "Exact 64-byte cacheline / NOC burst");

struct alignas(64) MatrixHlut4Header64 {
    uint16_t centroids_fp16[16];  // 32 B: 16 symmetric kurtosis-matched Lloyd-Max levels in [-2.7326, +2.7326]
    uint64_t sign_seed_lo;        //  8 B: deterministic Rademacher sign mask [0..63]
    uint64_t sign_seed_hi;        //  8 B: deterministic Rademacher sign mask [64..127]
    float    inv_sqrt_128;        //  4 B: 1.0f / sqrt(128.0f) = 0.0883883476f
    float    calibration_sqnr_db; //  4 B: recorded FP64 LDLQ SQNR receipt
    uint32_t rows;                //  4 B: 768 or 2560
    uint32_t cols;                //  4 B: 2560 or 768
};
static_assert(sizeof(MatrixHlut4Header64) == kMatrixHeaderBytes, "Exact 64-byte matrix codebook header");

// 16-level symmetric Gaussian Lloyd-Max centroids ordered monotonically 0..15
inline constexpr std::array<double, 16> kGaussianLloydMax16 = {
    -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284,
     0.1284,  0.3880,  0.6568,  0.9423,  1.2562,  1.6180,  2.0690,  2.7326
};

inline std::array<uint16_t, 16> hlut4_centroids_fp16() noexcept {
    std::array<uint16_t, 16> out{};
    for (int i = 0; i < 16; ++i) {
        out[size_t(i)] = f32_to_fp16_rne(float(kGaussianLloydMax16[size_t(i)]));
    }
    return out;
}

inline void fwht128_fp64(double* x, uint64_t sign_lo, uint64_t sign_hi, bool apply_signs_before) noexcept {
    constexpr double kNorm = 0.08838834764831845; // 1 / sqrt(128)
    if (apply_signs_before) {
        for (uint32_t i = 0; i < 64; ++i) {
            if ((sign_lo >> i) & 1ULL) x[i] = -x[i];
            if ((sign_hi >> i) & 1ULL) x[i + 64] = -x[i + 64];
        }
    }
    for (uint32_t len = 1; len < 128; len <<= 1) {
        for (uint32_t i = 0; i < 128; i += (len << 1)) {
            for (uint32_t j = 0; j < len; ++j) {
                const double u = x[i + j];
                const double v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (uint32_t i = 0; i < 128; ++i) x[i] *= kNorm;
    if (!apply_signs_before) {
        for (uint32_t i = 0; i < 64; ++i) {
            if ((sign_lo >> i) & 1ULL) x[i] = -x[i];
            if ((sign_hi >> i) & 1ULL) x[i + 64] = -x[i + 64];
        }
    }
}

// Computes unit upper-triangular U (reverse-Cholesky LDL^T on [128,128] rotated Hessian) with adaptive damping
inline bool cholesky_ldlt_feedback_128(const double* h_hess, double* u_feedback, double damp_rel = 0.01) {
    if (h_hess == nullptr) {
        std::memset(u_feedback, 0, sizeof(double) * 128u * 128u);
        for (uint32_t i = 0; i < 128; ++i) u_feedback[i * 128 + i] = 1.0;
        return true;
    }
    double diag_mean = 0.0;
    for (uint32_t i = 0; i < 128; ++i) diag_mean += h_hess[i * 128 + i];
    diag_mean /= 128.0;
    if (!(diag_mean > 1e-30)) {
        std::memset(u_feedback, 0, sizeof(double) * 128u * 128u);
        for (uint32_t i = 0; i < 128; ++i) u_feedback[i * 128 + i] = 1.0;
        return true;
    }

    double damp = damp_rel * diag_mean;
    std::array<double, 128 * 128> a{};
    std::array<double, 128 * 128> l_rev{};
    std::array<double, 128> d_rev{};

    for (int attempt = 0; attempt < 8; ++attempt) {
        for (size_t i = 0; i < a.size(); ++i) a[i] = h_hess[i];
        for (uint32_t i = 0; i < 128; ++i) a[i * 128 + i] += damp;
        l_rev.fill(0.0);
        d_rev.fill(0.0);

        bool ok = true;
        for (int k = 127; k >= 0; --k) {
            double sum_d = a[k * 128 + k];
            for (int j = 127; j > k; --j) {
                sum_d -= l_rev[k * 128 + j] * l_rev[k * 128 + j] * d_rev[j];
            }
            if (!(sum_d > 1e-18)) {
                ok = false;
                damp *= 4.0;
                break;
            }
            d_rev[k] = sum_d;
            l_rev[k * 128 + k] = 1.0;
            for (int i = k - 1; i >= 0; --i) {
                double s = a[i * 128 + k];
                for (int j = 127; j > k; --j) {
                    s -= l_rev[i * 128 + j] * l_rev[k * 128 + j] * d_rev[j];
                }
                l_rev[i * 128 + k] = s / sum_d;
            }
        }
        if (ok) {
            for (uint32_t i = 0; i < 128 * 128; ++i) u_feedback[i] = l_rev[i];
            return true;
        }
    }
    std::memset(u_feedback, 0, sizeof(double) * 128u * 128u);
    for (uint32_t i = 0; i < 128; ++i) u_feedback[i * 128 + i] = 1.0;
    return false;
}

inline void quantize_block128_ldlq_hlut4(
    const double* w_in,
    const double* u_feedback,
    uint64_t sign_lo,
    uint64_t sign_hi,
    PackedBlockIndices64* out_idx,
    uint16_t* out_scale_fp16,
    double* w_dequant_out = nullptr)
{
    double w_rot[128];
    std::memcpy(w_rot, w_in, sizeof(w_rot));
    fwht128_fp64(w_rot, sign_lo, sign_hi, true);

    double sq_sum = 0.0;
    for (uint32_t i = 0; i < 128; ++i) sq_sum += w_rot[i] * w_rot[i];
    const float rms_f32 = static_cast<float>(std::sqrt(sq_sum / 128.0 + 1e-30));
    const uint16_t scale_h = f32_to_fp16_rne(rms_f32);
    *out_scale_fp16 = scale_h;
    const double scale = static_cast<double>(fp16_to_f32(scale_h));
    const double inv_s = (scale > 1e-20) ? (1.0 / scale) : 0.0;

    std::array<uint8_t, 128> q_nib{};
    std::array<double, 128> w_q_rot{};
    std::array<double, 128> work{};
    for (uint32_t i = 0; i < 128; ++i) work[i] = w_rot[i];

    for (int k = 127; k >= 0; --k) {
        const double z = work[k] * inv_s;
        uint8_t best_idx = 0;
        double best_err = std::abs(z - kGaussianLloydMax16[0]);
        for (uint8_t c = 1; c < 16; ++c) {
            const double e = std::abs(z - kGaussianLloydMax16[c]);
            if (e < best_err) {
                best_err = e;
                best_idx = c;
            }
        }
        q_nib[k] = best_idx;
        const double q_val = static_cast<double>(fp16_to_f32(f32_to_fp16_rne(static_cast<float>(kGaussianLloydMax16[best_idx])))) * scale;
        w_q_rot[k] = q_val;
        const double step_err = work[k] - q_val;
        for (int i = 0; i < k; ++i) {
            work[i] += u_feedback[i * 128 + k] * step_err;
        }
    }

    std::memset(out_idx, 0, sizeof(*out_idx));
    for (uint32_t word = 0; word < 16; ++word) {
        uint32_t packed = 0;
        for (uint32_t sub = 0; sub < 8; ++sub) {
            packed |= (static_cast<uint32_t>(q_nib[word * 8 + sub] & 0xFu) << (sub * 4));
        }
        out_idx->nibbles[word] = packed;
    }

    if (w_dequant_out != nullptr) {
        std::memcpy(w_dequant_out, w_q_rot.data(), sizeof(w_rot));
        fwht128_fp64(w_dequant_out, sign_lo, sign_hi, false);
    }
}

inline void dequantize_block128_hlut4_soa(
    const PackedBlockIndices64& idx,
    uint16_t scale_fp16,
    const MatrixHlut4Header64& hdr,
    double* w_out) noexcept
{
    const double scale = static_cast<double>(fp16_to_f32(scale_fp16));
    for (uint32_t word = 0; word < 16; ++word) {
        const uint32_t packed = idx.nibbles[word];
        for (uint32_t sub = 0; sub < 8; ++sub) {
            const uint32_t nib = (packed >> (sub * 4)) & 0xFu;
            w_out[word * 8 + sub] = static_cast<double>(fp16_to_f32(hdr.centroids_fp16[nib])) * scale;
        }
    }
    fwht128_fp64(w_out, hdr.sign_seed_lo, hdr.sign_seed_hi, false);
}

// Accumulates rotated [K/128, 128, 128] FP64 activation Hessians H_rot = sum_m (WHT128(x_m) WHT128(x_m)^T)
inline std::vector<double> accumulate_wht128_block_hessians(
    const float* cal_x, int M_cal, int K, uint64_t sign_lo, uint64_t sign_hi)
{
    const int nblk = K / kWhtBlock;
    std::vector<double> h_blocks(size_t(nblk) * 128u * 128u, 0.0);
    if (cal_x == nullptr || M_cal <= 0) return h_blocks;

    #pragma omp parallel for schedule(static)
    for (int b = 0; b < nblk; ++b) {
        double* hb = h_blocks.data() + size_t(b) * 128u * 128u;
        double xr[128];
        for (int m = 0; m < M_cal; ++m) {
            const float* src = cal_x + size_t(m) * size_t(K) + size_t(b) * 128u;
            for (int d = 0; d < 128; ++d) xr[d] = double(src[d]);
            fwht128_fp64(xr, sign_lo, sign_hi, true);
            for (int i = 0; i < 128; ++i) {
                const double xi = xr[i];
                double* hrow = hb + size_t(i) * 128u;
                for (int j = i; j < 128; ++j) hrow[j] += xi * xr[j];
            }
        }
        for (int i = 0; i < 128; ++i) {
            for (int j = 0; j < i; ++j) hb[size_t(i) * 128u + size_t(j)] = hb[size_t(j) * 128u + size_t(i)];
        }
    }
    return h_blocks;
}

struct QuantizedMatrixSoA {
    std::vector<PackedBlockIndices64> q_idx64;
    std::vector<uint16_t>             scale_f16;
    MatrixHlut4Header64               header{};
};

inline QuantizedMatrixSoA quantize_matrix_wht128_hlut4_soa(
    const float* W_rm, int rows, int cols,
    uint64_t sign_lo, uint64_t sign_hi,
    const double* h_rot_blocks = nullptr)
{
    if (cols % kWhtBlock != 0 || rows <= 0 || cols <= 0) {
        throw std::runtime_error("quantize_matrix_wht128_hlut4_soa: invalid dims");
    }
    const int nblk = cols / kWhtBlock;
    QuantizedMatrixSoA out;
    out.q_idx64.resize(size_t(rows) * size_t(nblk));
    out.scale_f16.resize(size_t(rows) * size_t(nblk));

    const auto c16 = hlut4_centroids_fp16();
    std::memcpy(out.header.centroids_fp16, c16.data(), sizeof(out.header.centroids_fp16));
    out.header.sign_seed_lo = sign_lo;
    out.header.sign_seed_hi = sign_hi;
    out.header.inv_sqrt_128 = 0.08838834764831845f;
    out.header.rows = uint32_t(rows);
    out.header.cols = uint32_t(cols);

    std::vector<double> u_all(size_t(nblk) * 128u * 128u, 0.0);
    #pragma omp parallel for schedule(static) if(nblk >= 4)
    for (int b = 0; b < nblk; ++b) {
        const double* hb = h_rot_blocks ? (h_rot_blocks + size_t(b) * 128u * 128u) : nullptr;
        cholesky_ldlt_feedback_128(hb, u_all.data() + size_t(b) * 128u * 128u);
    }

    double sig_pow = 0.0;
    double err_pow = 0.0;
    #pragma omp parallel for reduction(+:sig_pow,err_pow) schedule(static) if(rows >= 16)
    for (int r = 0; r < rows; ++r) {
        double w_in[128];
        double w_dq[128];
        const float* wrow = W_rm + size_t(r) * size_t(cols);
        for (int b = 0; b < nblk; ++b) {
            const float* src = wrow + size_t(b) * 128u;
            for (int d = 0; d < 128; ++d) w_in[d] = double(src[d]);
            const size_t idx = size_t(r) * size_t(nblk) + size_t(b);
            quantize_block128_ldlq_hlut4(
                w_in, u_all.data() + size_t(b) * 128u * 128u,
                sign_lo, sign_hi, &out.q_idx64[idx], &out.scale_f16[idx], w_dq);
            for (int d = 0; d < 128; ++d) {
                sig_pow += w_in[d] * w_in[d];
                const double e = w_in[d] - w_dq[d];
                err_pow += e * e;
            }
        }
    }
    out.header.calibration_sqnr_db = (err_pow > 1e-30 && sig_pow > 1e-30)
        ? float(10.0 * std::log10(sig_pow / err_pow))
        : 40.0f;
    return out;
}

inline std::vector<float> compute_mrope_inv_freq(int rope_dim = kMlaQkRopeDim,
                                                 double theta = kRopeTheta,
                                                 double yarn_factor = 1.0) {
    const int half = rope_dim / 2; // 32
    std::vector<float> inv(static_cast<size_t>(half), 0.0f);
    for (int i = 0; i < half; ++i) {
        double base = 1.0 / std::pow(theta, double(2 * i) / double(rope_dim));
        if (yarn_factor > 1.0) base /= yarn_factor;
        inv[size_t(i)] = float(base);
    }
    return inv;
}

} // namespace lingsante
