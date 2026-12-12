// SPDX-License-Identifier: Apache-2.0
#include "ls_config.hpp"
#include "ls_vit.hpp"

#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool approx_eq(float a, float b, float tol = 1e-4f) {
    return std::abs(a - b) <= tol;
}

double ref_keys_bicubic(double x) {
    x = std::abs(x);
    if (x < 1.0) return 1.5 * x * x * x - 2.5 * x * x + 1.0;
    if (x < 2.0) return -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0;
    return 0.0;
}

std::vector<float> ref_bicubic_resize(const uint8_t* src, int sh, int sw, int dh, int dw) {
    auto eval_1d = [](int n_src, int n_dst, int dst_idx) {
        double scale = double(n_src) / double(n_dst);
        double fs = std::max(1.0, scale);
        double supp = 2.0 * fs;
        double center = (double(dst_idx) + 0.5) * scale;
        int xmin = std::max(0, int(std::floor(center - supp + 0.5)));
        int xmax = std::min(n_src, int(std::floor(center + supp + 0.5)));
        std::vector<std::pair<int, double>> taps;
        double sum = 0.0;
        for (int s = xmin; s < xmax; ++s) {
            double w = ref_keys_bicubic((double(s) + 0.5 - center) / fs);
            taps.push_back({s, w});
            sum += w;
        }
        for (auto& t : taps) t.second /= sum;
        return taps;
    };

    std::vector<float> hpass(size_t(sh) * size_t(dw) * 3, 0.0f);
    for (int y = 0; y < sh; ++y) {
        for (int dx = 0; dx < dw; ++dx) {
            auto taps = eval_1d(sw, dw, dx);
            for (int c = 0; c < 3; ++c) {
                double acc = 0.0;
                for (const auto& t : taps) {
                    acc += t.second * double(src[(size_t(y) * size_t(sw) + size_t(t.first)) * 3 + size_t(c)]);
                }
                hpass[(size_t(y) * size_t(dw) + size_t(dx)) * 3 + size_t(c)] = float(acc);
            }
        }
    }

    std::vector<float> out(size_t(dh) * size_t(dw) * 3, 0.0f);
    for (int dy = 0; dy < dh; ++dy) {
        auto taps = eval_1d(sh, dh, dy);
        for (int dx = 0; dx < dw; ++dx) {
            for (int c = 0; c < 3; ++c) {
                double acc = 0.0;
                for (const auto& t : taps) {
                    acc += t.second * double(hpass[(size_t(t.first) * size_t(dw) + size_t(dx)) * 3 + size_t(c)]);
                }
                out[(size_t(dy) * size_t(dw) + size_t(dx)) * 3 + size_t(c)] = std::clamp(float(acc), 0.0f, 255.0f);
            }
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    using namespace lingsante;

    std::string model_dir = "/data/uveitis-triad-20261203/lingsante-air-vl/upstream";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) {
            model_dir = argv[++i];
        }
    }

    // 1. Verify preprocessor_config.json loading from upstream model_dir
    LsModelConfig cfg;
    std::string err;
    if (!LsModelConfig::load_from_dir(model_dir, cfg, err)) {
        std::cerr << "FAIL: load_from_dir: " << err << "\n";
        return 1;
    }
    if (!cfg.has_preprocessor_config_json ||
        cfg.vit_min_pixels != 4096 ||
        cfg.vit_max_pixels != 4194304 ||
        cfg.vit_resample != kVitResampleBicubic ||
        cfg.vit_patch_size != 16 ||
        cfg.vit_temporal_patch_size != 2 ||
        cfg.vit_merge_size != 2) {
        std::cerr << "FAIL: unexpected preprocessor config values: min=" << cfg.vit_min_pixels
                  << " max=" << cfg.vit_max_pixels << " resample=" << cfg.vit_resample << "\n";
        return 1;
    }

    LsVisionEncoder enc;
    if (!enc.load_preprocessor_config(model_dir, err)) {
        std::cerr << "FAIL: load_preprocessor_config: " << err << "\n";
        return 1;
    }
    if (enc.min_pixels() != 4096 || enc.max_pixels() != 4194304 || enc.resample() != 3) {
        std::cerr << "FAIL: encoder preprocessor mismatch\n";
        return 1;
    }

    // 2. Verify fallback defaults and custom overrides with temporary dir
    const fs::path tmp_dir = fs::path("/tmp") / ("ls_vit_selftest_" + std::to_string(::getpid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);
    {
        LsVisionEncoder def_enc;
        if (!def_enc.load_preprocessor_config(tmp_dir.string(), err)) {
            std::cerr << "FAIL: empty dir load_preprocessor_config: " << err << "\n";
            fs::remove_all(tmp_dir);
            return 1;
        }
        if (def_enc.min_pixels() != 4096 || def_enc.max_pixels() != 4194304 || def_enc.resample() != 3) {
            std::cerr << "FAIL: default bounds mismatch when preprocessor_config.json absent\n";
            fs::remove_all(tmp_dir);
            return 1;
        }

        std::ofstream ofs(tmp_dir / "preprocessor_config.json");
        ofs << "{\"size\":{\"shortest_edge\":8192,\"longest_edge\":1048576},\"resample\":2}\n";
        ofs.close();

        LsVisionEncoder cust_enc;
        if (!cust_enc.load_preprocessor_config(tmp_dir.string(), err)) {
            std::cerr << "FAIL: custom preprocessor_config.json parse: " << err << "\n";
            fs::remove_all(tmp_dir);
            return 1;
        }
        if (cust_enc.min_pixels() != 8192 || cust_enc.max_pixels() != 1048576 || cust_enc.resample() != 2) {
            std::cerr << "FAIL: custom preprocessor_config.json values mismatch\n";
            fs::remove_all(tmp_dir);
            return 1;
        }
    }
    fs::remove_all(tmp_dir);

    // 3. Verify smart_resize_hw and compute_image_grid bounds
    int rh = 0, rw = 0, mh = 0, mw = 0, ntok = 0;

    // 128x128 -> 128x128 (min_pixels=4096, 16 merged tokens, NOT upscaled to 256x256)
    smart_resize_hw(128, 128, 32, enc.min_pixels(), enc.max_pixels(), rh, rw);
    LsVisionEncoder::compute_image_grid(128, 128, mh, mw, ntok);
    if (rh != 128 || rw != 128 || mh != 4 || mw != 4 || ntok != 16) {
        std::cerr << "FAIL: 128x128 -> " << rh << "x" << rw << " tokens=" << ntok << "\n";
        return 1;
    }
    enc.compute_image_grid_for_encoder(128, 128, mh, mw, ntok);
    if (mh != 4 || mw != 4 || ntok != 16) {
        std::cerr << "FAIL: encoder 128x128 grid mismatch\n";
        return 1;
    }

    // 32x32 -> 64x64 (upscaled to >= min_pixels=4096)
    smart_resize_hw(32, 32, 32, enc.min_pixels(), enc.max_pixels(), rh, rw);
    if (rh != 64 || rw != 64 || rh * rw < 4096) {
        std::cerr << "FAIL: 32x32 -> " << rh << "x" << rw << "\n";
        return 1;
    }

    // 4096x4096 -> 2048x2048 (clamped <= max_pixels=4194304, <= 4096 merged tokens < max_seq_len=8192)
    smart_resize_hw(4096, 4096, 32, enc.min_pixels(), enc.max_pixels(), rh, rw);
    LsVisionEncoder::compute_image_grid(4096, 4096, mh, mw, ntok);
    if (rh != 2048 || rw != 2048 || (long long)rh * rw > 4194304LL || ntok != 4096 || ntok >= 8192) {
        std::cerr << "FAIL: 4096x4096 -> " << rh << "x" << rw << " tokens=" << ntok << "\n";
        return 1;
    }

    // 4000x3000 non-square large image -> clamped <= 4194304 and < 8192 tokens
    smart_resize_hw(4000, 3000, 32, enc.min_pixels(), enc.max_pixels(), rh, rw);
    LsVisionEncoder::compute_image_grid(4000, 3000, mh, mw, ntok);
    if ((rh % 32) != 0 || (rw % 32) != 0 || (long long)rh * rw > 4194304LL || ntok > 4096 || ntok >= 8192) {
        std::cerr << "FAIL: 4000x3000 -> " << rh << "x" << rw << " tokens=" << ntok << "\n";
        return 1;
    }

    // 4. Verify bicubic (Catmull-Rom / Keys a=-0.5) resize + clamping + CLIP constants
    // 4a. Identity 128x128 -> 128x128
    std::vector<uint8_t> img128(128u * 128u * 3u);
    for (int y = 0; y < 128; ++y) {
        for (int x = 0; x < 128; ++x) {
            size_t idx = (size_t(y) * 128u + size_t(x)) * 3u;
            img128[idx + 0] = uint8_t((x * 2 + y) & 0xFF);
            img128[idx + 1] = uint8_t(128.0 + 120.0 * std::sin(0.15 * x) * std::cos(0.11 * y));
            img128[idx + 2] = uint8_t((x == 64 || y == 64) ? 255 : 0);
        }
    }
    std::vector<float> out_id;
    resize_rgb_f32(img128.data(), 128, 128, 128, 128, kVitResampleBicubic, out_id);
    for (size_t i = 0; i < img128.size(); ++i) {
        if (!approx_eq(out_id[i], float(img128[i]), 0.0f)) {
            std::cerr << "FAIL: 128x128 identity mismatch at " << i << "\n";
            return 1;
        }
    }

    // 4b. Step-edge clamping [0, 255] on upscale (16x16 -> 64x64)
    std::vector<uint8_t> step16(16u * 16u * 3u, 0);
    for (int y = 0; y < 16; ++y) {
        for (int x = 8; x < 16; ++x) {
            size_t idx = (size_t(y) * 16u + size_t(x)) * 3u;
            step16[idx + 0] = 255;
            step16[idx + 1] = 255;
            step16[idx + 2] = 255;
        }
    }
    std::vector<float> out_step_bc;
    resize_rgb_f32(step16.data(), 16, 16, 64, 64, kVitResampleBicubic, out_step_bc);
    auto ref_step = ref_bicubic_resize(step16.data(), 16, 16, 64, 64);
    float max_ref_err_up = 0.0f;
    for (size_t i = 0; i < out_step_bc.size(); ++i) {
        if (out_step_bc[i] < 0.0f || out_step_bc[i] > 255.0f) {
            std::cerr << "FAIL: bicubic upscale out of [0, 255]: " << out_step_bc[i] << "\n";
            return 1;
        }
        max_ref_err_up = std::max(max_ref_err_up, std::abs(out_step_bc[i] - ref_step[i]));
    }
    if (max_ref_err_up > 1e-3f) {
        std::cerr << "FAIL: bicubic upscale reference mismatch: " << max_ref_err_up << "\n";
        return 1;
    }

    // 4c. Downsample (128x128 -> 64x64) matches Keys a=-0.5 reference and differs from bilinear
    std::vector<float> out_down_bc, out_down_bl;
    resize_rgb_f32(img128.data(), 128, 128, 64, 64, kVitResampleBicubic, out_down_bc);
    resize_rgb_f32(img128.data(), 128, 128, 64, 64, kVitResampleBilinear, out_down_bl);
    auto ref_down = ref_bicubic_resize(img128.data(), 128, 128, 64, 64);
    float max_ref_err_down = 0.0f;
    float max_diff_bl = 0.0f;
    for (size_t i = 0; i < out_down_bc.size(); ++i) {
        if (out_down_bc[i] < 0.0f || out_down_bc[i] > 255.0f) {
            std::cerr << "FAIL: bicubic downsample out of [0, 255]\n";
            return 1;
        }
        max_ref_err_down = std::max(max_ref_err_down, std::abs(out_down_bc[i] - ref_down[i]));
        max_diff_bl = std::max(max_diff_bl, std::abs(out_down_bc[i] - out_down_bl[i]));
    }
    if (max_ref_err_down > 1e-3f) {
        std::cerr << "FAIL: bicubic downsample reference mismatch: " << max_ref_err_down << "\n";
        return 1;
    }
    if (max_diff_bl < 1.0f) {
        std::cerr << "FAIL: bicubic and bilinear unexpectedly identical: " << max_diff_bl << "\n";
        return 1;
    }

    // 4d. Check CLIP mean/std constants intact
    if (!approx_eq(kClipMean[0], 0.48145466f, 1e-6f) ||
        !approx_eq(kClipMean[1], 0.4578275f, 1e-6f) ||
        !approx_eq(kClipMean[2], 0.40821073f, 1e-6f) ||
        !approx_eq(kClipStd[0], 0.26862954f, 1e-6f) ||
        !approx_eq(kClipStd[1], 0.26130258f, 1e-6f) ||
        !approx_eq(kClipStd[2], 0.27577711f, 1e-6f)) {
        std::cerr << "FAIL: kClipMean / kClipStd altered\n";
        return 1;
    }

    // 5. Verify tiled/OpenMP-SIMD vit_linear_cpu FP32 numerical parity against scalar reference
    auto scalar_linear_ref = [](const float* x, const float* w_nk, const float* bias, float* y, int M, int N, int K) {
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                const float* xr = x + size_t(m) * size_t(K);
                const float* wr = w_nk + size_t(n) * size_t(K);
                float acc = bias ? bias[n] : 0.0f;
                for (int k = 0; k < K; ++k) acc += xr[k] * wr[k];
                y[size_t(m) * size_t(N) + size_t(n)] = acc;
            }
        }
    };

    struct LinearCase { int M, N, K; bool with_bias; };
    const LinearCase cases[] = {
        {1, 1, 1, false},
        {7, 13, 17, true},
        {65, 129, 300, true},
        {256, 1152, 1536, true},
        {64, 3456, 1152, false},
    };
    float worst_abs_diff = 0.0f;
    double worst_cos = 1.0;
    for (const auto& tc : cases) {
        std::vector<float> x_in(size_t(tc.M) * size_t(tc.K));
        std::vector<float> w_in(size_t(tc.N) * size_t(tc.K));
        std::vector<float> b_in(size_t(tc.N));
        for (size_t i = 0; i < x_in.size(); ++i) x_in[i] = std::sin(0.013f * float(i + 1)) * 0.5f;
        for (size_t i = 0; i < w_in.size(); ++i) w_in[i] = std::cos(0.017f * float(i + 3)) * 0.125f;
        for (size_t i = 0; i < b_in.size(); ++i) b_in[i] = 0.05f * std::sin(0.11f * float(i));

        std::vector<float> y_ref(size_t(tc.M) * size_t(tc.N), 0.0f);
        std::vector<float> y_opt(size_t(tc.M) * size_t(tc.N), 0.0f);
        const float* bp = tc.with_bias ? b_in.data() : nullptr;
        scalar_linear_ref(x_in.data(), w_in.data(), bp, y_ref.data(), tc.M, tc.N, tc.K);
        vit_linear_cpu(x_in.data(), w_in.data(), bp, y_opt.data(), tc.M, tc.N, tc.K);

        double dot = 0.0, nr = 0.0, no = 0.0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            float d = std::abs(y_opt[i] - y_ref[i]);
            worst_abs_diff = std::max(worst_abs_diff, d);
            dot += double(y_ref[i]) * double(y_opt[i]);
            nr += double(y_ref[i]) * double(y_ref[i]);
            no += double(y_opt[i]) * double(y_opt[i]);
        }
        double c = (nr > 0.0 && no > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(no))) : 1.0;
        worst_cos = std::min(worst_cos, c);
        if (worst_abs_diff >= 1e-4f || worst_cos < 0.999999) {
            std::cerr << "FAIL: vit_linear_cpu parity failed for M=" << tc.M << " N=" << tc.N
                      << " K=" << tc.K << " max_abs_diff=" << worst_abs_diff << " cos=" << worst_cos << "\n";
            return 1;
        }
    }

    std::cout << "[LS-VIT-SELFTEST] min_pixels=" << enc.min_pixels()
              << " max_pixels=" << enc.max_pixels()
              << " resample=" << enc.resample()
              << " 128x128_tokens=16 4096x4096_tokens=4096"
              << " ref_err_up=" << max_ref_err_up
              << " ref_err_down=" << max_ref_err_down
              << " diff_vs_bilinear=" << max_diff_bl
              << " linear_max_abs_diff=" << worst_abs_diff
              << " linear_min_cos=" << worst_cos
              << " status=PASS\n";
    return 0;
}
