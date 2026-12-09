// SPDX-License-Identifier: Apache-2.0
#include "ls_config.hpp"
#include "ls_hlut4_pack.hpp"
#include "ls_json.hpp"
#include "ls_safetensors.hpp"
#include "ls_safetensors_writer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool read_f32_tensor(const lingsante::SafeTensorsShards& sf, const std::string& name,
                     std::vector<float>& out, std::string& err) {
    if (!sf.has(name)) {
        err = "Missing tensor: " + name;
        return false;
    }
    const auto& tv = sf.at(name);
    const size_t n = size_t(tv.numel());
    out.resize(n);
    if (tv.dtype == "BF16") {
        const uint16_t* p = tv.as_bf16();
        for (size_t i = 0; i < n; ++i) out[i] = lingsante::bf16_to_f32(p[i]);
    } else if (tv.dtype == "F32") {
        std::memcpy(out.data(), tv.as_f32(), n * sizeof(float));
    } else if (tv.dtype == "F16") {
        const uint16_t* p = tv.as_f16();
        for (size_t i = 0; i < n; ++i) out[i] = lingsante::fp16_to_f32(p[i]);
    } else {
        err = "Unsupported dtype " + tv.dtype + " for " + name;
        return false;
    }
    return true;
}

bool is_routed_expert_weight(const std::string& name) {
    if (name.find(".mlp.experts.") == std::string::npos) return false;
    return name.size() > 7 && name.rfind(".weight") == name.size() - 7;
}

void rmsnorm_rows(const float* x, const float* w, float* y, int M, int H, float eps) {
    for (int m = 0; m < M; ++m) {
        const float* xm = x + size_t(m) * size_t(H);
        float* ym = y + size_t(m) * size_t(H);
        double ss = 0.0;
        for (int i = 0; i < H; ++i) ss += double(xm[i]) * double(xm[i]);
        const float inv = 1.0f / std::sqrt(float(ss / double(H)) + eps);
        for (int i = 0; i < H; ++i) ym[i] = xm[i] * inv * (w ? w[i] : 1.0f);
    }
}

void matmul_nt_f32(const float* x, const float* w, float* y, int M, int N, int K) {
    #pragma omp parallel for schedule(static) if(M * N >= 4096)
    for (int mn = 0; mn < M * N; ++mn) {
        const int m = mn / N;
        const int n = mn - m * N;
        const float* xm = x + size_t(m) * size_t(K);
        const float* wn = w + size_t(n) * size_t(K);
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += double(xm[k]) * double(wn[k]);
        y[size_t(m) * size_t(N) + size_t(n)] = float(acc);
    }
}

int run_self_test() {
    using namespace lingsante;

    auto rng = [](uint64_t s) -> double {
        uint64_t z = s + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        return (static_cast<double>(static_cast<int32_t>(z & 0xFFFFu) - 32768) / 32768.0);
    };

    double w[128]{};
    for (uint32_t i = 0; i < 128; ++i) {
        const double base = rng(i + 10);
        w[i] = (i % 19 == 0) ? (base * 6.5) : (base * 0.45);
    }

    constexpr uint32_t N_CAL = 256;
    double h_rot[128 * 128]{};
    const uint64_t slo = 0xA5C3F1906D2B4E81ULL;
    const uint64_t shi = 0x3C96E24B8175D0AFULL;
    std::vector<std::array<double, 128>> x_samples(N_CAL);
    for (uint32_t n = 0; n < N_CAL; ++n) {
        double prev = 0.0;
        for (uint32_t d = 0; d < 128; ++d) {
            prev = 0.65 * prev + rng(10000 + n * 131ULL + d);
            x_samples[n][d] = prev;
        }
        double xr[128];
        std::memcpy(xr, x_samples[n].data(), sizeof(xr));
        fwht128_fp64(xr, slo, shi, true);
        for (uint32_t i = 0; i < 128; ++i) {
            for (uint32_t j = 0; j < 128; ++j) h_rot[i * 128 + j] += xr[i] * xr[j];
        }
    }

    double u_fb[128 * 128]{};
    const bool chol_ok = cholesky_ldlt_feedback_128(h_rot, u_fb);
    PackedBlockIndices64 blk_idx{};
    uint16_t blk_scale = 0;
    double w_hlut4[128]{};
    quantize_block128_ldlq_hlut4(w, u_fb, slo, shi, &blk_idx, &blk_scale, w_hlut4);

    double max_abs = 0.0;
    for (double v : w) max_abs = std::max(max_abs, std::abs(v));
    const double s_rtn = max_abs / 7.0;
    double w_rtn[128]{};
    for (uint32_t i = 0; i < 128; ++i) {
        const double q = std::clamp(std::round(w[i] / s_rtn), -8.0, 7.0);
        w_rtn[i] = q * s_rtn;
    }

    double sig_pow = 0.0, err_hlut4 = 0.0, err_rtn = 0.0;
    for (uint32_t n = 0; n < N_CAL; ++n) {
        double y_ref = 0.0, y_hlut = 0.0, y_rtn = 0.0;
        for (uint32_t d = 0; d < 128; ++d) {
            y_ref  += x_samples[n][d] * w[d];
            y_hlut += x_samples[n][d] * w_hlut4[d];
            y_rtn  += x_samples[n][d] * w_rtn[d];
        }
        sig_pow   += y_ref * y_ref;
        err_hlut4 += (y_ref - y_hlut) * (y_ref - y_hlut);
        err_rtn   += (y_ref - y_rtn) * (y_ref - y_rtn);
    }
    const double sqnr_hlut4 = 10.0 * std::log10(sig_pow / err_hlut4);
    const double sqnr_rtn   = 10.0 * std::log10(sig_pow / err_rtn);
    const double routed_gib = static_cast<double>(kBytesRoutedTotal) / (1024.0 * 1024.0 * 1024.0);
    const double pin_mib    = static_cast<double>(SramPinMapP150A::kTotalStaticPinPerCard) / (1024.0 * 1024.0);

    // Round-trip matrix quantizer + safetensors exporter + reader verification
    bool st_roundtrip_ok = false;
    {
        const std::string tmp_dir = "/tmp/lingsante_soa_selftest_" + std::to_string(::getpid());
        fs::remove_all(tmp_dir);
        std::vector<float> mat_w(size_t(16) * 256u);
        for (size_t i = 0; i < mat_w.size(); ++i) mat_w[i] = float(rng(5000 + i) * 0.5);
        std::vector<float> cal_f(size_t(N_CAL) * 256u);
        for (size_t i = 0; i < cal_f.size(); ++i) cal_f[i] = float(rng(9000 + i));
        auto h_mat = accumulate_wht128_block_hessians(cal_f.data(), int(N_CAL), 256, slo, shi);
        auto qmat = quantize_matrix_wht128_hlut4_soa(mat_w.data(), 16, 256, slo, shi, h_mat.data());

        {
            LsShardedSafetensorsExporter exp(tmp_dir, 1024ULL * 1024ULL);
            exp.add_tensor("test.q_idx64", "U32", {1, 16, 2, 16}, qmat.q_idx64.data(), qmat.q_idx64.size() * sizeof(PackedBlockIndices64));
            exp.add_tensor("test.scale_f16", "F16", {1, 16, 2}, qmat.scale_f16.data(), qmat.scale_f16.size() * sizeof(uint16_t));
            exp.add_tensor("test.cb_meta64", "U8", {1, 64}, &qmat.header, sizeof(MatrixHlut4Header64));
            exp.finalize(true);
        }
        SafeTensorsShards rd;
        rd.open_dir(tmp_dir);
        if (rd.has("test.q_idx64") && rd.has("test.scale_f16") && rd.has("test.cb_meta64")) {
            const auto* rq = reinterpret_cast<const PackedBlockIndices64*>(rd.at("test.q_idx64").as_u32());
            const auto* rs = rd.at("test.scale_f16").as_f16();
            MatrixHlut4Header64 rh{};
            std::memcpy(&rh, rd.at("test.cb_meta64").as_u8(), sizeof(rh));
            double dq0[128]{};
            dequantize_block128_hlut4_soa(rq[0], rs[0], rh, dq0);
            double orig0[128]{};
            for (int d = 0; d < 128; ++d) orig0[d] = double(mat_w[d]);
            double e2 = 0.0, s2 = 0.0;
            for (int d = 0; d < 128; ++d) {
                s2 += orig0[d] * orig0[d];
                e2 += (orig0[d] - dq0[d]) * (orig0[d] - dq0[d]);
            }
            const double mat_sqnr = 10.0 * std::log10(s2 / e2);
            const std::string hex = sha256_file_hex(tmp_dir + "/model.safetensors.index.json");
            st_roundtrip_ok = (rh.rows == 16 && rh.cols == 256 && rh.sign_seed_lo == slo &&
                               std::memcmp(rq, qmat.q_idx64.data(), sizeof(PackedBlockIndices64)) == 0 &&
                               mat_sqnr > 15.0 && hex.size() == 64);
        }
        fs::remove_all(tmp_dir);
    }

    const bool pass = chol_ok && (sqnr_hlut4 >= 18.7) && (sqnr_hlut4 > sqnr_rtn + 6.0) && st_roundtrip_ok;
    std::printf(
        "[GATE0-LINGSANTE-HLUT4-SRAM] chol=%d routed_gib=%.4f (+7.5520 spine = %.4f GiB) "
        "p150a_l1_pin=%.2f/180.00 MiB sqnr_hlut4=%.2f dB vs int4_rtn=%.2f dB (+%.2f dB) "
        "safetensors_soa_rt=%s status=%s\n",
        chol_ok ? 1 : 0, routed_gib, routed_gib + kSpineUntouchedGiB, pin_mib,
        sqnr_hlut4, sqnr_rtn, sqnr_hlut4 - sqnr_rtn,
        st_roundtrip_ok ? "OK" : "FAIL",
        pass ? "PASS" : "FAIL"
    );
    return pass ? 0 : 1;
}

void copy_if_exists(const fs::path& src, const fs::path& dst) {
    std::error_code ec;
    if (fs::exists(src, ec) && fs::is_regular_file(src, ec)) {
        fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
    }
}

void write_quantized_config(const fs::path& src_cfg, const fs::path& dst_cfg) {
    if (!fs::exists(src_cfg)) return;
    lingsante::JsonValue root = lingsante::JsonParser::parse_file(src_cfg.string());
    lingsante::JsonValue qcfg = lingsante::JsonValue::make_object();
    qcfg.set("quant_method", "wht128_hlut4_soa");
    qcfg.set("bits", 4);
    qcfg.set("block_size", 128);
    qcfg.set("scale_dtype", "float16");
    qcfg.set("cholesky_ldlq", true);
    qcfg.set("routed_experts", int64_t(lingsante::kNumExperts));
    qcfg.set("moe_layers", int64_t(lingsante::kNumMoeLayers));
    root.set("quantization_config", std::move(qcfg));
    const std::string tmp = dst_cfg.string() + ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        ofs << root.dumps_compact() << "\n";
    }
    fs::rename(tmp, dst_cfg);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir = "/data/uveitis-triad-20261203/lingsante-air-vl/upstream";
    std::string out_dir   = "/data/uveitis-triad-20261203/lingsante-air-vl/packed_hlut4_soa";
    std::string cal_bin;
    int cal_samples = 256;
    uint64_t max_shard_mb = 4500ULL;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [--self-test] [--model-dir <dir>] [--out-dir <dir>] [--cal-bin <f32>] [--cal-samples <int>] [--max-shard-mb <int>]\n";
            return 0;
        } else if (a == "--self-test") {
            self_test = true;
        } else if (a == "--model-dir" && i + 1 < argc) {
            model_dir = argv[++i];
        } else if ((a == "--out-dir" || a == "--out") && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (a == "--cal-bin" && i + 1 < argc) {
            cal_bin = argv[++i];
        } else if (a == "--cal-samples" && i + 1 < argc) {
            cal_samples = std::max(16, std::atoi(argv[++i]));
        } else if (a == "--max-shard-mb" && i + 1 < argc) {
            max_shard_mb = std::max<uint64_t>(256ULL, uint64_t(std::atoll(argv[++i])));
        } else {
            std::cerr << "Unknown or incomplete argument: " << a << "\n";
            return 2;
        }
    }

    if (self_test) {
        return run_self_test();
    }

    lingsante::SafeTensorsShards sf;
    try {
        sf.open_dir(model_dir);
    } catch (const std::exception& e) {
        std::cerr << "Open safetensors failed: " << e.what() << "\n";
        return 1;
    }

    fs::create_directories(out_dir);
    lingsante::LsShardedSafetensorsExporter exporter(out_dir, max_shard_mb * 1024ULL * 1024ULL);

    // 1. Stream-copy all untouched BF16/FP32 spine tensors
    std::vector<std::string> spine_names;
    spine_names.reserve(sf.num_tensors());
    for (const auto& kv : sf.all()) {
        if (!is_routed_expert_weight(kv.first)) spine_names.push_back(kv.first);
    }
    std::sort(spine_names.begin(), spine_names.end());
    uint64_t spine_bytes = 0;
    for (const auto& name : spine_names) {
        const auto& tv = sf.at(name);
        exporter.add_tensor(tv.name, tv.dtype, tv.shape, tv.data, tv.nbytes);
        spine_bytes += uint64_t(tv.nbytes);
    }
    std::cout << "Staged " << spine_names.size() << " untouched spine tensors ("
              << (double(spine_bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB)\n" << std::flush;

    // 2. Build calibration activation state [M_cal, 2560]
    const int H = lingsante::kHiddenSize;
    const int I = lingsante::kMoeInterSize;
    std::vector<float> cal_x(size_t(cal_samples) * size_t(H), 0.0f);
    if (!cal_bin.empty()) {
        std::ifstream cifs(cal_bin, std::ios::binary);
        if (!cifs || !cifs.read(reinterpret_cast<char*>(cal_x.data()), std::streamsize(cal_x.size() * sizeof(float)))) {
            std::cerr << "Failed reading calibration activations from " << cal_bin << "\n";
            return 1;
        }
    } else {
        const std::string emb_name = sf.has("model.word_embeddings.weight")
            ? "model.word_embeddings.weight" : "model.embed_tokens.weight";
        if (sf.has(emb_name)) {
            const auto& tv = sf.at(emb_name);
            const int64_t rows = tv.shape.empty() ? 0 : tv.shape[0];
            if (rows > 0 && tv.dtype == "BF16") {
                const uint16_t* eb = tv.as_bf16();
                const int64_t stride = std::max<int64_t>(1, rows / cal_samples);
                for (int m = 0; m < cal_samples; ++m) {
                    const int64_t tok = (int64_t(m) * stride + 17) % rows;
                    const uint16_t* src = eb + size_t(tok) * size_t(H);
                    float* dst = cal_x.data() + size_t(m) * size_t(H);
                    for (int d = 0; d < H; ++d) dst[d] = lingsante::bf16_to_f32(src[d]);
                }
            }
        } else {
            for (int m = 0; m < cal_samples; ++m) {
                for (int d = 0; d < H; ++d) {
                    uint64_t z = lingsante::splitmix64_const(uint64_t(m) * 4099ULL + uint64_t(d));
                    cal_x[size_t(m) * size_t(H) + size_t(d)] = float(int32_t(z & 0xFFFFu) - 32768) / 32768.0f;
                }
            }
        }
    }

    // 3. Quantize all 40 MoE layers (61,440 matrices -> 360 stacked planar SoA tensors)
    const size_t blk_in = size_t(H / lingsante::kWhtBlock);    // 20
    const size_t blk_it = size_t(I / lingsante::kWhtBlock);    // 6
    const size_t nblk_gu = size_t(I) * blk_in;                 // 15,360
    const size_t nblk_dn = size_t(H) * blk_it;                 // 15,360

    std::string err;
    std::vector<float> norm_w, sh_gate, sh_up, sh_down;
    std::vector<float> cal_norm(size_t(cal_samples) * size_t(H));
    std::vector<float> cal_g(size_t(cal_samples) * size_t(I));
    std::vector<float> cal_u(size_t(cal_samples) * size_t(I));
    std::vector<float> cal_inter(size_t(cal_samples) * size_t(I));
    std::vector<float> cal_delta(size_t(cal_samples) * size_t(H));

    for (int l = lingsante::kFirstKDenseReplace; l < lingsante::kNumLayers; ++l) {
        const std::string lp = "model.layers." + std::to_string(l) + ".";
        if (sf.has(lp + "post_attention_layernorm.weight")) {
            if (!read_f32_tensor(sf, lp + "post_attention_layernorm.weight", norm_w, err)) {
                std::cerr << err << "\n";
                return 1;
            }
            rmsnorm_rows(cal_x.data(), norm_w.data(), cal_norm.data(), cal_samples, H, lingsante::kRmsNormEps);
        } else {
            cal_norm = cal_x;
        }

        uint64_t slo_in = 0, shi_in = 0, slo_it = 0, shi_it = 0;
        lingsante::layer_wht_seed_pair(l, false, slo_in, shi_in);
        lingsante::layer_wht_seed_pair(l, true, slo_it, shi_it);

        const auto h_in = lingsante::accumulate_wht128_block_hessians(cal_norm.data(), cal_samples, H, slo_in, shi_in);

        // Propagate shared expert SwiGLU to obtain realistic intermediate calibration activations H_inter
        if (sf.has(lp + "mlp.shared_experts.gate_proj.weight") &&
            sf.has(lp + "mlp.shared_experts.up_proj.weight") &&
            sf.has(lp + "mlp.shared_experts.down_proj.weight")) {
            if (!read_f32_tensor(sf, lp + "mlp.shared_experts.gate_proj.weight", sh_gate, err) ||
                !read_f32_tensor(sf, lp + "mlp.shared_experts.up_proj.weight", sh_up, err) ||
                !read_f32_tensor(sf, lp + "mlp.shared_experts.down_proj.weight", sh_down, err)) {
                std::cerr << err << "\n";
                return 1;
            }
            matmul_nt_f32(cal_norm.data(), sh_gate.data(), cal_g.data(), cal_samples, I, H);
            matmul_nt_f32(cal_norm.data(), sh_up.data(), cal_u.data(), cal_samples, I, H);
            const float lim = lingsante::kSharedSwigluLimit[size_t(l)];
            for (size_t idx = 0; idx < cal_inter.size(); ++idx) {
                cal_inter[idx] = lingsante::ls_swiglu_clamp(cal_g[idx], cal_u[idx], lim);
            }
            matmul_nt_f32(cal_inter.data(), sh_down.data(), cal_delta.data(), cal_samples, H, I);
            for (size_t idx = 0; idx < cal_x.size(); ++idx) cal_x[idx] += cal_delta[idx];
        } else {
            for (int m = 0; m < cal_samples; ++m) {
                for (int d = 0; d < I; ++d) cal_inter[size_t(m) * size_t(I) + size_t(d)] = cal_norm[size_t(m) * size_t(H) + size_t(d)];
            }
        }

        const auto h_it = lingsante::accumulate_wht128_block_hessians(cal_inter.data(), cal_samples, I, slo_it, shi_it);

        const size_t E = size_t(lingsante::kNumExperts);
        std::vector<lingsante::PackedBlockIndices64> g_q(E * nblk_gu), u_q(E * nblk_gu), d_q(E * nblk_dn);
        std::vector<uint16_t> g_s(E * nblk_gu), u_s(E * nblk_gu), d_s(E * nblk_dn);
        std::vector<uint8_t> g_m(E * sizeof(lingsante::MatrixHlut4Header64));
        std::vector<uint8_t> u_m(E * sizeof(lingsante::MatrixHlut4Header64));
        std::vector<uint8_t> d_m(E * sizeof(lingsante::MatrixHlut4Header64));

        double sqnr_sum = 0.0;
        for (int e = 0; e < lingsante::kNumExperts; ++e) {
            const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
            std::vector<float> w1, w3, w2;
            if (!read_f32_tensor(sf, ep + "gate_proj.weight", w1, err) ||
                !read_f32_tensor(sf, ep + "up_proj.weight", w3, err) ||
                !read_f32_tensor(sf, ep + "down_proj.weight", w2, err)) {
                std::cerr << "Pack error at L" << l << " E" << e << ": " << err << "\n";
                return 1;
            }
            auto q1 = lingsante::quantize_matrix_wht128_hlut4_soa(w1.data(), I, H, slo_in, shi_in, h_in.data());
            auto q3 = lingsante::quantize_matrix_wht128_hlut4_soa(w3.data(), I, H, slo_in, shi_in, h_in.data());
            auto q2 = lingsante::quantize_matrix_wht128_hlut4_soa(w2.data(), H, I, slo_it, shi_it, h_it.data());

            std::memcpy(&g_q[size_t(e) * nblk_gu], q1.q_idx64.data(), nblk_gu * sizeof(lingsante::PackedBlockIndices64));
            std::memcpy(&u_q[size_t(e) * nblk_gu], q3.q_idx64.data(), nblk_gu * sizeof(lingsante::PackedBlockIndices64));
            std::memcpy(&d_q[size_t(e) * nblk_dn], q2.q_idx64.data(), nblk_dn * sizeof(lingsante::PackedBlockIndices64));

            std::memcpy(&g_s[size_t(e) * nblk_gu], q1.scale_f16.data(), nblk_gu * sizeof(uint16_t));
            std::memcpy(&u_s[size_t(e) * nblk_gu], q3.scale_f16.data(), nblk_gu * sizeof(uint16_t));
            std::memcpy(&d_s[size_t(e) * nblk_dn], q2.scale_f16.data(), nblk_dn * sizeof(uint16_t));

            std::memcpy(&g_m[size_t(e) * 64u], &q1.header, 64u);
            std::memcpy(&u_m[size_t(e) * 64u], &q3.header, 64u);
            std::memcpy(&d_m[size_t(e) * 64u], &q2.header, 64u);

            sqnr_sum += q1.header.calibration_sqnr_db + q3.header.calibration_sqnr_db + q2.header.calibration_sqnr_db;
        }

        const std::string ep_base = lp + "mlp.experts.";
        exporter.add_tensor(ep_base + "gate_proj.q_idx64", "U32", {int64_t(E), I, int64_t(blk_in), 16},
                            g_q.data(), g_q.size() * sizeof(lingsante::PackedBlockIndices64));
        exporter.add_tensor(ep_base + "gate_proj.scale_f16", "F16", {int64_t(E), I, int64_t(blk_in)},
                            g_s.data(), g_s.size() * sizeof(uint16_t));
        exporter.add_tensor(ep_base + "gate_proj.cb_meta64", "U8", {int64_t(E), 64}, g_m.data(), g_m.size());

        exporter.add_tensor(ep_base + "up_proj.q_idx64", "U32", {int64_t(E), I, int64_t(blk_in), 16},
                            u_q.data(), u_q.size() * sizeof(lingsante::PackedBlockIndices64));
        exporter.add_tensor(ep_base + "up_proj.scale_f16", "F16", {int64_t(E), I, int64_t(blk_in)},
                            u_s.data(), u_s.size() * sizeof(uint16_t));
        exporter.add_tensor(ep_base + "up_proj.cb_meta64", "U8", {int64_t(E), 64}, u_m.data(), u_m.size());

        exporter.add_tensor(ep_base + "down_proj.q_idx64", "U32", {int64_t(E), H, int64_t(blk_it), 16},
                            d_q.data(), d_q.size() * sizeof(lingsante::PackedBlockIndices64));
        exporter.add_tensor(ep_base + "down_proj.scale_f16", "F16", {int64_t(E), H, int64_t(blk_it)},
                            d_s.data(), d_s.size() * sizeof(uint16_t));
        exporter.add_tensor(ep_base + "down_proj.cb_meta64", "U8", {int64_t(E), 64}, d_m.data(), d_m.size());

        std::cout << "Packed MoE layer " << l << " (512 experts, avg_sqnr="
                  << (sqnr_sum / double(E * 3u)) << " dB)\n" << std::flush;
    }

    const auto shards = exporter.finalize(true);
    write_quantized_config(fs::path(model_dir) / "config.json", fs::path(out_dir) / "config.json");
    for (const char* fn : {"tokenizer.json", "tokenizer_config.json", "generation_config.json",
                           "special_tokens_map.json", "chat_template.jinja", "preprocessor_config.json"}) {
        copy_if_exists(fs::path(model_dir) / fn, fs::path(out_dir) / fn);
    }
    const fs::path repo_root = fs::path(model_dir).parent_path();
    for (const char* fn : {"LICENSE", "NOTICE", "CITATION.cff"}) {
        copy_if_exists(repo_root / fn, fs::path(out_dir) / fn);
    }

    // Pure-C++17 SHA256SUMS.txt
    std::vector<std::string> sum_files;
    for (const auto& de : fs::directory_iterator(out_dir)) {
        if (!de.is_regular_file()) continue;
        const std::string fn = de.path().filename().string();
        if (fn != "SHA256SUMS.txt" && fn.find(".tmp") == std::string::npos) sum_files.push_back(fn);
    }
    std::sort(sum_files.begin(), sum_files.end());
    {
        const fs::path sp = fs::path(out_dir) / "SHA256SUMS.txt";
        std::ofstream sums(sp, std::ios::binary | std::ios::trunc);
        for (const auto& fn : sum_files) {
            sums << lingsante::sha256_file_hex((fs::path(out_dir) / fn).string()) << "  " << fn << "\n";
        }
    }

    std::cout << "Exported " << shards.size() << " unsplit .safetensors shards ("
              << (double(exporter.total_raw_bytes()) / (1024.0 * 1024.0 * 1024.0))
              << " GiB total) + model.safetensors.index.json + SHA256SUMS.txt into " << out_dir << "\n";
    return 0;
}
