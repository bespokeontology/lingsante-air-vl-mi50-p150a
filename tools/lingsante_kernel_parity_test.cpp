// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 / gfx906 HIP Numerical Parity Unit Test for:
//   1. M==1 N-parallel MoE decode vs k_moe_wht128_lds_pinned_decode (swiglu_limit=0 & 4)
//   2. Wave64 Split-K FlashDecoding MLA vs FP64 causal attention reference
//   3. GPU Top-K block extraction (K=1 & K=20) vs CPU partial_sort
// Zero timing/microbenchmarks, zero Python.

#include "ls_config.hpp"
#include "ls_core_kernels.hpp"
#include "ls_hlut4_kernels.hpp"
#include "ls_hlut4_pack.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

using namespace lingsante;

namespace {

double fp16_to_f64(uint16_t h) {
    return double(fp16_to_f32(h));
}

double bf16_to_f64(uint16_t b) {
    return double(bf16_to_f32(b));
}

void compute_cos_err(const std::vector<float>& a, const std::vector<float>& b,
                     double& out_cos, double& out_max_err) {
    double dot = 0.0, na = 0.0, nb = 0.0, merr = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double da = double(a[i]);
        const double db = double(b[i]);
        dot += da * db;
        na += da * da;
        nb += db * db;
        merr = std::max(merr, std::abs(da - db));
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    out_cos = (den > 0.0) ? (dot / den) : 1.0;
    out_max_err = merr;
}

bool test_moe_m1_parity(hipStream_t stream, float swiglu_limit) {
    constexpr int E_loc = 8;
    constexpr int K_in = kHiddenSize;    // 2560
    constexpr int N_it = kMoeInterSize;  // 768
    constexpr int N_out = kHiddenSize;   // 2560
    constexpr int nblk_gu = N_it * (K_in / 128);
    constexpr int nblk_dn = N_out * (N_it / 128);

    std::mt19937_64 rng(0x123456789ABCDEF0ULL ^ uint64_t(swiglu_limit * 10.0f));
    std::normal_distribution<float> dist(0.0f, 0.25f);

    uint64_t slo_in = 0, shi_in = 0, slo_it = 0, shi_it = 0;
    layer_wht_seed_pair(35, false, slo_in, shi_in);
    layer_wht_seed_pair(35, true, slo_it, shi_it);

    std::vector<uint16_t> x_bf16(K_in);
    for (int i = 0; i < K_in; ++i) x_bf16[size_t(i)] = f32_to_bf16_rne(dist(rng));

    std::vector<PackedBlockIndices64> w1_q(size_t(E_loc) * nblk_gu), w3_q(size_t(E_loc) * nblk_gu), w2_q(size_t(E_loc) * nblk_dn);
    std::vector<uint16_t> w1_s(size_t(E_loc) * nblk_gu), w3_s(size_t(E_loc) * nblk_gu), w2_s(size_t(E_loc) * nblk_dn);
    std::vector<MatrixHlut4Header64> w1_h(E_loc), w3_h(E_loc), w2_h(E_loc);

    std::vector<float> w1_f(size_t(N_it) * K_in), w3_f(size_t(N_it) * K_in), w2_f(size_t(N_out) * N_it);
    for (int e = 0; e < E_loc; ++e) {
        for (float& v : w1_f) v = dist(rng);
        for (float& v : w3_f) v = dist(rng);
        for (float& v : w2_f) v = dist(rng);
        auto q1 = quantize_matrix_wht128_hlut4_soa(w1_f.data(), N_it, K_in, slo_in, shi_in);
        auto q3 = quantize_matrix_wht128_hlut4_soa(w3_f.data(), N_it, K_in, slo_in, shi_in);
        auto q2 = quantize_matrix_wht128_hlut4_soa(w2_f.data(), N_out, N_it, slo_it, shi_it);
        std::memcpy(&w1_q[size_t(e) * nblk_gu], q1.q_idx64.data(), size_t(nblk_gu) * sizeof(PackedBlockIndices64));
        std::memcpy(&w1_s[size_t(e) * nblk_gu], q1.scale_f16.data(), size_t(nblk_gu) * sizeof(uint16_t));
        w1_h[size_t(e)] = q1.header;
        std::memcpy(&w3_q[size_t(e) * nblk_gu], q3.q_idx64.data(), size_t(nblk_gu) * sizeof(PackedBlockIndices64));
        std::memcpy(&w3_s[size_t(e) * nblk_gu], q3.scale_f16.data(), size_t(nblk_gu) * sizeof(uint16_t));
        w3_h[size_t(e)] = q3.header;
        std::memcpy(&w2_q[size_t(e) * nblk_dn], q2.q_idx64.data(), size_t(nblk_dn) * sizeof(PackedBlockIndices64));
        std::memcpy(&w2_s[size_t(e) * nblk_dn], q2.scale_f16.data(), size_t(nblk_dn) * sizeof(uint16_t));
        w2_h[size_t(e)] = q2.header;
    }

    std::vector<int16_t> g2l(E_loc);
    std::vector<int32_t> topk_ids(8);
    std::vector<float> topk_wts(8);
    for (int i = 0; i < 8; ++i) {
        g2l[size_t(i)] = int16_t(i);
        topk_ids[size_t(i)] = i;
        topk_wts[size_t(i)] = 0.25f + 0.05f * float(i);
    }

    uint16_t *d_norm = nullptr, *d_x_rot = nullptr, *d_z_rot = nullptr;
    float *d_z_f32 = nullptr, *d_y_ref = nullptr, *d_y_opt = nullptr, *d_wts = nullptr;
    int32_t *d_ids = nullptr, *d_ng = nullptr;
    int16_t *d_g2l = nullptr;
    ExpertDispatchGroup* d_grp = nullptr;
    PackedBlockIndices64 *d_w1q = nullptr, *d_w3q = nullptr, *d_w2q = nullptr;
    uint16_t *d_w1s = nullptr, *d_w3s = nullptr, *d_w2s = nullptr;
    MatrixHlut4Header64 *d_w1h = nullptr, *d_w3h = nullptr, *d_w2h = nullptr;

    auto alloc_cp = [&](auto** ptr, const void* src, size_t bytes) {
        if (hipMalloc(reinterpret_cast<void**>(ptr), bytes) != hipSuccess) return false;
        if (src) return hipMemcpy(*ptr, src, bytes, hipMemcpyHostToDevice) == hipSuccess;
        return hipMemset(*ptr, 0, bytes) == hipSuccess;
    };

    bool ok = alloc_cp(&d_norm, x_bf16.data(), K_in * 2) &&
              alloc_cp(&d_x_rot, nullptr, K_in * 2) &&
              alloc_cp(&d_z_rot, nullptr, 8 * N_it * 2) &&
              alloc_cp(&d_z_f32, nullptr, 8 * N_it * 4) &&
              alloc_cp(&d_y_ref, nullptr, N_out * 4) &&
              alloc_cp(&d_y_opt, nullptr, N_out * 4) &&
              alloc_cp(&d_ids, topk_ids.data(), 8 * 4) &&
              alloc_cp(&d_wts, topk_wts.data(), 8 * 4) &&
              alloc_cp(&d_g2l, g2l.data(), E_loc * 2) &&
              alloc_cp(&d_grp, nullptr, 8 * sizeof(ExpertDispatchGroup)) &&
              alloc_cp(&d_ng, nullptr, 4) &&
              alloc_cp(&d_w1q, w1_q.data(), w1_q.size() * sizeof(PackedBlockIndices64)) &&
              alloc_cp(&d_w1s, w1_s.data(), w1_s.size() * 2) &&
              alloc_cp(&d_w1h, w1_h.data(), w1_h.size() * sizeof(MatrixHlut4Header64)) &&
              alloc_cp(&d_w3q, w3_q.data(), w3_q.size() * sizeof(PackedBlockIndices64)) &&
              alloc_cp(&d_w3s, w3_s.data(), w3_s.size() * 2) &&
              alloc_cp(&d_w3h, w3_h.data(), w3_h.size() * sizeof(MatrixHlut4Header64)) &&
              alloc_cp(&d_w2q, w2_q.data(), w2_q.size() * sizeof(PackedBlockIndices64)) &&
              alloc_cp(&d_w2s, w2_s.data(), w2_s.size() * 2) &&
              alloc_cp(&d_w2h, w2_h.data(), w2_h.size() * sizeof(MatrixHlut4Header64));
    if (!ok) return false;

    launch_build_decode_expert_groups(d_ids, d_wts, d_g2l, d_grp, 1, 8, E_loc, 8, stream, d_ng);
    launch_moe_wht128_lds_pinned_decode(d_norm, d_grp, d_ng, 8,
                                        d_w1q, d_w1s, d_w1h,
                                        d_w3q, d_w3s, d_w3h,
                                        d_w2q, d_w2s, d_w2h,
                                        d_y_ref, N_it, K_in, N_out, swiglu_limit, stream);

    launch_wht128_bf16_to_f16_layer(d_norm, slo_in, shi_in, d_x_rot, 1, K_in, stream);
    launch_moe_m1_gu_swiglu_f32(d_x_rot, d_grp, d_ng, 8,
                                d_w1q, d_w1s, d_w1h,
                                d_w3q, d_w3s, d_w3h,
                                d_z_f32, N_it, K_in, swiglu_limit, stream);
    launch_wht128_grouped_m1_f32_to_f16_layer(d_z_f32, d_ng, 8, slo_it, shi_it, d_z_rot, N_it, stream);
    launch_moe_m1_down_fdot2(d_z_rot, d_grp, d_ng, 8, d_w2q, d_w2s, d_w2h, d_y_opt, N_out, N_it, stream);
    (void)hipStreamSynchronize(stream);

    std::vector<float> y_ref(N_out), y_opt(N_out);
    (void)hipMemcpy(y_ref.data(), d_y_ref, N_out * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(y_opt.data(), d_y_opt, N_out * 4, hipMemcpyDeviceToHost);

    auto hf = [](auto* p) { if (p) (void)hipFree(p); };
    hf(d_norm); hf(d_x_rot); hf(d_z_rot); hf(d_z_f32); hf(d_y_ref); hf(d_y_opt);
    hf(d_ids); hf(d_wts); hf(d_g2l); hf(d_grp); hf(d_ng);
    hf(d_w1q); hf(d_w1s); hf(d_w1h); hf(d_w3q); hf(d_w3s); hf(d_w3h); hf(d_w2q); hf(d_w2s); hf(d_w2h);

    double cos_v = 0.0, max_err = 0.0;
    compute_cos_err(y_ref, y_opt, cos_v, max_err);
    std::cout << "[PARITY-MOE-M1] limit=" << swiglu_limit << " cos=" << cos_v << " max_abs_err=" << max_err << "\n";
    return cos_v >= 0.99999 && max_err < 1e-2;
}

bool test_mla_splitk_parity(hipStream_t stream, int start_pos) {
    constexpr int M = 1;
    constexpr int H_loc = 11;
    constexpr int q_hd = kMlaQkHeadDim;  // 192
    constexpr int nope = kMlaQkNopeDim;  // 128
    constexpr int kv_l = kMlaKvLoraRank; // 512
    constexpr int rope = kMlaQkRopeDim;  // 64
    constexpr int tot_kv = kv_l + rope;  // 576
    const int key_len = start_pos + 1;

    std::mt19937_64 rng(0xCAFEBABE00000001ULL + uint64_t(start_pos));
    std::normal_distribution<float> dist(0.0f, 0.35f);

    std::vector<float> q_abs(size_t(H_loc) * kv_l);
    std::vector<uint16_t> q_full(size_t(H_loc) * q_hd);
    std::vector<uint16_t> kv_cache(size_t(key_len) * tot_kv);
    for (float& v : q_abs) v = dist(rng);
    for (uint16_t& v : q_full) v = f32_to_bf16_rne(dist(rng));
    for (uint16_t& v : kv_cache) v = f32_to_fp16_rne(dist(rng));

    // FP64 CPU reference
    std::vector<float> o_cpu(size_t(H_loc) * kv_l, 0.0f);
    for (int h = 0; h < H_loc; ++h) {
        std::vector<double> scores(size_t(key_len), 0.0);
        double mmax = -1e300;
        for (int t = 0; t < key_len; ++t) {
            double dot = 0.0;
            for (int c = 0; c < kv_l; ++c) {
                dot += double(q_abs[size_t(h) * kv_l + size_t(c)]) *
                       fp16_to_f64(kv_cache[size_t(t) * tot_kv + size_t(c)]);
            }
            for (int r = 0; r < rope; ++r) {
                dot += bf16_to_f64(q_full[size_t(h) * q_hd + nope + size_t(r)]) *
                       fp16_to_f64(kv_cache[size_t(t) * tot_kv + kv_l + size_t(r)]);
            }
            scores[size_t(t)] = dot * double(kMlaAttnScale);
            mmax = std::max(mmax, scores[size_t(t)]);
        }
        double lsum = 0.0;
        std::vector<double> acc(kv_l, 0.0);
        for (int t = 0; t < key_len; ++t) {
            const double p = std::exp(scores[size_t(t)] - mmax);
            lsum += p;
            for (int c = 0; c < kv_l; ++c) {
                acc[size_t(c)] += p * fp16_to_f64(kv_cache[size_t(t) * tot_kv + size_t(c)]);
            }
        }
        for (int c = 0; c < kv_l; ++c) {
            o_cpu[size_t(h) * kv_l + size_t(c)] = float(acc[size_t(c)] / lsum);
        }
    }

    float *d_qa = nullptr, *d_o1 = nullptr, *d_o2 = nullptr, *d_scratch = nullptr;
    uint16_t *d_qf = nullptr, *d_kv = nullptr;
    constexpr size_t kScratch = 4u * 1024u * 1024u;
    if (hipMalloc(reinterpret_cast<void**>(&d_qa), q_abs.size() * 4) != hipSuccess ||
        hipMalloc(reinterpret_cast<void**>(&d_qf), q_full.size() * 2) != hipSuccess ||
        hipMalloc(reinterpret_cast<void**>(&d_kv), kv_cache.size() * 2) != hipSuccess ||
        hipMalloc(reinterpret_cast<void**>(&d_o1), o_cpu.size() * 4) != hipSuccess ||
        hipMalloc(reinterpret_cast<void**>(&d_o2), o_cpu.size() * 4) != hipSuccess ||
        hipMalloc(reinterpret_cast<void**>(&d_scratch), kScratch * 4) != hipSuccess) {
        return false;
    }
    (void)hipMemcpy(d_qa, q_abs.data(), q_abs.size() * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_qf, q_full.data(), q_full.size() * 2, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_kv, kv_cache.data(), kv_cache.size() * 2, hipMemcpyHostToDevice);

    // 1-split Wave64 vs Split-K Wave64
    launch_mla_absorbed_causal(d_qa, d_qf, d_kv, d_o1, M, H_loc, q_hd, nope, kv_l, rope, start_pos, kMlaAttnScale, stream, nullptr, 0);
    launch_mla_absorbed_causal(d_qa, d_qf, d_kv, d_o2, M, H_loc, q_hd, nope, kv_l, rope, start_pos, kMlaAttnScale, stream, d_scratch, kScratch);
    (void)hipStreamSynchronize(stream);

    std::vector<float> o_w64(o_cpu.size()), o_split(o_cpu.size());
    (void)hipMemcpy(o_w64.data(), d_o1, o_w64.size() * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(o_split.data(), d_o2, o_split.size() * 4, hipMemcpyDeviceToHost);

    (void)hipFree(d_qa); (void)hipFree(d_qf); (void)hipFree(d_kv);
    (void)hipFree(d_o1); (void)hipFree(d_o2); (void)hipFree(d_scratch);

    double cos1 = 0.0, err1 = 0.0, cos2 = 0.0, err2 = 0.0;
    compute_cos_err(o_cpu, o_w64, cos1, err1);
    compute_cos_err(o_cpu, o_split, cos2, err2);
    std::cout << "[PARITY-MLA-SPLITK] key_len=" << key_len
              << " w64_cos=" << cos1 << " w64_err=" << err1
              << " splitk_cos=" << cos2 << " splitk_err=" << err2 << "\n";
    return cos1 >= 0.999999 && cos2 >= 0.999999 && err1 < 1e-4 && err2 < 1e-4;
}

bool test_topk_parity(hipStream_t stream, int K) {
    constexpr int V = 52395;
    const int nblocks = (V + 1023) / 1024;
    std::mt19937_64 rng(0xFEEDFACE12345678ULL + uint64_t(K));
    std::normal_distribution<float> dist(0.0f, 5.0f);

    std::vector<float> logits(V);
    for (int i = 0; i < V; ++i) logits[size_t(i)] = dist(rng);
    // Inject deliberate ties and negative tail
    logits[100] = 42.5f;
    logits[40000] = 42.5f;
    logits[52394] = 99.0f;

    std::vector<std::pair<float, int32_t>> cpu_cands;
    cpu_cands.reserve(V);
    for (int i = 0; i < V; ++i) cpu_cands.emplace_back(logits[size_t(i)], int32_t(i));
    std::partial_sort(cpu_cands.begin(), cpu_cands.begin() + K, cpu_cands.end(),
                      [](const auto& a, const auto& b) {
                          return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                      });

    float *d_log = nullptr, *d_vals = nullptr;
    int32_t* d_idxs = nullptr;
    if (hipMalloc(reinterpret_cast<void**>(&d_log), V * 4) != hipSuccess ||
        hipMalloc(reinterpret_cast<void**>(&d_vals), size_t(nblocks) * size_t(K) * 4) != hipSuccess ||
        hipMalloc(reinterpret_cast<void**>(&d_idxs), size_t(nblocks) * size_t(K) * 4) != hipSuccess) {
        return false;
    }
    (void)hipMemcpy(d_log, logits.data(), V * 4, hipMemcpyHostToDevice);
    launch_topk_blocks_f32(d_log, d_vals, d_idxs, V, K, nblocks, stream);
    (void)hipStreamSynchronize(stream);

    std::vector<float> h_vals(size_t(nblocks) * size_t(K));
    std::vector<int32_t> h_idxs(size_t(nblocks) * size_t(K));
    (void)hipMemcpy(h_vals.data(), d_vals, h_vals.size() * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(h_idxs.data(), d_idxs, h_idxs.size() * 4, hipMemcpyDeviceToHost);
    (void)hipFree(d_log); (void)hipFree(d_vals); (void)hipFree(d_idxs);

    std::vector<std::pair<float, int32_t>> gpu_cands;
    for (size_t i = 0; i < h_vals.size(); ++i) {
        if (h_idxs[i] >= 0) gpu_cands.emplace_back(h_vals[i], h_idxs[i]);
    }
    std::partial_sort(gpu_cands.begin(), gpu_cands.begin() + K, gpu_cands.end(),
                      [](const auto& a, const auto& b) {
                          return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                      });

    bool exact = (int(gpu_cands.size()) >= K);
    for (int i = 0; i < K && exact; ++i) {
        if (gpu_cands[size_t(i)].second != cpu_cands[size_t(i)].second ||
            gpu_cands[size_t(i)].first != cpu_cands[size_t(i)].first) {
            exact = false;
        }
    }
    std::cout << "[PARITY-TOPK] V=" << V << " K=" << K << " exact=" << (exact ? 1 : 0) << "\n";
    return exact;
}

bool test_moe_prefill_parity(hipStream_t stream, int M, float swiglu_limit) {
    constexpr int E_loc = 8;
    constexpr int K_in = kHiddenSize;    // 2560
    constexpr int N_it = kMoeInterSize;  // 768
    constexpr int N_out = kHiddenSize;   // 2560
    constexpr int nblk_gu = N_it * (K_in / 128);
    constexpr int nblk_dn = N_out * (N_it / 128);

    std::mt19937_64 rng(0xBEEFCAFE00000001ULL ^ uint64_t(M) ^ uint64_t(swiglu_limit * 10.0f));
    std::normal_distribution<float> dist(0.0f, 0.25f);

    uint64_t slo_in = 0, shi_in = 0, slo_it = 0, shi_it = 0;
    layer_wht_seed_pair(35, false, slo_in, shi_in);
    layer_wht_seed_pair(35, true, slo_it, shi_it);

    std::vector<uint16_t> x_bf16(size_t(M) * K_in);
    for (auto& v : x_bf16) v = f32_to_bf16_rne(dist(rng));

    std::vector<PackedBlockIndices64> w1_q(size_t(E_loc) * nblk_gu), w3_q(size_t(E_loc) * nblk_gu), w2_q(size_t(E_loc) * nblk_dn);
    std::vector<uint16_t> w1_s(size_t(E_loc) * nblk_gu), w3_s(size_t(E_loc) * nblk_gu), w2_s(size_t(E_loc) * nblk_dn);
    std::vector<MatrixHlut4Header64> w1_h(E_loc), w3_h(E_loc), w2_h(E_loc);
    std::vector<float> w1_f(size_t(N_it) * K_in), w3_f(size_t(N_it) * K_in), w2_f(size_t(N_out) * N_it);
    for (int e = 0; e < E_loc; ++e) {
        for (float& v : w1_f) v = dist(rng);
        for (float& v : w3_f) v = dist(rng);
        for (float& v : w2_f) v = dist(rng);
        auto q1 = quantize_matrix_wht128_hlut4_soa(w1_f.data(), N_it, K_in, slo_in, shi_in);
        auto q3 = quantize_matrix_wht128_hlut4_soa(w3_f.data(), N_it, K_in, slo_in, shi_in);
        auto q2 = quantize_matrix_wht128_hlut4_soa(w2_f.data(), N_out, N_it, slo_it, shi_it);
        std::memcpy(&w1_q[size_t(e) * nblk_gu], q1.q_idx64.data(), size_t(nblk_gu) * sizeof(PackedBlockIndices64));
        std::memcpy(&w1_s[size_t(e) * nblk_gu], q1.scale_f16.data(), size_t(nblk_gu) * sizeof(uint16_t));
        w1_h[size_t(e)] = q1.header;
        std::memcpy(&w3_q[size_t(e) * nblk_gu], q3.q_idx64.data(), size_t(nblk_gu) * sizeof(PackedBlockIndices64));
        std::memcpy(&w3_s[size_t(e) * nblk_gu], q3.scale_f16.data(), size_t(nblk_gu) * sizeof(uint16_t));
        w3_h[size_t(e)] = q3.header;
        std::memcpy(&w2_q[size_t(e) * nblk_dn], q2.q_idx64.data(), size_t(nblk_dn) * sizeof(PackedBlockIndices64));
        std::memcpy(&w2_s[size_t(e) * nblk_dn], q2.scale_f16.data(), size_t(nblk_dn) * sizeof(uint16_t));
        w2_h[size_t(e)] = q2.header;
    }

    std::vector<int16_t> g2l(E_loc);
    for (int i = 0; i < E_loc; ++i) g2l[size_t(i)] = int16_t(i);
    std::vector<int32_t> topk_ids(size_t(M) * 8u);
    std::vector<float> topk_wts(size_t(M) * 8u);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < 8; ++k) {
            topk_ids[size_t(m) * 8u + size_t(k)] = (m + k) % E_loc;
            topk_wts[size_t(m) * 8u + size_t(k)] = 0.1f + 0.03f * float(k);
        }
    }

    uint16_t *d_norm = nullptr, *d_x_rot = nullptr, *d_z_rot = nullptr;
    float *d_z_f32 = nullptr, *d_y_pref = nullptr, *d_y_m1 = nullptr, *d_wts = nullptr;
    int32_t *d_ids = nullptr, *d_ng = nullptr, *d_csr = nullptr;
    int16_t *d_g2l = nullptr;
    ExpertDispatchGroup* d_grp = nullptr;
    LsMoeWorkTile* d_tiles = nullptr;
    LsMoeRoutedPair* d_pairs = nullptr;
    PackedBlockIndices64 *d_w1q = nullptr, *d_w3q = nullptr, *d_w2q = nullptr;
    uint16_t *d_w1s = nullptr, *d_w3s = nullptr, *d_w2s = nullptr;
    MatrixHlut4Header64 *d_w1h = nullptr, *d_w3h = nullptr, *d_w2h = nullptr;

    auto alloc_cp = [&](auto** ptr, const void* src, size_t bytes) {
        if (hipMalloc(reinterpret_cast<void**>(ptr), bytes) != hipSuccess) return false;
        if (src) return hipMemcpy(*ptr, src, bytes, hipMemcpyHostToDevice) == hipSuccess;
        return hipMemset(*ptr, 0, bytes) == hipSuccess;
    };

    const int max_t = M * 8;
    bool ok = alloc_cp(&d_norm, x_bf16.data(), size_t(M) * K_in * 2) &&
              alloc_cp(&d_x_rot, nullptr, size_t(M) * K_in * 2) &&
              alloc_cp(&d_z_rot, nullptr, size_t(max_t) * N_it * 2) &&
              alloc_cp(&d_z_f32, nullptr, 8 * N_it * 4) &&
              alloc_cp(&d_y_pref, nullptr, size_t(M) * N_out * 4) &&
              alloc_cp(&d_y_m1, nullptr, size_t(M) * N_out * 4) &&
              alloc_cp(&d_ids, topk_ids.data(), size_t(max_t) * 4) &&
              alloc_cp(&d_wts, topk_wts.data(), size_t(max_t) * 4) &&
              alloc_cp(&d_g2l, g2l.data(), E_loc * 2) &&
              alloc_cp(&d_grp, nullptr, 8 * sizeof(ExpertDispatchGroup)) &&
              alloc_cp(&d_ng, nullptr, 4) &&
              alloc_cp(&d_csr, nullptr, 4 * 4) &&
              alloc_cp(&d_tiles, nullptr, size_t(max_t) * sizeof(LsMoeWorkTile)) &&
              alloc_cp(&d_pairs, nullptr, size_t(max_t) * sizeof(LsMoeRoutedPair)) &&
              alloc_cp(&d_w1q, w1_q.data(), w1_q.size() * sizeof(PackedBlockIndices64)) &&
              alloc_cp(&d_w1s, w1_s.data(), w1_s.size() * 2) &&
              alloc_cp(&d_w1h, w1_h.data(), w1_h.size() * sizeof(MatrixHlut4Header64)) &&
              alloc_cp(&d_w3q, w3_q.data(), w3_q.size() * sizeof(PackedBlockIndices64)) &&
              alloc_cp(&d_w3s, w3_s.data(), w3_s.size() * 2) &&
              alloc_cp(&d_w3h, w3_h.data(), w3_h.size() * sizeof(MatrixHlut4Header64)) &&
              alloc_cp(&d_w2q, w2_q.data(), w2_q.size() * sizeof(PackedBlockIndices64)) &&
              alloc_cp(&d_w2s, w2_s.data(), w2_s.size() * 2) &&
              alloc_cp(&d_w2h, w2_h.data(), w2_h.size() * sizeof(MatrixHlut4Header64));
    if (!ok) return false;

    launch_wht128_bf16_to_f16_layer(d_norm, slo_in, shi_in, d_x_rot, M, K_in, stream);
    launch_build_expert_csr_prefill(d_ids, d_wts, d_g2l, M, 8, E_loc, 32, max_t, max_t, d_csr, d_tiles, d_pairs, stream);
    launch_hlut4_soa_grouped_gu_m32_lds(d_x_rot, d_csr, d_tiles, d_pairs,
                                        d_w1q, d_w1s, d_w1h,
                                        d_w3q, d_w3s, d_w3h,
                                        d_w2h, d_z_rot, N_it, K_in, swiglu_limit, max_t, stream);
    launch_hlut4_soa_grouped_down_m32_lds(d_z_rot, d_csr, d_tiles, d_pairs,
                                          d_w2q, d_w2s, d_w2h, d_y_pref, N_out, N_it, max_t, stream);

    for (int m = 0; m < M; ++m) {
        launch_build_decode_expert_groups(d_ids + m * 8, d_wts + m * 8, d_g2l, d_grp, 1, 8, E_loc, 8, stream, d_ng);
        launch_moe_m1_gu_swiglu_f32(d_x_rot + size_t(m) * K_in, d_grp, d_ng, 8,
                                    d_w1q, d_w1s, d_w1h, d_w3q, d_w3s, d_w3h, d_z_f32, N_it, K_in, swiglu_limit, stream);
        launch_wht128_grouped_m1_f32_to_f16_layer(d_z_f32, d_ng, 8, slo_it, shi_it, d_z_rot, N_it, stream);
        launch_moe_m1_down_fdot2(d_z_rot, d_grp, d_ng, 8, d_w2q, d_w2s, d_w2h,
                                 d_y_m1 + size_t(m) * N_out, N_out, N_it, stream);
    }
    (void)hipStreamSynchronize(stream);

    std::vector<float> y_pref(size_t(M) * N_out), y_m1(size_t(M) * N_out);
    (void)hipMemcpy(y_pref.data(), d_y_pref, y_pref.size() * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(y_m1.data(), d_y_m1, y_m1.size() * 4, hipMemcpyDeviceToHost);

    auto hf = [](auto* p) { if (p) (void)hipFree(p); };
    hf(d_norm); hf(d_x_rot); hf(d_z_rot); hf(d_z_f32); hf(d_y_pref); hf(d_y_m1);
    hf(d_ids); hf(d_wts); hf(d_g2l); hf(d_grp); hf(d_ng); hf(d_csr); hf(d_tiles); hf(d_pairs);
    hf(d_w1q); hf(d_w1s); hf(d_w1h); hf(d_w3q); hf(d_w3s); hf(d_w3h); hf(d_w2q); hf(d_w2s); hf(d_w2h);

    double cos_v = 0.0, max_err = 0.0;
    compute_cos_err(y_m1, y_pref, cos_v, max_err);
    std::cout << "[PARITY-MOE-PREFILL] M=" << M << " limit=" << swiglu_limit
              << " cos=" << cos_v << " max_abs_err=" << max_err << "\n";
    return cos_v >= 0.9999 && max_err < 1e-1;
}

bool test_kda_prefill_parity(hipStream_t stream, int M) {
    constexpr int H_loc = 11;
    constexpr int D = 128;
    constexpr int P = H_loc * D;
    constexpr int K = 4;
    std::mt19937_64 rng(0x1122334455667788ULL + uint64_t(M));
    std::normal_distribution<float> dist(0.0f, 0.25f);

    std::vector<uint16_t> q(size_t(M) * P), k(size_t(M) * P), v(size_t(M) * P), g(size_t(M) * P);
    std::vector<uint16_t> qw(size_t(P) * K), kw(size_t(P) * K), vw(size_t(P) * K);
    std::vector<float> f(size_t(M) * P), b(size_t(M) * H_loc), A(H_loc), dt(P), nw(D);
    for (auto& x : q) x = f32_to_bf16_rne(dist(rng));
    for (auto& x : k) x = f32_to_bf16_rne(dist(rng));
    for (auto& x : v) x = f32_to_bf16_rne(dist(rng));
    for (auto& x : g) x = f32_to_bf16_rne(dist(rng));
    for (auto& x : qw) x = f32_to_bf16_rne(dist(rng));
    for (auto& x : kw) x = f32_to_bf16_rne(dist(rng));
    for (auto& x : vw) x = f32_to_bf16_rne(dist(rng));
    for (float& x : f) x = dist(rng);
    for (float& x : b) x = dist(rng);
    for (float& x : A) x = std::abs(dist(rng));
    for (float& x : dt) x = dist(rng);
    for (float& x : nw) x = 1.0f + dist(rng) * 0.1f;

    auto alloc_cp = [&](auto** ptr, const void* src, size_t bytes) {
        if (hipMalloc(reinterpret_cast<void**>(ptr), bytes) != hipSuccess) return false;
        if (src) return hipMemcpy(*ptr, src, bytes, hipMemcpyHostToDevice) == hipSuccess;
        return hipMemset(*ptr, 0, bytes) == hipSuccess;
    };
    uint16_t *dq=nullptr,*dk=nullptr,*dv=nullptr,*dg=nullptr,*dqw=nullptr,*dkw=nullptr,*dvw=nullptr;
    uint16_t *dcq=nullptr,*dck=nullptr,*dcv=nullptr,*doq=nullptr,*dok=nullptr,*dov=nullptr,*doa=nullptr,*dop=nullptr,*dom=nullptr;
    float *df=nullptr,*db=nullptr,*dA=nullptr,*ddt=nullptr,*dgf=nullptr,*dbf=nullptr,*dnw=nullptr,*ds=nullptr;
    bool ok = alloc_cp(&dq,q.data(),q.size()*2) && alloc_cp(&dk,k.data(),k.size()*2) &&
              alloc_cp(&dv,v.data(),v.size()*2) && alloc_cp(&dg,g.data(),g.size()*2) &&
              alloc_cp(&dqw,qw.data(),qw.size()*2) && alloc_cp(&dkw,kw.data(),kw.size()*2) &&
              alloc_cp(&dvw,vw.data(),vw.size()*2) &&
              alloc_cp(&dcq,nullptr,size_t(P)*K*2) && alloc_cp(&dck,nullptr,size_t(P)*K*2) && alloc_cp(&dcv,nullptr,size_t(P)*K*2) &&
              alloc_cp(&doq,nullptr,size_t(M)*P*2) && alloc_cp(&dok,nullptr,size_t(M)*P*2) && alloc_cp(&dov,nullptr,size_t(M)*P*2) &&
              alloc_cp(&doa,nullptr,size_t(M)*P*2) && alloc_cp(&dop,nullptr,size_t(M)*P*2) && alloc_cp(&dom,nullptr,size_t(M)*P*2) &&
              alloc_cp(&df,f.data(),f.size()*4) && alloc_cp(&db,b.data(),b.size()*4) &&
              alloc_cp(&dA,A.data(),A.size()*4) && alloc_cp(&ddt,dt.data(),dt.size()*4) &&
              alloc_cp(&dgf,nullptr,size_t(M)*P*4) && alloc_cp(&dbf,nullptr,size_t(M)*H_loc*4) &&
              alloc_cp(&dnw,nw.data(),nw.size()*4) && alloc_cp(&ds,nullptr,size_t(H_loc)*D*D*4);
    if (!ok) return false;

    launch_kda_conv1d_silu_step(dq, dqw, dcq, doq, M, P, K, stream);
    launch_kda_conv1d_silu_step(dk, dkw, dck, dok, M, P, K, stream);
    launch_kda_conv1d_silu_step(dv, dvw, dcv, dov, M, P, K, stream);
    launch_kda_gate_compute(df, dA, ddt, db, dgf, dbf, M, H_loc, D, 0, -5.0f, stream);
    launch_kda_fused_recurrent(doq, dok, dov, dgf, dbf, ds, doa, M, H_loc, D, kKdaQScale, kRmsNormEps, stream);
    launch_kda_fused_rmsnorm_gated(doa, dg, dnw, dop, M, H_loc, D, D, kRmsNormEps, stream);

    (void)hipMemsetAsync(dcq, 0, size_t(P)*K*2, stream);
    (void)hipMemsetAsync(dck, 0, size_t(P)*K*2, stream);
    (void)hipMemsetAsync(dcv, 0, size_t(P)*K*2, stream);
    (void)hipMemsetAsync(ds, 0, size_t(H_loc)*D*D*4, stream);
    for (int m = 0; m < M; ++m) {
        launch_kda_conv1d_silu_step(dq+size_t(m)*P, dqw, dcq, doq, 1, P, K, stream);
        launch_kda_conv1d_silu_step(dk+size_t(m)*P, dkw, dck, dok, 1, P, K, stream);
        launch_kda_conv1d_silu_step(dv+size_t(m)*P, dvw, dcv, dov, 1, P, K, stream);
        launch_kda_gate_compute(df+size_t(m)*P, dA, ddt, db+size_t(m)*H_loc, dgf, dbf, 1, H_loc, D, 0, -5.0f, stream);
        launch_kda_fused_recurrent(doq, dok, dov, dgf, dbf, ds, doa, 1, H_loc, D, kKdaQScale, kRmsNormEps, stream);
        launch_kda_fused_rmsnorm_gated(doa, dg+size_t(m)*P, dnw, dom+size_t(m)*P, 1, H_loc, D, D, kRmsNormEps, stream);
    }
    (void)hipStreamSynchronize(stream);

    std::vector<uint16_t> h_p(size_t(M)*P), h_m(size_t(M)*P);
    (void)hipMemcpy(h_p.data(), dop, h_p.size()*2, hipMemcpyDeviceToHost);
    (void)hipMemcpy(h_m.data(), dom, h_m.size()*2, hipMemcpyDeviceToHost);
    std::vector<float> fp(h_p.size()), fm(h_m.size());
    for (size_t i = 0; i < h_p.size(); ++i) { fp[i] = bf16_to_f32(h_p[i]); fm[i] = bf16_to_f32(h_m[i]); }

    auto hf = [](auto* p) { if (p) (void)hipFree(p); };
    hf(dq);hf(dk);hf(dv);hf(dg);hf(dqw);hf(dkw);hf(dvw);
    hf(dcq);hf(dck);hf(dcv);hf(doq);hf(dok);hf(dov);hf(doa);hf(dop);hf(dom);
    hf(df);hf(db);hf(dA);hf(ddt);hf(dgf);hf(dbf);hf(dnw);hf(ds);

    double cos_v = 0.0, max_err = 0.0;
    compute_cos_err(fm, fp, cos_v, max_err);
    std::cout << "[PARITY-KDA-PREFILL] M=" << M << " cos=" << cos_v << " max_abs_err=" << max_err << "\n";
    return cos_v >= 0.99999 && max_err < 1e-3;
}

} // namespace

int main() {
    int dev_id = -1;
    if (hipDeviceGetByPCIBusId(&dev_id, kPreferredMi50PciBuses[0]) != hipSuccess || dev_id < 0 ||
        hipSetDevice(dev_id) != hipSuccess) {
        std::cerr << "FAIL: unable to select MI50 device " << kPreferredMi50PciBuses[0] << "\n";
        return 1;
    }
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::cerr << "FAIL: hipStreamCreate failed\n";
        return 1;
    }

    bool ok = true;
    ok = test_moe_m1_parity(stream, 0.0f) && ok;
    ok = test_moe_m1_parity(stream, 4.0f) && ok;
    ok = test_moe_prefill_parity(stream, 37, 0.0f) && ok;
    ok = test_moe_prefill_parity(stream, 37, 4.0f) && ok;
    ok = test_kda_prefill_parity(stream, 37) && ok;
    ok = test_mla_splitk_parity(stream, 0) && ok;
    ok = test_mla_splitk_parity(stream, 127) && ok;
    ok = test_mla_splitk_parity(stream, 512) && ok;
    ok = test_mla_splitk_parity(stream, 2048) && ok;
    ok = test_topk_parity(stream, 1) && ok;
    ok = test_topk_parity(stream, 20) && ok;

    (void)hipStreamDestroy(stream);
    if (!ok) {
        std::cerr << "[PARITY] FAIL\n";
        return 1;
    }
    std::cout << "[PARITY] ALL PASS\n";
    return 0;
}
