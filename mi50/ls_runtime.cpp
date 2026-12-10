// SPDX-License-Identifier: Apache-2.0
#include "ls_runtime.hpp"

#include "ls_safetensors.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <thread>

namespace lingsante {

namespace {

inline float rt_bf16_to_f32(uint16_t u) {
    uint32_t b = uint32_t(u) << 16;
    float f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

inline uint16_t rt_f32_to_bf16(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    uint32_t r = 0x7FFFu + ((b >> 16) & 1u);
    return uint16_t((b + r) >> 16);
}

inline uint16_t rt_f32_to_f16(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    uint32_t sign = (b >> 16) & 0x8000u;
    int exp = int((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = b & 0x7FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

bool read_tensor_as_bf16(const SafeTensorsShards& sf, const std::string& name, std::vector<uint16_t>& out, bool required, std::string& err) {
    if (!sf.has(name)) {
        if (required) err = "Missing tensor: " + name;
        return !required;
    }
    const TensorView& tv = sf.at(name);
    const size_t n = size_t(tv.numel());
    out.resize(n);
    if (tv.dtype == "BF16") {
        std::memcpy(out.data(), tv.as_bf16(), n * sizeof(uint16_t));
    } else if (tv.dtype == "F32") {
        const float* p = tv.as_f32();
        for (size_t i = 0; i < n; ++i) out[i] = rt_f32_to_bf16(p[i]);
    } else if (tv.dtype == "F16") {
        const uint16_t* p = tv.as_f16();
        for (size_t i = 0; i < n; ++i) {
            uint16_t u = p[i];
            uint32_t s = uint32_t(u & 0x8000u) << 16;
            uint32_t e = (u >> 10) & 0x1Fu;
            uint32_t m = u & 0x03FFu;
            uint32_t fbits = (e == 0) ? s : ((e == 31) ? (s | 0x7F800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13)));
            float f;
            std::memcpy(&f, &fbits, sizeof(f));
            out[i] = rt_f32_to_bf16(f);
        }
    } else {
        err = "Unsupported dtype " + tv.dtype + " for " + name;
        return false;
    }
    return true;
}

bool read_tensor_as_f32(const SafeTensorsShards& sf, const std::string& name, std::vector<float>& out, bool required, std::string& err) {
    if (!sf.has(name)) {
        if (required) err = "Missing tensor: " + name;
        return !required;
    }
    const TensorView& tv = sf.at(name);
    const size_t n = size_t(tv.numel());
    out.resize(n);
    if (tv.dtype == "F32") {
        std::memcpy(out.data(), tv.as_f32(), n * sizeof(float));
    } else if (tv.dtype == "BF16") {
        const uint16_t* p = tv.as_bf16();
        for (size_t i = 0; i < n; ++i) out[i] = rt_bf16_to_f32(p[i]);
    } else {
        std::vector<uint16_t> tmp;
        if (!read_tensor_as_bf16(sf, name, tmp, true, err)) return false;
        for (size_t i = 0; i < n; ++i) out[i] = rt_bf16_to_f32(tmp[i]);
    }
    return true;
}

std::string resolve_tensor_name(const SafeTensorsShards& sf, std::initializer_list<std::string> candidates) {
    for (const auto& c : candidates) {
        if (sf.has(c)) return c;
    }
    return "";
}

bool hip_alloc_upload(void** d_ptr, const void* host, size_t bytes, std::string& err) {
    if (bytes == 0) { *d_ptr = nullptr; return true; }
    if (hipMalloc(d_ptr, bytes) != hipSuccess) {
        err = "hipMalloc failed for " + std::to_string(bytes) + " bytes";
        return false;
    }
    if (host) {
        if (hipMemcpy(*d_ptr, host, bytes, hipMemcpyHostToDevice) != hipSuccess) {
            err = "hipMemcpy H2D failed";
            return false;
        }
    } else {
        if (hipMemset(*d_ptr, 0, bytes) != hipSuccess) {
            err = "hipMemset failed";
            return false;
        }
    }
    return true;
}

void gemm_bf16(rocblas_handle h, int M, int N, int K,
               const uint16_t* d_x_bf16, const uint16_t* d_w_nk_bf16,
               uint16_t* d_y_bf16, hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        launch_bf16_gemv_bf16(d_x_bf16, d_w_nk_bf16, d_y_bf16, M, N, K, stream);
        return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major Y[M, N] = X[M, K] * W[N, K]^T  <=> Column-major Y^T[N, M] = W^T[K, N]^T * X^T[K, M]
    (void)rocblas_gemm_ex(
        h,
        rocblas_operation_transpose, rocblas_operation_none,
        N, M, K,
        &alpha,
        d_w_nk_bf16, rocblas_datatype_bf16_r, K,
        d_x_bf16,    rocblas_datatype_bf16_r, K,
        &beta,
        d_y_bf16,    rocblas_datatype_bf16_r, N,
        d_y_bf16,    rocblas_datatype_bf16_r, N,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
}

void gemm_bf16_to_f32(rocblas_handle h, int M, int N, int K,
                      const uint16_t* d_x_bf16, const uint16_t* d_w_nk_bf16,
                      float* d_y_f32, hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        launch_bf16_gemv_f32(d_x_bf16, d_w_nk_bf16, d_y_f32, M, N, K, stream);
        return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    (void)rocblas_gemm_ex(
        h,
        rocblas_operation_transpose, rocblas_operation_none,
        N, M, K,
        &alpha,
        d_w_nk_bf16, rocblas_datatype_bf16_r, K,
        d_x_bf16,    rocblas_datatype_bf16_r, K,
        &beta,
        d_y_f32,     rocblas_datatype_f32_r, N,
        d_y_f32,     rocblas_datatype_f32_r, N,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
}

int32_t sample_token_from_candidates(std::vector<std::pair<float, int32_t>>& cand,
                                     int keep_k,
                                     const SamplingParams& samp,
                                     std::mt19937_64& rng) {
    if (cand.empty()) return 0;
    if (keep_k <= 0 || keep_k > int(cand.size())) keep_k = int(cand.size());
    std::partial_sort(cand.begin(), cand.begin() + keep_k, cand.end(),
                      [](const auto& a, const auto& b) {
                          return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                      });
    cand.resize(size_t(keep_k));

    if (samp.temperature <= 0.0f || keep_k == 1) {
        return cand[0].second;
    }

    const float inv_t = 1.0f / samp.temperature;
    const float max_l = cand[0].first * inv_t;
    double sum_p = 0.0;
    double probs_buf[64];
    std::vector<double> probs_heap;
    double* probs = (keep_k <= 64) ? probs_buf : (probs_heap.resize(size_t(keep_k)), probs_heap.data());
    for (int i = 0; i < keep_k; ++i) {
        const double p = std::exp(double(cand[size_t(i)].first * inv_t - max_l));
        probs[i] = p;
        sum_p += p;
    }
    const double inv_sum = (sum_p > 0.0) ? (1.0 / sum_p) : 0.0;
    for (int i = 0; i < keep_k; ++i) probs[i] *= inv_sum;

    int cutoff = keep_k;
    if (samp.top_p > 0.0f && samp.top_p < 1.0f) {
        double cum = 0.0;
        for (int i = 0; i < keep_k; ++i) {
            cum += probs[i];
            if (cum >= double(samp.top_p)) {
                cutoff = i + 1;
                break;
            }
        }
        double renorm = 0.0;
        for (int i = 0; i < cutoff; ++i) renorm += probs[i];
        const double inv_renorm = (renorm > 0.0) ? (1.0 / renorm) : 0.0;
        for (int i = 0; i < cutoff; ++i) probs[i] *= inv_renorm;
    }

    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double r = uni(rng);
    double acc = 0.0;
    for (int i = 0; i < cutoff; ++i) {
        acc += probs[i];
        if (r <= acc) return cand[size_t(i)].second;
    }
    return cand[size_t(cutoff - 1)].second;
}

int32_t sample_token_from_logits(std::vector<float>& logits,
                                 const std::vector<int32_t>& history,
                                 const std::vector<uint8_t>* rep_exempt,
                                 const SamplingParams& samp,
                                 std::mt19937_64& rng) {
    if (std::isfinite(samp.repetition_penalty) && samp.repetition_penalty > 0.0f &&
        samp.repetition_penalty != 1.0f && !history.empty()) {
        constexpr size_t kRepWindow = 256u;
        const size_t n = std::min(history.size(), kRepWindow);
        const size_t beg = history.size() - n;
        int32_t rec[kRepWindow];
        size_t cnt = 0;
        const int32_t V_i = int32_t(logits.size());
        for (size_t i = 0; i < n; ++i) {
            const int32_t tok = history[beg + i];
            if (tok < 0 || tok >= V_i || tok >= kBosId) continue;
            if (rep_exempt && size_t(tok) < rep_exempt->size() && (*rep_exempt)[size_t(tok)]) continue;
            rec[cnt++] = tok;
        }
        if (cnt > 0) {
            std::sort(rec, rec + cnt);
            cnt = size_t(std::unique(rec, rec + cnt) - rec);
            for (size_t i = 0; i < cnt; ++i) {
                float& v = logits[size_t(rec[i])];
                v = (v < 0.0f) ? (v * samp.repetition_penalty) : (v / samp.repetition_penalty);
            }
        }
    }
    const int V = int(logits.size());
    if (samp.temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[size_t(i)] > best_v) {
                best_v = logits[size_t(i)];
                best = int32_t(i);
            }
        }
        return best;
    }

    const int keep_k = (samp.top_k > 0 && samp.top_k < V) ? samp.top_k : V;
    if (keep_k < V) {
        // Fast O(V) min-heap filter per chunk without 157K pair vector sort
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(size_t(keep_k) * 2u);
        auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };
        for (int i = 0; i < keep_k; ++i) {
            cand.emplace_back(logits[size_t(i)], int32_t(i));
        }
        std::make_heap(cand.begin(), cand.end(), cmp);
        float thresh = cand[0].first;
        for (int i = keep_k; i < V; ++i) {
            const float v = logits[size_t(i)];
            if (v > thresh) {
                std::pop_heap(cand.begin(), cand.end(), cmp);
                cand.back() = {v, int32_t(i)};
                std::push_heap(cand.begin(), cand.end(), cmp);
                thresh = cand[0].first;
            }
        }
        return sample_token_from_candidates(cand, keep_k, samp, rng);
    }

    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(size_t(V));
    for (int i = 0; i < V; ++i) cand.emplace_back(logits[size_t(i)], int32_t(i));
    return sample_token_from_candidates(cand, keep_k, samp, rng);
}

} // namespace

struct LsRuntime::RankResources {
    struct KdaLayerGpu {
        int h0 = 0, h1 = 0, h_local = 0, proj_local = 0;
        uint16_t* q_proj = nullptr;
        uint16_t* k_proj = nullptr;
        uint16_t* v_proj = nullptr;
        uint16_t* q_conv_w = nullptr;
        uint16_t* k_conv_w = nullptr;
        uint16_t* v_conv_w = nullptr;
        uint16_t* f_a_proj = nullptr;
        uint16_t* f_b_proj = nullptr;
        uint16_t* f_proj   = nullptr; // direct [proj_local, hidden] when no_kda_lora == true
        uint16_t* b_proj   = nullptr;
        uint16_t* g_a_proj = nullptr;
        uint16_t* g_b_proj = nullptr;
        uint16_t* g_proj   = nullptr; // direct [proj_local, hidden] when no_kda_lora == true
        bool      no_kda_lora = kKdaNoLora;
        float*    A_log    = nullptr;
        float*    dt_bias  = nullptr;
        int       dt_bias_per_head = 0;
        float*    o_norm_w = nullptr;
        int       o_norm_len = 128;
        uint16_t* o_proj   = nullptr; // [hidden, proj_local]

        // Recurrent persistent state on device
        float*    state_f32    = nullptr; // [h_local, 128, 128]
        uint16_t* conv_q_state = nullptr; // [proj_local, 4]
        uint16_t* conv_k_state = nullptr;
        uint16_t* conv_v_state = nullptr;
    };

    struct MlaLayerGpu {
        int h0 = 0, h1 = 0, h_local = 0;
        uint16_t* q_proj = nullptr;        // [h_local*192, hidden]
        uint16_t* kv_a_proj = nullptr;     // [576, hidden]
        uint16_t* kv_a_norm_w = nullptr;   // [512]
        uint16_t* w_uk_f16 = nullptr;      // [h_local, 512, 128]
        uint16_t* w_uv_f16 = nullptr;      // [h_local, 128, 512]
        uint16_t* g_proj = nullptr;        // [h_local, hidden]
        uint16_t* dense_proj = nullptr;    // [hidden, h_local*128]
        uint16_t* kv_cache_f16 = nullptr;  // [max_seq_len, 576]
    };

    struct LayerGpu {
        bool is_mla = false;
        bool is_moe = false;
        uint16_t* in_norm_w   = nullptr;
        uint16_t* post_norm_w = nullptr;
        KdaLayerGpu kda;
        MlaLayerGpu mla;

        // Dense MLP (layers 0..1)
        int dense_i0 = 0, dense_i1 = 0, dense_local = 0;
        uint16_t* dense_gate = nullptr;
        uint16_t* dense_up   = nullptr;
        uint16_t* dense_down = nullptr;

        // MoE (layers 2..41)
        uint16_t* gate_w_bf16 = nullptr; // [512, hidden]
        float*    gate_bias   = nullptr; // [512]
        int shared_i0 = 0, shared_i1 = 0, shared_local = 0;
        uint16_t* shared_gate = nullptr;
        uint16_t* shared_up   = nullptr;
        uint16_t* shared_down = nullptr;

        // Planar SoA WHT128-HLUT4 EP experts [e0..e1)
        int e0 = 0, e1 = 0, local_experts = 0;
        PackedBlockIndices64* w1_q      = nullptr;
        uint16_t*             w1_scales = nullptr;
        MatrixHlut4Header64*  w1_hdr    = nullptr;
        PackedBlockIndices64* w3_q      = nullptr;
        uint16_t*             w3_scales = nullptr;
        MatrixHlut4Header64*  w3_hdr    = nullptr;
        PackedBlockIndices64* w2_q      = nullptr;
        uint16_t*             w2_scales = nullptr;
        MatrixHlut4Header64*  w2_hdr    = nullptr;
        uint64_t              sign_seed_lo_in = 0;
        uint64_t              sign_seed_hi_in = 0;
        uint64_t              sign_seed_lo_inter = 0;
        uint64_t              sign_seed_hi_inter = 0;
    };

    int rank = 0;
    int device_id = -1;
    std::string pci_bus;
    hipStream_t stream = nullptr;
    rocblas_handle blas = nullptr;

    uint16_t* d_word_embed_bf16 = nullptr; // [vocab, hidden] (rank 0 or all ranks)
    float*    d_final_norm_w    = nullptr; // [hidden]
    int vocab_v0 = 0, vocab_v1 = 0, vocab_local = 0;
    uint16_t* d_lm_head_bf16    = nullptr; // [vocab_local, hidden]

    // Shared scratch buffers sized for max_prompt_chunk (e.g. 512 tokens/chunk)
    static constexpr int kMaxChunk = 512;
    int32_t*  d_tok_ids    = nullptr;
    uint16_t* d_x          = nullptr; // [M, hidden]
    uint16_t* d_norm       = nullptr; // [M, hidden]
    uint16_t* d_tmp_bf16_a = nullptr; // [M, 4096+]
    uint16_t* d_tmp_bf16_b = nullptr; // [M, 4096+]
    uint16_t* d_tmp_bf16_c = nullptr; // [M, 4096+]
    uint16_t* d_tmp_bf16_d = nullptr; // [M, 4096+]
    uint16_t* d_tmp_bf16_e = nullptr; // [M, 4096+]
    uint16_t* d_tmp_bf16_f = nullptr; // [M, 4096+]
    uint16_t* d_x_f16      = nullptr; // [M, max(hidden, moe_inter)]
    uint16_t* d_x_rot_f16  = nullptr; // [M, hidden]
    uint16_t* d_z_rot_f16  = nullptr; // [M*8, moe_inter]
    float*    d_tmp_f32_a  = nullptr; // [M, 4096+]
    float*    d_tmp_f32_b  = nullptr; // [M, 4096+]
    float*    d_tmp_f32_c  = nullptr; // [M, 4096+]
    float*    d_y_acc_f32  = nullptr; // [M, hidden]
    float*    d_y_slots    = nullptr; // [M*8, hidden]
    float*    d_logits_f32 = nullptr; // [vocab_local]

    static constexpr int kMaxTopKCands = 64;
    int      topk_blocks   = 0;
    float*   d_topk_vals   = nullptr; // [topk_blocks * kMaxTopKCands]
    int32_t* d_topk_idxs   = nullptr; // [topk_blocks * kMaxTopKCands]

    uint64_t* d_signs_hidden = nullptr; // [2560/64]
    uint64_t* d_signs_inter  = nullptr; // [768/64]

    int32_t*             d_topk_ids    = nullptr;
    float*               d_topk_wts    = nullptr;
    int16_t*             d_g2l         = nullptr;
    int32_t*             d_csr_counts  = nullptr;
    LsMoeWorkTile*       d_tiles       = nullptr;
    LsMoeRoutedPair*     d_pairs       = nullptr;
    ExpertDispatchGroup* d_groups      = nullptr;
    int32_t*             d_num_groups  = nullptr;
    float*               d_cos_f32     = nullptr; // [kMaxChunk, 32]
    float*               d_sin_f32     = nullptr; // [kMaxChunk, 32]

    std::vector<LayerGpu> layers;

    void release() {
        if (device_id >= 0) (void)hipSetDevice(device_id);
        auto hf = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        hf(d_word_embed_bf16); hf(d_final_norm_w); hf(d_lm_head_bf16);
        hf(d_tok_ids); hf(d_x); hf(d_norm);
        hf(d_tmp_bf16_a); hf(d_tmp_bf16_b); hf(d_tmp_bf16_c); hf(d_tmp_bf16_d);
        hf(d_tmp_bf16_e); hf(d_tmp_bf16_f);
        hf(d_x_f16); hf(d_x_rot_f16); hf(d_z_rot_f16);
        hf(d_tmp_f32_a); hf(d_tmp_f32_b); hf(d_tmp_f32_c);
        hf(d_y_acc_f32); hf(d_y_slots); hf(d_logits_f32);
        hf(d_topk_vals); hf(d_topk_idxs);
        hf(d_signs_hidden); hf(d_signs_inter);
        hf(d_topk_ids); hf(d_topk_wts); hf(d_g2l);
        hf(d_csr_counts); hf(d_tiles); hf(d_pairs);
        hf(d_groups); hf(d_num_groups);
        hf(d_cos_f32); hf(d_sin_f32);

        for (auto& L : layers) {
            hf(L.in_norm_w); hf(L.post_norm_w);
            hf(L.kda.q_proj); hf(L.kda.k_proj); hf(L.kda.v_proj);
            hf(L.kda.q_conv_w); hf(L.kda.k_conv_w); hf(L.kda.v_conv_w);
            hf(L.kda.f_a_proj); hf(L.kda.f_b_proj); hf(L.kda.f_proj); hf(L.kda.b_proj);
            hf(L.kda.g_a_proj); hf(L.kda.g_b_proj); hf(L.kda.g_proj);
            hf(L.kda.A_log); hf(L.kda.dt_bias); hf(L.kda.o_norm_w); hf(L.kda.o_proj);
            hf(L.kda.state_f32); hf(L.kda.conv_q_state); hf(L.kda.conv_k_state); hf(L.kda.conv_v_state);
            hf(L.mla.q_proj); hf(L.mla.kv_a_proj); hf(L.mla.kv_a_norm_w);
            hf(L.mla.w_uk_f16); hf(L.mla.w_uv_f16); hf(L.mla.g_proj); hf(L.mla.dense_proj);
            hf(L.mla.kv_cache_f16);
            hf(L.dense_gate); hf(L.dense_up); hf(L.dense_down);
            hf(L.gate_w_bf16); hf(L.gate_bias);
            hf(L.shared_gate); hf(L.shared_up); hf(L.shared_down);
            hf(L.w1_q); hf(L.w1_scales); hf(L.w1_hdr);
            hf(L.w3_q); hf(L.w3_scales); hf(L.w3_hdr);
            hf(L.w2_q); hf(L.w2_scales); hf(L.w2_hdr);
        }
        layers.clear();
        if (blas) { (void)rocblas_destroy_handle(blas); blas = nullptr; }
        if (stream) { (void)hipStreamDestroy(stream); stream = nullptr; }
    }
};

LsRuntime::LsRuntime() = default;

LsRuntime::~LsRuntime() {
    shutdown();
}

void LsRuntime::shutdown() {
    ready_.store(false, std::memory_order_release);
    stop_rank_workers();
    for (auto& r : ranks_) {
        if (r) r->release();
    }
    ranks_.clear();
    allreduce_.free_all();
    cached_tokens_.clear();
    cached_image_urls_.clear();
    cached_image_grids_.clear();
    cached_rope_cursor_ = 0;
    boundary_snap_ = HybridKvSnapshot{};
    boundary_image_urls_.clear();
    boundary_image_grids_.clear();
    {
        std::lock_guard<std::mutex> lk(metrics_mtx_);
        stats_.model_loaded = false;
        stats_.active_pci_buses.clear();
        stats_.tp_world = 0;
    }
}

void LsRuntime::compute_mrope_cos_sin_tables(const std::vector<int>& pos_t,
                                             const std::vector<int>& pos_h,
                                             const std::vector<int>& pos_w,
                                             std::vector<float>& out_cos,
                                             std::vector<float>& out_sin) {
    const int M = int(pos_t.size());
    constexpr int kHalf = kMlaQkRopeDim / 2; // 32 = (12 + 12) interleaved H/W + 8 T
    const int hw_sec = kMropeSection[1] + kMropeSection[2]; // 24
    const auto inv_freq = compute_mrope_inv_freq(kMlaQkRopeDim, kRopeTheta);
    out_cos.resize(size_t(M) * size_t(kHalf));
    out_sin.resize(size_t(M) * size_t(kHalf));

    for (int m = 0; m < M; ++m) {
        for (int col = 0; col < kHalf; ++col) {
            const float p = (col < hw_sec)
                ? float((col % 2 == 0) ? pos_h[m] : pos_w[m])
                : float(pos_t[m]);
            const float angle = p * inv_freq[size_t(col)];
            out_cos[size_t(m) * size_t(kHalf) + size_t(col)] = std::cos(angle);
            out_sin[size_t(m) * size_t(kHalf) + size_t(col)] = std::sin(angle);
        }
    }
}

bool LsRuntime::init_single_rank(int rank, const std::string& pci_bus,
                                 const SafeTensorsShards& sf, const SafeTensorsShards* pack_sf,
                                 std::string& err) {
    if (pci_bus == kForbiddenMi50PciBus) {
        err = "Refusing forbidden PCI bus " + pci_bus;
        return false;
    }
    int dev_id = -1;
    if (hipDeviceGetByPCIBusId(&dev_id, pci_bus.c_str()) != hipSuccess || dev_id < 0) {
        err = "hipDeviceGetByPCIBusId failed for " + pci_bus;
        return false;
    }
    if (hipSetDevice(dev_id) != hipSuccess) {
        err = "hipSetDevice failed for " + pci_bus;
        return false;
    }

    auto rr = std::make_unique<RankResources>();
    rr->rank = rank;
    rr->device_id = dev_id;
    rr->pci_bus = pci_bus;
    if (hipStreamCreate(&rr->stream) != hipSuccess || rocblas_create_handle(&rr->blas) != rocblas_status_success) {
        err = "Failed creating HIP stream / rocBLAS handle on " + pci_bus;
        rr->release();
        return false;
    }
    (void)rocblas_set_stream(rr->blas, rr->stream);

    // Load embedding + final norm + sharded LM head
    std::string emb_name = resolve_tensor_name(sf, {"model.word_embeddings.weight", "model.embed_tokens.weight"});
    if (emb_name.empty()) {
        err = "Missing embedding tensor (model.word_embeddings.weight / model.embed_tokens.weight)";
        rr->release();
        return false;
    }
    std::string norm_name = resolve_tensor_name(sf, {"model.norm.weight"});
    if (norm_name.empty()) {
        err = "Missing final norm tensor (model.norm.weight)";
        rr->release();
        return false;
    }
    std::string lm_name = resolve_tensor_name(sf, {"lm_head.weight", "model.lm_head.weight"});
    if (lm_name.empty()) {
        if (!model_cfg_.tie_word_embeddings) {
            err = "Missing lm_head.weight / model.lm_head.weight while tie_word_embeddings == false";
            rr->release();
            return false;
        }
        lm_name = emb_name;
    }

    std::vector<uint16_t> emb_host;
    if (!read_tensor_as_bf16(sf, emb_name, emb_host, true, err)) { rr->release(); return false; }
    if (!hip_alloc_upload(reinterpret_cast<void**>(&rr->d_word_embed_bf16), emb_host.data(), emb_host.size() * 2, err)) { rr->release(); return false; }

    std::vector<float> fn_host;
    if (!read_tensor_as_f32(sf, norm_name, fn_host, true, err)) { rr->release(); return false; }
    if (!hip_alloc_upload(reinterpret_cast<void**>(&rr->d_final_norm_w), fn_host.data(), fn_host.size() * 4, err)) { rr->release(); return false; }

    rr->vocab_v0 = (rank * kVocabSize) / tp_world_;
    rr->vocab_v1 = ((rank + 1) * kVocabSize) / tp_world_;
    rr->vocab_local = rr->vocab_v1 - rr->vocab_v0;
    std::vector<uint16_t> lm_full;
    if (!read_tensor_as_bf16(sf, lm_name, lm_full, true, err)) { rr->release(); return false; }
    size_t lm_off = size_t(rr->vocab_v0) * size_t(kHiddenSize);
    size_t lm_cnt = size_t(rr->vocab_local) * size_t(kHiddenSize);
    if (!hip_alloc_upload(reinterpret_cast<void**>(&rr->d_lm_head_bf16), lm_full.data() + lm_off, lm_cnt * 2, err)) { rr->release(); return false; }

    // Scratch buffers
    const int MC = RankResources::kMaxChunk;
    const size_t tmp_elems = size_t(MC) * size_t(std::max(kDenseInterSize, kKdaProjDim * 2));
    bool ok = true;
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_tok_ids), nullptr, size_t(MC) * sizeof(int32_t), err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_x), nullptr, size_t(MC) * size_t(kHiddenSize) * 2, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_norm), nullptr, size_t(MC) * size_t(kHiddenSize) * 2, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_tmp_bf16_a), nullptr, tmp_elems * 2, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_tmp_bf16_b), nullptr, tmp_elems * 2, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_tmp_bf16_c), nullptr, tmp_elems * 2, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_tmp_bf16_d), nullptr, tmp_elems * 2, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_tmp_bf16_e), nullptr, tmp_elems * 2, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_tmp_bf16_f), nullptr, tmp_elems * 2, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_x_f16), nullptr, size_t(MC) * size_t(kHiddenSize) * 2, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_x_rot_f16), nullptr, size_t(MC) * size_t(kHiddenSize) * 2, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_z_rot_f16), nullptr, size_t(MC) * size_t(kNumExpertsPerTok) * size_t(kMoeInterSize) * 2, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_tmp_f32_a), nullptr, tmp_elems * 4, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_tmp_f32_b), nullptr, tmp_elems * 4, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_tmp_f32_c), nullptr, tmp_elems * 4, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_y_acc_f32), nullptr, size_t(MC) * size_t(kHiddenSize) * 4, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_y_slots), nullptr, size_t(MC) * size_t(kNumExpertsPerTok) * size_t(kHiddenSize) * 4, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_logits_f32), nullptr, size_t(rr->vocab_local) * 4, err);
    rr->topk_blocks = std::max(1, (rr->vocab_local + 1023) / 1024);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_topk_vals), nullptr, size_t(rr->topk_blocks) * size_t(RankResources::kMaxTopKCands) * sizeof(float), err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_topk_idxs), nullptr, size_t(rr->topk_blocks) * size_t(RankResources::kMaxTopKCands) * sizeof(int32_t), err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_topk_ids), nullptr, size_t(MC) * size_t(kNumExpertsPerTok) * 4, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_topk_wts), nullptr, size_t(MC) * size_t(kNumExpertsPerTok) * 4, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_csr_counts), nullptr, 4 * sizeof(int32_t), err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_tiles), nullptr, size_t(MC * kNumExpertsPerTok) * sizeof(LsMoeWorkTile), err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_pairs), nullptr, size_t(MC * kNumExpertsPerTok) * sizeof(LsMoeRoutedPair), err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_groups), nullptr, size_t(MC * kNumExpertsPerTok) * sizeof(ExpertDispatchGroup), err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_num_groups), nullptr, 4 * sizeof(int32_t), err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_cos_f32), nullptr, size_t(MC) * 32 * 4, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_sin_f32), nullptr, size_t(MC) * 32 * 4, err);

    const std::vector<uint64_t> signs_hid = make_wht_signs(kHiddenSize, kWhtSeedIn);
    const std::vector<uint64_t> signs_int = make_wht_signs(kMoeInterSize, kWhtSeedInter);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_signs_hidden), signs_hid.data(), signs_hid.size() * 8, err);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_signs_inter), signs_int.data(), signs_int.size() * 8, err);

    const int e0 = (rank * kNumExperts) / tp_world_;
    const int e1 = ((rank + 1) * kNumExperts) / tp_world_;
    std::vector<int16_t> g2l(kNumExperts, int16_t(-1));
    for (int e = e0; e < e1; ++e) g2l[size_t(e)] = int16_t(e - e0);
    ok = ok && hip_alloc_upload(reinterpret_cast<void**>(&rr->d_g2l), g2l.data(), g2l.size() * sizeof(int16_t), err);
    if (!ok) { rr->release(); return false; }

    const SafeTensorsShards* soa_src = pack_sf ? pack_sf : &sf;

    rr->layers.resize(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
        auto& L = rr->layers[size_t(l)];
        L.is_mla = is_mla_layer(l);
        L.is_moe = is_moe_layer(l);
        const std::string lp = "model.layers." + std::to_string(l) + ".";

        std::vector<uint16_t> v_bf16;
        if (!read_tensor_as_bf16(sf, lp + "input_layernorm.weight", v_bf16, true, err) ||
            !hip_alloc_upload(reinterpret_cast<void**>(&L.in_norm_w), v_bf16.data(), v_bf16.size() * 2, err) ||
            !read_tensor_as_bf16(sf, lp + "post_attention_layernorm.weight", v_bf16, true, err) ||
            !hip_alloc_upload(reinterpret_cast<void**>(&L.post_norm_w), v_bf16.data(), v_bf16.size() * 2, err)) {
            rr->release();
            return false;
        }

        if (!L.is_mla) {
            auto& K = L.kda;
            K.h0 = (rank * kKdaHeads) / tp_world_;
            K.h1 = ((rank + 1) * kKdaHeads) / tp_world_;
            K.h_local = K.h1 - K.h0;
            K.proj_local = K.h_local * kKdaHeadDim;
            const int d0 = K.h0 * kKdaHeadDim;
            const std::string ap = sf.has(lp + "attention.q_proj.weight") ? (lp + "attention.") : (lp + "self_attn.");

            auto load_row_slice_bf16 = [&](const std::string& tname, int r0, int r_cnt, int cols, uint16_t*& dst) -> bool {
                std::vector<uint16_t> full;
                if (!read_tensor_as_bf16(sf, tname, full, true, err)) return false;
                return hip_alloc_upload(reinterpret_cast<void**>(&dst), full.data() + size_t(r0) * size_t(cols),
                                        size_t(r_cnt) * size_t(cols) * 2, err);
            };
            auto load_col_slice_bf16 = [&](const std::string& tname, int out_rows, int full_cols, int c0, int c_cnt, uint16_t*& dst) -> bool {
                std::vector<uint16_t> full, slice(size_t(out_rows) * size_t(c_cnt));
                if (!read_tensor_as_bf16(sf, tname, full, true, err)) return false;
                for (int r = 0; r < out_rows; ++r) {
                    std::memcpy(&slice[size_t(r) * size_t(c_cnt)], &full[size_t(r) * size_t(full_cols) + size_t(c0)], size_t(c_cnt) * 2);
                }
                return hip_alloc_upload(reinterpret_cast<void**>(&dst), slice.data(), slice.size() * 2, err);
            };

            K.no_kda_lora = model_cfg_.no_kda_lora;
            if (!model_cfg_.has_config_json && !sf.has(ap + "f_proj.weight") && sf.has(ap + "f_a_proj.weight")) {
                K.no_kda_lora = false;
            }
            ok = load_row_slice_bf16(ap + "q_proj.weight", d0, K.proj_local, kHiddenSize, K.q_proj) &&
                 load_row_slice_bf16(ap + "k_proj.weight", d0, K.proj_local, kHiddenSize, K.k_proj) &&
                 load_row_slice_bf16(ap + "v_proj.weight", d0, K.proj_local, kHiddenSize, K.v_proj) &&
                 load_row_slice_bf16(ap + "q_conv1d.weight", d0, K.proj_local, kKdaConvKernel, K.q_conv_w) &&
                 load_row_slice_bf16(ap + "k_conv1d.weight", d0, K.proj_local, kKdaConvKernel, K.k_conv_w) &&
                 load_row_slice_bf16(ap + "v_conv1d.weight", d0, K.proj_local, kKdaConvKernel, K.v_conv_w) &&
                 load_row_slice_bf16(ap + "b_proj.weight", K.h0, K.h_local, kHiddenSize, K.b_proj) &&
                 load_col_slice_bf16(ap + "o_proj.weight", kHiddenSize, kKdaProjDim, d0, K.proj_local, K.o_proj);
            if (ok) {
                if (K.no_kda_lora) {
                    ok = load_row_slice_bf16(ap + "f_proj.weight", d0, K.proj_local, kHiddenSize, K.f_proj) &&
                         load_row_slice_bf16(ap + "g_proj.weight", d0, K.proj_local, kHiddenSize, K.g_proj);
                } else {
                    ok = load_row_slice_bf16(ap + "f_a_proj.weight", 0, kKdaHeadDim, kHiddenSize, K.f_a_proj) &&
                         load_row_slice_bf16(ap + "f_b_proj.weight", d0, K.proj_local, kKdaHeadDim, K.f_b_proj) &&
                         load_row_slice_bf16(ap + "g_a_proj.weight", 0, kKdaHeadDim, kHiddenSize, K.g_a_proj) &&
                         load_row_slice_bf16(ap + "g_b_proj.weight", d0, K.proj_local, kKdaHeadDim, K.g_b_proj);
                }
            }
            if (!ok) { rr->release(); return false; }

            std::vector<float> fvec;
            if (!read_tensor_as_f32(sf, ap + "A_log", fvec, true, err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&K.A_log), fvec.data() + K.h0, size_t(K.h_local) * 4, err)) {
                rr->release(); return false;
            }
            if (read_tensor_as_f32(sf, ap + "dt_bias", fvec, false, err) && !fvec.empty()) {
                K.dt_bias_per_head = (int(fvec.size()) == kKdaHeads) ? 1 : 0;
                const size_t off = K.dt_bias_per_head ? size_t(K.h0) : size_t(d0);
                const size_t cnt = K.dt_bias_per_head ? size_t(K.h_local) : size_t(K.proj_local);
                if (!hip_alloc_upload(reinterpret_cast<void**>(&K.dt_bias), fvec.data() + off, cnt * 4, err)) { rr->release(); return false; }
            }
            if (!read_tensor_as_f32(sf, ap + "o_norm.weight", fvec, true, err)) { rr->release(); return false; }
            K.o_norm_len = (int(fvec.size()) == kKdaHeadDim) ? kKdaHeadDim : K.proj_local;
            const size_t nw_off = (int(fvec.size()) == kKdaHeadDim) ? 0 : size_t(d0);
            if (!hip_alloc_upload(reinterpret_cast<void**>(&K.o_norm_w), fvec.data() + nw_off, size_t(K.o_norm_len) * 4, err)) {
                rr->release(); return false;
            }
            ok = hip_alloc_upload(reinterpret_cast<void**>(&K.state_f32), nullptr, size_t(K.h_local) * size_t(kKdaHeadDim) * size_t(kKdaHeadDim) * 4, err) &&
                 hip_alloc_upload(reinterpret_cast<void**>(&K.conv_q_state), nullptr, size_t(K.proj_local) * kKdaConvKernel * 2, err) &&
                 hip_alloc_upload(reinterpret_cast<void**>(&K.conv_k_state), nullptr, size_t(K.proj_local) * kKdaConvKernel * 2, err) &&
                 hip_alloc_upload(reinterpret_cast<void**>(&K.conv_v_state), nullptr, size_t(K.proj_local) * kKdaConvKernel * 2, err);
            if (!ok) { rr->release(); return false; }
        } else {
            auto& M = L.mla;
            M.h0 = (rank * kMlaHeads) / tp_world_;
            M.h1 = ((rank + 1) * kMlaHeads) / tp_world_;
            M.h_local = M.h1 - M.h0;
            const std::string ap = sf.has(lp + "attention.q_proj.weight") ? (lp + "attention.") : (lp + "self_attn.");
            std::vector<uint16_t> full;

            if (!read_tensor_as_bf16(sf, ap + "q_proj.weight", full, true, err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&M.q_proj),
                                  full.data() + size_t(M.h0 * kMlaQkHeadDim) * size_t(kHiddenSize),
                                  size_t(M.h_local * kMlaQkHeadDim) * size_t(kHiddenSize) * 2, err)) {
                rr->release(); return false;
            }
            if (!read_tensor_as_bf16(sf, ap + "kv_a_proj_with_mqa.weight", full, true, err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&M.kv_a_proj), full.data(), full.size() * 2, err)) {
                rr->release(); return false;
            }
            if (!read_tensor_as_bf16(sf, ap + "kv_a_layernorm.weight", full, true, err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&M.kv_a_norm_w), full.data(), full.size() * 2, err)) {
                rr->release(); return false;
            }
            if (!read_tensor_as_bf16(sf, ap + "g_proj.weight", full, true, err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&M.g_proj),
                                  full.data() + size_t(M.h0) * size_t(kHiddenSize),
                                  size_t(M.h_local) * size_t(kHiddenSize) * 2, err)) {
                rr->release(); return false;
            }

            // Split kv_b_proj [kMlaHeads*(nope+v), 512] into W_UK [h_local, 512, 128] and W_UV [h_local, 128, 512] FP16
            if (!read_tensor_as_bf16(sf, ap + "kv_b_proj.weight", full, true, err)) { rr->release(); return false; }
            std::vector<uint16_t> w_uk(size_t(M.h_local) * kMlaKvLoraRank * kMlaQkNopeDim);
            std::vector<uint16_t> w_uv(size_t(M.h_local) * kMlaVHeadDim * kMlaKvLoraRank);
            for (int hl = 0; hl < M.h_local; ++hl) {
                int hg = M.h0 + hl;
                size_t row0 = size_t(hg) * size_t(kMlaQkNopeDim + kMlaVHeadDim);
                // W_UK[hl, c, d] = kv_b[row0 + d, c]
                for (int d = 0; d < kMlaQkNopeDim; ++d) {
                    for (int c = 0; c < kMlaKvLoraRank; ++c) {
                        float val = rt_bf16_to_f32(full[(row0 + size_t(d)) * kMlaKvLoraRank + size_t(c)]);
                        w_uk[(size_t(hl) * kMlaKvLoraRank + size_t(c)) * kMlaQkNopeDim + size_t(d)] = rt_f32_to_f16(val);
                    }
                }
                // W_UV[hl, d, c] = kv_b[row0 + nope + d, c]
                for (int d = 0; d < kMlaVHeadDim; ++d) {
                    for (int c = 0; c < kMlaKvLoraRank; ++c) {
                        float val = rt_bf16_to_f32(full[(row0 + kMlaQkNopeDim + size_t(d)) * kMlaKvLoraRank + size_t(c)]);
                        w_uv[(size_t(hl) * kMlaVHeadDim + size_t(d)) * kMlaKvLoraRank + size_t(c)] = rt_f32_to_f16(val);
                    }
                }
            }
            if (!hip_alloc_upload(reinterpret_cast<void**>(&M.w_uk_f16), w_uk.data(), w_uk.size() * 2, err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&M.w_uv_f16), w_uv.data(), w_uv.size() * 2, err)) {
                rr->release(); return false;
            }

            std::string dn_name = resolve_tensor_name(sf, {ap + "dense.weight", ap + "o_proj.weight"});
            if (!read_tensor_as_bf16(sf, dn_name, full, true, err)) { rr->release(); return false; }
            const int full_v = kMlaHeads * kMlaVHeadDim;
            const int loc_v = M.h_local * kMlaVHeadDim;
            const int c0 = M.h0 * kMlaVHeadDim;
            std::vector<uint16_t> dense_slice(size_t(kHiddenSize) * size_t(loc_v));
            for (int r = 0; r < kHiddenSize; ++r) {
                std::memcpy(&dense_slice[size_t(r) * size_t(loc_v)], &full[size_t(r) * size_t(full_v) + size_t(c0)], size_t(loc_v) * 2);
            }
            if (!hip_alloc_upload(reinterpret_cast<void**>(&M.dense_proj), dense_slice.data(), dense_slice.size() * 2, err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&M.kv_cache_f16), nullptr,
                                  size_t(opt_.max_seq_len) * size_t(kMlaKvLatentDim) * 2, err)) {
                rr->release(); return false;
            }
        }

        // MLP / MoE weights
        if (!L.is_moe) {
            L.dense_i0 = (rank * kDenseInterSize) / tp_world_;
            L.dense_i1 = ((rank + 1) * kDenseInterSize) / tp_world_;
            L.dense_local = L.dense_i1 - L.dense_i0;
            std::vector<uint16_t> full;
            if (!read_tensor_as_bf16(sf, lp + "mlp.gate_proj.weight", full, true, err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&L.dense_gate), full.data() + size_t(L.dense_i0) * kHiddenSize, size_t(L.dense_local) * kHiddenSize * 2, err) ||
                !read_tensor_as_bf16(sf, lp + "mlp.up_proj.weight", full, true, err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&L.dense_up), full.data() + size_t(L.dense_i0) * kHiddenSize, size_t(L.dense_local) * kHiddenSize * 2, err) ||
                !read_tensor_as_bf16(sf, lp + "mlp.down_proj.weight", full, true, err)) {
                rr->release(); return false;
            }
            std::vector<uint16_t> down_slice(size_t(kHiddenSize) * size_t(L.dense_local));
            for (int r = 0; r < kHiddenSize; ++r) {
                std::memcpy(&down_slice[size_t(r) * size_t(L.dense_local)], &full[size_t(r) * kDenseInterSize + size_t(L.dense_i0)], size_t(L.dense_local) * 2);
            }
            if (!hip_alloc_upload(reinterpret_cast<void**>(&L.dense_down), down_slice.data(), down_slice.size() * 2, err)) {
                rr->release(); return false;
            }
        } else {
            L.e0 = e0;
            L.e1 = e1;
            L.local_experts = e1 - e0;
            std::vector<uint16_t> full;
            std::vector<float> bias;
            if (!read_tensor_as_bf16(sf, lp + "mlp.gate.weight", full, true, err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&L.gate_w_bf16), full.data(), full.size() * 2, err)) {
                rr->release(); return false;
            }
            std::string bname = resolve_tensor_name(sf, {lp + "mlp.gate.expert_bias", lp + "mlp.gate.e_score_correction_bias"});
            if (!bname.empty()) {
                if (!read_tensor_as_f32(sf, bname, bias, true, err) ||
                    !hip_alloc_upload(reinterpret_cast<void**>(&L.gate_bias), bias.data(), bias.size() * 4, err)) {
                    rr->release(); return false;
                }
            }

            L.shared_i0 = (rank * kSharedInterSize) / tp_world_;
            L.shared_i1 = ((rank + 1) * kSharedInterSize) / tp_world_;
            L.shared_local = L.shared_i1 - L.shared_i0;
            if (!read_tensor_as_bf16(sf, lp + "mlp.shared_experts.gate_proj.weight", full, true, err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&L.shared_gate), full.data() + size_t(L.shared_i0) * kHiddenSize, size_t(L.shared_local) * kHiddenSize * 2, err) ||
                !read_tensor_as_bf16(sf, lp + "mlp.shared_experts.up_proj.weight", full, true, err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&L.shared_up), full.data() + size_t(L.shared_i0) * kHiddenSize, size_t(L.shared_local) * kHiddenSize * 2, err) ||
                !read_tensor_as_bf16(sf, lp + "mlp.shared_experts.down_proj.weight", full, true, err)) {
                rr->release(); return false;
            }
            std::vector<uint16_t> sh_down(size_t(kHiddenSize) * size_t(L.shared_local));
            for (int r = 0; r < kHiddenSize; ++r) {
                std::memcpy(&sh_down[size_t(r) * size_t(L.shared_local)], &full[size_t(r) * kSharedInterSize + size_t(L.shared_i0)], size_t(L.shared_local) * 2);
            }
            if (!hip_alloc_upload(reinterpret_cast<void**>(&L.shared_down), sh_down.data(), sh_down.size() * 2, err)) {
                rr->release(); return false;
            }

            // Routed experts Planar SoA WHT128-HLUT4: load stacked .safetensors if present, else quantize BF16 shards
            const size_t le_cnt = size_t(L.local_experts);
            const size_t nblk_gu = size_t(kBlocksGate);
            const size_t nblk_dn = size_t(kBlocksDown);
            std::vector<PackedBlockIndices64> w1_q_host(le_cnt * nblk_gu), w3_q_host(le_cnt * nblk_gu), w2_q_host(le_cnt * nblk_dn);
            std::vector<uint16_t> w1_s_host(le_cnt * nblk_gu), w3_s_host(le_cnt * nblk_gu), w2_s_host(le_cnt * nblk_dn);
            std::vector<MatrixHlut4Header64> w1_h_host(le_cnt), w3_h_host(le_cnt), w2_h_host(le_cnt);

            const std::string ep_stack = lp + "mlp.experts.";
            const bool have_soa_pack = soa_src != nullptr &&
                                       soa_src->has(ep_stack + "gate_proj.q_idx64") &&
                                       soa_src->has(ep_stack + "gate_proj.scale_f16") &&
                                       soa_src->has(ep_stack + "gate_proj.cb_meta64") &&
                                       soa_src->has(ep_stack + "up_proj.q_idx64") &&
                                       soa_src->has(ep_stack + "down_proj.q_idx64");

            if (have_soa_pack) {
                const auto* gq_all = reinterpret_cast<const PackedBlockIndices64*>(soa_src->at(ep_stack + "gate_proj.q_idx64").as_u32());
                const auto* gs_all = soa_src->at(ep_stack + "gate_proj.scale_f16").as_f16();
                const auto* gh_all = reinterpret_cast<const MatrixHlut4Header64*>(soa_src->at(ep_stack + "gate_proj.cb_meta64").as_u8());

                const auto* uq_all = reinterpret_cast<const PackedBlockIndices64*>(soa_src->at(ep_stack + "up_proj.q_idx64").as_u32());
                const auto* us_all = soa_src->at(ep_stack + "up_proj.scale_f16").as_f16();
                const auto* uh_all = reinterpret_cast<const MatrixHlut4Header64*>(soa_src->at(ep_stack + "up_proj.cb_meta64").as_u8());

                const auto* dq_all = reinterpret_cast<const PackedBlockIndices64*>(soa_src->at(ep_stack + "down_proj.q_idx64").as_u32());
                const auto* ds_all = soa_src->at(ep_stack + "down_proj.scale_f16").as_f16();
                const auto* dh_all = reinterpret_cast<const MatrixHlut4Header64*>(soa_src->at(ep_stack + "down_proj.cb_meta64").as_u8());

                std::memcpy(w1_q_host.data(), gq_all + size_t(e0) * nblk_gu, le_cnt * nblk_gu * sizeof(PackedBlockIndices64));
                std::memcpy(w1_s_host.data(), gs_all + size_t(e0) * nblk_gu, le_cnt * nblk_gu * sizeof(uint16_t));
                std::memcpy(w1_h_host.data(), gh_all + size_t(e0), le_cnt * sizeof(MatrixHlut4Header64));

                std::memcpy(w3_q_host.data(), uq_all + size_t(e0) * nblk_gu, le_cnt * nblk_gu * sizeof(PackedBlockIndices64));
                std::memcpy(w3_s_host.data(), us_all + size_t(e0) * nblk_gu, le_cnt * nblk_gu * sizeof(uint16_t));
                std::memcpy(w3_h_host.data(), uh_all + size_t(e0), le_cnt * sizeof(MatrixHlut4Header64));

                std::memcpy(w2_q_host.data(), dq_all + size_t(e0) * nblk_dn, le_cnt * nblk_dn * sizeof(PackedBlockIndices64));
                std::memcpy(w2_s_host.data(), ds_all + size_t(e0) * nblk_dn, le_cnt * nblk_dn * sizeof(uint16_t));
                std::memcpy(w2_h_host.data(), dh_all + size_t(e0), le_cnt * sizeof(MatrixHlut4Header64));
            } else {
                uint64_t slo_in = 0, shi_in = 0, slo_it = 0, shi_it = 0;
                layer_wht_seed_pair(l, false, slo_in, shi_in);
                layer_wht_seed_pair(l, true, slo_it, shi_it);
                for (int le = 0; le < L.local_experts; ++le) {
                    const int ge = e0 + le;
                    const std::string ep = ep_stack + std::to_string(ge) + ".";
                    std::vector<float> w1f, w3f, w2f;
                    if (!read_tensor_as_f32(sf, ep + "gate_proj.weight", w1f, true, err) ||
                        !read_tensor_as_f32(sf, ep + "up_proj.weight",   w3f, true, err) ||
                        !read_tensor_as_f32(sf, ep + "down_proj.weight", w2f, true, err)) {
                        rr->release(); return false;
                    }
                    auto q1 = quantize_matrix_wht128_hlut4_soa(w1f.data(), kMoeInterSize, kHiddenSize, slo_in, shi_in);
                    auto q3 = quantize_matrix_wht128_hlut4_soa(w3f.data(), kMoeInterSize, kHiddenSize, slo_in, shi_in);
                    auto q2 = quantize_matrix_wht128_hlut4_soa(w2f.data(), kHiddenSize, kMoeInterSize, slo_it, shi_it);
                    std::memcpy(&w1_q_host[size_t(le) * nblk_gu], q1.q_idx64.data(), nblk_gu * sizeof(PackedBlockIndices64));
                    std::memcpy(&w1_s_host[size_t(le) * nblk_gu], q1.scale_f16.data(), nblk_gu * sizeof(uint16_t));
                    w1_h_host[size_t(le)] = q1.header;
                    std::memcpy(&w3_q_host[size_t(le) * nblk_gu], q3.q_idx64.data(), nblk_gu * sizeof(PackedBlockIndices64));
                    std::memcpy(&w3_s_host[size_t(le) * nblk_gu], q3.scale_f16.data(), nblk_gu * sizeof(uint16_t));
                    w3_h_host[size_t(le)] = q3.header;
                    std::memcpy(&w2_q_host[size_t(le) * nblk_dn], q2.q_idx64.data(), nblk_dn * sizeof(PackedBlockIndices64));
                    std::memcpy(&w2_s_host[size_t(le) * nblk_dn], q2.scale_f16.data(), nblk_dn * sizeof(uint16_t));
                    w2_h_host[size_t(le)] = q2.header;
                }
            }

            if (le_cnt > 0) {
                L.sign_seed_lo_in = w1_h_host[0].sign_seed_lo;
                L.sign_seed_hi_in = w1_h_host[0].sign_seed_hi;
                L.sign_seed_lo_inter = w2_h_host[0].sign_seed_lo;
                L.sign_seed_hi_inter = w2_h_host[0].sign_seed_hi;
            }

            if (!hip_alloc_upload(reinterpret_cast<void**>(&L.w1_q),      w1_q_host.data(), w1_q_host.size() * sizeof(PackedBlockIndices64), err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&L.w1_scales), w1_s_host.data(), w1_s_host.size() * sizeof(uint16_t), err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&L.w1_hdr),    w1_h_host.data(), w1_h_host.size() * sizeof(MatrixHlut4Header64), err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&L.w3_q),      w3_q_host.data(), w3_q_host.size() * sizeof(PackedBlockIndices64), err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&L.w3_scales), w3_s_host.data(), w3_s_host.size() * sizeof(uint16_t), err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&L.w3_hdr),    w3_h_host.data(), w3_h_host.size() * sizeof(MatrixHlut4Header64), err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&L.w2_q),      w2_q_host.data(), w2_q_host.size() * sizeof(PackedBlockIndices64), err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&L.w2_scales), w2_s_host.data(), w2_s_host.size() * sizeof(uint16_t), err) ||
                !hip_alloc_upload(reinterpret_cast<void**>(&L.w2_hdr),    w2_h_host.data(), w2_h_host.size() * sizeof(MatrixHlut4Header64), err)) {
                rr->release(); return false;
            }
        }
    }

    ranks_[size_t(rank)] = std::move(rr);
    return true;
}

bool LsRuntime::init(const LsRuntimeOptions& opt, std::string& err) {
    shutdown();
    opt_ = opt;

    if (!LsModelConfig::load_from_dir(opt_.model_dir, model_cfg_, err)) {
        return false;
    }

    // 1. Load tokenizer + model weights metadata on host
    const std::string tok_json = opt_.model_dir + "/tokenizer.json";
    const std::string tok_cfg  = opt_.model_dir + "/tokenizer_config.json";
    try {
        tokenizer_.load(tok_json, tok_cfg);
    } catch (const std::exception& ex) {
        err = std::string("Failed loading tokenizer from ") + tok_json + ": " + ex.what();
        return false;
    } catch (...) {
        err = std::string("Failed loading tokenizer from ") + tok_json + ": unknown error";
        return false;
    }
    if (!tokenizer_.loaded()) {
        err = "Failed loading tokenizer from " + tok_json;
        return false;
    }

    SafeTensorsShards sf;
    try {
        sf.open_dir(opt_.model_dir);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    std::string vit_err;
    if (!vit_.load_from_safetensors(opt_.model_dir, vit_err)) {
        // Vision tower may be absent in text-only unit tests, record softly if not found
        vit_err.clear();
    }

    kv_mgr_.configure(opt_.kvblk_shm_dir, opt_.kvblk_nvme_dir);

    // 2. Determine target MI50 PCI buses (strictly skipping forbidden 0000:05:00.0)
    int want_tp = (opt_.mode == "tp3") ? 3 : 4;
    active_buses_.clear();
    for (const auto& bus : opt_.pci_buses) {
        if (bus == kForbiddenMi50PciBus) continue;
        active_buses_.push_back(bus);
        if (int(active_buses_.size()) >= want_tp) break;
    }
    if (active_buses_.empty()) {
        err = "No valid MI50 PCI buses configured";
        return false;
    }
    tp_world_ = int(active_buses_.size());
    if (!allreduce_.allocate(tp_world_, RankResources::kMaxChunk * kHiddenSize)) {
        err = "Failed allocating HostRingAllReduceSlot";
        return false;
    }

    ranks_.resize(size_t(tp_world_));
    SafeTensorsShards pack_sf;
    const SafeTensorsShards* pack_ptr = nullptr;
    if (!opt_.packed_dir.empty()) {
        std::error_code ec;
        if (!std::filesystem::exists(opt_.packed_dir, ec) || !std::filesystem::is_directory(opt_.packed_dir, ec)) {
            err = std::string("Invalid --packed-dir (not an existing directory): ") + opt_.packed_dir;
            shutdown();
            return false;
        }
        try {
            pack_sf.open_dir(opt_.packed_dir);
            pack_ptr = &pack_sf;
        } catch (const std::exception& e) {
            err = std::string("Failed opening packed_dir ") + opt_.packed_dir + ": " + e.what();
            shutdown();
            return false;
        }
    }

    std::vector<std::string> rank_errs(static_cast<size_t>(tp_world_));
    std::vector<bool> rank_ok(size_t(tp_world_), false);
    std::vector<std::thread> threads;
    for (int r = 0; r < tp_world_; ++r) {
        threads.emplace_back([&, r]() {
            rank_ok[size_t(r)] = init_single_rank(r, active_buses_[size_t(r)], sf, pack_ptr, rank_errs[size_t(r)]);
        });
    }
    for (auto& th : threads) th.join();
    for (int r = 0; r < tp_world_; ++r) {
        if (!rank_ok[size_t(r)]) {
            err = "Rank " + std::to_string(r) + " (" + active_buses_[size_t(r)] + "): " + rank_errs[size_t(r)];
            shutdown();
            return false;
        }
    }

    start_rank_workers();
    ready_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(metrics_mtx_);
        stats_.model_loaded = true;
        stats_.tp_world = tp_world_;
        stats_.active_pci_buses = active_buses_;
    }
    return true;
}

void LsRuntime::start_rank_workers() {
    stop_rank_workers();
    full_logits_.assign(kVocabSize, 0.0f);
    rank_topk_vals_.resize(size_t(tp_world_));
    rank_topk_idxs_.resize(size_t(tp_world_));
    for (int r = 0; r < tp_world_; ++r) {
        const size_t cap = size_t(ranks_[size_t(r)]->topk_blocks) * size_t(RankResources::kMaxTopKCands);
        rank_topk_vals_[size_t(r)].assign(cap, 0.0f);
        rank_topk_idxs_[size_t(r)].assign(cap, -1);
    }

    workers_stop_ = false;
    work_epoch_ = 0;
    workers_pending_ = 0;
    rank_threads_.reserve(size_t(tp_world_));
    for (int r = 0; r < tp_world_; ++r) {
        rank_threads_.emplace_back([this, r]() {
            const auto& R = *ranks_[size_t(r)];
            (void)hipSetDevice(R.device_id);
            uint64_t seen_epoch = 0;
            for (;;) {
                std::unique_lock<std::mutex> lk(worker_mtx_);
                worker_cv_.wait(lk, [&]() { return workers_stop_ || work_epoch_ != seen_epoch; });
                if (workers_stop_) break;
                seen_epoch = work_epoch_;
                const auto* toks = step_tokens_;
                const auto* imgs = step_img_embeds_;
                const auto* imgp = step_img_pos_;
                const int sp = step_start_pos_;
                const StepSampleMode smode = step_sample_mode_;
                const int sk = step_top_k_;
                lk.unlock();

                forward_rank_tokens(r, *toks, step_cos_, step_sin_, *imgs, *imgp, sp);
                if (smode == StepSampleMode::GpuTopK) {
                    launch_topk_blocks_f32(R.d_logits_f32, R.d_topk_vals, R.d_topk_idxs,
                                           R.vocab_local, sk, R.topk_blocks, R.stream);
                    const size_t cnt = size_t(R.topk_blocks) * size_t(sk);
                    (void)hipMemcpyAsync(rank_topk_vals_[size_t(r)].data(), R.d_topk_vals,
                                         cnt * sizeof(float), hipMemcpyDeviceToHost, R.stream);
                    (void)hipMemcpyAsync(rank_topk_idxs_[size_t(r)].data(), R.d_topk_idxs,
                                         cnt * sizeof(int32_t), hipMemcpyDeviceToHost, R.stream);
                } else {
                    (void)hipMemcpyAsync(full_logits_.data() + size_t(R.vocab_v0), R.d_logits_f32,
                                         size_t(R.vocab_local) * sizeof(float), hipMemcpyDeviceToHost, R.stream);
                }
                (void)hipStreamSynchronize(R.stream);

                lk.lock();
                if (--workers_pending_ == 0) {
                    worker_done_cv_.notify_one();
                }
            }
        });
    }
}

void LsRuntime::stop_rank_workers() {
    if (!rank_threads_.empty()) {
        {
            std::lock_guard<std::mutex> lk(worker_mtx_);
            workers_stop_ = true;
        }
        worker_cv_.notify_all();
        for (auto& th : rank_threads_) {
            if (th.joinable()) th.join();
        }
        rank_threads_.clear();
    }
    workers_stop_ = false;
    workers_pending_ = 0;
}

void LsRuntime::forward_rank_tokens(int rank,
                                    const std::vector<int32_t>& tokens,
                                    const std::vector<float>& rope_cos,
                                    const std::vector<float>& rope_sin,
                                    const std::vector<uint16_t>& image_embeds_bf16,
                                    const std::vector<int>& image_token_positions,
                                    int start_pos) {
    auto& R = *ranks_[size_t(rank)];
    const int M = int(tokens.size());
    const int H = kHiddenSize;

    (void)hipMemcpyAsync(R.d_tok_ids, tokens.data(), size_t(M) * sizeof(int32_t), hipMemcpyHostToDevice, R.stream);
    (void)hipMemcpyAsync(R.d_cos_f32, rope_cos.data(), rope_cos.size() * sizeof(float), hipMemcpyHostToDevice, R.stream);
    (void)hipMemcpyAsync(R.d_sin_f32, rope_sin.data(), rope_sin.size() * sizeof(float), hipMemcpyHostToDevice, R.stream);
    launch_embed_lookup_bf16(R.d_word_embed_bf16, R.d_tok_ids, R.d_x, M, H, kVocabSize, R.stream);

    if (!image_token_positions.empty() && !image_embeds_bf16.empty()) {
        for (size_t idx = 0; idx < image_token_positions.size(); ++idx) {
            int pos = image_token_positions[idx];
            if (pos >= 0 && pos < M && (idx + 1) * size_t(H) <= image_embeds_bf16.size()) {
                (void)hipMemcpyAsync(R.d_x + size_t(pos) * size_t(H),
                                     image_embeds_bf16.data() + idx * size_t(H),
                                     size_t(H) * sizeof(uint16_t),
                                     hipMemcpyHostToDevice, R.stream);
            }
        }
    }

    constexpr size_t kTmpF32Elems = size_t(RankResources::kMaxChunk) *
                                    size_t(kDenseInterSize > (kKdaProjDim * 2) ? kDenseInterSize : (kKdaProjDim * 2));

    for (int l = 0; l < kNumLayers; ++l) {
        auto& L = R.layers[size_t(l)];
        launch_rmsnorm_bf16(R.d_x, L.in_norm_w, R.d_norm, M, H, kRmsNormEps, R.stream);

        if (!L.is_mla) {
            // --- KDA Linear Attention ---
            auto& K = L.kda;
            const int PL = K.proj_local;
            if (M == 1 && (H & 7) == 0 && H <= 4096) {
                launch_bf16_gemv_bf16_qkv3(R.d_norm, K.q_proj, R.d_tmp_bf16_a,
                                           K.k_proj, R.d_tmp_bf16_b,
                                           K.v_proj, R.d_tmp_bf16_c, PL, H, R.stream);
            } else {
                gemm_bf16(R.blas, M, PL, H, R.d_norm, K.q_proj, R.d_tmp_bf16_a, R.stream);
                gemm_bf16(R.blas, M, PL, H, R.d_norm, K.k_proj, R.d_tmp_bf16_b, R.stream);
                gemm_bf16(R.blas, M, PL, H, R.d_norm, K.v_proj, R.d_tmp_bf16_c, R.stream);
            }
            launch_kda_conv1d_silu_step_qkv3(R.d_tmp_bf16_a, K.q_conv_w, K.conv_q_state, R.d_tmp_bf16_d,
                                             R.d_tmp_bf16_b, K.k_conv_w, K.conv_k_state, R.d_tmp_bf16_e,
                                             R.d_tmp_bf16_c, K.v_conv_w, K.conv_v_state, R.d_tmp_bf16_f,
                                             M, PL, kKdaConvKernel, R.stream);

            if (K.no_kda_lora) {
                gemm_bf16_to_f32(R.blas, M, PL, H, R.d_norm, K.f_proj, R.d_tmp_f32_a, R.stream);
            } else {
                gemm_bf16(R.blas, M, kKdaHeadDim, H, R.d_norm, K.f_a_proj, R.d_tmp_bf16_a, R.stream);
                gemm_bf16_to_f32(R.blas, M, PL, kKdaHeadDim, R.d_tmp_bf16_a, K.f_b_proj, R.d_tmp_f32_a, R.stream);
            }
            gemm_bf16_to_f32(R.blas, M, K.h_local, H, R.d_norm, K.b_proj, R.d_tmp_f32_b, R.stream);
            launch_kda_gate_compute(R.d_tmp_f32_a, K.A_log, K.dt_bias, R.d_tmp_f32_b,
                                    R.d_tmp_f32_c, R.d_tmp_f32_a, M, K.h_local, kKdaHeadDim,
                                    K.dt_bias_per_head, model_cfg_.kda_lower_bound, R.stream);

            launch_kda_fused_recurrent(R.d_tmp_bf16_d, R.d_tmp_bf16_e, R.d_tmp_bf16_f,
                                       R.d_tmp_f32_c, R.d_tmp_f32_a, K.state_f32, R.d_tmp_bf16_a,
                                       M, K.h_local, kKdaHeadDim, kKdaQScale, kRmsNormEps, R.stream);

            if (K.no_kda_lora) {
                gemm_bf16(R.blas, M, PL, H, R.d_norm, K.g_proj, R.d_tmp_bf16_c, R.stream);
            } else {
                gemm_bf16(R.blas, M, kKdaHeadDim, H, R.d_norm, K.g_a_proj, R.d_tmp_bf16_b, R.stream);
                gemm_bf16(R.blas, M, PL, kKdaHeadDim, R.d_tmp_bf16_b, K.g_b_proj, R.d_tmp_bf16_c, R.stream);
            }
            launch_kda_fused_rmsnorm_gated(R.d_tmp_bf16_a, R.d_tmp_bf16_c, K.o_norm_w, R.d_tmp_bf16_b,
                                           M, K.h_local, kKdaHeadDim, K.o_norm_len, kRmsNormEps, R.stream);

            gemm_bf16(R.blas, M, H, PL, R.d_tmp_bf16_b, K.o_proj, R.d_tmp_bf16_a, R.stream);
        } else {
            // --- Absorbed Gated MLA + 3D M-RoPE ---
            auto& ML = L.mla;
            gemm_bf16(R.blas, M, kMlaKvLatentDim, H, R.d_norm, ML.kv_a_proj, R.d_tmp_bf16_a, R.stream);
            launch_mla_kv_norm_and_cache(R.d_tmp_bf16_a, ML.kv_a_norm_w, R.d_cos_f32, R.d_sin_f32,
                                         ML.kv_cache_f16, M, start_pos, kMlaKvLoraRank, kMlaQkRopeDim, 1, kRmsNormEps, R.stream);

            gemm_bf16(R.blas, M, ML.h_local * kMlaQkHeadDim, H, R.d_norm, ML.q_proj, R.d_tmp_bf16_b, R.stream);
            launch_mla_apply_rope_q(R.d_tmp_bf16_b, R.d_cos_f32, R.d_sin_f32, M, ML.h_local,
                                    kMlaQkHeadDim, kMlaQkNopeDim, kMlaQkRopeDim, 1, R.stream);
            launch_mla_q_abs_project(R.d_tmp_bf16_b, ML.w_uk_f16, R.d_tmp_f32_a, M, ML.h_local,
                                     kMlaQkHeadDim, kMlaQkNopeDim, kMlaKvLoraRank, R.stream);
            launch_mla_absorbed_causal(R.d_tmp_f32_a, R.d_tmp_bf16_b, ML.kv_cache_f16, R.d_tmp_f32_b,
                                       M, ML.h_local, kMlaQkHeadDim, kMlaQkNopeDim, kMlaKvLoraRank,
                                       kMlaQkRopeDim, start_pos, kMlaAttnScale, R.stream,
                                       R.d_tmp_f32_c, kTmpF32Elems);

            gemm_bf16(R.blas, M, ML.h_local, H, R.d_norm, ML.g_proj, R.d_tmp_bf16_c, R.stream);
            launch_mla_v_uv_project_and_gate(R.d_tmp_f32_b, ML.w_uv_f16, R.d_tmp_bf16_c, R.d_tmp_bf16_a,
                                             M, ML.h_local, kMlaKvLoraRank, kMlaVHeadDim, R.stream);
            gemm_bf16(R.blas, M, H, ML.h_local * kMlaVHeadDim, R.d_tmp_bf16_a, ML.dense_proj, R.d_tmp_bf16_a, R.stream);
        }

        allreduce_.allreduce_bf16(rank, R.d_tmp_bf16_a, M * H, R.stream);
        launch_add_bf16_inplace(R.d_x, R.d_tmp_bf16_a, M * H, R.stream);

        // --- MLP / MoE ---
        launch_rmsnorm_bf16(R.d_x, L.post_norm_w, R.d_norm, M, H, kRmsNormEps, R.stream);
        if (!L.is_moe) {
            if (M == 1 && (H & 7) == 0 && H <= 4096) {
                launch_bf16_gu_swiglu_bf16(R.d_norm, L.dense_gate, L.dense_up, R.d_tmp_bf16_c,
                                           L.dense_local, H, 0.0f, R.stream);
            } else {
                gemm_bf16(R.blas, M, L.dense_local, H, R.d_norm, L.dense_gate, R.d_tmp_bf16_a, R.stream);
                gemm_bf16(R.blas, M, L.dense_local, H, R.d_norm, L.dense_up,   R.d_tmp_bf16_b, R.stream);
                launch_swiglu_bf16(R.d_tmp_bf16_a, R.d_tmp_bf16_b, R.d_tmp_bf16_c, M, L.dense_local, 0.0f, R.stream);
            }
            gemm_bf16(R.blas, M, H, L.dense_local, R.d_tmp_bf16_c, L.dense_down, R.d_tmp_bf16_a, R.stream);
            allreduce_.allreduce_bf16(rank, R.d_tmp_bf16_a, M * H, R.stream);
            launch_add_bf16_inplace(R.d_x, R.d_tmp_bf16_a, M * H, R.stream);
        } else {
            gemm_bf16_to_f32(R.blas, M, kNumExperts, H, R.d_norm, L.gate_w_bf16, R.d_tmp_f32_a, R.stream);
            launch_group_limited_topk_router(R.d_tmp_f32_a, L.gate_bias, R.d_topk_ids, R.d_topk_wts,
                                             M, kNumExperts, kRouterNGroup, kRouterTopkGroup, kNumExpertsPerTok,
                                             kRoutedScalingFactor, R.stream);

            // Shared expert -> d_y_acc_f32
            if (M == 1 && (H & 7) == 0 && H <= 4096) {
                launch_bf16_gu_swiglu_bf16(R.d_norm, L.shared_gate, L.shared_up, R.d_tmp_bf16_c,
                                           L.shared_local, H, kSharedSwigluLimit[size_t(l)], R.stream);
            } else {
                gemm_bf16(R.blas, M, L.shared_local, H, R.d_norm, L.shared_gate, R.d_tmp_bf16_a, R.stream);
                gemm_bf16(R.blas, M, L.shared_local, H, R.d_norm, L.shared_up,   R.d_tmp_bf16_b, R.stream);
                launch_swiglu_bf16(R.d_tmp_bf16_a, R.d_tmp_bf16_b, R.d_tmp_bf16_c, M, L.shared_local,
                                   kSharedSwigluLimit[size_t(l)], R.stream);
            }
            gemm_bf16_to_f32(R.blas, M, H, L.shared_local, R.d_tmp_bf16_c, L.shared_down, R.d_y_acc_f32, R.stream);

            // Routed local experts via Planar SoA WHT128-HLUT4
            const float exp_limit = kExpertSwigluLimit[size_t(l)];

            if (M == 1) {
                const int max_groups = kNumExpertsPerTok;
                launch_build_decode_expert_groups(R.d_topk_ids, R.d_topk_wts, R.d_g2l, R.d_groups,
                                                  1, kNumExpertsPerTok, L.local_experts, max_groups,
                                                  R.stream, R.d_num_groups);
                launch_wht128_bf16_to_f16_layer(R.d_norm, L.sign_seed_lo_in, L.sign_seed_hi_in,
                                                R.d_x_rot_f16, 1, H, R.stream);
                launch_moe_m1_gu_swiglu_f32(
                    R.d_x_rot_f16, R.d_groups, R.d_num_groups, max_groups,
                    L.w1_q, L.w1_scales, L.w1_hdr,
                    L.w3_q, L.w3_scales, L.w3_hdr,
                    R.d_tmp_f32_a, kMoeInterSize, H, exp_limit, R.stream);
                launch_wht128_grouped_m1_f32_to_f16_layer(
                    R.d_tmp_f32_a, R.d_num_groups, max_groups,
                    L.sign_seed_lo_inter, L.sign_seed_hi_inter,
                    R.d_z_rot_f16, kMoeInterSize, R.stream);
                launch_moe_m1_down_fdot2(
                    R.d_z_rot_f16, R.d_groups, R.d_num_groups, max_groups,
                    L.w2_q, L.w2_scales, L.w2_hdr,
                    R.d_y_acc_f32, H, kMoeInterSize, R.stream);
            } else if (M <= 4) {
                const int max_groups = M * kNumExpertsPerTok;
                launch_build_decode_expert_groups(R.d_topk_ids, R.d_topk_wts, R.d_g2l, R.d_groups,
                                                  M, kNumExpertsPerTok, L.local_experts, max_groups,
                                                  R.stream, R.d_num_groups);
                launch_moe_wht128_lds_pinned_decode(
                    R.d_norm, R.d_groups, R.d_num_groups, max_groups,
                    L.w1_q, L.w1_scales, L.w1_hdr,
                    L.w3_q, L.w3_scales, L.w3_hdr,
                    L.w2_q, L.w2_scales, L.w2_hdr,
                    R.d_y_acc_f32, kMoeInterSize, H, H, exp_limit, R.stream);
            } else {
                launch_wht128_bf16_to_f16_layer(R.d_norm, L.sign_seed_lo_in, L.sign_seed_hi_in, R.d_x_rot_f16, M, H, R.stream);
                const int max_tiles = M * kNumExpertsPerTok;
                launch_build_expert_csr_prefill(R.d_topk_ids, R.d_topk_wts, R.d_g2l, M, kNumExpertsPerTok,
                                                L.local_experts, 32, max_tiles, max_tiles,
                                                R.d_csr_counts, R.d_tiles, R.d_pairs, R.stream);
                launch_hlut4_soa_grouped_gu_m32_lds(
                    R.d_x_rot_f16, R.d_csr_counts, R.d_tiles, R.d_pairs,
                    L.w1_q, L.w1_scales, L.w1_hdr,
                    L.w3_q, L.w3_scales, L.w3_hdr,
                    L.w2_hdr,
                    R.d_z_rot_f16, kMoeInterSize, H, exp_limit, max_tiles, R.stream);
                launch_hlut4_soa_grouped_down_m32_lds(
                    R.d_z_rot_f16, R.d_csr_counts, R.d_tiles, R.d_pairs,
                    L.w2_q, L.w2_scales, L.w2_hdr,
                    R.d_y_acc_f32, H, kMoeInterSize, max_tiles, R.stream);
            }

            allreduce_.allreduce_f32(rank, R.d_y_acc_f32, M * H, R.stream);
            launch_add_f32_to_bf16_inplace(R.d_x, R.d_y_acc_f32, M * H, R.stream);
        }
    }

    // Final norm on last token row & sharded LM head projection
    launch_rmsnorm_f32w_bf16(R.d_x + size_t(M - 1) * size_t(H), R.d_final_norm_w, R.d_norm, 1, H, kRmsNormEps, R.stream);
    launch_bf16_gemv_f32(R.d_norm, R.d_lm_head_bf16, R.d_logits_f32, 1, R.vocab_local, H, R.stream);
}

bool LsRuntime::run_step_tokens(const std::vector<int32_t>& tokens,
                                const std::vector<int>& pos_t,
                                const std::vector<int>& pos_h,
                                const std::vector<int>& pos_w,
                                const std::vector<uint16_t>& image_embeds_bf16,
                                const std::vector<int>& image_token_positions,
                                int start_pos,
                                int32_t& out_next_token,
                                const SamplingParams& samp,
                                const std::vector<int32_t>& history_tokens) {
    if (!ready_.load(std::memory_order_acquire) || tokens.empty()) return false;
    compute_mrope_cos_sin_tables(pos_t, pos_h, pos_w, step_cos_, step_sin_);

    const bool can_gpu_topk = (!std::isfinite(samp.repetition_penalty) || samp.repetition_penalty <= 0.0f ||
                               samp.repetition_penalty == 1.0f) &&
                              (samp.temperature <= 0.0f ||
                               (samp.top_k > 0 && samp.top_k <= RankResources::kMaxTopKCands));
    const int gpu_k = (samp.temperature <= 0.0f) ? 1 : samp.top_k;

    {
        std::lock_guard<std::mutex> lk(worker_mtx_);
        step_tokens_ = &tokens;
        step_img_embeds_ = &image_embeds_bf16;
        step_img_pos_ = &image_token_positions;
        step_start_pos_ = start_pos;
        step_sample_mode_ = can_gpu_topk ? StepSampleMode::GpuTopK : StepSampleMode::FullLogits;
        step_top_k_ = can_gpu_topk ? gpu_k : 0;
        workers_pending_ = tp_world_;
        ++work_epoch_;
    }
    worker_cv_.notify_all();

    {
        std::unique_lock<std::mutex> lk(worker_mtx_);
        worker_done_cv_.wait(lk, [&]() { return workers_pending_ == 0; });
    }

    const uint64_t base_seed = samp.seed
        ? uint64_t(samp.seed)
        : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    const uint64_t step_seed = splitmix64_const(
        base_seed ^
        (uint64_t(history_tokens.size() + 1u) * 0x9E3779B97F4A7C15ULL) ^
        (uint64_t(start_pos + 1) * 0xBF58476D1CE4E5B9ULL));
    std::mt19937_64 rng(step_seed);

    if (can_gpu_topk) {
        if (samp.temperature <= 0.0f) {
            float best_v = -3.402823466e+38f;
            int32_t best_i = -1;
            for (int r = 0; r < tp_world_; ++r) {
                const auto& R = *ranks_[size_t(r)];
                const auto& vals = rank_topk_vals_[size_t(r)];
                const auto& idxs = rank_topk_idxs_[size_t(r)];
                for (int b = 0; b < R.topk_blocks; ++b) {
                    const int32_t loc = idxs[size_t(b)];
                    if (loc < 0) continue;
                    const float v = vals[size_t(b)];
                    const int32_t gid = R.vocab_v0 + loc;
                    if (best_i < 0 || v > best_v || (v == best_v && gid < best_i)) {
                        best_v = v;
                        best_i = gid;
                    }
                }
            }
            out_next_token = (best_i >= 0) ? best_i : 0;
            return true;
        }
        std::vector<std::pair<float, int32_t>> cand;
        size_t total_cands = 0;
        for (int r = 0; r < tp_world_; ++r) {
            total_cands += size_t(ranks_[size_t(r)]->topk_blocks) * size_t(gpu_k);
        }
        cand.reserve(total_cands);
        for (int r = 0; r < tp_world_; ++r) {
            const auto& R = *ranks_[size_t(r)];
            const auto& vals = rank_topk_vals_[size_t(r)];
            const auto& idxs = rank_topk_idxs_[size_t(r)];
            const size_t cnt = size_t(R.topk_blocks) * size_t(gpu_k);
            for (size_t i = 0; i < cnt; ++i) {
                const int32_t loc = idxs[i];
                if (loc >= 0) {
                    cand.emplace_back(vals[i], R.vocab_v0 + loc);
                }
            }
        }
        out_next_token = sample_token_from_candidates(cand, gpu_k, samp, rng);
        return true;
    }

    out_next_token = sample_token_from_logits(full_logits_, history_tokens, &tokenizer_.rep_exempt_mask(), samp, rng);
    return true;
}

void LsRuntime::snapshot_device_kv(HybridKvSnapshot& snap) {
    const uint32_t seq_len = uint32_t(cached_tokens_.size());
    snap.allocate_for_model(seq_len);
    snap.tokens = cached_tokens_;
    snap.rope_pos_t = uint32_t(cached_rope_cursor_);
    snap.rope_pos_h = uint32_t(cached_rope_cursor_);
    snap.rope_pos_w = uint32_t(cached_rope_cursor_);
    snap.prefix_hash = hash_tokens_fnv1a(cached_tokens_);

    const auto& R0 = *ranks_[0];
    (void)hipSetDevice(R0.device_id);
    for (int l = 0; l < kNumLayers; ++l) {
        if (is_mla_layer(l)) {
            int mi = mla_layer_ordinal(l);
            if (seq_len > 0) {
                (void)hipMemcpy(snap.mla_kv_f16[size_t(mi)].data(), R0.layers[size_t(l)].mla.kv_cache_f16,
                                size_t(seq_len) * size_t(kMlaKvLatentDim) * sizeof(uint16_t), hipMemcpyDeviceToHost);
            }
        } else {
            int ki = kda_layer_ordinal(l);
            for (int r = 0; r < tp_world_; ++r) {
                const auto& R = *ranks_[size_t(r)];
                (void)hipSetDevice(R.device_id);
                const auto& K = R.layers[size_t(l)].kda;
                (void)hipMemcpy(snap.kda_state_f32[size_t(ki)].data() + size_t(K.h0) * kKdaHeadDim * kKdaHeadDim,
                                K.state_f32, size_t(K.h_local) * kKdaHeadDim * kKdaHeadDim * sizeof(float), hipMemcpyDeviceToHost);
                (void)hipMemcpy(snap.kda_conv_q_bf16[size_t(ki)].data() + size_t(K.h0 * kKdaHeadDim) * kKdaConvKernel,
                                K.conv_q_state, size_t(K.proj_local) * kKdaConvKernel * sizeof(uint16_t), hipMemcpyDeviceToHost);
                (void)hipMemcpy(snap.kda_conv_k_bf16[size_t(ki)].data() + size_t(K.h0 * kKdaHeadDim) * kKdaConvKernel,
                                K.conv_k_state, size_t(K.proj_local) * kKdaConvKernel * sizeof(uint16_t), hipMemcpyDeviceToHost);
                (void)hipMemcpy(snap.kda_conv_v_bf16[size_t(ki)].data() + size_t(K.h0 * kKdaHeadDim) * kKdaConvKernel,
                                K.conv_v_state, size_t(K.proj_local) * kKdaConvKernel * sizeof(uint16_t), hipMemcpyDeviceToHost);
            }
        }
    }
}

bool LsRuntime::restore_device_kv(const HybridKvSnapshot& snap, std::string& err) {
    if (!ready_.load(std::memory_order_acquire)) {
        err = "Runtime not initialized";
        return false;
    }
    if (int(snap.seq_len) > opt_.max_seq_len) {
        err = "Snapshot seq_len exceeds runtime max_seq_len";
        return false;
    }
    for (int l = 0; l < kNumLayers; ++l) {
        if (is_mla_layer(l)) {
            int mi = mla_layer_ordinal(l);
            for (int r = 0; r < tp_world_; ++r) {
                const auto& R = *ranks_[size_t(r)];
                (void)hipSetDevice(R.device_id);
                if (snap.seq_len > 0) {
                    (void)hipMemcpy(R.layers[size_t(l)].mla.kv_cache_f16, snap.mla_kv_f16[size_t(mi)].data(),
                                    size_t(snap.seq_len) * size_t(kMlaKvLatentDim) * sizeof(uint16_t), hipMemcpyHostToDevice);
                }
            }
        } else {
            int ki = kda_layer_ordinal(l);
            for (int r = 0; r < tp_world_; ++r) {
                const auto& R = *ranks_[size_t(r)];
                (void)hipSetDevice(R.device_id);
                const auto& K = R.layers[size_t(l)].kda;
                (void)hipMemcpy(K.state_f32, snap.kda_state_f32[size_t(ki)].data() + size_t(K.h0) * kKdaHeadDim * kKdaHeadDim,
                                size_t(K.h_local) * kKdaHeadDim * kKdaHeadDim * sizeof(float), hipMemcpyHostToDevice);
                (void)hipMemcpy(K.conv_q_state, snap.kda_conv_q_bf16[size_t(ki)].data() + size_t(K.h0 * kKdaHeadDim) * kKdaConvKernel,
                                size_t(K.proj_local) * kKdaConvKernel * sizeof(uint16_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(K.conv_k_state, snap.kda_conv_k_bf16[size_t(ki)].data() + size_t(K.h0 * kKdaHeadDim) * kKdaConvKernel,
                                size_t(K.proj_local) * kKdaConvKernel * sizeof(uint16_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(K.conv_v_state, snap.kda_conv_v_bf16[size_t(ki)].data() + size_t(K.h0 * kKdaHeadDim) * kKdaConvKernel,
                                size_t(K.proj_local) * kKdaConvKernel * sizeof(uint16_t), hipMemcpyHostToDevice);
            }
        }
    }
    cached_tokens_ = snap.tokens;
    cached_rope_cursor_ = int(snap.rope_pos_t);
    return true;
}

bool LsRuntime::save_kv_state(const std::string& path, std::string& err) {
    std::lock_guard<std::mutex> lk(exec_mtx_);
    if (!ready_.load(std::memory_order_acquire)) {
        err = "Runtime not initialized";
        return false;
    }
    HybridKvSnapshot snap;
    snapshot_device_kv(snap);
    return save_kvblk_file(path, snap, err);
}

bool LsRuntime::load_kv_state(const std::string& path, std::string& err) {
    std::lock_guard<std::mutex> lk(exec_mtx_);
    HybridKvSnapshot snap;
    if (!load_kvblk_file(path, snap, err)) return false;
    if (!restore_device_kv(snap, err)) return false;
    cached_image_urls_.clear();
    cached_image_grids_.clear();
    boundary_snap_ = HybridKvSnapshot{};
    boundary_image_urls_.clear();
    boundary_image_grids_.clear();
    return true;
}

void LsRuntime::reset_kv_state() {
    std::lock_guard<std::mutex> lk(exec_mtx_);
    cached_tokens_.clear();
    cached_image_urls_.clear();
    cached_image_grids_.clear();
    cached_rope_cursor_ = 0;
    boundary_snap_ = HybridKvSnapshot{};
    boundary_image_urls_.clear();
    boundary_image_grids_.clear();
    if (!ready_.load(std::memory_order_acquire)) return;
    for (int r = 0; r < tp_world_; ++r) {
        const auto& R = *ranks_[size_t(r)];
        (void)hipSetDevice(R.device_id);
        for (const auto& L : R.layers) {
            if (!L.is_mla) {
                (void)hipMemset(L.kda.state_f32, 0, size_t(L.kda.h_local) * kKdaHeadDim * kKdaHeadDim * sizeof(float));
                (void)hipMemset(L.kda.conv_q_state, 0, size_t(L.kda.proj_local) * kKdaConvKernel * sizeof(uint16_t));
                (void)hipMemset(L.kda.conv_k_state, 0, size_t(L.kda.proj_local) * kKdaConvKernel * sizeof(uint16_t));
                (void)hipMemset(L.kda.conv_v_state, 0, size_t(L.kda.proj_local) * kKdaConvKernel * sizeof(uint16_t));
            }
        }
    }
}

LsMetricsSnapshot LsRuntime::metrics() const {
    std::lock_guard<std::mutex> lk(metrics_mtx_);
    return stats_;
}

LsGenerateResult LsRuntime::generate_chat(const LsGenerateRequest& req,
                                          const StreamDeltaCallback& on_delta,
                                          LsLiveProgress* live_prog,
                                          const std::atomic<bool>* cancel_flag) {
    LsGenerateResult res;
    if (!ready_.load(std::memory_order_acquire)) {
        res.error = "Runtime not initialized";
        return res;
    }

    auto is_cancelled = [&]() -> bool {
        return cancel_flag && cancel_flag->load(std::memory_order_acquire);
    };

    if (is_cancelled()) {
        res.error = "Request cancelled by client disconnect";
        res.finish_reason = "cancelled";
        return res;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(exec_mtx_);

    if (is_cancelled()) {
        res.error = "Request cancelled by client disconnect";
        res.finish_reason = "cancelled";
        return res;
    }

    // 1. Decode and encode any input images via 27L ViT + expand image placeholders
    const std::vector<std::string>* prior_urls = nullptr;
    const std::vector<std::pair<int, int>>* prior_grids = nullptr;
    if (req.use_kv_cache) {
        if (!boundary_image_urls_.empty() && boundary_image_urls_.size() == boundary_image_grids_.size()) {
            prior_urls = &boundary_image_urls_;
            prior_grids = &boundary_image_grids_;
        } else if (!cached_image_urls_.empty() && cached_image_urls_.size() == cached_image_grids_.size()) {
            prior_urls = &cached_image_urls_;
            prior_grids = &cached_image_grids_;
        }
    }
    size_t skip_vit_count = 0;
    if (prior_urls != nullptr && req.image_urls.size() >= prior_urls->size()) {
        bool all_same = true;
        for (size_t i = 0; i < prior_urls->size(); ++i) {
            if (req.image_urls[i] != (*prior_urls)[i]) {
                all_same = false;
                break;
            }
        }
        if (all_same) skip_vit_count = prior_urls->size();
    }

    std::vector<VitImageTokens> vit_tokens;
    vit_tokens.reserve(req.image_urls.size());
    std::vector<bool> img_skipped(req.image_urls.size(), false);
    std::vector<std::pair<int, int>> req_image_grids;
    req_image_grids.reserve(req.image_urls.size());
    for (size_t img_i = 0; img_i < req.image_urls.size(); ++img_i) {
        if (is_cancelled()) {
            res.error = "Request cancelled by client disconnect";
            res.finish_reason = "cancelled";
            return res;
        }
        if (img_i < skip_vit_count) {
            VitImageTokens vt;
            vt.merged_h = (*prior_grids)[img_i].first;
            vt.merged_w = (*prior_grids)[img_i].second;
            vt.num_merged_tokens = vt.merged_h * vt.merged_w;
            img_skipped[img_i] = true;
            req_image_grids.push_back({vt.merged_h, vt.merged_w});
            vit_tokens.push_back(std::move(vt));
            continue;
        }
        DecodedImageRgb rgb;
        std::string ierr;
        if (!decode_image_url_or_data_uri(req.image_urls[img_i], rgb, ierr)) {
            res.error = "Image decode error: " + ierr;
            return res;
        }
        VitImageTokens vt;
        if (!vit_.encode_image(rgb, vt, ierr, cancel_flag)) {
            if (is_cancelled()) {
                res.error = "Request cancelled by client disconnect";
                res.finish_reason = "cancelled";
            } else {
                res.error = "ViT encode error: " + ierr;
            }
            return res;
        }
        req_image_grids.push_back({vt.merged_h, vt.merged_w});
        vit_tokens.push_back(std::move(vt));
    }

    // Build token sequence + 3D M-RoPE coordinates
    std::vector<int32_t> prompt_ids = req.prompt_ids.empty()
        ? tokenizer_.encode_segments(req.segments)
        : req.prompt_ids;
    std::vector<int32_t> expanded_ids;
    std::vector<int> pos_t, pos_h, pos_w;
    std::vector<uint16_t> all_img_embeds;
    std::vector<int> all_img_offsets;
    std::vector<int> img_token_end(req.image_urls.size(), 0);
    std::vector<size_t> img_embed_base(req.image_urls.size(), 0);
    int max_skipped_img_pos = -1;

    size_t img_cursor = 0;
    int rope_cursor = 0;
    for (int32_t tid : prompt_ids) {
        if (tid == kImagePadId && img_cursor < vit_tokens.size()) {
            const size_t cur_img_idx = img_cursor++;
            const auto& vt = vit_tokens[cur_img_idx];
            const int N = vt.num_merged_tokens;
            const size_t base_idx = expanded_ids.size();
            img_embed_base[cur_img_idx] = all_img_embeds.size();
            const int h_off = (vt.merged_h - 1) / 2;
            const int w_off = (vt.merged_w - 1) / 2;
            for (int r = 0; r < vt.merged_h; ++r) {
                for (int c = 0; c < vt.merged_w; ++c) {
                    all_img_offsets.push_back(int(base_idx + expanded_ids.size() - base_idx));
                    expanded_ids.push_back(kImagePadId);
                    pos_t.push_back(rope_cursor);
                    pos_h.push_back(rope_cursor + r - h_off);
                    pos_w.push_back(rope_cursor + c - w_off);
                }
            }
            img_token_end[cur_img_idx] = int(expanded_ids.size());
            if (img_skipped[cur_img_idx]) {
                all_img_embeds.insert(all_img_embeds.end(), size_t(N) * size_t(kHiddenSize), uint16_t(0));
                if (!expanded_ids.empty()) {
                    max_skipped_img_pos = std::max(max_skipped_img_pos, int(expanded_ids.size()) - 1);
                }
            } else {
                all_img_embeds.insert(all_img_embeds.end(), vt.embeddings_bf16.begin(), vt.embeddings_bf16.end());
            }
            rope_cursor += 1;
        } else {
            expanded_ids.push_back(tid);
            pos_t.push_back(rope_cursor);
            pos_h.push_back(rope_cursor);
            pos_w.push_back(rope_cursor);
            ++rope_cursor;
        }
    }

    res.vision_tokens = int(all_img_offsets.size());
    if (!all_img_embeds.empty()) {
        double sq = 0.0;
        for (uint16_t b : all_img_embeds) {
            const uint32_t bits = uint32_t(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(f));
            sq += double(f) * double(f);
        }
        res.vision_rms_norm = std::sqrt(sq / double(all_img_embeds.size()));
    }
    if (!req.image_urls.empty()) {
        std::fprintf(stderr, "[lingsante_vl] img_count=%zu vis_tok=%d vis_norm=%.4f enable_thinking=%d\n",
                     req.image_urls.size(), res.vision_tokens, res.vision_rms_norm, req.enable_thinking ? 1 : 0);
        std::fflush(stderr);
    }

    res.prompt_tokens = int(expanded_ids.size());
    if (res.prompt_tokens <= 0 || res.prompt_tokens >= opt_.max_seq_len) {
        res.error = "Prompt token count out of range for max_seq_len";
        return res;
    }

    if (is_cancelled()) {
        res.error = "Request cancelled by client disconnect";
        res.finish_reason = "cancelled";
        return res;
    }

    int boundary_pos = res.prompt_tokens;
    const int scan_lo = std::max(1, res.prompt_tokens - 8);
    for (int bp = res.prompt_tokens; bp >= scan_lo; --bp) {
        if (expanded_ids[size_t(bp - 1)] == kRoleEndId) {
            boundary_pos = bp;
            break;
        }
    }

    // 2. Prefix match against current GPU cache or boundary KDA+MLA snapshot
    auto exact_prefix_match = [&](const std::vector<int32_t>& cand) -> bool {
        if (cand.empty() || cand.size() >= expanded_ids.size()) return false;
        for (size_t i = 0; i < cand.size(); ++i) {
            if (cand[i] != expanded_ids[i]) return false;
        }
        return true;
    };
    auto images_prefix_ok = [&](const std::vector<std::string>& c_urls,
                                const std::vector<std::pair<int, int>>& c_grids,
                                int seq_lim) -> bool {
        if (seq_lim <= max_skipped_img_pos) return false;
        if (c_urls.size() > req.image_urls.size() || c_urls.size() != c_grids.size()) return false;
        for (size_t i = 0; i < c_urls.size(); ++i) {
            if (c_urls[i] != req.image_urls[i] || c_grids[i] != req_image_grids[i]) return false;
        }
        return true;
    };

    int matched = 0;
    std::string cache_source = "none";
    if (req.use_kv_cache) {
        if (exact_prefix_match(cached_tokens_) &&
            images_prefix_ok(cached_image_urls_, cached_image_grids_, int(cached_tokens_.size()))) {
            matched = int(cached_tokens_.size());
            cache_source = "VRAM";
        } else if (exact_prefix_match(boundary_snap_.tokens) &&
                   images_prefix_ok(boundary_image_urls_, boundary_image_grids_, int(boundary_snap_.tokens.size()))) {
            std::string rerr;
            if (restore_device_kv(boundary_snap_, rerr)) {
                matched = int(boundary_snap_.tokens.size());
                cache_source = "RAM";
            }
        }
    }

    if (matched == 0 && skip_vit_count > 0) {
        for (size_t img_i = 0; img_i < skip_vit_count; ++img_i) {
            if (!img_skipped[img_i]) continue;
            DecodedImageRgb rgb;
            std::string ierr;
            if (!decode_image_url_or_data_uri(req.image_urls[img_i], rgb, ierr)) {
                res.error = "Image decode error: " + ierr;
                return res;
            }
            VitImageTokens vt;
            if (!vit_.encode_image(rgb, vt, ierr, cancel_flag)) {
                if (is_cancelled()) {
                    res.error = "Request cancelled by client disconnect";
                    res.finish_reason = "cancelled";
                } else {
                    res.error = "ViT encode error: " + ierr;
                }
                return res;
            }
            if (vt.num_merged_tokens != vit_tokens[img_i].num_merged_tokens ||
                vt.embeddings_bf16.size() != size_t(vt.num_merged_tokens) * size_t(kHiddenSize)) {
                res.error = "ViT fallback dimension mismatch";
                return res;
            }
            if (img_embed_base[img_i] + vt.embeddings_bf16.size() <= all_img_embeds.size()) {
                std::memcpy(all_img_embeds.data() + img_embed_base[img_i],
                            vt.embeddings_bf16.data(),
                            vt.embeddings_bf16.size() * sizeof(uint16_t));
            }
            img_skipped[img_i] = false;
            vit_tokens[img_i] = std::move(vt);
        }
    }

    if (matched == 0 || !req.use_kv_cache) {
        // Clear KDA state on ranks when starting from position 0
        for (int r = 0; r < tp_world_; ++r) {
            const auto& R = *ranks_[size_t(r)];
            (void)hipSetDevice(R.device_id);
            for (const auto& L : R.layers) {
                if (!L.is_mla) {
                    (void)hipMemset(L.kda.state_f32, 0, size_t(L.kda.h_local) * kKdaHeadDim * kKdaHeadDim * sizeof(float));
                    (void)hipMemset(L.kda.conv_q_state, 0, size_t(L.kda.proj_local) * kKdaConvKernel * sizeof(uint16_t));
                    (void)hipMemset(L.kda.conv_k_state, 0, size_t(L.kda.proj_local) * kKdaConvKernel * sizeof(uint16_t));
                    (void)hipMemset(L.kda.conv_v_state, 0, size_t(L.kda.proj_local) * kKdaConvKernel * sizeof(uint16_t));
                }
            }
        }
        cached_tokens_.clear();
        cached_image_urls_.clear();
        cached_image_grids_.clear();
        cached_rope_cursor_ = 0;
    }

    {
        std::lock_guard<std::mutex> mlk(metrics_mtx_);
        stats_.requests_total++;
        if (matched > 0) stats_.kv_hits++; else stats_.kv_misses++;
    }

    const int64_t req_start_ns = LsLiveProgress::now_ns();
    const std::string req_id = req.request_id.empty() ? std::string("chatcmpl-ls") : req.request_id;
    std::fprintf(stderr, "[TRACE] req_start prompt_tokens=%d matched=%d imgs=%zu\n",
                 res.prompt_tokens, matched, req.image_urls.size());
    std::fflush(stderr);
    if (live_prog) {
        live_prog->configure_input(size_t(res.prompt_tokens), size_t(matched), req_start_ns,
                                   matched > 0 ? cache_source : "none", 0.0);
    }

    // 3. Chunked prefill from matched..expanded_ids.size()
    int32_t next_tok = kEosId;
    int cur = matched;
    size_t fresh_done = 0;
    while (cur < res.prompt_tokens) {
        if (is_cancelled()) {
            cached_tokens_.clear();
            cached_image_urls_.clear();
            cached_image_grids_.clear();
            cached_rope_cursor_ = 0;
            res.error = "Request cancelled during prefill";
            res.finish_reason = "cancelled";
            return res;
        }
        auto tp0 = std::chrono::steady_clock::now();
        const int limit = (boundary_pos > cur && boundary_pos < res.prompt_tokens) ? boundary_pos : res.prompt_tokens;
        int chunk = std::min(RankResources::kMaxChunk, limit - cur);
        std::vector<int32_t> c_ids(expanded_ids.begin() + cur, expanded_ids.begin() + cur + chunk);
        std::vector<int> c_t(pos_t.begin() + cur, pos_t.begin() + cur + chunk);
        std::vector<int> c_h(pos_h.begin() + cur, pos_h.begin() + cur + chunk);
        std::vector<int> c_w(pos_w.begin() + cur, pos_w.begin() + cur + chunk);
        std::vector<uint16_t> c_img;
        std::vector<int> c_img_pos;
        for (size_t i = 0; i < all_img_offsets.size(); ++i) {
            int p = all_img_offsets[i];
            if (p >= cur && p < cur + chunk) {
                c_img_pos.push_back(p - cur);
                c_img.insert(c_img.end(),
                             all_img_embeds.begin() + i * size_t(kHiddenSize),
                             all_img_embeds.begin() + (i + 1) * size_t(kHiddenSize));
            }
        }
        static const std::vector<int32_t> kEmptyGenHistory;
        if (!run_step_tokens(c_ids, c_t, c_h, c_w, c_img, c_img_pos, cur, next_tok, req.sampling, kEmptyGenHistory)) {
            cached_tokens_.clear();
            cached_image_urls_.clear();
            cached_image_grids_.clear();
            cached_rope_cursor_ = 0;
            res.error = "Prefill forward pass failed";
            return res;
        }
        cur += chunk;
        fresh_done += size_t(chunk);
        if (req.use_kv_cache && cur == boundary_pos && boundary_pos > matched) {
            cached_tokens_.assign(expanded_ids.begin(), expanded_ids.begin() + boundary_pos);
            cached_rope_cursor_ = (boundary_pos < res.prompt_tokens) ? pos_t[size_t(boundary_pos)] : rope_cursor;
            snapshot_device_kv(boundary_snap_);
            boundary_image_urls_.clear();
            boundary_image_grids_.clear();
            for (size_t ii = 0; ii < img_token_end.size(); ++ii) {
                if (img_token_end[ii] <= boundary_pos) {
                    boundary_image_urls_.push_back(req.image_urls[ii]);
                    boundary_image_grids_.push_back(req_image_grids[ii]);
                }
            }
        }
        double chunk_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        std::fprintf(stderr, "[TRACE] prefill cur=%d/%d chunk=%d ms=%.1f\n", cur, res.prompt_tokens, chunk, chunk_ms);
        std::fflush(stderr);
        if (live_prog) live_prog->observe_prefill(fresh_done, chunk_ms);
        if (is_cancelled()) {
            cached_tokens_.clear();
            cached_image_urls_.clear();
            cached_image_grids_.clear();
            cached_rope_cursor_ = 0;
            res.error = "Request cancelled during prefill";
            res.finish_reason = "cancelled";
            return res;
        }
    }

    auto t_first = std::chrono::steady_clock::now();
    res.ttft_ms = std::chrono::duration<double, std::milli>(t_first - t0).count();
    std::fprintf(stderr, "[TRACE] prefill_done ttft_ms=%.1f\n", res.ttft_ms);
    std::fflush(stderr);

    // 4. Autoregressive decode
    cached_tokens_ = expanded_ids;
    cached_image_urls_ = req.image_urls;
    cached_image_grids_ = std::move(req_image_grids);
    cached_rope_cursor_ = rope_cursor;

    const auto sp_ids = tokenizer_.special_ids();
    Ling3StreamParser parser(req.enable_thinking, req.tools, &sp_ids);
    parser.set_parallel_tool_calls(req.parallel_tool_calls);
    std::string full_raw_decoded;

    int max_gen = std::min(req.max_tokens, opt_.max_seq_len - res.prompt_tokens - 1);
    int think_budget = max_gen;
    if (req.enable_thinking && sp_ids.think_end_id >= 0) {
        const int min_content_reserve = std::min(2048, max_gen / 2);
        const int max_think_headroom = std::max(1, max_gen - min_content_reserve);
        int effort_cap = 3072;
        if (req.reasoning_effort == "low") effort_cap = 512;
        else if (req.reasoning_effort == "medium") effort_cap = 1536;
        think_budget = std::min(effort_cap, max_think_headroom);
    }
    const int content_soft_cap = (req.max_tokens >= 16384) ? 1800 : max_gen;
    const int content_hard_cap = (req.max_tokens >= 16384) ? 2048 : max_gen;
    std::vector<int> empty_img_pos;
    std::vector<uint16_t> empty_img_emb;
    bool saw_think_end = !req.enable_thinking;
    bool saw_visible_output = false;
    int content_steps = 0;
    int eos_nudges = 0;
    const int32_t nl_id = tokenizer_.token_to_id_opt("\n");

    std::vector<int32_t> gen_tokens;
    gen_tokens.reserve(2048);
    auto has_repeat_cycle = [&]() -> bool {
        const size_t n = gen_tokens.size();
        for (size_t p = 1; p <= 128; ++p) {
            const size_t reps = std::max<size_t>(3u, (24u + p - 1u) / p);
            const size_t need = p * reps;
            if (n < need) continue;
            const size_t base = n - need;
            bool match = true;
            for (size_t i = p; i < need; ++i) {
                if (gen_tokens[base + i] != gen_tokens[base + (i % p)]) {
                    match = false;
                    break;
                }
            }
            if (match) return true;
        }
        return false;
    };

    for (int step = 0; step < max_gen; ++step) {
        if (is_cancelled()) {
            res.error = "Request cancelled during decode";
            res.finish_reason = "cancelled";
            return res;
        }
        const bool cycle_now = has_repeat_cycle();
        if (!saw_think_end && sp_ids.think_end_id >= 0 && (step >= think_budget || cycle_now) &&
            !tokenizer_.is_eos_token(next_tok) && next_tok != kRoleEndId) {
            next_tok = sp_ids.think_end_id;
        } else if (saw_think_end &&
                   (cycle_now || content_steps >= content_hard_cap) && (step + 1) < max_gen) {
            res.finish_reason = "stop";
            break;
        }
        if (tokenizer_.is_eos_token(next_tok) || next_tok == kRoleEndId) {
            if (!saw_visible_output && eos_nudges < 3 && (step + 4) < max_gen) {
                ++eos_nudges;
                if (!saw_think_end && sp_ids.think_end_id >= 0) {
                    next_tok = sp_ids.think_end_id;
                } else if (nl_id >= 0) {
                    next_tok = nl_id;
                } else {
                    res.finish_reason = "stop";
                    break;
                }
            } else {
                res.finish_reason = "stop";
                break;
            }
        }
        if (next_tok == sp_ids.think_end_id) {
            saw_think_end = true;
        } else if (saw_think_end) {
            ++content_steps;
        }
        gen_tokens.push_back(next_tok);
        std::string piece = tokenizer_.decode_single(next_tok, false);
        full_raw_decoded += piece;
        res.completion_tokens++;

        if (saw_think_end && saw_visible_output && content_steps >= content_soft_cap &&
            !piece.empty() && (piece.back() == '\n' || piece.back() == '.') && (step + 1) < max_gen) {
            content_steps = content_hard_cap;
        }

        std::string r_delta, c_delta;
        std::vector<StreamToolCallDelta> tc_deltas;
        parser.feed_token_stream(next_tok, piece, r_delta, c_delta, tc_deltas);
        if (!tc_deltas.empty()) saw_visible_output = true;
        if (!saw_visible_output) {
            for (unsigned char ch : c_delta) {
                if (ch > ' ') {
                    saw_visible_output = true;
                    break;
                }
            }
        }

        if (live_prog) live_prog->observe_decode_tokens(size_t(res.completion_tokens));
        if (on_delta && (!c_delta.empty() || !r_delta.empty() || !tc_deltas.empty())) {
            JsonValue prog_j = live_prog ? live_prog->sample(req_id, false) : JsonValue::make_null();
            on_delta(c_delta, r_delta, tc_deltas, prog_j);
        }

        if (is_cancelled()) {
            res.error = "Request cancelled during decode";
            res.finish_reason = "cancelled";
            return res;
        }
        if (step + 1 >= max_gen) {
            res.finish_reason = "length";
            break;
        }
        cached_tokens_.push_back(next_tok);
        std::vector<int32_t> one = {next_tok};
        std::vector<int> ot = {cached_rope_cursor_};
        std::vector<int> oh = {cached_rope_cursor_};
        std::vector<int> ow = {cached_rope_cursor_};
        ++cached_rope_cursor_;

        if (step == 0 || step == 1 || (step % 100) == 0) {
            std::fprintf(stderr, "[TRACE] decode_step=%d seq=%zu\n", step, cached_tokens_.size());
            std::fflush(stderr);
        }
        if (!run_step_tokens(one, ot, oh, ow, empty_img_emb, empty_img_pos,
                             int(cached_tokens_.size()) - 1, next_tok, req.sampling, gen_tokens)) {
            cached_tokens_.clear();
            cached_image_urls_.clear();
            cached_image_grids_.clear();
            cached_rope_cursor_ = 0;
            res.error = "Decode forward step failed";
            return res;
        }
    }

    std::string r_tail, c_tail;
    std::vector<StreamToolCallDelta> tc_tail;
    parser.flush_stream(r_tail, c_tail, tc_tail);
    if (live_prog) live_prog->finish(size_t(res.completion_tokens));
    if (on_delta && (!c_tail.empty() || !r_tail.empty() || !tc_tail.empty())) {
        JsonValue prog_j = live_prog ? live_prog->sample(req_id, true) : JsonValue::make_null();
        on_delta(c_tail, r_tail, tc_tail, prog_j);
    }

    auto complete = Ling3StreamParser::parse_complete(full_raw_decoded, req.tools, req.enable_thinking, req.parallel_tool_calls);
    res.content = std::move(complete.content);
    res.reasoning_content = std::move(complete.reasoning);
    res.tool_calls = std::move(complete.tool_calls);
    if (!res.tool_calls.empty()) res.finish_reason = "tool_calls";
    res.ok = true;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[TRACE] decode_done tokens=%d elapsed_ms=%.1f\n", res.completion_tokens, res.elapsed_ms);
    std::fflush(stderr);

    if (req.use_kv_cache && !cached_tokens_.empty() && all_img_offsets.empty()) {
        HybridKvSnapshot snap;
        snapshot_device_kv(snap);
        std::string ke;
        (void)kv_mgr_.store_tiered(snap, ke);
    }

    {
        std::lock_guard<std::mutex> mlk(metrics_mtx_);
        stats_.requests_ok++;
        stats_.prompt_tokens_total += uint64_t(res.prompt_tokens);
        stats_.completion_tokens_total += uint64_t(res.completion_tokens);
        stats_.active_seq_len = uint64_t(cached_tokens_.size());
        if (res.elapsed_ms > 0.0 && res.completion_tokens > 0) {
            stats_.avg_decode_tps = (double(res.completion_tokens) * 1000.0) / res.elapsed_ms;
        }
    }
    return res;
}

} // namespace lingsante
