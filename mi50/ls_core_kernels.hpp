// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace lingsante {

// ---------------------------------------------------------------------------
// Host-pinned AllReduce Slot supporting TP=1..4 (no slc, zero PCIe P2P AER)
// ---------------------------------------------------------------------------
struct HostRingAllReduceSlot {
    static constexpr int kMaxRanks = 4;

    int tp_world = 1;
    int max_elems = 0;
    uint16_t* host_bf16[2][kMaxRanks] = {{nullptr}};
    float*    host_f32[2][kMaxRanks]  = {{nullptr}};
    float*    reduced_f32[2]          = {nullptr, nullptr};
    uint16_t* reduced_bf16[2]         = {nullptr, nullptr};

    std::atomic<int> arrived{0};
    std::atomic<int> generation{0};

    bool allocate(int world, int elems);
    void free_all();

    // Blocking barrier reduction across all tp_world host worker threads (async H2D double-buffered)
    void allreduce_bf16(int rank, uint16_t* d_buf_bf16, int elems, hipStream_t stream);
    void allreduce_f32(int rank, float* d_buf_f32, int elems, hipStream_t stream);
};

// ---------------------------------------------------------------------------
// Basic Tensor, Norm, Residual, Conversion, Argmax Kernels
// ---------------------------------------------------------------------------
void launch_embed_lookup_bf16(const uint16_t* d_embed_bf16,
                              const int32_t* d_tok_ids,
                              uint16_t* d_out_bf16,
                              int M, int hidden, int vocab_size,
                              hipStream_t stream);

void launch_add_bf16_inplace(uint16_t* d_x_bf16,
                             const uint16_t* d_delta_bf16,
                             int total,
                             hipStream_t stream);

void launch_add_f32_to_bf16_inplace(uint16_t* d_x_bf16,
                                    const float* d_delta_f32,
                                    int total,
                                    hipStream_t stream);

void launch_scale_bf16_inplace(uint16_t* d_x_bf16,
                               float scale,
                               int total,
                               hipStream_t stream);

void launch_f32_to_bf16(const float* d_in_f32,
                        uint16_t* d_out_bf16,
                        int total,
                        hipStream_t stream);

void launch_bf16_to_f32(const uint16_t* d_in_bf16,
                        float* d_out_f32,
                        int total,
                        hipStream_t stream);

void launch_rmsnorm_bf16(const uint16_t* d_x_bf16,
                         const uint16_t* d_w_bf16,
                         uint16_t* d_y_bf16,
                         int M, int D, float eps,
                         hipStream_t stream);

void launch_rmsnorm_f32w_bf16(const uint16_t* d_x_bf16,
                              const float* d_w_f32,
                              uint16_t* d_y_bf16,
                              int M, int D, float eps,
                              hipStream_t stream);

void launch_rmsnorm_strided_bf16(const uint16_t* d_x_bf16,
                                 int stride_x, int offset_x,
                                 const uint16_t* d_w_bf16,
                                 uint16_t* d_y_bf16,
                                 int stride_y, int offset_y,
                                 int M, int D, float eps,
                                 hipStream_t stream);

void launch_layernorm_f32(const float* d_x_f32,
                          const float* d_gamma_f32,
                          const float* d_beta_f32,
                          float* d_y_f32,
                          int M, int D, float eps,
                          hipStream_t stream);

void launch_argmax_f32(const float* d_logits_f32,
                       int32_t* d_out_id,
                       int V,
                       hipStream_t stream);

void launch_topk_blocks_f32(const float* d_logits_f32,
                            float* d_out_vals,
                            int32_t* d_out_idxs,
                            int V,
                            int K,
                            int num_blocks,
                            hipStream_t stream);

// ---------------------------------------------------------------------------
// KDA (Kernelized Delta Attention) Kernels (35 of 42 layers)
// ---------------------------------------------------------------------------
void launch_kda_conv1d_silu_step(const uint16_t* d_in_bf16,
                                 const uint16_t* d_w_bf16,
                                 uint16_t* d_conv_state_bf16,
                                 uint16_t* d_out_bf16,
                                 int M, int proj_dim, int kernel_size,
                                 hipStream_t stream);

void launch_kda_conv1d_silu_step_qkv3(const uint16_t* d_in_q_bf16, const uint16_t* d_w_q_bf16,
                                      uint16_t* d_state_q_bf16, uint16_t* d_out_q_bf16,
                                      const uint16_t* d_in_k_bf16, const uint16_t* d_w_k_bf16,
                                      uint16_t* d_state_k_bf16, uint16_t* d_out_k_bf16,
                                      const uint16_t* d_in_v_bf16, const uint16_t* d_w_v_bf16,
                                      uint16_t* d_state_v_bf16, uint16_t* d_out_v_bf16,
                                      int M, int proj_dim, int kernel_size,
                                      hipStream_t stream);

void launch_kda_gate_compute(const float* d_f_f32,
                             const float* d_A_log_f32,
                             const float* d_dt_bias_f32,
                             const float* d_b_f32,
                             float* d_g_f32,
                             float* d_beta_f32,
                             int M, int H, int D_head,
                             int dt_bias_per_head,
                             float lower_bound,
                             hipStream_t stream);

void launch_kda_fused_recurrent(const uint16_t* d_q_bf16,
                                const uint16_t* d_k_bf16,
                                const uint16_t* d_v_bf16,
                                const float* d_g_f32,
                                const float* d_beta_f32,
                                float* d_state_f32,
                                uint16_t* d_out_bf16,
                                int M, int H, int D_head,
                                float q_scale, float norm_eps,
                                hipStream_t stream);

void launch_kda_fused_rmsnorm_gated(const uint16_t* d_o_bf16,
                                    const uint16_t* d_g_proj_bf16,
                                    const float* d_norm_w_f32,
                                    uint16_t* d_out_bf16,
                                    int M, int H, int D_head,
                                    int norm_w_len, float eps,
                                    hipStream_t stream);

// ---------------------------------------------------------------------------
// Gated MLA + 3D M-RoPE Kernels (7 of 42 layers, host-precomputed cos/sin -> TRIG=0)
// ---------------------------------------------------------------------------
void launch_mla_kv_norm_and_cache(const uint16_t* d_kv_a_bf16,
                                  const uint16_t* d_kv_a_norm_w_bf16,
                                  const float* d_cos_f32,
                                  const float* d_sin_f32,
                                  uint16_t* d_kv_cache_f16,
                                  int M, int start_pos,
                                  int kv_lora, int rope_dim,
                                  int rope_interleave, float eps,
                                  hipStream_t stream);

void launch_mla_apply_rope_q(uint16_t* d_q_full_bf16,
                             const float* d_cos_f32,
                             const float* d_sin_f32,
                             int M, int H_local,
                             int q_head_dim, int nope_dim,
                             int rope_dim, int rope_interleave,
                             hipStream_t stream);

void launch_mla_q_abs_project(const uint16_t* d_q_full_bf16,
                              const uint16_t* d_w_uk_f16,
                              float* d_q_abs_f32,
                              int M, int H_local,
                              int q_head_dim, int nope_dim, int kv_lora,
                              hipStream_t stream);

void launch_mla_absorbed_causal(const float* d_q_abs_f32,
                                const uint16_t* d_q_full_bf16,
                                const uint16_t* d_kv_cache_f16,
                                float* d_o_latent_f32,
                                int M, int H_local,
                                int q_head_dim, int nope_dim,
                                int kv_lora, int rope_dim,
                                int start_pos, float attn_scale,
                                hipStream_t stream,
                                float* d_scratch_f32 = nullptr,
                                size_t scratch_elems = 0);

void launch_mla_v_uv_project_and_gate(const float* d_o_latent_f32,
                                      const uint16_t* d_w_uv_f16,
                                      const uint16_t* d_g_proj_bf16,
                                      uint16_t* d_out_bf16,
                                      int M, int H_local,
                                      int kv_lora, int v_dim,
                                      hipStream_t stream);

// ---------------------------------------------------------------------------
// Group-Limited Top-K MoE Router (n_group=8, topk_group=4, top_k=8, scale=2.5)
// ---------------------------------------------------------------------------
void launch_group_limited_topk_router(const float* d_logits_f32,
                                      const float* d_bias_f32,
                                      int32_t* d_topk_ids,
                                      float* d_topk_weights,
                                      int M, int num_experts,
                                      int n_group, int topk_group, int top_k,
                                      float routed_scaling_factor,
                                      hipStream_t stream);

} // namespace lingsante
