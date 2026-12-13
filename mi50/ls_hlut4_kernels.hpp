// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure gfx906 HIP Zero-Scratch (ScratchSize == 0, 0 spills, 0 trig, 0 slc, fdot2 > 0)
// Planar SoA WHT128-HLUT4 MoE (SwiGLU + per-layer swiglu_limit), LDS-Pinned Once-Per-Layer
// WHT128 Decode, Wave64 VGPR-Pinned 32B Centroids, and Lossless BF16/FP16 GEMV Kernels
// for inclusionAI/LingSante-3.1-air-VL. Zero Python anywhere.

#include "../src/ls_hlut4_pack.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace lingsante {

inline constexpr int kMaxGroupTokens = 8;

struct alignas(16) ExpertDispatchGroup {
    int32_t expert;
    int32_t count;
    int32_t rows[kMaxGroupTokens];
    float   weights[kMaxGroupTokens];
    int32_t slots[kMaxGroupTokens];
};

struct alignas(16) LsMoeWorkTile {
    int32_t le;
    int32_t p_beg;
    int32_t cnt;
    int32_t pad;
};

struct alignas(16) LsMoeRoutedPair {
    int32_t row;
    int32_t le;
    float   weight;
    int32_t pad;
};

// WHT128 forward transforms (K multiple of 128)
void launch_wht128_bf16_to_f16(const uint16_t* d_in_bf16, const uint64_t* d_signs,
                               uint16_t* d_out_f16, int M, int K, hipStream_t stream);
void launch_wht128_bf16_to_f16_layer(const uint16_t* d_in_bf16, uint64_t sign_lo, uint64_t sign_hi,
                                     uint16_t* d_out_f16, int M, int K, hipStream_t stream);
void launch_wht128_f16_to_f16(const uint16_t* d_in_f16, const uint64_t* d_signs,
                              uint16_t* d_out_f16, int M, int K, hipStream_t stream);
void launch_wht128_f32_to_f16(const float* d_in_f32, const uint64_t* d_signs,
                              uint16_t* d_out_f16, int M, int K, hipStream_t stream);
void launch_wht128_grouped_f32_to_f16(const float* d_in_f32, const ExpertDispatchGroup* d_groups, int n_groups,
                                      const uint64_t* d_signs, uint16_t* d_out_f16, int K, hipStream_t stream,
                                      int max_c = kMaxGroupTokens);
void launch_wht128_f32_to_f32(const float* d_in_f32, const uint64_t* d_signs,
                              float* d_out_f32, int M, int K, hipStream_t stream);

// Single-expert Planar SoA WHT128-HLUT4 fdot2 GEMV (Wave64 VGPR-pinned 32B centroids)
void launch_hlut4_fdot2_gemv(const uint16_t* d_x_rot_f16,
                             const PackedBlockIndices64* d_q,
                             const uint16_t* d_scales,
                             const MatrixHlut4Header64* d_hdr,
                             float* d_y_f32, int N, int K, hipStream_t stream);

// Decode Grouped MoE (top_k=8)
void launch_build_decode_expert_groups(
    const int32_t* d_topk_ids, const float* d_topk_wts, const int16_t* d_g2l,
    ExpertDispatchGroup* d_groups, int M, int top_k, int max_loc, int max_out_groups,
    hipStream_t stream, int32_t* d_num_groups = nullptr);

// Fused Once-Per-Layer LDS WHT128 + Gate/Up + SwiGLU(limit) + LDS WHT128 + Down Decode Kernel (2 <= M <= 4)
void launch_moe_wht128_lds_pinned_decode(
    const uint16_t* d_norm_bf16,
    const ExpertDispatchGroup* d_groups, const int32_t* d_num_groups, int max_groups,
    const PackedBlockIndices64* d_w1_q, const uint16_t* d_w1_scales, const MatrixHlut4Header64* d_w1_hdr,
    const PackedBlockIndices64* d_w3_q, const uint16_t* d_w3_scales, const MatrixHlut4Header64* d_w3_hdr,
    const PackedBlockIndices64* d_w2_q, const uint16_t* d_w2_scales, const MatrixHlut4Header64* d_w2_hdr,
    float* d_y_acc_f32, int N_inter, int K_in, int N_out, float swiglu_limit, hipStream_t stream);

// N-parallel M==1 MoE Decode Kernels (saturate all 60 MI50 CUs with 0 LDS / fdot2)
void launch_moe_m1_gu_swiglu_f32(
    const uint16_t* d_x_rot_f16,
    const ExpertDispatchGroup* d_groups, const int32_t* d_num_groups, int max_groups,
    const PackedBlockIndices64* d_w1_q, const uint16_t* d_w1_scales, const MatrixHlut4Header64* d_w1_hdr,
    const PackedBlockIndices64* d_w3_q, const uint16_t* d_w3_scales, const MatrixHlut4Header64* d_w3_hdr,
    float* d_z_f32, int N_inter, int K_in, float swiglu_limit, hipStream_t stream);

void launch_wht128_grouped_m1_f32_to_f16_layer(
    const float* d_in_f32, const int32_t* d_num_groups, int max_groups,
    uint64_t sign_lo, uint64_t sign_hi,
    uint16_t* d_out_f16, int K, hipStream_t stream);

void launch_moe_m1_down_fdot2(
    const uint16_t* d_z_rot_f16,
    const ExpertDispatchGroup* d_groups, const int32_t* d_num_groups, int max_groups,
    const PackedBlockIndices64* d_w2_q, const uint16_t* d_w2_scales, const MatrixHlut4Header64* d_w2_hdr,
    float* d_y_acc_f32, int N_out, int K_inter, hipStream_t stream);

// Prefill CSR Builder & BM=32 LDS Planar SoA MoE Kernels
void launch_build_expert_csr_prefill(
    const int32_t* d_topk_ids, const float* d_topk_weights, const int16_t* d_g2l,
    int M, int top_k, int max_local_slot, int tile_m, int max_tiles, int max_pairs,
    int32_t* d_csr_counts, LsMoeWorkTile* d_tiles, LsMoeRoutedPair* d_pairs, hipStream_t stream);

void launch_hlut4_soa_grouped_gu_m32_lds(
    const uint16_t* d_x_rot_f16, const int32_t* d_csr_counts,
    const LsMoeWorkTile* d_tiles, const LsMoeRoutedPair* d_pairs,
    const PackedBlockIndices64* d_w1_q, const uint16_t* d_w1_scales, const MatrixHlut4Header64* d_w1_hdr,
    const PackedBlockIndices64* d_w3_q, const uint16_t* d_w3_scales, const MatrixHlut4Header64* d_w3_hdr,
    const MatrixHlut4Header64* d_w2_hdr,
    uint16_t* d_z_rot_f16, int N_inter, int K_in, float swiglu_limit, int max_tiles_grid, hipStream_t stream);

void launch_hlut4_soa_grouped_down_m32_lds(
    const uint16_t* d_z_rot_f16, const int32_t* d_csr_counts,
    const LsMoeWorkTile* d_tiles, const LsMoeRoutedPair* d_pairs,
    const PackedBlockIndices64* d_w2_q, const uint16_t* d_w2_scales, const MatrixHlut4Header64* d_w2_hdr,
    float* d_y_acc_f32, int N_down, int K_inter, int max_tiles_grid, hipStream_t stream);

void launch_unpack_hlut4_to_f16(const PackedBlockIndices64* d_q,
                                const uint16_t* d_scales,
                                const MatrixHlut4Header64* d_hdr,
                                uint16_t* d_out_f16, int N, int K, hipStream_t stream);

// Dense / Shared-Expert SwiGLU + swiglu_limit
void launch_swiglu_bf16(const uint16_t* d_gate_bf16, const uint16_t* d_up_bf16,
                        uint16_t* d_out_bf16, int M, int N, float swiglu_limit, hipStream_t stream);
void launch_swiglu_f16(const uint16_t* d_gate_f16, const uint16_t* d_up_f16,
                       uint16_t* d_out_f16, int M, int N, float swiglu_limit, hipStream_t stream);
void launch_swiglu_f32(const float* d_gate_f32, const float* d_up_f32,
                       float* d_out_f32, int M, int N, float swiglu_limit, hipStream_t stream);

// Lossless BF16 / FP16 GEMV & type conversions
void launch_bf16_to_f16(const uint16_t* d_in_bf16, uint16_t* d_out_f16, int total, hipStream_t stream);
void launch_f16_to_bf16(const uint16_t* d_in_f16, uint16_t* d_out_bf16, int total, hipStream_t stream);
void launch_f16_to_f32(const uint16_t* d_in_f16, float* d_out_f32, int total, hipStream_t stream);
void launch_bf16_gemv_bf16(const uint16_t* d_x_bf16, const uint16_t* d_w_bf16,
                           uint16_t* d_y_bf16, int M, int N, int K, hipStream_t stream);
void launch_bf16_gemv_bf16_qkv3(const uint16_t* d_x_bf16,
                                const uint16_t* d_wq_bf16, uint16_t* d_yq_bf16,
                                const uint16_t* d_wk_bf16, uint16_t* d_yk_bf16,
                                const uint16_t* d_wv_bf16, uint16_t* d_yv_bf16,
                                int N, int K, hipStream_t stream);
void launch_bf16_gu_swiglu_bf16(const uint16_t* d_x_bf16,
                                const uint16_t* d_wg_bf16,
                                const uint16_t* d_wu_bf16,
                                uint16_t* d_out_bf16,
                                int N, int K, float swiglu_limit, hipStream_t stream);
void launch_bf16_gemv_f32(const uint16_t* d_x_bf16, const uint16_t* d_w_bf16,
                          float* d_y_f32, int M, int N, int K, hipStream_t stream);
void launch_bf16_f32w_gemv_f32(const uint16_t* d_x_bf16, const float* d_w_f32,
                               float* d_y_f32, int M, int N, int K, hipStream_t stream);
void launch_bf16x_f16w_gemv_bf16(const uint16_t* d_x_bf16, const uint16_t* d_w_f16,
                                 uint16_t* d_y_bf16, int M, int N, int K, hipStream_t stream);
void launch_bf16x_f16w_gemv_f32(const uint16_t* d_x_bf16, const uint16_t* d_w_f16,
                                float* d_y_f32, int M, int N, int K, hipStream_t stream);

} // namespace lingsante
