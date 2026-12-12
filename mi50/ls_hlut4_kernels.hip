// SPDX-License-Identifier: Apache-2.0
// Pure gfx906 HIP Zero-Scratch (ScratchSize == 0) Packed v_dot2_f32_f16 (fdot2) Planar SoA
// WHT128-HLUT4 Kernels with LDS-Pinned Once-Per-Layer WHT128, Wave64 VGPR-Pinned 32B Centroids,
// and Exact SwiGLU + Per-Layer swiglu_limit Clamping for inclusionAI/LingSante-3.1-air-VL.
// Zero s_lut256 LDS table, zero VGPR/SGPR spills, zero device trig, zero slc.

#include "ls_hlut4_kernels.hpp"
#include <hip/hip_fp16.h>
#include <type_traits>

namespace lingsante {
namespace {

typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t d_f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ float d_f16_to_f32(uint16_t h) {
    __half hv = *reinterpret_cast<const __half*>(&h);
    return __half2float(hv);
}

__device__ __forceinline__ uint16_t d_f32_to_f16(float x) {
    __half hv = __float2half(x);
    return *reinterpret_cast<const uint16_t*>(&hv);
}

__device__ __forceinline__ f16x2_t d_pack_f16x2(uint16_t a, uint16_t b) {
    uint32_t u = uint32_t(a) | (uint32_t(b) << 16);
    union { uint32_t u32; f16x2_t v; } cvt;
    cvt.u32 = u;
    return cvt.v;
}

__device__ __forceinline__ f16x2_t d_u32_to_f16x2(uint32_t u) {
    union { uint32_t u32; f16x2_t v; } cvt;
    cvt.u32 = u;
    return cvt.v;
}

__device__ __forceinline__ float d_fdot2_u32(uint32_t a, uint32_t b, float acc) {
    return __builtin_amdgcn_fdot2(d_u32_to_f16x2(a), d_u32_to_f16x2(b), acc, false);
}

__device__ __forceinline__ f16x2_t d_splat_f16x2_scaled(uint16_t h, float mult) {
    const float v = d_f16_to_f32(h) * mult;
    const uint16_t hs = d_f32_to_f16(v);
    return d_pack_f16x2(hs, hs);
}

__device__ __forceinline__ uint32_t d_f16x2_mul_u32(uint32_t ab_u32, f16x2_t sc) {
    const f16x2_t res = d_u32_to_f16x2(ab_u32) * sc;
    union { f16x2_t v; uint32_t u32; } cvt;
    cvt.v = res;
    return cvt.u32;
}

// Pin 32B centroids_fp16[16] from MatrixHlut4Header64 into 8 Wave64 registers (p0..p7)
__device__ __forceinline__ void d_load_c16_vgpr(
    const MatrixHlut4Header64* __restrict__ hdr,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3,
    uint32_t& p4, uint32_t& p5, uint32_t& p6, uint32_t& p7)
{
    const uint4 v0 = reinterpret_cast<const uint4*>(hdr->centroids_fp16)[0];
    const uint4 v1 = reinterpret_cast<const uint4*>(hdr->centroids_fp16)[1];
    p0 = v0.x; p1 = v0.y; p2 = v0.z; p3 = v0.w;
    p4 = v1.x; p5 = v1.y; p6 = v1.z; p7 = v1.w;
}

// Register-only monotonic 0..15 nibble lookup into packed f16x2 (zero LDS, zero scratch)
__device__ __forceinline__ uint32_t d_pick_c16(
    uint32_t n,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    uint32_t p4, uint32_t p5, uint32_t p6, uint32_t p7)
{
    const uint32_t a0 = (n & 2u) ? p1 : p0;
    const uint32_t a1 = (n & 2u) ? p3 : p2;
    const uint32_t a2 = (n & 2u) ? p5 : p4;
    const uint32_t a3 = (n & 2u) ? p7 : p6;
    const uint32_t b0 = (n & 4u) ? a1 : a0;
    const uint32_t b1 = (n & 4u) ? a3 : a2;
    const uint32_t pair = (n & 8u) ? b1 : b0;
    return (n & 1u) ? (pair >> 16) : (pair & 0xFFFFu);
}

__device__ __forceinline__ uint32_t d_decode_pair_c16(
    uint32_t n_lo, uint32_t n_hi,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    uint32_t p4, uint32_t p5, uint32_t p6, uint32_t p7)
{
    return d_pick_c16(n_lo, p0, p1, p2, p3, p4, p5, p6, p7) |
           (d_pick_c16(n_hi, p0, p1, p2, p3, p4, p5, p6, p7) << 16);
}

// Exact LingSante SwiGLU with per-layer swiglu_limit clamping (0 = unclamped)
__device__ __forceinline__ float d_swiglu_clamp(float g, float u, float swiglu_limit) {
    float g_val = g / (1.0f + __expf(-g));
    float u_val = u;
    if (swiglu_limit > 0.0f) {
        g_val = fminf(g_val, swiglu_limit);
        u_val = fmaxf(-swiglu_limit, fminf(u_val, swiglu_limit));
    }
    return g_val * u_val;
}

__device__ __forceinline__ float d_reduce4_dpp(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true));
    return v;
}

__device__ __forceinline__ float d_reduce16_dpp(float v) {
    v = d_reduce4_dpp(v);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 8, 64);
    return v;
}

__device__ __forceinline__ float d_warp_sum64(float v) {
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) v += __shfl_xor(v, off, 64);
    return v;
}

// ---- WHT128 Shared Kernels ----
__device__ __forceinline__ void d_wht128_shared(float* s_x, int tid, uint64_t s0, uint64_t s1, bool has_signs) {
    constexpr float kInvSqrt128 = 0.08838834764831844655f;
    if (has_signs) {
        const uint64_t sw = (tid < 64) ? s0 : s1;
        if ((sw >> (tid & 63)) & 1ULL) s_x[tid] = -s_x[tid];
    }
    __syncthreads();
    #pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        const float a = s_x[tid];
        const float b = s_x[tid ^ len];
        __syncthreads();
        s_x[tid] = (tid & len) ? (b - a) : (a + b);
        __syncthreads();
    }
    s_x[tid] *= kInvSqrt128;
}

__global__ __launch_bounds__(128, 8)
void k_wht128_bf16_to_f16(const uint16_t* __restrict__ in_bf16,
                          const uint64_t* __restrict__ signs,
                          uint16_t* __restrict__ out_f16, int K) {
    __shared__ float s_x[128];
    const int blk = int(blockIdx.x), row = int(blockIdx.y), tid = int(threadIdx.x);
    const int idx = row * K + blk * 128 + tid;
    s_x[tid] = d_bf16_to_f32(in_bf16[idx]);
    const uint64_t s0 = signs ? signs[blk * 2] : 0ULL;
    const uint64_t s1 = signs ? signs[blk * 2 + 1] : 0ULL;
    d_wht128_shared(s_x, tid, s0, s1, signs != nullptr);
    out_f16[idx] = d_f32_to_f16(s_x[tid]);
}

__global__ __launch_bounds__(128, 8)
void k_wht128_bf16_to_f16_layer(const uint16_t* __restrict__ in_bf16,
                                uint64_t sign_lo, uint64_t sign_hi,
                                uint16_t* __restrict__ out_f16, int K) {
    __shared__ float s_x[128];
    const int blk = int(blockIdx.x), row = int(blockIdx.y), tid = int(threadIdx.x);
    const int idx = row * K + blk * 128 + tid;
    s_x[tid] = d_bf16_to_f32(in_bf16[idx]);
    d_wht128_shared(s_x, tid, sign_lo, sign_hi, true);
    out_f16[idx] = d_f32_to_f16(s_x[tid]);
}

__global__ __launch_bounds__(128, 8)
void k_wht128_f16_to_f16(const uint16_t* __restrict__ in_f16,
                         const uint64_t* __restrict__ signs,
                         uint16_t* __restrict__ out_f16, int K) {
    __shared__ float s_x[128];
    const int blk = int(blockIdx.x), row = int(blockIdx.y), tid = int(threadIdx.x);
    const int idx = row * K + blk * 128 + tid;
    s_x[tid] = d_f16_to_f32(in_f16[idx]);
    const uint64_t s0 = signs ? signs[blk * 2] : 0ULL;
    const uint64_t s1 = signs ? signs[blk * 2 + 1] : 0ULL;
    d_wht128_shared(s_x, tid, s0, s1, signs != nullptr);
    out_f16[idx] = d_f32_to_f16(s_x[tid]);
}

__global__ __launch_bounds__(128, 8)
void k_wht128_f32_to_f16(const float* __restrict__ in_f32,
                         const uint64_t* __restrict__ signs,
                         uint16_t* __restrict__ out_f16, int K) {
    __shared__ float s_x[128];
    const int blk = int(blockIdx.x), row = int(blockIdx.y), tid = int(threadIdx.x);
    const int idx = row * K + blk * 128 + tid;
    s_x[tid] = in_f32[idx];
    const uint64_t s0 = signs ? signs[blk * 2] : 0ULL;
    const uint64_t s1 = signs ? signs[blk * 2 + 1] : 0ULL;
    d_wht128_shared(s_x, tid, s0, s1, signs != nullptr);
    out_f16[idx] = d_f32_to_f16(s_x[tid]);
}

__global__ __launch_bounds__(128, 8)
void k_wht128_grouped_f32_to_f16(const float* __restrict__ in_f32,
                                 const ExpertDispatchGroup* __restrict__ groups,
                                 const uint64_t* __restrict__ signs,
                                 uint16_t* __restrict__ out_f16, int K, int max_c) {
    const int y = int(blockIdx.y);
    const int g_idx = y / max_c;
    const int c     = y - g_idx * max_c;
    if (c >= groups[g_idx].count) return;
    __shared__ float s_x[128];
    const int blk = int(blockIdx.x), tid = int(threadIdx.x);
    const int row = g_idx * kMaxGroupTokens + c;
    const int idx = row * K + blk * 128 + tid;
    s_x[tid] = in_f32[idx];
    const uint64_t s0 = signs ? signs[blk * 2] : 0ULL;
    const uint64_t s1 = signs ? signs[blk * 2 + 1] : 0ULL;
    d_wht128_shared(s_x, tid, s0, s1, signs != nullptr);
    out_f16[idx] = d_f32_to_f16(s_x[tid]);
}

__global__ __launch_bounds__(128, 8)
void k_wht128_f32_to_f32(const float* __restrict__ in_f32,
                         const uint64_t* __restrict__ signs,
                         float* __restrict__ out_f32, int K) {
    __shared__ float s_x[128];
    const int blk = int(blockIdx.x), row = int(blockIdx.y), tid = int(threadIdx.x);
    const int idx = row * K + blk * 128 + tid;
    s_x[tid] = in_f32[idx];
    const uint64_t s0 = signs ? signs[blk * 2] : 0ULL;
    const uint64_t s1 = signs ? signs[blk * 2 + 1] : 0ULL;
    d_wht128_shared(s_x, tid, s0, s1, signs != nullptr);
    out_f32[idx] = s_x[tid];
}

// ---- Single-Expert Planar SoA WHT128-HLUT4 fdot2 GEMV (Wave64 VGPR-pinned 32B centroids) ----
__global__ __launch_bounds__(128, 4)
void k_hlut4_fdot2_gemv(const uint16_t* __restrict__ x_rot_f16,
                        const PackedBlockIndices64* __restrict__ d_q,
                        const uint16_t* __restrict__ d_scales,
                        const MatrixHlut4Header64* __restrict__ d_hdr,
                        float* __restrict__ y_f32, int N, int K) {
    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    d_load_c16_vgpr(d_hdr, p0, p1, p2, p3, p4, p5, p6, p7);

    const int tid = int(threadIdx.x);
    const int lr = tid >> 4;
    const int w16 = tid & 15;
    const int row = int(blockIdx.x) * 8 + lr;
    if (row >= N) return;

    const int nblk = K >> 7;
    const PackedBlockIndices64* __restrict__ q_row = d_q + size_t(row) * size_t(nblk);
    const uint16_t* __restrict__ s_row = d_scales + size_t(row) * size_t(nblk);
    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(x_rot_f16);

    float acc = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        const uint32_t w = q_row[b].nibbles[w16];
        const float sig = d_f16_to_f32(s_row[b]);
        const uint4 xv4 = x_u4[b * 16 + w16];
        float loc = 0.0f;
        loc = d_fdot2_u32(d_decode_pair_c16(w & 0xFu, (w >> 4) & 0xFu, p0,p1,p2,p3,p4,p5,p6,p7), xv4.x, loc);
        loc = d_fdot2_u32(d_decode_pair_c16((w >> 8) & 0xFu, (w >> 12) & 0xFu, p0,p1,p2,p3,p4,p5,p6,p7), xv4.y, loc);
        loc = d_fdot2_u32(d_decode_pair_c16((w >> 16) & 0xFu, (w >> 20) & 0xFu, p0,p1,p2,p3,p4,p5,p6,p7), xv4.z, loc);
        loc = d_fdot2_u32(d_decode_pair_c16((w >> 24) & 0xFu, (w >> 28) & 0xFu, p0,p1,p2,p3,p4,p5,p6,p7), xv4.w, loc);
        acc = fmaf(loc, sig, acc);
    }
    acc = d_reduce16_dpp(acc);
    if (w16 == 0) y_f32[row] = acc;
}

// ---- Decode Device-Side Group Builder (M <= 8, top_k = 8) ----
__global__ __launch_bounds__(64, 2)
void k_build_decode_expert_groups(
    const int32_t* __restrict__ d_topk_ids,
    const float*   __restrict__ d_topk_wts,
    const int16_t* __restrict__ d_g2l,
    ExpertDispatchGroup* __restrict__ d_groups,
    int M, int top_k, int max_loc, int max_out_groups,
    int32_t* __restrict__ d_num_groups)
{
    if (threadIdx.x != 0) return;
    int ng = 0;
    const int total_pairs = M * top_k;
    for (int i = 0; i < total_pairs; ++i) {
        const int32_t gid = d_topk_ids[i];
        if (gid < 0) continue;
        const int16_t le = d_g2l[gid];
        if (le < 0 || int(le) >= max_loc) continue;

        const int row = i / top_k;
        const int slot = i - row * top_k;
        const float wt = d_topk_wts[i];

        int found = -1;
        for (int g = 0; g < ng; ++g) {
            if (d_groups[g].expert == int32_t(le) && d_groups[g].count < kMaxGroupTokens) {
                found = g;
                break;
            }
        }
        if (found >= 0) {
            const int c = d_groups[found].count++;
            d_groups[found].rows[c]    = row;
            d_groups[found].weights[c] = wt;
            d_groups[found].slots[c]   = slot;
        } else if (ng < max_out_groups) {
            d_groups[ng].expert     = int32_t(le);
            d_groups[ng].count      = 1;
            d_groups[ng].rows[0]    = row;
            d_groups[ng].weights[0] = wt;
            d_groups[ng].slots[0]   = slot;
            ++ng;
        }
    }
    for (int g = ng; g < max_out_groups; ++g) {
        d_groups[g].expert = -1;
        d_groups[g].count  = 0;
    }
    if (d_num_groups != nullptr) d_num_groups[0] = ng;
}

// ---- Fused Once-Per-Layer LDS WHT128 + Gate/Up + SwiGLU(limit) + LDS WHT128 + Down Decode Kernel ----
// Pins x_hat[M<=4][2560], z_hat[M<=4][768], and 32B centroids_fp16[16] in LDS / Wave64 VGPRs.
// Eliminates d_x_rot_f16, d_z_rot_f16, d_y_slots global memory round-trips and s_lut256.
__global__ __launch_bounds__(256, 2)
void k_moe_wht128_lds_pinned_decode(
    const uint16_t* __restrict__ d_norm_bf16,
    const ExpertDispatchGroup* __restrict__ d_groups,
    const int32_t* __restrict__ d_num_groups,
    const PackedBlockIndices64* __restrict__ d_w1_q,
    const uint16_t* __restrict__ d_w1_scales,
    const MatrixHlut4Header64* __restrict__ d_w1_hdr,
    const PackedBlockIndices64* __restrict__ d_w3_q,
    const uint16_t* __restrict__ d_w3_scales,
    const MatrixHlut4Header64* __restrict__ d_w3_hdr,
    const PackedBlockIndices64* __restrict__ d_w2_q,
    const uint16_t* __restrict__ d_w2_scales,
    const MatrixHlut4Header64* __restrict__ d_w2_hdr,
    float* __restrict__ d_y_acc_f32,
    int N_inter, int K_in, int N_out, float swiglu_limit)
{
    const int g_idx = int(blockIdx.x);
    if (d_num_groups != nullptr && g_idx >= d_num_groups[0]) return;
    const ExpertDispatchGroup* __restrict__ grp = d_groups + g_idx;
    const int expert = grp->expert;
    const int raw_cnt = grp->count;
    const int n_tok = (raw_cnt > 4) ? 4 : raw_cnt;
    if (expert < 0 || n_tok <= 0) return;

    __shared__ uint16_t s_x_hat[4][2560];
    __shared__ float    s_wht_f32[3072];
    __shared__ uint16_t s_z_hat[4][768];
    __shared__ int32_t  s_grp_rows[4];
    __shared__ float    s_grp_wts[4];

    const int tid = int(threadIdx.x);
    if (tid < 4) {
        s_grp_rows[tid] = (tid < n_tok) ? grp->rows[tid] : 0;
        s_grp_wts[tid]  = (tid < n_tok) ? grp->weights[tid] : 0.0f;
    }
    __syncthreads();

    const int g128 = tid >> 7;
    const int l128 = tid & 127;
    const int lane = tid & 63;
    const int rg   = tid >> 4;
    const int w16  = tid & 15;
    constexpr float kInvSqrt128 = 0.08838834764831844655f;

    const MatrixHlut4Header64* __restrict__ hdr_w1 = d_w1_hdr + expert;
    const MatrixHlut4Header64* __restrict__ hdr_w3 = d_w3_hdr + expert;
    const MatrixHlut4Header64* __restrict__ hdr_w2 = d_w2_hdr + expert;

    const uint64_t slo_in = hdr_w1->sign_seed_lo;
    const uint64_t shi_in = hdr_w1->sign_seed_hi;
    const int nblk_in = K_in >> 7;
    const int nblk_it = N_inter >> 7;

    // 1. Run 7-stage WHT128 in LDS/Wave64-registers ONCE per token in this group -> pin s_x_hat[c]
    for (int c = 0; c < n_tok; ++c) {
        const uint16_t* __restrict__ x_row = d_norm_bf16 + size_t(s_grp_rows[c]) * size_t(K_in);
        for (int b0 = 0; b0 < nblk_in; b0 += 2) {
            const int b = b0 + g128;
            float v = 0.0f;
            if (b < nblk_in) {
                v = d_bf16_to_f32(x_row[size_t(b) * 128u + size_t(l128)]);
                const uint64_t sw = (l128 < 64) ? slo_in : shi_in;
                if ((sw >> lane) & 1ULL) v = -v;
                #pragma unroll
                for (int len = 1; len <= 32; len <<= 1) {
                    const float p = __shfl_xor(v, len, 64);
                    v = (lane & len) ? (p - v) : (v + p);
                }
                s_wht_f32[size_t(g128) * 128u + size_t(l128)] = v;
            }
            __syncthreads();
            if (b < nblk_in) {
                const float p = s_wht_f32[size_t(g128) * 128u + size_t(l128 ^ 64)];
                const float out = ((l128 & 64) ? (p - v) : (v + p)) * kInvSqrt128;
                s_x_hat[c][size_t(b) * 128u + size_t(l128)] = d_f32_to_f16(out);
            }
            __syncthreads();
        }
    }

    // 2. Gate + Up Planar SoA fdot2 with Wave64 register-pinned 32B centroids + SwiGLU(limit)
    {
        uint32_t gp0,gp1,gp2,gp3,gp4,gp5,gp6,gp7;
        uint32_t up0,up1,up2,up3,up4,up5,up6,up7;
        d_load_c16_vgpr(hdr_w1, gp0,gp1,gp2,gp3,gp4,gp5,gp6,gp7);
        d_load_c16_vgpr(hdr_w3, up0,up1,up2,up3,up4,up5,up6,up7);

        const size_t exp_blk_gu = size_t(N_inter) * size_t(nblk_in);
        const PackedBlockIndices64* __restrict__ w1_q = d_w1_q + size_t(expert) * exp_blk_gu;
        const uint16_t* __restrict__ w1_s = d_w1_scales + size_t(expert) * exp_blk_gu;
        const PackedBlockIndices64* __restrict__ w3_q = d_w3_q + size_t(expert) * exp_blk_gu;
        const uint16_t* __restrict__ w3_s = d_w3_scales + size_t(expert) * exp_blk_gu;

        for (int r0 = 0; r0 < N_inter; r0 += 16) {
            const int row = r0 + rg;
            if (row < N_inter) {
                float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
                float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
                const size_t r_off = size_t(row) * size_t(nblk_in);
                for (int b = 0; b < nblk_in; ++b) {
                    const uint32_t gw = w1_q[r_off + size_t(b)].nibbles[w16];
                    const uint32_t uw = w3_q[r_off + size_t(b)].nibbles[w16];
                    const float sg = d_f16_to_f32(w1_s[r_off + size_t(b)]);
                    const float su = d_f16_to_f32(w3_s[r_off + size_t(b)]);

                    const uint32_t g_w0 = d_decode_pair_c16(gw & 0xFu, (gw >> 4) & 0xFu, gp0,gp1,gp2,gp3,gp4,gp5,gp6,gp7);
                    const uint32_t g_w1 = d_decode_pair_c16((gw >> 8) & 0xFu, (gw >> 12) & 0xFu, gp0,gp1,gp2,gp3,gp4,gp5,gp6,gp7);
                    const uint32_t g_w2 = d_decode_pair_c16((gw >> 16) & 0xFu, (gw >> 20) & 0xFu, gp0,gp1,gp2,gp3,gp4,gp5,gp6,gp7);
                    const uint32_t g_w3 = d_decode_pair_c16((gw >> 24) & 0xFu, (gw >> 28) & 0xFu, gp0,gp1,gp2,gp3,gp4,gp5,gp6,gp7);

                    const uint32_t u_w0 = d_decode_pair_c16(uw & 0xFu, (uw >> 4) & 0xFu, up0,up1,up2,up3,up4,up5,up6,up7);
                    const uint32_t u_w1 = d_decode_pair_c16((uw >> 8) & 0xFu, (uw >> 12) & 0xFu, up0,up1,up2,up3,up4,up5,up6,up7);
                    const uint32_t u_w2 = d_decode_pair_c16((uw >> 16) & 0xFu, (uw >> 20) & 0xFu, up0,up1,up2,up3,up4,up5,up6,up7);
                    const uint32_t u_w3 = d_decode_pair_c16((uw >> 24) & 0xFu, (uw >> 28) & 0xFu, up0,up1,up2,up3,up4,up5,up6,up7);

                    const size_t x_lds_off = size_t(b) * 128u + size_t(w16) * 8u;
                    auto step_gu = [&](int c, float& ag, float& au) {
                        const uint4 xv4 = reinterpret_cast<const uint4*>(&s_x_hat[c][x_lds_off])[0];
                        float lg = d_fdot2_u32(g_w0, xv4.x, 0.0f);
                        lg = d_fdot2_u32(g_w1, xv4.y, lg);
                        lg = d_fdot2_u32(g_w2, xv4.z, lg);
                        lg = d_fdot2_u32(g_w3, xv4.w, lg);
                        ag = fmaf(lg, sg, ag);
                        float lu = d_fdot2_u32(u_w0, xv4.x, 0.0f);
                        lu = d_fdot2_u32(u_w1, xv4.y, lu);
                        lu = d_fdot2_u32(u_w2, xv4.z, lu);
                        lu = d_fdot2_u32(u_w3, xv4.w, lu);
                        au = fmaf(lu, su, au);
                    };
                    step_gu(0, ag0, au0);
                    if (n_tok > 1) step_gu(1, ag1, au1);
                    if (n_tok > 2) step_gu(2, ag2, au2);
                    if (n_tok > 3) step_gu(3, ag3, au3);
                }
                auto emit_gu = [&](int c, float ag, float au) {
                    ag = d_reduce16_dpp(ag);
                    au = d_reduce16_dpp(au);
                    if (w16 == 0) {
                        s_wht_f32[size_t(c) * size_t(N_inter) + size_t(row)] =
                            d_swiglu_clamp(ag, au, swiglu_limit);
                    }
                };
                emit_gu(0, ag0, au0);
                if (n_tok > 1) emit_gu(1, ag1, au1);
                if (n_tok > 2) emit_gu(2, ag2, au2);
                if (n_tok > 3) emit_gu(3, ag3, au3);
            }
        }
    }
    __syncthreads();

    // 3. Run 7-stage WHT128 on intermediate z in LDS -> pin s_z_hat[c]
    const uint64_t slo_it = hdr_w2->sign_seed_lo;
    const uint64_t shi_it = hdr_w2->sign_seed_hi;
    for (int c = 0; c < n_tok; ++c) {
        float* z_f32 = s_wht_f32 + size_t(c) * size_t(N_inter);
        for (int b0 = 0; b0 < nblk_it; b0 += 2) {
            const int b = b0 + g128;
            float v = 0.0f;
            if (b < nblk_it) {
                v = z_f32[size_t(b) * 128u + size_t(l128)];
                const uint64_t sw = (l128 < 64) ? slo_it : shi_it;
                if ((sw >> lane) & 1ULL) v = -v;
                #pragma unroll
                for (int len = 1; len <= 32; len <<= 1) {
                    const float p = __shfl_xor(v, len, 64);
                    v = (lane & len) ? (p - v) : (v + p);
                }
                z_f32[size_t(b) * 128u + size_t(l128)] = v;
            }
            __syncthreads();
            if (b < nblk_it) {
                const float p = z_f32[size_t(b) * 128u + size_t(l128 ^ 64)];
                const float out = ((l128 & 64) ? (p - v) : (v + p)) * kInvSqrt128;
                s_z_hat[c][size_t(b) * 128u + size_t(l128)] = d_f32_to_f16(out);
            }
            __syncthreads();
        }
    }

    // 4. Down Planar SoA fdot2 with Wave64 register-pinned 32B centroids -> atomicAdd into d_y_acc_f32
    {
        uint32_t dp0,dp1,dp2,dp3,dp4,dp5,dp6,dp7;
        d_load_c16_vgpr(hdr_w2, dp0,dp1,dp2,dp3,dp4,dp5,dp6,dp7);

        const size_t exp_blk_dn = size_t(N_out) * size_t(nblk_it);
        const PackedBlockIndices64* __restrict__ w2_q = d_w2_q + size_t(expert) * exp_blk_dn;
        const uint16_t* __restrict__ w2_s = d_w2_scales + size_t(expert) * exp_blk_dn;

        for (int r0 = 0; r0 < N_out; r0 += 16) {
            const int row = r0 + rg;
            if (row < N_out) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                const size_t r_off = size_t(row) * size_t(nblk_it);
                for (int b = 0; b < nblk_it; ++b) {
                    const uint32_t dw = w2_q[r_off + size_t(b)].nibbles[w16];
                    const float sd = d_f16_to_f32(w2_s[r_off + size_t(b)]);

                    const uint32_t d_w0 = d_decode_pair_c16(dw & 0xFu, (dw >> 4) & 0xFu, dp0,dp1,dp2,dp3,dp4,dp5,dp6,dp7);
                    const uint32_t d_w1 = d_decode_pair_c16((dw >> 8) & 0xFu, (dw >> 12) & 0xFu, dp0,dp1,dp2,dp3,dp4,dp5,dp6,dp7);
                    const uint32_t d_w2 = d_decode_pair_c16((dw >> 16) & 0xFu, (dw >> 20) & 0xFu, dp0,dp1,dp2,dp3,dp4,dp5,dp6,dp7);
                    const uint32_t d_w3 = d_decode_pair_c16((dw >> 24) & 0xFu, (dw >> 28) & 0xFu, dp0,dp1,dp2,dp3,dp4,dp5,dp6,dp7);

                    const size_t z_lds_off = size_t(b) * 128u + size_t(w16) * 8u;
                    auto step_dn = [&](int c, float& acc) {
                        const uint4 zv4 = reinterpret_cast<const uint4*>(&s_z_hat[c][z_lds_off])[0];
                        float l = d_fdot2_u32(d_w0, zv4.x, 0.0f);
                        l = d_fdot2_u32(d_w1, zv4.y, l);
                        l = d_fdot2_u32(d_w2, zv4.z, l);
                        l = d_fdot2_u32(d_w3, zv4.w, l);
                        acc = fmaf(l, sd, acc);
                    };
                    step_dn(0, acc0);
                    if (n_tok > 1) step_dn(1, acc1);
                    if (n_tok > 2) step_dn(2, acc2);
                    if (n_tok > 3) step_dn(3, acc3);
                }
                auto emit_dn = [&](int c, float acc) {
                    acc = d_reduce16_dpp(acc);
                    if (w16 == 0) {
                        atomicAdd(&d_y_acc_f32[size_t(s_grp_rows[c]) * size_t(N_out) + size_t(row)],
                                  acc * s_grp_wts[c]);
                    }
                };
                emit_dn(0, acc0);
                if (n_tok > 1) emit_dn(1, acc1);
                if (n_tok > 2) emit_dn(2, acc2);
                if (n_tok > 3) emit_dn(3, acc3);
            }
        }
    }
}

// ---- N-Parallel M==1 MoE Decode Kernels (saturate all 60 MI50 CUs, LDS byte-pair LUT, fdot2) ----
__global__ __launch_bounds__(128, 4)
void k_moe_m1_gu_swiglu_f32(
    const uint16_t* __restrict__ d_x_rot_f16,
    const ExpertDispatchGroup* __restrict__ d_groups,
    const int32_t* __restrict__ d_num_groups,
    const PackedBlockIndices64* __restrict__ d_w1_q,
    const uint16_t* __restrict__ d_w1_scales,
    const MatrixHlut4Header64* __restrict__ d_w1_hdr,
    const PackedBlockIndices64* __restrict__ d_w3_q,
    const uint16_t* __restrict__ d_w3_scales,
    const MatrixHlut4Header64* __restrict__ d_w3_hdr,
    float* __restrict__ d_z_f32,
    int N_inter, int K_in, float swiglu_limit)
{
    const int g_idx = int(blockIdx.y);
    if (d_num_groups != nullptr && g_idx >= d_num_groups[0]) return;
    const ExpertDispatchGroup* __restrict__ grp = d_groups + g_idx;
    const int expert = grp->expert;
    if (expert < 0 || grp->count <= 0) return;

    __shared__ uint32_t s_lut_g[256];
    __shared__ uint32_t s_lut_u[256];
    const int tid = int(threadIdx.x);
    {
        uint32_t gp0,gp1,gp2,gp3,gp4,gp5,gp6,gp7;
        uint32_t up0,up1,up2,up3,up4,up5,up6,up7;
        d_load_c16_vgpr(d_w1_hdr + expert, gp0,gp1,gp2,gp3,gp4,gp5,gp6,gp7);
        d_load_c16_vgpr(d_w3_hdr + expert, up0,up1,up2,up3,up4,up5,up6,up7);
        const uint32_t u0 = uint32_t(tid);
        const uint32_t u1 = u0 + 128u;
        s_lut_g[u0] = d_decode_pair_c16(u0 & 0xFu, u0 >> 4, gp0,gp1,gp2,gp3,gp4,gp5,gp6,gp7);
        s_lut_g[u1] = d_decode_pair_c16(u1 & 0xFu, u1 >> 4, gp0,gp1,gp2,gp3,gp4,gp5,gp6,gp7);
        s_lut_u[u0] = d_decode_pair_c16(u0 & 0xFu, u0 >> 4, up0,up1,up2,up3,up4,up5,up6,up7);
        s_lut_u[u1] = d_decode_pair_c16(u1 & 0xFu, u1 >> 4, up0,up1,up2,up3,up4,up5,up6,up7);
    }
    __syncthreads();

    const int lr  = tid >> 4;
    const int w16 = tid & 15;
    const int row = int(blockIdx.x) * 8 + lr;
    if (row >= N_inter) return;

    const int nblk = K_in >> 7;
    const size_t exp_blk = size_t(N_inter) * size_t(nblk);
    const size_t r_off = size_t(expert) * exp_blk + size_t(row) * size_t(nblk);
    const PackedBlockIndices64* __restrict__ w1_q = d_w1_q + r_off;
    const uint16_t* __restrict__ w1_s = d_w1_scales + r_off;
    const PackedBlockIndices64* __restrict__ w3_q = d_w3_q + r_off;
    const uint16_t* __restrict__ w3_s = d_w3_scales + r_off;
    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(d_x_rot_f16);

    float ag = 0.0f;
    float au = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        const uint32_t gw = w1_q[b].nibbles[w16];
        const uint32_t uw = w3_q[b].nibbles[w16];
        const float sg = d_f16_to_f32(w1_s[b]);
        const float su = d_f16_to_f32(w3_s[b]);
        const uint4 xv4 = x_u4[b * 16 + w16];

        float lg = 0.0f;
        lg = d_fdot2_u32(s_lut_g[gw & 0xFFu],         xv4.x, lg);
        lg = d_fdot2_u32(s_lut_g[(gw >> 8) & 0xFFu],  xv4.y, lg);
        lg = d_fdot2_u32(s_lut_g[(gw >> 16) & 0xFFu], xv4.z, lg);
        lg = d_fdot2_u32(s_lut_g[gw >> 24],           xv4.w, lg);
        ag = fmaf(lg, sg, ag);

        float lu = 0.0f;
        lu = d_fdot2_u32(s_lut_u[uw & 0xFFu],         xv4.x, lu);
        lu = d_fdot2_u32(s_lut_u[(uw >> 8) & 0xFFu],  xv4.y, lu);
        lu = d_fdot2_u32(s_lut_u[(uw >> 16) & 0xFFu], xv4.z, lu);
        lu = d_fdot2_u32(s_lut_u[uw >> 24],           xv4.w, lu);
        au = fmaf(lu, su, au);
    }
    ag = d_reduce16_dpp(ag);
    au = d_reduce16_dpp(au);
    if (w16 == 0) {
        d_z_f32[size_t(g_idx) * size_t(N_inter) + size_t(row)] = d_swiglu_clamp(ag, au, swiglu_limit);
    }
}

__global__ __launch_bounds__(128, 8)
void k_wht128_grouped_m1_f32_to_f16_layer(
    const float* __restrict__ in_f32,
    const int32_t* __restrict__ d_num_groups,
    uint64_t sign_lo, uint64_t sign_hi,
    uint16_t* __restrict__ out_f16, int K)
{
    const int g_idx = int(blockIdx.y);
    if (d_num_groups != nullptr && g_idx >= d_num_groups[0]) return;
    __shared__ float s_x[128];
    const int blk = int(blockIdx.x), tid = int(threadIdx.x);
    const int idx = g_idx * K + blk * 128 + tid;
    s_x[tid] = in_f32[idx];
    d_wht128_shared(s_x, tid, sign_lo, sign_hi, true);
    out_f16[idx] = d_f32_to_f16(s_x[tid]);
}

__global__ __launch_bounds__(128, 4)
void k_moe_m1_down_fdot2(
    const uint16_t* __restrict__ d_z_rot_f16,
    const ExpertDispatchGroup* __restrict__ d_groups,
    const int32_t* __restrict__ d_num_groups,
    int max_groups,
    const PackedBlockIndices64* __restrict__ d_w2_q,
    const uint16_t* __restrict__ d_w2_scales,
    const MatrixHlut4Header64* __restrict__ d_w2_hdr,
    float* __restrict__ d_y_acc_f32,
    int N_out, int K_inter)
{
    const int ng_raw = (d_num_groups != nullptr) ? d_num_groups[0] : max_groups;
    const int ng = (ng_raw < max_groups) ? ng_raw : max_groups;
    if (ng <= 0) return;

    __shared__ uint32_t s_lut[256];
    const int tid = int(threadIdx.x);
    const int lr  = tid >> 4;
    const int w16 = tid & 15;
    const int row = int(blockIdx.x) * 8 + lr;
    const int nblk = K_inter >> 7;

    float total = 0.0f;
    for (int g_idx = 0; g_idx < ng; ++g_idx) {
        const ExpertDispatchGroup* __restrict__ grp = d_groups + g_idx;
        const int expert = grp->expert;
        if (expert < 0 || grp->count <= 0) continue;

        {
            uint32_t dp0,dp1,dp2,dp3,dp4,dp5,dp6,dp7;
            d_load_c16_vgpr(d_w2_hdr + expert, dp0,dp1,dp2,dp3,dp4,dp5,dp6,dp7);
            const uint32_t u0 = uint32_t(tid);
            const uint32_t u1 = u0 + 128u;
            s_lut[u0] = d_decode_pair_c16(u0 & 0xFu, u0 >> 4, dp0,dp1,dp2,dp3,dp4,dp5,dp6,dp7);
            s_lut[u1] = d_decode_pair_c16(u1 & 0xFu, u1 >> 4, dp0,dp1,dp2,dp3,dp4,dp5,dp6,dp7);
        }
        __syncthreads();

        if (row < N_out) {
            const size_t r_off = (size_t(expert) * size_t(N_out) + size_t(row)) * size_t(nblk);
            const PackedBlockIndices64* __restrict__ w2_q = d_w2_q + r_off;
            const uint16_t* __restrict__ w2_s = d_w2_scales + r_off;
            const uint4* __restrict__ z_u4 = reinterpret_cast<const uint4*>(d_z_rot_f16 + size_t(g_idx) * size_t(K_inter));

            float acc = 0.0f;
            for (int b = 0; b < nblk; ++b) {
                const uint32_t dw = w2_q[b].nibbles[w16];
                const float sd = d_f16_to_f32(w2_s[b]);
                const uint4 zv4 = z_u4[b * 16 + w16];
                float loc = 0.0f;
                loc = d_fdot2_u32(s_lut[dw & 0xFFu],         zv4.x, loc);
                loc = d_fdot2_u32(s_lut[(dw >> 8) & 0xFFu],  zv4.y, loc);
                loc = d_fdot2_u32(s_lut[(dw >> 16) & 0xFFu], zv4.z, loc);
                loc = d_fdot2_u32(s_lut[dw >> 24],           zv4.w, loc);
                acc = fmaf(loc, sd, acc);
            }
            acc = d_reduce16_dpp(acc);
            if (w16 == 0) {
                total = fmaf(acc, grp->weights[0], total);
            }
        }
        if (g_idx + 1 < ng) __syncthreads();
    }

    if (w16 == 0 && row < N_out) {
        d_y_acc_f32[row] += total;
    }
}

// ---- Prefill CSR Builder & BM=32 LDS Planar SoA MoE Kernels ----
__global__ __launch_bounds__(256, 2)
void k_build_expert_csr_prefill(
    const int32_t* __restrict__ topk_ids,
    const float*   __restrict__ topk_wts,
    const int16_t* __restrict__ g2l,
    int M, int top_k, int max_local_slot, int tile_m, int max_tiles, int max_pairs,
    int32_t* __restrict__ d_csr_counts,
    LsMoeWorkTile* __restrict__ d_tiles,
    LsMoeRoutedPair* __restrict__ d_pairs)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int total_p = 0;
    int total_t = 0;
    const int n_in = M * top_k;
    for (int le = 0; le < max_local_slot; ++le) {
        const int p0 = total_p;
        for (int i = 0; i < n_in && total_p < max_pairs; ++i) {
            const int32_t gid = topk_ids[i];
            if (gid >= 0 && g2l[gid] == int16_t(le)) {
                d_pairs[total_p++] = LsMoeRoutedPair{i / top_k, le, topk_wts[i], 0};
            }
        }
        const int cnt = total_p - p0;
        for (int s = 0; s < cnt && total_t < max_tiles; s += tile_m) {
            const int c = (cnt - s < tile_m) ? (cnt - s) : tile_m;
            d_tiles[total_t++] = LsMoeWorkTile{le, p0 + s, c, 0};
        }
    }
    d_csr_counts[0] = total_t;
    d_csr_counts[1] = total_p;
}

__global__ __launch_bounds__(256, 2)
void k_hlut4_soa_grouped_gu_m32_lds(
    const uint16_t* __restrict__ x_rot_f16,
    const int32_t* __restrict__ d_csr_counts,
    const LsMoeWorkTile* __restrict__ d_tiles,
    const LsMoeRoutedPair* __restrict__ d_pairs,
    const PackedBlockIndices64* __restrict__ d_w1_q,
    const uint16_t* __restrict__ d_w1_scales,
    const MatrixHlut4Header64* __restrict__ d_w1_hdr,
    const PackedBlockIndices64* __restrict__ d_w3_q,
    const uint16_t* __restrict__ d_w3_scales,
    const MatrixHlut4Header64* __restrict__ d_w3_hdr,
    const MatrixHlut4Header64* __restrict__ d_w2_hdr,
    uint16_t* __restrict__ z_rot_f16,
    int N, int K, float swiglu_limit)
{
    __shared__ int32_t s_rows[32];
    __shared__ union {
        uint4 s_x[32][8];
        float s_wht[2][128];
    } u;
    __shared__ uint4 s_wg[128][8];
    __shared__ uint4 s_wu[128][8];

    const int n_tiles = d_csr_counts[0];
    if (int(blockIdx.y) >= n_tiles) return;

    const int tid = int(threadIdx.x);
    const int blk128 = int(blockIdx.x), n_base = blk128 * 128;
    if (n_base + 127 >= N) return;

    const int nblk_in = K >> 7, k_u4 = K >> 3;
    const size_t exp_blk = size_t(N) * size_t(nblk_in);
    const bool w_is_up = (tid >= 128);
    const int n_loc = tid & 127;
    const int ld_t = tid >> 3, ld_c = tid & 7;
    const int tm = tid >> 7, tn = tid & 127, lane = tid & 63, wid_in_128 = (tid >> 6) & 1;
    const uint4* __restrict__ x_all4 = reinterpret_cast<const uint4*>(x_rot_f16);
    const size_t col_out = size_t(n_base + tn);

    #pragma unroll 1
    for (int tile_id = int(blockIdx.y); tile_id < n_tiles; tile_id += int(gridDim.y)) {
        const LsMoeWorkTile wt = d_tiles[tile_id];
        if (wt.cnt <= 0) continue;

        uint32_t p0,p1,p2,p3,p4,p5,p6,p7;
        d_load_c16_vgpr(w_is_up ? (d_w3_hdr + wt.le) : (d_w1_hdr + wt.le), p0,p1,p2,p3,p4,p5,p6,p7);
        const MatrixHlut4Header64* __restrict__ h_down = d_w2_hdr + wt.le;
        const uint64_t sw_down = (wid_in_128 == 0) ? h_down->sign_seed_lo : h_down->sign_seed_hi;
        const bool neg_sign = ((sw_down >> lane) & 1ULL) != 0ULL;

        const PackedBlockIndices64* __restrict__ w_q_base =
            (w_is_up ? d_w3_q : d_w1_q) + size_t(wt.le) * exp_blk + size_t(n_base + n_loc) * size_t(nblk_in);
        const uint16_t* __restrict__ w_s_base =
            (w_is_up ? d_w3_scales : d_w1_scales) + size_t(wt.le) * exp_blk + size_t(n_base + n_loc) * size_t(nblk_in);

        #pragma unroll 1
        for (int sub = 0; sub < wt.cnt; sub += 32) {
            const int sub_cnt = (wt.cnt - sub < 32) ? (wt.cnt - sub) : 32;
            if (tid < 32) s_rows[tid] = (tid < sub_cnt) ? d_pairs[wt.p_beg + sub + tid].row : -1;
            __syncthreads();

            const int r_ld = s_rows[ld_t];
            const uint4* x_ld_ptr = (r_ld >= 0) ? (x_all4 + size_t(r_ld) * size_t(k_u4) + size_t(ld_c)) : nullptr;

            float ag0=0,ag1=0,ag2=0,ag3=0,ag4=0,ag5=0,ag6=0,ag7=0;
            float ag8=0,ag9=0,ag10=0,ag11=0,ag12=0,ag13=0,ag14=0,ag15=0;
            float au0=0,au1=0,au2=0,au3=0,au4=0,au5=0,au6=0,au7=0;
            float au8=0,au9=0,au10=0,au11=0,au12=0,au13=0,au14=0,au15=0;

            #pragma unroll 1
            for (int kb = 0; kb < nblk_in; ++kb) {
                const PackedBlockIndices64 blk_w = w_q_base[kb];
                const f16x2_t sc = d_splat_f16x2_scaled(w_s_base[kb], 64.0f);

                #pragma unroll 1
                for (int hk = 0; hk < 2; ++hk) {
                    u.s_x[ld_t][ld_c] = x_ld_ptr
                        ? x_ld_ptr[size_t(kb) * 16u + size_t(hk) * 8u]
                        : make_uint4(0u,0u,0u,0u);

                    #pragma unroll
                    for (int w8 = 0; w8 < 8; ++w8) {
                        const uint32_t wq = blk_w.nibbles[hk * 8 + w8];
                        const uint4 dec = make_uint4(
                            d_f16x2_mul_u32(d_decode_pair_c16(wq & 0xFu, (wq >> 4) & 0xFu, p0,p1,p2,p3,p4,p5,p6,p7), sc),
                            d_f16x2_mul_u32(d_decode_pair_c16((wq >> 8) & 0xFu, (wq >> 12) & 0xFu, p0,p1,p2,p3,p4,p5,p6,p7), sc),
                            d_f16x2_mul_u32(d_decode_pair_c16((wq >> 16) & 0xFu, (wq >> 20) & 0xFu, p0,p1,p2,p3,p4,p5,p6,p7), sc),
                            d_f16x2_mul_u32(d_decode_pair_c16((wq >> 24) & 0xFu, (wq >> 28) & 0xFu, p0,p1,p2,p3,p4,p5,p6,p7), sc));
                        if (w_is_up) s_wu[n_loc][w8] = dec;
                        else         s_wg[n_loc][w8] = dec;
                    }
                    __syncthreads();

                    #pragma unroll 1
                    for (int kc = 0; kc < 8; ++kc) {
                        const uint4 wg = s_wg[tn][kc], wu = s_wu[tn][kc];
                        auto mac2 = [&](int r, float& g, float& up) {
                            const uint4 x = u.s_x[r][kc];
                            g  = d_fdot2_u32(x.x, wg.x, g);  g  = d_fdot2_u32(x.y, wg.y, g);
                            g  = d_fdot2_u32(x.z, wg.z, g);  g  = d_fdot2_u32(x.w, wg.w, g);
                            up = d_fdot2_u32(x.x, wu.x, up); up = d_fdot2_u32(x.y, wu.y, up);
                            up = d_fdot2_u32(x.z, wu.z, up); up = d_fdot2_u32(x.w, wu.w, up);
                        };
                        mac2(tm, ag0, au0);
                        if (sub_cnt > 2)  mac2(tm+2,  ag1,  au1);
                        if (sub_cnt > 4)  mac2(tm+4,  ag2,  au2);
                        if (sub_cnt > 6)  mac2(tm+6,  ag3,  au3);
                        if (sub_cnt > 8)  mac2(tm+8,  ag4,  au4);
                        if (sub_cnt > 10) mac2(tm+10, ag5,  au5);
                        if (sub_cnt > 12) mac2(tm+12, ag6,  au6);
                        if (sub_cnt > 14) mac2(tm+14, ag7,  au7);
                        if (sub_cnt > 16) mac2(tm+16, ag8,  au8);
                        if (sub_cnt > 18) mac2(tm+18, ag9,  au9);
                        if (sub_cnt > 20) mac2(tm+20, ag10, au10);
                        if (sub_cnt > 22) mac2(tm+22, ag11, au11);
                        if (sub_cnt > 24) mac2(tm+24, ag12, au12);
                        if (sub_cnt > 26) mac2(tm+26, ag13, au13);
                        if (sub_cnt > 28) mac2(tm+28, ag14, au14);
                        if (sub_cnt > 30) mac2(tm+30, ag15, au15);
                    }
                    __syncthreads();
                }
            }

            auto emit_wht_pair = [&](int p_idx, float gv, float uv) {
                if (p_idx * 2 >= sub_cnt) return;
                const int r_loc = tm + p_idx * 2;
                float v = (r_loc < sub_cnt)
                    ? d_swiglu_clamp(gv * 0.015625f, uv * 0.015625f, swiglu_limit)
                    : 0.0f;
                if (neg_sign) v = -v;
                #pragma unroll
                for (int len = 1; len <= 32; len <<= 1) {
                    const float partner = __shfl_xor(v, len, 64);
                    v = (lane & len) ? (partner - v) : (v + partner);
                }
                u.s_wht[tm][tn] = v;
                __syncthreads();
                if (r_loc < sub_cnt) {
                    const float a = u.s_wht[tm][lane];
                    const float b = u.s_wht[tm][64 + lane];
                    const float y = ((wid_in_128 == 0) ? (a + b) : (a - b)) * 0.08838834764831844f;
                    z_rot_f16[size_t(wt.p_beg + sub + r_loc) * size_t(N) + col_out] = d_f32_to_f16(y);
                }
                __syncthreads();
            };

            emit_wht_pair(0,ag0,au0);   emit_wht_pair(1,ag1,au1);
            emit_wht_pair(2,ag2,au2);   emit_wht_pair(3,ag3,au3);
            emit_wht_pair(4,ag4,au4);   emit_wht_pair(5,ag5,au5);
            emit_wht_pair(6,ag6,au6);   emit_wht_pair(7,ag7,au7);
            emit_wht_pair(8,ag8,au8);   emit_wht_pair(9,ag9,au9);
            emit_wht_pair(10,ag10,au10); emit_wht_pair(11,ag11,au11);
            emit_wht_pair(12,ag12,au12); emit_wht_pair(13,ag13,au13);
            emit_wht_pair(14,ag14,au14); emit_wht_pair(15,ag15,au15);
        }
    }
}

__global__ __launch_bounds__(256, 3)
void k_hlut4_soa_grouped_down_m32_lds(
    const uint16_t* __restrict__ z_rot_f16,
    const int32_t* __restrict__ d_csr_counts,
    const LsMoeWorkTile* __restrict__ d_tiles,
    const LsMoeRoutedPair* __restrict__ d_pairs,
    const PackedBlockIndices64* __restrict__ d_w2_q,
    const uint16_t* __restrict__ d_w2_scales,
    const MatrixHlut4Header64* __restrict__ d_w2_hdr,
    float* __restrict__ y_acc_f32,
    int N_down, int K_inter)
{
    __shared__ int32_t s_rows[32];
    __shared__ float   s_wts[32];
    __shared__ uint4   s_z[32][8];
    __shared__ uint4   s_wd[64][8];

    const int n_tiles = d_csr_counts[0];
    if (int(blockIdx.y) >= n_tiles) return;

    const int tid = int(threadIdx.x);
    const int row0 = int(blockIdx.x) * 64;
    if (row0 >= N_down) return;
    const bool has_hi32 = (row0 + 32 < N_down);

    const int nblk_it = K_inter >> 7, k_u4 = K_inter >> 3;
    const size_t exp_blk = size_t(N_down) * size_t(nblk_it);
    const int ld_t = tid >> 3, ld_c = tid & 7;
    const int wr = tid >> 2, wc4 = tid & 3;
    const int tm = tid >> 5, tn = tid & 31;
    const uint4* __restrict__ z_all4 = reinterpret_cast<const uint4*>(z_rot_f16);

    #pragma unroll 1
    for (int tile_id = int(blockIdx.y); tile_id < n_tiles; tile_id += int(gridDim.y)) {
        const LsMoeWorkTile wt = d_tiles[tile_id];
        if (wt.cnt <= 0) continue;

        uint32_t p0,p1,p2,p3,p4,p5,p6,p7;
        d_load_c16_vgpr(d_w2_hdr + wt.le, p0,p1,p2,p3,p4,p5,p6,p7);
        const bool w_ok = (row0 + wr < N_down);
        const size_t w_row_off = size_t(wt.le) * exp_blk + size_t(row0 + wr) * size_t(nblk_it);

        #pragma unroll 1
        for (int sub = 0; sub < wt.cnt; sub += 32) {
            const int sub_cnt = (wt.cnt - sub < 32) ? (wt.cnt - sub) : 32;
            if (tid < 32) {
                if (tid < sub_cnt) {
                    const LsMoeRoutedPair pr = d_pairs[wt.p_beg + sub + tid];
                    s_rows[tid] = pr.row; s_wts[tid] = pr.weight;
                } else {
                    s_rows[tid] = -1; s_wts[tid] = 0.0f;
                }
            }
            __syncthreads();

            const uint4* z_ld_ptr = (ld_t < sub_cnt)
                ? (z_all4 + size_t(wt.p_beg + sub + ld_t) * size_t(k_u4) + size_t(ld_c))
                : nullptr;

            float a0_0=0,a0_1=0,a0_2=0,a0_3=0, a1_0=0,a1_1=0,a1_2=0,a1_3=0;
            #pragma unroll 1
            for (int kb = 0; kb < nblk_it; ++kb) {
                const uint32_t* __restrict__ nib_ptr = w_ok ? d_w2_q[w_row_off + size_t(kb)].nibbles : nullptr;
                const f16x2_t sc = w_ok ? d_splat_f16x2_scaled(d_w2_scales[w_row_off + size_t(kb)], 64.0f) : d_pack_f16x2(0,0);

                #pragma unroll 1
                for (int hk = 0; hk < 2; ++hk) {
                    s_z[ld_t][ld_c] = z_ld_ptr ? z_ld_ptr[size_t(kb) * 16u + size_t(hk) * 8u] : make_uint4(0u,0u,0u,0u);
                    if (w_ok) {
                        #pragma unroll
                        for (int pass = 0; pass < 2; ++pass) {
                            const int w8 = pass * 4 + wc4;
                            const uint32_t wq = nib_ptr[hk * 8 + w8];
                            s_wd[wr][w8] = make_uint4(
                                d_f16x2_mul_u32(d_decode_pair_c16(wq & 0xFu, (wq >> 4) & 0xFu, p0,p1,p2,p3,p4,p5,p6,p7), sc),
                                d_f16x2_mul_u32(d_decode_pair_c16((wq >> 8) & 0xFu, (wq >> 12) & 0xFu, p0,p1,p2,p3,p4,p5,p6,p7), sc),
                                d_f16x2_mul_u32(d_decode_pair_c16((wq >> 16) & 0xFu, (wq >> 20) & 0xFu, p0,p1,p2,p3,p4,p5,p6,p7), sc),
                                d_f16x2_mul_u32(d_decode_pair_c16((wq >> 24) & 0xFu, (wq >> 28) & 0xFu, p0,p1,p2,p3,p4,p5,p6,p7), sc));
                        }
                    }
                    __syncthreads();

                    #pragma unroll 1
                    for (int kc = 0; kc < 8; ++kc) {
                        const uint4 w0 = s_wd[tn][kc];
                        const uint4 w1 = has_hi32 ? s_wd[32 + tn][kc] : make_uint4(0u,0u,0u,0u);
                        auto mac_row = [&](int r, float& o0, float& o1) {
                            const uint4 z = s_z[r][kc];
                            o0 = d_fdot2_u32(z.x, w0.x, o0); o0 = d_fdot2_u32(z.y, w0.y, o0);
                            o0 = d_fdot2_u32(z.z, w0.z, o0); o0 = d_fdot2_u32(z.w, w0.w, o0);
                            if (has_hi32) {
                                o1 = d_fdot2_u32(z.x, w1.x, o1); o1 = d_fdot2_u32(z.y, w1.y, o1);
                                o1 = d_fdot2_u32(z.z, w1.z, o1); o1 = d_fdot2_u32(z.w, w1.w, o1);
                            }
                        };
                        mac_row(tm, a0_0, a1_0);
                        if (sub_cnt > 8)  mac_row(tm + 8,  a0_1, a1_1);
                        if (sub_cnt > 16) mac_row(tm + 16, a0_2, a1_2);
                        if (sub_cnt > 24) mac_row(tm + 24, a0_3, a1_3);
                    }
                    __syncthreads();
                }
            }

            auto add_out = [&](int r_loc, float v0, float v1) {
                if (r_loc >= sub_cnt) return;
                const int row = s_rows[r_loc];
                if (row < 0) return;
                const float wt_scale = s_wts[r_loc] * 0.015625f;
                atomicAdd(&y_acc_f32[size_t(row) * size_t(N_down) + size_t(row0 + tn)], v0 * wt_scale);
                if (has_hi32) {
                    atomicAdd(&y_acc_f32[size_t(row) * size_t(N_down) + size_t(row0 + 32 + tn)], v1 * wt_scale);
                }
            };
            add_out(tm,      a0_0, a1_0);
            add_out(tm + 8,  a0_1, a1_1);
            add_out(tm + 16, a0_2, a1_2);
            add_out(tm + 24, a0_3, a1_3);
        }
    }
}

__global__ __launch_bounds__(128, 4)
void k_unpack_hlut4_to_f16(const PackedBlockIndices64* __restrict__ d_q,
                            const uint16_t* __restrict__ d_scales,
                            const MatrixHlut4Header64* __restrict__ d_hdr,
                            uint16_t* __restrict__ out_f16, int N, int K) {
    uint32_t p0,p1,p2,p3,p4,p5,p6,p7;
    d_load_c16_vgpr(d_hdr, p0,p1,p2,p3,p4,p5,p6,p7);
    const int tid = int(threadIdx.x);
    const int lr = tid >> 4;
    const int w16 = tid & 15;
    const int row = int(blockIdx.x) * 8 + lr;
    const int blk = int(blockIdx.y);
    const int nblk = K >> 7;
    if (row >= N || blk >= nblk) return;

    const size_t idx = size_t(row) * size_t(nblk) + size_t(blk);
    const uint32_t w = d_q[idx].nibbles[w16];
    const float sig = d_f16_to_f32(d_scales[idx]);
    uint16_t* __restrict__ dst = out_f16 + size_t(row) * size_t(K) + size_t(blk) * 128u + size_t(w16) * 8u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t nib = (w >> (i * 4)) & 0xFu;
        const uint16_t c16 = uint16_t(d_pick_c16(nib, p0,p1,p2,p3,p4,p5,p6,p7));
        dst[i] = d_f32_to_f16(d_f16_to_f32(c16) * sig);
    }
}

// ---- Dense / Shared-Expert SwiGLU + swiglu_limit ----
__global__ __launch_bounds__(256, 8)
void k_swiglu_bf16(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u,
                   uint16_t* __restrict__ o, int total, float lim) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < total) o[i] = d_f32_to_bf16(d_swiglu_clamp(d_bf16_to_f32(g[i]), d_bf16_to_f32(u[i]), lim));
}

__global__ __launch_bounds__(256, 8)
void k_swiglu_f16(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u,
                  uint16_t* __restrict__ o, int total, float lim) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < total) o[i] = d_f32_to_f16(d_swiglu_clamp(d_f16_to_f32(g[i]), d_f16_to_f32(u[i]), lim));
}

__global__ __launch_bounds__(256, 8)
void k_swiglu_f32(const float* __restrict__ g, const float* __restrict__ u,
                  float* __restrict__ o, int total, float lim) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < total) o[i] = d_swiglu_clamp(g[i], u[i], lim);
}

// ---- Conversions & Lossless BF16/FP16 GEMVs ----
__global__ __launch_bounds__(256, 8)
void k_bf16_to_f16(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int total) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < total) out[i] = d_f32_to_f16(d_bf16_to_f32(in[i]));
}

__global__ __launch_bounds__(256, 8)
void k_f16_to_bf16(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int total) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < total) out[i] = d_f32_to_bf16(d_f16_to_f32(in[i]));
}

__global__ __launch_bounds__(256, 8)
void k_f16_to_f32(const uint16_t* __restrict__ in, float* __restrict__ out, int total) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < total) out[i] = d_f16_to_f32(in[i]);
}

template <typename OutT, bool OutIsBf16>
__global__ __launch_bounds__(256, 4)
void k_bf16_gemv_impl(const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ w_bf16,
                      OutT* __restrict__ y_out, int M, int N, int K) {
    const int warp = int(threadIdx.x) >> 6;
    const int lane = int(threadIdx.x) & 63;
    const int row  = int(blockIdx.x) * 4 + warp;
    if (row >= N) return;
    const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(w_bf16 + size_t(row) * size_t(K));
    const int k8 = K >> 3;
    for (int m = 0; m < M; ++m) {
        const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(x_bf16 + size_t(m) * size_t(K));
        float acc = 0.0f;
        for (int i = lane; i < k8; i += 64) {
            const uint4 xv = x4[i], wv = w4[i];
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.x)),       d_bf16_to_f32(uint16_t(wv.x)),       acc);
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.x >> 16)), d_bf16_to_f32(uint16_t(wv.x >> 16)), acc);
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.y)),       d_bf16_to_f32(uint16_t(wv.y)),       acc);
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.y >> 16)), d_bf16_to_f32(uint16_t(wv.y >> 16)), acc);
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.z)),       d_bf16_to_f32(uint16_t(wv.z)),       acc);
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.z >> 16)), d_bf16_to_f32(uint16_t(wv.z >> 16)), acc);
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.w)),       d_bf16_to_f32(uint16_t(wv.w)),       acc);
            acc = fmaf(d_bf16_to_f32(uint16_t(xv.w >> 16)), d_bf16_to_f32(uint16_t(wv.w >> 16)), acc);
        }
        acc = d_warp_sum64(acc);
        if (lane == 0) {
            if constexpr (OutIsBf16) y_out[size_t(m) * size_t(N) + size_t(row)] = d_f32_to_bf16(acc);
            else                     y_out[size_t(m) * size_t(N) + size_t(row)] = acc;
        }
    }
}

template <typename OutT, bool OutIsBf16>
__global__ __launch_bounds__(256, 4)
void k_bf16_gemv_smalln_impl(const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ w_bf16,
                             OutT* __restrict__ y_out, int N, int K) {
    __shared__ float s_w[4];
    const int row = int(blockIdx.x);
    if (row >= N) return;
    const int tid = int(threadIdx.x);
    const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(w_bf16 + size_t(row) * size_t(K));
    const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(x_bf16);
    const int k8 = K >> 3;
    float acc = 0.0f;
    for (int i = tid; i < k8; i += 256) {
        const uint4 xv = x4[i], wv = w4[i];
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.x)),       d_bf16_to_f32(uint16_t(wv.x)),       acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.x >> 16)), d_bf16_to_f32(uint16_t(wv.x >> 16)), acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.y)),       d_bf16_to_f32(uint16_t(wv.y)),       acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.y >> 16)), d_bf16_to_f32(uint16_t(wv.y >> 16)), acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.z)),       d_bf16_to_f32(uint16_t(wv.z)),       acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.z >> 16)), d_bf16_to_f32(uint16_t(wv.z >> 16)), acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.w)),       d_bf16_to_f32(uint16_t(wv.w)),       acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.w >> 16)), d_bf16_to_f32(uint16_t(wv.w >> 16)), acc);
    }
    acc = d_warp_sum64(acc);
    if ((tid & 63) == 0) s_w[tid >> 6] = acc;
    __syncthreads();
    if (tid == 0) {
        const float sum = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
        if constexpr (OutIsBf16) y_out[row] = d_f32_to_bf16(sum);
        else                     y_out[row] = sum;
    }
}

template <typename OutT, bool OutIsBf16>
__global__ __launch_bounds__(256, 4)
void k_bf16_gemv_lds16_impl(const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ w_bf16,
                            OutT* __restrict__ y_out, int N, int K) {
    __shared__ uint4 s_x4[512];
    const int tid = int(threadIdx.x);
    const int k8 = K >> 3;
    const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(x_bf16);
    for (int i = tid; i < k8; i += 256) s_x4[i] = x4[i];
    __syncthreads();

    const int lr  = tid >> 4;
    const int w16 = tid & 15;
    const int row = int(blockIdx.x) * 16 + lr;
    if (row >= N) return;

    const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(w_bf16 + size_t(row) * size_t(K));
    float acc = 0.0f;
    for (int i = w16; i < k8; i += 16) {
        const uint4 xv = s_x4[i];
        const uint4 wv = w4[i];
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.x)),       d_bf16_to_f32(uint16_t(wv.x)),       acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.x >> 16)), d_bf16_to_f32(uint16_t(wv.x >> 16)), acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.y)),       d_bf16_to_f32(uint16_t(wv.y)),       acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.y >> 16)), d_bf16_to_f32(uint16_t(wv.y >> 16)), acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.z)),       d_bf16_to_f32(uint16_t(wv.z)),       acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.z >> 16)), d_bf16_to_f32(uint16_t(wv.z >> 16)), acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.w)),       d_bf16_to_f32(uint16_t(wv.w)),       acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.w >> 16)), d_bf16_to_f32(uint16_t(wv.w >> 16)), acc);
    }
    acc = d_reduce16_dpp(acc);
    if (w16 == 0) {
        if constexpr (OutIsBf16) y_out[row] = d_f32_to_bf16(acc);
        else                     y_out[row] = acc;
    }
}

__global__ __launch_bounds__(256, 4)
void k_bf16_gemv_qkv3_impl(const uint16_t* __restrict__ x_bf16,
                           const uint16_t* __restrict__ wq_bf16, uint16_t* __restrict__ yq_bf16,
                           const uint16_t* __restrict__ wk_bf16, uint16_t* __restrict__ yk_bf16,
                           const uint16_t* __restrict__ wv_bf16, uint16_t* __restrict__ yv_bf16,
                           int N, int K) {
    __shared__ uint4 s_x4[512];
    const int tid = int(threadIdx.x);
    const int k8 = K >> 3;
    const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(x_bf16);
    for (int i = tid; i < k8; i += 256) s_x4[i] = x4[i];
    __syncthreads();

    const int lr  = tid >> 4;
    const int w16 = tid & 15;
    const int row = int(blockIdx.x) * 16 + lr;
    if (row >= N) return;

    const int which = int(blockIdx.y);
    const uint16_t* __restrict__ w_bf16 = (which == 0) ? wq_bf16 : ((which == 1) ? wk_bf16 : wv_bf16);
    uint16_t* __restrict__ y_out        = (which == 0) ? yq_bf16 : ((which == 1) ? yk_bf16 : yv_bf16);
    const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(w_bf16 + size_t(row) * size_t(K));

    float acc = 0.0f;
    for (int i = w16; i < k8; i += 16) {
        const uint4 xv = s_x4[i];
        const uint4 wv = w4[i];
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.x)),       d_bf16_to_f32(uint16_t(wv.x)),       acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.x >> 16)), d_bf16_to_f32(uint16_t(wv.x >> 16)), acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.y)),       d_bf16_to_f32(uint16_t(wv.y)),       acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.y >> 16)), d_bf16_to_f32(uint16_t(wv.y >> 16)), acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.z)),       d_bf16_to_f32(uint16_t(wv.z)),       acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.z >> 16)), d_bf16_to_f32(uint16_t(wv.z >> 16)), acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.w)),       d_bf16_to_f32(uint16_t(wv.w)),       acc);
        acc = fmaf(d_bf16_to_f32(uint16_t(xv.w >> 16)), d_bf16_to_f32(uint16_t(wv.w >> 16)), acc);
    }
    acc = d_reduce16_dpp(acc);
    if (w16 == 0) y_out[row] = d_f32_to_bf16(acc);
}

__global__ __launch_bounds__(64, 8)
void k_bf16_gu_swiglu_bf16_impl(const uint16_t* __restrict__ x_bf16,
                                const uint16_t* __restrict__ wg_bf16,
                                const uint16_t* __restrict__ wu_bf16,
                                uint16_t* __restrict__ out_bf16,
                                int N, int K, float swiglu_limit) {
    __shared__ uint4 s_x4[512];
    const int tid = int(threadIdx.x);
    const int k8 = K >> 3;
    const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(x_bf16);
    for (int i = tid; i < k8; i += 64) s_x4[i] = x4[i];
    __syncthreads();

    const int lr  = tid >> 4;
    const int w16 = tid & 15;
    const int row = int(blockIdx.x) * 4 + lr;
    if (row >= N) return;

    const uint4* __restrict__ g4 = reinterpret_cast<const uint4*>(wg_bf16 + size_t(row) * size_t(K));
    const uint4* __restrict__ u4 = reinterpret_cast<const uint4*>(wu_bf16 + size_t(row) * size_t(K));
    float ag = 0.0f, au = 0.0f;
    for (int i = w16; i < k8; i += 16) {
        const uint4 xv = s_x4[i], gv = g4[i], uv = u4[i];
        ag = fmaf(d_bf16_to_f32(uint16_t(xv.x)),       d_bf16_to_f32(uint16_t(gv.x)),       ag);
        ag = fmaf(d_bf16_to_f32(uint16_t(xv.x >> 16)), d_bf16_to_f32(uint16_t(gv.x >> 16)), ag);
        ag = fmaf(d_bf16_to_f32(uint16_t(xv.y)),       d_bf16_to_f32(uint16_t(gv.y)),       ag);
        ag = fmaf(d_bf16_to_f32(uint16_t(xv.y >> 16)), d_bf16_to_f32(uint16_t(gv.y >> 16)), ag);
        ag = fmaf(d_bf16_to_f32(uint16_t(xv.z)),       d_bf16_to_f32(uint16_t(gv.z)),       ag);
        ag = fmaf(d_bf16_to_f32(uint16_t(xv.z >> 16)), d_bf16_to_f32(uint16_t(gv.z >> 16)), ag);
        ag = fmaf(d_bf16_to_f32(uint16_t(xv.w)),       d_bf16_to_f32(uint16_t(gv.w)),       ag);
        ag = fmaf(d_bf16_to_f32(uint16_t(xv.w >> 16)), d_bf16_to_f32(uint16_t(gv.w >> 16)), ag);

        au = fmaf(d_bf16_to_f32(uint16_t(xv.x)),       d_bf16_to_f32(uint16_t(uv.x)),       au);
        au = fmaf(d_bf16_to_f32(uint16_t(xv.x >> 16)), d_bf16_to_f32(uint16_t(uv.x >> 16)), au);
        au = fmaf(d_bf16_to_f32(uint16_t(xv.y)),       d_bf16_to_f32(uint16_t(uv.y)),       au);
        au = fmaf(d_bf16_to_f32(uint16_t(xv.y >> 16)), d_bf16_to_f32(uint16_t(uv.y >> 16)), au);
        au = fmaf(d_bf16_to_f32(uint16_t(xv.z)),       d_bf16_to_f32(uint16_t(uv.z)),       au);
        au = fmaf(d_bf16_to_f32(uint16_t(xv.z >> 16)), d_bf16_to_f32(uint16_t(uv.z >> 16)), au);
        au = fmaf(d_bf16_to_f32(uint16_t(xv.w)),       d_bf16_to_f32(uint16_t(uv.w)),       au);
        au = fmaf(d_bf16_to_f32(uint16_t(xv.w >> 16)), d_bf16_to_f32(uint16_t(uv.w >> 16)), au);
    }
    ag = d_reduce16_dpp(ag);
    au = d_reduce16_dpp(au);
    if (w16 == 0) out_bf16[row] = d_f32_to_bf16(d_swiglu_clamp(ag, au, swiglu_limit));
}

__global__ __launch_bounds__(256, 4)
void k_bf16_f32w_gemv_f32(const uint16_t* __restrict__ x_bf16, const float* __restrict__ w_f32,
                          float* __restrict__ y_f32, int M, int N, int K) {
    const int warp = int(threadIdx.x) >> 6;
    const int lane = int(threadIdx.x) & 63;
    const int row  = int(blockIdx.x) * 4 + warp;
    if (row >= N) return;
    const float* __restrict__ wr = w_f32 + size_t(row) * size_t(K);
    for (int m = 0; m < M; ++m) {
        const uint16_t* __restrict__ xr = x_bf16 + size_t(m) * size_t(K);
        float acc = 0.0f;
        for (int i = lane; i < K; i += 64) acc = fmaf(d_bf16_to_f32(xr[i]), wr[i], acc);
        acc = d_warp_sum64(acc);
        if (lane == 0) y_f32[size_t(m) * size_t(N) + size_t(row)] = acc;
    }
}

template <typename OutT, bool OutIsBf16>
__global__ __launch_bounds__(256, 4)
void k_bf16x_f16w_gemv_impl(const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ w_f16,
                            OutT* __restrict__ y_out, int M, int N, int K) {
    const int warp = int(threadIdx.x) >> 6;
    const int lane = int(threadIdx.x) & 63;
    const int row  = int(blockIdx.x) * 4 + warp;
    if (row >= N) return;
    const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(w_f16 + size_t(row) * size_t(K));
    const int k8 = K >> 3;
    for (int m = 0; m < M; ++m) {
        const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(x_bf16 + size_t(m) * size_t(K));
        float acc = 0.0f;
        for (int i = lane; i < k8; i += 64) {
            const uint4 xv = x4[i], wv = w4[i];
            const f16x2_t x0 = d_pack_f16x2(d_f32_to_f16(d_bf16_to_f32(uint16_t(xv.x))), d_f32_to_f16(d_bf16_to_f32(uint16_t(xv.x >> 16))));
            const f16x2_t x1 = d_pack_f16x2(d_f32_to_f16(d_bf16_to_f32(uint16_t(xv.y))), d_f32_to_f16(d_bf16_to_f32(uint16_t(xv.y >> 16))));
            const f16x2_t x2 = d_pack_f16x2(d_f32_to_f16(d_bf16_to_f32(uint16_t(xv.z))), d_f32_to_f16(d_bf16_to_f32(uint16_t(xv.z >> 16))));
            const f16x2_t x3 = d_pack_f16x2(d_f32_to_f16(d_bf16_to_f32(uint16_t(xv.w))), d_f32_to_f16(d_bf16_to_f32(uint16_t(xv.w >> 16))));
            acc = __builtin_amdgcn_fdot2(x0, d_u32_to_f16x2(wv.x), acc, false);
            acc = __builtin_amdgcn_fdot2(x1, d_u32_to_f16x2(wv.y), acc, false);
            acc = __builtin_amdgcn_fdot2(x2, d_u32_to_f16x2(wv.z), acc, false);
            acc = __builtin_amdgcn_fdot2(x3, d_u32_to_f16x2(wv.w), acc, false);
        }
        acc = d_warp_sum64(acc);
        if (lane == 0) {
            if constexpr (OutIsBf16) y_out[size_t(m) * size_t(N) + size_t(row)] = d_f32_to_bf16(acc);
            else                     y_out[size_t(m) * size_t(N) + size_t(row)] = acc;
        }
    }
}

} // namespace

// ---- Launchers ----
void launch_wht128_bf16_to_f16(const uint16_t* d_in_bf16, const uint64_t* d_signs,
                               uint16_t* d_out_f16, int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_wht128_bf16_to_f16, dim3(K / 128, M), dim3(128), 0, stream, d_in_bf16, d_signs, d_out_f16, K);
}
void launch_wht128_bf16_to_f16_layer(const uint16_t* d_in_bf16, uint64_t sign_lo, uint64_t sign_hi,
                                     uint16_t* d_out_f16, int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_wht128_bf16_to_f16_layer, dim3(K / 128, M), dim3(128), 0, stream,
                       d_in_bf16, sign_lo, sign_hi, d_out_f16, K);
}
void launch_wht128_f16_to_f16(const uint16_t* d_in_f16, const uint64_t* d_signs,
                              uint16_t* d_out_f16, int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_wht128_f16_to_f16, dim3(K / 128, M), dim3(128), 0, stream, d_in_f16, d_signs, d_out_f16, K);
}
void launch_wht128_f32_to_f16(const float* d_in_f32, const uint64_t* d_signs,
                              uint16_t* d_out_f16, int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_wht128_f32_to_f16, dim3(K / 128, M), dim3(128), 0, stream, d_in_f32, d_signs, d_out_f16, K);
}
void launch_wht128_grouped_f32_to_f16(const float* d_in_f32, const ExpertDispatchGroup* d_groups, int n_groups,
                                      const uint64_t* d_signs, uint16_t* d_out_f16, int K, hipStream_t stream,
                                      int max_c) {
    if (n_groups <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_wht128_grouped_f32_to_f16, dim3(K / 128, n_groups * max_c), dim3(128), 0, stream,
                       d_in_f32, d_groups, d_signs, d_out_f16, K, max_c);
}
void launch_wht128_f32_to_f32(const float* d_in_f32, const uint64_t* d_signs,
                              float* d_out_f32, int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_wht128_f32_to_f32, dim3(K / 128, M), dim3(128), 0, stream, d_in_f32, d_signs, d_out_f32, K);
}

void launch_hlut4_fdot2_gemv(const uint16_t* d_x_rot_f16,
                             const PackedBlockIndices64* d_q,
                             const uint16_t* d_scales,
                             const MatrixHlut4Header64* d_hdr,
                             float* d_y_f32, int N, int K, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_hlut4_fdot2_gemv, dim3((N + 7) / 8), dim3(128), 0, stream,
                       d_x_rot_f16, d_q, d_scales, d_hdr, d_y_f32, N, K);
}

void launch_build_decode_expert_groups(
    const int32_t* d_topk_ids, const float* d_topk_wts, const int16_t* d_g2l,
    ExpertDispatchGroup* d_groups, int M, int top_k, int max_loc, int max_out_groups,
    hipStream_t stream, int32_t* d_num_groups) {
    if (M <= 0 || max_out_groups <= 0) return;
    hipLaunchKernelGGL(k_build_decode_expert_groups, dim3(1), dim3(64), 0, stream,
                       d_topk_ids, d_topk_wts, d_g2l, d_groups, M, top_k, max_loc, max_out_groups, d_num_groups);
}

void launch_moe_wht128_lds_pinned_decode(
    const uint16_t* d_norm_bf16,
    const ExpertDispatchGroup* d_groups, const int32_t* d_num_groups, int max_groups,
    const PackedBlockIndices64* d_w1_q, const uint16_t* d_w1_scales, const MatrixHlut4Header64* d_w1_hdr,
    const PackedBlockIndices64* d_w3_q, const uint16_t* d_w3_scales, const MatrixHlut4Header64* d_w3_hdr,
    const PackedBlockIndices64* d_w2_q, const uint16_t* d_w2_scales, const MatrixHlut4Header64* d_w2_hdr,
    float* d_y_acc_f32, int N_inter, int K_in, int N_out, float swiglu_limit, hipStream_t stream) {
    if (max_groups <= 0 || N_inter <= 0 || K_in <= 0 || N_out <= 0) return;
    hipLaunchKernelGGL(k_moe_wht128_lds_pinned_decode, dim3(max_groups), dim3(256), 0, stream,
                       d_norm_bf16, d_groups, d_num_groups,
                       d_w1_q, d_w1_scales, d_w1_hdr,
                       d_w3_q, d_w3_scales, d_w3_hdr,
                       d_w2_q, d_w2_scales, d_w2_hdr,
                       d_y_acc_f32, N_inter, K_in, N_out, swiglu_limit);
}

void launch_moe_m1_gu_swiglu_f32(
    const uint16_t* d_x_rot_f16,
    const ExpertDispatchGroup* d_groups, const int32_t* d_num_groups, int max_groups,
    const PackedBlockIndices64* d_w1_q, const uint16_t* d_w1_scales, const MatrixHlut4Header64* d_w1_hdr,
    const PackedBlockIndices64* d_w3_q, const uint16_t* d_w3_scales, const MatrixHlut4Header64* d_w3_hdr,
    float* d_z_f32, int N_inter, int K_in, float swiglu_limit, hipStream_t stream) {
    if (max_groups <= 0 || N_inter <= 0 || K_in <= 0) return;
    hipLaunchKernelGGL(k_moe_m1_gu_swiglu_f32, dim3((N_inter + 7) / 8, max_groups), dim3(128), 0, stream,
                       d_x_rot_f16, d_groups, d_num_groups,
                       d_w1_q, d_w1_scales, d_w1_hdr,
                       d_w3_q, d_w3_scales, d_w3_hdr,
                       d_z_f32, N_inter, K_in, swiglu_limit);
}

void launch_wht128_grouped_m1_f32_to_f16_layer(
    const float* d_in_f32, const int32_t* d_num_groups, int max_groups,
    uint64_t sign_lo, uint64_t sign_hi,
    uint16_t* d_out_f16, int K, hipStream_t stream) {
    if (max_groups <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_wht128_grouped_m1_f32_to_f16_layer, dim3(K / 128, max_groups), dim3(128), 0, stream,
                       d_in_f32, d_num_groups, sign_lo, sign_hi, d_out_f16, K);
}

void launch_moe_m1_down_fdot2(
    const uint16_t* d_z_rot_f16,
    const ExpertDispatchGroup* d_groups, const int32_t* d_num_groups, int max_groups,
    const PackedBlockIndices64* d_w2_q, const uint16_t* d_w2_scales, const MatrixHlut4Header64* d_w2_hdr,
    float* d_y_acc_f32, int N_out, int K_inter, hipStream_t stream) {
    if (max_groups <= 0 || N_out <= 0 || K_inter <= 0) return;
    hipLaunchKernelGGL(k_moe_m1_down_fdot2, dim3((N_out + 7) / 8), dim3(128), 0, stream,
                       d_z_rot_f16, d_groups, d_num_groups, max_groups,
                       d_w2_q, d_w2_scales, d_w2_hdr,
                       d_y_acc_f32, N_out, K_inter);
}

void launch_build_expert_csr_prefill(
    const int32_t* d_topk_ids, const float* d_topk_weights, const int16_t* d_g2l,
    int M, int top_k, int max_local_slot, int tile_m, int max_tiles, int max_pairs,
    int32_t* d_csr_counts, LsMoeWorkTile* d_tiles, LsMoeRoutedPair* d_pairs, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(k_build_expert_csr_prefill, dim3(1), dim3(256), 0, stream,
                       d_topk_ids, d_topk_weights, d_g2l, M, top_k, max_local_slot, tile_m,
                       max_tiles, max_pairs, d_csr_counts, d_tiles, d_pairs);
}

void launch_hlut4_soa_grouped_gu_m32_lds(
    const uint16_t* d_x_rot_f16, const int32_t* d_csr_counts,
    const LsMoeWorkTile* d_tiles, const LsMoeRoutedPair* d_pairs,
    const PackedBlockIndices64* d_w1_q, const uint16_t* d_w1_scales, const MatrixHlut4Header64* d_w1_hdr,
    const PackedBlockIndices64* d_w3_q, const uint16_t* d_w3_scales, const MatrixHlut4Header64* d_w3_hdr,
    const MatrixHlut4Header64* d_w2_hdr,
    uint16_t* d_z_rot_f16, int N_inter, int K_in, float swiglu_limit, int max_tiles_grid, hipStream_t stream) {
    if (max_tiles_grid <= 0 || N_inter <= 0) return;
    hipLaunchKernelGGL(k_hlut4_soa_grouped_gu_m32_lds, dim3(N_inter / 128, max_tiles_grid), dim3(256), 0, stream,
                       d_x_rot_f16, d_csr_counts, d_tiles, d_pairs,
                       d_w1_q, d_w1_scales, d_w1_hdr,
                       d_w3_q, d_w3_scales, d_w3_hdr,
                       d_w2_hdr,
                       d_z_rot_f16, N_inter, K_in, swiglu_limit);
}

void launch_hlut4_soa_grouped_down_m32_lds(
    const uint16_t* d_z_rot_f16, const int32_t* d_csr_counts,
    const LsMoeWorkTile* d_tiles, const LsMoeRoutedPair* d_pairs,
    const PackedBlockIndices64* d_w2_q, const uint16_t* d_w2_scales, const MatrixHlut4Header64* d_w2_hdr,
    float* d_y_acc_f32, int N_down, int K_inter, int max_tiles_grid, hipStream_t stream) {
    if (max_tiles_grid <= 0 || N_down <= 0) return;
    hipLaunchKernelGGL(k_hlut4_soa_grouped_down_m32_lds, dim3((N_down + 63) / 64, max_tiles_grid), dim3(256), 0, stream,
                       d_z_rot_f16, d_csr_counts, d_tiles, d_pairs,
                       d_w2_q, d_w2_scales, d_w2_hdr,
                       d_y_acc_f32, N_down, K_inter);
}

void launch_unpack_hlut4_to_f16(const PackedBlockIndices64* d_q,
                                const uint16_t* d_scales,
                                const MatrixHlut4Header64* d_hdr,
                                uint16_t* d_out_f16, int N, int K, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_unpack_hlut4_to_f16, dim3((N + 7) / 8, K / 128), dim3(128), 0, stream,
                       d_q, d_scales, d_hdr, d_out_f16, N, K);
}

void launch_swiglu_bf16(const uint16_t* d_gate_bf16, const uint16_t* d_up_bf16,
                        uint16_t* d_out_bf16, int M, int N, float swiglu_limit, hipStream_t stream) {
    const int tot = M * N;
    if (tot <= 0) return;
    hipLaunchKernelGGL(k_swiglu_bf16, dim3((tot + 255) / 256), dim3(256), 0, stream, d_gate_bf16, d_up_bf16, d_out_bf16, tot, swiglu_limit);
}
void launch_swiglu_f16(const uint16_t* d_gate_f16, const uint16_t* d_up_f16,
                       uint16_t* d_out_f16, int M, int N, float swiglu_limit, hipStream_t stream) {
    const int tot = M * N;
    if (tot <= 0) return;
    hipLaunchKernelGGL(k_swiglu_f16, dim3((tot + 255) / 256), dim3(256), 0, stream, d_gate_f16, d_up_f16, d_out_f16, tot, swiglu_limit);
}
void launch_swiglu_f32(const float* d_gate_f32, const float* d_up_f32,
                       float* d_out_f32, int M, int N, float swiglu_limit, hipStream_t stream) {
    const int tot = M * N;
    if (tot <= 0) return;
    hipLaunchKernelGGL(k_swiglu_f32, dim3((tot + 255) / 256), dim3(256), 0, stream, d_gate_f32, d_up_f32, d_out_f32, tot, swiglu_limit);
}

void launch_bf16_to_f16(const uint16_t* d_in_bf16, uint16_t* d_out_f16, int total, hipStream_t stream) {
    if (total <= 0) return;
    hipLaunchKernelGGL(k_bf16_to_f16, dim3((total + 255) / 256), dim3(256), 0, stream, d_in_bf16, d_out_f16, total);
}
void launch_f16_to_bf16(const uint16_t* d_in_f16, uint16_t* d_out_bf16, int total, hipStream_t stream) {
    if (total <= 0) return;
    hipLaunchKernelGGL(k_f16_to_bf16, dim3((total + 255) / 256), dim3(256), 0, stream, d_in_f16, d_out_bf16, total);
}
void launch_f16_to_f32(const uint16_t* d_in_f16, float* d_out_f32, int total, hipStream_t stream) {
    if (total <= 0) return;
    hipLaunchKernelGGL(k_f16_to_f32, dim3((total + 255) / 256), dim3(256), 0, stream, d_in_f16, d_out_f32, total);
}
void launch_bf16_gemv_bf16(const uint16_t* d_x_bf16, const uint16_t* d_w_bf16,
                           uint16_t* d_y_bf16, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (M == 1 && (K & 7) == 0 && K <= 4096) {
        if (N <= 192) {
            hipLaunchKernelGGL((k_bf16_gemv_smalln_impl<uint16_t, true>), dim3(N), dim3(256), 0, stream, d_x_bf16, d_w_bf16, d_y_bf16, N, K);
            return;
        }
        hipLaunchKernelGGL((k_bf16_gemv_lds16_impl<uint16_t, true>), dim3((N + 15) / 16), dim3(256), 0, stream, d_x_bf16, d_w_bf16, d_y_bf16, N, K);
        return;
    }
    hipLaunchKernelGGL((k_bf16_gemv_impl<uint16_t, true>), dim3((N + 3) / 4), dim3(256), 0, stream, d_x_bf16, d_w_bf16, d_y_bf16, M, N, K);
}
void launch_bf16_gemv_bf16_qkv3(const uint16_t* d_x_bf16,
                                const uint16_t* d_wq_bf16, uint16_t* d_yq_bf16,
                                const uint16_t* d_wk_bf16, uint16_t* d_yk_bf16,
                                const uint16_t* d_wv_bf16, uint16_t* d_yv_bf16,
                                int N, int K, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_bf16_gemv_qkv3_impl, dim3((N + 15) / 16, 3), dim3(256), 0, stream,
                       d_x_bf16, d_wq_bf16, d_yq_bf16, d_wk_bf16, d_yk_bf16, d_wv_bf16, d_yv_bf16, N, K);
}
void launch_bf16_gu_swiglu_bf16(const uint16_t* d_x_bf16,
                                const uint16_t* d_wg_bf16,
                                const uint16_t* d_wu_bf16,
                                uint16_t* d_out_bf16,
                                int N, int K, float swiglu_limit, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_bf16_gu_swiglu_bf16_impl, dim3((N + 3) / 4), dim3(64), 0, stream,
                       d_x_bf16, d_wg_bf16, d_wu_bf16, d_out_bf16, N, K, swiglu_limit);
}
void launch_bf16_gemv_f32(const uint16_t* d_x_bf16, const uint16_t* d_w_bf16,
                          float* d_y_f32, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (M == 1 && (K & 7) == 0 && K <= 4096) {
        if (N <= 192) {
            hipLaunchKernelGGL((k_bf16_gemv_smalln_impl<float, false>), dim3(N), dim3(256), 0, stream, d_x_bf16, d_w_bf16, d_y_f32, N, K);
            return;
        }
        hipLaunchKernelGGL((k_bf16_gemv_lds16_impl<float, false>), dim3((N + 15) / 16), dim3(256), 0, stream, d_x_bf16, d_w_bf16, d_y_f32, N, K);
        return;
    }
    hipLaunchKernelGGL((k_bf16_gemv_impl<float, false>), dim3((N + 3) / 4), dim3(256), 0, stream, d_x_bf16, d_w_bf16, d_y_f32, M, N, K);
}
void launch_bf16_f32w_gemv_f32(const uint16_t* d_x_bf16, const float* d_w_f32,
                               float* d_y_f32, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    hipLaunchKernelGGL(k_bf16_f32w_gemv_f32, dim3((N + 3) / 4), dim3(256), 0, stream, d_x_bf16, d_w_f32, d_y_f32, M, N, K);
}
void launch_bf16x_f16w_gemv_bf16(const uint16_t* d_x_bf16, const uint16_t* d_w_f16,
                                 uint16_t* d_y_bf16, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    hipLaunchKernelGGL((k_bf16x_f16w_gemv_impl<uint16_t, true>), dim3((N + 3) / 4), dim3(256), 0, stream, d_x_bf16, d_w_f16, d_y_bf16, M, N, K);
}
void launch_bf16x_f16w_gemv_f32(const uint16_t* d_x_bf16, const uint16_t* d_w_f16,
                                float* d_y_f32, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    hipLaunchKernelGGL((k_bf16x_f16w_gemv_impl<float, false>), dim3((N + 3) / 4), dim3(256), 0, stream, d_x_bf16, d_w_f16, d_y_f32, M, N, K);
}

} // namespace lingsante
