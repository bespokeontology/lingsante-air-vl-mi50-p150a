// SPDX-License-Identifier: Apache-2.0
#include "ls_core_kernels.hpp"

#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace lingsante {

// ---------------------------------------------------------------------------
// Device Helpers (strictly zero trig, zero scratch, zero slc)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float bf16_to_f32_d(uint16_t u) {
    uint32_t bits = uint32_t(u) << 16;
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

__device__ __forceinline__ uint16_t f32_to_bf16_d(float f) {
    uint32_t bits;
    __builtin_memcpy(&bits, &f, sizeof(bits));
    uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return uint16_t((bits + rounding) >> 16);
}

__device__ __forceinline__ float f16_to_f32_d(uint16_t u) {
    __half h;
    __builtin_memcpy(&h, &u, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ uint16_t f32_to_f16_d(float f) {
    __half h = __float2half_rn(f);
    uint16_t u;
    __builtin_memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ float sigmoid_f32_d(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32_d(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* smem) {
    const int tid = int(threadIdx.x);
    smem[tid] = val;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* smem) {
    const int tid = int(threadIdx.x);
    smem[tid] = val;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float b = smem[tid + s];
            if (b > smem[tid]) smem[tid] = b;
        }
        __syncthreads();
    }
    return smem[0];
}

// ---------------------------------------------------------------------------
// Host helpers for BF16 <-> FP32 inside HostRingAllReduceSlot
// ---------------------------------------------------------------------------
static inline float host_bf16_to_f32(uint16_t u) {
    uint32_t bits = uint32_t(u) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t host_f32_to_bf16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return uint16_t((bits + rounding) >> 16);
}

bool HostRingAllReduceSlot::allocate(int world, int elems) {
    free_all();
    if (world < 1 || world > kMaxRanks || elems <= 0) return false;
    tp_world = world;
    max_elems = elems;
    for (int buf = 0; buf < 2; ++buf) {
        for (int r = 0; r < tp_world; ++r) {
            if (hipHostMalloc(reinterpret_cast<void**>(&host_bf16[buf][r]), size_t(elems) * sizeof(uint16_t), hipHostMallocDefault) != hipSuccess) {
                free_all();
                return false;
            }
            if (hipHostMalloc(reinterpret_cast<void**>(&host_f32[buf][r]), size_t(elems) * sizeof(float), hipHostMallocDefault) != hipSuccess) {
                free_all();
                return false;
            }
        }
        if (hipHostMalloc(reinterpret_cast<void**>(&reduced_bf16[buf]), size_t(elems) * sizeof(uint16_t), hipHostMallocDefault) != hipSuccess) {
            free_all();
            return false;
        }
        if (hipHostMalloc(reinterpret_cast<void**>(&reduced_f32[buf]), size_t(elems) * sizeof(float), hipHostMallocDefault) != hipSuccess) {
            free_all();
            return false;
        }
    }
    arrived.store(0, std::memory_order_relaxed);
    generation.store(0, std::memory_order_relaxed);
    return true;
}

void HostRingAllReduceSlot::free_all() {
    for (int buf = 0; buf < 2; ++buf) {
        for (int r = 0; r < kMaxRanks; ++r) {
            if (host_bf16[buf][r]) {
                (void)hipHostFree(host_bf16[buf][r]);
                host_bf16[buf][r] = nullptr;
            }
            if (host_f32[buf][r]) {
                (void)hipHostFree(host_f32[buf][r]);
                host_f32[buf][r] = nullptr;
            }
        }
        if (reduced_bf16[buf]) {
            (void)hipHostFree(reduced_bf16[buf]);
            reduced_bf16[buf] = nullptr;
        }
        if (reduced_f32[buf]) {
            (void)hipHostFree(reduced_f32[buf]);
            reduced_f32[buf] = nullptr;
        }
    }
    tp_world = 1;
    max_elems = 0;
}

void HostRingAllReduceSlot::allreduce_bf16(int rank, uint16_t* d_buf_bf16, int elems, hipStream_t stream) {
    if (tp_world <= 1 || elems <= 0) return;
    const int gen = generation.load(std::memory_order_acquire);
    const int slot = gen & 1;
    const size_t bytes = size_t(elems) * sizeof(uint16_t);
    (void)hipMemcpyAsync(host_bf16[slot][rank], d_buf_bf16, bytes, hipMemcpyDeviceToHost, stream);
    (void)hipStreamSynchronize(stream);

    if (arrived.fetch_add(1, std::memory_order_acq_rel) == tp_world - 1) {
        const int w = tp_world;
        uint16_t* __restrict__ out = reduced_bf16[slot];
        if (w == 3) {
            const uint16_t* __restrict__ p0 = host_bf16[slot][0];
            const uint16_t* __restrict__ p1 = host_bf16[slot][1];
            const uint16_t* __restrict__ p2 = host_bf16[slot][2];
            for (int i = 0; i < elems; ++i) {
                out[i] = host_f32_to_bf16(host_bf16_to_f32(p0[i]) + host_bf16_to_f32(p1[i]) + host_bf16_to_f32(p2[i]));
            }
        } else {
            for (int i = 0; i < elems; ++i) {
                float s = 0.0f;
                for (int r = 0; r < w; ++r) s += host_bf16_to_f32(host_bf16[slot][r][i]);
                out[i] = host_f32_to_bf16(s);
            }
        }
        arrived.store(0, std::memory_order_release);
        generation.fetch_add(1, std::memory_order_acq_rel);
    } else {
        while (generation.load(std::memory_order_acquire) == gen) {
            __builtin_ia32_pause();
        }
    }

    (void)hipMemcpyAsync(d_buf_bf16, reduced_bf16[slot], bytes, hipMemcpyHostToDevice, stream);
}

void HostRingAllReduceSlot::allreduce_f32(int rank, float* d_buf_f32, int elems, hipStream_t stream) {
    if (tp_world <= 1 || elems <= 0) return;
    const int gen = generation.load(std::memory_order_acquire);
    const int slot = gen & 1;
    const size_t bytes = size_t(elems) * sizeof(float);
    (void)hipMemcpyAsync(host_f32[slot][rank], d_buf_f32, bytes, hipMemcpyDeviceToHost, stream);
    (void)hipStreamSynchronize(stream);

    if (arrived.fetch_add(1, std::memory_order_acq_rel) == tp_world - 1) {
        const int w = tp_world;
        float* __restrict__ out = reduced_f32[slot];
        if (w == 3) {
            const float* __restrict__ p0 = host_f32[slot][0];
            const float* __restrict__ p1 = host_f32[slot][1];
            const float* __restrict__ p2 = host_f32[slot][2];
            for (int i = 0; i < elems; ++i) {
                out[i] = p0[i] + p1[i] + p2[i];
            }
        } else {
            for (int i = 0; i < elems; ++i) {
                float s = 0.0f;
                for (int r = 0; r < w; ++r) s += host_f32[slot][r][i];
                out[i] = s;
            }
        }
        arrived.store(0, std::memory_order_release);
        generation.fetch_add(1, std::memory_order_acq_rel);
    } else {
        while (generation.load(std::memory_order_acquire) == gen) {
            __builtin_ia32_pause();
        }
    }

    (void)hipMemcpyAsync(d_buf_f32, reduced_f32[slot], bytes, hipMemcpyHostToDevice, stream);
}

// ---------------------------------------------------------------------------
// Basic Kernels
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_embed_lookup_bf16(const uint16_t* __restrict__ embed,
                         const int32_t*  __restrict__ tok_ids,
                         uint16_t*       __restrict__ out,
                         int M, int hidden, int vocab_size) {
    const int d = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int m = int(blockIdx.y);
    if (m >= M || d >= hidden) return;
    int32_t tid = tok_ids[m];
    if (tid < 0 || tid >= vocab_size) {
        out[size_t(m) * size_t(hidden) + size_t(d)] = 0;
        return;
    }
    out[size_t(m) * size_t(hidden) + size_t(d)] = embed[size_t(tid) * size_t(hidden) + size_t(d)];
}

__global__ __launch_bounds__(256, 4)
void k_add_bf16_inplace(uint16_t* __restrict__ x, const uint16_t* __restrict__ delta, int total) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < total) x[i] = f32_to_bf16_d(bf16_to_f32_d(x[i]) + bf16_to_f32_d(delta[i]));
}

__global__ __launch_bounds__(256, 4)
void k_add_f32_to_bf16_inplace(uint16_t* __restrict__ x, const float* __restrict__ delta, int total) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < total) x[i] = f32_to_bf16_d(bf16_to_f32_d(x[i]) + delta[i]);
}

__global__ __launch_bounds__(256, 4)
void k_scale_bf16_inplace(uint16_t* __restrict__ x, float scale, int total) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < total) x[i] = f32_to_bf16_d(bf16_to_f32_d(x[i]) * scale);
}

__global__ __launch_bounds__(256, 4)
void k_f32_to_bf16(const float* __restrict__ in, uint16_t* __restrict__ out, int total) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < total) out[i] = f32_to_bf16_d(in[i]);
}

__global__ __launch_bounds__(256, 4)
void k_bf16_to_f32(const uint16_t* __restrict__ in, float* __restrict__ out, int total) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < total) out[i] = bf16_to_f32_d(in[i]);
}

__global__ __launch_bounds__(256, 2)
void k_rmsnorm_bf16(const uint16_t* __restrict__ x,
                    const uint16_t* __restrict__ w,
                    uint16_t*       __restrict__ y,
                    int D, float eps) {
    __shared__ float smem[256];
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const size_t base = size_t(m) * size_t(D);
    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = bf16_to_f32_d(x[base + size_t(d)]);
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / float(D) + eps);
    for (int d = tid; d < D; d += 256) {
        float v = bf16_to_f32_d(x[base + size_t(d)]) * inv_rms * bf16_to_f32_d(w[d]);
        y[base + size_t(d)] = f32_to_bf16_d(v);
    }
}

__global__ __launch_bounds__(256, 2)
void k_rmsnorm_f32w_bf16(const uint16_t* __restrict__ x,
                         const float*    __restrict__ w,
                         uint16_t*       __restrict__ y,
                         int D, float eps) {
    __shared__ float smem[256];
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const size_t base = size_t(m) * size_t(D);
    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = bf16_to_f32_d(x[base + size_t(d)]);
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / float(D) + eps);
    for (int d = tid; d < D; d += 256) {
        float v = bf16_to_f32_d(x[base + size_t(d)]) * inv_rms * w[d];
        y[base + size_t(d)] = f32_to_bf16_d(v);
    }
}

__global__ __launch_bounds__(256, 2)
void k_rmsnorm_strided_bf16(const uint16_t* __restrict__ x, int stride_x, int offset_x,
                            const uint16_t* __restrict__ w,
                            uint16_t*       __restrict__ y, int stride_y, int offset_y,
                            int D, float eps) {
    __shared__ float smem[256];
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const size_t bx = size_t(m) * size_t(stride_x) + size_t(offset_x);
    const size_t by = size_t(m) * size_t(stride_y) + size_t(offset_y);
    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = bf16_to_f32_d(x[bx + size_t(d)]);
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / float(D) + eps);
    for (int d = tid; d < D; d += 256) {
        float v = bf16_to_f32_d(x[bx + size_t(d)]) * inv_rms * bf16_to_f32_d(w[d]);
        y[by + size_t(d)] = f32_to_bf16_d(v);
    }
}

__global__ __launch_bounds__(256, 2)
void k_layernorm_f32(const float* __restrict__ x,
                     const float* __restrict__ gamma,
                     const float* __restrict__ beta,
                     float*       __restrict__ y,
                     int D, float eps) {
    __shared__ float smem[256];
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const size_t base = size_t(m) * size_t(D);
    float sum = 0.0f;
    for (int d = tid; d < D; d += 256) sum += x[base + size_t(d)];
    float mean = block_reduce_sum_256(sum, smem) / float(D);
    float var_sum = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float df = x[base + size_t(d)] - mean;
        var_sum += df * df;
    }
    float inv_std = rsqrtf(block_reduce_sum_256(var_sum, smem) / float(D) + eps);
    for (int d = tid; d < D; d += 256) {
        y[base + size_t(d)] = (x[base + size_t(d)] - mean) * inv_std * gamma[d] + beta[d];
    }
}

__global__ __launch_bounds__(256, 2)
void k_argmax_f32(const float* __restrict__ logits, int32_t* __restrict__ out_id, int V) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int tid = int(threadIdx.x);
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < V; i += 256) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = int32_t(i);
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid] || (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_id[0] = s_idx[0];
}

__global__ __launch_bounds__(256, 4)
void k_topk_blocks_f32(const float* __restrict__ logits,
                       float*       __restrict__ out_vals,
                       int32_t*     __restrict__ out_idxs,
                       int V, int K, int num_blocks) {
    __shared__ float   s_data[1024];
    __shared__ uint8_t s_used[1024];
    __shared__ float   s_wval[4];
    __shared__ int32_t s_widx[4];

    const int b = int(blockIdx.x);
    if (b >= num_blocks) return;
    const int tid = int(threadIdx.x);
    const int block_len = (V + num_blocks - 1) / num_blocks;
    const int beg = b * block_len;
    const int end = (beg + block_len < V) ? (beg + block_len) : V;
    const int len = (end > beg) ? (end - beg) : 0;

    for (int i = tid; i < 1024; i += 256) {
        if (i < len) {
            s_data[i] = logits[beg + i];
            s_used[i] = 0;
        } else {
            s_data[i] = -3.402823466e+38f;
            s_used[i] = 1;
        }
    }
    __syncthreads();

    for (int r = 0; r < K; ++r) {
        float bv = -3.402823466e+38f;
        int32_t bi = -1;
        for (int i = tid; i < len; i += 256) {
            if (s_used[i] == 0) {
                const float v = s_data[i];
                if (bi < 0 || v > bv || (v == bv && i < bi)) {
                    bv = v;
                    bi = int32_t(i);
                }
            }
        }
        #pragma unroll
        for (int off = 32; off >= 1; off >>= 1) {
            const float pv = __shfl_xor(bv, off, 64);
            const int32_t pi = __shfl_xor(bi, off, 64);
            if (pi >= 0 && (bi < 0 || pv > bv || (pv == bv && pi < bi))) {
                bv = pv;
                bi = pi;
            }
        }
        if ((tid & 63) == 0) {
            s_wval[tid >> 6] = bv;
            s_widx[tid >> 6] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float mv = -3.402823466e+38f;
            int32_t mi = -1;
            for (int w = 0; w < 4; ++w) {
                const float wv = s_wval[w];
                const int32_t wi = s_widx[w];
                if (wi >= 0 && (mi < 0 || wv > mv || (wv == mv && wi < mi))) {
                    mv = wv;
                    mi = wi;
                }
            }
            const size_t out_off = size_t(b) * size_t(K) + size_t(r);
            out_vals[out_off] = mv;
            out_idxs[out_off] = (mi >= 0) ? int32_t(beg + mi) : -1;
            if (mi >= 0) s_used[mi] = 1;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// KDA Kernels (Kernelized Delta Attention, 128x128 FP32 state, K=4 ShortConv)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_kda_conv1d_silu_step(const uint16_t* __restrict__ in_bf16,
                            const uint16_t* __restrict__ w_bf16,
                            uint16_t*       __restrict__ conv_state_bf16,
                            uint16_t*       __restrict__ out_bf16,
                            int M, int proj_dim, int kernel_size) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= proj_dim) return;

    // Scalar register shift-register for kernel_size==4 (0 local array -> NZ=0)
    const size_t w_base = size_t(c) * size_t(kernel_size);
    const float w0 = (kernel_size >= 1) ? bf16_to_f32_d(w_bf16[w_base + 0]) : 0.0f;
    const float w1 = (kernel_size >= 2) ? bf16_to_f32_d(w_bf16[w_base + 1]) : 0.0f;
    const float w2 = (kernel_size >= 3) ? bf16_to_f32_d(w_bf16[w_base + 2]) : 0.0f;
    const float w3 = (kernel_size >= 4) ? bf16_to_f32_d(w_bf16[w_base + 3]) : 0.0f;

    float s0 = (kernel_size >= 1) ? bf16_to_f32_d(conv_state_bf16[w_base + 0]) : 0.0f;
    float s1 = (kernel_size >= 2) ? bf16_to_f32_d(conv_state_bf16[w_base + 1]) : 0.0f;
    float s2 = (kernel_size >= 3) ? bf16_to_f32_d(conv_state_bf16[w_base + 2]) : 0.0f;
    float s3 = (kernel_size >= 4) ? bf16_to_f32_d(conv_state_bf16[w_base + 3]) : 0.0f;

    for (int t = 0; t < M; ++t) {
        const float x_t = bf16_to_f32_d(in_bf16[size_t(t) * size_t(proj_dim) + size_t(c)]);
        if (kernel_size == 4) {
            s0 = s1;
            s1 = s2;
            s2 = s3;
            s3 = x_t;
            float acc = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
            out_bf16[size_t(t) * size_t(proj_dim) + size_t(c)] = f32_to_bf16_d(silu_f32_d(acc));
        } else {
            s0 = x_t;
            out_bf16[size_t(t) * size_t(proj_dim) + size_t(c)] = f32_to_bf16_d(silu_f32_d(x_t * w0));
        }
    }

    if (kernel_size >= 1) conv_state_bf16[w_base + 0] = f32_to_bf16_d(s0);
    if (kernel_size >= 2) conv_state_bf16[w_base + 1] = f32_to_bf16_d(s1);
    if (kernel_size >= 3) conv_state_bf16[w_base + 2] = f32_to_bf16_d(s2);
    if (kernel_size >= 4) conv_state_bf16[w_base + 3] = f32_to_bf16_d(s3);
}

__global__ __launch_bounds__(256, 4)
void k_kda_conv1d_silu_step_qkv3(
    const uint16_t* __restrict__ in_q, const uint16_t* __restrict__ w_q, uint16_t* __restrict__ st_q, uint16_t* __restrict__ out_q,
    const uint16_t* __restrict__ in_k, const uint16_t* __restrict__ w_k, uint16_t* __restrict__ st_k, uint16_t* __restrict__ out_k,
    const uint16_t* __restrict__ in_v, const uint16_t* __restrict__ w_v, uint16_t* __restrict__ st_v, uint16_t* __restrict__ out_v,
    int M, int proj_dim, int kernel_size) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= proj_dim) return;

    const int which = int(blockIdx.y);
    const uint16_t* __restrict__ in_bf16 = (which == 0) ? in_q : ((which == 1) ? in_k : in_v);
    const uint16_t* __restrict__ w_bf16  = (which == 0) ? w_q  : ((which == 1) ? w_k  : w_v);
    uint16_t* __restrict__ conv_state_bf16 = (which == 0) ? st_q : ((which == 1) ? st_k : st_v);
    uint16_t* __restrict__ out_bf16        = (which == 0) ? out_q : ((which == 1) ? out_k : out_v);

    const size_t w_base = size_t(c) * size_t(kernel_size);
    const float w0 = (kernel_size >= 1) ? bf16_to_f32_d(w_bf16[w_base + 0]) : 0.0f;
    const float w1 = (kernel_size >= 2) ? bf16_to_f32_d(w_bf16[w_base + 1]) : 0.0f;
    const float w2 = (kernel_size >= 3) ? bf16_to_f32_d(w_bf16[w_base + 2]) : 0.0f;
    const float w3 = (kernel_size >= 4) ? bf16_to_f32_d(w_bf16[w_base + 3]) : 0.0f;

    float s0 = (kernel_size >= 1) ? bf16_to_f32_d(conv_state_bf16[w_base + 0]) : 0.0f;
    float s1 = (kernel_size >= 2) ? bf16_to_f32_d(conv_state_bf16[w_base + 1]) : 0.0f;
    float s2 = (kernel_size >= 3) ? bf16_to_f32_d(conv_state_bf16[w_base + 2]) : 0.0f;
    float s3 = (kernel_size >= 4) ? bf16_to_f32_d(conv_state_bf16[w_base + 3]) : 0.0f;

    for (int t = 0; t < M; ++t) {
        const float x_t = bf16_to_f32_d(in_bf16[size_t(t) * size_t(proj_dim) + size_t(c)]);
        if (kernel_size == 4) {
            s0 = s1;
            s1 = s2;
            s2 = s3;
            s3 = x_t;
            float acc = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
            out_bf16[size_t(t) * size_t(proj_dim) + size_t(c)] = f32_to_bf16_d(silu_f32_d(acc));
        } else {
            s0 = x_t;
            out_bf16[size_t(t) * size_t(proj_dim) + size_t(c)] = f32_to_bf16_d(silu_f32_d(x_t * w0));
        }
    }

    if (kernel_size >= 1) conv_state_bf16[w_base + 0] = f32_to_bf16_d(s0);
    if (kernel_size >= 2) conv_state_bf16[w_base + 1] = f32_to_bf16_d(s1);
    if (kernel_size >= 3) conv_state_bf16[w_base + 2] = f32_to_bf16_d(s2);
    if (kernel_size >= 4) conv_state_bf16[w_base + 3] = f32_to_bf16_d(s3);
}

__global__ __launch_bounds__(256, 4)
void k_kda_gate_compute(const float* __restrict__ f_f32,
                        const float* __restrict__ A_log_f32,
                        const float* __restrict__ dt_bias_f32,
                        const float* __restrict__ b_f32,
                        float*       __restrict__ g_f32,
                        float*       __restrict__ beta_f32,
                        int M, int H, int D_head, int dt_bias_per_head, float lower_bound) {
    const int proj_dim = H * D_head;
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int total = M * proj_dim;
    if (idx < total) {
        const int col = idx % proj_dim;
        const int h = col / D_head;
        const float a = expf(A_log_f32[h]);
        const float bias = dt_bias_f32 ? dt_bias_f32[dt_bias_per_head ? h : col] : 0.0f;
        const float u = f_f32[idx] + bias;
        g_f32[idx] = lower_bound * sigmoid_f32_d(a * u);
    }
    if (idx < M * H) {
        beta_f32[idx] = sigmoid_f32_d(b_f32[idx]);
    }
}

// Column-block parallel KDA recurrent state kernel: grid=(H, 16), block=(128).
// Each block owns 8 columns j = col_blk*8 + (tid&7), split across 16 row-workers (tid>>3),
// caching 8 rows in scalar registers (NZ=0, SPILL=0) -> 1x S_h read + 1x write across all M steps!
__global__ __launch_bounds__(128, 4)
void k_kda_fused_recurrent(const uint16_t* __restrict__ q_bf16,
                           const uint16_t* __restrict__ k_bf16,
                           const uint16_t* __restrict__ v_bf16,
                           const float*    __restrict__ g_f32,
                           const float*    __restrict__ beta_f32,
                           float*          __restrict__ state_f32,
                           uint16_t*       __restrict__ out_bf16,
                           int M, int H, int D_head, float q_scale, float norm_eps) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_alpha[128];
    __shared__ float s_rq[2];
    __shared__ float s_rk[2];
    __shared__ float s_v[8];
    __shared__ float s_delta[8];
    __shared__ float s_red[16][8];

    const int h = int(blockIdx.x);
    const int col_blk = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    if (h >= H || D_head != 128) return;

    const int proj_dim = H * 128;
    const int j_base = col_blk * 8;
    const int r_grp = tid >> 3;
    const int c_loc = tid & 7;
    const int r_base = r_grp * 8;
    const int j = j_base + c_loc;
    float* S_h = state_f32 + size_t(h) * 16384u;

    float s0 = S_h[size_t(r_base + 0) * 128u + size_t(j)];
    float s1 = S_h[size_t(r_base + 1) * 128u + size_t(j)];
    float s2 = S_h[size_t(r_base + 2) * 128u + size_t(j)];
    float s3 = S_h[size_t(r_base + 3) * 128u + size_t(j)];
    float s4 = S_h[size_t(r_base + 4) * 128u + size_t(j)];
    float s5 = S_h[size_t(r_base + 5) * 128u + size_t(j)];
    float s6 = S_h[size_t(r_base + 6) * 128u + size_t(j)];
    float s7 = S_h[size_t(r_base + 7) * 128u + size_t(j)];

    for (int t = 0; t < M; ++t) {
        const size_t base_h = size_t(t) * size_t(proj_dim) + size_t(h) * 128u;
        const size_t off_t  = base_h + size_t(tid);
        const float q_raw = bf16_to_f32_d(q_bf16[off_t]);
        const float k_raw = bf16_to_f32_d(k_bf16[off_t]);
        const float g_val = g_f32[off_t];

        float qr = q_raw * q_raw;
        float kr = k_raw * k_raw;
        #pragma unroll
        for (int s = 32; s >= 1; s >>= 1) {
            qr += __shfl_xor(qr, s, 64);
            kr += __shfl_xor(kr, s, 64);
        }
        if ((tid & 63) == 0) {
            s_rq[tid >> 6] = qr;
            s_rk[tid >> 6] = kr;
        }
        if (tid < 8) {
            s_v[tid] = bf16_to_f32_d(v_bf16[base_h + size_t(j_base + tid)]);
        }
        __syncthreads();

        const float q_inv = rsqrtf((s_rq[0] + s_rq[1]) + norm_eps) * q_scale;
        const float k_inv = rsqrtf((s_rk[0] + s_rk[1]) + norm_eps);
        s_q[tid]     = q_raw * q_inv;
        s_k[tid]     = k_raw * k_inv;
        s_alpha[tid] = expf(g_val);
        __syncthreads();

        s0 *= s_alpha[r_base + 0]; s1 *= s_alpha[r_base + 1];
        s2 *= s_alpha[r_base + 2]; s3 *= s_alpha[r_base + 3];
        s4 *= s_alpha[r_base + 4]; s5 *= s_alpha[r_base + 5];
        s6 *= s_alpha[r_base + 6]; s7 *= s_alpha[r_base + 7];

        float vp = 0.0f;
        vp = fmaf(s0, s_k[r_base + 0], vp); vp = fmaf(s1, s_k[r_base + 1], vp);
        vp = fmaf(s2, s_k[r_base + 2], vp); vp = fmaf(s3, s_k[r_base + 3], vp);
        vp = fmaf(s4, s_k[r_base + 4], vp); vp = fmaf(s5, s_k[r_base + 5], vp);
        vp = fmaf(s6, s_k[r_base + 6], vp); vp = fmaf(s7, s_k[r_base + 7], vp);

        s_red[r_grp][c_loc] = vp;
        __syncthreads();

        if (tid < 8) {
            float vp_sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) vp_sum += s_red[r][tid];
            const float beta = beta_f32[size_t(t) * size_t(H) + size_t(h)];
            s_delta[tid] = beta * (s_v[tid] - vp_sum);
        }
        __syncthreads();

        const float dj = s_delta[c_loc];
        s0 = fmaf(s_k[r_base + 0], dj, s0); s1 = fmaf(s_k[r_base + 1], dj, s1);
        s2 = fmaf(s_k[r_base + 2], dj, s2); s3 = fmaf(s_k[r_base + 3], dj, s3);
        s4 = fmaf(s_k[r_base + 4], dj, s4); s5 = fmaf(s_k[r_base + 5], dj, s5);
        s6 = fmaf(s_k[r_base + 6], dj, s6); s7 = fmaf(s_k[r_base + 7], dj, s7);

        float op = 0.0f;
        op = fmaf(s0, s_q[r_base + 0], op); op = fmaf(s1, s_q[r_base + 1], op);
        op = fmaf(s2, s_q[r_base + 2], op); op = fmaf(s3, s_q[r_base + 3], op);
        op = fmaf(s4, s_q[r_base + 4], op); op = fmaf(s5, s_q[r_base + 5], op);
        op = fmaf(s6, s_q[r_base + 6], op); op = fmaf(s7, s_q[r_base + 7], op);

        s_red[r_grp][c_loc] = op;
        __syncthreads();

        if (tid < 8) {
            float o_sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) o_sum += s_red[r][tid];
            out_bf16[base_h + size_t(j_base + tid)] = f32_to_bf16_d(o_sum);
        }
        if (t + 1 < M) __syncthreads();
    }

    S_h[size_t(r_base + 0) * 128u + size_t(j)] = s0;
    S_h[size_t(r_base + 1) * 128u + size_t(j)] = s1;
    S_h[size_t(r_base + 2) * 128u + size_t(j)] = s2;
    S_h[size_t(r_base + 3) * 128u + size_t(j)] = s3;
    S_h[size_t(r_base + 4) * 128u + size_t(j)] = s4;
    S_h[size_t(r_base + 5) * 128u + size_t(j)] = s5;
    S_h[size_t(r_base + 6) * 128u + size_t(j)] = s6;
    S_h[size_t(r_base + 7) * 128u + size_t(j)] = s7;
}

__global__ __launch_bounds__(128, 4)
void k_kda_fused_rmsnorm_gated(const uint16_t* __restrict__ o_bf16,
                               const uint16_t* __restrict__ g_proj_bf16,
                               const float*    __restrict__ norm_w_f32,
                               uint16_t*       __restrict__ out_bf16,
                               int M, int H, int D_head, int norm_w_len, float eps) {
    __shared__ float smem[128];
    const int mh = int(blockIdx.x);
    const int m  = mh / H;
    const int h  = mh % H;
    const int d  = int(threadIdx.x);
    if (m >= M || d >= D_head) return;

    const size_t off = (size_t(m) * size_t(H) + size_t(h)) * size_t(D_head) + size_t(d);
    const float o_val = bf16_to_f32_d(o_bf16[off]);
    smem[d] = o_val * o_val;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (d < s) smem[d] += smem[d + s];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(smem[0] / float(D_head) + eps);
    const int w_idx = (norm_w_len == D_head) ? d : ((h * D_head + d) % norm_w_len);
    const float w = norm_w_f32[w_idx];
    const float gate = sigmoid_f32_d(bf16_to_f32_d(g_proj_bf16[off]));
    out_bf16[off] = f32_to_bf16_d(o_val * inv_rms * w * gate);
}

// ---------------------------------------------------------------------------
// Gated MLA + Host-Precomputed M-RoPE Kernels (TRIG=0)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_mla_kv_norm_and_cache(const uint16_t* __restrict__ kv_a_bf16,
                             const uint16_t* __restrict__ kv_a_norm_w_bf16,
                             const float*    __restrict__ cos_f32,
                             const float*    __restrict__ sin_f32,
                             uint16_t*       __restrict__ kv_cache_f16,
                             int start_pos, int kv_lora, int rope_dim, int rope_interleave, float eps) {
    __shared__ float smem[256];
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int total_dim = kv_lora + rope_dim;
    const size_t in_base = size_t(m) * size_t(total_dim);
    const size_t cache_base = size_t(start_pos + m) * size_t(total_dim);

    // 1. RMSNorm kv_c [0..kv_lora) -> FP16 cache
    float sum_sq = 0.0f;
    for (int d = tid; d < kv_lora; d += 256) {
        float v = bf16_to_f32_d(kv_a_bf16[in_base + size_t(d)]);
        sum_sq += v * v;
    }
    float inv_rms = rsqrtf(block_reduce_sum_256(sum_sq, smem) / float(kv_lora) + eps);
    for (int d = tid; d < kv_lora; d += 256) {
        float v = bf16_to_f32_d(kv_a_bf16[in_base + size_t(d)]) * inv_rms * bf16_to_f32_d(kv_a_norm_w_bf16[d]);
        kv_cache_f16[cache_base + size_t(d)] = f32_to_f16_d(v);
    }

    // 2. M-RoPE on k_pe [kv_lora .. kv_lora + rope_dim)
    const int half_rope = rope_dim >> 1;
    if (tid < half_rope) {
        const float c = cos_f32[size_t(m) * size_t(half_rope) + size_t(tid)];
        const float s = sin_f32[size_t(m) * size_t(half_rope) + size_t(tid)];
        const int i0 = rope_interleave ? (2 * tid) : tid;
        const int i1 = rope_interleave ? (2 * tid + 1) : (tid + half_rope);
        const float x0 = bf16_to_f32_d(kv_a_bf16[in_base + size_t(kv_lora + i0)]);
        const float x1 = bf16_to_f32_d(kv_a_bf16[in_base + size_t(kv_lora + i1)]);
        kv_cache_f16[cache_base + size_t(kv_lora + i0)] = f32_to_f16_d(x0 * c - x1 * s);
        kv_cache_f16[cache_base + size_t(kv_lora + i1)] = f32_to_f16_d(x1 * c + x0 * s);
    }
}

__global__ __launch_bounds__(256, 4)
void k_mla_apply_rope_q(uint16_t*    __restrict__ q_full_bf16,
                        const float* __restrict__ cos_f32,
                        const float* __restrict__ sin_f32,
                        int M, int H_local, int q_head_dim, int nope_dim, int rope_dim, int rope_interleave) {
    const int half_rope = rope_dim >> 1;
    const int mh = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int total = M * H_local * half_rope;
    if (mh >= total) return;

    const int pair = mh % half_rope;
    const int h = (mh / half_rope) % H_local;
    const int m = mh / (half_rope * H_local);

    const float c = cos_f32[size_t(m) * size_t(half_rope) + size_t(pair)];
    const float s = sin_f32[size_t(m) * size_t(half_rope) + size_t(pair)];
    const size_t base = (size_t(m) * size_t(H_local) + size_t(h)) * size_t(q_head_dim) + size_t(nope_dim);
    const int i0 = rope_interleave ? (2 * pair) : pair;
    const int i1 = rope_interleave ? (2 * pair + 1) : (pair + half_rope);
    const float x0 = bf16_to_f32_d(q_full_bf16[base + size_t(i0)]);
    const float x1 = bf16_to_f32_d(q_full_bf16[base + size_t(i1)]);
    q_full_bf16[base + size_t(i0)] = f32_to_bf16_d(x0 * c - x1 * s);
    q_full_bf16[base + size_t(i1)] = f32_to_bf16_d(x1 * c + x0 * s);
}

// W_UK layout per local head: [H_local, kv_lora, nope_dim]
__global__ __launch_bounds__(256, 2)
void k_mla_q_abs_project(const uint16_t* __restrict__ q_full_bf16,
                         const uint16_t* __restrict__ w_uk_f16,
                         float*          __restrict__ q_abs_f32,
                         int M, int H_local, int q_head_dim, int nope_dim, int kv_lora) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int mh = int(blockIdx.y);
    const int m = mh / H_local;
    const int h = mh % H_local;
    if (m >= M || c >= kv_lora) return;

    const uint16_t* q_vec = q_full_bf16 + (size_t(m) * size_t(H_local) + size_t(h)) * size_t(q_head_dim);
    const uint16_t* w_row = w_uk_f16 + (size_t(h) * size_t(kv_lora) + size_t(c)) * size_t(nope_dim);
    float acc = 0.0f;
    for (int d = 0; d < nope_dim; ++d) {
        acc += bf16_to_f32_d(q_vec[d]) * f16_to_f32_d(w_row[d]);
    }
    q_abs_f32[size_t(mh) * size_t(kv_lora) + size_t(c)] = acc;
}

// Coalesced uint4 + LDS fast path for nope_dim==128: grid=(kv_lora/8, M*H_local), block=(128)
__global__ __launch_bounds__(128, 4)
void k_mla_q_abs_project_128(const uint16_t* __restrict__ q_full_bf16,
                             const uint16_t* __restrict__ w_uk_f16,
                             float*          __restrict__ q_abs_f32,
                             int M, int H_local, int q_head_dim, int kv_lora) {
    __shared__ float s_q[128];
    const int tid = int(threadIdx.x);
    const int mh  = int(blockIdx.y);
    const int m   = mh / H_local;
    const int h   = mh % H_local;
    if (m >= M) return;

    const uint16_t* q_vec = q_full_bf16 + (size_t(m) * size_t(H_local) + size_t(h)) * size_t(q_head_dim);
    s_q[tid] = bf16_to_f32_d(q_vec[tid]);
    __syncthreads();

    const int lr  = tid >> 4;
    const int w16 = tid & 15;
    const int c   = int(blockIdx.x) * 8 + lr;
    if (c >= kv_lora) return;

    const uint4 wv = reinterpret_cast<const uint4*>(w_uk_f16 + (size_t(h) * size_t(kv_lora) + size_t(c)) * 128u)[w16];
    const int base_q = w16 * 8;
    float acc = 0.0f;
    acc = fmaf(s_q[base_q + 0], f16_to_f32_d(uint16_t(wv.x)),       acc);
    acc = fmaf(s_q[base_q + 1], f16_to_f32_d(uint16_t(wv.x >> 16)), acc);
    acc = fmaf(s_q[base_q + 2], f16_to_f32_d(uint16_t(wv.y)),       acc);
    acc = fmaf(s_q[base_q + 3], f16_to_f32_d(uint16_t(wv.y >> 16)), acc);
    acc = fmaf(s_q[base_q + 4], f16_to_f32_d(uint16_t(wv.z)),       acc);
    acc = fmaf(s_q[base_q + 5], f16_to_f32_d(uint16_t(wv.z >> 16)), acc);
    acc = fmaf(s_q[base_q + 6], f16_to_f32_d(uint16_t(wv.w)),       acc);
    acc = fmaf(s_q[base_q + 7], f16_to_f32_d(uint16_t(wv.w >> 16)), acc);
    acc += __shfl_xor(acc, 1, 64);
    acc += __shfl_xor(acc, 2, 64);
    acc += __shfl_xor(acc, 4, 64);
    acc += __shfl_xor(acc, 8, 64);
    if (w16 == 0) q_abs_f32[size_t(mh) * size_t(kv_lora) + size_t(c)] = acc;
}

// Absorbed causal online-softmax attention: grid=(M * H_local), block=(256)
__global__ __launch_bounds__(256, 2)
void k_mla_absorbed_causal(const float*    __restrict__ q_abs_f32,
                           const uint16_t* __restrict__ q_full_bf16,
                           const uint16_t* __restrict__ kv_cache_f16,
                           float*          __restrict__ o_latent_f32,
                           int H_local, int q_head_dim, int nope_dim,
                           int kv_lora, int rope_dim, int start_pos, float attn_scale) {
    __shared__ float smem[256];
    const int mh = int(blockIdx.x);
    const int m  = mh / H_local;
    const int tid = int(threadIdx.x);
    const int key_len = start_pos + m + 1;
    const int total_kv_dim = kv_lora + rope_dim;

    const float* q_a = q_abs_f32 + size_t(mh) * size_t(kv_lora);
    const uint16_t* q_r = q_full_bf16 + size_t(mh) * size_t(q_head_dim) + size_t(nope_dim);

    // kv_lora == 512 -> 2 registers per thread (scalar o0, o1, zero array -> NZ=0)
    float o0 = 0.0f;
    float o1 = 0.0f;
    const bool has1 = (tid + 256) < kv_lora;
    const bool has_extra = (tid + 512) < kv_lora;
    float m_max = -1e38f;
    float l_sum = 0.0f;

    const float q0 = (tid < kv_lora) ? q_a[tid] : 0.0f;
    const float q1 = has1 ? q_a[tid + 256] : 0.0f;
    const float qr = (tid < rope_dim) ? bf16_to_f32_d(q_r[tid]) : 0.0f;

    for (int t = 0; t < key_len; ++t) {
        const uint16_t* kv_t = kv_cache_f16 + size_t(t) * size_t(total_kv_dim);
        const float k0 = (tid < kv_lora) ? f16_to_f32_d(kv_t[tid]) : 0.0f;
        const float k1 = has1 ? f16_to_f32_d(kv_t[tid + 256]) : 0.0f;
        float dot_part = q0 * k0 + q1 * k1;
        if (tid < rope_dim) {
            dot_part += qr * f16_to_f32_d(kv_t[kv_lora + tid]);
        }
        if (has_extra) {
            for (int c = tid + 512; c < kv_lora; c += 256) {
                dot_part += q_a[c] * f16_to_f32_d(kv_t[c]);
            }
        }
        const float score = block_reduce_sum_256(dot_part, smem) * attn_scale;

        const float new_max = (score > m_max) ? score : m_max;
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);
        l_sum = l_sum * alpha + p;
        o0 = o0 * alpha + p * k0;
        o1 = o1 * alpha + p * k1;
        m_max = new_max;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* o_out = o_latent_f32 + size_t(mh) * size_t(kv_lora);
    if (tid < kv_lora) o_out[tid] = o0 * inv_l;
    if (has1) o_out[tid + 256] = o1 * inv_l;
}

// Fast 0-LDS, 0-barrier Wave64 FlashDecoding MLA kernel (kv_lora == 512, rope_dim == 64)
// Grid = dim3(M * H_local, num_splits), Block = dim3(64).
// When num_splits == 1, writes normalized output directly to d_o_latent_f32.
// When num_splits > 1, writes unnormalized partial (o_part, m_part, l_part) for k_mla_absorbed_merge.
__global__ __launch_bounds__(64, 4)
void k_mla_absorbed_causal_wave64_splitk(
    const float*    __restrict__ q_abs_f32,
    const uint16_t* __restrict__ q_full_bf16,
    const uint16_t* __restrict__ kv_cache_f16,
    float*          __restrict__ out_f32,
    float*          __restrict__ m_part,
    float*          __restrict__ l_part,
    int H_local, int q_head_dim, int nope_dim,
    int start_pos, float attn_scale, int num_splits)
{
    constexpr float kLog2E = 1.4426950408889634f;
    const int mh    = int(blockIdx.x);
    const int split = int(blockIdx.y);
    const int lane  = int(threadIdx.x);
    const int m     = mh / H_local;
    const int key_len = start_pos + m + 1;

    const int chunk = (key_len + num_splits - 1) / num_splits;
    const int t_beg = split * chunk;
    const int t_end = (t_beg + chunk < key_len) ? (t_beg + chunk) : key_len;

    const float* q_a = q_abs_f32 + size_t(mh) * 512u + size_t(lane) * 8u;
    const uint16_t* q_r = q_full_bf16 + size_t(mh) * size_t(q_head_dim) + size_t(nope_dim);

    const float q0 = q_a[0], q1 = q_a[1], q2 = q_a[2], q3 = q_a[3];
    const float q4 = q_a[4], q5 = q_a[5], q6 = q_a[6], q7 = q_a[7];
    const float qr = bf16_to_f32_d(q_r[lane]);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_max = -1e38f;
    float l_sum = 0.0f;
    const float scaled_attn = attn_scale * kLog2E;

    for (int t = t_beg; t < t_end; ++t) {
        const uint16_t* kv_t = kv_cache_f16 + size_t(t) * 576u;
        const uint4 kv4 = reinterpret_cast<const uint4*>(kv_t)[lane];
        const float k0 = f16_to_f32_d(uint16_t(kv4.x));
        const float k1 = f16_to_f32_d(uint16_t(kv4.x >> 16));
        const float k2 = f16_to_f32_d(uint16_t(kv4.y));
        const float k3 = f16_to_f32_d(uint16_t(kv4.y >> 16));
        const float k4 = f16_to_f32_d(uint16_t(kv4.z));
        const float k5 = f16_to_f32_d(uint16_t(kv4.z >> 16));
        const float k6 = f16_to_f32_d(uint16_t(kv4.w));
        const float k7 = f16_to_f32_d(uint16_t(kv4.w >> 16));
        const float kr = f16_to_f32_d(kv_t[512 + lane]);

        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3
                  + q4 * k4 + q5 * k5 + q6 * k6 + q7 * k7
                  + qr * kr;
        #pragma unroll
        for (int off = 32; off >= 1; off >>= 1) {
            dot += __shfl_xor(dot, off, 64);
        }
        const float score = dot * scaled_attn;

        const float new_max = (score > m_max) ? score : m_max;
        const float alpha = exp2f(m_max - new_max);
        const float p = exp2f(score - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        o0 = fmaf(o0, alpha, p * k0);
        o1 = fmaf(o1, alpha, p * k1);
        o2 = fmaf(o2, alpha, p * k2);
        o3 = fmaf(o3, alpha, p * k3);
        o4 = fmaf(o4, alpha, p * k4);
        o5 = fmaf(o5, alpha, p * k5);
        o6 = fmaf(o6, alpha, p * k6);
        o7 = fmaf(o7, alpha, p * k7);
        m_max = new_max;
    }

    if (num_splits == 1) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float* dst = out_f32 + size_t(mh) * 512u + size_t(lane) * 8u;
        dst[0] = o0 * inv_l; dst[1] = o1 * inv_l; dst[2] = o2 * inv_l; dst[3] = o3 * inv_l;
        dst[4] = o4 * inv_l; dst[5] = o5 * inv_l; dst[6] = o6 * inv_l; dst[7] = o7 * inv_l;
    } else {
        const size_t ms_idx = size_t(mh) * size_t(num_splits) + size_t(split);
        float* dst = out_f32 + ms_idx * 512u + size_t(lane) * 8u;
        dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
        dst[4] = o4; dst[5] = o5; dst[6] = o6; dst[7] = o7;
        if (lane == 0) {
            m_part[ms_idx] = m_max;
            l_part[ms_idx] = l_sum;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_mla_absorbed_merge(
    const float* __restrict__ o_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    float*       __restrict__ o_latent_f32,
    int kv_lora, int num_splits)
{
    const int mh = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const size_t base_ms = size_t(mh) * size_t(num_splits);
    const float* mp = m_part + base_ms;
    const float* lp = l_part + base_ms;

    float m_global = -1e38f;
    for (int s = 0; s < num_splits; ++s) {
        if (lp[s] > 0.0f && mp[s] > m_global) {
            m_global = mp[s];
        }
    }

    float l_global = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const bool has1 = (tid + 256) < kv_lora;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = lp[s];
        if (ls > 0.0f) {
            const float w = exp2f(mp[s] - m_global);
            l_global += ls * w;
            const float* os = o_part + (base_ms + size_t(s)) * size_t(kv_lora);
            if (tid < kv_lora) acc0 = fmaf(os[tid], w, acc0);
            if (has1)          acc1 = fmaf(os[tid + 256], w, acc1);
        }
    }
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    float* o_out = o_latent_f32 + size_t(mh) * size_t(kv_lora);
    if (tid < kv_lora) o_out[tid] = acc0 * inv_l;
    if (has1)          o_out[tid + 256] = acc1 * inv_l;
}

// W_UV layout per local head: [H_local, v_dim, kv_lora]
__global__ __launch_bounds__(256, 2)
void k_mla_v_uv_project_and_gate(const float*    __restrict__ o_latent_f32,
                                 const uint16_t* __restrict__ w_uv_f16,
                                 const uint16_t* __restrict__ g_proj_bf16,
                                 uint16_t*       __restrict__ out_bf16,
                                 int M, int H_local, int kv_lora, int v_dim) {
    const int d = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int mh = int(blockIdx.y);
    const int m = mh / H_local;
    const int h = mh % H_local;
    if (m >= M || d >= v_dim) return;

    const float* o_vec = o_latent_f32 + size_t(mh) * size_t(kv_lora);
    const uint16_t* w_row = w_uv_f16 + (size_t(h) * size_t(v_dim) + size_t(d)) * size_t(kv_lora);
    float acc = 0.0f;
    for (int c = 0; c < kv_lora; ++c) {
        acc += o_vec[c] * f16_to_f32_d(w_row[c]);
    }
    const float gate = sigmoid_f32_d(bf16_to_f32_d(g_proj_bf16[size_t(m) * size_t(H_local) + size_t(h)]));
    out_bf16[size_t(mh) * size_t(v_dim) + size_t(d)] = f32_to_bf16_d(acc * gate);
}

// Coalesced uint4 + LDS fast path for kv_lora==512: grid=(v_dim/8, M*H_local), block=(128)
__global__ __launch_bounds__(128, 4)
void k_mla_v_uv_project_and_gate_512(const float*    __restrict__ o_latent_f32,
                                     const uint16_t* __restrict__ w_uv_f16,
                                     const uint16_t* __restrict__ g_proj_bf16,
                                     uint16_t*       __restrict__ out_bf16,
                                     int M, int H_local, int v_dim) {
    __shared__ float s_o[512];
    const int tid = int(threadIdx.x);
    const int mh  = int(blockIdx.y);
    const int m   = mh / H_local;
    const int h   = mh % H_local;
    if (m >= M) return;

    const float* o_vec = o_latent_f32 + size_t(mh) * 512u;
    s_o[tid +   0] = o_vec[tid +   0];
    s_o[tid + 128] = o_vec[tid + 128];
    s_o[tid + 256] = o_vec[tid + 256];
    s_o[tid + 384] = o_vec[tid + 384];
    __syncthreads();

    const int lr  = tid >> 4;
    const int w16 = tid & 15;
    const int d   = int(blockIdx.x) * 8 + lr;
    if (d >= v_dim) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_uv_f16 + (size_t(h) * size_t(v_dim) + size_t(d)) * 512u);
    float acc = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint4 wv = w4[b * 16 + w16];
        const int bo = (b * 16 + w16) * 8;
        acc = fmaf(s_o[bo + 0], f16_to_f32_d(uint16_t(wv.x)),       acc);
        acc = fmaf(s_o[bo + 1], f16_to_f32_d(uint16_t(wv.x >> 16)), acc);
        acc = fmaf(s_o[bo + 2], f16_to_f32_d(uint16_t(wv.y)),       acc);
        acc = fmaf(s_o[bo + 3], f16_to_f32_d(uint16_t(wv.y >> 16)), acc);
        acc = fmaf(s_o[bo + 4], f16_to_f32_d(uint16_t(wv.z)),       acc);
        acc = fmaf(s_o[bo + 5], f16_to_f32_d(uint16_t(wv.z >> 16)), acc);
        acc = fmaf(s_o[bo + 6], f16_to_f32_d(uint16_t(wv.w)),       acc);
        acc = fmaf(s_o[bo + 7], f16_to_f32_d(uint16_t(wv.w >> 16)), acc);
    }
    acc += __shfl_xor(acc, 1, 64);
    acc += __shfl_xor(acc, 2, 64);
    acc += __shfl_xor(acc, 4, 64);
    acc += __shfl_xor(acc, 8, 64);
    if (w16 == 0) {
        const float gate = sigmoid_f32_d(bf16_to_f32_d(g_proj_bf16[size_t(m) * size_t(H_local) + size_t(h)]));
        out_bf16[size_t(mh) * size_t(v_dim) + size_t(d)] = f32_to_bf16_d(acc * gate);
    }
}

// ---------------------------------------------------------------------------
// Group-Limited Top-K MoE Router (0 local arrays -> NZ=0)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_group_limited_topk_router(const float* __restrict__ logits,
                                 const float* __restrict__ bias,
                                 int32_t*     __restrict__ topk_ids,
                                 float*       __restrict__ topk_weights,
                                 int M, int num_experts, int n_group, int topk_group,
                                 int top_k, float routed_scaling_factor) {
    __shared__ float s_prob[1024];
    __shared__ float s_choice[1024];
    __shared__ float s_grp_score[64];
    __shared__ uint8_t s_grp_keep[64];

    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (m >= M) return;

    const int capped_e = (num_experts <= 1024) ? num_experts : 1024;
    const float* row = logits + size_t(m) * size_t(num_experts);
    for (int e = tid; e < capped_e; e += 256) {
        const float p = sigmoid_f32_d(row[e]);
        s_prob[e] = p;
        s_choice[e] = p + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();

    // Per-group top-2 sum
    const int grp_sz = capped_e / n_group;
    if (tid < n_group && tid < 64) {
        float top1 = -1e38f;
        float top2 = -1e38f;
        const int g0 = tid * grp_sz;
        for (int i = 0; i < grp_sz; ++i) {
            const float v = s_choice[g0 + i];
            if (v > top1) {
                top2 = top1;
                top1 = v;
            } else if (v > top2) {
                top2 = v;
            }
        }
        s_grp_score[tid] = top1 + top2;
        s_grp_keep[tid] = 0;
    }
    __syncthreads();

    if (tid == 0) {
        // Select topk_group groups
        for (int kg = 0; kg < topk_group; ++kg) {
            int best_g = -1;
            float best_s = -1e38f;
            for (int g = 0; g < n_group; ++g) {
                if (!s_grp_keep[g] && s_grp_score[g] > best_s) {
                    best_s = s_grp_score[g];
                    best_g = g;
                }
            }
            if (best_g >= 0) s_grp_keep[best_g] = 1;
        }
    }
    __syncthreads();

    for (int e = tid; e < capped_e; e += 256) {
        const int g = e / grp_sz;
        if (!s_grp_keep[g]) s_choice[e] = -1e38f;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t* out_ids = topk_ids + size_t(m) * size_t(top_k);
        float*   out_wts = topk_weights + size_t(m) * size_t(top_k);
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = 0;
            float best_c = -1e38f;
            for (int e = 0; e < capped_e; ++e) {
                if (s_choice[e] > best_c) {
                    best_c = s_choice[e];
                    best_e = e;
                }
            }
            out_ids[k] = int32_t(best_e);
            const float p = s_prob[best_e];
            out_wts[k] = p;
            w_sum += p;
            s_choice[best_e] = -1e38f;
        }
        const float norm = routed_scaling_factor / (w_sum + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            out_wts[k] *= norm;
        }
    }
}

// ---------------------------------------------------------------------------
// Host Launch Wrappers
// ---------------------------------------------------------------------------
void launch_embed_lookup_bf16(const uint16_t* d_embed_bf16, const int32_t* d_tok_ids,
                              uint16_t* d_out_bf16, int M, int hidden, int vocab_size, hipStream_t stream) {
    if (M <= 0 || hidden <= 0) return;
    hipLaunchKernelGGL(k_embed_lookup_bf16, dim3((hidden + 255) / 256, M), dim3(256), 0, stream,
                       d_embed_bf16, d_tok_ids, d_out_bf16, M, hidden, vocab_size);
}

void launch_add_bf16_inplace(uint16_t* d_x_bf16, const uint16_t* d_delta_bf16, int total, hipStream_t stream) {
    if (total <= 0) return;
    hipLaunchKernelGGL(k_add_bf16_inplace, dim3((total + 255) / 256), dim3(256), 0, stream, d_x_bf16, d_delta_bf16, total);
}

void launch_add_f32_to_bf16_inplace(uint16_t* d_x_bf16, const float* d_delta_f32, int total, hipStream_t stream) {
    if (total <= 0) return;
    hipLaunchKernelGGL(k_add_f32_to_bf16_inplace, dim3((total + 255) / 256), dim3(256), 0, stream, d_x_bf16, d_delta_f32, total);
}

void launch_scale_bf16_inplace(uint16_t* d_x_bf16, float scale, int total, hipStream_t stream) {
    if (total <= 0) return;
    hipLaunchKernelGGL(k_scale_bf16_inplace, dim3((total + 255) / 256), dim3(256), 0, stream, d_x_bf16, scale, total);
}

void launch_f32_to_bf16(const float* d_in_f32, uint16_t* d_out_bf16, int total, hipStream_t stream) {
    if (total <= 0) return;
    hipLaunchKernelGGL(k_f32_to_bf16, dim3((total + 255) / 256), dim3(256), 0, stream, d_in_f32, d_out_bf16, total);
}

void launch_bf16_to_f32(const uint16_t* d_in_bf16, float* d_out_f32, int total, hipStream_t stream) {
    if (total <= 0) return;
    hipLaunchKernelGGL(k_bf16_to_f32, dim3((total + 255) / 256), dim3(256), 0, stream, d_in_bf16, d_out_f32, total);
}

void launch_rmsnorm_bf16(const uint16_t* d_x_bf16, const uint16_t* d_w_bf16,
                         uint16_t* d_y_bf16, int M, int D, float eps, hipStream_t stream) {
    if (M <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_rmsnorm_bf16, dim3(M), dim3(256), 0, stream, d_x_bf16, d_w_bf16, d_y_bf16, D, eps);
}

void launch_rmsnorm_f32w_bf16(const uint16_t* d_x_bf16, const float* d_w_f32,
                             uint16_t* d_y_bf16, int M, int D, float eps, hipStream_t stream) {
    if (M <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_rmsnorm_f32w_bf16, dim3(M), dim3(256), 0, stream, d_x_bf16, d_w_f32, d_y_bf16, D, eps);
}

void launch_rmsnorm_strided_bf16(const uint16_t* d_x_bf16, int stride_x, int offset_x,
                                 const uint16_t* d_w_bf16, uint16_t* d_y_bf16,
                                 int stride_y, int offset_y, int M, int D, float eps, hipStream_t stream) {
    if (M <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_rmsnorm_strided_bf16, dim3(M), dim3(256), 0, stream,
                       d_x_bf16, stride_x, offset_x, d_w_bf16, d_y_bf16, stride_y, offset_y, D, eps);
}

void launch_layernorm_f32(const float* d_x_f32, const float* d_gamma_f32,
                          const float* d_beta_f32, float* d_y_f32, int M, int D, float eps, hipStream_t stream) {
    if (M <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_layernorm_f32, dim3(M), dim3(256), 0, stream, d_x_f32, d_gamma_f32, d_beta_f32, d_y_f32, D, eps);
}

void launch_argmax_f32(const float* d_logits_f32, int32_t* d_out_id, int V, hipStream_t stream) {
    if (V <= 0) return;
    hipLaunchKernelGGL(k_argmax_f32, dim3(1), dim3(256), 0, stream, d_logits_f32, d_out_id, V);
}

void launch_topk_blocks_f32(const float* d_logits_f32, float* d_out_vals, int32_t* d_out_idxs,
                            int V, int K, int num_blocks, hipStream_t stream) {
    if (V <= 0 || K <= 0 || num_blocks <= 0) return;
    hipLaunchKernelGGL(k_topk_blocks_f32, dim3(num_blocks), dim3(256), 0, stream,
                       d_logits_f32, d_out_vals, d_out_idxs, V, K, num_blocks);
}

void launch_kda_conv1d_silu_step(const uint16_t* d_in_bf16, const uint16_t* d_w_bf16,
                                 uint16_t* d_conv_state_bf16, uint16_t* d_out_bf16,
                                 int M, int proj_dim, int kernel_size, hipStream_t stream) {
    if (M <= 0 || proj_dim <= 0) return;
    hipLaunchKernelGGL(k_kda_conv1d_silu_step, dim3((proj_dim + 255) / 256), dim3(256), 0, stream,
                       d_in_bf16, d_w_bf16, d_conv_state_bf16, d_out_bf16, M, proj_dim, kernel_size);
}

void launch_kda_conv1d_silu_step_qkv3(const uint16_t* d_in_q_bf16, const uint16_t* d_w_q_bf16,
                                      uint16_t* d_state_q_bf16, uint16_t* d_out_q_bf16,
                                      const uint16_t* d_in_k_bf16, const uint16_t* d_w_k_bf16,
                                      uint16_t* d_state_k_bf16, uint16_t* d_out_k_bf16,
                                      const uint16_t* d_in_v_bf16, const uint16_t* d_w_v_bf16,
                                      uint16_t* d_state_v_bf16, uint16_t* d_out_v_bf16,
                                      int M, int proj_dim, int kernel_size, hipStream_t stream) {
    if (M <= 0 || proj_dim <= 0) return;
    hipLaunchKernelGGL(k_kda_conv1d_silu_step_qkv3, dim3((proj_dim + 255) / 256, 3), dim3(256), 0, stream,
                       d_in_q_bf16, d_w_q_bf16, d_state_q_bf16, d_out_q_bf16,
                       d_in_k_bf16, d_w_k_bf16, d_state_k_bf16, d_out_k_bf16,
                       d_in_v_bf16, d_w_v_bf16, d_state_v_bf16, d_out_v_bf16,
                       M, proj_dim, kernel_size);
}

void launch_kda_gate_compute(const float* d_f_f32, const float* d_A_log_f32,
                             const float* d_dt_bias_f32, const float* d_b_f32,
                             float* d_g_f32, float* d_beta_f32,
                             int M, int H, int D_head, int dt_bias_per_head,
                             float lower_bound, hipStream_t stream) {
    const int tot = M * H * D_head;
    if (tot <= 0) return;
    hipLaunchKernelGGL(k_kda_gate_compute, dim3((tot + 255) / 256), dim3(256), 0, stream,
                       d_f_f32, d_A_log_f32, d_dt_bias_f32, d_b_f32, d_g_f32, d_beta_f32,
                       M, H, D_head, dt_bias_per_head, lower_bound);
}

void launch_kda_fused_recurrent(const uint16_t* d_q_bf16, const uint16_t* d_k_bf16,
                                const uint16_t* d_v_bf16, const float* d_g_f32,
                                const float* d_beta_f32, float* d_state_f32,
                                uint16_t* d_out_bf16, int M, int H, int D_head,
                                float q_scale, float norm_eps, hipStream_t stream) {
    if (M <= 0 || H <= 0) return;
    hipLaunchKernelGGL(k_kda_fused_recurrent, dim3(H, 16), dim3(128), 0, stream,
                       d_q_bf16, d_k_bf16, d_v_bf16, d_g_f32, d_beta_f32,
                       d_state_f32, d_out_bf16, M, H, D_head, q_scale, norm_eps);
}

void launch_kda_fused_rmsnorm_gated(const uint16_t* d_o_bf16, const uint16_t* d_g_proj_bf16,
                                    const float* d_norm_w_f32, uint16_t* d_out_bf16,
                                    int M, int H, int D_head, int norm_w_len, float eps, hipStream_t stream) {
    if (M <= 0 || H <= 0) return;
    hipLaunchKernelGGL(k_kda_fused_rmsnorm_gated, dim3(M * H), dim3(128), 0, stream,
                       d_o_bf16, d_g_proj_bf16, d_norm_w_f32, d_out_bf16, M, H, D_head, norm_w_len, eps);
}

void launch_mla_kv_norm_and_cache(const uint16_t* d_kv_a_bf16, const uint16_t* d_kv_a_norm_w_bf16,
                                  const float* d_cos_f32, const float* d_sin_f32,
                                  uint16_t* d_kv_cache_f16, int M, int start_pos,
                                  int kv_lora, int rope_dim, int rope_interleave, float eps, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(k_mla_kv_norm_and_cache, dim3(M), dim3(256), 0, stream,
                       d_kv_a_bf16, d_kv_a_norm_w_bf16, d_cos_f32, d_sin_f32, d_kv_cache_f16,
                       start_pos, kv_lora, rope_dim, rope_interleave, eps);
}

void launch_mla_apply_rope_q(uint16_t* d_q_full_bf16, const float* d_cos_f32, const float* d_sin_f32,
                             int M, int H_local, int q_head_dim, int nope_dim,
                             int rope_dim, int rope_interleave, hipStream_t stream) {
    const int tot = M * H_local * (rope_dim >> 1);
    if (tot <= 0) return;
    hipLaunchKernelGGL(k_mla_apply_rope_q, dim3((tot + 255) / 256), dim3(256), 0, stream,
                       d_q_full_bf16, d_cos_f32, d_sin_f32, M, H_local, q_head_dim, nope_dim, rope_dim, rope_interleave);
}

void launch_mla_q_abs_project(const uint16_t* d_q_full_bf16, const uint16_t* d_w_uk_f16,
                              float* d_q_abs_f32, int M, int H_local,
                              int q_head_dim, int nope_dim, int kv_lora, hipStream_t stream) {
    if (M <= 0 || H_local <= 0) return;
    if (nope_dim == 128 && (kv_lora & 7) == 0) {
        hipLaunchKernelGGL(k_mla_q_abs_project_128, dim3(kv_lora / 8, M * H_local), dim3(128), 0, stream,
                           d_q_full_bf16, d_w_uk_f16, d_q_abs_f32, M, H_local, q_head_dim, kv_lora);
        return;
    }
    hipLaunchKernelGGL(k_mla_q_abs_project, dim3((kv_lora + 255) / 256, M * H_local), dim3(256), 0, stream,
                       d_q_full_bf16, d_w_uk_f16, d_q_abs_f32, M, H_local, q_head_dim, nope_dim, kv_lora);
}

void launch_mla_absorbed_causal(const float* d_q_abs_f32, const uint16_t* d_q_full_bf16,
                                const uint16_t* d_kv_cache_f16, float* d_o_latent_f32,
                                int M, int H_local, int q_head_dim, int nope_dim,
                                int kv_lora, int rope_dim, int start_pos, float attn_scale,
                                hipStream_t stream, float* d_scratch_f32, size_t scratch_elems) {
    if (M <= 0 || H_local <= 0) return;
    if (kv_lora == 512 && rope_dim == 64) {
        const int max_key_len = start_pos + M;
        int num_splits = 1;
        if (M * H_local < 128 && max_key_len >= 256 && d_scratch_f32 != nullptr) {
            int want_splits = max_key_len / 64;
            if (want_splits > 96) want_splits = 96;
            if (want_splits < 2) want_splits = 2;
            const size_t need = size_t(M * H_local) * size_t(want_splits) * size_t(kv_lora + 2);
            if (need <= scratch_elems) {
                num_splits = want_splits;
            }
        }
        if (num_splits == 1) {
            hipLaunchKernelGGL(k_mla_absorbed_causal_wave64_splitk,
                               dim3(M * H_local, 1), dim3(64), 0, stream,
                               d_q_abs_f32, d_q_full_bf16, d_kv_cache_f16,
                               d_o_latent_f32, nullptr, nullptr,
                               H_local, q_head_dim, nope_dim, start_pos, attn_scale, 1);
        } else {
            const size_t ms = size_t(M * H_local) * size_t(num_splits);
            float* o_part = d_scratch_f32;
            float* m_part = o_part + ms * size_t(kv_lora);
            float* l_part = m_part + ms;
            hipLaunchKernelGGL(k_mla_absorbed_causal_wave64_splitk,
                               dim3(M * H_local, num_splits), dim3(64), 0, stream,
                               d_q_abs_f32, d_q_full_bf16, d_kv_cache_f16,
                               o_part, m_part, l_part,
                               H_local, q_head_dim, nope_dim, start_pos, attn_scale, num_splits);
            hipLaunchKernelGGL(k_mla_absorbed_merge,
                               dim3(M * H_local), dim3(256), 0, stream,
                               o_part, m_part, l_part, d_o_latent_f32, kv_lora, num_splits);
        }
        return;
    }
    hipLaunchKernelGGL(k_mla_absorbed_causal, dim3(M * H_local), dim3(256), 0, stream,
                       d_q_abs_f32, d_q_full_bf16, d_kv_cache_f16, d_o_latent_f32,
                       H_local, q_head_dim, nope_dim, kv_lora, rope_dim, start_pos, attn_scale);
}

void launch_mla_v_uv_project_and_gate(const float* d_o_latent_f32, const uint16_t* d_w_uv_f16,
                                      const uint16_t* d_g_proj_bf16, uint16_t* d_out_bf16,
                                      int M, int H_local, int kv_lora, int v_dim, hipStream_t stream) {
    if (M <= 0 || H_local <= 0) return;
    if (kv_lora == 512 && (v_dim & 7) == 0) {
        hipLaunchKernelGGL(k_mla_v_uv_project_and_gate_512, dim3(v_dim / 8, M * H_local), dim3(128), 0, stream,
                           d_o_latent_f32, d_w_uv_f16, d_g_proj_bf16, d_out_bf16, M, H_local, v_dim);
        return;
    }
    hipLaunchKernelGGL(k_mla_v_uv_project_and_gate, dim3((v_dim + 255) / 256, M * H_local), dim3(256), 0, stream,
                       d_o_latent_f32, d_w_uv_f16, d_g_proj_bf16, d_out_bf16, M, H_local, kv_lora, v_dim);
}

void launch_group_limited_topk_router(const float* d_logits_f32, const float* d_bias_f32,
                                      int32_t* d_topk_ids, float* d_topk_weights,
                                      int M, int num_experts, int n_group, int topk_group,
                                      int top_k, float routed_scaling_factor, hipStream_t stream) {
    if (M <= 0 || num_experts <= 0) return;
    hipLaunchKernelGGL(k_group_limited_topk_router, dim3(M), dim3(256), 0, stream,
                       d_logits_f32, d_bias_f32, d_topk_ids, d_topk_weights,
                       M, num_experts, n_group, topk_group, top_k, routed_scaling_factor);
}

} // namespace lingsante
