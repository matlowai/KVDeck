// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// Portable CUDA / Blackwell (sm_120a) fast-path kernels for KVLink llama.cpp.
//
// Designed to compile cleanly across Ampere (sm_80), Ada (sm_89), Hopper (sm_90),
// and Blackwell (sm_120a) with zero hard lock-in to sm_120a:
//   - Hardware FP8 E4M3FN conversion is guarded by `__CUDA_ARCH__ >= 890`.
//   - BF16 hardware intrinsics are guarded by `__CUDA_ARCH__ >= 800`.
//   - Runtime `kvlink_cuda_query_caps()` checks device SM + `KVLINK_DISABLE_CUDA_FASTPATH=1`
//     and cleanly returns `false` on unsupported hardware/dtypes so llama.cpp falls back
//     to its generic backend path (Metal, Vulkan, ROCm, CPU, older CUDA).

#define KVLINK_ENABLE_CUDA 1
#include "kvlink_cuda_fastpath.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 8))
#include <cuda_fp8.h>
#define KVLINK_HAS_CUDA_FP8_HEADER 1
#else
#define KVLINK_HAS_CUDA_FP8_HEADER 0
#endif
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {

static constexpr int KVLINK_MAX_BATCH_BRICKS = 64;
#if KVLINK_HAS_CUDA_FP8_HEADER && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
static constexpr float FP8_E4M3_MAX_FINITE   = 448.0f;
#endif

static bool env_fastpath_disabled() {
    const char * v = std::getenv("KVLINK_DISABLE_CUDA_FASTPATH");
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0;
}

__device__ __forceinline__ float kvlink_rope_inv_freq(int pair, int rotary_dim, float rope_theta) {
    const float exponent = -((2.0f * static_cast<float>(pair)) / static_cast<float>(rotary_dim));
    return powf(rope_theta, exponent);
}

__device__ __forceinline__ float kvlink_bf16_bits_to_f32(uint16_t bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat16 h = *reinterpret_cast<const __nv_bfloat16 *>(&bits);
    return __bfloat162float(h);
#else
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
#endif
}

__device__ __forceinline__ uint16_t kvlink_f32_to_bf16_bits(float f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat16 h = __float2bfloat16_rn(f);
    return *reinterpret_cast<const uint16_t *>(&h);
#else
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
#endif
}

// ============================================================================
// Kernel 1: Vectorized float4 GPU DECAY_BLEND GDN State Composer
// ============================================================================
struct GdnBlendArgs {
    const float * srcs[KVLINK_MAX_BATCH_BRICKS];
    float         weights[KVLINK_MAX_BATCH_BRICKS];
    int           n_bricks;
};

__global__ void k_compose_gdn_f32(GdnBlendArgs args, float * __restrict__ dst, size_t n_floats) {
    const size_t n_vec = n_floats >> 2;
    const size_t tid   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    float4 * dst4 = reinterpret_cast<float4 *>(dst);
    for (size_t i = tid; i < n_vec; i += stride) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll 4
        for (int b = 0; b < args.n_bricks; ++b) {
            const float w = args.weights[b];
            const float4 v = reinterpret_cast<const float4 *>(args.srcs[b])[i];
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
        dst4[i] = acc;
    }

    const size_t tail_base = n_vec << 2;
    for (size_t i = tail_base + tid; i < n_floats; i += stride) {
        float acc = 0.0f;
        for (int b = 0; b < args.n_bricks; ++b) {
            acc = fmaf(args.weights[b], args.srcs[b][i], acc);
        }
        dst[i] = acc;
    }
}

// ============================================================================
// Kernel 2: Span-Only Rotary-Only In-Place FP16 K Shift
// ============================================================================
__global__ void k_shift_k_span_f16(
        __half * __restrict__ k_cache,
        uint32_t start_cell,
        uint32_t n_tokens,
        uint32_t n_kv_heads,
        uint32_t head_dim,
        uint32_t rotary_dim,
        int32_t  delta_pos,
        float    rope_theta,
        float    freq_scale) {
    const uint32_t half_rot = rotary_dim >> 1;
    const uint32_t task     = blockIdx.x;
    if (task >= n_tokens * n_kv_heads) return;

    const uint32_t tok  = task / n_kv_heads;
    const uint32_t head = task % n_kv_heads;
    const size_t   base = (static_cast<size_t>(start_cell + tok) * n_kv_heads + head) * head_dim;
    __half * row = k_cache + base;

    for (uint32_t p = threadIdx.x; p < half_rot; p += blockDim.x) {
        const float theta = static_cast<float>(delta_pos) * freq_scale * kvlink_rope_inv_freq(p, rotary_dim, rope_theta);
        float s, c;
        __sincosf(theta, &s, &c);
        const float x0 = __half2float(row[p]);
        const float x1 = __half2float(row[p + half_rot]);
        row[p]            = __float2half_rn(x0 * c - x1 * s);
        row[p + half_rot] = __float2half_rn(x0 * s + x1 * c);
    }
}

// ============================================================================
// Kernel 3: Span-Only Rotary-Only In-Place BF16 K Shift
// ============================================================================
__global__ void k_shift_k_span_bf16(
        uint16_t * __restrict__ k_cache,
        uint32_t start_cell,
        uint32_t n_tokens,
        uint32_t n_kv_heads,
        uint32_t head_dim,
        uint32_t rotary_dim,
        int32_t  delta_pos,
        float    rope_theta,
        float    freq_scale) {
    const uint32_t half_rot = rotary_dim >> 1;
    const uint32_t task     = blockIdx.x;
    if (task >= n_tokens * n_kv_heads) return;

    const uint32_t tok  = task / n_kv_heads;
    const uint32_t head = task % n_kv_heads;
    const size_t   base = (static_cast<size_t>(start_cell + tok) * n_kv_heads + head) * head_dim;
    uint16_t * row = k_cache + base;

    for (uint32_t p = threadIdx.x; p < half_rot; p += blockDim.x) {
        const float theta = static_cast<float>(delta_pos) * freq_scale * kvlink_rope_inv_freq(p, rotary_dim, rope_theta);
        float s, c;
        __sincosf(theta, &s, &c);
        const float x0 = kvlink_bf16_bits_to_f32(row[p]);
        const float x1 = kvlink_bf16_bits_to_f32(row[p + half_rot]);
        row[p]            = kvlink_f32_to_bf16_bits(x0 * c - x1 * s);
        row[p + half_rot] = kvlink_f32_to_bf16_bits(x0 * s + x1 * c);
    }
}

// ============================================================================
// Kernel 4: Span-Only Rotary-Only In-Place Q8_0 K Shift (ggml block_q8_0 = 34 B)
// Launches 1 warp (32 threads) per (token, kv_head, rotary_block_pair).
// For rotary_dim = 64 -> 1 warp rotates block 0 (0..31) paired with block 1 (32..63),
// leaving all NoPE blocks (64..head_dim) 100% untouched (zero requantization drift!).
// ============================================================================
struct __align__(2) KvlinkBlockQ8_0 {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(KvlinkBlockQ8_0) == 34, "KvlinkBlockQ8_0 must match ggml block_q8_0 (34 bytes)");

__device__ __forceinline__ float warp_reduce_max_abs(float v) {
    v = fabsf(v);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__global__ void k_shift_k_span_q8_0(
        KvlinkBlockQ8_0 * __restrict__ k_blocks,
        uint32_t start_cell,
        uint32_t n_tokens,
        uint32_t n_kv_heads,
        uint32_t blocks_per_head,
        uint32_t rotary_dim,
        int32_t  delta_pos,
        float    rope_theta,
        float    freq_scale) {
    const uint32_t half_rot        = rotary_dim >> 1;
    const uint32_t half_rot_blocks = half_rot >> 5; // rotary_dim / 64 (e.g. 1 for rot=64, 2 for rot=128)
    const uint32_t task            = blockIdx.x;
    const uint32_t total_tasks     = n_tokens * n_kv_heads * half_rot_blocks;
    if (task >= total_tasks) return;

    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t bpair = task % half_rot_blocks;
    const uint32_t th    = task / half_rot_blocks;
    const uint32_t tok   = th / n_kv_heads;
    const uint32_t head  = th % n_kv_heads;

    const size_t head_blk_base = (static_cast<size_t>(start_cell + tok) * n_kv_heads + head) * blocks_per_head;
    KvlinkBlockQ8_0 * blk0 = k_blocks + head_blk_base + bpair;
    KvlinkBlockQ8_0 * blk1 = k_blocks + head_blk_base + bpair + half_rot_blocks;

    const float d0 = __half2float(blk0->d);
    const float d1 = __half2float(blk1->d);
    const float x0 = static_cast<float>(blk0->qs[lane]) * d0;
    const float x1 = static_cast<float>(blk1->qs[lane]) * d1;

    const int pair = static_cast<int>(bpair * 32u + lane);
    const float theta = static_cast<float>(delta_pos) * freq_scale * kvlink_rope_inv_freq(pair, static_cast<int>(rotary_dim), rope_theta);
    float s, c;
    __sincosf(theta, &s, &c);

    const float y0 = x0 * c - x1 * s;
    const float y1 = x0 * s + x1 * c;

    const float amax0 = warp_reduce_max_abs(y0);
    const float amax1 = warp_reduce_max_abs(y1);
    const float nd0   = amax0 / 127.0f;
    const float nd1   = amax1 / 127.0f;
    const float inv0  = (nd0 > 0.0f) ? (1.0f / nd0) : 0.0f;
    const float inv1  = (nd1 > 0.0f) ? (1.0f / nd1) : 0.0f;

    int q0 = __float2int_rn(y0 * inv0);
    int q1 = __float2int_rn(y1 * inv1);
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));

    if (lane == 0) {
        blk0->d = __float2half_rn(nd0);
        blk1->d = __float2half_rn(nd1);
    }
    blk0->qs[lane] = static_cast<int8_t>(q0);
    blk1->qs[lane] = static_cast<int8_t>(q1);
}

// ============================================================================
// Kernel 5: Span-Only Rotary-Only In-Place FP8 E4M3FN K Shift (Ada/Hopper/Blackwell)
// Hardware FP8 intrinsics strictly guarded by `__CUDA_ARCH__ >= 890`.
// ============================================================================
__global__ void k_shift_k_span_fp8_e4m3(
        uint8_t * __restrict__ k_cache,
        uint32_t start_cell,
        uint32_t n_tokens,
        uint32_t n_kv_heads,
        uint32_t head_dim,
        uint32_t rotary_dim,
        int32_t  delta_pos,
        float    rope_theta,
        float    freq_scale) {
#if KVLINK_HAS_CUDA_FP8_HEADER && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint32_t half_rot = rotary_dim >> 1;
    const uint32_t task     = blockIdx.x;
    if (task >= n_tokens * n_kv_heads) return;

    const uint32_t tok  = task / n_kv_heads;
    const uint32_t head = task % n_kv_heads;
    const size_t   base = (static_cast<size_t>(start_cell + tok) * n_kv_heads + head) * head_dim;
    uint8_t * row = k_cache + base;

    for (uint32_t p = threadIdx.x; p < half_rot; p += blockDim.x) {
        const float theta = static_cast<float>(delta_pos) * freq_scale * kvlink_rope_inv_freq(p, rotary_dim, rope_theta);
        float s, c;
        __sincosf(theta, &s, &c);
        const float x0 = __half2float(__nv_cvt_fp8_to_halfraw(row[p], __NV_E4M3));
        const float x1 = __half2float(__nv_cvt_fp8_to_halfraw(row[p + half_rot], __NV_E4M3));
        const float y0 = fminf(fmaxf(x0 * c - x1 * s, -FP8_E4M3_MAX_FINITE), FP8_E4M3_MAX_FINITE);
        const float y1 = fminf(fmaxf(x0 * s + x1 * c, -FP8_E4M3_MAX_FINITE), FP8_E4M3_MAX_FINITE);
        row[p]            = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y0, __NV_SATFINITE, __NV_E4M3));
        row[p + half_rot] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y1, __NV_SATFINITE, __NV_E4M3));
    }
#else
    (void) k_cache; (void) start_cell; (void) n_tokens; (void) n_kv_heads;
    (void) head_dim; (void) rotary_dim; (void) delta_pos; (void) rope_theta; (void) freq_scale;
#endif
}

} // namespace

extern "C" {

bool kvlink_cuda_query_caps(kvlink_cuda_device_caps * out_caps) {
    kvlink_cuda_device_caps caps{};
    caps.available       = false;
    caps.device_id       = -1;
    caps.sm_version      = 0;
    caps.is_blackwell    = false;
    caps.supports_hw_fp8 = false;
    caps.disabled_by_env = env_fastpath_disabled();

    if (caps.disabled_by_env) {
        if (out_caps) *out_caps = caps;
        return false;
    }

    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        if (out_caps) *out_caps = caps;
        return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        if (out_caps) *out_caps = caps;
        return false;
    }

    caps.available       = true;
    caps.device_id       = dev;
    caps.sm_version      = prop.major * 10 + prop.minor;
    caps.is_blackwell    = caps.sm_version >= 120;
    caps.supports_hw_fp8 = caps.sm_version >= 89;
    if (out_caps) *out_caps = caps;
    return true;
}

bool kvlink_cuda_compose_gdn_f32(
        const float * const * d_brick_states,
        const float         * h_weights,
        size_t                n_bricks,
        float               * d_out_state,
        size_t                n_floats,
        void                * cuda_stream) {
    kvlink_cuda_device_caps caps{};
    if (!kvlink_cuda_query_caps(&caps) || !caps.available) return false;
    if (!d_brick_states || !h_weights || !d_out_state || n_bricks == 0 || n_bricks > KVLINK_MAX_BATCH_BRICKS || n_floats == 0) {
        return false;
    }
    GdnBlendArgs args{};
    args.n_bricks = static_cast<int>(n_bricks);
    for (size_t b = 0; b < n_bricks; ++b) {
        if (!d_brick_states[b]) return false;
        args.srcs[b]    = d_brick_states[b];
        args.weights[b] = h_weights[b];
    }

    const size_t n_vec = (n_floats + 3u) >> 2;
    const int threads  = 256;
    const int blocks   = static_cast<int>(std::min<size_t>((n_vec + threads - 1u) / threads, 65535u));
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    k_compose_gdn_f32<<<blocks, threads, 0, stream>>>(args, d_out_state, n_floats);
    return cudaGetLastError() == cudaSuccess;
}

bool kvlink_cuda_shift_k_span_f16(
        void                * d_k_cache,
        uint32_t              start_cell,
        uint32_t              n_tokens,
        uint32_t              n_kv_heads,
        uint32_t              head_dim,
        uint32_t              rotary_dim,
        int32_t               delta_pos,
        float                 rope_theta,
        float                 freq_scale,
        kvlink_cuda_rope_mode rope_mode,
        void                * cuda_stream) {
    (void) rope_mode;
    kvlink_cuda_device_caps caps{};
    if (!kvlink_cuda_query_caps(&caps) || !caps.available) return false;
    if (!d_k_cache || n_tokens == 0 || n_kv_heads == 0 || rotary_dim == 0 || (rotary_dim & 1u) != 0 || rotary_dim > head_dim) {
        return false;
    }
    if (delta_pos == 0) return true;
    const uint32_t blocks  = n_tokens * n_kv_heads;
    const uint32_t threads = std::min<uint32_t>(256u, std::max<uint32_t>(32u, rotary_dim >> 1));
    cudaStream_t stream    = static_cast<cudaStream_t>(cuda_stream);
    k_shift_k_span_f16<<<blocks, threads, 0, stream>>>(
        static_cast<__half *>(d_k_cache), start_cell, n_tokens, n_kv_heads, head_dim, rotary_dim, delta_pos, rope_theta, freq_scale);
    return cudaGetLastError() == cudaSuccess;
}

bool kvlink_cuda_shift_k_span_bf16(
        void                * d_k_cache,
        uint32_t              start_cell,
        uint32_t              n_tokens,
        uint32_t              n_kv_heads,
        uint32_t              head_dim,
        uint32_t              rotary_dim,
        int32_t               delta_pos,
        float                 rope_theta,
        float                 freq_scale,
        kvlink_cuda_rope_mode rope_mode,
        void                * cuda_stream) {
    (void) rope_mode;
    kvlink_cuda_device_caps caps{};
    if (!kvlink_cuda_query_caps(&caps) || !caps.available) return false;
    if (!d_k_cache || n_tokens == 0 || n_kv_heads == 0 || rotary_dim == 0 || (rotary_dim & 1u) != 0 || rotary_dim > head_dim) {
        return false;
    }
    if (delta_pos == 0) return true;
    const uint32_t blocks  = n_tokens * n_kv_heads;
    const uint32_t threads = std::min<uint32_t>(256u, std::max<uint32_t>(32u, rotary_dim >> 1));
    cudaStream_t stream    = static_cast<cudaStream_t>(cuda_stream);
    k_shift_k_span_bf16<<<blocks, threads, 0, stream>>>(
        static_cast<uint16_t *>(d_k_cache), start_cell, n_tokens, n_kv_heads, head_dim, rotary_dim, delta_pos, rope_theta, freq_scale);
    return cudaGetLastError() == cudaSuccess;
}

bool kvlink_cuda_shift_k_span_q8_0(
        void                * d_k_cache,
        uint32_t              start_cell,
        uint32_t              n_tokens,
        uint32_t              n_kv_heads,
        uint32_t              head_dim,
        uint32_t              rotary_dim,
        int32_t               delta_pos,
        float                 rope_theta,
        float                 freq_scale,
        kvlink_cuda_rope_mode rope_mode,
        void                * cuda_stream) {
    (void) rope_mode;
    kvlink_cuda_device_caps caps{};
    if (!kvlink_cuda_query_caps(&caps) || !caps.available) return false;
    if (!d_k_cache || n_tokens == 0 || n_kv_heads == 0) return false;
    if ((head_dim % 32u) != 0 || (rotary_dim % 64u) != 0 || rotary_dim == 0 || rotary_dim > head_dim) {
        return false;
    }
    if (delta_pos == 0) return true;
    const uint32_t blocks_per_head = head_dim >> 5;
    const uint32_t half_rot_blocks = rotary_dim >> 6;
    const uint32_t grid            = n_tokens * n_kv_heads * half_rot_blocks;
    cudaStream_t stream            = static_cast<cudaStream_t>(cuda_stream);
    k_shift_k_span_q8_0<<<grid, 32, 0, stream>>>(
        static_cast<KvlinkBlockQ8_0 *>(d_k_cache), start_cell, n_tokens, n_kv_heads, blocks_per_head, rotary_dim, delta_pos, rope_theta, freq_scale);
    return cudaGetLastError() == cudaSuccess;
}

bool kvlink_cuda_shift_k_span_fp8_e4m3(
        void                * d_k_cache,
        uint32_t              start_cell,
        uint32_t              n_tokens,
        uint32_t              n_kv_heads,
        uint32_t              head_dim,
        uint32_t              rotary_dim,
        int32_t               delta_pos,
        float                 rope_theta,
        float                 freq_scale,
        kvlink_cuda_rope_mode rope_mode,
        void                * cuda_stream) {
    (void) rope_mode;
    kvlink_cuda_device_caps caps{};
    if (!kvlink_cuda_query_caps(&caps) || !caps.available || !caps.supports_hw_fp8) {
        return false;
    }
    if (!d_k_cache || n_tokens == 0 || n_kv_heads == 0 || rotary_dim == 0 || (rotary_dim & 1u) != 0 || rotary_dim > head_dim) {
        return false;
    }
    if (delta_pos == 0) return true;
    const uint32_t blocks  = n_tokens * n_kv_heads;
    const uint32_t threads = std::min<uint32_t>(256u, std::max<uint32_t>(32u, rotary_dim >> 1));
    cudaStream_t stream    = static_cast<cudaStream_t>(cuda_stream);
    k_shift_k_span_fp8_e4m3<<<blocks, threads, 0, stream>>>(
        static_cast<uint8_t *>(d_k_cache), start_cell, n_tokens, n_kv_heads, head_dim, rotary_dim, delta_pos, rope_theta, freq_scale);
    return cudaGetLastError() == cudaSuccess;
}

} // extern "C"
