#pragma once
// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// Portable CUDA / Blackwell (sm_120a) fast-path declarations for KVLink llama.cpp.
//
// Portability contract:
//   - When KVLINK_ENABLE_CUDA is NOT defined (CPU, Apple Metal, Vulkan, ROCm, SYCL,
//     or default portable builds), every helper compiles to a zero-overhead inline
//     stub returning false so llama.cpp transparently uses its generic backend path.
//   - When KVLINK_ENABLE_CUDA IS defined, runtime capability probing verifies an
//     active CUDA device, SM architecture, dtype support, and the opt-out env var
//     `KVLINK_DISABLE_CUDA_FASTPATH=1` before dispatching any kernel.

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kvlink_cuda_device_caps {
    bool available;
    int  device_id;
    int  sm_version;       // e.g. 80 (Ampere), 89 (Ada), 90 (Hopper), 120 (Blackwell)
    bool is_blackwell;     // sm_version >= 120
    bool supports_hw_fp8;  // sm_version >= 89
    bool disabled_by_env;  // KVLINK_DISABLE_CUDA_FASTPATH=1
} kvlink_cuda_device_caps;

typedef enum kvlink_cuda_rope_mode {
    KVLINK_ROPE_NEOX = 0,          // Standard NeoX split-half rotation: pairs (i, i + rotary_dim/2)
    KVLINK_ROPE_QWEN4_IMROPE = 1,  // Interleaved 3-axis MRoPE (uniform 1D text delta commutes with NeoX pairs)
} kvlink_cuda_rope_mode;

#if defined(KVLINK_ENABLE_CUDA) && KVLINK_ENABLE_CUDA

bool kvlink_cuda_query_caps(kvlink_cuda_device_caps * out_caps);

// Vectorized float4 GPU DECAY_BLEND across `n_bricks` recurrent state buffers.
// All `d_brick_states[b]` and `d_out_state` are device pointers of length `n_floats` FP32.
// Works on every CUDA architecture sm_70+ (including Blackwell sm_120a).
bool kvlink_cuda_compose_gdn_f32(
        const float * const * d_brick_states,
        const float         * h_weights,
        size_t                n_bricks,
        float               * d_out_state,
        size_t                n_floats,
        void                * cuda_stream);

// Span-scoped, rotary-dim-only in-place FP16 K shift over [start_cell, start_cell + n_tokens).
// Leaves NoPE dims [rotary_dim .. head_dim) untouched. Works on sm_70+.
bool kvlink_cuda_shift_k_span_f16(
        void                  * d_k_cache,
        uint32_t                start_cell,
        uint32_t                n_tokens,
        uint32_t                n_kv_heads,
        uint32_t                head_dim,
        uint32_t                rotary_dim,
        int32_t                 delta_pos,
        float                   rope_theta,
        float                   freq_scale,
        kvlink_cuda_rope_mode   rope_mode,
        void                  * cuda_stream);

// Span-scoped, rotary-dim-only in-place BF16 K shift over [start_cell, start_cell + n_tokens).
bool kvlink_cuda_shift_k_span_bf16(
        void                  * d_k_cache,
        uint32_t                start_cell,
        uint32_t                n_tokens,
        uint32_t                n_kv_heads,
        uint32_t                head_dim,
        uint32_t                rotary_dim,
        int32_t                 delta_pos,
        float                   rope_theta,
        float                   freq_scale,
        kvlink_cuda_rope_mode   rope_mode,
        void                  * cuda_stream);

// Span-scoped, rotary-dim-only in-place Q8_0 K shift over [start_cell, start_cell + n_tokens).
// Avoids llama.cpp's full-cache (131k-cell) Q8_0 -> F32 -> RoPE -> Q8_0 round-trip and
// leaves every NoPE Q8_0 block untouched! Requires rotary_dim % 64 == 0 and head_dim % 32 == 0.
bool kvlink_cuda_shift_k_span_q8_0(
        void                  * d_k_cache,
        uint32_t                start_cell,
        uint32_t                n_tokens,
        uint32_t                n_kv_heads,
        uint32_t                head_dim,
        uint32_t                rotary_dim,
        int32_t                 delta_pos,
        float                   rope_theta,
        float                   freq_scale,
        kvlink_cuda_rope_mode   rope_mode,
        void                  * cuda_stream);

// Span-scoped, rotary-dim-only in-place FP8 E4M3FN K shift (Ada/Hopper/Blackwell sm_89+;
// returns false cleanly on pre-sm_89 GPUs so caller falls back to generic llama.cpp shift).
bool kvlink_cuda_shift_k_span_fp8_e4m3(
        void                  * d_k_cache,
        uint32_t                start_cell,
        uint32_t                n_tokens,
        uint32_t                n_kv_heads,
        uint32_t                head_dim,
        uint32_t                rotary_dim,
        int32_t                 delta_pos,
        float                   rope_theta,
        float                   freq_scale,
        kvlink_cuda_rope_mode   rope_mode,
        void                  * cuda_stream);

#else

static inline bool kvlink_cuda_query_caps(kvlink_cuda_device_caps * out_caps) {
    if (out_caps) {
        out_caps->available       = false;
        out_caps->device_id       = -1;
        out_caps->sm_version      = 0;
        out_caps->is_blackwell    = false;
        out_caps->supports_hw_fp8 = false;
        out_caps->disabled_by_env = false;
    }
    return false;
}

static inline bool kvlink_cuda_compose_gdn_f32(
        const float * const *, const float *, size_t, float *, size_t, void *) {
    return false;
}

static inline bool kvlink_cuda_shift_k_span_f16(
        void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, int32_t, float, float, kvlink_cuda_rope_mode, void *) {
    return false;
}

static inline bool kvlink_cuda_shift_k_span_bf16(
        void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, int32_t, float, float, kvlink_cuda_rope_mode, void *) {
    return false;
}

static inline bool kvlink_cuda_shift_k_span_q8_0(
        void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, int32_t, float, float, kvlink_cuda_rope_mode, void *) {
    return false;
}

static inline bool kvlink_cuda_shift_k_span_fp8_e4m3(
        void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, int32_t, float, float, kvlink_cuda_rope_mode, void *) {
    return false;
}

#endif // KVLINK_ENABLE_CUDA

#ifdef __cplusplus
}
#endif
