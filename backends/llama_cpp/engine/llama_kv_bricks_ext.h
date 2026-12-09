#pragma once
// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// Extended C ABI declarations for KVLink llama.cpp Flare-parity features:
//   - KVB3 v3.0 atomic writer + fail-closed O_DIRECT loader (`save_kvb3`, `load_kvb3_ex`)
//   - State stripping (`strip_recr_state`) & brick metadata introspection (`get_meta`)
//   - Configurable DECAY_BLEND gamma (`compose_ex`)
//
// Mirrored in `patches/llama_cpp_hooks.patch` (include/llama.h) and guarded so
// both patched and legacy `llama.h` headers compile cleanly without redefinition.

#include "llama.h"

#ifndef LLAMA_KV_BRICKS_EXT_DECLARED
#define LLAMA_KV_BRICKS_EXT_DECLARED 1

#ifdef __cplusplus
extern "C" {
#endif

struct llama_kv_brick_kvb3_save_params {
    bool     strip_state;
    bool     bf16_affine_a;
    bool     idx_k_first;
    uint32_t encoding_id;
    uint32_t align_tokens;
    uint32_t flags;
    uint8_t  model_arch_id[16];
    uint8_t  primer_hash[16];
    uint8_t  params_hash[16];
    uint8_t  content_hash[16];
};

struct llama_kv_brick_kvb3_load_params {
    bool     allow_o_direct;
    bool     require_identity;
    uint32_t expected_encoding_id;
    bool     check_model_arch;
    bool     check_primer;
    bool     check_params;
    uint8_t  expected_model_arch_id[16];
    uint8_t  expected_primer_hash[16];
    uint8_t  expected_params_hash[16];
};

struct llama_kv_brick_kvb3_load_stats {
    int32_t  status;           // 0=OK, 1=IO_ERROR, 2=CORRUPT (400), 3=IDENTITY_MISMATCH (409)
    bool     used_o_direct;
    bool     header_crc_ok;
    bool     payload_hash_ok;
    bool     identity_ok;
    bool     idx_k_contiguous;
    bool     state_stripped;
    uint64_t file_bytes;
    uint64_t idx_k_offset;
    uint64_t idx_k_bytes;
    uint32_t idx_k_layers;
    double   read_ms;
    double   verify_ms;
    uint32_t encoding_id;
    uint32_t orig_pos_offset;
};

struct llama_kv_brick_meta {
    uint32_t n_tokens;
    uint32_t orig_pos_offset;
    uint32_t n_attn_layers;
    uint32_t n_idx_layers;
    uint32_t n_recr_layers;
    uint32_t encoding_id;
    bool     state_stripped;
    bool     has_affine_a;
    uint64_t kv_bytes;
    uint64_t idx_bytes;
    uint64_t recr_bytes;
    uint64_t total_ram_bytes;
    uint8_t  model_arch_id[16];
    uint8_t  primer_hash[16];
    uint8_t  params_hash[16];
};

LLAMA_API bool llama_kv_brick_save_kvb3(
        const struct llama_kv_brick                  * brick,
        const char                                   * path,
        const struct llama_kv_brick_kvb3_save_params * params,
        uint64_t                                     * out_bytes);

LLAMA_API struct llama_kv_brick * llama_kv_brick_load_kvb3_ex(
        const char                                   * path,
        const struct llama_kv_brick_kvb3_load_params * params,
        struct llama_kv_brick_kvb3_load_stats        * out_stats);

LLAMA_API uint64_t llama_kv_brick_strip_recr_state(
        struct llama_kv_brick * brick);

LLAMA_API bool llama_kv_brick_get_meta(
        const struct llama_kv_brick * brick,
        struct llama_kv_brick_meta  * out_meta);

LLAMA_API bool llama_kv_bricks_compose_ex(
        struct llama_context                * ctx,
        const struct llama_kv_brick * const * bricks,
        size_t                                n_bricks,
        enum llama_kv_brick_compose_mode      mode,
        const struct llama_kv_brick         * state_override,
        float                                 decay_gamma,
        struct llama_kv_brick_compose_stats * out_stats);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_KV_BRICKS_EXT_DECLARED
