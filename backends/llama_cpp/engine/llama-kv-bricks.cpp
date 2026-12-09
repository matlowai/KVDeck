#include "llama.h"
#include "llama_kv_bricks_ext.h"
#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#include "llama-impl.h"

#include "ggml-backend.h"
#include "kvlink_kvb3_io.h"
#if defined(__has_include)
#  if __has_include("kvlink_cuda_fastpath.h")
#    include "kvlink_cuda_fastpath.h"
#  elif __has_include("../cuda/kvlink_cuda_fastpath.h")
#    include "../cuda/kvlink_cuda_fastpath.h"
#  else
#    error "kvlink_cuda_fastpath.h not found"
#  endif
#else
#  include "../cuda/kvlink_cuda_fastpath.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__) || defined(__unix__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

using steady_clock = std::chrono::steady_clock;

static double ms_since(steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(steady_clock::now() - t0).count();
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    // round to nearest even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t) h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

template <typename Fn>
static void parallel_for(int64_t n, int n_threads, Fn && fn) {
    if (n <= 0) {
        return;
    }
    int nt = std::min<int>((int) n, std::max(1, n_threads));
    if (nt <= 1) {
        for (int64_t i = 0; i < n; ++i) {
            fn(i);
        }
        return;
    }
    std::atomic<int64_t> next{0};
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                int64_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) {
                    break;
                }
                fn(i);
            }
        });
    }
    for (auto & w : workers) {
        w.join();
    }
}

static int default_brick_threads() {
    return kvlink::brick_threads(8);
}

} // namespace

struct llama_kv_brick {
    uint32_t n_tokens = 0;
    uint32_t orig_pos_offset = 0; // non-zero for shared-prefix-extracted bricks
    bool     state_stripped  = false;
    uint32_t encoding_id     = kvlink::KVB3_ENCODING_LLAMA;
    uint8_t  model_arch_id[16] = {};
    uint8_t  primer_hash[16]   = {};
    uint8_t  params_hash[16]   = {};
    uint8_t  content_hash[16]  = {};
    std::vector<llama_token> tokens;

    // QSA Attention KV cache per layer
    std::vector<uint32_t> attn_layer_ids;
    std::vector<int32_t>  attn_k_type;
    std::vector<int32_t>  attn_v_type;
    std::vector<uint64_t> attn_k_row_bytes;
    std::vector<uint64_t> attn_v_row_bytes;
    std::vector<std::vector<uint8_t>> attn_k;
    std::vector<std::vector<uint8_t>> attn_v;

    // QSA Indexer raw KV cache per layer
    std::vector<uint32_t> idx_layer_ids;
    std::vector<int32_t>  idx_k_type;
    std::vector<uint64_t> idx_k_row_bytes;
    std::vector<std::vector<uint8_t>> idx_k;

    // Gated DeltaNet recurrent state (B_C) + exact affine transition operator (A_C) + conv tails
    uint32_t s_dim = 0;   // 128
    uint32_t h_v   = 0;   // 32
    uint32_t h_k   = 0;   // 16
    bool     has_affine_a = false;

    std::vector<uint32_t> recr_layer_ids;
    std::vector<std::vector<float>>   recr_b; // [H_v * S * S] (same layout as s_l: M[col][i] = S[i][col])
    std::vector<std::vector<float>>   recr_a; // [H_v * S * S] row-major A[i][j] so S_out[i,col] = sum_j A[i,j]*S_in[j,col] + B[i,col]
    std::vector<std::vector<uint8_t>> recr_r; // conv1d tail row per recurrent layer

    // PLE conv tail (e.g. blk.1)
    std::vector<uint32_t> ple_layer_ids;
    std::vector<std::vector<uint8_t>> ple_p;
};

struct llama_kv_brick_recorder {
    llama_kv_brick * brick = nullptr;
    std::vector<int32_t> il_to_recr_idx;
    uint32_t cursor = 0;
    double   affine_a_ms = 0.0;
    int      n_threads = 8;
    bool     error = false;
};

static bool brick_eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    if (ask) {
        return t->op == GGML_OP_GATED_DELTA_NET;
    }

    auto * rec = static_cast<llama_kv_brick_recorder *>(user_data);
    if (!rec || !rec->brick || rec->error) {
        return true;
    }

    const auto t0 = steady_clock::now();

    const ggml_tensor * tk = t->src[1];
    const ggml_tensor * tg = t->src[3];
    const ggml_tensor * tb = t->src[4];
    const ggml_tensor * ts = t->src[5];

    if (!tk || !tg || !tb) {
        rec->error = true;
        return true;
    }

    int32_t recr_idx = -1;
    if (ts && std::strncmp(ts->name, "state_predelta-", 15) == 0) {
        int32_t il = std::atoi(ts->name + 15);
        if (il >= 0 && (size_t) il < rec->il_to_recr_idx.size()) {
            recr_idx = rec->il_to_recr_idx[il];
        }
    }
    if (recr_idx < 0) {
        recr_idx = (int32_t) (rec->cursor % rec->brick->recr_layer_ids.size());
    }
    rec->cursor++;

    const int64_t S   = tk->ne[0];
    const int64_t H_k = tk->ne[1];
    const int64_t T   = tk->ne[2];
    const int64_t H_v = tg->ne[1];

    if (S != (int64_t) rec->brick->s_dim || H_k != (int64_t) rec->brick->h_k || H_v != (int64_t) rec->brick->h_v || tg->ne[0] != 1) {
        LLAMA_LOG_ERROR("%s: unexpected GDN shapes S=%lld H_k=%lld H_v=%lld g0=%lld\n",
                __func__, (long long) S, (long long) H_k, (long long) H_v, (long long) tg->ne[0]);
        rec->error = true;
        return true;
    }

    // Copy k, g, b from device to host
    std::vector<uint8_t> k_buf(ggml_nbytes(tk));
    std::vector<uint8_t> g_buf(ggml_nbytes(tg));
    std::vector<uint8_t> b_buf(ggml_nbytes(tb));

    ggml_backend_tensor_get(tk, k_buf.data(), 0, k_buf.size());
    ggml_backend_tensor_get(tg, g_buf.data(), 0, g_buf.size());
    ggml_backend_tensor_get(tb, b_buf.data(), 0, b_buf.size());

    const size_t k_nb1 = tk->nb[1];
    const size_t k_nb2 = tk->nb[2];
    const size_t g_nb1 = tg->nb[1];
    const size_t g_nb2 = tg->nb[2];
    const size_t b_nb1 = tb->nb[1];
    const size_t b_nb2 = tb->nb[2];

    float * A_layer = rec->brick->recr_a[recr_idx].data();

    parallel_for(H_v, rec->n_threads, [&](int64_t h) {
        const int64_t kh = h % H_k; // exact match to gated_delta_net.cu: fastmodulo(h_idx, neqk1_magic)
        float * A = A_layer + h * S * S;
        std::vector<float> w(S, 0.0f);

        for (int64_t ti = 0; ti < T; ++ti) {
            const float * k_t = reinterpret_cast<const float *>(k_buf.data() + ti * k_nb2 + kh * k_nb1);
            const float   g_raw = *reinterpret_cast<const float *>(g_buf.data() + ti * g_nb2 + h * g_nb1);
            const float   beta  = *reinterpret_cast<const float *>(b_buf.data() + ti * b_nb2 + h * b_nb1);
            const float   g_val = std::exp(g_raw);

            // w[j] = sum_i k[i] * A[i, j]
            std::fill(w.begin(), w.end(), 0.0f);
            for (int64_t i = 0; i < S; ++i) {
                const float ki = k_t[i];
                const float * Ai = A + i * S;
                for (int64_t j = 0; j < S; ++j) {
                    w[j] += ki * Ai[j];
                }
            }

            // A[i, j] = g_val * (A[i, j] - (beta * k[i]) * w[j])
            for (int64_t i = 0; i < S; ++i) {
                const float bk = beta * k_t[i];
                float * Ai = A + i * S;
                for (int64_t j = 0; j < S; ++j) {
                    Ai[j] = g_val * (Ai[j] - bk * w[j]);
                }
            }
        }
    });

    rec->affine_a_ms += ms_since(t0);
    return true;
}

struct llama_kv_brick_ops {
    struct ResolvedMemory {
        llama_memory_i          * base     = nullptr;
        llama_memory_hybrid_idx * hybrid   = nullptr;
        llama_kv_cache          * mem_attn = nullptr;
        llama_kv_cache          * mem_idx  = nullptr;
        llama_memory_recurrent  * mem_recr = nullptr;
    };

    static bool resolve_memory(llama_context * ctx, ResolvedMemory & out) {
        out = {};
        if (!ctx) return false;
        out.base = ctx->get_memory();
        if (!out.base) return false;
        if (auto * hi = dynamic_cast<llama_memory_hybrid_idx *>(out.base)) {
            out.hybrid   = hi;
            out.mem_attn = hi->get_mem_attn();
            out.mem_idx  = hi->get_mem_idx();
            out.mem_recr = hi->get_mem_recr();
            return out.mem_attn != nullptr;
        }
        if (auto * hy = dynamic_cast<llama_memory_hybrid *>(out.base)) {
            out.mem_attn = hy->get_mem_attn();
            out.mem_recr = hy->get_mem_recr();
            return out.mem_attn != nullptr;
        }
        if (auto * kv = dynamic_cast<llama_kv_cache *>(out.base)) {
            out.mem_attn = kv;
            return true;
        }
        return false;
    }

    static llama_kv_brick * extract(
            llama_context * ctx,
            const llama_token * tokens,
            int32_t n_tokens,
            bool compute_affine_a,
            llama_kv_brick_extract_stats * out_stats) {
        if (!ctx || !tokens || n_tokens <= 0) {
            return nullptr;
        }
        ResolvedMemory rm;
        if (!resolve_memory(ctx, rm)) {
            LLAMA_LOG_ERROR("%s: unsupported context memory type\n", __func__);
            return nullptr;
        }

        auto * mem_attn = rm.mem_attn;
        auto * mem_idx  = rm.mem_idx;
        auto * mem_recr = rm.mem_recr;

        const auto & hparams = ctx->model.hparams;

        auto * brick = new llama_kv_brick();
        brick->n_tokens = (uint32_t) n_tokens;
        brick->tokens.assign(tokens, tokens + n_tokens);
        brick->s_dim = mem_recr ? hparams.ssm_d_state : 0;
        brick->h_v   = mem_recr ? hparams.ssm_dt_rank : 0;
        brick->h_k   = mem_recr ? hparams.ssm_n_group : 0;
        brick->has_affine_a = compute_affine_a && (mem_recr != nullptr);

        const uint32_t n_layer = hparams.n_layer();
        llama_kv_brick_recorder rec;
        rec.brick = brick;
        rec.n_threads = default_brick_threads();
        rec.il_to_recr_idx.assign(n_layer, -1);

        if (mem_recr) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                if (mem_recr->s_l[il] != nullptr) {
                    rec.il_to_recr_idx[il] = (int32_t) brick->recr_layer_ids.size();
                    brick->recr_layer_ids.push_back(il);
                }
                if (mem_recr->p_l[il] != nullptr) {
                    brick->ple_layer_ids.push_back(il);
                }
            }
        }

        const size_t n_recr = brick->recr_layer_ids.size();
        const size_t mat_floats = (size_t) brick->h_v * brick->s_dim * brick->s_dim;
        brick->recr_b.resize(n_recr);
        brick->recr_r.resize(n_recr);
        brick->ple_p.resize(brick->ple_layer_ids.size());

        const bool do_affine_a = compute_affine_a && (n_recr > 0);
        brick->has_affine_a = do_affine_a;
        if (do_affine_a) {
            brick->recr_a.resize(n_recr);
            for (size_t m = 0; m < n_recr; ++m) {
                brick->recr_a[m].assign(mat_floats, 0.0f);
                for (uint32_t h = 0; h < brick->h_v; ++h) {
                    float * A = brick->recr_a[m].data() + (size_t) h * brick->s_dim * brick->s_dim;
                    for (uint32_t i = 0; i < brick->s_dim; ++i) {
                        A[i * brick->s_dim + i] = 1.0f;
                    }
                }
            }
        }

        // Clear memory cleanly
        rm.base->clear(true);

        // Save and optionally install cb_eval
        auto prev_cb      = ctx->cparams.cb_eval;
        auto prev_cb_ud   = ctx->cparams.cb_eval_user_data;
        if (do_affine_a) {
            ctx->cparams.cb_eval           = brick_eval_cb;
            ctx->cparams.cb_eval_user_data = &rec;
            ctx->gf_res_prev_active        = nullptr;
            ggml_backend_sched_set_eval_callback(ctx->sched.get(), brick_eval_cb, &rec);
        }

        const auto t_dec0 = steady_clock::now();
        const int32_t n_batch = (int32_t) ctx->n_batch();
        llama_batch batch = llama_batch_init(n_batch, 0, 1);

        int32_t pos = 0;
        bool ok = true;
        while (pos < n_tokens) {
            const int32_t chunk = std::min(n_batch, n_tokens - pos);
            batch.n_tokens = chunk;
            for (int32_t i = 0; i < chunk; ++i) {
                batch.token[i]     = tokens[pos + i];
                batch.pos[i]       = pos + i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = (pos + i == n_tokens - 1) ? 1 : 0;
            }
            if (ctx->decode(batch) != 0) {
                LLAMA_LOG_ERROR("%s: llama_decode failed at pos %d\n", __func__, pos);
                ok = false;
                break;
            }
            pos += chunk;
        }
        llama_batch_free(batch);
        const double total_decode_ms = ms_since(t_dec0);

        // Restore cb_eval cleanly
        if (do_affine_a) {
            ctx->cparams.cb_eval           = prev_cb;
            ctx->cparams.cb_eval_user_data = prev_cb_ud;
            ctx->gf_res_prev_active        = nullptr;
            ggml_backend_sched_set_eval_callback(ctx->sched.get(), prev_cb, prev_cb_ud);
        }

        if (!ok || rec.error) {
            delete brick;
            return nullptr;
        }

        // Guard A: Explicit GPU/backend fence before snapshotting live KV/Recr tensors
        ctx->synchronize();

        // Snapshot KV, Indexer KV, and Recurrent state
        const auto t_snap0 = steady_clock::now();

        uint64_t kv_bytes_total = 0;
        uint64_t idx_bytes_total = 0;

        // 1. Attention KV (stream 0, cells 0..n_tokens-1)
        const auto & attn_cells = mem_attn->v_cells[0];
        if (attn_cells.get_used() != (uint32_t) n_tokens) {
            LLAMA_LOG_ERROR("%s: expected %d attn cells, got %u\n", __func__, n_tokens, attn_cells.get_used());
            delete brick;
            return nullptr;
        }

        const size_t n_attn = mem_attn->layers.size();
        brick->attn_layer_ids.reserve(n_attn);
        brick->attn_k_type.reserve(n_attn);
        brick->attn_v_type.reserve(n_attn);
        brick->attn_k_row_bytes.reserve(n_attn);
        brick->attn_v_row_bytes.reserve(n_attn);
        brick->attn_k.resize(n_attn);
        brick->attn_v.resize(n_attn);

        for (size_t m = 0; m < n_attn; ++m) {
            const auto & layer = mem_attn->layers[m];
            const uint32_t il = layer.il;
            auto * k = layer.k_stream[0];
            auto * v = layer.v_stream[0];

            const uint64_t k_row = ggml_row_size(k->type, hparams.n_embd_k_gqa(il));
            const uint64_t v_row = ggml_row_size(v->type, hparams.n_embd_v_gqa(il));

            brick->attn_layer_ids.push_back(il);
            brick->attn_k_type.push_back((int32_t) k->type);
            brick->attn_v_type.push_back((int32_t) v->type);
            brick->attn_k_row_bytes.push_back(k_row);
            brick->attn_v_row_bytes.push_back(v_row);

            brick->attn_k[m].resize((size_t) n_tokens * k_row);
            ggml_backend_tensor_get(k, brick->attn_k[m].data(), 0, brick->attn_k[m].size());

            brick->attn_v[m].resize((size_t) n_tokens * v_row);
            if (!mem_attn->v_trans) {
                ggml_backend_tensor_get(v, brick->attn_v[m].data(), 0, brick->attn_v[m].size());
            } else {
                const uint32_t kv_size = attn_cells.size();
                const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);
                const size_t el_sz = ggml_type_size(v->type);
                std::vector<uint8_t> tmp((size_t) n_tokens * el_sz);
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    ggml_backend_tensor_get(v, tmp.data(), (size_t) j * kv_size * el_sz, tmp.size());
                    for (int32_t ti = 0; ti < n_tokens; ++ti) {
                        std::memcpy(brick->attn_v[m].data() + (size_t) ti * v_row + (size_t) j * el_sz,
                                    tmp.data() + (size_t) ti * el_sz, el_sz);
                    }
                }
            }
            kv_bytes_total += brick->attn_k[m].size() + brick->attn_v[m].size();
        }

        // 2. Indexer raw KV (stream 0, cells 0..n_tokens-1)
        if (mem_idx) {
            const size_t n_idx = mem_idx->layers.size();
            brick->idx_layer_ids.reserve(n_idx);
            brick->idx_k_type.reserve(n_idx);
            brick->idx_k_row_bytes.reserve(n_idx);
            brick->idx_k.resize(n_idx);

            for (size_t m = 0; m < n_idx; ++m) {
                const auto & layer = mem_idx->layers[m];
                const uint32_t il = layer.il;
                auto * k = layer.k_stream[0];
                const uint64_t k_row = ggml_row_size(k->type, mem_idx->hparams.n_embd_k_gqa(il));

                brick->idx_layer_ids.push_back(il);
                brick->idx_k_type.push_back((int32_t) k->type);
                brick->idx_k_row_bytes.push_back(k_row);

                brick->idx_k[m].resize((size_t) n_tokens * k_row);
                ggml_backend_tensor_get(k, brick->idx_k[m].data(), 0, brick->idx_k[m].size());
                idx_bytes_total += brick->idx_k[m].size();
            }
        }

        // 3. Recurrent DeltaNet state B_C + conv1d tails r_l + PLE tails p_l (optional on pure-attention dense models)
        uint64_t recr_b_bytes = 0;
        uint64_t recr_a_bytes = 0;
        if (mem_recr) {
            int32_t tail_cell = mem_recr->cells[0].tail;
            if (tail_cell < 0) {
                tail_cell = 0;
            }
            for (size_t m = 0; m < n_recr; ++m) {
                const uint32_t il = brick->recr_layer_ids[m];
                ggml_tensor * s = mem_recr->s_l[il];
                ggml_tensor * r = mem_recr->r_l[il];

                const size_t s_row = ggml_row_size(s->type, hparams.n_embd_s());
                GGML_ASSERT(s->type == GGML_TYPE_F32 && s_row == mat_floats * sizeof(float));
                brick->recr_b[m].resize(mat_floats);
                ggml_backend_tensor_get(s, brick->recr_b[m].data(), (size_t) tail_cell * s_row, s_row);
                recr_b_bytes += s_row;

                const size_t r_row = r->nb[1];
                brick->recr_r[m].resize(r_row);
                ggml_backend_tensor_get(r, brick->recr_r[m].data(), (size_t) tail_cell * r_row, r_row);

                if (do_affine_a) {
                    recr_a_bytes += brick->recr_a[m].size() * sizeof(float);
                }
            }

            for (size_t m = 0; m < brick->ple_layer_ids.size(); ++m) {
                const uint32_t il = brick->ple_layer_ids[m];
                ggml_tensor * p = mem_recr->p_l[il];
                const size_t p_row = p->nb[1];
                brick->ple_p[m].resize(p_row);
                ggml_backend_tensor_get(p, brick->ple_p[m].data(), (size_t) tail_cell * p_row, p_row);
            }
        }

        const double snap_ms = ms_since(t_snap0);

        if (out_stats) {
            out_stats->decode_ms     = std::max(0.0, total_decode_ms - rec.affine_a_ms);
            out_stats->affine_a_ms   = rec.affine_a_ms;
            out_stats->snapshot_ms   = snap_ms;
            out_stats->kv_bytes      = kv_bytes_total;
            out_stats->idx_bytes     = idx_bytes_total;
            out_stats->recr_b_bytes  = recr_b_bytes;
            out_stats->recr_a_bytes  = recr_a_bytes;
            out_stats->n_tokens      = (uint32_t) n_tokens;
            out_stats->n_recr_layers = (uint32_t) n_recr;
            out_stats->n_attn_layers = (uint32_t) n_attn;
        }

        return brick;
    }

    // Optional span-only, rotary-only CUDA RoPE shift fast path (sm_70+ / Blackwell sm_120a).
    // Strictly guarded: falls back cleanly to llama.cpp's generic memory_update(false) on
    // Metal/Vulkan/ROCm/CPU, Hadamard-rotated KV, QK-norm weights, YaRN factors, or unsupported dtypes.
    static bool try_cuda_shift_span(
            llama_context  * ctx,
            llama_kv_cache * mem_attn,
            uint32_t         start_cell,
            uint32_t         n_tokens,
            llama_pos        delta) {
        if (delta == 0 || n_tokens == 0) return true;
        kvlink_cuda_device_caps caps{};
        if (!kvlink_cuda_query_caps(&caps) || !caps.available) return false;
        if (mem_attn->n_rot_k != 0) return false;

        const auto & hparams = ctx->model.hparams;
        // Pre-validate every layer before mutating any tensor so fallback is atomic!
        for (size_t m = 0; m < mem_attn->layers.size(); ++m) {
            const auto & layer = mem_attn->layers[m];
            const uint32_t il  = layer.il;
            auto * k           = layer.k_stream[0];
            if (!k || !k->buffer || !k->data) return false;
            auto * buft = ggml_backend_buffer_get_type(k->buffer);
            if (!buft || ggml_backend_buft_is_host(buft)) return false;
            const char * bname = ggml_backend_buft_name(buft);
            if (!bname || std::strncmp(bname, "CUDA", 4) != 0) return false;

            const llama_rope_params rp = ctx->model.get_rope_params(ctx->cparams, il);
            const bool supported_rope =
                rp.type == LLAMA_ROPE_TYPE_NEOX ||
                rp.type == LLAMA_ROPE_TYPE_MROPE ||
                rp.type == LLAMA_ROPE_TYPE_IMROPE;
            if (!supported_rope || rp.k_norm != nullptr || rp.factors != nullptr ||
                rp.ext_factor != 0.0f || rp.n_offs != 0) {
                return false;
            }
            const uint32_t head_dim = hparams.n_embd_head_k(il);
            if (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_BF16) {
                if (rp.n_rot <= 0 || (rp.n_rot & 1) != 0 || (uint32_t) rp.n_rot > head_dim) return false;
            } else if (k->type == GGML_TYPE_Q8_0) {
                if (rp.n_rot <= 0 || (rp.n_rot % 64) != 0 || (head_dim % 32) != 0 || (uint32_t) rp.n_rot > head_dim) return false;
            } else {
                return false;
            }
        }

        // Synchronize pending uploads before running custom CUDA stream-0 fast-path shift
        ctx->synchronize();
        for (size_t m = 0; m < mem_attn->layers.size(); ++m) {
            const auto & layer = mem_attn->layers[m];
            const uint32_t il  = layer.il;
            auto * k           = layer.k_stream[0];
            const llama_rope_params rp = ctx->model.get_rope_params(ctx->cparams, il);
            const uint32_t n_head_kv   = hparams.n_head_kv(il);
            const uint32_t head_dim    = hparams.n_embd_head_k(il);
            const kvlink_cuda_rope_mode rmode =
                (rp.type == LLAMA_ROPE_TYPE_MROPE || rp.type == LLAMA_ROPE_TYPE_IMROPE)
                    ? KVLINK_ROPE_QWEN4_IMROPE : KVLINK_ROPE_NEOX;

            bool ok = false;
            if (k->type == GGML_TYPE_F16) {
                ok = kvlink_cuda_shift_k_span_f16(
                    k->data, start_cell, n_tokens, n_head_kv, head_dim, (uint32_t) rp.n_rot,
                    (int32_t) delta, rp.freq_base, rp.freq_scale, rmode, nullptr);
            } else if (k->type == GGML_TYPE_BF16) {
                ok = kvlink_cuda_shift_k_span_bf16(
                    k->data, start_cell, n_tokens, n_head_kv, head_dim, (uint32_t) rp.n_rot,
                    (int32_t) delta, rp.freq_base, rp.freq_scale, rmode, nullptr);
            } else if (k->type == GGML_TYPE_Q8_0) {
                ok = kvlink_cuda_shift_k_span_q8_0(
                    k->data, start_cell, n_tokens, n_head_kv, head_dim, (uint32_t) rp.n_rot,
                    (int32_t) delta, rp.freq_base, rp.freq_scale, rmode, nullptr);
            }
            if (!ok) return false;
        }
        ctx->synchronize();
        return true;
    }

    static bool compose_ex(
            llama_context * ctx,
            const llama_kv_brick * const * bricks,
            size_t n_bricks,
            llama_kv_brick_compose_mode mode,
            const llama_kv_brick * state_override,
            float decay_gamma,
            llama_kv_brick_compose_stats * out_stats) {
        if (!ctx || !bricks || n_bricks == 0) {
            return false;
        }
        ResolvedMemory rm;
        if (!resolve_memory(ctx, rm)) {
            return false;
        }
        auto * mem_attn = rm.mem_attn;
        auto * mem_idx  = rm.mem_idx;
        auto * mem_recr = rm.mem_recr;

        const auto t_all0 = steady_clock::now();

        uint32_t total_tokens = 0;
        for (size_t b = 0; b < n_bricks; ++b) {
            if (!bricks[b] || bricks[b]->n_tokens == 0) {
                return false;
            }
            total_tokens += bricks[b]->n_tokens;
        }
        if (total_tokens > mem_attn->get_size()) {
            LLAMA_LOG_ERROR("%s: total_tokens %u exceeds KV cache size %u\n", __func__, total_tokens, mem_attn->get_size());
            return false;
        }

        rm.base->clear(true);

        const auto & hparams = ctx->model.hparams;
        const bool shift_ext = hparams.n_pos_per_embd() > 1;
        const bool apply_rope_shift = (mode != LLAMA_KV_BRICK_MODE_NO_ROPE_SHIFT);

        // Phase 1: Upload QSA KV & Indexer KV + populate cell metadata
        const auto t_kv0 = steady_clock::now();
        auto & attn_cells = mem_attn->v_cells[0];
        auto * idx_cells  = mem_idx ? &mem_idx->v_cells[0] : nullptr;

        struct ShiftSpan { size_t brick_idx; uint32_t start; uint32_t len; llama_pos delta; };
        std::vector<ShiftSpan> shift_spans;

        uint32_t offset = 0;
        for (size_t b = 0; b < n_bricks; ++b) {
            const auto * br = bricks[b];
            const uint32_t L = br->n_tokens;

            // Upload Attention K and V
            for (size_t m = 0; m < br->attn_layer_ids.size(); ++m) {
                const auto & layer = mem_attn->layers[m];
                auto * k = layer.k_stream[0];
                auto * v = layer.v_stream[0];
                const uint64_t k_row = br->attn_k_row_bytes[m];
                const uint64_t v_row = br->attn_v_row_bytes[m];

                ggml_backend_tensor_set(k, br->attn_k[m].data(), (size_t) offset * k_row, br->attn_k[m].size());

                if (!mem_attn->v_trans) {
                    ggml_backend_tensor_set(v, br->attn_v[m].data(), (size_t) offset * v_row, br->attn_v[m].size());
                } else {
                    const uint32_t kv_size = attn_cells.size();
                    const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(layer.il);
                    const size_t el_sz = ggml_type_size(v->type);
                    std::vector<uint8_t> tmp((size_t) L * el_sz);
                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        for (uint32_t ti = 0; ti < L; ++ti) {
                            std::memcpy(tmp.data() + (size_t) ti * el_sz,
                                        br->attn_v[m].data() + (size_t) ti * v_row + (size_t) j * el_sz, el_sz);
                        }
                        ggml_backend_tensor_set(v, tmp.data(), ((size_t) offset + (size_t) j * kv_size) * el_sz, tmp.size());
                    }
                }
            }

            // Upload Indexer raw K
            if (mem_idx) {
                for (size_t m = 0; m < br->idx_layer_ids.size(); ++m) {
                    const auto & layer = mem_idx->layers[m];
                    auto * k = layer.k_stream[0];
                    const uint64_t k_row = br->idx_k_row_bytes[m];
                    ggml_backend_tensor_set(k, br->idx_k[m].data(), (size_t) offset * k_row, br->idx_k[m].size());
                }
            }

            const llama_pos delta = (llama_pos) offset - (llama_pos) br->orig_pos_offset;
            if (apply_rope_shift && delta != 0) {
                shift_spans.push_back({b, offset, L, delta});
            }
            offset += L;
        }
        const double kv_upload_ms = ms_since(t_kv0);

        // Phase 2: GPU IMRoPE/RoPE Shift (try portable span-only CUDA fast path first, else generic memory_update)
        // Track per-brick shift completion so a mid-loop CUDA fallback NEVER double-rotates
        // spans that were already shifted in-place on GPU!
        const auto t_shift0 = steady_clock::now();
        std::vector<bool> brick_shifted(n_bricks, false);
        if (apply_rope_shift && !shift_spans.empty()) {
            for (const auto & sp : shift_spans) {
                if (try_cuda_shift_span(ctx, mem_attn, sp.start, sp.len, sp.delta)) {
                    brick_shifted[sp.brick_idx] = true;
                } else {
                    break;
                }
            }
        }

        // Populate cell metadata (directly at global_pos if brick_shifted[b], else mark shift for memory_update)
        offset = 0;
        for (size_t b = 0; b < n_bricks; ++b) {
            const auto * br = bricks[b];
            const uint32_t L = br->n_tokens;
            const llama_pos delta = (llama_pos) offset - (llama_pos) br->orig_pos_offset;
            const bool defer_shift = apply_rope_shift && !brick_shifted[b] && delta != 0;

            for (uint32_t i = 0; i < L; ++i) {
                const uint32_t cell = offset + i;
                const llama_pos global_pos = (llama_pos) (offset + i);
                const llama_pos orig_pos   = (llama_pos) (br->orig_pos_offset + i);
                const llama_token tok = br->tokens[i];

                if (defer_shift) {
                    llama_kv_cell_ext e{};
                    e.x = orig_pos;
                    e.y = orig_pos;
                    e.tok = tok;
                    attn_cells.pos_set(cell, orig_pos);
                    attn_cells.ext_set(cell, e);
                    attn_cells.seq_add(cell, 0);
                    attn_cells.pos_add(cell, delta, shift_ext);
                } else {
                    llama_kv_cell_ext e{};
                    e.x = global_pos;
                    e.y = global_pos;
                    e.tok = tok;
                    attn_cells.pos_set(cell, global_pos);
                    attn_cells.ext_set(cell, e);
                    attn_cells.seq_add(cell, 0);
                }

                if (idx_cells) {
                    llama_kv_cell_ext e{};
                    e.x = global_pos;
                    e.y = global_pos;
                    e.tok = tok;
                    idx_cells->pos_set(cell, global_pos);
                    idx_cells->ext_set(cell, e);
                    idx_cells->seq_add(cell, 0);
                }
            }
            offset += L;
        }

        mem_attn->v_heads[0] = offset;
        if (mem_idx) {
            mem_idx->v_heads[0] = offset;
            if (rm.hybrid) {
                rm.hybrid->mem_idx_stale_set(0, 0);
            }
        }

        if (apply_rope_shift && attn_cells.get_has_shift()) {
            ctx->memory_update(false);
        }
        const double rope_shift_ms = ms_since(t_shift0);

        // Phase 3 & 4: Compose & Upload Recurrent States (skipped on pure-attention dense models!)
        double deltanet_compose_ms = 0.0;
        double recr_upload_ms      = 0.0;
        if (mem_recr) {
        const auto t_dn0 = steady_clock::now();
        const auto * blast = bricks[n_bricks - 1];
        // Find reference brick with populated recurrent metadata (handles stripped/KVB3 brick 0!)
        const llama_kv_brick * ref_recr = state_override;
        if (!ref_recr || ref_recr->recr_layer_ids.empty()) {
            ref_recr = nullptr;
            for (size_t b = n_bricks; b > 0; --b) {
                if (!bricks[b - 1]->state_stripped && !bricks[b - 1]->recr_layer_ids.empty()) {
                    ref_recr = bricks[b - 1];
                    break;
                }
            }
        }
        const llama_kv_brick * state_src = state_override ? state_override : (!blast->state_stripped ? blast : ref_recr);

        const size_t n_recr = ref_recr ? ref_recr->recr_layer_ids.size() : 0;
        uint32_t S   = (ref_recr && ref_recr->s_dim > 0) ? ref_recr->s_dim : hparams.ssm_d_state;
        uint32_t H_v = (ref_recr && ref_recr->h_v > 0) ? ref_recr->h_v : hparams.ssm_dt_rank;
        const size_t mat_floats = (size_t) H_v * S * S;

        if (mode != LLAMA_KV_BRICK_MODE_NAIVE_ZERO && (n_recr == 0 || mat_floats == 0 || !state_src)) {
            LLAMA_LOG_ERROR("%s: all mounted bricks are state-stripped or missing recurrent state (409 conflict)\n", __func__);
            return false;
        }

        std::vector<std::vector<float>> S_cur;
        bool upload_s_from_scur     = false;
        bool upload_s_from_statesrc = false;

        if (state_override != nullptr) {
            if (state_override->state_stripped || state_override->recr_b.size() != n_recr) {
                LLAMA_LOG_ERROR("%s: state_override missing recr_b\n", __func__);
                return false;
            }
            upload_s_from_statesrc = true;
        } else if (mode == LLAMA_KV_BRICK_MODE_NAIVE_ZERO) {
            // Fast path: mem->clear(true) already zeroed GPU mem_recr->s_l[il]
        } else if (mode == LLAMA_KV_BRICK_MODE_NAIVE_LAST) {
            if (blast->state_stripped || blast->recr_b.size() != n_recr) {
                LLAMA_LOG_ERROR("%s: last brick is stripped or missing recr_b for NAIVE_LAST mode\n", __func__);
                return false;
            }
            upload_s_from_statesrc = true;
        } else if (mode == LLAMA_KV_BRICK_MODE_NAIVE_ADD) {
            S_cur.resize(n_recr);
            upload_s_from_scur = true;
            size_t n_valid = 0;
            for (size_t m = 0; m < n_recr; ++m) {
                S_cur[m].assign(mat_floats, 0.0f);
                for (size_t b = 0; b < n_bricks; ++b) {
                    if (bricks[b]->state_stripped || bricks[b]->recr_b.size() != n_recr) continue;
                    if (m == 0) ++n_valid;
                    const auto & B = bricks[b]->recr_b[m];
                    for (size_t k = 0; k < mat_floats; ++k) {
                        S_cur[m][k] += B[k];
                    }
                }
            }
            if (n_valid == 0) return false;
        } else if (mode == LLAMA_KV_BRICK_MODE_DECAY_BLEND) {
            // H4: Normalized exponential decay blend across non-stripped bricks (configurable gamma, sum_b w_b = 1.0)
            const float gamma = (decay_gamma > 0.0f && decay_gamma <= 1.0f) ? decay_gamma : 0.65f;
            S_cur.resize(n_recr);
            upload_s_from_scur = true;
            std::vector<float> weights(n_bricks, 0.0f);
            float w_sum = 0.0f;
            size_t n_valid = 0;
            for (size_t b = 0; b < n_bricks; ++b) {
                if (bricks[b]->state_stripped || bricks[b]->recr_b.size() != n_recr) {
                    continue;
                }
                const float w = std::pow(gamma, (float) (n_bricks - 1 - b));
                weights[b] = w;
                w_sum += w;
                ++n_valid;
            }
            if (n_valid == 0 || w_sum <= 0.0f) {
                LLAMA_LOG_ERROR("%s: zero non-stripped bricks available for DECAY_BLEND\n", __func__);
                return false;
            }
            for (float & w : weights) w /= w_sum;
            const int nt = default_brick_threads();
            parallel_for((int64_t) n_recr, nt, [&](int64_t m_i) {
                const size_t m = (size_t) m_i;
                S_cur[m].assign(mat_floats, 0.0f);
                float * dst = S_cur[m].data();
                for (size_t b = 0; b < n_bricks; ++b) {
                    const float w = weights[b];
                    if (w <= 0.0f) continue;
                    const float * src = bricks[b]->recr_b[m].data();
                    for (size_t k = 0; k < mat_floats; ++k) {
                        dst[k] += w * src[k];
                    }
                }
            });
        } else {
            // AFFINE_EXACT or NO_ROPE_SHIFT: S = A_C @ S_prev + B_C
            if (bricks[0]->state_stripped || bricks[0]->recr_b.size() != n_recr) {
                LLAMA_LOG_ERROR("%s: brick 0 missing recr_b for AFFINE_EXACT\n", __func__);
                return false;
            }
            S_cur.resize(n_recr);
            upload_s_from_scur = true;
            for (size_t m = 0; m < n_recr; ++m) {
                S_cur[m] = bricks[0]->recr_b[m];
            }

            if (n_bricks > 1) {
                std::vector<std::vector<float>> S_next(n_recr);
                for (size_t m = 0; m < n_recr; ++m) {
                    S_next[m].resize(mat_floats);
                }

                const int nt = default_brick_threads();
                const int64_t total_heads = (int64_t) n_recr * H_v;

                for (size_t b = 1; b < n_bricks; ++b) {
                    const auto * br = bricks[b];
                    if (br->state_stripped || !br->has_affine_a || br->recr_b.size() != n_recr) {
                        LLAMA_LOG_ERROR("%s: brick %zu missing affine A_C or recr_b\n", __func__, b);
                        return false;
                    }
                    parallel_for(total_heads, nt, [&](int64_t task) {
                        const size_t   m = (size_t) (task / H_v);
                        const uint32_t h = (uint32_t) (task % H_v);
                        const size_t off_h = (size_t) h * S * S;

                        const float * A   = br->recr_a[m].data() + off_h;
                        const float * B   = br->recr_b[m].data() + off_h;
                        const float * Sin = S_cur[m].data() + off_h;
                        float * Sout      = S_next[m].data() + off_h;

                        for (uint32_t col = 0; col < S; ++col) {
                            const float * s_col = Sin + (size_t) col * S;
                            const float * b_col = B   + (size_t) col * S;
                            float * o_col       = Sout + (size_t) col * S;
                            for (uint32_t i = 0; i < S; ++i) {
                                const float * a_row = A + (size_t) i * S;
                                float acc = b_col[i];
                                for (uint32_t j = 0; j < S; ++j) {
                                    acc += a_row[j] * s_col[j];
                                }
                                o_col[i] = acc;
                            }
                        }
                    });
                    S_cur.swap(S_next);
                }
            }
        }
        deltanet_compose_ms = ms_since(t_dn0);

        // Phase 4: Upload Recurrent S (when non-zero), conv1d R, PLE P + set recurrent cell 0
        const auto t_rup0 = steady_clock::now();

        if (ref_recr && state_src) {
            for (size_t m = 0; m < n_recr; ++m) {
                const uint32_t il = ref_recr->recr_layer_ids[m];
                ggml_tensor * s = mem_recr->s_l[il];
                ggml_tensor * r = mem_recr->r_l[il];

                if (upload_s_from_scur) {
                    if (s && m < S_cur.size() && !S_cur[m].empty()) {
                        ggml_backend_tensor_set(s, S_cur[m].data(), 0, S_cur[m].size() * sizeof(float));
                    }
                } else if (upload_s_from_statesrc) {
                    if (s && m < state_src->recr_b.size() && !state_src->recr_b[m].empty()) {
                        ggml_backend_tensor_set(s, state_src->recr_b[m].data(), 0, state_src->recr_b[m].size() * sizeof(float));
                    }
                }
                if (r && m < state_src->recr_r.size() && !state_src->recr_r[m].empty()) {
                    ggml_backend_tensor_set(r, state_src->recr_r[m].data(), 0, state_src->recr_r[m].size());
                }
            }
            for (size_t m = 0; m < state_src->ple_layer_ids.size(); ++m) {
                const uint32_t il = state_src->ple_layer_ids[m];
                ggml_tensor * p = mem_recr->p_l[il];
                if (p && m < state_src->ple_p.size() && !state_src->ple_p[m].empty()) {
                    ggml_backend_tensor_set(p, state_src->ple_p[m].data(), 0, state_src->ple_p[m].size());
                }
            }
        }

        mem_recr->cells[0].pos    = (llama_pos) (total_tokens - 1);
        mem_recr->cells[0].src    = 0;
        mem_recr->cells[0].src0   = 0;
        mem_recr->cells[0].tail   = 0;
        mem_recr->cells[0].rs_max = 0;
        mem_recr->cells[0].seq_id.clear();
        mem_recr->cells[0].seq_id.insert(0);
        mem_recr->used = 1;
        mem_recr->head = 0;

        recr_upload_ms = ms_since(t_rup0);
        } // if (mem_recr)
        const double total_ms = ms_since(t_all0);

        if (out_stats) {
            out_stats->kv_upload_ms        = kv_upload_ms;
            out_stats->rope_shift_ms       = rope_shift_ms;
            out_stats->deltanet_compose_ms = deltanet_compose_ms;
            out_stats->recr_upload_ms      = recr_upload_ms;
            out_stats->total_ms            = total_ms;
            out_stats->total_tokens        = total_tokens;
        }

        return true;
    }

    static bool compose_with_state(
            llama_context * ctx,
            const llama_kv_brick * const * bricks,
            size_t n_bricks,
            llama_kv_brick_compose_mode mode,
            const llama_kv_brick * state_override,
            llama_kv_brick_compose_stats * out_stats) {
        return compose_ex(ctx, bricks, n_bricks, mode, state_override, 0.65f, out_stats);
    }

    static bool compose(
            llama_context * ctx,
            const llama_kv_brick * const * bricks,
            size_t n_bricks,
            llama_kv_brick_compose_mode mode,
            llama_kv_brick_compose_stats * out_stats) {
        return compose_with_state(ctx, bricks, n_bricks, mode, nullptr, out_stats);
    }

    static llama_kv_brick * extract_after_prefix(
            llama_context * ctx,
            const llama_token * prefix_tokens,
            int32_t n_prefix,
            const llama_token * body_tokens,
            int32_t n_body,
            llama_kv_brick_extract_stats * out_stats) {
        if (!ctx || !body_tokens || n_body <= 0 || n_prefix < 0) {
            return nullptr;
        }
        if (n_prefix == 0) {
            return extract(ctx, body_tokens, n_body, false, out_stats);
        }
        ResolvedMemory rm;
        if (!resolve_memory(ctx, rm)) return nullptr;

        const int32_t n_total = n_prefix + n_body;

        std::vector<llama_token> combined;
        combined.reserve(n_total);
        combined.insert(combined.end(), prefix_tokens, prefix_tokens + n_prefix);
        combined.insert(combined.end(), body_tokens, body_tokens + n_body);

        rm.base->clear(true);

        const auto t_dec0 = steady_clock::now();
        const int32_t n_batch = (int32_t) ctx->n_batch();
        llama_batch batch = llama_batch_init(n_batch, 0, 1);
        int32_t pos = 0;
        bool ok = true;
        while (pos < n_total) {
            const int32_t chunk = std::min(n_batch, n_total - pos);
            batch.n_tokens = chunk;
            for (int32_t i = 0; i < chunk; ++i) {
                batch.token[i]     = combined[pos + i];
                batch.pos[i]       = pos + i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = (pos + i == n_total - 1) ? 1 : 0;
            }
            if (ctx->decode(batch) != 0) {
                ok = false;
                break;
            }
            pos += chunk;
        }
        llama_batch_free(batch);
        const double total_decode_ms = ms_since(t_dec0);
        if (!ok) return nullptr;

        return snapshot_live_range_impl(ctx, (uint32_t) n_prefix, body_tokens, n_body, total_decode_ms, out_stats);
    }

    static llama_kv_brick * snapshot_live_range_impl(
            llama_context * ctx,
            uint32_t start_cell,
            const llama_token * body_tokens,
            int32_t n_body,
            double total_decode_ms,
            llama_kv_brick_extract_stats * out_stats) {
        if (!ctx || !body_tokens || n_body <= 0) {
            return nullptr;
        }
        // Prevent Blackwell async CUDA stream bleed across L31-L39 before snapshotting KV/indexer slices
        llama_synchronize(ctx);
        ResolvedMemory rm;
        if (!resolve_memory(ctx, rm)) return nullptr;
        auto * mem_attn = rm.mem_attn;
        auto * mem_idx  = rm.mem_idx;
        auto * mem_recr = rm.mem_recr;
        if (start_cell + (uint32_t) n_body > mem_attn->get_size()) return nullptr;

        const auto & hparams = ctx->model.hparams;
        const auto t_snap0 = steady_clock::now();
        auto * brick = new llama_kv_brick();
        brick->n_tokens = (uint32_t) n_body;
        brick->orig_pos_offset = start_cell;
        brick->tokens.assign(body_tokens, body_tokens + n_body);
        brick->s_dim = mem_recr ? hparams.ssm_d_state : 0;
        brick->h_v   = mem_recr ? hparams.ssm_dt_rank : 0;
        brick->h_k   = mem_recr ? hparams.ssm_n_group : 0;
        brick->has_affine_a = false;

        const uint32_t n_layer = hparams.n_layer();
        if (mem_recr) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                if (mem_recr->s_l[il] != nullptr) brick->recr_layer_ids.push_back(il);
                if (mem_recr->p_l[il] != nullptr) brick->ple_layer_ids.push_back(il);
            }
        }

        const size_t n_recr = brick->recr_layer_ids.size();
        const size_t mat_floats = (size_t) brick->h_v * brick->s_dim * brick->s_dim;
        brick->recr_b.resize(n_recr);
        brick->recr_r.resize(n_recr);
        brick->ple_p.resize(brick->ple_layer_ids.size());

        const auto & attn_cells = mem_attn->v_cells[0];
        const size_t n_attn = mem_attn->layers.size();
        brick->attn_layer_ids.reserve(n_attn);
        brick->attn_k_type.reserve(n_attn);
        brick->attn_v_type.reserve(n_attn);
        brick->attn_k_row_bytes.reserve(n_attn);
        brick->attn_v_row_bytes.reserve(n_attn);
        brick->attn_k.resize(n_attn);
        brick->attn_v.resize(n_attn);

        uint64_t kv_bytes_total = 0;
        uint64_t idx_bytes_total = 0;
        for (size_t m = 0; m < n_attn; ++m) {
            const auto & layer = mem_attn->layers[m];
            const uint32_t il = layer.il;
            auto * k = layer.k_stream[0];
            auto * v = layer.v_stream[0];
            const uint64_t k_row = ggml_row_size(k->type, hparams.n_embd_k_gqa(il));
            const uint64_t v_row = ggml_row_size(v->type, hparams.n_embd_v_gqa(il));

            brick->attn_layer_ids.push_back(il);
            brick->attn_k_type.push_back((int32_t) k->type);
            brick->attn_v_type.push_back((int32_t) v->type);
            brick->attn_k_row_bytes.push_back(k_row);
            brick->attn_v_row_bytes.push_back(v_row);

            brick->attn_k[m].resize((size_t) n_body * k_row);
            ggml_backend_tensor_get(k, brick->attn_k[m].data(), (size_t) start_cell * k_row, brick->attn_k[m].size());

            brick->attn_v[m].resize((size_t) n_body * v_row);
            if (!mem_attn->v_trans) {
                ggml_backend_tensor_get(v, brick->attn_v[m].data(), (size_t) start_cell * v_row, brick->attn_v[m].size());
            } else {
                const uint32_t kv_size = attn_cells.size();
                const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);
                const size_t el_sz = ggml_type_size(v->type);
                std::vector<uint8_t> tmp((size_t) n_body * el_sz);
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    ggml_backend_tensor_get(v, tmp.data(), ((size_t) start_cell + (size_t) j * kv_size) * el_sz, tmp.size());
                    for (int32_t ti = 0; ti < n_body; ++ti) {
                        std::memcpy(brick->attn_v[m].data() + (size_t) ti * v_row + (size_t) j * el_sz,
                                    tmp.data() + (size_t) ti * el_sz, el_sz);
                    }
                }
            }
            kv_bytes_total += brick->attn_k[m].size() + brick->attn_v[m].size();
        }

        if (mem_idx) {
            const size_t n_idx = mem_idx->layers.size();
            brick->idx_layer_ids.reserve(n_idx);
            brick->idx_k_type.reserve(n_idx);
            brick->idx_k_row_bytes.reserve(n_idx);
            brick->idx_k.resize(n_idx);
            for (size_t m = 0; m < n_idx; ++m) {
                const auto & layer = mem_idx->layers[m];
                const uint32_t il = layer.il;
                auto * k = layer.k_stream[0];
                const uint64_t k_row = ggml_row_size(k->type, mem_idx->hparams.n_embd_k_gqa(il));
                brick->idx_layer_ids.push_back(il);
                brick->idx_k_type.push_back((int32_t) k->type);
                brick->idx_k_row_bytes.push_back(k_row);
                brick->idx_k[m].resize((size_t) n_body * k_row);
                ggml_backend_tensor_get(k, brick->idx_k[m].data(), (size_t) start_cell * k_row, brick->idx_k[m].size());
                idx_bytes_total += brick->idx_k[m].size();
            }
        }

        uint64_t recr_b_bytes = 0;
        if (mem_recr) {
            int32_t tail_cell = mem_recr->cells[0].tail;
            if (tail_cell < 0) tail_cell = 0;
            for (size_t m = 0; m < n_recr; ++m) {
                const uint32_t il = brick->recr_layer_ids[m];
                ggml_tensor * s = mem_recr->s_l[il];
                ggml_tensor * r = mem_recr->r_l[il];
                const size_t s_row = ggml_row_size(s->type, hparams.n_embd_s());
                brick->recr_b[m].resize(mat_floats);
                ggml_backend_tensor_get(s, brick->recr_b[m].data(), (size_t) tail_cell * s_row, s_row);
                recr_b_bytes += s_row;
                const size_t r_row = r->nb[1];
                brick->recr_r[m].resize(r_row);
                ggml_backend_tensor_get(r, brick->recr_r[m].data(), (size_t) tail_cell * r_row, r_row);
            }
            for (size_t m = 0; m < brick->ple_layer_ids.size(); ++m) {
                const uint32_t il = brick->ple_layer_ids[m];
                ggml_tensor * p = mem_recr->p_l[il];
                const size_t p_row = p->nb[1];
                brick->ple_p[m].resize(p_row);
                ggml_backend_tensor_get(p, brick->ple_p[m].data(), (size_t) tail_cell * p_row, p_row);
            }
        }

        const double snap_ms = ms_since(t_snap0);
        if (out_stats) {
            out_stats->decode_ms     = total_decode_ms;
            out_stats->affine_a_ms   = 0.0;
            out_stats->snapshot_ms   = snap_ms;
            out_stats->kv_bytes      = kv_bytes_total;
            out_stats->idx_bytes     = idx_bytes_total;
            out_stats->recr_b_bytes  = recr_b_bytes;
            out_stats->recr_a_bytes  = 0;
            out_stats->n_tokens      = (uint32_t) n_body;
            out_stats->n_recr_layers = (uint32_t) n_recr;
            out_stats->n_attn_layers = (uint32_t) n_attn;
        }
        return brick;
    }

    static bool overwrite_span(
            llama_context * ctx,
            uint32_t start_cell,
            const llama_kv_brick * br,
            llama_kv_brick_compose_stats * out_stats) {
        if (!ctx || !br || br->n_tokens == 0) return false;
        ResolvedMemory rm;
        if (!resolve_memory(ctx, rm)) return false;
        auto * mem_attn = rm.mem_attn;
        auto * mem_idx  = rm.mem_idx;

        const auto t_all0 = steady_clock::now();
        const uint32_t L = br->n_tokens;
        if (start_cell + L > mem_attn->get_size()) return false;

        const auto & hparams = ctx->model.hparams;
        const bool shift_ext = hparams.n_pos_per_embd() > 1;
        auto & attn_cells = mem_attn->v_cells[0];
        auto * idx_cells  = mem_idx ? &mem_idx->v_cells[0] : nullptr;

        const auto t_kv0 = steady_clock::now();
        for (size_t m = 0; m < br->attn_layer_ids.size(); ++m) {
            const auto & layer = mem_attn->layers[m];
            auto * k = layer.k_stream[0];
            auto * v = layer.v_stream[0];
            const uint64_t k_row = br->attn_k_row_bytes[m];
            const uint64_t v_row = br->attn_v_row_bytes[m];
            ggml_backend_tensor_set(k, br->attn_k[m].data(), (size_t) start_cell * k_row, br->attn_k[m].size());
            if (!mem_attn->v_trans) {
                ggml_backend_tensor_set(v, br->attn_v[m].data(), (size_t) start_cell * v_row, br->attn_v[m].size());
            } else {
                const uint32_t kv_size = attn_cells.size();
                const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(layer.il);
                const size_t el_sz = ggml_type_size(v->type);
                std::vector<uint8_t> tmp((size_t) L * el_sz);
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    for (uint32_t ti = 0; ti < L; ++ti) {
                        std::memcpy(tmp.data() + (size_t) ti * el_sz,
                                    br->attn_v[m].data() + (size_t) ti * v_row + (size_t) j * el_sz, el_sz);
                    }
                    ggml_backend_tensor_set(v, tmp.data(), ((size_t) start_cell + (size_t) j * kv_size) * el_sz, tmp.size());
                }
            }
        }
        if (mem_idx) {
            for (size_t m = 0; m < br->idx_layer_ids.size(); ++m) {
                const auto & layer = mem_idx->layers[m];
                auto * k = layer.k_stream[0];
                const uint64_t k_row = br->idx_k_row_bytes[m];
                ggml_backend_tensor_set(k, br->idx_k[m].data(), (size_t) start_cell * k_row, br->idx_k[m].size());
            }
        }
        const llama_pos delta = (llama_pos) start_cell - (llama_pos) br->orig_pos_offset;
        const double kv_upload_ms = ms_since(t_kv0);

        const auto t_shift0 = steady_clock::now();
        const bool fast_shifted = (delta != 0) && try_cuda_shift_span(ctx, mem_attn, start_cell, L, delta);
        const bool defer_shift  = (delta != 0) && !fast_shifted;
        for (uint32_t i = 0; i < L; ++i) {
            const uint32_t cell = start_cell + i;
            const llama_pos orig_pos   = (llama_pos) (br->orig_pos_offset + i);
            const llama_pos global_pos = (llama_pos) cell;
            const llama_token tok      = br->tokens[i];
            if (defer_shift) {
                llama_kv_cell_ext e{};
                e.x = orig_pos; e.y = orig_pos; e.tok = tok;
                attn_cells.pos_set(cell, orig_pos);
                attn_cells.ext_set(cell, e);
                if (!attn_cells.seq_has(cell, 0)) attn_cells.seq_add(cell, 0);
                attn_cells.pos_add(cell, delta, shift_ext);
            } else {
                llama_kv_cell_ext e{};
                e.x = global_pos; e.y = global_pos; e.tok = tok;
                attn_cells.pos_set(cell, global_pos);
                attn_cells.ext_set(cell, e);
                if (!attn_cells.seq_has(cell, 0)) attn_cells.seq_add(cell, 0);
            }
            if (idx_cells) {
                llama_kv_cell_ext e{};
                e.x = global_pos; e.y = global_pos; e.tok = tok;
                idx_cells->pos_set(cell, global_pos);
                idx_cells->ext_set(cell, e);
                if (!idx_cells->seq_has(cell, 0)) idx_cells->seq_add(cell, 0);
            }
        }
        if (mem_idx && rm.hybrid) {
            rm.hybrid->mem_idx_stale_set(0, 0);
        }

        if (defer_shift && attn_cells.get_has_shift()) {
            ctx->memory_update(false);
        }
        const double rope_shift_ms = ms_since(t_shift0);
        const double total_ms = ms_since(t_all0);
        if (out_stats) {
            out_stats->kv_upload_ms        = kv_upload_ms;
            out_stats->rope_shift_ms       = rope_shift_ms;
            out_stats->deltanet_compose_ms = 0.0;
            out_stats->recr_upload_ms      = 0.0;
            out_stats->total_ms            = total_ms;
            out_stats->total_tokens        = L;
        }
        return true;
    }

    static bool get_recr_state(llama_context * ctx, int32_t recr_layer_idx, float * out_buf, size_t * out_floats) {
        ResolvedMemory rm;
        if (!resolve_memory(ctx, rm) || !rm.mem_recr) {
            return false;
        }
        auto * mem_recr = rm.mem_recr;
        const auto & hparams = ctx->model.hparams;
        int32_t seen = 0;
        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            if (mem_recr->s_l[il] != nullptr) {
                if (seen == recr_layer_idx) {
                    const size_t n_floats = (size_t) hparams.n_embd_s();
                    if (out_floats) {
                        *out_floats = n_floats;
                    }
                    if (out_buf) {
                        int32_t tail = mem_recr->cells[0].tail;
                        if (tail < 0) tail = 0;
                        ggml_backend_tensor_get(mem_recr->s_l[il], out_buf, (size_t) tail * n_floats * sizeof(float), n_floats * sizeof(float));
                    }
                    return true;
                }
                seen++;
            }
        }
        return false;
    }

    struct idx_trace_state {
        std::vector<uint32_t> brick_ends;
        std::vector<uint64_t> brick_hits;
        ggml_backend_sched_eval_callback prev_cb = nullptr;
        void * prev_ud = nullptr;
        bool active = false;
    };

    static idx_trace_state & trace_state() {
        static idx_trace_state st;
        return st;
    }

    static bool idx_trace_cb(ggml_tensor * t, bool ask, void * user_data) {
        if (ask) {
            return std::strncmp(t->name, "indexer_top_k-", 14) == 0;
        }
        auto * st = static_cast<idx_trace_state *>(user_data);
        if (!st || !st->active) return true;
        const size_t nbytes = ggml_nbytes(t);
        if (nbytes == 0) return true;
        std::vector<uint8_t> buf(nbytes);
        ggml_backend_tensor_get(t, buf.data(), 0, nbytes);
        const int64_t ne = ggml_nelements(t);
        // Each pool index p covers 4 consecutive KV cells (compress_ratio = 4 in Qwen4)
        auto record = [&](int64_t pool_idx) {
            if (pool_idx < 0) return;
            const uint32_t cell = (uint32_t) (pool_idx * 4);
            auto it = std::upper_bound(st->brick_ends.begin(), st->brick_ends.end(), cell);
            if (it != st->brick_ends.end()) {
                size_t bi = (size_t) (it - st->brick_ends.begin());
                st->brick_hits[bi]++;
            }
        };
        if (t->type == GGML_TYPE_I32) {
            const int32_t * p = reinterpret_cast<const int32_t *>(buf.data());
            for (int64_t i = 0; i < ne; ++i) record(p[i]);
        } else if (t->type == GGML_TYPE_I64) {
            const int64_t * p = reinterpret_cast<const int64_t *>(buf.data());
            for (int64_t i = 0; i < ne; ++i) record(p[i]);
        }
        return true;
    }

    static void idx_trace_begin(llama_context * ctx, const uint32_t * brick_ends, size_t n_bricks) {
        if (!ctx || !brick_ends || n_bricks == 0) return;
        auto & st = trace_state();
        st.brick_ends.assign(brick_ends, brick_ends + n_bricks);
        st.brick_hits.assign(n_bricks, 0);
        st.prev_cb = ctx->cparams.cb_eval;
        st.prev_ud = ctx->cparams.cb_eval_user_data;
        st.active = true;
        ctx->cparams.cb_eval = idx_trace_cb;
        ctx->cparams.cb_eval_user_data = &st;
        ctx->gf_res_prev_active = nullptr;
        ggml_backend_sched_set_eval_callback(ctx->sched.get(), idx_trace_cb, &st);
    }

    static size_t idx_trace_end(llama_context * ctx, uint64_t * out_brick_hits, size_t max_bricks) {
        auto & st = trace_state();
        if (!ctx || !st.active) return 0;
        st.active = false;
        ctx->cparams.cb_eval = st.prev_cb;
        ctx->cparams.cb_eval_user_data = st.prev_ud;
        ctx->gf_res_prev_active = nullptr;
        ggml_backend_sched_set_eval_callback(ctx->sched.get(), st.prev_cb, st.prev_ud);
        const size_t n = std::min(max_bricks, st.brick_hits.size());
        for (size_t i = 0; i < n; ++i) {
            if (out_brick_hits) out_brick_hits[i] = st.brick_hits[i];
        }
        return n;
    }

    static llama_kv_brick * snapshot_recr_only(llama_context * ctx) {
        if (!ctx) return nullptr;
        llama_synchronize(ctx);
        ResolvedMemory rm;
        if (!resolve_memory(ctx, rm)) return nullptr;
        auto * mem_recr = rm.mem_recr;

        const auto & hparams = ctx->model.hparams;
        auto * br = new llama_kv_brick();
        if (!mem_recr) {
            // Pure-attention dense architecture (e.g. Qwen3.8-27B, Llama, Gemma): valid empty recurrent state!
            return br;
        }
        br->s_dim = hparams.ssm_d_state;
        br->h_v   = hparams.ssm_dt_rank;
        br->h_k   = hparams.ssm_n_group;
        const uint32_t n_layer = hparams.n_layer();
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (mem_recr->s_l[il] != nullptr) br->recr_layer_ids.push_back(il);
            if (mem_recr->p_l[il] != nullptr) br->ple_layer_ids.push_back(il);
        }
        const size_t n_recr = br->recr_layer_ids.size();
        const size_t mat_floats = (size_t) br->h_v * br->s_dim * br->s_dim;
        br->recr_b.resize(n_recr);
        br->recr_r.resize(n_recr);
        br->ple_p.resize(br->ple_layer_ids.size());

        int32_t tail_cell = mem_recr->cells[0].tail;
        if (tail_cell < 0) tail_cell = 0;
        for (size_t m = 0; m < n_recr; ++m) {
            const uint32_t il = br->recr_layer_ids[m];
            ggml_tensor * s = mem_recr->s_l[il];
            ggml_tensor * r = mem_recr->r_l[il];
            const size_t s_row = ggml_row_size(s->type, hparams.n_embd_s());
            br->recr_b[m].resize(mat_floats);
            ggml_backend_tensor_get(s, br->recr_b[m].data(), (size_t) tail_cell * s_row, s_row);
            const size_t r_row = r->nb[1];
            br->recr_r[m].resize(r_row);
            ggml_backend_tensor_get(r, br->recr_r[m].data(), (size_t) tail_cell * r_row, r_row);
        }
        for (size_t m = 0; m < br->ple_layer_ids.size(); ++m) {
            const uint32_t il = br->ple_layer_ids[m];
            ggml_tensor * p = mem_recr->p_l[il];
            const size_t p_row = p->nb[1];
            br->ple_p[m].resize(p_row);
            ggml_backend_tensor_get(p, br->ple_p[m].data(), (size_t) tail_cell * p_row, p_row);
        }
        return br;
    }

    static bool begin_inplace_redecode(
            llama_context * ctx,
            uint32_t start_cell,
            uint32_t n_len,
            const llama_kv_brick * prev_state) {
        if (!ctx || !prev_state || n_len == 0) return false;
        ResolvedMemory rm;
        if (!resolve_memory(ctx, rm)) return false;
        auto * mem_attn = rm.mem_attn;
        auto * mem_idx  = rm.mem_idx;
        auto * mem_recr = rm.mem_recr;
        if (start_cell + n_len > mem_attn->get_size()) return false;

        // Free ONLY [start_cell .. start_cell + n_len - 1] so llama_decode writes exact cells in-place!
        auto & attn_cells = mem_attn->v_cells[0];
        auto * idx_cells  = mem_idx ? &mem_idx->v_cells[0] : nullptr;
        for (uint32_t i = 0; i < n_len; ++i) {
            const uint32_t cell = start_cell + i;
            if (!attn_cells.is_empty(cell)) attn_cells.rm(cell);
            if (idx_cells && !idx_cells->is_empty(cell)) idx_cells->rm(cell);
        }
        mem_attn->v_heads[0] = start_cell;
        if (mem_idx) {
            mem_idx->v_heads[0] = start_cell;
            if (rm.hybrid) {
                rm.hybrid->mem_idx_stale_set(0, (llama_pos) start_cell);
            }
        }

        // Upload predecessor DeltaNet state S[k-1] + conv/PLE tails into mem_recr cell 0 (hybrid models only)
        if (mem_recr) {
            for (size_t m = 0; m < prev_state->recr_layer_ids.size(); ++m) {
                const uint32_t il = prev_state->recr_layer_ids[m];
                ggml_backend_tensor_set(mem_recr->s_l[il], prev_state->recr_b[m].data(), 0, prev_state->recr_b[m].size() * sizeof(float));
                ggml_backend_tensor_set(mem_recr->r_l[il], prev_state->recr_r[m].data(), 0, prev_state->recr_r[m].size());
            }
            for (size_t m = 0; m < prev_state->ple_layer_ids.size(); ++m) {
                const uint32_t il = prev_state->ple_layer_ids[m];
                ggml_backend_tensor_set(mem_recr->p_l[il], prev_state->ple_p[m].data(), 0, prev_state->ple_p[m].size());
            }
            mem_recr->cells[0].pos    = (llama_pos) (start_cell > 0 ? start_cell - 1 : 0);
            mem_recr->cells[0].src    = 0;
            mem_recr->cells[0].src0   = 0;
            mem_recr->cells[0].tail   = 0;
            mem_recr->cells[0].rs_max = 0;
            mem_recr->cells[0].seq_id.clear();
            mem_recr->cells[0].seq_id.insert(0);
            mem_recr->used = 1;
            mem_recr->head = 0;
        }
        return true;
    }

    static bool end_inplace_redecode(
            llama_context * ctx,
            uint32_t total_tokens,
            uint32_t stale_from_pos,
            const llama_kv_brick * query_state_or_null) {
        if (!ctx) return false;
        ResolvedMemory rm;
        if (!resolve_memory(ctx, rm)) return false;
        auto * mem_attn = rm.mem_attn;
        auto * mem_idx  = rm.mem_idx;
        auto * mem_recr = rm.mem_recr;

        // Trim any trailing query/generation cells >= total_tokens cleanly
        auto & attn_cells = mem_attn->v_cells[0];
        auto * idx_cells  = mem_idx ? &mem_idx->v_cells[0] : nullptr;
        const uint32_t kv_sz = attn_cells.size();
        for (uint32_t c = total_tokens; c < kv_sz; ++c) {
            if (!attn_cells.is_empty(c)) attn_cells.rm(c);
            if (idx_cells && !idx_cells->is_empty(c)) idx_cells->rm(c);
        }
        mem_attn->v_heads[0] = total_tokens;
        if (mem_idx) {
            mem_idx->v_heads[0] = total_tokens;
            if (rm.hybrid) {
                rm.hybrid->mem_idx_stale_set(0, (llama_pos) stale_from_pos);
            }
        }

        if (mem_recr) {
            if (query_state_or_null) {
                for (size_t m = 0; m < query_state_or_null->recr_layer_ids.size(); ++m) {
                    const uint32_t il = query_state_or_null->recr_layer_ids[m];
                    ggml_backend_tensor_set(mem_recr->s_l[il], query_state_or_null->recr_b[m].data(), 0, query_state_or_null->recr_b[m].size() * sizeof(float));
                    ggml_backend_tensor_set(mem_recr->r_l[il], query_state_or_null->recr_r[m].data(), 0, query_state_or_null->recr_r[m].size());
                }
                for (size_t m = 0; m < query_state_or_null->ple_layer_ids.size(); ++m) {
                    const uint32_t il = query_state_or_null->ple_layer_ids[m];
                    ggml_backend_tensor_set(mem_recr->p_l[il], query_state_or_null->ple_p[m].data(), 0, query_state_or_null->ple_p[m].size());
                }
            } else {
                // Zero DeltaNet S cleanly (proven 24/24 exact file provenance!)
                const auto & hparams = ctx->model.hparams;
                const size_t s_bytes = ggml_row_size(GGML_TYPE_F32, hparams.n_embd_s());
                std::vector<uint8_t> zeros(s_bytes, 0);
                for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                    if (mem_recr->s_l[il] != nullptr) {
                        ggml_backend_tensor_set(mem_recr->s_l[il], zeros.data(), 0, s_bytes);
                    }
                }
            }
            mem_recr->cells[0].pos    = (llama_pos) (total_tokens > 0 ? total_tokens - 1 : 0);
            mem_recr->cells[0].src    = 0;
            mem_recr->cells[0].src0   = 0;
            mem_recr->cells[0].tail   = 0;
            mem_recr->cells[0].rs_max = 0;
            mem_recr->cells[0].seq_id.clear();
            mem_recr->cells[0].seq_id.insert(0);
            mem_recr->used = 1;
            mem_recr->head = 0;
        }
        return true;
    }

    static bool set_heads(llama_context * ctx, uint32_t cell) {
        ResolvedMemory rm;
        if (!resolve_memory(ctx, rm)) return false;
        auto * mem_attn = rm.mem_attn;
        auto * mem_idx  = rm.mem_idx;
        mem_attn->v_heads[0] = cell;
        if (mem_idx) {
            mem_idx->v_heads[0] = cell;
        }
        return true;
    }

    static bool recr_rel_diff(
            const llama_kv_brick * a,
            const llama_kv_brick * b,
            double * out_mean_rel,
            double * out_max_rel) {
        if (!a || !b || a->recr_b.size() != b->recr_b.size() || a->recr_b.empty()) {
            return false;
        }
        double sum_rel = 0.0;
        double max_rel = 0.0;
        for (size_t m = 0; m < a->recr_b.size(); ++m) {
            const auto & va = a->recr_b[m];
            const auto & vb = b->recr_b[m];
            if (va.size() != vb.size()) return false;
            double diff2 = 0.0;
            double norm2 = 0.0;
            for (size_t i = 0; i < va.size(); ++i) {
                const double d = (double) va[i] - (double) vb[i];
                diff2 += d * d;
                norm2 += (double) vb[i] * (double) vb[i];
            }
            const double rel = std::sqrt(diff2) / (std::sqrt(norm2) + 1e-12);
            sum_rel += rel;
            if (rel > max_rel) max_rel = rel;
        }
        if (out_mean_rel) *out_mean_rel = sum_rel / (double) a->recr_b.size();
        if (out_max_rel)  *out_max_rel  = max_rel;
        return true;
    }

    static uint64_t kv_span_hash(llama_context * ctx, uint32_t start_cell, uint32_t n_len) {
        if (!ctx || n_len == 0) return 0;
        ResolvedMemory rm;
        if (!resolve_memory(ctx, rm)) return 0;
        auto * mem_attn = rm.mem_attn;
        auto * mem_idx  = rm.mem_idx;

        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](const uint8_t * data, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                h ^= (uint64_t) data[i];
                h *= 1099511628211ULL;
            }
        };
        std::vector<uint8_t> buf;
        for (size_t m = 0; m < mem_attn->layers.size(); ++m) {
            auto * k = mem_attn->layers[m].k_stream[0];
            if (!k) continue;
            const size_t k_row = k->nb[1];
            buf.resize((size_t) n_len * k_row);
            ggml_backend_tensor_get(k, buf.data(), (size_t) start_cell * k_row, buf.size());
            mix(buf.data(), buf.size());
        }
        if (mem_idx) {
            for (size_t m = 0; m < mem_idx->layers.size(); ++m) {
                auto * k = mem_idx->layers[m].k_stream[0];
                if (!k) continue;
                const size_t k_row = k->nb[1];
                buf.resize((size_t) n_len * k_row);
                ggml_backend_tensor_get(k, buf.data(), (size_t) start_cell * k_row, buf.size());
                mix(buf.data(), buf.size());
            }
        }
        return h;
    }
};

// Binary serialization helpers
static constexpr uint32_t KV_BRICK_MAGIC   = 0x4B564231u; // "KVB1"
static constexpr uint32_t KV_BRICK_VERSION = 1u;

template <typename T>
static void write_pod(std::ofstream & f, const T & v) {
    f.write(reinterpret_cast<const char *>(&v), sizeof(T));
}

template <typename T>
static bool read_pod(std::ifstream & f, T & v) {
    return (bool) f.read(reinterpret_cast<char *>(&v), sizeof(T));
}

template <typename T>
static void write_vec(std::ofstream & f, const std::vector<T> & v) {
    uint64_t n = v.size();
    write_pod(f, n);
    if (n > 0) {
        f.write(reinterpret_cast<const char *>(v.data()), n * sizeof(T));
    }
}

template <typename T>
static bool read_vec(std::ifstream & f, std::vector<T> & v) {
    uint64_t n = 0;
    if (!read_pod(f, n)) return false;
    v.resize(n);
    if (n > 0) {
        return (bool) f.read(reinterpret_cast<char *>(v.data()), n * sizeof(T));
    }
    return true;
}

struct llama_kv_brick * llama_kv_brick_extract(
        struct llama_context * ctx,
        const llama_token    * tokens,
        int32_t                n_tokens,
        bool                   compute_affine_a,
        struct llama_kv_brick_extract_stats * out_stats) {
    return llama_kv_brick_ops::extract(ctx, tokens, n_tokens, compute_affine_a, out_stats);
}

void llama_kv_brick_free(struct llama_kv_brick * brick) {
    delete brick;
}

uint32_t llama_kv_brick_n_tokens(const struct llama_kv_brick * brick) {
    return brick ? brick->n_tokens : 0;
}

bool llama_kv_brick_save_compact(
        const struct llama_kv_brick * brick,
        const char                  * path,
        bool                          include_recr_b,
        bool                          bf16_affine_a,
        uint64_t                    * out_bytes) {
    if (!brick || !path) return false;
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;

    const bool write_a = brick->has_affine_a && include_recr_b;
    write_pod(f, KV_BRICK_MAGIC);
    write_pod(f, KV_BRICK_VERSION);
    write_pod(f, brick->n_tokens);
    write_pod(f, brick->s_dim);
    write_pod(f, brick->h_v);
    write_pod(f, brick->h_k);
    uint8_t flags = (write_a ? 1u : 0u) | (bf16_affine_a ? 2u : 0u) | (include_recr_b ? 0u : 4u);
    write_pod(f, flags);

    write_vec(f, brick->tokens);

    write_vec(f, brick->attn_layer_ids);
    write_vec(f, brick->attn_k_type);
    write_vec(f, brick->attn_v_type);
    write_vec(f, brick->attn_k_row_bytes);
    write_vec(f, brick->attn_v_row_bytes);
    for (const auto & v : brick->attn_k) write_vec(f, v);
    for (const auto & v : brick->attn_v) write_vec(f, v);

    write_vec(f, brick->idx_layer_ids);
    write_vec(f, brick->idx_k_type);
    write_vec(f, brick->idx_k_row_bytes);
    for (const auto & v : brick->idx_k) write_vec(f, v);

    write_vec(f, brick->recr_layer_ids);
    if (include_recr_b) {
        for (const auto & v : brick->recr_b) write_vec(f, v);
    }
    for (const auto & v : brick->recr_r) write_vec(f, v);

    if (write_a) {
        if (bf16_affine_a) {
            std::vector<uint16_t> tmp;
            for (const auto & v : brick->recr_a) {
                tmp.resize(v.size());
                for (size_t i = 0; i < v.size(); ++i) {
                    tmp[i] = f32_to_bf16(v[i]);
                }
                write_vec(f, tmp);
            }
        } else {
            for (const auto & v : brick->recr_a) write_vec(f, v);
        }
    }

    write_vec(f, brick->ple_layer_ids);
    for (const auto & v : brick->ple_p) write_vec(f, v);

    f.flush();
    if (!f) return false;
    if (out_bytes) {
        *out_bytes = (uint64_t) f.tellp();
    }
    return true;
}

bool llama_kv_brick_save(
        const struct llama_kv_brick * brick,
        const char                  * path,
        bool                          bf16_affine_a,
        uint64_t                    * out_bytes) {
    return llama_kv_brick_save_compact(brick, path, true, bf16_affine_a, out_bytes);
}

// Reusable pre-faulted aligned staging slab backed by kvlink_kvb3_io.h (portable O_DIRECT + buffered fallback)
static kvlink::AlignedReadSlab & global_kvb_slab() {
    static kvlink::AlignedReadSlab slab;
    return slab;
}

struct mem_reader {
    const uint8_t * data = nullptr;
    size_t size = 0;
    size_t pos  = 0;

    template <typename T>
    bool pod(T & v) {
        if (pos + sizeof(T) > size) return false;
        std::memcpy(&v, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    template <typename T>
    bool vec(std::vector<T> & v) {
        uint64_t n = 0;
        if (!pod(n)) return false;
        const size_t nbytes = (size_t) n * sizeof(T);
        if (n > 0 && (nbytes / sizeof(T) != n || pos + nbytes > size)) return false;
        v.resize((size_t) n);
        if (nbytes > 0) {
            std::memcpy(v.data(), data + pos, nbytes);
            pos += nbytes;
        }
        return true;
    }
};

static struct llama_kv_brick * parse_kvb3_buffer_ex(
        const uint8_t                  * buf,
        size_t                           fsize,
        const kvlink::Kvb3IdentityCheck & id_check,
        kvlink::Kvb3LoadTelemetry       & tel) {
    kvlink::Kvb3SuperblockWire sb{};
    std::vector<kvlink::Kvb3SectionWire> secs;
    if (!kvlink::validate_kvb3_buffer(buf, fsize, id_check, sb, secs, tel)) {
        LLAMA_LOG_ERROR("%s: KVB3 validation failed (status=%d): %s\n",
                __func__, (int) tel.status, tel.error_msg.c_str());
        return nullptr;
    }

    auto * brick = new llama_kv_brick();
    brick->n_tokens        = sb.n_tokens;
    brick->orig_pos_offset = sb.orig_pos_offset;
    brick->encoding_id     = sb.encoding_id;
    brick->has_affine_a    = false;
    std::memcpy(brick->model_arch_id, sb.model_arch_id, 16);
    std::memcpy(brick->primer_hash, sb.primer_hash, 16);
    std::memcpy(brick->params_hash, sb.params_hash, 16);
    std::memcpy(brick->content_hash, sb.content_hash, 16);

    std::vector<uint32_t> attn_v_layer_ids;
    std::vector<uint32_t> recr_r_layer_ids;
    std::vector<uint32_t> recr_a_layer_ids;

    for (const auto & s : secs) {
        const uint8_t * pay = buf + s.offset;
        switch (s.kind) {
            case kvlink::KVB3_SEC_TOKENS: {
                brick->tokens.resize((size_t) s.rows);
                if (s.bytes > 0) std::memcpy(brick->tokens.data(), pay, (size_t) s.bytes);
                break;
            }
            case kvlink::KVB3_SEC_ATTN_K: {
                brick->attn_layer_ids.push_back(s.layer);
                brick->attn_k_type.push_back((int32_t) s.dtype);
                brick->attn_k_row_bytes.push_back(s.row_bytes);
                brick->attn_k.emplace_back(pay, pay + s.bytes);
                break;
            }
            case kvlink::KVB3_SEC_ATTN_V: {
                attn_v_layer_ids.push_back(s.layer);
                brick->attn_v_type.push_back((int32_t) s.dtype);
                brick->attn_v_row_bytes.push_back(s.row_bytes);
                brick->attn_v.emplace_back(pay, pay + s.bytes);
                break;
            }
            case kvlink::KVB3_SEC_IDX_K: {
                brick->idx_layer_ids.push_back(s.layer);
                brick->idx_k_type.push_back((int32_t) s.dtype);
                brick->idx_k_row_bytes.push_back(s.row_bytes);
                brick->idx_k.emplace_back(pay, pay + s.bytes);
                break;
            }
            case kvlink::KVB3_SEC_RECR_B: {
                brick->recr_layer_ids.push_back(s.layer);
                std::vector<float> fb((size_t) (s.bytes / sizeof(float)));
                if (s.bytes > 0) std::memcpy(fb.data(), pay, (size_t) s.bytes);
                brick->recr_b.push_back(std::move(fb));
                // Recover optional s_dim / h_v / h_k stored in reserved[0..12] by C++ KVB3 writer
                if (brick->s_dim == 0) {
                    uint32_t sd = 0, hv = 0, hk = 0;
                    std::memcpy(&sd, s.reserved + 0, 4);
                    std::memcpy(&hv, s.reserved + 4, 4);
                    std::memcpy(&hk, s.reserved + 8, 4);
                    if (sd > 0 && hv > 0) {
                        brick->s_dim = sd;
                        brick->h_v   = hv;
                        brick->h_k   = hk;
                    }
                }
                break;
            }
            case kvlink::KVB3_SEC_RECR_A: {
                recr_a_layer_ids.push_back(s.layer);
                brick->has_affine_a = true;
                if (s.dtype == 30) {
                    const size_t n_elems = (size_t) (s.bytes / sizeof(uint16_t));
                    std::vector<float> fa(n_elems);
                    const uint16_t * src16 = reinterpret_cast<const uint16_t *>(pay);
                    for (size_t k = 0; k < n_elems; ++k) fa[k] = bf16_to_f32(src16[k]);
                    brick->recr_a.push_back(std::move(fa));
                } else {
                    std::vector<float> fa((size_t) (s.bytes / sizeof(float)));
                    if (s.bytes > 0) std::memcpy(fa.data(), pay, (size_t) s.bytes);
                    brick->recr_a.push_back(std::move(fa));
                }
                break;
            }
            case kvlink::KVB3_SEC_RECR_R: {
                recr_r_layer_ids.push_back(s.layer);
                brick->recr_r.emplace_back(pay, pay + s.bytes);
                break;
            }
            case kvlink::KVB3_SEC_PLE_P: {
                brick->ple_layer_ids.push_back(s.layer);
                brick->ple_p.emplace_back(pay, pay + s.bytes);
                break;
            }
            default:
                break;
        }
    }

    if (brick->attn_layer_ids != attn_v_layer_ids) {
        tel.status = kvlink::KVB3_STATUS_CORRUPT;
        tel.error_msg = "KVB3 ATTN_K/ATTN_V layer mismatch";
        delete brick;
        return nullptr;
    }
    if (!brick->idx_layer_ids.empty() && brick->idx_layer_ids != brick->attn_layer_ids) {
        tel.status = kvlink::KVB3_STATUS_CORRUPT;
        tel.error_msg = "KVB3 IDX_K/ATTN_K layer mismatch";
        delete brick;
        return nullptr;
    }
    if (!brick->recr_layer_ids.empty() && !recr_r_layer_ids.empty() && brick->recr_layer_ids != recr_r_layer_ids) {
        tel.status = kvlink::KVB3_STATUS_CORRUPT;
        tel.error_msg = "KVB3 RECR_B/RECR_R layer mismatch";
        delete brick;
        return nullptr;
    }
    if (!brick->recr_layer_ids.empty() && !recr_a_layer_ids.empty() && brick->recr_layer_ids != recr_a_layer_ids) {
        tel.status = kvlink::KVB3_STATUS_CORRUPT;
        tel.error_msg = "KVB3 RECR_B/RECR_A layer mismatch";
        delete brick;
        return nullptr;
    }

    brick->state_stripped = brick->recr_b.empty();
    return brick;
}

bool llama_kv_brick_save_kvb3(
        const struct llama_kv_brick      * brick,
        const char                       * path,
        const struct llama_kv_brick_kvb3_save_params * params,
        uint64_t                         * out_bytes) {
    if (!brick || !path) return false;
    const bool strip_state   = params ? params->strip_state : false;
    const bool bf16_affine_a = params ? params->bf16_affine_a : false;
    const bool idx_k_first   = params ? params->idx_k_first : true;
    const bool include_recr  = !strip_state && !brick->state_stripped && !brick->recr_b.empty();

    std::vector<kvlink::Kvb3SectionInput> secs;
    secs.reserve(1 + brick->attn_layer_ids.size() * 3 + brick->recr_layer_ids.size() * 3 + brick->ple_layer_ids.size());

    // 1. TOKENS
    {
        kvlink::Kvb3SectionInput s{};
        s.kind       = kvlink::KVB3_SEC_TOKENS;
        s.layer      = 0xFFFFu;
        s.dtype      = 0;
        s.row_bytes  = sizeof(llama_token);
        s.row_tokens = 1;
        s.rows       = brick->tokens.size();
        s.data       = reinterpret_cast<const uint8_t *>(brick->tokens.data());
        s.bytes      = brick->tokens.size() * sizeof(llama_token);
        secs.push_back(s);
    }

    // 2. ATTN_K & ATTN_V
    for (size_t m = 0; m < brick->attn_layer_ids.size(); ++m) {
        kvlink::Kvb3SectionInput sk{};
        sk.kind       = kvlink::KVB3_SEC_ATTN_K;
        sk.layer      = (uint16_t) brick->attn_layer_ids[m];
        sk.dtype      = (uint16_t) brick->attn_k_type[m];
        sk.row_bytes  = (uint32_t) brick->attn_k_row_bytes[m];
        sk.row_tokens = 1;
        sk.rows       = brick->n_tokens;
        sk.data       = brick->attn_k[m].data();
        sk.bytes      = brick->attn_k[m].size();
        secs.push_back(sk);

        kvlink::Kvb3SectionInput sv{};
        sv.kind       = kvlink::KVB3_SEC_ATTN_V;
        sv.layer      = (uint16_t) brick->attn_layer_ids[m];
        sv.dtype      = (uint16_t) brick->attn_v_type[m];
        sv.row_bytes  = (uint32_t) brick->attn_v_row_bytes[m];
        sv.row_tokens = 1;
        sv.rows       = brick->n_tokens;
        sv.data       = brick->attn_v[m].data();
        sv.bytes      = brick->attn_v[m].size();
        secs.push_back(sv);
    }

    // 3. IDX_K
    for (size_t m = 0; m < brick->idx_layer_ids.size(); ++m) {
        kvlink::Kvb3SectionInput si{};
        si.kind       = kvlink::KVB3_SEC_IDX_K;
        si.layer      = (uint16_t) brick->idx_layer_ids[m];
        si.dtype      = (uint16_t) brick->idx_k_type[m];
        si.row_bytes  = (uint32_t) brick->idx_k_row_bytes[m];
        si.row_tokens = 1;
        si.rows       = brick->n_tokens;
        si.data       = brick->idx_k[m].data();
        si.bytes      = brick->idx_k[m].size();
        secs.push_back(si);
    }

    // Optional BF16 scratch storage for RECR_A
    std::vector<std::vector<uint16_t>> bf16_a_bufs;
    if (include_recr) {
        if (brick->has_affine_a && bf16_affine_a) {
            bf16_a_bufs.resize(brick->recr_a.size());
            for (size_t m = 0; m < brick->recr_a.size(); ++m) {
                bf16_a_bufs[m].resize(brick->recr_a[m].size());
                for (size_t i = 0; i < brick->recr_a[m].size(); ++i) {
                    bf16_a_bufs[m][i] = f32_to_bf16(brick->recr_a[m][i]);
                }
            }
        }
        for (size_t m = 0; m < brick->recr_layer_ids.size(); ++m) {
            const uint16_t il = (uint16_t) brick->recr_layer_ids[m];
            if (m < brick->recr_b.size() && !brick->recr_b[m].empty()) {
                kvlink::Kvb3SectionInput sb{};
                sb.kind       = kvlink::KVB3_SEC_RECR_B;
                sb.layer      = il;
                sb.dtype      = 0; // F32
                sb.row_bytes  = (uint32_t) (brick->recr_b[m].size() * sizeof(float));
                sb.row_tokens = brick->n_tokens;
                sb.rows       = 1;
                sb.data       = reinterpret_cast<const uint8_t *>(brick->recr_b[m].data());
                sb.bytes      = brick->recr_b[m].size() * sizeof(float);
                std::memcpy(sb.reserved + 0, &brick->s_dim, 4);
                std::memcpy(sb.reserved + 4, &brick->h_v, 4);
                std::memcpy(sb.reserved + 8, &brick->h_k, 4);
                secs.push_back(sb);
            }
            if (m < brick->recr_r.size() && !brick->recr_r[m].empty()) {
                kvlink::Kvb3SectionInput sr{};
                sr.kind       = kvlink::KVB3_SEC_RECR_R;
                sr.layer      = il;
                sr.dtype      = 0;
                sr.row_bytes  = (uint32_t) brick->recr_r[m].size();
                sr.row_tokens = brick->n_tokens;
                sr.rows       = 1;
                sr.data       = brick->recr_r[m].data();
                sr.bytes      = brick->recr_r[m].size();
                secs.push_back(sr);
            }
            if (brick->has_affine_a && m < brick->recr_a.size() && !brick->recr_a[m].empty()) {
                kvlink::Kvb3SectionInput sa{};
                sa.kind       = kvlink::KVB3_SEC_RECR_A;
                sa.layer      = il;
                sa.row_tokens = brick->n_tokens;
                sa.rows       = 1;
                if (bf16_affine_a) {
                    sa.dtype     = 30; // GGML_TYPE_BF16
                    sa.row_bytes = (uint32_t) (bf16_a_bufs[m].size() * sizeof(uint16_t));
                    sa.data      = reinterpret_cast<const uint8_t *>(bf16_a_bufs[m].data());
                    sa.bytes     = bf16_a_bufs[m].size() * sizeof(uint16_t);
                } else {
                    sa.dtype     = 0; // F32
                    sa.row_bytes = (uint32_t) (brick->recr_a[m].size() * sizeof(float));
                    sa.data      = reinterpret_cast<const uint8_t *>(brick->recr_a[m].data());
                    sa.bytes     = brick->recr_a[m].size() * sizeof(float);
                }
                secs.push_back(sa);
            }
        }
        for (size_t m = 0; m < brick->ple_layer_ids.size(); ++m) {
            if (!brick->ple_p[m].empty()) {
                kvlink::Kvb3SectionInput sp{};
                sp.kind       = kvlink::KVB3_SEC_PLE_P;
                sp.layer      = (uint16_t) brick->ple_layer_ids[m];
                sp.dtype      = 0;
                sp.row_bytes  = (uint32_t) brick->ple_p[m].size();
                sp.row_tokens = brick->n_tokens;
                sp.rows       = 1;
                sp.data       = brick->ple_p[m].data();
                sp.bytes      = brick->ple_p[m].size();
                secs.push_back(sp);
            }
        }
    }

    kvlink::Kvb3WriteMeta meta{};
    meta.encoding_id     = params && params->encoding_id ? params->encoding_id : brick->encoding_id;
    meta.n_tokens        = brick->n_tokens;
    meta.align_tokens    = params && params->align_tokens ? params->align_tokens : 4u;
    meta.orig_pos_offset = brick->orig_pos_offset;
    meta.flags           = params ? params->flags : 0u;
    meta.idx_k_first     = idx_k_first;
    std::memcpy(meta.model_arch_id, (params && !kvlink::is_all_zero16(params->model_arch_id)) ? params->model_arch_id : brick->model_arch_id, 16);
    std::memcpy(meta.primer_hash,   (params && !kvlink::is_all_zero16(params->primer_hash))   ? params->primer_hash   : brick->primer_hash,   16);
    std::memcpy(meta.params_hash,   (params && !kvlink::is_all_zero16(params->params_hash))   ? params->params_hash   : brick->params_hash,   16);
    std::memcpy(meta.content_hash,  (params && !kvlink::is_all_zero16(params->content_hash))  ? params->content_hash  : brick->content_hash,  16);

    std::string err;
    if (!kvlink::write_kvb3_atomic(path, std::move(secs), meta, out_bytes, &err)) {
        LLAMA_LOG_ERROR("%s: failed to save KVB3 '%s': %s\n", __func__, path, err.c_str());
        return false;
    }
    return true;
}

struct llama_kv_brick * llama_kv_brick_load_kvb3_ex(
        const char                                   * path,
        const struct llama_kv_brick_kvb3_load_params * params,
        struct llama_kv_brick_kvb3_load_stats        * out_stats) {
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (!path) {
        if (out_stats) out_stats->status = kvlink::KVB3_STATUS_IO_ERROR;
        return nullptr;
    }

    auto & slab = global_kvb_slab();
    std::lock_guard<std::mutex> lock(slab.mu);
    uint8_t * buf = nullptr;
    size_t fsize = 0;
    std::string io_mode;
    const auto t_read0 = steady_clock::now();
    const bool allow_direct = params ? params->allow_o_direct : true;
    if (!kvlink::read_file_into_slab_fast(path, slab, buf, fsize, io_mode, allow_direct, 4) || fsize < 8) {
        if (out_stats) out_stats->status = kvlink::KVB3_STATUS_IO_ERROR;
        return nullptr;
    }
    const double read_ms = ms_since(t_read0);

    kvlink::Kvb3IdentityCheck id_check{};
    if (params) {
        id_check.require_identity = params->require_identity;
        id_check.encoding_id      = params->expected_encoding_id;
        id_check.check_model_arch = params->check_model_arch;
        id_check.check_primer     = params->check_primer;
        id_check.check_params     = params->check_params;
        std::memcpy(id_check.model_arch_id, params->expected_model_arch_id, 16);
        std::memcpy(id_check.primer_hash,   params->expected_primer_hash,   16);
        std::memcpy(id_check.params_hash,   params->expected_params_hash,   16);
    }

    kvlink::Kvb3LoadTelemetry tel{};
    tel.io_mode = io_mode;
    tel.read_ms = read_ms;

    llama_kv_brick * brick = parse_kvb3_buffer_ex(buf, fsize, id_check, tel);
    if (out_stats) {
        out_stats->status           = (int32_t) tel.status;
        out_stats->used_o_direct    = (io_mode == "o_direct");
        out_stats->header_crc_ok    = tel.header_crc_ok;
        out_stats->payload_hash_ok  = tel.payload_hash_ok;
        out_stats->identity_ok      = tel.identity_ok;
        out_stats->idx_k_contiguous = tel.idx_k_contiguous;
        out_stats->state_stripped   = brick ? brick->state_stripped : false;
        out_stats->file_bytes       = tel.file_bytes;
        out_stats->idx_k_offset     = tel.idx_k_offset;
        out_stats->idx_k_bytes      = tel.idx_k_bytes;
        out_stats->idx_k_layers     = tel.idx_k_layers;
        out_stats->read_ms          = read_ms;
        out_stats->verify_ms        = tel.verify_ms;
        out_stats->encoding_id      = tel.encoding_id;
        out_stats->orig_pos_offset  = tel.orig_pos_offset;
    }
    return brick;
}

uint64_t llama_kv_brick_strip_recr_state(struct llama_kv_brick * brick) {
    if (!brick) return 0;
    uint64_t freed = 0;
    for (auto & v : brick->recr_b) { freed += v.size() * sizeof(float); std::vector<float>().swap(v); }
    for (auto & v : brick->recr_a) { freed += v.size() * sizeof(float); std::vector<float>().swap(v); }
    for (auto & v : brick->recr_r) { freed += v.size(); std::vector<uint8_t>().swap(v); }
    for (auto & v : brick->ple_p)  { freed += v.size(); std::vector<uint8_t>().swap(v); }
    brick->recr_b.clear();
    brick->recr_a.clear();
    brick->recr_r.clear();
    brick->ple_p.clear();
    brick->has_affine_a   = false;
    brick->state_stripped = true;
    return freed;
}

bool llama_kv_brick_get_meta(
        const struct llama_kv_brick * brick,
        struct llama_kv_brick_meta  * out_meta) {
    if (!brick || !out_meta) return false;
    std::memset(out_meta, 0, sizeof(*out_meta));
    uint64_t kv_b = 0, idx_b = 0, recr_b = 0;
    for (const auto & v : brick->attn_k) kv_b += v.size();
    for (const auto & v : brick->attn_v) kv_b += v.size();
    for (const auto & v : brick->idx_k)  idx_b += v.size();
    for (const auto & v : brick->recr_b) recr_b += v.size() * sizeof(float);
    for (const auto & v : brick->recr_a) recr_b += v.size() * sizeof(float);
    for (const auto & v : brick->recr_r) recr_b += v.size();
    for (const auto & v : brick->ple_p)  recr_b += v.size();

    out_meta->n_tokens        = brick->n_tokens;
    out_meta->orig_pos_offset = brick->orig_pos_offset;
    out_meta->n_attn_layers   = (uint32_t) brick->attn_layer_ids.size();
    out_meta->n_idx_layers    = (uint32_t) brick->idx_layer_ids.size();
    out_meta->n_recr_layers   = (uint32_t) brick->recr_layer_ids.size();
    out_meta->encoding_id     = brick->encoding_id;
    out_meta->state_stripped  = brick->state_stripped;
    out_meta->has_affine_a    = brick->has_affine_a;
    out_meta->kv_bytes        = kv_b;
    out_meta->idx_bytes       = idx_b;
    out_meta->recr_bytes      = recr_b;
    out_meta->total_ram_bytes = kv_b + idx_b + recr_b + brick->tokens.size() * sizeof(llama_token);
    std::memcpy(out_meta->model_arch_id, brick->model_arch_id, 16);
    std::memcpy(out_meta->primer_hash,   brick->primer_hash,   16);
    std::memcpy(out_meta->params_hash,   brick->params_hash,   16);
    return true;
}

struct llama_kv_brick * llama_kv_brick_load(
        const char * path,
        double     * out_load_ms) {
    const auto t0 = steady_clock::now();
    if (!path) return nullptr;

    auto & slab = global_kvb_slab();
    std::lock_guard<std::mutex> lock(slab.mu);
    uint8_t * buf = nullptr;
    size_t fsize = 0;
    std::string io_mode;
    if (!kvlink::read_file_into_slab_fast(path, slab, buf, fsize, io_mode, true, 4) || fsize < 8) {
        return nullptr;
    }

    // Magic dispatch: KVB3 ("KVB3\0\0\0\0") vs legacy KVB1 (0x4B564231)
    if (std::memcmp(buf, "KVB3\0\0\0\0", 8) == 0) {
        kvlink::Kvb3IdentityCheck no_check{};
        kvlink::Kvb3LoadTelemetry tel{};
        llama_kv_brick * brick = parse_kvb3_buffer_ex(buf, fsize, no_check, tel);
        if (brick && out_load_ms) {
            *out_load_ms = ms_since(t0);
        }
        return brick;
    }

    mem_reader mr{buf, fsize, 0};
    uint32_t magic = 0, ver = 0;
    if (!mr.pod(magic) || !mr.pod(ver) || magic != KV_BRICK_MAGIC || ver != KV_BRICK_VERSION) {
        return nullptr;
    }

    auto * brick = new llama_kv_brick();
    uint8_t flags = 0;
    bool ok = true;
    ok = ok && mr.pod(brick->n_tokens);
    ok = ok && mr.pod(brick->s_dim);
    ok = ok && mr.pod(brick->h_v);
    ok = ok && mr.pod(brick->h_k);
    ok = ok && mr.pod(flags);
    brick->has_affine_a    = (flags & 1u) != 0;
    const bool bf16_a      = (flags & 2u) != 0;
    const bool skip_recr_b = (flags & 4u) != 0;
    brick->state_stripped  = skip_recr_b;

    ok = ok && mr.vec(brick->tokens);

    ok = ok && mr.vec(brick->attn_layer_ids);
    ok = ok && mr.vec(brick->attn_k_type);
    ok = ok && mr.vec(brick->attn_v_type);
    ok = ok && mr.vec(brick->attn_k_row_bytes);
    ok = ok && mr.vec(brick->attn_v_row_bytes);

    brick->attn_k.resize(brick->attn_layer_ids.size());
    brick->attn_v.resize(brick->attn_layer_ids.size());
    for (auto & v : brick->attn_k) ok = ok && mr.vec(v);
    for (auto & v : brick->attn_v) ok = ok && mr.vec(v);

    ok = ok && mr.vec(brick->idx_layer_ids);
    ok = ok && mr.vec(brick->idx_k_type);
    ok = ok && mr.vec(brick->idx_k_row_bytes);
    brick->idx_k.resize(brick->idx_layer_ids.size());
    for (auto & v : brick->idx_k) ok = ok && mr.vec(v);

    ok = ok && mr.vec(brick->recr_layer_ids);
    if (!skip_recr_b) {
        brick->recr_b.resize(brick->recr_layer_ids.size());
        for (auto & v : brick->recr_b) ok = ok && mr.vec(v);
    }
    brick->recr_r.resize(brick->recr_layer_ids.size());
    for (auto & v : brick->recr_r) ok = ok && mr.vec(v);

    if (brick->has_affine_a) {
        brick->recr_a.resize(brick->recr_layer_ids.size());
        if (bf16_a) {
            std::vector<uint16_t> tmp;
            for (auto & v : brick->recr_a) {
                ok = ok && mr.vec(tmp);
                v.resize(tmp.size());
                for (size_t i = 0; i < tmp.size(); ++i) {
                    v[i] = bf16_to_f32(tmp[i]);
                }
            }
        } else {
            for (auto & v : brick->recr_a) ok = ok && mr.vec(v);
        }
    }

    ok = ok && mr.vec(brick->ple_layer_ids);
    brick->ple_p.resize(brick->ple_layer_ids.size());
    for (auto & v : brick->ple_p) ok = ok && mr.vec(v);

    if (!ok) {
        delete brick;
        return nullptr;
    }
    if (out_load_ms) {
        *out_load_ms = ms_since(t0);
    }
    return brick;
}

bool llama_kv_bricks_compose(
        struct llama_context                * ctx,
        const struct llama_kv_brick * const * bricks,
        size_t                                n_bricks,
        enum llama_kv_brick_compose_mode      mode,
        struct llama_kv_brick_compose_stats * out_stats) {
    return llama_kv_brick_ops::compose(ctx, bricks, n_bricks, mode, out_stats);
}

bool llama_kv_bricks_get_recr_state(
        struct llama_context * ctx,
        int32_t                recr_layer_idx,
        float                * out_buf,
        size_t               * out_floats) {
    return llama_kv_brick_ops::get_recr_state(ctx, recr_layer_idx, out_buf, out_floats);
}

struct llama_kv_brick * llama_kv_brick_extract_after_prefix(
        struct llama_context * ctx,
        const llama_token    * prefix_tokens,
        int32_t                n_prefix,
        const llama_token    * body_tokens,
        int32_t                n_body,
        struct llama_kv_brick_extract_stats * out_stats) {
    return llama_kv_brick_ops::extract_after_prefix(ctx, prefix_tokens, n_prefix, body_tokens, n_body, out_stats);
}

struct llama_kv_brick * llama_kv_brick_snapshot_live_range(
        struct llama_context * ctx,
        uint32_t               start_cell,
        const llama_token    * body_tokens,
        int32_t                n_body,
        struct llama_kv_brick_extract_stats * out_stats) {
    return llama_kv_brick_ops::snapshot_live_range_impl(ctx, start_cell, body_tokens, n_body, 0.0, out_stats);
}

bool llama_kv_bricks_compose_with_state(
        struct llama_context                * ctx,
        const struct llama_kv_brick * const * bricks,
        size_t                                n_bricks,
        enum llama_kv_brick_compose_mode      mode,
        const struct llama_kv_brick         * state_override,
        struct llama_kv_brick_compose_stats * out_stats) {
    return llama_kv_brick_ops::compose_with_state(ctx, bricks, n_bricks, mode, state_override, out_stats);
}

bool llama_kv_bricks_compose_ex(
        struct llama_context                * ctx,
        const struct llama_kv_brick * const * bricks,
        size_t                                n_bricks,
        enum llama_kv_brick_compose_mode      mode,
        const struct llama_kv_brick         * state_override,
        float                                 decay_gamma,
        struct llama_kv_brick_compose_stats * out_stats) {
    return llama_kv_brick_ops::compose_ex(ctx, bricks, n_bricks, mode, state_override, decay_gamma, out_stats);
}

bool llama_kv_bricks_overwrite_span(
        struct llama_context                * ctx,
        uint32_t                              start_cell,
        const struct llama_kv_brick         * new_brick,
        struct llama_kv_brick_compose_stats * out_stats) {
    return llama_kv_brick_ops::overwrite_span(ctx, start_cell, new_brick, out_stats);
}

void llama_kv_bricks_idx_trace_begin(
        struct llama_context * ctx,
        const uint32_t       * brick_ends,
        size_t                 n_bricks) {
    llama_kv_brick_ops::idx_trace_begin(ctx, brick_ends, n_bricks);
}

size_t llama_kv_bricks_idx_trace_end(
        struct llama_context * ctx,
        uint64_t             * out_brick_hits,
        size_t                 max_bricks) {
    return llama_kv_brick_ops::idx_trace_end(ctx, out_brick_hits, max_bricks);
}

struct llama_kv_brick * llama_kv_bricks_snapshot_recr_only(struct llama_context * ctx) {
    return llama_kv_brick_ops::snapshot_recr_only(ctx);
}

bool llama_kv_bricks_begin_inplace_redecode(
        struct llama_context        * ctx,
        uint32_t                      start_cell,
        uint32_t                      n_len,
        const struct llama_kv_brick * prev_state) {
    return llama_kv_brick_ops::begin_inplace_redecode(ctx, start_cell, n_len, prev_state);
}

bool llama_kv_bricks_end_inplace_redecode(
        struct llama_context        * ctx,
        uint32_t                      total_tokens,
        uint32_t                      stale_from_pos,
        const struct llama_kv_brick * query_state_or_null) {
    return llama_kv_brick_ops::end_inplace_redecode(ctx, total_tokens, stale_from_pos, query_state_or_null);
}

bool llama_kv_bricks_set_heads(struct llama_context * ctx, uint32_t cell) {
    return llama_kv_brick_ops::set_heads(ctx, cell);
}

bool llama_kv_bricks_recr_rel_diff(
        const struct llama_kv_brick * a,
        const struct llama_kv_brick * b,
        double                      * out_mean_rel,
        double                      * out_max_rel) {
    return llama_kv_brick_ops::recr_rel_diff(a, b, out_mean_rel, out_max_rel);
}

uint64_t llama_kv_bricks_kv_span_hash(
        struct llama_context * ctx,
        uint32_t               start_cell,
        uint32_t               n_len) {
    return llama_kv_brick_ops::kv_span_hash(ctx, start_cell, n_len);
}

// =============================================================================
// Plato's Key KV Representation Transport Helpers
// =============================================================================
namespace {

static void dequant_row_to_f32(const uint8_t * src, ggml_type t, int64_t n_elems, float * dst) {
    if (t == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n_elems * sizeof(float));
        return;
    }
    const auto * tr = ggml_get_type_traits(t);
    GGML_ASSERT(tr && tr->to_float);
    tr->to_float(src, dst, n_elems);
}

static void quant_row_from_f32(const float * src, ggml_type t, int64_t n_elems, uint8_t * dst) {
    if (t == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n_elems * sizeof(float));
        return;
    }
    const auto * tr = ggml_get_type_traits(t);
    GGML_ASSERT(tr && tr->from_float_ref);
    tr->from_float_ref(src, dst, n_elems);
}

static void apply_affine_blend(
        float * x,
        int32_t D,
        const float * mx,
        const float * my,
        const float * M, // [D, D] row-major: y[j] = sum_i (x[i] - mx[i]) * M[i*D + j] + my[j]
        float alpha,
        std::vector<float> & tmp_c,
        std::vector<float> & tmp_y) {
    if (alpha <= 0.0f) return;
    for (int32_t i = 0; i < D; ++i) tmp_c[i] = x[i] - mx[i];
    for (int32_t j = 0; j < D; ++j) tmp_y[j] = my[j];
    for (int32_t i = 0; i < D; ++i) {
        const float ci = tmp_c[i];
        const float * row = M + (size_t) i * (size_t) D;
        for (int32_t j = 0; j < D; ++j) {
            tmp_y[j] += ci * row[j];
        }
    }
    const float keep = 1.0f - alpha;
    for (int32_t j = 0; j < D; ++j) {
        x[j] = keep * x[j] + alpha * tmp_y[j];
    }
}

} // namespace

struct llama_kv_brick * llama_kv_brick_clone(const struct llama_kv_brick * brick) {
    if (!brick) return nullptr;
    return new llama_kv_brick(*brick);
}

bool llama_kv_brick_export_qsa_f32(
        const struct llama_kv_brick * brick,
        uint32_t                      start_tok,
        uint32_t                      n_tok,
        const char                  * out_bin_path) {
    if (!brick || !out_bin_path) return false;
    if (n_tok == 0) n_tok = brick->n_tokens - start_tok;
    if (start_tok + n_tok > brick->n_tokens) return false;

    const uint32_t n_layers = (uint32_t) brick->attn_layer_ids.size();
    if (n_layers == 0 || brick->idx_layer_ids.size() != n_layers) return false;

    const uint32_t idx_raw_dim = 128;
    const uint32_t kv_n_head   = 2;
    const uint32_t kv_head_dim = 256;
    const uint32_t kv_total    = kv_n_head * kv_head_dim; // 512

    std::ofstream f(out_bin_path, std::ios::binary);
    if (!f) return false;

    const uint32_t hdr[6] = { 0x51534131u, n_layers, n_tok, idx_raw_dim, kv_n_head, kv_head_dim };
    f.write((const char *) hdr, sizeof(hdr));

    std::vector<float> buf_idx(2 * idx_raw_dim);
    std::vector<float> buf_kv(kv_total);

    // 1. idx_raw: [n_layers, n_tok, 128]
    for (uint32_t m = 0; m < n_layers; ++m) {
        const ggml_type t = (ggml_type) brick->idx_k_type[m];
        const uint64_t row_b = brick->idx_k_row_bytes[m];
        for (uint32_t i = 0; i < n_tok; ++i) {
            const uint8_t * src = brick->idx_k[m].data() + (size_t) (start_tok + i) * row_b;
            dequant_row_to_f32(src, t, 2 * idx_raw_dim, buf_idx.data());
            f.write((const char *) buf_idx.data(), idx_raw_dim * sizeof(float));
        }
    }
    // 2. attn_k: [n_layers, n_tok, 512]
    for (uint32_t m = 0; m < n_layers; ++m) {
        const ggml_type t = (ggml_type) brick->attn_k_type[m];
        const uint64_t row_b = brick->attn_k_row_bytes[m];
        for (uint32_t i = 0; i < n_tok; ++i) {
            const uint8_t * src = brick->attn_k[m].data() + (size_t) (start_tok + i) * row_b;
            dequant_row_to_f32(src, t, kv_total, buf_kv.data());
            f.write((const char *) buf_kv.data(), kv_total * sizeof(float));
        }
    }
    // 3. attn_v: [n_layers, n_tok, 512]
    for (uint32_t m = 0; m < n_layers; ++m) {
        const ggml_type t = (ggml_type) brick->attn_v_type[m];
        const uint64_t row_b = brick->attn_v_row_bytes[m];
        for (uint32_t i = 0; i < n_tok; ++i) {
            const uint8_t * src = brick->attn_v[m].data() + (size_t) (start_tok + i) * row_b;
            dequant_row_to_f32(src, t, kv_total, buf_kv.data());
            f.write((const char *) buf_kv.data(), kv_total * sizeof(float));
        }
    }
    return f.good();
}

bool llama_kv_brick_apply_plato_map(
        struct llama_kv_brick * brick,
        const char            * map_bin_path,
        float                   alpha_idx,
        float                   alpha_knope,
        float                   alpha_v) {
    if (!brick || !map_bin_path) return false;
    std::ifstream f(map_bin_path, std::ios::binary);
    if (!f) return false;

    uint32_t hdr[6] = {};
    f.read((char *) hdr, sizeof(hdr));
    if (!f || hdr[0] != 0x504C4154u) return false;

    const uint32_t n_layers  = hdr[1];
    const uint32_t idx_dim   = hdr[2]; // 128
    const uint32_t knope_dim = hdr[3]; // 192
    const uint32_t v_dim     = hdr[4]; // 256
    const uint32_t kv_n_head = hdr[5]; // 2
    const uint32_t rope_dim  = v_dim - knope_dim; // 64

    if (n_layers != brick->attn_layer_ids.size() || n_layers != brick->idx_layer_ids.size()) return false;

    const uint32_t N = brick->n_tokens;
    std::vector<float> mx_idx(idx_dim), my_idx(idx_dim), M_idx((size_t) idx_dim * idx_dim);
    std::vector<float> mx_k(knope_dim), my_k(knope_dim), M_k((size_t) knope_dim * knope_dim);
    std::vector<float> mx_v(v_dim),     my_v(v_dim),     M_v((size_t) v_dim * v_dim);
    std::vector<float> tmp_c(v_dim), tmp_y(v_dim);
    std::vector<float> buf_idx(2 * idx_dim);
    std::vector<float> buf_kv(kv_n_head * v_dim);

    for (uint32_t m = 0; m < n_layers; ++m) {
        // 1. Indexer raw key [0..127]
        f.read((char *) mx_idx.data(), idx_dim * sizeof(float));
        f.read((char *) my_idx.data(), idx_dim * sizeof(float));
        f.read((char *) M_idx.data(),  M_idx.size() * sizeof(float));
        if (alpha_idx > 0.0f) {
            const ggml_type t = (ggml_type) brick->idx_k_type[m];
            const uint64_t row_b = brick->idx_k_row_bytes[m];
            for (uint32_t i = 0; i < N; ++i) {
                uint8_t * ptr = brick->idx_k[m].data() + (size_t) i * row_b;
                dequant_row_to_f32(ptr, t, 2 * idx_dim, buf_idx.data());
                apply_affine_blend(buf_idx.data(), (int32_t) idx_dim, mx_idx.data(), my_idx.data(), M_idx.data(), alpha_idx, tmp_c, tmp_y);
                quant_row_from_f32(buf_idx.data(), t, 2 * idx_dim, ptr);
            }
        }

        // 2. K_nope per head (dims [64..255], NEVER touching RoPE dims [0..63]!)
        std::vector<std::vector<float>> kmx(kv_n_head, std::vector<float>(knope_dim));
        std::vector<std::vector<float>> kmy(kv_n_head, std::vector<float>(knope_dim));
        std::vector<std::vector<float>> kM(kv_n_head,  std::vector<float>((size_t) knope_dim * knope_dim));
        for (uint32_t h = 0; h < kv_n_head; ++h) {
            f.read((char *) kmx[h].data(), knope_dim * sizeof(float));
            f.read((char *) kmy[h].data(), knope_dim * sizeof(float));
            f.read((char *) kM[h].data(),  kM[h].size() * sizeof(float));
        }
        if (alpha_knope > 0.0f) {
            const ggml_type t = (ggml_type) brick->attn_k_type[m];
            const uint64_t row_b = brick->attn_k_row_bytes[m];
            for (uint32_t i = 0; i < N; ++i) {
                uint8_t * ptr = brick->attn_k[m].data() + (size_t) i * row_b;
                dequant_row_to_f32(ptr, t, kv_n_head * v_dim, buf_kv.data());
                for (uint32_t h = 0; h < kv_n_head; ++h) {
                    apply_affine_blend(buf_kv.data() + h * v_dim + rope_dim, (int32_t) knope_dim,
                            kmx[h].data(), kmy[h].data(), kM[h].data(), alpha_knope, tmp_c, tmp_y);
                }
                quant_row_from_f32(buf_kv.data(), t, kv_n_head * v_dim, ptr);
            }
        }

        // 3. V per head (dims [0..255])
        std::vector<std::vector<float>> vmx(kv_n_head, std::vector<float>(v_dim));
        std::vector<std::vector<float>> vmy(kv_n_head, std::vector<float>(v_dim));
        std::vector<std::vector<float>> vM(kv_n_head,  std::vector<float>((size_t) v_dim * v_dim));
        for (uint32_t h = 0; h < kv_n_head; ++h) {
            f.read((char *) vmx[h].data(), v_dim * sizeof(float));
            f.read((char *) vmy[h].data(), v_dim * sizeof(float));
            f.read((char *) vM[h].data(),  vM[h].size() * sizeof(float));
        }
        if (alpha_v > 0.0f) {
            const ggml_type t = (ggml_type) brick->attn_v_type[m];
            const uint64_t row_b = brick->attn_v_row_bytes[m];
            for (uint32_t i = 0; i < N; ++i) {
                uint8_t * ptr = brick->attn_v[m].data() + (size_t) i * row_b;
                dequant_row_to_f32(ptr, t, kv_n_head * v_dim, buf_kv.data());
                for (uint32_t h = 0; h < kv_n_head; ++h) {
                    apply_affine_blend(buf_kv.data() + h * v_dim, (int32_t) v_dim,
                            vmx[h].data(), vmy[h].data(), vM[h].data(), alpha_v, tmp_c, tmp_y);
                }
                quant_row_from_f32(buf_kv.data(), t, kv_n_head * v_dim, ptr);
            }
        }
    }
    return f.good();
}
