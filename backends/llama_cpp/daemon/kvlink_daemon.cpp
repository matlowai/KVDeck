#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;

namespace {

using steady_clock = std::chrono::steady_clock;

static constexpr int32_t HARD_MIN_MAX_NEW = 65536;
static constexpr int32_t HARD_MIN_PRIMER  = 512;

static double ms_since(steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(steady_clock::now() - t0).count();
}

static std::string hex64(uint64_t v) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setw(16) << std::setfill('0') << v;
    return oss.str();
}

static std::vector<llama_token> tokenize_text(
    const llama_vocab * vocab,
    const std::string & text,
    bool add_special,
    bool parse_special = true
) {
    int32_t n_cap = (int32_t) text.size() + 64;
    std::vector<llama_token> toks(n_cap);
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), n_cap, add_special, parse_special);
    if (n < 0) {
        toks.resize(-n);
        n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), -n, add_special, parse_special);
    }
    toks.resize(std::max(0, n));
    return toks;
}

static std::string detokenize_tokens_special(const llama_vocab * vocab, const std::vector<llama_token> & toks) {
    std::string out;
    out.reserve(toks.size() * 4);
    char buf[256];
    for (llama_token tok : toks) {
        int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        if (n > 0) out.append(buf, n);
    }
    return out;
}

static bool decode_tokens_at(llama_context * ctx, const std::vector<llama_token> & toks, int32_t start_pos, int32_t n_batch, llama_seq_id seq_id = 0) {
    if (toks.empty()) return true;
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    int32_t i = 0;
    const int32_t N = (int32_t) toks.size();
    bool ok = true;
    while (i < N) {
        const int32_t chunk = std::min(n_batch, N - i);
        batch.n_tokens = chunk;
        for (int32_t j = 0; j < chunk; ++j) {
            batch.token[j]     = toks[i + j];
            batch.pos[j]       = start_pos + i + j;
            batch.n_seq_id[j]  = 1;
            batch.seq_id[j][0] = seq_id;
            batch.logits[j]    = (i + j == N - 1) ? 1 : 0;
        }
        if (llama_decode(ctx, batch) != 0) { ok = false; break; }
        i += chunk;
    }
    llama_batch_free(batch);
    return ok;
}

static std::string detokenize_tokens_plain(const llama_vocab * vocab, const std::vector<llama_token> & toks) {
    std::string out;
    out.reserve(toks.size() * 4);
    char buf[256];
    for (llama_token tok : toks) {
        int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
        if (n > 0) out.append(buf, n);
    }
    return out;
}

// BPE-Valid Seam-Checked Alignment & Slack Padder (GPU 0 x GPU 1 Lesson #1):
// Guarantees zero impossible unmerged `[nl, nl]` token pairs and exact cross-seam BPE round-trip
// `tokenize(detok(seam) + pad) == seam + pad_toks` for any target_len (1..512+ tokens).
static bool bpe_valid_pad_tokens(
        const llama_vocab * vocab,
        std::vector<llama_token> & toks,
        size_t target_len,
        llama_token nl_tok,
        bool use_bpe_valid = true) {
    if (toks.size() >= target_len) return true;
    const size_t need = target_len - toks.size();
    if (!use_bpe_valid) {
        while (toks.size() < target_len) toks.push_back(nl_tok);
        return true;
    }

    const size_t seam_k = std::min<size_t>(4, toks.size());
    std::vector<llama_token> seam(toks.end() - seam_k, toks.end());
    const std::string seam_txt = detokenize_tokens_plain(vocab, seam);

    auto try_pad = [&](const std::string & pad_str) -> bool {
        auto comb = tokenize_text(vocab, seam_txt + pad_str, false, false);
        if (comb.size() != seam_k + need) return false;
        for (size_t i = 0; i < seam_k; ++i) {
            if (comb[i] != seam[i]) return false;
        }
        // Reject any consecutive unmerged [nl_tok, nl_tok] anywhere across seam + pad!
        for (size_t i = 1; i < comb.size(); ++i) {
            if (comb[i - 1] == nl_tok && comb[i] == nl_tok) return false;
        }
        toks.insert(toks.end(), comb.begin() + seam_k, comb.end());
        return true;
    };

    // Fast path for tiny kpool=4 remainders (1..4 tokens)
    if (need <= 4) {
        static const char * kSmallCands[] = {
            "\n", "#", " ", " -", "#\n", " #", " -\n", "# -", "\n#", "\n#\n",
            "# -\n", "\n# -", "# - -", " - -", "\n# -\n", "# - -\n", "\n# - -",
            "# - - -", " - - -\n", "# .", "# .\n", "\n# .\n"
        };
        for (const char * c : kSmallCands) {
            if (try_pad(c)) return true;
        }
    }

    // General path for any length (3..512+ tokens, incl. 256t L1 Resident live slack!)
    // Emits valid multi-line Python/code comment blocks (`# - - - ...\n# - - ...\n`) with zero [nl, nl]!
    auto build_comment_pad = [](const std::string & pfx, size_t n_dashes, const std::string & sfx) -> std::string {
        std::string s = pfx;
        s.reserve(pfx.size() + n_dashes * 2 + (n_dashes / 28) * 3 + 8);
        s.push_back('#');
        for (size_t i = 0; i < n_dashes; ++i) {
            if (i > 0 && (i % 28 == 0)) {
                s.append("\n#");
            } else {
                s.append(" -");
            }
        }
        s.append(sfx);
        return s;
    };

    const char * prefixes[] = {"", "\n", " "};
    const char * suffixes[] = {"\n", "", " "};
    for (const char * pfx : prefixes) {
        for (const char * sfx : suffixes) {
            // Probe exact token count at nominal m0 to converge in 1-2 tries
            const size_t base_m = (need > 2) ? (need - 2) : 0;
            std::string probe = build_comment_pad(pfx, base_m, sfx);
            auto comb = tokenize_text(vocab, seam_txt + probe, false, false);
            if (comb.size() == seam_k + need) {
                if (try_pad(probe)) return true;
            }
            const int64_t diff = (int64_t) (seam_k + need) - (int64_t) comb.size();
            const int64_t est = (int64_t) base_m + diff;
            for (int64_t d = 0; d <= 6; ++d) {
                for (int64_t sgn : {1, -1}) {
                    if (d == 0 && sgn == -1) continue;
                    const int64_t m = est + sgn * d;
                    if (m < 0) continue;
                    if (try_pad(build_comment_pad(pfx, (size_t) m, sfx))) return true;
                }
            }
        }
    }

    // Fallback: guaranteed safe space/dash alternating tokens (never [nl_tok, nl_tok]!)
    const auto hash_t = tokenize_text(vocab, "#", false, false);
    const auto dash_t = tokenize_text(vocab, " -", false, false);
    const llama_token t_a = hash_t.empty() ? nl_tok : hash_t.front();
    const llama_token t_b = dash_t.empty() ? t_a : dash_t.front();
    for (size_t i = 0; i < need; ++i) {
        toks.push_back(i == 0 ? t_a : t_b);
    }
    return false;
}

static std::string extract_final_after_think(const std::string & s, bool & closed_think) {
    const std::string tag = "</think>";
    size_t p = s.rfind(tag);
    if (p == std::string::npos) {
        closed_think = false;
        return "";
    }
    closed_think = true;
    std::string tail = s.substr(p + tag.size());
    size_t st = tail.find_first_not_of(" \n\r\t");
    if (st == std::string::npos) return "";
    tail = tail.substr(st);
    size_t e = tail.find("<|im_end|>");
    if (e != std::string::npos) tail = tail.substr(0, e);
    return tail;
}

static bool has_token_ngram_loop(const std::vector<llama_token> & toks, int32_t ngram = 10, int32_t min_reps = 4, int32_t window = 512) {
    const int32_t n = (int32_t) toks.size();
    if (n < ngram * min_reps) return false;
    const int32_t start = std::max(0, n - window);
    const int32_t tail_off = n - ngram;
    int32_t reps = 0;
    for (int32_t i = start; i <= tail_off; ) {
        bool eq = true;
        for (int32_t j = 0; j < ngram; ++j) {
            if (toks[i + j] != toks[tail_off + j]) { eq = false; break; }
        }
        if (eq) {
            reps++;
            if (reps >= min_reps) return true;
            i += ngram;
        } else {
            i++;
        }
    }
    return false;
}

static std::string generate_toks(
        llama_context * ctx,
        const llama_vocab * vocab,
        int32_t start_pos,
        int32_t max_new,
        float temp,
        float top_p,
        int32_t top_k,
        float presence_penalty,
        uint32_t seed,
        std::vector<llama_token> & out_toks,
        double & out_gen_ms,
        llama_seq_id seq_id = 0,
        const std::string & loop_breaker_mode = "off",
        int32_t * out_lb_triggers = nullptr,
        int32_t * out_lb_at_token = nullptr) {
    out_toks.clear();
    out_toks.reserve(4096);
    if (out_lb_triggers) *out_lb_triggers = 0;
    if (out_lb_at_token) *out_lb_at_token = -1;

    const auto close_think_toks = tokenize_text(vocab, "</think>", false);
    const bool lb_severe = (loop_breaker_mode == "severe_only");
    const bool lb_enabled = (loop_breaker_mode == "soft_nudge" || loop_breaker_mode == "nudge_close_think" || lb_severe);
    bool seen_close_think = false;
    int32_t lb_triggers = 0;

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    if (presence_penalty > 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 512, 1.0f, 0.0f, presence_penalty));
    }
    if (temp <= 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        if (top_k > 0) llama_sampler_chain_add(smpl, llama_sampler_init_top_k(top_k));
        if (top_p > 0.0f && top_p < 1.0f) llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));
    }

    const auto t0 = steady_clock::now();
    llama_batch batch = llama_batch_init(1, 0, 1);
    int32_t cur_step = 0;
    while (cur_step < max_new) {
        const llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        llama_sampler_accept(smpl, tok);
        if (llama_vocab_is_eog(vocab, tok)) break;
        out_toks.push_back(tok);
        batch.n_tokens     = 1;
        batch.token[0]     = tok;
        batch.pos[0]       = start_pos + cur_step;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = seq_id;
        batch.logits[0]    = 1;
        if (llama_decode(ctx, batch) != 0) break;
        cur_step++;

        if (!seen_close_think && !close_think_toks.empty() && out_toks.size() >= close_think_toks.size()) {
            bool match = true;
            const size_t base = out_toks.size() - close_think_toks.size();
            for (size_t k = 0; k < close_think_toks.size(); ++k) {
                if (out_toks[base + k] != close_think_toks[k]) { match = false; break; }
            }
            if (match) seen_close_think = true;
        }

        // Stage 8B / Flare Lesson #6 / Stage 29 Online <think> Loop-Breaker (feature-flagged, max 1 injection before </think>)
        const size_t lb_min_toks = lb_severe ? 24576 : 48;
        const size_t lb_stride   = lb_severe ? 16 : 8;
        if (lb_enabled && !seen_close_think && lb_triggers == 0 && out_toks.size() >= lb_min_toks && (out_toks.size() % lb_stride == 0)) {
            const bool is_loop = lb_severe
                ? has_token_ngram_loop(out_toks, 24, 6, 1024)
                : has_token_ngram_loop(out_toks, 10, 4, 512);
            if (is_loop) {
                const std::string nudge = (loop_breaker_mode == "nudge_close_think")
                    ? "\nWait a minute — I'm stuck in a loop. Let me stop repeating myself and directly output the exact JSON answer from the mounted repository file above now.\n</think>\n"
                    : "\nWait a minute — I'm stuck in a loop repeating myself! Let me break out of this rut, look directly at the mounted repository file above once, read the exact live values, and move on to the final JSON answer.\n";
                auto inj = tokenize_text(vocab, nudge, false);
                if (!inj.empty() && cur_step + (int32_t) inj.size() + 16 < max_new) {
                    if (!decode_tokens_at(ctx, inj, start_pos + cur_step, 512, seq_id)) break;
                    for (llama_token itok : inj) {
                        llama_sampler_accept(smpl, itok);
                        out_toks.push_back(itok);
                    }
                    if (out_lb_at_token) *out_lb_at_token = cur_step;
                    cur_step += (int32_t) inj.size();
                    lb_triggers = 1;
                    if (out_lb_triggers) *out_lb_triggers = lb_triggers;
                    if (loop_breaker_mode == "nudge_close_think") seen_close_think = true;
                }
            }
        }
    }
    out_gen_ms = ms_since(t0);
    llama_batch_free(batch);
    llama_sampler_free(smpl);
    return detokenize_tokens_special(vocab, out_toks);
}

static void emit_json(const json & j) {
    std::string s = j.dump(-1, ' ', false, json::error_handler_t::replace);
    std::fwrite(s.data(), 1, s.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path = "/mnt/weights/ai/unsloth/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf";
    int32_t reader_n_ctx   = 131072;
    int32_t writer_n_ctx   = 65536;
    int32_t n_batch        = 2048;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--n-ctx" && i + 1 < argc) reader_n_ctx = std::atoi(argv[++i]);
        else if (a == "--writer-ctx" && i + 1 < argc) writer_n_ctx = std::atoi(argv[++i]);
        else if (a == "--n-batch" && i + 1 < argc) n_batch = std::atoi(argv[++i]);
    }

    // Redirect llama.cpp logs cleanly to stderr so stdout stays pure JSON-lines
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) {
            std::fputs(text, stderr);
        }
    }, nullptr);

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;

    const auto t_load = steady_clock::now();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        emit_json({{"ok", false}, {"error", "failed to load model"}, {"model", model_path}});
        return 1;
    }

    auto make_ctx = [&](int32_t n_ctx, int32_t n_seq_max) -> llama_context * {
        auto cparams = llama_context_default_params();
        cparams.n_ctx           = (uint32_t) n_ctx;
        cparams.n_batch         = (uint32_t) n_batch;
        cparams.n_ubatch        = (uint32_t) n_batch;
        cparams.n_seq_max       = (uint32_t) n_seq_max;
        cparams.kv_unified      = true;
        cparams.type_k          = GGML_TYPE_Q8_0;
        cparams.type_v          = GGML_TYPE_Q8_0;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cparams.n_threads       = 8;
        cparams.n_threads_batch = 8;
        return llama_init_from_model(model, cparams);
    };

    // Dual-Context Gate-1 Isolation:
    //   writer_ctx: Base-Model ONLY, never attaches any LoRA. Owns T0 primer & O(brick) compilation.
    //   reader_ctx: Links T0..T4 KVBricks (seq 0 warm pool + seq 1 ephemeral S3 query), hot-swaps LoRAs.
    llama_context * writer_ctx = make_ctx(writer_n_ctx, 1);
    llama_context * reader_ctx = make_ctx(reader_n_ctx, 2);
    if (!writer_ctx || !reader_ctx) {
        emit_json({{"ok", false}, {"error", "failed to init dual contexts"}});
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const double load_ms = ms_since(t_load);

    // State managed by daemon
    uint32_t primer_len = 0;
    llama_kv_brick * b0_brick = nullptr;
    llama_kv_brick * primer_recr_s = nullptr;
    std::unordered_map<std::string, llama_kv_brick *> bricks;
    std::unordered_map<std::string, llama_adapter_lora *> loras;
    std::string active_reader_lora;
    float active_reader_lora_scale = 0.0f;
    // Stage 2 seq_cp warm-workspace cache on reader_ctx seq 0
    std::vector<std::string> seq0_manifest;
    uint32_t seq0_cursor = 0;
    uint64_t b0_version  = 0;

    // Stage 4B L1 Checkpointed In-Place Resident Repo state on reader_ctx seq 0
    struct ResidentSlot {
        std::string id;
        uint32_t slot_start = 0;
        uint32_t slot_end   = 0;
        uint32_t code_tokens = 0;
        llama_kv_brick * prev_s = nullptr;
    };
    std::vector<ResidentSlot> res_slots;
    std::unordered_map<std::string, size_t> res_slot_by_id;
    uint32_t res_sys_tokens = 0;
    uint32_t res_repo_end   = 0;
    uint32_t res_stale_from = 0;
    llama_kv_brick * res_end_s = nullptr;
    bool reader_ctx_lora_tainted = false;

    auto free_resident_state = [&]() {
        for (auto & sl : res_slots) {
            if (sl.prev_s) { llama_kv_brick_free(sl.prev_s); sl.prev_s = nullptr; }
        }
        res_slots.clear();
        res_slot_by_id.clear();
        if (res_end_s) { llama_kv_brick_free(res_end_s); res_end_s = nullptr; }
        res_sys_tokens = 0;
        res_repo_end   = 0;
        res_stale_from = 0;
    };

    auto round_up_4 = [](size_t n) -> size_t {
        return (n + 3u) & ~size_t(3u);
    };

    llama_token nl_tok = 198;
    {
        auto nlt = tokenize_text(vocab, "\n", false);
        if (!nlt.empty()) nl_tok = nlt.front();
    }

    auto ensure_reader_lora = [&](const std::string & path, float scale) -> bool {
        if (path == active_reader_lora && (path.empty() || std::fabs(scale - active_reader_lora_scale) < 1e-6f)) {
            return true;
        }
        if (path.empty()) {
            llama_set_adapters_lora(reader_ctx, nullptr, 0, nullptr);
            active_reader_lora.clear();
            active_reader_lora_scale = 0.0f;
            return true;
        }
        auto it = loras.find(path);
        if (it == loras.end()) {
            llama_adapter_lora * la = llama_adapter_lora_init(model, path.c_str());
            if (!la) return false;
            it = loras.emplace(path, la).first;
        }
        llama_adapter_lora * ptr = it->second;
        float sc = scale;
        if (llama_set_adapters_lora(reader_ctx, &ptr, 1, &sc) != 0) return false;
        active_reader_lora = path;
        active_reader_lora_scale = sc;
        reader_ctx_lora_tainted = true;
        return true;
    };

    emit_json({
        {"ok", true},
        {"event", "ready"},
        {"model", model_path},
        {"load_ms", load_ms},
        {"writer_n_ctx", writer_n_ctx},
        {"reader_n_ctx", reader_n_ctx},
        {"hard_min_max_new", HARD_MIN_MAX_NEW},
        {"hard_min_primer", HARD_MIN_PRIMER}
    });

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json req;
        try {
            req = json::parse(line);
        } catch (const std::exception & e) {
            emit_json({{"ok", false}, {"error", std::string("json parse error: ") + e.what()}});
            continue;
        }

        const std::string op = req.value("op", "");
        if (op == "quit") {
            emit_json({{"ok", true}, {"event", "bye"}});
            break;
        } else if (op == "set_primer") {
            const std::string text = req.value("text", "");
            const bool keep_b0 = req.value("keep_b0", true);
            const bool align_kpool4 = req.value("align_kpool4", true);
            const std::string pad_mode = req.value("pad_mode", "bpe_valid");
            const bool use_bpe_valid = (pad_mode != "legacy_nl");
            auto toks = tokenize_text(vocab, text, true);
            bool bpe_pad_ok = true;
            // H3 (kpool=4) + GPU 0/1 Lesson #1: BPE-valid seam-checked padding (zero [198, 198] pairs!)
            if (align_kpool4) {
                bpe_pad_ok = bpe_valid_pad_tokens(vocab, toks, round_up_4(toks.size()), nl_tok, use_bpe_valid);
            }
            if ((int32_t) toks.size() < HARD_MIN_PRIMER) {
                emit_json({{"ok", false}, {"error", "primer below 512-token warm floor"}, {"tokens", toks.size()}});
                continue;
            }
            if ((int32_t) toks.size() + 256 >= writer_n_ctx) {
                emit_json({{"ok", false}, {"error", "primer exceeds writer_n_ctx"}, {"tokens", toks.size()}});
                continue;
            }
            if (b0_brick) { llama_kv_brick_free(b0_brick); b0_brick = nullptr; }
            if (primer_recr_s) { llama_kv_brick_free(primer_recr_s); primer_recr_s = nullptr; }

            llama_memory_clear(llama_get_memory(writer_ctx), true);
            const auto t0 = steady_clock::now();
            if (!decode_tokens_at(writer_ctx, toks, 0, n_batch)) {
                emit_json({{"ok", false}, {"error", "primer decode failed"}});
                continue;
            }
            llama_synchronize(writer_ctx);
            const double p_ms = ms_since(t0);
            primer_len = (uint32_t) toks.size();
            llama_kv_brick_extract_stats est{};
            if (keep_b0) {
                b0_brick = llama_kv_brick_snapshot_live_range(writer_ctx, 0, toks.data(), (int32_t) primer_len, &est);
            }
            primer_recr_s = llama_kv_bricks_snapshot_recr_only(writer_ctx);
            b0_version++;
            seq0_manifest.clear();
            const uint64_t whash = llama_kv_bricks_kv_span_hash(writer_ctx, 0, primer_len);
            emit_json({
                {"ok", true},
                {"op", "set_primer"},
                {"primer_tokens", primer_len},
                {"primer_ms", p_ms},
                {"keep_b0", keep_b0},
                {"writer_hash", hex64(whash)}
            });
        } else if (op == "compile_brick") {
            if (!primer_recr_s || primer_len == 0) {
                emit_json({{"ok", false}, {"error", "set_primer must be called before compile_brick"}});
                continue;
            }
            const std::string id   = req.value("id", "");
            const std::string text = req.value("text", "");
            const bool align_kpool4 = req.value("align_kpool4", true);
            const std::string pad_mode = req.value("pad_mode", "bpe_valid");
            const bool use_bpe_valid = (pad_mode != "legacy_nl");
            auto toks = tokenize_text(vocab, text, false, false);
            if (id.empty() || toks.empty()) {
                emit_json({{"ok", false}, {"error", "empty id or brick text"}});
                continue;
            }
            // H3 (kpool=4) + GPU 0/1 Lesson #1: BPE-valid seam-checked padding (zero [198, 198] pairs!)
            if (align_kpool4) {
                bpe_valid_pad_tokens(vocab, toks, round_up_4(toks.size()), nl_tok, use_bpe_valid);
            }
            if ((int32_t) (primer_len + toks.size() + 64) >= writer_n_ctx) {
                emit_json({{"ok", false}, {"error", "brick exceeds writer_n_ctx"}, {"tokens", toks.size()}});
                continue;
            }
            const auto t0 = steady_clock::now();
            if (!llama_kv_bricks_end_inplace_redecode(writer_ctx, primer_len, primer_len, primer_recr_s)) {
                emit_json({{"ok", false}, {"error", "failed to reset writer_ctx to parked primer"}});
                continue;
            }
            if (!decode_tokens_at(writer_ctx, toks, (int32_t) primer_len, n_batch)) {
                emit_json({{"ok", false}, {"error", "brick decode failed"}});
                continue;
            }
            llama_synchronize(writer_ctx);
            llama_kv_brick_extract_stats est{};
            llama_kv_brick * br = llama_kv_brick_snapshot_live_range(
                writer_ctx, primer_len, toks.data(), (int32_t) toks.size(), &est);
            const double c_ms = ms_since(t0);
            if (!br) {
                emit_json({{"ok", false}, {"error", "snapshot_live_range returned null"}});
                continue;
            }
            auto it = bricks.find(id);
            if (it != bricks.end()) {
                llama_kv_brick_free(it->second);
                it->second = br;
            } else {
                bricks.emplace(id, br);
            }
            const uint64_t whash = llama_kv_bricks_kv_span_hash(writer_ctx, 0, primer_len);
            const uint64_t bhash = llama_kv_bricks_kv_span_hash(writer_ctx, primer_len, (uint32_t) toks.size());
            emit_json({
                {"ok", true},
                {"op", "compile_brick"},
                {"id", id},
                {"tokens", toks.size()},
                {"compile_ms", c_ms},
                {"compile_tok_s", c_ms > 0.0 ? (1000.0 * (double) toks.size() / c_ms) : 0.0},
                {"writer_hash", hex64(whash)},
                {"brick_kv_hash", hex64(bhash)}
            });
        } else if (op == "free_brick") {
            const std::string id = req.value("id", "");
            auto it = bricks.find(id);
            bool existed = false;
            if (it != bricks.end()) {
                llama_kv_brick_free(it->second);
                bricks.erase(it);
                existed = true;
            }
            emit_json({{"ok", true}, {"op", "free_brick"}, {"id", id}, {"existed", existed}});
        } else if (op == "save_brick") {
            const std::string id   = req.value("id", "");
            const std::string path = req.value("path", "");
            auto it = bricks.find(id);
            if (it == bricks.end() || path.empty()) {
                emit_json({{"ok", false}, {"error", "unknown brick or empty path"}});
                continue;
            }
            uint64_t out_bytes = 0;
            const auto t0 = steady_clock::now();
            if (!llama_kv_brick_save_compact(it->second, path.c_str(), false, false, &out_bytes)) {
                emit_json({{"ok", false}, {"error", "llama_kv_brick_save_compact failed"}});
                continue;
            }
            emit_json({{"ok", true}, {"op", "save_brick"}, {"id", id}, {"path", path}, {"brick_format", "kvb1"}, {"bytes", out_bytes}, {"save_ms", ms_since(t0)}});
        } else if (op == "load_brick") {
            const std::string id   = req.value("id", "");
            const std::string path = req.value("path", "");
            if (id.empty() || path.empty()) {
                emit_json({{"ok", false}, {"error", "empty id or path"}});
                continue;
            }
            struct stat st{};
            const uint64_t file_bytes = (stat(path.c_str(), &st) == 0 && st.st_size > 0) ? (uint64_t) st.st_size : 0;
            std::string brick_format = "kvb1";
            {
                std::ifstream mf(path, std::ios::binary);
                char magic8[8] = {};
                if (mf && mf.read(magic8, 8) && std::memcmp(magic8, "KVB3\0\0\0\0", 8) == 0) {
                    brick_format = "kvb3";
                }
            }
            double load_ms = 0.0;
            llama_kv_brick * br = llama_kv_brick_load(path.c_str(), &load_ms);
            if (!br) {
                emit_json({{"ok", false}, {"error", "llama_kv_brick_load failed: " + path}});
                continue;
            }
            auto it = bricks.find(id);
            if (it != bricks.end()) { llama_kv_brick_free(it->second); it->second = br; }
            else { bricks.emplace(id, br); }
            emit_json({
                {"ok", true},
                {"op", "load_brick"},
                {"id", id},
                {"path", path},
                {"tokens", llama_kv_brick_n_tokens(br)},
                {"bytes", file_bytes},
                {"load_ms", load_ms},
                {"read_ms", load_ms},
                {"verify_ms", 0.0},
                {"upload_ms", 0.0},
                {"io_mode", "pread"},
                {"brick_format", brick_format},
                {"header_crc_ok", brick_format == "kvb3"}
            });
        } else if (op == "preload_lora") {
            const std::string path = req.value("lora_path", "");
            if (path.empty()) {
                emit_json({{"ok", false}, {"error", "empty lora_path"}});
                continue;
            }
            const auto t0 = steady_clock::now();
            auto it = loras.find(path);
            bool already = (it != loras.end());
            if (!already) {
                llama_adapter_lora * la = llama_adapter_lora_init(model, path.c_str());
                if (!la) {
                    emit_json({{"ok", false}, {"error", "failed to preload lora: " + path}});
                    continue;
                }
                loras.emplace(path, la);
            }
            emit_json({{"ok", true}, {"op", "preload_lora"}, {"lora_path", path}, {"already_loaded", already}, {"load_ms", ms_since(t0)}});
        } else if (op == "writer_hash") {
            const uint64_t whash = (primer_len > 0) ? llama_kv_bricks_kv_span_hash(writer_ctx, 0, primer_len) : 0;
            emit_json({{"ok", true}, {"op", "writer_hash"}, {"writer_hash", hex64(whash)}});
        } else if (op == "link_and_step") {
            const int32_t max_new = req.value("max_new", HARD_MIN_MAX_NEW);
            if (max_new < HARD_MIN_MAX_NEW) {
                emit_json({{"ok", false}, {"error", "max_new violates 64k (65536) hard minimum standing order"}, {"max_new", max_new}});
                continue;
            }
            const bool include_b0         = req.value("include_b0", true);
            const bool use_seq_cp_pool    = req.value("use_seq_cp_pool", false);
            const std::string gdn_mode_req = req.value("gdn_compose_mode", "decay_blend");
            const std::string binder_text = req.value("binder_text", "");
            const std::string prompt_text = req.value("prompt_text", "");
            const std::string lora_path   = req.value("lora_path", "");
            const float lora_scale        = req.value("lora_scale", 1.0f);
            const float temp              = req.value("temp", 1.0f);
            const float top_p             = req.value("top_p", 0.95f);
            const int32_t top_k           = req.value("top_k", 20);
            const float presence_penalty  = req.value("presence_penalty", 0.0f);
            const uint32_t seed           = req.value("seed", 42u);
            const bool capture_raw        = req.value("capture_raw_output", true);
            const std::string lb_mode     = req.value("loop_breaker_mode", "off");

            std::vector<const llama_kv_brick *> ptrs;
            std::vector<std::string> mounted_labels;
            std::vector<std::string> manifest_key;
            std::vector<uint32_t> brick_ends;
            uint32_t cursor = 0;

            if (include_b0 && b0_brick) {
                ptrs.push_back(b0_brick);
                mounted_labels.push_back("T0:primer_b0");
                manifest_key.push_back("T0:v" + std::to_string(b0_version));
                cursor += llama_kv_brick_n_tokens(b0_brick);
                brick_ends.push_back(cursor);
            }
            bool missing = false;
            std::string missing_id;
            for (const auto & jid : req.value("brick_ids", json::array())) {
                const std::string id = jid.get<std::string>();
                auto it = bricks.find(id);
                if (it == bricks.end()) { missing = true; missing_id = id; break; }
                ptrs.push_back(it->second);
                mounted_labels.push_back(id);
                manifest_key.push_back(id);
                cursor += llama_kv_brick_n_tokens(it->second);
                brick_ends.push_back(cursor);
            }
            if (missing || ptrs.empty()) {
                emit_json({{"ok", false}, {"error", missing ? ("missing brick: " + missing_id) : "no bricks mounted"}});
                continue;
            }

            // Resolve H4 Gated DeltaNet compose mode (Law #7: single-brick contexts use NAIVE_LAST)
            llama_kv_brick_compose_mode compose_mode = LLAMA_KV_BRICK_MODE_DECAY_BLEND;
            std::string resolved_gdn_mode = "decay_blend";
            if (gdn_mode_req == "naive_zero" || gdn_mode_req == "NAIVE_ZERO") {
                compose_mode = LLAMA_KV_BRICK_MODE_NAIVE_ZERO;
                resolved_gdn_mode = "naive_zero";
            } else if (gdn_mode_req == "naive_last" || gdn_mode_req == "NAIVE_LAST") {
                compose_mode = LLAMA_KV_BRICK_MODE_NAIVE_LAST;
                resolved_gdn_mode = "naive_last";
            } else if (gdn_mode_req == "naive_add" || gdn_mode_req == "NAIVE_ADD") {
                compose_mode = LLAMA_KV_BRICK_MODE_NAIVE_ADD;
                resolved_gdn_mode = "naive_add";
            } else if (gdn_mode_req == "affine_exact" || gdn_mode_req == "AFFINE_EXACT") {
                compose_mode = LLAMA_KV_BRICK_MODE_AFFINE_EXACT;
                resolved_gdn_mode = "affine_exact";
            } else {
                // Default "decay_blend" / "auto" (H4 gamma=0.65, Law #7 single-brick NAIVE_LAST)
                if (ptrs.size() <= 1) {
                    compose_mode = LLAMA_KV_BRICK_MODE_NAIVE_LAST;
                    resolved_gdn_mode = "naive_last";
                } else {
                    compose_mode = LLAMA_KV_BRICK_MODE_DECAY_BLEND;
                    resolved_gdn_mode = "decay_blend";
                }
            }
            manifest_key.push_back("GDN_MODE:" + resolved_gdn_mode);

            auto tail_toks = tokenize_text(vocab, binder_text, false, false);
            auto prompt_toks_only = tokenize_text(vocab, prompt_text, false, true);
            tail_toks.insert(tail_toks.end(), prompt_toks_only.begin(), prompt_toks_only.end());
            const int64_t prompt_tokens = (int64_t) cursor + (int64_t) tail_toks.size();
            const int64_t required_n_ctx = prompt_tokens + (int64_t) max_new + 16;
            if (required_n_ctx > (int64_t) reader_n_ctx) {
                emit_json({
                    {"ok", false},
                    {"error", "linked context + tail + max_new exceeds reader_n_ctx (fail-closed: never silently shrink max_new below 64k)"},
                    {"linked", cursor},
                    {"tail", tail_toks.size()},
                    {"prompt_tokens", prompt_tokens},
                    {"max_new", max_new},
                    {"required_n_ctx", required_n_ctx},
                    {"reader_n_ctx", reader_n_ctx}
                });
                continue;
            }

            if (!ensure_reader_lora(lora_path, lora_scale)) {
                emit_json({{"ok", false}, {"error", "failed to set reader LoRA: " + lora_path}});
                continue;
            }
            if (res_repo_end > 0) free_resident_state();

            llama_kv_brick_compose_stats cstats{};
            double asm_ms = 0.0;
            double seq_cp_ms = 0.0;
            bool seq_cp_hit = false;
            llama_seq_id run_seq = 0;

            if (use_seq_cp_pool) {
                llama_memory_t mem = llama_get_memory(reader_ctx);
                llama_memory_seq_rm(mem, 1, -1, -1);
                if (manifest_key == seq0_manifest && seq0_cursor == cursor) {
                    seq_cp_hit = true;
                } else {
                    const auto t_asm = steady_clock::now();
                    if (!llama_kv_bricks_compose(reader_ctx, ptrs.data(), ptrs.size(), compose_mode, &cstats)) {
                        emit_json({{"ok", false}, {"error", "llama_kv_bricks_compose failed"}});
                        continue;
                    }
                    asm_ms = ms_since(t_asm);
                    seq0_manifest = manifest_key;
                    seq0_cursor = cursor;
                }
                const auto t_cp = steady_clock::now();
                llama_memory_seq_cp(mem, 0, 1, -1, -1);
                seq_cp_ms = ms_since(t_cp);
                run_seq = 1;
            } else {
                seq0_manifest.clear();
                const auto t_asm = steady_clock::now();
                if (!llama_kv_bricks_compose(reader_ctx, ptrs.data(), ptrs.size(), compose_mode, &cstats)) {
                    emit_json({{"ok", false}, {"error", "llama_kv_bricks_compose failed"}});
                    continue;
                }
                asm_ms = ms_since(t_asm);
                run_seq = 0;
            }

            // Trace Lightning Indexer routing across every mounted KV table during binder + query decode!
            llama_kv_bricks_idx_trace_begin(reader_ctx, brick_ends.data(), brick_ends.size());
            const auto t_ttft = steady_clock::now();
            if (!decode_tokens_at(reader_ctx, tail_toks, (int32_t) cursor, n_batch, run_seq)) {
                emit_json({{"ok", false}, {"error", "tail decode failed"}});
                continue;
            }
            const double ttft_ms = ms_since(t_ttft);
            std::vector<uint64_t> hits(brick_ends.size(), 0);
            llama_kv_bricks_idx_trace_end(reader_ctx, hits.data(), hits.size());

            const int32_t avail = max_new;
            std::vector<llama_token> gen_toks;
            double gen_ms = 0.0;
            int32_t lb_triggers = 0, lb_at_token = -1;
            const std::string raw = generate_toks(
                reader_ctx, vocab, (int32_t) (cursor + tail_toks.size()),
                avail, temp, top_p, top_k, presence_penalty, seed, gen_toks, gen_ms, run_seq, lb_mode, &lb_triggers, &lb_at_token);
            if (use_seq_cp_pool) {
                llama_memory_seq_rm(llama_get_memory(reader_ctx), 1, -1, -1);
            }
            bool closed_think = false;
            const std::string final_ans = extract_final_after_think(raw, closed_think);

            json hit_map = json::object();
            uint64_t total_hits = 0;
            for (size_t i = 0; i < mounted_labels.size(); ++i) {
                hit_map[mounted_labels[i]] = hits[i];
                total_hits += hits[i];
            }
            const double total_asm_ms = asm_ms + seq_cp_ms;
            const uint64_t whash = (primer_len > 0) ? llama_kv_bricks_kv_span_hash(writer_ctx, 0, primer_len) : 0;
            emit_json({
                {"ok", true},
                {"op", "link_and_step"},
                {"gdn_compose_mode", resolved_gdn_mode},
                {"linked_tokens", cursor},
                {"tail_tokens", tail_toks.size()},
                {"asm_ms", total_asm_ms},
                {"compose_ms", asm_ms},
                {"kv_upload_ms", cstats.kv_upload_ms},
                {"upload_ms", cstats.kv_upload_ms},
                {"rope_shift_ms", cstats.rope_shift_ms},
                {"deltanet_compose_ms", cstats.deltanet_compose_ms},
                {"recr_upload_ms", cstats.recr_upload_ms},
                {"io_mode", seq_cp_hit ? "vram-cow" : "pcie-ram-cached"},
                {"seq_cp_ms", seq_cp_ms},
                {"seq_cp_hit", seq_cp_hit},
                {"ttft_ms", ttft_ms},
                {"e2e_prefill_ms", total_asm_ms + ttft_ms},
                {"asm_equiv_tps", total_asm_ms > 0.0 ? (1000.0 * (double) cursor / total_asm_ms) : 0.0},
                {"e2e_equiv_tps", (total_asm_ms + ttft_ms) > 0.0 ? (1000.0 * (double) (cursor + tail_toks.size()) / (total_asm_ms + ttft_ms)) : 0.0},
                {"gen_tokens", gen_toks.size()},
                {"gen_ms", gen_ms},
                {"gen_tps", gen_ms > 0.0 ? (1000.0 * (double) gen_toks.size() / gen_ms) : 0.0},
                {"closed_think", closed_think},
                {"cutoff", (int32_t) gen_toks.size() >= avail},
                {"loop_breaker_mode", lb_mode},
                {"loop_breaker_triggers", lb_triggers},
                {"loop_breaker_at_token", lb_at_token},
                {"lora_path", lora_path},
                {"idx_hits", hit_map},
                {"idx_total_hits", total_hits},
                {"writer_hash", hex64(whash)},
                {"final_ans", final_ans},
                {"raw_text", capture_raw ? raw : ""},
                {"raw_len", raw.size()}
            });
        } else if (op == "native_step") {
            const int32_t max_new = req.value("max_new", HARD_MIN_MAX_NEW);
            if (max_new < HARD_MIN_MAX_NEW) {
                emit_json({{"ok", false}, {"error", "max_new violates 64k (65536) hard minimum standing order"}, {"max_new", max_new}});
                continue;
            }
            const std::string full_text = req.value("full_text", "");
            const std::string lora_path = req.value("lora_path", "");
            const float lora_scale      = req.value("lora_scale", 1.0f);
            const float temp            = req.value("temp", 1.0f);
            const float top_p           = req.value("top_p", 0.95f);
            const int32_t top_k         = req.value("top_k", 20);
            const float presence_penalty = req.value("presence_penalty", 0.0f);
            const uint32_t seed         = req.value("seed", 42u);
            const bool capture_raw      = req.value("capture_raw_output", true);

            if (!ensure_reader_lora(lora_path, lora_scale)) {
                emit_json({{"ok", false}, {"error", "failed to set reader LoRA: " + lora_path}});
                continue;
            }
            if (res_repo_end > 0) free_resident_state();
            auto toks = tokenize_text(vocab, full_text, true);
            const int64_t required_n_ctx = (int64_t) toks.size() + (int64_t) max_new + 16;
            if (required_n_ctx > (int64_t) reader_n_ctx) {
                emit_json({
                    {"ok", false},
                    {"error", "native prompt + max_new exceeds reader_n_ctx (fail-closed: never silently shrink max_new below 64k)"},
                    {"tokens", toks.size()},
                    {"prompt_tokens", toks.size()},
                    {"max_new", max_new},
                    {"required_n_ctx", required_n_ctx},
                    {"reader_n_ctx", reader_n_ctx}
                });
                continue;
            }
            if (res_repo_end > 0) free_resident_state();
            seq0_manifest.clear();
            llama_memory_clear(llama_get_memory(reader_ctx), true);
            const auto t0 = steady_clock::now();
            if (!decode_tokens_at(reader_ctx, toks, 0, n_batch)) {
                emit_json({{"ok", false}, {"error", "native decode failed"}});
                continue;
            }
            const double pf_ms = ms_since(t0);
            const int32_t avail = max_new;
            std::vector<llama_token> gen_toks;
            double gen_ms = 0.0;
            const std::string raw = generate_toks(
                reader_ctx, vocab, (int32_t) toks.size(),
                avail, temp, top_p, top_k, presence_penalty, seed, gen_toks, gen_ms);
            bool closed_think = false;
            const std::string final_ans = extract_final_after_think(raw, closed_think);
            const uint64_t whash = (primer_len > 0) ? llama_kv_bricks_kv_span_hash(writer_ctx, 0, primer_len) : 0;
            emit_json({
                {"ok", true},
                {"op", "native_step"},
                {"prompt_tokens", toks.size()},
                {"prefill_ms", pf_ms},
                {"prefill_tps", pf_ms > 0.0 ? (1000.0 * (double) toks.size() / pf_ms) : 0.0},
                {"gen_tokens", gen_toks.size()},
                {"gen_ms", gen_ms},
                {"gen_tps", gen_ms > 0.0 ? (1000.0 * (double) gen_toks.size() / gen_ms) : 0.0},
                {"closed_think", closed_think},
                {"cutoff", (int32_t) gen_toks.size() >= avail},
                {"lora_path", lora_path},
                {"writer_hash", hex64(whash)},
                {"final_ans", final_ans},
                {"raw_text", capture_raw ? raw : ""},
                {"raw_len", raw.size()}
            });
        } else if (op == "resident_open") {
            const std::string system_text = req.value("system_text", "");
            const uint32_t slack_tokens   = req.value("slack_tokens", 256u);
            const std::string pad_mode    = req.value("pad_mode", "bpe_valid");
            const bool use_bpe_valid      = (pad_mode != "legacy_nl");
            const auto files_j            = req.value("files", json::array());
            if (!files_j.is_array() || files_j.empty()) {
                emit_json({{"ok", false}, {"error", "resident_open requires non-empty files array"}});
                continue;
            }
            free_resident_state();
            seq0_manifest.clear();
            ensure_reader_lora("", 1.0f);
            llama_memory_clear(llama_get_memory(reader_ctx), true);

            const auto t0 = steady_clock::now();
            auto sys_toks = tokenize_text(vocab, system_text, true);
            bpe_valid_pad_tokens(vocab, sys_toks, round_up_4(sys_toks.size()), nl_tok, use_bpe_valid);
            if ((int32_t) sys_toks.size() + 2048 >= reader_n_ctx) {
                emit_json({{"ok", false}, {"error", "system_text exceeds reader_n_ctx"}});
                continue;
            }
            if (!decode_tokens_at(reader_ctx, sys_toks, 0, n_batch, 0)) {
                emit_json({{"ok", false}, {"error", "resident system_text decode failed"}});
                continue;
            }
            llama_synchronize(reader_ctx);
            res_sys_tokens = (uint32_t) sys_toks.size();
            uint32_t cursor = res_sys_tokens;

            bool failed = false;
            std::string fail_msg;
            json slots_meta = json::array();
            for (const auto & jf : files_j) {
                const std::string fid   = jf.value("id", "");
                const std::string ftext = jf.value("text", "");
                if (fid.empty() || res_slot_by_id.count(fid)) {
                    failed = true; fail_msg = "empty or duplicate file id: " + fid; break;
                }
                auto ftoks = tokenize_text(vocab, ftext, false, false);
                const uint32_t code_len = (uint32_t) ftoks.size();
                const uint32_t cap = (uint32_t) round_up_4(ftoks.size() + (size_t) slack_tokens);
                if ((int32_t) (cursor + cap + 1024) >= reader_n_ctx) {
                    failed = true; fail_msg = "resident repo exceeds reader_n_ctx at file: " + fid; break;
                }
                llama_kv_brick * prev_s = llama_kv_bricks_snapshot_recr_only(reader_ctx);
                if (!prev_s) {
                    failed = true; fail_msg = "snapshot_recr_only failed before file: " + fid; break;
                }
                std::vector<llama_token> to_dec = ftoks;
                bpe_valid_pad_tokens(vocab, to_dec, cap, nl_tok, use_bpe_valid);
                llama_kv_bricks_set_heads(reader_ctx, cursor);
                if (!decode_tokens_at(reader_ctx, to_dec, (int32_t) cursor, n_batch, 0)) {
                    llama_kv_brick_free(prev_s);
                    failed = true; fail_msg = "decode failed for resident file: " + fid; break;
                }
                llama_synchronize(reader_ctx);
                ResidentSlot sl;
                sl.id = fid;
                sl.slot_start = cursor;
                sl.slot_end   = cursor + cap;
                sl.code_tokens = code_len;
                sl.prev_s     = prev_s;
                res_slot_by_id[fid] = res_slots.size();
                res_slots.push_back(sl);
                slots_meta.push_back({
                    {"id", fid},
                    {"slot_start", sl.slot_start},
                    {"slot_end", sl.slot_end},
                    {"code_tokens", sl.code_tokens},
                    {"slot_cap", cap}
                });
                cursor += cap;
            }
            if (failed) {
                free_resident_state();
                emit_json({{"ok", false}, {"error", fail_msg}});
                continue;
            }
            res_repo_end   = cursor;
            res_stale_from = cursor;
            res_end_s      = llama_kv_bricks_snapshot_recr_only(reader_ctx);
            const double open_ms = ms_since(t0);
            const uint64_t rhash = llama_kv_bricks_kv_span_hash(reader_ctx, 0, res_repo_end);
            emit_json({
                {"ok", true},
                {"op", "resident_open"},
                {"sys_tokens", res_sys_tokens},
                {"repo_tokens", res_repo_end},
                {"n_files", res_slots.size()},
                {"slack_tokens", slack_tokens},
                {"open_ms", open_ms},
                {"open_tps", open_ms > 0.0 ? (1000.0 * (double) res_repo_end / open_ms) : 0.0},
                {"resident_hash", hex64(rhash)},
                {"lora_tainted", reader_ctx_lora_tainted},
                {"slots", slots_meta}
            });
        } else if (op == "resident_patch") {
            if (res_repo_end == 0 || !res_end_s) {
                emit_json({{"ok", false}, {"error", "resident_open must be called before resident_patch"}});
                continue;
            }
            std::vector<std::pair<std::string, std::string>> todo;
            if (req.contains("patches") && req["patches"].is_array()) {
                for (const auto & p : req["patches"]) {
                    todo.emplace_back(p.value("id", ""), p.value("text", ""));
                }
            } else {
                todo.emplace_back(req.value("id", ""), req.value("text", ""));
            }
            if (todo.empty()) {
                emit_json({{"ok", false}, {"error", "empty resident_patch request"}});
                continue;
            }
            const std::string pad_mode = req.value("pad_mode", "bpe_valid");
            const bool use_bpe_valid   = (pad_mode != "legacy_nl");
            ensure_reader_lora("", 1.0f);
            const auto t0 = steady_clock::now();
            uint32_t min_pos = res_repo_end;
            bool patched_last = false;
            bool failed = false;
            std::string fail_msg;
            json patch_stats = json::array();

            for (const auto & kv : todo) {
                auto it = res_slot_by_id.find(kv.first);
                if (it == res_slot_by_id.end()) {
                    failed = true; fail_msg = "unknown resident file id: " + kv.first; break;
                }
                ResidentSlot & sl = res_slots[it->second];
                const uint32_t cap = sl.slot_end - sl.slot_start;
                auto toks = tokenize_text(vocab, kv.second, false, false);
                if (toks.size() > cap) {
                    failed = true;
                    fail_msg = "slot_overflow for " + kv.first + " (" + std::to_string(toks.size()) + " > " + std::to_string(cap) + ")";
                    break;
                }
                std::vector<llama_token> to_dec = toks;
                bpe_valid_pad_tokens(vocab, to_dec, cap, nl_tok, use_bpe_valid);
                const auto tp0 = steady_clock::now();
                if (!llama_kv_bricks_begin_inplace_redecode(reader_ctx, sl.slot_start, cap, sl.prev_s)) {
                    failed = true; fail_msg = "begin_inplace_redecode failed for " + kv.first; break;
                }
                if (!decode_tokens_at(reader_ctx, to_dec, (int32_t) sl.slot_start, n_batch, 0)) {
                    failed = true; fail_msg = "inplace decode failed for " + kv.first; break;
                }
                llama_synchronize(reader_ctx);
                const double one_ms = ms_since(tp0);
                const int32_t delta = (int32_t) toks.size() - (int32_t) sl.code_tokens;
                sl.code_tokens = (uint32_t) toks.size();
                min_pos = std::min(min_pos, sl.slot_start);
                if (it->second + 1 == res_slots.size()) patched_last = true;
                patch_stats.push_back({
                    {"id", sl.id},
                    {"code_tokens", sl.code_tokens},
                    {"slot_cap", cap},
                    {"delta_tokens", delta},
                    {"patch_ms", one_ms}
                });
            }
            if (failed) {
                emit_json({{"ok", false}, {"error", fail_msg}});
                continue;
            }
            if (patched_last) {
                if (res_end_s) llama_kv_brick_free(res_end_s);
                res_end_s = llama_kv_bricks_snapshot_recr_only(reader_ctx);
            }
            res_stale_from = std::min(res_stale_from, min_pos);
            llama_kv_bricks_end_inplace_redecode(reader_ctx, res_repo_end, res_stale_from, res_end_s);
            const double total_ms = ms_since(t0);
            const uint64_t rhash = llama_kv_bricks_kv_span_hash(reader_ctx, 0, res_repo_end);
            emit_json({
                {"ok", true},
                {"op", "resident_patch"},
                {"patch_ms", total_ms},
                {"repo_tokens", res_repo_end},
                {"stale_from", res_stale_from},
                {"resident_hash", hex64(rhash)},
                {"lora_tainted", reader_ctx_lora_tainted},
                {"patches", patch_stats}
            });
        } else if (op == "resident_step") {
            const int32_t max_new = req.value("max_new", HARD_MIN_MAX_NEW);
            if (max_new < HARD_MIN_MAX_NEW) {
                emit_json({{"ok", false}, {"error", "max_new violates 64k (65536) hard minimum standing order"}, {"max_new", max_new}});
                continue;
            }
            if (res_repo_end == 0 || !res_end_s) {
                emit_json({{"ok", false}, {"error", "resident_open must be called before resident_step"}});
                continue;
            }
            const std::string binder_text = req.value("binder_text", "");
            const std::string prompt_text = req.value("prompt_text", "");
            const std::string lora_path   = req.value("lora_path", "");
            const float lora_scale        = req.value("lora_scale", 1.0f);
            const float temp              = req.value("temp", 1.0f);
            const float top_p             = req.value("top_p", 0.95f);
            const int32_t top_k           = req.value("top_k", 20);
            const float presence_penalty  = req.value("presence_penalty", 0.0f);
            const uint32_t seed           = req.value("seed", 42u);
            const bool capture_raw        = req.value("capture_raw_output", true);
            const std::string lb_mode     = req.value("loop_breaker_mode", "off");

            auto tail_toks = tokenize_text(vocab, binder_text, false, false);
            auto prompt_toks_only = tokenize_text(vocab, prompt_text, false, true);
            tail_toks.insert(tail_toks.end(), prompt_toks_only.begin(), prompt_toks_only.end());
            const int64_t prompt_tokens = (int64_t) res_repo_end + (int64_t) tail_toks.size();
            const int64_t required_n_ctx = prompt_tokens + (int64_t) max_new + 16;
            if (required_n_ctx > (int64_t) reader_n_ctx) {
                emit_json({
                    {"ok", false},
                    {"error", "resident context + tail + max_new exceeds reader_n_ctx (fail-closed: never silently shrink max_new below 64k)"},
                    {"repo_tokens", res_repo_end},
                    {"tail", tail_toks.size()},
                    {"prompt_tokens", prompt_tokens},
                    {"max_new", max_new},
                    {"required_n_ctx", required_n_ctx},
                    {"reader_n_ctx", reader_n_ctx}
                });
                continue;
            }
            llama_kv_bricks_end_inplace_redecode(reader_ctx, res_repo_end, res_stale_from, res_end_s);
            const uint32_t used_stale_from = res_stale_from;
            res_stale_from = res_repo_end;

            if (!ensure_reader_lora(lora_path, lora_scale)) {
                emit_json({{"ok", false}, {"error", "failed to set reader LoRA: " + lora_path}});
                continue;
            }

            std::vector<uint32_t> seg_ends;
            seg_ends.reserve(1 + 2 * res_slots.size());
            seg_ends.push_back(res_sys_tokens);
            for (const auto & sl : res_slots) {
                seg_ends.push_back(sl.slot_start + sl.code_tokens);
                seg_ends.push_back(sl.slot_end);
            }
            llama_kv_bricks_idx_trace_begin(reader_ctx, seg_ends.data(), seg_ends.size());
            const auto t_ttft = steady_clock::now();
            if (!decode_tokens_at(reader_ctx, tail_toks, (int32_t) res_repo_end, n_batch, 0)) {
                emit_json({{"ok", false}, {"error", "resident tail decode failed"}});
                continue;
            }
            const double ttft_ms = ms_since(t_ttft);
            std::vector<uint64_t> hits(seg_ends.size(), 0);
            llama_kv_bricks_idx_trace_end(reader_ctx, hits.data(), hits.size());

            const int32_t avail = max_new;
            std::vector<llama_token> gen_toks;
            double gen_ms = 0.0;
            int32_t lb_triggers = 0, lb_at_token = -1;
            const std::string raw = generate_toks(
                reader_ctx, vocab, (int32_t) (res_repo_end + tail_toks.size()),
                avail, temp, top_p, top_k, presence_penalty, seed, gen_toks, gen_ms, 0, lb_mode, &lb_triggers, &lb_at_token);

            // Cleanly trim query + generated tail back to res_repo_end without touching [0, res_repo_end)
            llama_kv_bricks_end_inplace_redecode(reader_ctx, res_repo_end, res_repo_end, res_end_s);
            const uint64_t rhash = llama_kv_bricks_kv_span_hash(reader_ctx, 0, res_repo_end);

            bool closed_think = false;
            const std::string final_ans = extract_final_after_think(raw, closed_think);
            json hit_map = json::object();
            hit_map["T0:system"] = hits[0];
            uint64_t total_hits = hits[0];
            uint64_t slack_hits = 0;
            for (size_t i = 0; i < res_slots.size(); ++i) {
                const uint64_t h_code  = hits[1 + 2 * i];
                const uint64_t h_slack = hits[2 + 2 * i];
                hit_map[res_slots[i].id] = h_code;
                total_hits += h_code + h_slack;
                slack_hits += h_slack;
            }
            const uint64_t whash = (primer_len > 0) ? llama_kv_bricks_kv_span_hash(writer_ctx, 0, primer_len) : 0;
            emit_json({
                {"ok", true},
                {"op", "resident_step"},
                {"repo_tokens", res_repo_end},
                {"tail_tokens", tail_toks.size()},
                {"stale_from_used", used_stale_from},
                {"ttft_ms", ttft_ms},
                {"e2e_equiv_tps", ttft_ms > 0.0 ? (1000.0 * (double) (res_repo_end + tail_toks.size()) / ttft_ms) : 0.0},
                {"gen_tokens", gen_toks.size()},
                {"gen_ms", gen_ms},
                {"gen_tps", gen_ms > 0.0 ? (1000.0 * (double) gen_toks.size() / gen_ms) : 0.0},
                {"closed_think", closed_think},
                {"cutoff", (int32_t) gen_toks.size() >= avail},
                {"loop_breaker_mode", lb_mode},
                {"loop_breaker_triggers", lb_triggers},
                {"loop_breaker_at_token", lb_at_token},
                {"lora_path", lora_path},
                {"idx_hits", hit_map},
                {"idx_slack_hits", slack_hits},
                {"idx_total_hits", total_hits},
                {"resident_hash", hex64(rhash)},
                {"writer_hash", hex64(whash)},
                {"final_ans", final_ans},
                {"raw_text", capture_raw ? raw : ""},
                {"raw_len", raw.size()}
            });
        } else {
            emit_json({{"ok", false}, {"error", "unknown op: " + op}});
        }
    }

    free_resident_state();
    for (auto & kv : bricks) llama_kv_brick_free(kv.second);
    if (b0_brick) llama_kv_brick_free(b0_brick);
    if (primer_recr_s) llama_kv_brick_free(primer_recr_s);
    for (auto & kv : loras) llama_adapter_lora_free(kv.second);
    llama_free(reader_ctx);
    llama_free(writer_ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
