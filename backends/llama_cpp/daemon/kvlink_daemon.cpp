#include "llama.h"
#include "llama_kv_bricks_ext.h"
#include "kvlink_kvb3_io.h"
#include "kvlink_reasoning_guards.h"
#include "../cuda/kvlink_cuda_fastpath.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using json = nlohmann::json;

namespace {

using steady_clock = std::chrono::steady_clock;

static constexpr int32_t HARD_MIN_MAX_NEW = 65536;
static constexpr int32_t HARD_MIN_PRIMER  = 512;

static double ms_since(steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(steady_clock::now() - t0).count();
}

static double epoch_now_sec() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

static std::string hex64(uint64_t v) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setw(16) << std::setfill('0') << v;
    return oss.str();
}

static std::string sanitize_filename_token(const std::string & id) {
    std::string out;
    out.reserve(id.size());
    for (char c : id) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "brick";
    return out;
}

static std::vector<llama_token> tokenize_text(
    const llama_vocab * vocab,
    const std::string & text,
    bool add_special,
    bool parse_special = true
) {
    if (text.empty()) return {};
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

static std::string detokenize_one_token_special(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
    if (n > 0) return std::string(buf, (size_t) n);
    return "";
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

// Guard C multi-turn ChatML tail tokenizer: frames special role tokens with parse_special=true
// while strictly tokenizing every user/assistant/system payload with parse_special=false!
static std::vector<llama_token> tokenize_tail_guard_c(
        const llama_vocab * vocab,
        const std::string & binder_text,
        const json        & req,
        bool                has_open_prefix = false) {
    std::vector<llama_token> tail = tokenize_text(vocab, binder_text, false, false);
    if (req.contains("prompt_messages") && req["prompt_messages"].is_array() && !req["prompt_messages"].empty()) {
        for (const auto & m : req["prompt_messages"]) {
            const std::string role = m.value("role", "user");
            const std::string content = m.value("content", "");
            std::string open_tag;
            if (role == "system") {
                open_tag = "\n[SESSION_NOTE]\n";
                auto t0 = tokenize_text(vocab, open_tag, false, false);
                auto t1 = tokenize_text(vocab, content, false, false);
                auto t2 = tokenize_text(vocab, "\n", false, false);
                tail.insert(tail.end(), t0.begin(), t0.end());
                tail.insert(tail.end(), t1.begin(), t1.end());
                tail.insert(tail.end(), t2.begin(), t2.end());
            } else {
                const bool need_close_prev = has_open_prefix || !tail.empty();
                open_tag = (need_close_prev ? "<|im_end|>\n" : "") + std::string("<|im_start|>") + role + "\n";
                auto t0 = tokenize_text(vocab, open_tag, false, true);
                auto t1 = tokenize_text(vocab, content, false, false); // Guard C: parse_special=false!
                tail.insert(tail.end(), t0.begin(), t0.end());
                tail.insert(tail.end(), t1.begin(), t1.end());
            }
        }
        if (req.value("add_generation_prompt", true)) {
            const std::string gen_open = req.value("thinking_prompt", true)
                ? "<|im_end|>\n<|im_start|>assistant\n<think>\n"
                : "<|im_end|>\n<|im_start|>assistant\n";
            auto tg = tokenize_text(vocab, gen_open, false, true);
            tail.insert(tail.end(), tg.begin(), tg.end());
        }
        return tail;
    }

    // Separate framing prefix (special) + raw user content (parse_special=false) if supplied
    if (req.contains("user_text")) {
        const std::string pre  = req.value("chat_prefix_framing", "");
        const std::string usr  = req.value("user_text", "");
        const std::string post = req.value("chat_suffix_framing", "<|im_end|>\n<|im_start|>assistant\n<think>\n");
        auto t0 = tokenize_text(vocab, pre,  false, true);
        auto t1 = tokenize_text(vocab, usr,  false, false); // Guard C!
        auto t2 = tokenize_text(vocab, post, false, true);
        tail.insert(tail.end(), t0.begin(), t0.end());
        tail.insert(tail.end(), t1.begin(), t1.end());
        tail.insert(tail.end(), t2.begin(), t2.end());
        return tail;
    }

    // Legacy fallback: prompt_text (supports opt-in parse_special_prompt=false)
    const std::string prompt_text = req.value("prompt_text", "");
    const bool parse_special_prompt = req.value("parse_special_prompt", true);
    auto pt = tokenize_text(vocab, prompt_text, false, parse_special_prompt);
    tail.insert(tail.end(), pt.begin(), pt.end());
    return tail;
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

// BPE-Valid Seam-Checked Alignment & Slack Padder (GPU 0 x GPU 1 Lesson #1):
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
        for (size_t i = 1; i < comb.size(); ++i) {
            if (comb[i - 1] == nl_tok && comb[i] == nl_tok) return false;
        }
        toks.insert(toks.end(), comb.begin() + seam_k, comb.end());
        return true;
    };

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
            const size_t base_m = (need > 2) ? (need - 2) : 0;
            std::string probe = build_comment_pad(pfx, base_m, sfx);
            auto comb = tokenize_text(vocab, seam_txt + probe, false, false);
            if (comb.size() == seam_k + need) {
                if (try_pad(probe)) return true;
            }
            const int64_t diff = (int64_t) (seam_k + need) - (int64_t) comb.size();
            const int64_t est  = (int64_t) base_m + diff;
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
    const int32_t start    = std::max(0, n - window);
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

static void emit_json(const json & j) {
    std::string s = j.dump(-1, ' ', false, json::error_handler_t::replace);
    std::fwrite(s.data(), 1, s.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

static bool load_micro_mlp_json(kvlink::MicroLoopMLP & mlp, const std::string & path, const std::string & profile = "custom") {
    std::ifstream f(path);
    if (!f) return false;
    json d;
    try { f >> d; } catch (...) { return false; }
    try {
        for (int j = 0; j < 24; ++j) {
            mlp.mu[j] = (float) d["mu"][j].get<double>();
            mlp.sd[j] = (float) d["sd"][j].get<double>();
        }
        for (int i = 0; i < 32; ++i) {
            mlp.b1[i] = (float) d["b1"][i].get<double>();
            for (int j = 0; j < 24; ++j) mlp.w1[i][j] = (float) d["w1"][i][j].get<double>();
        }
        for (int i = 0; i < 16; ++i) {
            mlp.b2[i] = (float) d["b2"][i].get<double>();
            for (int j = 0; j < 32; ++j) mlp.w2[i][j] = (float) d["w2"][i][j].get<double>();
        }
        const auto & w3j = d["w3"];
        if (w3j.is_array() && !w3j.empty() && w3j[0].is_array()) {
            for (int j = 0; j < 16; ++j) mlp.w3[j] = (float) w3j[0][j].get<double>();
        } else {
            for (int j = 0; j < 16; ++j) mlp.w3[j] = (float) w3j[j].get<double>();
        }
        const auto & b3j = d["b3"];
        mlp.b3          = (float) (b3j.is_array() ? b3j[0].get<double>() : b3j.get<double>());
        mlp.threshold   = (float) d.value("threshold", 0.90);
        mlp.min_fire_t  = d.value("min_fire_t", 12288);
        mlp.eval_stride = d.value("stride_eval_tokens", 128);
        mlp.consec_k    = d.value("consec_k_at_128", 12);
        mlp.profile     = profile;
        mlp.loaded      = true;
        return true;
    } catch (...) {
        return false;
    }
}

struct GenerateParams {
    float       temp                  = 1.0f;
    float       top_p                 = 0.95f;
    int32_t     top_k                 = 20;
    float       presence_penalty      = 0.0f;
    uint32_t    seed                  = 42u;
    llama_seq_id seq_id               = 0;
    std::string loop_breaker_mode     = "off";
    std::string loop_breaker_profile  = "pooled_multilang";
    std::string micro_loop_mode       = "off"; // off | monitor_only | nudge_close_think
    const kvlink::MicroLoopMLP * mlp  = nullptr;
    std::string trace_bin_path;
    std::string nudge_text;
    bool        stream_tokens         = false;
    bool        include_loop_telemetry = false;
    kvlink::WaitForkGovernorConfig wait_gov_cfg;
};

struct GenerateStats {
    double                           gen_ms         = 0.0;
    int32_t                          lb_triggers    = 0;
    int32_t                          lb_at_token    = -1;
    kvlink::MicroLoopTelemetry       ml_tel;
    kvlink::WaitForkGovernorTelemetry wait_tel;
};

static json loop_telemetry_to_json(const GenerateStats & gs, const GenerateParams & gp) {
    json j = {
        {"micro_loop_mode", gp.micro_loop_mode},
        {"loop_breaker_mode", gp.loop_breaker_mode},
        {"profile", gp.loop_breaker_profile},
        {"p_loop_max", gs.ml_tel.p_max},
        {"p_loop_last", gs.ml_tel.p_last},
        {"consec_max", gs.ml_tel.consec_max},
        {"evals", gs.ml_tel.evals},
        {"fired", gs.ml_tel.fired || gs.lb_triggers > 0},
        {"fired_at_token", gs.ml_tel.fired ? gs.ml_tel.fired_at_token : gs.lb_at_token},
        {"reason", gs.ml_tel.fired ? gs.ml_tel.reason : (gs.lb_triggers > 0 ? gp.loop_breaker_mode : "")},
        {"think_tokens", gs.ml_tel.think_tokens},
        {"trace_steps", gs.ml_tel.trace_steps},
        {"wait_governor_enabled", gp.wait_gov_cfg.enabled},
        {"wait_gov_opportunities", gs.wait_tel.opportunities},
        {"wait_gov_interventions", gs.wait_tel.interventions},
        {"wait_gov_spared", gs.wait_tel.spared_high_conviction}
    };
    if (gs.ml_tel.has_phase1_2k) {
        j["phase1_nov8_2k"] = gs.ml_tel.phase1_nov8_2k;
        j["phase1_h20_2k"]  = gs.ml_tel.phase1_h20_2k;
    }
    if (gs.ml_tel.has_phase1_4k) {
        j["phase1_nov8_4k"] = gs.ml_tel.phase1_nov8_4k;
        j["phase1_h20_4k"]  = gs.ml_tel.phase1_h20_4k;
    }
    return j;
}

static std::string generate_toks(
        llama_context             * ctx,
        const llama_vocab         * vocab,
        int32_t                     start_pos,
        int32_t                     max_new,
        const GenerateParams      & gp,
        const std::unordered_set<int32_t> & newline_ids,
        const std::vector<int32_t>        & wait_ids,
        std::vector<llama_token>  & out_toks,
        GenerateStats             & out_stats) {
    out_toks.clear();
    out_toks.reserve(4096);
    out_stats = GenerateStats{};

    const auto close_think_toks = tokenize_text(vocab, "</think>", false, true);
    const bool lb_severe  = (gp.loop_breaker_mode == "severe_only");
    const bool lb_enabled = (gp.loop_breaker_mode == "soft_nudge" || gp.loop_breaker_mode == "nudge_close_think" || lb_severe);
    const bool ml_active  = (gp.micro_loop_mode == "nudge_close_think");
    const bool ml_track   = ml_active || (gp.micro_loop_mode == "monitor_only") || gp.include_loop_telemetry || !gp.trace_bin_path.empty();

    kvlink::MicroLoopMonitor ml_mon;
    ml_mon.reset(gp.mlp);
    kvlink::WaitForkGovernor wait_gov;
    wait_gov.reset(gp.wait_gov_cfg, newline_ids, wait_ids);

    std::ofstream trace_out;
    if (!gp.trace_bin_path.empty()) {
        trace_out.open(gp.trace_bin_path, std::ios::binary);
    }

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    bool seen_close_think = false;
    llama_token prev_tok  = -1;

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    if (gp.presence_penalty > 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_penalties(n_vocab, 512, 1.0f, 0.0f, gp.presence_penalty));
    }
    if (gp.temp <= 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        if (gp.top_k > 0) llama_sampler_chain_add(smpl, llama_sampler_init_top_k(gp.top_k));
        if (gp.top_p > 0.0f && gp.top_p < 1.0f) llama_sampler_chain_add(smpl, llama_sampler_init_top_p(gp.top_p, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(gp.temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(gp.seed));
    }

    const auto t0 = steady_clock::now();
    llama_batch batch = llama_batch_init(1, 0, 1);
    int32_t cur_step  = 0;

    while (cur_step < max_new) {
        float * logits = llama_get_logits_ith(ctx, -1);

        // R1-0 Opt-In Conditional Newline Wait-Fork Governor (mutates live logits in-place before sampling)
        if (gp.wait_gov_cfg.enabled && !seen_close_think && logits) {
            wait_gov.apply_to_logits(logits, n_vocab, (int32_t) prev_tok, ml_mon.reasoning_tokens, seen_close_think);
        }

        const llama_token tok = llama_sampler_sample(smpl, ctx, -1);

        // Capture H_top20 / top1_p / top1_gap stats before advancing KV decode
        float h20 = 0.0f, clp = 0.0f, t1p = 1.0f, gap = 10.0f;
        if (ml_track && !seen_close_think && logits) {
            kvlink::compute_logits_top20_stats(logits, n_vocab, (int32_t) tok, h20, clp, t1p, gap);
        }

        llama_sampler_accept(smpl, tok);
        if (llama_vocab_is_eog(vocab, tok)) break;
        out_toks.push_back(tok);
        prev_tok = tok;

        if (gp.stream_tokens) {
            const std::string piece = detokenize_one_token_special(vocab, tok);
            if (!piece.empty()) {
                emit_json({{"type", "token"}, {"step", cur_step}, {"delta", piece}});
            }
        }

        if (ml_track && !seen_close_think && trace_out.is_open()) {
            kvlink::TraceStepBin rec{(int32_t) tok, h20, clp, t1p, gap};
            trace_out.write(reinterpret_cast<const char *>(&rec), sizeof(rec));
            ml_mon.tel.trace_steps++;
        }

        batch.n_tokens     = 1;
        batch.token[0]     = tok;
        batch.pos[0]       = start_pos + cur_step;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = gp.seq_id;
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

        // 1. 5.25 KiB MicroLoopMLP + Phase-1 2k/4k + VERBATIM_MIN_TOKENS=24576 monitor
        if (ml_track && !seen_close_think) {
            const bool ml_fired = ml_mon.observe((int32_t) tok, h20, clp, t1p, gap);
            if (ml_fired && ml_active && out_stats.lb_triggers == 0) {
                const std::string close_inj = gp.nudge_text.empty() ? "\n</think>\n" : gp.nudge_text;
                auto inj = tokenize_text(vocab, close_inj, false, true);
                if (!inj.empty() && cur_step + (int32_t) inj.size() + 16 < max_new) {
                    if (!decode_tokens_at(ctx, inj, start_pos + cur_step, 512, gp.seq_id)) break;
                    for (llama_token itok : inj) {
                        llama_sampler_accept(smpl, itok);
                        out_toks.push_back(itok);
                        if (gp.stream_tokens) {
                            const std::string piece = detokenize_one_token_special(vocab, itok);
                            if (!piece.empty()) emit_json({{"type", "token"}, {"step", cur_step}, {"delta", piece}});
                        }
                    }
                    out_stats.lb_at_token = cur_step;
                    cur_step += (int32_t) inj.size();
                    out_stats.lb_triggers = 1;
                    seen_close_think = true;
                }
            }
        }

        // 2. Heuristic Loop-Breaker (feature-flagged, unified VERBATIM_MIN_TOKENS = 24,576 for severe_only)
        const size_t lb_min_toks = lb_severe ? (size_t) kvlink::VERBATIM_MIN_TOKENS : 48u;
        const size_t lb_stride   = lb_severe ? 16u : 8u;
        if (lb_enabled && !seen_close_think && out_stats.lb_triggers == 0 &&
            out_toks.size() >= lb_min_toks && (out_toks.size() % lb_stride == 0)) {
            const bool is_loop = lb_severe
                ? has_token_ngram_loop(out_toks, 24, 6, 1024)
                : has_token_ngram_loop(out_toks, 10, 4, 512);
            if (is_loop) {
                std::string nudge = gp.nudge_text;
                if (nudge.empty()) {
                    nudge = (gp.loop_breaker_mode == "nudge_close_think")
                        ? "\nI have enough context from the mounted files; I should finalize my answer now.\n</think>\n"
                        : "\nI am repeating myself; let me review the mounted context once and move directly to the final answer.\n";
                }
                auto inj = tokenize_text(vocab, nudge, false, true);
                if (!inj.empty() && cur_step + (int32_t) inj.size() + 16 < max_new) {
                    if (!decode_tokens_at(ctx, inj, start_pos + cur_step, 512, gp.seq_id)) break;
                    for (llama_token itok : inj) {
                        llama_sampler_accept(smpl, itok);
                        out_toks.push_back(itok);
                        if (gp.stream_tokens) {
                            const std::string piece = detokenize_one_token_special(vocab, itok);
                            if (!piece.empty()) emit_json({{"type", "token"}, {"step", cur_step}, {"delta", piece}});
                        }
                    }
                    out_stats.lb_at_token = cur_step;
                    cur_step += (int32_t) inj.size();
                    out_stats.lb_triggers = 1;
                    if (gp.loop_breaker_mode == "nudge_close_think") seen_close_think = true;
                }
            }
        }
    }

    out_stats.gen_ms   = ms_since(t0);
    out_stats.ml_tel   = ml_mon.tel;
    out_stats.wait_tel = wait_gov.tel;
    if (trace_out.is_open()) trace_out.close();
    llama_batch_free(batch);
    llama_sampler_free(smpl);
    return detokenize_tokens_special(vocab, out_toks);
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;       // Required: pass --model <path/to/model.gguf>
    int32_t reader_n_ctx   = 131072;
    int32_t writer_n_ctx   = 65536;
    int32_t n_batch        = 2048;
    std::string kv_type_str       = "q8_0";
    std::string nvme_offload_dir; // Empty = SSD=OFF default (matches Helios Phase 3B!)
    double      max_write_gb_day  = 20.0;
    double      ram_floor_gib     = 0.0;
    bool        ram_floor_given   = false; // not given: this computer's floor
    std::string default_mlp_path;
    std::string mlp_pack_dir;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--n-ctx" && i + 1 < argc) reader_n_ctx = std::atoi(argv[++i]);
        else if (a == "--writer-ctx" && i + 1 < argc) writer_n_ctx = std::atoi(argv[++i]);
        else if (a == "--n-batch" && i + 1 < argc) n_batch = std::atoi(argv[++i]);
        else if (a == "--kv-type" && i + 1 < argc) kv_type_str = argv[++i];
        else if (a == "--nvme-offload-dir" && i + 1 < argc) nvme_offload_dir = argv[++i];
        else if (a == "--max-write-gb-per-day" && i + 1 < argc) max_write_gb_day = std::atof(argv[++i]);
        else if (a == "--ram-floor-gib" && i + 1 < argc) { ram_floor_gib = std::atof(argv[++i]); ram_floor_given = true; }
        else if (a == "--micro-loop-weights" && i + 1 < argc) default_mlp_path = argv[++i];
        else if (a == "--micro-loop-pack-dir" && i + 1 < argc) mlp_pack_dir = argv[++i];
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "ERROR: --model <path/to/model.gguf> is required.\n");
        return 2;
    }

    ggml_type kv_dtype = GGML_TYPE_Q8_0;
    if (kv_type_str == "f16" || kv_type_str == "fp16") kv_dtype = GGML_TYPE_F16;
    else if (kv_type_str == "bf16") kv_dtype = GGML_TYPE_BF16;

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

    const int cpu_threads = kvlink::brick_threads(8);
    auto make_ctx = [&](int32_t n_ctx, int32_t n_seq_max) -> llama_context * {
        auto cparams = llama_context_default_params();
        cparams.n_ctx           = (uint32_t) n_ctx;
        cparams.n_batch         = (uint32_t) n_batch;
        cparams.n_ubatch        = (uint32_t) n_batch;
        cparams.n_seq_max       = (uint32_t) n_seq_max;
        cparams.kv_unified      = true;
        cparams.type_k          = kv_dtype;
        cparams.type_v          = kv_dtype;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cparams.n_threads       = cpu_threads;
        cparams.n_threads_batch = cpu_threads;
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

    // Pre-resolve newline and Wait/Hold token IDs dynamically for R1-0 WaitForkGovernor
    std::unordered_set<int32_t> newline_ids;
    for (const char * s : {"\n", "\n\n", "\n\n\n", "\r\n"}) {
        auto ts = tokenize_text(vocab, s, false, false);
        if (ts.size() == 1) newline_ids.insert((int32_t) ts[0]);
    }
    std::vector<int32_t> wait_ids;
    {
        std::unordered_set<int32_t> seen_w;
        for (const char * s : {"Wait", " Wait", "Hold", " Hold", "wait", " wait"}) {
            auto ts = tokenize_text(vocab, s, false, false);
            if (ts.size() == 1 && seen_w.insert((int32_t) ts[0]).second) {
                wait_ids.push_back((int32_t) ts[0]);
            }
        }
    }

    // Micro-loop MLP weight cache (supports hot-swappable per-language profiles!)
    std::unordered_map<std::string, kvlink::MicroLoopMLP> mlp_cache;
    if (!default_mlp_path.empty()) {
        kvlink::MicroLoopMLP m;
        if (load_micro_mlp_json(m, default_mlp_path, "default")) {
            mlp_cache.emplace(default_mlp_path, std::move(m));
        }
    }
    auto resolve_mlp = [&](const std::string & path) -> const kvlink::MicroLoopMLP * {
        const std::string p = path.empty() ? default_mlp_path : path;
        if (p.empty()) return nullptr;
        auto it = mlp_cache.find(p);
        if (it != mlp_cache.end()) return &it->second;
        kvlink::MicroLoopMLP m;
        if (!load_micro_mlp_json(m, p, p)) return nullptr;
        return &mlp_cache.emplace(p, std::move(m)).first->second;
    };

    auto normalize_loop_profile = [](const std::string & raw) -> std::string {
        if (raw.empty() || raw == "auto" || raw == "pooled_multilang") return "pooled_multilang";
        if (raw == "js-ts" || raw == "javascript") return "javascript";
        if (raw == "python" || raw == "rust" || raw == "v1") return raw;
        return "pooled_multilang";
    };
    auto resolve_mlp_for_profile = [&](const std::string & explicit_path, const std::string & profile) -> const kvlink::MicroLoopMLP * {
        if (!explicit_path.empty()) {
            return resolve_mlp(explicit_path);
        }
        if (!mlp_pack_dir.empty()) {
            const std::vector<std::string> candidates = {
                mlp_pack_dir + "/" + profile + ".json",
                mlp_pack_dir + "/specialist_" + profile + "_combined.json",
                mlp_pack_dir + "/specialist_" + profile + ".json",
                mlp_pack_dir + "/pooled_multilang.json"
            };
            for (const auto & cand : candidates) {
                struct stat st{};
                if (stat(cand.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                    if (const auto * ptr = resolve_mlp(cand)) return ptr;
                }
            }
        }
        return resolve_mlp("");
    };
    struct BrickEntry {
        llama_kv_brick * ptr          = nullptr; // null if evicted to nvme-only
        std::string      tier         = "ram";   // "ram" | "nvme"
        std::string      nvme_path;
        std::string      format       = "live";  // "live" | "kvb3" | "kvb1"
        uint32_t         n_tokens     = 0;
        uint32_t         orig_pos_offset = 0;
        uint64_t         ram_bytes    = 0;
        uint64_t         disk_bytes   = 0;
        bool             state_stripped = false;
        bool             immutable    = true;
        double           build_ms     = 1.0;
        uint64_t         access_count = 1;
        double           gdsf_h       = 0.0;
        std::string      primer_hash_hex;
    };

    uint32_t primer_len = 0;
    llama_kv_brick * b0_brick      = nullptr;
    llama_kv_brick * primer_recr_s = nullptr;
    std::unordered_map<std::string, BrickEntry> bricks;
    double gdsf_clock_h = 0.0;
    const uint64_t ram_floor_bytes = ram_floor_given ? kvlink::ram_floor_bytes_from_gib(ram_floor_gib)
                                                     : kvlink::host_ram_floor_bytes();
    const std::string ram_floor_msg = kvlink::ram_floor_message(ram_floor_bytes);
    kvlink::RollingTbwLedger tbw_ledger;
    tbw_ledger.cap_bytes = (max_write_gb_day > 0.0)
        ? (uint64_t) (max_write_gb_day * 1024.0 * 1024.0 * 1024.0)
        : 0ULL;

    std::unordered_map<std::string, llama_adapter_lora *> loras;
    std::string active_reader_lora;
    float active_reader_lora_scale = 0.0f;
    std::vector<std::string> seq0_manifest;
    uint32_t seq0_cursor = 0;
    uint64_t b0_version  = 0;

    auto refresh_entry_meta = [&](BrickEntry & e) {
        if (!e.ptr) {
            e.ram_bytes = 0;
            return;
        }
        llama_kv_brick_meta m{};
        if (llama_kv_brick_get_meta(e.ptr, &m)) {
            e.n_tokens        = m.n_tokens;
            e.orig_pos_offset = m.orig_pos_offset;
            e.ram_bytes       = m.total_ram_bytes;
            e.state_stripped  = m.state_stripped;
            if (!kvlink::is_all_zero16(m.primer_hash)) {
                e.primer_hash_hex = kvlink::bytes16_to_hex(m.primer_hash);
            }
        }
    };

    auto enforce_ram_floor_gdsf = [&](uint64_t incoming_bytes, const std::string & protect_id) -> bool {
        const uint64_t mem_avail = kvlink::read_host_mem_available_bytes();
        if (mem_avail >= ram_floor_bytes + incoming_bytes) return true;
        const uint64_t shortfall = (ram_floor_bytes + incoming_bytes) - mem_avail;

        std::vector<kvlink::GdsfCandidate> cands;
        for (const auto & kv : bricks) {
            if (kv.first == protect_id || kv.second.tier != "ram" || !kv.second.ptr) continue;
            cands.push_back({kv.first, std::max<uint64_t>(kv.second.ram_bytes, 1u),
                             kv.second.build_ms, kv.second.access_count, kv.second.gdsf_h, false});
        }
        auto ev = kvlink::select_gdsf_victims(cands, gdsf_clock_h, shortfall);
        gdsf_clock_h = ev.next_clock_h;
        for (const auto & vid : ev.victim_ids) {
            auto it = bricks.find(vid);
            if (it == bricks.end()) continue;
            if (it->second.ptr) {
                llama_kv_brick_free(it->second.ptr);
                it->second.ptr = nullptr;
                it->second.ram_bytes = 0;
            }
            if (!it->second.nvme_path.empty()) {
                it->second.tier = "nvme"; // Preserves nvme_path + format (no KVB3 reload mismatch!)
            } else {
                bricks.erase(it);
            }
        }
        return (mem_avail + ev.freed_bytes) >= (ram_floor_bytes + incoming_bytes);
    };

    // L1 Checkpointed In-Place Resident Repo state on reader_ctx seq 0
    struct ResidentSlot {
        std::string      id;
        uint32_t         slot_start  = 0;
        uint32_t         slot_end    = 0;
        uint32_t         code_tokens = 0;
        bool             evicted     = false;
        llama_kv_brick * prev_s      = nullptr;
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

    auto round_up_4 = [](size_t n) -> size_t { return (n + 3u) & ~size_t(3u); };

    llama_token nl_tok = 198;
    {
        auto nlt = tokenize_text(vocab, "\n", false, false);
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
        active_reader_lora       = path;
        active_reader_lora_scale = sc;
        reader_ctx_lora_tainted  = true;
        return true;
    };

    auto parse_gen_params = [&](const json & req, llama_seq_id seq_id) -> GenerateParams {
        GenerateParams gp;
        gp.temp                   = req.value("temp", 1.0f);
        gp.top_p                  = req.value("top_p", 0.95f);
        gp.top_k                  = req.value("top_k", 20);
        gp.presence_penalty       = req.value("presence_penalty", 0.0f);
        gp.seed                   = req.value("seed", 42u);
        gp.seq_id                 = seq_id;
        gp.loop_breaker_mode      = req.value("loop_breaker_mode", "off");
        const std::string raw_prof = req.contains("loop_breaker_profile")
            ? req.value("loop_breaker_profile", "")
            : req.value("loop_detector_profile", "");
        gp.loop_breaker_profile   = normalize_loop_profile(raw_prof);
        gp.micro_loop_mode        = req.value("micro_loop_mode", "off");
        gp.mlp                    = resolve_mlp_for_profile(req.value("micro_loop_weights", ""), gp.loop_breaker_profile);
        gp.trace_bin_path         = req.value("trace_bin_path", "");
        gp.nudge_text             = req.value("nudge_text", "");
        gp.stream_tokens          = req.value("stream_tokens", false);
        gp.include_loop_telemetry = req.value("include_loop_telemetry", false);
        if (req.contains("wait_governor") && req["wait_governor"].is_object()) {
            const auto & wg = req["wait_governor"];
            gp.wait_gov_cfg.enabled      = wg.value("enabled", false);
            gp.wait_gov_cfg.min_tokens   = wg.value("min_tokens", 2048);
            gp.wait_gov_cfg.max_raw_prob = wg.value("max_raw_prob", 0.80f);
            gp.wait_gov_cfg.logit_bias   = wg.value("logit_bias", -2.0f);
        } else {
            gp.wait_gov_cfg.enabled      = req.value("wait_governor_enabled", false);
        }
        return gp;
    };

    kvlink_cuda_device_caps cuda_caps{};
    kvlink_cuda_query_caps(&cuda_caps);

    emit_json({
        {"ok", true},
        {"event", "ready"},
        {"model", model_path},
        {"load_ms", load_ms},
        {"writer_n_ctx", writer_n_ctx},
        {"reader_n_ctx", reader_n_ctx},
        {"kv_type", kv_type_str},
        {"cpu_threads", cpu_threads},
        {"hard_min_max_new", HARD_MIN_MAX_NEW},
        {"hard_min_primer", HARD_MIN_PRIMER},
        {"ssd_offload_enabled", !nvme_offload_dir.empty()},
        {"ram_floor_bytes", ram_floor_bytes},
        {"tbw_cap_bytes", tbw_ledger.cap_bytes},
        {"cuda_fastpath_available", cuda_caps.available},
        {"cuda_sm_version", cuda_caps.sm_version},
        {"cuda_is_blackwell", cuda_caps.is_blackwell}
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
        } else if (op == "list_bricks") {
            json arr = json::array();
            uint64_t total_ram = 0, total_disk = 0;
            size_t n_ram = 0, n_nvme = 0;
            for (const auto & kv : bricks) {
                const auto & e = kv.second;
                if (e.tier == "ram") { n_ram++; total_ram += e.ram_bytes; }
                else { n_nvme++; total_disk += e.disk_bytes; }
                arr.push_back({
                    {"brick_id", kv.first},
                    {"tier", e.tier},
                    {"format", e.format},
                    {"n_tokens", e.n_tokens},
                    {"orig_pos_offset", e.orig_pos_offset},
                    {"ram_bytes", e.ram_bytes},
                    {"disk_bytes", e.disk_bytes},
                    {"vram_bytes", 0},
                    {"state_stripped", e.state_stripped},
                    {"immutable", e.immutable},
                    {"build_ms", e.build_ms},
                    {"access_count", e.access_count},
                    {"gdsf_h", e.gdsf_h},
                    {"nvme_path", e.nvme_path},
                    {"primer_hash", e.primer_hash_hex}
                });
            }
            const double now_s = epoch_now_sec();
            emit_json({
                {"ok", true},
                {"op", "list_bricks"},
                {"bricks", arr},
                {"arena", {
                    {"ram_bricks", n_ram},
                    {"nvme_bricks", n_nvme},
                    {"total_bricks", bricks.size()},
                    {"total_ram_bytes", total_ram},
                    {"total_disk_bytes", total_disk},
                    {"ram_floor_bytes", ram_floor_bytes},
                    {"mem_available_bytes", kvlink::read_host_mem_available_bytes()},
                    {"ssd_offload_enabled", !nvme_offload_dir.empty()},
                    {"tbw_24h_bytes", tbw_ledger.total_24h_bytes(now_s)},
                    {"tbw_cap_bytes", tbw_ledger.cap_bytes},
                    {"gdsf_clock_h", gdsf_clock_h},
                    {"primer_tokens", primer_len},
                    {"resident_tokens", res_repo_end},
                    {"resident_slots", res_slots.size()},
                    {"reader_n_ctx", reader_n_ctx},
                    {"writer_n_ctx", writer_n_ctx},
                    {"active_lora", active_reader_lora},
                    {"active_lora_scale", active_reader_lora_scale},
                    {"cuda_fastpath_available", cuda_caps.available},
                    {"cuda_sm_version", cuda_caps.sm_version}
                }}
            });
        } else if (op == "set_primer") {
            const std::string text     = req.value("text", "");
            const bool keep_b0         = req.value("keep_b0", true);
            const bool align_kpool4    = req.value("align_kpool4", true);
            const std::string pad_mode = req.value("pad_mode", "bpe_valid");
            const bool use_bpe_valid   = (pad_mode != "legacy_nl");
            auto toks = tokenize_text(vocab, text, true, true);
            if (align_kpool4) {
                bpe_valid_pad_tokens(vocab, toks, round_up_4(toks.size()), nl_tok, use_bpe_valid);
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
            const std::string id       = req.value("id", "");
            const std::string text     = req.value("text", "");
            const bool align_kpool4    = req.value("align_kpool4", true);
            const std::string pad_mode = req.value("pad_mode", "bpe_valid");
            const bool use_bpe_valid   = (pad_mode != "legacy_nl");
            const bool immutable       = req.value("immutable", true);
            auto toks = tokenize_text(vocab, text, false, false);
            if (id.empty() || toks.empty()) {
                emit_json({{"ok", false}, {"error", "empty id or brick text"}});
                continue;
            }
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
            llama_kv_brick_meta meta{};
            llama_kv_brick_get_meta(br, &meta);
            if (!enforce_ram_floor_gdsf(meta.total_ram_bytes, id)) {
                llama_kv_brick_free(br);
                emit_json({{"ok", false}, {"http_status", 507}, {"error", ram_floor_msg}});
                continue;
            }
            auto it = bricks.find(id);
            if (it != bricks.end() && it->second.ptr) {
                llama_kv_brick_free(it->second.ptr);
            }
            BrickEntry entry;
            entry.ptr        = br;
            entry.tier       = "ram";
            entry.format     = "live";
            entry.immutable  = immutable;
            entry.build_ms   = std::max(c_ms, 1.0);
            entry.gdsf_h     = gdsf_clock_h;
            refresh_entry_meta(entry);
            bricks[id] = std::move(entry);

            const uint64_t whash = llama_kv_bricks_kv_span_hash(writer_ctx, 0, primer_len);
            const uint64_t bhash = llama_kv_bricks_kv_span_hash(writer_ctx, primer_len, (uint32_t) toks.size());
            emit_json({
                {"ok", true},
                {"op", "compile_brick"},
                {"id", id},
                {"tokens", toks.size()},
                {"ram_bytes", meta.total_ram_bytes},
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
                if (it->second.ptr) llama_kv_brick_free(it->second.ptr);
                bricks.erase(it);
                existed = true;
            }
            emit_json({{"ok", true}, {"op", "free_brick"}, {"id", id}, {"existed", existed}});
        } else if (op == "evict_bricks") {
            const bool evict_all   = req.value("all", false);
            const std::string pfx  = req.value("prefix", "");
            const bool del_files   = req.value("delete_files", false);
            std::unordered_set<std::string> targets;
            for (const auto & jid : req.value("brick_ids", json::array())) {
                targets.insert(jid.get<std::string>());
            }
            json evicted = json::array();
            uint64_t freed_ram = 0;
            for (auto it = bricks.begin(); it != bricks.end(); ) {
                const bool match = evict_all ||
                    (!pfx.empty() && it->first.rfind(pfx, 0) == 0) ||
                    (targets.count(it->first) > 0);
                if (match) {
                    if (it->second.ptr) {
                        freed_ram += it->second.ram_bytes;
                        llama_kv_brick_free(it->second.ptr);
                        it->second.ptr = nullptr;
                    }
                    if (del_files && !it->second.nvme_path.empty()) {
                        std::remove(it->second.nvme_path.c_str());
                    }
                    evicted.push_back(it->first);
                    it = bricks.erase(it);
                } else {
                    ++it;
                }
            }
            seq0_manifest.clear();
            emit_json({{"ok", true}, {"op", "evict_bricks"}, {"evicted", evicted}, {"freed_ram_bytes", freed_ram}});
        } else if (op == "save_brick") {
            const std::string id     = req.value("id", "");
            const std::string path   = req.value("path", "");
            const std::string fmt    = req.value("format", "kvb3"); // default KVB3 (fixes KVB1 orig_pos_offset/recr_b bugs!)
            const bool strip_state   = req.value("strip_state", false);
            const bool include_recr  = req.value("include_recr_b", !strip_state);
            auto it = bricks.find(id);
            if (it == bricks.end() || !it->second.ptr || path.empty()) {
                emit_json({{"ok", false}, {"error", "unknown/offloaded brick or empty path"}});
                continue;
            }
            const double now_s = epoch_now_sec();
            if (!tbw_ledger.can_write(it->second.ram_bytes, now_s)) {
                emit_json({{"ok", false}, {"http_status", 429}, {"error", "24h SSD TBW write budget exceeded"}});
                continue;
            }
            uint64_t out_bytes = 0;
            const auto t0 = steady_clock::now();
            bool ok = false;
            if (fmt == "kvb1") {
                ok = llama_kv_brick_save_compact(it->second.ptr, path.c_str(), include_recr, false, &out_bytes);
            } else {
                llama_kv_brick_kvb3_save_params sp{};
                sp.strip_state  = !include_recr;
                sp.idx_k_first  = true;
                sp.encoding_id  = kvlink::KVB3_ENCODING_LLAMA;
                sp.align_tokens = 4u;
                kvlink::hex_to_bytes16(req.value("model_arch_id", ""), sp.model_arch_id);
                kvlink::hex_to_bytes16(req.value("primer_hash", ""),   sp.primer_hash);
                kvlink::hex_to_bytes16(req.value("params_hash", ""),   sp.params_hash);
                kvlink::hex_to_bytes16(req.value("content_hash", ""),  sp.content_hash);
                ok = llama_kv_brick_save_kvb3(it->second.ptr, path.c_str(), &sp, &out_bytes);
            }
            if (!ok) {
                emit_json({{"ok", false}, {"error", "failed to save brick as " + fmt}});
                continue;
            }
            tbw_ledger.record_write(out_bytes, now_s);
            it->second.nvme_path  = path;
            it->second.disk_bytes = out_bytes;
            it->second.format     = (fmt == "kvb1") ? "kvb1" : "kvb3";
            emit_json({
                {"ok", true}, {"op", "save_brick"}, {"id", id}, {"path", path},
                {"brick_format", it->second.format}, {"bytes", out_bytes},
                {"state_stripped", !include_recr}, {"save_ms", ms_since(t0)}
            });
        } else if (op == "load_brick" || op == "register_kvb3") {
            const std::string id   = req.value("id", req.value("brick_id", ""));
            const std::string path = req.value("path", req.value("kvb3_path", ""));
            const bool is_reg_kvb3 = (op == "register_kvb3");
            if (id.empty() || path.empty()) {
                emit_json({{"ok", false}, {"http_status", 400}, {"error", "empty id or path"}});
                continue;
            }
            struct stat st{};
            const uint64_t file_bytes = (stat(path.c_str(), &st) == 0 && st.st_size > 0) ? (uint64_t) st.st_size : 0;
            bool is_kvb3 = false;
            {
                std::ifstream mf(path, std::ios::binary);
                char magic8[8] = {};
                if (mf && mf.read(magic8, 8) && std::memcmp(magic8, "KVB3\0\0\0\0", 8) == 0) {
                    is_kvb3 = true;
                }
            }
            if (is_reg_kvb3 && !is_kvb3) {
                emit_json({{"ok", false}, {"http_status", 400}, {"error", "register_kvb3 requires valid KVB3 v3.0 file"}});
                continue;
            }
            if (!enforce_ram_floor_gdsf(file_bytes, id)) {
                emit_json({{"ok", false}, {"http_status", 507}, {"error", ram_floor_msg}});
                continue;
            }

            llama_kv_brick * br = nullptr;
            llama_kv_brick_kvb3_load_stats kst{};
            double total_load_ms = 0.0;

            if (is_kvb3) {
                llama_kv_brick_kvb3_load_params lp{};
                lp.allow_o_direct       = req.value("allow_o_direct", true);
                lp.require_identity     = req.value("require_identity", false);
                lp.expected_encoding_id = req.value("expected_encoding_id", is_reg_kvb3 ? kvlink::KVB3_ENCODING_LLAMA : 0u);
                const std::string exp_arch   = req.value("model_arch_id", "");
                const std::string exp_primer = req.value("primer_hash", req.value("primer_hash_hex", ""));
                const std::string exp_params = req.value("params_hash", "");
                if (!exp_arch.empty())   lp.check_model_arch = kvlink::hex_to_bytes16(exp_arch,   lp.expected_model_arch_id);
                if (!exp_primer.empty()) lp.check_primer     = kvlink::hex_to_bytes16(exp_primer, lp.expected_primer_hash);
                if (!exp_params.empty()) lp.check_params     = kvlink::hex_to_bytes16(exp_params, lp.expected_params_hash);

                br = llama_kv_brick_load_kvb3_ex(path.c_str(), &lp, &kst);
                total_load_ms = kst.read_ms + kst.verify_ms;
                if (!br) {
                    const int http_code = (kst.status == kvlink::KVB3_STATUS_IDENTITY_MISMATCH) ? 409 : 400;
                    emit_json({
                        {"ok", false}, {"http_status", http_code},
                        {"status_code", kst.status},
                        {"error", http_code == 409 ? "KVB3 identity mismatch" : "KVB3 corrupt or unreadable"}
                    });
                    continue;
                }
                if (req.value("state_stripped", false)) {
                    llama_kv_brick_strip_recr_state(br);
                }
            } else {
                br = llama_kv_brick_load(path.c_str(), &total_load_ms);
                if (!br) {
                    emit_json({{"ok", false}, {"http_status", 400}, {"error", "llama_kv_brick_load failed: " + path}});
                    continue;
                }
            }

            auto it = bricks.find(id);
            if (it != bricks.end() && it->second.ptr) llama_kv_brick_free(it->second.ptr);
            BrickEntry entry;
            entry.ptr        = br;
            entry.tier       = "ram";
            entry.nvme_path  = path;
            entry.disk_bytes = file_bytes;
            entry.format     = is_kvb3 ? "kvb3" : "kvb1";
            entry.immutable  = true;
            entry.build_ms   = std::max(total_load_ms, 1.0);
            entry.gdsf_h     = gdsf_clock_h;
            refresh_entry_meta(entry);
            bricks[id] = std::move(entry);
            const auto & saved = bricks[id];

            emit_json({
                {"ok", true},
                {"op", op},
                {"id", id},
                {"brick_id", id},
                {"path", path},
                {"tokens", saved.n_tokens},
                {"orig_pos_offset", saved.orig_pos_offset},
                {"bytes", file_bytes},
                {"ram_bytes", saved.ram_bytes},
                {"load_ms", total_load_ms},
                {"read_ms", is_kvb3 ? kst.read_ms : total_load_ms},
                {"verify_ms", is_kvb3 ? kst.verify_ms : 0.0},
                {"upload_ms", 0.0},
                {"io_mode", is_kvb3 ? (kst.used_o_direct ? "o_direct" : "buffered") : "buffered"},
                {"brick_format", saved.format},
                {"header_crc_ok", is_kvb3 ? kst.header_crc_ok : false},
                {"payload_hash_ok", is_kvb3 ? kst.payload_hash_ok : false},
                {"identity_ok", is_kvb3 ? kst.identity_ok : true},
                {"idx_k_contiguous", is_kvb3 ? kst.idx_k_contiguous : false},
                {"idx_k_offset", is_kvb3 ? kst.idx_k_offset : 0},
                {"idx_k_bytes", is_kvb3 ? kst.idx_k_bytes : 0},
                {"state_stripped", saved.state_stripped}
            });
        } else if (op == "offload_bricks") {
            const std::string target = req.value("target", "ram");
            const bool immutable     = req.value("immutable", true);
            const bool strip_state   = req.value("strip_state", true);
            const bool drop_ram      = req.value("drop_ram", target == "nvme");
            if (target == "nvme") {
                if (nvme_offload_dir.empty()) {
                    emit_json({{"ok", false}, {"http_status", 403}, {"error", "SSD offload disabled (start daemon with --nvme-offload-dir)"}});
                    continue;
                }
                if (!immutable) {
                    emit_json({{"ok", false}, {"http_status", 400}, {"error", "NVMe offload requires immutable=true"}});
                    continue;
                }
            }
            const double now_s = epoch_now_sec();
            json results = json::array();
            uint64_t bytes_written = 0, bytes_freed = 0;
            bool failed = false;
            int fail_code = 400;
            std::string fail_msg;

            for (const auto & jid : req.value("brick_ids", json::array())) {
                const std::string bid = jid.get<std::string>();
                auto it = bricks.find(bid);
                if (it == bricks.end()) {
                    failed = true; fail_code = 404; fail_msg = "unknown brick: " + bid; break;
                }
                BrickEntry & e = it->second;
                if (target == "ram") {
                    if (e.ptr && strip_state && !e.state_stripped) {
                        bytes_freed += llama_kv_brick_strip_recr_state(e.ptr);
                        refresh_entry_meta(e);
                    }
                    results.push_back({{"brick_id", bid}, {"tier", e.tier}, {"state_stripped", e.state_stripped}, {"ram_bytes", e.ram_bytes}});
                } else if (target == "nvme") {
                    if (!e.ptr) {
                        results.push_back({{"brick_id", bid}, {"tier", e.tier}, {"already_offloaded", true}});
                        continue;
                    }
                    if (!tbw_ledger.can_write(e.ram_bytes, now_s)) {
                        failed = true; fail_code = 429; fail_msg = "24h SSD TBW cap exceeded"; break;
                    }
                    const std::string out_path = nvme_offload_dir + "/" + sanitize_filename_token(bid) + ".kvb3";
                    llama_kv_brick_kvb3_save_params sp{};
                    sp.strip_state  = strip_state;
                    sp.idx_k_first  = true;
                    sp.encoding_id  = kvlink::KVB3_ENCODING_LLAMA;
                    sp.align_tokens = 4u;
                    uint64_t written = 0;
                    if (!llama_kv_brick_save_kvb3(e.ptr, out_path.c_str(), &sp, &written)) {
                        failed = true; fail_code = 500; fail_msg = "failed writing KVB3 offload: " + out_path; break;
                    }
                    tbw_ledger.record_write(written, now_s);
                    bytes_written += written;
                    e.nvme_path  = out_path;
                    e.disk_bytes = written;
                    e.format     = "kvb3";
                    e.immutable  = true;
                    if (drop_ram) {
                        bytes_freed += e.ram_bytes;
                        llama_kv_brick_free(e.ptr);
                        e.ptr = nullptr;
                        e.ram_bytes = 0;
                        e.tier = "nvme";
                        e.state_stripped = strip_state;
                    }
                    results.push_back({{"brick_id", bid}, {"tier", e.tier}, {"nvme_path", out_path}, {"disk_bytes", written}, {"state_stripped", e.state_stripped}});
                }
            }
            if (failed) {
                emit_json({{"ok", false}, {"http_status", fail_code}, {"error", fail_msg}});
                continue;
            }
            emit_json({
                {"ok", true}, {"op", "offload_bricks"}, {"target", target},
                {"bytes_written", bytes_written}, {"bytes_freed", bytes_freed},
                {"tbw_24h_bytes", tbw_ledger.total_24h_bytes(now_s)},
                {"bricks", results}
            });
        } else if (op == "reload_bricks") {
            json results = json::array();
            bool failed = false;
            int fail_code = 400;
            std::string fail_msg;
            for (const auto & jid : req.value("brick_ids", json::array())) {
                const std::string bid = jid.get<std::string>();
                auto it = bricks.find(bid);
                if (it == bricks.end()) {
                    failed = true; fail_code = 404; fail_msg = "unknown brick: " + bid; break;
                }
                BrickEntry & e = it->second;
                if (e.tier == "ram" && e.ptr) {
                    e.access_count++;
                    e.gdsf_h = gdsf_clock_h;
                    results.push_back({{"brick_id", bid}, {"tier", "ram"}, {"already_loaded", true}});
                    continue;
                }
                if (e.nvme_path.empty()) {
                    failed = true; fail_code = 409; fail_msg = "brick has no backing file to reload: " + bid; break;
                }
                if (!enforce_ram_floor_gdsf(e.disk_bytes, bid)) {
                    failed = true; fail_code = 507; fail_msg = ram_floor_msg; break;
                }
                double load_ms = 0.0;
                llama_kv_brick * br = llama_kv_brick_load(e.nvme_path.c_str(), &load_ms);
                if (!br) {
                    failed = true; fail_code = 500; fail_msg = "failed reloading brick from " + e.nvme_path; break;
                }
                e.ptr = br;
                e.tier = "ram";
                e.access_count++;
                e.gdsf_h = gdsf_clock_h;
                refresh_entry_meta(e);
                results.push_back({{"brick_id", bid}, {"tier", "ram"}, {"load_ms", load_ms}, {"ram_bytes", e.ram_bytes}, {"state_stripped", e.state_stripped}});
            }
            if (failed) {
                emit_json({{"ok", false}, {"http_status", fail_code}, {"error", fail_msg}});
                continue;
            }
            emit_json({{"ok", true}, {"op", "reload_bricks"}, {"bricks", results}});
        } else if (op == "overwrite_span") {
            const uint32_t start_cell = req.value("start_cell", 0u);
            const std::string bid     = req.value("brick_id", req.value("id", ""));
            auto it = bricks.find(bid);
            if (it == bricks.end() || !it->second.ptr) {
                emit_json({{"ok", false}, {"http_status", 409}, {"error", "unknown or offloaded brick: " + bid}});
                continue;
            }
            llama_kv_brick_compose_stats cstats{};
            const auto t0 = steady_clock::now();
            if (!llama_kv_bricks_overwrite_span(reader_ctx, start_cell, it->second.ptr, &cstats)) {
                emit_json({{"ok", false}, {"error", "llama_kv_bricks_overwrite_span failed"}});
                continue;
            }
            it->second.access_count++;
            it->second.gdsf_h = gdsf_clock_h;
            emit_json({
                {"ok", true}, {"op", "overwrite_span"}, {"brick_id", bid},
                {"start_cell", start_cell}, {"tokens", cstats.total_tokens},
                {"kv_upload_ms", cstats.kv_upload_ms}, {"rope_shift_ms", cstats.rope_shift_ms},
                {"total_ms", ms_since(t0)}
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
                emit_json({{"ok", false}, {"http_status", 400}, {"error", "max_new violates 64k (65536) hard minimum standing order"}, {"max_new", max_new}});
                continue;
            }
            const bool include_b0          = req.value("include_b0", true);
            const bool use_seq_cp_pool     = req.value("use_seq_cp_pool", false);
            const std::string gdn_mode_req = req.value("gdn_compose_mode", "decay_blend");
            const float gdn_decay_gamma    = req.value("gdn_decay_gamma", 0.65f);
            const std::string binder_text  = req.value("binder_text", "");
            const std::string lora_path    = req.value("lora_path", "");
            const float lora_scale         = req.value("lora_scale", 1.0f);
            const bool capture_raw         = req.value("capture_raw_output", true);
            const bool allow_ctx_clamp     = req.value("allow_ctx_clamp", false);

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
            bool missing = false, offloaded_err = false;
            std::string bad_id;
            for (const auto & jid : req.value("brick_ids", json::array())) {
                const std::string id = jid.get<std::string>();
                auto it = bricks.find(id);
                if (it == bricks.end()) { missing = true; bad_id = id; break; }
                if (!it->second.ptr || it->second.tier != "ram") { offloaded_err = true; bad_id = id; break; }
                it->second.access_count++;
                it->second.gdsf_h = gdsf_clock_h;
                ptrs.push_back(it->second.ptr);
                mounted_labels.push_back(id);
                manifest_key.push_back(id);
                cursor += llama_kv_brick_n_tokens(it->second.ptr);
                brick_ends.push_back(cursor);
            }
            if (offloaded_err) {
                emit_json({{"ok", false}, {"http_status", 409}, {"error", "brick is offloaded to NVMe; call reload_bricks first: " + bad_id}});
                continue;
            }
            if (missing || ptrs.empty()) {
                emit_json({{"ok", false}, {"http_status", 404}, {"error", missing ? ("missing brick: " + bad_id) : "no bricks mounted"}});
                continue;
            }

            llama_kv_brick_compose_mode compose_mode = LLAMA_KV_BRICK_MODE_DECAY_BLEND;
            std::string resolved_gdn_mode = "decay_blend";
            if (gdn_mode_req == "naive_zero" || gdn_mode_req == "NAIVE_ZERO") {
                compose_mode = LLAMA_KV_BRICK_MODE_NAIVE_ZERO; resolved_gdn_mode = "naive_zero";
            } else if (gdn_mode_req == "naive_last" || gdn_mode_req == "NAIVE_LAST") {
                compose_mode = LLAMA_KV_BRICK_MODE_NAIVE_LAST; resolved_gdn_mode = "naive_last";
            } else if (gdn_mode_req == "naive_add" || gdn_mode_req == "NAIVE_ADD") {
                compose_mode = LLAMA_KV_BRICK_MODE_NAIVE_ADD; resolved_gdn_mode = "naive_add";
            } else if (gdn_mode_req == "affine_exact" || gdn_mode_req == "AFFINE_EXACT") {
                compose_mode = LLAMA_KV_BRICK_MODE_AFFINE_EXACT; resolved_gdn_mode = "affine_exact";
            } else if (ptrs.size() <= 1) {
                compose_mode = LLAMA_KV_BRICK_MODE_NAIVE_LAST; resolved_gdn_mode = "naive_last";
            }
            manifest_key.push_back("GDN_MODE:" + resolved_gdn_mode + ":g=" + std::to_string(gdn_decay_gamma));

            auto tail_toks = tokenize_tail_guard_c(vocab, binder_text, req, /*has_open_prefix=*/ cursor > 0);
            const int64_t prompt_tokens = (int64_t) cursor + (int64_t) tail_toks.size();
            const int64_t required_n_ctx = prompt_tokens + (int64_t) max_new + 16;
            const int32_t remaining = reader_n_ctx - (int32_t) prompt_tokens - 16;
            if ((required_n_ctx > (int64_t) reader_n_ctx || remaining < HARD_MIN_MAX_NEW) && !allow_ctx_clamp) {
                emit_json({
                    {"ok", false},
                    {"http_status", 400},
                    {"error", "linked context + tail + max_new exceeds reader_n_ctx (fail-closed: never silently shrink max_new below 64k)"},
                    {"linked", cursor},
                    {"tail", tail_toks.size()},
                    {"prompt_tokens", prompt_tokens},
                    {"max_new", max_new},
                    {"required_n_ctx", required_n_ctx},
                    {"reader_n_ctx", reader_n_ctx},
                    {"remaining", remaining}
                });
                continue;
            }
            if (remaining < 64) {
                emit_json({{"ok", false}, {"http_status", 400}, {"error", "linked context + tail exceeds reader_n_ctx"}});
                continue;
            }

            if (!ensure_reader_lora(lora_path, lora_scale)) {
                emit_json({{"ok", false}, {"error", "failed to set reader LoRA: " + lora_path}});
                continue;
            }
            if (res_repo_end > 0) free_resident_state();

            llama_kv_brick_compose_stats cstats{};
            double asm_ms = 0.0, seq_cp_ms = 0.0;
            bool seq_cp_hit = false;
            llama_seq_id run_seq = 0;

            if (use_seq_cp_pool) {
                llama_memory_t mem = llama_get_memory(reader_ctx);
                llama_memory_seq_rm(mem, 1, -1, -1);
                if (manifest_key == seq0_manifest && seq0_cursor == cursor) {
                    seq_cp_hit = true;
                } else {
                    const auto t_asm = steady_clock::now();
                    if (!llama_kv_bricks_compose_ex(reader_ctx, ptrs.data(), ptrs.size(), compose_mode, nullptr, gdn_decay_gamma, &cstats)) {
                        emit_json({{"ok", false}, {"http_status", 409}, {"error", "llama_kv_bricks_compose_ex failed (check state_stripped tail)"}});
                        continue;
                    }
                    asm_ms = ms_since(t_asm);
                    seq0_manifest = manifest_key;
                    seq0_cursor   = cursor;
                }
                const auto t_cp = steady_clock::now();
                llama_memory_seq_cp(mem, 0, 1, -1, -1);
                seq_cp_ms = ms_since(t_cp);
                run_seq   = 1;
            } else {
                seq0_manifest.clear();
                const auto t_asm = steady_clock::now();
                if (!llama_kv_bricks_compose_ex(reader_ctx, ptrs.data(), ptrs.size(), compose_mode, nullptr, gdn_decay_gamma, &cstats)) {
                    emit_json({{"ok", false}, {"http_status", 409}, {"error", "llama_kv_bricks_compose_ex failed (check state_stripped tail)"}});
                    continue;
                }
                asm_ms  = ms_since(t_asm);
                run_seq = 0;
            }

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
            const GenerateParams gp = parse_gen_params(req, run_seq);
            std::vector<llama_token> gen_toks;
            GenerateStats gs{};
            const std::string raw = generate_toks(
                reader_ctx, vocab, (int32_t) (cursor + tail_toks.size()),
                avail, gp, newline_ids, wait_ids, gen_toks, gs);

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
                {"type", "done"},
                {"op", "link_and_step"},
                {"gdn_compose_mode", resolved_gdn_mode},
                {"gdn_decay_gamma", gdn_decay_gamma},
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
                {"gen_ms", gs.gen_ms},
                {"gen_tps", gs.gen_ms > 0.0 ? (1000.0 * (double) gen_toks.size() / gs.gen_ms) : 0.0},
                {"closed_think", closed_think},
                {"cutoff", (int32_t) gen_toks.size() >= avail},
                {"loop_breaker_mode", gp.loop_breaker_mode},
                {"loop_breaker_triggers", gs.lb_triggers},
                {"loop_breaker_at_token", gs.lb_at_token},
                {"kvlink_loop", loop_telemetry_to_json(gs, gp)},
                {"lora_path", lora_path},
                {"lora_scale", lora_scale},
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
                emit_json({{"ok", false}, {"http_status", 400}, {"error", "max_new violates 64k (65536) hard minimum standing order"}, {"max_new", max_new}});
                continue;
            }
            const std::string full_text = req.value("full_text", "");
            const std::string lora_path = req.value("lora_path", "");
            const float lora_scale      = req.value("lora_scale", 1.0f);
            const bool capture_raw      = req.value("capture_raw_output", true);
            const bool allow_ctx_clamp  = req.value("allow_ctx_clamp", false);

            if (!ensure_reader_lora(lora_path, lora_scale)) {
                emit_json({{"ok", false}, {"error", "failed to set reader LoRA: " + lora_path}});
                continue;
            }
            if (res_repo_end > 0) free_resident_state();
            auto toks = tokenize_text(vocab, full_text, true, true);
            const int64_t required_n_ctx = (int64_t) toks.size() + (int64_t) max_new + 16;
            const int32_t remaining = reader_n_ctx - (int32_t) toks.size() - 16;
            if ((required_n_ctx > (int64_t) reader_n_ctx || remaining < HARD_MIN_MAX_NEW) && !allow_ctx_clamp) {
                emit_json({
                    {"ok", false},
                    {"http_status", 400},
                    {"error", "native prompt + max_new exceeds reader_n_ctx (fail-closed: never silently shrink max_new below 64k)"},
                    {"tokens", toks.size()},
                    {"prompt_tokens", toks.size()},
                    {"max_new", max_new},
                    {"required_n_ctx", required_n_ctx},
                    {"reader_n_ctx", reader_n_ctx},
                    {"remaining", remaining}
                });
                continue;
            }
            if (remaining < 64) {
                emit_json({{"ok", false}, {"http_status", 400}, {"error", "native prompt exceeds reader_n_ctx"}, {"tokens", toks.size()}});
                continue;
            }
            seq0_manifest.clear();
            llama_memory_clear(llama_get_memory(reader_ctx), true);
            const auto t0 = steady_clock::now();
            if (!decode_tokens_at(reader_ctx, toks, 0, n_batch)) {
                emit_json({{"ok", false}, {"error", "native decode failed"}});
                continue;
            }
            const double pf_ms = ms_since(t0);
            const int32_t avail = max_new;
            const GenerateParams gp = parse_gen_params(req, 0);
            std::vector<llama_token> gen_toks;
            GenerateStats gs{};
            const std::string raw = generate_toks(
                reader_ctx, vocab, (int32_t) toks.size(),
                avail, gp, newline_ids, wait_ids, gen_toks, gs);
            bool closed_think = false;
            const std::string final_ans = extract_final_after_think(raw, closed_think);
            const uint64_t whash = (primer_len > 0) ? llama_kv_bricks_kv_span_hash(writer_ctx, 0, primer_len) : 0;
            emit_json({
                {"ok", true},
                {"type", "done"},
                {"op", "native_step"},
                {"prompt_tokens", toks.size()},
                {"prefill_ms", pf_ms},
                {"prefill_tps", pf_ms > 0.0 ? (1000.0 * (double) toks.size() / pf_ms) : 0.0},
                {"gen_tokens", gen_toks.size()},
                {"gen_ms", gs.gen_ms},
                {"gen_tps", gs.gen_ms > 0.0 ? (1000.0 * (double) gen_toks.size() / gs.gen_ms) : 0.0},
                {"closed_think", closed_think},
                {"cutoff", (int32_t) gen_toks.size() >= avail},
                {"loop_breaker_mode", gp.loop_breaker_mode},
                {"loop_breaker_triggers", gs.lb_triggers},
                {"loop_breaker_at_token", gs.lb_at_token},
                {"kvlink_loop", loop_telemetry_to_json(gs, gp)},
                {"lora_path", lora_path},
                {"lora_scale", lora_scale},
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
            auto sys_toks = tokenize_text(vocab, system_text, true, true);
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
                const uint32_t cap      = (uint32_t) round_up_4(ftoks.size() + (size_t) slack_tokens);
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
                sl.id          = fid;
                sl.slot_start  = cursor;
                sl.slot_end    = cursor + cap;
                sl.code_tokens = code_len;
                sl.prev_s      = prev_s;
                res_slot_by_id[fid] = res_slots.size();
                res_slots.push_back(sl);
                slots_meta.push_back({
                    {"id", fid}, {"slot_start", sl.slot_start}, {"slot_end", sl.slot_end},
                    {"code_tokens", sl.code_tokens}, {"slot_cap", cap}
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
        } else if (op == "resident_patch" || op == "resident_evict") {
            if (res_repo_end == 0 || !res_end_s) {
                emit_json({{"ok", false}, {"error", "resident_open must be called first"}});
                continue;
            }
            const bool is_evict = (op == "resident_evict");
            std::vector<std::pair<std::string, std::string>> todo;
            if (is_evict) {
                if (req.contains("ids") && req["ids"].is_array()) {
                    for (const auto & jid : req["ids"]) todo.emplace_back(jid.get<std::string>(), "");
                } else {
                    todo.emplace_back(req.value("id", ""), "");
                }
            } else if (req.contains("patches") && req["patches"].is_array()) {
                for (const auto & p : req["patches"]) todo.emplace_back(p.value("id", ""), p.value("text", ""));
            } else {
                todo.emplace_back(req.value("id", ""), req.value("text", ""));
            }
            if (todo.empty()) {
                emit_json({{"ok", false}, {"error", "empty " + op + " request"}});
                continue;
            }
            const std::string pad_mode = req.value("pad_mode", "bpe_valid");
            const bool use_bpe_valid   = (pad_mode != "legacy_nl");
            ensure_reader_lora("", 1.0f);
            const auto t0 = steady_clock::now();
            uint32_t min_pos  = res_repo_end;
            bool patched_last = false;
            bool failed       = false;
            std::string fail_msg;
            json patch_stats = json::array();

            for (const auto & kv : todo) {
                auto it = res_slot_by_id.find(kv.first);
                if (it == res_slot_by_id.end()) {
                    failed = true; fail_msg = "unknown resident file id: " + kv.first; break;
                }
                ResidentSlot & sl = res_slots[it->second];
                const uint32_t cap = sl.slot_end - sl.slot_start;
                auto toks = is_evict ? std::vector<llama_token>{} : tokenize_text(vocab, kv.second, false, false);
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
                sl.evicted     = is_evict;
                min_pos        = std::min(min_pos, sl.slot_start);
                if (it->second + 1 == res_slots.size()) patched_last = true;
                patch_stats.push_back({
                    {"id", sl.id}, {"code_tokens", sl.code_tokens}, {"slot_cap", cap},
                    {"delta_tokens", delta}, {"evicted", sl.evicted}, {"patch_ms", one_ms}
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
            const uint64_t rhash  = llama_kv_bricks_kv_span_hash(reader_ctx, 0, res_repo_end);
            emit_json({
                {"ok", true},
                {"op", op},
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
                emit_json({{"ok", false}, {"http_status", 400}, {"error", "max_new violates 64k (65536) hard minimum standing order"}, {"max_new", max_new}});
                continue;
            }
            if (res_repo_end == 0 || !res_end_s) {
                emit_json({{"ok", false}, {"error", "resident_open must be called before resident_step"}});
                continue;
            }
            const std::string binder_text = req.value("binder_text", "");
            const std::string lora_path   = req.value("lora_path", "");
            const float lora_scale        = req.value("lora_scale", 1.0f);
            const bool capture_raw        = req.value("capture_raw_output", true);
            const bool allow_ctx_clamp    = req.value("allow_ctx_clamp", false);

            auto tail_toks = tokenize_tail_guard_c(vocab, binder_text, req, /*has_open_prefix=*/ res_repo_end > 0);
            const int64_t prompt_tokens = (int64_t) res_repo_end + (int64_t) tail_toks.size();
            const int64_t required_n_ctx = prompt_tokens + (int64_t) max_new + 16;
            const int32_t remaining = reader_n_ctx - (int32_t) prompt_tokens - 16;
            if ((required_n_ctx > (int64_t) reader_n_ctx || remaining < HARD_MIN_MAX_NEW) && !allow_ctx_clamp) {
                emit_json({
                    {"ok", false},
                    {"http_status", 400},
                    {"error", "resident context + tail + max_new exceeds reader_n_ctx (fail-closed: never silently shrink max_new below 64k)"},
                    {"repo_tokens", res_repo_end},
                    {"tail", tail_toks.size()},
                    {"prompt_tokens", prompt_tokens},
                    {"max_new", max_new},
                    {"required_n_ctx", required_n_ctx},
                    {"reader_n_ctx", reader_n_ctx},
                    {"remaining", remaining}
                });
                continue;
            }
            if (remaining < 64) {
                emit_json({{"ok", false}, {"http_status", 400}, {"error", "resident context + tail exceeds reader_n_ctx"}});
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
            const GenerateParams gp = parse_gen_params(req, 0);
            std::vector<llama_token> gen_toks;
            GenerateStats gs{};
            const std::string raw = generate_toks(
                reader_ctx, vocab, (int32_t) (res_repo_end + tail_toks.size()),
                avail, gp, newline_ids, wait_ids, gen_toks, gs);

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
                {"type", "done"},
                {"op", "resident_step"},
                {"repo_tokens", res_repo_end},
                {"tail_tokens", tail_toks.size()},
                {"stale_from_used", used_stale_from},
                {"ttft_ms", ttft_ms},
                {"e2e_equiv_tps", ttft_ms > 0.0 ? (1000.0 * (double) (res_repo_end + tail_toks.size()) / ttft_ms) : 0.0},
                {"gen_tokens", gen_toks.size()},
                {"gen_ms", gs.gen_ms},
                {"gen_tps", gs.gen_ms > 0.0 ? (1000.0 * (double) gen_toks.size() / gs.gen_ms) : 0.0},
                {"closed_think", closed_think},
                {"cutoff", (int32_t) gen_toks.size() >= avail},
                {"loop_breaker_mode", gp.loop_breaker_mode},
                {"loop_breaker_triggers", gs.lb_triggers},
                {"loop_breaker_at_token", gs.lb_at_token},
                {"kvlink_loop", loop_telemetry_to_json(gs, gp)},
                {"lora_path", lora_path},
                {"lora_scale", lora_scale},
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
    for (auto & kv : bricks) {
        if (kv.second.ptr) llama_kv_brick_free(kv.second.ptr);
    }
    if (b0_brick) llama_kv_brick_free(b0_brick);
    if (primer_recr_s) llama_kv_brick_free(primer_recr_s);
    for (auto & kv : loras) llama_adapter_lora_free(kv.second);
    llama_free(reader_ctx);
    llama_free(writer_ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
