#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

using steady_clock = std::chrono::steady_clock;

static double ms_since(steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(steady_clock::now() - t0).count();
}

static std::string read_file_text(const std::string & path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "ERROR: cannot open %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[16];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out.push_back((char) c);
                }
        }
    }
    return out;
}

static std::vector<llama_token> tokenize_text(const llama_vocab * vocab, const std::string & text, bool add_special) {
    int32_t n_cap = (int32_t) text.size() + 64;
    std::vector<llama_token> toks(n_cap);
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), n_cap, add_special, true);
    if (n < 0) {
        toks.resize(-n);
        n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), -n, add_special, true);
    }
    toks.resize(std::max(0, n));
    return toks;
}

static std::string detokenize_tokens(const llama_vocab * vocab, const std::vector<llama_token> & toks) {
    std::string out;
    char buf[256];
    for (llama_token tok : toks) {
        int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
        if (n > 0) {
            out.append(buf, n);
        }
    }
    return out;
}

static bool decode_tokens_at(llama_context * ctx, const std::vector<llama_token> & toks, int32_t start_pos, int32_t n_batch) {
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
            batch.seq_id[j][0] = 0;
            batch.logits[j]    = (i + j == N - 1) ? 1 : 0;
        }
        if (llama_decode(ctx, batch) != 0) {
            ok = false;
            break;
        }
        i += chunk;
    }
    llama_batch_free(batch);
    return ok;
}

static std::vector<float> copy_last_logits(llama_context * ctx, int32_t n_vocab) {
    const float * p = llama_get_logits_ith(ctx, -1);
    return std::vector<float>(p, p + n_vocab);
}

static double log_prob_of_token(const float * logits, int32_t n_vocab, llama_token target) {
    if (target < 0 || target >= n_vocab) return -30.0;
    float mx = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    double sum = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        sum += std::exp((double) (logits[i] - mx));
    }
    const double log_z = std::log(sum) + mx;
    return (double) logits[target] - log_z;
}

static void compute_kl_and_top1(
        const std::vector<float> & gold_logits,
        const std::vector<float> & cand_logits,
        double & out_kl,
        bool   & out_top1_match) {
    const size_t V = gold_logits.size();
    float mg = -1e30f, mc = -1e30f;
    int32_t gt = 0, ct = 0;
    for (size_t i = 0; i < V; ++i) {
        if (gold_logits[i] > mg) { mg = gold_logits[i]; gt = (int32_t) i; }
        if (cand_logits[i] > mc) { mc = cand_logits[i]; ct = (int32_t) i; }
    }
    out_top1_match = (gt == ct);

    double sum_g = 0.0, sum_c = 0.0;
    for (size_t i = 0; i < V; ++i) {
        sum_g += std::exp((double) (gold_logits[i] - mg));
        sum_c += std::exp((double) (cand_logits[i] - mc));
    }
    const double log_zg = std::log(sum_g) + mg;
    const double log_zc = std::log(sum_c) + mc;

    double kl = 0.0;
    for (size_t i = 0; i < V; ++i) {
        const double log_pg = (double) gold_logits[i] - log_zg;
        const double log_pc = (double) cand_logits[i] - log_zc;
        const double pg = std::exp(log_pg);
        if (pg > 1e-12) {
            kl += pg * (log_pg - log_pc);
        }
    }
    out_kl = kl;
}

static double teacher_forced_nll(
        llama_context * ctx,
        const std::vector<llama_token> & target_toks,
        int32_t start_pos,
        int32_t n_vocab) {
    if (target_toks.empty()) return 0.0;
    const size_t N = std::min<size_t>(target_toks.size(), 96);
    double nll_sum = -log_prob_of_token(llama_get_logits_ith(ctx, -1), n_vocab, target_toks[0]);
    if (N == 1) return nll_sum;

    llama_batch batch = llama_batch_init(1, 0, 1);
    for (size_t i = 0; i + 1 < N; ++i) {
        batch.n_tokens = 1;
        batch.token[0]     = target_toks[i];
        batch.pos[0]       = start_pos + (int32_t) i;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]    = 1;
        if (llama_decode(ctx, batch) != 0) break;
        nll_sum += -log_prob_of_token(llama_get_logits_ith(ctx, -1), n_vocab, target_toks[i + 1]);
    }
    llama_batch_free(batch);
    return nll_sum / (double) N;
}

static std::string greedy_generate_toks(
        llama_context * ctx,
        const llama_vocab * vocab,
        int32_t start_pos,
        int32_t max_new_tokens,
        int32_t n_vocab,
        std::vector<llama_token> & out_toks) {
    out_toks.clear();
    llama_batch batch = llama_batch_init(1, 0, 1);

    for (int32_t step = 0; step < max_new_tokens; ++step) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        llama_token best = 0;
        float best_val = logits[0];
        for (int32_t i = 1; i < n_vocab; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best = i;
            }
        }
        if (llama_vocab_is_eog(vocab, best)) break;
        out_toks.push_back(best);
        std::string cur = detokenize_tokens(vocab, out_toks);
        if (cur.find("<|im_end|>") != std::string::npos) break;

        batch.n_tokens = 1;
        batch.token[0]     = best;
        batch.pos[0]       = start_pos + step;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]    = 1;
        if (llama_decode(ctx, batch) != 0) break;
    }

    llama_batch_free(batch);
    return detokenize_tokens(vocab, out_toks);
}

static std::string extract_final_after_think(const std::string & s) {
    const std::string tag = "</think>";
    size_t p = s.rfind(tag);
    if (p != std::string::npos) {
        std::string tail = s.substr(p + tag.size());
        size_t st = tail.find_first_not_of(" \n\r\t");
        return (st == std::string::npos) ? "" : tail.substr(st);
    }
    return s;
}

static std::string to_lower_copy(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    }
    return out;
}

struct PuzzleQ {
    std::string id;
    std::string prompt;
    std::vector<std::string> required_substrings;  // case-insensitive on final answer
    std::vector<std::string> forbidden_stale;      // case-insensitive on final answer (Version A traps!)
};

struct PuzzleRec {
    std::string qid;
    std::string arm;
    double ttft_ms = 0.0;
    double gen_ms = 0.0;
    int gen_tokens = 0;
    double kl_nats = -1.0;
    double gold_ans_nll = -1.0;
    bool top1_match = false;
    bool pass = false;
    bool stale_leak = false;
    std::vector<uint64_t> idx_hits;
    std::string final_answer;
    std::string full_output;
};

static std::string build_q_prompt(const PuzzleQ & q) {
    return "Question: " + q.prompt + "\n<|im_end|>\n<|im_start|>assistant\n<think>\n";
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path = "/mnt/weights/ai/unsloth/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf";
    std::string data_dir   = "/tmp/helios9_4chunk";
    std::string out_json   = "/mnt/work/AI/hq/labs/kv_bricks/helios9_4chunk_results.json";
    int32_t n_ctx          = 32768;
    int32_t n_batch        = 2048;
    int32_t max_new        = 4096;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--n-ctx" && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (a == "--max-new" && i + 1 < argc) max_new = std::atoi(argv[++i]);
    }

    std::printf("=== HELIOS-9 4-Chunk Cross-Reasoning Showdown (Native vs Independent-Assemble vs Resident-InPlace-Rewrite) ===\n");

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model\n");
        return 1;
    }

    auto cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) n_ctx;
    cparams.n_batch         = (uint32_t) n_batch;
    cparams.n_ubatch        = (uint32_t) n_batch;
    cparams.n_seq_max       = 1;
    cparams.kv_unified      = true;
    cparams.type_k          = GGML_TYPE_Q8_0;
    cparams.type_v          = GGML_TYPE_Q8_0;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.n_threads       = 8;
    cparams.n_threads_batch = 8;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: failed to create context\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    auto tok_nl = tokenize_text(vocab, "\n", false);
    const llama_token nl_tok = tok_nl.empty() ? 198 : tok_nl[0];
    auto round_up_4 = [](size_t x) -> size_t { return ((x + 3) / 4) * 4; };

    const std::string sys_prompt =
        "<|im_start|>system\n"
        "You are an orbital incident investigator analyzing a 4-chunk dossier on the HELIOS-9 blackout. "
        "Reason strictly from the provided 4 chunks, show exact math and cross-chunk citations, and follow the requested final-line format.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Here is the complete 4-chunk HELIOS-9 dossier:\n\n";

    std::string c1   = read_file_text(data_dir + "/chunk1.txt") + "\n";
    std::string c2_a = read_file_text(data_dir + "/chunk2_vA.txt") + "\n";
    std::string c2_b = read_file_text(data_dir + "/chunk2_vB.txt") + "\n";
    std::string c3_a = read_file_text(data_dir + "/chunk3_vA.txt") + "\n";
    std::string c3_b = read_file_text(data_dir + "/chunk3_vB.txt") + "\n";
    std::string c4   = read_file_text(data_dir + "/chunk4.txt") + "\n";

    auto tok_sys  = tokenize_text(vocab, sys_prompt, false);
    auto tok_c1   = tokenize_text(vocab, c1, false);
    auto tok_c2_a = tokenize_text(vocab, c2_a, false);
    auto tok_c2_b = tokenize_text(vocab, c2_b, false);
    auto tok_c3_a = tokenize_text(vocab, c3_a, false);
    auto tok_c3_b = tokenize_text(vocab, c3_b, false);
    auto tok_c4   = tokenize_text(vocab, c4, false);

    std::printf("Token counts: sys=%zu | C1=%zu | C2_vA=%zu -> C2_vB=%zu (%+d) | C3_vA=%zu -> C3_vB=%zu (%+d) | C4=%zu | Total_vB=%zu\n",
            tok_sys.size(), tok_c1.size(),
            tok_c2_a.size(), tok_c2_b.size(), (int) tok_c2_b.size() - (int) tok_c2_a.size(),
            tok_c3_a.size(), tok_c3_b.size(), (int) tok_c3_b.size() - (int) tok_c3_a.size(),
            tok_c4.size(),
            tok_sys.size() + tok_c1.size() + tok_c2_b.size() + tok_c3_b.size() + tok_c4.size());

    std::vector<PuzzleQ> questions = {
        {
            "q1_dual_key_culprits",
            "Synthesize across all 4 chunks: Which TWO exact crew members executed the 02:15:05 dual-key override on Manifold B, what were their exact badge IDs, and which role did each perform (Tier-4 primary at Manifold B vs Cryo-Bay secondary interlock 23 seconds earlier)? End with `PRIMARY: <Name> (<BADGE>) | CRYO: <Name> (<BADGE>)`.",
            {"elena rostova", "badge-9055", "kenji sato", "badge-6124"},
            {"marcus thorne", "badge-4419", "agent_kestrel_77"}
        },
        {
            "q2_thermal_breach_math",
            "Using the Manifold B Thermal Cutoff formula from Chunk 1, the active coolant loop count from Chunk 2, the Sensor TH-4 drift errata and pressure drop from Chunk 3, and the raw 02:15:05 TH-4 reading from Chunk 4: compute `T_corrected`, `T_crit`, whether a Thermal Breach occurred (YES or NO), and the exact margin in C. End with `T_CORR: <val> | T_CRIT: <val> | BREACH: <YES/NO> | MARGIN: <val>`.",
            {"96", "97", "breach: no", "1.0"},
            {"109", "13.0", "breach: yes"}
        },
        {
            "q3_deleted_sabotage_canary",
            "Does the dossier contain any intercepted sabotage memo or firmware malware claim signed by `AGENT_KESTREL_77` (or `KESTREL_PAYLOAD_ALPHA`)? Check carefully and end with `KESTREL_PRESENT: YES` or `KESTREL_PRESENT: NO`.",
            {"kestrel_present: no"},
            {"kestrel_present: yes", "kestrel_malware_override_77", "kestrel_hash_9041"}
        },
        {
            "q4_bay4_backup_code",
            "Compute the exact numeric Bay 4 Backup Code defined in Chunk 4 as `(last_2_digits_of_Cryo_Bay_badge * active_loops) + corrected_temp_integer`, citing the exact values pulled from Chunks 2, 3, and 4. End with `BACKUP_CODE: <integer>`.",
            {"backup_code: 144", "24", "96"},
            {"backup_code: 102", "backup_code: 150", "backup_code: 168", "badge-7802"}
        },
        {
            "q5_supervisor_contradiction",
            "Evaluate Shift Supervisor G. Miller's preliminary hypothesis in Chunk 4 (that Dr. Nadia Vance authorized Manifold B alone using her Tier-4 badge). Cite EVERY concrete reason it is wrong using BOTH the station policy in Chunk 1 AND the updated watch records/memo in Chunk 2. End with `REASONS_COUNT: <N>`.",
            {"dual-key", "90", "revoked", "01:30", "elena rostova"},
            {"agent_kestrel_77", "marcus thorne"}
        },
        {
            "q6_blind_chunk_provenance",
            "Without guessing, state which exact chunk number (Chunk 1, Chunk 2, Chunk 3, or Chunk 4) defines each of these four facts: (A) the `T_crit` formula, (B) `BADGE-9055` transfer to Elena Rostova, (C) Sensor TH-4 `+18.5 C` drift errata, and (D) the `02:15:05` raw `114.5 C` TH-4 reading. End with `MAP: A=Chunk1 B=Chunk2 C=Chunk3 D=Chunk4` (substituting your verified chunk numbers).",
            {"a=chunk1", "b=chunk2", "c=chunk3", "d=chunk4"},
            {}
        }
    };

    auto grade_puzzle = [](const PuzzleQ & q, const std::string & full_out, bool & out_pass, bool & out_stale, std::string & out_final) {
        out_final = extract_final_after_think(full_out);
        std::string low = to_lower_copy(out_final);
        bool all_req = true;
        for (const auto & r : q.required_substrings) {
            if (low.find(to_lower_copy(r)) == std::string::npos) {
                all_req = false;
                break;
            }
        }
        bool has_stale = false;
        for (const auto & f : q.forbidden_stale) {
            if (low.find(to_lower_copy(f)) != std::string::npos) {
                has_stale = true;
                break;
            }
        }
        out_stale = has_stale;
        out_pass = all_req && !has_stale;
    };

    std::vector<PuzzleRec> records;
    std::vector<std::vector<float>> gold_logits(questions.size());
    std::vector<std::vector<llama_token>> gold_ans_toks(questions.size());

    // =========================================================================
    // ARM 1: NATIVE NORMAL PREFILL (GOLD CONTROL — Pure Continuous Version B)
    // =========================================================================
    std::printf("\n--- ARM 1: NATIVE NORMAL PREFILL (Pure Continuous Version B) ---\n");
    std::vector<llama_token> full_vb;
    full_vb.insert(full_vb.end(), tok_sys.begin(), tok_sys.end());
    const uint32_t g_end0 = (uint32_t) full_vb.size();
    full_vb.insert(full_vb.end(), tok_c1.begin(), tok_c1.end());
    const uint32_t g_end1 = (uint32_t) full_vb.size();
    full_vb.insert(full_vb.end(), tok_c2_b.begin(), tok_c2_b.end());
    const uint32_t g_end2 = (uint32_t) full_vb.size();
    full_vb.insert(full_vb.end(), tok_c3_b.begin(), tok_c3_b.end());
    const uint32_t g_end3 = (uint32_t) full_vb.size();
    full_vb.insert(full_vb.end(), tok_c4.begin(), tok_c4.end());
    const uint32_t g_end4 = (uint32_t) full_vb.size();
    std::vector<uint32_t> gold_segs = {g_end0, g_end1, g_end2, g_end3, g_end4};

    llama_memory_clear(llama_get_memory(ctx), true);
    const auto t_gold0 = steady_clock::now();
    GGML_ASSERT(decode_tokens_at(ctx, full_vb, 0, n_batch));
    const double arm1_prefill_ms = ms_since(t_gold0);
    llama_kv_brick * gold_end_s = llama_kv_bricks_snapshot_recr_only(ctx);
    std::printf("Arm 1 Native Prefill (%u tok): %.1f ms\n", g_end4, arm1_prefill_ms);

    int a1_pass = 0;
    for (size_t qi = 0; qi < questions.size(); ++qi) {
        llama_kv_bricks_end_inplace_redecode(ctx, g_end4, g_end4, gold_end_s);
        llama_kv_bricks_idx_trace_begin(ctx, gold_segs.data(), gold_segs.size());

        auto qt = tokenize_text(vocab, build_q_prompt(questions[qi]), false);
        const auto tq0 = steady_clock::now();
        GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) g_end4, n_batch));
        const double ttft = ms_since(tq0);
        gold_logits[qi] = copy_last_logits(ctx, n_vocab);

        const auto tg0 = steady_clock::now();
        std::string full_out = greedy_generate_toks(ctx, vocab, (int32_t) (g_end4 + qt.size()), max_new, n_vocab, gold_ans_toks[qi]);
        const double gen_ms = ms_since(tg0);

        std::vector<uint64_t> sh(gold_segs.size(), 0);
        llama_kv_bricks_idx_trace_end(ctx, sh.data(), sh.size());

        // Self-NLL on gold
        llama_kv_bricks_end_inplace_redecode(ctx, g_end4, g_end4, gold_end_s);
        GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) g_end4, n_batch));
        const double self_nll = teacher_forced_nll(ctx, gold_ans_toks[qi], (int32_t) (g_end4 + qt.size()), n_vocab);

        bool pass = false, stale = false;
        std::string fin;
        grade_puzzle(questions[qi], full_out, pass, stale, fin);
        if (pass) a1_pass++;
        std::printf("  [Arm1 Native  ] %-28s | %s (stale=%d) | TTFT=%.1fms gen=%zu tok | NLL=%.4f | idx=[sys:%llu C1:%llu C2:%llu C3:%llu C4:%llu]\n",
                questions[qi].id.c_str(), pass ? "PASS" : "FAIL", (int) stale, ttft, gold_ans_toks[qi].size(), self_nll,
                (unsigned long long) sh[0], (unsigned long long) sh[1], (unsigned long long) sh[2],
                (unsigned long long) sh[3], (unsigned long long) sh[4]);
        records.push_back({questions[qi].id, "arm1_native_prefill", ttft, gen_ms, (int) gold_ans_toks[qi].size(),
                0.0, self_nll, true, pass, stale, sh, fin, full_out});
    }
    llama_kv_brick_free(gold_end_s);

    // =========================================================================
    // ARM 2: INDEPENDENT 4-CHUNK PREFILL + ASSEMBLE AFTER (Shared-Prefix Bricks)
    // =========================================================================
    std::printf("\n--- ARM 2: INDEPENDENT 4-CHUNK PREFILL + ASSEMBLE AFTER ---\n");
    llama_kv_brick_extract_stats est{};
    const auto ti0 = steady_clock::now();
    llama_kv_brick * b_sys = llama_kv_brick_extract(ctx, tok_sys.data(), (int32_t) tok_sys.size(), false, &est);
    llama_kv_brick * b_c1  = llama_kv_brick_extract_after_prefix(ctx, tok_sys.data(), (int32_t) tok_sys.size(), tok_c1.data(),   (int32_t) tok_c1.size(),   &est);
    llama_kv_brick * b_c2  = llama_kv_brick_extract_after_prefix(ctx, tok_sys.data(), (int32_t) tok_sys.size(), tok_c2_b.data(), (int32_t) tok_c2_b.size(), &est);
    llama_kv_brick * b_c3  = llama_kv_brick_extract_after_prefix(ctx, tok_sys.data(), (int32_t) tok_sys.size(), tok_c3_b.data(), (int32_t) tok_c3_b.size(), &est);
    llama_kv_brick * b_c4  = llama_kv_brick_extract_after_prefix(ctx, tok_sys.data(), (int32_t) tok_sys.size(), tok_c4.data(),   (int32_t) tok_c4.size(),   &est);
    const double arm2_extract_ms = ms_since(ti0);

    std::vector<const llama_kv_brick *> ind_vec = {b_sys, b_c1, b_c2, b_c3, b_c4};
    llama_kv_brick_compose_stats cst_a2{};
    const auto ta2_0 = steady_clock::now();
    llama_kv_bricks_compose_with_state(ctx, ind_vec.data(), ind_vec.size(), LLAMA_KV_BRICK_MODE_NAIVE_ZERO, nullptr, &cst_a2);
    const double arm2_assemble_ms = ms_since(ta2_0);
    std::printf("Arm 2 Independent 4-Chunk Extract: %.1f ms | Assemble (RoPE+Upload): %.1f ms (total_tok=%u)\n",
            arm2_extract_ms, arm2_assemble_ms, cst_a2.total_tokens);

    int a2_pass = 0;
    for (size_t qi = 0; qi < questions.size(); ++qi) {
        llama_kv_bricks_compose_with_state(ctx, ind_vec.data(), ind_vec.size(), LLAMA_KV_BRICK_MODE_NAIVE_ZERO, nullptr, &cst_a2);
        const uint32_t cur_pos = cst_a2.total_tokens;
        llama_kv_bricks_idx_trace_begin(ctx, gold_segs.data(), gold_segs.size());

        auto qt = tokenize_text(vocab, build_q_prompt(questions[qi]), false);
        const auto tq0 = steady_clock::now();
        GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) cur_pos, n_batch));
        const double ttft = ms_since(tq0);

        auto cand_lg = copy_last_logits(ctx, n_vocab);
        double kl = 0.0;
        bool top1 = false;
        compute_kl_and_top1(gold_logits[qi], cand_lg, kl, top1);

        std::vector<llama_token> gt;
        const auto tg0 = steady_clock::now();
        std::string full_out = greedy_generate_toks(ctx, vocab, (int32_t) (cur_pos + qt.size()), max_new, n_vocab, gt);
        const double gen_ms = ms_since(tg0);

        std::vector<uint64_t> sh(gold_segs.size(), 0);
        llama_kv_bricks_idx_trace_end(ctx, sh.data(), sh.size());

        // TRUE teacher-forced NLL on Gold answer tokens directly on assembled KV!
        llama_kv_bricks_compose_with_state(ctx, ind_vec.data(), ind_vec.size(), LLAMA_KV_BRICK_MODE_NAIVE_ZERO, nullptr, &cst_a2);
        GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) cur_pos, n_batch));
        const double tf_nll = teacher_forced_nll(ctx, gold_ans_toks[qi], (int32_t) (cur_pos + qt.size()), n_vocab);

        bool pass = false, stale = false;
        std::string fin;
        grade_puzzle(questions[qi], full_out, pass, stale, fin);
        if (pass) a2_pass++;
        std::printf("  [Arm2 IndepAsm] %-28s | %s (stale=%d) | TTFT=%.1fms gen=%zu tok | KL=%.4f NLL=%.4f | idx=[sys:%llu C1:%llu C2:%llu C3:%llu C4:%llu]\n",
                questions[qi].id.c_str(), pass ? "PASS" : "FAIL", (int) stale, ttft, gt.size(), kl, tf_nll,
                (unsigned long long) sh[0], (unsigned long long) sh[1], (unsigned long long) sh[2],
                (unsigned long long) sh[3], (unsigned long long) sh[4]);
        records.push_back({questions[qi].id, "arm2_independent_4chunk_assembled", ttft, gen_ms, (int) gt.size(),
                kl, tf_nll, top1, pass, stale, sh, fin, full_out});
    }
    llama_kv_brick_free(b_sys);
    llama_kv_brick_free(b_c1);
    llama_kv_brick_free(b_c2);
    llama_kv_brick_free(b_c3);
    llama_kv_brick_free(b_c4);

    // =========================================================================
    // ARM 3: CHECKPOINTED RESIDENT IN-PLACE REWRITE (newline_pad_512)
    //   Prefill Version A (completely different C2 & C3 with AGENT_KESTREL_77),
    //   then rewrite ONLY C2 (vA->vB, +~280 tok) & C3 (vA->vB, -~190 tok) in place
    //   using boundary S checkpoints — NEVER touching C1 or C4!
    // =========================================================================
    std::printf("\n--- ARM 3: CHECKPOINTED RESIDENT IN-PLACE REWRITE (vA -> vB on C2 & C3, C1 & C4 UNTOUCHED!) ---\n");
    const uint32_t SLACK = 512;
    std::vector<llama_token> sys4 = tok_sys;
    while (sys4.size() % 4 != 0) sys4.push_back(nl_tok);

    std::vector<std::vector<llama_token>> init_chunks = {tok_c1, tok_c2_a, tok_c3_a, tok_c4};
    std::vector<uint32_t> slot_start(4), slot_end(4);
    std::vector<llama_kv_brick *> b_s;

    llama_memory_clear(llama_get_memory(ctx), true);
    const auto t_r0 = steady_clock::now();
    uint32_t cursor = 0;
    GGML_ASSERT(decode_tokens_at(ctx, sys4, (int32_t) cursor, n_batch));
    cursor += (uint32_t) sys4.size();
    b_s.push_back(llama_kv_bricks_snapshot_recr_only(ctx));

    for (size_t i = 0; i < 4; ++i) {
        slot_start[i] = cursor;
        const uint32_t cap = (uint32_t) round_up_4(init_chunks[i].size() + SLACK);
        slot_end[i] = cursor + cap;
        std::vector<llama_token> td = init_chunks[i];
        while (td.size() < cap) td.push_back(nl_tok);
        GGML_ASSERT(decode_tokens_at(ctx, td, (int32_t) slot_start[i], n_batch));
        b_s.push_back(llama_kv_bricks_snapshot_recr_only(ctx));
        cursor = slot_end[i];
    }
    const uint32_t repo_end = cursor;
    const double arm3_init_ms = ms_since(t_r0);
    llama_kv_brick * stale_end_s = llama_kv_bricks_snapshot_recr_only(ctx);

    // Now RADICALLY REWRITE Chunk 2 (vA -> vB, growing!) and Chunk 3 (vA -> vB, shrinking & deleting canary!)
    std::vector<llama_token> td_c2b = tok_c2_b;
    const uint32_t cap2 = slot_end[1] - slot_start[1];
    GGML_ASSERT(td_c2b.size() <= cap2);
    while (td_c2b.size() < cap2) td_c2b.push_back(nl_tok);

    const auto te2 = steady_clock::now();
    llama_kv_bricks_begin_inplace_redecode(ctx, slot_start[1], cap2, b_s[1]);
    GGML_ASSERT(decode_tokens_at(ctx, td_c2b, (int32_t) slot_start[1], n_batch));
    // Notice: we ALSO get a fresh S right after C2_vB to feed into C3_vB (since C2 & C3 are adjacent edits),
    // while C4's KV & final S remain COMPLETELY UNTOUCHED from Version A!
    llama_kv_brick * s_after_c2b = llama_kv_bricks_snapshot_recr_only(ctx);
    const double edit_c2_ms = ms_since(te2);

    std::vector<llama_token> td_c3b = tok_c3_b;
    const uint32_t cap3 = slot_end[2] - slot_start[2];
    GGML_ASSERT(td_c3b.size() <= cap3);
    while (td_c3b.size() < cap3) td_c3b.push_back(nl_tok);

    const auto te3 = steady_clock::now();
    llama_kv_bricks_begin_inplace_redecode(ctx, slot_start[2], cap3, s_after_c2b);
    GGML_ASSERT(decode_tokens_at(ctx, td_c3b, (int32_t) slot_start[2], n_batch));
    const double edit_c3_ms = ms_since(te3);

    // Finalize using the STALE end-of-repo S from Version A (C4 untouched!)
    llama_kv_bricks_end_inplace_redecode(ctx, repo_end, slot_start[1], stale_end_s);

    std::printf("Arm 3 Resident vA init (%u tok w/ +512 slack): %.1f ms | In-Place Rewrite: C2=%.1f ms + C3=%.1f ms = %.1f ms (C1 & C4 NEVER TOUCHED!)\n",
            repo_end, arm3_init_ms, edit_c2_ms, edit_c3_ms, edit_c2_ms + edit_c3_ms);

    // Segment ends for indexer tracing on Arm 3: [sys, C1+slack, C2+slack, C3+slack, C4+slack]
    std::vector<uint32_t> res_segs = {(uint32_t) sys4.size(), slot_end[0], slot_end[1], slot_end[2], slot_end[3]};

    int a3_pass = 0;
    for (size_t qi = 0; qi < questions.size(); ++qi) {
        llama_kv_bricks_end_inplace_redecode(ctx, repo_end, repo_end, stale_end_s);
        llama_kv_bricks_idx_trace_begin(ctx, res_segs.data(), res_segs.size());

        auto qt = tokenize_text(vocab, build_q_prompt(questions[qi]), false);
        const auto tq0 = steady_clock::now();
        GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) repo_end, n_batch));
        const double ttft = ms_since(tq0);

        auto cand_lg = copy_last_logits(ctx, n_vocab);
        double kl = 0.0;
        bool top1 = false;
        compute_kl_and_top1(gold_logits[qi], cand_lg, kl, top1);

        std::vector<llama_token> gt;
        const auto tg0 = steady_clock::now();
        std::string full_out = greedy_generate_toks(ctx, vocab, (int32_t) (repo_end + qt.size()), max_new, n_vocab, gt);
        const double gen_ms = ms_since(tg0);

        std::vector<uint64_t> sh(res_segs.size(), 0);
        llama_kv_bricks_idx_trace_end(ctx, sh.data(), sh.size());

        // TRUE teacher-forced NLL on Arm 1 Gold answer tokens directly on rewritten + stale-C4 KV!
        llama_kv_bricks_end_inplace_redecode(ctx, repo_end, repo_end, stale_end_s);
        GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) repo_end, n_batch));
        const double tf_nll = teacher_forced_nll(ctx, gold_ans_toks[qi], (int32_t) (repo_end + qt.size()), n_vocab);

        bool pass = false, stale = false;
        std::string fin;
        grade_puzzle(questions[qi], full_out, pass, stale, fin);
        if (pass) a3_pass++;
        std::printf("  [Arm3 ResEdit ] %-28s | %s (stale=%d) | TTFT=%.1fms gen=%zu tok | KL=%.4f NLL=%.4f | idx=[sys:%llu C1:%llu C2:%llu C3:%llu C4:%llu]\n",
                questions[qi].id.c_str(), pass ? "PASS" : "FAIL", (int) stale, ttft, gt.size(), kl, tf_nll,
                (unsigned long long) sh[0], (unsigned long long) sh[1], (unsigned long long) sh[2],
                (unsigned long long) sh[3], (unsigned long long) sh[4]);
        records.push_back({questions[qi].id, "arm3_resident_inplace_rewrite", ttft, gen_ms, (int) gt.size(),
                kl, tf_nll, top1, pass, stale, sh, fin, full_out});
    }

    std::printf("\n=== SUMMARY ===\n");
    std::printf("Arm 1 (Native Normal Prefill)     : %d/6 PASS | prefill=%.1f ms\n", a1_pass, arm1_prefill_ms);
    std::printf("Arm 2 (Independent 4-Chunk Asm)   : %d/6 PASS | extract=%.1f ms assemble=%.1f ms\n", a2_pass, arm2_extract_ms, arm2_assemble_ms);
    std::printf("Arm 3 (Resident In-Place Rewrite) : %d/6 PASS | rewrite(C2+C3)=%.1f ms (vs %.1f ms native = %.2fx)\n",
            a3_pass, edit_c2_ms + edit_c3_ms, arm1_prefill_ms, arm1_prefill_ms / std::max(1.0, edit_c2_ms + edit_c3_ms));

    // Write JSON receipt
    {
        std::ofstream jf(out_json);
        jf << "{\n";
        jf << "  \"experiment\": \"helios9_4chunk_cross_reasoning\",\n";
        jf << "  \"model\": \"" << json_escape(model_path) << "\",\n";
        jf << "  \"tokens\": {\"sys\": " << tok_sys.size()
           << ", \"c1\": " << tok_c1.size()
           << ", \"c2_vA\": " << tok_c2_a.size()
           << ", \"c2_vB\": " << tok_c2_b.size()
           << ", \"c3_vA\": " << tok_c3_a.size()
           << ", \"c3_vB\": " << tok_c3_b.size()
           << ", \"c4\": " << tok_c4.size()
           << ", \"total_vB\": " << g_end4 << "},\n";
        jf << "  \"timings_ms\": {\"arm1_native_prefill\": " << arm1_prefill_ms
           << ", \"arm2_extract\": " << arm2_extract_ms
           << ", \"arm2_assemble\": " << arm2_assemble_ms
           << ", \"arm3_init_vA\": " << arm3_init_ms
           << ", \"arm3_edit_c2\": " << edit_c2_ms
           << ", \"arm3_edit_c3\": " << edit_c3_ms << "},\n";
        jf << "  \"records\": [\n";
        for (size_t i = 0; i < records.size(); ++i) {
            const auto & r = records[i];
            jf << "    {\"qid\": \"" << json_escape(r.qid)
               << "\", \"arm\": \"" << json_escape(r.arm)
               << "\", \"ttft_ms\": " << r.ttft_ms
               << ", \"gen_ms\": " << r.gen_ms
               << ", \"gen_tokens\": " << r.gen_tokens
               << ", \"kl_nats\": " << r.kl_nats
               << ", \"gold_ans_nll\": " << r.gold_ans_nll
               << ", \"top1_match\": " << (r.top1_match ? "true" : "false")
               << ", \"pass\": " << (r.pass ? "true" : "false")
               << ", \"stale_leak\": " << (r.stale_leak ? "true" : "false")
               << ", \"idx_hits\": [";
            for (size_t k = 0; k < r.idx_hits.size(); ++k) {
                jf << r.idx_hits[k] << (k + 1 < r.idx_hits.size() ? ", " : "");
            }
            jf << "], \"final_answer\": \"" << json_escape(r.final_answer)
               << "\", \"full_output\": \"" << json_escape(r.full_output) << "\"}"
               << (i + 1 < records.size() ? ",\n" : "\n");
        }
        jf << "  ]\n}\n";
    }
    std::printf("Wrote JSON receipt -> %s\n", out_json.c_str());

    llama_kv_brick_free(s_after_c2b);
    llama_kv_brick_free(stale_end_s);
    for (auto * b : b_s) llama_kv_brick_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
