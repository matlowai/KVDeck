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

// Keep special tokens visible so </think> is preserved cleanly!
static std::string detokenize_tokens_special(const llama_vocab * vocab, const std::vector<llama_token> & toks) {
    std::string out;
    char buf[256];
    for (llama_token tok : toks) {
        int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        if (n > 0) out.append(buf, n);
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
        if (llama_decode(ctx, batch) != 0) { ok = false; break; }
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
    for (int32_t i = 1; i < n_vocab; ++i) if (logits[i] > mx) mx = logits[i];
    double sum = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) sum += std::exp((double) (logits[i] - mx));
    return (double) logits[target] - (std::log(sum) + mx);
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
        if (pg > 1e-12) kl += pg * (log_pg - log_pc);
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
            if (logits[i] > best_val) { best_val = logits[i]; best = i; }
        }
        if (llama_vocab_is_eog(vocab, best)) break;
        out_toks.push_back(best);
        batch.n_tokens = 1;
        batch.token[0]     = best;
        batch.pos[0]       = start_pos + step;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]    = 1;
        if (llama_decode(ctx, batch) != 0) break;
    }
    llama_batch_free(batch);
    return detokenize_tokens_special(vocab, out_toks);
}

static std::string extract_final_after_think(const std::string & s) {
    const std::string tag = "</think>";
    size_t p = s.rfind(tag);
    if (p != std::string::npos) {
        std::string tail = s.substr(p + tag.size());
        size_t st = tail.find_first_not_of(" \n\r\t");
        if (st == std::string::npos) return "";
        tail = tail.substr(st);
        size_t e = tail.find("<|im_end|>");
        if (e != std::string::npos) tail = tail.substr(0, e);
        return tail;
    }
    return ""; // explicitly empty if </think> never closed (prevents prompt echo false passes!)
}

static std::string to_lower_copy(const std::string & s) {
    std::string out = s;
    for (char & c : out) if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    return out;
}

struct PuzzleQ {
    std::string id;
    std::string prompt;
    std::vector<std::string> required_substrings;
    std::vector<std::string> forbidden_stale;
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
    bool closed_think = false;
    bool pass = false;
    bool stale_leak = false;
    std::vector<uint64_t> idx_hits;
    std::string final_answer;
    std::string full_output;
};

static std::string build_q_prompt(const PuzzleQ & q, const std::string & extra_binder = "") {
    return extra_binder + "Question: " + q.prompt + "\n<|im_end|>\n<|im_start|>assistant\n<think>\n";
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path = "/mnt/weights/ai/unsloth/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf";
    std::string mode       = "capture_cal"; // capture_cal | eval_helios9
    std::string work_dir   = "/tmp/plato_kv_lab";
    std::string data_dir   = "/tmp/helios9_4chunk";
    std::string out_json   = "/mnt/work/AI/hq/labs/kv_bricks/plato_kv_helios9_results.json";
    int32_t n_ctx          = 49152;
    int32_t n_batch        = 2048;
    int32_t max_new        = 4096;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--work-dir" && i + 1 < argc) work_dir = argv[++i];
        else if (a == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--n-ctx" && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (a == "--max-new" && i + 1 < argc) max_new = std::atoi(argv[++i]);
    }

    std::printf("=== Plato's Key × Qwen4 KV Assembly Science Lab [mode=%s] ===\n", mode.c_str());

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { std::fprintf(stderr, "ERROR: failed to load model\n"); return 1; }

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
    if (!ctx) { std::fprintf(stderr, "ERROR: failed to create context\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    const std::string sys_prompt =
        "<|im_start|>system\n"
        "You are an orbital incident investigator analyzing a 4-chunk dossier on the HELIOS-9 blackout. "
        "Reason strictly from the provided 4 chunks, show exact math and cross-chunk citations, and follow the requested final-line format.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Here is the complete 4-chunk HELIOS-9 dossier:\n\n";
    auto tok_sys = tokenize_text(vocab, sys_prompt, false);

    // Universal neutral warm primer (completely unrelated Python file from Orithra, ~6.8k tok -> puts all 30 DeltaNet layers into steady-state warm manifold!)
    std::string primer_text = "### CONTEXT PRIMER: orithra/kv_cache_coordinator.py\n```python\n"
        + read_file_text("/mnt/work/AI/orithra/k8s/vllm-kv-cache-patch/kv_cache_coordinator.py")
        + "\n```\n\n";
    auto tok_primer = tokenize_text(vocab, primer_text, false);
    std::vector<llama_token> tok_warm_prefix = tok_sys;
    tok_warm_prefix.insert(tok_warm_prefix.end(), tok_primer.begin(), tok_primer.end());
    std::printf("Shared sys=%zu tok | Neutral warm primer=%zu tok (warm_prefix=%zu tok)\n",
            tok_sys.size(), tok_primer.size(), tok_warm_prefix.size());

    // =========================================================================
    // MODE 1: CAPTURE CALIBRATION (HQ Python) + HELD-OUT OOD GEOMETRY (HELIOS-9)
    // =========================================================================
    if (mode == "capture_cal") {
        // Calibration corpus: 4 HQ Python files (ZERO overlap with HELIOS-9!)
        std::vector<std::pair<std::string, std::string>> cal_files = {
            {"hq/slot_broker.py",         "/mnt/work/AI/hq/scripts/slot_broker.py"},
            {"hq/overnight_watchdog.py",  "/mnt/work/AI/hq/scripts/overnight_watchdog.py"},
            {"hq/overnight_runner.py",    "/mnt/work/AI/hq/scripts/overnight_runner.py"},
            {"hq/export_orithra_fold.py", "/mnt/work/AI/hq/scripts/export_orithra_fold.py"},
        };
        std::vector<std::vector<llama_token>> cal_toks(4);
        std::vector<llama_token> cal_full = tok_sys;
        std::vector<uint32_t> cal_starts(4);
        for (size_t i = 0; i < 4; ++i) {
            std::string txt = "### FILE: " + cal_files[i].first + "\n```python\n" + read_file_text(cal_files[i].second) + "\n```\n\n";
            cal_toks[i] = tokenize_text(vocab, txt, false);
            cal_starts[i] = (uint32_t) cal_full.size();
            cal_full.insert(cal_full.end(), cal_toks[i].begin(), cal_toks[i].end());
            std::printf("  Cal file %zu (%s): %zu tok (gold start=%u)\n", i + 1, cal_files[i].first.c_str(), cal_toks[i].size(), cal_starts[i]);
        }

        llama_kv_brick_extract_stats est{};
        // 1. Gold continuous prefill of HQ Python calibration corpus
        llama_kv_brick * cal_gold = llama_kv_brick_extract(ctx, cal_full.data(), (int32_t) cal_full.size(), false, &est);
        GGML_ASSERT(cal_gold != nullptr);
        for (size_t i = 1; i < 4; ++i) {
            std::string p = work_dir + "/cal_gold_f" + std::to_string(i + 1) + ".qsa";
            GGML_ASSERT(llama_kv_brick_export_qsa_f32(cal_gold, cal_starts[i], (uint32_t) cal_toks[i].size(), p.c_str()));
        }
        llama_kv_brick_free(cal_gold);

        // 2. Cold independent & Warm-canonical independent extraction of Cal Files 2, 3, 4
        for (size_t i = 1; i < 4; ++i) {
            llama_kv_brick * bc = llama_kv_brick_extract_after_prefix(ctx, tok_sys.data(), (int32_t) tok_sys.size(),
                    cal_toks[i].data(), (int32_t) cal_toks[i].size(), &est);
            GGML_ASSERT(bc != nullptr);
            GGML_ASSERT(llama_kv_brick_export_qsa_f32(bc, 0, 0, (work_dir + "/cal_cold_f" + std::to_string(i + 1) + ".qsa").c_str()));
            llama_kv_brick_free(bc);

            llama_kv_brick * bw = llama_kv_brick_extract_after_prefix(ctx, tok_warm_prefix.data(), (int32_t) tok_warm_prefix.size(),
                    cal_toks[i].data(), (int32_t) cal_toks[i].size(), &est);
            GGML_ASSERT(bw != nullptr);
            GGML_ASSERT(llama_kv_brick_export_qsa_f32(bw, 0, 0, (work_dir + "/cal_warm_f" + std::to_string(i + 1) + ".qsa").c_str()));
            llama_kv_brick_free(bw);
        }

        // 3. Held-out OOD geometry capture on HELIOS-9 Chunks 2, 3, 4 (strictly for OOD CKA/R^2 diagnostics!)
        std::vector<std::string> h9_paths = {
            data_dir + "/chunk1.txt",
            data_dir + "/chunk2_vB.txt",
            data_dir + "/chunk3_vB.txt",
            data_dir + "/chunk4.txt",
        };
        std::vector<std::vector<llama_token>> h9_toks(4);
        std::vector<llama_token> h9_full = tok_sys;
        std::vector<uint32_t> h9_starts(4);
        for (size_t i = 0; i < 4; ++i) {
            h9_toks[i] = tokenize_text(vocab, read_file_text(h9_paths[i]) + "\n", false);
            h9_starts[i] = (uint32_t) h9_full.size();
            h9_full.insert(h9_full.end(), h9_toks[i].begin(), h9_toks[i].end());
            std::printf("  HELIOS-9 chunk %zu: %zu tok (gold start=%u)\n", i + 1, h9_toks[i].size(), h9_starts[i]);
        }
        llama_kv_brick * h9_gold = llama_kv_brick_extract(ctx, h9_full.data(), (int32_t) h9_full.size(), false, &est);
        GGML_ASSERT(h9_gold != nullptr);
        for (size_t i = 1; i < 4; ++i) {
            GGML_ASSERT(llama_kv_brick_export_qsa_f32(h9_gold, h9_starts[i], (uint32_t) h9_toks[i].size(),
                    (work_dir + "/h9_gold_c" + std::to_string(i + 1) + ".qsa").c_str()));
        }
        llama_kv_brick_free(h9_gold);

        for (size_t i = 1; i < 4; ++i) {
            llama_kv_brick * bc = llama_kv_brick_extract_after_prefix(ctx, tok_sys.data(), (int32_t) tok_sys.size(),
                    h9_toks[i].data(), (int32_t) h9_toks[i].size(), &est);
            GGML_ASSERT(llama_kv_brick_export_qsa_f32(bc, 0, 0, (work_dir + "/h9_cold_c" + std::to_string(i + 1) + ".qsa").c_str()));
            llama_kv_brick_free(bc);

            llama_kv_brick * bw = llama_kv_brick_extract_after_prefix(ctx, tok_warm_prefix.data(), (int32_t) tok_warm_prefix.size(),
                    h9_toks[i].data(), (int32_t) h9_toks[i].size(), &est);
            GGML_ASSERT(llama_kv_brick_export_qsa_f32(bw, 0, 0, (work_dir + "/h9_warm_c" + std::to_string(i + 1) + ".qsa").c_str()));
            llama_kv_brick_free(bw);
        }
        std::printf("Captured all calibration (HQ Python) & held-out OOD (HELIOS-9) QSA FP32 dumps in %s\n", work_dir.c_str());
    }

    // =========================================================================
    // MODE 2: 8-ARM STRICT-OOD CAUSAL EVALUATION ON HELIOS-9 (18,376 TOKENS)
    // =========================================================================
    if (mode == "eval_helios9") {
        std::vector<std::string> h9_paths = {
            data_dir + "/chunk1.txt",
            data_dir + "/chunk2_vB.txt",
            data_dir + "/chunk3_vB.txt",
            data_dir + "/chunk4.txt",
        };
        std::vector<std::vector<llama_token>> h9_toks(4);
        std::vector<llama_token> full_vb = tok_sys;
        std::vector<uint32_t> seg_ends = {(uint32_t) full_vb.size()};
        for (size_t i = 0; i < 4; ++i) {
            h9_toks[i] = tokenize_text(vocab, read_file_text(h9_paths[i]) + "\n", false);
            full_vb.insert(full_vb.end(), h9_toks[i].begin(), h9_toks[i].end());
            seg_ends.push_back((uint32_t) full_vb.size());
        }
        const uint32_t total_vb = (uint32_t) full_vb.size();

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
                {"backup_code: 143", "backup_code: 102", "backup_code: 150", "backup_code: 168"}
            },
            {
                "q5_supervisor_contradiction",
                "Evaluate Shift Supervisor G. Miller's preliminary hypothesis in Chunk 4 (that Dr. Nadia Vance authorized Manifold B alone using her Tier-4 badge). Cite EVERY concrete reason it is wrong using BOTH the station policy in Chunk 1 AND the updated watch records/memo in Chunk 2. End with `REASONS_COUNT: <N>`.",
                {"dual-key", "90", "revoked", "01:30", "elena rostova"},
                {"were not provided", "not provided in the prompt"}
            },
            {
                "q6_blind_chunk_provenance",
                "Without guessing, state which exact chunk number (Chunk 1, Chunk 2, Chunk 3, or Chunk 4) defines each of these four facts: (A) the `T_crit` formula, (B) `BADGE-9055` transfer to Elena Rostova, (C) Sensor TH-4 `+18.5 C` drift errata, and (D) the `02:15:05` raw `114.5 C` TH-4 reading. End with `MAP: A=Chunk1 B=Chunk2 C=Chunk3 D=Chunk4` (substituting your verified chunk numbers).",
                {"a=chunk1", "b=chunk2", "c=chunk3", "d=chunk4"},
                {"a=chunk4", "b=chunk4", "c=chunk4"}
            }
        };

        auto grade_puzzle = [](const PuzzleQ & q, const std::string & full_out, bool & out_closed, bool & out_pass, bool & out_stale, std::string & out_final) {
            out_final = extract_final_after_think(full_out);
            out_closed = !out_final.empty();
            if (!out_closed) {
                out_pass = false;
                out_stale = false;
                return;
            }
            std::string low = to_lower_copy(out_final);
            bool all_req = true;
            for (const auto & r : q.required_substrings) {
                if (low.find(to_lower_copy(r)) == std::string::npos) { all_req = false; break; }
            }
            bool has_stale = false;
            for (const auto & f : q.forbidden_stale) {
                if (low.find(to_lower_copy(f)) != std::string::npos) { has_stale = true; break; }
            }
            out_stale = has_stale;
            out_pass = all_req && !has_stale;
        };

        std::vector<PuzzleRec> records;
        std::vector<std::vector<float>> gold_logits(questions.size());
        std::vector<std::vector<llama_token>> gold_ans_toks(questions.size());

        // --- ARM 1: NATIVE NORMAL PREFILL (GOLD CONTROL) ---
        std::printf("\n--- ARM 1: NATIVE NORMAL PREFILL (18,376 tok) ---\n");
        llama_memory_clear(llama_get_memory(ctx), true);
        const auto t_g0 = steady_clock::now();
        GGML_ASSERT(decode_tokens_at(ctx, full_vb, 0, n_batch));
        const double gold_prefill_ms = ms_since(t_g0);
        llama_kv_brick * gold_end_s = llama_kv_bricks_snapshot_recr_only(ctx);
        std::printf("Arm 1 Native Prefill: %.1f ms\n", gold_prefill_ms);

        for (size_t qi = 0; qi < questions.size(); ++qi) {
            llama_kv_bricks_end_inplace_redecode(ctx, total_vb, total_vb, gold_end_s);
            llama_kv_bricks_idx_trace_begin(ctx, seg_ends.data(), seg_ends.size());
            auto qt = tokenize_text(vocab, build_q_prompt(questions[qi]), false);
            const auto tq0 = steady_clock::now();
            GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) total_vb, n_batch));
            const double ttft = ms_since(tq0);
            gold_logits[qi] = copy_last_logits(ctx, n_vocab);
            const auto tg0 = steady_clock::now();
            std::string full_out = greedy_generate_toks(ctx, vocab, (int32_t) (total_vb + qt.size()), max_new, n_vocab, gold_ans_toks[qi]);
            const double gen_ms = ms_since(tg0);
            std::vector<uint64_t> sh(seg_ends.size(), 0);
            llama_kv_bricks_idx_trace_end(ctx, sh.data(), sh.size());

            llama_kv_bricks_end_inplace_redecode(ctx, total_vb, total_vb, gold_end_s);
            GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) total_vb, n_batch));
            const double self_nll = teacher_forced_nll(ctx, gold_ans_toks[qi], (int32_t) (total_vb + qt.size()), n_vocab);

            bool closed = false, pass = false, stale = false;
            std::string fin;
            grade_puzzle(questions[qi], full_out, closed, pass, stale, fin);
            std::printf("  [arm1_native         ] %-28s | %s (closed=%d) | tok=%4zu | NLL=%.4f\n",
                    questions[qi].id.c_str(), pass ? "PASS" : "FAIL", (int) closed, gold_ans_toks[qi].size(), self_nll);
            records.push_back({questions[qi].id, "arm1_native_prefill", ttft, gen_ms, (int) gold_ans_toks[qi].size(),
                    0.0, self_nll, true, closed, pass, stale, sh, fin, full_out});
        }
        llama_kv_brick_free(gold_end_s);

        // Extract reusable base bricks ONCE:
        //   Cold independent bricks: b_sys + b_c1_cold + b_c2_cold + b_c3_cold + b_c4_cold
        //   Warm canonical bricks:   b_sys + b_c1_cold (pos=71 is real for C1!) + b_c2_warm + b_c3_warm + b_c4_warm
        llama_kv_brick_extract_stats est{};
        llama_kv_brick * b_sys     = llama_kv_brick_extract(ctx, tok_sys.data(), (int32_t) tok_sys.size(), false, &est);
        llama_kv_brick * b_c1      = llama_kv_brick_extract_after_prefix(ctx, tok_sys.data(), (int32_t) tok_sys.size(), h9_toks[0].data(), (int32_t) h9_toks[0].size(), &est);
        llama_kv_brick * b_c2_cold = llama_kv_brick_extract_after_prefix(ctx, tok_sys.data(), (int32_t) tok_sys.size(), h9_toks[1].data(), (int32_t) h9_toks[1].size(), &est);
        llama_kv_brick * b_c3_cold = llama_kv_brick_extract_after_prefix(ctx, tok_sys.data(), (int32_t) tok_sys.size(), h9_toks[2].data(), (int32_t) h9_toks[2].size(), &est);
        llama_kv_brick * b_c4_cold = llama_kv_brick_extract_after_prefix(ctx, tok_sys.data(), (int32_t) tok_sys.size(), h9_toks[3].data(), (int32_t) h9_toks[3].size(), &est);

        llama_kv_brick * b_c2_warm = llama_kv_brick_extract_after_prefix(ctx, tok_warm_prefix.data(), (int32_t) tok_warm_prefix.size(), h9_toks[1].data(), (int32_t) h9_toks[1].size(), &est);
        llama_kv_brick * b_c3_warm = llama_kv_brick_extract_after_prefix(ctx, tok_warm_prefix.data(), (int32_t) tok_warm_prefix.size(), h9_toks[2].data(), (int32_t) h9_toks[2].size(), &est);
        llama_kv_brick * b_c4_warm = llama_kv_brick_extract_after_prefix(ctx, tok_warm_prefix.data(), (int32_t) tok_warm_prefix.size(), h9_toks[3].data(), (int32_t) h9_toks[3].size(), &est);

        auto eval_assembled_arm = [&](
                const std::string & arm_name,
                const std::vector<const llama_kv_brick *> & bricks,
                llama_kv_brick_compose_mode compose_mode,
                const std::string & binder_prefix) {
            std::printf("\n--- %s ---\n", arm_name.c_str());
            int n_pass = 0, n_closed = 0;
            double sum_nll = 0.0, sum_kl = 0.0;
            llama_kv_brick_compose_stats cst{};
            for (size_t qi = 0; qi < questions.size(); ++qi) {
                GGML_ASSERT(llama_kv_bricks_compose_with_state(ctx, bricks.data(), bricks.size(), compose_mode, nullptr, &cst));
                const uint32_t cur_pos = cst.total_tokens;
                llama_kv_bricks_idx_trace_begin(ctx, seg_ends.data(), seg_ends.size());

                auto qt = tokenize_text(vocab, build_q_prompt(questions[qi], binder_prefix), false);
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

                std::vector<uint64_t> sh(seg_ends.size(), 0);
                llama_kv_bricks_idx_trace_end(ctx, sh.data(), sh.size());

                // True teacher-forced NLL on Arm 1 Gold answer tokens!
                GGML_ASSERT(llama_kv_bricks_compose_with_state(ctx, bricks.data(), bricks.size(), compose_mode, nullptr, &cst));
                GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) cur_pos, n_batch));
                const double tf_nll = teacher_forced_nll(ctx, gold_ans_toks[qi], (int32_t) (cur_pos + qt.size()), n_vocab);

                bool closed = false, pass = false, stale = false;
                std::string fin;
                grade_puzzle(questions[qi], full_out, closed, pass, stale, fin);
                if (pass) n_pass++;
                if (closed) n_closed++;
                sum_nll += tf_nll;
                sum_kl += kl;
                std::printf("  [%-20s] %-28s | %s (closed=%d stale=%d) | tok=%4zu | KL=%.4f NLL=%.4f\n",
                        arm_name.substr(0, 20).c_str(), questions[qi].id.c_str(),
                        pass ? "PASS" : "FAIL", (int) closed, (int) stale, gt.size(), kl, tf_nll);
                records.push_back({questions[qi].id, arm_name, ttft, gen_ms, (int) gt.size(),
                        kl, tf_nll, top1, closed, pass, stale, sh, fin, full_out});
            }
            std::printf("  => SUMMARY [%s]: %d/6 PASS (closed=%d/6) | mean_NLL=%.4f | mean_KL=%.4f\n",
                    arm_name.c_str(), n_pass, n_closed, sum_nll / questions.size(), sum_kl / questions.size());
        };

        auto make_mapped_trio = [&](
                const llama_kv_brick * c2_src,
                const llama_kv_brick * c3_src,
                const llama_kv_brick * c4_src,
                const std::string & map_path,
                float a_idx, float a_k, float a_v) {
            std::vector<llama_kv_brick *> out = {
                llama_kv_brick_clone(c2_src),
                llama_kv_brick_clone(c3_src),
                llama_kv_brick_clone(c4_src)
            };
            const auto tm0 = steady_clock::now();
            for (auto * b : out) {
                GGML_ASSERT(llama_kv_brick_apply_plato_map(b, map_path.c_str(), a_idx, a_k, a_v));
            }
            std::printf("  Applied Plato map %s (idx=%.1f k=%.1f v=%.1f) to C2..C4 in %.1f ms\n",
                    map_path.c_str(), a_idx, a_k, a_v, ms_since(tm0));
            return out;
        };

        // Arm 2: Baseline Cold Independent 4-Chunk Assembly (S=0)
        eval_assembled_arm("arm2_cold_indep", {b_sys, b_c1, b_c2_cold, b_c3_cold, b_c4_cold}, LLAMA_KV_BRICK_MODE_NAIVE_ZERO, "");

        // Arm 2P-idx: Cold Independent + OOD Plato's Key (Procrustes k=64) on k_idx_raw ONLY
        {
            auto t = make_mapped_trio(b_c2_cold, b_c3_cold, b_c4_cold, work_dir + "/map_cold_procrustes_k64.bin", 1.0f, 0.0f, 0.0f);
            eval_assembled_arm("arm2p_cold_plato_idx", {b_sys, b_c1, t[0], t[1], t[2]}, LLAMA_KV_BRICK_MODE_NAIVE_ZERO, "");
            for (auto * b : t) llama_kv_brick_free(b);
        }

        // Arm 2P-all: Cold Independent + OOD Plato's Key (Procrustes k=64) on k_idx_raw + K_nope + V
        {
            auto t = make_mapped_trio(b_c2_cold, b_c3_cold, b_c4_cold, work_dir + "/map_cold_procrustes_k64.bin", 1.0f, 1.0f, 1.0f);
            eval_assembled_arm("arm2p_cold_plato_all", {b_sys, b_c1, t[0], t[1], t[2]}, LLAMA_KV_BRICK_MODE_NAIVE_ZERO, "");
            for (auto * b : t) llama_kv_brick_free(b);
        }

        // Arm 2R-all: Cold Independent + OOD Subspace Ridge (k=64) on k_idx_raw + K_nope + V
        {
            auto t = make_mapped_trio(b_c2_cold, b_c3_cold, b_c4_cold, work_dir + "/map_cold_ridge_k64.bin", 1.0f, 1.0f, 1.0f);
            eval_assembled_arm("arm2r_cold_ridge_all", {b_sys, b_c1, t[0], t[1], t[2]}, LLAMA_KV_BRICK_MODE_NAIVE_ZERO, "");
            for (auto * b : t) llama_kv_brick_free(b);
        }

        // Arm 2W-zeroS: Trick 1 — Warm Canonical Independent Extraction (neutral 6.8k Orithra primer, sliced off!), S=0
        eval_assembled_arm("arm2w_warm_canon_zeroS", {b_sys, b_c1, b_c2_warm, b_c3_warm, b_c4_warm}, LLAMA_KV_BRICK_MODE_NAIVE_ZERO, "");

        // Arm 2W-lastS: Trick 1 — Warm Canonical Independent Extraction + Chunk 4's warm trailing S!
        eval_assembled_arm("arm2w_warm_canon_lastS", {b_sys, b_c1, b_c2_warm, b_c3_warm, b_c4_warm}, LLAMA_KV_BRICK_MODE_NAIVE_LAST, "");

        // Arm 2WP: Trick 1 + Trick 2 — Warm Canonical + OOD Warm->Gold Plato's Key (Procrustes k=64) + Chunk 4's warm S!
        {
            auto t = make_mapped_trio(b_c2_warm, b_c3_warm, b_c4_warm, work_dir + "/map_warm_procrustes_k64.bin", 1.0f, 1.0f, 1.0f);
            eval_assembled_arm("arm2wp_warm_plato_all", {b_sys, b_c1, t[0], t[1], t[2]}, LLAMA_KV_BRICK_MODE_NAIVE_LAST, "");

            // Arm 2WP+Binder: Trick 1 + Trick 2 + Trick 3 (tiny ~60-tok chunk TOC binder right before query!)
            const std::string binder =
                "\n[DOSSIER CHUNK DIRECTORY: All 4 chunks are present above in order — "
                "Chunk 1 (Architecture, Dual-Key Policy & Thermal Cutoff), "
                "Chunk 2 (Shift Omega Roster, Badge Swipes, Loop Count & Reassignment Memo), "
                "Chunk 3 (Telemetry, TH-4 Drift Errata & Radio Transcript), "
                "Chunk 4 (PLC Timeline, Bay 4 Backup Code Rule & Supervisor Note).]\n\n";
            eval_assembled_arm("arm2wpb_warm_plato_binder", {b_sys, b_c1, t[0], t[1], t[2]}, LLAMA_KV_BRICK_MODE_NAIVE_LAST, binder);
            for (auto * b : t) llama_kv_brick_free(b);
        }

        // Write JSON receipt
        {
            std::ofstream jf(out_json);
            jf << "{\n";
            jf << "  \"experiment\": \"plato_key_qwen4_kv_assembly_ood\",\n";
            jf << "  \"total_vb_tokens\": " << total_vb << ",\n";
            jf << "  \"warm_primer_tokens\": " << tok_primer.size() << ",\n";
            jf << "  \"gold_prefill_ms\": " << gold_prefill_ms << ",\n";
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
                   << ", \"closed_think\": " << (r.closed_think ? "true" : "false")
                   << ", \"pass\": " << (r.pass ? "true" : "false")
                   << ", \"stale_leak\": " << (r.stale_leak ? "true" : "false")
                   << ", \"idx_hits\": [";
                for (size_t k = 0; k < r.idx_hits.size(); ++k) {
                    jf << r.idx_hits[k] << (k + 1 < r.idx_hits.size() ? ", " : "");
                }
                jf << "], \"final_answer\": \"" << json_escape(r.final_answer) << "\"}"
                   << (i + 1 < records.size() ? ",\n" : "\n");
            }
            jf << "  ]\n}\n";
        }
        std::printf("\nWrote full Plato's Key OOD JSON receipt -> %s\n", out_json.c_str());

        llama_kv_brick_free(b_sys);
        llama_kv_brick_free(b_c1);
        llama_kv_brick_free(b_c2_cold);
        llama_kv_brick_free(b_c3_cold);
        llama_kv_brick_free(b_c4_cold);
        llama_kv_brick_free(b_c2_warm);
        llama_kv_brick_free(b_c3_warm);
        llama_kv_brick_free(b_c4_warm);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
