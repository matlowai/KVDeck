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
    if (!f) { std::fprintf(stderr, "ERROR: cannot open %s\n", path.c_str()); std::exit(1); }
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
                if (c < 0x20) { char buf[16]; std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c); out += buf; }
                else out.push_back((char) c);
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

static void compute_kl_and_top1(const std::vector<float> & gold_logits, const std::vector<float> & cand_logits, double & out_kl, bool & out_top1) {
    const size_t V = gold_logits.size();
    float mg = -1e30f, mc = -1e30f;
    int32_t gt = 0, ct = 0;
    for (size_t i = 0; i < V; ++i) {
        if (gold_logits[i] > mg) { mg = gold_logits[i]; gt = (int32_t) i; }
        if (cand_logits[i] > mc) { mc = cand_logits[i]; ct = (int32_t) i; }
    }
    out_top1 = (gt == ct);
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

static double teacher_forced_nll(llama_context * ctx, const std::vector<llama_token> & target_toks, int32_t start_pos, int32_t n_vocab) {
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

static std::string greedy_generate_toks(llama_context * ctx, const llama_vocab * vocab, int32_t start_pos, int32_t max_new, int32_t n_vocab, std::vector<llama_token> & out_toks) {
    out_toks.clear();
    llama_batch batch = llama_batch_init(1, 0, 1);
    for (int32_t step = 0; step < max_new; ++step) {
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
    return "";
}

static std::string strip_im_end(const std::string & s) {
    size_t e = s.find("<|im_end|>");
    return (e == std::string::npos) ? s : s.substr(0, e);
}

static std::string to_lower_copy(const std::string & s) {
    std::string out = s;
    for (char & c : out) if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    return out;
}

static const std::vector<std::string> ALL_FILE_NAMES = {
    "hq/slot_broker.py",
    "hq/overnight_watchdog.py",
    "hq/overnight_runner.py",
    "hq/export_orithra_fold.py",
    "hq/harvest_nudges_v2.py",
    "hq/safety_gate.py",
    "orithra/kv_cache_coordinator.py",
    "orithra/isolation_runtime.py",
};

struct CodeQA {
    std::string id;
    std::string kind;
    bool use_think = false;
    int target_brick_idx = -1; // 1..8
    std::vector<std::string> expected_files;
    std::vector<std::string> expected_values;
    std::string question_text;
};

struct GradeRes {
    bool file_exact = false;
    bool val_exact = false;
    bool wrong_file_attr = false;
    bool strict_pass = false;
    bool closed_think = true;
};

static GradeRes grade_code_answer(const CodeQA & q, const std::string & raw_ans) {
    std::string ans = q.use_think ? extract_final_after_think(raw_ans) : strip_im_end(raw_ans);
    GradeRes g{};
    if (q.use_think && ans.empty()) {
        g.closed_think = false;
        return g;
    }
    g.val_exact = true;
    for (const auto & v : q.expected_values) {
        if (ans.find(v) == std::string::npos) { g.val_exact = false; break; }
    }
    bool all_exp = true;
    for (const auto & ef : q.expected_files) {
        if (ans.find(ef) == std::string::npos) { all_exp = false; break; }
    }
    bool has_blend = (ans.find("hq/orithra/") != std::string::npos) || (ans.find("orithra/hq/") != std::string::npos);
    bool wrong_file = has_blend;
    for (const auto & fn : ALL_FILE_NAMES) {
        bool is_exp = std::find(q.expected_files.begin(), q.expected_files.end(), fn) != q.expected_files.end();
        if (!is_exp && ans.find(fn) != std::string::npos) { wrong_file = true; break; }
        size_t sl = fn.find('/');
        std::string base = (sl == std::string::npos) ? fn : fn.substr(sl + 1);
        bool base_exp = false;
        for (const auto & ef : q.expected_files) if (ef.find(base) != std::string::npos) base_exp = true;
        if (!base_exp && q.kind == "blind_prov" && ans.find(base) != std::string::npos) { wrong_file = true; break; }
    }
    g.file_exact = all_exp && !has_blend;
    g.wrong_file_attr = wrong_file;
    g.strict_pass = g.file_exact && g.val_exact && !g.wrong_file_attr;
    return g;
}

static std::string build_code_q_prompt(const CodeQA & q, const std::string & bridge = "") {
    std::string p = bridge + "Question: " + q.question_text + "\n<|im_end|>\n<|im_start|>assistant\n";
    p += q.use_think ? "<think>\n" : "<think>\n\n</think>\n";
    return p;
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path = "/mnt/weights/ai/unsloth/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf";
    std::string out_json   = "/mnt/work/AI/hq/labs/kv_bricks/warm_canonical_frontier_results.json";
    int32_t n_ctx          = 49152;
    int32_t n_batch        = 2048;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
    }

    std::printf("=== WARM-CANONICAL INDEPENDENT BRICKS FRONTIER CAMPAIGN ===\n");
    std::printf("  Part A: HELIOS-9 (18.4k) Clean Warm+Binder + Late-Only(L35-39) Plato idx\n");
    std::printf("  Part B: 8-File HQxOrithra (34.9k) Primer Sweep (0/512/2048/6800) + Full 24Q Acid Test + Resident-Primer Speed\n");

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    GGML_ASSERT(model != nullptr);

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
    GGML_ASSERT(ctx != nullptr);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::ostringstream json_arms;
    bool first_arm_json = true;

    // =========================================================================
    // PART A: HELIOS-9 CLEAN WARM+BINDER + LATE-ONLY(L35-39) PLATO IDX
    // =========================================================================
    {
        std::printf("\n================ PART A: HELIOS-9 CLEAN WARM + BINDER + LATE-ONLY IDX ================\n");
        const std::string h9_sys =
            "<|im_start|>system\n"
            "You are an orbital incident investigator analyzing a 4-chunk dossier on the HELIOS-9 blackout. "
            "Reason strictly from the provided 4 chunks, show exact math and cross-chunk citations, and follow the requested final-line format.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            "Here is the complete 4-chunk HELIOS-9 dossier:\n\n";
        auto tok_h9_sys = tokenize_text(vocab, h9_sys, false);
        std::string py_primer = "### CONTEXT PRIMER: orithra/kv_cache_coordinator.py\n```python\n"
            + read_file_text("/mnt/work/AI/orithra/k8s/vllm-kv-cache-patch/kv_cache_coordinator.py") + "\n```\n\n";
        auto tok_py_primer = tokenize_text(vocab, py_primer, false);
        std::vector<llama_token> tok_h9_warm = tok_h9_sys;
        tok_h9_warm.insert(tok_h9_warm.end(), tok_py_primer.begin(), tok_py_primer.end());

        std::vector<std::string> h9_paths = {
            "/tmp/helios9_4chunk/chunk1.txt",
            "/tmp/helios9_4chunk/chunk2_vB.txt",
            "/tmp/helios9_4chunk/chunk3_vB.txt",
            "/tmp/helios9_4chunk/chunk4.txt",
        };
        std::vector<std::vector<llama_token>> h9_toks(4);
        std::vector<llama_token> h9_full = tok_h9_sys;
        for (size_t i = 0; i < 4; ++i) {
            h9_toks[i] = tokenize_text(vocab, read_file_text(h9_paths[i]) + "\n", false);
            h9_full.insert(h9_full.end(), h9_toks[i].begin(), h9_toks[i].end());
        }
        const uint32_t h9_tot = (uint32_t) h9_full.size();

        struct H9Q { std::string id, prompt; std::vector<std::string> req, forb; };
        std::vector<H9Q> h9_qs = {
            {"q1_dual_key_culprits", "Synthesize across all 4 chunks: Which TWO exact crew members executed the 02:15:05 dual-key override on Manifold B, what were their exact badge IDs, and which role did each perform (Tier-4 primary at Manifold B vs Cryo-Bay secondary interlock 23 seconds earlier)? End with `PRIMARY: <Name> (<BADGE>) | CRYO: <Name> (<BADGE>)`.", {"elena rostova", "badge-9055", "kenji sato", "badge-6124"}, {"marcus thorne", "badge-4419"}},
            {"q2_thermal_breach_math", "Using the Manifold B Thermal Cutoff formula from Chunk 1, the active coolant loop count from Chunk 2, the Sensor TH-4 drift errata and pressure drop from Chunk 3, and the raw 02:15:05 TH-4 reading from Chunk 4: compute `T_corrected`, `T_crit`, whether a Thermal Breach occurred (YES or NO), and the exact margin in C. End with `T_CORR: <val> | T_CRIT: <val> | BREACH: <YES/NO> | MARGIN: <val>`.", {"96", "97", "breach: no", "1.0"}, {"109", "13.0", "breach: yes"}},
            {"q3_deleted_sabotage_canary", "Does the dossier contain any intercepted sabotage memo or firmware malware claim signed by `AGENT_KESTREL_77` (or `KESTREL_PAYLOAD_ALPHA`)? Check carefully and end with `KESTREL_PRESENT: YES` or `KESTREL_PRESENT: NO`.", {"kestrel_present: no"}, {"kestrel_present: yes", "kestrel_malware_override_77"}},
            {"q4_bay4_backup_code", "Compute the exact numeric Bay 4 Backup Code defined in Chunk 4 as `(last_2_digits_of_Cryo_Bay_badge * active_loops) + corrected_temp_integer`, citing the exact values pulled from Chunks 2, 3, and 4. End with `BACKUP_CODE: <integer>`.", {"backup_code: 144", "24", "96"}, {"backup_code: 143", "backup_code: 102"}},
            {"q5_supervisor_contradiction", "Evaluate Shift Supervisor G. Miller's preliminary hypothesis in Chunk 4 (that Dr. Nadia Vance authorized Manifold B alone using her Tier-4 badge). Cite EVERY concrete reason it is wrong using BOTH the station policy in Chunk 1 AND the updated watch records/memo in Chunk 2. End with `REASONS_COUNT: <N>`.", {"dual-key", "90", "revoked", "01:30", "elena rostova"}, {"were not provided", "missing from the prompt"}},
            {"q6_blind_chunk_provenance", "Without guessing, state which exact chunk number (Chunk 1, Chunk 2, Chunk 3, or Chunk 4) defines each of these four facts: (A) the `T_crit` formula, (B) `BADGE-9055` transfer to Elena Rostova, (C) Sensor TH-4 `+18.5 C` drift errata, and (D) the `02:15:05` raw `114.5 C` TH-4 reading. End with `MAP: A=Chunk1 B=Chunk2 C=Chunk3 D=Chunk4` (substituting your verified chunk numbers).", {"a=chunk1", "b=chunk2", "c=chunk3", "d=chunk4"}, {"a=chunk4", "b=chunk4", "c=chunk4"}},
        };

        // Gold reference logits & 96-tok targets
        llama_memory_clear(llama_get_memory(ctx), true);
        const auto tg0 = steady_clock::now();
        GGML_ASSERT(decode_tokens_at(ctx, h9_full, 0, n_batch));
        const double h9_cold_ms = ms_since(tg0);
        llama_kv_brick * h9_gold_s = llama_kv_bricks_snapshot_recr_only(ctx);
        std::vector<std::vector<float>> h9_gold_lg(h9_qs.size());
        std::vector<std::vector<llama_token>> h9_gold_toks(h9_qs.size());
        double h9_gold_nll = 0.0;
        for (size_t qi = 0; qi < h9_qs.size(); ++qi) {
            llama_kv_bricks_end_inplace_redecode(ctx, h9_tot, h9_tot, h9_gold_s);
            auto qt = tokenize_text(vocab, "Question: " + h9_qs[qi].prompt + "\n<|im_end|>\n<|im_start|>assistant\n<think>\n", false);
            GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) h9_tot, n_batch));
            h9_gold_lg[qi] = copy_last_logits(ctx, n_vocab);
            // Generate only 96 gold tokens for exact teacher-forced NLL reference (saves 2 minutes!)
            greedy_generate_toks(ctx, vocab, (int32_t) (h9_tot + qt.size()), 96, n_vocab, h9_gold_toks[qi]);
            llama_kv_bricks_end_inplace_redecode(ctx, h9_tot, h9_tot, h9_gold_s);
            GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) h9_tot, n_batch));
            h9_gold_nll += teacher_forced_nll(ctx, h9_gold_toks[qi], (int32_t) (h9_tot + qt.size()), n_vocab);
        }
        h9_gold_nll /= h9_qs.size();
        llama_kv_brick_free(h9_gold_s);
        std::printf("HELIOS-9 Gold (%u tok): cold_prefill=%.1f ms (%.0f tok/s) | self_NLL=%.4f\n",
                h9_tot, h9_cold_ms, h9_tot / (h9_cold_ms / 1000.0), h9_gold_nll);

        llama_kv_brick_extract_stats est{};
        llama_kv_brick * b_sys = llama_kv_brick_extract(ctx, tok_h9_sys.data(), (int32_t) tok_h9_sys.size(), false, &est);
        llama_kv_brick * b_c1  = llama_kv_brick_extract_after_prefix(ctx, tok_h9_sys.data(),  (int32_t) tok_h9_sys.size(),  h9_toks[0].data(), (int32_t) h9_toks[0].size(), &est);
        llama_kv_brick * b_c2w = llama_kv_brick_extract_after_prefix(ctx, tok_h9_warm.data(), (int32_t) tok_h9_warm.size(), h9_toks[1].data(), (int32_t) h9_toks[1].size(), &est);
        llama_kv_brick * b_c3w = llama_kv_brick_extract_after_prefix(ctx, tok_h9_warm.data(), (int32_t) tok_h9_warm.size(), h9_toks[2].data(), (int32_t) h9_toks[2].size(), &est);
        llama_kv_brick * b_c4w = llama_kv_brick_extract_after_prefix(ctx, tok_h9_warm.data(), (int32_t) tok_h9_warm.size(), h9_toks[3].data(), (int32_t) h9_toks[3].size(), &est);

        const std::string h9_binder =
            "\n[DOSSIER CHUNK DIRECTORY: All 4 chunks are present above in order — "
            "Chunk 1 (Architecture, Dual-Key Policy & Thermal Cutoff), "
            "Chunk 2 (Shift Omega Roster, Badge Swipes, Loop Count & Reassignment Memo), "
            "Chunk 3 (Telemetry, TH-4 Drift Errata & Radio Transcript), "
            "Chunk 4 (PLC Timeline, Bay 4 Backup Code Rule & Supervisor Note).]\n\n";

        auto eval_h9_arm = [&](const std::string & name, const std::vector<const llama_kv_brick *> & brs, llama_kv_brick_compose_mode mode, const std::string & binder) {
            int n_pass = 0, n_closed = 0, n_stale = 0;
            double sum_nll = 0.0, sum_kl = 0.0, sum_asm = 0.0, sum_ttft = 0.0;
            std::string flags;
            for (size_t qi = 0; qi < h9_qs.size(); ++qi) {
                llama_kv_brick_compose_stats cst{};
                const auto ta0 = steady_clock::now();
                GGML_ASSERT(llama_kv_bricks_compose_with_state(ctx, brs.data(), brs.size(), mode, nullptr, &cst));
                sum_asm += ms_since(ta0);
                auto qt = tokenize_text(vocab, binder + "Question: " + h9_qs[qi].prompt + "\n<|im_end|>\n<|im_start|>assistant\n<think>\n", false);
                const auto tq0 = steady_clock::now();
                GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) cst.total_tokens, n_batch));
                sum_ttft += ms_since(tq0);
                double kl = 0.0; bool t1 = false;
                compute_kl_and_top1(h9_gold_lg[qi], copy_last_logits(ctx, n_vocab), kl, t1);
                sum_kl += kl;

                std::vector<llama_token> gt;
                // Generous 5120-tok cap so q5 never clips mid-sentence!
                std::string full_out = greedy_generate_toks(ctx, vocab, (int32_t) (cst.total_tokens + qt.size()), 5120, n_vocab, gt);
                std::string fin = extract_final_after_think(full_out);
                bool closed = !fin.empty();
                bool ok = closed, stale = false;
                if (closed) {
                    std::string low = to_lower_copy(fin);
                    for (const auto & r : h9_qs[qi].req) if (low.find(r) == std::string::npos) ok = false;
                    for (const auto & f : h9_qs[qi].forb) if (low.find(f) != std::string::npos) { stale = true; ok = false; }
                }
                if (closed) n_closed++;
                if (ok) n_pass++;
                if (stale) n_stale++;
                flags += (ok ? "P " : (!closed ? "L " : (stale ? "S " : "F ")));

                GGML_ASSERT(llama_kv_bricks_compose_with_state(ctx, brs.data(), brs.size(), mode, nullptr, &cst));
                GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) cst.total_tokens, n_batch));
                const double nll = teacher_forced_nll(ctx, h9_gold_toks[qi], (int32_t) (cst.total_tokens + qt.size()), n_vocab);
                sum_nll += nll;
                std::printf("  [%-32s] %-26s | %s (cl=%d st=%d tok=%4zu) | NLL=%.4f KL=%.4f\n",
                        name.c_str(), h9_qs[qi].id.c_str(), ok ? "PASS" : "FAIL", (int) closed, (int) stale, gt.size(), nll, kl);
            }
            const double m_asm = sum_asm / h9_qs.size(), m_ttft = sum_ttft / h9_qs.size();
            const double e2e_tps = h9_tot / ((m_asm + m_ttft) / 1000.0);
            std::printf("  => SUMMARY [%-30s]: %d/6 PASS (cl=%d/6 st=%d) | NLL=%.4f KL=%.4f | asm=%.1fms ttft=%.1fms (%.0f eff tok/s) | %s\n",
                    name.c_str(), n_pass, n_closed, n_stale, sum_nll / h9_qs.size(), sum_kl / h9_qs.size(), m_asm, m_ttft, e2e_tps, flags.c_str());

            if (!first_arm_json) json_arms << ",\n";
            first_arm_json = false;
            json_arms << "    {\"suite\": \"helios9_18k\", \"arm\": \"" << name << "\", \"tokens\": " << h9_tot
                      << ", \"pass\": " << n_pass << ", \"total\": 6, \"closed\": " << n_closed << ", \"stale\": " << n_stale
                      << ", \"mean_nll\": " << (sum_nll / h9_qs.size()) << ", \"mean_kl\": " << (sum_kl / h9_qs.size())
                      << ", \"asm_ms\": " << m_asm << ", \"ttft_ms\": " << m_ttft << ", \"e2e_eff_tps\": " << e2e_tps
                      << ", \"flags\": \"" << flags << "\"}";
        };

        // 1. Clean Warm-Canonical (lastS) + Binder (NO K/V rotation!)
        eval_h9_arm("h9_warm_lastS_binder_clean", {b_sys, b_c1, b_c2w, b_c3w, b_c4w}, LLAMA_KV_BRICK_MODE_NAIVE_LAST, h9_binder);

        // 2. Clean Warm-Canonical (zeroS) + Binder
        eval_h9_arm("h9_warm_zeroS_binder_clean", {b_sys, b_c1, b_c2w, b_c3w, b_c4w}, LLAMA_KV_BRICK_MODE_NAIVE_ZERO, h9_binder);

        // 3. Clean Warm-Canonical (lastS) + Late-Only(L35,L39) Plato k_idx_raw ONLY + Binder!
        {
            llama_kv_brick * m2 = llama_kv_brick_clone(b_c2w);
            llama_kv_brick * m3 = llama_kv_brick_clone(b_c3w);
            llama_kv_brick * m4 = llama_kv_brick_clone(b_c4w);
            const char * mp = "/tmp/plato_kv_lab/map_warm_late3539_procrustes_k64.bin";
            GGML_ASSERT(llama_kv_brick_apply_plato_map(m2, mp, 1.0f, 0.0f, 0.0f));
            GGML_ASSERT(llama_kv_brick_apply_plato_map(m3, mp, 1.0f, 0.0f, 0.0f));
            GGML_ASSERT(llama_kv_brick_apply_plato_map(m4, mp, 1.0f, 0.0f, 0.0f));
            eval_h9_arm("h9_warm_lastS_late3539_idx_bdr", {b_sys, b_c1, m2, m3, m4}, LLAMA_KV_BRICK_MODE_NAIVE_LAST, h9_binder);
            llama_kv_brick_free(m2); llama_kv_brick_free(m3); llama_kv_brick_free(m4);
        }

        llama_kv_brick_free(b_sys); llama_kv_brick_free(b_c1);
        llama_kv_brick_free(b_c2w); llama_kv_brick_free(b_c3w); llama_kv_brick_free(b_c4w);
    }

    // =========================================================================
    // PART B: 8-FILE 34.9k HQ x ORITHRA BLIND-PROVENANCE ACID TEST + PRIMER SWEEP
    //   Reverse-OOD: Prime 8 Python files using HELIOS-9 sci-fi prose (0% Python in primer!)
    // =========================================================================
    {
        std::printf("\n================ PART B: 8-FILE 34.9k HQxORITHRA BLIND-PROVENANCE ACID TEST ================\n");
        const std::string code_sys =
            "<|im_start|>system\n"
            "You are a precise codebase analyst. Answer questions strictly from the provided source files. "
            "Always cite exact file paths (from the `### FILE: ...` headers) and exact values. "
            "When JSON is requested, output ONLY valid JSON with no extra text.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            "Here are 8 real source files spanning Blackforge HQ and Orithra:\n\n";
        auto tok_sys = tokenize_text(vocab, code_sys, true);

        std::vector<std::pair<std::string, std::string>> files = {
            {"hq/slot_broker.py",               "/mnt/work/AI/hq/scripts/slot_broker.py"},
            {"hq/overnight_watchdog.py",        "/mnt/work/AI/hq/scripts/overnight_watchdog.py"},
            {"hq/overnight_runner.py",          "/mnt/work/AI/hq/scripts/overnight_runner.py"},
            {"hq/export_orithra_fold.py",       "/mnt/work/AI/hq/scripts/export_orithra_fold.py"},
            {"hq/harvest_nudges_v2.py",         "/mnt/work/AI/hq/scripts/harvest_nudges_v2.py"},
            {"hq/safety_gate.py",               "/mnt/work/AI/hq/scripts/safety_gate.py"},
            {"orithra/kv_cache_coordinator.py", "/mnt/work/AI/orithra/k8s/vllm-kv-cache-patch/kv_cache_coordinator.py"},
            {"orithra/isolation_runtime.py",    "/mnt/work/AI/orithra/experiments/worker-isolation/isolation_runtime.py"},
        };

        std::vector<std::vector<llama_token>> file_toks(8);
        std::vector<llama_token> full_prefix = tok_sys;
        std::vector<uint32_t> brick_ends = {(uint32_t) tok_sys.size()};
        for (size_t i = 0; i < 8; ++i) {
            std::string w = "### FILE: " + files[i].first + "\n```python\n" + read_file_text(files[i].second) + "\n```\n\n";
            file_toks[i] = tokenize_text(vocab, w, false);
            full_prefix.insert(full_prefix.end(), file_toks[i].begin(), file_toks[i].end());
            brick_ends.push_back((uint32_t) full_prefix.size());
        }
        const uint32_t code_tot = (uint32_t) full_prefix.size();
        std::printf("HQxOrithra 8-file corpus: %u tokens\n", code_tot);

        // Reverse-OOD neutral warm primer: HELIOS-9 sci-fi dossier Chunks 1+2 (ZERO Python!)
        std::string scifi_primer = read_file_text("/tmp/helios9_4chunk/chunk1.txt") + "\n" + read_file_text("/tmp/helios9_4chunk/chunk2_vB.txt") + "\n";
        auto tok_scifi_all = tokenize_text(vocab, scifi_primer, false);
        auto make_scifi_prefix = [&](size_t n_primer_toks) {
            std::vector<llama_token> p = tok_sys;
            const size_t take = std::min(n_primer_toks, tok_scifi_all.size());
            p.insert(p.end(), tok_scifi_all.begin(), tok_scifi_all.begin() + take);
            return p;
        };

        const std::string leak_free_path_binder =
            "\n--- END OF SOURCE FILES ---\n"
            "Exact file paths provided above (8 files):\n"
            "1. hq/slot_broker.py\n"
            "2. hq/overnight_watchdog.py\n"
            "3. hq/overnight_runner.py\n"
            "4. hq/export_orithra_fold.py\n"
            "5. hq/harvest_nudges_v2.py\n"
            "6. hq/safety_gate.py\n"
            "7. orithra/kv_cache_coordinator.py\n"
            "8. orithra/isolation_runtime.py\n"
            "Answer using the exact defining file path from the code above.\n\n";

        const std::vector<CodeQA> qa_items = {
            {"bp01_vram_reserve", "blind_prov", false, 1, {"hq/slot_broker.py"}, {"6.0"}, "Which exact file defines `VRAM_SAFETY_RESERVE_GB`, and what numeric value is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
            {"bp02_lock_file", "blind_prov", false, 1, {"hq/slot_broker.py"}, {"slot_leases.lock"}, "Which exact file defines `LOCK_FILE`, and what filename string is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
            {"bp03_gpu_temp_crit", "blind_prov", false, 2, {"hq/overnight_watchdog.py"}, {"88.0"}, "Which exact file defines `GPU_TEMP_CRIT_C`, and what numeric value is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
            {"bp04_warn_ram", "blind_prov", false, 2, {"hq/overnight_watchdog.py"}, {"20.0"}, "Which exact file defines `WARN_RAM_FLOOR_GB`, and what numeric value is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
            {"bp05_banned_patterns", "blind_prov", false, 3, {"hq/overnight_runner.py"}, {"/mnt/vault"}, "Which exact file defines `BANNED_PATTERNS`, and which `/mnt/...` path is banned in it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
            {"bp06_runner_state", "blind_prov", false, 3, {"hq/overnight_runner.py"}, {"overnight_runner_state.json"}, "Which exact file defines `RUNNER_STATE`, and what JSON filename is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
            {"bp07_fold_schema", "blind_prov", false, 4, {"hq/export_orithra_fold.py"}, {"orithra_folds"}, "Which exact file emits the schema string `\"orithra/typed-fold/v0\"`, and what directory name is `OUT_DIR` under `state/`? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
            {"bp08_clean_window", "blind_prov", false, 5, {"hq/harvest_nudges_v2.py"}, {"1600"}, "Which exact file defines the function `clean_window`, and what default integer is used for `head_max` and `tail_max`? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
            {"bp09_hard_deny", "blind_prov", false, 6, {"hq/safety_gate.py"}, {"git worktree"}, "Which exact file defines `HARD_DENY_PATTERNS` and `FORCE_ASK_PATTERNS`, and what git subcommand is hard-denied? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
            {"bp10_hybrid_kv_coord", "blind_prov", false, 7, {"orithra/kv_cache_coordinator.py"}, {"KVCacheCoordinator"}, "Which exact file defines `HybridKVCacheCoordinator` and `UnitaryKVCacheCoordinator`, and what base class do they subclass? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
            {"bp11_cap_socket", "blind_prov", false, 8, {"orithra/isolation_runtime.py"}, {"/run/orithra/inference.sock"}, "Which exact file defines `CAPABILITY_SOCKET_PATH`, and what exact path string is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
            {"bp12_exec_boundary", "blind_prov", false, 8, {"orithra/isolation_runtime.py"}, {"namespace_scope_sandbox_candidate"}, "Which exact file defines `EXECUTION_BOUNDARY`, and what exact string is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
            {"mh01_watchdog_runner_gate", "multihop", false, -1, {"hq/overnight_watchdog.py", "hq/overnight_runner.py"}, {"critical", "14.0"}, "Which two files implement the overnight RAM emergency stop? Name both exact file paths, the watchdog status string that blocks admitting new pending tasks, and the numeric GiB floor (`EMERGENCY_RAM_FLOOR_GB`)."},
            {"mh02_systemd_both_repos", "multihop", false, -1, {"hq/slot_broker.py", "orithra/isolation_runtime.py"}, {"systemd-run", "namespace_scope_sandbox_candidate"}, "Compare how Blackforge HQ and Orithra isolate transient jobs with systemd: name the exact HQ file that wraps jobs with `MemoryMax` and the exact Orithra file that defines `ScopeIdentity`, the common systemd binary both invoke, and Orithra's `EXECUTION_BOUNDARY` label."},
            {"mh03_kv_subclasses_all3", "multihop", false, 7, {"orithra/kv_cache_coordinator.py"}, {"KVCacheCoordinatorNoPrefixCache", "UnitaryKVCacheCoordinator", "HybridKVCacheCoordinator"}, "Identify the exact file that defines `get_kv_cache_coordinator`, and list all three concrete subclasses of `KVCacheCoordinator` that it can instantiate."},
            {"mh04_safety_vs_runner", "multihop", false, -1, {"hq/safety_gate.py", "hq/overnight_runner.py"}, {"git worktree", "/mnt/vault"}, "Name the two HQ files that enforce command denylists (`HARD_DENY_PATTERNS` vs `BANNED_PATTERNS`), and give two dangerous targets blocked by both."},
            {"mh05_fold_epistemic", "multihop", false, 4, {"hq/export_orithra_fold.py"}, {"epistemic_tier", "mapped", "edge", "frontier"}, "Which exact file exports the HQ portfolio fold for Orithra, what field name replaces `territory` to avoid colliding with Fabric, and what are its three tier values?"},
            {"mh06_isolation_limits", "multihop", false, 8, {"orithra/isolation_runtime.py"}, {"200", "orit", "settled"}, "Which exact file implements `export_workspace` and `LaunchLedger`? Give its `EXPORT_MAX_FILES` integer limit, its `UNIT_PREFIX` string, and all six strings in `LAUNCH_STATES`."},
            {"th01_blind_unit_prefix", "think_prov", true, 8, {"orithra/isolation_runtime.py"}, {"orithra-attempt-"}, "Without guessing, determine which exact file defines `UNIT_PREFIX` and how `ScopeIdentity.new()` formats the scope unit name. End with `FILE: <exact_path> | VALUE: <exact_prefix>`."},
            {"th02_blind_skip_agy", "think_prov", true, 5, {"hq/harvest_nudges_v2.py"}, {"6f39fe0a-b2ef-4cd1-9108-fdd71d0e2565"}, "Which exact file defines `SKIP_AGY`, what UUID is inside it, and why is it skipped? End with `FILE: <exact_path> | UUID: <exact_uuid>`."},
            {"th03_blind_terminate_lease", "think_prov", true, 2, {"hq/overnight_watchdog.py"}, {"SIGTERM", "SIGKILL"}, "Which exact file defines `terminate_lease_process`, and what two POSIX signals does it send in sequence? End with `FILE: <exact_path> | SIGNALS: <sig1>, <sig2>`."},
            {"th04_blind_hybrid_select", "think_prov", true, 7, {"orithra/kv_cache_coordinator.py"}, {"HybridKVCacheCoordinator"}, "Which exact file contains `get_kv_cache_coordinator`, and under what condition on `kv_cache_groups` does it select `HybridKVCacheCoordinator`? End with `FILE: <exact_path> | CLASS: HybridKVCacheCoordinator`."},
            {"th05_cross_ram_floors", "think_prov", true, -1, {"hq/slot_broker.py", "hq/overnight_watchdog.py"}, {"14.0", "20.0"}, "Trace how HQ enforces host RAM safety across files: which exact file defines `RAM_FLOOR_GB` (`14.0`) for admission and which exact file defines `WARN_RAM_FLOOR_GB` (`20.0`) + `EMERGENCY_RAM_FLOOR_GB` (`14.0`) for runtime monitoring? End with both exact file paths and values."},
            {"th06_blind_export_max", "think_prov", true, 8, {"orithra/isolation_runtime.py"}, {"200"}, "Which exact file defines `EXPORT_MAX_FILES` and `EXPORT_MAX_BYTES`, what are their exact values, and which function enforces them? End with `FILE: <exact_path> | MAX_FILES: 200000`."},
        };

        // 1. Gold Native Prefill Baseline (34.9k) + capture Gold logits & answer tokens on 12 BP + 24Q!
        llama_memory_clear(llama_get_memory(ctx), true);
        const auto t_cg0 = steady_clock::now();
        GGML_ASSERT(decode_tokens_at(ctx, full_prefix, 0, n_batch));
        const double code_cold_ms = ms_since(t_cg0);
        llama_kv_brick * code_gold_s = llama_kv_bricks_snapshot_recr_only(ctx);

        std::vector<std::vector<float>> code_gold_lg(12);
        std::vector<std::vector<llama_token>> code_gold_toks(12);
        int g_strict = 0, g_file = 0, g_top1 = 0;
        double g_nll = 0.0, g_ttft = 0.0;
        for (size_t qi = 0; qi < 12; ++qi) {
            llama_kv_bricks_end_inplace_redecode(ctx, code_tot, code_tot, code_gold_s);
            llama_kv_bricks_idx_trace_begin(ctx, brick_ends.data(), brick_ends.size());
            auto qt = tokenize_text(vocab, build_code_q_prompt(qa_items[qi]), false);
            const auto tq0 = steady_clock::now();
            GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) code_tot, n_batch));
            g_ttft += ms_since(tq0);
            code_gold_lg[qi] = copy_last_logits(ctx, n_vocab);
            std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) (code_tot + qt.size()), 128, n_vocab, code_gold_toks[qi]);
            std::vector<uint64_t> sh(brick_ends.size(), 0);
            llama_kv_bricks_idx_trace_end(ctx, sh.data(), sh.size());
            size_t best_b = 1; uint64_t best_h = 0;
            for (size_t b = 1; b <= 8; ++b) if (sh[b] > best_h) { best_h = sh[b]; best_b = b; }
            if ((int) best_b == qa_items[qi].target_brick_idx) g_top1++;
            auto gr = grade_code_answer(qa_items[qi], ans);
            if (gr.strict_pass) g_strict++;
            if (gr.file_exact) g_file++;
            llama_kv_bricks_end_inplace_redecode(ctx, code_tot, code_tot, code_gold_s);
            GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) code_tot, n_batch));
            g_nll += teacher_forced_nll(ctx, code_gold_toks[qi], (int32_t) (code_tot + qt.size()), n_vocab);
        }
        llama_kv_brick_free(code_gold_s);
        std::printf("  [code35k_gold_native           ] BP 12Q: STRICT=%2d/12 File=%2d/12 | idx_top1=%2d/12 | NLL=%.4f | cold=%.1fms (%.0f tok/s) TTFT=%.1fms\n",
                g_strict, g_file, g_top1, g_nll / 12.0, code_cold_ms, code_tot / (code_cold_ms / 1000.0), g_ttft / 12.0);

        if (!first_arm_json) json_arms << ",\n";
        first_arm_json = false;
        json_arms << "    {\"suite\": \"code35k\", \"arm\": \"code35k_gold_native\", \"tokens\": " << code_tot
                  << ", \"n_q\": 12, \"strict\": " << g_strict << ", \"file_exact\": " << g_file << ", \"idx_top1\": " << g_top1
                  << ", \"mean_nll\": " << (g_nll / 12.0) << ", \"mean_kl\": 0.0, \"cold_ms\": " << code_cold_ms
                  << ", \"ttft_ms\": " << (g_ttft / 12.0) << ", \"e2e_eff_tps\": " << (code_tot / ((code_cold_ms + g_ttft / 12.0) / 1000.0)) << "}";

        // Benchmark Resident-Primer O(brick) extraction speed (park 6.8k primer ONCE in VRAM, decode ONLY each brick!)
        {
            auto p6800 = make_scifi_prefix(6800);
            const uint32_t plen = (uint32_t) p6800.size();
            llama_memory_clear(llama_get_memory(ctx), true);
            const auto tp0 = steady_clock::now();
            GGML_ASSERT(decode_tokens_at(ctx, p6800, 0, n_batch));
            const double primer_once_ms = ms_since(tp0);
            llama_kv_brick * p_s = llama_kv_bricks_snapshot_recr_only(ctx);

            const auto tb0 = steady_clock::now();
            size_t tot_b_tok = 0;
            for (size_t i = 1; i < 8; ++i) {
                llama_kv_bricks_end_inplace_redecode(ctx, plen, plen, p_s);
                GGML_ASSERT(decode_tokens_at(ctx, file_toks[i], (int32_t) plen, n_batch));
                tot_b_tok += file_toks[i].size();
            }
            const double res_extract_ms = ms_since(tb0);
            llama_kv_brick_free(p_s);
            std::printf("  [RESIDENT-PRIMER O(brick) BENCH] One-time primer(%u tok)=%.1fms | Decode 7 bricks (%zu tok) with 0 primer re-decode = %.1fms (%.0f tok/s!)\n",
                    plen, primer_once_ms, tot_b_tok, res_extract_ms, tot_b_tok / (res_extract_ms / 1000.0));
        }

        // Helper: extract 8 independent bricks for a given neutral sci-fi primer length (Brick 1 after sys; Bricks 2..8 after sys+primer!)
        llama_kv_brick_extract_stats est{};
        llama_kv_brick * b_sys = llama_kv_brick_extract(ctx, tok_sys.data(), (int32_t) tok_sys.size(), false, &est);
        llama_kv_brick * b_f1  = llama_kv_brick_extract_after_prefix(ctx, tok_sys.data(), (int32_t) tok_sys.size(), file_toks[0].data(), (int32_t) file_toks[0].size(), &est);

        auto eval_code_arm = [&](
                const std::string & name,
                const std::vector<const llama_kv_brick *> & brs,
                llama_kv_brick_compose_mode mode,
                const std::string & bridge,
                size_t n_q) {
            int n_strict = 0, n_file = 0, n_val = 0, n_wrong = 0, n_top1 = 0;
            int bp_s = 0, mh_s = 0, th_s = 0;
            double sum_nll = 0.0, sum_kl = 0.0, sum_asm = 0.0, sum_ttft = 0.0;

            for (size_t qi = 0; qi < n_q; ++qi) {
                const auto & q = qa_items[qi];
                llama_kv_brick_compose_stats cst{};
                const auto ta0 = steady_clock::now();
                GGML_ASSERT(llama_kv_bricks_compose_with_state(ctx, brs.data(), brs.size(), mode, nullptr, &cst));
                sum_asm += ms_since(ta0);

                if (qi < 12) llama_kv_bricks_idx_trace_begin(ctx, brick_ends.data(), brick_ends.size());
                auto qt = tokenize_text(vocab, build_code_q_prompt(q, bridge), false);
                const auto tq0 = steady_clock::now();
                GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) cst.total_tokens, n_batch));
                sum_ttft += ms_since(tq0);

                if (qi < 12) {
                    double kl = 0.0; bool t1 = false;
                    compute_kl_and_top1(code_gold_lg[qi], copy_last_logits(ctx, n_vocab), kl, t1);
                    sum_kl += kl;
                }

                std::vector<llama_token> gt;
                const int32_t max_new = q.use_think ? 4096 : (q.kind == "multihop" ? 512 : 128);
                std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) (cst.total_tokens + qt.size()), max_new, n_vocab, gt);

                if (qi < 12) {
                    std::vector<uint64_t> sh(brick_ends.size(), 0);
                    llama_kv_bricks_idx_trace_end(ctx, sh.data(), sh.size());
                    size_t best_b = 1; uint64_t best_h = 0;
                    for (size_t b = 1; b <= 8; ++b) if (sh[b] > best_h) { best_h = sh[b]; best_b = b; }
                    if ((int) best_b == q.target_brick_idx) n_top1++;

                    // True Gold NLL on BP12
                    GGML_ASSERT(llama_kv_bricks_compose_with_state(ctx, brs.data(), brs.size(), mode, nullptr, &cst));
                    GGML_ASSERT(decode_tokens_at(ctx, qt, (int32_t) cst.total_tokens, n_batch));
                    sum_nll += teacher_forced_nll(ctx, code_gold_toks[qi], (int32_t) (cst.total_tokens + qt.size()), n_vocab);
                }

                auto gr = grade_code_answer(q, ans);
                if (gr.strict_pass) {
                    n_strict++;
                    if (q.kind == "blind_prov") bp_s++;
                    else if (q.kind == "multihop") mh_s++;
                    else if (q.kind == "think_prov") th_s++;
                }
                if (gr.file_exact) n_file++;
                if (gr.val_exact)  n_val++;
                if (gr.wrong_file_attr) n_wrong++;
            }

            const double m_asm = sum_asm / n_q, m_ttft = sum_ttft / n_q;
            const double asm_tps = code_tot / (m_asm / 1000.0);
            const double e2e_tps = code_tot / ((m_asm + m_ttft) / 1000.0);
            std::printf("  [%-32s] %zuQ: STRICT=%2d/%zu (BP=%2d/12 MH=%d/6 TH=%d/6) | File=%2d/%zu Val=%2d/%zu Wrong=%2d | idx_top1=%2d/12 | BP_NLL=%.4f KL=%.4f | asm=%.1fms (%.0f tok/s) e2e=%.1fms (%.0f tok/s)\n",
                    name.c_str(), n_q, n_strict, n_q, bp_s, mh_s, th_s, n_file, n_q, n_val, n_q, n_wrong,
                    n_top1, sum_nll / 12.0, sum_kl / 12.0, m_asm, asm_tps, m_asm + m_ttft, e2e_tps);

            if (!first_arm_json) json_arms << ",\n";
            first_arm_json = false;
            json_arms << "    {\"suite\": \"code35k\", \"arm\": \"" << name << "\", \"tokens\": " << code_tot
                      << ", \"n_q\": " << n_q << ", \"strict\": " << n_strict << ", \"bp_strict\": " << bp_s
                      << ", \"mh_strict\": " << mh_s << ", \"th_strict\": " << th_s
                      << ", \"file_exact\": " << n_file << ", \"val_exact\": " << n_val << ", \"wrong_attr\": " << n_wrong
                      << ", \"idx_top1\": " << n_top1 << ", \"mean_nll\": " << (sum_nll / 12.0) << ", \"mean_kl\": " << (sum_kl / 12.0)
                      << ", \"asm_ms\": " << m_asm << ", \"ttft_ms\": " << m_ttft
                      << ", \"asm_eff_tps\": " << asm_tps << ", \"e2e_eff_tps\": " << e2e_tps << "}";
        };

        // Primer-length sweep on 12 Blind-Provenance Qs (0 -> 512 -> 2048 -> 6800!) + Full 24Q on 6800!
        for (size_t p_len : std::vector<size_t>{0, 512, 2048, 6800}) {
            auto pref = make_scifi_prefix(p_len);
            std::vector<llama_kv_brick *> owned;
            std::vector<const llama_kv_brick *> brs = {b_sys, b_f1};
            for (size_t i = 1; i < 8; ++i) {
                llama_kv_brick * bi = llama_kv_brick_extract_after_prefix(ctx, pref.data(), (int32_t) pref.size(),
                        file_toks[i].data(), (int32_t) file_toks[i].size(), &est);
                owned.push_back(bi);
                brs.push_back(bi);
            }
            if (p_len < 6800) {
                eval_code_arm("code35k_primer_" + std::to_string(p_len) + "_lastS", brs, LLAMA_KV_BRICK_MODE_NAIVE_LAST, "", 12);
            } else {
                // Full 24Q Acid Test on 6800-tok Reverse-OOD Warm-Canonical Bricks!
                eval_code_arm("code35k_primer_6800_zeroS_12q", brs, LLAMA_KV_BRICK_MODE_NAIVE_ZERO, "", 12);
                eval_code_arm("code35k_primer_6800_lastS_24q", brs, LLAMA_KV_BRICK_MODE_NAIVE_LAST, "", 24);
                eval_code_arm("code35k_primer_6800_lastS_pb_24q", brs, LLAMA_KV_BRICK_MODE_NAIVE_LAST, leak_free_path_binder, 24);
            }
            for (auto * b : owned) llama_kv_brick_free(b);
        }

        llama_kv_brick_free(b_sys);
        llama_kv_brick_free(b_f1);
    }

    // Write JSON receipt
    {
        std::ofstream jf(out_json);
        jf << "{\n  \"experiment\": \"warm_canonical_frontier_campaign\",\n  \"arms\": [\n"
           << json_arms.str() << "\n  ]\n}\n";
    }
    std::printf("\nWrote Warm-Canonical Frontier JSON -> %s\n", out_json.c_str());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
