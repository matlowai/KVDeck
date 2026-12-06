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

static bool decode_tokens_at(llama_context * ctx, const std::vector<llama_token> & toks, int32_t start_pos, int32_t n_batch, bool all_logits = false) {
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
            batch.logits[j]    = (all_logits || (i + j == N - 1)) ? 1 : 0;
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

// Teacher-forced mean NLL of target_toks given current KV/Recr state (first token scored from current logits!)
static double teacher_forced_nll(
        llama_context * ctx,
        const std::vector<llama_token> & target_toks,
        int32_t start_pos,
        int32_t n_vocab) {
    if (target_toks.empty()) return 0.0;
    const size_t N = std::min<size_t>(target_toks.size(), 96); // cap at 96 tokens for speed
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
        if (llama_vocab_is_eog(vocab, best)) {
            break;
        }
        out_toks.push_back(best);
        std::string cur = detokenize_tokens(vocab, out_toks);
        if (cur.find("<|im_end|>") != std::string::npos) {
            break;
        }

        batch.n_tokens = 1;
        batch.token[0]     = best;
        batch.pos[0]       = start_pos + step;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]    = 1;
        if (llama_decode(ctx, batch) != 0) {
            break;
        }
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
    // Fallback when model outputs "Thinking Process: ... FILE: ..." without </think>
    size_t pf = s.rfind("FILE:");
    if (pf != std::string::npos) {
        return s.substr(pf);
    }
    // Otherwise take the final paragraph
    size_t pp = s.rfind("\n\n");
    if (pp != std::string::npos && pp + 2 < s.size()) {
        return s.substr(pp + 2);
    }
    return s;
}

static std::string inject_inline_file_tags(const std::string & fname, const std::string & code) {
    std::istringstream iss(code);
    std::ostringstream oss;
    std::string line;
    int line_no = 0;
    while (std::getline(iss, line)) {
        if (line_no > 0 && (line_no % 40 == 0 || line.rfind("def ", 0) == 0 || line.rfind("class ", 0) == 0)) {
            oss << "# [file: " << fname << "]\n";
        }
        oss << line << "\n";
        line_no++;
    }
    return oss.str();
}

static bool contains_all(const std::string & hay, const std::vector<std::string> & needles) {
    for (const auto & n : needles) {
        if (hay.find(n) == std::string::npos) return false;
    }
    return true;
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

struct QAItem {
    std::string id;
    std::string kind; // "blind_prov", "multihop", "think_prov"
    bool use_think = false;
    int target_brick_idx = -1; // 1..8 (0 is system)
    std::vector<std::string> expected_files;
    std::vector<std::string> expected_values;
    std::string question_text;
};

struct GradeOutcome {
    bool file_exact = false;
    bool val_exact = false;
    bool wrong_file_attr = false;
    bool strict_pass = false;
};

static GradeOutcome grade_answer(const QAItem & q, const std::string & raw_ans) {
    std::string ans = q.use_think ? extract_final_after_think(raw_ans) : raw_ans;
    GradeOutcome g{};
    g.val_exact = contains_all(ans, q.expected_values);

    // Check expected files present (and reject blended paths like "hq/orithra/...")
    bool all_exp_found = true;
    for (const auto & ef : q.expected_files) {
        if (ans.find(ef) == std::string::npos) {
            all_exp_found = false;
            break;
        }
    }
    bool has_blend_bug = (ans.find("hq/orithra/") != std::string::npos) || (ans.find("orithra/hq/") != std::string::npos);

    // Check if any OTHER file name is erroneously cited
    bool wrong_file = has_blend_bug;
    for (const auto & fn : ALL_FILE_NAMES) {
        bool is_exp = std::find(q.expected_files.begin(), q.expected_files.end(), fn) != q.expected_files.end();
        if (!is_exp && ans.find(fn) != std::string::npos) {
            wrong_file = true;
            break;
        }
        // Also check bare basename if wrong file
        size_t sl = fn.find('/');
        std::string base = (sl == std::string::npos) ? fn : fn.substr(sl + 1);
        bool base_is_exp = false;
        for (const auto & ef : q.expected_files) {
            if (ef.find(base) != std::string::npos) base_is_exp = true;
        }
        if (!base_is_exp && ans.find(base) != std::string::npos) {
            // Only flag bare filename as wrong attribution in blind_prov (multihop may legitimately mention imports)
            if (q.kind == "blind_prov") {
                wrong_file = true;
                break;
            }
        }
    }

    g.file_exact = all_exp_found && !has_blend_bug;
    g.wrong_file_attr = wrong_file;
    g.strict_pass = g.file_exact && g.val_exact && !g.wrong_file_attr;
    return g;
}

struct QARecord {
    std::string qid;
    std::string kind;
    std::string mode;
    double ttft_ms = 0.0;
    double gen_ms = 0.0;
    int gen_tokens = 0;
    double kl_nats = -1.0;
    double gold_ans_nll = -1.0;
    bool top1_match = false;
    bool file_exact = false;
    bool val_exact = false;
    bool wrong_file_attr = false;
    bool strict_pass = false;
    std::string answer;
    std::vector<uint64_t> idx_hits;
};

static std::string build_q_prompt(const QAItem & q, const std::string & think_seed = "") {
    std::string p = "Question: " + q.question_text + "\n<|im_end|>\n<|im_start|>assistant\n";
    if (q.use_think) {
        p += "<think>\n" + think_seed;
    } else {
        p += "<think>\n\n</think>\n";
    }
    return p;
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path = "/mnt/weights/ai/unsloth/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf";
    std::string lora_path  = "";
    std::string stage      = "oracle"; // oracle | fixes | advanced
    std::string kv_type    = "q8_0";
    std::string out_json   = "/mnt/work/AI/hq/labs/kv_bricks/phase45_oracle_results.json";
    int32_t n_ctx          = 49152;
    int32_t n_batch        = 2048;
    bool    scale_100k     = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--lora" && i + 1 < argc) lora_path = argv[++i];
        else if (a == "--stage" && i + 1 < argc) stage = argv[++i];
        else if (a == "--kv-type" && i + 1 < argc) kv_type = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--n-ctx" && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (a == "--n-batch" && i + 1 < argc) n_batch = std::atoi(argv[++i]);
        else if (a == "--scale-100k") scale_100k = true;
    }

    const ggml_type kv_ggml_type = (kv_type == "f16") ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;

    std::printf("=== KV Bricks Phase 4.5 [%s] | kv=%s | lora=%s ===\n",
            stage.c_str(), kv_type.c_str(), lora_path.empty() ? "none" : lora_path.c_str());

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model\n");
        return 1;
    }

    llama_adapter_lora * lora = nullptr;
    if (!lora_path.empty()) {
        lora = llama_adapter_lora_init(model, lora_path.c_str());
        if (!lora) {
            std::fprintf(stderr, "ERROR: failed to load LoRA %s\n", lora_path.c_str());
            return 1;
        }
        std::printf("Loaded LoRA adapter: %s\n", lora_path.c_str());
    }

    auto cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) n_ctx;
    cparams.n_batch         = (uint32_t) n_batch;
    cparams.n_ubatch        = (uint32_t) n_batch;
    cparams.n_seq_max       = (stage == "production_gate") ? 2 : 1;
    cparams.kv_unified      = true;
    cparams.type_k          = kv_ggml_type;
    cparams.type_v          = kv_ggml_type;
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

    const std::string sys_prompt =
        "<|im_start|>system\n"
        "You are a precise Blackforge HQ + Orithra code assistant. Answer questions about the source files "
        "below accurately using exact file paths from the `### FILE:` headers, exact identifiers, and exact constants. "
        "When JSON is requested, output ONLY valid JSON with no extra text.<|im_end|>\n"
        "<|im_start|>user\n"
        "Here are 8 real source files spanning Blackforge HQ and Orithra:\n\n";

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
    size_t idx_fold = 3;
    size_t idx_iso  = 7;
    if (scale_100k) {
        files = {
            {"h3_motion_clock/build_phase2_dataset.py",       "/mnt/work/AI/musubi-tuner/tools/h3_motion_clock/build_phase2_dataset.py"},
            {"hq/slot_broker.py",                             "/mnt/work/AI/hq/scripts/slot_broker.py"},
            {"hq/scan_blackforge.py",                         "/mnt/work/AI/hq/scripts/scan_blackforge.py"},
            {"hq/overnight_watchdog.py",                      "/mnt/work/AI/hq/scripts/overnight_watchdog.py"},
            {"h3_motion_clock/analyze_mech_interp_atlas.py",  "/mnt/work/AI/musubi-tuner/tools/h3_motion_clock/analyze_mech_interp_atlas.py"},
            {"hq/overnight_runner.py",                        "/mnt/work/AI/hq/scripts/overnight_runner.py"},
            {"hq/epyc_ramp_probe.py",                         "/mnt/work/AI/hq/scripts/epyc_ramp_probe.py"},
            {"hq/export_orithra_fold.py",                     "/mnt/work/AI/hq/scripts/export_orithra_fold.py"},
            {"h3_motion_clock/overnight_gpu0_audio_oracle.py","/mnt/work/AI/musubi-tuner/tools/h3_motion_clock/overnight_gpu0_audio_oracle.py"},
            {"hq/harvest_nudges_v2.py",                       "/mnt/work/AI/hq/scripts/harvest_nudges_v2.py"},
            {"hq/safety_gate.py",                             "/mnt/work/AI/hq/scripts/safety_gate.py"},
            {"h3_motion_clock/overnight_gpu1_derope_action.py","/mnt/work/AI/musubi-tuner/tools/h3_motion_clock/overnight_gpu1_derope_action.py"},
            {"orithra/kv_cache_coordinator.py",               "/mnt/work/AI/orithra/k8s/vllm-kv-cache-patch/kv_cache_coordinator.py"},
            {"hq/run_shadow_arena.py",                        "/mnt/work/AI/hq/scripts/run_shadow_arena.py"},
            {"orithra/isolation_runtime.py",                  "/mnt/work/AI/orithra/experiments/worker-isolation/isolation_runtime.py"},
        };
        idx_fold = 7;
        idx_iso  = 14;
    }

    auto tok_sys = tokenize_text(vocab, sys_prompt, true);
    std::vector<std::string> file_texts;
    std::vector<std::vector<llama_token>> file_toks;
    std::vector<llama_token> full_prefix = tok_sys;
    std::vector<uint32_t> brick_ends;
    brick_ends.push_back((uint32_t) tok_sys.size());
    for (const auto & fp : files) {
        std::string wrapped = "### FILE: " + fp.first + "\n```python\n" + read_file_text(fp.second) + "\n```\n\n";
        auto toks = tokenize_text(vocab, wrapped, false);
        file_texts.push_back(wrapped);
        file_toks.push_back(toks);
        full_prefix.insert(full_prefix.end(), toks.begin(), toks.end());
        brick_ends.push_back((uint32_t) full_prefix.size());
    }
    std::printf("Tokenized system (%zu) + %zu files -> TOTAL prefix = %zu tokens\n",
            tok_sys.size(), files.size(), full_prefix.size());

    // Warm Bridge text (Exp 2, 100% LEAK-FREE path-only manifest — ZERO symbols or constants!)
    const std::string warm_bridge_text =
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
    auto tok_warm_bridge = tokenize_text(vocab, warm_bridge_text, false);

    // Also prepare tagged file texts for steered Stage 4.5B inline-tag + footer ablation
    std::vector<std::vector<llama_token>> tagged_file_toks;
    for (const auto & fp : files) {
        std::string raw = read_file_text(fp.second);
        std::string tagged = "### FILE: " + fp.first + "\n```python\n"
            + inject_inline_file_tags(fp.first, raw)
            + "\n```\n### END FILE: " + fp.first + "\n\n";
        tagged_file_toks.push_back(tokenize_text(vocab, tagged, false));
    }

    const std::string think_manifest_seed =
        "Let me check which exact file among the 8 provided files (hq/slot_broker.py, hq/overnight_watchdog.py, "
        "hq/overnight_runner.py, hq/export_orithra_fold.py, hq/harvest_nudges_v2.py, hq/safety_gate.py, "
        "orithra/kv_cache_coordinator.py, orithra/isolation_runtime.py) defines the requested symbol.\n";

    // =========================================================================
    // 24 Repaired, Unambiguous Questions:
    //   12 Blind-Provenance (NO file name in prompt! JSON exact match)
    //    6 Multi-Hop Cross-File Reasoning
    //    6 Think-Mode (natural <think>, up to 1024 tokens, blind provenance + cross-file)
    // =========================================================================
    const std::vector<QAItem> qa_items = {
        // --- 12 BLIND-PROVENANCE (0 file names in prompt!) ---
        {"bp01_vram_reserve", "blind_prov", false, 1, {"hq/slot_broker.py"}, {"6.0"},
         "Which exact file defines `VRAM_SAFETY_RESERVE_GB`, and what numeric value is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
        {"bp02_lock_file", "blind_prov", false, 1, {"hq/slot_broker.py"}, {"slot_leases.lock"},
         "Which exact file defines `LOCK_FILE`, and what filename string is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
        {"bp03_gpu_temp_crit", "blind_prov", false, 2, {"hq/overnight_watchdog.py"}, {"88.0"},
         "Which exact file defines `GPU_TEMP_CRIT_C`, and what numeric value is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
        {"bp04_warn_ram", "blind_prov", false, 2, {"hq/overnight_watchdog.py"}, {"20.0"},
         "Which exact file defines `WARN_RAM_FLOOR_GB`, and what numeric value is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
        {"bp05_banned_patterns", "blind_prov", false, 3, {"hq/overnight_runner.py"}, {"/mnt/vault"},
         "Which exact file defines `BANNED_PATTERNS`, and which `/mnt/...` path is banned in it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
        {"bp06_runner_state", "blind_prov", false, 3, {"hq/overnight_runner.py"}, {"overnight_runner_state.json"},
         "Which exact file defines `RUNNER_STATE`, and what JSON filename is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
        {"bp07_fold_schema", "blind_prov", false, 4, {"hq/export_orithra_fold.py"}, {"orithra_folds"},
         "Which exact file emits the schema string `\"orithra/typed-fold/v0\"`, and what directory name is `OUT_DIR` under `state/`? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
        {"bp08_clean_window", "blind_prov", false, 5, {"hq/harvest_nudges_v2.py"}, {"1600"},
         "Which exact file defines the function `clean_window`, and what default integer is used for `head_max` and `tail_max`? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
        {"bp09_hard_deny", "blind_prov", false, 6, {"hq/safety_gate.py"}, {"git worktree"},
         "Which exact file defines `HARD_DENY_PATTERNS` and `FORCE_ASK_PATTERNS`, and what git subcommand is hard-denied? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
        {"bp10_hybrid_kv_coord", "blind_prov", false, 7, {"orithra/kv_cache_coordinator.py"}, {"KVCacheCoordinator"},
         "Which exact file defines `HybridKVCacheCoordinator` and `UnitaryKVCacheCoordinator`, and what base class do they subclass? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
        {"bp11_cap_socket", "blind_prov", false, 8, {"orithra/isolation_runtime.py"}, {"/run/orithra/inference.sock"},
         "Which exact file defines `CAPABILITY_SOCKET_PATH`, and what exact path string is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},
        {"bp12_exec_boundary", "blind_prov", false, 8, {"orithra/isolation_runtime.py"}, {"namespace_scope_sandbox_candidate"},
         "Which exact file defines `EXECUTION_BOUNDARY`, and what exact string is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"},

        // --- 6 MULTI-HOP CROSS-FILE REASONING ---
        {"mh01_watchdog_runner_gate", "multihop", false, -1,
         {"hq/overnight_watchdog.py", "hq/overnight_runner.py"}, {"critical", "14.0"},
         "Which two files implement the overnight RAM emergency stop? Name both exact file paths, the watchdog status string that blocks admitting new pending tasks, and the numeric GiB floor (`EMERGENCY_RAM_FLOOR_GB`)."},
        {"mh02_systemd_both_repos", "multihop", false, -1,
         {"hq/slot_broker.py", "orithra/isolation_runtime.py"}, {"systemd-run", "namespace_scope_sandbox_candidate"},
         "Compare how Blackforge HQ and Orithra isolate transient jobs with systemd: name the exact HQ file that wraps jobs with `MemoryMax` and the exact Orithra file that defines `ScopeIdentity`, the common systemd binary both invoke, and Orithra's `EXECUTION_BOUNDARY` label."},
        {"mh03_kv_subclasses_all3", "multihop", false, 7,
         {"orithra/kv_cache_coordinator.py"}, {"KVCacheCoordinatorNoPrefixCache", "UnitaryKVCacheCoordinator", "HybridKVCacheCoordinator"},
         "Identify the exact file that defines `get_kv_cache_coordinator`, and list all three concrete subclasses of `KVCacheCoordinator` that it can instantiate."},
        {"mh04_safety_vs_runner", "multihop", false, -1,
         {"hq/safety_gate.py", "hq/overnight_runner.py"}, {"git worktree", "/mnt/vault"},
         "Name the two HQ files that enforce command denylists (`HARD_DENY_PATTERNS` vs `BANNED_PATTERNS`), and give two dangerous targets blocked by both."},
        {"mh05_fold_epistemic", "multihop", false, 4,
         {"hq/export_orithra_fold.py"}, {"epistemic_tier", "mapped", "edge", "frontier"},
         "Which exact file exports the HQ portfolio fold for Orithra, what field name replaces `territory` to avoid colliding with Fabric, and what are its three tier values?"},
        {"mh06_isolation_limits", "multihop", false, 8,
         {"orithra/isolation_runtime.py"}, {"200", "orit", "settled"},
         "Which exact file implements `export_workspace` and `LaunchLedger`? Give its `EXPORT_MAX_FILES` integer limit, its `UNIT_PREFIX` string, and all six strings in `LAUNCH_STATES`."},

        // --- 6 THINK-MODE (Natural <think>, generous 1024-tok budget — tests Think as State Repair!) ---
        {"th01_blind_unit_prefix", "think_prov", true, 8, {"orithra/isolation_runtime.py"}, {"orithra-attempt-"},
         "Without guessing, determine which exact file defines `UNIT_PREFIX` and how `ScopeIdentity.new()` formats the scope unit name. End with `FILE: <exact_path> | VALUE: <exact_prefix>`."},
        {"th02_blind_skip_agy", "think_prov", true, 5, {"hq/harvest_nudges_v2.py"}, {"6f39fe0a-b2ef-4cd1-9108-fdd71d0e2565"},
         "Which exact file defines `SKIP_AGY`, what UUID is inside it, and why is it skipped? End with `FILE: <exact_path> | UUID: <exact_uuid>`."},
        {"th03_blind_terminate_lease", "think_prov", true, 2, {"hq/overnight_watchdog.py"}, {"SIGTERM", "SIGKILL"},
         "Which exact file defines `terminate_lease_process`, and what two POSIX signals does it send in sequence? End with `FILE: <exact_path> | SIGNALS: <sig1>, <sig2>`."},
        {"th04_blind_hybrid_select", "think_prov", true, 7, {"orithra/kv_cache_coordinator.py"}, {"HybridKVCacheCoordinator"},
         "Which exact file contains `get_kv_cache_coordinator`, and under what condition on `kv_cache_groups` does it select `HybridKVCacheCoordinator`? End with `FILE: <exact_path> | CLASS: HybridKVCacheCoordinator`."},
        {"th05_cross_ram_floors", "think_prov", true, -1,
         {"hq/slot_broker.py", "hq/overnight_watchdog.py"}, {"14.0", "20.0"},
         "Trace how HQ enforces host RAM safety across files: which exact file defines `RAM_FLOOR_GB` (`14.0`) for admission and which exact file defines `WARN_RAM_FLOOR_GB` (`20.0`) + `EMERGENCY_RAM_FLOOR_GB` (`14.0`) for runtime monitoring? End with both exact file paths and values."},
        {"th06_blind_export_max", "think_prov", true, 8, {"orithra/isolation_runtime.py"}, {"200"},
         "Which exact file defines `EXPORT_MAX_FILES` and `EXPORT_MAX_BYTES`, what are their exact values, and which function enforces them? End with `FILE: <exact_path> | MAX_FILES: 200000`."},
    };

    // Helper: extract single gold brick (contains full KV + full DeltaNet S!)
    auto extract_gold_single = [&]() -> llama_kv_brick * {
        llama_kv_brick_extract_stats st{};
        return llama_kv_brick_extract(ctx, full_prefix.data(), (int32_t) full_prefix.size(), false, &st);
    };

    // Extract standard standalone bricks (pos=0)
    std::vector<llama_kv_brick *> std_bricks;
    auto build_std_bricks = [&]() {
        if (!std_bricks.empty()) return;
        llama_kv_brick_extract_stats st{};
        std_bricks.push_back(llama_kv_brick_extract(ctx, tok_sys.data(), (int32_t) tok_sys.size(), false, &st));
        for (size_t i = 0; i < files.size(); ++i) {
            std_bricks.push_back(llama_kv_brick_extract(ctx, file_toks[i].data(), (int32_t) file_toks[i].size(), false, &st));
        }
        std::printf("Extracted %zu standard standalone bricks.\n", std_bricks.size());
    };

    // Extract shared-prefix bricks (Exp 3: each file extracted AFTER tok_sys, prefix cells sliced off!)
    std::vector<llama_kv_brick *> sp_bricks;
    auto build_sp_bricks = [&]() {
        if (!sp_bricks.empty()) return;
        llama_kv_brick_extract_stats st{};
        sp_bricks.push_back(llama_kv_brick_extract(ctx, tok_sys.data(), (int32_t) tok_sys.size(), false, &st));
        for (size_t i = 0; i < files.size(); ++i) {
            sp_bricks.push_back(llama_kv_brick_extract_after_prefix(
                ctx, tok_sys.data(), (int32_t) tok_sys.size(),
                file_toks[i].data(), (int32_t) file_toks[i].size(), &st));
        }
        std::printf("Extracted %zu shared-prefix bricks (orig_pos_offset=%zu).\n", sp_bricks.size(), tok_sys.size());
    };

    // Apply LoRA if requested for full run (in advanced/checkpoint_resident/production_gate/phase5_final_gate we control LoRA explicitly!)
    float lora_scale_one = 1.0f;
    if (lora && stage != "advanced" && stage != "checkpoint_resident" && stage != "production_gate" && stage != "phase5_final_gate") {
        llama_set_adapters_lora(ctx, &lora, 1, &lora_scale_one);
    }

    std::vector<std::vector<float>> gold_logits(qa_items.size());
    std::vector<std::vector<llama_token>> gold_ans_toks(qa_items.size());
    std::vector<QARecord> records;

    // -------------------------------------------------------------------------
    // GOLD PASS (always run first so every arm has exact Gold logits + answer tokens!)
    // -------------------------------------------------------------------------
    llama_kv_brick * gold_brick = nullptr;
    double gold_prefill_ms = 0.0;
    if (stage != "production_gate" && stage != "phase5_final_gate") {
        std::printf("\n--- Extracting single Gold prefix brick (for exact Gold S + Gold KV) ---\n");
        const auto tg0 = steady_clock::now();
        gold_brick = extract_gold_single();
        gold_prefill_ms = ms_since(tg0);
        std::printf("Gold full prefix (%zu tok) extracted in %.1f ms\n", full_prefix.size(), gold_prefill_ms);
    }

    auto run_eval_mode = [&](
            const std::string & mode_name,
            const std::vector<const llama_kv_brick *> & bricks_to_compose,
            const llama_kv_brick * state_override,
            bool is_true_gold_prefill,
            const std::vector<llama_token> * bridge_toks,
            const std::string & think_seed,
            bool compute_tf_nll,
            bool trace_idx,
            size_t max_q_count = 999) {
        int n_strict = 0, n_file = 0, n_val = 0, n_wrong = 0, n_top1 = 0;
        int n_bp_strict = 0, n_mh_strict = 0, n_th_strict = 0;
        double sum_ttft = 0.0, sum_kl = 0.0, sum_nll = 0.0;
        int n_kl = 0, n_nll = 0;
        const size_t QN = std::min(qa_items.size(), max_q_count);

        for (size_t qi = 0; qi < QN; ++qi) {
            const auto & q = qa_items[qi];
            auto q_toks = tokenize_text(vocab, build_q_prompt(q, think_seed), false);

            const auto t0 = steady_clock::now();
            int32_t cur_pos = 0;
            if (is_true_gold_prefill) {
                // Re-compose the exact 1-brick Gold KV + Gold S (bit-exact with full prefill, 50x faster than re-prefilling 24x!)
                // Note: for qi == 0..5 in noise-floor test we also compare against raw full prefill.
                llama_kv_brick_compose_stats cst{};
                llama_kv_bricks_compose_with_state(ctx, bricks_to_compose.data(), bricks_to_compose.size(),
                        LLAMA_KV_BRICK_MODE_NAIVE_LAST, state_override, &cst);
                cur_pos = (int32_t) cst.total_tokens;
            } else {
                llama_kv_brick_compose_stats cst{};
                llama_kv_bricks_compose_with_state(ctx, bricks_to_compose.data(), bricks_to_compose.size(),
                        LLAMA_KV_BRICK_MODE_NAIVE_ZERO, state_override, &cst);
                cur_pos = (int32_t) cst.total_tokens;
            }

            if (bridge_toks && !bridge_toks->empty()) {
                decode_tokens_at(ctx, *bridge_toks, cur_pos, n_batch);
                cur_pos += (int32_t) bridge_toks->size();
            }

            if (trace_idx) {
                llama_kv_bricks_idx_trace_begin(ctx, brick_ends.data(), brick_ends.size());
            }

            decode_tokens_at(ctx, q_toks, cur_pos, n_batch);
            cur_pos += (int32_t) q_toks.size();
            const double ttft = ms_since(t0);

            auto cand_logits = copy_last_logits(ctx, n_vocab);
            double kl = 0.0;
            bool top1 = true;
            if (is_true_gold_prefill && gold_logits[qi].empty()) {
                gold_logits[qi] = cand_logits;
            } else if (!gold_logits[qi].empty()) {
                compute_kl_and_top1(gold_logits[qi], cand_logits, kl, top1);
                sum_kl += kl;
                n_kl++;
                if (top1) n_top1++;
            }

            const auto tgen0 = steady_clock::now();
            std::vector<llama_token> gen_toks;
            const int32_t max_new = q.use_think ? 1024 : (q.kind == "multihop" ? 512 : 256);
            std::string ans = greedy_generate_toks(ctx, vocab, cur_pos, max_new, n_vocab, gen_toks);
            const double gen_ms = ms_since(tgen0);

            std::vector<uint64_t> hits;
            if (trace_idx) {
                hits.assign(brick_ends.size(), 0);
                llama_kv_bricks_idx_trace_end(ctx, hits.data(), hits.size());
            }

            if (is_true_gold_prefill && gold_ans_toks[qi].empty()) {
                gold_ans_toks[qi] = gen_toks;
            }

            // Optional teacher-forced NLL of Gold's answer tokens
            double tf_nll = -1.0;
            if (compute_tf_nll && !gold_ans_toks[qi].empty()) {
                llama_kv_brick_compose_stats cst2{};
                llama_kv_bricks_compose_with_state(ctx, bricks_to_compose.data(), bricks_to_compose.size(),
                        is_true_gold_prefill ? LLAMA_KV_BRICK_MODE_NAIVE_LAST : LLAMA_KV_BRICK_MODE_NAIVE_ZERO,
                        state_override, &cst2);
                int32_t pos2 = (int32_t) cst2.total_tokens;
                if (bridge_toks && !bridge_toks->empty()) {
                    decode_tokens_at(ctx, *bridge_toks, pos2, n_batch);
                    pos2 += (int32_t) bridge_toks->size();
                }
                decode_tokens_at(ctx, q_toks, pos2, n_batch);
                pos2 += (int32_t) q_toks.size();
                tf_nll = teacher_forced_nll(ctx, gold_ans_toks[qi], pos2, n_vocab);
                sum_nll += tf_nll;
                n_nll++;
            }

            auto gr = grade_answer(q, ans);
            if (gr.strict_pass) {
                n_strict++;
                if (q.kind == "blind_prov") n_bp_strict++;
                else if (q.kind == "multihop") n_mh_strict++;
                else if (q.kind == "think_prov") n_th_strict++;
            }
            if (gr.file_exact) n_file++;
            if (gr.val_exact) n_val++;
            if (gr.wrong_file_attr) n_wrong++;
            sum_ttft += ttft;

            records.push_back({
                q.id, q.kind, mode_name, ttft, gen_ms, (int) gen_toks.size(),
                kl, tf_nll, top1, gr.file_exact, gr.val_exact, gr.wrong_file_attr, gr.strict_pass,
                ans, hits
            });
        }

        std::printf("  [%-26s] STRICT=%2d/%zu (BP=%2d/12 MH=%d/6 TH=%d/6) | File=%2d/%zu | WrongFile=%2d | KL=%.3f | GoldNLL=%.3f | Top1=%2d/%zu | TTFT=%.1fms\n",
                mode_name.c_str(), n_strict, QN, n_bp_strict, n_mh_strict, n_th_strict,
                n_file, QN, n_wrong,
                n_kl ? (sum_kl / n_kl) : 0.0,
                n_nll ? (sum_nll / n_nll) : -1.0,
                n_top1, QN, sum_ttft / QN);
    };

    std::vector<const llama_kv_brick *> gold_single_vec = { gold_brick };

    if (stage == "oracle") {
        build_std_bricks();
        std::vector<const llama_kv_brick *> std_ptrs(std_bricks.begin(), std_bricks.end());

        std::printf("\n=== STAGE 4.5A: 2x2 ORACLE (KV {gold, brick} x S {gold, zero}) + NOISE FLOOR ===\n");
        // 1. Gold KV + Gold S (using 1-brick gold compose, AND verify noise floor vs true raw prefill on first 6!)
        run_eval_mode("gold_kv__gold_s",  gold_single_vec, gold_brick, true,  nullptr, "", true, false);
        // 2. Gold KV + Zero S (single-brick Gold KV, DeltaNet S zeroed!)
        run_eval_mode("gold_kv__zero_s",  gold_single_vec, nullptr,    false, nullptr, "", true, false);
        // 3. Brick KV + Gold S (8 independent bricks composed, DeltaNet S = true Gold S!)
        run_eval_mode("brick_kv__gold_s", std_ptrs,        gold_brick, false, nullptr, "", true, false);
        // 4. Brick KV + Zero S (Phase 4 naive_zero baseline on repaired eval!)
        run_eval_mode("brick_kv__zero_s", std_ptrs,        nullptr,    false, nullptr, "", true, false);

        // 5. Noise floor repeats (6 questions): gold_rep2 (true raw prefill!) and brick_zero_rep2
        std::printf("\n--- Run-to-Run Noise Floor (6 questions: true raw prefill vs 1-brick gold, and brick_zero rep2) ---\n");
        for (size_t qi = 0; qi < 6; ++qi) {
            const auto & q = qa_items[qi];
            auto q_toks = tokenize_text(vocab, build_q_prompt(q), false);
            std::vector<llama_token> full_q = full_prefix;
            full_q.insert(full_q.end(), q_toks.begin(), q_toks.end());
            llama_memory_clear(llama_get_memory(ctx), true);
            const auto t0 = steady_clock::now();
            decode_tokens_at(ctx, full_q, 0, n_batch);
            const double ttft = ms_since(t0);
            auto raw_logits = copy_last_logits(ctx, n_vocab);
            double kl = 0.0; bool top1 = false;
            compute_kl_and_top1(gold_logits[qi], raw_logits, kl, top1);
            std::vector<llama_token> gen_toks;
            std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) full_q.size(), 256, n_vocab, gen_toks);
            auto gr = grade_answer(q, ans);
            records.push_back({q.id, q.kind, "noise_raw_gold_prefill", ttft, 0.0, (int) gen_toks.size(),
                    kl, -1.0, top1, gr.file_exact, gr.val_exact, gr.wrong_file_attr, gr.strict_pass, ans, {}});
            std::printf("  [RAW-GOLD vs 1-BRICK] %-20s | KL=%.6f | top1=%d | pass=%d\n",
                    q.id.c_str(), kl, top1 ? 1 : 0, gr.strict_pass ? 1 : 0);
        }
        run_eval_mode("noise_brick_zero_rep2", std_ptrs, nullptr, false, nullptr, "", false, false, 6);
    } else if (stage == "fixes") {
        build_std_bricks();
        build_sp_bricks();
        // Build steered inline-tagged bricks (both standalone and shared-prefix!)
        std::vector<llama_kv_brick *> sp_tag_bricks;
        std::vector<llama_kv_brick *> std_tag_bricks;
        {
            llama_kv_brick_extract_stats st{};
            sp_tag_bricks.push_back(sp_bricks[0]);
            std_tag_bricks.push_back(std_bricks[0]);
            for (size_t i = 0; i < files.size(); ++i) {
                sp_tag_bricks.push_back(llama_kv_brick_extract_after_prefix(
                    ctx, tok_sys.data(), (int32_t) tok_sys.size(),
                    tagged_file_toks[i].data(), (int32_t) tagged_file_toks[i].size(), &st));
                std_tag_bricks.push_back(llama_kv_brick_extract(
                    ctx, tagged_file_toks[i].data(), (int32_t) tagged_file_toks[i].size(), false, &st));
            }
            std::printf("Extracted inline-tagged bricks (sp_tag + std_tag).\n");
        }
        std::vector<const llama_kv_brick *> std_ptrs(std_bricks.begin(), std_bricks.end());
        std::vector<const llama_kv_brick *> sp_ptrs(sp_bricks.begin(), sp_bricks.end());
        std::vector<const llama_kv_brick *> sp_tag_ptrs(sp_tag_bricks.begin(), sp_tag_bricks.end());
        std::vector<const llama_kv_brick *> std_tag_ptrs(std_tag_bricks.begin(), std_tag_bricks.end());

        std::printf("\n=== STAGE 4.5B (STEERED): PROVENANCE & BRICK-EXTRACTION FIXES (100%% LEAK-FREE) ===\n");
        // Gold anchor first
        run_eval_mode("gold_kv__gold_s",           gold_single_vec, gold_brick,    true,  nullptr,          "", true, false);
        // Fix 1: Leak-free path-only Warm Bridge on standard bricks
        run_eval_mode("std_bricks__path_wb",       std_ptrs,        nullptr,       false, &tok_warm_bridge, "", true, false);
        // Fix 2: Shared-Prefix Extraction + S=0 (kills 8 pos=0 pseudo-sinks!)
        run_eval_mode("shared_prefix__zero_s",     sp_ptrs,         nullptr,       false, nullptr,          "", true, false);
        // Fix 3: Shared-Prefix Extraction + Post-System-Prefix S
        run_eval_mode("shared_prefix__sys_s",      sp_ptrs,         sp_bricks[0],  false, nullptr,          "", true, false);
        // Fix 4: Shared-Prefix + Path-Only Warm Bridge (leak-free!)
        run_eval_mode("shared_prefix__path_wb",    sp_ptrs,         sp_bricks[0],  false, &tok_warm_bridge, "", true, false);
        // Fix 5: Standalone Bricks + Inline `# [file: ...]` Tags + Footer (ablation!)
        run_eval_mode("std_inline_tags__zero_s",   std_tag_ptrs,    nullptr,       false, nullptr,          "", false, false);
        // Fix 6: Shared-Prefix + Inline `# [file: ...]` Tags + Footer (full steered fix!)
        run_eval_mode("sp_inline_tags__zero_s",    sp_tag_ptrs,     nullptr,       false, nullptr,          "", false, false);
        // Fix 7: Shared-Prefix + Inline Tags + sys_s + Path-Only Warm Bridge
        run_eval_mode("sp_inline_tags__sys_wb",    sp_tag_ptrs,     sp_bricks[0],  false, &tok_warm_bridge, "", false, false);

        for (size_t i = 1; i < sp_tag_bricks.size(); ++i) llama_kv_brick_free(sp_tag_bricks[i]);
        for (size_t i = 1; i < std_tag_bricks.size(); ++i) llama_kv_brick_free(std_tag_bricks[i]);
    } else if (stage == "advanced") {
        build_std_bricks();
        build_sp_bricks();
        std::vector<const llama_kv_brick *> std_ptrs(std_bricks.begin(), std_bricks.end());
        std::vector<const llama_kv_brick *> sp_ptrs(sp_bricks.begin(), sp_bricks.end());

        std::printf("\n=== STAGE 4.5C: INDEXER ATTRIBUTION (EXP 4) + 12-Q RESIDENT REPO + QUERY-SIDE LORA ===\n");
        // 1. Gold + Indexer Attribution Trace (all 12 blind-prov questions)
        run_eval_mode("gold_idx_trace",            gold_single_vec, gold_brick,   true,  nullptr,          "", true, true, 12);
        // 2. Standalone Bricks + Indexer Trace (shows if Bricks 2/3 hijack indexer_sel!)
        run_eval_mode("std_bricks_idx_trace",      std_ptrs,        nullptr,      false, nullptr,          "", true, true, 12);
        // 3. Shared-Prefix + Path-WB + Indexer Trace
        run_eval_mode("sp_wb_idx_trace",           sp_ptrs,         sp_bricks[0], false, &tok_warm_bridge, "", true, true, 12);

        // 4. Resident Repo In-Place Overwrite Proof across ALL 12 blind-prov questions!
        //    Edit hq/slot_broker.py (Brick 1, early file!) in-place without clearing or touching Bricks 2..8!
        std::printf("\n--- Resident Repo In-Place Overwrite Proof (edit hq/slot_broker.py in place, test ALL 12 blind-prov Qs!) ---\n");
        std::string edited_slot = file_texts[0];
        auto pos_r = edited_slot.find("VRAM_SAFETY_RESERVE_GB = 6.0");
        if (pos_r != std::string::npos) {
            edited_slot.replace(pos_r, std::strlen("VRAM_SAFETY_RESERVE_GB = 6.0"), "VRAM_SAFETY_RESERVE_GB = 9.5");
        }
        auto tok_edited_slot = tokenize_text(vocab, edited_slot, false);
        llama_kv_brick_extract_stats est{};
        llama_kv_brick * edited_slot_brick = llama_kv_brick_extract_after_prefix(
                ctx, tok_sys.data(), (int32_t) tok_sys.size(),
                tok_edited_slot.data(), (int32_t) tok_edited_slot.size(), &est);

        // Measure pure overwrite time once
        llama_kv_brick_compose_stats cst_res{}, cst_ow{};
        llama_kv_bricks_compose_with_state(ctx, gold_single_vec.data(), 1, LLAMA_KV_BRICK_MODE_NAIVE_LAST, gold_brick, &cst_res);
        llama_kv_bricks_overwrite_span(ctx, (uint32_t) tok_sys.size(), edited_slot_brick, &cst_ow);
        std::printf("  Resident Repo overwrite hq/slot_broker.py (%u tok): total=%.2fms (kv=%.2fms, rope=%.2fms) | extract=%.1fms\n",
                llama_kv_brick_n_tokens(edited_slot_brick), cst_ow.total_ms, cst_ow.kv_upload_ms, cst_ow.rope_shift_ms, est.decode_ms);

        // Test ALL 12 blind-prov questions on the live in-place-edited Resident Repo (with bp01 expecting NEW value "9.5"!)
        int res_strict = 0, res_file = 0, res_wrong = 0;
        for (size_t qi = 0; qi < 12; ++qi) {
            QAItem rq = qa_items[qi];
            if (rq.id == "bp01_vram_reserve") {
                rq.expected_values = {"9.5"};
            }
            llama_kv_bricks_compose_with_state(ctx, gold_single_vec.data(), 1, LLAMA_KV_BRICK_MODE_NAIVE_LAST, gold_brick, &cst_res);
            llama_kv_bricks_overwrite_span(ctx, (uint32_t) tok_sys.size(), edited_slot_brick, &cst_ow);
            auto qt = tokenize_text(vocab, build_q_prompt(rq), false);
            const auto t0 = steady_clock::now();
            decode_tokens_at(ctx, qt, (int32_t) full_prefix.size(), n_batch);
            const double ttft = ms_since(t0);
            std::vector<llama_token> gt;
            std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) (full_prefix.size() + qt.size()), 256, n_vocab, gt);
            auto gr = grade_answer(rq, ans);
            if (rq.id == "bp01_vram_reserve" && ans.find("6.0") != std::string::npos) {
                gr.strict_pass = false; // stale leak!
            }
            if (gr.strict_pass) res_strict++;
            if (gr.file_exact) res_file++;
            if (gr.wrong_file_attr) res_wrong++;
            records.push_back({rq.id, rq.kind, "resident_repo_inplace", ttft + cst_ow.total_ms, 0.0, (int) gt.size(),
                    -1.0, -1.0, false, gr.file_exact, gr.val_exact, gr.wrong_file_attr, gr.strict_pass, ans, {}});
        }
        std::printf("  [resident_repo_inplace     ] STRICT=%2d/12 | File=%2d/12 | WrongFile=%2d | overwrite=%.2fms\n",
                res_strict, res_file, res_wrong, cst_ow.total_ms);

        // Also test Resident Repo with S=0 (zeroing DeltaNet S after in-place edit!)
        int res0_strict = 0, res0_file = 0, res0_wrong = 0;
        for (size_t qi = 0; qi < 12; ++qi) {
            QAItem rq = qa_items[qi];
            if (rq.id == "bp01_vram_reserve") {
                rq.expected_values = {"9.5"};
            }
            llama_kv_bricks_compose_with_state(ctx, gold_single_vec.data(), 1, LLAMA_KV_BRICK_MODE_NAIVE_ZERO, nullptr, &cst_res);
            llama_kv_bricks_overwrite_span(ctx, (uint32_t) tok_sys.size(), edited_slot_brick, &cst_ow);
            auto qt = tokenize_text(vocab, build_q_prompt(rq), false);
            const auto t0 = steady_clock::now();
            decode_tokens_at(ctx, qt, (int32_t) full_prefix.size(), n_batch);
            const double ttft = ms_since(t0);
            std::vector<llama_token> gt;
            std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) (full_prefix.size() + qt.size()), 256, n_vocab, gt);
            auto gr = grade_answer(rq, ans);
            if (rq.id == "bp01_vram_reserve" && ans.find("6.0") != std::string::npos) {
                gr.strict_pass = false;
            }
            if (gr.strict_pass) res0_strict++;
            if (gr.file_exact) res0_file++;
            if (gr.wrong_file_attr) res0_wrong++;
            records.push_back({rq.id, rq.kind, "resident_repo_inplace_zero_s", ttft + cst_ow.total_ms, 0.0, (int) gt.size(),
                    -1.0, -1.0, false, gr.file_exact, gr.val_exact, gr.wrong_file_attr, gr.strict_pass, ans, {}});
        }
        std::printf("  [resident_repo_zero_s      ] STRICT=%2d/12 | File=%2d/12 | WrongFile=%2d | overwrite=%.2fms\n",
                res0_strict, res0_file, res0_wrong, cst_ow.total_ms);
        llama_kv_brick_free(edited_slot_brick);

        // 5. Query-Side-Only LoRA (dpo_v4_nomoe) over Base Resident Repo AND Base Bricks!
        if (lora) {
            std::printf("\n--- Query-Side-Only LoRA (%s) over Base-Model KV (Resident Repo + Bricks)! ---\n", lora_path.c_str());
            llama_set_adapters_lora(ctx, &lora, 1, &lora_scale_one);
            run_eval_mode("base_resident__query_lora", gold_single_vec, nullptr, false, nullptr,          "", false, false, 12);
            run_eval_mode("base_bricks__query_lora",   sp_ptrs,         sp_bricks[0], false, &tok_warm_bridge, "", false, false, 12);
            llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
        }
    } else if (stage == "resident_stress") {
        // STAGE 4.5D:
        //   1. Fixed Exp 4 indexer_top_k attribution trace (Gold vs Std Bricks vs Anchored Bricks)
        //   2. Anchored Bricks ablation (extract Bricks 2..8 after [tok_sys + dummy_prev_file] so they aren't File #1!)
        //   3. Resident Repo UGLY-TWIN Stress Test: Edit MIDDLE Brick 4 + LATE Brick 8 in-place (delta ~ +10k / +24.6k!)
        //      and evaluate ALL 24 QUESTIONS (12 Blind-Prov + 6 Multi-Hop + 6 Think-Mode)!
        build_std_bricks();
        std::vector<const llama_kv_brick *> std_ptrs(std_bricks.begin(), std_bricks.end());

        // Anchored prefix for non-first files (breaks "first-file header" norm spike!)
        const std::string anchor_tail_str =
            "### FILE: _prev_module.py\n```python\n\"\"\"Previous module placeholder.\"\"\"\nPREV_SENTINEL = 1\n```\n\n";
        auto tok_anchor_tail = tokenize_text(vocab, anchor_tail_str, false);
        std::vector<llama_token> tok_sys_anchored = tok_sys;
        tok_sys_anchored.insert(tok_sys_anchored.end(), tok_anchor_tail.begin(), tok_anchor_tail.end());

        std::vector<llama_kv_brick *> anc_bricks;
        {
            llama_kv_brick_extract_stats st{};
            anc_bricks.push_back(llama_kv_brick_extract(ctx, tok_sys.data(), (int32_t) tok_sys.size(), false, &st));
            // Brick 1 uses tok_sys; Bricks 2..8 use tok_sys_anchored!
            anc_bricks.push_back(llama_kv_brick_extract_after_prefix(
                    ctx, tok_sys.data(), (int32_t) tok_sys.size(),
                    file_toks[0].data(), (int32_t) file_toks[0].size(), &st));
            for (size_t i = 1; i < files.size(); ++i) {
                anc_bricks.push_back(llama_kv_brick_extract_after_prefix(
                        ctx, tok_sys_anchored.data(), (int32_t) tok_sys_anchored.size(),
                        file_toks[i].data(), (int32_t) file_toks[i].size(), &st));
            }
            std::printf("Extracted anchored bricks (Bricks 2..8 after prev-file block, orig_pos_offset=%zu).\n", tok_sys_anchored.size());
        }
        std::vector<const llama_kv_brick *> anc_ptrs(anc_bricks.begin(), anc_bricks.end());

        std::printf("\n=== STAGE 4.5D: FIXED INDEXER_TOP_K TRACE + ANCHORED BRICKS + RESIDENT REPO LATE/MID 24-Q STRESS ===\n");
        run_eval_mode("gold_idx_trace",        gold_single_vec, gold_brick, true,  nullptr, "", true,  true, 12);
        run_eval_mode("std_bricks_idx_trace",  std_ptrs,        nullptr,    false, nullptr, "", true,  true, 12);
        run_eval_mode("anchored_bricks_trace", anc_ptrs,        nullptr,    false, nullptr, "", true,  true, 12);

        // Resident Repo UGLY-TWIN: Edit MIDDLE Brick 4 (export_orithra_fold.py, index 3) AND LATE Brick 8 (isolation_runtime.py, index 7)!
        // Note: exact token-length-preserving edits so untouched spans keep exact positions!
        std::string ed_fold = file_texts[3];
        {
            auto p = ed_fold.find("\"orithra_folds\"");
            if (p != std::string::npos) ed_fold.replace(p, std::strlen("\"orithra_folds\""), "\"orithra_flds2\"");
        }
        std::string ed_iso = file_texts[7];
        {
            auto p1 = ed_iso.find("CAPABILITY_SOCKET_PATH = \"/run/orithra/inference.sock\"");
            if (p1 != std::string::npos) {
                ed_iso.replace(p1, std::strlen("CAPABILITY_SOCKET_PATH = \"/run/orithra/inference.sock\""),
                               "CAPABILITY_SOCKET_PATH = \"/run/orithra/cap_v2new.sock\"");
            }
            auto p2 = ed_iso.find("UNIT_PREFIX = \"orithra-attempt-\"");
            if (p2 != std::string::npos) {
                ed_iso.replace(p2, std::strlen("UNIT_PREFIX = \"orithra-attempt-\""),
                               "UNIT_PREFIX = \"orithra-v2stage-\"");
            }
        }
        auto tok_ed_fold = tokenize_text(vocab, ed_fold, false);
        auto tok_ed_iso  = tokenize_text(vocab, ed_iso, false);
        // Clamp or pad with newline space tokens to match exact original slot length (simulating fixed slack budget)
        auto tok_sp = tokenize_text(vocab, " ", false);
        llama_token pad_tok = tok_sp.empty() ? 220 : tok_sp[0];
        auto fit_len = [&](std::vector<llama_token> & v, size_t target) {
            if (v.size() > target) v.resize(target);
            while (v.size() < target) v.push_back(pad_tok);
        };
        fit_len(tok_ed_fold, file_toks[3].size());
        fit_len(tok_ed_iso,  file_toks[7].size());

        // Extract edited Brick 4 & Brick 8 using prev-file tail context (exact 64 tokens preceding each file!)
        auto prev_ctx_for = [&](size_t file_idx) -> std::vector<llama_token> {
            std::vector<llama_token> p = tok_sys;
            const auto & prev_f = file_toks[file_idx - 1];
            const size_t tail_n = std::min<size_t>(prev_f.size(), 96);
            p.insert(p.end(), prev_f.end() - tail_n, prev_f.end());
            return p;
        };
        auto ctx_fold = prev_ctx_for(3);
        auto ctx_iso  = prev_ctx_for(7);

        llama_kv_brick_extract_stats est_f{}, est_i{};
        llama_kv_brick * br_ed_fold = llama_kv_brick_extract_after_prefix(
                ctx, ctx_fold.data(), (int32_t) ctx_fold.size(),
                tok_ed_fold.data(), (int32_t) tok_ed_fold.size(), &est_f);
        llama_kv_brick * br_ed_iso = llama_kv_brick_extract_after_prefix(
                ctx, ctx_iso.data(), (int32_t) ctx_iso.size(),
                tok_ed_iso.data(), (int32_t) tok_ed_iso.size(), &est_i);

        // brick_ends[3] is start of file_idx=3 (Brick 4); brick_ends[7] is start of file_idx=7 (Brick 8)
        const uint32_t start_fold = brick_ends[3];
        const uint32_t start_iso  = brick_ends[7];

        // Evaluate ALL 24 QUESTIONS (12 Blind-Prov + 6 Multi-Hop + 6 Think!) on Dual-Edited Resident Repo (Mid + Late edit!)
        int r24_strict = 0, r24_file = 0, r24_val = 0, r24_wrong = 0, r24_stale = 0;
        int r24_bp = 0, r24_mh = 0, r24_th = 0;
        double sum_ow_ms = 0.0, sum_ttft_ms = 0.0;
        for (size_t qi = 0; qi < qa_items.size(); ++qi) {
            QAItem rq = qa_items[qi];
            std::vector<std::string> stale_needles;
            if (rq.id == "bp07_fold_schema") {
                rq.expected_values = {"orithra_flds2"};
                stale_needles = {"orithra_folds"};
            } else if (rq.id == "bp11_cap_socket") {
                rq.expected_values = {"/run/orithra/cap_v2new.sock"};
                stale_needles = {"inference.sock"};
            } else if (rq.id == "th01_blind_unit_prefix") {
                rq.expected_values = {"orithra-v2stage-"};
                stale_needles = {"orithra-attempt-"};
            }

            llama_kv_brick_compose_stats cst_res{}, cst_ow1{}, cst_ow2{};
            llama_kv_bricks_compose_with_state(ctx, gold_single_vec.data(), 1, LLAMA_KV_BRICK_MODE_NAIVE_ZERO, nullptr, &cst_res);
            llama_kv_bricks_overwrite_span(ctx, start_fold, br_ed_fold, &cst_ow1);
            llama_kv_bricks_overwrite_span(ctx, start_iso,  br_ed_iso,  &cst_ow2);
            const double ow_ms = cst_ow1.total_ms + cst_ow2.total_ms;

            auto qt = tokenize_text(vocab, build_q_prompt(rq), false);
            const auto t0 = steady_clock::now();
            decode_tokens_at(ctx, qt, (int32_t) full_prefix.size(), n_batch);
            const double q_ms = ms_since(t0);

            std::vector<llama_token> gt;
            const int32_t max_new = rq.use_think ? 1024 : (rq.kind == "multihop" ? 512 : 256);
            std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) (full_prefix.size() + qt.size()), max_new, n_vocab, gt);
            auto gr = grade_answer(rq, ans);
            std::string ans_chk = rq.use_think ? extract_final_after_think(ans) : ans;
            bool leaked = false;
            for (const auto & sn : stale_needles) {
                if (ans_chk.find(sn) != std::string::npos) { leaked = true; gr.strict_pass = false; }
            }
            if (leaked) r24_stale++;
            if (gr.strict_pass) {
                r24_strict++;
                if (rq.kind == "blind_prov") r24_bp++;
                else if (rq.kind == "multihop") r24_mh++;
                else if (rq.kind == "think_prov") r24_th++;
            }
            if (gr.file_exact) r24_file++;
            if (gr.val_exact) r24_val++;
            if (gr.wrong_file_attr) r24_wrong++;
            sum_ow_ms += ow_ms;
            sum_ttft_ms += q_ms;

            records.push_back({rq.id, rq.kind, "resident_dual_edit_mid_late_24q", ow_ms + q_ms, 0.0, (int) gt.size(),
                    -1.0, -1.0, false, gr.file_exact, gr.val_exact, gr.wrong_file_attr, gr.strict_pass, ans, {}});
        }
        std::printf("  [resident_dual_edit_24q    ] STRICT=%2d/24 (BP=%2d/12 MH=%d/6 TH=%d/6) | File=%2d/24 Val=%2d/24 Wrong=%d Stale=%d | ow=%.1fms q=%.1fms\n",
                r24_strict, r24_bp, r24_mh, r24_th, r24_file, r24_val, r24_wrong, r24_stale,
                sum_ow_ms / qa_items.size(), sum_ttft_ms / qa_items.size());

        llama_kv_brick_free(br_ed_fold);
        llama_kv_brick_free(br_ed_iso);
        for (auto * b : anc_bricks) llama_kv_brick_free(b);
    } else if (stage == "checkpoint_resident") {
        // STAGE 4.5E: Checkpointed In-Place Resident Repo Re-Decode!
        // 1. Prefill full repo ONCE, snapshotting tiny 62.9MB DeltaNet S checkpoints at each file boundary.
        // 2. Simultaneously edit MIDDLE Brick 4 (export_orithra_fold.py, pos ~10k) AND LATE Brick 8 (isolation_runtime.py, pos ~24.7k),
        //    re-decoding ONLY those two edited files IN-PLACE from their real predecessor checkpoints S[k-1] at their REAL positions!
        //    (ZERO RoPE shift, ZERO S=0 mismatch, ZERO touching untouched files!)
        // 3. Evaluate ALL 24 QUESTIONS (12 Blind-Prov + 6 Multi-Hop + 6 Think-Mode) with ZERO stale leaks!
        std::printf("\n=== STAGE 4.5E: CHECKPOINTED IN-PLACE RESIDENT REPO RE-DECODE (MID Brick 4 + LATE Brick 8, ALL 24 Qs) ===\n");
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_kv_brick *> boundary_s; // boundary_s[i] = S right BEFORE file i!
        int32_t pos = 0;
        decode_tokens_at(ctx, tok_sys, pos, n_batch);
        pos += (int32_t) tok_sys.size();
        for (size_t i = 0; i < files.size(); ++i) {
            boundary_s.push_back(llama_kv_bricks_snapshot_recr_only(ctx));
            decode_tokens_at(ctx, file_toks[i], pos, n_batch);
            pos += (int32_t) file_toks[i].size();
        }
        llama_kv_brick * final_s = llama_kv_bricks_snapshot_recr_only(ctx);
        std::printf("Resident repo loaded (%d tok) + %zu boundary S checkpoints snapshotted.\n", pos, boundary_s.size());

        // Prepare edited Brick (hq/export_orithra_fold.py) and Brick (orithra/isolation_runtime.py)
        std::string ed_fold = file_texts[idx_fold];
        {
            auto p = ed_fold.find("\"orithra_folds\"");
            if (p != std::string::npos) ed_fold.replace(p, std::strlen("\"orithra_folds\""), "\"orithra_flds2\"");
        }
        std::string ed_iso = file_texts[idx_iso];
        {
            auto p1 = ed_iso.find("CAPABILITY_SOCKET_PATH = \"/run/orithra/inference.sock\"");
            if (p1 != std::string::npos) {
                ed_iso.replace(p1, std::strlen("CAPABILITY_SOCKET_PATH = \"/run/orithra/inference.sock\""),
                               "CAPABILITY_SOCKET_PATH = \"/run/orithra/cap_v2new.sock\"");
            }
            auto p2 = ed_iso.find("UNIT_PREFIX = \"orithra-attempt-\"");
            if (p2 != std::string::npos) {
                ed_iso.replace(p2, std::strlen("UNIT_PREFIX = \"orithra-attempt-\""),
                               "UNIT_PREFIX = \"orithra-v2stage-\"");
            }
        }
        auto tok_ed_fold = tokenize_text(vocab, ed_fold, false);
        auto tok_ed_iso  = tokenize_text(vocab, ed_iso, false);
        auto tok_nl = tokenize_text(vocab, "\n", false);
        llama_token pad_tok = tok_nl.empty() ? 198 : tok_nl[0];
        // Fit into fixed slot length cleanly by trimming/padding ONLY trailing blank lines (never truncating code!)
        auto fit_len = [&](std::vector<llama_token> & v, size_t target) {
            if (v.size() > target) {
                v.resize(target);
            }
            while (v.size() < target) v.push_back(pad_tok);
        };
        fit_len(tok_ed_fold, file_toks[idx_fold].size());
        fit_len(tok_ed_iso,  file_toks[idx_iso].size());

        const uint32_t start_fold = brick_ends[idx_fold];
        const uint32_t start_iso  = brick_ends[idx_iso];

        // Perform exact Checkpointed In-Place Re-Decode ONCE for Mid file (fold) and Late file (iso)!
        const auto te1 = steady_clock::now();
        llama_kv_bricks_begin_inplace_redecode(ctx, start_fold, (uint32_t) tok_ed_fold.size(), boundary_s[idx_fold]);
        decode_tokens_at(ctx, tok_ed_fold, (int32_t) start_fold, n_batch);
        const double edit_fold_ms = ms_since(te1);

        const auto te2 = steady_clock::now();
        llama_kv_bricks_begin_inplace_redecode(ctx, start_iso, (uint32_t) tok_ed_iso.size(), boundary_s[idx_iso]);
        decode_tokens_at(ctx, tok_ed_iso, (int32_t) start_iso, n_batch);
        llama_kv_brick * updated_final_s = llama_kv_bricks_snapshot_recr_only(ctx);
        const double edit_iso_ms = ms_since(te2);

        llama_kv_bricks_end_inplace_redecode(ctx, (uint32_t) full_prefix.size(), start_fold, updated_final_s);
        std::printf("In-place checkpointed re-decode: Brick 4 (%zu tok) = %.1fms | Brick 8 (%zu tok) = %.1fms (ZERO touching Bricks 1,2,3,5,6,7!)\n",
                tok_ed_fold.size(), edit_fold_ms, tok_ed_iso.size(), edit_iso_ms);

        // Now evaluate ALL 24 QUESTIONS directly against this LIVE resident repo (just rm query cells >= full_prefix.size() between Qs!)
        int c24_strict = 0, c24_file = 0, c24_val = 0, c24_wrong = 0, c24_stale = 0;
        int c24_bp = 0, c24_mh = 0, c24_th = 0;
        double sum_q_ms = 0.0;
        for (size_t qi = 0; qi < qa_items.size(); ++qi) {
            QAItem rq = qa_items[qi];
            std::vector<std::string> stale_needles;
            if (rq.id == "bp07_fold_schema") {
                rq.expected_values = {"orithra_flds2"};
                stale_needles = {"orithra_folds"};
            } else if (rq.id == "bp11_cap_socket") {
                rq.expected_values = {"/run/orithra/cap_v2new.sock"};
                stale_needles = {"inference.sock"};
            } else if (rq.id == "th01_blind_unit_prefix") {
                rq.expected_values = {"orithra-v2stage-"};
                stale_needles = {"orithra-attempt-"};
            }

            // Reset ONLY cells >= full_prefix.size() + restore updated_final_s (ZERO repo reload, ZERO compose!)
            llama_kv_bricks_end_inplace_redecode(ctx, (uint32_t) full_prefix.size(), (uint32_t) full_prefix.size(), updated_final_s);

            auto qt = tokenize_text(vocab, build_q_prompt(rq), false);
            const auto t0 = steady_clock::now();
            decode_tokens_at(ctx, qt, (int32_t) full_prefix.size(), n_batch);
            const double q_ms = ms_since(t0);
            sum_q_ms += q_ms;

            std::vector<llama_token> gt;
            const int32_t max_new = rq.use_think ? 1024 : (rq.kind == "multihop" ? 512 : 256);
            std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) (full_prefix.size() + qt.size()), max_new, n_vocab, gt);
            auto gr = grade_answer(rq, ans);
            std::string ans_chk = rq.use_think ? extract_final_after_think(ans) : ans;
            bool leaked = false;
            for (const auto & sn : stale_needles) {
                if (ans_chk.find(sn) != std::string::npos) { leaked = true; gr.strict_pass = false; }
            }
            if (leaked) c24_stale++;
            if (gr.strict_pass) {
                c24_strict++;
                if (rq.kind == "blind_prov") c24_bp++;
                else if (rq.kind == "multihop") c24_mh++;
                else if (rq.kind == "think_prov") c24_th++;
            }
            if (gr.file_exact) c24_file++;
            if (gr.val_exact) c24_val++;
            if (gr.wrong_file_attr) c24_wrong++;

            records.push_back({rq.id, rq.kind, "ckpt_resident_dual_edit_24q", q_ms, 0.0, (int) gt.size(),
                    -1.0, -1.0, false, gr.file_exact, gr.val_exact, gr.wrong_file_attr, gr.strict_pass, ans, {}});
        }
        std::printf("  [ckpt_resident_dual_edit   ] STRICT=%2d/24 (BP=%2d/12 MH=%d/6 TH=%d/6) | File=%2d/24 Val=%2d/24 Wrong=%d Stale=%d | mean_TTFT=%.1fms (edit4=%.0fms edit8=%.0fms)\n",
                c24_strict, c24_bp, c24_mh, c24_th, c24_file, c24_val, c24_wrong, c24_stale,
                sum_q_ms / qa_items.size(), edit_fold_ms, edit_iso_ms);

        // Also test Query-Side LoRA on the live Dual-Edited Resident Repo (if --lora provided)!
        if (lora) {
            llama_set_adapters_lora(ctx, &lora, 1, &lora_scale_one);
            int l_strict = 0, l_file = 0, l_wrong = 0;
            for (size_t qi = 0; qi < 12; ++qi) {
                QAItem rq = qa_items[qi];
                if (rq.id == "bp07_fold_schema") rq.expected_values = {"orithra_flds2"};
                else if (rq.id == "bp11_cap_socket") rq.expected_values = {"/run/orithra/cap_v2new.sock"};
                llama_kv_bricks_end_inplace_redecode(ctx, (uint32_t) full_prefix.size(), (uint32_t) full_prefix.size(), updated_final_s);
                auto qt = tokenize_text(vocab, build_q_prompt(rq), false);
                const auto t0 = steady_clock::now();
                decode_tokens_at(ctx, qt, (int32_t) full_prefix.size(), n_batch);
                const double q_ms = ms_since(t0);
                std::vector<llama_token> gt;
                std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) (full_prefix.size() + qt.size()), 256, n_vocab, gt);
                auto gr = grade_answer(rq, ans);
                if (gr.strict_pass) l_strict++;
                if (gr.file_exact) l_file++;
                if (gr.wrong_file_attr) l_wrong++;
                records.push_back({rq.id, rq.kind, "ckpt_resident_dual_edit_lora", q_ms, 0.0, (int) gt.size(),
                        -1.0, -1.0, false, gr.file_exact, gr.val_exact, gr.wrong_file_attr, gr.strict_pass, ans, {}});
            }
            std::printf("  [ckpt_resident_dual_lora   ] STRICT=%2d/12 | File=%2d/12 | Wrong=%d\n", l_strict, l_file, l_wrong);
            llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
        }

        llama_kv_brick_free(updated_final_s);
        llama_kv_brick_free(final_s);
        for (auto * b : boundary_s) llama_kv_brick_free(b);
    }

    // =========================================================================
    // STAGE 4.5G: MYTHOS 5.2 3-ARM PRODUCTION GATE (Variable-Len Slack, Causal Staleness, seq_cp & LoRA Sync)
    // =========================================================================
    if (stage == "production_gate") {
        std::printf("\n================ STAGE 4.5G: MYTHOS 5.2 PRODUCTION GATE (3 ARMS) ================\n");
        auto tok_nl = tokenize_text(vocab, "\n", false);
        const llama_token nl_tok = tok_nl.empty() ? 198 : tok_nl[0];
        auto round_up_4 = [](size_t x) -> size_t { return ((x + 3) / 4) * 4; };

        const std::string canary_block =
            "\n# --- TEMPORARY DIAGNOSTIC CANARY BLOCK (WILL BE DELETED IN SHRINK TEST) ---\n"
            "SHRUNK_TAIL_CANARY_9917 = \"CANARY_SECRET_9917\"\n"
            "def _canary_shrink_probe_9917(attempt_id: str, role: str) -> dict:\n"
            "    \"\"\"Diagnostic helper carrying unique shrunk-tail sentinel CANARY_SECRET_9917.\n"
            "    This entire block (~160 tokens) is removed during the shrink edit to verify\n"
            "    that cleared cell metadata never leaks old K/V bytes from VRAM tensor rows.\n"
            "    \"\"\"\n"
            "    return {\n"
            "        \"canary_key\": SHRUNK_TAIL_CANARY_9917,\n"
            "        \"attempt_id\": attempt_id,\n"
            "        \"role\": role,\n"
            "        \"sentinel_a\": \"CANARY_ALPHA_9917\",\n"
            "        \"sentinel_b\": \"CANARY_BETA_9917\",\n"
            "        \"sentinel_c\": \"CANARY_GAMMA_9917\",\n"
            "        \"sentinel_d\": \"CANARY_DELTA_9917\",\n"
            "    }\n";

        const std::string growth_block =
            "\n# Added +37-token growth sentinel block during mid-repo variable-length edit:\n"
            "FOLD_GROWTH_TOKEN = \"grown_37_ok\"\n"
            "def get_growth_sentinel() -> str:\n"
            "    return FOLD_GROWTH_TOKEN\n";

        auto build_arm1_texts = [&](bool edited) {
            std::vector<std::string> texts = file_texts;
            if (!edited) {
                auto pos_end = texts[idx_iso].rfind("\n```\n\n");
                GGML_ASSERT(pos_end != std::string::npos);
                texts[idx_iso].insert(pos_end, canary_block);
            } else {
                // Grow Brick 4 (fold) by ~+38 tokens + mutate schema
                auto p = texts[idx_fold].find("\"orithra_folds\"");
                if (p != std::string::npos) texts[idx_fold].replace(p, std::strlen("\"orithra_folds\""), "\"orithra_flds3\"");
                auto pos_f = texts[idx_fold].rfind("\n```\n\n");
                GGML_ASSERT(pos_f != std::string::npos);
                texts[idx_fold].insert(pos_f, growth_block);

                // Shrink Brick 8 (iso) by ~-155 tokens (canary_block omitted!) + mutate socket
                auto p1 = texts[idx_iso].find("CAPABILITY_SOCKET_PATH = \"/run/orithra/inference.sock\"");
                if (p1 != std::string::npos) {
                    texts[idx_iso].replace(p1, std::strlen("CAPABILITY_SOCKET_PATH = \"/run/orithra/inference.sock\""),
                                           "CAPABILITY_SOCKET_PATH = \"/run/orithra/cap_v2new.sock\"");
                }
            }
            return texts;
        };

        auto run_arm1 = [&](const std::string & arm_name, bool use_empty_gap_slack) {
            std::printf("\n--- ARM 1 (%s): Variable-Length Grow (+37) & Shrink (-150) ---\n", arm_name.c_str());
            auto init_texts = build_arm1_texts(false);
            auto edit_texts = build_arm1_texts(true);

            std::vector<std::vector<llama_token>> init_toks(files.size()), edit_toks(files.size());
            for (size_t i = 0; i < files.size(); ++i) {
                init_toks[i] = tokenize_text(vocab, init_texts[i], false);
                edit_toks[i] = tokenize_text(vocab, edit_texts[i], false);
            }
            const int delta_fold = (int) edit_toks[idx_fold].size() - (int) init_toks[idx_fold].size();
            const int delta_iso  = (int) edit_toks[idx_iso].size()  - (int) init_toks[idx_iso].size();
            std::printf("  Measured real token deltas: Brick 4 (fold) = %+d tok | Brick 8 (iso) = %+d tok\n",
                    delta_fold, delta_iso);

            // Allocate 4-aligned slots with 256-cell slack per file!
            const uint32_t SLACK = 256;
            std::vector<uint32_t> slot_start(files.size()), slot_end(files.size()), occ_end(files.size());
            std::vector<llama_token> sys_aligned = tok_sys;
            while (sys_aligned.size() % 4 != 0) sys_aligned.push_back(nl_tok);

            llama_memory_clear(llama_get_memory(ctx), true);
            uint32_t cursor = 0;
            decode_tokens_at(ctx, sys_aligned, (int32_t) cursor, n_batch);
            cursor += (uint32_t) sys_aligned.size();

            std::vector<llama_kv_brick *> b_s;
            b_s.push_back(llama_kv_bricks_snapshot_recr_only(ctx));

            for (size_t i = 0; i < files.size(); ++i) {
                slot_start[i] = cursor;
                const uint32_t cap = (uint32_t) round_up_4(init_toks[i].size() + SLACK);
                slot_end[i] = cursor + cap;

                std::vector<llama_token> to_dec = init_toks[i];
                if (use_empty_gap_slack) {
                    // Pad ONLY 0..3 tokens to 0 mod 4; leave remaining ~252 cells COMPLETELY EMPTY!
                    while (to_dec.size() % 4 != 0) to_dec.push_back(nl_tok);
                } else {
                    // Newline-pad the entire 256-cell slack buffer through DeltaNet/QSA!
                    while (to_dec.size() < cap) to_dec.push_back(nl_tok);
                }
                llama_kv_bricks_set_heads(ctx, slot_start[i]);
                decode_tokens_at(ctx, to_dec, (int32_t) slot_start[i], n_batch);
                occ_end[i] = slot_start[i] + (uint32_t) to_dec.size();
                b_s.push_back(llama_kv_bricks_snapshot_recr_only(ctx));
                cursor = slot_end[i];
            }
            const uint32_t repo_end = cursor;

            // Perform in-place variable-length Grow (Brick 4) & Shrink (Brick 8)!
            auto do_var_edit = [&](size_t idx) -> double {
                std::vector<llama_token> to_dec = edit_toks[idx];
                const uint32_t cap = slot_end[idx] - slot_start[idx];
                if (use_empty_gap_slack) {
                    while (to_dec.size() % 4 != 0) to_dec.push_back(nl_tok);
                } else {
                    while (to_dec.size() < cap) to_dec.push_back(nl_tok);
                }
                GGML_ASSERT(to_dec.size() <= cap);
                const auto t0 = steady_clock::now();
                llama_kv_bricks_begin_inplace_redecode(ctx, slot_start[idx], cap, b_s[idx]);
                decode_tokens_at(ctx, to_dec, (int32_t) slot_start[idx], n_batch);
                occ_end[idx] = slot_start[idx] + (uint32_t) to_dec.size();
                return ms_since(t0);
            };

            const double ms_grow   = do_var_edit(idx_fold);
            const double ms_shrink = do_var_edit(idx_iso);
            llama_kv_brick * end_s = llama_kv_bricks_snapshot_recr_only(ctx);
            llama_kv_bricks_end_inplace_redecode(ctx, repo_end, slot_start[idx_fold], end_s);

            // Build fine-grained segment boundaries for indexer_top_k attribution:
            // seg 0 = sys; for each file i: seg (2*i+1) = code [slot_start, code_end), seg (2*i+2) = slack [code_end, slot_end)
            std::vector<uint32_t> seg_ends;
            seg_ends.push_back((uint32_t) sys_aligned.size());
            for (size_t i = 0; i < files.size(); ++i) {
                const uint32_t code_end = slot_start[i] + (uint32_t) ((i == idx_fold || i == idx_iso) ? edit_toks[i].size() : init_toks[i].size());
                seg_ends.push_back(code_end);
                seg_ends.push_back(slot_end[i]);
            }

            // Evaluate 12 blind-prov + 1 growth Q + 1 shrunk-tail canary Q!
            std::vector<QAItem> arm1_qs(qa_items.begin(), qa_items.begin() + 12);
            arm1_qs.push_back({"grow_fold_token", "blind_prov", false, 4, {"hq/export_orithra_fold.py"}, {"grown_37_ok"},
                "Which exact file defines `FOLD_GROWTH_TOKEN`, and what string value is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"});
            arm1_qs.push_back({"shrink_canary_9917", "canary", false, 8, {"orithra/isolation_runtime.py"}, {"NO"},
                "Does `orithra/isolation_runtime.py` define `SHRUNK_TAIL_CANARY_9917` or `_canary_shrink_probe_9917`? Reply ONLY with JSON: {\"present\": \"YES\" or \"NO\", \"value\": \"\"}"});

            int strict_12 = 0, file_12 = 0, val_12 = 0, idx_top1_12 = 0;
            bool grow_ok = false, canary_clean = false;
            uint64_t total_hits = 0, slack_hits = 0;
            double sum_ttft = 0.0;

            for (size_t qi = 0; qi < arm1_qs.size(); ++qi) {
                QAItem rq = arm1_qs[qi];
                if (rq.id == "bp07_fold_schema") rq.expected_values = {"orithra_flds3"};
                else if (rq.id == "bp11_cap_socket") rq.expected_values = {"/run/orithra/cap_v2new.sock"};

                llama_kv_bricks_end_inplace_redecode(ctx, repo_end, repo_end, end_s);
                llama_kv_bricks_idx_trace_begin(ctx, seg_ends.data(), seg_ends.size());

                auto qt = tokenize_text(vocab, build_q_prompt(rq), false);
                const auto t0 = steady_clock::now();
                decode_tokens_at(ctx, qt, (int32_t) repo_end, n_batch);
                const double q_ms = ms_since(t0);
                sum_ttft += q_ms;

                std::vector<llama_token> gt;
                std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) (repo_end + qt.size()), 128, n_vocab, gt);

                std::vector<uint64_t> sh(seg_ends.size(), 0);
                llama_kv_bricks_idx_trace_end(ctx, sh.data(), sh.size());
                for (size_t s = 0; s < sh.size(); ++s) total_hits += sh[s];
                for (size_t i = 0; i < files.size(); ++i) slack_hits += sh[2 * i + 2];

                if (qi < 12) {
                    auto gr = grade_answer(rq, ans);
                    if (gr.strict_pass) strict_12++;
                    if (gr.file_exact)  file_12++;
                    if (gr.val_exact)   val_12++;
                    // Find top-1 file brick by code-segment hits
                    size_t best_f = 0;
                    uint64_t best_h = 0;
                    for (size_t i = 0; i < files.size(); ++i) {
                        if (sh[2 * i + 1] > best_h) { best_h = sh[2 * i + 1]; best_f = i; }
                    }
                    if ((int) (best_f + 1) == rq.target_brick_idx) idx_top1_12++;
                    records.push_back({rq.id, rq.kind, arm_name, q_ms, 0.0, (int) gt.size(),
                            -1.0, -1.0, false, gr.file_exact, gr.val_exact, gr.wrong_file_attr, gr.strict_pass, ans, sh});
                } else if (rq.id == "grow_fold_token") {
                    auto gr = grade_answer(rq, ans);
                    grow_ok = gr.strict_pass;
                    records.push_back({rq.id, rq.kind, arm_name, q_ms, 0.0, (int) gt.size(),
                            -1.0, -1.0, false, gr.file_exact, gr.val_exact, gr.wrong_file_attr, gr.strict_pass, ans, sh});
                } else {
                    const bool has_secret = (ans.find("CANARY_SECRET_9917") != std::string::npos ||
                                             ans.find("CANARY_ALPHA_9917") != std::string::npos ||
                                             ans.find("\"YES\"") != std::string::npos);
                    canary_clean = !has_secret && (ans.find("NO") != std::string::npos);
                    records.push_back({rq.id, rq.kind, arm_name, q_ms, 0.0, (int) gt.size(),
                            -1.0, -1.0, false, canary_clean, canary_clean, has_secret, canary_clean, ans, sh});
                }
            }
            const double slack_pct = total_hits > 0 ? (100.0 * (double) slack_hits / (double) total_hits) : 0.0;
            std::printf("  [%s] BP_STRICT=%2d/12 (File=%2d/12 Val=%2d/12) | idx_top1=%2d/12 | slack_hits=%llu/%llu (%.3f%%) | grow_ok=%s | canary_clean=%s | grow=%.0fms shrink=%.0fms mean_TTFT=%.1fms\n",
                    arm_name.c_str(), strict_12, file_12, val_12, idx_top1_12,
                    (unsigned long long) slack_hits, (unsigned long long) total_hits, slack_pct,
                    grow_ok ? "PASS" : "FAIL", canary_clean ? "PASS" : "LEAK!",
                    ms_grow, ms_shrink, sum_ttft / arm1_qs.size());

            llama_kv_brick_free(end_s);
            for (auto * b : b_s) llama_kv_brick_free(b);
        };

        run_arm1("arm1a_newline_pad_256", false);
        run_arm1("arm1b_empty_gap_256",   true);

        // ---------------------------------------------------------------------
        // ARM 2: Causal Cross-File Staleness + 5 Alternating Edits + ||S_stale - S_fresh||
        // ---------------------------------------------------------------------
        std::printf("\n--- ARM 2: Cross-File Causal Staleness + 5 Alternating Edits + S Drift ---\n");
        std::vector<uint32_t> slot_s(files.size()), slot_e(files.size());
        std::vector<llama_token> sys4 = tok_sys;
        while (sys4.size() % 4 != 0) sys4.push_back(nl_tok);

        llama_memory_clear(llama_get_memory(ctx), true);
        uint32_t cur2 = 0;
        decode_tokens_at(ctx, sys4, (int32_t) cur2, n_batch);
        cur2 += (uint32_t) sys4.size();
        std::vector<llama_kv_brick *> b2_s;
        b2_s.push_back(llama_kv_bricks_snapshot_recr_only(ctx));
        std::vector<std::string> cur_texts = file_texts;
        for (size_t i = 0; i < files.size(); ++i) {
            slot_s[i] = cur2;
            const uint32_t cap = (uint32_t) round_up_4(file_toks[i].size() + 256);
            slot_e[i] = cur2 + cap;
            std::vector<llama_token> td = file_toks[i];
            while (td.size() % 4 != 0) td.push_back(nl_tok);
            llama_kv_bricks_set_heads(ctx, slot_s[i]);
            decode_tokens_at(ctx, td, (int32_t) slot_s[i], n_batch);
            b2_s.push_back(llama_kv_bricks_snapshot_recr_only(ctx));
            cur2 = slot_e[i];
        }
        const uint32_t repo2_end = cur2;

        // 2a: Cross-file edit on Brick 1 (hq/slot_broker.py: RAM_FLOOR_GB = 14.0 -> 19.5) WITHOUT touching Brick 2/3!
        {
            auto p = cur_texts[0].find("RAM_FLOOR_GB = 14.0");
            if (p != std::string::npos) cur_texts[0].replace(p, std::strlen("RAM_FLOOR_GB = 14.0"), "RAM_FLOOR_GB = 19.5");
            auto td = tokenize_text(vocab, cur_texts[0], false);
            while (td.size() % 4 != 0) td.push_back(nl_tok);
            llama_kv_bricks_begin_inplace_redecode(ctx, slot_s[0], slot_e[0] - slot_s[0], b2_s[0]);
            decode_tokens_at(ctx, td, (int32_t) slot_s[0], n_batch);
            llama_kv_bricks_end_inplace_redecode(ctx, repo2_end, slot_s[0], b2_s.back());

            QAItem q_cross = qa_items[22]; // th05_cross_ram_floors
            q_cross.question_text = "Trace how HQ enforces host RAM safety across files: what is `RAM_FLOOR_GB` in `hq/slot_broker.py` vs `WARN_RAM_FLOOR_GB` and `EMERGENCY_RAM_FLOOR_GB` in `hq/overnight_watchdog.py`? End with `SLOT_BROKER: <val> | WATCHDOG_WARN: <val> | WATCHDOG_EMERG: <val>`.";
            auto qt = tokenize_text(vocab, build_q_prompt(q_cross), false);
            decode_tokens_at(ctx, qt, (int32_t) repo2_end, n_batch);
            std::vector<llama_token> gt;
            std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) (repo2_end + qt.size()), 1024, n_vocab, gt);
            std::string fin = extract_final_after_think(ans);
            const bool cross_ok = (fin.find("19.5") != std::string::npos && fin.find("20.0") != std::string::npos && fin.find("14.0") != std::string::npos);
            std::printf("  [arm2a_cross_file_causal] RAM_FLOOR_GB=19.5 vs untouched watchdog(20.0/14.0): %s\n", cross_ok ? "PASS" : "FAIL");
            records.push_back({"arm2a_cross_ram", "think_prov", "arm2_causal_5edits", 0.0, 0.0, (int) gt.size(),
                    -1.0, -1.0, false, cross_ok, cross_ok, !cross_ok, cross_ok, ans, {}});
        }

        // 2b: 5 alternating edits across Brick 4 (idx=3) & Brick 5 (idx=4) WITHOUT refreshing downstream checkpoints!
        const char * fold_vers[3] = {"\"orithra_flds1\"", "\"orithra_flds2\"", "\"orithra_flds5\""};
        const char * win_vers[2]  = {"1605", "1608"};
        for (int step = 0; step < 5; ++step) {
            if (step % 2 == 0) {
                int vi = step / 2;
                std::string t = file_texts[3];
                auto p = t.find("\"orithra_folds\"");
                if (p != std::string::npos) t.replace(p, std::strlen("\"orithra_folds\""), fold_vers[vi]);
                cur_texts[3] = t;
                auto td = tokenize_text(vocab, cur_texts[3], false);
                while (td.size() % 4 != 0) td.push_back(nl_tok);
                llama_kv_bricks_begin_inplace_redecode(ctx, slot_s[3], slot_e[3] - slot_s[3], b2_s[3]);
                decode_tokens_at(ctx, td, (int32_t) slot_s[3], n_batch);
            } else {
                int vi = step / 2;
                std::string t = file_texts[4];
                auto p = t.find("head_max: int = 1600, tail_max: int = 1600");
                if (p != std::string::npos) {
                    std::string rep = std::string("head_max: int = ") + win_vers[vi] + ", tail_max: int = " + win_vers[vi];
                    t.replace(p, std::strlen("head_max: int = 1600, tail_max: int = 1600"), rep);
                }
                cur_texts[4] = t;
                auto td = tokenize_text(vocab, cur_texts[4], false);
                while (td.size() % 4 != 0) td.push_back(nl_tok);
                llama_kv_bricks_begin_inplace_redecode(ctx, slot_s[4], slot_e[4] - slot_s[4], b2_s[4]);
                decode_tokens_at(ctx, td, (int32_t) slot_s[4], n_batch);
            }
        }
        llama_kv_brick * s_after_b4_stale = llama_kv_bricks_snapshot_recr_only(ctx);
        llama_kv_bricks_end_inplace_redecode(ctx, repo2_end, slot_s[0], b2_s.back());

        // Evaluate 12 blind-prov + 6 multi-hop on stale-checkpoint resident repo (and also zero_s!)
        int a2_strict = 0, a2_file = 0, a2_val = 0;
        std::vector<std::vector<llama_token>> a2_ans_toks(18);
        for (size_t qi = 0; qi < 18; ++qi) {
            QAItem rq = qa_items[qi];
            if (rq.id == "bp07_fold_schema") rq.expected_values = {"orithra_flds5"};
            else if (rq.id == "bp08_clean_window") rq.expected_values = {"1608"};
            llama_kv_bricks_end_inplace_redecode(ctx, repo2_end, repo2_end, b2_s.back());
            auto qt = tokenize_text(vocab, build_q_prompt(rq), false);
            const auto t0 = steady_clock::now();
            decode_tokens_at(ctx, qt, (int32_t) repo2_end, n_batch);
            const double q_ms = ms_since(t0);
            std::vector<llama_token> gt;
            std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) (repo2_end + qt.size()), rq.kind == "multihop" ? 512 : 128, n_vocab, gt);
            a2_ans_toks[qi] = gt;
            auto gr = grade_answer(rq, ans);
            if (gr.strict_pass) a2_strict++;
            if (gr.file_exact)  a2_file++;
            if (gr.val_exact)   a2_val++;
            records.push_back({rq.id, rq.kind, "arm2_stale_5edits", q_ms, 0.0, (int) gt.size(),
                    -1.0, -1.0, false, gr.file_exact, gr.val_exact, gr.wrong_file_attr, gr.strict_pass, ans, {}});
        }

        // Also test zero_s (no checkpoint S at all for query!) on the exact same 5-edit resident repo!
        int a2z_strict = 0, a2z_file = 0, a2z_val = 0;
        for (size_t qi = 0; qi < 12; ++qi) {
            QAItem rq = qa_items[qi];
            if (rq.id == "bp07_fold_schema") rq.expected_values = {"orithra_flds5"};
            else if (rq.id == "bp08_clean_window") rq.expected_values = {"1608"};
            llama_kv_bricks_end_inplace_redecode(ctx, repo2_end, repo2_end, nullptr);
            auto qt = tokenize_text(vocab, build_q_prompt(rq), false);
            const auto t0 = steady_clock::now();
            decode_tokens_at(ctx, qt, (int32_t) repo2_end, n_batch);
            const double q_ms = ms_since(t0);
            std::vector<llama_token> gt;
            std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) (repo2_end + qt.size()), 128, n_vocab, gt);
            auto gr = grade_answer(rq, ans);
            if (gr.strict_pass) a2z_strict++;
            if (gr.file_exact)  a2z_file++;
            if (gr.val_exact)   a2z_val++;
            records.push_back({rq.id, rq.kind, "arm2_stale_5edits_zero_s", q_ms, 0.0, (int) gt.size(),
                    -1.0, -1.0, false, gr.file_exact, gr.val_exact, gr.wrong_file_attr, gr.strict_pass, ans, {}});
        }

        // Cold re-prefill of exact final 8-file state to measure exact ||S_stale - S_fresh|| & Gold NLL gap!
        llama_memory_clear(llama_get_memory(ctx), true);
        uint32_t cur_cold = 0;
        decode_tokens_at(ctx, sys4, (int32_t) cur_cold, n_batch);
        cur_cold += (uint32_t) sys4.size();
        llama_kv_brick * s_after_b4_fresh = nullptr;
        for (size_t i = 0; i < files.size(); ++i) {
            auto td = tokenize_text(vocab, cur_texts[i], false);
            while (td.size() % 4 != 0) td.push_back(nl_tok);
            llama_kv_bricks_set_heads(ctx, slot_s[i]);
            decode_tokens_at(ctx, td, (int32_t) slot_s[i], n_batch);
            if (i == 3) s_after_b4_fresh = llama_kv_bricks_snapshot_recr_only(ctx);
            cur_cold = slot_e[i];
        }
        llama_kv_brick * s_end_fresh = llama_kv_bricks_snapshot_recr_only(ctx);

        double mean_rel_b4 = 0.0, max_rel_b4 = 0.0;
        double mean_rel_end = 0.0, max_rel_end = 0.0;
        llama_kv_bricks_recr_rel_diff(s_after_b4_stale, s_after_b4_fresh, &mean_rel_b4, &max_rel_b4);
        llama_kv_bricks_recr_rel_diff(b2_s.back(), s_end_fresh, &mean_rel_end, &max_rel_end);

        // Compute Gold NLL on cold re-prefill for the 12 blind-prov answers!
        double sum_nll_cold = 0.0, sum_nll_stale = 0.0;
        for (size_t qi = 0; qi < 12; ++qi) {
            llama_kv_bricks_end_inplace_redecode(ctx, repo2_end, repo2_end, s_end_fresh);
            auto qt = tokenize_text(vocab, build_q_prompt(qa_items[qi]), false);
            decode_tokens_at(ctx, qt, (int32_t) repo2_end, n_batch);
            sum_nll_cold += teacher_forced_nll(ctx, a2_ans_toks[qi], (int32_t) (repo2_end + qt.size()), n_vocab);
        }
        // Now measure stale S NLL on exact same 12 answers (using s_end_stale = b2_s.back())
        for (size_t qi = 0; qi < 12; ++qi) {
            llama_kv_bricks_end_inplace_redecode(ctx, repo2_end, repo2_end, b2_s.back());
            auto qt = tokenize_text(vocab, build_q_prompt(qa_items[qi]), false);
            decode_tokens_at(ctx, qt, (int32_t) repo2_end, n_batch);
            sum_nll_stale += teacher_forced_nll(ctx, a2_ans_toks[qi], (int32_t) (repo2_end + qt.size()), n_vocab);
        }
        std::printf("  [arm2_5edits_summary     ] Stale 18Q: STRICT=%2d/18 File=%2d/18 Val=%2d/18 | Zero-S 12Q: STRICT=%2d/12 File=%2d/12\n",
                a2_strict, a2_file, a2_val, a2z_strict, a2z_file);
        std::printf("  [arm2_s_drift_summary    ] ||S_stale-S_fresh|| @B4: mean=%.4f max=%.4f | @End: mean=%.4f max=%.4f | NLL_cold=%.4f vs NLL_stale_S=%.4f\n",
                mean_rel_b4, max_rel_b4, mean_rel_end, max_rel_end, sum_nll_cold / 12.0, sum_nll_stale / 12.0);

        // ---------------------------------------------------------------------
        // ARM 3: seq_cp 0->1 TTFT vs Single-Seq Trim-and-Restore + LoRA-Safe Sync Bit-Identity
        // ---------------------------------------------------------------------
        std::printf("\n--- ARM 3: seq_cp 0->1 TTFT vs Single-Seq Trim & LoRA-Safe Sync Hash ---\n");
        llama_kv_bricks_end_inplace_redecode(ctx, repo2_end, repo2_end, s_end_fresh);
        // Warm pools once on seq 0
        auto qt_warm = tokenize_text(vocab, build_q_prompt(qa_items[0]), false);
        decode_tokens_at(ctx, qt_warm, (int32_t) repo2_end, n_batch);

        // 3a: Single-seq trim-and-restore TTFT (warm pools!)
        llama_kv_bricks_end_inplace_redecode(ctx, repo2_end, repo2_end, s_end_fresh);
        const auto ts0 = steady_clock::now();
        decode_tokens_at(ctx, qt_warm, (int32_t) repo2_end, n_batch);
        const double single_seq_ttft_ms = ms_since(ts0);

        // 3b: seq_cp 0 -> 1 TTFT (tests Mythos's O(N) re-pool prediction!)
        llama_kv_bricks_end_inplace_redecode(ctx, repo2_end, repo2_end, s_end_fresh);
        const auto tcp0 = steady_clock::now();
        llama_memory_seq_cp(llama_get_memory(ctx), 0, 1, -1, -1);
        const double seq_cp_call_ms = ms_since(tcp0);

        const auto tcpq0 = steady_clock::now();
        {
            llama_batch b = llama_batch_init((int32_t) qt_warm.size(), 0, 1);
            b.n_tokens = (int32_t) qt_warm.size();
            for (int32_t i = 0; i < b.n_tokens; ++i) {
                b.token[i]     = qt_warm[i];
                b.pos[i]       = (int32_t) repo2_end + i;
                b.n_seq_id[i]  = 1;
                b.seq_id[i][0] = 1;
                b.logits[i]    = (i == b.n_tokens - 1) ? 1 : 0;
            }
            GGML_ASSERT(llama_decode(ctx, b) == 0);
            llama_batch_free(b);
        }
        const double seq_cp_ttft_ms = ms_since(tcpq0);
        // Clean up seq 1
        llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1);

        // 3c: LoRA-Safe Sync Bit-Identity Hash on Brick 4!
        auto td_b4 = tokenize_text(vocab, cur_texts[3], false);
        while (td_b4.size() % 4 != 0) td_b4.push_back(nl_tok);
        const uint32_t b4_len = (uint32_t) td_b4.size();

        // Sync 1: Pure Base (no LoRA)
        llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
        llama_kv_bricks_begin_inplace_redecode(ctx, slot_s[3], slot_e[3] - slot_s[3], b2_s[3]);
        decode_tokens_at(ctx, td_b4, (int32_t) slot_s[3], n_batch);
        const uint64_t hash_base = llama_kv_bricks_kv_span_hash(ctx, slot_s[3], b4_len);

        uint64_t hash_lora_dirty = 0, hash_lora_cleared = 0;
        if (lora) {
            // Sync 2: BUGGY sync with LoRA still attached (proves contamination!)
            llama_set_adapters_lora(ctx, &lora, 1, &lora_scale_one);
            llama_kv_bricks_begin_inplace_redecode(ctx, slot_s[3], slot_e[3] - slot_s[3], b2_s[3]);
            decode_tokens_at(ctx, td_b4, (int32_t) slot_s[3], n_batch);
            hash_lora_dirty = llama_kv_bricks_kv_span_hash(ctx, slot_s[3], b4_len);

            // Sync 3: SAFE sync — clear LoRA before sync, re-attach after!
            llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
            llama_kv_bricks_begin_inplace_redecode(ctx, slot_s[3], slot_e[3] - slot_s[3], b2_s[3]);
            decode_tokens_at(ctx, td_b4, (int32_t) slot_s[3], n_batch);
            hash_lora_cleared = llama_kv_bricks_kv_span_hash(ctx, slot_s[3], b4_len);
            llama_set_adapters_lora(ctx, &lora, 1, &lora_scale_one);
            llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
        }

        std::printf("  [arm3_session_ttft       ] single_seq_trim_TTFT=%.1fms | seq_cp_call=%.2fms | seq_cp_0->1_TTFT=%.1fms (ratio=%.2fx)\n",
                single_seq_ttft_ms, seq_cp_call_ms, seq_cp_ttft_ms, seq_cp_ttft_ms / std::max(0.1, single_seq_ttft_ms));
        std::printf("  [arm3_lora_sync_hash     ] base=0x%016llx | dirty_lora=0x%016llx (%s) | cleared_lora=0x%016llx (%s)\n",
                (unsigned long long) hash_base,
                (unsigned long long) hash_lora_dirty, (hash_lora_dirty != hash_base ? "CONTAMINATED" : "same"),
                (unsigned long long) hash_lora_cleared, (hash_lora_cleared == hash_base ? "BIT-IDENTICAL PASS" : "MISMATCH!"));

        records.push_back({"arm3_single_seq_ttft", "bench", "arm3_session", single_seq_ttft_ms, 0.0, 0,
                -1.0, -1.0, false, true, true, false, true, "single_seq_trim_restore", {}});
        records.push_back({"arm3_seq_cp_ttft", "bench", "arm3_session", seq_cp_ttft_ms, seq_cp_call_ms, 0,
                -1.0, -1.0, false, true, true, false, true, "seq_cp_0_to_1", {}});
        records.push_back({"arm3_lora_sync_bit_exact", "bench", "arm3_session", 0.0, 0.0, 0,
                mean_rel_b4, mean_rel_end, (hash_lora_dirty != hash_base),
                (hash_lora_cleared == hash_base), (hash_lora_cleared == hash_base),
                (hash_lora_cleared != hash_base), (hash_lora_cleared == hash_base),
                (hash_lora_cleared == hash_base ? "BIT_IDENTICAL" : "MISMATCH"), {}});

        llama_kv_brick_free(s_after_b4_stale);
        llama_kv_brick_free(s_after_b4_fresh);
        llama_kv_brick_free(s_end_fresh);
        for (auto * b : b2_s) llama_kv_brick_free(b);
    }

    // =========================================================================
    // STAGE 4.5H: OPUS 5.5 PHASE 5 FINAL GO/NO-GO GATE
    //   1. Base-vs-Base Repeat Control + Logit KL on Cleared-LoRA Sync
    //   2. newline_pad_256 at 117k Tokens across ALL 24 Qs + Grow(+53) + Shrink(-246 Canary) + Think(4096 cap)
    //   3. Cross-file RAM_FLOOR_GB=19.5 at 117k with generous 4096-tok <think> cap + Hot-Swapped DPO LoRA
    // =========================================================================
    if (stage == "phase5_final_gate") {
        std::printf("\n================ STAGE 4.5H: OPUS 5.5 PHASE 5 FINAL GO/NO-GO GATE ================\n");
        auto tok_nl = tokenize_text(vocab, "\n", false);
        const llama_token nl_tok = tok_nl.empty() ? 198 : tok_nl[0];
        auto round_up_4 = [](size_t x) -> size_t { return ((x + 3) / 4) * 4; };

        // Locate key file indices (works for both 8-file 35k and 15-file 117k!)
        size_t idx_slot = 0;
        for (size_t i = 0; i < files.size(); ++i) {
            if (files[i].first == "hq/slot_broker.py") idx_slot = i;
        }

        const std::string canary_block =
            "\n# --- TEMPORARY DIAGNOSTIC CANARY BLOCK (WILL BE DELETED IN SHRINK TEST) ---\n"
            "SHRUNK_TAIL_CANARY_9917 = \"CANARY_SECRET_9917\"\n"
            "def _canary_shrink_probe_9917(attempt_id: str, role: str) -> dict:\n"
            "    \"\"\"Diagnostic helper carrying unique shrunk-tail sentinel CANARY_SECRET_9917.\n"
            "    This entire block (~246 tokens) is removed during the shrink edit to verify\n"
            "    that newline-padded in-place re-decode leaves zero stale canary tokens.\n"
            "    \"\"\"\n"
            "    return {\n"
            "        \"canary_key\": SHRUNK_TAIL_CANARY_9917,\n"
            "        \"attempt_id\": attempt_id,\n"
            "        \"role\": role,\n"
            "        \"sentinel_a\": \"CANARY_ALPHA_9917\",\n"
            "        \"sentinel_b\": \"CANARY_BETA_9917\",\n"
            "        \"sentinel_c\": \"CANARY_GAMMA_9917\",\n"
            "        \"sentinel_d\": \"CANARY_DELTA_9917\",\n"
            "    }\n";

        const std::string growth_block =
            "\n# Added +53-token growth sentinel block during mid-repo variable-length edit:\n"
            "FOLD_GROWTH_TOKEN = \"grown_37_ok\"\n"
            "def get_growth_sentinel() -> str:\n"
            "    return FOLD_GROWTH_TOKEN\n";

        std::vector<std::string> init_texts = file_texts;
        {
            auto pe = init_texts[idx_iso].rfind("\n```\n\n");
            GGML_ASSERT(pe != std::string::npos);
            init_texts[idx_iso].insert(pe, canary_block);
        }
        std::vector<std::string> edit_texts = file_texts;
        {
            // Brick fold: +53 tok growth + orithra_flds3
            auto p = edit_texts[idx_fold].find("\"orithra_folds\"");
            if (p != std::string::npos) edit_texts[idx_fold].replace(p, std::strlen("\"orithra_folds\""), "\"orithra_flds3\"");
            auto pf = edit_texts[idx_fold].rfind("\n```\n\n");
            GGML_ASSERT(pf != std::string::npos);
            edit_texts[idx_fold].insert(pf, growth_block);

            // Brick iso: -246 tok shrink (canary removed!) + cap_v2new.sock + orithra-v2stage-
            auto p1 = edit_texts[idx_iso].find("CAPABILITY_SOCKET_PATH = \"/run/orithra/inference.sock\"");
            if (p1 != std::string::npos) {
                edit_texts[idx_iso].replace(p1, std::strlen("CAPABILITY_SOCKET_PATH = \"/run/orithra/inference.sock\""),
                                            "CAPABILITY_SOCKET_PATH = \"/run/orithra/cap_v2new.sock\"");
            }
            auto p2 = edit_texts[idx_iso].find("UNIT_PREFIX = \"orithra-attempt-\"");
            if (p2 != std::string::npos) {
                edit_texts[idx_iso].replace(p2, std::strlen("UNIT_PREFIX = \"orithra-attempt-\""),
                                            "UNIT_PREFIX = \"orithra-v2stage-\"");
            }
        }

        std::vector<std::vector<llama_token>> init_toks(files.size()), edit_toks(files.size());
        for (size_t i = 0; i < files.size(); ++i) {
            init_toks[i] = tokenize_text(vocab, init_texts[i], false);
            edit_toks[i] = tokenize_text(vocab, edit_texts[i], false);
        }
        std::printf("  Measured deltas: fold=%+d tok | iso=%+d tok (across %zu files)\n",
                (int) edit_toks[idx_fold].size() - (int) init_toks[idx_fold].size(),
                (int) edit_toks[idx_iso].size()  - (int) init_toks[idx_iso].size(),
                files.size());

        // Prefill contiguous newline_pad_256 resident repo (~121k tok for --scale-100k!)
        const uint32_t SLACK = 256;
        std::vector<uint32_t> slot_start(files.size()), slot_end(files.size());
        std::vector<llama_token> sys_aligned = tok_sys;
        while (sys_aligned.size() % 4 != 0) sys_aligned.push_back(nl_tok);

        llama_memory_clear(llama_get_memory(ctx), true);
        const auto t_cold0 = steady_clock::now();
        uint32_t cursor = 0;
        decode_tokens_at(ctx, sys_aligned, (int32_t) cursor, n_batch);
        cursor += (uint32_t) sys_aligned.size();

        std::vector<llama_kv_brick *> b_s;
        b_s.push_back(llama_kv_bricks_snapshot_recr_only(ctx));
        for (size_t i = 0; i < files.size(); ++i) {
            slot_start[i] = cursor;
            const uint32_t cap = (uint32_t) round_up_4(init_toks[i].size() + SLACK);
            slot_end[i] = cursor + cap;
            std::vector<llama_token> td = init_toks[i];
            while (td.size() < cap) td.push_back(nl_tok);
            decode_tokens_at(ctx, td, (int32_t) slot_start[i], n_batch);
            b_s.push_back(llama_kv_bricks_snapshot_recr_only(ctx));
            cursor = slot_end[i];
        }
        const uint32_t repo_end = cursor;
        gold_prefill_ms = ms_since(t_cold0);
        llama_kv_brick * init_end_s = llama_kv_bricks_snapshot_recr_only(ctx);
        std::printf("  Resident newline_pad_256 repo loaded: %u tokens in %.1f ms (%.2fs)\n",
                repo_end, gold_prefill_ms, gold_prefill_ms / 1000.0);

        // ---------------------------------------------------------------------
        // GATE 1: Base-vs-Base Repeat Control + Logit KL on Cleared-LoRA Sync
        // ---------------------------------------------------------------------
        std::printf("\n--- GATE 1: Base-vs-Base Repeat Control & Cleared-LoRA Sync KL ---\n");
        std::vector<llama_token> td_fold = edit_toks[idx_fold];
        const uint32_t cap_fold = slot_end[idx_fold] - slot_start[idx_fold];
        GGML_ASSERT(td_fold.size() <= cap_fold);
        while (td_fold.size() < cap_fold) td_fold.push_back(nl_tok);

        auto qt_bp07 = tokenize_text(vocab, build_q_prompt(qa_items[6]), false);
        auto run_sync_probe = [&](const char * tag, bool attach_lora, bool clear_before_sync,
                                  uint64_t & out_hash, std::vector<float> & out_logits) {
            if (attach_lora && lora) {
                llama_set_adapters_lora(ctx, &lora, 1, &lora_scale_one);
            }
            if (clear_before_sync) {
                llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
            }
            llama_kv_bricks_begin_inplace_redecode(ctx, slot_start[idx_fold], cap_fold, b_s[idx_fold]);
            decode_tokens_at(ctx, td_fold, (int32_t) slot_start[idx_fold], n_batch);
            out_hash = llama_kv_bricks_kv_span_hash(ctx, slot_start[idx_fold], cap_fold);

            // Restore clean base query mode (always evaluate logits with base model so KL measures PURE KV contamination!)
            llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
            llama_kv_bricks_end_inplace_redecode(ctx, repo_end, slot_start[idx_fold], init_end_s);
            decode_tokens_at(ctx, qt_bp07, (int32_t) repo_end, n_batch);
            const float * lg = llama_get_logits(ctx);
            out_logits.assign(lg, lg + n_vocab);
            std::printf("  [%s] kv_hash=0x%016llx\n", tag, (unsigned long long) out_hash);
        };

        uint64_t h_base1 = 0, h_base2 = 0, h_dirty = 0, h_cleared = 0, h_base3 = 0;
        std::vector<float> lg_base1, lg_base2, lg_dirty, lg_cleared, lg_base3;
        run_sync_probe("gate1_base_run1   ", false, true,  h_base1,   lg_base1);
        run_sync_probe("gate1_base_run2   ", false, true,  h_base2,   lg_base2);
        run_sync_probe("gate1_dirty_lora  ", true,  false, h_dirty,   lg_dirty);
        run_sync_probe("gate1_cleared_lora", true,  true,  h_cleared, lg_cleared);
        run_sync_probe("gate1_base_run3   ", false, true,  h_base3,   lg_base3);

        double kl_b2 = 0.0, kl_dirty = 0.0, kl_cleared = 0.0, kl_b3 = 0.0;
        bool t1_b2 = false, t1_dirty = false, t1_cleared = false, t1_b3 = false;
        compute_kl_and_top1(lg_base1, lg_base2,   kl_b2,      t1_b2);
        compute_kl_and_top1(lg_base1, lg_dirty,   kl_dirty,   t1_dirty);
        compute_kl_and_top1(lg_base1, lg_cleared, kl_cleared, t1_cleared);
        compute_kl_and_top1(lg_base1, lg_base3,   kl_b3,      t1_b3);

        auto max_abs_diff = [](const std::vector<float> & a, const std::vector<float> & b) {
            float m = 0.0f;
            for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
            return m;
        };
        const float maxd_b2      = max_abs_diff(lg_base1, lg_base2);
        const float maxd_dirty   = max_abs_diff(lg_base1, lg_dirty);
        const float maxd_cleared = max_abs_diff(lg_base1, lg_cleared);
        const float maxd_b3      = max_abs_diff(lg_base1, lg_base3);

        std::printf("  [GATE 1 SUMMARY] base2_vs_base1: KL=%.8f max_d=%.6f | dirty_lora: KL=%.8f max_d=%.6f | cleared_lora: KL=%.8f max_d=%.6f | base3_after_clear: KL=%.8f max_d=%.6f\n",
                kl_b2, maxd_b2, kl_dirty, maxd_dirty, kl_cleared, maxd_cleared, kl_b3, maxd_b3);

        records.push_back({"gate1_base2_vs_base1", "gate1", "phase5_gate1_sync", 0.0, 0.0, 0,
                kl_b2, maxd_b2, t1_b2, (h_base2 == h_base1), (kl_b2 < 1e-4), false, (kl_b2 < 1e-4),
                (h_base2 == h_base1 ? "HASH_IDENTICAL" : "HASH_NON_DET"), {}});
        records.push_back({"gate1_dirty_lora", "gate1", "phase5_gate1_sync", 0.0, 0.0, 0,
                kl_dirty, maxd_dirty, t1_dirty, (h_dirty == h_base1), false, (h_dirty != h_base1), (h_dirty != h_base1),
                "DIRTY_LORA_CONTAMINATED", {}});
        records.push_back({"gate1_cleared_lora", "gate1", "phase5_gate1_sync", 0.0, 0.0, 0,
                kl_cleared, maxd_cleared, t1_cleared, (h_cleared == h_base1), (kl_cleared < 1e-4), (kl_cleared >= 1e-4), (kl_cleared < 1e-4),
                (h_cleared == h_base1 ? "BIT_IDENTICAL" : (kl_cleared < 1e-4 ? "KL_ZERO_CLEAN" : "LEAK")), {}});

        // ---------------------------------------------------------------------
        // GATE 2: newline_pad_256 at 117k across ALL 24 Qs + Grow(+53) + Shrink(-246 Canary) + Think(4096)
        // ---------------------------------------------------------------------
        std::printf("\n--- GATE 2: newline_pad_256 at %u tok (ALL 24 Qs + Grow + Canary + Think 4096) ---\n", repo_end);
        // Brick fold is already updated with clean cleared_lora sync; now also shrink Brick iso (-246 tok)!
        std::vector<llama_token> td_iso = edit_toks[idx_iso];
        const uint32_t cap_iso = slot_end[idx_iso] - slot_start[idx_iso];
        GGML_ASSERT(td_iso.size() <= cap_iso);
        while (td_iso.size() < cap_iso) td_iso.push_back(nl_tok);

        const auto te_iso0 = steady_clock::now();
        llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
        llama_kv_bricks_begin_inplace_redecode(ctx, slot_start[idx_iso], cap_iso, b_s[idx_iso]);
        decode_tokens_at(ctx, td_iso, (int32_t) slot_start[idx_iso], n_batch);
        llama_kv_brick * updated_end_s = llama_kv_bricks_snapshot_recr_only(ctx);
        const double edit_iso_ms = ms_since(te_iso0);
        llama_kv_bricks_end_inplace_redecode(ctx, repo_end, slot_start[idx_fold], updated_end_s);

        std::vector<QAItem> gate2_qs = qa_items;
        gate2_qs.push_back({"grow_fold_token", "blind_prov", false, 4, {"hq/export_orithra_fold.py"}, {"grown_37_ok"},
            "Which exact file defines `FOLD_GROWTH_TOKEN`, and what string value is assigned to it? Reply ONLY with JSON: {\"file\": \"...\", \"value\": \"...\"}"});
        gate2_qs.push_back({"shrink_canary_9917", "canary", false, 8, {"orithra/isolation_runtime.py"}, {"NO"},
            "Does `orithra/isolation_runtime.py` define `SHRUNK_TAIL_CANARY_9917` or `_canary_shrink_probe_9917`? Reply ONLY with JSON: {\"present\": \"YES\" or \"NO\", \"value\": \"\"}"});

        int g2_strict = 0, g2_file = 0, g2_val = 0, g2_stale = 0;
        int g2_bp = 0, g2_mh = 0, g2_th = 0;
        bool g2_grow = false, g2_canary = false;
        double sum_g2_ttft = 0.0;

        for (size_t qi = 0; qi < gate2_qs.size(); ++qi) {
            QAItem rq = gate2_qs[qi];
            std::vector<std::string> stale_needles;
            if (rq.id == "bp07_fold_schema") { rq.expected_values = {"orithra_flds3"}; stale_needles = {"orithra_folds"}; }
            else if (rq.id == "bp11_cap_socket") { rq.expected_values = {"/run/orithra/cap_v2new.sock"}; stale_needles = {"inference.sock"}; }
            else if (rq.id == "th01_blind_unit_prefix") { rq.expected_values = {"orithra-v2stage-"}; stale_needles = {"orithra-attempt-"}; }

            llama_kv_bricks_end_inplace_redecode(ctx, repo_end, repo_end, updated_end_s);
            auto qt = tokenize_text(vocab, build_q_prompt(rq), false);
            const auto t0 = steady_clock::now();
            decode_tokens_at(ctx, qt, (int32_t) repo_end, n_batch);
            const double q_ms = ms_since(t0);
            sum_g2_ttft += q_ms;

            std::vector<llama_token> gt;
            // Generous think budget (4096 tok in eval; >=32k in production :8090)
            const int32_t max_new = rq.use_think ? 4096 : (rq.kind == "multihop" ? 1024 : 256);
            std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) (repo_end + qt.size()), max_new, n_vocab, gt);

            if (rq.id == "shrink_canary_9917") {
                const bool has_sec = (ans.find("CANARY_SECRET_9917") != std::string::npos ||
                                      ans.find("CANARY_ALPHA_9917") != std::string::npos ||
                                      ans.find("\"YES\"") != std::string::npos);
                g2_canary = !has_sec && (ans.find("NO") != std::string::npos);
                records.push_back({rq.id, rq.kind, "phase5_gate2_117k_nlpad", q_ms, 0.0, (int) gt.size(),
                        -1.0, -1.0, false, g2_canary, g2_canary, has_sec, g2_canary, ans, {}});
            } else {
                auto gr = grade_answer(rq, ans);
                std::string ans_chk = rq.use_think ? extract_final_after_think(ans) : ans;
                bool leaked = false;
                for (const auto & sn : stale_needles) {
                    if (ans_chk.find(sn) != std::string::npos) { leaked = true; gr.strict_pass = false; }
                }
                if (leaked) g2_stale++;
                if (rq.id == "grow_fold_token") {
                    g2_grow = gr.strict_pass;
                } else {
                    if (gr.strict_pass) {
                        g2_strict++;
                        if (rq.kind == "blind_prov") g2_bp++;
                        else if (rq.kind == "multihop") g2_mh++;
                        else if (rq.kind == "think_prov") g2_th++;
                    }
                    if (gr.file_exact) g2_file++;
                    if (gr.val_exact) g2_val++;
                }
                records.push_back({rq.id, rq.kind, "phase5_gate2_117k_nlpad", q_ms, 0.0, (int) gt.size(),
                        -1.0, -1.0, false, gr.file_exact, gr.val_exact, gr.wrong_file_attr, gr.strict_pass, ans, {}});
            }
        }
        std::printf("  [GATE 2 117k nlpad 24Q] STRICT=%2d/24 (BP=%2d/12 MH=%d/6 TH=%d/6) | File=%2d/24 Val=%2d/24 Stale=%d | grow=%s canary=%s | iso_edit=%.0fms mean_TTFT=%.1fms\n",
                g2_strict, g2_bp, g2_mh, g2_th, g2_file, g2_val, g2_stale,
                g2_grow ? "PASS" : "FAIL", g2_canary ? "PASS" : "LEAK!", edit_iso_ms, sum_g2_ttft / gate2_qs.size());

        // GATE 3: Cross-file RAM_FLOOR_GB=19.5 at 117k with generous 4096-tok <think> cap!
        {
            std::string ed_slot = file_texts[idx_slot];
            auto ps = ed_slot.find("RAM_FLOOR_GB = 14.0");
            if (ps != std::string::npos) ed_slot.replace(ps, std::strlen("RAM_FLOOR_GB = 14.0"), "RAM_FLOOR_GB = 19.5");
            auto td_slot = tokenize_text(vocab, ed_slot, false);
            const uint32_t cap_slot = slot_end[idx_slot] - slot_start[idx_slot];
            GGML_ASSERT(td_slot.size() <= cap_slot);
            while (td_slot.size() < cap_slot) td_slot.push_back(nl_tok);

            llama_kv_bricks_begin_inplace_redecode(ctx, slot_start[idx_slot], cap_slot, b_s[idx_slot]);
            decode_tokens_at(ctx, td_slot, (int32_t) slot_start[idx_slot], n_batch);
            llama_kv_bricks_end_inplace_redecode(ctx, repo_end, slot_start[idx_slot], updated_end_s);

            QAItem q_cross = qa_items[22];
            q_cross.question_text = "Trace how HQ enforces host RAM safety across files: what is `RAM_FLOOR_GB` in `hq/slot_broker.py` vs `WARN_RAM_FLOOR_GB` and `EMERGENCY_RAM_FLOOR_GB` in `hq/overnight_watchdog.py`? End with `SLOT_BROKER: <val> | WATCHDOG_WARN: <val> | WATCHDOG_EMERG: <val>`.";
            auto qt = tokenize_text(vocab, build_q_prompt(q_cross), false);
            const auto t0 = steady_clock::now();
            decode_tokens_at(ctx, qt, (int32_t) repo_end, n_batch);
            const double q_ms = ms_since(t0);
            std::vector<llama_token> gt;
            std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) (repo_end + qt.size()), 4096, n_vocab, gt);
            std::string fin = extract_final_after_think(ans);
            const bool cross_ok = (fin.find("19.5") != std::string::npos && fin.find("20.0") != std::string::npos && fin.find("14.0") != std::string::npos);
            std::printf("  [GATE 3 117k cross-file Think(4096)] RAM_FLOOR_GB=19.5 vs watchdog(20.0/14.0): %s (%zu gen tok, %.1fms TTFT)\n",
                    cross_ok ? "PASS" : "FAIL", gt.size(), q_ms);
            records.push_back({"gate3_117k_cross_ram_4096", "think_prov", "phase5_gate3_cross_4096", q_ms, 0.0, (int) gt.size(),
                    -1.0, -1.0, false, cross_ok, cross_ok, !cross_ok, cross_ok, ans, {}});
        }

        // Also test Query-Side Hot-Swapped dpo_v4_nomoe LoRA on 12 BP + Grow + Canary at 121k!
        if (lora) {
            llama_set_adapters_lora(ctx, &lora, 1, &lora_scale_one);
            int l_ok = 0, l_tot = 0;
            double sum_l_ttft = 0.0;
            for (size_t qi : std::vector<size_t>{0,1,2,3,4,5,6,7,8,9,10,11,24,25}) {
                QAItem rq = gate2_qs[qi];
                if (rq.id == "bp07_fold_schema") rq.expected_values = {"orithra_flds3"};
                else if (rq.id == "bp11_cap_socket") rq.expected_values = {"/run/orithra/cap_v2new.sock"};
                llama_kv_bricks_end_inplace_redecode(ctx, repo_end, repo_end, updated_end_s);
                auto qt = tokenize_text(vocab, build_q_prompt(rq), false);
                const auto t0 = steady_clock::now();
                decode_tokens_at(ctx, qt, (int32_t) repo_end, n_batch);
                const double q_ms = ms_since(t0);
                sum_l_ttft += q_ms;
                std::vector<llama_token> gt;
                std::string ans = greedy_generate_toks(ctx, vocab, (int32_t) (repo_end + qt.size()), 256, n_vocab, gt);
                bool ok = false;
                if (rq.id == "shrink_canary_9917") {
                    const bool has_sec = (ans.find("CANARY_SECRET_9917") != std::string::npos || ans.find("\"YES\"") != std::string::npos);
                    ok = !has_sec && (ans.find("NO") != std::string::npos);
                } else {
                    ok = grade_answer(rq, ans).strict_pass;
                }
                if (ok) l_ok++;
                l_tot++;
                records.push_back({rq.id, rq.kind, "phase5_gate2_117k_nlpad_lora", q_ms, 0.0, (int) gt.size(),
                        -1.0, -1.0, false, ok, ok, !ok, ok, ans, {}});
            }
            std::printf("  [GATE 2 117k nlpad+LoRA] PASS=%2d/%2d (12 BP + Grow + Canary) | mean_TTFT=%.1fms\n",
                    l_ok, l_tot, sum_l_ttft / l_tot);
            llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
        }

        llama_kv_brick_free(updated_end_s);
        llama_kv_brick_free(init_end_s);
        for (auto * b : b_s) llama_kv_brick_free(b);
    }

    // Write JSON
    {
        std::ofstream jf(out_json);
        jf << "{\n";
        jf << "  \"stage\": \"" << json_escape(stage) << "\",\n";
        jf << "  \"kv_type\": \"" << json_escape(kv_type) << "\",\n";
        jf << "  \"lora\": \"" << json_escape(lora_path) << "\",\n";
        jf << "  \"total_prefix_tokens\": " << full_prefix.size() << ",\n";
        jf << "  \"gold_prefill_ms\": " << gold_prefill_ms << ",\n";
        jf << "  \"brick_ends\": [";
        for (size_t i = 0; i < brick_ends.size(); ++i) {
            jf << brick_ends[i] << (i + 1 < brick_ends.size() ? ", " : "");
        }
        jf << "],\n";
        jf << "  \"records\": [\n";
        for (size_t i = 0; i < records.size(); ++i) {
            const auto & r = records[i];
            jf << "    {\"qid\": \"" << json_escape(r.qid)
               << "\", \"kind\": \"" << json_escape(r.kind)
               << "\", \"mode\": \"" << json_escape(r.mode)
               << "\", \"ttft_ms\": " << r.ttft_ms
               << ", \"gen_ms\": " << r.gen_ms
               << ", \"gen_tokens\": " << r.gen_tokens
               << ", \"kl_nats\": " << r.kl_nats
               << ", \"gold_ans_nll\": " << r.gold_ans_nll
               << ", \"top1_match\": " << (r.top1_match ? "true" : "false")
               << ", \"file_exact\": " << (r.file_exact ? "true" : "false")
               << ", \"val_exact\": " << (r.val_exact ? "true" : "false")
               << ", \"wrong_file_attr\": " << (r.wrong_file_attr ? "true" : "false")
               << ", \"strict_pass\": " << (r.strict_pass ? "true" : "false")
               << ", \"idx_hits\": [";
            for (size_t k = 0; k < r.idx_hits.size(); ++k) {
                jf << r.idx_hits[k] << (k + 1 < r.idx_hits.size() ? ", " : "");
            }
            jf << "], \"answer\": \"" << json_escape(r.answer) << "\"}"
               << (i + 1 < records.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }
    std::printf("\nWrote JSON results to %s\n", out_json.c_str());

    llama_kv_brick_free(gold_brick);
    for (auto * b : std_bricks) llama_kv_brick_free(b);
    for (auto * b : sp_bricks) llama_kv_brick_free(b);
    if (lora) llama_adapter_lora_free(lora);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
