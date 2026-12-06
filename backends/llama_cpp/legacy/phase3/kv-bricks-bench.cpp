#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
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

static void compute_kl_and_top1(
        const std::vector<float> & gold_logits,
        const std::vector<float> & cand_logits,
        double & out_kl,
        bool   & out_top1_match,
        int32_t & out_gold_top1,
        int32_t & out_cand_top1) {
    const size_t V = gold_logits.size();
    float mg = -1e30f, mc = -1e30f;
    out_gold_top1 = 0;
    out_cand_top1 = 0;
    for (size_t i = 0; i < V; ++i) {
        if (gold_logits[i] > mg) { mg = gold_logits[i]; out_gold_top1 = (int32_t) i; }
        if (cand_logits[i] > mc) { mc = cand_logits[i]; out_cand_top1 = (int32_t) i; }
    }
    out_top1_match = (out_gold_top1 == out_cand_top1);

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

static std::string greedy_generate(
        llama_context * ctx,
        const llama_vocab * vocab,
        int32_t start_pos,
        int32_t max_new_tokens,
        int32_t n_vocab) {
    std::vector<llama_token> gen;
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
        gen.push_back(best);
        std::string cur = detokenize_tokens(vocab, gen);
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
    return detokenize_tokens(vocab, gen);
}

static bool contains_all(const std::string & hay, const std::vector<std::string> & needles) {
    for (const auto & n : needles) {
        if (hay.find(n) == std::string::npos) return false;
    }
    return true;
}

static bool contains_any(const std::string & hay, const std::vector<std::string> & needles) {
    for (const auto & n : needles) {
        if (hay.find(n) != std::string::npos) return true;
    }
    return false;
}

static double rel_l2_diff(const std::vector<float> & ref, const std::vector<float> & cand) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = (double) cand[i] - (double) ref[i];
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
    }
    return std::sqrt(num) / std::max(1e-12, std::sqrt(den));
}

struct QAItem {
    std::string id;
    std::string prompt;
    std::vector<std::string> must_contain;
    std::vector<std::string> must_not_contain;
};

} // namespace

int main(int argc, char ** argv) {
    std::string model_path = "/mnt/weights/ai/unsloth/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q6_K_XL.gguf";
    std::string out_json   = "/mnt/work/AI/hq/labs/kv_bricks/phase3_qwen4_cpp_results.json";
    std::string store_dir  = "/mnt/weights/ai/kv_bricks/store";
    int32_t n_ctx          = 32768;
    int32_t n_batch        = 2048;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "-o" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--store" && i + 1 < argc) store_dir = argv[++i];
        else if (a == "-c" && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
    }

    std::printf("=== Qwen4-35B-A3B Real C++/CUDA Composable KV + DeltaNet Bricks Benchmark ===\n");
    std::printf("Model: %s\n", model_path.c_str());

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;

    const auto t_load0 = steady_clock::now();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model\n");
        return 1;
    }
    const double model_load_ms = ms_since(t_load0);
    std::printf("Model loaded in %.1f ms\n", model_load_ms);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_ctx;
    cparams.n_batch         = n_batch;
    cparams.n_ubatch        = 512;
    cparams.n_seq_max       = 1;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k          = GGML_TYPE_F16;
    cparams.type_v          = GGML_TYPE_F16;
    cparams.n_threads       = 16;
    cparams.n_threads_batch = 16;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: failed to create context\n");
        return 1;
    }

    // Load 4 real HQ Python files
    const std::vector<std::pair<std::string, std::string>> files = {
        {"slot_broker.py",        "/mnt/work/AI/hq/scripts/slot_broker.py"},
        {"overnight_watchdog.py", "/mnt/work/AI/hq/scripts/overnight_watchdog.py"},
        {"overnight_runner.py",   "/mnt/work/AI/hq/scripts/overnight_runner.py"},
        {"overnight_status.py",   "/mnt/work/AI/hq/scripts/overnight_status.py"},
    };

    const std::string sys_text =
        "<|im_start|>system\n"
        "You are an exact codebase reference verifier. Answer every question directly using the exact literal values from the provided Python files, with no extra commentary.<|im_end|>\n"
        "<|im_start|>user\n"
        "Here are the Blackforge HQ orchestration scripts:\n\n";

    std::vector<std::string> file_texts;
    for (const auto & kv : files) {
        std::string body = read_file_text(kv.second);
        file_texts.push_back("### FILE: " + kv.first + "\n```python\n" + body + "\n```\n\n");
    }

    // Tokenize: B_sys includes BOS/special, file bricks are BOS-stripped!
    auto tok_sys = tokenize_text(vocab, sys_text, true);
    std::vector<std::vector<llama_token>> tok_files;
    uint32_t total_file_toks = 0;
    for (size_t i = 0; i < files.size(); ++i) {
        auto t = tokenize_text(vocab, file_texts[i], false);
        total_file_toks += (uint32_t) t.size();
        std::printf("  File[%zu] %-22s: %zu tokens\n", i, files[i].first.c_str(), t.size());
        tok_files.push_back(std::move(t));
    }
    std::printf("  System prefix                  : %zu tokens\n", tok_sys.size());
    std::printf("  Total codebase prefix          : %u tokens\n", (uint32_t) (tok_sys.size() + total_file_toks));

    // =========================================================================
    // STEP 1: Extract standalone bricks (with exact affine A_C) + NVMe save/load
    // =========================================================================
    std::printf("\n--- Step 1: Extracting Standalone Bricks (QSA KV + Indexer + Exact Affine DeltaNet A_C, B_C) ---\n");
    llama_kv_brick_extract_stats sys_stats{};
    llama_kv_brick * b_sys = llama_kv_brick_extract(ctx, tok_sys.data(), (int32_t) tok_sys.size(), true, &sys_stats);
    if (!b_sys) { std::fprintf(stderr, "ERROR: extract b_sys failed\n"); return 1; }

    std::vector<llama_kv_brick *> bricks;
    std::vector<llama_kv_brick *> bricks_disk;
    std::vector<llama_kv_brick_extract_stats> ex_stats(files.size());
    std::vector<uint64_t> disk_bytes(files.size(), 0);
    std::vector<double> disk_load_ms(files.size(), 0.0);

    for (size_t i = 0; i < files.size(); ++i) {
        auto * br = llama_kv_brick_extract(ctx, tok_files[i].data(), (int32_t) tok_files[i].size(), true, &ex_stats[i]);
        if (!br) { std::fprintf(stderr, "ERROR: extract file %zu failed\n", i); return 1; }
        bricks.push_back(br);

        std::string bpath = store_dir + "/brick_" + std::to_string(i) + ".kvb";
        if (!llama_kv_brick_save(br, bpath.c_str(), /*bf16_affine_a=*/true, &disk_bytes[i])) {
            std::fprintf(stderr, "ERROR: save %s failed\n", bpath.c_str());
            return 1;
        }
        auto * br_disk = llama_kv_brick_load(bpath.c_str(), &disk_load_ms[i]);
        if (!br_disk) {
            std::fprintf(stderr, "ERROR: load %s failed\n", bpath.c_str());
            return 1;
        }
        bricks_disk.push_back(br_disk);

        std::printf("  Brick[%zu] %-22s: %4u tok | decode=%6.1fms affineA=%6.1fms snap=%4.1fms | KV=%.2fMB Idx=%.2fMB B=%.1fMB A_f32=%.1fMB | Disk(BF16-A)=%.2fMB load=%.1fms\n",
                i, files[i].first.c_str(), ex_stats[i].n_tokens,
                ex_stats[i].decode_ms, ex_stats[i].affine_a_ms, ex_stats[i].snapshot_ms,
                ex_stats[i].kv_bytes / 1048576.0, ex_stats[i].idx_bytes / 1048576.0,
                ex_stats[i].recr_b_bytes / 1048576.0, ex_stats[i].recr_a_bytes / 1048576.0,
                disk_bytes[i] / 1048576.0, disk_load_ms[i]);
    }

    // =========================================================================
    // STEP 2: Layer-0 Mathematical Verification (Gold Contiguous vs Composed)
    // =========================================================================
    std::printf("\n--- Step 2: Layer-0 Exact Affine DeltaNet Verification (Real Qwen4-35B) ---\n");
    std::vector<llama_token> full_prefix = tok_sys;
    for (const auto & tf : tok_files) full_prefix.insert(full_prefix.end(), tf.begin(), tf.end());

    llama_memory_clear(llama_get_memory(ctx), true);
    const auto t_gold_pref0 = steady_clock::now();
    if (!decode_tokens_at(ctx, full_prefix, 0, n_batch)) {
        std::fprintf(stderr, "ERROR: gold full prefix decode failed\n");
        return 1;
    }
    const double gold_prefix_ms = ms_since(t_gold_pref0);

    size_t s_floats = 0;
    llama_kv_bricks_get_recr_state(ctx, 0, nullptr, &s_floats);
    std::vector<float> s_gold_l0(s_floats), s_gold_l14(s_floats), s_gold_l29(s_floats);
    llama_kv_bricks_get_recr_state(ctx, 0,  s_gold_l0.data(),  nullptr);
    llama_kv_bricks_get_recr_state(ctx, 14, s_gold_l14.data(), nullptr);
    llama_kv_bricks_get_recr_state(ctx, 29, s_gold_l29.data(), nullptr);

    std::printf("  Gold Full Prefix (%zu tok): %.1f ms (%.0f tok/s)\n",
            full_prefix.size(), gold_prefix_ms, full_prefix.size() * 1000.0 / gold_prefix_ms);

    const std::vector<const llama_kv_brick *> order_orig = { b_sys, bricks[0], bricks[1], bricks[2], bricks[3] };
    const std::vector<const llama_kv_brick *> order_disk = { b_sys, bricks_disk[0], bricks_disk[1], bricks_disk[2], bricks_disk[3] };
    const std::vector<const llama_kv_brick *> order_shuf = { b_sys, bricks[3], bricks[1], bricks[0], bricks[2] };

    struct ModeSpec {
        std::string name;
        llama_kv_brick_compose_mode mode;
        bool from_disk;
    };
    const std::vector<ModeSpec> modes = {
        {"affine_exact",      LLAMA_KV_BRICK_MODE_AFFINE_EXACT,  false},
        {"affine_exact_bf16", LLAMA_KV_BRICK_MODE_AFFINE_EXACT,  true},
        {"naive_last",        LLAMA_KV_BRICK_MODE_NAIVE_LAST,    false},
        {"naive_add",         LLAMA_KV_BRICK_MODE_NAIVE_ADD,     false},
        {"naive_zero",        LLAMA_KV_BRICK_MODE_NAIVE_ZERO,    false},
        {"no_rope_shift",     LLAMA_KV_BRICK_MODE_NO_ROPE_SHIFT, false},
    };

    struct StateCheck {
        std::string mode;
        double l0_rel_err;
        double l14_rel_err;
        double l29_rel_err;
        llama_kv_brick_compose_stats stats;
    };
    std::vector<StateCheck> state_checks;

    for (const auto & ms : modes) {
        const auto & vec = ms.from_disk ? order_disk : order_orig;
        llama_kv_brick_compose_stats cst{};
        if (!llama_kv_bricks_compose(ctx, vec.data(), vec.size(), ms.mode, &cst)) {
            std::fprintf(stderr, "ERROR: compose failed for %s\n", ms.name.c_str());
            return 1;
        }
        std::vector<float> s0(s_floats), s14(s_floats), s29(s_floats);
        llama_kv_bricks_get_recr_state(ctx, 0,  s0.data(),  nullptr);
        llama_kv_bricks_get_recr_state(ctx, 14, s14.data(), nullptr);
        llama_kv_bricks_get_recr_state(ctx, 29, s29.data(), nullptr);

        double e0  = rel_l2_diff(s_gold_l0,  s0);
        double e14 = rel_l2_diff(s_gold_l14, s14);
        double e29 = rel_l2_diff(s_gold_l29, s29);
        state_checks.push_back({ms.name, e0, e14, e29, cst});

        std::printf("  %-18s | L0_err=%.5f L14_err=%.4f L29_err=%.4f | compose=%.2fms (kv=%.2f rope=%.2f dn=%.2f rup=%.2f)\n",
                ms.name.c_str(), e0, e14, e29,
                cst.total_ms, cst.kv_upload_ms, cst.rope_shift_ms, cst.deltanet_compose_ms, cst.recr_upload_ms);
    }

    // =========================================================================
    // STEP 3: Real Multi-File QA + Logit KL Benchmark (Original Order)
    // =========================================================================
    std::printf("\n--- Step 3: 8-Question Codebase QA + Logit KL Benchmark (Real Qwen4-35B) ---\n");
    const std::vector<QAItem> qa_items = {
        {
            "q0_slot_broker_lock",
            "Question: In slot_broker.py, what exact filename string is assigned to LOCK_FILE?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"slot_leases.lock"}, {}
        },
        {
            "q1_slot_broker_floors",
            "Question: In slot_broker.py, what are the exact numeric values of RAM_FLOOR_GB, WORK_FLOOR_GB, and WEIGHTS_FLOOR_GB?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"14.0", "15.0", "100.0"}, {}
        },
        {
            "q2_watchdog_thresholds",
            "Question: In overnight_watchdog.py, what are the exact numeric values of GPU_TEMP_WARN_C and WARN_RAM_FLOOR_GB?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"82.0", "20.0"}, {}
        },
        {
            "q3_runner_choom",
            "Question: In overnight_runner.py, what exact integer OOM score adjustment is passed to `choom -n`?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"900"}, {}
        },
        {
            "q4_runner_denylist",
            "Question: In overnight_runner.py, name two dangerous command substrings blocked by the safety denylist.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"git push"}, {}
        },
        {
            "q5_status_heading",
            "Question: In overnight_status.py, what exact markdown title starts with `# ` at the top of the printed digest?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"HQ Overnight Supervisor Digest"}, {}
        },
        {
            "q6_cross_file_ram",
            "Question: Compare RAM_FLOOR_GB in slot_broker.py and EMERGENCY_RAM_FLOOR_GB in overnight_watchdog.py: what is the shared numeric value?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"14.0"}, {}
        },
        {
            "q7_slot_broker_fcntl",
            "Question: In slot_broker.py, what Python fcntl function is called to acquire the exclusive kernel lock on LOCK_FILE?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"flock"}, {}
        },
    };

    // First run Gold Full Prefill for every QA item (measuring full cold TTFT, gold logits, and gold answers)
    struct QAResult {
        std::string qid;
        std::string mode;
        double ttft_ms = 0.0;
        double kl_nats = 0.0;
        bool top1_match = false;
        bool qa_pass = false;
        std::string answer;
    };

    std::vector<std::vector<float>> gold_logits_all(qa_items.size());
    std::vector<QAResult> all_results;

    // Gold pass (1 full cold prefill + question decode per question to get clean TTFT; or reuse prefix timing + q decode)
    // We run a genuine cold full prefill on q0 and per-question fresh full prefill for exact Gold logits!
    for (size_t qi = 0; qi < qa_items.size(); ++qi) {
        auto q_toks = tokenize_text(vocab, qa_items[qi].prompt, false);
        std::vector<llama_token> full_q = full_prefix;
        full_q.insert(full_q.end(), q_toks.begin(), q_toks.end());

        llama_memory_clear(llama_get_memory(ctx), true);
        const auto t0 = steady_clock::now();
        if (!decode_tokens_at(ctx, full_q, 0, n_batch)) {
            std::fprintf(stderr, "ERROR: gold decode failed q=%zu\n", qi);
            return 1;
        }
        const double ttft = ms_since(t0);
        gold_logits_all[qi] = copy_last_logits(ctx, n_vocab);
        std::string ans = greedy_generate(ctx, vocab, (int32_t) full_q.size(), 96, n_vocab);
        bool pass = contains_all(ans, qa_items[qi].must_contain);

        all_results.push_back({qa_items[qi].id, "gold_full_prefill", ttft, 0.0, true, pass, ans});
        std::printf("  [GOLD] %-22s | TTFT=%6.1fms | pass=%d | ans=%s\n",
                qa_items[qi].id.c_str(), ttft, pass ? 1 : 0, ans.substr(0, 72).c_str());
    }

    // Evaluate all 6 brick modes across all 8 questions
    for (const auto & ms : modes) {
        const auto & vec = ms.from_disk ? order_disk : order_orig;
        int n_pass = 0, n_top1 = 0;
        double sum_ttft = 0.0, sum_kl = 0.0;
        for (size_t qi = 0; qi < qa_items.size(); ++qi) {
            auto q_toks = tokenize_text(vocab, qa_items[qi].prompt, false);
            llama_kv_brick_compose_stats cst{};
            const auto t0 = steady_clock::now();
            if (!llama_kv_bricks_compose(ctx, vec.data(), vec.size(), ms.mode, &cst)) {
                std::fprintf(stderr, "ERROR: compose failed %s q=%zu\n", ms.name.c_str(), qi);
                return 1;
            }
            if (!decode_tokens_at(ctx, q_toks, (int32_t) cst.total_tokens, n_batch)) {
                std::fprintf(stderr, "ERROR: q decode failed %s q=%zu\n", ms.name.c_str(), qi);
                return 1;
            }
            const double ttft = ms_since(t0);
            auto cand_logits = copy_last_logits(ctx, n_vocab);
            double kl = 0.0;
            bool top1 = false;
            int32_t gt = 0, ct = 0;
            compute_kl_and_top1(gold_logits_all[qi], cand_logits, kl, top1, gt, ct);
            std::string ans = greedy_generate(ctx, vocab, (int32_t) (cst.total_tokens + q_toks.size()), 96, n_vocab);
            bool pass = contains_all(ans, qa_items[qi].must_contain);

            if (pass) n_pass++;
            if (top1) n_top1++;
            sum_ttft += ttft;
            sum_kl += kl;
            all_results.push_back({qa_items[qi].id, ms.name, ttft, kl, top1, pass, ans});
        }
        std::printf("  [%-17s] QA=%d/%zu | Top1=%d/%zu | mean_KL=%.4f | mean_TTFT=%.1fms (%.1fx vs Gold)\n",
                ms.name.c_str(), n_pass, qa_items.size(), n_top1, qa_items.size(),
                sum_kl / qa_items.size(), sum_ttft / qa_items.size(),
                gold_prefix_ms / (sum_ttft / qa_items.size()));
    }

    // =========================================================================
    // STEP 4: Shuffled Brick Order Test ([B_sys, B3, B1, B0, B2])
    // =========================================================================
    std::printf("\n--- Step 4: Shuffled Brick Order Test ([sys, status, watchdog, slot_broker, runner]) ---\n");
    int shuf_pass = 0;
    double shuf_ttft_sum = 0.0;
    for (size_t qi = 0; qi < qa_items.size(); ++qi) {
        auto q_toks = tokenize_text(vocab, qa_items[qi].prompt, false);
        llama_kv_brick_compose_stats cst{};
        const auto t0 = steady_clock::now();
        llama_kv_bricks_compose(ctx, order_shuf.data(), order_shuf.size(), LLAMA_KV_BRICK_MODE_AFFINE_EXACT, &cst);
        decode_tokens_at(ctx, q_toks, (int32_t) cst.total_tokens, n_batch);
        const double ttft = ms_since(t0);
        std::string ans = greedy_generate(ctx, vocab, (int32_t) (cst.total_tokens + q_toks.size()), 96, n_vocab);
        bool pass = contains_all(ans, qa_items[qi].must_contain);
        if (pass) shuf_pass++;
        shuf_ttft_sum += ttft;
        all_results.push_back({qa_items[qi].id, "affine_exact_shuffled", ttft, -1.0, false, pass, ans});
    }
    std::printf("  [affine_exact_shuf] QA=%d/%zu | mean_TTFT=%.1fms\n",
            shuf_pass, qa_items.size(), shuf_ttft_sum / qa_items.size());

    int shuf_last_pass = 0;
    double shuf_last_ttft_sum = 0.0;
    for (size_t qi = 0; qi < qa_items.size(); ++qi) {
        auto q_toks = tokenize_text(vocab, qa_items[qi].prompt, false);
        llama_kv_brick_compose_stats cst{};
        const auto t0 = steady_clock::now();
        llama_kv_bricks_compose(ctx, order_shuf.data(), order_shuf.size(), LLAMA_KV_BRICK_MODE_NAIVE_LAST, &cst);
        decode_tokens_at(ctx, q_toks, (int32_t) cst.total_tokens, n_batch);
        const double ttft = ms_since(t0);
        std::string ans = greedy_generate(ctx, vocab, (int32_t) (cst.total_tokens + q_toks.size()), 96, n_vocab);
        bool pass = contains_all(ans, qa_items[qi].must_contain);
        if (pass) shuf_last_pass++;
        shuf_last_ttft_sum += ttft;
        all_results.push_back({qa_items[qi].id, "naive_last_shuffled", ttft, -1.0, false, pass, ans});
    }
    std::printf("  [naive_last_shuf  ] QA=%d/%zu | mean_TTFT=%.1fms\n",
            shuf_last_pass, qa_items.size(), shuf_last_ttft_sum / qa_items.size());

    // =========================================================================
    // STEP 5: Live Codebase Edit (Hot-Suffix + Ugly-Twin Stale-Value Trap)
    // =========================================================================
    std::printf("\n--- Step 5: Live Code Edit (Hot-Suffix + Ugly-Twin Zero Stale-Leak Check) ---\n");
    std::string edited_slot_broker = file_texts[0];
    auto replace_all = [](std::string & s, const std::string & from, const std::string & to) {
        size_t pos = 0;
        while ((pos = s.find(from, pos)) != std::string::npos) {
            s.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    replace_all(edited_slot_broker, "RAM_FLOOR_GB = 14.0", "RAM_FLOOR_GB = 29.5");
    replace_all(edited_slot_broker, "WEIGHTS_FLOOR_GB = 100.0", "WEIGHTS_FLOOR_GB = 240.0");
    auto tok_edited_b0 = tokenize_text(vocab, edited_slot_broker, false);

    // Clean bricks without stale B0: [b_sys, bricks[1], bricks[2], bricks[3]] + Hot-Suffix(edited_b0)
    const std::vector<const llama_kv_brick *> clean_bricks = { b_sys, bricks[1], bricks[2], bricks[3] };

    const std::vector<QAItem> edit_qas = {
        {
            "edit_q0_new_floors_ugly_twin",
            "Question: In slot_broker.py, what are the exact numeric values of RAM_FLOOR_GB and WEIGHTS_FLOOR_GB?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"29.5", "240.0"}, {"14.0", "100.0"}
        },
        {
            "edit_q1_untouched_watchdog",
            "Question: In overnight_watchdog.py, what is the exact numeric value of GPU_TEMP_WARN_C?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"82.0"}, {}
        },
        {
            "edit_q2_untouched_runner",
            "Question: In overnight_runner.py, what exact integer OOM score adjustment is passed to `choom -n`?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"900"}, {}
        },
    };

    struct EditResult {
        std::string qid;
        double ttft_ms;
        bool exact_new_pass;
        bool stale_leak;
        std::string answer;
    };
    std::vector<EditResult> edit_results;

    for (const auto & eq : edit_qas) {
        auto q_toks = tokenize_text(vocab, eq.prompt, false);
        std::vector<llama_token> hot_suffix = tok_edited_b0;
        hot_suffix.insert(hot_suffix.end(), q_toks.begin(), q_toks.end());

        llama_kv_brick_compose_stats cst{};
        const auto t0 = steady_clock::now();
        llama_kv_bricks_compose(ctx, clean_bricks.data(), clean_bricks.size(), LLAMA_KV_BRICK_MODE_AFFINE_EXACT, &cst);
        decode_tokens_at(ctx, hot_suffix, (int32_t) cst.total_tokens, n_batch);
        const double ttft = ms_since(t0);
        std::string ans = greedy_generate(ctx, vocab, (int32_t) (cst.total_tokens + hot_suffix.size()), 40, n_vocab);
        bool ok_new = contains_all(ans, eq.must_contain);
        bool leak   = contains_any(ans, eq.must_not_contain);
        edit_results.push_back({eq.id, ttft, ok_new, leak, ans});
        std::printf("  [HOT-SUFFIX] %-28s | TTFT=%6.1fms (%.2fx vs Gold) | pass=%d stale_leak=%d | ans=%s\n",
                eq.id.c_str(), ttft, gold_prefix_ms / ttft, ok_new ? 1 : 0, leak ? 1 : 0, ans.substr(0, 72).c_str());
    }

    // Write structured JSON report
    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"model\": \"" << json_escape(model_path) << "\",\n";
    jf << "  \"model_load_ms\": " << std::fixed << std::setprecision(2) << model_load_ms << ",\n";
    jf << "  \"total_prefix_tokens\": " << full_prefix.size() << ",\n";
    jf << "  \"gold_prefix_ms\": " << gold_prefix_ms << ",\n";
    jf << "  \"gold_prefill_tok_s\": " << (full_prefix.size() * 1000.0 / gold_prefix_ms) << ",\n";

    jf << "  \"bricks\": [\n";
    for (size_t i = 0; i < files.size(); ++i) {
        jf << "    {\"file\": \"" << json_escape(files[i].first) << "\", \"n_tokens\": " << ex_stats[i].n_tokens
           << ", \"decode_ms\": " << ex_stats[i].decode_ms
           << ", \"affine_a_ms\": " << ex_stats[i].affine_a_ms
           << ", \"snapshot_ms\": " << ex_stats[i].snapshot_ms
           << ", \"kv_bytes\": " << ex_stats[i].kv_bytes
           << ", \"idx_bytes\": " << ex_stats[i].idx_bytes
           << ", \"recr_b_bytes\": " << ex_stats[i].recr_b_bytes
           << ", \"recr_a_bytes\": " << ex_stats[i].recr_a_bytes
           << ", \"disk_bf16_bytes\": " << disk_bytes[i]
           << ", \"disk_load_ms\": " << disk_load_ms[i] << "}"
           << (i + 1 < files.size() ? "," : "") << "\n";
    }
    jf << "  ],\n";

    jf << "  \"state_verification\": [\n";
    for (size_t i = 0; i < state_checks.size(); ++i) {
        const auto & sc = state_checks[i];
        jf << "    {\"mode\": \"" << sc.mode << "\""
           << ", \"l0_rel_l2_err\": " << std::setprecision(6) << sc.l0_rel_err
           << ", \"l14_rel_l2_err\": " << sc.l14_rel_err
           << ", \"l29_rel_l2_err\": " << sc.l29_rel_err
           << ", \"compose_total_ms\": " << std::setprecision(2) << sc.stats.total_ms
           << ", \"kv_upload_ms\": " << sc.stats.kv_upload_ms
           << ", \"rope_shift_ms\": " << sc.stats.rope_shift_ms
           << ", \"deltanet_compose_ms\": " << sc.stats.deltanet_compose_ms
           << ", \"recr_upload_ms\": " << sc.stats.recr_upload_ms << "}"
           << (i + 1 < state_checks.size() ? "," : "") << "\n";
    }
    jf << "  ],\n";

    jf << "  \"qa_results\": [\n";
    for (size_t i = 0; i < all_results.size(); ++i) {
        const auto & r = all_results[i];
        jf << "    {\"qid\": \"" << json_escape(r.qid) << "\", \"mode\": \"" << json_escape(r.mode) << "\""
           << ", \"ttft_ms\": " << std::setprecision(2) << r.ttft_ms
           << ", \"kl_nats\": " << std::setprecision(5) << r.kl_nats
           << ", \"top1_match\": " << (r.top1_match ? "true" : "false")
           << ", \"qa_pass\": " << (r.qa_pass ? "true" : "false")
           << ", \"answer\": \"" << json_escape(r.answer) << "\"}"
           << (i + 1 < all_results.size() ? "," : "") << "\n";
    }
    jf << "  ],\n";

    jf << "  \"hot_suffix_edit\": [\n";
    for (size_t i = 0; i < edit_results.size(); ++i) {
        const auto & e = edit_results[i];
        jf << "    {\"qid\": \"" << json_escape(e.qid) << "\""
           << ", \"ttft_ms\": " << std::setprecision(2) << e.ttft_ms
           << ", \"exact_new_pass\": " << (e.exact_new_pass ? "true" : "false")
           << ", \"stale_leak\": " << (e.stale_leak ? "true" : "false")
           << ", \"answer\": \"" << json_escape(e.answer) << "\"}"
           << (i + 1 < edit_results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
    jf.close();

    std::printf("\nWrote JSON report to %s\n", out_json.c_str());

    llama_kv_brick_free(b_sys);
    for (auto * b : bricks) llama_kv_brick_free(b);
    for (auto * b : bricks_disk) llama_kv_brick_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
