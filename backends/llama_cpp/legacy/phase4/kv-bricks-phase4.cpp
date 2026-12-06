#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

struct QAItem {
    std::string id;
    std::string prompt;
    std::vector<std::string> must_contain;
    std::vector<std::string> must_not_contain;
};

struct QAResult {
    std::string qid;
    std::string mode;
    double ttft_ms = 0.0;
    double kl_nats = 0.0;
    bool top1_match = false;
    bool qa_pass = false;
    std::string answer;
};

} // namespace

int main(int argc, char ** argv) {
    std::string model_path = "/mnt/weights/ai/unsloth/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf";
    std::string brick_dir  = "/mnt/weights/ai/kv_bricks/phase4_bricks";
    std::string out_json   = "/mnt/work/AI/hq/labs/kv_bricks/phase4_q8_results.json";
    std::string kv_type    = "q8_0";
    int32_t n_ctx          = 49152;
    int32_t n_batch        = 2048;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--brick-dir" && i + 1 < argc) brick_dir = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--kv-type" && i + 1 < argc) kv_type = argv[++i];
        else if (a == "--n-ctx" && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (a == "--n-batch" && i + 1 < argc) n_batch = std::atoi(argv[++i]);
    }

    const ggml_type kv_ggml_type = (kv_type == "f16") ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;

    std::printf("=== KV Bricks Phase 4: 8-File HQ x Orithra (~35k tok) Compact QSA+Indexer Benchmark ===\n");
    std::printf("Model:   %s\n", model_path.c_str());
    std::printf("KV Type: %s | n_ctx=%d | n_batch=%d\n", kv_type.c_str(), n_ctx, n_batch);

    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;

    const auto t_load0 = steady_clock::now();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model\n");
        return 1;
    }
    const double model_load_ms = ms_since(t_load0);
    std::printf("Model loaded in %.1f ms\n", model_load_ms);

    auto cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) n_ctx;
    cparams.n_batch         = (uint32_t) n_batch;
    cparams.n_ubatch        = (uint32_t) n_batch;
    cparams.n_seq_max       = 1;
    cparams.type_k          = kv_ggml_type;
    cparams.type_v          = kv_ggml_type;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.n_threads       = 16;
    cparams.n_threads_batch = 16;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: failed to create context\n");
        llama_model_free(model);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    const std::string sys_prompt =
        "<|im_start|>system\n"
        "You are a precise Blackforge HQ + Orithra code assistant. Answer questions about the exact source files "
        "below concisely using exact identifiers, paths, and numeric constants from the files.<|im_end|>\n"
        "<|im_start|>user\n"
        "Here are 8 real source files spanning Blackforge HQ and Orithra:\n\n";

    const std::vector<std::pair<std::string, std::string>> files = {
        {"hq/slot_broker.py",               "/mnt/work/AI/hq/scripts/slot_broker.py"},
        {"hq/overnight_watchdog.py",        "/mnt/work/AI/hq/scripts/overnight_watchdog.py"},
        {"hq/overnight_runner.py",          "/mnt/work/AI/hq/scripts/overnight_runner.py"},
        {"hq/export_orithra_fold.py",       "/mnt/work/AI/hq/scripts/export_orithra_fold.py"},
        {"hq/harvest_nudges_v2.py",         "/mnt/work/AI/hq/scripts/harvest_nudges_v2.py"},
        {"hq/safety_gate.py",               "/mnt/work/AI/hq/scripts/safety_gate.py"},
        {"orithra/kv_cache_coordinator.py", "/mnt/work/AI/orithra/k8s/vllm-kv-cache-patch/kv_cache_coordinator.py"},
        {"orithra/isolation_runtime.py",    "/mnt/work/AI/orithra/experiments/worker-isolation/isolation_runtime.py"},
    };

    auto tok_sys = tokenize_text(vocab, sys_prompt, true);
    std::vector<std::string> file_texts;
    std::vector<std::vector<llama_token>> file_toks;
    std::vector<llama_token> full_prefix = tok_sys;
    for (const auto & fp : files) {
        std::string wrapped = "### FILE: " + fp.first + "\n```python\n" + read_file_text(fp.second) + "\n```\n\n";
        auto toks = tokenize_text(vocab, wrapped, false);
        file_texts.push_back(wrapped);
        file_toks.push_back(toks);
        full_prefix.insert(full_prefix.end(), toks.begin(), toks.end());
    }
    std::printf("Tokenized system (%zu) + %zu files -> TOTAL prefix = %zu tokens\n",
            tok_sys.size(), files.size(), full_prefix.size());

    // =========================================================================
    // STEP 1: Extract Compact QSA+Indexer Bricks (no affine A, no recr B on disk)
    // =========================================================================
    std::printf("\n--- Step 1: Extracting & Saving Compact %s QSA+Indexer Bricks ---\n", kv_type.c_str());
    struct BrickInfo {
        std::string name;
        uint32_t tokens = 0;
        double prefill_ms = 0.0;
        double extract_ms = 0.0;
        uint64_t compact_bytes = 0;
        double load_ms = 0.0;
    };
    std::vector<BrickInfo> binfo;
    std::vector<llama_kv_brick *> ram_bricks;
    std::vector<llama_kv_brick *> disk_bricks;

    auto extract_and_save = [&](const std::string & label, const std::string & fname, const std::vector<llama_token> & toks) {
        llama_kv_brick_extract_stats est{};
        llama_kv_brick * br = llama_kv_brick_extract(ctx, toks.data(), (int32_t) toks.size(), false, &est);
        if (!br) {
            std::fprintf(stderr, "ERROR: extract failed for %s\n", label.c_str());
            std::exit(1);
        }
        std::string path = brick_dir + "/" + fname + "_" + kv_type + ".kvb";
        uint64_t bytes = 0;
        if (!llama_kv_brick_save_compact(br, path.c_str(), false, false, &bytes)) {
            std::fprintf(stderr, "ERROR: save_compact failed for %s\n", path.c_str());
            std::exit(1);
        }
        double load_ms = 0.0;
        llama_kv_brick * loaded = llama_kv_brick_load(path.c_str(), &load_ms);
        if (!loaded) {
            std::fprintf(stderr, "ERROR: load failed for %s\n", path.c_str());
            std::exit(1);
        }
        binfo.push_back({label, (uint32_t) toks.size(), est.decode_ms, est.decode_ms + est.snapshot_ms, bytes, load_ms});
        ram_bricks.push_back(br);
        disk_bricks.push_back(loaded);
        std::printf("  %-32s | %5zu tok | prefill=%6.1fms | disk=%6.2f MB (%.2f KB/tok) | nvme_load=%5.2fms\n",
                label.c_str(), toks.size(), est.decode_ms,
                bytes / (1024.0 * 1024.0), (bytes / 1024.0) / toks.size(), load_ms);
    };

    extract_and_save("system", "b_sys", tok_sys);
    for (size_t i = 0; i < files.size(); ++i) {
        extract_and_save(files[i].first, "b_" + std::to_string(i), file_toks[i]);
    }

    uint64_t total_disk_bytes = 0;
    double total_load_ms = 0.0;
    for (const auto & bi : binfo) {
        total_disk_bytes += bi.compact_bytes;
        total_load_ms += bi.load_ms;
    }
    std::printf("  TOTAL COMPACT BRICK STORE (%s): %.2f MB (%.2f KB/tok) | cold NVMe load all 9 = %.2f ms\n",
            kv_type.c_str(),
            total_disk_bytes / (1024.0 * 1024.0),
            (total_disk_bytes / 1024.0) / full_prefix.size(),
            total_load_ms);

    // =========================================================================
    // STEP 2: Warmup + Gold Full Prefill Timing on 35k-token Cross-Repo Prefix
    // =========================================================================
    std::printf("\n--- Step 2: Gold Full Prefill Timing (%zu tokens) ---\n", full_prefix.size());
    llama_memory_clear(llama_get_memory(ctx), true);
    const auto t_gold0 = steady_clock::now();
    if (!decode_tokens_at(ctx, full_prefix, 0, n_batch)) {
        std::fprintf(stderr, "ERROR: gold full prefix decode failed\n");
        return 1;
    }
    const double gold_prefix_ms = ms_since(t_gold0);
    std::printf("  Gold Full Prefill (%zu tok): %.1f ms (%.1f tok/s)\n",
            full_prefix.size(), gold_prefix_ms, full_prefix.size() / (gold_prefix_ms / 1000.0));

    // Measure pure compose latency (RAM and NVMe-loaded)
    llama_kv_brick_compose_stats cst_ram{}, cst_disk{};
    llama_kv_bricks_compose(ctx, ram_bricks.data(), ram_bricks.size(), LLAMA_KV_BRICK_MODE_NAIVE_ZERO, &cst_ram);
    llama_kv_bricks_compose(ctx, disk_bricks.data(), disk_bricks.size(), LLAMA_KV_BRICK_MODE_NAIVE_ZERO, &cst_disk);
    std::printf("  Zero-Alloc Compose (%s, %zu tok): %.2f ms (kv=%.2f rope=%.2f dn=%.2f rup=%.2f) -> %.1fx vs Gold!\n",
            kv_type.c_str(), full_prefix.size(), cst_ram.total_ms,
            cst_ram.kv_upload_ms, cst_ram.rope_shift_ms, cst_ram.deltanet_compose_ms, cst_ram.recr_upload_ms,
            gold_prefix_ms / cst_ram.total_ms);

    // =========================================================================
    // STEP 3: 12-Question Cross-Repo HQ x Orithra QA + Logit KL Benchmark
    // =========================================================================
    std::printf("\n--- Step 3: 12-Question Cross-Repo HQ x Orithra Verbatim QA ---\n");
    const std::vector<QAItem> qa_items = {
        {
            "q0_hq_slot_lock",
            "Question: In hq/slot_broker.py, what exact filename is assigned to LOCK_FILE?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"slot_leases.lock"}, {}
        },
        {
            "q1_hq_slot_floors",
            "Question: In hq/slot_broker.py, what are the exact numeric values of RAM_FLOOR_GB, WORK_FLOOR_GB, and WEIGHTS_FLOOR_GB?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"14.0", "15.0", "100.0"}, {}
        },
        {
            "q2_hq_watchdog",
            "Question: In hq/overnight_watchdog.py, what are the exact numeric values of GPU_TEMP_WARN_C and WARN_RAM_FLOOR_GB?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"82.0", "20.0"}, {}
        },
        {
            "q3_hq_runner_choom",
            "Question: In hq/overnight_runner.py, what exact integer OOM score adjustment is passed to `choom -n`?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"900"}, {}
        },
        {
            "q4_hq_fold_schema",
            "Question: In hq/export_orithra_fold.py, what exact schema string is emitted at the top level of the fold JSON?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"orithra/typed-fold/v0"}, {}
        },
        {
            "q5_hq_harvest_window",
            "Question: In hq/harvest_nudges_v2.py, what are the default integer values of `head_max` and `tail_max` in `clean_window`?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"1600"}, {}
        },
        {
            "q6_orithra_kv_subclasses",
            "Question: In orithra/kv_cache_coordinator.py, name the three concrete subclasses of `KVCacheCoordinator`.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"KVCacheCoordinatorNoPrefixCache", "UnitaryKVCacheCoordinator", "HybridKVCacheCoordinator"}, {}
        },
        {
            "q7_orithra_unit_prefix",
            "Question: In orithra/isolation_runtime.py, what exact string is assigned to `UNIT_PREFIX`?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"orithra-attempt-"}, {}
        },
        {
            "q8_orithra_cap_sock",
            "Question: In orithra/isolation_runtime.py, what exact path string is assigned to `CAPABILITY_SOCKET_PATH`?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"/run/orithra/inference.sock"}, {}
        },
        {
            "q9_orithra_export_max",
            "Question: In orithra/isolation_runtime.py, what exact integer value is assigned to `EXPORT_MAX_FILES`?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"200"}, {}
        },
        {
            "q10_orithra_launch_states",
            "Question: In orithra/isolation_runtime.py, list the exact six strings in the `LAUNCH_STATES` tuple.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"permitted", "launching", "launched", "fenced", "aborted", "settled"}, {}
        },
        {
            "q11_cross_repo_systemd",
            "Question: Compare hq/slot_broker.py and orithra/isolation_runtime.py: what systemd tool do both repos use to isolate jobs, and what exact `EXECUTION_BOUNDARY` label does isolation_runtime.py define?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"systemd-run", "namespace_scope_sandbox_candidate"}, {}
        },
    };

    std::vector<std::vector<float>> gold_logits_all(qa_items.size());
    std::vector<QAResult> all_results;

    // Gold pass (1 full cold prefill + per-question fresh full prefill for exact logits & TTFT)
    int gold_pass = 0;
    double gold_ttft_sum = 0.0;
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
        if (pass) gold_pass++;
        gold_ttft_sum += ttft;
        all_results.push_back({qa_items[qi].id, "gold_full_prefill", ttft, 0.0, true, pass, ans});
        std::printf("  [GOLD] %-25s | TTFT=%6.1fms | pass=%d | %s\n",
                qa_items[qi].id.c_str(), ttft, pass ? 1 : 0, ans.substr(0, 68).c_str());
    }

    // Reversed/shuffled order: [sys, B7, B6, B5, B4, B3, B2, B1, B0]
    std::vector<const llama_kv_brick *> order_ram(ram_bricks.begin(), ram_bricks.end());
    std::vector<const llama_kv_brick *> order_disk(disk_bricks.begin(), disk_bricks.end());
    std::vector<const llama_kv_brick *> order_shuf = {
        disk_bricks[0],
        disk_bricks[8], disk_bricks[7], disk_bricks[6], disk_bricks[5],
        disk_bricks[4], disk_bricks[3], disk_bricks[2], disk_bricks[1]
    };

    struct ModeSpec {
        std::string name;
        const std::vector<const llama_kv_brick *> * bricks;
        bool compare_kl;
    };
    std::vector<ModeSpec> modes = {
        {"naive_zero_ram",      &order_ram,  true},
        {"naive_zero_nvme",     &order_disk, true},
        {"naive_zero_shuffled", &order_shuf, false},
    };

    for (const auto & ms : modes) {
        int n_pass = 0, n_top1 = 0;
        double sum_ttft = 0.0, sum_kl = 0.0;
        for (size_t qi = 0; qi < qa_items.size(); ++qi) {
            auto q_toks = tokenize_text(vocab, qa_items[qi].prompt, false);
            llama_kv_brick_compose_stats cst{};
            const auto t0 = steady_clock::now();
            if (!llama_kv_bricks_compose(ctx, ms.bricks->data(), ms.bricks->size(), LLAMA_KV_BRICK_MODE_NAIVE_ZERO, &cst)) {
                std::fprintf(stderr, "ERROR: compose failed %s q=%zu\n", ms.name.c_str(), qi);
                return 1;
            }
            if (!decode_tokens_at(ctx, q_toks, (int32_t) cst.total_tokens, n_batch)) {
                std::fprintf(stderr, "ERROR: q decode failed %s q=%zu\n", ms.name.c_str(), qi);
                return 1;
            }
            const double ttft = ms_since(t0);
            double kl = -1.0;
            bool top1 = false;
            if (ms.compare_kl) {
                auto cand_logits = copy_last_logits(ctx, n_vocab);
                compute_kl_and_top1(gold_logits_all[qi], cand_logits, kl, top1);
                sum_kl += kl;
                if (top1) n_top1++;
            }
            std::string ans = greedy_generate(ctx, vocab, (int32_t) (cst.total_tokens + q_toks.size()), 96, n_vocab);
            bool pass = contains_all(ans, qa_items[qi].must_contain);
            if (pass) n_pass++;
            sum_ttft += ttft;
            all_results.push_back({qa_items[qi].id, ms.name, ttft, kl, top1, pass, ans});
        }
        const double mean_ttft = sum_ttft / qa_items.size();
        const double mean_gold = gold_ttft_sum / qa_items.size();
        std::printf("  [%-19s] QA=%2d/%zu | Top1=%2d/%zu | mean_KL=%6.4f | mean_TTFT=%6.1fms (%.1fx vs Gold)\n",
                ms.name.c_str(), n_pass, qa_items.size(), n_top1, qa_items.size(),
                ms.compare_kl ? (sum_kl / qa_items.size()) : -1.0,
                mean_ttft, mean_gold / mean_ttft);
    }

    // =========================================================================
    // STEP 4: Live Cross-Repo Hot-Suffix Edit (Ugly-Twin Zero Stale-Leak Check)
    // =========================================================================
    std::printf("\n--- Step 4: Live Cross-Repo Edit on orithra/isolation_runtime.py (Ugly-Twin Check) ---\n");
    std::string edited_iso = file_texts[7];
    auto replace_all = [](std::string & s, const std::string & from, const std::string & to) {
        size_t pos = 0;
        while ((pos = s.find(from, pos)) != std::string::npos) {
            s.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    replace_all(edited_iso, "CAPABILITY_SOCKET_PATH = \"/run/orithra/inference.sock\"", "CAPABILITY_SOCKET_PATH = \"/run/orithra/v2_cap.sock\"");
    replace_all(edited_iso, "UNIT_PREFIX = \"orithra-attempt-\"", "UNIT_PREFIX = \"orithra-v2-job-\"");
    auto tok_edited_iso = tokenize_text(vocab, edited_iso, false);

    // Cached prefix = [sys, B0..B6] from NVMe disk! Live-prefill ONLY the edited Orithra file as hot suffix!
    std::vector<const llama_kv_brick *> cached_prefix = {
        disk_bricks[0], disk_bricks[1], disk_bricks[2], disk_bricks[3],
        disk_bricks[4], disk_bricks[5], disk_bricks[6], disk_bricks[7]
    };

    const std::vector<QAItem> edit_qas = {
        {
            "edit_cap_sock",
            "Question: In orithra/isolation_runtime.py, what exact path string is assigned to `CAPABILITY_SOCKET_PATH`?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"/run/orithra/v2_cap.sock"}, {"inference.sock"}
        },
        {
            "edit_unit_prefix",
            "Question: In orithra/isolation_runtime.py, what exact string is assigned to `UNIT_PREFIX`?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"orithra-v2-job-"}, {"orithra-attempt-"}
        },
        {
            "edit_untouched_hq_slot",
            "Question: In hq/slot_broker.py, what exact numeric values are assigned to RAM_FLOOR_GB and WEIGHTS_FLOOR_GB?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"14.0", "100.0"}, {}
        },
        {
            "edit_untouched_orithra_kv",
            "Question: In orithra/kv_cache_coordinator.py, what is the name of the hybrid coordinator subclass?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            {"HybridKVCacheCoordinator"}, {}
        },
    };

    int edit_pass = 0, edit_stale = 0;
    double edit_ttft_sum = 0.0;
    for (const auto & eq : edit_qas) {
        auto q_toks = tokenize_text(vocab, eq.prompt, false);
        llama_kv_brick_compose_stats cst{};
        const auto t0 = steady_clock::now();
        llama_kv_bricks_compose(ctx, cached_prefix.data(), cached_prefix.size(), LLAMA_KV_BRICK_MODE_NAIVE_ZERO, &cst);
        decode_tokens_at(ctx, tok_edited_iso, (int32_t) cst.total_tokens, n_batch);
        decode_tokens_at(ctx, q_toks, (int32_t) (cst.total_tokens + tok_edited_iso.size()), n_batch);
        const double ttft = ms_since(t0);
        std::string ans = greedy_generate(ctx, vocab, (int32_t) (cst.total_tokens + tok_edited_iso.size() + q_toks.size()), 96, n_vocab);
        bool has_new = contains_all(ans, eq.must_contain);
        bool has_stale = !eq.must_not_contain.empty() && contains_any(ans, eq.must_not_contain);
        bool ok = has_new && !has_stale;
        if (ok) edit_pass++;
        if (has_stale) edit_stale++;
        edit_ttft_sum += ttft;
        all_results.push_back({eq.id, "live_edit_hot_suffix", ttft, -1.0, false, ok, ans});
        std::printf("  [EDIT] %-25s | TTFT=%6.1fms | ok=%d stale=%d | %s\n",
                eq.id.c_str(), ttft, ok ? 1 : 0, has_stale ? 1 : 0, ans.substr(0, 68).c_str());
    }
    std::printf("  [live_edit_summary  ] PASS=%d/%zu | stale_leaks=%d | mean_TTFT=%.1fms (%.1fx vs Gold)\n",
            edit_pass, edit_qas.size(), edit_stale,
            edit_ttft_sum / edit_qas.size(),
            (gold_ttft_sum / qa_items.size()) / (edit_ttft_sum / edit_qas.size()));

    // Write JSON receipts
    {
        std::ofstream jf(out_json);
        jf << "{\n";
        jf << "  \"kv_type\": \"" << kv_type << "\",\n";
        jf << "  \"model\": \"" << json_escape(model_path) << "\",\n";
        jf << "  \"total_prefix_tokens\": " << full_prefix.size() << ",\n";
        jf << "  \"n_files\": " << files.size() << ",\n";
        jf << "  \"gold_prefix_ms\": " << gold_prefix_ms << ",\n";
        jf << "  \"gold_prefill_tok_s\": " << (full_prefix.size() / (gold_prefix_ms / 1000.0)) << ",\n";
        jf << "  \"total_compact_disk_bytes\": " << total_disk_bytes << ",\n";
        jf << "  \"kb_per_token\": " << ((total_disk_bytes / 1024.0) / full_prefix.size()) << ",\n";
        jf << "  \"total_nvme_load_ms\": " << total_load_ms << ",\n";
        jf << "  \"compose_ram_stats\": {\n";
        jf << "    \"total_ms\": " << cst_ram.total_ms << ",\n";
        jf << "    \"kv_upload_ms\": " << cst_ram.kv_upload_ms << ",\n";
        jf << "    \"rope_shift_ms\": " << cst_ram.rope_shift_ms << ",\n";
        jf << "    \"deltanet_compose_ms\": " << cst_ram.deltanet_compose_ms << ",\n";
        jf << "    \"recr_upload_ms\": " << cst_ram.recr_upload_ms << "\n";
        jf << "  },\n";
        jf << "  \"bricks\": [\n";
        for (size_t i = 0; i < binfo.size(); ++i) {
            const auto & bi = binfo[i];
            jf << "    {\"name\": \"" << json_escape(bi.name) << "\", \"tokens\": " << bi.tokens
               << ", \"prefill_ms\": " << bi.prefill_ms
               << ", \"compact_bytes\": " << bi.compact_bytes
               << ", \"nvme_load_ms\": " << bi.load_ms << "}" << (i + 1 < binfo.size() ? "," : "") << "\n";
        }
        jf << "  ],\n";
        jf << "  \"qa_results\": [\n";
        for (size_t i = 0; i < all_results.size(); ++i) {
            const auto & r = all_results[i];
            jf << "    {\"qid\": \"" << json_escape(r.qid)
               << "\", \"mode\": \"" << json_escape(r.mode)
               << "\", \"ttft_ms\": " << r.ttft_ms
               << ", \"kl_nats\": " << r.kl_nats
               << ", \"top1_match\": " << (r.top1_match ? "true" : "false")
               << ", \"qa_pass\": " << (r.qa_pass ? "true" : "false")
               << ", \"answer\": \"" << json_escape(r.answer) << "\"}"
               << (i + 1 < all_results.size() ? "," : "") << "\n";
        }
        jf << "  ]\n";
        jf << "}\n";
    }
    std::printf("\nWrote JSON results to %s\n", out_json.c_str());

    for (auto * b : ram_bricks) llama_kv_brick_free(b);
    for (auto * b : disk_bricks) llama_kv_brick_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
