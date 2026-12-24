#pragma once
// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// Portable C++17 reasoning-loop guards, Phase-1 2k/4k early-warning telemetry,
// R1-0 conditional newline Wait-fork governor, and Tier-3 GDSF/TBW memory policy
// for KVLink llama.cpp (feature-parity with Flare/Helios kvlink-phase3@6bab03c).
//
// Zero GPU / llama.cpp dependency — directly unit-testable on CPU!

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kvlink {

static constexpr int32_t VERBATIM_MIN_TOKENS   = 24576;
static constexpr int32_t PHASE1_CHECKPOINT_2K  = 2048;
static constexpr int32_t PHASE1_CHECKPOINT_4K  = 4096;
static constexpr uint64_t DEFAULT_RAM_FLOOR_BYTES = 14ULL * 1024ULL * 1024ULL * 1024ULL;
static constexpr uint64_t DEFAULT_TBW_24H_CAP_BYTES = 20ULL * 1024ULL * 1024ULL * 1024ULL;

struct TraceStepBin {
    int32_t tok;
    float   h20;
    float   chosen_lp;
    float   top1_p;
    float   top1_gap;
};

struct MicroLoopMLP {
    bool    loaded      = false;
    std::string profile = "default";
    float   mu[24]{};
    float   sd[24]{};
    float   w1[32][24]{};
    float   b1[32]{};
    float   w2[16][32]{};
    float   b2[16]{};
    float   w3[16]{};
    float   b3          = 0.0f;
    float   threshold   = 0.90f;
    int32_t min_fire_t  = 12288;
    int32_t eval_stride = 128;
    int32_t consec_k    = 12;

    float score(const float feats[24]) const {
        double x[24];
        for (int j = 0; j < 24; ++j) {
            const double denom = (std::fabs((double) sd[j]) > 1e-12) ? (double) sd[j] : 1.0;
            x[j] = ((double) feats[j] - (double) mu[j]) / denom;
        }
        double h1[32];
        for (int i = 0; i < 32; ++i) {
            double acc = (double) b1[i];
            for (int j = 0; j < 24; ++j) acc += (double) w1[i][j] * x[j];
            h1[i] = acc > 0.0 ? acc : 0.0;
        }
        double h2[16];
        for (int i = 0; i < 16; ++i) {
            double acc = (double) b2[i];
            for (int j = 0; j < 32; ++j) acc += (double) w2[i][j] * h1[j];
            h2[i] = acc > 0.0 ? acc : 0.0;
        }
        double logit = (double) b3;
        for (int j = 0; j < 16; ++j) logit += (double) w3[j] * h2[j];
        if (logit >= 0.0) return (float) (1.0 / (1.0 + std::exp(-logit)));
        const double e = std::exp(logit);
        return (float) (e / (1.0 + e));
    }
};

inline std::vector<uint64_t> ml_pack_ngrams(const int32_t * toks, size_t len, int n) {
    std::vector<uint64_t> out;
    if (n <= 0 || len < (size_t) n) return out;
    const size_t cnt = len - (size_t) n + 1;
    out.resize(cnt);
    constexpr uint64_t MULT = 0x9E3779B97F4A7C15ULL;
    constexpr uint64_t ADD  = 0x517CC1B727220A95ULL;
    for (size_t i = 0; i < cnt; ++i) {
        uint64_t h = 0;
        for (int k = 0; k < n; ++k) {
            h = (h * MULT) ^ ((uint64_t) (int64_t) toks[i + k] + ADD);
        }
        out[i] = h;
    }
    return out;
}

inline int ml_max_nonoverlap_reps(const std::vector<uint64_t> & hashes, int n) {
    if (n <= 0 || hashes.size() < (size_t) n) return 0;
    std::unordered_map<uint64_t, std::pair<int, int>> seen;
    seen.reserve(hashes.size());
    int best = 1;
    for (int idx = 0; idx < (int) hashes.size(); ++idx) {
        const uint64_t hv = hashes[idx];
        auto it = seen.find(hv);
        if (it == seen.end()) {
            seen.emplace(hv, std::make_pair(1, idx + n));
        } else if (idx >= it->second.second) {
            const int cnt = it->second.first + 1;
            it->second = std::make_pair(cnt, idx + n);
            if (cnt > best) best = cnt;
        }
    }
    return best;
}

template <typename SetT>
inline double ml_jaccard(const SetT & a, const SetT & b) {
    if (a.empty() && b.empty()) return 0.0;
    size_t inter = 0;
    const SetT & sm = (a.size() <= b.size()) ? a : b;
    const SetT & lg = (a.size() <= b.size()) ? b : a;
    for (const auto & v : sm) {
        if (lg.count(v)) inter++;
    }
    const size_t uni = a.size() + b.size() - inter;
    return uni > 0 ? ((double) inter / (double) uni) : 0.0;
}

inline void compute_logits_top20_stats(
        const float * logits,
        int32_t       n_vocab,
        int32_t       chosen_tok,
        float       & out_h20,
        float       & out_clp,
        float       & out_t1p,
        float       & out_gap) {
    if (!logits || n_vocab <= 0) {
        out_h20 = 0.0f; out_clp = 0.0f; out_t1p = 1.0f; out_gap = 10.0f;
        return;
    }
    float top20[20];
    for (int k = 0; k < 20; ++k) top20[k] = -1e30f;
    float max_l = -1e30f;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        if (v > max_l) max_l = v;
        if (v > top20[19]) {
            int pos = 19;
            while (pos > 0 && v > top20[pos - 1]) {
                top20[pos] = top20[pos - 1];
                pos--;
            }
            top20[pos] = v;
        }
    }
    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (std::isfinite(v)) sum_exp += std::exp((double) v - (double) max_l);
    }
    const double lse = (double) max_l + std::log(std::max(sum_exp, 1e-30));
    double h = 0.0;
    for (int k = 0; k < 20; ++k) {
        if (top20[k] <= -1e29f) break;
        double lp = (double) top20[k] - lse;
        if (lp > 0.0) lp = 0.0;
        const double p = std::exp(lp);
        if (p > 0.0) h -= p * lp;
    }
    double clp = (chosen_tok >= 0 && chosen_tok < n_vocab && std::isfinite(logits[chosen_tok]))
        ? ((double) logits[chosen_tok] - lse) : 0.0;
    if (clp > 0.0) clp = 0.0;
    double lp1 = (double) top20[0] - lse;
    if (lp1 > 0.0) lp1 = 0.0;
    double lp2 = (top20[1] > -1e29f) ? ((double) top20[1] - lse) : (lp1 - 10.0);
    if (lp2 > 0.0) lp2 = 0.0;
    out_h20 = (float) (std::isfinite(h) && h > 0.0 ? h : 0.0);
    out_clp = (float) clp;
    out_t1p = (float) std::exp(lp1);
    out_gap = (float) (lp1 - lp2);
}

struct MicroLoopTelemetry {
    float       p_max           = 0.0f;
    float       p_last          = 0.0f;
    int32_t     consec_max      = 0;
    int32_t     evals           = 0;
    bool        fired           = false;
    int32_t     fired_at_token  = -1;
    std::string reason;
    int32_t     think_tokens    = 0;
    int32_t     trace_steps     = 0;
    // Phase-1 2k/4k early-warning telemetry (R1-0 / Helios parity)
    bool        has_phase1_2k   = false;
    bool        has_phase1_4k   = false;
    float       phase1_nov8_2k  = 0.0f;
    float       phase1_h20_2k   = 0.0f;
    float       phase1_nov8_4k  = 0.0f;
    float       phase1_h20_4k   = 0.0f;
};

struct MicroLoopMonitor {
    static constexpr size_t WIN = 2048;
    const MicroLoopMLP * mlp = nullptr;
    bool enable_verbatim     = true;
    std::vector<int32_t> toks;
    std::vector<float>   h20, clp, t1p, gap;
    float   peak_h20         = 0.0f;
    int32_t reasoning_tokens = 0;
    int32_t consec_hits      = 0;
    MicroLoopTelemetry tel;

    void reset(const MicroLoopMLP * m) {
        mlp = m;
        toks.clear(); toks.reserve(WIN + 64);
        h20.clear();  h20.reserve(WIN + 64);
        clp.clear();  clp.reserve(WIN + 64);
        t1p.clear();  t1p.reserve(WIN + 64);
        gap.clear();  gap.reserve(WIN + 64);
        peak_h20         = 0.0f;
        reasoning_tokens = 0;
        consec_hits      = 0;
        tel              = MicroLoopTelemetry{};
    }

    double trailing_nov8() const {
        if (toks.size() < 8) return 1.0;
        auto h8 = ml_pack_ngrams(toks.data(), toks.size(), 8);
        if (h8.empty()) return 1.0;
        std::unordered_set<uint64_t> sh(h8.begin(), h8.end());
        return (double) sh.size() / (double) h8.size();
    }

    double trailing_h20_mean(size_t n) const {
        if (h20.empty()) return 0.0;
        const size_t off = h20.size() > n ? (h20.size() - n) : 0;
        double s = 0.0;
        for (size_t i = off; i < h20.size(); ++i) s += (double) h20[i];
        return s / (double) (h20.size() - off);
    }

    bool observe(int32_t tok, float h, float c, float p1, float g) {
        reasoning_tokens++;
        tel.think_tokens = reasoning_tokens;
        if (toks.size() == WIN) {
            toks.erase(toks.begin());
            h20.erase(h20.begin());
            clp.erase(clp.begin());
            t1p.erase(t1p.begin());
            gap.erase(gap.begin());
        }
        toks.push_back(tok);
        h20.push_back(h);
        clp.push_back(c);
        t1p.push_back(p1);
        gap.push_back(g);
        if (h > peak_h20) peak_h20 = h;

        // Capture Phase-1 2k / 4k early-warning checkpoints (matching Helios loop_detector.rs)
        if (reasoning_tokens == PHASE1_CHECKPOINT_2K) {
            tel.has_phase1_2k  = true;
            tel.phase1_nov8_2k = (float) trailing_nov8();
            tel.phase1_h20_2k  = (float) trailing_h20_mean(512);
        } else if (reasoning_tokens == PHASE1_CHECKPOINT_4K) {
            tel.has_phase1_4k  = true;
            tel.phase1_nov8_4k = (float) trailing_nov8();
            tel.phase1_h20_4k  = (float) trailing_h20_mean(512);
        }

        if (tel.fired) return false;

        // 1. Verbatim 24x6 safety net over trailing 1024 tokens (VERBATIM_MIN_TOKENS = 24,576)
        if (enable_verbatim && reasoning_tokens >= VERBATIM_MIN_TOKENS && (reasoning_tokens % 16 == 0)) {
            const size_t w   = toks.size();
            const size_t off = w > 1024 ? (w - 1024) : 0;
            if (w - off >= 24 * 6) {
                auto h24 = ml_pack_ngrams(toks.data() + off, w - off, 24);
                if (ml_max_nonoverlap_reps(h24, 24) >= 6) {
                    tel.fired          = true;
                    tel.fired_at_token = reasoning_tokens;
                    tel.reason         = "verbatim_24x6";
                    return true;
                }
            }
        }

        // 2. 5.25 KiB MLP every eval_stride tokens >= min_fire_t
        if (mlp && mlp->loaded && mlp->eval_stride > 0 &&
            reasoning_tokens >= mlp->min_fire_t && (reasoning_tokens % mlp->eval_stride == 0)) {
            float feats[24];
            extract_feats(feats);
            const float prob = mlp->score(feats);
            tel.evals++;
            tel.p_last = prob;
            if (prob > tel.p_max) tel.p_max = prob;
            if (prob >= mlp->threshold) {
                consec_hits++;
                if (consec_hits > tel.consec_max) tel.consec_max = consec_hits;
                if (consec_hits >= mlp->consec_k) {
                    tel.fired          = true;
                    tel.fired_at_token = reasoning_tokens;
                    tel.reason         = "micro_mlp";
                    return true;
                }
            } else {
                consec_hits = 0;
            }
        }
        return false;
    }

    void extract_feats(float out[24]) const {
        const size_t w       = toks.size();
        const double log2_t  = std::log2((double) std::max(reasoning_tokens, 1024) / 1024.0);
        const double frac_64k = (double) reasoning_tokens / 65536.0;

        const size_t off512  = w > 512  ? (w - 512)  : 0;
        const size_t off1024 = w > 1024 ? (w - 1024) : 0;
        const size_t len512  = w - off512;
        const size_t len1024 = w - off1024;

        std::unordered_set<int32_t> s512(toks.begin() + off512, toks.end());
        std::unordered_set<int32_t> s2048(toks.begin(), toks.end());
        const double uniq1_512  = (double) s512.size()  / (double) std::max<size_t>(len512, 1);
        const double uniq1_2048 = (double) s2048.size() / (double) std::max<size_t>(w, 1);

        auto h4_1024 = ml_pack_ngrams(toks.data() + off1024, len1024, 4);
        std::unordered_set<uint64_t> sh4(h4_1024.begin(), h4_1024.end());
        const double uniq4_1024 = (double) sh4.size() / (double) std::max<size_t>(h4_1024.size(), 1);

        auto h8_2048 = ml_pack_ngrams(toks.data(), w, 8);
        std::unordered_set<uint64_t> sh8(h8_2048.begin(), h8_2048.end());
        const double uniq8_2048 = (double) sh8.size() / (double) std::max<size_t>(h8_2048.size(), 1);

        auto h8_1024  = ml_pack_ngrams(toks.data() + off1024, len1024, 8);
        auto h16_2048 = ml_pack_ngrams(toks.data(), w, 16);
        auto h24_2048 = ml_pack_ngrams(toks.data(), w, 24);
        const double max_rep8_1024  = std::log1p((double) ml_max_nonoverlap_reps(h8_1024, 8));
        const double max_rep16_2048 = std::log1p((double) ml_max_nonoverlap_reps(h16_2048, 16));
        const double max_rep24_2048 = std::log1p((double) ml_max_nonoverlap_reps(h24_2048, 24));

        double jacc1_adj = 0.0, jacc1_max_past = 0.0, jacc4_adj = 0.0, jacc4_max_past = 0.0, new_tok_rate_256 = 1.0;
        const size_t n_blocks = w / 256;
        if (n_blocks >= 2) {
            std::vector<std::unordered_set<int32_t>>  bs1(n_blocks);
            std::vector<std::unordered_set<uint64_t>> bs4(n_blocks);
            for (size_t i = 0; i < n_blocks; ++i) {
                const size_t bstart = w - (n_blocks - i) * 256;
                bs1[i].insert(toks.begin() + bstart, toks.begin() + bstart + 256);
                auto bh4 = ml_pack_ngrams(toks.data() + bstart, 256, 4);
                bs4[i].insert(bh4.begin(), bh4.end());
            }
            const size_t last = n_blocks - 1;
            jacc1_adj = ml_jaccard(bs1[last], bs1[last - 1]);
            jacc4_adj = ml_jaccard(bs4[last], bs4[last - 1]);
            std::unordered_set<int32_t> prev_union;
            for (size_t i = 0; i < last; ++i) {
                jacc1_max_past = std::max(jacc1_max_past, ml_jaccard(bs1[last], bs1[i]));
                jacc4_max_past = std::max(jacc4_max_past, ml_jaccard(bs4[last], bs4[i]));
                prev_union.insert(bs1[i].begin(), bs1[i].end());
            }
            const size_t lstart = w - 256;
            size_t novel = 0;
            for (size_t k = 0; k < 256; ++k) {
                if (!prev_union.count(toks[lstart + k])) novel++;
            }
            new_tok_rate_256 = (double) novel / 256.0;
        }

        auto slice_mean = [](const std::vector<float> & v, size_t n) -> double {
            if (v.empty()) return 0.0;
            const size_t off = v.size() > n ? (v.size() - n) : 0;
            double s = 0.0;
            for (size_t i = off; i < v.size(); ++i) s += (double) v[i];
            return s / (double) (v.size() - off);
        };
        const double h20_mean_64   = slice_mean(h20, 64);
        const double h20_mean_256  = slice_mean(h20, 256);
        const double h20_mean_1024 = slice_mean(h20, 1024);
        double h20_std_256       = 0.0;
        double h20_high_frac_256 = 0.0;
        if (!h20.empty()) {
            const size_t off = h20.size() > 256 ? (h20.size() - 256) : 0;
            const size_t cnt = h20.size() - off;
            double var = 0.0;
            size_t hi  = 0;
            for (size_t i = off; i < h20.size(); ++i) {
                const double d = (double) h20[i] - h20_mean_256;
                var += d * d;
                if ((double) h20[i] > 1.0) hi++;
            }
            h20_std_256       = var > 0.0 ? std::sqrt(var / (double) cnt) : 0.0;
            h20_high_frac_256 = (double) hi / (double) cnt;
        }
        const double h20_slope      = h20_mean_256 - h20_mean_1024;
        const double h20_rel_peak   = h20_mean_256 / std::max((double) peak_h20, 0.1);
        const double clp_mean_256   = slice_mean(clp, 256);
        const double top1p_mean_256 = slice_mean(t1p, 256);
        double gap_mean_256         = 0.0;
        if (!gap.empty()) {
            const size_t off = gap.size() > 256 ? (gap.size() - 256) : 0;
            double s = 0.0;
            for (size_t i = off; i < gap.size(); ++i) {
                double v = (double) gap[i];
                if (v < 0.0) v = 0.0;
                if (v > 10.0) v = 10.0;
                s += v;
            }
            gap_mean_256 = s / (double) (gap.size() - off);
        }

        const double vals[24] = {
            log2_t, frac_64k, uniq1_512, uniq1_2048, uniq4_1024, uniq8_2048,
            max_rep8_1024, max_rep16_2048, max_rep24_2048,
            jacc1_adj, jacc1_max_past, jacc4_adj, jacc4_max_past, new_tok_rate_256,
            h20_mean_64, h20_mean_256, h20_mean_1024, h20_std_256, h20_slope,
            h20_rel_peak, h20_high_frac_256, clp_mean_256, top1p_mean_256, gap_mean_256
        };
        for (int i = 0; i < 24; ++i) out[i] = (float) vals[i];
    }
};

// ---------------------------------------------------------------------------
// R1-0 Opt-In Conditional Newline Wait-Fork Governor (Helios 1467c81 parity).
// Applies logit_bias (default -2.0) to {Wait, Hold} strictly after a newline
// token when step >= min_tokens (2048) and p_raw(Wait/Hold) < max_raw_prob (0.80),
// sparing high-conviction catches while suppressing low-conviction self-doubt forks.
// ---------------------------------------------------------------------------
struct WaitForkGovernorConfig {
    bool    enabled      = false;
    int32_t min_tokens   = 2048;
    float   max_raw_prob = 0.80f;
    float   logit_bias   = -2.0f;
};

struct WaitForkGovernorTelemetry {
    int32_t opportunities           = 0;
    int32_t interventions           = 0;
    int32_t spared_high_conviction  = 0;
};

struct WaitForkGovernor {
    WaitForkGovernorConfig      cfg;
    std::unordered_set<int32_t> newline_ids;
    std::vector<int32_t>        wait_ids;
    WaitForkGovernorTelemetry   tel;

    void reset(const WaitForkGovernorConfig & c,
               std::unordered_set<int32_t>    nl_ids,
               std::vector<int32_t>           w_ids) {
        cfg         = c;
        newline_ids = std::move(nl_ids);
        wait_ids    = std::move(w_ids);
        tel         = WaitForkGovernorTelemetry{};
    }

    // Mutates `logits[0..n_vocab)` in-place right before sampling when triggered.
    // Returns true if any Wait/Hold token was penalized.
    bool apply_to_logits(
            float   * logits,
            int32_t   n_vocab,
            int32_t   prev_tok,
            int32_t   think_step,
            bool      seen_close_think) {
        if (!cfg.enabled || seen_close_think || !logits || n_vocab <= 0 || wait_ids.empty()) {
            return false;
        }
        if (think_step < cfg.min_tokens) return false;
        if (newline_ids.find(prev_tok) == newline_ids.end()) return false;

        tel.opportunities++;

        float max_l = -1e30f;
        for (int32_t i = 0; i < n_vocab; ++i) {
            if (std::isfinite(logits[i]) && logits[i] > max_l) max_l = logits[i];
        }
        double sum_exp = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            if (std::isfinite(logits[i])) sum_exp += std::exp((double) logits[i] - (double) max_l);
        }
        const double lse = (double) max_l + std::log(std::max(sum_exp, 1e-30));

        // Compute aggregate raw probability across all Wait/Hold variants
        double p_wait_total = 0.0;
        for (int32_t wid : wait_ids) {
            if (wid >= 0 && wid < n_vocab && std::isfinite(logits[wid])) {
                p_wait_total += std::exp((double) logits[wid] - lse);
            }
        }
        if (p_wait_total <= 1e-6) return false;

        if (p_wait_total >= (double) cfg.max_raw_prob) {
            tel.spared_high_conviction++;
            return false;
        }

        for (int32_t wid : wait_ids) {
            if (wid >= 0 && wid < n_vocab && std::isfinite(logits[wid])) {
                logits[wid] += cfg.logit_bias;
            }
        }
        tel.interventions++;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Tier-3 Host RAM GDSF Eviction + 14 GiB Headroom Floor + Rolling 24h TBW Cap
// (Parity with Helios P0-2 stamped-H GDSF + selene SSD=OFF/TBW guardrail).
// ---------------------------------------------------------------------------
struct GdsfCandidate {
    std::string id;
    uint64_t    size_bytes   = 1;
    double      cost_ms      = 1.0;
    uint64_t    access_count = 1;
    double      stamped_h    = 0.0;
    bool        pinned       = false;
};

struct GdsfEvictionResult {
    std::vector<std::string> victim_ids;
    uint64_t                 freed_bytes = 0;
    double                   next_clock_h = 0.0;
};

inline double gdsf_priority(const GdsfCandidate & c) {
    const double sz = (double) std::max<uint64_t>(c.size_bytes, 1u);
    const double f  = (double) std::max<uint64_t>(c.access_count, 1u);
    const double cm = std::max(c.cost_ms, 0.1);
    return c.stamped_h + (f * cm) / sz;
}

inline GdsfEvictionResult select_gdsf_victims(
        const std::vector<GdsfCandidate> & candidates,
        double                             current_clock_h,
        uint64_t                           shortfall_bytes) {
    GdsfEvictionResult res{};
    res.next_clock_h = current_clock_h;
    if (shortfall_bytes == 0) return res;

    struct Scored {
        const GdsfCandidate * c;
        double prio;
    };
    std::vector<Scored> pool;
    pool.reserve(candidates.size());
    for (const auto & c : candidates) {
        if (c.pinned) continue;
        pool.push_back({&c, gdsf_priority(c)});
    }
    std::sort(pool.begin(), pool.end(), [](const Scored & a, const Scored & b) {
        if (a.prio != b.prio) return a.prio < b.prio;
        return a.c->id < b.c->id;
    });

    for (const auto & sc : pool) {
        res.victim_ids.push_back(sc.c->id);
        res.freed_bytes += sc.c->size_bytes;
        if (sc.prio > res.next_clock_h) {
            res.next_clock_h = sc.prio;
        }
        if (res.freed_bytes >= shortfall_bytes) break;
    }
    return res;
}

struct RollingTbwLedger {
    uint64_t cap_bytes = DEFAULT_TBW_24H_CAP_BYTES;
    std::deque<std::pair<double, uint64_t>> events; // (epoch_sec, bytes)

    void prune(double now_sec) {
        const double cutoff = now_sec - 86400.0;
        while (!events.empty() && events.front().first < cutoff) {
            events.pop_front();
        }
    }

    uint64_t total_24h_bytes(double now_sec) {
        prune(now_sec);
        uint64_t sum = 0;
        for (const auto & e : events) sum += e.second;
        return sum;
    }

    bool can_write(uint64_t n_bytes, double now_sec) {
        if (cap_bytes == 0) return false;
        return total_24h_bytes(now_sec) + n_bytes <= cap_bytes;
    }

    void record_write(uint64_t n_bytes, double now_sec) {
        prune(now_sec);
        if (n_bytes > 0) events.emplace_back(now_sec, n_bytes);
    }
};

inline uint64_t read_host_mem_available_bytes() {
#if defined(__linux__)
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            uint64_t kb = 0;
            if (std::sscanf(line.c_str(), "MemAvailable: %llu", (unsigned long long *) &kb) == 1) {
                return kb * 1024ULL;
            }
        }
    }
#endif
    // Fallback on non-Linux hosts where /proc/meminfo is unavailable
    return 64ULL * 1024ULL * 1024ULL * 1024ULL;
}

constexpr double GIB_BYTES = 1024.0 * 1024.0 * 1024.0;

inline uint64_t ram_floor_bytes_from_gib(double gib) {
    return (uint64_t) (std::max(0.0, gib) * GIB_BYTES);
}

// The floor when nobody gave one, as kvlink/host_memory.py works it out: 16 % of the total memory, to one decimal
// of a GiB, at most 14 GiB. 14 GiB when the total cannot be read (no /proc/meminfo outside Linux).
inline uint64_t host_ram_floor_bytes(const char * meminfo_path = "/proc/meminfo") {
    std::ifstream f(meminfo_path);
    std::string line;
    while (std::getline(f, line)) {
        unsigned long long kb = 0;
        if (std::sscanf(line.c_str(), "MemTotal: %llu", &kb) == 1 && kb > 0) {
            const double share_gib = 0.16 * ((double) kb / (1024.0 * 1024.0));
            return ram_floor_bytes_from_gib(std::min(14.0, std::round(share_gib * 10.0) / 10.0));
        }
    }
    return ram_floor_bytes_from_gib(14.0);
}

inline std::string ram_floor_message(uint64_t floor_bytes) {
    char msg[96];
    std::snprintf(msg, sizeof(msg), "host RAM headroom below %g GiB floor", (double) floor_bytes / GIB_BYTES);
    return msg;
}

} // namespace kvlink
