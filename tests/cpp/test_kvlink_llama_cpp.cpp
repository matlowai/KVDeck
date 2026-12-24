// SPDX-License-Identifier: Apache-2.0 OR MIT
// Zero-GPU C++17 unit test suite for KVLink llama.cpp Flare-parity modules:
//   - kvlink_kvb3_io.h (CRC32C, BLAKE2b-128, atomic KVB3 v3.0 write/read, O_DIRECT, 400/409, thread cap)
//   - kvlink_reasoning_guards.h (MicroLoopMLP, VERBATIM=24576, Phase-1 2k/4k, WaitForkGovernor, GDSF, TBW)
//   - kvlink_cuda_fastpath.h (portable no-CUDA stub contract)

#include "kvlink_kvb3_io.h"
#include "kvlink_reasoning_guards.h"
#include "../cuda/kvlink_cuda_fastpath.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static void test_crc32c_and_blake2b() {
    // 1. Standard RFC 3720 CRC32C check vector: "123456789" -> 0xE3069283
    const uint8_t vec[] = {'1','2','3','4','5','6','7','8','9'};
    const uint32_t c_tab = kvlink::crc32c_table_impl(vec, 9, 0);
    const uint32_t c_dyn = kvlink::crc32c(vec, 9, 0);
    assert(c_tab == 0xE3069283u);
    assert(c_dyn == 0xE3069283u);

    // Table vs dynamic (SSE4.2 / ARM64) bit-exact match across unaligned & multi-KB sizes
    std::vector<uint8_t> buf(16403);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = (uint8_t) ((i * 131 + 17) & 0xFFu);
    for (size_t len : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(63), size_t(4096), size_t(16403)}) {
        uint32_t a = kvlink::crc32c_table_impl(buf.data(), len, 0x12345678u);
        uint32_t b = kvlink::crc32c(buf.data(), len, 0x12345678u);
        assert(a == b);
    }

    // 2. BLAKE2b-128 exact RFC 7693 test vectors (verified against Python hashlib.blake2b(digest_size=16))
    uint8_t out[16];
    kvlink::blake2b_128_single(nullptr, 0, out);
    assert(kvlink::bytes16_to_hex(out) == "cae66941d9efbd404e4d88758ea67670");

    const uint8_t abc[] = {'a','b','c'};
    kvlink::blake2b_128_single(abc, 3, out);
    assert(kvlink::bytes16_to_hex(out) == "cf4ab791c62b8d2b2109c90275287816");

    // Multi-block streaming (> 128 bytes)
    std::vector<uint8_t> big(300, (uint8_t) 'A');
    kvlink::blake2b_128_single(big.data(), big.size(), out);
    kvlink::Blake2b st(16);
    st.update(big.data(), 73);
    st.update(big.data() + 73, 128);
    st.update(big.data() + 201, 99);
    uint8_t out2[16];
    st.finalize(out2);
    assert(std::memcmp(out, out2, 16) == 0);
    std::cout << "[PASS] test_crc32c_and_blake2b\n";
}

static void test_epyc_thread_cap_and_portable_cuda_stub() {
    // Must NEVER exceed 8 by default even on 64-core EPYC 9554!
    unsetenv("KVLINK_THREADS");
    unsetenv("OMP_NUM_THREADS");
    int t_def = kvlink::brick_threads(8);
    assert(t_def >= 1 && t_def <= 8);

    setenv("OMP_NUM_THREADS", "4", 1);
    assert(kvlink::brick_threads(8) == 4);

    setenv("OMP_NUM_THREADS", "64", 1);
    assert(kvlink::brick_threads(8) <= 8); // default cap protects EPYC!
    unsetenv("OMP_NUM_THREADS");

    // Without KVLINK_ENABLE_CUDA, portable stub compiles & returns false cleanly
    kvlink_cuda_device_caps caps{};
    assert(!kvlink_cuda_query_caps(&caps));
    assert(!caps.available);
    assert(!kvlink_cuda_compose_gdn_f32(nullptr, nullptr, 0, nullptr, 0, nullptr));
    assert(!kvlink_cuda_shift_k_span_q8_0(nullptr, 0, 0, 0, 0, 0, 0, 0.0f, 0.0f, KVLINK_ROPE_NEOX, nullptr));
    std::cout << "[PASS] test_epyc_thread_cap_and_portable_cuda_stub\n";
}

static void test_kvb3_write_read_fail_closed_and_odirect(const std::string & export_path = "") {
    const std::string path = export_path.empty() ? "/tmp/test_kvlink_cpp_unit.kvb3" : export_path;
    const std::vector<int32_t> tokens = {101, 102, 103, 104};
    std::vector<uint8_t> k_l3(4 * 64, 0x2A), v_l3(4 * 64, 0x3B), idx_l3(4 * 32, 0x4C);
    std::vector<uint8_t> k_l7(4 * 64, 0x5D), v_l7(4 * 64, 0x6E), idx_l7(4 * 32, 0x7F);
    std::vector<float>   recr_b_l0(16, 1.5f);

    kvlink::Kvb3WriteMeta meta{};
    meta.encoding_id     = kvlink::KVB3_ENCODING_LLAMA;
    meta.n_tokens        = 4;
    meta.align_tokens    = 4;
    meta.orig_pos_offset = 512;
    meta.idx_k_first     = true;
    kvlink::blake2b_128_single((const uint8_t *) "qwen4-test", 10, meta.model_arch_id);
    kvlink::blake2b_128_single((const uint8_t *) "primer-v1", 9, meta.primer_hash);
    kvlink::blake2b_128_single((const uint8_t *) "params-v1", 9, meta.params_hash);
    kvlink::blake2b_128_single((const uint8_t *) "file-v1", 7, meta.content_hash);

    std::vector<kvlink::Kvb3SectionInput> secs;
    secs.push_back({kvlink::KVB3_SEC_TOKENS, 0xFFFF, 0, 0, 4, 1, 4, (const uint8_t *) tokens.data(), tokens.size() * 4, {}});
    // Deliberately push ATTN before IDX to verify order_sections_idx_k_first reorders IDX_K contiguously first!
    secs.push_back({kvlink::KVB3_SEC_ATTN_K, 3, 8, 0, 64, 1, 4, k_l3.data(), k_l3.size(), {}});
    secs.push_back({kvlink::KVB3_SEC_ATTN_V, 3, 8, 0, 64, 1, 4, v_l3.data(), v_l3.size(), {}});
    secs.push_back({kvlink::KVB3_SEC_ATTN_K, 7, 8, 0, 64, 1, 4, k_l7.data(), k_l7.size(), {}});
    secs.push_back({kvlink::KVB3_SEC_ATTN_V, 7, 8, 0, 64, 1, 4, v_l7.data(), v_l7.size(), {}});
    secs.push_back({kvlink::KVB3_SEC_IDX_K,  3, 8, 0, 32, 1, 4, idx_l3.data(), idx_l3.size(), {}});
    secs.push_back({kvlink::KVB3_SEC_IDX_K,  7, 8, 0, 32, 1, 4, idx_l7.data(), idx_l7.size(), {}});
    kvlink::Kvb3SectionInput s_rb{kvlink::KVB3_SEC_RECR_B, 0, 0, 0, (uint32_t) (recr_b_l0.size() * 4), 4, 1, (const uint8_t *) recr_b_l0.data(), recr_b_l0.size() * 4, {}};
    uint32_t sd = 2, hv = 4, hk = 2;
    std::memcpy(s_rb.reserved + 0, &sd, 4);
    std::memcpy(s_rb.reserved + 4, &hv, 4);
    std::memcpy(s_rb.reserved + 8, &hk, 4);
    secs.push_back(s_rb);

    uint64_t written = 0;
    std::string err;
    assert(kvlink::write_kvb3_atomic(path.c_str(), secs, meta, &written, &err));
    assert(written >= 4096 * 3 && (written % 4096) == 0);

    kvlink::AlignedReadSlab slab;
    uint8_t * ptr = nullptr;
    size_t fsize = 0;
    std::string io_mode;
    assert(kvlink::read_file_into_slab_fast(path.c_str(), slab, ptr, fsize, io_mode, true, 4));
    assert(fsize == written);

    // 1. Valid fail-closed 4-tuple check passes
    kvlink::Kvb3IdentityCheck good_id{};
    good_id.require_identity = true;
    good_id.encoding_id      = kvlink::KVB3_ENCODING_LLAMA;
    good_id.check_model_arch = true;
    good_id.check_primer     = true;
    good_id.check_params     = true;
    std::memcpy(good_id.model_arch_id, meta.model_arch_id, 16);
    std::memcpy(good_id.primer_hash,   meta.primer_hash,   16);
    std::memcpy(good_id.params_hash,   meta.params_hash,   16);

    kvlink::Kvb3SuperblockWire sb{};
    std::vector<kvlink::Kvb3SectionWire> out_secs;
    kvlink::Kvb3LoadTelemetry tel{};
    assert(kvlink::validate_kvb3_buffer(ptr, fsize, good_id, sb, out_secs, tel));
    assert(tel.status == kvlink::KVB3_STATUS_OK);
    assert(tel.header_crc_ok && tel.payload_hash_ok && tel.identity_ok);
    assert(tel.idx_k_contiguous && tel.idx_k_layers == 2 && tel.idx_k_bytes == 8192);
    assert(tel.orig_pos_offset == 512);

    // 2. Wrong primer_hash -> distinct KVB3_STATUS_IDENTITY_MISMATCH (HTTP 409)
    kvlink::Kvb3IdentityCheck bad_id = good_id;
    bad_id.primer_hash[0] ^= 0xFFu;
    kvlink::Kvb3LoadTelemetry tel_bad_id{};
    assert(!kvlink::validate_kvb3_buffer(ptr, fsize, bad_id, sb, out_secs, tel_bad_id));
    assert(tel_bad_id.status == kvlink::KVB3_STATUS_IDENTITY_MISMATCH);

    // 3. Single flipped payload byte -> distinct KVB3_STATUS_CORRUPT (HTTP 400)
    std::vector<uint8_t> corrupt(ptr, ptr + fsize);
    corrupt[out_secs[0].offset] ^= 0x01u;
    kvlink::Kvb3LoadTelemetry tel_corrupt{};
    assert(!kvlink::validate_kvb3_buffer(corrupt.data(), corrupt.size(), good_id, sb, out_secs, tel_corrupt));
    assert(tel_corrupt.status == kvlink::KVB3_STATUS_CORRUPT);

    if (export_path.empty()) std::remove(path.c_str());
    std::cout << "[PASS] test_kvb3_write_read_fail_closed_and_odirect (io_mode=" << io_mode << ")\n";
}

static void test_reasoning_guards_and_wait_governor() {
    // 1. Entropy H_top20 on uniform 4-way logits == ln(4)
    float logits[8] = {0.0f, 0.0f, 0.0f, 0.0f, -100.0f, -100.0f, -100.0f, -100.0f};
    float h20 = 0, clp = 0, t1p = 0, gap = 0;
    kvlink::compute_logits_top20_stats(logits, 8, 0, h20, clp, t1p, gap);
    assert(std::fabs(h20 - std::log(4.0f)) < 1e-4f);
    assert(std::fabs(t1p - 0.25f) < 1e-4f);

    // 2. Phase-1 2k & 4k early warning checkpoints + VERBATIM_MIN_TOKENS = 24,576
    kvlink::MicroLoopMonitor mon;
    mon.reset(nullptr);
    for (int i = 0; i < 4096; ++i) {
        bool fired = mon.observe(100 + (i % 97), 0.75f, -0.5f, 0.6f, 0.4f);
        assert(!fired); // never fires verbatim before 24,576!
    }
    assert(mon.tel.has_phase1_2k && mon.tel.has_phase1_4k);
    assert(std::fabs(mon.tel.phase1_h20_2k - 0.75f) < 1e-4f);
    assert(mon.tel.phase1_nov8_2k > 0.0f);

    // 3. R1-0 WaitForkGovernor: suppresses low-conviction Wait (<0.80) after '\n', spares high-conviction (>=0.80)
    kvlink::WaitForkGovernor gov;
    kvlink::WaitForkGovernorConfig cfg{};
    cfg.enabled = true; cfg.min_tokens = 2048; cfg.max_raw_prob = 0.80f; cfg.logit_bias = -2.0f;
    gov.reset(cfg, {198}, {5});

    // Low-conviction case: Wait (idx 5) has p_raw ~ 0.50 -> MUST penalize by -2.0!
    float lg_low[8] = {0.0f, -50.0f, -50.0f, -50.0f, -50.0f, 0.0f, -50.0f, -50.0f};
    assert(!gov.apply_to_logits(lg_low, 8, 198, 1000, false)); // t < 2048 -> skip
    assert(!gov.apply_to_logits(lg_low, 8, 42,  2500, false)); // prev != '\n' -> skip
    assert(!gov.apply_to_logits(lg_low, 8, 198, 2500, true));  // after </think> -> skip
    assert(gov.apply_to_logits(lg_low, 8, 198, 2500, false));  // fires!
    assert(std::fabs(lg_low[5] - (-2.0f)) < 1e-5f);
    assert(gov.tel.interventions == 1 && gov.tel.spared_high_conviction == 0);

    // High-conviction case: Wait (idx 5) has p_raw > 0.95 -> MUST spare!
    float lg_hi[8] = {0.0f, -50.0f, -50.0f, -50.0f, -50.0f, 4.0f, -50.0f, -50.0f};
    assert(!gov.apply_to_logits(lg_hi, 8, 198, 2600, false));
    assert(std::fabs(lg_hi[5] - 4.0f) < 1e-5f);
    assert(gov.tel.spared_high_conviction == 1);
    std::cout << "[PASS] test_reasoning_guards_and_wait_governor\n";
}

static void test_gdsf_and_tbw_policy() {
    std::vector<kvlink::GdsfCandidate> cands = {
        {"cheap_big", 1000, 1.0, 1, 0.0, false},  // prio = 0.001 (evict first!)
        {"hot_small",  100, 5.0, 4, 0.0, false},  // prio = 0.200
        {"pinned",    1000, 0.1, 1, 0.0, true},   // pinned (never evict!)
    };
    auto ev = kvlink::select_gdsf_victims(cands, 0.0, 500);
    assert(ev.victim_ids.size() == 1 && ev.victim_ids[0] == "cheap_big");
    assert(ev.freed_bytes == 1000);
    assert(ev.next_clock_h > 0.0);

    kvlink::RollingTbwLedger led;
    led.cap_bytes = 1000;
    assert(led.can_write(600, 100000.0));
    led.record_write(600, 100000.0);
    assert(!led.can_write(500, 100010.0)); // 600 + 500 > 1000 -> 429!
    assert(led.can_write(500, 100000.0 + 86401.0)); // aged out after 24h!
    std::cout << "[PASS] test_gdsf_and_tbw_policy\n";
}

static void test_host_ram_floor() {
    const double GiB = kvlink::GIB_BYTES;
    const std::string path = "test_ram_floor_meminfo.tmp";
    // MemTotal in kB as 8, 16, 32 and 92 GB computers report it: 16 % to one decimal, at most 14 GiB
    const struct { const char * total_kb; double floor_gib; } cases[] = {
        {"8100000", 1.2}, {"16374000", 2.5}, {"32780000", 5.0}, {"96154000", 14.0}, {"263000000", 14.0},
        {"0", 14.0}, {"many", 14.0},
    };
    for (const auto & c : cases) {
        {
            std::ofstream f(path, std::ios::trunc);
            f << "MemTotal: " << c.total_kb << " kB\nMemAvailable: 1 kB\n";
        }
        assert(kvlink::host_ram_floor_bytes(path.c_str()) == (uint64_t) (c.floor_gib * GiB));
    }
    std::remove(path.c_str());
    assert(kvlink::host_ram_floor_bytes(path.c_str()) == (uint64_t) (14.0 * GiB)); // nothing to read

    // What a person says is taken exactly, fractions and 0 included
    assert(kvlink::ram_floor_bytes_from_gib(2.5) == 2684354560ULL);
    assert(kvlink::ram_floor_bytes_from_gib(0.0) == 0ULL);
    assert(kvlink::ram_floor_bytes_from_gib(-1.0) == 0ULL);
    assert(kvlink::ram_floor_message(kvlink::ram_floor_bytes_from_gib(2.5)) == "host RAM headroom below 2.5 GiB floor");
    assert(kvlink::ram_floor_message(kvlink::ram_floor_bytes_from_gib(14.0)) == "host RAM headroom below 14 GiB floor");
    assert(kvlink::ram_floor_message(0) == "host RAM headroom below 0 GiB floor");
    std::cout << "[PASS] test_host_ram_floor\n";
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::string(argv[1]) == "--export-kvb3") {
        test_kvb3_write_read_fail_closed_and_odirect(argv[2]);
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--verify-kvb3") {
        kvlink::AlignedReadSlab slab;
        uint8_t * ptr = nullptr;
        size_t fsize = 0;
        std::string io_mode;
        if (!kvlink::read_file_into_slab_fast(argv[2], slab, ptr, fsize, io_mode, true, 4)) return 2;
        kvlink::Kvb3IdentityCheck no_check{};
        kvlink::Kvb3SuperblockWire sb{};
        std::vector<kvlink::Kvb3SectionWire> secs;
        kvlink::Kvb3LoadTelemetry tel{};
        if (!kvlink::validate_kvb3_buffer(ptr, fsize, no_check, sb, secs, tel)) return 3;
        return 0;
    }
    test_crc32c_and_blake2b();
    test_epyc_thread_cap_and_portable_cuda_stub();
    test_kvb3_write_read_fail_closed_and_odirect();
    test_reasoning_guards_and_wait_governor();
    test_host_ram_floor();
    test_gdsf_and_tbw_policy();
    std::cout << "ALL_CPP_TESTS_PASSED\n";
    return 0;
}
