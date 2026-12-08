#pragma once
// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// Portable KVB3 v3.0 container I/O, Castagnoli CRC32C, RFC 7693 BLAKE2b-128,
// O_DIRECT parallel pread with automatic buffered fallback, and EPYC-safe
// CPU thread-capping helpers.
//
// Wire-format parity with:
//   - kvlink/kvb_format.py
//   - hyperflare-inference/helios/src/kvlink/kvb3.rs
//
// Zero external library dependencies (standard C++17 + POSIX on Linux/Unix).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__unix__)
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
#include <nmmintrin.h>
#endif
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace kvlink {

static constexpr size_t   KVB3_ALIGN              = 4096u;
static constexpr uint16_t KVB3_VERSION_MAJOR      = 3u;
static constexpr uint16_t KVB3_VERSION_MINOR      = 0u;
static constexpr uint32_t KVB3_ENCODING_LLAMA     = 1u;
static constexpr uint32_t KVB3_ENCODING_FLARE_FP8 = 2u;
static constexpr uint16_t KVB3_SEC_FLAG_OPTIONAL  = 1u << 0;

enum Kvb3SectionKind : uint16_t {
    KVB3_SEC_TOKENS        = 1,
    KVB3_SEC_ATTN_K        = 2,
    KVB3_SEC_ATTN_V        = 3,
    KVB3_SEC_ATTN_KV_GROUP = 4,
    KVB3_SEC_IDX_K         = 5,
    KVB3_SEC_RECR_B        = 6,
    KVB3_SEC_RECR_A        = 7,
    KVB3_SEC_RECR_R        = 8,
    KVB3_SEC_PLE_P         = 9,
    KVB3_SEC_HOT_GROUPS    = 10,
};

enum Kvb3LoadStatus : int32_t {
    KVB3_STATUS_OK                = 0,
    KVB3_STATUS_IO_ERROR          = 1,
    KVB3_STATUS_CORRUPT           = 2, // maps to HTTP 400
    KVB3_STATUS_IDENTITY_MISMATCH = 3, // maps to HTTP 409
};

// ---------------------------------------------------------------------------
// EPYC-safe thread cap: honors KVLINK_THREADS or OMP_NUM_THREADS, default 8.
// Never silently spawns 32/64 threads on high-core-count CPUs.
// ---------------------------------------------------------------------------
inline int brick_threads(int default_cap = 8) {
    auto parse_env = [](const char * name) -> int {
        const char * val = std::getenv(name);
        if (!val || !*val) return 0;
        char * end = nullptr;
        long parsed = std::strtol(val, &end, 10);
        if (end == val || parsed <= 0) return 0;
        return (int) std::min<long>(parsed, 64L);
    };

    const int explicit_kv = parse_env("KVLINK_THREADS");
    const int omp_env     = parse_env("OMP_NUM_THREADS");
    unsigned hc           = std::thread::hardware_concurrency();
    if (hc == 0) hc = (unsigned) default_cap;

    if (explicit_kv > 0) {
        return std::max(1, std::min<int>(explicit_kv, (int) hc));
    }
    int cap = std::max(1, default_cap);
    if (omp_env > 0) {
        cap = std::min(cap, omp_env);
    }
    return std::max(1, std::min<int>(cap, (int) hc));
}

// ---------------------------------------------------------------------------
// Castagnoli CRC32C (0x82F63B78): runtime SSE4.2 / ARM64 / portable table.
// ---------------------------------------------------------------------------
inline uint32_t crc32c_table_impl(const uint8_t * data, size_t len, uint32_t seed = 0) {
    static uint32_t tbl[256];
    static std::once_flag once;
    std::call_once(once, []() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
            }
            tbl[i] = c;
        }
    });
    uint32_t crc = ~seed;
    for (size_t i = 0; i < len; ++i) {
        crc = tbl[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("sse4.2")))
inline uint32_t crc32c_sse42_impl(const uint8_t * data, size_t len, uint32_t seed = 0) {
    uint64_t crc = ~seed;
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t v = 0;
        std::memcpy(&v, data + i, 8);
        crc = _mm_crc32_u64(crc, v);
        i += 8;
    }
    uint32_t crc32 = (uint32_t) crc;
    while (i < len) {
        crc32 = _mm_crc32_u8(crc32, data[i]);
        ++i;
    }
    return ~crc32;
}
#endif

inline uint32_t crc32c(const uint8_t * data, size_t len, uint32_t seed = 0) {
    if (!data || len == 0) return seed;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_sse42 = []() {
#if defined(__SSE4_2__)
        return true;
#else
        return __builtin_cpu_supports("sse4.2") != 0;
#endif
    }();
    if (has_sse42) {
        return crc32c_sse42_impl(data, len, seed);
    }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    uint32_t crc = ~seed;
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t v = 0;
        std::memcpy(&v, data + i, 8);
        crc = __crc32cd(crc, v);
        i += 8;
    }
    while (i < len) {
        crc = __crc32cb(crc, data[i]);
        ++i;
    }
    return ~crc;
#endif
    return crc32c_table_impl(data, len, seed);
}

// ---------------------------------------------------------------------------
// Portable RFC 7693 BLAKE2b (streaming, arbitrary outlen 1..64; used at 16 B).
// Bit-exact with Python hashlib.blake2b(digest_size=16) and Rust Blake2b<U16>.
// ---------------------------------------------------------------------------
class Blake2b {
public:
    explicit Blake2b(size_t outlen = 16) : outlen_(outlen) {
        static constexpr uint64_t IV[8] = {
            0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
            0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
            0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
            0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
        };
        for (int i = 0; i < 8; ++i) h_[i] = IV[i];
        h_[0] ^= 0x01010000ULL ^ (uint64_t) (outlen_ & 0xFFu);
        t_[0] = 0;
        t_[1] = 0;
        buflen_ = 0;
    }

    void update(const uint8_t * in, size_t inlen) {
        if (!in || inlen == 0) return;
        size_t pos = 0;
        while (pos < inlen) {
            if (buflen_ == 128) {
                increment_counter(128);
                compress(false);
                buflen_ = 0;
            }
            const size_t take = std::min<size_t>(128 - buflen_, inlen - pos);
            std::memcpy(buf_ + buflen_, in + pos, take);
            buflen_ += take;
            pos += take;
        }
    }

    void finalize(uint8_t * out) {
        increment_counter(buflen_);
        if (buflen_ < 128) {
            std::memset(buf_ + buflen_, 0, 128 - buflen_);
        }
        compress(true);
        uint8_t full[64];
        for (int i = 0; i < 8; ++i) {
            store_le64(full + i * 8, h_[i]);
        }
        std::memcpy(out, full, outlen_);
    }

private:
    static inline uint64_t rotr64(uint64_t w, unsigned c) {
        return (w >> c) | (w << (64u - c));
    }

    static inline uint64_t load_le64(const uint8_t * p) {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= ((uint64_t) p[i]) << (8 * i);
        }
        return v;
    }

    static inline void store_le64(uint8_t * p, uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            p[i] = (uint8_t) ((v >> (8 * i)) & 0xFFu);
        }
    }

    void increment_counter(uint64_t inc) {
        t_[0] += inc;
        if (t_[0] < inc) {
            t_[1] += 1;
        }
    }

    void compress(bool is_last) {
        static constexpr uint64_t IV[8] = {
            0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
            0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
            0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
            0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
        };
        static constexpr uint8_t SIGMA[12][16] = {
            {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15 },
            { 14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3 },
            { 11,  8, 12,  0,  5,  2, 15, 13, 10, 14,  3,  6,  7,  1,  9,  4 },
            {  7,  9,  3,  1, 13, 12, 11, 14,  2,  6,  5, 10,  4,  0, 15,  8 },
            {  9,  0,  5,  7,  2,  4, 10, 15, 14,  1, 11, 12,  6,  8,  3, 13 },
            {  2, 12,  6, 10,  0, 11,  8,  3,  4, 13,  7,  5, 15, 14,  1,  9 },
            { 12,  5,  1, 15, 14, 13,  4, 10,  0,  7,  6,  3,  9,  2,  8, 11 },
            { 13, 11,  7, 14, 12,  1,  3,  9,  5,  0, 15,  4,  8,  6,  2, 10 },
            {  6, 15, 14,  9, 11,  3,  0,  8, 12,  2, 13,  7,  1,  4, 10,  5 },
            { 10,  2,  8,  4,  7,  6,  1,  5, 15, 11,  9, 14,  3, 12, 13,  0 },
            {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15 },
            { 14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3 },
        };

        uint64_t m[16];
        for (int i = 0; i < 16; ++i) {
            m[i] = load_le64(buf_ + i * 8);
        }

        uint64_t v[16];
        for (int i = 0; i < 8; ++i) {
            v[i]     = h_[i];
            v[i + 8] = IV[i];
        }
        v[12] ^= t_[0];
        v[13] ^= t_[1];
        if (is_last) {
            v[14] = ~v[14];
        }

        auto G = [&](int a, int b, int c, int d, uint64_t x, uint64_t y) {
            v[a] = v[a] + v[b] + x;
            v[d] = rotr64(v[d] ^ v[a], 32);
            v[c] = v[c] + v[d];
            v[b] = rotr64(v[b] ^ v[c], 24);
            v[a] = v[a] + v[b] + y;
            v[d] = rotr64(v[d] ^ v[a], 16);
            v[c] = v[c] + v[d];
            v[b] = rotr64(v[b] ^ v[c], 63);
        };

        for (int r = 0; r < 12; ++r) {
            const uint8_t * s = SIGMA[r];
            G(0, 4,  8, 12, m[s[ 0]], m[s[ 1]]);
            G(1, 5,  9, 13, m[s[ 2]], m[s[ 3]]);
            G(2, 6, 10, 14, m[s[ 4]], m[s[ 5]]);
            G(3, 7, 11, 15, m[s[ 6]], m[s[ 7]]);
            G(0, 5, 10, 15, m[s[ 8]], m[s[ 9]]);
            G(1, 6, 11, 12, m[s[10]], m[s[11]]);
            G(2, 7,  8, 13, m[s[12]], m[s[13]]);
            G(3, 4,  9, 14, m[s[14]], m[s[15]]);
        }

        for (int i = 0; i < 8; ++i) {
            h_[i] = h_[i] ^ v[i] ^ v[i + 8];
        }
    }

    size_t   outlen_;
    uint64_t h_[8];
    uint64_t t_[2];
    uint8_t  buf_[128];
    size_t   buflen_;
};

inline void blake2b_128_single(const uint8_t * data, size_t len, uint8_t out16[16]) {
    Blake2b ctx(16);
    ctx.update(data, len);
    ctx.finalize(out16);
}

inline std::string bytes16_to_hex(const uint8_t b[16]) {
    static constexpr char HEX[] = "0123456789abcdef";
    std::string out(32, '0');
    for (int i = 0; i < 16; ++i) {
        out[2 * i]     = HEX[(b[i] >> 4) & 0xFu];
        out[2 * i + 1] = HEX[b[i] & 0xFu];
    }
    return out;
}

inline bool hex_to_bytes16(const std::string & hex, uint8_t out[16]) {
    if (hex.size() != 32) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (int i = 0; i < 16; ++i) {
        int hi = nib(hex[2 * i]);
        int lo = nib(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = (uint8_t) ((hi << 4) | lo);
    }
    return true;
}

inline bool is_all_zero16(const uint8_t b[16]) {
    for (int i = 0; i < 16; ++i) {
        if (b[i] != 0) return false;
    }
    return true;
}

inline size_t align_up_4k(size_t n) {
    return (n + KVB3_ALIGN - 1u) & ~(KVB3_ALIGN - 1u);
}

// ---------------------------------------------------------------------------
// Wire structs (bit-exact with Python kvb_format.py & Rust helios/kvb3.rs).
// ---------------------------------------------------------------------------
#pragma pack(push, 1)
struct Kvb3SuperblockWire {
    char     magic[8];          // "KVB3\0\0\0\0"
    uint16_t version_major;     // 3
    uint16_t version_minor;     // 0
    uint32_t header_crc32c;
    uint64_t file_bytes;
    uint64_t table_offset;      // 4096
    uint32_t section_count;
    uint32_t encoding_id;       // 1 = llama.cpp GGML, 2 = Flare KVB2-FP8
    uint32_t n_tokens;
    uint32_t align_tokens;
    uint32_t orig_pos_offset;
    uint32_t flags;
    uint8_t  model_arch_id[16];
    uint8_t  primer_hash[16];
    uint8_t  params_hash[16];
    uint8_t  content_hash[16];
    uint8_t  payload_hash[16];
    uint8_t  pad[4096 - 136];
};
static_assert(sizeof(Kvb3SuperblockWire) == 4096, "Kvb3SuperblockWire must be 4096 bytes");

struct Kvb3SectionWire {
    uint16_t kind;
    uint16_t layer;
    uint16_t dtype;
    uint16_t flags;
    uint32_t row_bytes;
    uint32_t row_tokens;
    uint64_t rows;
    uint64_t offset;
    uint64_t bytes;
    uint32_t crc32c;
    uint8_t  reserved[20];
};
static_assert(sizeof(Kvb3SectionWire) == 64, "Kvb3SectionWire must be 64 bytes");
#pragma pack(pop)

struct Kvb3SectionInput {
    uint16_t kind       = 0;
    uint16_t layer      = 0xFFFFu;
    uint16_t dtype      = 0;
    uint16_t flags      = 0;
    uint32_t row_bytes  = 0;
    uint32_t row_tokens = 1;
    uint64_t rows       = 0;
    const uint8_t * data = nullptr;
    size_t          bytes = 0;
    uint8_t  reserved[20] = {};
};

struct Kvb3IdentityCheck {
    bool     require_identity = false;
    uint32_t encoding_id      = 0; // 0 = unchecked
    bool     check_model_arch = false;
    bool     check_primer     = false;
    bool     check_params     = false;
    uint8_t  model_arch_id[16] = {};
    uint8_t  primer_hash[16]   = {};
    uint8_t  params_hash[16]   = {};
};

struct Kvb3WriteMeta {
    uint32_t encoding_id     = KVB3_ENCODING_LLAMA;
    uint32_t n_tokens        = 0;
    uint32_t align_tokens    = 4;
    uint32_t orig_pos_offset = 0;
    uint32_t flags           = 0;
    bool     idx_k_first     = true;
    uint8_t  model_arch_id[16] = {};
    uint8_t  primer_hash[16]   = {};
    uint8_t  params_hash[16]   = {};
    uint8_t  content_hash[16]  = {};
};

struct Kvb3LoadTelemetry {
    Kvb3LoadStatus status       = KVB3_STATUS_OK;
    std::string    error_msg;
    std::string    io_mode      = "buffered";
    uint64_t       file_bytes   = 0;
    double         read_ms      = 0.0;
    double         verify_ms    = 0.0;
    bool           header_crc_ok = false;
    bool           payload_hash_ok = false;
    bool           identity_ok  = true;
    bool           idx_k_contiguous = false;
    uint64_t       idx_k_offset = 0;
    uint64_t       idx_k_bytes  = 0;
    uint32_t       idx_k_layers = 0;
    uint32_t       encoding_id  = 0;
    uint32_t       n_tokens     = 0;
    uint32_t       align_tokens = 0;
    uint32_t       orig_pos_offset = 0;
    uint8_t        model_arch_id[16] = {};
    uint8_t        primer_hash[16]   = {};
    uint8_t        params_hash[16]   = {};
    uint8_t        content_hash[16]  = {};
    uint8_t        payload_hash[16]  = {};
};

inline uint8_t idx_k_first_rank(uint16_t kind) {
    switch (kind) {
        case KVB3_SEC_TOKENS:        return 0;
        case KVB3_SEC_IDX_K:         return 1;
        case KVB3_SEC_HOT_GROUPS:    return 2;
        case KVB3_SEC_ATTN_K:        return 3;
        case KVB3_SEC_ATTN_V:        return 4;
        case KVB3_SEC_ATTN_KV_GROUP: return 5;
        case KVB3_SEC_RECR_B:        return 6;
        case KVB3_SEC_RECR_A:        return 7;
        case KVB3_SEC_RECR_R:        return 8;
        case KVB3_SEC_PLE_P:         return 9;
        default:                     return 99;
    }
}

inline void order_sections_idx_k_first(std::vector<Kvb3SectionInput> & secs) {
    std::stable_sort(secs.begin(), secs.end(), [](const Kvb3SectionInput & a, const Kvb3SectionInput & b) {
        const uint8_t ra = idx_k_first_rank(a.kind);
        const uint8_t rb = idx_k_first_rank(b.kind);
        if (ra != rb) return ra < rb;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.kind < b.kind;
    });
}

// ---------------------------------------------------------------------------
// Reusable 4 KiB-aligned staging slab + portable O_DIRECT parallel pread.
// Automatically falls back to buffered pread on tmpfs / non-Linux / unaligned.
// ---------------------------------------------------------------------------
struct AlignedReadSlab {
    std::mutex mu;
    uint8_t * ptr = nullptr;
    size_t    cap = 0;

    ~AlignedReadSlab() {
        if (ptr) std::free(ptr);
    }

    bool ensure(size_t need) {
        const size_t aligned = align_up_4k(std::max<size_t>(need, KVB3_ALIGN));
        if (aligned <= cap && ptr) return true;
        void * p = nullptr;
#if defined(__linux__) || defined(__unix__)
        if (posix_memalign(&p, KVB3_ALIGN, aligned) != 0) return false;
#else
        p = std::malloc(aligned);
        if (!p) return false;
#endif
        if (ptr) std::free(ptr);
        ptr = static_cast<uint8_t *>(p);
        cap = aligned;
        // Pre-fault pages once when growing slab so subsequent reads avoid minor faults
        for (size_t off = 0; off < aligned; off += KVB3_ALIGN) {
            ptr[off] = 0;
        }
        return true;
    }
};

inline bool read_file_into_slab_fast(
        const char      * path,
        AlignedReadSlab & slab,
        uint8_t        *& out_ptr,
        size_t          & out_size,
        std::string     & out_io_mode,
        bool              allow_o_direct = true,
        int               max_io_threads = 4) {
    if (!path || !*path) return false;
#if defined(__linux__)
    int fd = -1;
    bool using_direct = false;
    if (allow_o_direct) {
        fd = ::open(path, O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            using_direct = true;
        }
    }
    if (fd < 0) {
        fd = ::open(path, O_RDONLY);
        using_direct = false;
    }
    if (fd < 0) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return false;
    }
    const size_t fsize = (size_t) st.st_size;
    // O_DIRECT requires file size multiple of 4 KiB (all KVB3 files satisfy this; KVB1 falls back cleanly).
    if (using_direct && (fsize % KVB3_ALIGN) != 0) {
        ::close(fd);
        fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        using_direct = false;
    }
    if (!slab.ensure(fsize)) {
        ::close(fd);
        return false;
    }

    auto read_range = [&](size_t start, size_t len) -> bool {
        size_t done = 0;
        while (done < len) {
            ssize_t r = ::pread(fd, slab.ptr + start + done, len - done, (off_t) (start + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += (size_t) r;
        }
        return true;
    };

    bool ok = true;
    const size_t chunk_sz = 4u * 1024u * 1024u; // 4 MiB aligned slices
    const int io_threads = std::max(1, std::min<int>(max_io_threads, std::min(brick_threads(8), 4)));
    if (using_direct && io_threads > 1 && fsize >= chunk_sz * 2) {
        const size_t n_chunks = (fsize + chunk_sz - 1u) / chunk_sz;
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        const int nt = (int) std::min<size_t>((size_t) io_threads, n_chunks);
        std::vector<std::thread> workers;
        workers.reserve(nt);
        for (int t = 0; t < nt; ++t) {
            workers.emplace_back([&]() {
                while (!failed.load(std::memory_order_relaxed)) {
                    size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= n_chunks) break;
                    const size_t off = idx * chunk_sz;
                    const size_t len = std::min(chunk_sz, fsize - off);
                    if (!read_range(off, len)) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
            });
        }
        for (auto & w : workers) w.join();
        ok = !failed.load();
    } else {
        ok = read_range(0, fsize);
    }

    // If O_DIRECT failed (e.g. tmpfs / unsupported FS quirk), fall back cleanly to buffered pread.
    if (!ok && using_direct) {
        ::close(fd);
        fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        using_direct = false;
        ok = read_range(0, fsize);
    }
    ::close(fd);
    if (!ok) return false;
    out_ptr     = slab.ptr;
    out_size    = fsize;
    out_io_mode = using_direct ? "o_direct" : "buffered";
    return true;
#elif defined(__unix__)
    (void) allow_o_direct;
    (void) max_io_threads;
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return false;
    }
    const size_t fsize = (size_t) st.st_size;
    if (!slab.ensure(fsize)) {
        ::close(fd);
        return false;
    }
    size_t done = 0;
    while (done < fsize) {
        ssize_t r = ::pread(fd, slab.ptr + done, fsize - done, (off_t) done);
        if (r <= 0) {
            ::close(fd);
            return false;
        }
        done += (size_t) r;
    }
    ::close(fd);
    out_ptr     = slab.ptr;
    out_size    = fsize;
    out_io_mode = "buffered";
    return true;
#else
    (void) allow_o_direct;
    (void) max_io_threads;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = f.tellg();
    if (sz <= 0) return false;
    f.seekg(0);
    if (!slab.ensure((size_t) sz)) return false;
    if (!f.read(reinterpret_cast<char *>(slab.ptr), sz)) return false;
    out_ptr     = slab.ptr;
    out_size    = (size_t) sz;
    out_io_mode = "buffered";
    return true;
#endif
}

// ---------------------------------------------------------------------------
// Atomic KVB3 v3.0 writer (`tmp -> fsync -> superblock commit -> fsync -> rename`).
// ---------------------------------------------------------------------------
inline bool write_kvb3_atomic(
        const char                      * path,
        std::vector<Kvb3SectionInput>     sections,
        const Kvb3WriteMeta             & meta,
        uint64_t                        * out_bytes = nullptr,
        std::string                     * out_err   = nullptr) {
    if (!path || !*path) {
        if (out_err) *out_err = "empty output path";
        return false;
    }
    if (meta.idx_k_first) {
        order_sections_idx_k_first(sections);
    }

    const size_t n_sec       = sections.size();
    const size_t table_bytes = align_up_4k(std::max<size_t>(1u, n_sec) * sizeof(Kvb3SectionWire));
    const size_t data_offset = KVB3_ALIGN + table_bytes;

    std::vector<uint8_t> table_buf(table_bytes, 0);
    auto * wire_secs = reinterpret_cast<Kvb3SectionWire *>(table_buf.data());

    Blake2b phash(16);
    uint64_t cursor = data_offset;
    for (size_t i = 0; i < n_sec; ++i) {
        const auto & s = sections[i];
        const uint64_t expected = s.rows * (uint64_t) s.row_bytes;
        if (s.bytes != expected) {
            if (out_err) *out_err = "section payload size != rows * row_bytes";
            return false;
        }
        if (s.bytes > 0 && !s.data) {
            if (out_err) *out_err = "null section data pointer";
            return false;
        }
        Kvb3SectionWire w{};
        w.kind       = s.kind;
        w.layer      = s.layer;
        w.dtype      = s.dtype;
        w.flags      = s.flags;
        w.row_bytes  = s.row_bytes;
        w.row_tokens = s.row_tokens;
        w.rows       = s.rows;
        w.offset     = cursor;
        w.bytes      = s.bytes;
        w.crc32c     = crc32c(s.data, s.bytes, 0);
        std::memcpy(w.reserved, s.reserved, 20);
        wire_secs[i] = w;

        if (s.bytes > 0) {
            phash.update(s.data, s.bytes);
            cursor += align_up_4k(s.bytes);
        }
    }

    Kvb3SuperblockWire sb{};
    std::memcpy(sb.magic, "KVB3\0\0\0\0", 8);
    sb.version_major   = KVB3_VERSION_MAJOR;
    sb.version_minor   = KVB3_VERSION_MINOR;
    sb.header_crc32c   = 0;
    sb.file_bytes      = cursor;
    sb.table_offset    = KVB3_ALIGN;
    sb.section_count   = (uint32_t) n_sec;
    sb.encoding_id     = meta.encoding_id;
    sb.n_tokens        = meta.n_tokens;
    sb.align_tokens    = meta.align_tokens;
    sb.orig_pos_offset = meta.orig_pos_offset;
    sb.flags           = meta.flags;
    std::memcpy(sb.model_arch_id, meta.model_arch_id, 16);
    std::memcpy(sb.primer_hash, meta.primer_hash, 16);
    std::memcpy(sb.params_hash, meta.params_hash, 16);
    std::memcpy(sb.content_hash, meta.content_hash, 16);
    phash.finalize(sb.payload_hash);

    uint32_t hcrc = crc32c(reinterpret_cast<const uint8_t *>(&sb), sizeof(sb), 0);
    hcrc = crc32c(table_buf.data(), table_buf.size(), hcrc);
    sb.header_crc32c = hcrc;

    // Atomic write to sibling temp file
    std::string dst_str(path);
    std::string tmp_str = dst_str + ".kvb3tmp." + std::to_string(
        (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count());

    auto write_all_fp = [](FILE * fp, const uint8_t * ptr, size_t n) -> bool {
        if (n == 0) return true;
        return std::fwrite(ptr, 1, n, fp) == n;
    };

    FILE * fp = std::fopen(tmp_str.c_str(), "wb");
    if (!fp) {
        if (out_err) *out_err = "failed to open temp kvb3 file for writing";
        return false;
    }

    std::vector<uint8_t> zeros(KVB3_ALIGN, 0);
    bool ok = true;
    ok = ok && write_all_fp(fp, zeros.data(), KVB3_ALIGN);
    ok = ok && write_all_fp(fp, table_buf.data(), table_buf.size());
    for (size_t i = 0; ok && i < n_sec; ++i) {
        const auto & s = sections[i];
        if (s.bytes > 0) {
            ok = ok && write_all_fp(fp, s.data, s.bytes);
            const size_t pad = align_up_4k(s.bytes) - s.bytes;
            if (pad > 0) {
                ok = ok && write_all_fp(fp, zeros.data(), pad);
            }
        }
    }
    if (ok) {
        ok = (std::fflush(fp) == 0);
#if defined(__linux__) || defined(__unix__)
        if (ok) ok = (::fsync(fileno(fp)) == 0);
#endif
    }
    if (ok) {
        ok = (std::fseek(fp, 0, SEEK_SET) == 0);
        ok = ok && write_all_fp(fp, reinterpret_cast<const uint8_t *>(&sb), sizeof(sb));
        ok = ok && (std::fflush(fp) == 0);
#if defined(__linux__) || defined(__unix__)
        if (ok) ok = (::fsync(fileno(fp)) == 0);
#endif
    }
    std::fclose(fp);

    if (!ok) {
        std::remove(tmp_str.c_str());
        if (out_err) *out_err = "write/fsync failed for kvb3 temp file";
        return false;
    }
    if (std::rename(tmp_str.c_str(), dst_str.c_str()) != 0) {
        std::remove(tmp_str.c_str());
        if (out_err) *out_err = "atomic rename failed for kvb3 file";
        return false;
    }
    if (out_bytes) *out_bytes = cursor;
    return true;
}

// ---------------------------------------------------------------------------
// Fail-closed KVB3 buffer validator (superblock + section CRCs + BLAKE2b-128 +
// 4-tuple identity + contiguous IDX_K range detection).
// ---------------------------------------------------------------------------
inline bool validate_kvb3_buffer(
        const uint8_t                  * buf,
        size_t                           fsize,
        const Kvb3IdentityCheck        & id_check,
        Kvb3SuperblockWire             & out_sb,
        std::vector<Kvb3SectionWire>   & out_secs,
        Kvb3LoadTelemetry              & tel) {
    const auto t0 = std::chrono::steady_clock::now();
    tel.file_bytes = fsize;
    tel.status = KVB3_STATUS_CORRUPT;

    if (!buf || fsize < KVB3_ALIGN || (fsize % KVB3_ALIGN) != 0) {
        tel.error_msg = "KVB3 file missing or not 4 KiB aligned";
        return false;
    }
    std::memcpy(&out_sb, buf, sizeof(out_sb));
    if (std::memcmp(out_sb.magic, "KVB3\0\0\0\0", 8) != 0) {
        tel.error_msg = "invalid KVB3 magic";
        return false;
    }
    if (out_sb.version_major != KVB3_VERSION_MAJOR) {
        tel.error_msg = "unsupported KVB3 major version";
        return false;
    }
    if (out_sb.table_offset != KVB3_ALIGN || out_sb.file_bytes != fsize) {
        tel.error_msg = "KVB3 table_offset or file_bytes mismatch";
        return false;
    }

    const size_t table_raw   = std::max<size_t>(1u, out_sb.section_count) * sizeof(Kvb3SectionWire);
    const size_t table_bytes = align_up_4k(table_raw);
    if (KVB3_ALIGN + table_bytes > fsize) {
        tel.error_msg = "KVB3 section table exceeds file size";
        return false;
    }

    Kvb3SuperblockWire sb_zero = out_sb;
    sb_zero.header_crc32c = 0;
    uint32_t calc_hcrc = crc32c(reinterpret_cast<const uint8_t *>(&sb_zero), sizeof(sb_zero), 0);
    calc_hcrc = crc32c(buf + KVB3_ALIGN, table_bytes, calc_hcrc);
    if (calc_hcrc != out_sb.header_crc32c) {
        tel.error_msg = "KVB3 header_crc32c mismatch";
        return false;
    }
    tel.header_crc_ok = true;

    // Copy identity & header telemetry
    tel.encoding_id     = out_sb.encoding_id;
    tel.n_tokens        = out_sb.n_tokens;
    tel.align_tokens    = out_sb.align_tokens;
    tel.orig_pos_offset = out_sb.orig_pos_offset;
    std::memcpy(tel.model_arch_id, out_sb.model_arch_id, 16);
    std::memcpy(tel.primer_hash, out_sb.primer_hash, 16);
    std::memcpy(tel.params_hash, out_sb.params_hash, 16);
    std::memcpy(tel.content_hash, out_sb.content_hash, 16);
    std::memcpy(tel.payload_hash, out_sb.payload_hash, 16);

    // Fail-closed 4-tuple identity check (distinct status -> HTTP 409)
    if (id_check.require_identity) {
        if (id_check.encoding_id == 0 || !id_check.check_model_arch ||
            !id_check.check_primer || !id_check.check_params) {
            tel.status = KVB3_STATUS_IDENTITY_MISMATCH;
            tel.identity_ok = false;
            tel.error_msg = "require_identity=true requires full 4-tuple (encoding_id, model_arch_id, primer_hash, params_hash)";
            return false;
        }
    }
    if (id_check.encoding_id != 0 && out_sb.encoding_id != id_check.encoding_id) {
        tel.status = KVB3_STATUS_IDENTITY_MISMATCH;
        tel.identity_ok = false;
        tel.error_msg = "KVB3 encoding_id mismatch";
        return false;
    }
    if (id_check.check_model_arch && std::memcmp(out_sb.model_arch_id, id_check.model_arch_id, 16) != 0) {
        tel.status = KVB3_STATUS_IDENTITY_MISMATCH;
        tel.identity_ok = false;
        tel.error_msg = "KVB3 model_arch_id mismatch";
        return false;
    }
    if (id_check.check_primer && std::memcmp(out_sb.primer_hash, id_check.primer_hash, 16) != 0) {
        tel.status = KVB3_STATUS_IDENTITY_MISMATCH;
        tel.identity_ok = false;
        tel.error_msg = "KVB3 primer_hash mismatch";
        return false;
    }
    if (id_check.check_params && std::memcmp(out_sb.params_hash, id_check.params_hash, 16) != 0) {
        tel.status = KVB3_STATUS_IDENTITY_MISMATCH;
        tel.identity_ok = false;
        tel.error_msg = "KVB3 params_hash mismatch";
        return false;
    }
    tel.identity_ok = true;

    // Validate sections + CRC32C + BLAKE2b-128 payload_hash
    out_secs.resize(out_sb.section_count);
    const auto * secs_ptr = reinterpret_cast<const Kvb3SectionWire *>(buf + KVB3_ALIGN);
    Blake2b phash(16);

    std::vector<const Kvb3SectionWire *> idx_secs;
    for (uint32_t i = 0; i < out_sb.section_count; ++i) {
        const auto & s = secs_ptr[i];
        out_secs[i] = s;
        if ((s.bytes > 0 && (s.offset % KVB3_ALIGN) != 0) ||
            s.offset + s.bytes > fsize ||
            s.bytes != s.rows * (uint64_t) s.row_bytes) {
            tel.status = KVB3_STATUS_CORRUPT;
            tel.error_msg = "KVB3 section bounds or alignment invalid";
            return false;
        }
        const uint8_t * pay = buf + s.offset;
        const uint32_t calc_scrc = crc32c(pay, (size_t) s.bytes, 0);
        if (calc_scrc != s.crc32c) {
            tel.status = KVB3_STATUS_CORRUPT;
            tel.error_msg = "KVB3 section CRC32C mismatch";
            return false;
        }
        const bool known_kind = (s.kind >= 1 && s.kind <= 10);
        if (!known_kind && (s.flags & KVB3_SEC_FLAG_OPTIONAL) == 0) {
            tel.status = KVB3_STATUS_CORRUPT;
            tel.error_msg = "unknown required KVB3 section kind";
            return false;
        }
        if (s.bytes > 0) {
            phash.update(pay, (size_t) s.bytes);
        }
        if (s.kind == KVB3_SEC_IDX_K) {
            idx_secs.push_back(&out_secs[i]);
        }
    }

    uint8_t calc_phash[16];
    phash.finalize(calc_phash);
    if (std::memcmp(calc_phash, out_sb.payload_hash, 16) != 0) {
        tel.status = KVB3_STATUS_CORRUPT;
        tel.error_msg = "KVB3 BLAKE2b-128 payload_hash mismatch";
        return false;
    }
    tel.payload_hash_ok = true;

    // Detect contiguous IDX_K range (Mythos v1.1 single-read optimization)
    if (!idx_secs.empty()) {
        std::sort(idx_secs.begin(), idx_secs.end(), [](const Kvb3SectionWire * a, const Kvb3SectionWire * b) {
            return a->offset < b->offset;
        });
        uint64_t start  = idx_secs[0]->offset;
        uint64_t cursor = start;
        bool contiguous = true;
        for (const auto * s : idx_secs) {
            if (s->offset != cursor) {
                contiguous = false;
                break;
            }
            if (s->bytes > 0) {
                cursor += align_up_4k((size_t) s->bytes);
            }
        }
        if (contiguous) {
            tel.idx_k_contiguous = true;
            tel.idx_k_offset     = start;
            tel.idx_k_bytes      = cursor - start;
            tel.idx_k_layers     = (uint32_t) idx_secs.size();
        }
    }

    tel.verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    tel.status    = KVB3_STATUS_OK;
    return true;
}

} // namespace kvlink
