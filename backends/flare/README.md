# `kvlink_flare_adapter`

Self-contained, zero-dependency Python adapter, `KVB2-FP8` split-precision binary codec, and SM120 Blackwell CUDA helper kernels bridging **KVLink** with **Flare / Helios** (`WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202`).

## Components

1. **`kvlink_flare_adapter/laws.py`** — All 9 empirical KVLink Engine Laws + 3 low-level guards (`page_tokens=64` / `kpool=4`, hard `>= 65536` `max_tokens` ceiling, official Qwen4 Thinking Mode sampling defaults, `parse_special=False`) + pluggable `CuratorPolicy` abstract interface (`HeuristicCuratorPolicy` default).
2. **`kvlink_flare_adapter/client.py`** — Sync/Async pure-stdlib HTTP+SSE & KV-control adapter for Helios (`http://127.0.0.1:8000`) with `core_parameters` FP32 validation/canonicalization, `loop_breaker_mode`, streaming TTFT / decode `tok/s` / `MeanGen` / `MaxGen` / `Cutoffs` telemetry, 64-token `message_boundaries`, and Warm-KV 1-retry `edit_file` mismatch bounce-back (`extract_local_mismatch_window`).
3. **`kvlink_flare_adapter/kvb2_fp8.py`** — `KVB2-FP8` split-precision binary codec (`magic=b"KVB2"`): pre-RoPE BF16 rotary dims `0..63`, FP8 E4M3FN NoPE dims `64..255` + `V`, `compressed_k_cache` (`16` records/page BF16), optional `STATE_ROWS` (`gdn.{L}.recurrent` FP32 + `conv1d` + `ple_history`), `core_parameters` cross-scale manifold isolation, and `sha256`/`xxh3_64` integrity verification.
4. **`kvlink_flare_adapter/kernels/kvb2_fp8_mrope_shift.cu`** — SM120 (`-arch=sm_120a`) standalone CUDA C++ helper kernels (`kvb2_mount_k_mrope_fp8`, `kvb2_shift_compressed_k_mrope`, `kvb2_compose_gdn_state`) designed for `nvcc --cubin -arch=sm_120a` and lazy loading via `cuModuleLoadData`.
5. **`kvlink_flare_adapter/tests/test_adapter.py`** — Comprehensive zero-GPU unit test suite (`python3 -m unittest`).

## Local checks

Run `python3 -m unittest discover -s kvlink_flare_adapter/tests` from this directory. This standalone research adapter targets the [Helios fork](https://github.com/matlowai/hyperflare-inference). The CUDA source is included separately from the Python package. The CPU tests do not qualify the GPU kernels or a running server.
