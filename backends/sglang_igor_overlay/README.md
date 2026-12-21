# SGLang Direct Neural Audio Overlay (`Igor` / `Muse-Glimmer-1.5-30B`)

Lightweight (`~15.8 KB`), Apache-2.0 Python `sitecustomize.py` runtime overlay that enables **Project Chimera Direct Neural Audio (`PlatoEar` precomputed BF16 embeddings)** on top of **100% unmodified upstream SGLang** (`lmsysorg/sglang:dev-cu13-muse-glimmer-15`) with full `DFlash-2` speculative decoding and collision-free `RadixCache` hashing.

## Why an Overlay Instead of a SGLang Fork
- Upstream SGLang stays untouched (`0` merge conflicts, instant upstream upgrades).
- `sitecustomize.py` patches `MuseGlimmerMultimodalProcessor.process_mm_data_async` in place at process startup; non-audio text/image/video requests fall straight through to stock SGLang with zero overhead.
- `sglang_igor_direct_audio_overlay.py` computes a deterministic `SHA-256` content digest over raw BF16 audio embedding bytes + shape + modality so distinct audio clips with identical `<|patch|>` token counts never collide in `RadixCache`.

## Usage (Read-Only Bind Mount into Stock SGLang Container)

Mount both files read-only into your upstream SGLang container:

```bash
docker run -d --name igor_sglang_gpu1 --gpus '"device=1"' \
  -p 18820:18820 \
  -v /path/to/models:/models:ro \
  -v /path/to/KVDeck/backends/sglang_igor_overlay/sglang_igor_direct_audio_overlay.py:/igor_overlay/sglang_igor_direct_audio_overlay.py:ro \
  -v /path/to/KVDeck/backends/sglang_igor_overlay/sitecustomize.py:/opt/sglang/lib/python3.12/site-packages/sitecustomize.py:ro \
  lmsysorg/sglang:dev-cu13-muse-glimmer-15 \
  python3 -m sglang.launch_server \
    --model-path /models/Muse-Glimmer-1.5-30B-NVFP4 \
    --served-model-name meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
    --host 0.0.0.0 --port 18820 \
    --kv-cache-dtype bf16 --context-length 131072 \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path /models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
    --speculative-draft-model-quantization modelopt_fp4 \
    --speculative-draft-kv-cache-dtype bf16 \
    --speculative-num-draft-tokens 16 \
    --reasoning-parser muse --tool-call-parser muse
```

Set `IGOR_DISABLE_DIRECT_AUDIO_OVERLAY=1` to cleanly disable the overlay without changing mounts.

## Payload Bounds & Opt-In `PRO-KV + E8P-18b` Arm (Table 232)

- **Audio Payload Guardrails:** `decode_precomputed_embeddings_payload` enforces upper bounds on `num_tokens` (`IGOR_PLATOEAR_MAX_TOKENS`, default `16384`) and base64 payload size (`IGOR_PLATOEAR_MAX_B64_BYTES`) prior to base64 decoding and tensor materialization.
- **Opt-In `PRO-KV + E8P-18b / Keyed-2R` Arm (`prokv_e8p_arm.py`):** Strictly **OFF** by default (`0` runtime impact on live `:18820`). Set `KVDECK_PROKV_E8P=1` (and optional `KVDECK_PROKV_E8P_MODE=nope|partial_rope|full_rope`, default `nope` for Igor's 13 Global-NoPE layers) to activate `IgorProKvE8pArm` with fail-closed validation and safe fallback to stock attention.
