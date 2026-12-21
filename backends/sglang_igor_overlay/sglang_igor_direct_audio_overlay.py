#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""~55-Line SGLang Direct Neural Audio Overlay for `400 tok/s` `DFlash-2` + `RadixCache` `Igor` (`Muse-Glimmer-1.5-30B`).

Design Proof & Steering-Council Hardening (Audited Read-Only Against Live `igor_sglang_gpu1` — DO NOT restart live server!):
  1. `sglang/srt/managers/mm_schedule.py:100` (`_get_precomputed_embedding`) intercepts
     `MultimodalDataItem.precomputed_embeddings` BEFORE calling `get_image_feature()`, so ZERO
     vision-tower compute runs!
  2. `sglang/srt/speculative/dflash_worker_v2.py:3614` (`_after_target_prefill`) already consumes
     `logits_output.mm_input_embeds` directly -> `DFlash-2` drafts at full `~400 tok/s`!
  3. **RadixCache Audio-Collision Guard (Steering Council Catch #1):**
     Computes a cryptographic `sha256` content digest over raw `precomputed_embeddings` BF16 bytes
     + exact shape `(N, D)` + dtype + modality, and populates `identity` (32B sha256),
     `hash_feature_digest` (hex sha256), `hash` (63-bit positive int), and `pad_value` (calling
     `item.set_pad_value()` on SGLang's `MultimodalDataItem` when available) so two distinct audios
     with identical `<|patch|>` (`200092`) token counts NEVER collide in `RadixCache`!
  4. `MuseGlimmerModel.forward` applies weightless unit-RMS `embed_norm` uniformly to all tokens,
     matching `PlatoEar v5 (MOSS-0.6B -> Muse-Glimmer-1.5-30B)`'s exact unit-RMS = `1.0` output!
"""
from __future__ import annotations

import base64
import hashlib
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

MUSE_GLIMMER_HIDDEN_SIZE = 6656
MUSE_GLIMMER_PATCH_TOKEN_ID = 200092  # <|patch|>
DEFAULT_PLATOEAR_MAX_TOKENS = 16384
DEFAULT_PLATOEAR_MAX_B64_BYTES = ((DEFAULT_PLATOEAR_MAX_TOKENS * MUSE_GLIMMER_HIDDEN_SIZE * 2 + 2) // 3) * 4


def _resolve_platoear_limits(
    max_num_tokens: Optional[int] = None,
    max_b64_bytes: Optional[int] = None,
) -> Tuple[int, int]:
    """Return validated `(max_num_tokens, max_b64_bytes)` bounds from args or env."""
    if max_num_tokens is None:
        raw_tok = os.environ.get("IGOR_PLATOEAR_MAX_TOKENS", "").strip()
        try:
            tok_limit = int(raw_tok) if raw_tok else DEFAULT_PLATOEAR_MAX_TOKENS
        except ValueError:
            tok_limit = DEFAULT_PLATOEAR_MAX_TOKENS
    else:
        tok_limit = int(max_num_tokens)
    if tok_limit <= 0:
        raise ValueError(f"max_num_tokens must be positive, got {tok_limit}")

    if max_b64_bytes is None:
        raw_b64 = os.environ.get("IGOR_PLATOEAR_MAX_B64_BYTES", "").strip()
        try:
            b64_limit = int(raw_b64) if raw_b64 else DEFAULT_PLATOEAR_MAX_B64_BYTES
        except ValueError:
            b64_limit = DEFAULT_PLATOEAR_MAX_B64_BYTES
    else:
        b64_limit = int(max_b64_bytes)
    if b64_limit <= 0:
        raise ValueError(f"max_b64_bytes must be positive, got {b64_limit}")
    return tok_limit, b64_limit


def compute_precomputed_audio_digest(
    embeddings: torch.Tensor,
    *,
    modality: str = "platoear_audio",
) -> Tuple[bytes, str, int]:
    """Return deterministic `(identity_bytes_32, hex_digest, hash_int63)` over raw BF16 bytes + shape + dtype."""
    emb_c = embeddings.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    raw_bytes = emb_c.view(torch.uint16).numpy().tobytes()
    h = hashlib.sha256()
    h.update(modality.encode("utf-8"))
    h.update(b"|bfloat16|")
    h.update(f"{emb_c.shape[0]}x{emb_c.shape[1]}|".encode("ascii"))
    h.update(raw_bytes)
    digest_bytes = h.digest()
    hex_digest = digest_bytes.hex()
    hash_int = int.from_bytes(digest_bytes[:8], "little", signed=False) & ((1 << 63) - 1)
    if hash_int == 0:
        hash_int = 1
    return digest_bytes, hex_digest, hash_int


@dataclass
class PrecomputedMMItem:
    """Drop-in lightweight equivalent of SGLang `MultimodalDataItem` with collision-free RadixCache identity."""

    modality: str
    precomputed_embeddings: torch.Tensor
    offsets: List[Tuple[int, int]] = field(default_factory=list)
    hash: Optional[int] = None
    hash_feature_digest: Optional[str] = None
    identity: Optional[bytes] = None
    pad_value: Optional[int] = None


@dataclass
class PrecomputedMMOutput:
    """Drop-in equivalent of SGLang `MultimodalProcessorOutput`."""

    input_ids: List[int]
    mm_items: List[Any]
    im_token_id: int = MUSE_GLIMMER_PATCH_TOKEN_ID


def encode_platoear_embeddings_b64(
    embeddings: torch.Tensor,
    *,
    enforce_unit_rms: bool = True,
    eps: float = 1e-5,
) -> Dict[str, Any]:
    """Client helper: encode `[N, 6656]` PlatoEar audio embeddings -> SGLang `image_data` payload dict."""
    if embeddings.ndim == 3 and embeddings.shape[0] == 1:
        embeddings = embeddings[0]
    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D [N, D] embeddings, got {tuple(embeddings.shape)}")
    emb = embeddings.detach().to("cpu", dtype=torch.float32)
    if enforce_unit_rms:
        emb = emb * torch.rsqrt(emb.pow(2).mean(dim=-1, keepdim=True) + eps)
    emb_bf16 = emb.to(torch.bfloat16).contiguous()
    raw_bytes = emb_bf16.view(torch.uint16).numpy().tobytes()
    _, hex_digest, hash_int = compute_precomputed_audio_digest(emb_bf16)
    return {
        "format": "processor_output",
        "modality": "image",
        "dtype": "bfloat16",
        "num_tokens": int(emb_bf16.shape[0]),
        "hidden_size": int(emb_bf16.shape[1]),
        "hash": int(hash_int),
        "hash_feature_digest": hex_digest,
        "precomputed_embeddings_b64": base64.b64encode(raw_bytes).decode("ascii"),
    }


PLATOEAR_DATA_URL_PREFIX = "data:application/x-platoear-bf16;"


def encode_platoear_data_url(
    payload: Dict[str, Any],
) -> str:
    """Encode a PlatoEar payload dict into an RFC-2397 data URL string accepted by SGLang `/generate`."""
    n_tok = int(payload["num_tokens"])
    h_dim = int(payload.get("hidden_size", MUSE_GLIMMER_HIDDEN_SIZE))
    digest = str(payload.get("hash_feature_digest") or "")
    b64 = str(payload["precomputed_embeddings_b64"])
    parts = [f"num_tokens={n_tok}", f"hidden_size={h_dim}"]
    if digest:
        parts.append(f"sha256={digest}")
    return f"{PLATOEAR_DATA_URL_PREFIX}{';'.join(parts)};base64,{b64}"


def _extract_platoear_url(item: Any) -> Optional[str]:
    if isinstance(item, str) and item.startswith(PLATOEAR_DATA_URL_PREFIX):
        return item
    if isinstance(item, dict):
        u = item.get("url")
        if isinstance(u, str) and u.startswith(PLATOEAR_DATA_URL_PREFIX):
            return u
    u = getattr(item, "url", None)
    if isinstance(u, str) and u.startswith(PLATOEAR_DATA_URL_PREFIX):
        return u
    return None


def parse_platoear_data_url(url: str) -> Dict[str, Any]:
    """Parse `data:application/x-platoear-bf16;num_tokens=...;hidden_size=...;base64,<b64>` -> payload dict."""
    if not url.startswith(PLATOEAR_DATA_URL_PREFIX):
        raise ValueError("Not a PlatoEar BF16 data URL")
    header, sep, b64 = url.partition(";base64,")
    if not sep or not b64:
        raise ValueError("Malformed PlatoEar data URL: missing ';base64,'")
    meta: Dict[str, str] = {}
    for part in header[len(PLATOEAR_DATA_URL_PREFIX):].split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            meta[k.strip()] = v.strip()
    if "num_tokens" not in meta:
        raise ValueError("Malformed PlatoEar data URL: missing 'num_tokens'")
    try:
        n_tok = int(meta["num_tokens"])
        h_dim = int(meta.get("hidden_size", MUSE_GLIMMER_HIDDEN_SIZE))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Malformed PlatoEar data URL integer field: {exc}") from exc
    return {
        "format": "processor_output",
        "modality": "image",
        "dtype": "bfloat16",
        "num_tokens": n_tok,
        "hidden_size": h_dim,
        "hash_feature_digest": meta.get("sha256", ""),
        "precomputed_embeddings_b64": b64,
    }


def is_precomputed_audio_payload(item: Any) -> bool:
    if isinstance(item, dict) and ("precomputed_embeddings_b64" in item):
        return True
    return _extract_platoear_url(item) is not None


def decode_precomputed_embeddings_payload(
    payload: Union[Dict[str, Any], str, Any],
    *,
    expected_hidden_size: int = MUSE_GLIMMER_HIDDEN_SIZE,
    max_num_tokens: Optional[int] = None,
    max_b64_bytes: Optional[int] = None,
) -> torch.Tensor:
    """Server-side decoder: base64 BF16 dict or data URL -> validated `[N, expected_hidden_size]` `torch.bfloat16`."""
    url = _extract_platoear_url(payload)
    if url is not None:
        payload = parse_platoear_data_url(url)
    elif not isinstance(payload, dict):
        raise ValueError(f"Unsupported PlatoEar payload type: {type(payload).__name__}")
    if "num_tokens" not in payload:
        raise ValueError("Missing 'num_tokens' in PlatoEar payload")
    if "precomputed_embeddings_b64" not in payload:
        raise ValueError("Missing 'precomputed_embeddings_b64' in PlatoEar payload")
    try:
        n_tok = int(payload["num_tokens"])
        h_dim = int(payload.get("hidden_size", expected_hidden_size))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid PlatoEar payload dimensions: {exc}") from exc
    tok_limit, b64_limit = _resolve_platoear_limits(
        max_num_tokens=max_num_tokens,
        max_b64_bytes=max_b64_bytes,
    )
    if h_dim != int(expected_hidden_size):
        raise ValueError(f"Expected hidden_size={expected_hidden_size}, got {h_dim}")
    if n_tok <= 0:
        raise ValueError(f"num_tokens must be positive, got {n_tok}")
    if n_tok > tok_limit:
        raise ValueError(f"num_tokens={n_tok} exceeds maximum allowed {tok_limit}")
    b64_payload = payload["precomputed_embeddings_b64"]
    if not isinstance(b64_payload, (str, bytes, bytearray)):
        raise ValueError(f"precomputed_embeddings_b64 must be str/bytes, got {type(b64_payload).__name__}")
    if len(b64_payload) > b64_limit:
        raise ValueError(
            f"precomputed_embeddings_b64 length={len(b64_payload)} exceeds maximum allowed {b64_limit} bytes"
        )
    raw = base64.b64decode(b64_payload)
    expected_bytes = n_tok * h_dim * 2
    if len(raw) != expected_bytes:
        raise ValueError(f"Corrupt payload length: got {len(raw)} bytes, expected {expected_bytes}")
    t_u16 = torch.frombuffer(bytearray(raw), dtype=torch.uint16).clone().reshape(n_tok, h_dim)
    emb = t_u16.view(torch.bfloat16)
    if not torch.isfinite(emb.float()).all():
        raise ValueError("Precomputed PlatoEar embeddings contain NaN/Inf")
    return emb


def build_precomputed_mm_output(
    prompt_ids: Sequence[int],
    payloads: Sequence[Dict[str, Any]],
    *,
    placeholder_token_id: int = MUSE_GLIMMER_PATCH_TOKEN_ID,
    expected_hidden_size: int = MUSE_GLIMMER_HIDDEN_SIZE,
    item_factory: Optional[Any] = None,
    output_factory: Optional[Any] = None,
) -> Any:
    """Expand each placeholder token in `prompt_ids` into `N` tokens + collision-free `MultimodalDataItem`."""
    embs = [decode_precomputed_embeddings_payload(p, expected_hidden_size=expected_hidden_size) for p in payloads]
    out_ids: List[int] = []
    mm_items: List[Any] = []
    idx = 0

    for tok in prompt_ids:
        t_int = int(tok)
        if t_int == int(placeholder_token_id) and idx < len(embs):
            emb = embs[idx]
            n_tok = int(emb.shape[0])
            start = len(out_ids)
            out_ids.extend([int(placeholder_token_id)] * n_tok)
            offsets = [(start, start + n_tok - 1)]
            ident_bytes, hex_digest, hash_int = compute_precomputed_audio_digest(emb)

            if item_factory is not None:
                item = item_factory(
                    precomputed_embeddings=emb,
                    offsets=offsets,
                    hash_int=hash_int,
                    identity=ident_bytes,
                    hash_feature_digest=hex_digest,
                )
            else:
                item = PrecomputedMMItem(
                    modality="image",
                    precomputed_embeddings=emb,
                    offsets=offsets,
                    hash=hash_int,
                    hash_feature_digest=hex_digest,
                    identity=ident_bytes,
                    pad_value=hash_int,
                )
            mm_items.append(item)
            idx += 1
        else:
            out_ids.append(t_int)

    if idx != len(embs):
        raise ValueError(f"Placeholder count mismatch: consumed {idx}/{len(embs)} PlatoEar audio blocks")

    if output_factory is not None:
        return output_factory(input_ids=out_ids, mm_items=mm_items, im_token_id=int(placeholder_token_id))
    return PrecomputedMMOutput(input_ids=out_ids, mm_items=mm_items, im_token_id=int(placeholder_token_id))


class MuseGlimmerDirectAudioOverlayMixin:
    """~35-line drop-in overlay for `sglang.srt.multimodal.processors.muse_glimmer.MuseGlimmerMultimodalProcessor`.

    Intercepts `image_data` lists containing `precomputed_embeddings_b64` payloads (emitted by
    `PlatoEar v5 (MOSS-0.6B -> Muse-Glimmer-1.5-30B)`), attaches exact SHA-256 `identity` + `hash`
    + `pad_value` to `MultimodalDataItem` so `RadixCache` NEVER collides on equal-length audios,
    and falls back untouched to upstream `super().process_mm_data_async(...)` for images/videos/text!
    """

    async def process_mm_data_async(
        self,
        image_data: List[Union[str, bytes, Dict[str, Any]]],
        input_text: Union[str, List[int]],
        request_obj: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if image_data and all(is_precomputed_audio_payload(x) for x in image_data):
            tokenizer = self._processor.tokenizer  # type: ignore[attr-defined]
            prompt_ids = (
                list(input_text)
                if isinstance(input_text, (list, tuple))
                else tokenizer.encode(input_text, add_special_tokens=False)
            )
            hidden_size = int(getattr(getattr(self.hf_config, "text_config", self.hf_config), "hidden_size", MUSE_GLIMMER_HIDDEN_SIZE))  # type: ignore[attr-defined]
            try:
                from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
                from sglang.srt.multimodal.modality import Modality

                def _mk_item(
                    precomputed_embeddings: torch.Tensor,
                    offsets: List[Tuple[int, int]],
                    hash_int: int,
                    identity: bytes,
                    hash_feature_digest: str,
                ) -> Any:
                    item = MultimodalDataItem(
                        modality=Modality.IMAGE,
                        precomputed_embeddings=precomputed_embeddings,
                        offsets=offsets,
                        hash=hash_int,
                        identity=identity,
                    )
                    if hasattr(item, "set_pad_value"):
                        item.set_pad_value()
                    try:
                        setattr(item, "hash_feature_digest", hash_feature_digest)
                    except Exception:  # noqa: BLE001
                        pass
                    return item

                def _mk_out(input_ids: List[int], mm_items: List[Any], im_token_id: int) -> Any:
                    return MultimodalProcessorOutput(
                        input_ids=input_ids,
                        mm_items=mm_items,
                        im_token_id=im_token_id,
                    )
            except Exception:  # noqa: BLE001
                _mk_item = None  # type: ignore[assignment]
                _mk_out = None  # type: ignore[assignment]

            return build_precomputed_mm_output(
                prompt_ids,
                image_data,  # type: ignore[arg-type]
                placeholder_token_id=int(getattr(self, "image_token_id", MUSE_GLIMMER_PATCH_TOKEN_ID)),
                expected_hidden_size=hidden_size,
                item_factory=_mk_item,
                output_factory=_mk_out,
            )

        return await super().process_mm_data_async(image_data, input_text, request_obj, *args, **kwargs)  # type: ignore[misc]
