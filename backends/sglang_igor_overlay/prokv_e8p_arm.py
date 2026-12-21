# SPDX-License-Identifier: Apache-2.0
"""Opt-in SGLang PRO-KV + E8P-18b / Keyed-2R A3_folded attention arm (Table 232).

Strictly OFF by default (enable with ``KVDECK_PROKV_E8P=1``) so live ``:18820``
(``igor_sglang_gpu1``) has ZERO runtime impact unless explicitly opted in.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

import numpy as np

from kvlink.prokv_e8p import (
    DEFAULT_KEYED2R_KEY,
    EncodedProKvE8pCache,
    Keyed2RTransform,
    ProKvE8pConfig,
    encode_prokv_e8p_residual,
    score_a3_folded_triton,
)

ENV_PROKV_E8P_ENABLE = "KVDECK_PROKV_E8P"
ENV_PROKV_E8P_MODE = "KVDECK_PROKV_E8P_MODE"


def is_prokv_e8p_enabled() -> bool:
    """Return True strictly when ``KVDECK_PROKV_E8P=1`` (default OFF)."""
    return os.environ.get(ENV_PROKV_E8P_ENABLE, "0").strip() == "1"


@dataclass
class ProKvArmTelemetry:
    calls_total: int = 0
    calls_prokv: int = 0
    calls_fallback: int = 0
    fallback_reasons: Dict[str, int] = field(default_factory=dict)
    last_mode: str = "disabled"

    def record_fallback(self, reason: str) -> None:
        self.calls_fallback += 1
        self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1


class IgorProKvE8pArm:
    """Opt-in PRO-KV + E8P-18b A3_folded arm with fail-closed validation & stock fallback.

    Presets:
      - ``mode="nope"``: Igor 30B (13 Global-NoPE layers, ``D=128``)
      - ``mode="partial_rope"``: Qwen4-35B (10 Global layers, ``D=256, d_rope=64``)
      - ``mode="full_rope"``: general full-RoPE models (``D in {128, 256}``)
    """

    def __init__(
        self,
        config: Optional[ProKvE8pConfig] = None,
        *,
        enabled: Optional[bool] = None,
        include_nope_const_bias: bool = False,
    ) -> None:
        self.enabled = is_prokv_e8p_enabled() if enabled is None else bool(enabled)
        self.config = config or ProKvE8pConfig.igor_nope(head_dim=128)
        self.include_nope_const_bias = bool(include_nope_const_bias)
        self.telemetry = ProKvArmTelemetry(last_mode=self.config.mode if self.enabled else "disabled")
        self._tf = Keyed2RTransform(self.config.head_dim, self.config.key)

    @classmethod
    def for_igor_nope(cls, *, enabled: Optional[bool] = None, key: bytes = DEFAULT_KEYED2R_KEY) -> "IgorProKvE8pArm":
        return cls(ProKvE8pConfig.igor_nope(head_dim=128, key=key), enabled=enabled)

    @classmethod
    def for_qwen4_partial_rope(
        cls, *, enabled: Optional[bool] = None, key: bytes = DEFAULT_KEYED2R_KEY
    ) -> "IgorProKvE8pArm":
        return cls(ProKvE8pConfig.qwen4_partial_rope(head_dim=256, d_rope=64, key=key), enabled=enabled)

    def _validate_inputs(self, q_post: Any, mu_k: Any, cache: EncodedProKvE8pCache) -> Optional[str]:
        q_shape = getattr(q_post, "shape", None)
        mu_shape = getattr(mu_k, "shape", None)
        if q_shape is None or len(q_shape) != 3:
            return "unsupported_q_rank"
        if mu_shape is None or len(mu_shape) != 2:
            return "unsupported_mu_rank"
        h_kv, _, dim = (int(q_shape[0]), int(q_shape[1]), int(q_shape[2]))
        if dim != self.config.head_dim:
            return f"head_dim_mismatch:{dim}!={self.config.head_dim}"
        if (int(mu_shape[0]), int(mu_shape[1])) != (h_kv, dim):
            return "mu_shape_mismatch"
        if cache.config.mode != self.config.mode or cache.config.head_dim != dim:
            return "cache_config_mismatch"
        if hasattr(q_post, "detach"):
            import sys

            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and isinstance(q_post, torch_mod.Tensor):
                if not bool(torch_mod.isfinite(q_post).all().item()):
                    return "non_finite_query"
                return None
        q_np = np.asarray(q_post, dtype=np.float32)
        if not np.isfinite(q_np).all():
            return "non_finite_query"
        return None

    def encode_keys(self, k_pre: Any, mu_k: Any, pos_offset: int = 0) -> EncodedProKvE8pCache:
        return encode_prokv_e8p_residual(k_pre, mu_k, pos_offset, self.config, tf=self._tf)

    def score_logits(
        self,
        q_post: Any,
        cache: EncodedProKvE8pCache,
        mu_k: Any,
        *,
        pos_offset: int = 0,
        stock_attn_fn: Optional[Callable[..., Any]] = None,
    ) -> Any:
        """Score decode QK logits via A3_folded when opted-in & valid, else fall back cleanly."""
        self.telemetry.calls_total += 1
        if not self.enabled:
            self.telemetry.record_fallback("disabled")
            self.telemetry.last_mode = "disabled"
            if stock_attn_fn is not None:
                return stock_attn_fn(q_post, cache, mu_k, pos_offset=pos_offset)
            raise RuntimeError("IgorProKvE8pArm is disabled (set KVDECK_PROKV_E8P=1) and no stock_attn_fn provided")

        err = self._validate_inputs(q_post, mu_k, cache)
        if err is not None:
            self.telemetry.record_fallback(err)
            self.telemetry.last_mode = f"fallback:{err}"
            if stock_attn_fn is not None:
                return stock_attn_fn(q_post, cache, mu_k, pos_offset=pos_offset)
            raise ValueError(f"IgorProKvE8pArm rejected inputs: {err}")

        self.telemetry.calls_prokv += 1
        self.telemetry.last_mode = self.config.mode
        return score_a3_folded_triton(
            q_post,
            cache,
            mu_k,
            pos_offset,
            self.config,
            fallback_to_reference=True,
            include_nope_const_bias=self.include_nope_const_bias,
        )


def install_prokv_e8p_arm_if_opted_in() -> Optional[IgorProKvE8pArm]:
    """Startup hook called by ``sitecustomize.py`` — no-op unless ``KVDECK_PROKV_E8P=1``."""
    if not is_prokv_e8p_enabled():
        return None
    mode = os.environ.get(ENV_PROKV_E8P_MODE, "nope").strip().lower()
    if mode == "partial_rope":
        arm = IgorProKvE8pArm.for_qwen4_partial_rope(enabled=True)
    elif mode == "full_rope":
        arm = IgorProKvE8pArm(ProKvE8pConfig.full_rope(head_dim=128), enabled=True)
    else:
        arm = IgorProKvE8pArm.for_igor_nope(enabled=True)
    print(f"[IgorProKvE8pArm] Opt-in active (mode={arm.config.mode}, D={arm.config.head_dim})", flush=True)
    return arm
