"""Centralized, schema-driven runtime configuration registry for KVDeck Studio & CLI runners.

Single source of truth for generation, Flare/Helios engine, and agent-loop settings so
controls are defined once, validated once, persisted cleanly to JSON, rendered directly
in the Studio UI from `schema`, and translated into exact Flare CLI flags via
`build_flare_cli_args()`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from kvlink.studio.adapters import (
    DEFAULT_DPO_SCALE,
    DEFAULT_LOOP_BREAKER_MODE,
    DEFAULT_LOOP_DETECTOR_PROFILE,
    DEFAULT_THINKING_MAX_TOKENS,
    DPO_SCALE_MAX,
    DPO_SCALE_MIN,
    MIN_THINKING_MAX_TOKENS,
    QWEN4_THINKING_SAMPLING,
    VALID_LOOP_BREAKER_MODES,
    VALID_LOOP_DETECTOR_PROFILES,
)
from kvlink.studio.agent_policy import (
    DEFAULT_CONTEXT_MODE,
    DEFAULT_TURN_TIMEOUT_S,
    VALID_CONTEXT_MODES,
)
from kvlink.studio.auto_router import (
    CANDIDATE_FLARE_JEPA_ORTHO_BIN,
    DEFAULT_COMPOSE_MODE_K_THRESHOLD,
    DEFAULT_QWEN4_SIGREG_CHECKPOINT,
)
from kvlink.studio.hippocampal_index import (
    DEFAULT_DUAL_IDF_MARGIN_THRESHOLD,
    DEFAULT_DUAL_IDF_MIN_RARE_HITS,
    DEFAULT_MAX_CLUSTER_K,
    DEFAULT_MIN_MARGIN_RATIO,
    DEFAULT_MIN_RARE_HITS,
    DEFAULT_MIN_TOP1_SCORE,
    DEFAULT_RARE_SYMBOL_IDF_FLOOR,
    DEFAULT_SIGREG_CHUNK_AGG,
    DEFAULT_SIGREG_FALLBACK_ENABLED,
    DEFAULT_SIGREG_MARGIN_THRESHOLD,
    VALID_SIGREG_CHUNK_AGGS,
)
from kvlink.studio.reflection_engine import (
    DEFAULT_DRIFT_ALERT_REHEARSAL_RATE,
    DEFAULT_IDLE_SWR_REFLECTION_ENABLED,
    DEFAULT_MICRO_CHALLENGE_RETRY_THRESHOLD,
    DEFAULT_REFLECTION_MODE_PACK,
    DEFAULT_WRAP_REFLECT_THRESHOLD_PCT,
    VALID_REFLECTION_MODE_PACKS,
)


@dataclass(frozen=True)
class ConfigField:
    key: str
    group: str
    label: str
    kind: str  # "int" | "float" | "bool" | "select" | "str"
    default: Any
    description: str
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    choices: Optional[tuple[str, ...]] = None
    unit: str = ""
    requires_restart: bool = False

    def to_schema_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "key": self.key,
            "group": self.group,
            "label": self.label,
            "type": self.kind,
            "default": self.default,
            "description": self.description,
            "requires_restart": self.requires_restart,
        }
        if self.min_value is not None:
            d["min"] = self.min_value
        if self.max_value is not None:
            d["max"] = self.max_value
        if self.choices is not None:
            d["choices"] = list(self.choices)
        if self.unit:
            d["unit"] = self.unit
        return d

    def validate(self, raw: Any) -> Any:
        if self.kind == "bool":
            if not isinstance(raw, bool):
                raise ValueError(f"{self.key} must be a boolean")
            return raw
        if self.kind == "int":
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(f"{self.key} must be an integer")
            if self.min_value is not None and raw < self.min_value:
                raise ValueError(f"{self.key} must be >= {int(self.min_value)} (got {raw})")
            if self.max_value is not None and raw > self.max_value:
                raise ValueError(f"{self.key} must be <= {int(self.max_value)} (got {raw})")
            return int(raw)
        if self.kind == "float":
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                raise ValueError(f"{self.key} must be a finite number")
            val = float(raw)
            if self.min_value is not None and val < self.min_value:
                raise ValueError(f"{self.key} must be >= {self.min_value} (got {val})")
            if self.max_value is not None and val > self.max_value:
                raise ValueError(f"{self.key} must be <= {self.max_value} (got {val})")
            return round(val, 6)
        if self.kind == "select":
            val = str(raw).strip()
            if self.choices and val not in self.choices:
                raise ValueError(f"{self.key} must be one of {list(self.choices)} (got {val!r})")
            return val
        if self.kind == "str":
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"{self.key} must be a non-empty string")
            return raw.strip()
        raise ValueError(f"Unsupported field kind {self.kind!r}")


CONFIG_GROUPS: tuple[dict[str, str], ...] = (
    {"id": "generation", "label": "Generation & Sampling"},
    {"id": "engine", "label": "Flare / Helios Engine"},
    {"id": "agent", "label": "Agent Loop & Verification"},
    {"id": "router", "label": "Hippocampal Router & Confidence Gate"},
    {"id": "reflection", "label": "16-Mode Reflection & Drift Monitors"},
)

CONFIG_FIELDS: tuple[ConfigField, ...] = (
    # --- Generation & Sampling ---
    ConfigField(
        key="default_max_tokens",
        group="generation",
        label="Default Output Allowance",
        kind="int",
        default=DEFAULT_THINKING_MAX_TOKENS,
        min_value=MIN_THINKING_MAX_TOKENS,
        max_value=1_048_576,
        unit="tokens",
        description="Default max_tokens for thinking models (256k standard; hard 64k floor).",
    ),
    ConfigField(
        key="dpo_scale",
        group="generation",
        label="LoRA / DPO Scale",
        kind="float",
        default=DEFAULT_DPO_SCALE,
        min_value=DPO_SCALE_MIN,
        max_value=DPO_SCALE_MAX,
        description="Gate-1 bit-exact query adapter scale (0.0 disables, 0.35 Blackforge default).",
    ),
    ConfigField(
        key="temperature",
        group="generation",
        label="Temperature",
        kind="float",
        default=float(QWEN4_THINKING_SAMPLING["temperature"]),
        min_value=0.0,
        max_value=2.0,
        description="Sampling temperature (Qwen4 thinking default: 1.0).",
    ),
    ConfigField(
        key="top_p",
        group="generation",
        label="Top-P",
        kind="float",
        default=float(QWEN4_THINKING_SAMPLING["top_p"]),
        min_value=0.01,
        max_value=1.0,
        description="Nucleus sampling probability mass (Qwen4 thinking default: 0.95).",
    ),
    ConfigField(
        key="top_k",
        group="generation",
        label="Top-K",
        kind="int",
        default=int(QWEN4_THINKING_SAMPLING["top_k"]),
        min_value=0,
        max_value=500,
        description="Top-K sampling cutoff (Qwen4 thinking default: 20).",
    ),
    ConfigField(
        key="monitor_entropy",
        group="generation",
        label="Monitor Token Entropy (Top-20 Logprobs)",
        kind="bool",
        default=False,
        description="Opt-in per-token top-20 logprobs telemetry (keep off for max decode throughput).",
    ),
    ConfigField(
        key="loop_detector_profile",
        group="generation",
        label="Loop Detector Profile",
        kind="select",
        default=DEFAULT_LOOP_DETECTOR_PROFILE,
        choices=VALID_LOOP_DETECTOR_PROFILES,
        description="Per-language over-thinking detector profile.",
    ),
    ConfigField(
        key="loop_breaker_mode",
        group="generation",
        label="Loop Breaker Mode",
        kind="select",
        default=DEFAULT_LOOP_BREAKER_MODE,
        choices=VALID_LOOP_BREAKER_MODES,
        description="Action when reasoning loop is detected (off | monitor | nudge).",
    ),
    # --- Flare / Helios Engine ---
    ConfigField(
        key="max_concurrency",
        group="engine",
        label="Max Engine Concurrency",
        kind="int",
        default=8,
        min_value=1,
        max_value=8,
        requires_restart=True,
        description="Concurrent inference slots (C8 compiled maximum on Qwen4-35B-A3B-DUO-FLARE).",
    ),
    ConfigField(
        key="mtp_draft_tokens",
        group="engine",
        label="MTP Draft Tokens",
        kind="int",
        default=7,
        min_value=0,
        max_value=7,
        requires_restart=True,
        description="Multi-Token Prediction adaptive draft length (7 gives ~3.96x C8 decode speedup).",
    ),
    ConfigField(
        key="embedding_table_storage",
        group="engine",
        label="PLE Embedding Storage",
        kind="select",
        default="ram",
        choices=("ram", "disk", "gpu"),
        requires_restart=True,
        description="Per-layer embedding table storage (ram = ~19 GiB host RAM, highest throughput; disk = low RAM).",
    ),
    ConfigField(
        key="memory_limit",
        group="engine",
        label="GPU VRAM Limit",
        kind="str",
        default="84G",
        requires_restart=True,
        description="Flare --memory-limit flag (84G recommended on RTX PRO 6000 96 GiB).",
    ),
    ConfigField(
        key="scheduler_policy",
        group="engine",
        label="Scheduler Policy",
        kind="select",
        default="throughput",
        choices=("throughput", "latency"),
        requires_restart=True,
        description="Flare continuous batching scheduler policy.",
    ),
    ConfigField(
        key="scheduler_checkpoint_extra_work_fraction",
        group="engine",
        label="Checkpoint Extra Work Fraction",
        kind="float",
        default=0.0,
        min_value=0.0,
        max_value=1.0,
        requires_restart=True,
        description="Fraction of scheduler work reserved for speculative checkpoints (0.0 for max decode).",
    ),
    ConfigField(
        key="prefix_cache_memory_gb",
        group="engine",
        label="Host Prefix Cache Memory",
        kind="int",
        default=0,
        min_value=0,
        max_value=64,
        unit="GiB",
        requires_restart=True,
        description="Host RAM warm prefix cache budget (0 = strict cold host cache).",
    ),
    ConfigField(
        key="prefix_cache_disk_max_write_gb_per_day",
        group="engine",
        label="Prefix Cache NVMe Write Cap",
        kind="int",
        default=0,
        min_value=0,
        max_value=100,
        unit="GiB/day",
        requires_restart=True,
        description="Daily NVMe TBW write limit for prefix cache spill (0 = no disk writes).",
    ),
    # --- Agent Loop & Verification ---
    ConfigField(
        key="context_mode",
        group="agent",
        label="Context Mode",
        kind="select",
        default=DEFAULT_CONTEXT_MODE,
        choices=VALID_CONTEXT_MODES,
        description="Memory management policy (kv_os composable bricks vs legacy linear).",
    ),
    ConfigField(
        key="max_agent_rounds",
        group="agent",
        label="Max Agent Tool Rounds",
        kind="int",
        default=16,
        min_value=1,
        max_value=64,
        description="Maximum tool-use iterations per agent turn.",
    ),
    ConfigField(
        key="bash_timeout_s",
        group="agent",
        label="Shell Command Timeout",
        kind="int",
        default=120,
        min_value=5,
        max_value=1800,
        unit="s",
        description="Default timeout for agent shell commands and test runs.",
    ),
    ConfigField(
        key="turn_timeout_s",
        group="agent",
        label="Inference Turn Timeout",
        kind="float",
        default=float(DEFAULT_TURN_TIMEOUT_S),
        min_value=30.0,
        max_value=7200.0,
        unit="s",
        description="Per-turn HTTP timeout for long thinking completions.",
    ),
    ConfigField(
        key="swarm_max_workers",
        group="agent",
        label="Swarm Parallel Workers",
        kind="int",
        default=8,
        min_value=1,
        max_value=8,
        description="Maximum concurrent swarm fan-out lanes (matches C8 engine).",
    ),
    ConfigField(
        key="dws_enabled",
        group="agent",
        label="Differential Witness Synthesis (DWS)",
        kind="bool",
        default=False,
        description="Run clean-KV self-authored differential probe in sandbox before consolidation.",
    ),
    ConfigField(
        key="dws_probe_timeout_s",
        group="agent",
        label="DWS Sandbox Probe Timeout",
        kind="int",
        default=22,
        min_value=5,
        max_value=120,
        unit="s",
        description="Per-variant container timeout when executing differential witness probes.",
    ),
    # --- Hippocampal Router & Sensor #2 Confidence Gate ---
    ConfigField(
        key="router_confidence_gate_enabled",
        group="router",
        label="Confidence-Gated Brick Mounting (Sensor #2)",
        kind="bool",
        default=True,
        description="Abstain (abstain_trust_l3) instead of mounting low-confidence distractor shards.",
    ),
    ConfigField(
        key="router_confidence_min_margin",
        group="router",
        label="Min Top-1 / Top-2 Margin Ratio",
        kind="float",
        default=DEFAULT_MIN_MARGIN_RATIO,
        min_value=1.0,
        max_value=10.0,
        unit="x",
        description="Minimum top1 / max(top2, eps) sharpness ratio required to mount a hot brick.",
    ),
    ConfigField(
        key="router_confidence_min_score",
        group="router",
        label="Min Top-1 Routing Score",
        kind="float",
        default=DEFAULT_MIN_TOP1_SCORE,
        min_value=0.0,
        max_value=100.0,
        description="Minimum absolute BM25+IDF+graph score for the top brick before mounting.",
    ),
    ConfigField(
        key="router_confidence_min_rare_hits",
        group="router",
        label="Min Rare Symbol IDF Hits",
        kind="int",
        default=DEFAULT_MIN_RARE_HITS,
        min_value=0,
        max_value=10,
        unit="symbols",
        description="Minimum exact rare-symbol IDF hits required in the top brick to clear the confidence gate.",
    ),
    ConfigField(
        key="router_confidence_rare_idf_floor",
        group="router",
        label="Rare Symbol IDF Floor",
        kind="float",
        default=DEFAULT_RARE_SYMBOL_IDF_FLOOR,
        min_value=0.0,
        max_value=10.0,
        description="Minimum IDF threshold for an exact symbol match to count as a rare symbol hit.",
    ),
    ConfigField(
        key="router_confidence_max_cluster_k",
        group="router",
        label="Max Mounted Cluster Bricks",
        kind="int",
        default=DEFAULT_MAX_CLUSTER_K,
        min_value=1,
        max_value=8,
        unit="bricks",
        description="Maximum bricks mounted when Sensor #2 selects mount_cluster on coupled AST/Hebbian shards.",
    ),
    ConfigField(
        key="router_sigreg_fallback_enabled",
        group="router",
        label="L1.5 SIGReg Fallback Channel",
        kind="bool",
        default=DEFAULT_SIGREG_FALLBACK_ENABLED,
        description="Enable L1.5 isotropic D=128 SIGReg cosine fallback when L1 Symbol-IDF abstains (solves prose blind spot).",
    ),
    ConfigField(
        key="router_sigreg_margin_threshold",
        group="router",
        label="SIGReg Top1-Top2 Margin Threshold",
        kind="float",
        default=DEFAULT_SIGREG_MARGIN_THRESHOLD,
        min_value=0.0,
        max_value=2.0,
        description="Calibrated isotropic D=128 cosine margin (top1 - top2) required for Channel 2 SIGReg fallback (0.047 default).",
    ),
    ConfigField(
        key="router_sigreg_chunk_agg",
        group="router",
        label="SIGReg Multi-Chunk Aggregation",
        kind="select",
        default=DEFAULT_SIGREG_CHUNK_AGG,
        choices=VALID_SIGREG_CHUNK_AGGS,
        description="Aggregation rule across multi-chunk brick embeddings (top2 | max | mean).",
    ),
    ConfigField(
        key="router_dual_idf_margin_threshold",
        group="router",
        label="Dual-Channel L1 IDF Margin Ratio",
        kind="float",
        default=DEFAULT_DUAL_IDF_MARGIN_THRESHOLD,
        min_value=1.0,
        max_value=10.0,
        unit="x",
        description="Channel 1 L1 Symbol-IDF sharpness ratio required before falling back to L1.5 SIGReg (1.25 calibrated).",
    ),
    ConfigField(
        key="router_dual_idf_min_rare_hits",
        group="router",
        label="Dual-Channel L1 Min Rare Symbol Hits",
        kind="int",
        default=DEFAULT_DUAL_IDF_MIN_RARE_HITS,
        min_value=0,
        max_value=10,
        unit="symbols",
        description="Minimum rare-symbol hits for Channel 1 L1 Symbol-IDF to fire ahead of L1.5 SIGReg (2 calibrated).",
    ),
    ConfigField(
        key="auto_router_enabled",
        group="router",
        label="Unified Auto-Router v2 Enabled",
        kind="bool",
        default=True,
        description="Enable 100% blind Auto-Router v2 ingest classification, prose-safe Ch1 IDF guard, and Auto K-regime policy.",
    ),
    ConfigField(
        key="sigreg_checkpoint_path",
        group="router",
        label="Native Qwen4 SIGReg Checkpoint (.npz)",
        kind="str",
        default=DEFAULT_QWEN4_SIGREG_CHECKPOINT,
        description="Path to frozen native Qwen4 SIGReg projector .npz sidecar (128-d FP16, zero-torch pure-NumPy load).",
    ),
    ConfigField(
        key="compose_mode_k_threshold",
        group="router",
        label="Auto K-Regime JEPA-Ortho Threshold",
        kind="int",
        default=DEFAULT_COMPOSE_MODE_K_THRESHOLD,
        min_value=2,
        max_value=32,
        unit="bricks",
        description="Brick count threshold K at which Auto-Router switches from decay_blend (K<=4) to jepa_gdn_ortho_sym_norm (K>=8).",
    ),
    ConfigField(
        key="ast_cow_skip_cosmetic",
        group="router",
        label="AST-CoW Skip Cosmetic Edits",
        kind="bool",
        default=True,
        description="Use canonical_ast_hash to skip KV brick invalidation on cosmetic-only edits (comments/whitespace/docstrings/locals).",
    ),
    # --- 16-Mode Reflection, 75% Wrap & Reflect & Sensor #6 Drift Monitor ---
    ConfigField(
        key="context_reset_fill_threshold",
        group="reflection",
        label="Context Reset Watchdog Fill Threshold",
        kind="float",
        default=0.75,
        min_value=0.50,
        max_value=0.95,
        unit="ratio",
        description="Context fill ratio (default 0.75) that triggers Chronological Ledger wrap & Residual Delta-Harvesting reset.",
    ),
    ConfigField(
        key="wrap_reflect_threshold_pct",
        group="reflection",
        label="Wrap & Reflect Soft-Trigger Threshold",
        kind="float",
        default=DEFAULT_WRAP_REFLECT_THRESHOLD_PCT,
        min_value=0.50,
        max_value=0.95,
        unit="ratio",
        description="Context utilization ratio (default 0.75 = 25% remaining) that triggers deliberate Wrap & Reflect rehydration.",
    ),
    ConfigField(
        key="micro_challenge_retry_threshold",
        group="reflection",
        label="Micro-Challenge Retry Threshold",
        kind="int",
        default=DEFAULT_MICRO_CHALLENGE_RETRY_THRESHOLD,
        min_value=1,
        max_value=10,
        unit="retries",
        description="Consecutive failures before Trigger 1 fires clean-KV ['abductive', 'reductionist'] micro-challenge.",
    ),
    ConfigField(
        key="idle_swr_reflection_enabled",
        group="reflection",
        label="Idle-GPU SWR 16-Mode Reflection",
        kind="bool",
        default=DEFAULT_IDLE_SWR_REFLECTION_ENABLED,
        description="Enable end-of-session / idle-GPU 16-mode Sharp-Wave Ripple reflection & Hebbian consolidation.",
    ),
    ConfigField(
        key="reflection_default_mode_pack",
        group="reflection",
        label="Default Decision Challenge Pack",
        kind="select",
        default=DEFAULT_REFLECTION_MODE_PACK,
        choices=VALID_REFLECTION_MODE_PACKS,
        description="Default clean-KV fan-out mode pack for 'Challenge This Decision' (4-core or 16-full across 2 C8 waves).",
    ),
    ConfigField(
        key="drift_alert_rehearsal_rate",
        group="reflection",
        label="Sensor #6 Rehearsal Drift Alert Rate",
        kind="float",
        default=DEFAULT_DRIFT_ALERT_REHEARSAL_RATE,
        min_value=0.01,
        max_value=1.0,
        unit="rate",
        description="Rolling double-</think> rehearsal rate threshold that emits a Sensor #6 drift alert.",
    ),
)

FIELD_BY_KEY: dict[str, ConfigField] = {f.key: f for f in CONFIG_FIELDS}

CONFIG_PRESETS: dict[str, dict[str, Any]] = {
    "blackforge_flare_c8_fast": {
        "label": "Blackforge Flare C8 Fast (4,225 t/s)",
        "description": "Verified audited C8 preset: MTP=7, RAM-PLE, 84G VRAM, 256k default output, zero entropy overhead.",
        "values": {
            "default_max_tokens": 262144,
            "dpo_scale": 0.35,
            "monitor_entropy": False,
            "max_concurrency": 8,
            "mtp_draft_tokens": 7,
            "embedding_table_storage": "ram",
            "memory_limit": "84G",
            "scheduler_policy": "throughput",
            "scheduler_checkpoint_extra_work_fraction": 0.0,
            "prefix_cache_memory_gb": 0,
            "prefix_cache_disk_max_write_gb_per_day": 0,
            "swarm_max_workers": 8,
        },
    },
    "blackforge_flare_c8_low_ram": {
        "label": "Blackforge Flare C8 Low-RAM (3,246 t/s)",
        "description": "Same MTP=7 C8 speed tier with disk-backed PLE when host RAM is shared with other workloads.",
        "values": {
            "default_max_tokens": 262144,
            "dpo_scale": 0.35,
            "monitor_entropy": False,
            "max_concurrency": 8,
            "mtp_draft_tokens": 7,
            "embedding_table_storage": "disk",
            "memory_limit": "84G",
            "scheduler_policy": "throughput",
            "scheduler_checkpoint_extra_work_fraction": 0.0,
            "prefix_cache_memory_gb": 0,
            "prefix_cache_disk_max_write_gb_per_day": 0,
            "swarm_max_workers": 8,
        },
    },
    "blackforge_diagnostic_entropy": {
        "label": "Diagnostic Entropy Telemetry",
        "description": "Enables top-20 logprobs entropy telemetry and loop monitor for deep diagnostic captures.",
        "values": {
            "default_max_tokens": 262144,
            "monitor_entropy": True,
            "loop_breaker_mode": "monitor",
        },
    },
    "flare-h7-jepa-ortho-cuda": {
        "label": "Candidate Flare H7 JEPA-Ortho CUDA (Auto-Router v2)",
        "description": (
            "Candidate Flare H7 CUDA JEPA-GDN-Ortho compose preset "
            f"({CANDIDATE_FLARE_JEPA_ORTHO_BIN}; keeps pinned flare-h7-ee114101 untouched): "
            "C8 MTP=7 RAM-PLE 84G, 256k default output, Auto-Router v2 + K>=8 jepa_gdn_ortho_sym_norm."
        ),
        "values": {
            "default_max_tokens": 262144,
            "dpo_scale": 0.35,
            "monitor_entropy": False,
            "max_concurrency": 8,
            "mtp_draft_tokens": 7,
            "embedding_table_storage": "ram",
            "memory_limit": "84G",
            "scheduler_policy": "throughput",
            "scheduler_checkpoint_extra_work_fraction": 0.0,
            "prefix_cache_memory_gb": 0,
            "prefix_cache_disk_max_write_gb_per_day": 0,
            "swarm_max_workers": 8,
            "auto_router_enabled": True,
            "compose_mode_k_threshold": 8,
            "ast_cow_skip_cosmetic": True,
            "context_reset_fill_threshold": 0.75,
        },
    },
}


def default_config_values() -> dict[str, Any]:
    return {f.key: f.default for f in CONFIG_FIELDS}


def build_flare_cli_args(
    values: Mapping[str, Any],
    *,
    bin_path: str,
    model_path: str,
    trust_store: str,
    publisher_keys: str,
    host: str = "127.0.0.1",
    port: int = 18091,
    gpus: str = "0",
    lora_peft: Optional[str] = None,
) -> list[str]:
    """Build exact Flare CLI argv directly from centralized runtime config values."""
    cfg = default_config_values()
    cfg.update(values)
    args = [
        str(bin_path),
        "run",
        str(model_path),
        "--trust-store",
        str(trust_store),
        "--publisher-keys",
        str(publisher_keys),
        "--offline",
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--gpus",
        str(gpus),
        "--max-concurrency",
        str(int(cfg["max_concurrency"])),
        "--mtp-draft-tokens",
        str(int(cfg["mtp_draft_tokens"])),
        "--scheduler-policy",
        str(cfg["scheduler_policy"]),
        "--scheduler-checkpoint-extra-work-fraction",
        str(cfg["scheduler_checkpoint_extra_work_fraction"]),
        "--embedding-table-storage",
        str(cfg["embedding_table_storage"]),
        "--prefix-cache-memory",
        str(int(cfg["prefix_cache_memory_gb"])),
        "--prefix-cache-disk-max-write-gb-per-day",
        str(int(cfg["prefix_cache_disk_max_write_gb_per_day"])),
        f"--memory-limit={cfg['memory_limit']}",
    ]
    if lora_peft and float(cfg["dpo_scale"]) > 0.0:
        args.extend(["--lora-peft", str(lora_peft), "--lora-scale", f"{float(cfg['dpo_scale']):g}"])
    return args


class RuntimeConfigStore:
    """Validated, JSON-persisted single-source-of-truth config store for Studio & runners."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self._path = Path(path) if path is not None else None
        self._values: dict[str, Any] = default_config_values()
        if self._path is not None and self._path.is_file():
            self._load()

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, Mapping):
            return
        for k, v in raw.items():
            field = FIELD_BY_KEY.get(str(k))
            if field is None:
                continue
            try:
                self._values[field.key] = field.validate(v)
            except ValueError:
                pass

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._values, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self._path)

    def values(self) -> dict[str, Any]:
        return dict(self._values)

    def get(self, key: str) -> Any:
        if key not in FIELD_BY_KEY:
            raise KeyError(f"Unknown config key: {key!r}")
        return self._values[key]

    def update(self, patch: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, Mapping):
            raise ValueError("Configuration patch must be a JSON object")
        validated: dict[str, Any] = {}
        restart_keys: list[str] = []
        live_keys: list[str] = []
        for k, v in patch.items():
            key = str(k)
            field = FIELD_BY_KEY.get(key)
            if field is None:
                raise ValueError(f"Unknown config key: {key!r}")
            clean = field.validate(v)
            validated[key] = clean
            if self._values.get(key) != clean:
                if field.requires_restart:
                    restart_keys.append(key)
                else:
                    live_keys.append(key)
        self._values.update(validated)
        self._save()
        return {
            "values": self.values(),
            "updated": sorted(validated.keys()),
            "applied_live": sorted(live_keys),
            "requires_restart": sorted(restart_keys),
        }

    def apply_preset(self, preset_id: str) -> dict[str, Any]:
        preset = CONFIG_PRESETS.get(str(preset_id))
        if preset is None:
            raise ValueError(f"Unknown preset {preset_id!r}; valid presets: {sorted(CONFIG_PRESETS)}")
        res = self.update(preset["values"])
        res["preset"] = str(preset_id)
        return res

    def snapshot(self) -> dict[str, Any]:
        return {
            "values": self.values(),
            "groups": list(CONFIG_GROUPS),
            "schema": [f.to_schema_dict() for f in CONFIG_FIELDS],
            "presets": {
                pid: {"label": p["label"], "description": p["description"], "values": dict(p["values"])}
                for pid, p in CONFIG_PRESETS.items()
            },
        }
