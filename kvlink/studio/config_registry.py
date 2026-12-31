"""Centralized, schema-driven runtime configuration registry for KVDeck Studio & CLI runners.

Single source of truth for generation, Flare/Helios engine, and agent-loop settings so
controls are defined once, validated once, persisted cleanly to JSON, rendered directly
in the Studio UI from `schema`, and translated into exact Flare CLI flags via
`build_flare_cli_args()`.
"""
from __future__ import annotations

import functools
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from kvlink.known_folder import name_of
from kvlink.model_settings import OWN_KEYS, own_value

from kvlink.studio.adapters import (
    AUTO_COMPOSE_MODE,
    COMPOSE_MODES,
    DEFAULT_DPO_SCALE,
    DEFAULT_LOOP_BREAKER_MODE,
    DEFAULT_LOOP_DETECTOR_PROFILE,
    DEFAULT_THINKING_MAX_TOKENS,
    DPO_SCALE_MAX,
    DPO_SCALE_MIN,
    MIN_THINKING_MAX_TOKENS,
    VALID_LOOP_BREAKER_MODES,
    VALID_LOOP_DETECTOR_PROFILES,
)
from kvlink.studio.agent_policy import (
    DEFAULT_CONTEXT_MODE,
    VALID_CONTEXT_MODES,
)
from kvlink.studio.brick_fronts import STORE_BEHIND
from kvlink.studio.old_defaults import BRAKE_MARK, chosen_brake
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
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not abs(raw) < 1e300:  # nor "not a number", nor one that no float holds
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
    {"id": "keystone", "label": "Keystone-KVB & Compose"},
    {"id": "lightning", "label": "Lightning-5M Paging"},
    {"id": "kvcore", "label": "Memory Core (.kvcore/)"},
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
        description="Gate-1 bit-exact query adapter scale (0.0 disables, 0.35 is the default).",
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
        label="End thinking that repeats itself",
        kind="select",
        default=DEFAULT_LOOP_BREAKER_MODE,
        choices=VALID_LOOP_BREAKER_MODES,
        description=(
            "Now and then a model writes the same words in its thinking again and again, for minutes, and never comes to an answer. nudge: the model "
            "server notices it and ends the thinking, and the model answers with what it has until then. A line at the answer says so. Thinking of less "
            "than 12,000 tokens is never ended. monitor: nothing is ended, only figures about it are shown on the older page. off: neither. It needs our "
            "Flare. With any other server nothing changes."
        ),
    ),
    ConfigField(
        key="keep_thinking",
        group="generation",
        label="What the model gets back of its own thinking",
        kind="select",
        default="full",
        choices=("full", "what_matters", "off"),
        description=(
            "For the chat and the coding agent, here and in kvdeck chat. full: all that it thought before, so it still knows why it decided something. "
            "This takes room; when room gets short, the oldest thinking leaves first and a line says so. what_matters: longer thinking is summed up "
            "beside the work, and the whole goes along until the sum-up is there. off: nothing goes back. Your conversation keeps the thinking in any case. "
            "Works with Flare, vLLM, SGLang, llama.cpp and Ollama; with Ollama nothing is summed up, the whole goes along."
        ),
    ),
    ConfigField(
        key="read_ahead",
        group="generation",
        label="Read ahead in the quiet time",
        kind="select",
        default="on",
        choices=("on", "off"),
        description=(
            "on: after an answer, while nobody waits, the model server already reads the beginning of your next question, so its first word comes sooner. "
            "For this the graphics card or the processor works for some seconds after an answer, on a slow computer for minutes. off: it reads all of it "
            "when you ask. Nothing else changes."
        ),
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
        choices=("throughput", "balanced", "interactive", "latency"),
        requires_restart=True,
        description="Flare continuous batching scheduler policy.",
    ),
    ConfigField(
        key="scheduler_checkpoint_extra_work_fraction",
        group="engine",
        label="Checkpoint Extra Work Fraction (Legacy v0.7.5)",
        kind="float",
        default=0.0,
        min_value=0.0,
        max_value=1.0,
        requires_restart=True,
        description="Legacy v0.7.5 CLI flag; retired on v0.7.6+ unified Flare CLI (configured via config.toml).",
    ),
    ConfigField(
        key="kv_cache_extend",
        group="engine",
        label="Model States of Files in the Computer's Memory",
        kind="select",
        default="off",
        choices=("off", "auto", "ram"),
        requires_restart=True,
        description=(
            "Flare's --kv-cache-extend: stored files then keep their model states in the computer's memory, and a small card has room for "
            "more of them. Leave it off for now: while you load more and more files, text gets there too, and storing one file has taken "
            "about a minute. KVDeck does not start the model server; what counts is what Flare was started with."
        ),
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
        key="agent_minutes",
        group="agent",
        label="Longest time for one request to the coding agent",
        kind="float",
        default=0.0,
        min_value=0,
        unit="minutes",
        description=(
            "Empty or 0: no limit. The coding agent works until it is done or you press Stop. With a limit it hears shortly "
            "before that the time is nearly over, and sums up. Time in which it waits for your yes does not count. It also counts in kvdeck chat, but not with its older agent."
        ),
    ),
    ConfigField(
        key="connected_tool_minutes",
        group="agent",
        label="Longest time for one call of a connected tool",
        kind="float",
        default=10.0,
        min_value=0,
        unit="minutes",
        description=(
            "For tools of MCP servers. After that the model hears that no answer came, and goes on. A step in a browser or a database can take minutes, and "
            "without any limit a run with nobody there would stand still for ever if a server hangs. Empty or 0: no limit. Stop ends the waiting at any time."
        ),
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
        label="Join with jepa_gdn_ortho_sym_norm from so many bricks on",
        kind="int",
        default=DEFAULT_COMPOSE_MODE_K_THRESHOLD,
        min_value=0,
        max_value=32,
        unit="bricks",
        description=(
            "Only for Studio's chat. 0, the default: never, decay_blend is used from 3 bricks on. Any other number: from there on, "
            "up to 33 bricks, jepa_gdn_ortho_sym_norm. It needs the states of all files on the card, about 70 MiB each."
        ),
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
    # --- Keystone-KVB (A9-Prod), GDN Mount Damping & Compose Mode ---
    ConfigField(
        key="keystone_autoboost_enabled",
        group="keystone",
        label="Keystone-AutoBoost (A9-Prod)",
        kind="bool",
        default=False,
        description="Relevance-gated (tau = 0.05) dynamic anchor boost on full/QSA layers; exact 0-diff bypass when disabled.",
    ),
    ConfigField(
        key="keystone_boost_b",
        group="keystone",
        label="Keystone Boost Factor (b)",
        kind="float",
        default=1.5,
        min_value=1.0,
        max_value=4.0,
        description="Relevance-gated anchor boost factor b (1.0–4.0, tau = 0.05; 1.0 = exact bit-identical bypass).",
    ),
    ConfigField(
        key="keystone_bayram_nope_exclusion",
        group="keystone",
        label="Bayram NoPE Copy-Head Exclusion",
        kind="bool",
        default=True,
        description="Pin exact-copy NoPE retrieval query heads strictly to b = 1.0 (zero GQA KV-head collision).",
    ),
    ConfigField(
        key="gamma_gdn",
        group="keystone",
        label="GDN Mount Damping (gamma_gdn)",
        kind="float",
        default=1.0,
        min_value=0.0,
        max_value=1.0,
        description="1.0 = homogeneous single-repo default (Table 44); 0.5 = heterogeneous/cross-domain anti-bleed opt-in (Table 37/38). Avoid 0.0 (+63% thinking inflation).",
    ),
    ConfigField(
        key="compose_mode",
        group="keystone",
        label="How loaded files are joined",
        kind="select",
        default=AUTO_COMPOSE_MODE,
        choices=(AUTO_COMPOSE_MODE, *COMPOSE_MODES),
        description=(
            "auto: decay_blend from 3 loaded bricks on. From 6 on a newer Flare reads only the states of the first brick and of the "
            "last four for it and keeps the others in the computer's memory. With up to 16 bricks that got 1,230 of 1,268 answers "
            "right, and the way before it, which changed to jepa_gdn_ortho_sym_norm at 8 bricks, 1,232 (one model). "
            "jepa_gdn_ortho_sym_norm needs the states of all files on the card, and seconds from 34 bricks on."
        ),
    ),
    ConfigField(
        key="second_reader",
        group="keystone",
        label="Second reader",
        kind="select",
        default="off",
        choices=("off", "on"),
        description=(
            "on: if the model keeps going round in circles over loaded files, KVDeck also asks the same question with the files as "
            "plain text and shows the answer that is ready first."
        ),
    ),
    ConfigField(
        key="compile_on_save",
        group="keystone",
        label="Get saved files ready at once",
        kind="select",
        default="off",
        choices=("off", "on", "all"),
        description=(
            "on: when a loaded file is saved, in whatever editor, it is compiled right away and not only when the next question "
            "comes. all: a few seconds later the files stored after it, which still remember its old lines, are stored again too, so "
            "that a question finds everything ready. Both wait while the server is busy or the card is full, and of several files "
            "saved at once a later one may wait until those before it are ready. "
            "Linux only, and only for changes made on this computer; elsewhere nothing changes."
        ),
    ),
    ConfigField(
        key="asked_file",
        group="keystone",
        label="Text of the file you ask about",
        kind="select",
        default="on",
        choices=("on", "off"),
        description=(
            "With many loaded files the model sometimes takes one for another. on: if your question names a loaded file, or has a name or value from "
            "the code that stands in only some of the files, or the words of one file's name and folder, the text of these files goes along once more, "
            "right beside the question. This is done as long as KVDeck expects the model server to read it in a second at most; else the files go "
            "as they are stored. A question that points at no file goes as before. off: the files always go only as they are stored. The files stay loaded either way."
        ),
    ),
    ConfigField(
        key="after_edit",
        group="keystone",
        label="Questions right after a change",
        kind="select",
        default="some",
        choices=("text", "some", "note", "off"),
        description=(
            "When a loaded file changes, the files stored after it still remember its old lines until KVDeck has a quiet moment to store them "
            "again. This is about a question that comes before that. some: KVDeck sends those files along as plain text, as long as it expects the "
            "model server to read them in a second at most. If they are too many, it sends only those that still have a removed line themselves, if "
            "they fit into that second, and uses the others as they are stored. The answer then begins a little later, with several questions at "
            "once by some seconds. text: all of these files or none. note: like text, and when they are too many, a few lines in front of the "
            "changed file say which other files still have the old lines. off: no text and no waiting for it, but the answer mixes up old and new "
            "lines more often. The answer says what went along."
        ),
    ),
    ConfigField(
        key=STORE_BEHIND,
        group="keystone",
        label="Read only what has changed",
        kind="select",
        default="on",
        choices=("on", "off"),
        description=(
            "When a loaded file changes, the files that KVDeck had stored after it are stored again in a quiet moment. on: the model server reads only "
            "these files, and mostly none of the text in front of them again, so that they are ready within seconds. In projects of more than about 100,000 "
            "tokens one of them is read with all text in front now and then. While the server still has that text, a file is stored behind it all the same, if "
            "the Flare is new enough to say so. Answers "
            "may be right a little less often: 689 of 768 in our tests with large projects, against 696 with off. A changed file that can no longer stay "
            "in its place is stored last, and a question that comes right after the change gets it as plain text. off: the files are stored behind "
            "the text itself. If the server does not have that any more, it reads all of it again, which can take over a minute in a large project. Choose off if every "
            "last answer counts. It needs a Flare that can do this. With any other server nothing changes."
        ),
    ),
    ConfigField(
        key="keep_taken_out",
        group="keystone",
        label="Keep files that you take out ready",
        kind="select",
        default="all",
        choices=("all", "few", "off"),
        description=(
            "Files that you take out can stay on the model server, so that they are there at once when they come back. all: as many as it "
            "has room for, also those of your other conversations; they leave first when you or others need the room. few: the last eight. off: they "
            "leave at once and are read again; for a server that you share with programs that count its free memory before they start."
        ),
    ),
    ConfigField(
        key="agent_commands",
        group="keystone",
        label="Commands of the coding agent",
        kind="select",
        default="auto",
        choices=("auto", "ask"),
        description=(
            "auto: KVDeck's own agent runs its commands without asking, and Undo takes back what they did to the files of the project. You are still "
            "asked before a command whose words show that it sends something away, touches hidden files, deletes or writes outside of the project, "
            "takes the rights of the administrator, installs for the whole computer or ends other programs. KVDeck does not look into scripts. "
            "ask: before each command, except those that only look, such as ls or git status. "
            "In kvdeck chat too: with auto it runs all commands, and asks before the model reads an output that holds text of a hidden file."
        ),
    ),
    ConfigField(
        key="terminal_from_other_computers",
        group="keystone",
        label="Type in the terminal from other computers",
        kind="bool",
        default=False,
        description=(
            "Whoever has the address of this page with its key could then run any command here, from a phone for example. Without it another computer can "
            "only read along. It can only be changed at the computer on which KVDeck runs; for one without a screen, start KVDeck with --terminal-from-other-computers."
        ),
    ),
    ConfigField(
        key="terminal_keep_mb",
        group="keystone",
        label="Output that a terminal keeps",
        kind="int",
        default=4,
        min_value=1,
        max_value=1024,
        unit="MB",
        description="So much of the last output comes back after a reload of the page. It is kept in memory only, for each terminal, and counts for terminals that are opened from now on.",
    ),
    ConfigField(
        key="second_try",
        group="keystone",
        label="Second try when tests fail",
        kind="select",
        default="off",
        choices=("off", "on"),
        description=(
            "on: if the coding agent is done and its tests still fail, KVDeck sets its edits aside and lets it try once more, knowing "
            "what went wrong. The same tests run again and the better result stays. Files that you changed in the meantime are never "
            "touched. If you allow each command yourself, you are asked in the second try too, and your yes to the tests also covers one "
            "more run to compare. No second try if an edit needed your yes. Takes about as long as one more answer."
        ),
    ),
    ConfigField(
        key="load_found_files",
        group="keystone",
        label="Load the files a question needs",
        kind="select",
        default="off",
        choices=("off", "100k", "200k", "all"),
        description=(
            "At the first question of a conversation KVDeck searches the project and loads what it finds, best first: up to "
            "100,000 or 200,000 tokens, or all that the server has room for. The first answer "
            "begins later for it: about 10 seconds with 100,000 tokens on a free server, minutes with all or on a busy one. "
            "Nothing that you have loaded leaves for it, and Undo takes it back. The coding agent keeps these files as long as the server "
            "has room for them."
        ),
    ),
    ConfigField(
        key="first_place",
        group="generation",
        label="Choose the right place by itself",
        kind="select",
        default="on",
        choices=("on", "off"),
        description=(
            "on: before a request in a conversation the model that answers there first says in one word whether it is work in the project's "
            "folder or something to answer. For work the page changes to the coding agent and shows the files beside the conversation; one "
            "click leads back. Only your own words decide. What you have chosen yourself in a conversation stays. The coding agent has "
            "the same rights as when you press its button. If the model does not answer in time, all goes on as without it."
        ),
    ),
    ConfigField(
        key="needed_files",
        group="keystone",
        label="Remember which files were needed",
        kind="select",
        default="off",
        choices=("off", "on"),
        description=(
            "on: after each answer KVDeck writes down which files were offered, which were loaded and which were needed, so that it can "
            "later choose better by itself. This stays on this computer, holds no text and no readable names, and leaves with a file "
            "that you hide or forget and with a conversation that you delete."
        ),
    ),
    # --- Lightning-5M (5M-Token Tier) Opt-In ---
    ConfigField(
        key="lightning_5m_enabled",
        group="lightning",
        label="Lightning-5M Sparse Paging",
        kind="bool",
        default=False,
        description="Opt-in 5M-token sparse KV paging tier; exact 0-overhead bypass when disabled.",
    ),
    ConfigField(
        key="lightning_5m_top_k_pages",
        group="lightning",
        label="Top-K Pages (top_k_pages)",
        kind="int",
        default=32,
        min_value=1,
        max_value=512,
        unit="pages",
        description="Active sparse page budget (32 pages = 2,048 tokens at 64 tok/page).",
    ),
    ConfigField(
        key="lightning_5m_brick_gap",
        group="lightning",
        label="Virtual MRoPE Brick Gap (brick_gap)",
        kind="int",
        default=128,
        min_value=0,
        max_value=2048,
        unit="tokens",
        description="Virtual MRoPE positional gap between stitched sparse bricks (default 128).",
    ),
    ConfigField(
        key="lightning_5m_k_cand",
        group="lightning",
        label="Candidate Scan Pool (k_cand)",
        kind="int",
        default=8192,
        min_value=256,
        max_value=65536,
        unit="tokens",
        description="ReLU-safe sink-exempt candidate scan pool size (default 8192).",
    ),
    # --- Portable .kvcore/ Memory Core ---
    ConfigField(
        key="kvcore_active_preset",
        group="kvcore",
        label="Active .kvcore/ Memory Core",
        kind="select",
        default="strict_systems_engineer_starter",
        choices=(
            "strict_systems_engineer_starter",
            "exploratory_architect_starter",
            "strict_systems_engineer",
            "exploratory_architect",
            "minimal_control",
        ),
        description="Portable 4-layer .kvcore/ starter bundle or SoulBasis preset (SHA-256 verified, B10 cascading tombstones, VoE alpha=0 calm dead-zone).",
    ),
)

FIELD_BY_KEY: dict[str, ConfigField] = {f.key: f for f in CONFIG_FIELDS}

CONFIG_PRESETS: dict[str, dict[str, Any]] = {
    "flare_c8_fast": {
        "label": "Flare C8 Fast",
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
    "flare_c8_low_ram": {
        "label": "Flare C8 Low-RAM",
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
    "diagnostic_entropy": {
        "label": "Diagnostic Entropy Telemetry",
        "description": "Enables top-20 logprobs entropy telemetry and loop monitor for deep diagnostic captures. Thinking that repeats itself is not ended with it.",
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
            f"({CANDIDATE_FLARE_JEPA_ORTHO_BIN}): "
            "C8 MTP=7 RAM-PLE 84G, 256k default output, Auto-Router v2. Studio's chat joins 8 to 33 bricks with "
            "jepa_gdn_ortho_sym_norm then, and the running states of all files stay on the card, about 70 MiB each. "
            "That stays set when you choose another preset: 0 in the setting for it ends it."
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


def _is_legacy_v075_flare_bin(bin_path: str) -> bool:
    p = str(bin_path)
    return "/relink-tools/" in p or p.endswith("flare-h7-ee114101")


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
    include_legacy_v075_flags: Optional[bool] = None,
) -> list[str]:
    """Build exact Flare CLI argv directly from centralized runtime config values."""
    cfg = default_config_values()
    cfg.update(values)
    legacy = _is_legacy_v075_flare_bin(bin_path) if include_legacy_v075_flags is None else bool(include_legacy_v075_flags)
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
    ]
    if legacy:
        args.extend([
            "--scheduler-checkpoint-extra-work-fraction",
            str(cfg["scheduler_checkpoint_extra_work_fraction"]),
        ])
    args.extend([
        "--embedding-table-storage",
        str(cfg["embedding_table_storage"]),
        "--prefix-cache-memory",
        str(int(cfg["prefix_cache_memory_gb"])),
        "--prefix-cache-disk-max-write-gb-per-day",
        str(int(cfg["prefix_cache_disk_max_write_gb_per_day"])),
    ])
    if not legacy:
        kv_ext = str(cfg.get("kv_cache_extend", "off"))
        if kv_ext:
            args.extend(["--kv-cache-extend", kv_ext])
    args.append(f"--memory-limit={cfg['memory_limit']}")
    if lora_peft and float(cfg["dpo_scale"]) > 0.0:
        args.extend(["--lora-peft", str(lora_peft), "--lora-scale", f"{float(cfg['dpo_scale']):g}"])
    return args


def normalize_config_patch(patch: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten structured feature dicts (`keystone_kvb`, `lightning_5m`, `kvcore`) into schema keys."""
    if not isinstance(patch, Mapping):
        raise ValueError("Configuration patch must be a JSON object")
    flat: dict[str, Any] = {}
    for raw_k, raw_v in patch.items():
        key = str(raw_k)
        if key == "keystone_kvb" and isinstance(raw_v, Mapping):
            if "enabled" in raw_v:
                flat["keystone_autoboost_enabled"] = raw_v["enabled"]
            if "boost_b" in raw_v:
                flat["keystone_boost_b"] = raw_v["boost_b"]
            elif "b" in raw_v:
                flat["keystone_boost_b"] = raw_v["b"]
            if "bayram_nope_exclusion" in raw_v:
                flat["keystone_bayram_nope_exclusion"] = raw_v["bayram_nope_exclusion"]
            if "gamma_gdn" in raw_v:
                flat["gamma_gdn"] = raw_v["gamma_gdn"]
            if "bos_in_r_sink_guard" in raw_v and raw_v["bos_in_r_sink_guard"] is False:
                raise ValueError("bos_in_r_sink_guard is always enforced and cannot be disabled")
            continue
        if key == "lightning_5m" and isinstance(raw_v, Mapping):
            if "enabled" in raw_v:
                flat["lightning_5m_enabled"] = raw_v["enabled"]
            if "top_k_pages" in raw_v:
                flat["lightning_5m_top_k_pages"] = raw_v["top_k_pages"]
            if "brick_gap" in raw_v:
                flat["lightning_5m_brick_gap"] = raw_v["brick_gap"]
            if "k_cand" in raw_v:
                flat["lightning_5m_k_cand"] = raw_v["k_cand"]
            continue
        if key == "kvcore":
            if isinstance(raw_v, Mapping):
                if "active_preset" in raw_v:
                    flat["kvcore_active_preset"] = raw_v["active_preset"]
                elif "preset_id" in raw_v:
                    flat["kvcore_active_preset"] = raw_v["preset_id"]
            elif isinstance(raw_v, str):
                flat["kvcore_active_preset"] = raw_v
            else:
                raise ValueError("kvcore must be a preset string or object with 'active_preset'")
            continue
        flat[key] = raw_v
    return flat


def build_structured_config_views(values: Mapping[str, Any]) -> dict[str, Any]:
    """Build structured views (`keystone_kvb`, `lightning_5m`, `compose_mode`, `kvcore`) from config values."""
    top_k_pages = int(values.get("lightning_5m_top_k_pages", 32))
    return {
        "keystone_kvb": {
            "enabled": bool(values.get("keystone_autoboost_enabled", False)),
            "boost_b": float(values.get("keystone_boost_b", 1.5)),
            "tau_gate": 0.05,
            "bayram_nope_exclusion": bool(values.get("keystone_bayram_nope_exclusion", True)),
            "bos_in_r_sink_guard": True,
            "gamma_gdn": float(values.get("gamma_gdn", 1.0)),
        },
        "lightning_5m": {
            "enabled": bool(values.get("lightning_5m_enabled", False)),
            "top_k_pages": top_k_pages,
            "top_k_tokens": top_k_pages * 64,
            "brick_gap": int(values.get("lightning_5m_brick_gap", 128)),
            "k_cand": int(values.get("lightning_5m_k_cand", 8192)),
            "vram_budget_gib_fp8_5m": 5.96,
            "sm120_scan_ms_range": "4.1-11.1 ms",
            "virtual_mrope_scatter_us": 25.2,
        },
        "compose_mode": str(values.get("compose_mode", AUTO_COMPOSE_MODE)),
        "kvcore": {
            "active_preset": str(values.get("kvcore_active_preset", "strict_systems_engineer_starter")),
        },
    }


def workspace_config_path(workspace_root: str | Path, state_dir: Optional[str | Path] = None) -> Path:
    """The settings file of a workspace, for Studio, `kvdeck chat` and `kvdeckd` alike. Creates nothing."""
    root = Path(workspace_root).resolve(strict=False)
    home = state_dir or os.environ.get("KVLINK_STATE_DIR") or Path.home() / ".local" / "state" / "kvlink"
    return Path(home) / f"config_{name_of(root, Path(home))}.json"


@functools.lru_cache(maxsize=None)
def _say_once(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class RuntimeConfigStore:
    """Validated, JSON-persisted single-source-of-truth config store for Studio & runners."""

    # The mode is kept in the file under a key of its own. Studio used to write its former default into `compose_mode` with
    # every other setting, though nothing followed it, so that value says nothing about what the user wants.
    _COMPOSE_KEY = "workspace_compose_mode"

    # In a settings file: the default for `compose_mode_k_threshold` of the KVDeck that wrote it. Until December 28, 2026 it was 8 and
    # was written with all others, so an 8 in a file without this mark is no choice. Any other number is one.
    _THRESHOLD_MARK = "compose_mode_k_threshold_default"

    # What the person has set for one model: {model: {"temperature": 0.0}}. A model that is not named here runs with its
    # maker's numbers (`kvlink.model_settings`).
    _OWN_KEY = "sampling_by_model"
    # Studio used to keep a temperature, top_p and top_k that no request carried. What the person had changed there is kept
    # here and offered on the page, but not sent: answers would change without anybody having asked for it now.
    _NEVER_KEY = "sampling_never_sent"
    _READ_ANEW = ("keep_thinking", "read_ahead")  # another KVDeck of this project can have changed them
    _FORMER_DEFAULTS = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}

    def __init__(self, path: Optional[Path] = None) -> None:
        self._path = Path(path) if path is not None else None
        self._values: dict[str, Any] = default_config_values()
        self._compose_stamp: Any = None
        self.compose_notice = ""
        self._own: dict[str, dict[str, Any]] = {}
        self._never: dict[str, Any] = {}
        if self._path is not None and self._path.is_file():
            self._load()
        self._read_compose_mode()

    def _known_compose_mode(self, raw: Any) -> str:
        """A mode this version knows, else `auto` and one line that says so."""
        mode = str(raw or AUTO_COMPOSE_MODE).strip()
        if mode == AUTO_COMPOSE_MODE or mode in COMPOSE_MODES:
            self.compose_notice = ""
            return mode
        self.compose_notice = f"compose_mode {mode[:60]!r} is not known here, so auto is used. Known: {', '.join((AUTO_COMPOSE_MODE, *COMPOSE_MODES))}"
        print(f"[kvdeck] {self.compose_notice}", file=sys.stderr, flush=True)
        return AUTO_COMPOSE_MODE

    def _file_stamp(self) -> tuple[int, int, int]:
        st = self._path.stat()
        return st.st_mtime_ns, st.st_size, st.st_ino

    def _read_compose_mode(self) -> None:
        """Take over the mode from the file if the file has changed: Studio and `kvdeck chat` can both be open and set it."""
        if self._path is None:
            return
        try:
            stamp = self._file_stamp()
            if stamp == self._compose_stamp:
                return
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raw, stamp = {}, None
            if self._compose_stamp is None:
                return
        except (OSError, ValueError):
            return
        self._compose_stamp = stamp
        if isinstance(raw, Mapping):
            self._read_sampling(raw)
            old = raw.get("compose_mode")  # written by an older Studio; only a choice of the user can have put this value there
            self._values["compose_mode"] = self._known_compose_mode(
                raw.get(self._COMPOSE_KEY, old if old == "decay_blend" else AUTO_COMPOSE_MODE)
            )
            for key in self._READ_ANEW:
                if raw.get(key) in FIELD_BY_KEY[key].choices:
                    self._values[key] = raw[key]

    def _read_sampling(self, raw: Mapping[str, Any]) -> None:
        def usable(values: Any) -> dict[str, Any]:
            out = {}
            for key, value in values.items() if isinstance(values, Mapping) else ():
                try:
                    out[key] = own_value(str(key), value)
                except ValueError:
                    pass
            return out

        if self._OWN_KEY in raw or self._NEVER_KEY in raw:
            by_model = raw.get(self._OWN_KEY)
            self._own = {str(m): v for m, values in (by_model.items() if isinstance(by_model, Mapping) else ()) if (v := usable(values))}
            self._never = usable(raw.get(self._NEVER_KEY))
        else:
            self._own = {}
            self._never = {k: v for k, v in usable({k: raw[k] for k in OWN_KEYS if k in raw}).items() if v != self._FORMER_DEFAULTS[k]}

    def own_sampling(self, model: str) -> dict[str, Any]:
        """What the person has set for this model, as it stands now; Studio and `kvdeck chat` can both be open."""
        self._read_compose_mode()  # reads the whole file anew if it has changed
        return dict(self._own.get(str(model), {}))

    def own_sampling_models(self) -> list[str]:
        self._read_compose_mode()
        return sorted(self._own)

    def sampling_never_sent(self) -> dict[str, Any]:
        self._read_compose_mode()
        return dict(self._never)

    def set_own_sampling(self, model: str, changes: Mapping[str, Any]) -> None:
        """Set values of the person's for one model. None takes one back: the maker's applies again."""
        if not str(model or "").strip():
            raise ValueError("No model is named, so nothing was saved.")
        clean = {key: None if value is None else own_value(key, value) for key, value in changes.items() if key in OWN_KEYS}
        if unknown := sorted(set(changes) - set(OWN_KEYS)):
            raise ValueError(f"Unknown setting of a model: {', '.join(unknown)}")
        self._read_compose_mode()
        mine = dict(self._own.get(str(model), {}))
        for key, value in clean.items():
            self._never.pop(key, None)  # decided now
            if value is None:
                mine.pop(key, None)
            else:
                mine[key] = value
        self._own.pop(str(model), None)
        if mine:
            self._own[str(model)] = mine
        self._save()

    def compose_setting(self) -> str:
        """How this workspace wants loaded files joined, as it stands now: `auto` or one of `COMPOSE_MODES`."""
        self._read_compose_mode()
        return str(self._values["compose_mode"])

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
            if field is None or field.key == "compose_mode":  # see _read_compose_mode
                continue
            if field.key == "loop_breaker_mode" and chosen_brake(raw) is None:
                continue
            if field.key == "compose_mode_k_threshold" and v == 8 and self._THRESHOLD_MARK not in raw:
                continue
            try:
                self._values[field.key] = field.validate(v)
            except ValueError as e:
                if field.key == "compose_mode_k_threshold":  # somebody has typed it into the file
                    _say_once(f"[kvdeck] {e}, so {field.default} is used.")

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)  # Studio keeps texts of files there
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        kept = {k: v for k, v in self._values.items() if k != "compose_mode"}
        kept[self._COMPOSE_KEY] = self._values["compose_mode"]
        kept[self._THRESHOLD_MARK] = DEFAULT_COMPOSE_MODE_K_THRESHOLD
        kept[self._OWN_KEY], kept[self._NEVER_KEY] = self._own, self._never
        kept[BRAKE_MARK] = DEFAULT_LOOP_BREAKER_MODE
        tmp.write_text(json.dumps(kept, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self._path)
        self._compose_stamp = self._file_stamp()

    def values(self) -> dict[str, Any]:
        self._read_compose_mode()
        return dict(self._values)

    def get(self, key: str) -> Any:
        if key not in FIELD_BY_KEY:
            raise KeyError(f"Unknown config key: {key!r}")
        if key == "compose_mode":
            return self.compose_setting()
        if key in self._READ_ANEW:
            self._read_compose_mode()
        return self._values[key]

    def on_disk(self, key: str) -> Any:
        """A setting as the file has it now. For `kvdeck chat`: Studio can change it meanwhile."""
        now = RuntimeConfigStore()
        now._path = self._path
        now._load()
        return now._values[key]

    def update(self, patch: Mapping[str, Any]) -> dict[str, Any]:
        self._read_compose_mode()  # or saving another setting would put back an older mode
        flat_patch = normalize_config_patch(patch)
        validated: dict[str, Any] = {}
        restart_keys: list[str] = []
        live_keys: list[str] = []
        for k, v in flat_patch.items():
            key = str(k)
            field = FIELD_BY_KEY.get(key)
            if field is None:
                raise ValueError(f"Unknown config key: {key!r}")
            clean = self._known_compose_mode(v) if key == "compose_mode" else field.validate(v)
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
            **build_structured_config_views(self._values),
        }

    def apply_preset(self, preset_id: str) -> dict[str, Any]:
        preset_id = str(preset_id).removeprefix("blackforge_")  # how three of them were called until December 2026
        preset = CONFIG_PRESETS.get(preset_id)
        if preset is None:
            raise ValueError(f"Unknown preset {preset_id!r}; valid presets: {sorted(CONFIG_PRESETS)}")
        res = self.update(preset["values"])
        res["preset"] = preset_id
        return res

    def snapshot(self) -> dict[str, Any]:
        vals = self.values()
        return {
            "values": vals,
            "groups": list(CONFIG_GROUPS),
            "schema": [f.to_schema_dict() for f in CONFIG_FIELDS],
            "presets": {
                pid: {"label": p["label"], "description": p["description"], "values": dict(p["values"])}
                for pid, p in CONFIG_PRESETS.items()
            },
            **build_structured_config_views(vals),
            **({"compose_notice": self.compose_notice} if self.compose_notice else {}),
        }
