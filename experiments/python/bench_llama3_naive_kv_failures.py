#!/usr/bin/env python3
"""Empirical Benchmark: Why Naive KV Cache Assembly Fails on Dense-RoPE Models
(`Meta-Llama-3-8B-Instruct`) — and How KVLink Primitives + Modern KV-Friendly
Architectures (`Olmicro` NoPE, `Inkling 2 Mini` RelPos + Bounded-Local) Fix Every Mode.

Demonstrates 4 canonical KV cache assembly failure modes side-by-side against
Gold (monolithic contiguous prefill) with quantitative KL divergence, max logit
error, exact recall accuracy, repetition-loop telemetry, and verbatim outputs:

  1. Failure Mode #1 — Missing BOS Attention Sink (`pos = 0`):
     Primer-sliced bricks mounted at `pos = 0` without `<|begin_of_text|>` sink
     (`bypass_bos_sink=True` via `adapter._arch.compose_bricks` + `_build_dynamic_cache`)
     -> attention-sink repetition collapse vs instant recovery with KVLink BOS Sink Guard.

  2. Failure Mode #2 — Naive Concatenation Without RoPE Key Rotation:
     Mounting 8 multi-file bricks (~2.5k–3.5k tokens) with `apply_positional_relocation=False`
     -> massive KL spike & broken recall vs exact NeoX `R(Δ)` RoPE shift vs
     `Olmicro` (NoPE) and `Inkling 2 Mini` (RelPos) `0.0` rotation cost by construction.

  3. Failure Mode #3 — Cold Independent Compilation (`primer=None` & bare `pos=0`)
     vs Engine Law #10 (`primer == immutable T0`):
     Splicing 7 cold-compiled files at `pos = 0` -> mid-context sink spikes, duplicate
     headers, higher KL & degraded cross-file multi-hop recall vs Law #10 warm-primed T0.

  4. Failure Mode #4 — Multi-File Mid-Bus Edit, Yoink, Reload & Reorder Stress Test:
     Realistic 8-brick (~2.5k–3.5k token) bus with mid-bus edit (0 ms untouched reuse),
     RAM-warm yoink ("NOT MOUNTED"), 0-prefill reload, and adversarial long-range reorder —
     plus a live architectural scorecard comparing Llama-3 dense RoPE vs Olmicro (NoPE)
     vs Inkling 2 Mini (40/48 1k bounded-local rings + 8 global layers + RelPos).

Usage (GPU 1, real Meta-Llama-3-8B-Instruct):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \\
    python3 experiments/python/bench_llama3_naive_kv_failures.py \\
      --model meta-llama/Meta-Llama-3-8B-Instruct \\
      --device cuda --dtype bf16 \\
      --out-json llama3_naive_kv_failures.json

Usage (CPU offline smoke check, tiny LlamaConfig, zero GPU):
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 \\
    python3 experiments/python/bench_llama3_naive_kv_failures.py --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

# Ensure repo root is importable when invoked directly as a script
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402

from kvlink.arch import (  # noqa: E402
    INKLING2_RING_TOKENS,
    INKLING2_WINDOW_TOKENS,
    BrickKVPayload,
    Inkling2RelPosLocalAdapter,
    OlmicroNoPEGDNAdapter,
    StandardRoPEAdapter,
    remap_sliding_window_ring,
)
from kvlink.backends.hf_transformers import (  # noqa: E402
    TransformersKVAdapter,
    _build_dynamic_cache,
    _extract_kv_pairs_from_cache,
    _sample_next_token,
)
from kvlink.backends.playground import KVPlayground, _kl_divergence_from_logits  # noqa: E402


# ---------------------------------------------------------------------------
# Realistic Multi-File Microservice Codebase (~2.6k–3.3k tokens on Llama-3)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a precise code inspector reading mounted workspace KV bricks. "
    "Answer strictly from the mounted files in memory using exact identifiers and numbers. "
    "If a requested file or constant is NOT present in mounted memory, explicitly say NOT MOUNTED."
)

T0_ANCHOR_RICH = """# WORKSPACE REPO ANCHOR (IMMUTABLE SLOT 0 — ENGINE LAW #10)
Repository: helios-edge-gateway (v4.2.0)
Architecture overview:
  Incoming traffic arrives at `router_config.py` (service routing & ports),
  authenticates via `auth_policy.py` (HMAC profiles & rate limits),
  persists state through `storage_engine.py` (sharded WAL clusters),
  enforces spend controls in `billing_limits.py` (daily quotas & burst caps),
  emits OpenTelemetry spans via `telemetry_schema.py`,
  deploys via `deployment_prod.yaml`, and escalates incidents using `incident_runbook.md`.

File dependency map:
  - router_config.py    : defines GATEWAY_PORT, AUTH_PROFILE, PRIMARY_CLUSTER for `ledger-api`
  - auth_policy.py      : maps AUTH_PROFILE -> HMAC_KEY_ID, RATE_LIMIT_RPS
  - storage_engine.py   : maps PRIMARY_CLUSTER -> SHARD_REPLICA_COUNT, WAL_SEGMENT_MB, COMPACTION_CODEC
  - billing_limits.py   : maps AUTH_PROFILE -> DAILY_QUOTA_USD, BURST_MULTIPLIER, OVERAGE_ACTION
  - telemetry_schema.py : defines OTEL_EXPORT_PORT, TRACE_SAMPLE_RATE, METRIC_FLUSH_SEC
  - deployment_prod.yaml: defines CANARY_TRAFFIC_PCT, MIN_HEALTHY_PODS, ROLLBACK_ERROR_PCT
  - incident_runbook.md : defines PAGER_ESCALATION_CODE, DR_FAILOVER_REGION, MAX_RTO_SECONDS
"""

T0_ANCHOR_COMPACT = (
    "# WORKSPACE REPO ANCHOR (IMMUTABLE SLOT 0)\n"
    "Files: router_config.py auth_policy.py storage_engine.py billing_limits.py "
    "telemetry_schema.py deployment_prod.yaml incident_runbook.md\n"
    "Map: router -> auth -> storage -> billing -> telemetry -> deploy -> runbook\n"
)


def build_workspace_corpus(*, compact: bool = False) -> tuple[str, dict[str, str], str]:
    """Return `(t0_anchor, ordered_files_v1, billing_limits_v2)`.

    In full mode (`compact=False`), produces 8 bricks totaling ~2.6k–3.3k tokens on Llama-3
    BPE with realistic non-repetitive engineering code, configs, and runbooks.
    In compact mode (`compact=True`), produces ~220–300 tokens preserving every exact fact
    and multi-hop relationship for fast CPU/CI smoke tests.
    """
    if compact:
        files_v1 = {
            "router_config.py": (
                "# FILE: router_config.py\n"
                "SERVICE_NAME = 'ledger-api'\n"
                "GATEWAY_PORT = 8443\n"
                "AUTH_PROFILE = 'tier_cobalt'\n"
                "PRIMARY_CLUSTER = 'shard-atlas-04'\n"
            ),
            "auth_policy.py": (
                "# FILE: auth_policy.py\n"
                "PROFILE_NAME = 'tier_cobalt'\n"
                "HMAC_KEY_ID = 'hkid-velvet-791'\n"
                "RATE_LIMIT_RPS = 1250\n"
            ),
            "storage_engine.py": (
                "# FILE: storage_engine.py\n"
                "CLUSTER_NAME = 'shard-atlas-04'\n"
                "SHARD_REPLICA_COUNT = 5\n"
                "WAL_SEGMENT_MB = 64\n"
                "COMPACTION_CODEC = 'zstd-level-6'\n"
            ),
            "billing_limits.py": (
                "# FILE: billing_limits.py\n"
                "BILLING_PROFILE = 'tier_cobalt'\n"
                "DAILY_QUOTA_USD = 4250\n"
                "BURST_MULTIPLIER = 3\n"
                "OVERAGE_ACTION = 'throttle_soft'\n"
            ),
            "telemetry_schema.py": (
                "# FILE: telemetry_schema.py\n"
                "OTEL_EXPORT_PORT = 4318\n"
                "TRACE_SAMPLE_RATE = 0.25\n"
                "METRIC_FLUSH_SEC = 15\n"
            ),
            "deployment_prod.yaml": (
                "# FILE: deployment_prod.yaml\n"
                "CANARY_TRAFFIC_PCT: 15\n"
                "MIN_HEALTHY_PODS: 12\n"
                "ROLLBACK_ERROR_PCT: 1.5\n"
            ),
            "incident_runbook.md": (
                "# FILE: incident_runbook.md\n"
                "PAGER_ESCALATION_CODE = 'SEV1-ORION-409'\n"
                "DR_FAILOVER_REGION = 'us-central-2b'\n"
                "MAX_RTO_SECONDS = 45\n"
            ),
        }
        billing_v2 = (
            "# FILE: billing_limits.py\n"
            "BILLING_PROFILE = 'tier_cobalt'\n"
            "DAILY_QUOTA_USD = 9875\n"
            "BURST_MULTIPLIER = 7\n"
            "OVERAGE_ACTION = 'circuit_break_hard'\n"
            "AUDIT_REVISION = 'rev-2026-12-patch'\n"
        )
        return T0_ANCHOR_COMPACT, files_v1, billing_v2

    files_v1 = {
        "router_config.py": """# FILE: router_config.py
\"\"\"Edge HTTP/2 and gRPC ingress routing table for HeliosEdge Gateway.\"\"\"
from dataclasses import dataclass
from typing import Dict, Tuple

SERVICE_NAME = "ledger-api"
GATEWAY_PORT = 8443
HEALTHCHECK_PORT = 8081
TLS_MIN_VERSION = "TLSv1.3"
KEEPALIVE_TIMEOUT_SEC = 75
MAX_CONCURRENT_STREAMS = 512

# Active bindings for the primary ledger-api ingress route
AUTH_PROFILE = "tier_cobalt"
PRIMARY_CLUSTER = "shard-atlas-04"
SHADOW_MIRROR_CLUSTER = "shard-borealis-02"


@dataclass(frozen=True)
class RouteSpec:
    prefix: str
    upstream: str
    auth_profile: str
    cluster_id: str
    timeout_ms: int
    retry_budget_pct: float


ROUTE_TABLE: Dict[str, RouteSpec] = {
    "ledger_write": RouteSpec(
        prefix="/v4/ledger/commit",
        upstream=f"grpc://127.0.0.1:{GATEWAY_PORT}",
        auth_profile=AUTH_PROFILE,
        cluster_id=PRIMARY_CLUSTER,
        timeout_ms=1200,
        retry_budget_pct=0.05,
    ),
    "ledger_read": RouteSpec(
        prefix="/v4/ledger/balance",
        upstream=f"grpc://127.0.0.1:{GATEWAY_PORT}",
        auth_profile=AUTH_PROFILE,
        cluster_id=PRIMARY_CLUSTER,
        timeout_ms=450,
        retry_budget_pct=0.15,
    ),
    "settlement_batch": RouteSpec(
        prefix="/v4/settlement/finalize",
        upstream="grpc://127.0.0.1:8449",
        auth_profile="tier_amber",
        cluster_id=SHADOW_MIRROR_CLUSTER,
        timeout_ms=4500,
        retry_budget_pct=0.02,
    ),
}


def resolve_route(path: str) -> Tuple[str, RouteSpec]:
    \"\"\"Longest-prefix match against active ingress routes.\"\"\"
    best_name, best_spec = "", None
    for name, spec in ROUTE_TABLE.items():
        if path.startswith(spec.prefix):
            if best_spec is None or len(spec.prefix) > len(best_spec.prefix):
                best_name, best_spec = name, spec
    if best_spec is None:
        raise KeyError(f"No ingress route registered for path={path!r}")
    return best_name, best_spec
""",
        "auth_policy.py": """# FILE: auth_policy.py
\"\"\"Request signature verification, key rotation windows, and token-bucket rate limits.\"\"\"
import hashlib
import hmac
from dataclasses import dataclass
from typing import Dict, Optional

SIGNATURE_HEADER = "X-Helios-Sig-V4"
TIMESTAMP_SKEW_TOLERANCE_SEC = 30
NONCE_CACHE_TTL_SEC = 300


@dataclass(frozen=True)
class AuthProfile:
    name: str
    hmac_key_id: str
    rate_limit_rps: int
    burst_capacity: int
    require_mtls: bool
    allowed_scopes: tuple[str, ...]


AUTH_PROFILES: Dict[str, AuthProfile] = {
    "tier_cobalt": AuthProfile(
        name="tier_cobalt",
        hmac_key_id="hkid-velvet-791",
        rate_limit_rps=1250,
        burst_capacity=2500,
        require_mtls=True,
        allowed_scopes=("ledger:read", "ledger:write", "audit:stream"),
    ),
    "tier_amber": AuthProfile(
        name="tier_amber",
        hmac_key_id="hkid-quartz-304",
        rate_limit_rps=400,
        burst_capacity=800,
        require_mtls=True,
        allowed_scopes=("settlement:batch", "ledger:read"),
    ),
    "tier_sandbox": AuthProfile(
        name="tier_sandbox",
        hmac_key_id="hkid-slate-112",
        rate_limit_rps=60,
        burst_capacity=120,
        require_mtls=False,
        allowed_scopes=("ledger:read",),
    ),
}

# Active canonical constants for the primary `tier_cobalt` profile
PROFILE_NAME = "tier_cobalt"
HMAC_KEY_ID = "hkid-velvet-791"
RATE_LIMIT_RPS = 1250


def verify_request_hmac(profile_name: str, secret_bytes: bytes, payload: bytes, presented_hex: str) -> bool:
    \"\"\"Constant-time SHA-256 HMAC check bound to an explicit auth profile.\"\"\"
    prof: Optional[AuthProfile] = AUTH_PROFILES.get(profile_name)
    if prof is None:
        return False
    digest = hmac.new(secret_bytes, payload + prof.hmac_key_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(digest, presented_hex.strip().lower())
""",
        "storage_engine.py": """# FILE: storage_engine.py
\"\"\"Append-only write-ahead log (WAL), Raft quorum settings, and LSM compaction codec.\"\"\"
from dataclasses import dataclass
from typing import Dict

BLOCK_CACHE_MIB = 4096
BLOOM_BITS_PER_KEY = 12
SYNC_FSYNC_MODE = "fdatasync_group_commit"
CHECKPOINT_INTERVAL_SEC = 120


@dataclass(frozen=True)
class ClusterStorageSpec:
    cluster_id: str
    shard_replica_count: int
    wal_segment_mb: int
    compaction_codec: str
    quorum_write_acks: int
    max_open_sstables: int


CLUSTER_SPECS: Dict[str, ClusterStorageSpec] = {
    "shard-atlas-04": ClusterStorageSpec(
        cluster_id="shard-atlas-04",
        shard_replica_count=5,
        wal_segment_mb=64,
        compaction_codec="zstd-level-6",
        quorum_write_acks=3,
        max_open_sstables=1024,
    ),
    "shard-borealis-02": ClusterStorageSpec(
        cluster_id="shard-borealis-02",
        shard_replica_count=3,
        wal_segment_mb=32,
        compaction_codec="lz4-fast",
        quorum_write_acks=2,
        max_open_sstables=512,
    ),
}

# Active canonical constants for primary cluster `shard-atlas-04`
CLUSTER_NAME = "shard-atlas-04"
SHARD_REPLICA_COUNT = 5
WAL_SEGMENT_MB = 64
COMPACTION_CODEC = "zstd-level-6"


def estimate_quorum_footprint_gb(cluster_id: str, live_dataset_gb: float) -> float:
    \"\"\"Estimate replicated on-disk footprint accounting for WAL headroom.\"\"\"
    spec = CLUSTER_SPECS[cluster_id]
    wal_overhead_gb = (spec.wal_segment_mb * 8) / 1024.0
    return round(live_dataset_gb * spec.shard_replica_count + wal_overhead_gb, 2)


def validate_durability(cluster_id: str) -> bool:
    \"\"\"Verify Raft majority write quorum strictly exceeds half the replicas.\"\"\"
    spec = CLUSTER_SPECS[cluster_id]
    return spec.quorum_write_acks > (spec.shard_replica_count // 2)
""",
        "billing_limits.py": """# FILE: billing_limits.py
\"\"\"Live tenant spend guardrails, burst multipliers, and overage circuit breakers.\"\"\"
from dataclasses import dataclass

BILLING_PROFILE = "tier_cobalt"
DAILY_QUOTA_USD = 4250
BURST_MULTIPLIER = 3
OVERAGE_ACTION = "throttle_soft"
BILLING_WINDOW_HOURS = 24
INVOICE_CURRENCY = "USD"
PREPAID_ALERT_THRESHOLD_PCT = 80


@dataclass(frozen=True)
class QuotaDecision:
    allowed: bool
    effective_cap_usd: float
    action: str
    utilization_pct: float


def evaluate_spend(current_spend_usd: float, *, burst_enabled: bool = False) -> QuotaDecision:
    \"\"\"Evaluate whether a tenant request fits within daily or burst budget.\"\"\"
    mult = BURST_MULTIPLIER if burst_enabled else 1
    cap = float(DAILY_QUOTA_USD * mult)
    util = round((current_spend_usd / max(1.0, cap)) * 100.0, 2)
    if current_spend_usd <= cap:
        return QuotaDecision(allowed=True, effective_cap_usd=cap, action="allow", utilization_pct=util)
    return QuotaDecision(allowed=False, effective_cap_usd=cap, action=OVERAGE_ACTION, utilization_pct=util)


def format_billing_banner() -> str:
    return (
        f"profile={BILLING_PROFILE} daily_usd={DAILY_QUOTA_USD} "
        f"burst_x={BURST_MULTIPLIER} overage={OVERAGE_ACTION}"
    )
""",
        "telemetry_schema.py": """# FILE: telemetry_schema.py
\"\"\"OpenTelemetry span attributes, OTLP exporter ports, and metric aggregation cadence.\"\"\"
from dataclasses import dataclass
from typing import Dict, Any

OTEL_SERVICE_NAMESPACE = "helios.edge.prod"
OTEL_EXPORT_PORT = 4318
OTEL_GRPC_FALLBACK_PORT = 4317
TRACE_SAMPLE_RATE = 0.25
METRIC_FLUSH_SEC = 15
HISTOGRAM_BUCKETS_MS = (1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0)


@dataclass(frozen=True)
class SpanDescriptor:
    span_name: str
    export_port: int
    sample_rate: float
    attributes: Dict[str, Any]


def build_ingress_span(route_name: str, status_code: int, latency_ms: float) -> SpanDescriptor:
    \"\"\"Create a structured OTLP span payload for edge gateway telemetry.\"\"\"
    return SpanDescriptor(
        span_name=f"gateway.{route_name}",
        export_port=OTEL_EXPORT_PORT,
        sample_rate=TRACE_SAMPLE_RATE,
        attributes={
            "service.namespace": OTEL_SERVICE_NAMESPACE,
            "http.status_code": int(status_code),
            "gateway.latency_ms": round(float(latency_ms), 3),
            "metric.flush_sec": METRIC_FLUSH_SEC,
        },
    )


def should_export_trace(trace_hash_unit: float) -> bool:
    \"\"\"Deterministic head-based trace sampling gate.\"\"\"
    return 0.0 <= trace_hash_unit < TRACE_SAMPLE_RATE
""",
        "deployment_prod.yaml": """# FILE: deployment_prod.yaml
apiVersion: apps/v1
kind: RolloutSpec
metadata:
  name: helios-edge-gateway
  namespace: payments-prod
  release_channel: stable-v4
  owner_team: edge-platform-sre
  compliance_tier: pci-dss-level-1
spec:
  replicas:
    min_healthy_pods: 12
    max_surge_pods: 4
    max_unavailable_pods: 1
    hpa_target_cpu_pct: 65
    hpa_target_mem_pct: 75
  canary:
    canary_traffic_pct: 15
    bake_window_minutes: 20
    rollback_error_pct: 1.5
    latency_p99_abort_ms: 180
    step_increments_pct: [5, 15, 50, 100]
  pod_disruption_budget:
    min_available: 10
    unhealthy_pod_eviction_policy: IfHealthyBudget
  network_policy:
    ingress_allowed_cidrs: ["10.24.0.0/16", "10.32.0.0/16"]
    egress_otlp_collector: "otel-collector.observability.svc:4318"
  containers:
    - name: gateway
      image: registry.internal/helios-edge-gateway:4.2.0
      ports:
        - name: https-grpc
          containerPort: 8443
        - name: healthcheck
          containerPort: 8081
        - name: otlp-http
          containerPort: 4318
      readinessProbe:
        httpGet:
          path: /healthz/ready
          port: 8081
        periodSeconds: 5
        failureThreshold: 3
      resources:
        requests:
          cpu: "4000m"
          memory: "8Gi"
        limits:
          cpu: "8000m"
          memory: "16Gi"
# Canonical flat key summary for automated inspectors:
# CANARY_TRAFFIC_PCT = 15
# MIN_HEALTHY_PODS = 12
# ROLLBACK_ERROR_PCT = 1.5
""",
        "incident_runbook.md": """# FILE: incident_runbook.md
## HeliosEdge Production Incident & Failover Runbook

### 1. Severity-1 Escalation Identifiers
- **PAGER_ESCALATION_CODE:** `SEV1-ORION-409`
- **DR_FAILOVER_REGION:** `us-central-2b`
- **MAX_RTO_SECONDS:** `45`
- **COMMS_BRIDGE_CHANNEL:** `#inc-edge-payments`
- **PRIMARY_STATUS_DASHBOARD:** `https://status.internal/helios-edge`

### 2. Automatic Canary Rollback Trigger
When 5xx error ratio exceeds `ROLLBACK_ERROR_PCT` (`1.5%`) during a canary rollout
(see `deployment_prod.yaml`), immediately halt traffic promotion, pin traffic back to
the previous digest, and page on-call using `SEV1-ORION-409`.
Verify that `MIN_HEALTHY_PODS` (`12`) remain green in `payments-prod` before clearing
the rollback lock.

### 3. Regional Disaster Recovery Checklist
1. Freeze write admissions on `PRIMARY_CLUSTER` (`shard-atlas-04`) to prevent split-brain commits.
2. Verify Raft WAL tail LSN synchronization across all replicas before promoting standby quorum.
3. Shift DNS weighted pools into `DR_FAILOVER_REGION` (`us-central-2b`) within `MAX_RTO_SECONDS` (`45` s).
4. Confirm OTLP metrics arrive cleanly on exporter port `4318` for 5 consecutive flush windows.
5. Audit active `billing_limits.py` spend caps so failover retries do not trip unintended tenant throttles.
6. Publish post-incident timeline with exact commit hash, blast radius, and quota overage telemetry.
7. Archive full Raft snapshot checksums and close the bridge channel only after 30 minutes of clean p99 latency.
""",
    }

    billing_v2 = """# FILE: billing_limits.py
\"\"\"Live tenant spend guardrails, burst multipliers, and overage circuit breakers (PATCHED V2).\"\"\"
from dataclasses import dataclass

BILLING_PROFILE = "tier_cobalt"
DAILY_QUOTA_USD = 9875
BURST_MULTIPLIER = 7
OVERAGE_ACTION = "circuit_break_hard"
BILLING_WINDOW_HOURS = 24
INVOICE_CURRENCY = "USD"
PREPAID_ALERT_THRESHOLD_PCT = 85
EMERGENCY_POLICY_REVISION = "rev-2026-12-patch"


@dataclass(frozen=True)
class QuotaDecision:
    allowed: bool
    effective_cap_usd: float
    action: str
    utilization_pct: float
    revision: str


def evaluate_spend(current_spend_usd: float, *, burst_enabled: bool = False) -> QuotaDecision:
    \"\"\"Evaluate whether a tenant request fits within patched daily or burst budget.\"\"\"
    mult = BURST_MULTIPLIER if burst_enabled else 1
    cap = float(DAILY_QUOTA_USD * mult)
    util = round((current_spend_usd / max(1.0, cap)) * 100.0, 2)
    if current_spend_usd <= cap:
        return QuotaDecision(
            allowed=True,
            effective_cap_usd=cap,
            action="allow",
            utilization_pct=util,
            revision=EMERGENCY_POLICY_REVISION,
        )
    return QuotaDecision(
        allowed=False,
        effective_cap_usd=cap,
        action=OVERAGE_ACTION,
        utilization_pct=util,
        revision=EMERGENCY_POLICY_REVISION,
    )


def format_billing_banner() -> str:
    return (
        f"profile={BILLING_PROFILE} daily_usd={DAILY_QUOTA_USD} "
        f"burst_x={BURST_MULTIPLIER} overage={OVERAGE_ACTION} rev={EMERGENCY_POLICY_REVISION}"
    )
"""
    return T0_ANCHOR_RICH, files_v1, billing_v2


# ---------------------------------------------------------------------------
# Deterministic Offline Smoke Tokenizer & Tiny LlamaConfig Builder (CPU-only)
# ---------------------------------------------------------------------------

class _SmokeWordTokenizer:
    """Deterministic word/punctuation tokenizer for fast CPU-only `--smoke` runs."""

    def __init__(self, vocab_size: int = 2048) -> None:
        self.vocab_size = int(vocab_size)
        self.bos_token_id = 1
        self.eos_token_id = 2
        self._tok2id: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
        self._id2tok: dict[int, str] = {0: "<pad>", 1: "<bos>", 2: "<eos>"}
        self._next_id = 3

    def _intern(self, tok: str) -> int:
        if tok not in self._tok2id:
            if self._next_id < self.vocab_size:
                idx = self._next_id
                self._next_id += 1
            else:
                idx = 3 + (sum(ord(c) for c in tok) % (self.vocab_size - 4))
            self._tok2id[tok] = idx
            self._id2tok[idx] = tok
        return self._tok2id[tok]

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        ids = [self.bos_token_id] if add_special_tokens else []
        for piece in re.findall(r"[A-Za-z0-9_.\-]+|[^\sA-Za-z0-9_.\-]", text):
            ids.append(self._intern(piece))
        if not ids:
            ids.append(self._intern("empty"))
        return {"input_ids": ids}

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out = []
        for i in ids:
            ii = int(i)
            if skip_special_tokens and ii in (0, 1, 2):
                continue
            out.append(self._id2tok.get(ii, f"t{ii}"))
        return " ".join(out)


def build_smoke_adapter(*, seed: int = 42, max_pos: int = 2048) -> TransformersKVAdapter:
    """Create a tiny CPU-only `LlamaForCausalLM` wrapped in `TransformersKVAdapter`."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=2048,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=max_pos,
        rope_theta=500000.0,
    )
    model = LlamaForCausalLM(cfg).eval()
    tok = _SmokeWordTokenizer(vocab_size=2048)
    return TransformersKVAdapter(
        model_name_or_path="smoke-tiny-llama3-cpu",
        model=model,
        tokenizer=tok,
        device="cpu",
        dtype="fp32",
        is_thinking_model=False,
    )


# ---------------------------------------------------------------------------
# Core Measurement Primitives (WITHOUT editing hf_transformers.py!)
# ---------------------------------------------------------------------------

def collect_eos_ids(adapter: TransformersKVAdapter) -> set[int]:
    eos_ids: set[int] = set()
    for raw_eos in (
        getattr(adapter._tokenizer, "eos_token_id", None),
        getattr(getattr(adapter._model, "config", None), "eos_token_id", None),
        getattr(getattr(adapter._model, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(raw_eos, int):
            eos_ids.add(raw_eos)
        elif isinstance(raw_eos, (list, tuple, set)):
            eos_ids.update(int(x) for x in raw_eos if x is not None)
    if hasattr(adapter._tokenizer, "convert_tokens_to_ids"):
        for tok in ("<|eot_id|>", "<|end_of_text|>"):
            try:
                tid = adapter._tokenizer.convert_tokens_to_ids(tok)
                if isinstance(tid, int) and tid >= 0:
                    eos_ids.add(tid)
            except Exception:
                pass
    return eos_ids


def format_tail_prompt(adapter: TransformersKVAdapter, question_text: str) -> str:
    """Format a query tail with the model's native chat assistant suffix when available."""
    chat_frame = adapter._chat_frame_parts("")
    if chat_frame is not None:
        return f"\n\n{question_text}{chat_frame[1]}"
    return f"\n\nQuestion: {question_text}\nAnswer:"


def repetition_diagnostics(text: str) -> dict[str, Any]:
    """Quantify attention-sink repetition collapse (e.g., 'Service Magic in Service Magic in...')."""
    words = re.findall(r"\S+", text.strip())
    if len(words) < 6:
        return {
            "word_count": len(words),
            "distinct_3gram_ratio": 1.0,
            "max_3gram_count": 1 if len(words) >= 3 else 0,
            "loop_collapsed": False,
        }
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    counts = Counter(trigrams)
    max_cnt = max(counts.values()) if counts else 0
    distinct_ratio = len(counts) / max(1, len(trigrams))
    collapsed = bool(max_cnt >= 4 or (len(words) >= 18 and distinct_ratio < 0.45))
    return {
        "word_count": len(words),
        "distinct_3gram_ratio": round(distinct_ratio, 3),
        "max_3gram_count": int(max_cnt),
        "loop_collapsed": collapsed,
    }


def _fact_matches(text: str, fact: str) -> bool:
    """Boundary-aware case-insensitive fact matcher (avoids '3' matching '8443' or 't1032')."""
    # Normalize thousands separators inside numbers (e.g. "$4,250" -> "$4250")
    norm = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    f = fact.strip()
    if not f:
        return False
    # Numeric values: forbid adjacent digits/decimal/letters before, and forbid digits/decimals or 2+ word chars after
    if re.fullmatch(r"\d+(?:\.\d+)?", f):
        pat = rf"(?<![A-Za-z0-9_.]){re.escape(f)}(?![0-9.])(?!(?:[A-Za-z_]{{2,}}))"
        return re.search(pat, norm, flags=re.IGNORECASE) is not None
    # Phrases / identifiers: strict identifier boundaries on both sides
    pat = rf"(?<![A-Za-z0-9_\-]){re.escape(f)}(?![A-Za-z0-9_\-])"
    return re.search(pat, norm, flags=re.IGNORECASE) is not None


def score_expected_facts(
    text: str,
    expected: Sequence[str],
    forbidden: Sequence[str] = (),
) -> dict[str, Any]:
    """Exact boundary-aware fact scorer + optional stale/yoinked leakage check."""
    hits = [f for f in expected if _fact_matches(text, f)]
    misses = [f for f in expected if not _fact_matches(text, f)]
    leaks = [f for f in forbidden if _fact_matches(text, f)]
    acc = (len(hits) / len(expected)) if expected else 1.0
    return {
        "hits": len(hits),
        "total": len(expected),
        "accuracy": round(acc, 4),
        "matched": hits,
        "missed": misses,
        "forbidden_leaks": leaks,
    }


def _greedy_decode_from_cache(
    adapter: TransformersKVAdapter,
    *,
    cache: Any,
    n_linked: int,
    tail_ids: list[int],
    max_new_tokens: int,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Run tail prefill + greedy decode directly on an assembled `DynamicCache` (or None for Gold)."""
    eos_ids = collect_eos_ids(adapter)
    n_tail = len(tail_ids)
    inp = torch.tensor([tail_ids], dtype=torch.long, device=adapter._device)
    pos = torch.arange(n_linked, n_linked + n_tail, dtype=torch.long, device=adapter._device).unsqueeze(0)
    attn_mask = torch.ones((1, n_linked + n_tail), dtype=torch.long, device=adapter._device)

    kwargs: dict[str, Any] = {
        "input_ids": inp,
        "position_ids": pos,
        "attention_mask": attn_mask,
        "use_cache": True,
    }
    if cache is not None:
        kwargs["past_key_values"] = cache
        kwargs["cache_position"] = pos[0]

    t_fwd = time.perf_counter()
    with torch.no_grad():
        out = adapter._model(**kwargs)
    ttft_ms = (time.perf_counter() - t_fwd) * 1000.0
    first_logits = out.logits[:, -1, :].detach().float().cpu()
    live_cache = out.past_key_values
    cur_len = n_linked + n_tail

    max_pos = getattr(getattr(adapter._model, "config", None), "max_position_embeddings", None)
    eff_max = max(1, int(max_new_tokens))
    if isinstance(max_pos, int) and max_pos > cur_len:
        eff_max = min(eff_max, max_pos - cur_len)

    gen_ids: list[int] = []
    finish_reason = "length"
    next_logits = out.logits[:, -1, :]
    t_gen0 = time.perf_counter()
    for _ in range(eff_max):
        nxt = _sample_next_token(next_logits, temperature=temperature)
        if nxt in eos_ids:
            finish_reason = "stop"
            break
        gen_ids.append(nxt)
        step_inp = torch.tensor([[nxt]], dtype=torch.long, device=adapter._device)
        step_pos = torch.tensor([[cur_len]], dtype=torch.long, device=adapter._device)
        step_mask = torch.ones((1, cur_len + 1), dtype=torch.long, device=adapter._device)
        with torch.no_grad():
            step_out = adapter._model(
                input_ids=step_inp,
                position_ids=step_pos,
                cache_position=step_pos[0],
                attention_mask=step_mask,
                past_key_values=live_cache,
                use_cache=True,
            )
        live_cache = step_out.past_key_values
        next_logits = step_out.logits[:, -1, :]
        cur_len += 1

    gen_s = max(1e-4, time.perf_counter() - t_gen0)
    text = adapter._tokenizer.decode(gen_ids, skip_special_tokens=True)
    rep = repetition_diagnostics(text)
    return {
        "logits": first_logits,
        "text": text.strip(),
        "linked_tokens": n_linked,
        "tail_tokens": n_tail,
        "completion_tokens": len(gen_ids),
        "finish_reason": finish_reason,
        "ttft_ms": round(ttft_ms, 2),
        "decode_tps": round(len(gen_ids) / gen_s, 1),
        "repetition": rep,
    }


def eval_custom_bus(
    adapter: TransformersKVAdapter,
    payloads: Sequence[BrickKVPayload],
    tail_text: str,
    *,
    apply_positional_relocation: bool = True,
    bypass_bos_sink: bool = False,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Assemble `payloads` via `adapter._arch.compose_bricks` + `_build_dynamic_cache`.

    Supports `bypass_bos_sink=True` WITHOUT modifying `kvlink/backends/hf_transformers.py`:
      - When `bypass_bos_sink=False` (KVLink default): prepends the model's exact `pos=0`
        BOS + open-user header sink whenever `payloads[0].orig_pos_offset > 0`.
      - When `bypass_bos_sink=True` (Broken Mode #1): mounts primer-sliced bricks straight
        at `pos=0` with NO `<|begin_of_text|>` sink so Llama-3's attention sink collapses!
    """
    eff_payloads = list(payloads)
    bos_sink_prepended = False
    if not bypass_bos_sink and eff_payloads and eff_payloads[0].orig_pos_offset > 0:
        sys_p = str(eff_payloads[0].meta.get("system_prompt") or "")
        eff_payloads = [adapter._get_or_build_bos_sink_brick(sys_p), *eff_payloads]
        bos_sink_prepended = True

    t_cmp = time.perf_counter()
    composed_kv, _, _, telemetry = adapter._arch.compose_bricks(
        eff_payloads,
        apply_positional_relocation=apply_positional_relocation,
        device=adapter._device,
    )
    cache = _build_dynamic_cache(composed_kv)
    compose_ms = (time.perf_counter() - t_cmp) * 1000.0
    n_linked = int(telemetry.get("total_tokens", 0))
    tail_ids = adapter._encode_ids(tail_text, add_special_tokens=(n_linked == 0))
    if not tail_ids:
        tail_ids = [0]

    res = _greedy_decode_from_cache(
        adapter,
        cache=cache,
        n_linked=n_linked,
        tail_ids=tail_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    res["compose_ms"] = round(compose_ms, 3)
    res["bos_sink_prepended"] = bos_sink_prepended
    res["bypass_bos_sink"] = bool(bypass_bos_sink)
    res["apply_positional_relocation"] = bool(apply_positional_relocation)
    res["telemetry"] = telemetry
    return res


def eval_gold_contiguous(
    adapter: TransformersKVAdapter,
    reference_payloads: Sequence[BrickKVPayload],
    tail_text: str,
    *,
    prepend_bos_sink_if_sliced: bool = True,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Exact monolithic contiguous Gold prefill over the IDENTICAL token sequence!

    Concatenating exact `token_ids` from `reference_payloads` + `tail_ids` guarantees
    zero BPE boundary drift so `KL(Gold || Candidate)` measures pure KV-assembly error.
    """
    eff_payloads = list(reference_payloads)
    if prepend_bos_sink_if_sliced and eff_payloads and eff_payloads[0].orig_pos_offset > 0:
        sys_p = str(eff_payloads[0].meta.get("system_prompt") or "")
        eff_payloads = [adapter._get_or_build_bos_sink_brick(sys_p), *eff_payloads]

    full_ids: list[int] = []
    for p in eff_payloads:
        full_ids.extend(p.token_ids)
    tail_ids = adapter._encode_ids(tail_text, add_special_tokens=(len(full_ids) == 0))
    full_ids.extend(tail_ids)
    if not full_ids:
        full_ids = [0]

    res = _greedy_decode_from_cache(
        adapter,
        cache=None,
        n_linked=0,
        tail_ids=full_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    res["compose_ms"] = 0.0
    res["total_prompt_tokens"] = len(full_ids)
    return res


def extract_cold_bare_brick(
    adapter: TransformersKVAdapter,
    brick_id: str,
    body_text: str,
) -> BrickKVPayload:
    """Compile a brick completely cold at `pos=0` with raw body tokens (no BOS, no `T0` primer).

    Isolates the pure Law #10 effect even when duplicate BOS headers are manually stripped:
    token 0 of the raw file still absorbs the `pos=0` attention-sink norm spike and lacks
    any shared `T0` workspace conditioning.
    """
    body_ids = adapter._encode_ids(body_text, add_special_tokens=False)
    if not body_ids:
        body_ids = [0]
    inp = torch.tensor([body_ids], dtype=torch.long, device=adapter._device)
    pos = torch.arange(len(body_ids), dtype=torch.long, device=adapter._device).unsqueeze(0)
    with torch.no_grad():
        out = adapter._model(input_ids=inp, position_ids=pos, use_cache=True)
    pairs = [
        (p[0].detach().contiguous(), p[1].detach().contiguous()) if p is not None else None
        for p in _extract_kv_pairs_from_cache(out.past_key_values)
    ]
    return BrickKVPayload(
        brick_id=f"cold_bare_{brick_id}",
        token_ids=list(body_ids),
        orig_pos_offset=0,
        kv_layers=pairs,
        primer_tokens=0,
        tier="vram",
        meta={"logical_id": brick_id, "mode": "cold_bare_pos0"},
    )


def compare_to_gold(
    gold_res: dict[str, Any],
    cand_res: dict[str, Any],
    expected_facts: Sequence[str],
    forbidden_facts: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute KL(Gold || Cand), max logit diff, top-1 match, recall, and loop collapse."""
    kl = _kl_divergence_from_logits(gold_res["logits"], cand_res["logits"])
    max_diff = float((gold_res["logits"] - cand_res["logits"]).abs().max().item())
    top1_gold = int(torch.argmax(gold_res["logits"][0]).item())
    top1_cand = int(torch.argmax(cand_res["logits"][0]).item())
    fact_score = score_expected_facts(cand_res["text"], expected_facts, forbidden_facts)
    return {
        "kl_nats": round(kl, 6),
        "max_logit_err": round(max_diff, 5),
        "top1_match": bool(top1_gold == top1_cand),
        "recall_hits": fact_score["hits"],
        "recall_total": fact_score["total"],
        "recall_acc": fact_score["accuracy"],
        "missed": fact_score["missed"],
        "forbidden_leaks": fact_score["forbidden_leaks"],
        "loop_collapsed": cand_res["repetition"]["loop_collapsed"],
        "distinct_3gram": cand_res["repetition"]["distinct_3gram_ratio"],
        "compose_ms": cand_res.get("compose_ms", 0.0),
        "ttft_ms": cand_res.get("ttft_ms", 0.0),
        "completion_tokens": cand_res.get("completion_tokens", 0),
        "finish_reason": cand_res.get("finish_reason", ""),
        "text": cand_res["text"],
    }


def aggregate_probe_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-probe metrics into one crisp summary row for tables & JSON."""
    if not rows:
        return {}
    kls = [r["kl_nats"] for r in rows]
    errs = [r["max_logit_err"] for r in rows]
    hits = sum(r["recall_hits"] for r in rows)
    total = sum(r["recall_total"] for r in rows)
    leaks = sum(len(r["forbidden_leaks"]) for r in rows)
    collapsed = sum(1 for r in rows if r["loop_collapsed"])
    top1 = sum(1 for r in rows if r["top1_match"])
    return {
        "mean_kl_nats": round(sum(kls) / len(kls), 5),
        "max_kl_nats": round(max(kls), 5),
        "mean_max_logit_err": round(sum(errs) / len(errs), 4),
        "recall_hits": hits,
        "recall_total": total,
        "recall_pct": round((100.0 * hits / max(1, total)), 1),
        "forbidden_leaks": leaks,
        "top1_match_rate": f"{top1}/{len(rows)}",
        "loop_collapses": f"{collapsed}/{len(rows)}",
        "mean_compose_ms": round(sum(r["compose_ms"] for r in rows) / len(rows), 2),
        "mean_ttft_ms": round(sum(r["ttft_ms"] for r in rows) / len(rows), 2),
        "sample_output": rows[0]["text"][:160].replace("\n", " "),
    }


def print_mode_table(title: str, variants: Sequence[tuple[str, dict[str, Any]]]) -> None:
    print(f"\n{'=' * 102}")
    print(f"  {title}")
    print(f"{'=' * 102}")
    print(
        f"  {'Variant':<34s} | {'Mean KL':>9s} | {'MaxLogit':>8s} | {'Recall':>11s} | "
        f"{'Loops':>5s} | {'CompMs':>7s} | {'TTFTms':>7s}"
    )
    print(f"  {'-' * 34}-+-{'-' * 9}-+-{'-' * 8}-+-{'-' * 11}-+-{'-' * 5}-+-{'-' * 7}-+-{'-' * 7}")
    for name, agg in variants:
        rec_s = f"{agg['recall_hits']}/{agg['recall_total']} ({agg['recall_pct']:5.1f}%)"
        print(
            f"  {name:<34s} | {agg['mean_kl_nats']:>9.5f} | {agg['mean_max_logit_err']:>8.4f} | "
            f"{rec_s:>11s} | {agg['loop_collapses']:>5s} | {agg['mean_compose_ms']:>7.2f} | "
            f"{agg['mean_ttft_ms']:>7.2f}"
        )
    print("\n  Verbatim sample outputs (Probe #1):")
    for name, agg in variants:
        print(f"    [{name:<32s}] -> {agg['sample_output']!r}")


# ---------------------------------------------------------------------------
# Failure Modes #1 – #4 + Architectural Substrate Scorecard
# ---------------------------------------------------------------------------

def run_failure_mode_1_bos_sink(
    adapter: TransformersKVAdapter,
    t0_anchor: str,
    files_v1: dict[str, str],
    *,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Failure Mode #1: Missing BOS Attention Sink (`pos=0`) vs KVLink BOS Sink Guard."""
    subset_names = ["router_config.py", "auth_policy.py", "billing_limits.py"]
    payloads: list[BrickKVPayload] = []
    for name in subset_names:
        info = adapter.extract_brick(
            f"fm1_{name}",
            files_v1[name],
            system_prompt=SYSTEM_PROMPT,
            primer_text=t0_anchor,
        )
        payloads.append(adapter._bricks[info["helios_brick_id"]])

    probes = [
        (
            "What is GATEWAY_PORT in router_config.py and HMAC_KEY_ID in auth_policy.py? Reply concisely with exact values.",
            ["8443", "hkid-velvet-791"],
        ),
        (
            "What are DAILY_QUOTA_USD and BURST_MULTIPLIER in billing_limits.py? Reply concisely with exact values.",
            ["4250", "3"],
        ),
        (
            "For the service running on GATEWAY_PORT 8443, report its AUTH_PROFILE, HMAC_KEY_ID, and DAILY_QUOTA_USD.",
            ["tier_cobalt", "hkid-velvet-791", "4250"],
        ),
    ]

    gold_rows, broken_rows, fixed_rows = [], [], []
    for q_text, expected in probes:
        tail = format_tail_prompt(adapter, q_text)
        g = eval_gold_contiguous(adapter, payloads, tail, prepend_bos_sink_if_sliced=True, max_new_tokens=max_new_tokens)
        b = eval_custom_bus(
            adapter, payloads, tail,
            apply_positional_relocation=True,
            bypass_bos_sink=True,
            max_new_tokens=max_new_tokens,
        )
        f = eval_custom_bus(
            adapter, payloads, tail,
            apply_positional_relocation=True,
            bypass_bos_sink=False,
            max_new_tokens=max_new_tokens,
        )
        gold_rows.append(compare_to_gold(g, g, expected))
        broken_rows.append(compare_to_gold(g, b, expected))
        fixed_rows.append(compare_to_gold(g, f, expected))

    summary = {
        "mounted_bricks": subset_names,
        "brick_orig_pos_offset": payloads[0].orig_pos_offset,
        "mounted_body_tokens": sum(p.n_tokens for p in payloads),
        "gold": aggregate_probe_rows(gold_rows),
        "broken_no_bos_sink": aggregate_probe_rows(broken_rows),
        "fixed_bos_sink_guard": aggregate_probe_rows(fixed_rows),
        "probes_broken": broken_rows,
        "probes_fixed": fixed_rows,
        "probes_gold": gold_rows,
    }
    print_mode_table(
        f"FAILURE MODE #1: Missing BOS Attention Sink (pos=0) | {summary['mounted_body_tokens']} body tok (orig_pos={payloads[0].orig_pos_offset})",
        [
            ("Gold (Contiguous Prefill)", summary["gold"]),
            ("BROKEN (bypass_bos_sink=True)", summary["broken_no_bos_sink"]),
            ("FIXED (KVLink BOS Sink Guard)", summary["fixed_bos_sink_guard"]),
        ],
    )
    return summary


def run_layer0_rope_exact_check(adapter: TransformersKVAdapter) -> dict[str, Any]:
    """Verify exact Layer-0 RoPE K-shift math (`R(Δ) K_0 == K_gold`) vs NoPE & RelPos 0-cost."""
    seq_ids = adapter._encode_ids("GATEWAY_PORT = 8443 DAILY_QUOTA_USD = 4250", add_special_tokens=True)[:12]
    seq = torch.tensor([seq_ids], dtype=torch.long, device=adapter._device)
    s_len = seq.shape[1]
    max_pos = getattr(getattr(adapter._model, "config", None), "max_position_embeddings", 2048) or 2048
    delta = min(1024, max(32, max_pos - s_len - 8))
    pos_0 = torch.arange(0, s_len, dtype=torch.long, device=adapter._device).unsqueeze(0)
    pos_d = torch.arange(delta, delta + s_len, dtype=torch.long, device=adapter._device).unsqueeze(0)

    with torch.no_grad():
        out_0 = adapter._model(input_ids=seq, position_ids=pos_0, use_cache=True)
        out_d = adapter._model(input_ids=seq, position_ids=pos_d, use_cache=True)

    k0 = _extract_kv_pairs_from_cache(out_0.past_key_values)[0][0]
    k_gold = _extract_kv_pairs_from_cache(out_d.past_key_values)[0][0]

    t0 = time.perf_counter()
    k_shifted = adapter._arch.relocate_key_tensor(k0, delta_pos=delta, layer_idx=0, apply_relocation=True)
    rot_us = (time.perf_counter() - t0) * 1e6
    k_unshifted = adapter._arch.relocate_key_tensor(k0, delta_pos=delta, layer_idx=0, apply_relocation=False)

    err_shifted = float((k_shifted.float() - k_gold.float()).abs().max().item())
    err_unshifted = float((k_unshifted.float() - k_gold.float()).abs().max().item())

    nope_adapter = OlmicroNoPEGDNAdapter()
    relpos_adapter = Inkling2RelPosLocalAdapter()
    k_nope = nope_adapter.relocate_key_tensor(k0, delta_pos=delta, layer_idx=0, apply_relocation=True)
    k_relpos = relpos_adapter.relocate_key_tensor(k0, delta_pos=delta, layer_idx=0, apply_relocation=True)

    return {
        "delta_pos": delta,
        "rope_shifted_max_err": round(err_shifted, 7),
        "rope_unshifted_max_err": round(err_unshifted, 5),
        "rope_single_layer_rot_us": round(rot_us, 1),
        "olmicro_nope_needs_rotation": nope_adapter.capabilities().needs_key_rotation,
        "olmicro_nope_identity_exact": bool(torch.equal(k_nope, k0)),
        "inkling2_relpos_needs_rotation": relpos_adapter.capabilities().needs_key_rotation,
        "inkling2_relpos_identity_exact": bool(torch.equal(k_relpos, k0)),
    }


def run_failure_mode_2_rope_rotation(
    adapter: TransformersKVAdapter,
    t0_anchor: str,
    files_v1: dict[str, str],
    *,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Failure Mode #2: Naive Concatenation Without RoPE Key Rotation vs Exact NeoX RoPE Shift."""
    layer0 = run_layer0_rope_exact_check(adapter)

    b_t0 = adapter.extract_brick("fm2_t0", t0_anchor, system_prompt=SYSTEM_PROMPT, primer_text=None)
    payloads: list[BrickKVPayload] = [adapter._bricks[b_t0["helios_brick_id"]]]
    file_names = list(files_v1.keys())
    for name in file_names:
        info = adapter.extract_brick(
            f"fm2_{name}",
            files_v1[name],
            system_prompt=SYSTEM_PROMPT,
            primer_text=t0_anchor,
        )
        payloads.append(adapter._bricks[info["helios_brick_id"]])

    # Compute position deltas per brick on the assembled bus
    cursor = 0
    span_deltas: list[dict[str, Any]] = []
    for label, p in zip(["t0", *file_names], payloads):
        span_deltas.append({
            "brick": label,
            "tokens": p.n_tokens,
            "orig_pos": p.orig_pos_offset,
            "mounted_start": cursor,
            "delta_pos": cursor - p.orig_pos_offset,
        })
        cursor += p.n_tokens

    probes = [
        (
            "What are SHARD_REPLICA_COUNT and COMPACTION_CODEC in storage_engine.py? Reply concisely with exact values.",
            ["5", "zstd-level-6"],
        ),
        (
            "What are DAILY_QUOTA_USD and OVERAGE_ACTION in billing_limits.py? Reply concisely with exact values.",
            ["4250", "throttle_soft"],
        ),
        (
            "List exact values for OTEL_EXPORT_PORT (telemetry_schema.py), CANARY_TRAFFIC_PCT (deployment_prod.yaml), and PAGER_ESCALATION_CODE (incident_runbook.md).",
            ["4318", "15", "SEV1-ORION-409"],
        ),
        (
            "Trace ledger-api from router_config.py through storage_engine.py and incident_runbook.md: report PRIMARY_CLUSTER, SHARD_REPLICA_COUNT, and DR_FAILOVER_REGION.",
            ["shard-atlas-04", "5", "us-central-2b"],
        ),
    ]

    gold_rows, broken_rows, fixed_rows = [], [], []
    ugly_twin_kls: list[float] = []
    for q_text, expected in probes:
        tail = format_tail_prompt(adapter, q_text)
        g = eval_gold_contiguous(adapter, payloads, tail, prepend_bos_sink_if_sliced=False, max_new_tokens=max_new_tokens)
        b = eval_custom_bus(
            adapter, payloads, tail,
            apply_positional_relocation=False,
            bypass_bos_sink=False,
            max_new_tokens=max_new_tokens,
        )
        f = eval_custom_bus(
            adapter, payloads, tail,
            apply_positional_relocation=True,
            bypass_bos_sink=False,
            max_new_tokens=max_new_tokens,
        )
        ugly_twin_kls.append(_kl_divergence_from_logits(f["logits"], b["logits"]))
        gold_rows.append(compare_to_gold(g, g, expected))
        broken_rows.append(compare_to_gold(g, b, expected))
        fixed_rows.append(compare_to_gold(g, f, expected))

    summary = {
        "total_bus_tokens": cursor,
        "span_deltas": span_deltas,
        "max_delta_pos": max(abs(s["delta_pos"]) for s in span_deltas),
        "layer0_exact_math": layer0,
        "mean_ugly_twin_kl_fixed_vs_norope_nats": round(sum(ugly_twin_kls) / max(1, len(ugly_twin_kls)), 6),
        "gold": aggregate_probe_rows(gold_rows),
        "broken_no_rope_rotation": aggregate_probe_rows(broken_rows),
        "fixed_exact_neox_rope": aggregate_probe_rows(fixed_rows),
        "probes_broken": broken_rows,
        "probes_fixed": fixed_rows,
        "probes_gold": gold_rows,
    }
    print_mode_table(
        f"FAILURE MODE #2: Naive Concat Without RoPE Rotation | {cursor} tok across {len(payloads)} bricks (max Δpos={summary['max_delta_pos']})",
        [
            ("Gold (Contiguous Prefill)", summary["gold"]),
            ("BROKEN (No RoPE Rotation)", summary["broken_no_rope_rotation"]),
            ("FIXED (KVLink Exact NeoX R(Δ))", summary["fixed_exact_neox_rope"]),
        ],
    )
    print(
        f"  Layer-0 Exact Math (Δ={layer0['delta_pos']}): "
        f"RoPE R(Δ) max_err={layer0['rope_shifted_max_err']:.2e} vs Unshifted={layer0['rope_unshifted_max_err']:.4f} | "
        f"Olmicro NoPE rot={layer0['olmicro_nope_needs_rotation']} (exact_id={layer0['olmicro_nope_identity_exact']}) | "
        f"Inkling2 RelPos rot={layer0['inkling2_relpos_needs_rotation']} (exact_id={layer0['inkling2_relpos_identity_exact']})"
    )
    return summary


def run_failure_mode_3_cold_vs_law10(
    adapter: TransformersKVAdapter,
    t0_anchor: str,
    files_v1: dict[str, str],
    *,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Failure Mode #3: Cold Independent Compilation (`primer=None` & bare `pos=0`) vs Law #10 (`primer=T0`)."""
    file_names = list(files_v1.keys())

    # Shared Slot-0 T0 anchor
    b_t0 = adapter.extract_brick("fm3_t0", t0_anchor, system_prompt=SYSTEM_PROMPT, primer_text=None)
    p_t0 = adapter._bricks[b_t0["helios_brick_id"]]

    # Fixed (Law #10): every file compiled warm behind immutable T0
    warm_payloads: list[BrickKVPayload] = [p_t0]
    for name in file_names:
        info = adapter.extract_brick(
            f"fm3_warm_{name}",
            files_v1[name],
            system_prompt=SYSTEM_PROMPT,
            primer_text=t0_anchor,
        )
        warm_payloads.append(adapter._bricks[info["helios_brick_id"]])

    # Broken 3A: Naive cold independent `extract_brick(..., primer_text=None)` -> duplicate BOS/headers!
    cold_naive_payloads: list[BrickKVPayload] = [p_t0]
    for name in file_names:
        info = adapter.extract_brick(
            f"fm3_cold_{name}",
            files_v1[name],
            system_prompt="",
            primer_text=None,
        )
        cold_naive_payloads.append(adapter._bricks[info["helios_brick_id"]])

    # Broken 3B: Bare cold `pos=0` (stripped duplicate headers, still NO T0 anchor + token-0 sink distortion)
    cold_bare_payloads: list[BrickKVPayload] = [p_t0]
    for name in file_names:
        cold_bare_payloads.append(extract_cold_bare_brick(adapter, name, files_v1[name]))

    probes = [
        (
            "Starting from ledger-api in router_config.py, follow AUTH_PROFILE to auth_policy.py and billing_limits.py. "
            "Report AUTH_PROFILE, HMAC_KEY_ID, RATE_LIMIT_RPS, and DAILY_QUOTA_USD.",
            ["tier_cobalt", "hkid-velvet-791", "1250", "4250"],
        ),
        (
            "Follow PRIMARY_CLUSTER from router_config.py into storage_engine.py. "
            "Report PRIMARY_CLUSTER, WAL_SEGMENT_MB, and COMPACTION_CODEC.",
            ["shard-atlas-04", "64", "zstd-level-6"],
        ),
        (
            "If canary error rate exceeds ROLLBACK_ERROR_PCT in deployment_prod.yaml, "
            "what ROLLBACK_ERROR_PCT, PAGER_ESCALATION_CODE, and MAX_RTO_SECONDS apply from incident_runbook.md?",
            ["1.5", "SEV1-ORION-409", "45"],
        ),
    ]

    gold_rows, cold_naive_rows, cold_bare_rows, warm_rows = [], [], [], []
    for q_text, expected in probes:
        tail = format_tail_prompt(adapter, q_text)
        g = eval_gold_contiguous(adapter, warm_payloads, tail, prepend_bos_sink_if_sliced=False, max_new_tokens=max_new_tokens)
        c_naive = eval_custom_bus(adapter, cold_naive_payloads, tail, apply_positional_relocation=True, max_new_tokens=max_new_tokens)
        c_bare = eval_custom_bus(adapter, cold_bare_payloads, tail, apply_positional_relocation=True, max_new_tokens=max_new_tokens)
        w = eval_custom_bus(adapter, warm_payloads, tail, apply_positional_relocation=True, max_new_tokens=max_new_tokens)
        gold_rows.append(compare_to_gold(g, g, expected))
        cold_naive_rows.append(compare_to_gold(g, c_naive, expected))
        cold_bare_rows.append(compare_to_gold(g, c_bare, expected))
        warm_rows.append(compare_to_gold(g, w, expected))

    summary = {
        "n_files": len(file_names),
        "warm_bus_tokens": sum(p.n_tokens for p in warm_payloads),
        "cold_naive_bus_tokens": sum(p.n_tokens for p in cold_naive_payloads),
        "cold_bare_bus_tokens": sum(p.n_tokens for p in cold_bare_payloads),
        "duplicate_bos_tokens_injected": sum(p.n_tokens for p in cold_naive_payloads) - sum(p.n_tokens for p in warm_payloads),
        "gold": aggregate_probe_rows(gold_rows),
        "broken_cold_naive_primer_none": aggregate_probe_rows(cold_naive_rows),
        "broken_cold_bare_pos0": aggregate_probe_rows(cold_bare_rows),
        "fixed_law10_warm_t0": aggregate_probe_rows(warm_rows),
    }
    print_mode_table(
        f"FAILURE MODE #3: Cold Independent Compilation (pos=0) vs Law #10 Warm T0 | {len(file_names)} files, multi-hop",
        [
            ("Gold (Contiguous Prefill)", summary["gold"]),
            ("BROKEN 3A (Cold primer=None)", summary["broken_cold_naive_primer_none"]),
            ("BROKEN 3B (Cold Bare pos=0)", summary["broken_cold_bare_pos0"]),
            ("FIXED (Law #10 Warm primer=T0)", summary["fixed_law10_warm_t0"]),
        ],
    )
    return summary


def run_failure_mode_4_midbus_stress_and_arch(
    adapter: TransformersKVAdapter,
    t0_anchor: str,
    files_v1: dict[str, str],
    billing_v2: str,
    *,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Failure Mode #4: Multi-File Mid-Bus Edit, Yoink, Reload, Reorder & Arch Scorecard."""
    pg = KVPlayground(adapter, t0_anchor_text=t0_anchor, system_prompt=SYSTEM_PROMPT)
    pg.set_anchor(t0_anchor)
    file_names = list(files_v1.keys())
    for name in file_names:
        pg.mount(name, files_v1[name])

    needle = "billing_limits.py"
    probe_q = (
        "Report the exact current values from mounted memory for: "
        "GATEWAY_PORT (router_config.py), DAILY_QUOTA_USD and BURST_MULTIPLIER (billing_limits.py), "
        "and PAGER_ESCALATION_CODE (incident_runbook.md). "
        "If any file is NOT mounted in memory right now, explicitly write NOT MOUNTED for that file."
    )

    def _active_payloads() -> list[BrickKVPayload]:
        return [adapter._bricks[hid] for hid in pg.active_engine_ids]

    def _eval_stage(
        stage_label: str,
        expected: Sequence[str],
        forbidden: Sequence[str] = (),
        *,
        include_broken_norope: bool = False,
    ) -> dict[str, Any]:
        live_table = (
            "[LIVE MEMORY TABLE]\n"
            f"MOUNTED_IN_VRAM: {', '.join(pg._order)}\n"
            f"OFFLOADED_IN_RAM_NOT_MOUNTED: {', '.join(sorted(pg._ram_warm)) if pg._ram_warm else '(none)'}\n\n"
            f"Question: {probe_q}"
        )
        tail = format_tail_prompt(adapter, live_table)
        pl = _active_payloads()
        g = eval_gold_contiguous(adapter, pl, tail, prepend_bos_sink_if_sliced=False, max_new_tokens=max_new_tokens)
        fixed = eval_custom_bus(adapter, pl, tail, apply_positional_relocation=True, max_new_tokens=max_new_tokens)
        out: dict[str, Any] = {
            "stage": stage_label,
            "mounted_order": list(pg._order),
            "ram_warm": sorted(pg._ram_warm),
            "total_tokens": sum(p.n_tokens for p in pl),
            "gold": compare_to_gold(g, g, expected, forbidden),
            "kvlink_fixed": compare_to_gold(g, fixed, expected, forbidden),
        }
        if include_broken_norope:
            brk = eval_custom_bus(adapter, pl, tail, apply_positional_relocation=False, max_new_tokens=max_new_tokens)
            out["broken_no_rope"] = compare_to_gold(g, brk, expected, forbidden)
        return out

    # Stage 4A: Baseline V1
    s4a = _eval_stage("4A_baseline_v1", ["8443", "4250", "3", "SEV1-ORION-409"], include_broken_norope=True)

    # Stage 4B: Mid-Bus Edit (ONLY billing_limits.py re-encoded!)
    edit_res = pg.edit(needle, billing_v2)
    s4b = _eval_stage("4B_midbus_edit_v2", ["8443", "9875", "7", "SEV1-ORION-409"], forbidden=["4250"], include_broken_norope=True)
    s4b["edit_extract_ms"] = edit_res["extract_ms"]
    s4b["patched_tokens"] = edit_res["tokens"]
    s4b["untouched_tokens_reused"] = edit_res["untouched_tokens_reused"]

    # Stage 4C: Mid-Bus Yoink (billing_limits.py -> CPU RAM)
    yoink_res = pg.yoink(needle, keep_in_ram=True)
    s4c = _eval_stage("4C_midbus_yoink_ram", ["8443", "NOT MOUNTED", "SEV1-ORION-409"], forbidden=["9875", "4250"])
    s4c["yoink_ms"] = yoink_res["tier_res"]["elapsed_ms"]

    # Stage 4D: Instant RAM-Warm Reload (0 prefill!)
    reload_res = pg.reload(needle, position=4)
    s4d = _eval_stage("4D_ram_warm_reload", ["8443", "9875", "7", "SEV1-ORION-409"], forbidden=["4250"])
    s4d["reload_ms"] = reload_res["reload_ms"]
    s4d["prefill_tokens_recomputed"] = reload_res["prefill_tokens_recomputed"]

    # Stage 4E: Adversarial Long-Range Reorder (flip file order across ~2.6k–3.3k tokens!)
    reordered = ["t0"] + list(reversed(file_names))
    reorder_res = pg.reorder(reordered)
    s4e = _eval_stage("4E_adversarial_reorder", ["8443", "9875", "7", "SEV1-ORION-409"], forbidden=["4250"], include_broken_norope=True)
    s4e["reorder_compose_ms"] = reorder_res["compose_ms"]
    s4e["rotated_bricks"] = reorder_res["rotated_bricks"]

    # Print crisp 5-stage stress table
    print(f"\n{'=' * 106}")
    print(f"  FAILURE MODE #4: Multi-File Mid-Bus Edit, Yoink, Reload & Reorder Stress Test ({s4b['total_tokens']} tok)")
    print(f"{'=' * 106}")
    print(
        f"  {'Stage':<28s} | {'Tok':>5s} | {'KL(Gold||Fix)':>13s} | {'KL(Gold||NoRot)':>15s} | "
        f"{'Fix Recall':>10s} | {'Leaks':>5s} | {'Notes'}"
    )
    print(f"  {'-' * 28}-+-{'-' * 5}-+-{'-' * 13}-+-{'-' * 15}-+-{'-' * 10}-+-{'-' * 5}-+-{'-' * 26}")
    stage_notes = [
        (s4a, "Baseline V1 (4250 / x3)"),
        (s4b, f"Reused {s4b['untouched_tokens_reused']}t (0 ms prefill!)"),
        (s4c, f"Yoink {s4c['yoink_ms']:.1f}ms -> NOT MOUNTED"),
        (s4d, f"Reload {s4d['reload_ms']:.1f}ms (0 prefill!)"),
        (s4e, f"Reversed ({s4e['rotated_bricks']} bricks rotated)"),
    ]
    for st, note in stage_notes:
        fix = st["kvlink_fixed"]
        nr = st.get("broken_no_rope")
        nr_s = f"{nr['kl_nats']:>15.5f}" if nr is not None else f"{'—':>15s}"
        rec_s = f"{fix['recall_hits']}/{fix['recall_total']}"
        print(
            f"  {st['stage']:<28s} | {st['total_tokens']:>5d} | {fix['kl_nats']:>13.5f} | {nr_s} | "
            f"{rec_s:>10s} | {len(fix['forbidden_leaks']):>5d} | {note}"
        )
    print("\n  Verbatim Stage Outputs (KVLink Fixed):")
    for st, _ in stage_notes:
        snip = st["kvlink_fixed"]["text"][:150].replace("\n", " ")
        print(f"    [{st['stage']:<24s}] -> {snip!r}")
    if "broken_no_rope" in s4e:
        snip_b = s4e["broken_no_rope"]["text"][:150].replace("\n", " ")
        print(f"    [{'4E_BROKEN_NO_ROPE':<24s}] -> {snip_b!r}")

    # Stage 4F: Architectural Substrate Comparison (live adapter verification!)
    arch_scorecard = build_architecture_scorecard(
        bus_payloads=_active_payloads(),
        brick_names=list(pg._order),
        live_adapter=adapter,
    )

    return {
        "stages": {"4A": s4a, "4B": s4b, "4C": s4c, "4D": s4d, "4E": s4e},
        "kl_drift_baseline_to_reorder": round(
            s4e["kvlink_fixed"]["kl_nats"] - s4a["kvlink_fixed"]["kl_nats"], 6
        ),
        "architecture_scorecard": arch_scorecard,
    }


def build_architecture_scorecard(
    *,
    bus_payloads: Sequence[BrickKVPayload],
    brick_names: Sequence[str],
    live_adapter: TransformersKVAdapter,
) -> dict[str, Any]:
    """Compare Llama-3 Dense RoPE vs Olmicro (NoPE) vs Inkling 2 Mini (RelPos + Bounded Local)
    using live `kvlink.arch` adapters, state-stripping checks, and `mod 1152` ring remapping.
    """
    total_tokens = sum(p.n_tokens for p in bus_payloads)

    llama3_ref = StandardRoPEAdapter(
        arch_id="rope_standard_llama3_8b",
        display_name="Meta-Llama-3-8B-Instruct (Dense RoPE)",
        family="llama",
        head_dim=128,
        rotary_dim=128,
        rope_theta=500_000.0,
        num_layers=32,
        page_tokens=64,
        chat_format="llama3",
    )
    olmicro_ref = OlmicroNoPEGDNAdapter()
    inkling_ref = Inkling2RelPosLocalAdapter()

    # Check which bricks on the current bus can strip Inkling 2's 40 local rings!
    # A brick ending `>= 1024` tokens before the query lies completely outside every 1k local window.
    remaining_after = total_tokens
    strippable_bricks: list[str] = []
    for name, p in zip(brick_names, bus_payloads):
        remaining_after -= p.n_tokens
        if inkling_ref.strip_nonfinal_state_allowed(remaining_after):
            strippable_bricks.append(name)

    # Verify Inkling 2 Mini cyclic sliding-window ring remap (`pos mod 1152`) live!
    orig_end = 1500
    new_end = 1500 + max(128, total_tokens)
    ring = torch.full((INKLING2_RING_TOKENS, 1, 4), -1.0)
    for pos_i in range(orig_end - INKLING2_WINDOW_TOKENS, orig_end):
        ring[pos_i % INKLING2_RING_TOKENS] = float(pos_i)
    t_ring0 = time.perf_counter()
    remapped = remap_sliding_window_ring(
        ring,
        orig_end_pos=orig_end,
        new_end_pos=new_end,
        window=INKLING2_WINDOW_TOKENS,
        ring_size=INKLING2_RING_TOKENS,
        seq_dim=0,
    )
    ring_remap_us = (time.perf_counter() - t_ring0) * 1e6
    delta_r = new_end - orig_end
    ring_exact = all(
        float(remapped[(pos_i + delta_r) % INKLING2_RING_TOKENS, 0, 0].item()) == float(pos_i)
        for pos_i in range(orig_end - INKLING2_WINDOW_TOKENS, orig_end)
    )

    # Measure actual NoPE / RelPos compose overhead vs RoPE compose on live bus payloads
    t_rope = time.perf_counter()
    _, _, _, tel_rope = live_adapter._arch.compose_bricks(bus_payloads, apply_positional_relocation=True, device=live_adapter._device)
    rope_compose_ms = (time.perf_counter() - t_rope) * 1000.0

    t_nope = time.perf_counter()
    _, _, _, tel_nope = olmicro_ref.compose_bricks(bus_payloads, apply_positional_relocation=True, device=live_adapter._device)
    nope_compose_ms = (time.perf_counter() - t_nope) * 1000.0

    t_ink = time.perf_counter()
    _, _, _, tel_ink = inkling_ref.compose_bricks(bus_payloads, apply_positional_relocation=True, device=live_adapter._device)
    ink_compose_ms = (time.perf_counter() - t_ink) * 1000.0

    # KV footprint per token (Llama-3-8B: 32 layers * 2 * 8 kv_heads * 128 * 2B BF16 = 131,072 B/tok = 128 KiB/tok;
    # Olmicro 2.7B: 6 global layers * 2 * 8 kv_heads * 128 * 2B BF16 = 24,576 B/tok = 24 KiB/tok;
    # Inkling 2 Mini: 8 global layers * 2 * 8 kv_heads * 128 * 1B FP8 = 16,384 B/tok = 16 KiB/tok!)
    llama3_bpt = llama3_ref.estimate_kv_bytes_per_token(n_kv_heads=8, dtype_bytes=2)
    olmicro_bpt = olmicro_ref.estimate_kv_bytes_per_token(n_kv_heads=8, dtype_bytes=2)
    inkling_bpt = inkling_ref.estimate_kv_bytes_per_token()

    rows = [
        {
            "arch": "Meta-Llama-3-8B-Instruct",
            "adapter_id": llama3_ref.capabilities().arch_id,
            "positional": llama3_ref.capabilities().positional_strategy.value,
            "needs_k_rot": llama3_ref.capabilities().needs_key_rotation,
            "global_layers": llama3_ref.capabilities().num_global_layers,
            "local_or_rec_layers": "0 (100% dense)",
            "kv_kib_per_tok": round(llama3_bpt / 1024.0, 1),
            "bus_mib_at_4k": round((llama3_bpt * 4096) / (1024.0 ** 2), 1),
            "rotated_bricks_on_bus": tel_rope["rotated_bricks"],
            "compose_ms": round(rope_compose_ms, 3),
            "key_advantage_or_risk": "Must rotate 32/32 dense layers; cross-brick drift grows on long reorder",
        },
        {
            "arch": "Olmicro 2.7B (Ai2)",
            "adapter_id": olmicro_ref.capabilities().arch_id,
            "positional": olmicro_ref.capabilities().positional_strategy.value,
            "needs_k_rot": olmicro_ref.capabilities().needs_key_rotation,
            "global_layers": olmicro_ref.capabilities().num_global_layers,
            "local_or_rec_layers": f"{olmicro_ref.capabilities().num_recurrent_layers} GDN recurrent",
            "kv_kib_per_tok": round(olmicro_bpt / 1024.0, 1),
            "bus_mib_at_4k": round((olmicro_bpt * 4096) / (1024.0 ** 2), 1),
            "rotated_bricks_on_bus": tel_nope["rotated_bricks"],
            "compose_ms": round(nope_compose_ms, 3),
            "key_advantage_or_risk": "0 K rotation (NoPE); same physical pages mount anywhere; 5.3x less KV",
        },
        {
            "arch": "Inkling 2 Mini (TML)",
            "adapter_id": inkling_ref.capabilities().arch_id,
            "positional": inkling_ref.capabilities().positional_strategy.value,
            "needs_k_rot": inkling_ref.capabilities().needs_key_rotation,
            "global_layers": inkling_ref.capabilities().num_global_layers,
            "local_or_rec_layers": f"{inkling_ref.capabilities().num_local_layers} local (1k ring)",
            "kv_kib_per_tok": round(inkling_bpt / 1024.0, 1),
            "bus_mib_at_4k": round((inkling_bpt * 4096) / (1024.0 ** 2), 1),
            "rotated_bricks_on_bus": tel_ink["rotated_bricks"],
            "compose_ms": round(ink_compose_ms, 3),
            "key_advantage_or_risk": "0 K rot (RelPos); 0 GDN drift; 8x smaller FP8 global KV; 40 local rings strippable",
        },
    ]

    print(f"\n{'=' * 108}")
    print("  ARCHITECTURAL SUBSTRATE SCORECARD: Dense-RoPE vs NoPE vs Bounded-Local RelPos")
    print(f"{'=' * 108}")
    print(
        f"  {'Architecture':<26s} | {'Positional':<13s} | {'K-Rot':<5s} | {'Glob':>4s} | "
        f"{'Local/Rec':<19s} | {'KiB/t':>5s} | {'4k MiB':>6s} | {'RotBrk':>6s}"
    )
    print(f"  {'-' * 26}-+-{'-' * 13}-+-{'-' * 5}-+-{'-' * 4}-+-{'-' * 19}-+-{'-' * 5}-+-{'-' * 6}-+-{'-' * 6}")
    for r in rows:
        print(
            f"  {r['arch']:<26s} | {r['positional']:<13s} | {str(r['needs_k_rot']):<5s} | {r['global_layers']:>4d} | "
            f"{r['local_or_rec_layers']:<19s} | {r['kv_kib_per_tok']:>5.1f} | {r['bus_mib_at_4k']:>6.1f} | {r['rotated_bricks_on_bus']:>6d}"
        )
    print(
        f"\n  Inkling 2 Local-Ring Checks on this {total_tokens}-tok bus: "
        f"{len(strippable_bricks)}/{len(brick_names)} bricks >= 1024t from tail can strip all 40 local rings "
        f"({strippable_bricks or ['(need >1024t bus)']}) | "
        f"cyclic mod-{INKLING2_RING_TOKENS} ring remap exact={ring_exact} ({ring_remap_us:.1f} us)"
    )

    return {
        "rows": rows,
        "total_bus_tokens": total_tokens,
        "inkling2_strippable_bricks": strippable_bricks,
        "inkling2_ring_remap_exact": ring_exact,
        "inkling2_ring_remap_us": round(ring_remap_us, 1),
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark why naive KV cache assembly fails on Meta-Llama-3-8B-Instruct vs KVLink + NoPE/RelPos."
    )
    p.add_argument(
        "--model",
        default=os.environ.get("KVLINK_LLAMA_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct"),
        help="HF model ID or local path (default: $KVLINK_LLAMA_MODEL or meta-llama/Meta-Llama-3-8B-Instruct)",
    )
    p.add_argument("--arch", default="auto", help="KVArchAdapter ID (default: auto)")
    p.add_argument("--device", default="auto", help="PyTorch device: auto | cuda | cpu")
    p.add_argument("--dtype", default="auto", help="Model dtype: auto | bf16 | fp16 | fp32")
    p.add_argument("--max-new-tokens", type=int, default=96, help="Max tokens per probe response (default: 96)")
    p.add_argument("--compact", action="store_true", help="Use compact workspace files (~250 tok instead of ~3k tok)")
    p.add_argument("--smoke", action="store_true", help="Run CPU-only offline smoke test with a tiny LlamaConfig")
    p.add_argument("--seed", type=int, default=42, help="Random seed for offline smoke model")
    p.add_argument("--out-json", default="", help="Optional path to save structured JSON benchmark results")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()

    if args.smoke:
        print("[MODE] CPU-only offline `--smoke` (tiny LlamaConfig, compact corpus, zero GPU)")
        adapter = build_smoke_adapter(seed=args.seed, max_pos=2048)
        compact = True
        max_new = min(args.max_new_tokens, 16)
    else:
        print(f"[MODE] Loading model={args.model!r} device={args.device} dtype={args.dtype} arch={args.arch}")
        adapter = TransformersKVAdapter(
            model_name_or_path=args.model,
            arch_id=args.arch,
            device=args.device,
            dtype=args.dtype,
            is_thinking_model=False,
        )
        adapter.ensure_loaded()
        compact = bool(args.compact)
        max_new = int(args.max_new_tokens)

    caps = adapter.arch_capabilities
    print(
        f"[MODEL] {adapter.default_model} | device={adapter._device} | dtype={adapter._dtype} | "
        f"arch={caps.arch_id} (pos={caps.positional_strategy.value}, k_rot={caps.needs_key_rotation}, "
        f"rope_theta={caps.rope_theta})"
    )

    t0_anchor, files_v1, billing_v2 = build_workspace_corpus(compact=compact)

    res_fm1 = run_failure_mode_1_bos_sink(adapter, t0_anchor, files_v1, max_new_tokens=max_new)
    res_fm2 = run_failure_mode_2_rope_rotation(adapter, t0_anchor, files_v1, max_new_tokens=max_new)
    res_fm3 = run_failure_mode_3_cold_vs_law10(adapter, t0_anchor, files_v1, max_new_tokens=max_new)
    res_fm4 = run_failure_mode_4_midbus_stress_and_arch(
        adapter, t0_anchor, files_v1, billing_v2, max_new_tokens=max_new
    )

    wall_s = round(time.perf_counter() - t_start, 2)
    report = {
        "model": adapter.default_model,
        "smoke": bool(args.smoke),
        "compact": compact,
        "device": str(adapter._device),
        "dtype": str(adapter._dtype),
        "arch_capabilities": caps.to_dict(),
        "wall_seconds": wall_s,
        "failure_mode_1_bos_sink": res_fm1,
        "failure_mode_2_rope_rotation": res_fm2,
        "failure_mode_3_cold_vs_law10": res_fm3,
        "failure_mode_4_midbus_stress": res_fm4,
    }

    print(f"\n{'=' * 108}")
    print(f"  GRAND SYNTHESIS: 4 NAIVE KV FAILURES ON {adapter.default_model} -> FIXED BY KVLINK")
    print(f"{'=' * 108}")
    print(
        f"  {'Failure Mode':<38s} | {'Broken KL':>9s} | {'Fixed KL':>9s} | "
        f"{'Broken Rec':>10s} | {'Fixed Rec':>10s} | {'BrkLoops':>8s}"
    )
    print(f"  {'-' * 38}-+-{'-' * 9}-+-{'-' * 9}-+-{'-' * 10}-+-{'-' * 10}-+-{'-' * 8}")
    grand_rows = [
        ("FM#1 Missing BOS Sink (pos=0)", res_fm1["broken_no_bos_sink"], res_fm1["fixed_bos_sink_guard"]),
        ("FM#2 No RoPE Key Rotation", res_fm2["broken_no_rope_rotation"], res_fm2["fixed_exact_neox_rope"]),
        ("FM#3A Cold Independent (primer=None)", res_fm3["broken_cold_naive_primer_none"], res_fm3["fixed_law10_warm_t0"]),
        ("FM#3B Cold Bare (pos=0, no T0)", res_fm3["broken_cold_bare_pos0"], res_fm3["fixed_law10_warm_t0"]),
    ]
    for label, brk, fix in grand_rows:
        print(
            f"  {label:<38s} | {brk['mean_kl_nats']:>9.5f} | {fix['mean_kl_nats']:>9.5f} | "
            f"{brk['recall_pct']:>9.1f}% | {fix['recall_pct']:>9.1f}% | {brk['loop_collapses']:>8s}"
        )
    s4e = res_fm4["stages"]["4E"]
    print(
        f"  {'FM#4E Long Reorder (NoRoPE vs Fix)':<38s} | "
        f"{s4e['broken_no_rope']['kl_nats']:>9.5f} | {s4e['kvlink_fixed']['kl_nats']:>9.5f} | "
        f"{s4e['broken_no_rope']['recall_acc']*100:>9.1f}% | {s4e['kvlink_fixed']['recall_acc']*100:>9.1f}% | "
        f"{'1/1' if s4e['broken_no_rope']['loop_collapsed'] else '0/1':>8s}"
    )
    print(f"\n  BENCHMARK COMPLETE in {wall_s:.2f}s | Model={adapter.default_model}")
    print(f"{'=' * 108}")

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"  Wrote JSON report -> {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
