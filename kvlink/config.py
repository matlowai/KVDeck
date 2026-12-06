"""Feature-flagged EngineConfig for controlled A/B benchmarking against turn-based tape."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

from .client import HARD_MIN_MAX_NEW


@dataclass
class EngineConfig:
    """Every KVLink engine feature lives behind an explicit toggle for A/B testing."""

    name: str = "kvlink_ecs_default"
    # "turn_tape" (append-only chat baseline) | "kvlink_ecs" (split-plane non-turn)
    mode: str = "kvlink_ecs"

    # Stage 1 flags (ECS & Relational Binding)
    use_back_binder: bool = True
    use_rich_join_table: bool = True  # H2: AST-symbol + cross-file import Back Join-Table
    use_stale_flags: bool = True
    use_ledger_ruled_out: bool = True
    use_salsa_early_cutoff: bool = True
    align_kpool4: bool = True         # H3: qwen4exp kpool=4 len%4==0 brick phase alignment
    cohesive_pack_target_chars: int = 18000  # H6: ~4k-8k tok cohesive package bricks

    # Stage 2 flags (Daemon Speed & Persistence — wired next)
    use_seq_cp_pool: bool = False
    use_nvme_kvb_cache: bool = False
    preload_lora: bool = False
    # Engine Law #5: entities smaller than min_brick_tokens route to the causally-fresh S2 tail
    # (prevents micro-brick Lightning Indexer blind spots AND unlocks 100% seq_cp cache hits on seq 0!)
    min_brick_tokens: int = 256

    # Stage 3 flags (Monorepo Paging)
    use_token_pager: bool = False
    token_budget: int = 32768

    # Stage 4 flags (Hybrid L1 Resident Patch & Role-Swapped LoRA)
    code_plane_backend: str = "modular_kvb"  # "modular_kvb" | "resident_patch"
    query_lora_path: str = ""
    query_lora_role: str = ""  # "" | "skeptic" | "navigator"

    # Telemetry & loop-control flags
    capture_raw_output: bool = True  # Default ON: always log full <think> + final output traces
    use_loop_breaker: bool = False   # Future A/B flag (TBD design — see RFC §3.8)

    # Sampling & hard standing-order ceiling (Qwen4-35B-A3B official GGUF/model-card Thinking Mode defaults)
    max_new: int = HARD_MIN_MAX_NEW
    temp: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.max_new < HARD_MIN_MAX_NEW:
            raise ValueError(
                f"EngineConfig.max_new={self.max_new} violates 64k ({HARD_MIN_MAX_NEW}) standing order!"
            )
        if self.mode not in ("turn_tape", "kvlink_ecs"):
            raise ValueError(f"Unsupported mode: {self.mode}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
