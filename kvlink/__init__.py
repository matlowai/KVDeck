"""KVLink Split-Plane ECS World Kernel."""
from .ecs import Edge, Entity, Fold, TableKind, WorldKernel
from .client import KVLinkDaemonClient, HARD_MIN_MAX_NEW
from .config import EngineConfig
from .systems import BinderSystem, CompileSystem, KVLinkEngine, PagerSystem, ThinkSystem
from .watcher import ResidentDirectorySync, WatchEvent, WorkspaceFileWatcher
from .join_table import (
    CuratorCandidate,
    CuratorDecision,
    CuratorPolicy,
    HeuristicCuratorPolicy,
    IntegrityReport,
    build_balanced_brick0,
    build_rich_join_table,
    ensure_warm_manifold_floor,
    extract_file_join_entry,
    extract_local_mismatch_window,
    pack_cohesive_files,
    partition_bricks_and_inline_tail,
    rank_files_by_prompt_overlap,
    verify_referential_integrity,
)

__all__ = [
    "TableKind",
    "Edge",
    "Entity",
    "Fold",
    "WorldKernel",
    "KVLinkDaemonClient",
    "HARD_MIN_MAX_NEW",
    "EngineConfig",
    "CompileSystem",
    "PagerSystem",
    "BinderSystem",
    "ThinkSystem",
    "KVLinkEngine",
    "WatchEvent",
    "WorkspaceFileWatcher",
    "ResidentDirectorySync",
    "CuratorCandidate",
    "CuratorDecision",
    "CuratorPolicy",
    "HeuristicCuratorPolicy",
    "IntegrityReport",
    "ensure_warm_manifold_floor",
    "extract_file_join_entry",
    "build_rich_join_table",
    "build_balanced_brick0",
    "verify_referential_integrity",
    "pack_cohesive_files",
    "partition_bricks_and_inline_tail",
    "rank_files_by_prompt_overlap",
    "extract_local_mismatch_window",
]
