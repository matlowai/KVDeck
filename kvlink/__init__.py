"""KVLink Split-Plane ECS World Kernel."""
from .ecs import Edge, Entity, Fold, TableKind, WorldKernel
from .client import KVLinkDaemonClient, HARD_MIN_MAX_NEW
from .config import EngineConfig
from .systems import BinderSystem, CompileSystem, KVLinkEngine, PagerSystem, ThinkSystem
from .watcher import ResidentDirectorySync, WatchEvent, WorkspaceFileWatcher
from .join_table import build_rich_join_table, extract_file_join_entry, pack_cohesive_files, rank_files_by_prompt_overlap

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
    "extract_file_join_entry",
    "build_rich_join_table",
    "pack_cohesive_files",
    "rank_files_by_prompt_overlap",
]
