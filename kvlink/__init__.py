"""KVLink Split-Plane ECS World Kernel."""
from .ecs import Edge, Entity, Fold, TableKind, WorldKernel
from .client import KVLinkDaemonClient, HARD_MIN_MAX_NEW
from .config import EngineConfig
from .systems import BinderSystem, CompileSystem, KVLinkEngine, PagerSystem, ThinkSystem
from .watcher import ResidentDirectorySync, WatchEvent, WorkspaceFileWatcher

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
]
