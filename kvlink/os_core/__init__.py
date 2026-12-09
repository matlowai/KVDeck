"""Pi-inspired KV-Block-Native Agent OS Core v2 (`kvlink.os_core`)."""
from .agent_loop import AgentLoop, parse_tool_calls
from .ast_mount import ASTFileRecord, ASTQuickLinker, ASTSymbol, ASTSymbolIndex
from .backend_bridge import (
    BackendBridge,
    GenerationTelemetry,
    max_parallel_lanes,
    normalize_max_tokens,
    resolve_model_id,
    select_compose_mode,
    should_strip_on_offload,
    supports_inline_brick_ids,
)
from .compactor import KVCompactor
from .extensions import (
    VALID_EVENTS,
    ExtensionAPI,
    ExtensionManager,
    GateDecision,
    RegisteredCommand,
    RegisteredTool,
)
from .runtime import KVOSRuntime
from .session_tree import SessionNode, SessionTree
from .tools import WorkspaceKVTools, WorkspaceSecurityError
from .watcher import (
    BUILTIN_RULE_SPECS,
    VALID_WATCH_MODES,
    ConstitutionalWatcher,
    RulePack,
    WatchReport,
)

__all__ = [
    "ASTFileRecord",
    "ASTQuickLinker",
    "ASTSymbol",
    "ASTSymbolIndex",
    "AgentLoop",
    "BUILTIN_RULE_SPECS",
    "BackendBridge",
    "ConstitutionalWatcher",
    "ExtensionAPI",
    "ExtensionManager",
    "GateDecision",
    "GenerationTelemetry",
    "KVCompactor",
    "KVOSRuntime",
    "RegisteredCommand",
    "RegisteredTool",
    "RulePack",
    "SessionNode",
    "SessionTree",
    "VALID_EVENTS",
    "VALID_WATCH_MODES",
    "WatchReport",
    "WorkspaceKVTools",
    "WorkspaceSecurityError",
    "max_parallel_lanes",
    "normalize_max_tokens",
    "parse_tool_calls",
    "resolve_model_id",
    "select_compose_mode",
    "should_strip_on_offload",
    "supports_inline_brick_ids",
]
