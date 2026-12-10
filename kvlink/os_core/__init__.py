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
from .coherency_kernel import (
    KernelChannel2Board,
    KVOSv3CoherencyKernel,
    extract_changed_ast_signature,
    format_declarative_tool_notice,
    route_hotswap_regime,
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
from .footprint_memoizer import DynamicFootprintTracer, FootprintMemoizedTestRunner, TestResultRecord
from .pi_agent_orchestrator import AgentSessionHandle, PiKVOSv3Orchestrator
from .rituals_and_semantic_ch3 import BackbriefPlan, parse_backbrief, semantic_probe_key
from .runtime import KVOSRuntime
from .session_tree import SessionNode, SessionTree
from .shadow_flywheel_logger import (
    ShadowTransitionEvent,
    assert_orithra_fold_guardrails,
    choose_policy_action,
    fit_residual_propagation_policy,
)
from .tools import WorkspaceKVTools, WorkspaceSecurityError
from .watcher import (
    BUILTIN_RULE_SPECS,
    VALID_WATCH_MODES,
    ConstitutionalWatcher,
    RulePack,
    WatchReport,
)
from .workspace_algebra import ContentAddressedWorkspaceManager

__all__ = [
    "ASTFileRecord",
    "ASTQuickLinker",
    "ASTSymbol",
    "ASTSymbolIndex",
    "AgentLoop",
    "AgentSessionHandle",
    "BUILTIN_RULE_SPECS",
    "BackbriefPlan",
    "BackendBridge",
    "ConstitutionalWatcher",
    "ContentAddressedWorkspaceManager",
    "DynamicFootprintTracer",
    "ExtensionAPI",
    "ExtensionManager",
    "FootprintMemoizedTestRunner",
    "GateDecision",
    "GenerationTelemetry",
    "KVCompactor",
    "KVOSRuntime",
    "KVOSv3CoherencyKernel",
    "KernelChannel2Board",
    "PiKVOSv3Orchestrator",
    "RegisteredCommand",
    "RegisteredTool",
    "RulePack",
    "SessionNode",
    "SessionTree",
    "ShadowTransitionEvent",
    "TestResultRecord",
    "VALID_EVENTS",
    "VALID_WATCH_MODES",
    "WatchReport",
    "WorkspaceKVTools",
    "WorkspaceSecurityError",
    "assert_orithra_fold_guardrails",
    "choose_policy_action",
    "extract_changed_ast_signature",
    "fit_residual_propagation_policy",
    "format_declarative_tool_notice",
    "max_parallel_lanes",
    "normalize_max_tokens",
    "parse_backbrief",
    "parse_tool_calls",
    "resolve_model_id",
    "route_hotswap_regime",
    "select_compose_mode",
    "semantic_probe_key",
    "should_strip_on_offload",
    "supports_inline_brick_ids",
]
