"""Pi-inspired KV-Block-Native Agent OS Core v2 (`kvlink.os_core`)."""
from .agent_loop import AgentLoop, parse_patch_blocks, parse_tool_calls
from .ast_mount import ASTFileRecord, ASTQuickLinker, ASTSymbol, ASTSymbolIndex
from .backend_bridge import (
    ORACLE_PROMPT_TEMPLATES,
    BackendBridge,
    BackendCapability,
    BackendTier,
    GenerationTelemetry,
    HybridOracleAdapter,
    OracleDossier,
    TwoPlanePrompt,
    TwoPlanePromptBuilder,
    build_oracle_dossier,
    build_oracle_prompt_template,
    build_two_plane_messages,
    consult_oracle,
    infer_backend_capability,
    max_parallel_lanes,
    normalize_max_tokens,
    resolve_model_id,
    select_compose_mode,
    select_compose_mode_for_k,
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
from .discovery import (
    ContextFile,
    PromptTemplate,
    SkillEntry,
    discover_context_files,
    discover_prompt_templates,
    discover_skills,
    expand_prompt_template,
    load_skill_body,
    parse_frontmatter,
    render_context_files_section,
    render_skill_index,
)
from .extensions import (
    VALID_EVENTS,
    ExtensionAPI,
    ExtensionManager,
    GateDecision,
    RegisteredCommand,
    RegisteredTool,
)
from .footprint_memoizer import (
    DynamicFootprintTracer,
    FootprintMemoizedTestRunner,
    PytestSubprocessMemoizer,
    TestResultRecord,
    parse_memoizable_pytest_command,
)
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
    "BackendCapability",
    "BackendTier",
    "ConstitutionalWatcher",
    "ContentAddressedWorkspaceManager",
    "ContextFile",
    "DEFAULT_KVDECKD_HOST",
    "DEFAULT_KVDECKD_PORT",
    "DynamicFootprintTracer",
    "ExtensionAPI",
    "ExtensionManager",
    "FootprintMemoizedTestRunner",
    "GateDecision",
    "GenerationTelemetry",
    "HybridOracleAdapter",
    "KVCompactor",
    "KVDeckDaemon",
    "KVOSRuntime",
    "KVOSv3CoherencyKernel",
    "KernelChannel2Board",
    "ORACLE_PROMPT_TEMPLATES",
    "OracleDossier",
    "PiKVOSv3Orchestrator",
    "PromptTemplate",
    "PytestSubprocessMemoizer",
    "RegisteredCommand",
    "RegisteredTool",
    "RulePack",
    "SessionNode",
    "SessionTree",
    "ShadowTransitionEvent",
    "SkillEntry",
    "TestResultRecord",
    "TwoPlanePrompt",
    "TwoPlanePromptBuilder",
    "VALID_EVENTS",
    "VALID_WATCH_MODES",
    "WatchReport",
    "WorkspaceKVTools",
    "WorkspaceSecurityError",
    "assert_orithra_fold_guardrails",
    "build_kvdeckd_arg_parser",
    "build_oracle_dossier",
    "build_oracle_prompt_template",
    "build_two_plane_messages",
    "choose_policy_action",
    "consult_oracle",
    "discover_context_files",
    "discover_prompt_templates",
    "discover_skills",
    "expand_prompt_template",
    "extract_changed_ast_signature",
    "fit_residual_propagation_policy",
    "format_declarative_tool_notice",
    "infer_backend_capability",
    "load_skill_body",
    "max_parallel_lanes",
    "normalize_max_tokens",
    "parse_backbrief",
    "parse_frontmatter",
    "parse_memoizable_pytest_command",
    "parse_patch_blocks",
    "parse_tool_calls",
    "render_context_files_section",
    "render_skill_index",
    "resolve_model_id",
    "route_hotswap_regime",
    "select_compose_mode",
    "select_compose_mode_for_k",
    "semantic_probe_key",
    "should_strip_on_offload",
    "supports_inline_brick_ids",
]

_LAZY_KVDECKD_EXPORTS = frozenset({
    "DEFAULT_KVDECKD_HOST",
    "DEFAULT_KVDECKD_PORT",
    "KVDeckDaemon",
    "build_kvdeckd_arg_parser",
})


def __getattr__(name: str):
    if name in _LAZY_KVDECKD_EXPORTS:
        from . import kvdeckd as _kvdeckd

        return getattr(_kvdeckd, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
