"""Pi-inspired KV-Block-Native Agent OS Core v2 (`kvlink.os_core`).

Uses PEP 562 lazy module exports (`__getattr__`) so lightweight entrypoints such as
`kvlink.os_core.tui` and `kvlink.os_core.mcp_experts` boot in `< 80 ms` without eagerly
importing the entire studio/daemon graph (and zero `torch` imports).
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS_BY_MODULE: dict[str, tuple[str, ...]] = {
    "agent_loop": (
        "AgentLoop",
        "parse_patch_blocks",
        "parse_tool_calls",
    ),
    "ast_mount": (
        "ASTFileRecord",
        "ASTQuickLinker",
        "ASTSymbol",
        "ASTSymbolIndex",
    ),
    "backend_bridge": (
        "ORACLE_PROMPT_TEMPLATES",
        "BackendBridge",
        "BackendCapability",
        "BackendTier",
        "GenerationTelemetry",
        "HybridOracleAdapter",
        "OracleDossier",
        "TwoPlanePrompt",
        "TwoPlanePromptBuilder",
        "build_oracle_dossier",
        "build_oracle_prompt_template",
        "build_two_plane_messages",
        "consult_oracle",
        "infer_backend_capability",
        "max_parallel_lanes",
        "normalize_max_tokens",
        "resolve_model_id",
        "select_compose_mode",
        "select_compose_mode_for_k",
        "should_strip_on_offload",
        "supports_inline_brick_ids",
    ),
    "backend_discovery": (
        "BACKEND_KIND_FLARE_KVB",
        "BACKEND_KIND_LLAMA_CPP",
        "BACKEND_KIND_OLLAMA",
        "BACKEND_KIND_OPENAI_COMPAT",
        "BACKEND_KIND_SGLANG_IGOR",
        "BACKEND_KIND_UNREACHABLE",
        "BACKEND_KIND_VLLM",
        "STANDARD_LOCAL_BACKEND_PROBES",
        "DiscoveredBackend",
        "classify_url_network_scope",
        "compute_effective_max_tokens",
        "discover_backend",
        "discover_sidecar",
        "is_loopback_or_private_lan",
        "probe_backend",
        "query_max_model_len",
    ),
    "boot_canary": (
        "BANNED_THINKING_BUDGET_KEYS",
        "DEFAULT_BUILTIN_TOOL_SCHEMAS",
        "DEFAULT_CANARY_TIMEOUT_S",
        "BootCanaryReport",
        "CanaryCheck",
        "run_boot_canary",
        "validate_tool_schemas",
    ),
    "behavioral_digest": (
        "FileDigest",
        "SymbolDigest",
        "classify_file_change",
        "compute_file_digest",
        "extract_multiline_string_spans",
        "fast_python_lexical_equal",
        "raw_source_sha256",
        "update_file_digest_incremental",
    ),
    "coherency_kernel": (
        "KernelChannel2Board",
        "KVOSv3CoherencyKernel",
        "extract_changed_ast_signature",
        "format_declarative_tool_notice",
        "route_hotswap_regime",
    ),
    "compactor": (
        "KVCompactor",
    ),
    "crosscheck": (
        "CROSSCHECK_SYSTEM_PROMPT",
        "DEFAULT_CROSSCHECK_MAX_TOKENS",
        "HARD_FLOOR_CROSSCHECK_MAX_TOKENS",
        "LeanVerdict",
        "RUBRIC_SUBSCORE_MAX",
        "RUBRIC_SUBSCORE_NAMES",
        "RUBRIC_TOTAL_MAX",
        "TRN_SPEC_LOCK_ANCHOR_SLICE",
        "TRN_SPEC_LOCK_BALANCE",
        "VALID_CROSSCHECK_VERDICTS",
        "WRITER_REASONING_KEYS",
        "CrosscheckRubricResult",
        "PairwiseMatchup",
        "SandwichedCrosscheckPrompt",
        "TournamentStanding",
        "build_lean_crosscheck_prompt",
        "build_pairwise_crosscheck_prompt",
        "build_pairwise_tournament_pairs",
        "build_sandwiched_crosscheck_prompt",
        "default_trn_spec_lock_config",
        "has_writer_reasoning",
        "parse_crosscheck_rubric",
        "parse_lean_verdict",
        "parse_pairwise_winner",
        "rank_pairwise_tournament",
        "strip_patch_wrapper",
        "strip_writer_reasoning",
    ),
    "discovery": (
        "ContextFile",
        "PromptTemplate",
        "SkillEntry",
        "discover_context_files",
        "discover_prompt_templates",
        "discover_skills",
        "expand_prompt_template",
        "load_skill_body",
        "parse_frontmatter",
        "render_context_files_section",
        "render_skill_index",
    ),
    "dogfood_compare": (
        "DogfoodComparisonReport",
        "RunnerMetrics",
        "build_benchmark_mock_mcp_registry",
        "run_dogfood_comparison",
    ),
    "extensions": (
        "VALID_EVENTS",
        "ExtensionAPI",
        "ExtensionManager",
        "GateDecision",
        "RegisteredCommand",
        "RegisteredTool",
    ),
    "footprint_memoizer": (
        "DynamicFootprintTracer",
        "FootprintMemoizedTestRunner",
        "PytestSubprocessMemoizer",
        "TestResultRecord",
        "parse_memoizable_pytest_command",
    ),
    "kvdeckd": (
        "DEFAULT_FLARE_CONTEXT_WINDOW",
        "DEFAULT_KVDECKD_HOST",
        "DEFAULT_KVDECKD_PORT",
        "KVDeckDaemon",
        "build_daemon_from_args",
        "build_kvdeckd_arg_parser",
    ),
    "lcars_watchdog": (
        "ALERT_GREEN",
        "ALERT_RED",
        "ALERT_YELLOW",
        "VALID_FRICTION_ACTIONS",
        "CognitiveFrictionReport",
        "LCARSWatchdog",
        "TurnTelemetry",
        "WatchdogAlert",
        "WatchdogSnapshot",
        "compute_cognitive_friction",
        "read_host_mem_available_gib",
    ),
    "mcp_experts": (
        "MCP_DOMAINS",
        "TIER0_MCP_META_TOOLS",
        "DomainToolExpert",
        "MCPToolExpertRegistry",
        "MCPToolSpec",
        "ToolExpertCard",
        "clip_head_tail",
        "infer_tool_domain",
        "synthesize_example_call",
        "tokenize_identifier",
        "validate_tool_arguments",
    ),
    "pattern_buffer": (
        "BeamRestoreResult",
        "FilePatternEntry",
        "PatternSnapshot",
        "TransporterPatternBuffer",
    ),
    "pi_agent_orchestrator": (
        "AgentSessionHandle",
        "PiKVOSv3Orchestrator",
    ),
    "red_teamer": (
        "RED_TEAM_JSON_SCHEMA",
        "RED_TEAM_SYSTEM_PROMPT",
        "RedTeamFinding",
        "RedTeamReport",
        "SandwichedRedTeamPrompt",
        "build_blind_red_team_prompt",
        "parse_red_team_json",
        "run_blind_red_team_check",
    ),
    "rituals_and_semantic_ch3": (
        "BackbriefPlan",
        "parse_backbrief",
        "semantic_probe_key",
    ),
    "runtime": (
        "KVOSRuntime",
    ),
    "session_tree": (
        "SessionNode",
        "SessionTree",
    ),
    "shadow_flywheel_logger": (
        "ShadowTransitionEvent",
        "assert_orithra_fold_guardrails",
        "choose_policy_action",
        "fit_residual_propagation_policy",
    ),
    "think_loop_guard": (
        "RESCUE_JSON_SCHEMA",
        "LoopRescuePlan",
        "StreamingThinkLoopMonitor",
        "ThinkLoopGateResult",
        "build_sidecar_rescue_payload",
        "evaluate_think_loop_gate",
        "plan_think_loop_rescue",
    ),
    "tools": (
        "WorkspaceKVTools",
        "WorkspaceSecurityError",
        "compute_line_hash",
        "format_hashline_text",
        "normalize_cosmetic_aliases",
        "parse_hashline_anchor",
    ),
    "tui": (
        "DEC_SYNC_END",
        "DEC_SYNC_START",
        "KVDeckTUI",
        "RenderedBlockCache",
        "ThinkStreamSplitter",
        "detect_optional_tui_backends",
        "format_ansi_diff_preview",
        "format_ascii_session_tree",
        "format_status_strip",
        "strip_ansi",
        "synchronized_frame",
    ),
    "watcher": (
        "BUILTIN_RULE_SPECS",
        "VALID_WATCH_MODES",
        "ConstitutionalWatcher",
        "RulePack",
        "WatchReport",
    ),
    "workspace_algebra": (
        "ContentAddressedWorkspaceManager",
    ),
}

_SYMBOL_TO_MODULE: dict[str, str] = {
    sym: mod_name
    for mod_name, syms in _EXPORTS_BY_MODULE.items()
    for sym in syms
}

__all__ = sorted(_SYMBOL_TO_MODULE.keys())


def __getattr__(name: str) -> Any:
    mod_name = _SYMBOL_TO_MODULE.get(name)
    if mod_name is not None:
        mod = importlib.import_module(f".{mod_name}", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
