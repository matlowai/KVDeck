"""KVLink Studio — Virtual-Memory AI Workspace Platform (Headless Kernel).

Four-layer architecture:
  - Layer 0 (`adapters.py`): Uniform KVBackendAdapter (`HeliosAdapter`, `OpenAIFallbackAdapter`)
  - Layer 1 (`guardrails.py`): Kernel-enforced reference monitor (tighten-only floor + external audit)
  - Layer 2 (`graph.py`): Domain-agnostic Knowledge Graph, DomainIndexers, Context Lenses & T3 TTL
  - Kernel (`kernel.py` + `server.py`): Orchestration, WebMCP dispatcher, Undo & hardened HTTP/SSE API
"""
from kvlink.studio.adapters import (
    DEFAULT_DPO_SCALE,
    DPO_SCALE_MAX,
    DPO_SCALE_MIN,
    MIN_THINKING_MAX_TOKENS,
    HeliosAdapter,
    KVBackendAdapter,
    OpenAIFallbackAdapter,
    make_delimited_brick_prefix,
    validate_dpo_scale,
)
from kvlink.studio.catalog import (
    CANONICAL_METRIC_ALIASES,
    MAX_FACT_TEXT_LEN,
    QueryPlanError,
    StudioCatalog,
    coerce_fraction_metric,
    parse_kql_to_plan,
)
from kvlink.studio.graph import (
    CodeDomainIndexer,
    ContextLens,
    DomainIndexer,
    Edge,
    Entity,
    IndexerRegistry,
    MarkdownProseIndexer,
    StudioGraph,
)
from kvlink.studio.guardrails import (
    RESERVED_WEBMCP_NAMESPACES,
    AccessDeniedByGuardrail,
    GuardrailsEngine,
    canonical_args_sha256,
    evaluate_structured_curator_rule,
)
from kvlink.studio.kernel import RevisionConflictError, StudioKernel

__all__ = [
    "AccessDeniedByGuardrail",
    "CANONICAL_METRIC_ALIASES",
    "CodeDomainIndexer",
    "ContextLens",
    "DEFAULT_DPO_SCALE",
    "DPO_SCALE_MAX",
    "DPO_SCALE_MIN",
    "DomainIndexer",
    "Edge",
    "Entity",
    "GuardrailsEngine",
    "HeliosAdapter",
    "IndexerRegistry",
    "KVBackendAdapter",
    "MAX_FACT_TEXT_LEN",
    "MIN_THINKING_MAX_TOKENS",
    "MarkdownProseIndexer",
    "OpenAIFallbackAdapter",
    "QueryPlanError",
    "RESERVED_WEBMCP_NAMESPACES",
    "RevisionConflictError",
    "StudioCatalog",
    "StudioGraph",
    "StudioKernel",
    "canonical_args_sha256",
    "coerce_fraction_metric",
    "evaluate_structured_curator_rule",
    "make_delimited_brick_prefix",
    "parse_kql_to_plan",
    "validate_dpo_scale",
]
