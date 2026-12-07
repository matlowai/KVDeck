"""KVLink Studio — Virtual-Memory AI Workspace Platform (Headless Kernel).

Four-layer architecture:
  - Layer 0 (`adapters.py`): Uniform KVBackendAdapter (`HeliosAdapter`, `OpenAIFallbackAdapter`)
  - Layer 1 (`guardrails.py`): Kernel-enforced reference monitor (tighten-only floor + external audit)
  - Layer 2 (`graph.py`): Domain-agnostic Knowledge Graph, DomainIndexers, Context Lenses & T3 TTL
  - Kernel (`kernel.py` + `server.py`): Orchestration, WebMCP dispatcher, Undo & hardened HTTP/SSE API
"""
from kvlink.studio.adapters import (
    MIN_THINKING_MAX_TOKENS,
    HeliosAdapter,
    KVBackendAdapter,
    OpenAIFallbackAdapter,
    make_delimited_brick_prefix,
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
    AccessDeniedByGuardrail,
    GuardrailsEngine,
    canonical_args_sha256,
    evaluate_structured_curator_rule,
)
from kvlink.studio.kernel import RevisionConflictError, StudioKernel

__all__ = [
    "AccessDeniedByGuardrail",
    "CodeDomainIndexer",
    "ContextLens",
    "DomainIndexer",
    "Edge",
    "Entity",
    "GuardrailsEngine",
    "HeliosAdapter",
    "IndexerRegistry",
    "KVBackendAdapter",
    "MIN_THINKING_MAX_TOKENS",
    "MarkdownProseIndexer",
    "OpenAIFallbackAdapter",
    "RevisionConflictError",
    "StudioGraph",
    "StudioKernel",
    "canonical_args_sha256",
    "evaluate_structured_curator_rule",
    "make_delimited_brick_prefix",
]
