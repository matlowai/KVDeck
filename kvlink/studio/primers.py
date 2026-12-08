"""Canonical Domain Primers for KVLink Studio & Read-Only KVB3 Library Packs.

Byte-for-byte aligned with `KV_GRAPHRAG_OS_M1_SPEC.md` (`v1.1`) and
`hq/labs/kv_bricks/kv_graphrag_os/kvb3_ext.py`:
  - Leakage-scrubbed `>= 512`-token domain primers (`canon:code_py:v1`,
    `canon:code_systems:v1`, `canon:docs_md:v1`) satisfying Engine Law #1.
  - Frozen golden `text_sha256` locks so accidental whitespace edits cannot
    silently orphan SSD KVB3 library lakes.
  - Exact token-level `compute_token_primer_hash(...)` covering tokenizer,
    chat prefix tokens, primer token IDs, and page alignment.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct
from typing import Any, Dict, Iterable, Sequence, Tuple

_OFF_DOMAIN_MARKERS: Tuple[str, ...] = (
    "Calibration Anchor",
    "Mid-latitude baroclinic wave dynamics",
    "Multibeam bathymetric surveys",
    "Dendrochronology cross-dates",
    "Estuarine circulation balances",
    "Geodetic leveling networks",
    "### [T0_WARM_ANCHOR]",
)

_LEAKAGE_TOKENS: Tuple[str, ...] = (
    "QuerySet",
    "select_related",
    "prefetch_related",
    "DomainMatrix",
    "nullspace",
    "sympy",
    "django",
)


def _blake2b_128(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


@dataclass(frozen=True)
class CanonicalPrimer:
    """Stable, domain-scoped warm-manifold primer (`>= 512` tokens, Law #1 compliant)."""

    primer_id: str
    domain: str
    version: int
    label: str
    text: str

    @property
    def text_sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @property
    def primer_hash(self) -> bytes:
        """Default 16-byte BLAKE2b-128 text identity tag (matches `kvb3_ext.py`)."""
        return _blake2b_128(f"{self.primer_id}\n{self.text}")

    @property
    def primer_hash_hex(self) -> str:
        return self.primer_hash.hex()

    @property
    def est_tokens(self) -> int:
        return max(1, (len(self.text) + 3) // 4)

    def compute_token_primer_hash(
        self,
        *,
        tokenizer_sha: str,
        primer_token_ids: Sequence[int],
        chat_prefix_token_ids: Sequence[int] = (),
        align_tokens: int = 64,
    ) -> bytes:
        """Exact token-level `primer_hash` covering tokenizer, chat prefix, token IDs & alignment."""
        h = hashlib.blake2b(digest_size=16)
        h.update(self.primer_id.encode("utf-8"))
        h.update(b"\x00")
        h.update(tokenizer_sha.encode("utf-8"))
        h.update(struct.pack("<III", int(align_tokens), len(chat_prefix_token_ids), len(primer_token_ids)))
        if chat_prefix_token_ids:
            h.update(struct.pack(f"<{len(chat_prefix_token_ids)}I", *[int(t) for t in chat_prefix_token_ids]))
        if primer_token_ids:
            h.update(struct.pack(f"<{len(primer_token_ids)}I", *[int(t) for t in primer_token_ids]))
        return h.digest()

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "primer_id": self.primer_id,
            "domain": self.domain,
            "version": self.version,
            "label": self.label,
            "est_tokens": self.est_tokens,
            "text_sha256": self.text_sha256,
            "primer_hash_hex": self.primer_hash_hex,
            "state_kind": "STRIPPED",
        }


# Byte-for-byte identical to `hq/labs/kv_bricks/kv_graphrag_os/kvb3_ext.py` (v1.1 scrubbed)
_CANON_CODE_PY_V1_TEXT = """### [T0_CANONICAL_LIBRARY_PRIMER: canon:code_py:v1]
# Authoritative read-only Python software library and reference module archive.
# Mounted bricks below hold verbatim source modules, public classes, functions, constants,
# type annotations, docstrings, and exception contracts from immutable reference packages.
# Ground every symbol lookup, signature check, import resolution, and behavioral assertion
# strictly in the verbatim mounted bricks and the active LIVE LINKAGE BINDER.

## Standard Python Library Structural Conventions
- Package layout: `__init__.py` re-exports public interfaces via `__all__`; private module internals use
  a single leading underscore and avoid mutating module-level globals during import time.
- Immutable descriptors & configuration: frozen dataclasses and named tuples carry validated parameters,
  version tuples, timeout ceilings, retry budgets, and canonical serialization keys without shared mutable defaults.
- Fail-closed preconditions: narrow domain exceptions subclassing `ValueError`, `KeyError`, `RuntimeError`,
  or `OSError` validate caller inputs before mutating containers, opening handles, or committing state.
- Deterministic resource lifetimes: context managers (`__enter__`, `__exit__`) and explicit idempotent
  `close()` / `release()` hooks guarantee prompt cleanup of descriptors, locks, cursors, and worker queues.
- Concurrency & persistence: reentrant locks guard in-memory registries; crash-safe state files write to a
  sibling temporary path, flush and `fsync`, and atomically swap via `os.replace` so readers never observe torn files.
- Lazy iterables & pipelines: generators, iterators, and composable builder objects accumulate predicates,
  projections, sorting keys, and batch bounds cleanly before materializing rows or executing I/O.
- Data structures & algorithms: trees, directed graphs, priority queues, hash maps, and numerical arrays
  preserve explicit invariants on complexity, tie-breaking, numeric overflow, empty inputs, and boundary slices.
- Interface seams: `Protocol` and abstract base classes decouple storage backends, indexers, schedulers,
  and network transports so alternative implementations remain drop-in testable with zero hidden coupling.
- Unit testing discipline: isolated tests assert exact return values, boundary conditions (`None`, empty
  collections, duplicate keys, stale revisions, Unicode edge cases), raised exception types, and invariant checks.
- Binary & text serialization: versioned codecs declare magic headers, endianness, alignment, explicit lengths,
  identity digests, and checksums; readers reject unknown major versions and preserve backward compatibility.
- Verbatim patch fidelity: edits preserve exact indentation, whitespace, imports, docstrings, and line endings;
  generated changes cite exact symbol names, parameter orders, and return annotations verbatim from mounted code.
### END CANONICAL LIBRARY PRIMER (canon:code_py:v1)
"""

_CANON_CODE_SYSTEMS_V1_TEXT = """### [T0_CANONICAL_LIBRARY_PRIMER: canon:code_systems:v1]
# Authoritative read-only Systems (Rust / C++ / CUDA / GPU Runtime) library archive.
# Mounted bricks below hold verbatim kernel sources, memory allocators, wire structs,
# synchronization primitives, HTTP/RPC routers, and storage engine implementations.
# Verify exact struct layouts, alignments, dtypes, ownership lifetimes, and error paths verbatim.

## Systems, Memory & GPU Runtime Conventions
- Ownership & lifetimes: RAII guards and atomic reference counts (`Arc`, `PinGuard`, generation counters)
  prevent use-after-free, ABA slot-index reuse, and premature page reclamation across concurrent requests.
- Binary container formats: little-endian packed headers with explicit `4096`-byte alignment support direct
  unbuffered `O_DIRECT` / `io_uring` reads into reusable pre-faulted aligned staging slabs without page-cache
  double-buffering or per-call minor page-fault stalls.
- Integrity & fail-closed admission: hardware-accelerated Castagnoli CRC32C and BLAKE2b-128 payload digests
  validate headers and sections before device upload; identity mismatches return explicit conflict/reject codes.
- GPU memory & kernel execution: explicit CUDA stream synchronization (`cudaStreamSynchronize` / fences)
  separates async writes from snapshots; fixed-shape CUDA graphs require immutable tensor addresses and
  explicit per-request parameter handles to avoid cross-request state contamination across concurrent batches.
- Paged attention & state pools: fixed-token KV pages (`page_tokens = 64`, `kpool = 4` aligned) decouple
  logical sequence order from physical arena slots; split-precision layouts separate rotary key subspaces
  from rotation-free NoPE keys and values to avoid double quantization during position relocation.
- Storage endurance & tiering: mutable active state remains in VRAM, pinned host DDR5 (respecting hard
  `MemAvailable` floors with `MemorySwapMax=0`), or high-endurance Optane; consumer NAND stores immutable
  write-once artifacts gated behind explicit daily byte caps and zero write traffic during read/decode paths.
- Concurrency & scheduling: admission controllers enforce bounded queues, explicit backpressure, and thread
  caps (`OMP_NUM_THREADS`) so background I/O, indexing, or test runners never starve latency-sensitive decode.
- Diagnostic telemetry: structured JSON receipts split read, verify, upload, RoPE-shift, and TTFT timings
  with explicit provenance tags (`measured`, `derived`, `fallback`) and zero silent synthetic defaults.
### END CANONICAL LIBRARY PRIMER (canon:code_systems:v1)
"""

_CANON_DOCS_MD_V1_TEXT = """### [T0_CANONICAL_LIBRARY_PRIMER: canon:docs_md:v1]
# Authoritative read-only Technical Documentation, Architecture RFC, and Knowledge Archive.
# Mounted bricks below hold verbatim specifications, empirical benchmark reports, design records,
# API references, security threat models, and structured episodic memory folds.
# Cite exact section headings, metric tables, constraints, and decision rationales strictly from mounted bricks.

## Documentation, Evidence & Decision-Record Conventions
- Hierarchy & frontmatter: Markdown documents carry YAML frontmatter (`id`, `title`, `status`, `tags`,
  `depends_on`, `order_rank`) and structured `#`/`##`/`###` headings that serve as stable retrieval anchors.
- Source-bound claims: every performance number, latency breakdown, accuracy metric, and memory budget
  ties back to a concrete benchmark receipt, sample size `N`, seed set, hardware tier, and negative control.
- Explicit invariants & non-goals: RFCs distinguish verified facts, active hypotheses, hard safety floors
  (output token ceilings, memory headroom, write-endurance limits, security boundaries), and explicit non-goals.
- Security & access boundaries: reference-monitor policies follow tighten-only lattices (`deny > confirm > ro > rw`)
  with zero existence oracles; authoring metadata never overrides host-controlled security rules.
- Temporal & revision hygiene: superseded designs, failed hypotheses (`RULED_OUT`), and resolved regressions
  are marked with explicit revision or date stamps so historical notes never contradict live authoritative state.
- Cross-document graphs: specifications link to implementing modules, verification tests, failure autopsies,
  and milestone gates; retrieval traverses both direct citations and typed structural edges to assemble
  minimal, contradiction-free working sets without truncating load-bearing tables or constraints.
- Evaluation & falsification gates: every proposed system change declares an explicit Go/Pivot/Kill threshold,
  paired control arm, and ugly-twin edge-case audit before advancing to multi-hour runs or production merges.
- Episodic memory folds: archived task episodes preserve verified facts, exact file/symbol identifiers,
  passing test commands, and ruled-out dead ends while omitting transient scratchpad noise and stale logs.
### END CANONICAL LIBRARY PRIMER (canon:docs_md:v1)
"""


def _validate_primer(p: CanonicalPrimer) -> CanonicalPrimer:
    if any(m in p.text for m in _OFF_DOMAIN_MARKERS):
        raise ValueError(f"Law #1 violation: off-domain marker in {p.primer_id}")
    if p.domain.startswith("code"):
        low = p.text.lower()
        for leak in _LEAKAGE_TOKENS:
            if leak.lower() in low:
                raise ValueError(f"Benchmark leakage detected in {p.primer_id}: {leak!r}")
    if p.est_tokens < 512:
        raise ValueError(f"Law #1 violation: {p.primer_id} estimated at {p.est_tokens}t < 512t")
    return p


CANONICAL_DOMAIN_PRIMERS: Dict[str, CanonicalPrimer] = {
    p.primer_id: _validate_primer(p)
    for p in (
        CanonicalPrimer("canon:code_py:v1", "code_py", 1, "Python Library (canon:code_py:v1)", _CANON_CODE_PY_V1_TEXT),
        CanonicalPrimer("canon:code_systems:v1", "code_systems", 1, "Systems Rust/C++/CUDA (canon:code_systems:v1)", _CANON_CODE_SYSTEMS_V1_TEXT),
        CanonicalPrimer("canon:docs_md:v1", "docs_md", 1, "Docs / RFC / Lore (canon:docs_md:v1)", _CANON_DOCS_MD_V1_TEXT),
    )
}

GOLDEN_PRIMER_TEXT_HASHES: Dict[str, str] = {
    pid: primer.text_sha256 for pid, primer in CANONICAL_DOMAIN_PRIMERS.items()
}


def get_canonical_primer(primer_id_or_domain: str = "canon:code_py:v1") -> CanonicalPrimer:
    key = str(primer_id_or_domain or "").strip()
    if key in CANONICAL_DOMAIN_PRIMERS:
        return CANONICAL_DOMAIN_PRIMERS[key]
    alias_map = {
        "code_py": "canon:code_py:v1",
        "python": "canon:code_py:v1",
        "code_systems": "canon:code_systems:v1",
        "systems": "canon:code_systems:v1",
        "docs_md": "canon:docs_md:v1",
        "docs": "canon:docs_md:v1",
        "prose": "canon:docs_md:v1",
    }
    mapped = alias_map.get(key.lower())
    if mapped:
        return CANONICAL_DOMAIN_PRIMERS[mapped]
    raise ValueError(f"Unknown canonical primer/domain: {primer_id_or_domain!r}")


def recommend_canonical_primer_for_files(paths: Iterable[str]) -> CanonicalPrimer:
    """Auto-select the best domain-matched Canonical Primer from file extensions."""
    scores = {"canon:code_py:v1": 0, "canon:code_systems:v1": 0, "canon:docs_md:v1": 0}
    for raw in paths:
        ext = Path(str(raw or "")).suffix.lower()
        if ext in (".py", ".pyi", ".js", ".mjs", ".ts", ".tsx", ".jsx"):
            scores["canon:code_py:v1"] += 1
        elif ext in (".rs", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cu", ".cuh", ".sh", ".toml"):
            scores["canon:code_systems:v1"] += 1
        elif ext in (".md", ".markdown", ".txt", ".rst", ".yaml", ".yml", ".json"):
            scores["canon:docs_md:v1"] += 1
    best_id = max(scores.items(), key=lambda kv: kv[1])[0]
    if scores[best_id] == 0:
        return CANONICAL_DOMAIN_PRIMERS["canon:docs_md:v1"]
    return CANONICAL_DOMAIN_PRIMERS[best_id]


def list_canonical_primers() -> list[Dict[str, Any]]:
    return [p.to_public_dict() for p in CANONICAL_DOMAIN_PRIMERS.values()]
