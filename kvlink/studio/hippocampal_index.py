"""L1 Hippocampal + Big-Data Pre-Mount Index & Sensor #2 Confidence-Gated Brick Router.

Provides deterministic Library of Congress brick call numbers, a sub-millisecond
pre-mount pruning funnel (O(1) Bloom bitmask negative rejection -> IDF-weighted
exact symbol + BM25 lexical scoring -> 2-hop AST/import neighbor boost ->
Hebbian co-activation strengthening/demotion), epigenetic salience & DNA
methylation CoW invalidation (touching only affected bricks + linked L3 Evidence
Packet claims), and Sensor #2 (`route_with_confidence`) to prevent Stage-4-style
distractor flips by abstaining (`abstain_trust_l3`) when routing confidence is flat.

Pure Python stdlib, thread-safe (`RLock`), zero network/GPU overhead.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Iterable, Mapping, Optional, Sequence

# ---------------------------------------------------------------------------
# Defaults & Constants
# ---------------------------------------------------------------------------

DEFAULT_BLOOM_BITS: int = 2048
DEFAULT_BLOOM_HASHES: int = 3

DEFAULT_MIN_MARGIN_RATIO: float = 1.35
DEFAULT_MIN_TOP1_SCORE: float = 1.5
DEFAULT_MIN_RARE_HITS: int = 1
DEFAULT_RARE_SYMBOL_IDF_FLOOR: float = 1.0
DEFAULT_MAX_CLUSTER_K: int = 3
DEFAULT_CLUSTER_SCORE_RATIO: float = 0.65
DEFAULT_MIN_CLUSTER_EDGE_WEIGHT: float = 0.25
DEFAULT_CONFIDENCE_EPS: float = 1e-6

VALID_ROUTE_ACTIONS: tuple[str, ...] = (
    "abstain_trust_l3",
    "mount_k1",
    "mount_cluster",
)

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,96}")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")
_SLUG_BAD_RE = re.compile(r"[^a-z0-9_.-]+")

_CODE_EXTS: frozenset[str] = frozenset({
    ".py", ".pyi", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".cu",
    ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".go", ".java", ".rb", ".sh",
})
_DOC_EXTS: frozenset[str] = frozenset({".md", ".markdown", ".rst", ".txt", ".adoc"})
_CONFIG_EXTS: frozenset[str] = frozenset({".json", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".env"})

_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "have", "will",
    "return", "none", "true", "false", "self", "cls", "def", "class", "import",
    "pass", "else", "elif", "while", "break", "continue", "try", "except",
    "finally", "raise", "yield", "async", "await", "const", "let", "var",
    "function", "export", "default", "struct", "impl", "pub", "fn", "use",
    "mod", "type", "str", "int", "float", "bool", "dict", "list", "set", "tuple",
    "any", "optional", "file", "line", "value", "data", "item", "args", "kwargs",
})


# ---------------------------------------------------------------------------
# Path, Slug & Tokenizer Helpers
# ---------------------------------------------------------------------------

def normalize_rel_path(path: str) -> str:
    """Normalize a file path into a canonical forward-slash relative path."""
    raw = str(path or "").strip().replace("\\", "/")
    while raw.startswith("./"):
        raw = raw[2:]
    raw = re.sub(r"/{2,}", "/", raw)
    return raw.rstrip("/")


def _slugify(val: str, fallback: str = "general") -> str:
    s = _SLUG_BAD_RE.sub("-", str(val or "").strip().lower()).strip("-._")
    return s or fallback


def tokenize_identifiers(text: str) -> tuple[list[str], set[str]]:
    """Identifier-aware tokenizer returning `(all_tokens, exact_symbols)`.

    Splits `snake_case` and `camelCase` sub-tokens for lexical recall while
    preserving full lowercased identifiers in `exact_symbols` for rare-symbol
    IDF matching.
    """
    tokens: list[str] = []
    exact_symbols: set[str] = set()
    if not text:
        return tokens, exact_symbols

    for match in _IDENT_RE.finditer(str(text)):
        raw = match.group(0)
        low = raw.lower()
        if len(low) < 2:
            continue
        if low not in _STOPWORDS:
            tokens.append(low)
            exact_symbols.add(low)
        # Split snake_case & camelCase sub-parts
        has_sep = "_" in raw
        for part in raw.split("_"):
            if not part:
                continue
            p_low = part.lower()
            if has_sep and len(p_low) >= 2 and p_low != low and p_low not in _STOPWORDS:
                tokens.append(p_low)
            for sub in _CAMEL_RE.findall(part):
                s_low = sub.lower()
                if len(s_low) >= 2 and s_low != p_low and s_low != low and s_low not in _STOPWORDS:
                    tokens.append(s_low)
    return tokens, exact_symbols


# ---------------------------------------------------------------------------
# Library of Congress Call Numbers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CallNumber:
    """Deterministic Library of Congress shelf call number (`domain/repo/subsystem/role/rev`)."""

    domain: str
    repo: str
    subsystem: str
    role: str
    rev: str

    @property
    def canonical(self) -> str:
        return f"{self.domain}/{self.repo}/{self.subsystem}/{self.role}/{self.rev}"

    def __str__(self) -> str:
        return self.canonical

    def shelf_prefix(self, depth: int = 3) -> str:
        parts = (self.domain, self.repo, self.subsystem, self.role, self.rev)
        clamped = max(1, min(int(depth), len(parts)))
        return "/".join(parts[:clamped])

    def to_dict(self) -> dict[str, str]:
        return {
            "domain": self.domain,
            "repo": self.repo,
            "subsystem": self.subsystem,
            "role": self.role,
            "rev": self.rev,
            "canonical": self.canonical,
        }

    @classmethod
    def parse(cls, raw: str) -> CallNumber:
        parts = [p.strip() for p in str(raw or "").strip().split("/") if p.strip()]
        if len(parts) != 5:
            raise ValueError(
                f"CallNumber must have exactly 5 slash-separated segments "
                f"'domain/repo/subsystem/role/rev' (got {raw!r})"
            )
        return cls(
            domain=_slugify(parts[0], "code"),
            repo=_slugify(parts[1], "workspace"),
            subsystem=_slugify(parts[2], "root"),
            role=_slugify(parts[3], "core"),
            rev=_slugify(parts[4], "r0"),
        )


def _infer_domain(file_paths: Sequence[str]) -> str:
    if not file_paths:
        return "code"
    for fp in file_paths:
        low = fp.lower()
        if "/tests/" in f"/{low}" or Path(low).name.startswith("test_") or low.endswith("_test.py"):
            return "tests"
    exts = {Path(fp).suffix.lower() for fp in file_paths if Path(fp).suffix}
    if exts & _CODE_EXTS:
        return "code"
    if exts & _DOC_EXTS:
        return "docs"
    if exts & _CONFIG_EXTS:
        return "config"
    return "data"


def _infer_subsystem(file_paths: Sequence[str], brick_id: str) -> str:
    dirs: list[tuple[str, ...]] = []
    for fp in file_paths:
        parts = tuple(p for p in Path(fp).parent.parts if p not in ("", ".", "/"))
        if parts:
            dirs.append(parts)
    if dirs:
        # Longest common directory prefix across files in the brick
        common: list[str] = []
        for segs in zip(*dirs):
            if len(set(segs)) == 1:
                common.append(segs[0])
            else:
                break
        chosen = common if common else list(dirs[0][:2])
        if chosen:
            return _slugify(".".join(chosen[:3]), "root")
    stem = Path(str(brick_id or "root")).stem
    return _slugify(stem, "root")


def _infer_role(file_paths: Sequence[str], brick_id: str) -> str:
    role_rules = (
        ("test", "test"),
        ("router", "router"),
        ("index", "index"),
        ("adapter", "adapter"),
        ("kernel", "kernel"),
        ("server", "api"),
        ("api", "api"),
        ("config", "config"),
        ("schema", "schema"),
        ("model", "model"),
        ("guardrail", "policy"),
        ("policy", "policy"),
        ("doc", "doc"),
        ("readme", "doc"),
    )
    # Prefer authoritative file path names over arbitrary brick IDs
    files_joined = " ".join(str(fp) for fp in file_paths).lower()
    if files_joined:
        for token, role in role_rules:
            if token in files_joined:
                return role
    bid_low = str(brick_id or "").lower()
    for token, role in role_rules:
        if token in bid_low:
            return role
    return "core"


def assign_call_number(
    brick_id: str,
    *,
    file_paths: Sequence[str] = (),
    domain: Optional[str] = None,
    repo: Optional[str] = None,
    subsystem: Optional[str] = None,
    role: Optional[str] = None,
    rev: Optional[str] = None,
    content_sha: Optional[str] = None,
) -> CallNumber:
    """Deterministically assign a hierarchical `domain/repo/subsystem/role/rev` call number."""
    norm_files = tuple(normalize_rel_path(fp) for fp in file_paths if str(fp or "").strip())
    eff_domain = _slugify(domain, "code") if domain else _infer_domain(norm_files)
    eff_repo = _slugify(repo, "workspace") if repo else "workspace"
    eff_sub = _slugify(subsystem, "root") if subsystem else _infer_subsystem(norm_files, brick_id)
    eff_role = _slugify(role, "core") if role else _infer_role(norm_files, brick_id)
    if rev:
        eff_rev = _slugify(rev, "r0")
    elif content_sha:
        eff_rev = f"r{_slugify(content_sha[:8], '0')}"
    else:
        digest = hashlib.sha256(f"{brick_id}|{'|'.join(norm_files)}".encode("utf-8")).hexdigest()[:8]
        eff_rev = f"r{digest}"
    return CallNumber(
        domain=eff_domain,
        repo=eff_repo,
        subsystem=eff_sub,
        role=eff_role,
        rev=eff_rev,
    )


# ---------------------------------------------------------------------------
# Sub-ms Deterministic Bloom Bitmask Pre-Filter
# ---------------------------------------------------------------------------

class SymbolBloomFilter:
    """Compact integer-bitmask Bloom filter with O(1) deterministic negative rejection."""

    @staticmethod
    @lru_cache(maxsize=65536)
    def token_bitmask(
        token: str,
        bits: int = DEFAULT_BLOOM_BITS,
        k: int = DEFAULT_BLOOM_HASHES,
    ) -> int:
        """Compute deterministic k-bit integer mask for a single normalized token."""
        norm = str(token or "").strip().lower()
        if not norm or bits <= 0 or k <= 0:
            return 0
        raw = hashlib.blake2b(norm.encode("utf-8"), digest_size=16).digest()
        h1 = int.from_bytes(raw[:8], "little")
        h2 = int.from_bytes(raw[8:], "little") | 1
        mask = 0
        for i in range(k):
            bit_pos = (h1 + i * h2) % bits
            mask |= 1 << bit_pos
        return mask

    @classmethod
    def build_mask(
        cls,
        tokens: Iterable[str],
        bits: int = DEFAULT_BLOOM_BITS,
        k: int = DEFAULT_BLOOM_HASHES,
    ) -> int:
        mask = 0
        for tok in tokens:
            mask |= cls.token_bitmask(tok, bits, k)
        return mask

    @classmethod
    def might_contain(
        cls,
        bloom_mask: int,
        token: str,
        bits: int = DEFAULT_BLOOM_BITS,
        k: int = DEFAULT_BLOOM_HASHES,
    ) -> bool:
        tmask = cls.token_bitmask(token, bits, k)
        return tmask != 0 and (bloom_mask & tmask) == tmask

    @staticmethod
    def any_might_contain(bloom_mask: int, query_token_masks: Sequence[int]) -> bool:
        """Return False immediately when NONE of the query tokens match the brick bitmask."""
        if bloom_mask == 0 or not query_token_masks:
            return False
        for tmask in query_token_masks:
            if tmask != 0 and (bloom_mask & tmask) == tmask:
                return True
        return False


# ---------------------------------------------------------------------------
# Configuration & Data Records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RouterConfidenceConfig:
    """Tunable Sensor #2 thresholds for confidence-gated brick mounting."""

    enabled: bool = True
    min_margin_ratio: float = DEFAULT_MIN_MARGIN_RATIO
    min_top1_score: float = DEFAULT_MIN_TOP1_SCORE
    min_rare_hits: int = DEFAULT_MIN_RARE_HITS
    rare_symbol_idf_floor: float = DEFAULT_RARE_SYMBOL_IDF_FLOOR
    max_cluster_k: int = DEFAULT_MAX_CLUSTER_K
    cluster_score_ratio: float = DEFAULT_CLUSTER_SCORE_RATIO
    min_cluster_edge_weight: float = DEFAULT_MIN_CLUSTER_EDGE_WEIGHT
    eps: float = DEFAULT_CONFIDENCE_EPS

    @classmethod
    def from_config_values(cls, values: Mapping[str, Any]) -> RouterConfidenceConfig:
        return cls(
            enabled=bool(values.get("router_confidence_gate_enabled", True)),
            min_margin_ratio=float(values.get("router_confidence_min_margin", DEFAULT_MIN_MARGIN_RATIO)),
            min_top1_score=float(values.get("router_confidence_min_score", DEFAULT_MIN_TOP1_SCORE)),
            min_rare_hits=int(values.get("router_confidence_min_rare_hits", DEFAULT_MIN_RARE_HITS)),
            rare_symbol_idf_floor=float(values.get("router_confidence_rare_idf_floor", DEFAULT_RARE_SYMBOL_IDF_FLOOR)),
            max_cluster_k=max(1, int(values.get("router_confidence_max_cluster_k", DEFAULT_MAX_CLUSTER_K))),
        )


@dataclass
class BrickRecord:
    """Indexed KVBrick metadata, Bloom mask, epigenetic salience, and methylation state."""

    brick_id: str
    call_number: CallNumber
    file_paths: tuple[str, ...] = ()
    symbols: frozenset[str] = field(default_factory=frozenset)
    headers: tuple[str, ...] = ()
    term_counts: dict[str, int] = field(default_factory=dict)
    doc_len: int = 0
    bloom_mask: int = 0
    salience: float = 1.0
    methylated: bool = False
    methylated_reason: Optional[str] = None
    methylated_at: Optional[float] = None
    distractor_hits: int = 0
    success_hits: int = 0
    linked_claim_ids: set[str] = field(default_factory=set)
    content_sha: str = ""
    updated_at: float = field(default_factory=time.time)

    @property
    def stale(self) -> bool:
        return self.methylated

    def to_dict(self) -> dict[str, Any]:
        return {
            "brick_id": self.brick_id,
            "call_number": self.call_number.canonical,
            "file_paths": list(self.file_paths),
            "symbol_count": len(self.symbols),
            "doc_len": self.doc_len,
            "salience": round(self.salience, 4),
            "methylated": self.methylated,
            "methylated_reason": self.methylated_reason,
            "methylated_at": self.methylated_at,
            "distractor_hits": self.distractor_hits,
            "success_hits": self.success_hits,
            "linked_claim_ids": sorted(self.linked_claim_ids),
            "content_sha": self.content_sha,
            "updated_at": self.updated_at,
        }


@dataclass
class EvidenceClaimRecord:
    """L3 Evidence Packet claim linked to one or more bricks/files for CoW invalidation."""

    claim_id: str
    brick_ids: tuple[str, ...] = ()
    file_paths: tuple[str, ...] = ()
    summary: str = ""
    stale: bool = False
    stale_reason: Optional[str] = None
    stale_at: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "brick_ids": list(self.brick_ids),
            "file_paths": list(self.file_paths),
            "summary": self.summary,
            "stale": self.stale,
            "stale_reason": self.stale_reason,
            "stale_at": self.stale_at,
        }


@dataclass(frozen=True)
class StaleInvalidationResult:
    """Result of targeted CoW `mark_stale(file_path)` methylation."""

    file_path: str
    invalidated_brick_ids: tuple[str, ...]
    stale_claim_ids: tuple[str, ...]
    unaffected_brick_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "invalidated_brick_ids": list(self.invalidated_brick_ids),
            "stale_claim_ids": list(self.stale_claim_ids),
            "unaffected_brick_count": self.unaffected_brick_count,
        }


@dataclass(frozen=True)
class RankedBrick:
    """Detailed per-brick score breakdown returned by `route_with_confidence`."""

    brick_id: str
    call_number: str
    score: float
    lexical_score: float
    ast_boost: float
    hebbian_boost: float
    salience: float
    rare_symbol_hits: int
    matched_symbols: tuple[str, ...]
    hop_distance: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "brick_id": self.brick_id,
            "call_number": self.call_number,
            "score": round(self.score, 6),
            "lexical_score": round(self.lexical_score, 6),
            "ast_boost": round(self.ast_boost, 6),
            "hebbian_boost": round(self.hebbian_boost, 6),
            "salience": round(self.salience, 4),
            "rare_symbol_hits": self.rare_symbol_hits,
            "matched_symbols": list(self.matched_symbols),
            "hop_distance": self.hop_distance,
        }


@dataclass(frozen=True)
class RouteDecision:
    """Sensor #2 routing decision with confidence metrics and pruning telemetry."""

    action: str
    brick_ids: list[str]
    top1_score: float
    top2_score: float
    margin_ratio: float
    rare_symbol_idf_hits: int
    confidence: float
    pruned_count: int
    evaluated_count: int
    total_bricks: int
    latency_ms: float
    abstain_reason: Optional[str] = None
    ranked: list[RankedBrick] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "brick_ids": list(self.brick_ids),
            "top1_score": round(self.top1_score, 6),
            "top2_score": round(self.top2_score, 6),
            "margin_ratio": round(self.margin_ratio, 6),
            "rare_symbol_idf_hits": self.rare_symbol_idf_hits,
            "confidence": round(self.confidence, 4),
            "pruned_count": self.pruned_count,
            "evaluated_count": self.evaluated_count,
            "total_bricks": self.total_bricks,
            "latency_ms": round(self.latency_ms, 4),
            "abstain_reason": self.abstain_reason,
            "ranked": [r.to_dict() for r in self.ranked],
        }


# ---------------------------------------------------------------------------
# L1 Hippocampal Index & Confidence-Gated Brick Router
# ---------------------------------------------------------------------------

class HippocampalIndex:
    """In-memory L1 Hippocampal Pre-Mount Index with Sensor #2 Confidence Gate.

    Features:
      - Deterministic Library of Congress call numbers (`domain/repo/subsystem/role/rev`).
      - Sub-ms pre-mount pruning via per-brick Bloom bitmasks (`O(1)` negative rejection).
      - BM25 + IDF-weighted exact symbol and file-header lexical scorer.
      - 2-hop AST/import neighbor boost with hub-degree normalization.
      - Hebbian co-activation graph (`record_coactivation`) strengthening useful
        co-mounted bricks and demoting distractor bricks.
      - Epigenetic salience boost/decay and DNA methylation (`mark_stale(file_path)`)
        that selectively invalidates only touching bricks & linked L3 Evidence claims.
      - Sensor #2 (`route_with_confidence`) preventing Stage-4 distractor flips by
        returning `abstain_trust_l3` on flat/low-confidence candidate distributions.
    """

    def __init__(
        self,
        *,
        confidence_config: Optional[RouterConfidenceConfig] = None,
        bloom_bits: int = DEFAULT_BLOOM_BITS,
        bloom_hashes: int = DEFAULT_BLOOM_HASHES,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        exact_symbol_boost: float = 2.5,
        hop1_ast_weight: float = 0.35,
        hop2_ast_weight: float = 0.15,
        hebbian_boost_weight: float = 0.30,
        salience_min: float = 0.1,
        salience_max: float = 3.0,
    ) -> None:
        self._lock = threading.RLock()
        self.confidence_config: RouterConfidenceConfig = confidence_config or RouterConfidenceConfig()
        self.bloom_bits = max(64, int(bloom_bits))
        self.bloom_hashes = max(1, int(bloom_hashes))
        self.bm25_k1 = float(bm25_k1)
        self.bm25_b = float(bm25_b)
        self.exact_symbol_boost = float(exact_symbol_boost)
        self.hop1_ast_weight = float(hop1_ast_weight)
        self.hop2_ast_weight = float(hop2_ast_weight)
        self.hebbian_boost_weight = float(hebbian_boost_weight)
        self.salience_min = float(salience_min)
        self.salience_max = float(salience_max)

        self._bricks: dict[str, BrickRecord] = {}
        self._file_to_bricks: dict[str, set[str]] = {}
        self._df: Counter[str] = Counter()
        self._total_doc_len: int = 0

        # AST / import adjacency: src -> {dst: weight}
        self._ast_edges: dict[str, dict[str, float]] = {}
        # Hebbian co-activation weights: canonical (a, b) with a < b -> float in [-1.0, 2.0]
        self._hebbian_edges: dict[tuple[str, str], float] = {}
        self._hebbian_adj: dict[str, set[str]] = {}

        # Linked L3 Evidence Packet claims
        self._claims: dict[str, EvidenceClaimRecord] = {}
        self._file_to_claims: dict[str, set[str]] = {}

    # --- Configuration ---

    def set_confidence_config(self, config: RouterConfidenceConfig) -> None:
        with self._lock:
            self.confidence_config = config

    # --- Registration & Removal ---

    def _remove_brick_stats_unlocked(self, old: BrickRecord) -> None:
        for term in old.term_counts.keys():
            cur = self._df.get(term, 0)
            if cur <= 1:
                self._df.pop(term, None)
            else:
                self._df[term] = cur - 1
        self._total_doc_len = max(0, self._total_doc_len - old.doc_len)
        for fp in old.file_paths:
            s = self._file_to_bricks.get(fp)
            if s is not None:
                s.discard(old.brick_id)
                if not s:
                    self._file_to_bricks.pop(fp, None)

    def register_brick(
        self,
        brick_id: str,
        *,
        file_paths: Sequence[str] = (),
        symbols: Sequence[str] = (),
        file_headers: Sequence[str] = (),
        body_text: str = "",
        ast_neighbors: Sequence[str] = (),
        call_number: Optional[CallNumber | str] = None,
        domain: Optional[str] = None,
        repo: Optional[str] = None,
        subsystem: Optional[str] = None,
        role: Optional[str] = None,
        rev: Optional[str] = None,
        content_sha: Optional[str] = None,
        salience: Optional[float] = None,
        linked_claim_ids: Sequence[str] = (),
    ) -> BrickRecord:
        """Register or refresh a brick in the L1 Hippocampal Index (clears stale methylation)."""
        bid = str(brick_id or "").strip()
        if not bid:
            raise ValueError("brick_id must be a non-empty string")

        norm_files = tuple(dict.fromkeys(normalize_rel_path(fp) for fp in file_paths if str(fp or "").strip()))
        norm_headers = tuple(str(h) for h in file_headers if str(h or "").strip())

        if isinstance(call_number, CallNumber):
            cn = call_number
        elif isinstance(call_number, str) and call_number.strip():
            cn = CallNumber.parse(call_number)
        else:
            cn = assign_call_number(
                bid,
                file_paths=norm_files,
                domain=domain,
                repo=repo,
                subsystem=subsystem,
                role=role,
                rev=rev,
                content_sha=content_sha,
            )

        term_counts: Counter[str] = Counter()
        exact_syms: set[str] = set()

        # Explicit symbols get weighted prominence (tf += 2) and exact symbol membership
        for sym in symbols:
            raw_sym = str(sym or "").strip()
            if not raw_sym:
                continue
            low_sym = raw_sym.lower()
            if len(low_sym) >= 2 and low_sym not in _STOPWORDS:
                exact_syms.add(low_sym)
                term_counts[low_sym] += 2
            sub_toks, sub_exact = tokenize_identifiers(raw_sym)
            exact_syms.update(sub_exact)
            for t in sub_toks:
                term_counts[t] += 1

        # File paths and headers
        for fp in norm_files:
            stem = Path(fp).stem.lower()
            if len(stem) >= 2 and stem not in _STOPWORDS:
                exact_syms.add(stem)
                term_counts[stem] += 2
            p_toks, p_exact = tokenize_identifiers(fp)
            exact_syms.update(p_exact)
            for t in p_toks:
                term_counts[t] += 1

        for hdr in norm_headers:
            h_toks, h_exact = tokenize_identifiers(hdr)
            exact_syms.update(h_exact)
            for t in h_toks:
                term_counts[t] += 2

        if body_text:
            b_toks, b_exact = tokenize_identifiers(body_text)
            exact_syms.update(b_exact)
            for t in b_toks:
                term_counts[t] += 1

        # Include call-number shelf tokens for shelf-level recall
        for seg in (cn.domain, cn.repo, cn.subsystem, cn.role):
            c_toks, _ = tokenize_identifiers(seg)
            for t in c_toks:
                term_counts[t] += 1

        doc_len = sum(term_counts.values())
        bloom_tokens = set(term_counts.keys()) | exact_syms
        bloom_mask = SymbolBloomFilter.build_mask(
            bloom_tokens,
            bits=self.bloom_bits,
            k=self.bloom_hashes,
        )

        with self._lock:
            existing = self._bricks.get(bid)
            preserved_salience = existing.salience if existing is not None else 1.0
            preserved_claims = set(existing.linked_claim_ids) if existing is not None else set()
            preserved_success = existing.success_hits if existing is not None else 0
            preserved_distractor = existing.distractor_hits if existing is not None else 0
            if existing is not None:
                self._remove_brick_stats_unlocked(existing)

            eff_salience = (
                self._clamp_salience(float(salience))
                if salience is not None
                else self._clamp_salience(preserved_salience)
            )
            merged_claims = preserved_claims | {str(c).strip() for c in linked_claim_ids if str(c or "").strip()}

            rec = BrickRecord(
                brick_id=bid,
                call_number=cn,
                file_paths=norm_files,
                symbols=frozenset(exact_syms),
                headers=norm_headers,
                term_counts=dict(term_counts),
                doc_len=doc_len,
                bloom_mask=bloom_mask,
                salience=eff_salience,
                methylated=False,
                methylated_reason=None,
                methylated_at=None,
                distractor_hits=preserved_distractor,
                success_hits=preserved_success,
                linked_claim_ids=merged_claims,
                content_sha=str(content_sha or ""),
                updated_at=time.time(),
            )
            self._bricks[bid] = rec
            for term in rec.term_counts.keys():
                self._df[term] += 1
            self._total_doc_len += rec.doc_len
            for fp in norm_files:
                self._file_to_bricks.setdefault(fp, set()).add(bid)

            for nbr in ast_neighbors:
                nb = str(nbr or "").strip()
                if nb and nb != bid:
                    self._ast_edges.setdefault(bid, {})[nb] = max(
                        self._ast_edges.get(bid, {}).get(nb, 0.0), 1.0
                    )
                    self._ast_edges.setdefault(nb, {})[bid] = max(
                        self._ast_edges.get(nb, {}).get(bid, 0.0), 1.0
                    )
            return rec

    def remove_brick(self, brick_id: str) -> bool:
        bid = str(brick_id or "").strip()
        with self._lock:
            old = self._bricks.pop(bid, None)
            if old is None:
                return False
            self._remove_brick_stats_unlocked(old)
            nbrs = self._ast_edges.pop(bid, {})
            for nb in nbrs:
                if nb in self._ast_edges:
                    self._ast_edges[nb].pop(bid, None)
            h_nbrs = self._hebbian_adj.pop(bid, set())
            for nb in h_nbrs:
                pair = (bid, nb) if bid < nb else (nb, bid)
                self._hebbian_edges.pop(pair, None)
                if nb in self._hebbian_adj:
                    self._hebbian_adj[nb].discard(bid)
            return True

    def get_brick(self, brick_id: str) -> Optional[BrickRecord]:
        with self._lock:
            return self._bricks.get(str(brick_id or "").strip())

    def bricks_by_shelf(self, shelf_prefix: str, *, include_stale: bool = False) -> list[BrickRecord]:
        prefix = str(shelf_prefix or "").strip().lower().rstrip("/")
        with self._lock:
            out: list[BrickRecord] = []
            for rec in self._bricks.values():
                if not include_stale and rec.methylated:
                    continue
                canon = rec.call_number.canonical
                if not prefix or canon == prefix or canon.startswith(prefix + "/"):
                    out.append(rec)
            out.sort(key=lambda r: (r.call_number.canonical, r.brick_id))
            return out

    # --- AST / Import Graph ---

    def add_ast_edge(
        self,
        src_brick_id: str,
        dst_brick_id: str,
        *,
        weight: float = 1.0,
        bidirectional: bool = True,
    ) -> None:
        src = str(src_brick_id or "").strip()
        dst = str(dst_brick_id or "").strip()
        if not src or not dst or src == dst:
            return
        w = max(0.0, float(weight))
        with self._lock:
            self._ast_edges.setdefault(src, {})[dst] = w
            if bidirectional:
                self._ast_edges.setdefault(dst, {})[src] = w

    def get_ast_neighbors(self, brick_id: str, *, max_hops: int = 2) -> dict[str, tuple[int, float]]:
        """BFS up to `max_hops` returning `{neighbor_id: (hop_dist, path_weight)}`."""
        root = str(brick_id or "").strip()
        hops_limit = max(1, min(int(max_hops), 4))
        with self._lock:
            visited: dict[str, tuple[int, float]] = {}
            q: deque[tuple[str, int, float]] = deque([(root, 0, 1.0)])
            while q:
                cur, dist, w_acc = q.popleft()
                if dist >= hops_limit:
                    continue
                for nb, ew in self._ast_edges.get(cur, {}).items():
                    if nb == root or ew <= 0.0:
                        continue
                    next_dist = dist + 1
                    next_w = w_acc * ew
                    prev = visited.get(nb)
                    if prev is None or next_dist < prev[0] or (next_dist == prev[0] and next_w > prev[1]):
                        visited[nb] = (next_dist, next_w)
                        if next_dist < hops_limit:
                            q.append((nb, next_dist, next_w))
            return visited

    # --- Hebbian Co-Activation & Epigenetic Salience ---

    def _clamp_salience(self, value: float) -> float:
        return max(self.salience_min, min(self.salience_max, float(value)))

    def boost_salience(self, brick_id: str, delta: float = 0.15) -> float:
        bid = str(brick_id or "").strip()
        with self._lock:
            rec = self._bricks.get(bid)
            if rec is None:
                raise KeyError(f"Unknown brick_id: {bid!r}")
            rec.salience = self._clamp_salience(rec.salience + float(delta))
            return rec.salience

    def decay_salience(
        self,
        factor: float = 0.95,
        *,
        brick_ids: Optional[Sequence[str]] = None,
    ) -> int:
        """Apply multiplicative epigenetic salience decay toward `salience_min`."""
        f = float(factor)
        if not (0.0 < f <= 1.0):
            raise ValueError(f"decay factor must be in (0, 1] (got {factor!r})")
        with self._lock:
            targets = (
                [self._bricks[b] for b in brick_ids if b in self._bricks]
                if brick_ids is not None
                else list(self._bricks.values())
            )
            for rec in targets:
                rec.salience = self._clamp_salience(rec.salience * f)
            return len(targets)

    def record_coactivation(
        self,
        brick_ids: Sequence[str],
        outcome_success: bool,
        *,
        weight_delta: Optional[float] = None,
    ) -> dict[str, Any]:
        """Update Hebbian co-activation edges and epigenetic salience from a routing outcome.

        - `outcome_success=True`: strengthens pairwise co-activation edges and
          boosts epigenetic salience of participating bricks.
        - `outcome_success=False`: demotes distractor bricks by weakening
          pairwise edges (potentially negative) and decaying salience.
        """
        unique_ids = list(dict.fromkeys(str(b).strip() for b in brick_ids if str(b or "").strip()))
        delta = (
            float(weight_delta)
            if weight_delta is not None
            else (0.25 if outcome_success else -0.30)
        )
        updated_edges: dict[str, float] = {}
        updated_salience: dict[str, float] = {}

        with self._lock:
            for bid in unique_ids:
                rec = self._bricks.get(bid)
                if rec is None:
                    continue
                if outcome_success:
                    rec.success_hits += 1
                    rec.salience = self._clamp_salience(rec.salience + 0.15)
                else:
                    rec.distractor_hits += 1
                    rec.salience = self._clamp_salience(rec.salience * 0.72)
                updated_salience[bid] = round(rec.salience, 4)

            for i in range(len(unique_ids)):
                for j in range(i + 1, len(unique_ids)):
                    a, b = unique_ids[i], unique_ids[j]
                    pair = (a, b) if a < b else (b, a)
                    cur = self._hebbian_edges.get(pair, 0.0)
                    nxt = max(-1.0, min(2.0, cur + delta))
                    self._hebbian_edges[pair] = nxt
                    self._hebbian_adj.setdefault(a, set()).add(b)
                    self._hebbian_adj.setdefault(b, set()).add(a)
                    updated_edges[f"{pair[0]}<->{pair[1]}"] = round(nxt, 4)

        return {
            "outcome_success": bool(outcome_success),
            "brick_ids": unique_ids,
            "updated_edges": updated_edges,
            "updated_salience": updated_salience,
        }

    def get_coactivation_weight(self, brick_a: str, brick_b: str) -> float:
        a = str(brick_a or "").strip()
        b = str(brick_b or "").strip()
        if not a or not b or a == b:
            return 0.0
        pair = (a, b) if a < b else (b, a)
        with self._lock:
            return float(self._hebbian_edges.get(pair, 0.0))

    # --- DNA Methylation & L3 Evidence Packet CoW Stale Invalidation ---

    def link_claim(
        self,
        claim_id: str,
        brick_ids: Sequence[str],
        *,
        file_paths: Sequence[str] = (),
        summary: str = "",
    ) -> EvidenceClaimRecord:
        """Link an L3 Evidence Packet claim to supporting bricks and/or files."""
        cid = str(claim_id or "").strip()
        if not cid:
            raise ValueError("claim_id must be non-empty")
        bids = tuple(dict.fromkeys(str(b).strip() for b in brick_ids if str(b or "").strip()))
        fps = tuple(dict.fromkeys(normalize_rel_path(fp) for fp in file_paths if str(fp or "").strip()))
        with self._lock:
            rec = EvidenceClaimRecord(
                claim_id=cid,
                brick_ids=bids,
                file_paths=fps,
                summary=str(summary or ""),
                stale=False,
                stale_reason=None,
                stale_at=None,
            )
            self._claims[cid] = rec
            for bid in bids:
                b = self._bricks.get(bid)
                if b is not None:
                    b.linked_claim_ids.add(cid)
                    if b.methylated:
                        rec.stale = True
                        rec.stale_reason = b.methylated_reason or "linked_brick_methylated"
                        rec.stale_at = b.methylated_at
            for fp in fps:
                self._file_to_claims.setdefault(fp, set()).add(cid)
            return rec

    def get_claim(self, claim_id: str) -> Optional[EvidenceClaimRecord]:
        with self._lock:
            return self._claims.get(str(claim_id or "").strip())

    def stale_claims(self) -> list[EvidenceClaimRecord]:
        with self._lock:
            return sorted(
                (c for c in self._claims.values() if c.stale),
                key=lambda c: c.claim_id,
            )

    def refresh_claim(self, claim_id: str) -> bool:
        """Clear stale flag on an L3 Evidence Packet claim after CoW refresh."""
        cid = str(claim_id or "").strip()
        with self._lock:
            claim = self._claims.get(cid)
            if claim is None:
                return False
            claim.stale = False
            claim.stale_reason = None
            claim.stale_at = None
            return True

    def mark_stale(
        self,
        file_path: str,
        *,
        reason: str = "file_modified",
    ) -> StaleInvalidationResult:
        """DNA Methylation CoW invalidation: methylate ONLY bricks touching `file_path`
        and flag ONLY linked L3 Evidence Packet claims as stale for targeted refresh."""
        norm_fp = normalize_rel_path(file_path)
        now = time.time()
        with self._lock:
            touched_ids = sorted(self._file_to_bricks.get(norm_fp, ()))
            stale_claim_set: set[str] = set()

            for bid in touched_ids:
                rec = self._bricks.get(bid)
                if rec is None:
                    continue
                rec.methylated = True
                rec.methylated_reason = reason
                rec.methylated_at = now
                for cid in rec.linked_claim_ids:
                    stale_claim_set.add(cid)

            # Also flag claims directly citing this file path
            for cid in self._file_to_claims.get(norm_fp, ()):
                stale_claim_set.add(cid)

            flagged_claims: list[str] = []
            for cid in sorted(stale_claim_set):
                claim = self._claims.get(cid)
                if claim is not None:
                    claim.stale = True
                    claim.stale_reason = f"{reason}:{norm_fp}"
                    claim.stale_at = now
                    flagged_claims.append(cid)

            unaffected = sum(1 for bid in self._bricks if bid not in touched_ids)
            return StaleInvalidationResult(
                file_path=norm_fp,
                invalidated_brick_ids=tuple(touched_ids),
                stale_claim_ids=tuple(flagged_claims),
                unaffected_brick_count=unaffected,
            )

    def demethylate(self, brick_id: str, *, new_rev: Optional[str] = None) -> bool:
        """Clear methylation mark on a refreshed brick and optionally advance its call-number rev."""
        bid = str(brick_id or "").strip()
        with self._lock:
            rec = self._bricks.get(bid)
            if rec is None:
                return False
            rec.methylated = False
            rec.methylated_reason = None
            rec.methylated_at = None
            rec.updated_at = time.time()
            if new_rev:
                cn = rec.call_number
                rec.call_number = CallNumber(
                    domain=cn.domain,
                    repo=cn.repo,
                    subsystem=cn.subsystem,
                    role=cn.role,
                    rev=_slugify(new_rev, cn.rev),
                )
            return True

    # --- IDF & Bloom Diagnostics ---

    def idf(self, term: str) -> float:
        low = str(term or "").strip().lower()
        with self._lock:
            n_docs = len(self._bricks)
            if n_docs == 0 or not low:
                return 0.0
            df = self._df.get(low, 0)
            if df <= 0:
                return 0.0
            return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def bloom_might_contain(self, brick_id: str, token: str) -> bool:
        bid = str(brick_id or "").strip()
        with self._lock:
            rec = self._bricks.get(bid)
            if rec is None:
                return False
            return SymbolBloomFilter.might_contain(
                rec.bloom_mask,
                token,
                bits=self.bloom_bits,
                k=self.bloom_hashes,
            )

    # --- Pre-Mount Pruning Funnel & Sensor #2 Confidence Gate ---

    def _pair_coupling_unlocked(self, a: str, b: str) -> float:
        """Return max structural/Hebbian coupling weight between two bricks (1-hop, 2-hop AST, or Hebbian)."""
        hebb = self._hebbian_edges.get((a, b) if a < b else (b, a), 0.0)
        ast_direct = max(
            self._ast_edges.get(a, {}).get(b, 0.0),
            self._ast_edges.get(b, {}).get(a, 0.0),
        )
        if ast_direct > 0.0:
            return max(hebb, ast_direct)
        # Check 2-hop AST connection
        nbrs_a = self._ast_edges.get(a, {})
        ast_2hop = 0.0
        for mid, w1 in nbrs_a.items():
            w2 = self._ast_edges.get(mid, {}).get(b, 0.0)
            if w2 > 0.0:
                ast_2hop = max(ast_2hop, 0.5 * w1 * w2)
        return max(hebb, ast_2hop)

    def route_with_confidence(
        self,
        query: str,
        *,
        max_k: Optional[int] = None,
        config_override: Optional[RouterConfidenceConfig] = None,
        include_stale: bool = False,
        shelf_prefix: Optional[str] = None,
        allow_cluster: bool = True,
    ) -> RouteDecision:
        """Run the sub-ms pre-mount pruning funnel and apply Sensor #2 Confidence Gate.

        Returns `action="abstain_trust_l3"` (0 bricks mounted) when confidence is
        below threshold (`min_top1_score`, `min_rare_hits`, or `min_margin_ratio`
        for unrelated candidates) to prevent distractor flips; returns
        `action="mount_k1"` or `"mount_cluster"` when routing signal is sharp.
        """
        t0 = time.perf_counter()
        cfg = config_override or self.confidence_config
        eff_max_k = max(1, int(max_k if max_k is not None else cfg.max_cluster_k))
        shelf_filter = str(shelf_prefix or "").strip().lower().rstrip("/")

        q_tokens, q_exact = tokenize_identifiers(query)
        q_unique_tokens = list(dict.fromkeys(q_tokens))

        with self._lock:
            total_bricks = len(self._bricks)
            if total_bricks == 0 or not q_unique_tokens:
                return RouteDecision(
                    action="abstain_trust_l3",
                    brick_ids=[],
                    top1_score=0.0,
                    top2_score=0.0,
                    margin_ratio=0.0,
                    rare_symbol_idf_hits=0,
                    confidence=0.0,
                    pruned_count=total_bricks,
                    evaluated_count=0,
                    total_bricks=total_bricks,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    abstain_reason="empty_query_or_index",
                    ranked=[],
                )

            avgdl = max(1.0, self._total_doc_len / float(total_bricks))
            # Precompute IDF for query terms once per call
            term_idf: dict[str, float] = {}
            for tok in q_unique_tokens:
                df = self._df.get(tok, 0)
                if df > 0:
                    term_idf[tok] = math.log(1.0 + (total_bricks - df + 0.5) / (df + 0.5))
                else:
                    term_idf[tok] = 0.0

            # Build selective Bloom probe masks: prefer selective exact symbols (df <= 50% N)
            # over ubiquitous snake/camel sub-tokens so O(1) negative rejection prunes aggressively
            # with zero false negatives on exact symbol hits.
            df_half = max(1, total_bricks // 2)
            exact_in_corpus = [tok for tok in q_unique_tokens if tok in q_exact and self._df.get(tok, 0) > 0]
            selective_exact = [tok for tok in exact_in_corpus if self._df.get(tok, 0) <= df_half]
            if selective_exact:
                bloom_probe_tokens = selective_exact
            elif exact_in_corpus:
                bloom_probe_tokens = exact_in_corpus
            else:
                in_corpus = [tok for tok in q_unique_tokens if self._df.get(tok, 0) > 0]
                selective_any = [tok for tok in in_corpus if self._df.get(tok, 0) <= df_half]
                if selective_any:
                    bloom_probe_tokens = selective_any
                elif in_corpus:
                    bloom_probe_tokens = in_corpus
                else:
                    bloom_probe_tokens = [tok for tok in q_unique_tokens if tok in q_exact] or q_unique_tokens

            q_token_masks = [
                SymbolBloomFilter.token_bitmask(tok, self.bloom_bits, self.bloom_hashes)
                for tok in bloom_probe_tokens
            ]

            # Stage 1: O(1)-per-brick Bloom bitmask negative rejection + shelf/methylation filter
            pruned_count = 0
            evaluated_count = 0
            lexical_scores: dict[str, float] = {}
            rare_hits_map: dict[str, int] = {}
            matched_syms_map: dict[str, tuple[str, ...]] = {}
            eligible_ids: set[str] = set()

            k1 = self.bm25_k1
            b_param = self.bm25_b
            sym_boost = self.exact_symbol_boost
            # On small multi-brick corpora (N=2..3), a singleton symbol (df=1) has max possible
            # BM25 IDF slightly below 1.0 (e.g. 0.693 at N=2, 0.981 at N=3). Cap the effective
            # rare floor at the corpus singleton IDF so unique symbols still register as rare,
            # while shared boilerplate symbols (df == N) never do.
            singleton_idf = math.log(1.0 + (total_bricks - 0.5) / 1.5) if total_bricks >= 2 else 0.0
            eff_rare_floor = (
                min(cfg.rare_symbol_idf_floor, singleton_idf - 1e-9)
                if total_bricks >= 2
                else cfg.rare_symbol_idf_floor
            )

            for bid, rec in self._bricks.items():
                if not include_stale and rec.methylated:
                    pruned_count += 1
                    continue
                if shelf_filter:
                    canon = rec.call_number.canonical
                    if canon != shelf_filter and not canon.startswith(shelf_filter + "/"):
                        pruned_count += 1
                        continue
                eligible_ids.add(bid)

                if not SymbolBloomFilter.any_might_contain(rec.bloom_mask, q_token_masks):
                    pruned_count += 1
                    continue

                # Stage 2: IDF-weighted exact symbol + BM25 lexical scoring
                evaluated_count += 1
                dl = max(1, rec.doc_len)
                denom_norm = k1 * (1.0 - b_param + b_param * (dl / avgdl))
                score = 0.0
                rare_hits = 0
                matched_syms: list[str] = []
                tc = rec.term_counts
                rec_syms = rec.symbols

                for tok in q_unique_tokens:
                    idf_val = term_idf[tok]
                    if idf_val <= 0.0:
                        continue
                    tf = tc.get(tok, 0)
                    if tf <= 0:
                        continue
                    bm25_part = idf_val * ((tf * (k1 + 1.0)) / (tf + denom_norm))
                    if tok in q_exact and tok in rec_syms:
                        bm25_part *= sym_boost
                        matched_syms.append(tok)
                        if idf_val >= eff_rare_floor:
                            rare_hits += 1
                    score += bm25_part

                if score > 0.0:
                    lexical_scores[bid] = score
                    rare_hits_map[bid] = rare_hits
                    matched_syms_map[bid] = tuple(matched_syms)

            if not lexical_scores:
                return RouteDecision(
                    action="abstain_trust_l3",
                    brick_ids=[],
                    top1_score=0.0,
                    top2_score=0.0,
                    margin_ratio=0.0,
                    rare_symbol_idf_hits=0,
                    confidence=0.0,
                    pruned_count=pruned_count,
                    evaluated_count=evaluated_count,
                    total_bricks=total_bricks,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    abstain_reason="no_candidates",
                    ranked=[],
                )

            # Stage 3: 2-hop AST/Import neighbor boost + Hebbian co-activation boost
            top_seeds = sorted(lexical_scores.items(), key=lambda kv: kv[1], reverse=True)[:8]
            ast_boosts: dict[str, float] = {}
            hebbian_boosts: dict[str, float] = {}
            hop_dist_map: dict[str, int] = {bid: 0 for bid in lexical_scores}

            for seed_id, seed_score in top_seeds:
                # 1-hop & 2-hop AST propagation
                hop1_map = self._ast_edges.get(seed_id)
                if hop1_map:
                    for nb1, w1 in hop1_map.items():
                        if nb1 == seed_id or nb1 not in eligible_ids or w1 <= 0.0:
                            continue
                        deg1 = max(1, len(self._ast_edges.get(nb1, {})))
                        b1 = self.hop1_ast_weight * seed_score * w1 / math.sqrt(deg1)
                        ast_boosts[nb1] = ast_boosts.get(nb1, 0.0) + b1
                        if nb1 not in hop_dist_map or hop_dist_map[nb1] > 1:
                            hop_dist_map[nb1] = 1

                        # 2-hop AST propagation
                        hop2_map = self._ast_edges.get(nb1)
                        if hop2_map:
                            for nb2, w2 in hop2_map.items():
                                if nb2 == seed_id or nb2 == nb1 or nb2 not in eligible_ids or w2 <= 0.0:
                                    continue
                                deg2 = max(1, len(self._ast_edges.get(nb2, {})))
                                b2 = self.hop2_ast_weight * seed_score * w1 * w2 / math.sqrt(deg2)
                                ast_boosts[nb2] = ast_boosts.get(nb2, 0.0) + b2
                                if nb2 not in hop_dist_map:
                                    hop_dist_map[nb2] = 2

                # Hebbian co-activation propagation (positive strengthens, negative suppresses)
                h_nbrs = self._hebbian_adj.get(seed_id)
                if h_nbrs:
                    for nb in h_nbrs:
                        if nb == seed_id or nb not in eligible_ids:
                            continue
                        pair = (seed_id, nb) if seed_id < nb else (nb, seed_id)
                        ew = self._hebbian_edges.get(pair, 0.0)
                        if ew == 0.0:
                            continue
                        hb = self.hebbian_boost_weight * seed_score * ew
                        hebbian_boosts[nb] = hebbian_boosts.get(nb, 0.0) + hb
                        if ew > 0.0 and nb not in hop_dist_map:
                            hop_dist_map[nb] = 1

            # Stage 4: Epigenetic Salience modulation & candidate ranking
            all_cand_ids = set(lexical_scores.keys()) | set(ast_boosts.keys()) | {
                bid for bid, hb in hebbian_boosts.items() if hb > 0.0
            }
            ranked: list[RankedBrick] = []
            for bid in all_cand_ids:
                rec = self._bricks[bid]
                lex = lexical_scores.get(bid, 0.0)
                ast_b = ast_boosts.get(bid, 0.0)
                heb_b = hebbian_boosts.get(bid, 0.0)
                raw_score = max(0.0, lex + ast_b + heb_b)
                final_score = raw_score * rec.salience
                if final_score <= 0.0:
                    continue
                ranked.append(
                    RankedBrick(
                        brick_id=bid,
                        call_number=rec.call_number.canonical,
                        score=final_score,
                        lexical_score=lex,
                        ast_boost=ast_b,
                        hebbian_boost=heb_b,
                        salience=rec.salience,
                        rare_symbol_hits=rare_hits_map.get(bid, 0),
                        matched_symbols=matched_syms_map.get(bid, ()),
                        hop_distance=hop_dist_map.get(bid, 0),
                    )
                )

            ranked.sort(key=lambda r: (-r.score, -r.rare_symbol_hits, -r.salience, r.brick_id))
            if not ranked:
                return RouteDecision(
                    action="abstain_trust_l3",
                    brick_ids=[],
                    top1_score=0.0,
                    top2_score=0.0,
                    margin_ratio=0.0,
                    rare_symbol_idf_hits=0,
                    confidence=0.0,
                    pruned_count=pruned_count,
                    evaluated_count=evaluated_count,
                    total_bricks=total_bricks,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    abstain_reason="no_candidates",
                    ranked=[],
                )

            top1 = ranked[0]
            top1_score = top1.score
            top2_score = ranked[1].score if len(ranked) > 1 else 0.0
            margin_ratio = top1_score / max(top2_score, cfg.eps)
            rare_hits_top1 = top1.rare_symbol_hits

            # Compute cohesive cluster partners coupled via AST or positive Hebbian edges
            coupled_partners: list[RankedBrick] = []
            if len(ranked) > 1:
                min_partner_score = top1_score * cfg.cluster_score_ratio
                for cand in ranked[1:]:
                    if cand.score < min_partner_score:
                        break
                    coupling = self._pair_coupling_unlocked(top1.brick_id, cand.brick_id)
                    if coupling >= cfg.min_cluster_edge_weight:
                        coupled_partners.append(cand)
            cluster_partners = coupled_partners[: max(0, eff_max_k - 1)] if (allow_cluster and eff_max_k > 1) else []

            # Stage 5: Sensor #2 Confidence & Distractor-Flip Gate
            action: str
            selected_ids: list[str]
            abstain_reason: Optional[str] = None

            if not cfg.enabled:
                if cluster_partners:
                    action = "mount_cluster"
                    selected_ids = [top1.brick_id] + [c.brick_id for c in cluster_partners]
                else:
                    action = "mount_k1"
                    selected_ids = [top1.brick_id]
            elif top1_score < cfg.min_top1_score:
                action = "abstain_trust_l3"
                selected_ids = []
                abstain_reason = "low_top1_score"
            elif rare_hits_top1 < cfg.min_rare_hits:
                action = "abstain_trust_l3"
                selected_ids = []
                abstain_reason = "insufficient_rare_symbol_hits"
            elif cluster_partners:
                cluster_set = {top1.brick_id} | {c.brick_id for c in cluster_partners}
                outside_score = next((c.score for c in ranked[1:] if c.brick_id not in cluster_set), 0.0)
                cluster_margin = top1_score / max(outside_score, cfg.eps)
                if cluster_margin >= cfg.min_margin_ratio:
                    action = "mount_cluster"
                    selected_ids = [top1.brick_id] + [c.brick_id for c in cluster_partners]
                else:
                    action = "abstain_trust_l3"
                    selected_ids = []
                    abstain_reason = "ambiguous_margin"
            elif coupled_partners and (not allow_cluster or eff_max_k == 1):
                # When capped to k=1 on a cohesive AST/Hebbian cluster, judge sharpness
                # against unrelated bricks rather than penalizing top1 for boosting its own partner.
                coupled_set = {top1.brick_id} | {c.brick_id for c in coupled_partners}
                outside_score = next((c.score for c in ranked[1:] if c.brick_id not in coupled_set), 0.0)
                if (top1_score / max(outside_score, cfg.eps)) >= cfg.min_margin_ratio:
                    action = "mount_k1"
                    selected_ids = [top1.brick_id]
                else:
                    action = "abstain_trust_l3"
                    selected_ids = []
                    abstain_reason = "ambiguous_margin"
            elif margin_ratio < cfg.min_margin_ratio:
                action = "abstain_trust_l3"
                selected_ids = []
                abstain_reason = "ambiguous_margin"
            else:
                action = "mount_k1"
                selected_ids = [top1.brick_id]

            # Calibrated bounded confidence in [0.0, 1.0]
            eff_margin = margin_ratio
            if action == "mount_cluster":
                cluster_set = set(selected_ids)
                outside_score = next((c.score for c in ranked[1:] if c.brick_id not in cluster_set), 0.0)
                eff_margin = top1_score / max(outside_score, cfg.eps)
            score_factor = min(1.0, top1_score / max(cfg.min_top1_score * 2.0, 1e-6))
            margin_factor = min(1.0, math.log1p(max(0.0, eff_margin - 1.0)) / math.log1p(max(0.5, cfg.min_margin_ratio)))
            rare_factor = 1.0 if cfg.min_rare_hits <= 0 else min(1.0, rare_hits_top1 / float(cfg.min_rare_hits))
            confidence = max(0.0, min(1.0, 0.45 * margin_factor + 0.35 * score_factor + 0.20 * rare_factor))
            if action == "abstain_trust_l3":
                confidence = min(confidence, 0.49)

            latency_ms = (time.perf_counter() - t0) * 1000.0
            return RouteDecision(
                action=action,
                brick_ids=selected_ids,
                top1_score=top1_score,
                top2_score=top2_score,
                margin_ratio=margin_ratio,
                rare_symbol_idf_hits=rare_hits_top1,
                confidence=confidence,
                pruned_count=pruned_count,
                evaluated_count=evaluated_count,
                total_bricks=total_bricks,
                latency_ms=latency_ms,
                abstain_reason=abstain_reason,
                ranked=ranked[: max(eff_max_k * 2, 10)],
            )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            n_total = len(self._bricks)
            n_stale = sum(1 for r in self._bricks.values() if r.methylated)
            n_claims = len(self._claims)
            n_stale_claims = sum(1 for c in self._claims.values() if c.stale)
            return {
                "total_bricks": n_total,
                "active_bricks": n_total - n_stale,
                "methylated_bricks": n_stale,
                "indexed_terms": len(self._df),
                "ast_edge_sources": len(self._ast_edges),
                "hebbian_edges": len(self._hebbian_edges),
                "linked_claims": n_claims,
                "stale_claims": n_stale_claims,
                "bloom_bits": self.bloom_bits,
                "bloom_hashes": self.bloom_hashes,
                "confidence_config": {
                    "enabled": self.confidence_config.enabled,
                    "min_margin_ratio": self.confidence_config.min_margin_ratio,
                    "min_top1_score": self.confidence_config.min_top1_score,
                    "min_rare_hits": self.confidence_config.min_rare_hits,
                    "rare_symbol_idf_floor": self.confidence_config.rare_symbol_idf_floor,
                    "max_cluster_k": self.confidence_config.max_cluster_k,
                },
            }


__all__ = [
    "BrickRecord",
    "CallNumber",
    "DEFAULT_BLOOM_BITS",
    "DEFAULT_BLOOM_HASHES",
    "DEFAULT_CLUSTER_SCORE_RATIO",
    "DEFAULT_CONFIDENCE_EPS",
    "DEFAULT_MAX_CLUSTER_K",
    "DEFAULT_MIN_CLUSTER_EDGE_WEIGHT",
    "DEFAULT_MIN_MARGIN_RATIO",
    "DEFAULT_MIN_RARE_HITS",
    "DEFAULT_MIN_TOP1_SCORE",
    "DEFAULT_RARE_SYMBOL_IDF_FLOOR",
    "EvidenceClaimRecord",
    "HippocampalIndex",
    "RankedBrick",
    "RouteDecision",
    "RouterConfidenceConfig",
    "StaleInvalidationResult",
    "SymbolBloomFilter",
    "VALID_ROUTE_ACTIONS",
    "assign_call_number",
    "normalize_rel_path",
    "tokenize_identifiers",
]
