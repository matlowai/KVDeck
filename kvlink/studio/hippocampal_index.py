"""L1 Hippocampal + L1.5 SIGReg Dual-Channel Confidence-Gated Brick Router.

Provides deterministic Library of Congress brick call numbers, a sub-millisecond
pre-mount pruning funnel (O(1) Bloom bitmask negative rejection -> IDF-weighted
exact symbol + BM25 lexical scoring -> 2-hop AST/import neighbor boost ->
Hebbian co-activation strengthening/demotion), epigenetic salience & DNA
methylation CoW invalidation (touching only affected bricks + linked L3 Evidence
Packet claims), deterministic `canonical_ast_hash` cosmetic-vs-semantic CoW
gating, and a Dual-Channel Confidence Gate (`L1 Symbol-IDF + L1.5 SIGReg`) that
preserves 100% code distractor protection while resolving the natural-language
prose abstention blind spot via compact 128-d FP16 (256 B/brick) isotropic
embeddings and a pure-NumPy `<1 ms` CPU `SIGRegProjector` (zero torch import
at module load time).

Thread-safe (`RLock`), zero GPU/network overhead.
"""
from __future__ import annotations

import ast
from bisect import bisect_left
from collections import Counter, deque
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import math
import operator
from pathlib import Path
import re
import struct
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

# L1.5 SIGReg Dual-Channel Router Defaults (calibrated from RESULTS_SIGREG_VOE.md)
DEFAULT_SIGREG_IN_DIM: int = 768
DEFAULT_SIGREG_HIDDEN_DIM: int = 512
DEFAULT_SIGREG_DIM: int = 128
DEFAULT_SIGREG_LATE_NOPE_LAYERS: tuple[int, ...] = (19, 24, 29)
DEFAULT_SIGREG_FALLBACK_ENABLED: bool = True
DEFAULT_SIGREG_MARGIN_THRESHOLD: float = 0.047
DEFAULT_SIGREG_CHUNK_AGG: str = "top2"
DEFAULT_DUAL_IDF_MARGIN_THRESHOLD: float = 1.25
DEFAULT_DUAL_IDF_MIN_RARE_HITS: int = 2
DEFAULT_DPP_GATED_LAM_MIN_THRESHOLD: float = 0.12
DEFAULT_HIVE_LOW_COHERENCE_THRESHOLD: float = 0.22

# SHY (Tononi & Cirelli 2014) Homeostatic Sleep Downscaling Defaults (STC-SHY-30R)
DEFAULT_SHY_TARGET_MEAN_SALIENCE: float = 1.0
DEFAULT_SHY_DECAY_RATE: float = 0.90
DEFAULT_SHY_EDGE_PRUNE_THRESHOLD: float = 0.05

# B10 Grounded-Surprise Firewall & REALM-Style Post-Retrieval Reconsolidation Defaults
VALID_SURPRISE_KINDS: tuple[str, ...] = (
    "pytest_flip",
    "crosscheck_reject",
    "semantic_ast_break",
    "obstruction_pivot_scar",
    "do_not_revert",
    "verified_edit",
)
DEFAULT_RECONSOLIDATION_BOOST: float = 0.20
DEFAULT_RECONSOLIDATION_CEILING_RATIO: float = 0.85

# Track A Zero-Decode System-1 Triage (`System1DecisionHead` / `decide_batch()`)
VALID_MATRYOSHKA_DIMS: tuple[int, ...] = (128, 256, 512, 768)
DEFAULT_HIPPO_MATRYOSHKA_DIM: int = 256
DEFAULT_SYSTEM1_MARGIN_FLOOR: float = DEFAULT_SIGREG_MARGIN_THRESHOLD
MIN_CLOSED_SET_OPTIONS: int = 2
MAX_CLOSED_SET_OPTIONS: int = 26
VALID_SYSTEM1_MODES: tuple[str, ...] = ("binary", "choice", "rank")
# Table 56 HippocampalIndex-4M v3 Scattered Micro-Brick Rescue defaults
DEFAULT_MARGIN_MODE: str = "top_m_vs_median"
VALID_MARGIN_MODES: tuple[str, ...] = ("top_m_vs_median", "top1_vs_top2")
DEFAULT_SCATTERED_TOP_M: int = 8
DEFAULT_SCATTERED_MICRO_BRICK_TOKENS: int = 2048
DEFAULT_SCATTERED_MARGIN_FLOOR: float = 0.010

VALID_SIGREG_CHUNK_AGGS: tuple[str, ...] = ("top2", "max", "mean")
VALID_ROUTE_CHANNELS: tuple[str, ...] = ("idf", "sigreg", "abstain")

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


# ---------------------------------------------------------------------------
# B10 Verbatim Temporal-Anchor Extraction & Salience Gini Telemetry
# ---------------------------------------------------------------------------

_ISO_DATETIME_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
)
_FILE_EXT_PATTERN = (
    r"py|pyi|rs|c|cc|cpp|h|hpp|cu|js|mjs|cjs|ts|tsx|jsx|go|java|rb|sh|"
    r"md|markdown|rst|txt|adoc|json|jsonl|toml|yaml|yml|ini|cfg|env|"
    r"kvb|kvcore|npz|pt|sql|csv|html|css|xml|log"
)
_FILE_PATH_EXT_RE = re.compile(
    rf"(?<![A-Za-z0-9_./:-])(?:/?[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.(?:{_FILE_EXT_PATTERN})"
    r"(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?)?)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_ABS_UNIX_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:])(?:/[A-Za-z_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_.-]+)+)"
    r"(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?)?(?![A-Za-z0-9_])"
)
_GIT_SHA_FULL_RE = re.compile(r"\b[0-9a-fA-F]{40}\b")
_GIT_SHA_CTX_RE = re.compile(
    r"(?:(?<=\bcommit\s)|(?<=\bsha=)|(?<=\bsha:)|(?<=\brev=)|(?<=@))[0-9a-fA-F]{7,40}\b",
    re.IGNORECASE,
)
_GIT_SHA_MIXED_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(?=[0-9a-f]{7,40}(?![A-Za-z0-9_]))(?=[0-9a-f]*[0-9])(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}(?![A-Za-z0-9_])"
)
_COMPARATOR_CONST_RE = re.compile(
    r"(?:>=|<=|==|!=|>|<)\s*-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?(?:\s*(?:%|k|K|M|G|ms|GiB|GB|MB|KB|°C)\b|%)?"
)
_KV_CONST_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]*\s*=\s*-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?(?:%|(?:k|K|M|G|ms|GiB|GB|MB|KB|°C)\b)?"
)
_PORT_CONST_RE = re.compile(
    r"(?:\bport\s*[=:]?\s*\d{2,5}\b|(?:localhost|\d{1,3}(?:\.\d{1,3}){3}):\d{2,5}\b|(?<!\d):\d{2,5}\b)",
    re.IGNORECASE,
)
_VERSION_CONST_RE = re.compile(
    r"\b(?:v\d+(?:\.\d+){0,3}(?:[-+][A-Za-z0-9.-]+)?|\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.-]+)?)\b"
)
_NUMERIC_CONST_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:\d+(?:\.\d+)?%|\d+(?:\.\d+)?[eE][+-]?\d+|\d+(?:,\d{3})+(?:\.\d+)?|"
    r"\d+(?:\.\d+)?(?:k|K|M|G|ms|GiB|GB|MB|KB|°C)\b|\d+\.\d+|\d{4,})(?![A-Za-z0-9_])"
)

_TEMPORAL_ANCHOR_PATTERNS: tuple[re.Pattern[str], ...] = (
    _ISO_DATETIME_RE,
    _FILE_PATH_EXT_RE,
    _ABS_UNIX_PATH_RE,
    _GIT_SHA_FULL_RE,
    _GIT_SHA_CTX_RE,
    _GIT_SHA_MIXED_RE,
    _COMPARATOR_CONST_RE,
    _KV_CONST_RE,
    _PORT_CONST_RE,
    _VERSION_CONST_RE,
    _NUMERIC_CONST_RE,
)


def extract_temporal_anchors(text: str | Sequence[str]) -> list[str]:
    """Extract verbatim temporal & factual anchors to protect against SHY/gist decay (`SWC-Temporal`).

    Deterministically extracts (in first-seen verbatim order, deduplicated, zero overlap fragmentation):
      1. ISO dates & ISO-8601 timestamps (`2026-12-17`, `2026-12-17T14:50:34Z`),
      2. File paths & line ranges (`kvlink/studio/memory_core.py#L462-L580`, `auth/session.py:42`),
      3. Git commit SHAs (`7-40` hex), and
      4. Numeric version / port / threshold constants (`v1.2.3`, `:8188`, `>= 65536`, `max_tokens=262144`, `0.047`).
    """
    if isinstance(text, str):
        segments: Sequence[str] = (text,)
    else:
        segments = tuple(str(seg) for seg in text if seg is not None and str(seg).strip())

    out: list[str] = []
    seen: set[str] = set()
    for seg in segments:
        if not seg:
            continue
        starts: list[int] = []  # of what is taken already, in order and without overlap; `ends` belongs to it
        ends: list[int] = []
        hits: list[tuple[int, int, str]] = []
        for pat in _TEMPORAL_ANCHOR_PATTERNS:
            for match in pat.finditer(seg):
                s, e = match.span()
                if s >= e:
                    continue
                at = bisect_left(starts, e)  # the last one that starts before the end of this one is the only one it can touch
                if at and ends[at - 1] > s:
                    continue
                tok = match.group(0).strip()
                if not tok:
                    continue
                starts.insert(at, s)
                ends.insert(at, e)
                hits.append((s, e, tok))
        hits.sort(key=lambda item: (item[0], item[1]))
        for _, _, tok in hits:
            if tok not in seen:
                seen.add(tok)
                out.append(tok)
    return out


def compute_salience_gini(values: Sequence[float]) -> float:
    """Compute exact Gini coefficient in `[0.0, 1.0)` over non-negative salience values."""
    clean = sorted(max(0.0, float(v)) for v in values if math.isfinite(float(v)))
    n = len(clean)
    if n <= 1:
        return 0.0
    total = sum(clean)
    if total <= 1e-12:
        return 0.0
    weighted = sum((2 * (idx + 1) - n - 1) * val for idx, val in enumerate(clean))
    return round(max(0.0, min(1.0, weighted / (float(n) * total))), 6)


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
# Optional NumPy Helper, Compact FP16 Storage & Pure-NumPy SIGReg Projector
# ---------------------------------------------------------------------------

_NP_CACHE: Any = None
_NP_CHECKED: bool = False
_PY_DOT: Any = getattr(math, "sumprod", None)


def _py_dot(a: Sequence[float], b: Sequence[float]) -> float:
    if _PY_DOT is not None:
        return float(_PY_DOT(a, b))
    return float(sum(map(operator.mul, a, b)))


def select_bricks_dpp(
    query_scores: Sequence[float] | Any,
    brick_vecs: Sequence[Sequence[float]] | Any,
    k: int,
    *,
    eps: float = 1e-10,
) -> list[int]:
    """Probe 5.5b: `<0.06 ms` pure-NumPy Cholesky-DPP selection in 128-d SIGReg space (`L_ij = q_i q_j (k_i . k_j)`).

    Uses fast greedy MAP DPP inference with incremental Cholesky updates (Chen et al. 2018) to
    quench collinear-mount thinking spirals while preserving top-relevance recall (zero torch!).
    Returns ordered list of up to `k` selected indices into `query_scores` / `brick_vecs`.
    """
    eff_k = max(0, int(k))
    if eff_k == 0:
        return []

    np = _get_numpy()
    if np is not None:
        q_raw = np.asarray(query_scores, dtype=np.float64).reshape(-1)
        vecs = np.asarray(brick_vecs, dtype=np.float64)
        n = int(q_raw.shape[0])
        if n == 0 or vecs.ndim != 2 or vecs.shape[0] != n:
            return []
        eff_k = min(eff_k, n)
        # Ensure non-negative quality weights q_i >= 0 (preserve order if all <= 0)
        q = np.maximum(q_raw, 0.0) if float(np.max(q_raw)) > 0.0 else np.exp(q_raw - float(np.max(q_raw)))
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        k_hat = np.divide(vecs, np.maximum(norms, 1e-12))
        v_mat = k_hat * q[:, None]  # L = v_mat @ v_mat.T, diag(L) = ||v_i||^2 = q_i^2
        di2 = np.sum(v_mat * v_mat, axis=1)
        cis = np.zeros((eff_k, n), dtype=np.float64)
        selected: list[int] = []
        picked = np.zeros(n, dtype=bool)
        for step in range(eff_k):
            j = int(np.argmax(di2))
            best_d2 = float(di2[j])
            if picked[j] or best_d2 <= eps:
                break
            selected.append(j)
            picked[j] = True
            if step + 1 >= eff_k:
                break
            e_vec = v_mat @ v_mat[j]
            if step > 0:
                e_vec = e_vec - cis[:step, j] @ cis[:step]
            c_row = e_vec / math.sqrt(best_d2)
            cis[step] = c_row
            di2 = np.maximum(0.0, di2 - c_row * c_row)
            di2[picked] = -1.0
        return selected

    # Pure-stdlib fallback when NumPy is absent
    q_list = [float(x) for x in query_scores]
    n = len(q_list)
    if n == 0 or len(brick_vecs) != n:
        return []
    eff_k = min(eff_k, n)
    max_q = max(q_list)
    q = [max(0.0, x) for x in q_list] if max_q > 0.0 else [math.exp(x - max_q) for x in q_list]
    v_rows: list[list[float]] = []
    for qi, row in zip(q, brick_vecs):
        r = [float(v) for v in row]
        nr = math.sqrt(sum(v * v for v in r)) or 1e-12
        scale = qi / nr
        v_rows.append([v * scale for v in r])
    di2 = [sum(v * v for v in vr) for vr in v_rows]
    cis: list[list[float]] = []
    selected_py: list[int] = []
    picked_py: set[int] = set()
    for step in range(eff_k):
        j = max(range(n), key=lambda idx: di2[idx])
        best_d2 = di2[j]
        if j in picked_py or best_d2 <= eps:
            break
        selected_py.append(j)
        picked_py.add(j)
        if step + 1 >= eff_k:
            break
        vj = v_rows[j]
        inv_d = 1.0 / math.sqrt(best_d2)
        c_row: list[float] = []
        for i in range(n):
            dot_ij = sum(a * b for a, b in zip(v_rows[i], vj))
            for s in range(step):
                dot_ij -= cis[s][j] * cis[s][i]
            ci = dot_ij * inv_d
            c_row.append(ci)
            di2[i] = -1.0 if i in picked_py else max(0.0, di2[i] - ci * ci)
        cis.append(c_row)
    return selected_py


def _min_eigval_symmetric_py(mat: list[list[float]], max_sweeps: int = 30) -> float:
    """Pure-stdlib cyclic Jacobi eigensolver returning minimum eigenvalue of small symmetric matrix."""
    m = len(mat)
    if m == 0:
        return 1.0
    if m == 1:
        return max(0.0, float(mat[0][0]))
    a = [[0.5 * (float(mat[i][j]) + float(mat[j][i])) for j in range(m)] for i in range(m)]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(m):
            for q in range(p + 1, m):
                apq = a[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) <= 1e-13:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(m):
                    if r != p and r != q:
                        arp = a[r][p]
                        arq = a[r][q]
                        a[r][p] = a[p][r] = c * arp - s * arq
                        a[r][q] = a[q][r] = s * arp + c * arq
        if max_off <= 1e-12:
            break
    return max(0.0, min(a[i][i] for i in range(m)))


def _gram_min_eigenvalue(unit_rows: Any, idxs: Sequence[int], np_mod: Any) -> float:
    """Compute minimum eigenvalue λ_min of the unit-cosine Gram matrix G_Y = U_Y @ U_Y.T."""
    k_sel = len(idxs)
    if k_sel <= 1:
        return 1.0
    if np_mod is not None:
        sub = unit_rows[list(idxs)]
        gram = sub @ sub.T
        gram = 0.5 * (gram + gram.T)
        ev = np_mod.linalg.eigvalsh(gram)
        return float(max(0.0, float(ev[0])))
    sub_py = [unit_rows[i] for i in idxs]
    gram_py = [
        [_py_dot(sub_py[r], sub_py[c]) for c in range(k_sel)]
        for r in range(k_sel)
    ]
    return _min_eigval_symmetric_py(gram_py)


def select_bricks_dpp_gated(
    sigreg_vecs: Sequence[Sequence[float]] | Any,
    query_vec: Sequence[float] | Any,
    K: int,
    *,
    lam_min_threshold: float = DEFAULT_DPP_GATED_LAM_MIN_THRESHOLD,
    beta: float = 1.0,
    eps: float = 1e-10,
) -> tuple[list[int], bool, float, float]:
    """Phase 5.5b-v2: Collinearity-gated Cholesky-DPP selection in 128-d SIGReg space.

    Empirical ruling (`RESULTS_PHASE55_V2.md`):
      - Ungated softer `beta in {0.3, 0.5}` KILLED at `-12.5pp` accuracy (`19/32` vs `23/32`).
      - Collinearity-gated `lam_min < 0.12` with `beta = 1.0` preserves `12/12` Easy & `22/32`
        overall while cutting thinking tokens `-57.2%` across `15/16` docs (`-19.0%` overall).

    Fires Cholesky-DPP (`q_i = exp(cos_i / beta)`) STRICTLY when greedy top-K Gram
    `greedy_lam_min < lam_min_threshold`; keeps exact greedy top-K untouched on
    well-conditioned documents (`triggered_dpp=False`).

    Returns `(selected_indices, triggered_dpp, greedy_lam_min, final_lam_min)`.
    """
    eff_k = max(0, int(K))
    eff_beta = float(beta)
    if not math.isfinite(eff_beta) or eff_beta <= 0.0:
        raise ValueError(f"beta must be finite and positive (got {beta!r})")
    eff_thresh = float(lam_min_threshold)

    if eff_k == 0:
        return [], False, 1.0, 1.0

    np_mod = _get_numpy()
    if np_mod is not None:
        raw = np_mod.asarray(sigreg_vecs, dtype=np_mod.float64)
        if raw.ndim == 3:
            raw = raw.mean(axis=1)
        if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] == 0:
            return [], False, 1.0, 1.0
        q_raw = np_mod.asarray(query_vec, dtype=np_mod.float64).reshape(-1)
        if q_raw.shape[0] != raw.shape[1]:
            raise ValueError(
                f"query_vec dim {q_raw.shape[0]} does not match sigreg_vecs dim {raw.shape[1]}"
            )
        n = int(raw.shape[0])
        eff_k = min(eff_k, n)
        norms = np_mod.maximum(np_mod.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        k_hat = raw / norms
        q_norm = max(float(np_mod.linalg.norm(q_raw)), 1e-12)
        q_hat = q_raw / q_norm
        cos_scores = k_hat @ q_hat

        greedy_order = sorted(range(n), key=lambda i: (-float(cos_scores[i]), i))
        greedy_idxs = greedy_order[:eff_k]
        greedy_lam_min = _gram_min_eigenvalue(k_hat, greedy_idxs, np_mod)

        if eff_k <= 1 or greedy_lam_min >= eff_thresh:
            return greedy_idxs, False, round(greedy_lam_min, 8), round(greedy_lam_min, 8)

        max_cos = float(np_mod.max(cos_scores))
        q_weights = np_mod.exp((cos_scores - max_cos) / eff_beta)
        dpp_idxs = select_bricks_dpp(q_weights, k_hat, eff_k, eps=eps)
        if len(dpp_idxs) < eff_k:
            seen = set(dpp_idxs)
            for idx in greedy_order:
                if idx not in seen:
                    dpp_idxs.append(idx)
                    seen.add(idx)
                    if len(dpp_idxs) >= eff_k:
                        break
        final_lam_min = _gram_min_eigenvalue(k_hat, dpp_idxs, np_mod)
        return dpp_idxs, True, round(greedy_lam_min, 8), round(final_lam_min, 8)

    # Pure-stdlib fallback when NumPy is absent
    chunks_3d = _to_3d_chunks(sigreg_vecs, None)
    n = len(chunks_3d)
    if n == 0 or not chunks_3d[0] or not chunks_3d[0][0]:
        return [], False, 1.0, 1.0
    d_dim = len(chunks_3d[0][0])
    q_list = [float(v) for v in query_vec]
    if len(q_list) != d_dim:
        raise ValueError(f"query_vec dim {len(q_list)} does not match sigreg_vecs dim {d_dim}")
    eff_k = min(eff_k, n)
    q_norm = max(math.sqrt(sum(v * v for v in q_list)), 1e-12)
    q_hat_py = [v / q_norm for v in q_list]

    k_hat_py: list[list[float]] = []
    for br in chunks_3d:
        c_n = len(br)
        mean_v = [sum(br[c][d] for c in range(c_n)) / float(c_n) for d in range(d_dim)]
        nr = max(math.sqrt(sum(v * v for v in mean_v)), 1e-12)
        k_hat_py.append([v / nr for v in mean_v])

    cos_py = [_py_dot(row, q_hat_py) for row in k_hat_py]
    greedy_order = sorted(range(n), key=lambda i: (-cos_py[i], i))
    greedy_idxs = greedy_order[:eff_k]
    greedy_lam_min = _gram_min_eigenvalue(k_hat_py, greedy_idxs, None)

    if eff_k <= 1 or greedy_lam_min >= eff_thresh:
        return greedy_idxs, False, round(greedy_lam_min, 8), round(greedy_lam_min, 8)

    max_cos = max(cos_py)
    q_weights_py = [math.exp((c - max_cos) / eff_beta) for c in cos_py]
    dpp_idxs = select_bricks_dpp(q_weights_py, k_hat_py, eff_k, eps=eps)
    if len(dpp_idxs) < eff_k:
        seen = set(dpp_idxs)
        for idx in greedy_order:
            if idx not in seen:
                dpp_idxs.append(idx)
                seen.add(idx)
                if len(dpp_idxs) >= eff_k:
                    break
    final_lam_min = _gram_min_eigenvalue(k_hat_py, dpp_idxs, None)
    return dpp_idxs, True, round(greedy_lam_min, 8), round(final_lam_min, 8)


@dataclass(frozen=True)
class HiveScoutWidthRecommendation:
    """Adaptive-K Cross-Document GDN Entanglement Guard recommendation."""

    recommended_k: int
    compose_mode: str
    mean_coherence: float
    min_coherence: float
    max_coherence: float
    low_coherence_threshold: float
    stepped_down: bool
    doc_aligned: bool
    n_bricks: int
    dim: int
    regime: str
    reason: str

    @property
    def k(self) -> int:
        return self.recommended_k

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommended_k": self.recommended_k,
            "k": self.recommended_k,
            "compose_mode": self.compose_mode,
            "mean_coherence": round(self.mean_coherence, 6),
            "min_coherence": round(self.min_coherence, 6),
            "max_coherence": round(self.max_coherence, 6),
            "low_coherence_threshold": round(self.low_coherence_threshold, 6),
            "stepped_down": self.stepped_down,
            "doc_aligned": self.doc_aligned,
            "n_bricks": self.n_bricks,
            "dim": self.dim,
            "regime": self.regime,
            "reason": self.reason,
        }


def recommend_hive_scout_width(
    brick_embeddings: Any,
    *,
    default_k: int = 8,
    low_coherence_threshold: float = DEFAULT_HIVE_LOW_COHERENCE_THRESHOLD,
    fallback_k: int = 4,
) -> HiveScoutWidthRecommendation:
    """Adaptive-K Cross-Document GDN Entanglement Guard in 128-d SIGReg / IDX_K space.

    Measures mean pairwise inter-brick cosine coherence across candidate bricks:
      - High coherence (`>= low_coherence_threshold`, e.g. coherent codebase / table / LICL):
        recommends `K=default_k` (`8`) with `jepa_gdn_ortho_sym_norm`
        (40/40 x 2 = 80-trial Census: `75.00% +/- 3.54%`, `-48.2%` scouts).
      - Low coherence (`< low_coherence_threshold`, disjoint Multi-Doc QA, fixing the
        `nchive_15_mdqa` `2/2 -> 0/2` entanglement outlier):
        steps down to `K=4` with `decay_blend` (`doc_aligned=True`).
    """
    eff_default_k = max(1, int(default_k))
    eff_fallback_k = max(1, min(int(fallback_k), eff_default_k))
    eff_thresh = float(low_coherence_threshold)
    default_compose = (
        "jepa_gdn_ortho_sym_norm"
        if eff_default_k >= 8
        else ("decay_blend" if eff_default_k >= 3 else "naive_last")
    )

    np_mod = _get_numpy()
    if np_mod is not None:
        arr = np_mod.asarray(brick_embeddings, dtype=np_mod.float64)
        if arr.ndim == 3:
            arr = arr.mean(axis=1)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] == 0:
            n_b = int(arr.shape[0]) if arr.ndim >= 1 else 0
            d_b = int(arr.shape[-1]) if arr.ndim >= 2 else 0
            return HiveScoutWidthRecommendation(
                recommended_k=eff_default_k,
                compose_mode=default_compose,
                mean_coherence=1.0 if n_b == 1 else 0.0,
                min_coherence=1.0 if n_b == 1 else 0.0,
                max_coherence=1.0 if n_b == 1 else 0.0,
                low_coherence_threshold=eff_thresh,
                stepped_down=False,
                doc_aligned=False,
                n_bricks=n_b,
                dim=d_b,
                regime="default_insufficient_bricks",
                reason="insufficient_bricks_default",
            )
        n_b, d_b = int(arr.shape[0]), int(arr.shape[1])
        norms = np_mod.maximum(np_mod.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
        unit = arr / norms
        gram = unit @ unit.T
        off = gram[~np_mod.eye(n_b, dtype=bool)]
        mean_coh = float(off.mean())
        min_coh = float(off.min())
        max_coh = float(off.max())
    else:
        chunks_3d = _to_3d_chunks(brick_embeddings, None)
        n_b = len(chunks_3d)
        d_b = len(chunks_3d[0][0]) if (n_b and chunks_3d[0] and chunks_3d[0][0]) else 0
        if n_b < 2 or d_b == 0:
            return HiveScoutWidthRecommendation(
                recommended_k=eff_default_k,
                compose_mode=default_compose,
                mean_coherence=1.0 if n_b == 1 else 0.0,
                min_coherence=1.0 if n_b == 1 else 0.0,
                max_coherence=1.0 if n_b == 1 else 0.0,
                low_coherence_threshold=eff_thresh,
                stepped_down=False,
                doc_aligned=False,
                n_bricks=n_b,
                dim=d_b,
                regime="default_insufficient_bricks",
                reason="insufficient_bricks_default",
            )
        units: list[list[float]] = []
        for br in chunks_3d:
            c_n = len(br)
            mv = [sum(br[c][d] for c in range(c_n)) / float(c_n) for d in range(d_b)]
            nr = max(math.sqrt(sum(v * v for v in mv)), 1e-12)
            units.append([v / nr for v in mv])
        off_vals: list[float] = []
        for i in range(n_b):
            for j in range(i + 1, n_b):
                off_vals.append(_py_dot(units[i], units[j]))
        mean_coh = sum(off_vals) / float(len(off_vals))
        min_coh = min(off_vals)
        max_coh = max(off_vals)

    if mean_coh < eff_thresh:
        fallback_compose = "decay_blend" if eff_fallback_k >= 3 else "naive_last"
        return HiveScoutWidthRecommendation(
            recommended_k=eff_fallback_k,
            compose_mode=fallback_compose,
            mean_coherence=round(mean_coh, 6),
            min_coherence=round(min_coh, 6),
            max_coherence=round(max_coh, 6),
            low_coherence_threshold=eff_thresh,
            stepped_down=True,
            doc_aligned=True,
            n_bricks=n_b,
            dim=d_b,
            regime="low_coherence_disjoint_mdqa",
            reason="cross_document_gdn_entanglement_guard",
        )

    return HiveScoutWidthRecommendation(
        recommended_k=eff_default_k,
        compose_mode=default_compose,
        mean_coherence=round(mean_coh, 6),
        min_coherence=round(min_coh, 6),
        max_coherence=round(max_coh, 6),
        low_coherence_threshold=eff_thresh,
        stepped_down=False,
        doc_aligned=False,
        n_bricks=n_b,
        dim=d_b,
        regime="high_coherence_superscout",
        reason="coherent_superscout_k8",
    )


def _sv_metrics_fast(mat: Any, np_mod: Any, eps: float = 1e-12) -> dict[str, float]:
    """Compute singular-value spectral entropy, erank, normalized erank, and top-1 energy."""
    if np_mod is not None:
        arr = np_mod.asarray(mat, dtype=np_mod.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            return {"erank": 1.0, "erank_norm": 1.0, "top1_energy": 1.0, "spec_ent": 0.0}
        # Compute eigenvalues of the smaller Gram matrix (M x M where M = min(N, D)) for <0.05 ms CPU speed!
        n_rows, n_cols = arr.shape
        gram = (arr @ arr.T) if n_rows <= n_cols else (arr.T @ arr)
        gram = 0.5 * (gram + gram.T)
        evals = np_mod.maximum(np_mod.linalg.eigvalsh(gram), 0.0)[::-1]
        s = np_mod.sqrt(evals)
        s_sum = max(float(s.sum()), eps)
        p1 = s / s_sum
        ent1 = float(-(p1 * np_mod.log(np_mod.maximum(p1, 1e-30))).sum())
        erank = float(math.exp(ent1))
        s2_sum = max(float(evals.sum()), eps)
        top1 = float(evals[0] / s2_sum) if len(evals) >= 1 else 1.0
        return {
            "erank": erank,
            "erank_norm": erank / max(float(min(n_rows, n_cols)), 1.0),
            "top1_energy": top1,
            "spec_ent": ent1,
        }

    # Pure-stdlib power-iteration / trace fallback when NumPy is absent (zero torch)
    rows = [[float(x) for x in r] for r in mat]
    n_rows = len(rows)
    n_cols = len(rows[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return {"erank": 1.0, "erank_norm": 1.0, "top1_energy": 1.0, "spec_ent": 0.0}
    g = [[sum(rows[i][d] * rows[j][d] for d in range(n_cols)) for j in range(n_rows)] for i in range(n_rows)]
    tr = sum(max(0.0, g[i][i]) for i in range(n_rows))
    if tr <= eps:
        return {"erank": 1.0, "erank_norm": 1.0 / max(float(n_rows), 1.0), "top1_energy": 1.0, "spec_ent": 0.0}
    # Power iteration for top eigenvalue of symmetric PSD Gram matrix G
    # Use a non-constant deterministic start vector (constant vector lies in null space of centered matrices!)
    max_i = max(range(n_rows), key=lambda idx: g[idx][idx])
    v_raw = [
        (1.0 if i == max_i else 0.0) + 0.17 * math.sin(1.73 * (i + 1)) + 0.11 * math.cos(2.91 * (i + 1))
        for i in range(n_rows)
    ]
    nv0 = math.sqrt(sum(x * x for x in v_raw)) or 1.0
    v = [x / nv0 for x in v_raw]
    lam1 = tr / float(n_rows)
    for _ in range(32):
        w = [sum(g[i][j] * v[j] for j in range(n_rows)) for i in range(n_rows)]
        nw = math.sqrt(sum(x * x for x in w))
        if nw <= eps:
            break
        v = [x / nw for x in w]
        lam1 = nw
    lam1 = min(tr, max(0.0, lam1))
    top1 = lam1 / tr
    rem_n = max(1, min(n_rows, n_cols) - 1)
    rem_e = max(0.0, tr - lam1)
    s_vals = [math.sqrt(lam1)] + ([math.sqrt(rem_e / float(rem_n))] * rem_n if rem_e > eps else [])
    s_sum = max(sum(s_vals), eps)
    ent1 = -sum((sv / s_sum) * math.log(max(sv / s_sum, 1e-30)) for sv in s_vals)
    erank = math.exp(ent1)
    return {
        "erank": erank,
        "erank_norm": erank / max(float(min(n_rows, n_cols)), 1.0),
        "top1_energy": top1,
        "spec_ent": ent1,
    }


def _pairwise_cos_and_logdet(unit_rows: Any, np_mod: Any, reg: float = 1e-4) -> dict[str, float]:
    if np_mod is not None:
        u = np_mod.asarray(unit_rows, dtype=np_mod.float64)
        m = int(u.shape[0])
        if m <= 1:
            return {"cos_mean": 1.0 if m == 1 else 0.0, "logdet": 0.0}
        g = u @ u.T
        g = 0.5 * (g + g.T)
        sign, ld = np_mod.linalg.slogdet(g + reg * np_mod.eye(m, dtype=np_mod.float64))
        off = g[~np_mod.eye(m, dtype=bool)]
        return {
            "cos_mean": float(off.mean()),
            "logdet": float(ld) if sign > 0 else -100.0,
        }
    rows = [[float(x) for x in r] for r in unit_rows]
    m = len(rows)
    if m <= 1:
        return {"cos_mean": 1.0 if m == 1 else 0.0, "logdet": 0.0}
    dots: list[float] = []
    for i in range(m):
        for j in range(m):
            if i != j:
                dots.append(sum(a * b for a, b in zip(rows[i], rows[j])))
    cos_mean = sum(dots) / float(len(dots)) if dots else 0.0
    # Approximate equi-correlated Gram logdet: log((1 + (m-1)c) * (1 - c)^(m-1))
    c_clamped = max(-1.0 / max(m, 2) + 1e-4, min(1.0 - 1e-4, cos_mean))
    ld_approx = math.log(max(1e-8, 1.0 + (m - 1) * c_clamped + reg)) + (m - 1) * math.log(max(1e-8, 1.0 - c_clamped + reg))
    return {"cos_mean": cos_mean, "logdet": ld_approx}


def _to_3d_chunks(raw_vecs: Any, np_mod: Any) -> Any:
    """Normalize `[K, C, D]` or `[K, D]` brick vectors into `[K, C, D]`."""
    if np_mod is not None:
        arr = np_mod.asarray(raw_vecs, dtype=np_mod.float64)
        if arr.ndim == 2:
            arr = arr[:, None, :]
        return arr
    outer = list(raw_vecs)
    if not outer:
        return []
    first = outer[0]
    if first and isinstance(first[0], (list, tuple)):
        return [[[float(v) for v in ch] for ch in br] for br in outer]
    return [[[float(v) for v in br]] for br in outer]


def _compute_geometry_core(
    chunks_3d: Any,
    np_mod: Any,
    eps: float = 1e-8,
    *,
    sigreg_only: bool = False,
) -> dict[str, float]:
    if np_mod is not None:
        x = chunks_3d
        if x.ndim != 3 or x.shape[0] == 0 or x.shape[1] == 0 or x.shape[2] == 0:
            return {
                "inter_erank": 1.0, "inter_cos_mean": 0.0, "inter_logdet": 0.0,
                "within_cos_mean": 0.0, "within_top1_energy": 1.0,
                "inter_minus_within_cos": 0.0, "lag1_minus_far_cos": 0.0,
                "centered_doc_erank": 1.0, "centered_doc_erank_norm": 1.0, "centered_doc_top1_energy": 1.0,
            }
        k_n, c_n, d_n = x.shape
        x_flat = x.reshape(k_n * c_n, d_n)
        xc = x_flat - x_flat.mean(axis=0, keepdims=True)
        xc_sv = _sv_metrics_fast(xc, np_mod)

        # Normalize all chunks in one vectorized pass
        x_norms = np_mod.maximum(np_mod.linalg.norm(x, axis=-1, keepdims=True), eps)
        x_u = x / x_norms
        if c_n > 1:
            g_w = np_mod.einsum("kcd,ked->kce", x_u, x_u)
            eye_c = np_mod.eye(c_n, dtype=bool)
            within_cos_mean = float(g_w[:, ~eye_c].mean())
            if sigreg_only:
                within_top1_energy = 1.0
            else:
                ev_w = np_mod.maximum(np_mod.linalg.eigvalsh(0.5 * (g_w + np_mod.swapaxes(g_w, -1, -2))), 0.0)
                within_top1_energy = float((ev_w[:, -1] / np_mod.maximum(ev_w.sum(axis=-1), eps)).mean())
        else:
            within_cos_mean = 0.0
            within_top1_energy = 1.0

        if sigreg_only:
            if c_n == 1:
                within_cos_mean = _pairwise_cos_and_logdet(x_u[:, 0, :], np_mod)["cos_mean"]
            return {
                "inter_erank": 1.0,
                "inter_cos_mean": 0.0,
                "inter_logdet": 0.0,
                "within_cos_mean": within_cos_mean,
                "within_top1_energy": within_top1_energy,
                "inter_minus_within_cos": 0.0,
                "lag1_minus_far_cos": 0.0,
                "centered_doc_erank": xc_sv["erank"],
                "centered_doc_erank_norm": xc_sv["erank_norm"],
                "centered_doc_top1_energy": xc_sv["top1_energy"],
            }

        b_raw = x.mean(axis=1)
        b_unit = b_raw / np_mod.maximum(np_mod.linalg.norm(b_raw, axis=-1, keepdims=True), eps)
        b_sv = _sv_metrics_fast(b_unit, np_mod)
        b_gm = _pairwise_cos_and_logdet(b_unit, np_mod)
        if c_n == 1:
            within_cos_mean = b_gm["cos_mean"]
            within_top1_energy = b_sv["top1_energy"]

        xf_u = x_u.reshape(k_n * c_n, d_n)
        g_all = xf_u @ xf_u.T
        n_all = k_n * c_n
        lag1_cos = float(np_mod.diagonal(g_all, offset=1).mean()) if n_all > 1 else 0.0
        far_step = max(c_n, 2)
        if n_all > far_step:
            r_idx, c_idx = np_mod.triu_indices(n_all, k=far_step)
            far_cos = float(g_all[r_idx, c_idx].mean())
        else:
            far_cos = lag1_cos

        return {
            "inter_erank": b_sv["erank"],
            "inter_cos_mean": b_gm["cos_mean"],
            "inter_logdet": b_gm["logdet"],
            "within_cos_mean": within_cos_mean,
            "within_top1_energy": within_top1_energy,
            "inter_minus_within_cos": b_gm["cos_mean"] - within_cos_mean,
            "lag1_minus_far_cos": lag1_cos - far_cos,
            "centered_doc_erank": xc_sv["erank"],
            "centered_doc_erank_norm": xc_sv["erank_norm"],
            "centered_doc_top1_energy": xc_sv["top1_energy"],
        }

    # Pure-stdlib fallback
    k_n = len(chunks_3d)
    c_n = len(chunks_3d[0]) if k_n else 0
    d_n = len(chunks_3d[0][0]) if (k_n and c_n) else 0
    if k_n == 0 or c_n == 0 or d_n == 0:
        return {
            "inter_erank": 1.0, "inter_cos_mean": 0.0, "inter_logdet": 0.0,
            "within_cos_mean": 0.0, "within_top1_energy": 1.0,
            "inter_minus_within_cos": 0.0, "lag1_minus_far_cos": 0.0,
            "centered_doc_erank": 1.0, "centered_doc_erank_norm": 1.0, "centered_doc_top1_energy": 1.0,
        }

    def _unit(v: list[float]) -> list[float]:
        nr = math.sqrt(sum(a * a for a in v))
        inv = 1.0 / max(nr, eps)
        return [a * inv for a in v]

    b_raw = [[sum(chunks_3d[k][c][d] for c in range(c_n)) / float(c_n) for d in range(d_n)] for k in range(k_n)]
    b_unit = [_unit(v) for v in b_raw]
    b_sv = _sv_metrics_fast(b_unit, None)
    b_gm = _pairwise_cos_and_logdet(b_unit, None)

    w_cos_py: list[float] = []
    w_top1_py: list[float] = []
    for k in range(k_n):
        xk_u = [_unit(ch) for ch in chunks_3d[k]]
        if c_n > 1:
            w_cos_py.append(_pairwise_cos_and_logdet(xk_u, None)["cos_mean"])
            w_top1_py.append(_sv_metrics_fast(xk_u, None)["top1_energy"])
        else:
            w_cos_py.append(b_gm["cos_mean"])
            w_top1_py.append(b_sv["top1_energy"])
    within_cos_mean = sum(w_cos_py) / float(len(w_cos_py))
    within_top1_energy = sum(w_top1_py) / float(len(w_top1_py))

    x_flat = [ch for br in chunks_3d for ch in br]
    xf_u = [_unit(v) for v in x_flat]
    n_all = len(xf_u)
    lag1_vals = [sum(a * b for a, b in zip(xf_u[i], xf_u[i + 1])) for i in range(n_all - 1)]
    far_step = max(c_n, 2)
    far_vals = [
        sum(a * b for a, b in zip(xf_u[i], xf_u[j]))
        for i in range(n_all)
        for j in range(i + far_step, n_all)
    ]
    lag1_cos = (sum(lag1_vals) / float(len(lag1_vals))) if lag1_vals else 0.0
    far_cos = (sum(far_vals) / float(len(far_vals))) if far_vals else lag1_cos

    mean_v = [sum(x_flat[i][d] for i in range(n_all)) / float(n_all) for d in range(d_n)]
    xc = [[x_flat[i][d] - mean_v[d] for d in range(d_n)] for i in range(n_all)]
    xc_sv = _sv_metrics_fast(xc, None)
    return {
        "inter_erank": b_sv["erank"],
        "inter_cos_mean": b_gm["cos_mean"],
        "inter_logdet": b_gm["logdet"],
        "within_cos_mean": within_cos_mean,
        "within_top1_energy": within_top1_energy,
        "inter_minus_within_cos": b_gm["cos_mean"] - within_cos_mean,
        "lag1_minus_far_cos": lag1_cos - far_cos,
        "centered_doc_erank": xc_sv["erank"],
        "centered_doc_erank_norm": xc_sv["erank_norm"],
        "centered_doc_top1_energy": xc_sv["top1_energy"],
    }


def estimate_tensor_compressibility(
    brick_vecs: Any,
    sigreg_vecs: Optional[Any] = None,
) -> dict[str, Any]:
    """Probe 5.5d: Format-agnostic pure-tensor Auto-Compressibility Sensor (`<0.2 ms` CPU, zero torch, zero regex).

    Uses the empirically validated `M04 x M05` invariants (`sigreg_centered_doc_erank`,
    `sigreg_centered_doc_top1_energy`, `sigreg_within_cos_mean`, `inter_erank`, `inter_cos_mean`,
    `inter_minus_within_cos`, `lag1_minus_far_cos`) to detect L2-mandatory workloads
    (format-obfuscated Dialogue/Agent trajectories and Structured/LICL rank collapse) directly
    from extracted `.kvb` `IDX_K`/`SIGReg` brick geometry.
    """
    t0 = time.perf_counter_ns()
    np_mod = _get_numpy()
    raw_3d = _to_3d_chunks(brick_vecs, np_mod)
    same_as_raw = sigreg_vecs is None or sigreg_vecs is brick_vecs
    raw_g = _compute_geometry_core(raw_3d, np_mod)
    if same_as_raw:
        sr_g = raw_g
    else:
        sr_3d = _to_3d_chunks(sigreg_vecs, np_mod)
        sr_g = _compute_geometry_core(sr_3d, np_mod, sigreg_only=True)

    inter_erank = raw_g["inter_erank"]
    inter_cos = raw_g["inter_cos_mean"]
    inter_disp = 1.0 - inter_cos
    inter_logdet = raw_g["inter_logdet"]
    inter_minus_within = raw_g["inter_minus_within_cos"]
    lag1_minus_far = raw_g["lag1_minus_far_cos"]
    sr_centered_erank = sr_g["centered_doc_erank"]
    sr_centered_erank_norm = sr_g["centered_doc_erank_norm"]
    sr_centered_top1 = sr_g["centered_doc_top1_energy"]
    sr_within_cos = sr_g["within_cos_mean"]

    # Physically calibrated decision rules matching Probe 5.5d Table 2.5 medians:
    # 1) Dialogue / chronological drift: local coupling >> global similarity & strong lag-1 vs far decay
    is_dialogue_drift = bool(
        (inter_minus_within <= -0.04 and lag1_minus_far >= 0.18)
        or (lag1_minus_far >= 0.23 and inter_cos <= 0.78)
    )
    # 2) Structured Data / LICL repetition: centered doc rank collapse or extreme inter/within redundancy
    is_structured_or_exemplar = bool(
        (not is_dialogue_drift)
        and (
            sr_centered_top1 >= 0.55
            or sr_centered_erank_norm <= 0.35
            or inter_cos >= 0.89
            or (sr_within_cos >= 0.88 and raw_g["within_top1_energy"] >= 0.88)
        )
    )

    if is_dialogue_drift:
        regime = "dialogue_drift"
        branch = "k4_turn_overlap"
        l2_mandatory = True
        conf = min(0.99, max(0.55, 0.55 + 1.5 * max(0.0, lag1_minus_far - 0.15) + 1.5 * max(0.0, -inter_minus_within)))
    elif is_structured_or_exemplar:
        regime = "structured_or_exemplar_collapse"
        branch = "k4_exemplar"
        l2_mandatory = True
        conf = min(
            0.99,
            max(
                0.55,
                0.55
                + max(0.0, sr_centered_top1 - 0.45)
                + max(0.0, inter_cos - 0.85) * 2.5
                + max(0.0, 0.40 - sr_centered_erank_norm),
            ),
        )
    else:
        regime = "l3_safe"
        branch = "l3_dual_channel"
        l2_mandatory = False
        conf = min(0.95, max(0.55, 0.55 + 0.5 * max(0.0, sr_centered_erank_norm - 0.35)))

    ms = round((time.perf_counter_ns() - t0) / 1e6, 4)
    return {
        "l2_mandatory": l2_mandatory,
        "l3_safe": not l2_mandatory,
        "recommended_branch": branch,
        "regime": regime,
        "confidence": round(float(conf), 4),
        "sigreg_centered_doc_erank": round(float(sr_centered_erank), 4),
        "sigreg_centered_doc_erank_norm": round(float(sr_centered_erank_norm), 4),
        "sigreg_centered_doc_top1_energy": round(float(sr_centered_top1), 4),
        "sigreg_within_cos_mean": round(float(sr_within_cos), 4),
        "inter_erank": round(float(inter_erank), 4),
        "inter_cos_mean": round(float(inter_cos), 4),
        "inter_cos_dispersion": round(float(inter_disp), 4),
        "inter_logdet": round(float(inter_logdet), 4),
        "inter_minus_within_cos": round(float(inter_minus_within), 4),
        "lag1_minus_far_cos": round(float(lag1_minus_far), 4),
        "latency_ms": ms,
    }


def _get_numpy() -> Any:
    """Lazily import NumPy if available (never imports PyTorch)."""
    global _NP_CACHE, _NP_CHECKED
    if not _NP_CHECKED:
        _NP_CHECKED = True
        try:
            import numpy as _np  # type: ignore[import-not-found]
            _NP_CACHE = _np
        except Exception:
            _NP_CACHE = None
    return _NP_CACHE


def _np_erf(x: Any, np_mod: Any) -> Any:
    """Vectorized Abramowitz & Stegun 7.1.26 erf(x) approximation (max err < 1.5e-7)."""
    sign = np_mod.sign(x)
    ax = np_mod.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (
        ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592)
        * t
    )
    y = 1.0 - poly * np_mod.exp(-ax * ax)
    return sign * y


def _np_gelu(x: Any, np_mod: Any) -> Any:
    """Exact GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))) in pure NumPy."""
    return 0.5 * x * (1.0 + _np_erf(x * 0.7071067811865476, np_mod))


def _coerce_2d_rows_py(vec: Any) -> list[list[float]]:
    """Coerce 1D or 2D sequence/ndarray into a 2D list of Python floats."""
    if hasattr(vec, "tolist"):
        vec = vec.tolist()
    if not isinstance(vec, (list, tuple)) or len(vec) == 0:
        raise ValueError("embedding must be a non-empty 1D or 2D vector")
    first = vec[0]
    if isinstance(first, (list, tuple)) or hasattr(first, "tolist"):
        rows = [[float(v) for v in (row.tolist() if hasattr(row, "tolist") else row)] for row in vec]
        dim = len(rows[0])
        if dim == 0 or any(len(r) != dim for r in rows):
            raise ValueError("all embedding rows must share a positive dimension")
        return rows
    return [[float(v) for v in vec]]


def pack_sigreg_embedding(
    embedding: Any,
    *,
    dtype: str = "float16",
    normalize: bool = True,
    dim: Optional[int] = None,
) -> tuple[bytes, int, int, str]:
    """Pack a 1D `[D]` or 2D `[M, D]` L2-normalized SIGReg embedding into compact bytes.

    Default `dtype="float16"` stores a `D=128` brick embedding in exactly `256` bytes.
    Supports both NumPy arrays and pure-Python sequences (stdlib `struct` fallback).
    Returns `(raw_bytes, dim, chunks, dtype)`.
    """
    eff_dtype = str(dtype or "float16").strip().lower()
    if eff_dtype in ("fp16", "f16", "half"):
        eff_dtype = "float16"
    elif eff_dtype in ("fp32", "f32", "float"):
        eff_dtype = "float32"
    if eff_dtype not in ("float16", "float32"):
        raise ValueError(f"Unsupported sigreg_dtype {dtype!r}; expected 'float16' or 'float32'")

    if isinstance(embedding, (bytes, bytearray, memoryview)):
        raw = bytes(embedding)
        elem_bytes = 2 if eff_dtype == "float16" else 4
        eff_dim = int(dim or DEFAULT_SIGREG_DIM)
        if eff_dim <= 0 or len(raw) == 0 or len(raw) % (eff_dim * elem_bytes) != 0:
            raise ValueError(
                f"Raw embedding byte length {len(raw)} is not a positive multiple of dim={eff_dim} * {elem_bytes}"
            )
        chunks = len(raw) // (eff_dim * elem_bytes)
        if normalize:
            unpacked = unpack_sigreg_embedding(raw, eff_dim, chunks=chunks, dtype=eff_dtype)
            return pack_sigreg_embedding(unpacked, dtype=eff_dtype, normalize=True)
        return raw, eff_dim, chunks, eff_dtype

    np_mod = _get_numpy()
    if np_mod is not None:
        arr = np_mod.asarray(embedding, dtype=np_mod.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        elif arr.ndim != 2:
            raise ValueError(f"embedding must be 1D or 2D (got shape {arr.shape})")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"embedding must be non-empty (got shape {arr.shape})")
        if not np_mod.all(np_mod.isfinite(arr)):
            raise ValueError("embedding contains non-finite values")
        if normalize:
            norms = np_mod.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np_mod.maximum(norms, 1e-12)
        out_dt = np_mod.float16 if eff_dtype == "float16" else np_mod.float32
        packed = np_mod.ascontiguousarray(arr.astype(out_dt))
        return packed.tobytes(), int(arr.shape[1]), int(arr.shape[0]), eff_dtype

    # Pure Python stdlib fallback (`struct` '<e' for IEEE-754 binary16, '<f' for float32)
    rows = _coerce_2d_rows_py(embedding)
    eff_dim = len(rows[0])
    chunks = len(rows)
    flat: list[float] = []
    for row in rows:
        for v in row:
            if not math.isfinite(v):
                raise ValueError("embedding contains non-finite values")
        if normalize:
            norm = math.sqrt(sum(v * v for v in row))
            inv = 1.0 / max(norm, 1e-12)
            flat.extend(v * inv for v in row)
        else:
            flat.extend(row)
    fmt = f"<{len(flat)}{'e' if eff_dtype == 'float16' else 'f'}"
    return struct.pack(fmt, *flat), eff_dim, chunks, eff_dtype


def unpack_sigreg_embedding(
    raw: bytes,
    dim: int,
    *,
    chunks: int = 1,
    dtype: str = "float16",
) -> Any:
    """Unpack compact FP16/FP32 SIGReg bytes into float32 `[chunks, dim]` (NumPy or list)."""
    eff_dim = int(dim)
    eff_chunks = max(1, int(chunks))
    eff_dtype = str(dtype or "float16").strip().lower()
    np_mod = _get_numpy()
    if np_mod is not None:
        in_dt = np_mod.float16 if eff_dtype in ("float16", "fp16", "f16", "half") else np_mod.float32
        arr = np_mod.frombuffer(raw, dtype=in_dt).astype(np_mod.float32, copy=True)
        return arr.reshape(eff_chunks, eff_dim)
    total = eff_chunks * eff_dim
    fmt = f"<{total}{'e' if eff_dtype in ('float16', 'fp16', 'f16', 'half') else 'f'}"
    vals = struct.unpack(fmt, raw)
    return [list(vals[i * eff_dim : (i + 1) * eff_dim]) for i in range(eff_chunks)]


class SIGRegProjector:
    """Pure-NumPy CPU inference engine for the validated `SIGReg` (`λ=1.0`, `D=128`) L1.5 Projector.

    Mirrors `SIGRegMultiDomainProjector` (`768 -> 512 -> 512 -> 128 + skip`, `821,888` params)
    with zero PyTorch import overhead at module load time and `<1 ms` CPU latency per query.
    Loads weights from either a compact `.npz` sidecar (pure NumPy, zero torch) or a PyTorch
    `.pt` checkpoint such as `sigreg_lam1_full.pt` (lazy `import torch` only inside `from_pt`).
    """

    def __init__(
        self,
        *,
        in_mu: Any,
        in_sd: Any,
        norm_weight: Any,
        norm_bias: Any,
        net_0_weight: Any,
        net_0_bias: Any,
        net_2_weight: Any,
        net_2_bias: Any,
        net_4_weight: Any,
        net_4_bias: Any,
        skip_weight: Any,
        layers: Sequence[int] = DEFAULT_SIGREG_LATE_NOPE_LAYERS,
        ln_eps: float = 1e-5,
    ) -> None:
        np_mod = _get_numpy()
        if np_mod is None:
            raise RuntimeError("NumPy is required for SIGRegProjector inference")

        self.in_mu = np_mod.asarray(in_mu, dtype=np_mod.float32).reshape(-1)
        self.in_sd = np_mod.asarray(in_sd, dtype=np_mod.float32).reshape(-1)
        self.norm_weight = np_mod.asarray(norm_weight, dtype=np_mod.float32).reshape(-1)
        self.norm_bias = np_mod.asarray(norm_bias, dtype=np_mod.float32).reshape(-1)
        self.net_0_weight = np_mod.ascontiguousarray(np_mod.asarray(net_0_weight, dtype=np_mod.float32))
        self.net_0_bias = np_mod.asarray(net_0_bias, dtype=np_mod.float32).reshape(-1)
        self.net_2_weight = np_mod.ascontiguousarray(np_mod.asarray(net_2_weight, dtype=np_mod.float32))
        self.net_2_bias = np_mod.asarray(net_2_bias, dtype=np_mod.float32).reshape(-1)
        self.net_4_weight = np_mod.ascontiguousarray(np_mod.asarray(net_4_weight, dtype=np_mod.float32))
        self.net_4_bias = np_mod.asarray(net_4_bias, dtype=np_mod.float32).reshape(-1)
        self.skip_weight = np_mod.ascontiguousarray(np_mod.asarray(skip_weight, dtype=np_mod.float32))

        self.in_dim = int(self.net_0_weight.shape[1])
        self.hidden_dim = int(self.net_0_weight.shape[0])
        self.out_dim = int(self.net_4_weight.shape[0])
        self.layers = tuple(int(l) for l in layers)
        self.ln_eps = float(ln_eps)

        # Validate dimensions eagerly
        if self.in_mu.shape != (self.in_dim,) or self.in_sd.shape != (self.in_dim,):
            raise ValueError(f"in_mu/in_sd shape mismatch for in_dim={self.in_dim}")
        if self.norm_weight.shape != (self.in_dim,) or self.norm_bias.shape != (self.in_dim,):
            raise ValueError(f"LayerNorm weight/bias shape mismatch for in_dim={self.in_dim}")
        if self.net_2_weight.shape != (self.hidden_dim, self.hidden_dim):
            raise ValueError(f"net.2.weight shape {self.net_2_weight.shape} != ({self.hidden_dim}, {self.hidden_dim})")
        if self.net_4_weight.shape != (self.out_dim, self.hidden_dim):
            raise ValueError(f"net.4.weight shape {self.net_4_weight.shape} != ({self.out_dim}, {self.hidden_dim})")
        if self.skip_weight.shape != (self.out_dim, self.in_dim):
            raise ValueError(f"skip.weight shape {self.skip_weight.shape} != ({self.out_dim}, {self.in_dim})")

        # Pre-transpose contiguous weights for fast BLAS SGEMV / SGEMM on CPU
        self._w0_t = np_mod.ascontiguousarray(self.net_0_weight.T)
        self._w2_t = np_mod.ascontiguousarray(self.net_2_weight.T)
        self._w4_t = np_mod.ascontiguousarray(self.net_4_weight.T)
        self._skip_t = np_mod.ascontiguousarray(self.skip_weight.T)
        self._inv_in_sd = np_mod.ascontiguousarray(1.0 / np_mod.maximum(np_mod.abs(self.in_sd), 1e-12) * np_mod.where(self.in_sd >= 0, 1.0, -1.0))

    @property
    def param_count(self) -> int:
        """Exact trainable parameter count (excludes non-trainable in_mu/in_sd buffers)."""
        return int(
            self.norm_weight.size
            + self.norm_bias.size
            + self.net_0_weight.size
            + self.net_0_bias.size
            + self.net_2_weight.size
            + self.net_2_bias.size
            + self.net_4_weight.size
            + self.net_4_bias.size
            + self.skip_weight.size
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "in_dim": self.in_dim,
            "hidden_dim": self.hidden_dim,
            "out_dim": self.out_dim,
            "layers": list(self.layers),
            "param_count": self.param_count,
            "fp16_bytes_per_brick": self.out_dim * 2,
        }

    def encode(self, x: Any, *, normalize: bool = True) -> Any:
        """Project 1D `[in_dim]` or 2D `[N, in_dim]` late-NoPE K vectors into isotropic `D=128` space."""
        np_mod = _get_numpy()
        arr = np_mod.asarray(x, dtype=np_mod.float32)
        was_1d = arr.ndim == 1
        if was_1d:
            arr = arr[None, :]
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D input (got shape {arr.shape})")
        if arr.shape[1] != self.in_dim:
            raise ValueError(f"Expected input dim {self.in_dim}, got {arr.shape[1]}")

        # 1) Input standardization (matches train_fold_projector / encode_with_model)
        xt = (arr - self.in_mu) * self._inv_in_sd
        # 2) LayerNorm(in_dim, eps=1e-5)
        mean = xt.mean(axis=-1, keepdims=True)
        diff = xt - mean
        var = np_mod.mean(diff * diff, axis=-1, keepdims=True)
        xn = (diff / np_mod.sqrt(var + self.ln_eps)) * self.norm_weight + self.norm_bias
        # 3) 3-layer GELU MLP + residual linear skip
        h1 = _np_gelu(xn @ self._w0_t + self.net_0_bias, np_mod)
        h2 = _np_gelu(h1 @ self._w2_t + self.net_2_bias, np_mod)
        out = (h2 @ self._w4_t + self.net_4_bias) + (xn @ self._skip_t)
        if normalize:
            norms = np_mod.linalg.norm(out, axis=-1, keepdims=True)
            out = out / np_mod.maximum(norms, 1e-12)
        out = out.astype(np_mod.float32, copy=False)
        return out[0] if was_1d else out

    def project(self, x: Any, *, normalize: bool = True) -> Any:
        """Alias for `encode(x, normalize=normalize)`."""
        return self.encode(x, normalize=normalize)

    def encode_fp16_bytes(self, x: Any, *, normalize: bool = True) -> bytes:
        """Project and pack directly to compact FP16 bytes (`256 B` for a single `D=128` vector)."""
        vec = self.encode(x, normalize=normalize)
        raw, _, _, _ = pack_sigreg_embedding(vec, dtype="float16", normalize=False)
        return raw

    def save_npz(self, path: str | Path, *, fp16: bool = False) -> Path:
        """Export projector weights to a compact `.npz` sidecar (loadable with zero PyTorch)."""
        np_mod = _get_numpy()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cast = np_mod.float16 if fp16 else np_mod.float32
        np_mod.savez_compressed(
            out_path,
            in_mu=self.in_mu.astype(np_mod.float32),
            in_sd=self.in_sd.astype(np_mod.float32),
            norm_weight=self.norm_weight.astype(cast),
            norm_bias=self.norm_bias.astype(cast),
            net_0_weight=self.net_0_weight.astype(cast),
            net_0_bias=self.net_0_bias.astype(cast),
            net_2_weight=self.net_2_weight.astype(cast),
            net_2_bias=self.net_2_bias.astype(cast),
            net_4_weight=self.net_4_weight.astype(cast),
            net_4_bias=self.net_4_bias.astype(cast),
            skip_weight=self.skip_weight.astype(cast),
            meta_layers=np_mod.asarray(self.layers, dtype=np_mod.int32),
            meta_ln_eps=np_mod.asarray([self.ln_eps], dtype=np_mod.float64),
        )
        return out_path

    @classmethod
    def from_npz(cls, path: str | Path) -> SIGRegProjector:
        """Load projector weights from a `.npz` sidecar using pure NumPy (zero PyTorch)."""
        np_mod = _get_numpy()
        if np_mod is None:
            raise RuntimeError("NumPy is required to load a SIGReg .npz sidecar")
        p = Path(path)
        with np_mod.load(p, allow_pickle=False) as data:
            layers = tuple(int(v) for v in data["meta_layers"].tolist()) if "meta_layers" in data else DEFAULT_SIGREG_LATE_NOPE_LAYERS
            ln_eps = float(data["meta_ln_eps"][0]) if "meta_ln_eps" in data else 1e-5
            return cls(
                in_mu=data["in_mu"],
                in_sd=data["in_sd"],
                norm_weight=data["norm_weight"],
                norm_bias=data["norm_bias"],
                net_0_weight=data["net_0_weight"],
                net_0_bias=data["net_0_bias"],
                net_2_weight=data["net_2_weight"],
                net_2_bias=data["net_2_bias"],
                net_4_weight=data["net_4_weight"],
                net_4_bias=data["net_4_bias"],
                skip_weight=data["skip_weight"],
                layers=layers,
                ln_eps=ln_eps,
            )

    @classmethod
    def from_pt(cls, path: str | Path) -> SIGRegProjector:
        """Load projector weights from a PyTorch `.pt` checkpoint (lazy `import torch`, CPU-only)."""
        np_mod = _get_numpy()
        if np_mod is None:
            raise RuntimeError("NumPy is required to instantiate SIGRegProjector")
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is required to load '.pt' checkpoints directly; export a '.npz' sidecar for zero-torch loading"
            ) from exc

        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, Mapping) and "state_dict" in ckpt:
            sd = ckpt["state_dict"]
            layers = ckpt.get("layers", DEFAULT_SIGREG_LATE_NOPE_LAYERS)
        elif isinstance(ckpt, Mapping):
            sd = ckpt
            layers = DEFAULT_SIGREG_LATE_NOPE_LAYERS
        else:
            raise ValueError(f"Unrecognized SIGReg checkpoint format in {path}")

        def _arr(key: str) -> Any:
            if key not in sd:
                raise KeyError(f"Missing expected tensor {key!r} in SIGReg checkpoint {path}")
            t = sd[key]
            return t.detach().cpu().float().numpy() if hasattr(t, "detach") else np_mod.asarray(t, dtype=np_mod.float32)

        w0 = _arr("net.0.weight")
        in_dim = int(w0.shape[1])
        in_mu = _arr("in_mu") if "in_mu" in sd else np_mod.zeros((in_dim,), dtype=np_mod.float32)
        in_sd = _arr("in_sd") if "in_sd" in sd else np_mod.ones((in_dim,), dtype=np_mod.float32)

        return cls(
            in_mu=in_mu,
            in_sd=in_sd,
            norm_weight=_arr("norm.weight"),
            norm_bias=_arr("norm.bias"),
            net_0_weight=w0,
            net_0_bias=_arr("net.0.bias"),
            net_2_weight=_arr("net.2.weight"),
            net_2_bias=_arr("net.2.bias"),
            net_4_weight=_arr("net.4.weight"),
            net_4_bias=_arr("net.4.bias"),
            skip_weight=_arr("skip.weight"),
            layers=layers,
        )

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> SIGRegProjector:
        """Auto-detect and load either a zero-torch `.npz` sidecar or a `.pt` checkpoint."""
        p = Path(path)
        if p.suffix.lower() == ".npz":
            return cls.from_npz(p)
        return cls.from_pt(p)


# ---------------------------------------------------------------------------
# Deterministic AST Canonical Hashing (VoE-CoW Cosmetic-vs-Semantic Gate)
# ---------------------------------------------------------------------------

def _strip_python_docstrings(tree: ast.AST) -> None:
    """Remove leading string-literal docstring statements from Module/Class/Function bodies."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
                if not node.body:
                    node.body = [ast.Pass()]


def _collect_bound_names_in_target(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_bound_names_in_target(elt, out)
    elif isinstance(target, ast.Starred):
        _collect_bound_names_in_target(target.value, out)


def _collect_function_local_names(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Identify pure body-local variable names in a Python function scope.

    Excludes function parameters (part of keyword-arg API), `global`/`nonlocal`
    declarations, nested `def`/`class` names, and `import` aliases so only safe
    function-local variables are alpha-canonicalized.
    """
    args = func_node.args
    excluded: set[str] = set()
    for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
        excluded.add(a.arg)
    if args.vararg is not None:
        excluded.add(args.vararg.arg)
    if args.kwarg is not None:
        excluded.add(args.kwarg.arg)

    bound: set[str] = set()

    def _walk_scope(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            excluded.add(node.name)
            return
        if isinstance(node, ast.ClassDef):
            excluded.add(node.name)
            return
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return
        if isinstance(node, ast.Global):
            excluded.update(node.names)
            return
        if isinstance(node, ast.Nonlocal):
            excluded.update(node.names)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                excluded.add(alias.asname or alias.name.split(".", 1)[0])
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.NamedExpr):
            _collect_bound_names_in_target(node.target, bound)

        for child in ast.iter_child_nodes(node):
            _walk_scope(child)

    for stmt in func_node.body:
        _walk_scope(stmt)

    return bound - excluded


class _PythonLocalAlphaRenamer(ast.NodeTransformer):
    """Scope-aware deterministic alpha-renamer for Python function & comprehension locals."""

    def __init__(self) -> None:
        self._scope_counter: int = 0
        # Stack of (scope_id, allowed_local_names, assigned_map)
        self._scopes: list[tuple[int, set[str], dict[str, str]]] = []

    def _resolve(self, name: str) -> str:
        for scope_id, locals_set, mapping in reversed(self._scopes):
            if name in locals_set:
                canon = mapping.get(name)
                if canon is None:
                    canon = f"__loc_{scope_id}_{len(mapping)}"
                    mapping[name] = canon
                return canon
        return name

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        # Visit decorators, defaults, and annotations in the enclosing scope
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        node.args.defaults = [self.visit(d) for d in node.args.defaults]
        node.args.kw_defaults = [self.visit(d) if d is not None else None for d in node.args.kw_defaults]
        for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
            if a.annotation is not None:
                a.annotation = self.visit(a.annotation)
        if node.args.vararg and node.args.vararg.annotation is not None:
            node.args.vararg.annotation = self.visit(node.args.vararg.annotation)
        if node.args.kwarg and node.args.kwarg.annotation is not None:
            node.args.kwarg.annotation = self.visit(node.args.kwarg.annotation)
        if node.returns is not None:
            node.returns = self.visit(node.returns)

        locals_set = _collect_function_local_names(node)
        self._scope_counter += 1
        self._scopes.append((self._scope_counter, locals_set, {}))
        try:
            node.body = [self.visit(stmt) for stmt in node.body]
        finally:
            self._scopes.pop()
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._visit_func(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        if node.type is not None:
            node.type = self.visit(node.type)
        if node.name:
            node.name = self._resolve(node.name)
        node.body = [self.visit(stmt) for stmt in node.body]
        return node

    def _visit_comprehension(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> ast.AST:
        if not node.generators:
            return self.generic_visit(node)
        # First generator's iterable is evaluated in the enclosing scope
        node.generators[0].iter = self.visit(node.generators[0].iter)
        comp_locals: set[str] = set()
        for gen in node.generators:
            _collect_bound_names_in_target(gen.target, comp_locals)
        self._scope_counter += 1
        self._scopes.append((self._scope_counter, comp_locals, {}))
        try:
            for idx, gen in enumerate(node.generators):
                if idx > 0:
                    gen.iter = self.visit(gen.iter)
                gen.target = self.visit(gen.target)
                gen.ifs = [self.visit(cond) for cond in gen.ifs]
            if isinstance(node, ast.DictComp):
                node.key = self.visit(node.key)
                node.value = self.visit(node.value)
            else:
                node.elt = self.visit(node.elt)
        finally:
            self._scopes.pop()
        return node

    def visit_ListComp(self, node: ast.ListComp) -> ast.AST:
        return self._visit_comprehension(node)

    def visit_SetComp(self, node: ast.SetComp) -> ast.AST:
        return self._visit_comprehension(node)

    def visit_DictComp(self, node: ast.DictComp) -> ast.AST:
        return self._visit_comprehension(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.AST:
        return self._visit_comprehension(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._resolve(node.id)
        return node


_C_STYLE_COMMENT_RE = re.compile(
    r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`)'
    r"|//[^\n]*|/\*[\s\S]*?\*/"
)
_HASH_COMMENT_RE = re.compile(
    r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|#[^\n]*'
)
_WS_RUN_RE = re.compile(r"\s+")


def _strip_comments_and_ws_generic(source: str, lang: str) -> str:
    low_lang = str(lang or "").strip().lower()
    if low_lang in ("sh", "bash", "zsh", "yaml", "yml", "toml", "rb", "ruby", "python", "py", "pyi"):
        cleaned = _HASH_COMMENT_RE.sub(lambda m: m.group(1) or " ", source)
    else:
        cleaned = _C_STYLE_COMMENT_RE.sub(lambda m: m.group(1) or " ", source)
    return _WS_RUN_RE.sub(" ", cleaned).strip()


def canonical_ast_hash(
    source: str,
    lang: str = "python",
    *,
    strip_docstrings: bool = True,
    alpha_rename_locals: bool = True,
) -> str:
    """Deterministic canonical AST SHA-256 hash for cosmetic-vs-semantic CoW staleness gating.

    Backed by the `VoE-CoW` kill-switch finding (`RESULTS_SIGREG_VOE.md`): unsupervised
    GDN/SIGReg state norms fail (`AUROC = 0.448-0.575`) on cosmetic vs semantic edits,
    whereas deterministic AST canonical hashing achieves `1.000` AUROC in `<0.1 ms` CPU.

    For Python (`lang in {"python", "py", "pyi"}`), parses the AST (automatically ignoring
    comments and whitespace), optionally strips docstrings (`strip_docstrings=True`), and
    optionally alpha-canonicalizes function/comprehension-local variable names
    (`alpha_rename_locals=True`) while keeping public function/class/parameter/attribute
    names intact. Falls back gracefully to comment/whitespace-normalized hashing on syntax
    errors or non-Python languages.
    """
    src = str(source or "")
    low_lang = str(lang or "python").strip().lower()
    if low_lang in ("python", "py", "pyi"):
        try:
            tree = ast.parse(src)
            if strip_docstrings:
                _strip_python_docstrings(tree)
            if alpha_rename_locals:
                tree = _PythonLocalAlphaRenamer().visit(tree)
            dumped = ast.dump(tree, annotate_fields=True, include_attributes=False)
            return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
        except SyntaxError:
            pass
    norm = _strip_comments_and_ws_generic(src, low_lang)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def is_cosmetic_edit(
    pre_source: str,
    post_source: str,
    lang: str = "python",
    *,
    strip_docstrings: bool = True,
    alpha_rename_locals: bool = True,
) -> bool:
    """Return True iff `pre_source` and `post_source` have identical canonical AST hashes."""
    return canonical_ast_hash(
        pre_source,
        lang=lang,
        strip_docstrings=strip_docstrings,
        alpha_rename_locals=alpha_rename_locals,
    ) == canonical_ast_hash(
        post_source,
        lang=lang,
        strip_docstrings=strip_docstrings,
        alpha_rename_locals=alpha_rename_locals,
    )


# ---------------------------------------------------------------------------
# Configuration & Data Records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RouterConfidenceConfig:
    """Tunable Sensor #2 + L1.5 SIGReg Dual-Channel thresholds for confidence-gated mounting."""

    enabled: bool = True
    min_margin_ratio: float = DEFAULT_MIN_MARGIN_RATIO
    min_top1_score: float = DEFAULT_MIN_TOP1_SCORE
    min_rare_hits: int = DEFAULT_MIN_RARE_HITS
    rare_symbol_idf_floor: float = DEFAULT_RARE_SYMBOL_IDF_FLOOR
    max_cluster_k: int = DEFAULT_MAX_CLUSTER_K
    cluster_score_ratio: float = DEFAULT_CLUSTER_SCORE_RATIO
    min_cluster_edge_weight: float = DEFAULT_MIN_CLUSTER_EDGE_WEIGHT
    eps: float = DEFAULT_CONFIDENCE_EPS
    # Dual-Channel L1 Symbol-IDF + L1.5 SIGReg fallback settings
    sigreg_fallback_enabled: bool = DEFAULT_SIGREG_FALLBACK_ENABLED
    sigreg_margin_threshold: float = DEFAULT_SIGREG_MARGIN_THRESHOLD
    sigreg_chunk_agg: str = DEFAULT_SIGREG_CHUNK_AGG
    dual_idf_margin_threshold: float = DEFAULT_DUAL_IDF_MARGIN_THRESHOLD
    dual_idf_min_rare_hits: int = DEFAULT_DUAL_IDF_MIN_RARE_HITS

    @classmethod
    def from_config_values(cls, values: Mapping[str, Any]) -> RouterConfidenceConfig:
        agg = str(values.get("router_sigreg_chunk_agg", DEFAULT_SIGREG_CHUNK_AGG)).strip().lower()
        if agg not in VALID_SIGREG_CHUNK_AGGS:
            agg = DEFAULT_SIGREG_CHUNK_AGG
        return cls(
            enabled=bool(values.get("router_confidence_gate_enabled", True)),
            min_margin_ratio=float(values.get("router_confidence_min_margin", DEFAULT_MIN_MARGIN_RATIO)),
            min_top1_score=float(values.get("router_confidence_min_score", DEFAULT_MIN_TOP1_SCORE)),
            min_rare_hits=int(values.get("router_confidence_min_rare_hits", DEFAULT_MIN_RARE_HITS)),
            rare_symbol_idf_floor=float(values.get("router_confidence_rare_idf_floor", DEFAULT_RARE_SYMBOL_IDF_FLOOR)),
            max_cluster_k=max(1, int(values.get("router_confidence_max_cluster_k", DEFAULT_MAX_CLUSTER_K))),
            sigreg_fallback_enabled=bool(
                values.get("router_sigreg_fallback_enabled", DEFAULT_SIGREG_FALLBACK_ENABLED)
            ),
            sigreg_margin_threshold=float(
                values.get("router_sigreg_margin_threshold", DEFAULT_SIGREG_MARGIN_THRESHOLD)
            ),
            sigreg_chunk_agg=agg,
            dual_idf_margin_threshold=float(
                values.get("router_dual_idf_margin_threshold", DEFAULT_DUAL_IDF_MARGIN_THRESHOLD)
            ),
            dual_idf_min_rare_hits=int(
                values.get("router_dual_idf_min_rare_hits", DEFAULT_DUAL_IDF_MIN_RARE_HITS)
            ),
        )


@dataclass
class BrickRecord:
    """Indexed KVBrick metadata, Bloom mask, optional 128-d FP16 SIGReg embedding,
    epigenetic salience, and methylation state."""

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
    # Optional compact L1.5 SIGReg embedding storage (256 bytes/brick for D=128 FP16)
    sigreg_embedding: Optional[bytes] = None
    sigreg_dim: int = 0
    sigreg_chunks: int = 0
    sigreg_dtype: str = "float16"
    canonical_ast_sha: str = ""
    pinned_anchors: tuple[str, ...] = ()
    recall_reconsolidation_count: int = 0

    @property
    def stale(self) -> bool:
        return self.methylated

    @property
    def has_sigreg_embedding(self) -> bool:
        return self.sigreg_embedding is not None and self.sigreg_dim > 0 and self.sigreg_chunks > 0

    @property
    def sigreg_embedding_bytes(self) -> int:
        return len(self.sigreg_embedding) if self.sigreg_embedding is not None else 0

    def get_sigreg_vectors(self) -> Any:
        """Unpack stored SIGReg embedding into `[chunks, dim]` float32 array (or None)."""
        if not self.has_sigreg_embedding or self.sigreg_embedding is None:
            return None
        return unpack_sigreg_embedding(
            self.sigreg_embedding,
            self.sigreg_dim,
            chunks=self.sigreg_chunks,
            dtype=self.sigreg_dtype,
        )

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
            "canonical_ast_sha": self.canonical_ast_sha,
            "has_sigreg_embedding": self.has_sigreg_embedding,
            "sigreg_embedding_bytes": self.sigreg_embedding_bytes,
            "sigreg_dim": self.sigreg_dim,
            "sigreg_chunks": self.sigreg_chunks,
            "sigreg_dtype": self.sigreg_dtype if self.has_sigreg_embedding else None,
            "pinned_anchors": list(self.pinned_anchors),
            "recall_reconsolidation_count": int(self.recall_reconsolidation_count),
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
    """Sensor #2 + L1.5 SIGReg routing decision with confidence metrics and pruning telemetry."""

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
    channel_used: str = "abstain"
    sigreg_top1_score: float = 0.0
    sigreg_top2_score: float = 0.0
    sigreg_margin: float = 0.0
    sigreg_evaluated_count: int = 0

    @property
    def mount(self) -> bool:
        return self.action != "abstain_trust_l3" and bool(self.brick_ids)

    @property
    def top_brick_id(self) -> Optional[str]:
        return self.brick_ids[0] if self.brick_ids else None

    @property
    def idf_margin(self) -> float:
        return self.margin_ratio

    @property
    def idf_rare_hits(self) -> int:
        return self.rare_symbol_idf_hits

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "mount": self.mount,
            "channel_used": self.channel_used,
            "top_brick_id": self.top_brick_id,
            "brick_ids": list(self.brick_ids),
            "top1_score": round(self.top1_score, 6),
            "top2_score": round(self.top2_score, 6),
            "margin_ratio": round(self.margin_ratio, 6),
            "idf_margin": round(self.margin_ratio, 6),
            "rare_symbol_idf_hits": self.rare_symbol_idf_hits,
            "idf_rare_hits": self.rare_symbol_idf_hits,
            "sigreg_top1_score": round(self.sigreg_top1_score, 6),
            "sigreg_top2_score": round(self.sigreg_top2_score, 6),
            "sigreg_margin": round(self.sigreg_margin, 6),
            "sigreg_evaluated_count": self.sigreg_evaluated_count,
            "confidence": round(self.confidence, 4),
            "pruned_count": self.pruned_count,
            "evaluated_count": self.evaluated_count,
            "total_bricks": self.total_bricks,
            "latency_ms": round(self.latency_ms, 4),
            "abstain_reason": self.abstain_reason,
            "ranked": [r.to_dict() for r in self.ranked],
        }


@dataclass(frozen=True)
class DualChannelRouteDecision:
    """Structured telemetry returned by `route_dual_channel` / `query` (`L1 IDF + L1.5 SIGReg`)."""

    mount: bool
    action: str
    channel_used: str
    top_brick_id: Optional[str]
    brick_ids: list[str]
    idf_margin: float
    idf_rare_hits: int
    idf_top1_score: float
    idf_top2_score: float
    sigreg_margin: float
    sigreg_top1_score: float
    sigreg_top2_score: float
    sigreg_evaluated_count: int
    confidence: float
    latency_ms: float
    abstain_reason: Optional[str] = None
    idf_abstain_reason: Optional[str] = None
    sigreg_abstain_reason: Optional[str] = None
    candidates: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mount": self.mount,
            "action": self.action,
            "channel_used": self.channel_used,
            "top_brick_id": self.top_brick_id,
            "brick_ids": list(self.brick_ids),
            "idf_margin": round(self.idf_margin, 6),
            "idf_rare_hits": self.idf_rare_hits,
            "idf_top1_score": round(self.idf_top1_score, 6),
            "idf_top2_score": round(self.idf_top2_score, 6),
            "idf_abstain_reason": self.idf_abstain_reason,
            "sigreg_margin": round(self.sigreg_margin, 6),
            "sigreg_top1_score": round(self.sigreg_top1_score, 6),
            "sigreg_top2_score": round(self.sigreg_top2_score, 6),
            "sigreg_evaluated_count": self.sigreg_evaluated_count,
            "sigreg_abstain_reason": self.sigreg_abstain_reason,
            "confidence": round(self.confidence, 4),
            "abstain_reason": self.abstain_reason,
            "candidates": [dict(c) for c in self.candidates],
            "latency_ms": round(self.latency_ms, 4),
        }


# ---------------------------------------------------------------------------
# Track A Zero-Decode System-1 Triage (`System1DecisionHead` / `decide_batch()`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class System1Decision:
    """Zero-decode cosine triage decision from `System1DecisionHead` (`<1 ms` CPU)."""

    mode: str
    decision: str
    abstained: bool
    margin: float
    signed_margin: float
    margin_floor: float
    top_label: Optional[str]
    top_score: float
    second_score: float
    scores: dict[str, float]
    ranking: tuple[tuple[str, float], ...]
    effective_dim: int
    confidence: float
    abstain_reason: Optional[str] = None
    latency_ms: float = 0.0
    margin_mode: str = "top1_vs_top2"
    median_score: Optional[float] = None
    top_m_mean_score: Optional[float] = None
    top_m: Optional[int] = None

    @property
    def ordered_labels(self) -> list[str]:
        return [lbl for lbl, _ in self.ranking]

    @property
    def ordered_scores(self) -> list[float]:
        return [sc for _, sc in self.ranking]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "decision": self.decision,
            "abstained": self.abstained,
            "margin": round(self.margin, 6),
            "signed_margin": round(self.signed_margin, 6),
            "margin_floor": round(self.margin_floor, 6),
            "margin_mode": self.margin_mode,
            "median_score": round(self.median_score, 6) if self.median_score is not None else None,
            "top_m_mean_score": round(self.top_m_mean_score, 6) if self.top_m_mean_score is not None else None,
            "top_m": self.top_m,
            "top_label": self.top_label,
            "top_score": round(self.top_score, 6),
            "second_score": round(self.second_score, 6),
            "scores": {k: round(v, 6) for k, v in self.scores.items()},
            "ranking": [[lbl, round(sc, 6)] for lbl, sc in self.ranking],
            "effective_dim": self.effective_dim,
            "confidence": round(self.confidence, 6),
            "abstain_reason": self.abstain_reason,
            "latency_ms": round(self.latency_ms, 4),
        }


def _compute_median_sorted_desc(sorted_desc: Sequence[float]) -> float:
    """Exact median of a non-empty descending score sequence (pure-stdlib, matches `np.median`)."""
    n = len(sorted_desc)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return float(sorted_desc[mid])
    return 0.5 * (float(sorted_desc[mid - 1]) + float(sorted_desc[mid]))


def _validate_margin_mode(margin_mode: Optional[str], *, default: str) -> str:
    eff = default if margin_mode is None else str(margin_mode).strip().lower()
    if eff not in VALID_MARGIN_MODES:
        raise ValueError(
            f"Unknown margin_mode={margin_mode!r}; expected one of {list(VALID_MARGIN_MODES)}"
        )
    return eff


def _validate_matryoshka_dim(matryoshka_dim: Optional[int], raw_dim: int) -> int:
    if raw_dim <= 0:
        raise ValueError(f"Embedding dimension must be positive (got {raw_dim})")
    if matryoshka_dim is None:
        return raw_dim
    m_dim = int(matryoshka_dim)
    if m_dim not in VALID_MATRYOSHKA_DIMS:
        raise ValueError(
            f"Unsupported matryoshka_dim={m_dim!r}; expected one of {list(VALID_MATRYOSHKA_DIMS)}"
        )
    if m_dim > raw_dim:
        raise ValueError(
            f"matryoshka_dim={m_dim} exceeds input embedding dimension {raw_dim}"
        )
    return m_dim


class System1DecisionHead:
    """Vectorized zero-decode System-1 triage head over MRL / SIGReg embeddings (`<1 ms` CPU).

    Implements the `meta-encoder-v1` + `EfficientJev` decision-head pattern in pure NumPy
    (zero `torch` imports, with pure-stdlib fallback) for `256d` FP16 MRL `EmbeddingGemma-2`
    or `128d` SIGReg vectors:
      - `"binary"`: calibrated `yes`/`no` routing with VoE / Sensor #2 dead-zone
        (`|s_pos - s_neg| < margin_floor` -> `"abstain"`).
      - `"choice"`: closed-set `2-26` option selection (brick-mount tier, domain routing,
        tool triage) with top1-top2 margin dead-zone abstention.
      - `"rank"`: ordered-score ranking over pre-encoded candidate prototypes (`Q @ P.T`)
        with optional Matryoshka (`128 / 256 / 512 / 768`) prefix truncation prior to L2
        re-normalization.
    """

    def __init__(
        self,
        *,
        margin_floor: float = DEFAULT_SYSTEM1_MARGIN_FLOOR,
        matryoshka_dim: Optional[int] = None,
        default_prototypes: Optional[Mapping[str, Any]] = None,
    ) -> None:
        mf = float(margin_floor)
        if not math.isfinite(mf) or mf < 0.0:
            raise ValueError(f"margin_floor must be finite and >= 0 (got {margin_floor!r})")
        if matryoshka_dim is not None and int(matryoshka_dim) not in VALID_MATRYOSHKA_DIMS:
            raise ValueError(
                f"Unsupported matryoshka_dim={matryoshka_dim!r}; expected one of {list(VALID_MATRYOSHKA_DIMS)}"
            )
        self._lock = threading.RLock()
        self.margin_floor: float = mf
        self.default_matryoshka_dim: Optional[int] = int(matryoshka_dim) if matryoshka_dim is not None else None
        # Registered prototype banks: bank_name -> (labels_tuple, raw_array_or_rows, raw_dim, is_fp16)
        self._banks: dict[str, tuple[tuple[str, ...], Any, int, bool]] = {}
        if default_prototypes is not None:
            self.register_prototypes("default", default_prototypes)

    @staticmethod
    def _coerce_prototypes_raw(
        prototypes: Any,
        labels: Optional[Sequence[str]] = None,
    ) -> tuple[tuple[str, ...], Any, int]:
        if isinstance(prototypes, Mapping):
            if not prototypes:
                raise ValueError("prototypes mapping must be non-empty")
            lbls = tuple(str(k) for k in prototypes.keys())
            rows = list(prototypes.values())
        else:
            np_mod = _get_numpy()
            if np_mod is not None:
                arr = np_mod.asarray(prototypes, dtype=np_mod.float32)
                if arr.ndim == 1:
                    arr = arr[None, :]
                elif arr.ndim != 2:
                    raise ValueError(f"prototypes array must be 2D [K, D] (got shape {arr.shape})")
                k_rows, raw_dim = int(arr.shape[0]), int(arr.shape[1])
                if k_rows == 0 or raw_dim == 0:
                    raise ValueError(f"prototypes array must be non-empty (got shape {arr.shape})")
                lbls = tuple(str(x) for x in labels) if labels is not None else tuple(f"opt_{i}" for i in range(k_rows))
                if len(lbls) != k_rows:
                    raise ValueError(f"labels length ({len(lbls)}) must match prototypes rows ({k_rows})")
                return lbls, arr, raw_dim
            rows = _coerce_2d_rows_py(prototypes)
            lbls = tuple(str(x) for x in labels) if labels is not None else tuple(f"opt_{i}" for i in range(len(rows)))
            if len(lbls) != len(rows):
                raise ValueError(f"labels length ({len(lbls)}) must match prototypes rows ({len(rows)})")

        np_mod = _get_numpy()
        if np_mod is not None:
            arr = np_mod.asarray(rows, dtype=np_mod.float32)
            if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
                raise ValueError(f"prototypes must form a non-empty 2D [K, D] matrix (got shape {arr.shape})")
            return lbls, arr, int(arr.shape[1])

        py_rows = _coerce_2d_rows_py(rows)
        return lbls, py_rows, len(py_rows[0])

    @staticmethod
    def _prepare_unit_matrix_np(
        raw: Any,
        *,
        matryoshka_dim: Optional[int],
        np_mod: Any,
    ) -> tuple[Any, int]:
        arr = np_mod.asarray(raw, dtype=np_mod.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D embedding matrix (got shape {arr.shape})")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"Embedding matrix must be non-empty (got shape {arr.shape})")
        eff_dim = _validate_matryoshka_dim(matryoshka_dim, int(arr.shape[1]))
        if eff_dim < int(arr.shape[1]):
            arr = arr[:, :eff_dim]
        if not np_mod.all(np_mod.isfinite(arr)):
            raise ValueError("Embedding matrix contains non-finite values")
        norms = np_mod.linalg.norm(arr, axis=1, keepdims=True)
        unit = np_mod.ascontiguousarray(arr / np_mod.maximum(norms, 1e-12), dtype=np_mod.float32)
        return unit, eff_dim

    @staticmethod
    def _prepare_unit_matrix_py(
        raw: Any,
        *,
        matryoshka_dim: Optional[int],
    ) -> tuple[list[list[float]], int]:
        rows = _coerce_2d_rows_py(raw)
        raw_dim = len(rows[0])
        eff_dim = _validate_matryoshka_dim(matryoshka_dim, raw_dim)
        unit_rows: list[list[float]] = []
        for row in rows:
            sliced = row[:eff_dim]
            for v in sliced:
                if not math.isfinite(v):
                    raise ValueError("Embedding matrix contains non-finite values")
            nr = math.sqrt(sum(v * v for v in sliced))
            inv = 1.0 / max(nr, 1e-12)
            unit_rows.append([v * inv for v in sliced])
        return unit_rows, eff_dim

    def register_prototypes(
        self,
        bank_name: str,
        prototypes: Any,
        *,
        labels: Optional[Sequence[str]] = None,
        matryoshka_dim: Optional[int] = None,
        fp16: bool = True,
    ) -> dict[str, Any]:
        """Register a pre-encoded prototype bank (compact FP16 storage by default)."""
        bname = str(bank_name or "").strip()
        if not bname:
            raise ValueError("bank_name must be a non-empty string")
        lbls, raw_mat, raw_dim = self._coerce_prototypes_raw(prototypes, labels=labels)
        eff_dim = _validate_matryoshka_dim(matryoshka_dim, raw_dim)
        np_mod = _get_numpy()
        if np_mod is not None:
            unit_mat, eff_dim = self._prepare_unit_matrix_np(raw_mat, matryoshka_dim=matryoshka_dim, np_mod=np_mod)
            stored = np_mod.ascontiguousarray(unit_mat.astype(np_mod.float16 if fp16 else np_mod.float32))
            byte_size = int(stored.nbytes)
        else:
            stored, eff_dim = self._prepare_unit_matrix_py(raw_mat, matryoshka_dim=matryoshka_dim)
            byte_size = len(lbls) * eff_dim * (2 if fp16 else 4)
        with self._lock:
            self._banks[bname] = (lbls, stored, eff_dim, bool(fp16))
        return {
            "bank_name": bname,
            "num_prototypes": len(lbls),
            "labels": list(lbls),
            "dim": eff_dim,
            "fp16": bool(fp16),
            "bytes": byte_size,
        }

    def get_prototype_bank(self, bank_name: str) -> Optional[dict[str, Any]]:
        bname = str(bank_name or "").strip()
        with self._lock:
            entry = self._banks.get(bname)
            if entry is None:
                return None
            lbls, stored, dim, is_fp16 = entry
            return {
                "bank_name": bname,
                "labels": list(lbls),
                "num_prototypes": len(lbls),
                "dim": dim,
                "fp16": is_fp16,
                "bytes": int(stored.nbytes) if hasattr(stored, "nbytes") else len(lbls) * dim * (2 if is_fp16 else 4),
            }

    def decide_batch(
        self,
        queries: Any,
        prototypes: Optional[Any] = None,
        *,
        labels: Optional[Sequence[str]] = None,
        mode: str = "choice",
        margin_floor: Optional[float] = None,
        matryoshka_dim: Optional[int] = None,
        positive_label: str = "yes",
        negative_label: str = "no",
        bank_name: Optional[str] = None,
        margin_mode: Optional[str] = None,
        top_m: Optional[int] = None,
    ) -> list[System1Decision]:
        """Vectorized zero-decode System-1 triage across a batch of query embeddings (`Q @ P.T`).

        Margin modes:
          - `"top_m_vs_median"` (default for `mode="rank"`): `mean(top_m) - median(scores)`
            (Table 56 `HippocampalIndex-4M v3`, immune to multi-hop `top1 - top2` collapse).
          - `"top1_vs_top2"` (default for `mode="choice"` / `"binary"`, opt-in legacy for `"rank"`):
            `top1 - top2` (or `|s_pos - s_neg|` in `"binary"`).
        """
        t0 = time.perf_counter()
        eff_mode = str(mode or "choice").strip().lower()
        if eff_mode not in VALID_SYSTEM1_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {list(VALID_SYSTEM1_MODES)}")

        default_mm = DEFAULT_MARGIN_MODE if eff_mode == "rank" else "top1_vs_top2"
        eff_margin_mode = _validate_margin_mode(margin_mode, default=default_mm)
        if eff_mode == "binary":
            eff_margin_mode = "top1_vs_top2"

        eff_margin_floor = self.margin_floor if margin_floor is None else float(margin_floor)
        if not math.isfinite(eff_margin_floor) or eff_margin_floor < 0.0:
            raise ValueError(f"margin_floor must be finite and >= 0 (got {margin_floor!r})")

        eff_mrl = self.default_matryoshka_dim if matryoshka_dim is None else int(matryoshka_dim)
        if eff_mrl is not None and eff_mrl not in VALID_MATRYOSHKA_DIMS:
            raise ValueError(
                f"Unsupported matryoshka_dim={eff_mrl!r}; expected one of {list(VALID_MATRYOSHKA_DIMS)}"
            )

        # Resolve candidate prototypes
        if prototypes is not None:
            proto_labels, proto_raw, proto_dim = self._coerce_prototypes_raw(prototypes, labels=labels)
        else:
            bkey = str(bank_name or "default").strip()
            with self._lock:
                bank_entry = self._banks.get(bkey)
            if bank_entry is None:
                raise ValueError(
                    f"No prototypes provided and prototype bank {bkey!r} is not registered"
                )
            proto_labels, proto_raw, proto_dim, _ = bank_entry

        num_opts = len(proto_labels)
        if eff_mode == "binary":
            if num_opts != 2:
                raise ValueError(f"binary mode requires exactly 2 prototypes (got {num_opts})")
            pos_lbl = str(positive_label or "yes")
            neg_lbl = str(negative_label or "no")
            if pos_lbl in proto_labels and neg_lbl in proto_labels:
                pos_idx = proto_labels.index(pos_lbl)
                neg_idx = proto_labels.index(neg_lbl)
            else:
                pos_idx, neg_idx = 0, 1
                pos_lbl, neg_lbl = proto_labels[0], proto_labels[1]
        elif eff_mode == "choice":
            if not (MIN_CLOSED_SET_OPTIONS <= num_opts <= MAX_CLOSED_SET_OPTIONS):
                raise ValueError(
                    f"choice mode requires between {MIN_CLOSED_SET_OPTIONS} and {MAX_CLOSED_SET_OPTIONS} "
                    f"options (got {num_opts})"
                )
            pos_idx = neg_idx = -1
            pos_lbl = neg_lbl = ""
        else:
            if num_opts < 1:
                raise ValueError("rank mode requires at least 1 prototype")
            pos_idx = neg_idx = -1
            pos_lbl = neg_lbl = ""

        np_mod = _get_numpy()
        if np_mod is not None:
            q_unit, q_dim = self._prepare_unit_matrix_np(queries, matryoshka_dim=eff_mrl, np_mod=np_mod)
            p_unit, p_dim = self._prepare_unit_matrix_np(proto_raw, matryoshka_dim=eff_mrl, np_mod=np_mod)
            if q_dim != p_dim:
                raise ValueError(f"Query dim ({q_dim}) does not match prototype dim ({p_dim})")
            sim_mat = q_unit @ p_unit.T  # [B, K] exact cosine matrix
            scores_rows: list[list[float]] = sim_mat.tolist()
            order_rows: list[list[int]] = np_mod.argsort(-sim_mat, axis=1, kind="stable").tolist()
            eff_dim = q_dim
        else:
            q_unit_py, q_dim = self._prepare_unit_matrix_py(queries, matryoshka_dim=eff_mrl)
            p_unit_py, p_dim = self._prepare_unit_matrix_py(proto_raw, matryoshka_dim=eff_mrl)
            if q_dim != p_dim:
                raise ValueError(f"Query dim ({q_dim}) does not match prototype dim ({p_dim})")
            scores_rows = [[_py_dot(qv, pv) for pv in p_unit_py] for qv in q_unit_py]
            order_rows = [sorted(range(num_opts), key=lambda idx, r=row: (-r[idx], idx)) for row in scores_rows]
            eff_dim = q_dim

        batch_latency_ms = (time.perf_counter() - t0) * 1000.0
        decisions: list[System1Decision] = []
        floor_denom = max(eff_margin_floor * 2.5, 1e-6)
        abstain_denom = max(eff_margin_floor, 1e-6)

        for row_scores, row_order in zip(scores_rows, order_rows):
            score_map = {proto_labels[j]: row_scores[j] for j in range(num_opts)}
            ranking = tuple((proto_labels[j], row_scores[j]) for j in row_order)
            sorted_desc = [row_scores[j] for j in row_order]
            top_lbl = proto_labels[row_order[0]]
            top_sc = sorted_desc[0]
            second_sc = sorted_desc[1] if num_opts > 1 else 0.0
            med_sc = _compute_median_sorted_desc(sorted_desc)
            eff_top_m = min(max(1, int(top_m)) if top_m is not None else 1, num_opts)
            top_m_mean = sum(sorted_desc[:eff_top_m]) / float(eff_top_m)

            if eff_mode == "binary":
                s_pos = row_scores[pos_idx]
                s_neg = row_scores[neg_idx]
                signed_margin = s_pos - s_neg
                margin = abs(signed_margin)
                abstained = margin < eff_margin_floor
                if abstained:
                    dec_str = "abstain"
                    abstain_reason: Optional[str] = "margin_below_dead_zone"
                    conf = min(0.49, max(0.0, 0.45 * (margin / abstain_denom)))
                else:
                    dec_str = pos_lbl if signed_margin >= 0.0 else neg_lbl
                    abstain_reason = None
                    conf = max(0.51, min(1.0, 0.50 + 0.50 * min(1.0, margin / floor_denom)))
            else:
                if num_opts <= 1:
                    margin = top_sc
                elif eff_margin_mode == "top_m_vs_median":
                    margin = top_m_mean - med_sc
                else:
                    margin = top_sc - second_sc
                signed_margin = margin
                abstained = (num_opts > 1) and (margin < eff_margin_floor)
                if abstained:
                    dec_str = "abstain"
                    abstain_reason = "margin_below_dead_zone"
                    conf = min(0.49, max(0.0, 0.45 * (max(0.0, margin) / abstain_denom)))
                else:
                    dec_str = top_lbl
                    abstain_reason = None
                    conf = max(0.51, min(1.0, 0.50 + 0.50 * min(1.0, max(0.0, margin) / floor_denom)))

            decisions.append(
                System1Decision(
                    mode=eff_mode,
                    decision=dec_str,
                    abstained=abstained,
                    margin=margin,
                    signed_margin=signed_margin,
                    margin_floor=eff_margin_floor,
                    top_label=top_lbl,
                    top_score=top_sc,
                    second_score=second_sc,
                    scores=score_map,
                    ranking=ranking,
                    effective_dim=eff_dim,
                    confidence=conf,
                    abstain_reason=abstain_reason,
                    latency_ms=batch_latency_ms,
                    margin_mode=eff_margin_mode,
                    median_score=med_sc,
                    top_m_mean_score=top_m_mean,
                    top_m=eff_top_m,
                )
            )
        return decisions

    def decide(
        self,
        query: Any,
        prototypes: Optional[Any] = None,
        *,
        labels: Optional[Sequence[str]] = None,
        mode: str = "choice",
        margin_floor: Optional[float] = None,
        matryoshka_dim: Optional[int] = None,
        positive_label: str = "yes",
        negative_label: str = "no",
        bank_name: Optional[str] = None,
        margin_mode: Optional[str] = None,
        top_m: Optional[int] = None,
    ) -> System1Decision:
        """Single-query convenience wrapper around `decide_batch()`."""
        np_mod = _get_numpy()
        if np_mod is not None:
            q_arr = np_mod.asarray(query, dtype=np_mod.float32)
            if q_arr.ndim == 1:
                q_batch = q_arr[None, :]
            elif q_arr.ndim == 2 and q_arr.shape[0] == 1:
                q_batch = q_arr
            else:
                raise ValueError(f"decide() expects a single 1D query vector (got shape {q_arr.shape}); use decide_batch()")
        else:
            q_rows = _coerce_2d_rows_py(query)
            if len(q_rows) != 1:
                raise ValueError(f"decide() expects a single 1D query vector (got {len(q_rows)} rows); use decide_batch()")
            q_batch = q_rows
        return self.decide_batch(
            q_batch,
            prototypes=prototypes,
            labels=labels,
            mode=mode,
            margin_floor=margin_floor,
            matryoshka_dim=matryoshka_dim,
            positive_label=positive_label,
            negative_label=negative_label,
            bank_name=bank_name,
            margin_mode=margin_mode,
            top_m=top_m,
        )[0]

    def decide_binary(
        self,
        query: Any,
        positive_prototype: Any,
        negative_prototype: Any,
        *,
        margin_floor: Optional[float] = None,
        matryoshka_dim: Optional[int] = None,
        positive_label: str = "yes",
        negative_label: str = "no",
    ) -> System1Decision:
        """Binary `yes/no/abstain` System-1 triage against explicit positive/negative prototypes."""
        return self.decide(
            query,
            prototypes={positive_label: positive_prototype, negative_label: negative_prototype},
            mode="binary",
            margin_floor=margin_floor,
            matryoshka_dim=matryoshka_dim,
            positive_label=positive_label,
            negative_label=negative_label,
        )

    def decide_binary_batch(
        self,
        queries: Any,
        positive_prototype: Any,
        negative_prototype: Any,
        *,
        margin_floor: Optional[float] = None,
        matryoshka_dim: Optional[int] = None,
        positive_label: str = "yes",
        negative_label: str = "no",
    ) -> list[System1Decision]:
        """Batched binary `yes/no/abstain` System-1 triage against explicit positive/negative prototypes."""
        return self.decide_batch(
            queries,
            prototypes={positive_label: positive_prototype, negative_label: negative_prototype},
            mode="binary",
            margin_floor=margin_floor,
            matryoshka_dim=matryoshka_dim,
            positive_label=positive_label,
            negative_label=negative_label,
        )


# ---------------------------------------------------------------------------
# L1 Hippocampal Index & L1.5 SIGReg Dual-Channel Confidence-Gated Router
# ---------------------------------------------------------------------------

class HippocampalIndex:
    """In-memory L1 Hippocampal + L1.5 SIGReg Dual-Channel Confidence-Gated Brick Router.

    Features:
      - Deterministic Library of Congress call numbers (`domain/repo/subsystem/role/rev`).
      - Sub-ms pre-mount pruning via per-brick Bloom bitmasks (`O(1)` negative rejection).
      - BM25 + IDF-weighted exact symbol and file-header lexical scorer (Channel 1: L1 Symbol-IDF).
      - Optional compact 128-d FP16 (`256 B/brick`) isotropic `SIGReg` embeddings and
        pure-NumPy `<1 ms` CPU projector fallback (Channel 2: L1.5 SIGReg) solving the
        natural-language prose abstention blind spot while preserving 100% distractor blocking.
      - 2-hop AST/import neighbor boost with hub-degree normalization.
      - Hebbian co-activation graph (`record_coactivation`) strengthening useful
        co-mounted bricks and demoting distractor bricks.
      - Epigenetic salience boost/decay, DNA methylation (`mark_stale(file_path)`), and
        deterministic `canonical_ast_hash` cosmetic-vs-semantic CoW staleness gating.
      - Sensor #2 (`route_with_confidence`) & Dual-Channel Gate (`route_dual_channel` / `query`).
    """

    def __init__(
        self,
        *,
        confidence_config: Optional[RouterConfidenceConfig] = None,
        sigreg_projector: Optional[SIGRegProjector] = None,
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
        self._sigreg_projector: Optional[SIGRegProjector] = sigreg_projector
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

        # Lightweight contiguous float32 cache for single-chunk SIGReg brick scoring (<0.1 ms)
        self._sigreg_cache_dirty: bool = True
        self._sigreg_single_ids: list[str] = []
        self._sigreg_single_mat: Any = None
        self._sigreg_single_dim: int = 0
        self._sigreg_multi_ids: list[str] = []
        self._sigreg_py_single_rows: list[tuple[str, list[float]]] = []
        self._system1_head: System1DecisionHead = System1DecisionHead(
            margin_floor=self.confidence_config.sigreg_margin_threshold
        )

    # --- Configuration & L1.5 SIGReg Projector ---

    @property
    def system1_head(self) -> System1DecisionHead:
        return self._system1_head

    def set_confidence_config(self, config: RouterConfidenceConfig) -> None:
        with self._lock:
            self.confidence_config = config
            self._system1_head.margin_floor = float(config.sigreg_margin_threshold)

    @property
    def sigreg_projector(self) -> Optional[SIGRegProjector]:
        with self._lock:
            return self._sigreg_projector

    def attach_sigreg_projector(self, projector: SIGRegProjector | str | Path) -> SIGRegProjector:
        """Attach a `SIGRegProjector` instance or load one from `.npz` / `.pt`."""
        loaded = projector if isinstance(projector, SIGRegProjector) else SIGRegProjector.from_checkpoint(projector)
        with self._lock:
            self._sigreg_projector = loaded
        return loaded

    def _invalidate_sigreg_cache_unlocked(self) -> None:
        self._sigreg_cache_dirty = True
        self._sigreg_single_ids = []
        self._sigreg_single_mat = None
        self._sigreg_single_dim = 0
        self._sigreg_multi_ids = []
        self._sigreg_py_single_rows = []

    def _pack_brick_embedding_unlocked(
        self,
        sigreg_embedding: Optional[Any],
        raw_nope_k: Optional[Any],
        sigreg_dtype: str,
    ) -> tuple[Optional[bytes], int, int, str]:
        if sigreg_embedding is not None:
            return pack_sigreg_embedding(sigreg_embedding, dtype=sigreg_dtype, normalize=True)
        if raw_nope_k is not None:
            if self._sigreg_projector is None:
                raise ValueError(
                    "raw_nope_k was provided without an attached SIGRegProjector; call attach_sigreg_projector() first"
                )
            proj = self._sigreg_projector.encode(raw_nope_k, normalize=True)
            return pack_sigreg_embedding(proj, dtype=sigreg_dtype, normalize=False)
        return None, 0, 0, str(sigreg_dtype or "float16")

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
        sigreg_embedding: Optional[Any] = None,
        raw_nope_k: Optional[Any] = None,
        sigreg_dtype: str = "float16",
        canonical_ast_sha: Optional[str] = None,
        pinned_anchors: Optional[Sequence[str]] = None,
        auto_pin_anchors: bool = True,
    ) -> BrickRecord:
        """Register or refresh a brick in the L1 Hippocampal Index (clears stale methylation).

        Optionally stores a compact L2-normalized `SIGReg` embedding (`256 B/brick` in FP16
        for `D=128`), either directly via `sigreg_embedding` or projected on-the-fly from
        `raw_nope_k` (`[768]` or `[M, 768]`) using the attached `SIGRegProjector`.
        """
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
            preserved_recon = existing.recall_reconsolidation_count if existing is not None else 0
            eff_content_sha = str(content_sha or "")

            sr_bytes, sr_dim, sr_chunks, sr_dtype = self._pack_brick_embedding_unlocked(
                sigreg_embedding, raw_nope_k, sigreg_dtype
            )
            if (
                sr_bytes is None
                and existing is not None
                and existing.has_sigreg_embedding
                and eff_content_sha
                and eff_content_sha == existing.content_sha
            ):
                sr_bytes = existing.sigreg_embedding
                sr_dim = existing.sigreg_dim
                sr_chunks = existing.sigreg_chunks
                sr_dtype = existing.sigreg_dtype

            if existing is not None:
                self._remove_brick_stats_unlocked(existing)

            eff_salience = (
                self._clamp_salience(float(salience))
                if salience is not None
                else self._clamp_salience(preserved_salience)
            )
            merged_claims = preserved_claims | {str(c).strip() for c in linked_claim_ids if str(c or "").strip()}
            eff_ast_sha = (
                str(canonical_ast_sha)
                if canonical_ast_sha is not None
                else (existing.canonical_ast_sha if (existing is not None and eff_content_sha and eff_content_sha == existing.content_sha) else "")
            )
            anchor_list: list[str] = []
            seen_anchors: set[str] = set()
            if pinned_anchors:
                for raw_a in pinned_anchors:
                    tok = str(raw_a or "").strip()
                    if tok and tok not in seen_anchors:
                        seen_anchors.add(tok)
                        anchor_list.append(tok)
            if auto_pin_anchors:
                extracted = extract_temporal_anchors(
                    [*norm_files, *norm_headers, body_text, eff_content_sha]
                )
                for tok in extracted:
                    if tok not in seen_anchors:
                        seen_anchors.add(tok)
                        anchor_list.append(tok)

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
                content_sha=eff_content_sha,
                updated_at=time.time(),
                sigreg_embedding=sr_bytes,
                sigreg_dim=sr_dim,
                sigreg_chunks=sr_chunks,
                sigreg_dtype=sr_dtype,
                canonical_ast_sha=eff_ast_sha,
                pinned_anchors=tuple(anchor_list),
                recall_reconsolidation_count=preserved_recon,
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
            self._invalidate_sigreg_cache_unlocked()
            return rec

    def set_brick_sigreg_embedding(
        self,
        brick_id: str,
        embedding: Optional[Any] = None,
        *,
        raw_nope_k: Optional[Any] = None,
        dtype: str = "float16",
    ) -> BrickRecord:
        """Attach or update a compact L2-normalized SIGReg embedding on an indexed brick."""
        bid = str(brick_id or "").strip()
        with self._lock:
            rec = self._bricks.get(bid)
            if rec is None:
                raise KeyError(f"Unknown brick_id: {bid!r}")
            sr_bytes, sr_dim, sr_chunks, sr_dtype = self._pack_brick_embedding_unlocked(
                embedding, raw_nope_k, dtype
            )
            if sr_bytes is None:
                raise ValueError("Must supply either `embedding` or `raw_nope_k`")
            rec.sigreg_embedding = sr_bytes
            rec.sigreg_dim = sr_dim
            rec.sigreg_chunks = sr_chunks
            rec.sigreg_dtype = sr_dtype
            rec.updated_at = time.time()
            self._invalidate_sigreg_cache_unlocked()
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
            self._invalidate_sigreg_cache_unlocked()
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

    def apply_homeostatic_sleep_downscaling(
        self,
        target_mean_salience: float = DEFAULT_SHY_TARGET_MEAN_SALIENCE,
        decay_rate: float = DEFAULT_SHY_DECAY_RATE,
        min_salience: float = 0.1,
        max_salience: float = 3.0,
        protected_ids: Sequence[str] = (),
        *,
        edge_decay_rate: Optional[float] = None,
        edge_prune_threshold: float = DEFAULT_SHY_EDGE_PRUNE_THRESHOLD,
        max_total_edge_weight: Optional[float] = None,
    ) -> dict[str, Any]:
        """Apply SHY (Tononi & Cirelli 2014) homeostatic sleep downscaling & renormalization.

        Prevents unbounded salience ceiling saturation (`3.0`) and Hebbian hub runaway across
        30+ context wraps while preserving:
          - Strict relative rank ordering among adjustable bricks,
          - Pinned/protected roots in `protected_ids` (never downscaled or moved),
          - Bounded mean salience (`target_mean_salience`) via water-filling multiplicative
            renormalization inside `[min_salience, max_salience]`, and
          - Multiplicative Hebbian co-activation edge downscaling, weak-edge pruning below
            `edge_prune_threshold`, and optional total L1 edge budget (`max_total_edge_weight`).
        """
        target_mean = float(target_mean_salience)
        decay = float(decay_rate)
        lo_sal = float(min_salience)
        hi_sal = float(max_salience)
        eff_edge_decay = decay if edge_decay_rate is None else float(edge_decay_rate)
        prune_eps = float(edge_prune_threshold)

        if not math.isfinite(lo_sal) or lo_sal <= 0.0:
            raise ValueError(f"min_salience must be finite and > 0 (got {min_salience!r})")
        if not math.isfinite(hi_sal) or hi_sal < lo_sal:
            raise ValueError(
                f"max_salience must be finite and >= min_salience (got {max_salience!r} vs {min_salience!r})"
            )
        if not math.isfinite(target_mean) or not (lo_sal <= target_mean <= hi_sal):
            raise ValueError(
                f"target_mean_salience must lie in [min_salience, max_salience] "
                f"(got {target_mean_salience!r} outside [{lo_sal}, {hi_sal}])"
            )
        if not math.isfinite(decay) or not (0.0 < decay <= 1.0):
            raise ValueError(f"decay_rate must be in (0, 1] (got {decay_rate!r})")
        if not math.isfinite(eff_edge_decay) or not (0.0 < eff_edge_decay <= 1.0):
            raise ValueError(f"edge_decay_rate must be in (0, 1] (got {edge_decay_rate!r})")
        if not math.isfinite(prune_eps) or prune_eps < 0.0:
            raise ValueError(f"edge_prune_threshold must be >= 0 (got {edge_prune_threshold!r})")
        if max_total_edge_weight is not None:
            w_cap = float(max_total_edge_weight)
            if not math.isfinite(w_cap) or w_cap <= 0.0:
                raise ValueError(
                    f"max_total_edge_weight must be finite and > 0 (got {max_total_edge_weight!r})"
                )
        else:
            w_cap = None

        protected_set = {str(b).strip() for b in protected_ids if str(b or "").strip()}

        with self._lock:
            all_bricks = list(self._bricks.values())
            n_total = len(all_bricks)
            protected_present = sorted(r.brick_id for r in all_bricks if r.brick_id in protected_set)
            adjustable = [r for r in all_bricks if r.brick_id not in protected_set]

            if n_total > 0:
                all_before = [float(r.salience) for r in all_bricks]
                mean_before = sum(all_before) / float(n_total)
                max_before = max(all_before)
                gini_before = compute_salience_gini(all_before)
            else:
                mean_before = 0.0
                max_before = 0.0
                gini_before = 0.0

            if adjustable:
                adj_before = [max(1e-9, float(r.salience)) for r in adjustable]
                unprot_mean_before = sum(adj_before) / float(len(adj_before))
                # Strictly order-preserving sleep relaxation (identity when decay == 1.0)
                # keeps extreme hubs from pinning at `max_salience` across 30+ wraps.
                relaxed = [s ** decay for s in adj_before]
                relaxed_mean = sum(relaxed) / float(len(relaxed))
                scale = target_mean / relaxed_mean if relaxed_mean > 0.0 else 1.0

                # Exact water-filling multiplicative renormalization inside [lo_sal, hi_sal]
                if all(lo_sal <= scale * v <= hi_sal for v in relaxed):
                    eff_scale = scale
                else:
                    s_lo = 0.0
                    min_rel = min(relaxed)
                    s_hi = max(scale, (hi_sal / min_rel) if min_rel > 0.0 else 1.0)
                    for _ in range(60):
                        mid = 0.5 * (s_lo + s_hi)
                        m_val = sum(max(lo_sal, min(hi_sal, mid * v)) for v in relaxed) / float(len(relaxed))
                        if m_val < target_mean:
                            s_lo = mid
                        else:
                            s_hi = mid
                    eff_scale = 0.5 * (s_lo + s_hi)

                for rec, v in zip(adjustable, relaxed):
                    rec.salience = max(lo_sal, min(hi_sal, eff_scale * v))
                unprot_after = [float(r.salience) for r in adjustable]
                unprot_mean_after = sum(unprot_after) / float(len(adjustable))
                unprot_gini_after = compute_salience_gini(unprot_after)
            else:
                eff_scale = 1.0
                unprot_mean_before = 0.0
                unprot_mean_after = 0.0
                unprot_gini_after = 0.0

            if n_total > 0:
                all_after = [float(r.salience) for r in all_bricks]
                mean_after = sum(all_after) / float(n_total)
                max_after = max(all_after)
                gini_after = compute_salience_gini(all_after)
            else:
                mean_after = 0.0
                max_after = 0.0
                gini_after = 0.0

            # Multiplicative sleep downscaling + weak-edge pruning on Hebbian co-activation graph
            edges_before = len(self._hebbian_edges)
            total_edge_before = sum(abs(float(w)) for w in self._hebbian_edges.values())
            pruned_pairs: list[tuple[str, str]] = []

            for pair, w in list(self._hebbian_edges.items()):
                a, b = pair
                if a in protected_set and b in protected_set:
                    continue
                w_new = float(w) * eff_edge_decay
                if abs(w_new) < prune_eps:
                    pruned_pairs.append(pair)
                else:
                    self._hebbian_edges[pair] = max(-1.0, min(2.0, w_new))

            for pair in pruned_pairs:
                self._hebbian_edges.pop(pair, None)
                a, b = pair
                if a in self._hebbian_adj:
                    self._hebbian_adj[a].discard(b)
                    if not self._hebbian_adj[a]:
                        self._hebbian_adj.pop(a, None)
                if b in self._hebbian_adj:
                    self._hebbian_adj[b].discard(a)
                    if not self._hebbian_adj[b]:
                        self._hebbian_adj.pop(b, None)

            if w_cap is not None and self._hebbian_edges:
                prot_l1 = sum(
                    abs(float(w))
                    for (a, b), w in self._hebbian_edges.items()
                    if a in protected_set and b in protected_set
                )
                unprot_pairs = [
                    pair
                    for pair in self._hebbian_edges
                    if not (pair[0] in protected_set and pair[1] in protected_set)
                ]
                unprot_l1 = sum(abs(float(self._hebbian_edges[p])) for p in unprot_pairs)
                rem_budget = max(0.0, w_cap - prot_l1)
                if unprot_l1 > rem_budget:
                    edge_renorm = (rem_budget / unprot_l1) if unprot_l1 > 0.0 else 0.0
                    extra_pruned: list[tuple[str, str]] = []
                    for pair in unprot_pairs:
                        w_scaled = float(self._hebbian_edges[pair]) * edge_renorm
                        if abs(w_scaled) < prune_eps:
                            extra_pruned.append(pair)
                        else:
                            self._hebbian_edges[pair] = w_scaled
                    for pair in extra_pruned:
                        self._hebbian_edges.pop(pair, None)
                        a, b = pair
                        if a in self._hebbian_adj:
                            self._hebbian_adj[a].discard(b)
                            if not self._hebbian_adj[a]:
                                self._hebbian_adj.pop(a, None)
                        if b in self._hebbian_adj:
                            self._hebbian_adj[b].discard(a)
                            if not self._hebbian_adj[b]:
                                self._hebbian_adj.pop(b, None)
                    pruned_pairs.extend(extra_pruned)

            edges_after = len(self._hebbian_edges)
            total_edge_after = sum(abs(float(w)) for w in self._hebbian_edges.values())
            max_edge_after = max((abs(float(w)) for w in self._hebbian_edges.values()), default=0.0)
            pinned_anchors_total = sum(len(r.pinned_anchors) for r in all_bricks)

            return {
                "brick_count": n_total,
                "scaled_brick_count": len(adjustable),
                "protected_brick_ids": protected_present,
                "target_mean_salience": round(target_mean, 6),
                "decay_rate": round(decay, 6),
                "scale_factor": round(eff_scale, 6),
                "mean_salience_before": round(mean_before, 6),
                "mean_salience_after": round(mean_after, 6),
                "unprotected_mean_salience_before": round(unprot_mean_before, 6),
                "unprotected_mean_salience_after": round(unprot_mean_after, 6),
                "max_salience_before": round(max_before, 6),
                "max_salience_after": round(max_after, 6),
                "salience_gini_before": gini_before,
                "salience_gini_after": gini_after,
                "unprotected_salience_gini_after": unprot_gini_after,
                "pinned_anchors_total": pinned_anchors_total,
                "hub_ratio_before": round(max_before / mean_before, 6) if mean_before > 0.0 else 0.0,
                "hub_ratio_after": round(max_after / mean_after, 6) if mean_after > 0.0 else 0.0,
                "edges_before": edges_before,
                "edges_after": edges_after,
                "edges_pruned": len(pruned_pairs),
                "total_edge_weight_before": round(total_edge_before, 6),
                "total_edge_weight_after": round(total_edge_after, 6),
                "max_edge_weight_after": round(max_edge_after, 6),
            }

    def reconsolidate_on_recall(
        self,
        brick_id: str,
        *,
        surprise_kind: str,
        salience_boost: float = DEFAULT_RECONSOLIDATION_BOOST,
        max_salience: Optional[float] = None,
        salience_ceiling_ratio: float = DEFAULT_RECONSOLIDATION_CEILING_RATIO,
        coactivated_brick_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        """REALM-style bounded post-retrieval reconsolidation obeying the grounded-surprise firewall.

        When an active (non-methylated) brick is retrieved and verified useful by a grounded
        external signal (`VALID_SURPRISE_KINDS`), grants a diminishing-returns homeostatic
        salience refresh strictly below the ceiling so active long-term truths resist premature
        SHY pruning without causing ceiling saturation. Refuses ungrounded signals and stale bricks.
        """
        kind = str(surprise_kind or "").strip().lower()
        if kind not in VALID_SURPRISE_KINDS:
            raise ValueError(
                f"Ungrounded or unknown surprise_kind {surprise_kind!r}; "
                f"must be one of {list(VALID_SURPRISE_KINDS)}"
            )
        boost = float(salience_boost)
        if not math.isfinite(boost) or boost <= 0.0:
            raise ValueError(f"salience_boost must be finite and > 0 (got {salience_boost!r})")
        ceil_ratio = float(salience_ceiling_ratio)
        if not math.isfinite(ceil_ratio) or not (0.1 <= ceil_ratio <= 0.98):
            raise ValueError(
                f"salience_ceiling_ratio must be in [0.1, 0.98] (got {salience_ceiling_ratio!r})"
            )

        bid = str(brick_id or "").strip()
        with self._lock:
            rec = self._bricks.get(bid)
            if rec is None:
                raise KeyError(f"Unknown brick_id: {bid!r}")
            if rec.methylated:
                return {
                    "brick_id": bid,
                    "reconsolidated": False,
                    "reason": "brick_methylated_stale",
                    "surprise_kind": kind,
                    "salience_before": round(rec.salience, 6),
                    "salience_after": round(rec.salience, 6),
                    "salience_delta": 0.0,
                    "pinned_anchors_preserved": len(rec.pinned_anchors),
                    "recall_reconsolidation_count": rec.recall_reconsolidation_count,
                }

            default_cap = self.salience_min + (self.salience_max - self.salience_min) * ceil_ratio
            eff_cap = min(self.salience_max, float(max_salience)) if max_salience is not None else default_cap
            if not math.isfinite(eff_cap) or eff_cap <= self.salience_min:
                raise ValueError(f"max_salience must be > salience_min (got {max_salience!r})")

            sal_before = float(rec.salience)
            headroom = max(0.0, eff_cap - sal_before)
            eff_delta = min(boost, headroom * 0.5) if headroom > 0.0 else 0.0
            rec.salience = self._clamp_salience(min(eff_cap, sal_before + eff_delta))
            rec.success_hits += 1
            rec.recall_reconsolidation_count += 1
            rec.updated_at = time.time()

            # Optional bounded co-activation refresh for verified active partners (never methylated)
            refreshed_edges: dict[str, float] = {}
            for nb_raw in coactivated_brick_ids:
                nb = str(nb_raw or "").strip()
                if not nb or nb == bid:
                    continue
                nb_rec = self._bricks.get(nb)
                if nb_rec is None or nb_rec.methylated:
                    continue
                pair = (bid, nb) if bid < nb else (nb, bid)
                cur_w = float(self._hebbian_edges.get(pair, 0.0))
                edge_cap = 1.80
                edge_headroom = max(0.0, edge_cap - cur_w)
                nxt_w = min(edge_cap, cur_w + min(0.10, edge_headroom * 0.35))
                self._hebbian_edges[pair] = nxt_w
                self._hebbian_adj.setdefault(bid, set()).add(nb)
                self._hebbian_adj.setdefault(nb, set()).add(bid)
                refreshed_edges[f"{pair[0]}<->{pair[1]}"] = round(nxt_w, 6)

            return {
                "brick_id": bid,
                "reconsolidated": True,
                "reason": "verified_recall_refresh",
                "surprise_kind": kind,
                "salience_before": round(sal_before, 6),
                "salience_after": round(rec.salience, 6),
                "salience_delta": round(rec.salience - sal_before, 6),
                "salience_cap": round(eff_cap, 6),
                "pinned_anchors_preserved": len(rec.pinned_anchors),
                "recall_reconsolidation_count": rec.recall_reconsolidation_count,
                "refreshed_edges": refreshed_edges,
            }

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

            if touched_ids:
                self._invalidate_sigreg_cache_unlocked()
            unaffected = sum(1 for bid in self._bricks if bid not in touched_ids)
            return StaleInvalidationResult(
                file_path=norm_fp,
                invalidated_brick_ids=tuple(touched_ids),
                stale_claim_ids=tuple(flagged_claims),
                unaffected_brick_count=unaffected,
            )

    def mark_stale_if_semantic(
        self,
        file_path: str,
        pre_source: str,
        post_source: str,
        *,
        lang: str = "python",
        reason: str = "semantic_edit",
        strip_docstrings: bool = True,
        alpha_rename_locals: bool = True,
    ) -> tuple[bool, Optional[StaleInvalidationResult]]:
        """Cosmetic-vs-semantic CoW staleness gate via `canonical_ast_hash`.

        Returns `(False, None)` without methylating any brick when the edit is
        purely cosmetic (comments, whitespace, docstrings, or local variable
        renaming); otherwise runs `mark_stale(file_path)` and returns `(True, result)`.
        """
        if is_cosmetic_edit(
            pre_source,
            post_source,
            lang=lang,
            strip_docstrings=strip_docstrings,
            alpha_rename_locals=alpha_rename_locals,
        ):
            return False, None
        return True, self.mark_stale(file_path, reason=reason)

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
            self._invalidate_sigreg_cache_unlocked()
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

    # --- L1.5 SIGReg Cosine Scoring Engine ---

    def _resolve_query_sigreg_vec_unlocked(
        self,
        query_embedding: Optional[Any],
        query_nope_k: Optional[Any],
    ) -> Any:
        """Resolve an L2-normalized 1D query vector in SIGReg space (or None if unavailable)."""
        raw_vec: Any = None
        if query_embedding is not None:
            raw_vec = query_embedding
        elif query_nope_k is not None:
            if self._sigreg_projector is None:
                return None
            raw_vec = self._sigreg_projector.encode(query_nope_k, normalize=True)
        else:
            return None

        np_mod = _get_numpy()
        if np_mod is not None:
            arr = np_mod.asarray(raw_vec, dtype=np_mod.float32).reshape(-1)
            if arr.size == 0 or not np_mod.all(np_mod.isfinite(arr)):
                return None
            norm = float(np_mod.linalg.norm(arr))
            if norm <= 1e-12:
                return None
            return arr / norm

        rows = _coerce_2d_rows_py(raw_vec)
        vec = rows[0]
        if not vec or any(not math.isfinite(v) for v in vec):
            return None
        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 1e-12:
            return None
        inv = 1.0 / norm
        return [v * inv for v in vec]

    def _rebuild_sigreg_cache_unlocked(self) -> None:
        """Rebuild contiguous float32 (or normalized stdlib) cache for active SIGReg bricks."""
        np_mod = _get_numpy()
        self._sigreg_single_ids = []
        self._sigreg_single_mat = None
        self._sigreg_single_dim = 0
        self._sigreg_multi_ids = []
        self._sigreg_py_single_rows = []

        if np_mod is None:
            for bid, rec in self._bricks.items():
                if rec.methylated or not rec.has_sigreg_embedding:
                    continue
                if rec.sigreg_chunks == 1:
                    row = rec.get_sigreg_vectors()[0]
                    rn = math.sqrt(sum(v * v for v in row))
                    inv = 1.0 / max(rn, 1e-12)
                    self._sigreg_py_single_rows.append((bid, [v * inv for v in row]))
                else:
                    self._sigreg_multi_ids.append(bid)
            self._sigreg_cache_dirty = False
            return

        single_rows: list[Any] = []
        target_dim: Optional[int] = None
        for bid, rec in self._bricks.items():
            if rec.methylated or not rec.has_sigreg_embedding:
                continue
            if rec.sigreg_chunks == 1:
                if target_dim is None:
                    target_dim = rec.sigreg_dim
                if rec.sigreg_dim == target_dim:
                    v = rec.get_sigreg_vectors()[0]
                    self._sigreg_single_ids.append(bid)
                    single_rows.append(v)
                else:
                    self._sigreg_multi_ids.append(bid)
            else:
                self._sigreg_multi_ids.append(bid)

        if single_rows and target_dim is not None:
            mat = np_mod.ascontiguousarray(np_mod.stack(single_rows, axis=0), dtype=np_mod.float32)
            norms = np_mod.linalg.norm(mat, axis=1, keepdims=True)
            self._sigreg_single_mat = mat / np_mod.maximum(norms, 1e-12)
            self._sigreg_single_dim = target_dim
        self._sigreg_cache_dirty = False

    @staticmethod
    def _aggregate_chunk_cosines(sims: Sequence[float], agg: str) -> float:
        if not sims:
            return 0.0
        if len(sims) == 1:
            return float(sims[0])
        if agg == "max":
            return float(max(sims))
        if agg == "mean":
            return float(sum(sims) / len(sims))
        # Default "top2": mean of top-2 chunk cosines (matches exp1_multidomain_sigreg.py)
        ordered = sorted(sims, reverse=True)
        return float(0.5 * (ordered[0] + ordered[1]))

    def _score_sigreg_unlocked(
        self,
        q_vec: Any,
        *,
        include_stale: bool = False,
        shelf_filter: str = "",
        chunk_agg: str = DEFAULT_SIGREG_CHUNK_AGG,
    ) -> list[tuple[str, float]]:
        """Score all eligible bricks with SIGReg embeddings against L2-normalized `q_vec`."""
        agg = chunk_agg if chunk_agg in VALID_SIGREG_CHUNK_AGGS else DEFAULT_SIGREG_CHUNK_AGG
        np_mod = _get_numpy()
        scored: list[tuple[str, float]] = []

        if np_mod is not None and not include_stale and not shelf_filter:
            if self._sigreg_cache_dirty:
                self._rebuild_sigreg_cache_unlocked()
            q_dim = int(q_vec.shape[0])
            if self._sigreg_single_mat is not None and self._sigreg_single_dim == q_dim:
                sims = self._sigreg_single_mat @ q_vec
                for bid, sc in zip(self._sigreg_single_ids, sims.tolist()):
                    scored.append((bid, float(sc)))
            for bid in self._sigreg_multi_ids:
                rec = self._bricks.get(bid)
                if rec is None or rec.methylated or not rec.has_sigreg_embedding or rec.sigreg_dim != q_dim:
                    continue
                vecs = rec.get_sigreg_vectors()
                norms = np_mod.linalg.norm(vecs, axis=1, keepdims=True)
                vecs = vecs / np_mod.maximum(norms, 1e-12)
                c_sims = (vecs @ q_vec).tolist()
                scored.append((bid, self._aggregate_chunk_cosines(c_sims, agg)))
        elif np_mod is not None:
            q_dim = int(q_vec.shape[0])
            for bid, rec in self._bricks.items():
                if not include_stale and rec.methylated:
                    continue
                if shelf_filter:
                    canon = rec.call_number.canonical
                    if canon != shelf_filter and not canon.startswith(shelf_filter + "/"):
                        continue
                if not rec.has_sigreg_embedding or rec.sigreg_dim != q_dim:
                    continue
                vecs = rec.get_sigreg_vectors()
                norms = np_mod.linalg.norm(vecs, axis=1, keepdims=True)
                vecs = vecs / np_mod.maximum(norms, 1e-12)
                c_sims = (vecs @ q_vec).tolist()
                scored.append((bid, self._aggregate_chunk_cosines(c_sims, agg)))
        elif not include_stale and not shelf_filter:
            if self._sigreg_cache_dirty:
                self._rebuild_sigreg_cache_unlocked()
            q_dim = len(q_vec)
            dot_fn = _PY_DOT if _PY_DOT is not None else _py_dot
            for bid, row in self._sigreg_py_single_rows:
                if len(row) == q_dim:
                    scored.append((bid, float(dot_fn(q_vec, row))))
            for bid in self._sigreg_multi_ids:
                rec = self._bricks.get(bid)
                if rec is None or rec.methylated or not rec.has_sigreg_embedding or rec.sigreg_dim != q_dim:
                    continue
                rows = rec.get_sigreg_vectors()
                c_sims_m: list[float] = []
                for row in rows:
                    rn = math.sqrt(dot_fn(row, row))
                    inv = 1.0 / max(rn, 1e-12)
                    c_sims_m.append(float(dot_fn(q_vec, row)) * inv)
                scored.append((bid, self._aggregate_chunk_cosines(c_sims_m, agg)))
        else:
            q_dim = len(q_vec)
            dot_fn = _PY_DOT if _PY_DOT is not None else _py_dot
            for bid, rec in self._bricks.items():
                if not include_stale and rec.methylated:
                    continue
                if shelf_filter:
                    canon = rec.call_number.canonical
                    if canon != shelf_filter and not canon.startswith(shelf_filter + "/"):
                        continue
                if not rec.has_sigreg_embedding or rec.sigreg_dim != q_dim:
                    continue
                rows = rec.get_sigreg_vectors()
                c_sims: list[float] = []
                for row in rows:
                    rn = math.sqrt(dot_fn(row, row))
                    inv = 1.0 / max(rn, 1e-12)
                    c_sims.append(float(dot_fn(q_vec, row)) * inv)
                scored.append((bid, self._aggregate_chunk_cosines(c_sims, agg)))

        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored

    def score_sigreg_candidates(
        self,
        *,
        query_embedding: Optional[Any] = None,
        query_nope_k: Optional[Any] = None,
        include_stale: bool = False,
        shelf_prefix: Optional[str] = None,
        chunk_agg: Optional[str] = None,
    ) -> list[tuple[str, float]]:
        """Public helper returning `(brick_id, cosine_sim)` sorted descending in SIGReg space."""
        shelf_filter = str(shelf_prefix or "").strip().lower().rstrip("/")
        with self._lock:
            q_vec = self._resolve_query_sigreg_vec_unlocked(query_embedding, query_nope_k)
            if q_vec is None:
                return []
            agg = str(chunk_agg or self.confidence_config.sigreg_chunk_agg)
            return self._score_sigreg_unlocked(
                q_vec,
                include_stale=include_stale,
                shelf_filter=shelf_filter,
                chunk_agg=agg,
            )

    def _route_idf_unlocked(
        self,
        query: str,
        *,
        cfg: RouterConfidenceConfig,
        eff_max_k: int,
        include_stale: bool,
        shelf_filter: str,
        allow_cluster: bool,
        t0: float,
    ) -> RouteDecision:
        """Internal Channel 1 (`L1 Symbol-IDF`) routing funnel (caller holds `self._lock`)."""
        q_tokens, q_exact = tokenize_identifiers(query)
        q_unique_tokens = list(dict.fromkeys(q_tokens))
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
                channel_used="abstain",
            )

        avgdl = max(1.0, self._total_doc_len / float(total_bricks))
        term_idf: dict[str, float] = {}
        for tok in q_unique_tokens:
            df = self._df.get(tok, 0)
            if df > 0:
                term_idf[tok] = math.log(1.0 + (total_bricks - df + 0.5) / (df + 0.5))
            else:
                term_idf[tok] = 0.0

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
                channel_used="abstain",
            )

        # Stage 3: 2-hop AST/Import neighbor boost + Hebbian co-activation boost
        top_seeds = sorted(lexical_scores.items(), key=lambda kv: kv[1], reverse=True)[:8]
        ast_boosts: dict[str, float] = {}
        hebbian_boosts: dict[str, float] = {}
        hop_dist_map: dict[str, int] = {bid: 0 for bid in lexical_scores}

        for seed_id, seed_score in top_seeds:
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
                channel_used="abstain",
            )

        top1 = ranked[0]
        top1_score = top1.score
        top2_score = ranked[1].score if len(ranked) > 1 else 0.0
        margin_ratio = top1_score / max(top2_score, cfg.eps)
        rare_hits_top1 = top1.rare_symbol_hits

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
            channel_used="abstain" if action == "abstain_trust_l3" else "idf",
        )

    def route_with_confidence(
        self,
        query: str,
        *,
        max_k: Optional[int] = None,
        config_override: Optional[RouterConfidenceConfig] = None,
        include_stale: bool = False,
        shelf_prefix: Optional[str] = None,
        allow_cluster: bool = True,
        query_embedding: Optional[Any] = None,
        query_nope_k: Optional[Any] = None,
    ) -> RouteDecision:
        """Run the sub-ms pre-mount pruning funnel and apply Sensor #2 (+ optional L1.5 SIGReg fallback).

        Returns `action="abstain_trust_l3"` (0 bricks mounted) when confidence is
        below threshold to prevent distractor flips; returns `action="mount_k1"`
        or `"mount_cluster"` when Channel 1 (`idf`) or Channel 2 (`sigreg` fallback,
        when `query_embedding` or `query_nope_k` is supplied) clears its margin gate.
        """
        t0 = time.perf_counter()
        cfg = config_override or self.confidence_config
        eff_max_k = max(1, int(max_k if max_k is not None else cfg.max_cluster_k))
        shelf_filter = str(shelf_prefix or "").strip().lower().rstrip("/")

        with self._lock:
            idf_dec = self._route_idf_unlocked(
                query,
                cfg=cfg,
                eff_max_k=eff_max_k,
                include_stale=include_stale,
                shelf_filter=shelf_filter,
                allow_cluster=allow_cluster,
                t0=t0,
            )
            if idf_dec.action != "abstain_trust_l3":
                return idf_dec

            # Optional Channel 2 (L1.5 SIGReg) fallback when query latent vector is provided
            if not cfg.sigreg_fallback_enabled or (query_embedding is None and query_nope_k is None):
                return idf_dec

            q_vec = self._resolve_query_sigreg_vec_unlocked(query_embedding, query_nope_k)
            if q_vec is None:
                return idf_dec

            sr_scored = self._score_sigreg_unlocked(
                q_vec,
                include_stale=include_stale,
                shelf_filter=shelf_filter,
                chunk_agg=cfg.sigreg_chunk_agg,
            )
            if not sr_scored:
                return idf_dec

            sr_top1_id, sr_top1 = sr_scored[0]
            sr_top2 = sr_scored[1][1] if len(sr_scored) > 1 else 0.0
            sr_margin = sr_top1 - sr_top2
            sr_tau = max(0.0, float(cfg.sigreg_margin_threshold))

            latency_ms = (time.perf_counter() - t0) * 1000.0
            if sr_margin >= sr_tau:
                sr_conf = max(0.51, min(1.0, 0.50 + 0.50 * min(1.0, sr_margin / max(sr_tau * 2.5, 1e-6))))
                return RouteDecision(
                    action="mount_k1",
                    brick_ids=[sr_top1_id],
                    top1_score=idf_dec.top1_score,
                    top2_score=idf_dec.top2_score,
                    margin_ratio=idf_dec.margin_ratio,
                    rare_symbol_idf_hits=idf_dec.rare_symbol_idf_hits,
                    confidence=sr_conf,
                    pruned_count=idf_dec.pruned_count,
                    evaluated_count=idf_dec.evaluated_count,
                    total_bricks=idf_dec.total_bricks,
                    latency_ms=latency_ms,
                    abstain_reason=None,
                    ranked=idf_dec.ranked,
                    channel_used="sigreg",
                    sigreg_top1_score=sr_top1,
                    sigreg_top2_score=sr_top2,
                    sigreg_margin=sr_margin,
                    sigreg_evaluated_count=len(sr_scored),
                )

            sr_conf = min(0.49, max(0.0, 0.45 * (sr_margin / max(sr_tau, 1e-6))))
            return RouteDecision(
                action="abstain_trust_l3",
                brick_ids=[],
                top1_score=idf_dec.top1_score,
                top2_score=idf_dec.top2_score,
                margin_ratio=idf_dec.margin_ratio,
                rare_symbol_idf_hits=idf_dec.rare_symbol_idf_hits,
                confidence=max(idf_dec.confidence, sr_conf),
                pruned_count=idf_dec.pruned_count,
                evaluated_count=idf_dec.evaluated_count,
                total_bricks=idf_dec.total_bricks,
                latency_ms=latency_ms,
                abstain_reason=f"dual_abstain:{idf_dec.abstain_reason or 'idf_abstain'}|sigreg_low_margin",
                ranked=idf_dec.ranked,
                channel_used="abstain",
                sigreg_top1_score=sr_top1,
                sigreg_top2_score=sr_top2,
                sigreg_margin=sr_margin,
                sigreg_evaluated_count=len(sr_scored),
            )

    def route_dual_channel(
        self,
        query: str,
        *,
        query_embedding: Optional[Any] = None,
        query_nope_k: Optional[Any] = None,
        idf_margin_threshold: Optional[float] = None,
        idf_min_rare_hits: Optional[int] = None,
        idf_min_top1_score: Optional[float] = None,
        sigreg_margin_threshold: Optional[float] = None,
        max_k: Optional[int] = None,
        include_stale: bool = False,
        shelf_prefix: Optional[str] = None,
        allow_cluster: bool = True,
        chunk_agg: Optional[str] = None,
        selection_mode: str = "greedy",
    ) -> DualChannelRouteDecision:
        """Dual-Channel Confidence-Gated Router (`L1 Symbol-IDF + L1.5 SIGReg`).

        1. **Channel 1 (`L1 Symbol-IDF`)**: Fires first when code-identifier density
           is high (`rare_hits >= idf_min_rare_hits` [default 2] AND
           `idf_margin >= idf_margin_threshold` [default 1.25]). Preserves 100% of
           Stage-4 Code distractor protection.
        2. **Channel 2 (`L1.5 SIGReg` fallback)**: When Channel 1 abstains (e.g.,
           natural-language prose lacking `df==1` symbols) AND brick/query `SIGReg`
           embeddings are available, scores cosine similarities in isotropic `D=128`
           space and fires iff `sigreg_margin = (top1 - top2) >= sigreg_margin_threshold`
           (default `0.047`, calibrated from `RESULTS_SIGREG_VOE.md`).
        3. **Abstain (`mount=False`)**: If BOTH channels abstain, stays in 0%-VRAM L3
           mode (`channel_used="abstain"`, `top_brick_id=None`) — never forces a
           distractor brick.
        """
        t0 = time.perf_counter()
        base_cfg = self.confidence_config
        eff_idf_margin = float(
            idf_margin_threshold if idf_margin_threshold is not None else base_cfg.dual_idf_margin_threshold
        )
        eff_idf_rare = int(
            idf_min_rare_hits if idf_min_rare_hits is not None else base_cfg.dual_idf_min_rare_hits
        )
        eff_idf_min_score = float(
            idf_min_top1_score if idf_min_top1_score is not None else base_cfg.min_top1_score
        )
        eff_sigreg_margin = float(
            sigreg_margin_threshold if sigreg_margin_threshold is not None else base_cfg.sigreg_margin_threshold
        )
        eff_agg = str(chunk_agg or base_cfg.sigreg_chunk_agg)
        eff_max_k = max(1, int(max_k if max_k is not None else base_cfg.max_cluster_k))
        shelf_filter = str(shelf_prefix or "").strip().lower().rstrip("/")

        ch1_cfg = RouterConfidenceConfig(
            enabled=base_cfg.enabled,
            min_margin_ratio=eff_idf_margin,
            min_top1_score=eff_idf_min_score,
            min_rare_hits=eff_idf_rare,
            rare_symbol_idf_floor=base_cfg.rare_symbol_idf_floor,
            max_cluster_k=eff_max_k,
            cluster_score_ratio=base_cfg.cluster_score_ratio,
            min_cluster_edge_weight=base_cfg.min_cluster_edge_weight,
            eps=base_cfg.eps,
            sigreg_fallback_enabled=base_cfg.sigreg_fallback_enabled,
            sigreg_margin_threshold=eff_sigreg_margin,
            sigreg_chunk_agg=eff_agg,
            dual_idf_margin_threshold=eff_idf_margin,
            dual_idf_min_rare_hits=eff_idf_rare,
        )

        with self._lock:
            idf_dec = self._route_idf_unlocked(
                query,
                cfg=ch1_cfg,
                eff_max_k=eff_max_k,
                include_stale=include_stale,
                shelf_filter=shelf_filter,
                allow_cluster=allow_cluster,
                t0=t0,
            )

            # Channel 1 fired -> preserve Code Symbol-IDF priority cleanly!
            if idf_dec.action != "abstain_trust_l3":
                candidates = [
                    {
                        "brick_id": r.brick_id,
                        "call_number": r.call_number,
                        "channel": "idf",
                        "idf_score": round(r.score, 6),
                        "idf_rare_hits": r.rare_symbol_hits,
                        "sigreg_score": None,
                        "rank": i + 1,
                    }
                    for i, r in enumerate(idf_dec.ranked[: max(eff_max_k * 2, 8)])
                ]
                return DualChannelRouteDecision(
                    mount=True,
                    action=idf_dec.action,
                    channel_used="idf",
                    top_brick_id=idf_dec.brick_ids[0] if idf_dec.brick_ids else None,
                    brick_ids=list(idf_dec.brick_ids),
                    idf_margin=idf_dec.margin_ratio,
                    idf_rare_hits=idf_dec.rare_symbol_idf_hits,
                    idf_top1_score=idf_dec.top1_score,
                    idf_top2_score=idf_dec.top2_score,
                    idf_abstain_reason=None,
                    sigreg_margin=0.0,
                    sigreg_top1_score=0.0,
                    sigreg_top2_score=0.0,
                    sigreg_evaluated_count=0,
                    sigreg_abstain_reason=None,
                    confidence=idf_dec.confidence,
                    abstain_reason=None,
                    candidates=candidates,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            # Channel 1 abstained -> evaluate Channel 2 (L1.5 SIGReg) if enabled & available
            sr_abstain_reason: Optional[str] = None
            sr_scored: list[tuple[str, float]] = []
            sr_top1 = 0.0
            sr_top2 = 0.0
            sr_margin = 0.0

            if not base_cfg.sigreg_fallback_enabled:
                sr_abstain_reason = "sigreg_disabled"
            elif query_embedding is None and query_nope_k is None:
                sr_abstain_reason = "no_query_embedding"
            else:
                q_vec = self._resolve_query_sigreg_vec_unlocked(query_embedding, query_nope_k)
                if q_vec is None:
                    sr_abstain_reason = "sigreg_projector_unavailable_or_invalid_query"
                else:
                    sr_scored = self._score_sigreg_unlocked(
                        q_vec,
                        include_stale=include_stale,
                        shelf_filter=shelf_filter,
                        chunk_agg=eff_agg,
                    )
                    if not sr_scored:
                        sr_abstain_reason = "no_brick_embeddings"
                    else:
                        sr_top1_id, sr_top1 = sr_scored[0]
                        sr_top2 = sr_scored[1][1] if len(sr_scored) > 1 else 0.0
                        sr_margin = sr_top1 - sr_top2

                        idf_by_id = {r.brick_id: r for r in idf_dec.ranked}
                        sr_candidates = [
                            {
                                "brick_id": bid,
                                "call_number": self._bricks[bid].call_number.canonical,
                                "channel": "sigreg",
                                "idf_score": round(idf_by_id[bid].score, 6) if bid in idf_by_id else 0.0,
                                "idf_rare_hits": idf_by_id[bid].rare_symbol_hits if bid in idf_by_id else 0,
                                "sigreg_score": round(sc, 6),
                                "rank": i + 1,
                            }
                            for i, (bid, sc) in enumerate(sr_scored[: max(eff_max_k * 2, 8)])
                        ]

                        if sr_margin >= max(0.0, eff_sigreg_margin):
                            sr_conf = max(
                                0.51,
                                min(1.0, 0.50 + 0.50 * min(1.0, sr_margin / max(eff_sigreg_margin * 2.5, 1e-6))),
                            )
                            chosen_ids = [sr_top1_id]
                            chosen_action = "mount_k1"
                            sel_mode = str(selection_mode or "greedy").strip().lower()
                            if sel_mode in ("dpp", "dpp_gated") and eff_max_k > 1 and len(sr_scored) > 1:
                                dpp_bids: list[str] = []
                                dpp_scores: list[float] = []
                                dpp_vecs: list[Any] = []
                                for bid, sc in sr_scored[: max(eff_max_k * 4, 16)]:
                                    rec = self._bricks.get(bid)
                                    if rec is not None and rec.has_sigreg_embedding:
                                        mat = rec.get_sigreg_vectors()
                                        if mat is not None:
                                            np_mod = _get_numpy()
                                            if np_mod is not None:
                                                arr = np_mod.asarray(mat, dtype=np_mod.float64)
                                                vec1d = arr.mean(axis=0) if arr.ndim == 2 else arr.reshape(-1)
                                            else:
                                                if mat and isinstance(mat[0], (list, tuple)):
                                                    n_ch = len(mat)
                                                    vec1d = [sum(float(r[d]) for r in mat) / float(n_ch) for d in range(len(mat[0]))]
                                                else:
                                                    vec1d = [float(v) for v in mat]
                                            dpp_bids.append(bid)
                                            dpp_scores.append(max(0.0, float(sc)))
                                            dpp_vecs.append(vec1d)
                                if len(dpp_bids) >= 2:
                                    if sel_mode == "dpp_gated":
                                        dpp_idxs, _trig, _g_lam, _f_lam = select_bricks_dpp_gated(
                                            dpp_vecs,
                                            q_vec,
                                            eff_max_k,
                                        )
                                    else:
                                        dpp_idxs = select_bricks_dpp(dpp_scores, dpp_vecs, eff_max_k)
                                    if dpp_idxs:
                                        chosen_ids = [dpp_bids[i] for i in dpp_idxs]
                                        chosen_action = "mount_cluster" if len(chosen_ids) > 1 else "mount_k1"
                            return DualChannelRouteDecision(
                                mount=True,
                                action=chosen_action,
                                channel_used="sigreg",
                                top_brick_id=chosen_ids[0],
                                brick_ids=chosen_ids,
                                idf_margin=idf_dec.margin_ratio,
                                idf_rare_hits=idf_dec.rare_symbol_idf_hits,
                                idf_top1_score=idf_dec.top1_score,
                                idf_top2_score=idf_dec.top2_score,
                                idf_abstain_reason=idf_dec.abstain_reason,
                                sigreg_margin=sr_margin,
                                sigreg_top1_score=sr_top1,
                                sigreg_top2_score=sr_top2,
                                sigreg_evaluated_count=len(sr_scored),
                                sigreg_abstain_reason=None,
                                confidence=sr_conf,
                                abstain_reason=None,
                                candidates=sr_candidates,
                                latency_ms=(time.perf_counter() - t0) * 1000.0,
                            )

                        sr_abstain_reason = "sigreg_low_margin"
                        sr_conf = min(0.49, max(0.0, 0.45 * (sr_margin / max(eff_sigreg_margin, 1e-6))))
                        return DualChannelRouteDecision(
                            mount=False,
                            action="abstain_trust_l3",
                            channel_used="abstain",
                            top_brick_id=None,
                            brick_ids=[],
                            idf_margin=idf_dec.margin_ratio,
                            idf_rare_hits=idf_dec.rare_symbol_idf_hits,
                            idf_top1_score=idf_dec.top1_score,
                            idf_top2_score=idf_dec.top2_score,
                            idf_abstain_reason=idf_dec.abstain_reason,
                            sigreg_margin=sr_margin,
                            sigreg_top1_score=sr_top1,
                            sigreg_top2_score=sr_top2,
                            sigreg_evaluated_count=len(sr_scored),
                            sigreg_abstain_reason=sr_abstain_reason,
                            confidence=max(idf_dec.confidence, sr_conf),
                            abstain_reason=f"dual_abstain:{idf_dec.abstain_reason or 'idf_abstain'}|{sr_abstain_reason}",
                            candidates=sr_candidates,
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                        )

            # Both channels abstained (Channel 2 unavailable or disabled)
            fallback_candidates = [
                {
                    "brick_id": r.brick_id,
                    "call_number": r.call_number,
                    "channel": "idf",
                    "idf_score": round(r.score, 6),
                    "idf_rare_hits": r.rare_symbol_hits,
                    "sigreg_score": None,
                    "rank": i + 1,
                }
                for i, r in enumerate(idf_dec.ranked[: max(eff_max_k * 2, 8)])
            ]
            return DualChannelRouteDecision(
                mount=False,
                action="abstain_trust_l3",
                channel_used="abstain",
                top_brick_id=None,
                brick_ids=[],
                idf_margin=idf_dec.margin_ratio,
                idf_rare_hits=idf_dec.rare_symbol_idf_hits,
                idf_top1_score=idf_dec.top1_score,
                idf_top2_score=idf_dec.top2_score,
                idf_abstain_reason=idf_dec.abstain_reason,
                sigreg_margin=sr_margin,
                sigreg_top1_score=sr_top1,
                sigreg_top2_score=sr_top2,
                sigreg_evaluated_count=len(sr_scored),
                sigreg_abstain_reason=sr_abstain_reason,
                confidence=idf_dec.confidence,
                abstain_reason=f"dual_abstain:{idf_dec.abstain_reason or 'idf_abstain'}|{sr_abstain_reason}",
                candidates=fallback_candidates,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    def query(
        self,
        query: str,
        *,
        query_embedding: Optional[Any] = None,
        query_nope_k: Optional[Any] = None,
        idf_margin_threshold: Optional[float] = None,
        idf_min_rare_hits: Optional[int] = None,
        idf_min_top1_score: Optional[float] = None,
        sigreg_margin_threshold: Optional[float] = None,
        max_k: Optional[int] = None,
        include_stale: bool = False,
        shelf_prefix: Optional[str] = None,
        allow_cluster: bool = True,
        chunk_agg: Optional[str] = None,
        selection_mode: str = "greedy",
    ) -> DualChannelRouteDecision:
        """Convenience alias for `route_dual_channel` (`L1 Symbol-IDF + L1.5 SIGReg`)."""
        return self.route_dual_channel(
            query,
            query_embedding=query_embedding,
            query_nope_k=query_nope_k,
            idf_margin_threshold=idf_margin_threshold,
            idf_min_rare_hits=idf_min_rare_hits,
            idf_min_top1_score=idf_min_top1_score,
            sigreg_margin_threshold=sigreg_margin_threshold,
            max_k=max_k,
            include_stale=include_stale,
            shelf_prefix=shelf_prefix,
            allow_cluster=allow_cluster,
            chunk_agg=chunk_agg,
            selection_mode=selection_mode,
        )

    def register_decision_prototypes(
        self,
        bank_name: str,
        prototypes: Any,
        *,
        labels: Optional[Sequence[str]] = None,
        matryoshka_dim: Optional[int] = None,
        fp16: bool = True,
    ) -> dict[str, Any]:
        """Register a named prototype bank on this index's `System1DecisionHead`."""
        return self._system1_head.register_prototypes(
            bank_name,
            prototypes,
            labels=labels,
            matryoshka_dim=matryoshka_dim,
            fp16=fp16,
        )

    def _collect_indexed_brick_prototypes_unlocked(
        self,
        *,
        include_stale: bool = False,
        shelf_prefix: Optional[str] = None,
    ) -> tuple[list[str], list[Any]]:
        shelf_filter = str(shelf_prefix or "").strip().lower().rstrip("/")
        np_mod = _get_numpy()
        lbls: list[str] = []
        vecs: list[Any] = []
        for bid, rec in self._bricks.items():
            if not include_stale and rec.methylated:
                continue
            if shelf_filter:
                canon = rec.call_number.canonical
                if canon != shelf_filter and not canon.startswith(shelf_filter + "/"):
                    continue
            if not rec.has_sigreg_embedding:
                continue
            mat = rec.get_sigreg_vectors()
            if mat is None:
                continue
            if np_mod is not None:
                arr = np_mod.asarray(mat, dtype=np_mod.float32)
                vec = arr.mean(axis=0) if arr.ndim == 2 else arr.reshape(-1)
            else:
                if mat and isinstance(mat[0], (list, tuple)):
                    n_c = len(mat)
                    vec = [sum(float(r[d]) for r in mat) / float(n_c) for d in range(len(mat[0]))]
                else:
                    vec = [float(v) for v in mat]
            lbls.append(bid)
            vecs.append(vec)
        return lbls, vecs

    def decide_batch(
        self,
        queries: Any,
        prototypes: Optional[Any] = None,
        *,
        labels: Optional[Sequence[str]] = None,
        mode: str = "choice",
        margin_floor: Optional[float] = None,
        matryoshka_dim: Optional[int] = None,
        positive_label: str = "yes",
        negative_label: str = "no",
        bank_name: Optional[str] = None,
        include_stale: bool = False,
        shelf_prefix: Optional[str] = None,
        margin_mode: Optional[str] = None,
        top_m: Optional[int] = None,
    ) -> list[System1Decision]:
        """Zero-decode batched System-1 triage (`<1 ms` CPU) over explicit prototypes, named banks, or active indexed bricks."""
        eff_protos = prototypes
        eff_labels = labels
        if eff_protos is None and bank_name is None:
            with self._lock:
                if self._system1_head.get_prototype_bank("default") is None:
                    b_labels, b_vecs = self._collect_indexed_brick_prototypes_unlocked(
                        include_stale=include_stale,
                        shelf_prefix=shelf_prefix,
                    )
                    if not b_labels:
                        raise ValueError(
                            "No prototypes provided, no default bank registered, and no active indexed brick embeddings available"
                        )
                    eff_protos = b_vecs
                    eff_labels = b_labels
        return self._system1_head.decide_batch(
            queries,
            prototypes=eff_protos,
            labels=eff_labels,
            mode=mode,
            margin_floor=margin_floor,
            matryoshka_dim=matryoshka_dim,
            positive_label=positive_label,
            negative_label=negative_label,
            bank_name=bank_name,
            margin_mode=margin_mode,
            top_m=top_m,
        )

    def decide(
        self,
        query: Any,
        prototypes: Optional[Any] = None,
        *,
        labels: Optional[Sequence[str]] = None,
        mode: str = "choice",
        margin_floor: Optional[float] = None,
        matryoshka_dim: Optional[int] = None,
        positive_label: str = "yes",
        negative_label: str = "no",
        bank_name: Optional[str] = None,
        include_stale: bool = False,
        shelf_prefix: Optional[str] = None,
        margin_mode: Optional[str] = None,
        top_m: Optional[int] = None,
    ) -> System1Decision:
        """Zero-decode single-query System-1 triage (`binary` / `choice` / `rank`) on CPU."""
        np_mod = _get_numpy()
        if np_mod is not None:
            q_arr = np_mod.asarray(query, dtype=np_mod.float32)
            if q_arr.ndim == 1:
                q_batch = q_arr[None, :]
            elif q_arr.ndim == 2 and q_arr.shape[0] == 1:
                q_batch = q_arr
            else:
                raise ValueError(f"decide() expects a single 1D query vector (got shape {q_arr.shape}); use decide_batch()")
        else:
            q_rows = _coerce_2d_rows_py(query)
            if len(q_rows) != 1:
                raise ValueError(f"decide() expects a single 1D query vector (got {len(q_rows)} rows); use decide_batch()")
            q_batch = q_rows
        return self.decide_batch(
            q_batch,
            prototypes=prototypes,
            labels=labels,
            mode=mode,
            margin_floor=margin_floor,
            matryoshka_dim=matryoshka_dim,
            positive_label=positive_label,
            negative_label=negative_label,
            bank_name=bank_name,
            include_stale=include_stale,
            shelf_prefix=shelf_prefix,
            margin_mode=margin_mode,
            top_m=top_m,
        )[0]

    def triage_micro_bricks(
        self,
        query_vector: Any,
        *,
        brick_vectors: Optional[Any] = None,
        brick_ids: Optional[Sequence[str]] = None,
        bank_name: Optional[str] = None,
        margin_floor: Optional[float] = None,
        matryoshka_dim: Optional[int] = DEFAULT_HIPPO_MATRYOSHKA_DIM,
        top_m: int = 1,
        include_stale: bool = False,
        shelf_prefix: Optional[str] = None,
        margin_mode: str = DEFAULT_MARGIN_MODE,
    ) -> tuple[tuple[str, ...], System1Decision]:
        """HippocampalIndex-4M v3 micro-brick rescue triage powered by `decide_batch(mode="rank")`.

        Designed for `256d` MRL (`EmbeddingGemma-2` or any supplied dense vector/cosine
        scorer) to rescue prose documents where Ch1 Symbol-IDF + Ch2 SIGReg would
        otherwise abstain to `l3_only_abstain`:
          - Scores candidate bricks via `decide_batch(mode="rank", matryoshka_dim=...)`
            with a strict VoE / Sensor #2 dead-zone (`margin_floor`).
          - Defaults to Table 56 `margin_mode="top_m_vs_median"` (`mean(top_m) - median(scores)`)
            so multi-hop documents with multiple relevant bricks do not collapse on
            `top1 - top2`; preserves `"top1_vs_top2"` as an opt-in legacy mode.
          - Excludes methylated (stale/tombstoned) indexed bricks unless `include_stale=True`.
          - Returns `(top_m_brick_ids, decision)` when `margin >= margin_floor`, or
            `((), abstained_decision)` when below `margin_floor` (or no active candidates).
        """
        eff_top_m = max(1, int(top_m))
        eff_margin_mode = _validate_margin_mode(margin_mode, default=DEFAULT_MARGIN_MODE)
        eff_margin_floor = (
            self._system1_head.margin_floor
            if margin_floor is None
            else float(margin_floor)
        )
        if not math.isfinite(eff_margin_floor) or eff_margin_floor < 0.0:
            raise ValueError(f"margin_floor must be finite and >= 0 (got {margin_floor!r})")

        def _make_empty_decision() -> System1Decision:
            return System1Decision(
                mode="rank",
                decision="abstain",
                abstained=True,
                margin=0.0,
                signed_margin=0.0,
                margin_floor=eff_margin_floor,
                top_label=None,
                top_score=0.0,
                second_score=0.0,
                scores={},
                ranking=(),
                effective_dim=int(matryoshka_dim) if matryoshka_dim is not None else 0,
                confidence=0.0,
                abstain_reason="no_eligible_bricks",
                latency_ms=0.0,
                margin_mode=eff_margin_mode,
                median_score=None,
                top_m_mean_score=None,
                top_m=eff_top_m,
            )

        shelf_filter = str(shelf_prefix or "").strip().lower().rstrip("/")

        def _is_eligible_bid(bid: str) -> bool:
            rec = self._bricks.get(bid)
            if rec is None:
                return True
            if not include_stale and rec.methylated:
                return False
            if shelf_filter:
                canon = rec.call_number.canonical
                if canon != shelf_filter and not canon.startswith(shelf_filter + "/"):
                    return False
            return True

        eff_protos: Optional[Any] = None
        eff_labels: Optional[Sequence[str]] = None
        eff_bank: Optional[str] = bank_name

        with self._lock:
            if brick_vectors is not None:
                raw_labels, raw_mat, _raw_dim = self._system1_head._coerce_prototypes_raw(
                    brick_vectors, labels=brick_ids
                )
                keep_idxs = [i for i, lbl in enumerate(raw_labels) if _is_eligible_bid(lbl)]
                if not keep_idxs:
                    return (), _make_empty_decision()
                eff_labels = [raw_labels[i] for i in keep_idxs]
                np_mod = _get_numpy()
                if np_mod is not None and hasattr(raw_mat, "shape"):
                    eff_protos = raw_mat[keep_idxs]
                else:
                    eff_protos = [raw_mat[i] for i in keep_idxs]
                eff_bank = None
            elif bank_name is not None:
                bkey = str(bank_name).strip()
                with self._system1_head._lock:
                    entry = self._system1_head._banks.get(bkey)
                if entry is None:
                    raise ValueError(f"Prototype bank {bkey!r} is not registered")
                b_lbls, b_stored, _b_dim, _b_fp16 = entry
                keep_idxs = [i for i, lbl in enumerate(b_lbls) if _is_eligible_bid(lbl)]
                if not keep_idxs:
                    return (), _make_empty_decision()
                if len(keep_idxs) < len(b_lbls):
                    eff_labels = [b_lbls[i] for i in keep_idxs]
                    np_mod = _get_numpy()
                    if np_mod is not None and hasattr(b_stored, "shape"):
                        eff_protos = b_stored[keep_idxs]
                    else:
                        eff_protos = [b_stored[i] for i in keep_idxs]
                    eff_bank = None
            else:
                # Check if default bank exists; if so filter stale labels, else collect indexed bricks
                with self._system1_head._lock:
                    default_entry = self._system1_head._banks.get("default")
                if default_entry is not None:
                    b_lbls, b_stored, _b_dim, _b_fp16 = default_entry
                    keep_idxs = [i for i, lbl in enumerate(b_lbls) if _is_eligible_bid(lbl)]
                    if not keep_idxs:
                        return (), _make_empty_decision()
                    if len(keep_idxs) < len(b_lbls):
                        eff_labels = [b_lbls[i] for i in keep_idxs]
                        np_mod = _get_numpy()
                        if np_mod is not None and hasattr(b_stored, "shape"):
                            eff_protos = b_stored[keep_idxs]
                        else:
                            eff_protos = [b_stored[i] for i in keep_idxs]
                    else:
                        eff_bank = "default"
                else:
                    b_labels, b_vecs = self._collect_indexed_brick_prototypes_unlocked(
                        include_stale=include_stale,
                        shelf_prefix=shelf_prefix,
                    )
                    if not b_labels:
                        return (), _make_empty_decision()
                    eff_protos = b_vecs
                    eff_labels = b_labels

        np_mod = _get_numpy()
        if np_mod is not None:
            q_arr = np_mod.asarray(query_vector, dtype=np_mod.float32)
            if q_arr.ndim == 1:
                q_batch = q_arr[None, :]
            elif q_arr.ndim == 2 and q_arr.shape[0] == 1:
                q_batch = q_arr
            else:
                raise ValueError(
                    f"triage_micro_bricks() expects a single 1D query vector (got shape {q_arr.shape})"
                )
        else:
            q_rows = _coerce_2d_rows_py(query_vector)
            if len(q_rows) != 1:
                raise ValueError(
                    f"triage_micro_bricks() expects a single 1D query vector (got {len(q_rows)} rows)"
                )
            q_batch = q_rows

        decision = self.decide_batch(
            q_batch,
            prototypes=eff_protos,
            labels=eff_labels,
            mode="rank",
            margin_floor=eff_margin_floor,
            matryoshka_dim=matryoshka_dim,
            bank_name=eff_bank,
            include_stale=include_stale,
            shelf_prefix=shelf_prefix,
            margin_mode=eff_margin_mode,
            top_m=eff_top_m,
        )[0]

        # Strict VoE / Sensor #2 dead-zone gate (also guards single-brick low-cosine case)
        if decision.abstained or decision.margin < eff_margin_floor or not decision.ranking:
            if not decision.abstained:
                abstain_denom = max(eff_margin_floor, 1e-6)
                decision = System1Decision(
                    mode=decision.mode,
                    decision="abstain",
                    abstained=True,
                    margin=decision.margin,
                    signed_margin=decision.signed_margin,
                    margin_floor=eff_margin_floor,
                    top_label=decision.top_label,
                    top_score=decision.top_score,
                    second_score=decision.second_score,
                    scores=decision.scores,
                    ranking=decision.ranking,
                    effective_dim=decision.effective_dim,
                    confidence=min(0.49, max(0.0, 0.45 * (max(0.0, decision.margin) / abstain_denom))),
                    abstain_reason="margin_below_dead_zone",
                    latency_ms=decision.latency_ms,
                    margin_mode=decision.margin_mode,
                    median_score=decision.median_score,
                    top_m_mean_score=decision.top_m_mean_score,
                    top_m=decision.top_m,
                )
            return (), decision

        selected = tuple(lbl for lbl, _ in decision.ranking[:eff_top_m])
        return selected, decision

    def stats(self) -> dict[str, Any]:
        with self._lock:
            n_total = len(self._bricks)
            n_stale = sum(1 for r in self._bricks.values() if r.methylated)
            n_claims = len(self._claims)
            n_stale_claims = sum(1 for c in self._claims.values() if c.stale)
            n_sigreg = sum(1 for r in self._bricks.values() if r.has_sigreg_embedding)
            sigreg_bytes = sum(r.sigreg_embedding_bytes for r in self._bricks.values())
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
                "sigreg_indexed_bricks": n_sigreg,
                "sigreg_total_bytes": sigreg_bytes,
                "sigreg_projector_loaded": self._sigreg_projector is not None,
                "sigreg_projector_meta": self._sigreg_projector.metadata() if self._sigreg_projector is not None else None,
                "confidence_config": {
                    "enabled": self.confidence_config.enabled,
                    "min_margin_ratio": self.confidence_config.min_margin_ratio,
                    "min_top1_score": self.confidence_config.min_top1_score,
                    "min_rare_hits": self.confidence_config.min_rare_hits,
                    "rare_symbol_idf_floor": self.confidence_config.rare_symbol_idf_floor,
                    "max_cluster_k": self.confidence_config.max_cluster_k,
                    "sigreg_fallback_enabled": self.confidence_config.sigreg_fallback_enabled,
                    "sigreg_margin_threshold": self.confidence_config.sigreg_margin_threshold,
                    "sigreg_chunk_agg": self.confidence_config.sigreg_chunk_agg,
                    "dual_idf_margin_threshold": self.confidence_config.dual_idf_margin_threshold,
                    "dual_idf_min_rare_hits": self.confidence_config.dual_idf_min_rare_hits,
                },
            }


__all__ = [
    "BrickRecord",
    "CallNumber",
    "DEFAULT_BLOOM_BITS",
    "DEFAULT_BLOOM_HASHES",
    "DEFAULT_CLUSTER_SCORE_RATIO",
    "DEFAULT_CONFIDENCE_EPS",
    "DEFAULT_DPP_GATED_LAM_MIN_THRESHOLD",
    "DEFAULT_DUAL_IDF_MARGIN_THRESHOLD",
    "DEFAULT_DUAL_IDF_MIN_RARE_HITS",
    "DEFAULT_HIPPO_MATRYOSHKA_DIM",
    "DEFAULT_HIVE_LOW_COHERENCE_THRESHOLD",
    "DEFAULT_MARGIN_MODE",
    "DEFAULT_MAX_CLUSTER_K",
    "DEFAULT_MIN_CLUSTER_EDGE_WEIGHT",
    "DEFAULT_MIN_MARGIN_RATIO",
    "DEFAULT_MIN_RARE_HITS",
    "DEFAULT_MIN_TOP1_SCORE",
    "DEFAULT_RARE_SYMBOL_IDF_FLOOR",
    "DEFAULT_RECONSOLIDATION_BOOST",
    "DEFAULT_RECONSOLIDATION_CEILING_RATIO",
    "DEFAULT_SCATTERED_MARGIN_FLOOR",
    "DEFAULT_SCATTERED_MICRO_BRICK_TOKENS",
    "DEFAULT_SCATTERED_TOP_M",
    "DEFAULT_SHY_DECAY_RATE",
    "DEFAULT_SHY_EDGE_PRUNE_THRESHOLD",
    "DEFAULT_SHY_TARGET_MEAN_SALIENCE",
    "DEFAULT_SIGREG_CHUNK_AGG",
    "DEFAULT_SIGREG_DIM",
    "DEFAULT_SIGREG_FALLBACK_ENABLED",
    "DEFAULT_SIGREG_HIDDEN_DIM",
    "DEFAULT_SIGREG_IN_DIM",
    "DEFAULT_SIGREG_LATE_NOPE_LAYERS",
    "DEFAULT_SIGREG_MARGIN_THRESHOLD",
    "DEFAULT_SYSTEM1_MARGIN_FLOOR",
    "DualChannelRouteDecision",
    "EvidenceClaimRecord",
    "HippocampalIndex",
    "HiveScoutWidthRecommendation",
    "MAX_CLOSED_SET_OPTIONS",
    "MIN_CLOSED_SET_OPTIONS",
    "RankedBrick",
    "RouteDecision",
    "RouterConfidenceConfig",
    "SIGRegProjector",
    "StaleInvalidationResult",
    "SymbolBloomFilter",
    "System1Decision",
    "System1DecisionHead",
    "VALID_MARGIN_MODES",
    "VALID_MATRYOSHKA_DIMS",
    "VALID_ROUTE_ACTIONS",
    "VALID_ROUTE_CHANNELS",
    "VALID_SIGREG_CHUNK_AGGS",
    "VALID_SURPRISE_KINDS",
    "VALID_SYSTEM1_MODES",
    "assign_call_number",
    "canonical_ast_hash",
    "compute_salience_gini",
    "estimate_tensor_compressibility",
    "extract_temporal_anchors",
    "is_cosmetic_edit",
    "normalize_rel_path",
    "pack_sigreg_embedding",
    "recommend_hive_scout_width",
    "select_bricks_dpp",
    "select_bricks_dpp_gated",
    "tokenize_identifiers",
    "unpack_sigreg_embedding",
]
