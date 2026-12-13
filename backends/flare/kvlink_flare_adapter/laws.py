"""KVLink × Flare (Helios / Hyperflare) Engine Laws & Curator Policy Interfaces.

Implements all 9 empirical KVLink Engine Laws plus the 3 low-level Flare/Qwen4 guards:
  - Law #1: Warm-Manifold Floor (>= 512t, strictly in-domain — never off-domain prose)
  - Law #2: Cohesive 4k-8k directory/package brick packing (H6, never split mid-AST)
  - Law #3: Rich AST-Symbol + Cross-File Import Back Join-Table Binder + [STALE] flags (H2)
  - Law #4: Schema-in-Tail (positive phrasing in S3/tail right before user turn)
  - Law #5: min_brick_tokens = 256 inline tail routing (0 ms) + deleted-canary hygiene
  - Law #6: Patchable Slot-0 `__repo_map__` (recomputed on every edit/compaction)
  - Law #7: Single-File Guard (n_files <= 1 skips Brick-0, Slot-0 map, Back Binder; NAIVE_LAST)
  - Law #8: Earned-Signal "Open-Tab Last" ordering (zero oracle, hottest 1-2 files LAST)
  - Law #9: Referential-Integrity & Round-Robin Balanced Tight Brick-0 (~580-680t, zero phantoms)
  - Guards: 64-token page / kpool=4 alignment, hard >= 65536 max_tokens floor,
            official Qwen4 Thinking Mode sampling defaults, and parse_special=False.
  - Pluggable `CuratorPolicy` interface for future 0.5B-2B Curator Micro-Model + Relational KV-DB.
"""
from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

# ---------------------------------------------------------------------------
# Hard Standing Orders & Geometry Constants (Qwen4-35B-A3B / Flare SM120)
# ---------------------------------------------------------------------------

HARD_MIN_MAX_TOKENS: int = 65536
HARD_MIN_MAX_NEW: int = HARD_MIN_MAX_TOKENS
PAGE_TOKENS: int = 64
KPOOL_STRIDE: int = 4
WARM_MANIFOLD_MIN_TOKENS: int = 512
MIN_BRICK_TOKENS: int = 256
MIN_BRICK_CHARS: int = 1024
PARSE_SPECIAL_DEFAULT: bool = False

DEFAULT_BRICK0_MIN_CHARS: int = 2350  # ~588 tokens (safely > 512t cliff)
DEFAULT_BRICK0_MAX_CHARS: int = 2750  # ~688 tokens (tight, no 1100t+ bloat)

NOISY_DUNDERS: Set[str] = {
    "__init__", "__new__", "__repr__", "__str__", "__eq__", "__ne__",
    "__hash__", "__lt__", "__le__", "__gt__", "__ge__", "__len__",
    "__iter__", "__bool__", "__copy__", "__deepcopy__", "__getstate__",
    "__setstate__", "__reduce__", "__dir__",
}

_OFF_DOMAIN_PRIMER_MARKERS: Tuple[str, ...] = (
    "Calibration Anchor",
    "Mid-latitude baroclinic wave dynamics",
    "Multibeam bathymetric surveys",
    "Dendrochronology cross-dates",
    "Estuarine circulation balances",
    "Geodetic leveling networks",
    "### [T0_WARM_ANCHOR]",
)

_DEF_RE = re.compile(r"^(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.M)
_CLASS_RE = re.compile(r"^class\s+([A-Za-z_][A-Za-z0-9_]*)\b", re.M)
_CONST_RE = re.compile(r"^([A-Z][A-Z0-9_]{3,})\s*=", re.M)
_CPP_FN_RE = re.compile(
    r"^\s*(?:static\s+|inline\s+|__global__\s+|__device__\s+)?[A-Za-z0-9_:<>]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
    re.M,
)
_RUST_FN_RE = re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]", re.M)
_RUST_STRUCT_RE = re.compile(r"^\s*(?:pub\s+)?(?:struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)\b", re.M)
_JS_FN_RE = re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.M)

_NEGATIVE_PHRASING_RE = re.compile(
    r"\b(?:do\s+not|don't|never\s+(?:use|output|emit|include|write)|must\s+not|forbidden\s+to)\b",
    re.I,
)

TokenCounter = Callable[[str], int]


def estimate_tokens(text: str) -> int:
    """Deterministic ~4 chars/token estimator (used when no tokenizer callable is passed)."""
    if not text:
        return 0
    # Combine char estimate with whitespace/symbol floor for realistic code density.
    char_est = (len(text) + 3) // 4
    word_est = len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text))
    return max(char_est, int(word_est * 0.75))


def count_tokens(text: str, token_counter: Optional[TokenCounter] = None) -> int:
    if token_counter is not None:
        return int(token_counter(text))
    return estimate_tokens(text)


# ---------------------------------------------------------------------------
# Hard Guards: 64k Floor, Official Qwen4 Sampling, Page-64 / kpool=4, parse_special
# ---------------------------------------------------------------------------

def enforce_max_tokens_floor(max_tokens: int) -> int:
    """Hard standing order: thinking/reasoning models MUST set max_tokens >= 65536 (64k)."""
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
        raise ValueError(f"max_tokens must be an integer >= {HARD_MIN_MAX_TOKENS}, got {max_tokens!r}")
    if max_tokens < HARD_MIN_MAX_TOKENS:
        raise ValueError(
            f"max_tokens={max_tokens} violates hard 64k ({HARD_MIN_MAX_TOKENS}) minimum output ceiling standing order"
        )
    return max_tokens


def validate_context_sizing(max_prompt_tokens: int, n_ctx: int, max_tokens: int = HARD_MIN_MAX_TOKENS) -> int:
    """Enforce n_ctx >= max_prompt_tokens + max_tokens (minimum 65536)."""
    enforce_max_tokens_floor(max_tokens)
    required = int(max_prompt_tokens) + int(max_tokens)
    if n_ctx < required:
        raise ValueError(
            f"n_ctx={n_ctx} is too small for max_prompt_tokens={max_prompt_tokens} + max_tokens={max_tokens} "
            f"(requires >= {required})"
        )
    return n_ctx


def validate_parse_special(parse_special: bool) -> bool:
    """Guard C: parse_special MUST be False on all repo code, skeletons, binders, and prompts."""
    if parse_special:
        raise ValueError(
            "Guard C violation: parse_special=True is forbidden on repo code/skeletons/binders/prompts; "
            "pass parse_special=False so embedded control tokens cannot corrupt KV tokenization."
        )
    return False


def is_kpool4_aligned(token_count: int) -> bool:
    return token_count >= 0 and (token_count % KPOOL_STRIDE == 0)


def is_page64_aligned(token_count: int) -> bool:
    return token_count >= 0 and (token_count % PAGE_TOKENS == 0)


def align_length_page64(token_count: int, page_tokens: int = PAGE_TOKENS) -> int:
    """Round a non-negative token count up to the next 64-token page boundary (satisfies kpool=4)."""
    if token_count < 0:
        raise ValueError(f"token_count must be >= 0, got {token_count}")
    if page_tokens <= 0 or (page_tokens % KPOOL_STRIDE != 0):
        raise ValueError(f"page_tokens must be a positive multiple of {KPOOL_STRIDE}, got {page_tokens}")
    if token_count == 0:
        return 0
    rem = token_count % page_tokens
    return token_count if rem == 0 else token_count + (page_tokens - rem)


def align_to_page64(
    tokens_or_count: Union[int, Sequence[int]],
    pad_token_id: int = 0,
    page_tokens: int = PAGE_TOKENS,
) -> Union[int, Tuple[List[int], int]]:
    """Align token count or token ID sequence to a 64-token page (and kpool=4) boundary.

    - If given an ``int``, returns the aligned integer length.
    - If given a sequence of token IDs, returns ``(padded_tokens, pad_count)``.
    """
    if isinstance(tokens_or_count, int) and not isinstance(tokens_or_count, bool):
        return align_length_page64(tokens_or_count, page_tokens=page_tokens)
    seq = list(tokens_or_count)
    target = align_length_page64(len(seq), page_tokens=page_tokens)
    pad_count = target - len(seq)
    if pad_count > 0:
        seq.extend([int(pad_token_id)] * pad_count)
    return seq, pad_count


@dataclass
class Qwen4SamplingConfig:
    """Official Qwen4-35B-A3B Thinking Mode sampling defaults + hard 64k output floor."""

    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    max_tokens: int = HARD_MIN_MAX_TOKENS
    seed: int = 42

    def __post_init__(self) -> None:
        enforce_max_tokens_floor(self.max_tokens)
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 0:
            raise ValueError(f"top_k must be a non-negative integer, got {self.top_k!r}")
        if not (0.0 <= self.min_p <= 1.0):
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}")

    def to_request_dict(self) -> Dict[str, Any]:
        return {
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
            "repetition_penalty": self.repetition_penalty,
            "seed": self.seed,
        }


QWEN4_THINKING_SAMPLING_DEFAULTS = Qwen4SamplingConfig()


# ---------------------------------------------------------------------------
# AST & Symbol Helpers (Shared Across Laws #1, #3, #6, #9)
# ---------------------------------------------------------------------------

def _strip_file_wrappers(source: str) -> str:
    clean_lines: List[str] = []
    for ln in source.splitlines():
        s = ln.strip()
        if s.startswith(("=== FILE:", "=== END FILE:", "### FILE:", "```")):
            continue
        clean_lines.append(ln)
    return "\n".join(clean_lines)


def parse_file_ast(
    code: str,
    mounted_basenames: Optional[Set[str]] = None,
    file_id: str = "",
) -> Tuple[List[Tuple[str, str, List[str]]], List[Tuple[str, str]], List[str]]:
    """Extract classes (name, doc, method_sigs), top-level defs (sig, doc), and cross-file imports."""
    clean_src = _strip_file_wrappers(code)
    classes: List[Tuple[str, str, List[str]]] = []
    funcs: List[Tuple[str, str]] = []
    imports: List[str] = []
    mounted_bases = mounted_basenames if mounted_basenames is not None else set()

    parsed_py = False
    if not file_id or file_id.endswith(".py") or "def " in clean_src or "class " in clean_src:
        try:
            tree = ast.parse(clean_src)
            parsed_py = True

            def fmt_args(fn_node: Union[ast.FunctionDef, ast.AsyncFunctionDef]) -> str:
                return ", ".join(a.arg for a in fn_node.args.args[:5])

            def one_doc(node: ast.AST) -> str:
                doc = ast.get_docstring(node) or ""  # type: ignore[arg-type]
                first = doc.strip().splitlines()[0].strip() if doc.strip() else ""
                return first[:90]

            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    meths: List[str] = []
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            if sub.name not in NOISY_DUNDERS:
                                meths.append(f"{sub.name}({fmt_args(sub)})")
                    classes.append((node.name, one_doc(node), meths))
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name not in NOISY_DUNDERS:
                        funcs.append((f"{node.name}({fmt_args(node)})", one_doc(node)))
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    base = mod.split(".")[-1] if mod else ""
                    if (not mounted_bases) or base in mounted_bases or any(a.name in mounted_bases for a in node.names):
                        names = ",".join(a.name for a in node.names[:5])
                        entry = f"{mod}({names})" if mod else names
                        if entry and entry not in imports:
                            imports.append(entry)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        base = alias.name.split(".")[-1]
                        if (not mounted_bases) or base in mounted_bases:
                            if alias.name not in imports:
                                imports.append(alias.name)
        except SyntaxError:
            parsed_py = False

    if not parsed_py:
        for m in re.finditer(r"^class\s+([A-Za-z_][A-Za-z0-9_]*)", clean_src, re.M):
            classes.append((m.group(1), "", []))
        for m in re.finditer(r"^(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\(([^)\n]{0,60})\)", clean_src, re.M):
            if m.group(1) not in NOISY_DUNDERS:
                funcs.append((f"{m.group(1)}({m.group(2)})", ""))
        if not classes and not funcs:
            if file_id.endswith(".rs"):
                for name in _RUST_STRUCT_RE.findall(clean_src):
                    classes.append((name, "", []))
                for name in _RUST_FN_RE.findall(clean_src):
                    funcs.append((f"{name}()", ""))
            elif file_id.endswith((".cu", ".cuh", ".cpp", ".cc", ".c", ".h", ".hpp")):
                for name in _CPP_FN_RE.findall(clean_src):
                    if name not in ("if", "for", "while", "switch", "return"):
                        funcs.append((f"{name}()", ""))
            elif file_id.endswith((".js", ".ts", ".jsx", ".tsx")):
                for name in _JS_FN_RE.findall(clean_src):
                    funcs.append((f"{name}()", ""))
    return classes, funcs, imports


# ---------------------------------------------------------------------------
# Law #1: Warm-Manifold Floor (>= 512t, In-Domain Only)
# ---------------------------------------------------------------------------

def has_off_domain_primer(text: str) -> bool:
    """Detect banned off-domain calibration prose inside live Brick-0."""
    return any(marker in text for marker in _OFF_DOMAIN_PRIMER_MARKERS)


def strip_off_domain_primer(text: str) -> str:
    """Remove any off-domain calibration anchor lines before assembling live Brick-0."""
    kept: List[str] = []
    for ln in text.splitlines():
        if any(marker in ln for marker in _OFF_DOMAIN_PRIMER_MARKERS):
            continue
        kept.append(ln)
    return "\n".join(kept).strip()


def ensure_warm_manifold_floor(
    brick0_text: str,
    mounted_files: Sequence[Tuple[str, str]],
    min_tokens: int = WARM_MANIFOLD_MIN_TOKENS,
    token_counter: Optional[TokenCounter] = None,
) -> str:
    """Engine Law #1: Guarantee Brick-0 clears >= 512 tokens strictly using in-domain content.

    Never injects off-domain prose. If ``brick0_text`` contains off-domain calibration markers,
    they are stripped first, and any deficit below ``min_tokens`` is filled round-robin with
    verbatim in-domain lines from ``mounted_files``.
    """
    cleaned = strip_off_domain_primer(brick0_text)
    if count_tokens(cleaned, token_counter) >= min_tokens:
        return cleaned

    if not mounted_files:
        raise ValueError(
            f"Law #1 violation: Brick-0 has {count_tokens(cleaned, token_counter)}t < {min_tokens}t "
            "and no in-domain mounted_files were provided to reach the Warm-Manifold Floor."
        )

    lines = [cleaned] if cleaned else []
    lines.append("\n### IN-DOMAIN MANIFOLD EXCERPTS (STRICTLY FROM MOUNTED FILES)")

    # Prepare round-robin queues of non-empty in-domain lines from mounted files
    file_queues: List[Tuple[str, str, List[str]]] = []
    for fid, code in mounted_files:
        clean_src = _strip_file_wrappers(code)
        src_lines = [ln.rstrip()[:110] for ln in clean_src.splitlines() if ln.strip()]
        if src_lines:
            file_queues.append((fid, code, src_lines))

    if not file_queues:
        raise ValueError("Law #1 violation: mounted_files contain no non-empty in-domain lines.")

    idx = 0
    cursor = [0] * len(file_queues)
    safety = 0
    while count_tokens("\n".join(lines), token_counter) < min_tokens and safety < 2000:
        fid, src_code, q = file_queues[idx]
        pos = cursor[idx]
        if pos < len(q):
            lines.append(f"  [{fid}] {q[pos]}")
            cursor[idx] += 1
        elif all(cursor[j] >= len(file_queues[j][2]) for j in range(len(file_queues))):
            # All source lines exhausted once; emit structured symbol index summary of mounted files
            classes, funcs, imports = parse_file_ast(src_code, file_id=fid)
            summary_bits = [f"class {c[0]}" for c in classes] + [f"def {f[0]}" for f in funcs]
            lines.append(f"  [{fid}] summary: {', '.join(summary_bits) if summary_bits else q[0]}")
        idx = (idx + 1) % len(file_queues)
        safety += 1

    result = "\n".join(lines).rstrip() + "\n"
    if has_off_domain_primer(result):
        raise RuntimeError("Law #1 invariant failure: off-domain primer leaked into Brick-0")
    return result


# ---------------------------------------------------------------------------
# Law #2: Cohesive 4k-8k Directory/Package Brick Packing (H6)
# ---------------------------------------------------------------------------

def pack_cohesive_files(
    files: Sequence[Tuple[str, str]],
    target_chars: int = 18000,
    max_chars: int = 32000,
) -> List[Dict[str, object]]:
    """Engine Law #2 (H6): Pack small sibling files by directory into ~4k-8k-token bricks.

    Large files (>= target_chars) stay intact as whole-file bricks; files are never split mid-AST.
    Matches `kvlink/join_table.py::pack_cohesive_files` for drop-in parity.
    """
    by_dir: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for fid, txt in files:
        parent = str(Path(fid).parent.as_posix())
        by_dir[parent].append((fid, txt))

    packed: List[Dict[str, object]] = []
    for parent in sorted(by_dir.keys()):
        group = sorted(by_dir[parent], key=lambda kv: kv[0])
        cur_ids: List[str] = []
        cur_parts: List[str] = []
        cur_len = 0

        def flush() -> None:
            nonlocal cur_ids, cur_parts, cur_len
            if not cur_ids:
                return
            brick_id = cur_ids[0] if len(cur_ids) == 1 else f"pkg:{parent}::part{len(packed):02d}"
            packed.append({
                "id": brick_id,
                "members": list(cur_ids),
                "text": "\n".join(cur_parts) + "\n",
                "chars": cur_len,
            })
            cur_ids = []
            cur_parts = []
            cur_len = 0

        for fid, txt in group:
            tlen = len(txt)
            if cur_ids and (cur_len + tlen > max_chars or cur_len >= target_chars or tlen >= target_chars):
                flush()
            cur_ids.append(fid)
            cur_parts.append(txt)
            cur_len += tlen
            if cur_len >= target_chars:
                flush()
        flush()
    return packed


# ---------------------------------------------------------------------------
# Law #3: Rich AST-Symbol + Cross-File Import Back Join-Table Binder (H2)
# ---------------------------------------------------------------------------

def extract_file_join_entry(
    file_id: str,
    source: str,
    max_classes: int = 6,
    max_methods: int = 6,
    max_funcs: int = 8,
    max_consts: int = 5,
    max_imports: int = 5,
    stale_reason: str = "",
) -> str:
    """Extract a compact 1-line AST symbol + cross-file import signature for Back Join-Table."""
    clean_src = _strip_file_wrappers(source)
    sym_parts: List[str] = []
    imports: List[str] = []

    if file_id.endswith(".py") or "def " in clean_src or "class " in clean_src:
        try:
            tree = ast.parse(clean_src)
            classes = 0
            funcs = 0
            consts = 0
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and classes < max_classes:
                    methods = [
                        m.name for m in node.body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ][:max_methods]
                    if methods:
                        sym_parts.append(f"class {node.name}[{','.join(methods)}]")
                    else:
                        sym_parts.append(f"class {node.name}")
                    classes += 1
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and funcs < max_funcs:
                    sym_parts.append(f"def {node.name}()")
                    funcs += 1
                elif isinstance(node, ast.Assign) and consts < max_consts:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id.isupper() and len(tgt.id) >= 4:
                            sym_parts.append(tgt.id)
                            consts += 1
                            break
                elif isinstance(node, ast.ImportFrom) and node.module and len(imports) < max_imports:
                    mod = node.module.split(".")[-1]
                    if mod not in imports:
                        imports.append(mod)
                elif isinstance(node, ast.Import) and len(imports) < max_imports:
                    for alias in node.names:
                        mod = alias.name.split(".")[0]
                        if mod not in imports:
                            imports.append(mod)
        except SyntaxError:
            pass

    if not sym_parts:
        for c in _CLASS_RE.findall(clean_src)[:max_classes]:
            sym_parts.append(f"class {c}")
        for fn in _DEF_RE.findall(clean_src)[:max_funcs]:
            sym_parts.append(f"def {fn}()")
        if not sym_parts and file_id.endswith(".rs"):
            for st in _RUST_STRUCT_RE.findall(clean_src)[:max_classes]:
                sym_parts.append(f"struct {st}")
            for fn in _RUST_FN_RE.findall(clean_src)[:max_funcs]:
                sym_parts.append(f"fn {fn}()")
        if not sym_parts and file_id.endswith((".cu", ".cuh", ".cpp", ".cc", ".c", ".h", ".hpp")):
            for fn in _CPP_FN_RE.findall(clean_src)[:max_funcs]:
                if fn not in ("if", "for", "while", "switch", "return"):
                    sym_parts.append(f"fn {fn}()")
        for cn in _CONST_RE.findall(clean_src)[:max_consts]:
            sym_parts.append(cn)

    sym_str = "; ".join(sym_parts) if sym_parts else "(data/config)"
    imp_str = f" | imports: {','.join(imports)}" if imports else ""
    stale_str = f" [STALE: {stale_reason}]" if stale_reason else ""
    return f"- [{file_id}]{stale_str} symbols: {sym_str}{imp_str}"


def build_rich_join_table(
    files: Sequence[Tuple[str, str]],
    header_label: str = "LIVE LINKAGE JOIN-TABLE",
    max_entries: int = 48,
    min_files: int = 2,
    stale_flags: Optional[Dict[str, str]] = None,
    ruled_out: Optional[Sequence[str]] = None,
) -> str:
    """Engine Law #3 (H2): Build ~300-600t Rich AST-Symbol + Import Back Join-Table Binder.

    Honors Engine Law #7 (Single-File Guard): returns empty string when ``len(files) < min_files``.
    """
    if len(files) < min_files:
        return ""
    stale_map = stale_flags or {}
    lines = [
        "\n--- END OF REPOSITORY CONTEXT ---",
        f"### {header_label} ({len(files)} mounted files)",
    ]
    for fid, src in list(files)[:max_entries]:
        lines.append(extract_file_join_entry(fid, src, stale_reason=stale_map.get(fid, "")))
    if len(files) > max_entries:
        lines.append(f"- ... (+{len(files) - max_entries} additional mounted files)")
    if ruled_out:
        lines.append("- [RULED_OUT_DEAD_ENDS]: " + " | ".join(str(x) for x in ruled_out[-6:]))
    lines.append(
        "Use the exact mounted file paths and symbol definitions above; all files are current and authoritative.\n"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Law #4: Schema-in-Tail (Positive Phrasing)
# ---------------------------------------------------------------------------

def has_negative_phrasing(text: str) -> bool:
    return bool(_NEGATIVE_PHRASING_RE.search(text or ""))


def build_schema_in_tail(
    contract: str,
    tool_names: Sequence[str] = (),
    output_format: str = "",
    strict_positive: bool = True,
) -> str:
    """Engine Law #4: Emit a positively-phrased S3/tail output & tool contract right before user turn."""
    contract_clean = contract.strip()
    if strict_positive and has_negative_phrasing(contract_clean):
        raise ValueError(
            "Law #4 violation: Schema-in-Tail contract contains negative phrasing "
            "('do not'/'never'/'must not'). Rephrase positively to state the exact desired output."
        )
    lines = ["### OUTPUT & TOOL CONTRACT (AUTHORITATIVE)"]
    if output_format:
        lines.append(f"- Format: {output_format.strip()}")
    if tool_names:
        lines.append("- Available tools: " + ", ".join(str(t) for t in tool_names))
    lines.append(f"- Requirements: {contract_clean}")
    lines.append("- Ground every symbol, line, and file path strictly in the live mounted files above.")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Law #5: min_brick_tokens = 256 Inline Tail Routing + Canary Hygiene
# ---------------------------------------------------------------------------

def partition_bricks_and_inline_tail(
    files: Sequence[Tuple[str, str]],
    min_brick_tokens: int = MIN_BRICK_TOKENS,
    min_brick_chars: int = MIN_BRICK_CHARS,
    token_counter: Optional[TokenCounter] = None,
    keep_at_least_one_brick: bool = False,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Engine Law #5: Route <256t / <1024-char hot entities to S2 Inline Tail (0 ms).

    Returns ``(brick_files, inline_tail_files)``.
    """
    bricks: List[Tuple[str, str]] = []
    inline: List[Tuple[str, str]] = []
    for fid, txt in files:
        toks = count_tokens(txt, token_counter)
        if toks < min_brick_tokens or len(txt) < min_brick_chars:
            inline.append((fid, txt))
        else:
            bricks.append((fid, txt))
    if keep_at_least_one_brick and not bricks and inline:
        bricks.append(inline.pop(0))
    return bricks, inline


def sanitize_recently_done(
    done_items: Sequence[str],
    deleted_canaries: Sequence[str],
) -> List[str]:
    """Engine Law #5 Canary Hygiene: drop any [RECENTLY_DONE] entries that echo deleted canaries."""
    needles = [c.strip() for c in deleted_canaries if c and c.strip()]
    if not needles:
        return [str(item) for item in done_items]
    cleaned: List[str] = []
    for item in done_items:
        text = str(item)
        if any(needle in text for needle in needles):
            continue
        cleaned.append(text)
    return cleaned


# ---------------------------------------------------------------------------
# Law #6: Patchable Slot-0 `__repo_map__`
# ---------------------------------------------------------------------------

def build_slot0_repo_map(files: Sequence[Tuple[str, str]]) -> str:
    """Engine Law #6 (respecting Law #7): Auto-generated patchable Slot-0 symbol index."""
    if len(files) <= 1:
        return ""
    lines = ["\n[REPOSITORY FILE MAP]"]
    for fid, body in files:
        defs = re.findall(r"^(?:class|def)\s+([A-Za-z0-9_]+)", body, re.M)[:6]
        consts = re.findall(r"^([A-Z][A-Z0-9_]{4,})\s*=", body, re.M)[:6]
        lines.append(f"  - {fid} | consts={','.join(consts)} | defs={','.join(defs)}")
    return "\n".join(lines) + "\n"


class Slot0RepoMap:
    """Mutable, patchable Slot-0 `__repo_map__` manager (never frozen in T0)."""

    SLOT_ID: str = "__repo_map__"

    def __init__(self, files: Sequence[Tuple[str, str]]) -> None:
        self._order: List[str] = [fid for fid, _ in files]
        self._files: Dict[str, str] = {fid: txt for fid, txt in files}
        self.revision: int = 1

    @property
    def active(self) -> bool:
        """Honors Engine Law #7: Slot-0 repo map is active only for multi-file contexts."""
        return len(self._order) >= 2

    def render(self) -> str:
        return build_slot0_repo_map([(fid, self._files[fid]) for fid in self._order])

    def initial_slots(self) -> List[Dict[str, str]]:
        slots = [{"id": fid, "text": self._files[fid]} for fid in self._order]
        if self.active:
            return [{"id": self.SLOT_ID, "text": self.render()}] + slots
        return slots

    def apply_patch(self, patches: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
        """Update tracked files and emit full patch list including refreshed Slot-0 `__repo_map__`."""
        for p in patches:
            fid = str(p["id"])
            if fid not in self._files:
                self._order.append(fid)
            self._files[fid] = str(p["text"])
        self.revision += 1
        out = [{"id": str(p["id"]), "text": str(p["text"])} for p in patches]
        if self.active:
            return [{"id": self.SLOT_ID, "text": self.render()}] + out
        return out


# ---------------------------------------------------------------------------
# Law #7: Single-File Guard (n_files <= 1)
# ---------------------------------------------------------------------------

def is_single_file_context(files: Sequence[Tuple[str, str]]) -> bool:
    return len(files) <= 1


@dataclass(frozen=True)
class SingleFileGuardDecision:
    is_single_file: bool
    include_slot0_repo_map: bool
    include_brick0: bool
    include_back_binder: bool
    gdn_compose_mode: str  # "NAIVE_LAST" on single-file, "NAIVE_ZERO" on multi-file modular
    pos_delta: int         # 0 on single-file


def evaluate_single_file_guard(files: Sequence[Tuple[str, str]]) -> SingleFileGuardDecision:
    """Engine Law #7: Skip Slot-0 repo map, Brick-0, and Back Binder when n_files <= 1."""
    if is_single_file_context(files):
        return SingleFileGuardDecision(
            is_single_file=True,
            include_slot0_repo_map=False,
            include_brick0=False,
            include_back_binder=False,
            gdn_compose_mode="NAIVE_LAST",
            pos_delta=0,
        )
    return SingleFileGuardDecision(
        is_single_file=False,
        include_slot0_repo_map=True,
        include_brick0=True,
        include_back_binder=True,
        gdn_compose_mode="NAIVE_ZERO",
        pos_delta=-1,  # dynamic target offset during multi-file modular assembly
    )


# ---------------------------------------------------------------------------
# Law #8: Earned-Signal "Open-Tab Last" Ordering (Zero Oracle)
# ---------------------------------------------------------------------------

def rank_files_by_prompt_overlap(
    prompt: str,
    files: Sequence[Tuple[str, str]],
    open_tabs: Sequence[str] = (),
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Engine Law #8 (Zero-Oracle): Rank mounted files by prompt/open-tab overlap, hottest LAST.

    Places the hottest 1-2 active files LAST right before Back Binder so all 30 Gated DeltaNet
    layers enter `<think>` causally warm on the exact files under the cursor.
    """
    prompt_low = (prompt or "").lower()
    prompt_words = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{3,}", prompt_low))
    open_tab_set = {str(t).strip().lower() for t in open_tabs if t and str(t).strip()}

    scored: List[Tuple[float, int, str, str]] = []
    for idx, (fid, content) in enumerate(files):
        fp_low = fid.lower()
        stem = Path(fp_low).stem
        parts = [
            p for p in re.split(r"[/._-]", fp_low)
            if len(p) >= 3 and p not in ("py", "django", "sympy", "core", "models", "db", "src")
        ]
        score = 0.0
        if fp_low in open_tab_set or any(fp_low.endswith("/" + t) or t.endswith("/" + fp_low) for t in open_tab_set):
            score += 120.0
        if fp_low in prompt_low:
            score += 100.0
        if stem in prompt_words and stem not in ("__init__", "utils", "base", "tests"):
            score += 25.0
        for p in parts:
            if p in prompt_words:
                score += 8.0
        defs = set(
            m.lower()
            for m in re.findall(r"^(?:class|def)\s+([A-Za-z_][A-Za-z0-9_]{3,})", content, re.M)
        )
        score += 3.0 * len(defs & prompt_words)
        scored.append((score, idx, fid, content))

    scored.sort(key=lambda x: (x[0], x[1]))
    ordered = [(fid, content) for _, _, fid, content in scored]
    top_hot = [fid for sc, _, fid, _ in scored[-2:] if sc > 0]
    return ordered, top_hot


# ---------------------------------------------------------------------------
# Law #9: Referential Integrity & Round-Robin Balanced Tight Brick-0 (~580-680t)
# ---------------------------------------------------------------------------

def build_balanced_brick0(
    files: Sequence[Tuple[str, str]],
    repo: str = "repo",
    min_chars: int = DEFAULT_BRICK0_MIN_CHARS,
    max_chars: int = DEFAULT_BRICK0_MAX_CHARS,
    min_tokens: int = WARM_MANIFOLD_MIN_TOKENS,
    token_counter: Optional[TokenCounter] = None,
) -> str:
    """Engine Law #9 + Law #1 + Law #7: Round-robin balanced tight Brick-0 (~580-680t).

    - Honors Law #7: returns "" if len(files) <= 1.
    - Every mounted file receives a header and round-robin symbol budget so late files are NEVER starved.
    - Strictly derived from the exact currently mounted files (zero phantom files/symbols).
    - Guarantees >= min_tokens (512t Warm-Manifold Floor) using strictly in-domain excerpts.
    """
    if len(files) <= 1:
        return ""

    n = len(files)
    mounted_bases = {Path(p).stem for p, _ in files}
    parsed = [(fp, parse_file_ast(code, mounted_bases, file_id=fp)) for fp, code in files]

    blocks: List[List[str]] = [[f"## {fp}"] for fp, _ in parsed]
    queues: List[List[str]] = []
    for fp, (classes, funcs, imports) in parsed:
        q: List[str] = []
        if imports:
            q.append("  imports: " + "; ".join(imports[:6]))
        for cname, cdoc, meths in classes:
            head = f"  class {cname}" + (f" # {cdoc}" if cdoc else "")
            q.append(head)
            for msig in meths[:12]:
                q.append(f"    - def {msig}")
        for fsig, fdoc in funcs[:12]:
            q.append(f"  - def {fsig}" + (f" # {fdoc}" if fdoc else ""))
        queues.append(q)

    header = [
        f"### MOUNTED REPOSITORY INDEX ({repo}, {len(files)} mounted files)",
        "Every file listed below is mounted verbatim in the context that follows.",
        "",
    ]
    total = sum(len(x) + 1 for x in header) + sum(len(b[0]) + 1 for b in blocks) + 40

    # Round-robin Pass 1: give every mounted file equal turns so late files are NEVER starved
    # Guarantee at least 1 symbol line per file if queue is non-empty, even if many files exist.
    for i in range(n):
        if queues[i]:
            line = queues[i].pop(0)
            blocks[i].append(line)
            total += len(line) + 1

    progress = True
    while progress and total < max_chars:
        progress = False
        for i in range(n):
            if queues[i] and total < max_chars:
                line = queues[i].pop(0)
                blocks[i].append(line)
                total += len(line) + 1
                progress = True

    # Round-robin Pass 2: if still under min_chars, top up with in-domain code lines from mounted files
    if total < min_chars:
        excerpt_queues: List[List[str]] = []
        for _, code in files:
            clean_src = _strip_file_wrappers(code)
            excerpt_queues.append([
                ln.rstrip()[:100]
                for ln in clean_src.splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ][:18])
        prog2 = True
        while prog2 and total < min_chars:
            prog2 = False
            for i in range(n):
                if excerpt_queues[i] and total < min_chars:
                    s = "  | " + excerpt_queues[i].pop(0)
                    blocks[i].append(s)
                    total += len(s) + 1
                    prog2 = True

    lines = list(header)
    for b in blocks:
        lines.extend(b)
    lines.append("### END MOUNTED REPOSITORY INDEX\n")
    brick0 = "\n".join(lines)

    # Guarantee Law #1 (>= 512 tokens) strictly in-domain
    if count_tokens(brick0, token_counter) < min_tokens:
        brick0 = ensure_warm_manifold_floor(brick0, files, min_tokens=min_tokens, token_counter=token_counter)
    return brick0


@dataclass
class IntegrityReport:
    ok: bool
    phantom_files: List[str] = field(default_factory=list)
    starved_brick0_files: List[str] = field(default_factory=list)
    starved_binder_files: List[str] = field(default_factory=list)
    phantom_symbols: List[str] = field(default_factory=list)
    off_domain_detected: bool = False


def verify_referential_integrity(
    brick0_text: str,
    binder_text: str,
    mounted_files: Sequence[Tuple[str, str]],
) -> IntegrityReport:
    """Engine Law #9 audit: verify zero phantom files, zero phantom symbols, and zero starved files."""
    mounted_map = {fid: src for fid, src in mounted_files}
    mounted_set = set(mounted_map.keys())
    phantom_files: List[str] = []
    starved_brick0: List[str] = []
    starved_binder: List[str] = []
    phantom_symbols: List[str] = []

    brick0_files: List[str] = re.findall(r"^##\s+([^\n]+)$", brick0_text or "", re.M)
    binder_files: List[str] = re.findall(r"^-\s+\[([^\]]+)\]", binder_text or "", re.M)
    # Ignore ledger lines like [RULED_OUT_DEAD_ENDS]
    binder_files = [f for f in binder_files if not f.isupper()]

    for f in brick0_files:
        if f not in mounted_set and f not in phantom_files:
            phantom_files.append(f)
    for f in binder_files:
        if f not in mounted_set and f not in phantom_files:
            phantom_files.append(f)

    if len(mounted_files) >= 2:
        b0_set = set(brick0_files)
        bn_set = set(binder_files)
        for fid, _ in mounted_files:
            if fid not in b0_set:
                starved_brick0.append(fid)
            if fid not in bn_set:
                starved_binder.append(fid)

    # Verify symbol references in Brick-0 under each `## <path>` block exist in that file
    cur_file: Optional[str] = None
    for ln in (brick0_text or "").splitlines():
        m_hdr = re.match(r"^##\s+([^\n]+)$", ln)
        if m_hdr:
            cur_file = m_hdr.group(1).strip()
            continue
        if cur_file and cur_file in mounted_map:
            src = mounted_map[cur_file]
            m_cls = re.match(r"^\s+class\s+([A-Za-z_][A-Za-z0-9_]*)", ln)
            if m_cls and m_cls.group(1) not in src:
                phantom_symbols.append(f"{cur_file}::class {m_cls.group(1)}")
            m_def = re.match(r"^\s+-\s+def\s+([A-Za-z_][A-Za-z0-9_]*)\(", ln)
            if m_def and m_def.group(1) not in src:
                phantom_symbols.append(f"{cur_file}::def {m_def.group(1)}")

    off_dom = has_off_domain_primer(brick0_text or "")
    ok = not (phantom_files or starved_brick0 or starved_binder or phantom_symbols or off_dom)
    return IntegrityReport(
        ok=ok,
        phantom_files=phantom_files,
        starved_brick0_files=starved_brick0,
        starved_binder_files=starved_binder,
        phantom_symbols=phantom_symbols,
        off_domain_detected=off_dom,
    )


# ---------------------------------------------------------------------------
# Pluggable CuratorPolicy Interface (Future 0.5B-2B Curator Micro-Model + Relational KV-DB)
# ---------------------------------------------------------------------------

@dataclass
class CuratorCandidate:
    file_id: str
    content: str
    token_estimate: int = 0
    pinned: bool = False
    heat: float = 0.0
    stale_reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.token_estimate <= 0:
            self.token_estimate = estimate_tokens(self.content)


@dataclass
class CuratorDecision:
    mounted_files: List[Tuple[str, str]]
    inline_tail_files: List[Tuple[str, str]]
    evicted_ids: List[str]
    hot_last_ids: List[str]
    policy_name: str
    scores: Dict[str, float] = field(default_factory=dict)


class CuratorPolicy(ABC):
    """Abstract interface for KV-DB selection, ordering, and mid-stream fetch/evict policies.

    Designed so `HeuristicCuratorPolicy` (zero-GPU, Laws #2/#5/#8/#9) can be cleanly swapped
    for a learned `0.5B-2B` Curator Micro-Model + Relational KV-DB with zero adapter churn.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable policy identifier logged in telemetry."""

    @abstractmethod
    def rank_and_select(
        self,
        prompt: str,
        candidates: Sequence[CuratorCandidate],
        token_budget: int,
        open_tabs: Sequence[str] = (),
        min_brick_tokens: int = MIN_BRICK_TOKENS,
    ) -> CuratorDecision:
        """Select, budget-fit, partition (bricks vs S2 inline tail), and order files."""

    @abstractmethod
    def should_fetch_or_evict(
        self,
        live_signals: Dict[str, float],
        mounted_ids: Sequence[str],
    ) -> Dict[str, Any]:
        """Consume live Helios decode signals (H_top20, QSA margin, DFlash2 survival) to propose KV actions."""

    def record_outcome(self, decision: CuratorDecision, telemetry: Dict[str, Any]) -> None:
        """Optional feedback hook for online / offline Curator training flywheels."""
        return None


class HeuristicCuratorPolicy(CuratorPolicy):
    """Default zero-oracle Engine Laws (#5 + #8) policy implementing `CuratorPolicy`."""

    @property
    def name(self) -> str:
        return "heuristic_laws58_v1"

    def rank_and_select(
        self,
        prompt: str,
        candidates: Sequence[CuratorCandidate],
        token_budget: int,
        open_tabs: Sequence[str] = (),
        min_brick_tokens: int = MIN_BRICK_TOKENS,
    ) -> CuratorDecision:
        pairs = [(c.file_id, c.content) for c in candidates]
        cand_map = {c.file_id: c for c in candidates}
        ordered, hot_last = rank_files_by_prompt_overlap(prompt, pairs, open_tabs=open_tabs)

        # Keep pinned + hottest files within token_budget (walk from hottest backwards to keep open tabs)
        selected_rev: List[Tuple[str, str]] = []
        evicted: List[str] = []
        used = 0

        # First reserve pinned items
        pinned_ids = {c.file_id for c in candidates if c.pinned}
        for fid, txt in reversed(ordered):
            toks = cand_map[fid].token_estimate
            if fid in pinned_ids or (used + toks <= token_budget):
                selected_rev.append((fid, txt))
                used += toks
            else:
                evicted.append(fid)

        selected = list(reversed(selected_rev))
        brick_files, inline_files = partition_bricks_and_inline_tail(
            selected,
            min_brick_tokens=min_brick_tokens,
        )
        scores = {fid: float(i + 1) for i, (fid, _) in enumerate(ordered)}
        return CuratorDecision(
            mounted_files=brick_files,
            inline_tail_files=inline_files,
            evicted_ids=evicted,
            hot_last_ids=hot_last,
            policy_name=self.name,
            scores=scores,
        )

    def should_fetch_or_evict(
        self,
        live_signals: Dict[str, float],
        mounted_ids: Sequence[str],
    ) -> Dict[str, Any]:
        """Rule-based live uncertainty / thrashing trigger matching Blueprint §3 Discovery #3."""
        entropy_top20 = float(live_signals.get("h_top20", 0.0))
        qsa_margin = float(live_signals.get("qsa_score_margin", 1.0))
        dflash_survival = float(live_signals.get("dflash2_survival", 1.0))
        qsa_jaccard_churn = float(live_signals.get("qsa_jaccard_churn", 0.0))

        if dflash_survival < 0.35 and qsa_jaccard_churn > 0.65:
            return {"action": "dead_branch_rewind", "reason": "dflash2_survival_collapse_with_qsa_churn"}
        if qsa_margin < 0.05 and entropy_top20 > 2.2:
            return {"action": "kv_fetch", "reason": "flat_qsa_margin_and_high_entropy"}
        return {"action": "continue", "reason": "nominal", "mounted_count": len(mounted_ids)}


# ---------------------------------------------------------------------------
# Unified Context Assembler (All 9 Laws Together)
# ---------------------------------------------------------------------------

@dataclass
class AssembledContext:
    brick0: str
    ordered_bricks: List[Tuple[str, str]]
    inline_tail_files: List[Tuple[str, str]]
    back_binder: str
    schema_in_tail: str
    single_file_guard: SingleFileGuardDecision
    hot_last_ids: List[str]
    integrity: IntegrityReport
    rendered_prompt: str
    parse_special: bool = PARSE_SPECIAL_DEFAULT

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "n_bricks": len(self.ordered_bricks),
            "n_inline_tail": len(self.inline_tail_files),
            "is_single_file": self.single_file_guard.is_single_file,
            "gdn_compose_mode": self.single_file_guard.gdn_compose_mode,
            "hot_last_ids": self.hot_last_ids,
            "brick0_tokens_est": estimate_tokens(self.brick0),
            "back_binder_tokens_est": estimate_tokens(self.back_binder),
            "integrity_ok": self.integrity.ok,
            "parse_special": self.parse_special,
        }


def assemble_kvlink_context(
    files: Sequence[Tuple[str, str]],
    prompt: str,
    repo: str = "repo",
    open_tabs: Sequence[str] = (),
    schema_contract: str = "",
    tool_names: Sequence[str] = (),
    output_format: str = "",
    stale_flags: Optional[Dict[str, str]] = None,
    ruled_out: Optional[Sequence[str]] = None,
    min_brick_tokens: int = MIN_BRICK_TOKENS,
    token_budget: int = 131072,
    curator: Optional[CuratorPolicy] = None,
    parse_special: bool = PARSE_SPECIAL_DEFAULT,
    token_counter: Optional[TokenCounter] = None,
) -> AssembledContext:
    """Apply Engine Laws #1-#9 + Guards end-to-end to produce a Flare-ready prompt assembly."""
    validate_parse_special(parse_special)
    guard = evaluate_single_file_guard(files)

    if guard.is_single_file:
        ordered_bricks = list(files)
        inline_tail_files: List[Tuple[str, str]] = []
        hot_last_ids = [files[0][0]] if files else []
        brick0 = ""
        back_binder = ""
    else:
        policy = curator or HeuristicCuratorPolicy()
        candidates = [
            CuratorCandidate(
                file_id=fid,
                content=txt,
                token_estimate=count_tokens(txt, token_counter),
                stale_reason=(stale_flags or {}).get(fid, ""),
            )
            for fid, txt in files
        ]
        decision = policy.rank_and_select(
            prompt=prompt,
            candidates=candidates,
            token_budget=token_budget,
            open_tabs=open_tabs,
            min_brick_tokens=min_brick_tokens,
        )
        ordered_bricks = decision.mounted_files
        inline_tail_files = decision.inline_tail_files
        hot_last_ids = decision.hot_last_ids
        all_mounted = ordered_bricks + inline_tail_files

        brick0 = build_balanced_brick0(
            all_mounted,
            repo=repo,
            token_counter=token_counter,
        )
        back_binder = build_rich_join_table(
            all_mounted,
            stale_flags=stale_flags,
            ruled_out=ruled_out,
        )

    schema_tail = (
        build_schema_in_tail(schema_contract, tool_names=tool_names, output_format=output_format)
        if schema_contract
        else ""
    )

    all_active = ordered_bricks + inline_tail_files
    integrity = verify_referential_integrity(brick0, back_binder, all_active)

    parts: List[str] = []
    if brick0:
        parts.append(brick0)
    for fid, txt in ordered_bricks:
        if f"### FILE: {fid}" in txt:
            parts.append(txt)
        else:
            parts.append(f"### FILE: {fid}\n{txt}")
    if inline_tail_files:
        parts.append("\n### [S2 INLINE SMALL FILES — CURRENT & AUTHORITATIVE]")
        for fid, txt in inline_tail_files:
            parts.append(f"### FILE: {fid}\n{txt}")
    if back_binder:
        parts.append(back_binder)
    if schema_tail:
        parts.append(schema_tail)
    parts.append(prompt)

    return AssembledContext(
        brick0=brick0,
        ordered_bricks=ordered_bricks,
        inline_tail_files=inline_tail_files,
        back_binder=back_binder,
        schema_in_tail=schema_tail,
        single_file_guard=guard,
        hot_last_ids=hot_last_ids,
        integrity=integrity,
        rendered_prompt="\n".join(parts),
        parse_special=parse_special,
    )
