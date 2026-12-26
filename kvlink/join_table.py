"""KVLink v0.4.2 Engine Laws (#1-#9), Rich AST+Import Join-Table, Cohesive Packer & CuratorPolicy.

Canonical reference implementation aligned 1:1 with `docs/CROSS_BACKEND_CONTRACT.md` §2.1
and `kvlink_flare_adapter/laws.py` across both GPU 0 (Flare/Helios) and GPU 1 (llama.cpp):
  - Law #1: Warm-Manifold Floor (>= 512t, strictly in-domain — never off-domain prose)
  - Law #2 (H6): Cohesive 4k-8k directory/package brick packing (never split mid-AST)
  - Law #3 (H2): Rich AST-Symbol + Cross-File Import Back Join-Table Binder + [STALE] flags
  - Law #5: min_brick_tokens = 256 / < 1,024-char inline tail routing (0 ms)
  - Law #7: Single-File Guard (n_files <= 1 skips Brick-0, Slot-0 map & Back Join-Table)
  - Law #8: Earned-Signal "Open-Tab Last" ordering (zero oracle, hottest 1-2 files LAST)
  - Law #9: Referential Integrity & Round-Robin Balanced Tight Brick-0 (~580-680t, zero phantoms)
  - Pluggable `CuratorPolicy` / `HeuristicCuratorPolicy` seam for future learned Curator models
  - `extract_local_mismatch_window` for real IDE `edit_file` ~100 ms warm-KV 1-retry bounce-back
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import re
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from kvlink.shown_name import shown_name

WARM_MANIFOLD_MIN_TOKENS: int = 512
MIN_BRICK_TOKENS: int = 256
MIN_BRICK_CHARS: int = 1024
DEFAULT_BRICK0_MIN_CHARS: int = 2350  # ~588 tokens (safely clears 512t Warm-Manifold cliff)
DEFAULT_BRICK0_MAX_CHARS: int = 2750  # ~688 tokens (tight balanced index for M<=21 files)
DEFAULT_BRICK0_CHARS_PER_FILE: int = 128  # adaptive floor so M=24..64 workspaces never starve defs
DEFAULT_BRICK0_HARD_MAX_CHARS: int = 8192  # ~2,048t ceiling even at M>=64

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
_JS_CLASS_RE = re.compile(r"^\s*(?:export\s+(?:default\s+)?)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)\b", re.M)
_JS_FN_RE = re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(", re.M)
_JS_ARROW_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>",
    re.M,
)
_JS_CONST_RE = re.compile(r"^\s*export\s+(?:const|let|var)\s+([A-Z][A-Z0-9_]{2,})\b", re.M)
_JS_IMPORT_RE = re.compile(r"""^\s*import\s+[^;\n]*?\s+from\s+['"]([^'"]+)['"]""", re.M)
_GO_TYPE_RE = re.compile(r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(?:struct|interface)\b", re.M)
_GO_FN_RE = re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.M)
_SR_BLOCK_RE = re.compile(
    r"(?:(?:###\s*FILE:\s*|\*\*|`)?([A-Za-z0-9_./-]+\.[A-Za-z0-9]+)(?:\*\*|`)?\s*\n)?"
    r"(?:```[a-zA-Z0-9_+-]*\n)?<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE",
    re.S,
)

TokenCounter = Callable[[str], int]


def estimate_tokens(text: str) -> int:
    """Deterministic ~4 chars/token estimator when no tokenizer callable is passed."""
    if not text:
        return 0
    char_est = (len(text) + 3) // 4
    word_est = len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text))
    return max(char_est, int(word_est * 0.75))


def count_tokens(text: str, token_counter: Optional[TokenCounter] = None) -> int:
    if token_counter is not None:
        return int(token_counter(text))
    return estimate_tokens(text)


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
            elif file_id.endswith((".js", ".mjs", ".cjs", ".ts", ".jsx", ".tsx")):
                for name in _JS_CLASS_RE.findall(clean_src):
                    classes.append((name, "", []))
                seen_js: Set[str] = set()
                for name in _JS_FN_RE.findall(clean_src) + _JS_ARROW_RE.findall(clean_src):
                    if name not in seen_js:
                        seen_js.add(name)
                        funcs.append((f"{name}()", ""))
                for imp in _JS_IMPORT_RE.findall(clean_src):
                    base = Path(imp).stem
                    if (not mounted_bases) or base in mounted_bases or imp not in imports:
                        if imp not in imports:
                            imports.append(imp)
            elif file_id.endswith(".go"):
                for name in _GO_TYPE_RE.findall(clean_src):
                    classes.append((name, "", []))
                for name in _GO_FN_RE.findall(clean_src):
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
    kept = [ln for ln in text.splitlines() if not any(marker in ln for marker in _OFF_DOMAIN_PRIMER_MARKERS)]
    return "\n".join(kept).strip()


def ensure_warm_manifold_floor(
    brick0_text: str,
    mounted_files: Sequence[Tuple[str, str]],
    min_tokens: int = WARM_MANIFOLD_MIN_TOKENS,
    token_counter: Optional[TokenCounter] = None,
    heading: str = "### IN-DOMAIN MANIFOLD EXCERPTS (STRICTLY FROM MOUNTED FILES)",
) -> str:
    """Engine Law #1: Guarantee Brick-0 clears >= 512 tokens strictly using in-domain content."""
    cleaned = strip_off_domain_primer(brick0_text)
    if count_tokens(cleaned, token_counter) >= min_tokens:
        return cleaned
    if not mounted_files:
        raise ValueError(
            f"Law #1 violation: Brick-0 has {count_tokens(cleaned, token_counter)}t < {min_tokens}t "
            "and no in-domain mounted_files were provided."
        )
    lines = [cleaned] if cleaned else []
    lines.append(f"\n{heading}")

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
            lines.append(f"  [{shown_name(fid)}] {q[pos]}")
            cursor[idx] += 1
        elif all(cursor[j] >= len(file_queues[j][2]) for j in range(len(file_queues))):
            classes, funcs, _ = parse_file_ast(src_code, file_id=fid)
            summary_bits = [f"class {c[0]}" for c in classes] + [f"def {f[0]}" for f in funcs]
            lines.append(f"  [{shown_name(fid)}] summary: {', '.join(summary_bits) if summary_bits else q[0]}")
        idx = (idx + 1) % len(file_queues)
        safety += 1
    result = "\n".join(lines).rstrip() + "\n"
    if has_off_domain_primer(result):
        raise RuntimeError("Law #1 invariant failure: off-domain primer leaked into Brick-0")
    return result


# ---------------------------------------------------------------------------
# Law #3 (H2): Rich AST-Symbol + Cross-File Import Back Join-Table Binder
# ---------------------------------------------------------------------------

_names_known: Dict[Tuple[object, ...], str] = {}  # what `_names_in` found, by the hash of the text; the text itself is not kept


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
    limits = (max_classes, max_methods, max_funcs, max_consts, max_imports)
    # The line depends on nothing but this, and parsing every loaded file took a sixth of the time before every question.
    key = (file_id, hashlib.sha256(source.encode("utf-8", errors="surrogatepass")).digest(), limits)
    names = _names_known.get(key)
    if names is None:
        if len(_names_known) >= 4096:
            _names_known.clear()
        names = _names_known[key] = _names_in(file_id, source, *limits)
    stale_str = f" [STALE: {stale_reason}]" if stale_reason else ""
    return f"- [{shown_name(file_id)}]{stale_str} symbols: {names}"


def _names_in(
    file_id: str, source: str, max_classes: int, max_methods: int, max_funcs: int, max_consts: int, max_imports: int
) -> str:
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
        if not sym_parts and file_id.endswith((".js", ".mjs", ".cjs", ".ts", ".jsx", ".tsx")):
            for cls in _JS_CLASS_RE.findall(clean_src)[:max_classes]:
                sym_parts.append(f"class {cls}")
            seen_js: Set[str] = set()
            for fn in _JS_FN_RE.findall(clean_src) + _JS_ARROW_RE.findall(clean_src):
                if fn not in seen_js and len(seen_js) < max_funcs:
                    seen_js.add(fn)
                    sym_parts.append(f"fn {fn}()")
            for cn in _JS_CONST_RE.findall(clean_src)[:max_consts]:
                if cn not in sym_parts:
                    sym_parts.append(cn)
            for imp in _JS_IMPORT_RE.findall(clean_src):
                if imp not in imports and len(imports) < max_imports:
                    imports.append(imp)
        if not sym_parts and file_id.endswith(".go"):
            for st in _GO_TYPE_RE.findall(clean_src)[:max_classes]:
                sym_parts.append(f"type {st}")
            for fn in _GO_FN_RE.findall(clean_src)[:max_funcs]:
                sym_parts.append(f"func {fn}()")
        for cn in _CONST_RE.findall(clean_src)[:max_consts]:
            if cn not in sym_parts:
                sym_parts.append(cn)

    sym_str = "; ".join(sym_parts) if sym_parts else "(data/config)"
    imp_str = f" | imports: {','.join(imports)}" if imports else ""
    return sym_str + imp_str


def build_rich_join_table(
    files: Sequence[Tuple[str, str]],
    header_label: str = "LIVE LINKAGE JOIN-TABLE",
    max_entries: int = 128,
    min_files: int = 2,
    stale_flags: Optional[Dict[str, str]] = None,
    ruled_out: Optional[Sequence[str]] = None,
    footer: Optional[str] = None,
) -> str:
    """Build a compact ~300-600t Rich AST-Symbol + Cross-File Import Back Join-Table (H2).

    Engine Law #7 (Single-File Guard): Returns empty string when len(files) < min_files
    so single-file contexts are never polluted with redundant multi-file scaffolding.

    Stage 35B Forensics: Defaults to a passive structural end-delimiter rather than an
    imperative instruction line so small instruct models do not trigger verbose multi-file
    walkthroughs. Pass `footer="..."` to supply a custom closing note or `footer=""` for none.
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
    if footer is None:
        lines.append(f"### END {header_label}\n")
    elif footer:
        lines.append(footer.rstrip("\n") + "\n")
    else:
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Law #2 (H6): Cohesive 4k-8k Package Brick Packer
# ---------------------------------------------------------------------------

def pack_cohesive_files(
    files: Sequence[Tuple[str, str]],
    target_chars: int = 18000,
    max_chars: int = 32000,
) -> List[Dict[str, object]]:
    """H6 Cohesive 4k-8k Package Brick Packer for Modular .kvb compilation.

    Groups small sibling files in the same directory/package into cohesive ~4k-8k-token
    bricks (`target_chars ~ 18,000` chars) while keeping large files intact as single bricks.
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
# Law #5: Inline Small-File Partition Helper
# ---------------------------------------------------------------------------

def partition_bricks_and_inline_tail(
    files: Sequence[Tuple[str, str]],
    min_brick_tokens: int = MIN_BRICK_TOKENS,
    min_brick_chars: int = MIN_BRICK_CHARS,
    token_counter: Optional[TokenCounter] = None,
    keep_at_least_one_brick: bool = False,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Engine Law #5: Route <256t / <1024-char hot entities to S2 Inline Tail (0 ms)."""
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


# ---------------------------------------------------------------------------
# Law #8: Earned-Signal "Open-Tab Last" Ordering (Zero Oracle)
# ---------------------------------------------------------------------------

def rank_files_by_prompt_overlap(
    prompt: str,
    files: Sequence[Tuple[str, str]],
    open_tabs: Sequence[str] = (),
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """ZERO-ORACLE Earned-Signal 'Open-Tab Last' Ordering (Engine Law #8).

    Ranks mounted files strictly by lexical/identifier/open-tab overlap with the active user
    prompt/stack-trace (never peeking at gold labels) and places the hottest 1-2 active
    files LAST so all 30 Gated DeltaNet layers enter `<think>` causally warm on the exact
    files under the cursor.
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
        defs = set(m.lower() for m in re.findall(r"^(?:class|def)\s+([A-Za-z_][A-Za-z0-9_]{3,})", content, re.M))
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
    max_chars: Optional[int] = None,
    min_tokens: int = WARM_MANIFOLD_MIN_TOKENS,
    token_counter: Optional[TokenCounter] = None,
) -> str:
    """Engine Law #9 + Law #1 + Law #7: Round-robin balanced tight Brick-0 (~580-680t for M<=21).

    - Honors Law #7: returns "" when len(files) <= 1.
    - Every mounted file receives a header and round-robin symbol budget so late files are NEVER starved.
    - When `max_chars` is None, scales adaptively (`max(2750, min(8192, n * 128))`) so `M <= 21`
      stays byte-for-byte identical while `M = 24..64` never starves `def` symbols.
    - Strictly derived from the exact currently mounted files (zero phantom files/symbols).
    - Guarantees >= min_tokens (512t Warm-Manifold Floor) using strictly in-domain excerpts.
    """
    if len(files) <= 1:
        return ""

    n = len(files)
    effective_max_chars = (
        int(max_chars)
        if max_chars is not None
        else max(DEFAULT_BRICK0_MAX_CHARS, min(DEFAULT_BRICK0_HARD_MAX_CHARS, n * DEFAULT_BRICK0_CHARS_PER_FILE))
    )
    mounted_bases = {Path(p).stem for p, _ in files}
    parsed = [(fp, parse_file_ast(code, mounted_bases, file_id=fp)) for fp, code in files]

    blocks: List[List[str]] = [[f"## {shown_name(fp)}"] for fp, _ in parsed]
    queues: List[List[str]] = []
    for _, (classes, funcs, imports) in parsed:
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
        f"### MOUNTED REPOSITORY INDEX ({shown_name(repo)}, {len(files)} mounted files)",
        "Every file listed below is mounted verbatim in the context that follows.",
        "",
    ]
    total = sum(len(x) + 1 for x in header) + sum(len(b[0]) + 1 for b in blocks) + 40

    # Round-robin Pass 1: guarantee at least 1 symbol line per file if queue is non-empty
    for i in range(n):
        if queues[i]:
            line = queues[i].pop(0)
            blocks[i].append(line)
            total += len(line) + 1

    progress = True
    while progress and total < effective_max_chars:
        progress = False
        for i in range(n):
            if queues[i] and total < effective_max_chars:
                line = queues[i].pop(0)
                blocks[i].append(line)
                total += len(line) + 1
                progress = True

    # Round-robin Pass 2: if still under min_chars, top up with in-domain code excerpts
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
    starved_brick0_symbols: List[str] = field(default_factory=list)
    brick0_symbol_coverage: float = 1.0


def verify_referential_integrity(
    brick0_text: str,
    binder_text: str,
    mounted_files: Sequence[Tuple[str, str]],
    min_symbol_coverage: float = 0.0,
) -> IntegrityReport:
    """Engine Law #9 audit: verify zero phantom files/symbols and zero starved files or callables."""
    mounted_files = [(shown_name(fid), src) for fid, src in mounted_files]
    mounted_map = {fid: src for fid, src in mounted_files}
    mounted_set = set(mounted_map.keys())
    phantom_files: List[str] = []
    starved_brick0: List[str] = []
    starved_binder: List[str] = []
    phantom_symbols: List[str] = []
    starved_brick0_symbols: List[str] = []

    brick0_files: List[str] = re.findall(r"^##\s+([^\n]+)$", brick0_text or "", re.M)
    binder_files: List[str] = re.findall(r"^-\s+\[([^\]]+)\]", binder_text or "", re.M)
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

    emitted_defs_by_file: Dict[str, int] = defaultdict(int)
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
            if m_def:
                emitted_defs_by_file[cur_file] += 1
                if m_def.group(1) not in src:
                    phantom_symbols.append(f"{cur_file}::def {m_def.group(1)}")

    brick0_symbol_coverage = 1.0
    if len(mounted_files) >= 2:
        mounted_bases = {Path(p).stem for p, _ in mounted_files}
        expected_total = 0
        emitted_total = 0
        for fid, src in mounted_files:
            classes, funcs, _ = parse_file_ast(src, mounted_bases, file_id=fid)
            expected_defs = sum(min(len(meths), 12) for _, _, meths in classes) + min(len(funcs), 12)
            expected_total += expected_defs
            emitted_here = min(expected_defs, emitted_defs_by_file.get(fid, 0))
            emitted_total += emitted_here
            if expected_defs > 0 and emitted_defs_by_file.get(fid, 0) == 0:
                starved_brick0_symbols.append(fid)
        if expected_total > 0:
            brick0_symbol_coverage = round(emitted_total / expected_total, 4)

    off_dom = has_off_domain_primer(brick0_text or "")
    ok = not (
        phantom_files
        or starved_brick0
        or starved_binder
        or phantom_symbols
        or off_dom
        or starved_brick0_symbols
        or (brick0_symbol_coverage < float(min_symbol_coverage))
    )
    return IntegrityReport(
        ok=ok,
        phantom_files=phantom_files,
        starved_brick0_files=starved_brick0,
        starved_binder_files=starved_binder,
        phantom_symbols=phantom_symbols,
        off_domain_detected=off_dom,
        starved_brick0_symbols=starved_brick0_symbols,
        brick0_symbol_coverage=brick0_symbol_coverage,
    )


# ---------------------------------------------------------------------------
# Pluggable CuratorPolicy Interface (Aligned with Flare kvlink_flare_adapter)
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
    """Abstract interface for KV-DB selection, ordering, and mid-stream fetch/evict policies."""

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
        """Consume live decode signals (H_top20, QSA margin, DFlash2 survival) to propose KV actions."""

    def record_outcome(self, decision: CuratorDecision, telemetry: Dict[str, Any]) -> None:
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

        selected_rev: List[Tuple[str, str]] = []
        evicted: List[str] = []
        used = 0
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
# Real IDE `edit_file` Warm-KV 1-Retry Bounce-Back Helper
# ---------------------------------------------------------------------------

def extract_local_mismatch_window(repo_dir: Union[str, Path], ans: str, context_lines: int = 22) -> str:
    """On SEARCH mismatch, return exact verbatim numbered lines near the attempted SEARCH block."""
    root = Path(repo_dir).resolve()
    blocks = _SR_BLOCK_RE.findall(ans or "")
    snippets: List[str] = []
    for fpath, search_txt, _ in blocks[:2]:
        fp_clean = re.sub(r"^[ab]/", "", fpath or "").strip()
        if not fp_clean:
            continue
        fp = (root / fp_clean).resolve()
        try:
            fp.relative_to(root)
        except ValueError:
            continue
        if not fp.exists() or not fp.is_file():
            continue
        src_lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        q_lines = [ln.strip() for ln in search_txt.splitlines() if ln.strip()]
        if not q_lines or not src_lines:
            continue
        needle = "\n".join(q_lines[:3])
        best_ratio = -1.0
        best_i = 0
        win = max(1, min(6, len(q_lines)))
        for i in range(0, max(1, len(src_lines) - win + 1)):
            cand = "\n".join(ln.strip() for ln in src_lines[i : i + win])
            r = difflib.SequenceMatcher(None, needle, cand).ratio()
            if r > best_ratio:
                best_ratio = r
                best_i = i
        lo = max(0, best_i - context_lines)
        hi = min(len(src_lines), best_i + len(q_lines) + context_lines)
        numbered = "\n".join(f"{ln_no:4d} | {src_lines[ln_no - 1]}" for ln_no in range(lo + 1, hi + 1))
        snippets.append(f"### EXACT CURRENT LINES IN `{fp_clean}` (lines {lo + 1}..{hi}):\n```python\n{numbered}\n```")
    return "\n\n".join(snippets)
