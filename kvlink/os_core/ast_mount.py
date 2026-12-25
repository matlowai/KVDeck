"""AST-Native Incremental Symbol Index & Quick-Linker (`ASTSymbolIndex`, `ASTQuickLinker`).

Implements KV-Block-Native codebase indexing and surgical mounting using strictly Python stdlib
and existing `kvlink` laws:
  - Fast Python `ast.parse` extractor (`rel_path::Class`, `rel_path::Class.method`, `rel_path::func`,
    signatures, docstrings, intra-body calls, and imports) + fallback to `chunk_source_text` and
    `parse_file_ast` for non-Python files.
  - Incremental `(mtime_ns, size, content_sha)` cache + 1-hop dependency graph
    (`symbol -> defined_in`, `file -> imported_files`, `symbol -> called_symbols`) feeding
    `StudioMemSearchIndex` (`bm25` + hub-normalized 1-hop PPR).
  - Surgical AST slice mounting for large files (`> 1500t`) with Engine Law #5 cohesion guard
    (auto-expanding slices `< 256t` to the enclosing class or full file).
  - `sync_working_set(query, budget_tokens)` orchestrating RAM_WARM 0-prefill reloads, 1-hop
    callee mounting, auto-yoinking cold bricks, Law #8 Open-Tab Last ordering, warm Law #1/#9
    `T0` (`>= 512t` balanced AST index), and Law #3 Rich Join-Table tail emission.
"""
from __future__ import annotations

import ast
import fnmatch
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Iterator, Mapping, Optional, Sequence

from kvlink.join_table import (
    MIN_BRICK_TOKENS,
    WARM_MANIFOLD_MIN_TOKENS,
    build_balanced_brick0,
    build_rich_join_table,
    ensure_warm_manifold_floor,
    estimate_tokens,
    parse_file_ast,
    rank_files_by_prompt_overlap,
)
from kvlink.shown_name import shown_name
from kvlink.studio.mem_search import (
    EDGE_WEIGHTS,
    StudioMemSearchIndex,
    chunk_source_text,
    tokenize_code_and_prose,
)
from kvlink.studio.primers import recommend_canonical_primer_for_files

from .tools import FileNotLoaded

LARGE_FILE_SLICE_THRESHOLD_TOKENS: int = 1500
MIN_SLICE_COHESION_TOKENS: int = MIN_BRICK_TOKENS  # Law #5: 256t floor

_IGNORED_DIRS = frozenset({
    ".git",
    ".kv_os",
    ".kvstudio",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
    "target",
})

# Only for an index that is given no rules. The chat asks Guardrails (`visible` below).
_SECRET_PATTERNS = (".env", ".env.*", "*.pem", "*.key", ".npmrc", ".kvstudio", ".kvstudio/*")


def _in_ignored_dir(rel_path: str) -> bool:
    return any(part in _IGNORED_DIRS for part in Path(rel_path).parts)


def files_in_order(root: Path, may_enter: Callable[[str], bool]) -> Iterator[str]:
    """The names of the files that `sorted(root.rglob("*"))` finds, without those in folders that are not to be entered."""
    rest: list[tuple[str, bool]] = [("", True)]
    while rest:
        name, is_folder = rest.pop()
        if not is_folder:
            yield name
            continue
        if name and not may_enter(name):
            continue
        found = []
        try:
            with os.scandir(root / name) as entries:
                for entry in entries:
                    try:
                        folder = entry.is_dir(follow_symlinks=False)
                        if folder or entry.is_file():
                            found.append((entry.name, folder))
                    except OSError:
                        continue
        except OSError:
            continue
        rest += [(f"{name}/{n}" if name else n, folder) for n, folder in sorted(found, reverse=True)]


def _is_allowed_workspace_rel(rel_path: str, _tags: Sequence[str] = ()) -> bool:
    parts = Path(rel_path).parts
    for part in parts:
        if part in _IGNORED_DIRS:
            return False
        for pat in _SECRET_PATTERNS:
            if fnmatch.fnmatch(part, pat) or fnmatch.fnmatch(rel_path, pat):
                return False
    return True


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _format_py_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = node.args
    parts: list[str] = []
    posonly = list(getattr(args, "posonlyargs", ()))
    normal = list(args.args)
    all_pos = posonly + normal
    n_defaults = len(args.defaults)
    def_offset = len(all_pos) - n_defaults

    for idx, arg in enumerate(all_pos):
        s = arg.arg
        if arg.annotation is not None:
            try:
                s += f": {ast.unparse(arg.annotation)}"
            except Exception:
                pass
        if idx >= def_offset:
            try:
                s += f" = {ast.unparse(args.defaults[idx - def_offset])}"
            except Exception:
                s += " = ..."
        parts.append(s)
        if posonly and idx == len(posonly) - 1:
            parts.append("/")

    if args.vararg is not None:
        parts.append(f"*{args.vararg.arg}")
    elif args.kwonlyargs:
        parts.append("*")

    for idx, kw in enumerate(args.kwonlyargs):
        s = kw.arg
        if kw.annotation is not None:
            try:
                s += f": {ast.unparse(kw.annotation)}"
            except Exception:
                pass
        default = args.kw_defaults[idx] if idx < len(args.kw_defaults) else None
        if default is not None:
            try:
                s += f" = {ast.unparse(default)}"
            except Exception:
                pass
        parts.append(s)

    if args.kwarg is not None:
        parts.append(f"**{args.kwarg.arg}")

    ret = ""
    if node.returns is not None:
        try:
            ret = f" -> {ast.unparse(node.returns)}"
        except Exception:
            pass
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {node.name}({', '.join(parts)}){ret}"


def _extract_calls_from_node(node: ast.AST) -> list[str]:
    calls: list[str] = []
    seen: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            fn = sub.func
            name = ""
            if isinstance(fn, ast.Name):
                name = fn.id
            elif isinstance(fn, ast.Attribute):
                name = fn.attr
            if name and name not in seen and len(name) >= 2:
                seen.add(name)
                calls.append(name)
    return calls


def _first_docstring_line(node: ast.AST) -> str:
    try:
        doc = ast.get_docstring(node) or ""  # type: ignore[arg-type]
    except Exception:
        doc = ""
    if not doc.strip():
        return ""
    return doc.strip().splitlines()[0].strip()[:140]


@dataclass
class ASTSymbol:
    qualname: str  # rel_path::Class | rel_path::Class.method | rel_path::func
    name: str
    kind: str  # "class" | "method" | "function" | "heading" | "symbol"
    rel_path: str
    signature: str
    docstring: str
    line_start: int
    line_end: int
    est_tokens: int
    enclosing_class: Optional[str] = None
    calls: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "qualname": self.qualname,
            "name": self.name,
            "kind": self.kind,
            "rel_path": self.rel_path,
            "signature": self.signature,
            "docstring": self.docstring,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "est_tokens": self.est_tokens,
            "enclosing_class": self.enclosing_class,
            "calls": list(self.calls),
        }


@dataclass
class ASTFileRecord:
    rel_path: str
    mtime_ns: int
    size: int
    content_sha: str
    est_tokens: int
    line_count: int
    symbols: list[ASTSymbol] = field(default_factory=list)
    raw_imports: list[str] = field(default_factory=list)
    imported_files: list[str] = field(default_factory=list)
    header_end_line: int = 1
    cut_state: int = 0


_NOISE_QUERY_TOKENS = frozenset({
    "py", "pyi", "rs", "js", "ts", "tsx", "jsx", "md", "json", "txt",
    "yaml", "yml", "toml", "css", "html", "cpp", "hpp", "cu", "c", "h",
    "in", "of", "to", "on", "at", "by", "is", "as", "or", "an", "be",
    "do", "if", "it", "no", "so", "up", "the", "and", "for", "with", "from",
})


def _sanitize_search_query_and_seeds(
    query: str,
    known_files: Mapping[str, Any],
    symbol_to_files: Mapping[str, set[str]],
) -> tuple[str, list[str]]:
    """Strip noise file-extension tokens (e.g. `.py`) while promoting exact path/AST hits to PPR seeds."""
    import re as _re

    raw = str(query or "")
    seeds: list[str] = []
    seen_seeds: set[str] = set()

    def _add_seed(rel: str) -> None:
        eid = f"file:{rel}"
        if eid not in seen_seeds:
            seen_seeds.add(eid)
            seeds.append(eid)

    # 1. Exact path / basename matches in query -> promote directly to PPR seeds
    path_cands = _re.findall(r"[A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8}", raw)
    for pc in path_cands:
        pc_low = pc.lower()
        for rel in known_files:
            r_low = rel.lower()
            if r_low == pc_low or r_low.endswith("/" + pc_low):
                _add_seed(rel)

    # 2. Exact AST symbol matches in query -> promote directly to PPR seeds
    raw_words = _re.findall(r"[A-Za-z_][A-Za-z0-9_.:-]{1,80}", raw)
    for w in raw_words:
        if w in symbol_to_files:
            for rel in sorted(symbol_to_files[w]):
                _add_seed(rel)
        tail = w.split("::")[-1].split(".")[-1]
        if tail in symbol_to_files:
            for rel in sorted(symbol_to_files[tail]):
                _add_seed(rel)

    # 3. Strip file extensions from query tokens so `.py` doesn't match every Python file in FTS5
    stripped = _re.sub(
        r"\b([A-Za-z0-9_/-]+)\.(?:py|pyi|rs|js|ts|tsx|jsx|md|json|txt|yaml|yml|toml|css|html|cpp|hpp|cu|c|h)\b",
        r"\1",
        raw,
        flags=_re.I,
    )
    kept_tokens = [
        tok
        for tok in _re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,63}", stripped)
        if tok.lower() not in _NOISE_QUERY_TOKENS
    ]
    clean_query = " ".join(kept_tokens) if kept_tokens else raw
    return clean_query, seeds


class ASTSymbolIndex:
    """Incremental AST symbol table + 1-hop call/import dependency graph backed by `StudioMemSearchIndex`."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        db_path: str | Path = ":memory:",
        guardrail_allow: Optional[Callable[[str, Sequence[str]], bool]] = None,
        read: Optional[Callable[[str, Path], Optional[str]]] = None,
        cut_state: Callable[[str], int] = lambda _rel: 0,
        visible: Optional[Callable[[str], bool]] = None,
        may_enter: Callable[[str], bool] = lambda _folder: True,
        left_out: Callable[[], Collection[str]] = frozenset,
        cut_text: Optional[Callable[[Path], Optional[str]]] = None,
    ) -> None:
        """`visible`: which files may be found at all, asked once for each file and `sync`. `may_enter`: whether there can be
        such a file in this folder.

        `cut_text`: what is left of a file that something was cut out of. None: nothing was. Empty: nobody can tell what.

        `read` and `cut_state` are those of `StudioMemSearchIndex.sync_from_workspace`. Without `read`: the file as it is."""
        self.workspace_root = Path(workspace_root).resolve()
        self._read, self._cut_state = read, cut_state
        self._may_enter = may_enter
        self._left_out = left_out  # files and folders that Git ignores, asked once for each `sync`
        self._cut_text = cut_text
        self._asked: dict[str, bool] = {}

        def allow_visible(rel: str, _tags: Sequence[str] = ()) -> bool:
            assert visible is not None
            if rel not in self._asked:
                self._asked[rel] = not _in_ignored_dir(rel) and visible(rel)
            return self._asked[rel]

        self._allow = guardrail_allow or (allow_visible if visible is not None else _is_allowed_workspace_rel)
        self.mem_search = StudioMemSearchIndex(db_path=db_path, guardrail_allow=self._allow)

        self.files: dict[str, ASTFileRecord] = {}
        self.symbol_to_files: dict[str, set[str]] = {}  # short or qualname -> set[rel_path]
        self.file_imports: dict[str, set[str]] = {}  # rel_path -> set[imported_rel_path]
        self.symbol_calls: dict[str, set[str]] = {}  # qualname -> set[called_symbol_name]
        self.file_callees: dict[str, set[str]] = {}  # rel_path -> set[1-hop callee rel_paths]
        self._py_module_map: dict[str, str] = {}

    def close(self) -> None:
        """Close the underlying SQLite FTS5 connection cleanly."""
        self.mem_search.close()

    def _discover_files(self) -> list[str]:
        rel_files: list[str] = []
        if not self.workspace_root.exists():
            return rel_files
        out = self._left_out()
        for rel in files_in_order(self.workspace_root, lambda folder: folder.rsplit("/", 1)[-1] not in _IGNORED_DIRS and folder not in out and self._may_enter(folder)):
            if rel in out or not self._allow(rel, ()):
                continue
            rel_files.append(rel)
        return rel_files

    def _parse_python_file(self, rel_path: str, text: str) -> Optional[tuple[list[ASTSymbol], list[str], int]]:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return None

        lines = text.splitlines()
        n_lines = max(1, len(lines))
        symbols: list[ASTSymbol] = []
        imports: list[str] = []
        first_def_line = n_lines + 1

        def _slice_tokens(l0: int, l1: int) -> int:
            seg = "\n".join(lines[max(0, l0 - 1) : min(len(lines), l1)])
            return estimate_tokens(seg)

        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name and alias.name not in imports:
                        imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level and node.level > 0:
                    pkg_parts = list(Path(rel_path).parent.parts)
                    up = node.level - 1
                    if up > 0:
                        pkg_parts = pkg_parts[:-up] if up <= len(pkg_parts) else []
                    base = ".".join(pkg_parts)
                    full_mod = f"{base}.{mod}".strip(".") if mod else base
                else:
                    full_mod = mod
                if full_mod and full_mod not in imports:
                    imports.append(full_mod)
                for alias in node.names:
                    if alias.name and alias.name != "*":
                        cand = f"{full_mod}.{alias.name}".strip(".") if full_mod else alias.name
                        if cand not in imports:
                            imports.append(cand)
            elif isinstance(node, ast.ClassDef):
                dec_lines = [int(getattr(d, "lineno", node.lineno)) for d in getattr(node, "decorator_list", [])]
                l0 = min([int(getattr(node, "lineno", 1))] + dec_lines)
                l1 = int(getattr(node, "end_lineno", l0) or l0)
                first_def_line = min(first_def_line, l0)
                bases = []
                for b in node.bases:
                    try:
                        bases.append(ast.unparse(b))
                    except Exception:
                        pass
                base_str = f"({', '.join(bases)})" if bases else ""
                cls_qual = f"{rel_path}::{node.name}"
                cls_calls = _extract_calls_from_node(node)
                symbols.append(
                    ASTSymbol(
                        qualname=cls_qual,
                        name=node.name,
                        kind="class",
                        rel_path=rel_path,
                        signature=f"class {node.name}{base_str}",
                        docstring=_first_docstring_line(node),
                        line_start=l0,
                        line_end=l1,
                        est_tokens=_slice_tokens(l0, l1),
                        enclosing_class=None,
                        calls=cls_calls,
                    )
                )
                method_ordinals: dict[str, int] = {}
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        sub_decs = [int(getattr(d, "lineno", sub.lineno)) for d in getattr(sub, "decorator_list", [])]
                        ml0 = min([int(getattr(sub, "lineno", l0))] + sub_decs)
                        ml1 = int(getattr(sub, "end_lineno", ml0) or ml0)
                        ord_n = method_ordinals.get(sub.name, 0) + 1
                        method_ordinals[sub.name] = ord_n
                        q_suffix = f"#{ord_n}" if ord_n > 1 else ""
                        symbols.append(
                            ASTSymbol(
                                qualname=f"{rel_path}::{node.name}.{sub.name}{q_suffix}",
                                name=sub.name,
                                kind="method",
                                rel_path=rel_path,
                                signature=_format_py_signature(sub),
                                docstring=_first_docstring_line(sub),
                                line_start=ml0,
                                line_end=ml1,
                                est_tokens=_slice_tokens(ml0, ml1),
                                enclosing_class=node.name,
                                calls=_extract_calls_from_node(sub),
                            )
                        )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                dec_lines = [int(getattr(d, "lineno", node.lineno)) for d in getattr(node, "decorator_list", [])]
                l0 = min([int(getattr(node, "lineno", 1))] + dec_lines)
                l1 = int(getattr(node, "end_lineno", l0) or l0)
                first_def_line = min(first_def_line, l0)
                symbols.append(
                    ASTSymbol(
                        qualname=f"{rel_path}::{node.name}",
                        name=node.name,
                        kind="function",
                        rel_path=rel_path,
                        signature=_format_py_signature(node),
                        docstring=_first_docstring_line(node),
                        line_start=l0,
                        line_end=l1,
                        est_tokens=_slice_tokens(l0, l1),
                        enclosing_class=None,
                        calls=_extract_calls_from_node(node),
                    )
                )

        header_end = max(1, first_def_line - 1) if first_def_line <= n_lines else min(n_lines, 20)
        return symbols, imports, header_end

    def _parse_fallback_file(self, rel_path: str, text: str) -> tuple[list[ASTSymbol], list[str], int]:
        """Fallback symbol extraction for non-Python or syntax-broken files using `chunk_source_text` + `parse_file_ast`."""
        chunks = chunk_source_text(rel_path, text)
        classes, funcs, raw_imports = parse_file_ast(text, file_id=rel_path)
        symbols: list[ASTSymbol] = []
        seen_names: set[str] = set()
        header_end = 1

        for ch in chunks:
            kind = str(ch.get("kind") or "symbol")
            sym = str(ch.get("symbol") or Path(rel_path).stem).strip()
            l0 = int(ch.get("line_start") or 1)
            l1 = int(ch.get("line_end") or l0)
            if kind == "header":
                header_end = max(header_end, l1)
                continue
            if kind == "part":  # goes on with the one before
                continue
            if kind == "file" and (classes or funcs):
                continue
            seen_names.add(sym)
            symbols.append(
                ASTSymbol(
                    qualname=f"{rel_path}::{sym}",
                    name=sym,
                    kind=kind,
                    rel_path=rel_path,
                    signature=sym,
                    docstring="",
                    line_start=l0,
                    line_end=l1,
                    est_tokens=estimate_tokens(str(ch.get("text") or "")),
                    enclosing_class=None,
                    calls=[],
                )
            )

        n_lines = max(1, len(text.splitlines()))
        for cname, cdoc, _meths in classes:
            if cname not in seen_names:
                seen_names.add(cname)
                symbols.append(
                    ASTSymbol(
                        qualname=f"{rel_path}::{cname}",
                        name=cname,
                        kind="class",
                        rel_path=rel_path,
                        signature=f"class {cname}",
                        docstring=cdoc,
                        line_start=1,
                        line_end=n_lines,
                        est_tokens=estimate_tokens(text),
                    )
                )
        for fsig, fdoc in funcs:
            fname = fsig.split("(")[0].strip()
            if fname and fname not in seen_names:
                seen_names.add(fname)
                symbols.append(
                    ASTSymbol(
                        qualname=f"{rel_path}::{fname}",
                        name=fname,
                        kind="function",
                        rel_path=rel_path,
                        signature=fsig,
                        docstring=fdoc,
                        line_start=1,
                        line_end=n_lines,
                        est_tokens=estimate_tokens(text),
                    )
                )
        return symbols, list(raw_imports), header_end

    def _rebuild_dependency_graph(self) -> list[tuple[str, str, str, Optional[float]]]:
        """Rebuild 1-hop symbol/import/call dependency tables and emit `StudioMemSearchIndex` edges."""
        self.symbol_to_files.clear()
        self.file_imports.clear()
        self.symbol_calls.clear()
        self.file_callees.clear()
        self._py_module_map.clear()

        for rel in self.files:
            if rel.endswith(".py"):
                mod = rel[:-3].replace("/", ".")
                self._py_module_map[mod] = rel
                if mod.endswith(".__init__"):
                    self._py_module_map[mod[:-9]] = rel
                self._py_module_map[Path(rel).stem] = rel

        for rel, rec in self.files.items():
            for sym in rec.symbols:
                self.symbol_to_files.setdefault(sym.qualname, set()).add(rel)
                self.symbol_to_files.setdefault(sym.name, set()).add(rel)
                if sym.enclosing_class:
                    self.symbol_to_files.setdefault(f"{sym.enclosing_class}.{sym.name}", set()).add(rel)
                if sym.calls:
                    self.symbol_calls[sym.qualname] = set(sym.calls)

        edges: list[tuple[str, str, str, Optional[float]]] = []
        for rel, rec in self.files.items():
            imp_targets: set[str] = set()
            for raw_imp in rec.raw_imports:
                clean = raw_imp.split("(")[0].strip()
                tgt = (
                    self._py_module_map.get(clean)
                    or self._py_module_map.get(clean.rsplit(".", 1)[0] if "." in clean else clean)
                    or self._py_module_map.get(clean.split(".")[-1])
                )
                if tgt and tgt != rel:
                    imp_targets.add(tgt)
            rec.imported_files = sorted(imp_targets)
            self.file_imports[rel] = imp_targets
            for tgt in imp_targets:
                edges.append((f"file:{rel}", f"file:{tgt}", "imports", EDGE_WEIGHTS["imports"]))

            call_targets: set[str] = set()
            for sym in rec.symbols:
                for callee in sym.calls:
                    for dst in self.symbol_to_files.get(callee, ()):
                        if dst != rel:
                            call_targets.add(dst)
            self.file_callees[rel] = call_targets
            for tgt in call_targets:
                edges.append((f"file:{rel}", f"file:{tgt}", "calls", EDGE_WEIGHTS["calls"]))

        return edges

    def left_of(self, path: Path, plain: Callable[[], str]) -> Optional[str]:
        """The text of a file without what was cut out of it. `plain` reads it if nothing was. None: nothing may be read now."""
        left = self._cut_text(path) if self._cut_text is not None else None
        return plain() if left is None else left or None

    def sync(
        self,
        rel_files: Optional[Sequence[str]] = None,
        *,
        residency_by_file: Optional[Mapping[str, str]] = None,
    ) -> dict[str, Any]:
        """Incrementally sync AST cache + 1-hop dependency graph + `StudioMemSearchIndex`."""
        self._asked.clear()
        discovered = list(rel_files) if rel_files is not None else self._discover_files()
        seen: set[str] = set()
        reparsed = 0
        skipped_cached = 0

        for rel in discovered:
            if not self._allow(rel, ()):
                continue
            fpath = (self.workspace_root / rel).resolve(strict=False)
            if not fpath.is_file():
                continue
            try:
                st = fpath.stat()
            except OSError:
                continue
            seen.add(rel)

            prev = self.files.get(rel)
            state = self._cut_state(rel)
            if prev is not None and (prev.mtime_ns, prev.size, prev.cut_state) == (int(st.st_mtime_ns), int(st.st_size), state):
                skipped_cached += 1
                continue

            try:
                raw_bytes = fpath.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw_bytes[:4096]:
                seen.discard(rel)
                continue

            text = self.left_of(fpath, lambda: raw_bytes.decode("utf-8", errors="replace")) if self._read is None else self._read(rel, fpath)
            if text is None:  # nothing of this file may be read now
                seen.discard(rel)
                continue
            sha = _sha16(text)
            if prev is not None and prev.content_sha == sha:
                prev.cut_state = state
                prev.mtime_ns = int(st.st_mtime_ns)
                prev.size = int(st.st_size)
                skipped_cached += 1
                continue

            parsed_py = self._parse_python_file(rel, text) if rel.endswith((".py", ".pyi")) else None
            if parsed_py is not None:
                symbols, raw_imports, header_end = parsed_py
            else:
                symbols, raw_imports, header_end = self._parse_fallback_file(rel, text)

            self.files[rel] = ASTFileRecord(
                rel_path=rel,
                mtime_ns=int(st.st_mtime_ns),
                size=int(st.st_size),
                content_sha=sha,
                est_tokens=estimate_tokens(text),
                line_count=len(text.splitlines()),
                symbols=symbols,
                raw_imports=raw_imports,
                header_end_line=header_end,
                cut_state=state,
            )
            reparsed += 1

        removed = 0
        for stale in list(self.files.keys()):
            if stale not in seen:
                self.files.pop(stale, None)
                removed += 1

        prev_res = getattr(self, "_last_residency_sig", None)
        res_sig = tuple(sorted((residency_by_file or {}).items()))
        if reparsed == 0 and removed == 0 and getattr(self, "_graph_synced", False) and prev_res == res_sig:
            return {
                "ok": True,
                "total_files": len(self.files),
                "reparsed": 0,
                "cached": skipped_cached,
                "symbols": sum(len(r.symbols) for r in self.files.values()),
                "edges": getattr(self, "_last_edge_count", 0),
            }

        extra_edges = self._rebuild_dependency_graph()
        mem_stats = self.mem_search.sync_from_workspace(
            self.workspace_root,
            sorted(seen),
            residency_by_file=residency_by_file,
            extra_edges=extra_edges,
            read=self._read or (lambda _rel, path: self.left_of(path, lambda: path.read_text(encoding="utf-8", errors="ignore"))),
            cut_state=self._cut_state,
        )
        self._graph_synced = True
        self._last_residency_sig = res_sig
        self._last_edge_count = mem_stats.get("edges", len(extra_edges))
        return {
            "ok": True,
            "total_files": len(self.files),
            "reparsed": reparsed,
            "cached": skipped_cached,
            "symbols": sum(len(r.symbols) for r in self.files.values()),
            "edges": self._last_edge_count,
        }

    def get_1hop_neighbors(self, rel_path: str) -> list[str]:
        """Return deterministic 1-hop imported and called neighbor files for `rel_path`."""
        nbrs = set(self.file_imports.get(rel_path, ())) | set(self.file_callees.get(rel_path, ()))
        return sorted(n for n in nbrs if n in self.files and n != rel_path)

    def search(
        self,
        query: str,
        *,
        top_k: int = 8,
        hops: int = 1,
        exclude_files: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        """Run BM25 + hub-normalized 1-hop PPR search via `StudioMemSearchIndex` enriched with AST seeds."""
        excl = [f"file:{f}" for f in (exclude_files or ())]
        clean_query, ast_seeds = _sanitize_search_query_and_seeds(
            query, self.files, self.symbol_to_files
        )
        res = self.mem_search.search(
            clean_query,
            hops=hops,
            top_k=top_k,
            seed_entities=ast_seeds,
            exclude_entity_ids=excl,
        )
        enriched_hits: list[dict[str, Any]] = []
        for hit in res.get("hits", []):
            rel = str(hit.get("path") or "")
            rec = self.files.get(rel)
            enriched_hits.append({
                **hit,
                "neighbors_1hop": self.get_1hop_neighbors(rel),
                "symbol_count": len(rec.symbols) if rec else 0,
                "est_tokens": rec.est_tokens if rec else int(hit.get("est_tokens") or 0),
            })
        return {**res, "query": query, "hits": enriched_hits}

    def extract_surgical_slice(
        self,
        rel_path: str,
        content: str,
        query_or_symbols: str | Sequence[str],
        *,
        large_file_tokens: int = LARGE_FILE_SLICE_THRESHOLD_TOKENS,
        min_slice_tokens: int = MIN_SLICE_COHESION_TOKENS,
    ) -> dict[str, Any]:
        """Extract a surgical AST slice for large files (`> 1500t`) with Law #5 (`>= 256t`) cohesion guard."""
        full_tokens = estimate_tokens(content)
        lines = content.splitlines()
        if full_tokens <= large_file_tokens or not lines:
            return {
                "brick_id": rel_path,
                "rel_path": rel_path,
                "mode": "full_file",
                "text": content,
                "est_tokens": full_tokens,
                "symbols": [],
                "line_ranges": [(1, max(1, len(lines)))],
                "expanded_reason": None,
            }

        rec = self.files.get(rel_path)
        if rec is None:
            parsed_py = self._parse_python_file(rel_path, content) if rel_path.endswith((".py", ".pyi")) else None
            if parsed_py is not None:
                syms, imps, hdr_end = parsed_py
            else:
                syms, imps, hdr_end = self._parse_fallback_file(rel_path, content)
            rec = ASTFileRecord(
                rel_path=rel_path,
                mtime_ns=0,
                size=len(content.encode("utf-8", errors="ignore")),
                content_sha=_sha16(content),
                est_tokens=full_tokens,
                line_count=len(lines),
                symbols=syms,
                raw_imports=imps,
                header_end_line=hdr_end,
            )

        if isinstance(query_or_symbols, str):
            q_tokens = set(tokenize_code_and_prose(query_or_symbols))
            q_raw = {w.strip().lower() for w in query_or_symbols.replace("::", " ").replace(".", " ").split() if len(w.strip()) >= 2}
        else:
            q_tokens = set()
            q_raw = set()
            for item in query_or_symbols:
                s = str(item or "").strip()
                q_raw.add(s.lower())
                q_tokens.update(tokenize_code_and_prose(s))

        # Score candidate symbols in file
        scored_syms: list[tuple[float, ASTSymbol]] = []
        for sym in rec.symbols:
            sc = 0.0
            n_low = sym.name.lower()
            q_low = sym.qualname.lower()
            if n_low in q_raw or q_low in q_raw:
                sc += 10.0
            sym_toks = set(tokenize_code_and_prose(f"{sym.name} {sym.signature} {sym.docstring}"))
            sc += 2.0 * len(sym_toks & q_tokens)
            if sc > 0:
                scored_syms.append((sc, sym))

        if not scored_syms:
            return {
                "brick_id": rel_path,
                "rel_path": rel_path,
                "mode": "full_file",
                "text": content,
                "est_tokens": full_tokens,
                "symbols": [],
                "line_ranges": [(1, len(lines))],
                "expanded_reason": "no_matching_symbol",
            }

        scored_syms.sort(key=lambda pair: (-pair[0], pair[1].line_start))
        selected_syms: list[ASTSymbol] = []
        # Prefer top-matching symbols (prefer method/function over enclosing class initially to stay surgical)
        non_container = [s for _, s in scored_syms if s.kind != "class"]
        if non_container:
            selected_syms.append(non_container[0])
            for _, s in scored_syms[1:4]:
                if s.qualname != selected_syms[0].qualname and s.kind != "class":
                    selected_syms.append(s)
        else:
            selected_syms.append(scored_syms[0][1])

        def _render_ranges(syms: list[ASTSymbol]) -> tuple[str, list[tuple[int, int]], int]:
            raw_ranges: list[tuple[int, int]] = []
            if rec.header_end_line >= 1:
                raw_ranges.append((1, min(rec.header_end_line, 40)))
            for s in syms:
                raw_ranges.append((max(1, s.line_start), min(len(lines), s.line_end)))
            raw_ranges.sort()
            merged: list[tuple[int, int]] = []
            for a, b in raw_ranges:
                if merged and a <= merged[-1][1] + 2:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], b))
                else:
                    merged.append((a, b))
            chunks_txt: list[str] = [f"# SURGICAL AST SLICE: {shown_name(rel_path)}"]
            for idx_sec, (a, b) in enumerate(merged, start=1):
                if idx_sec > 1:
                    chunks_txt.append("# ... (elided) ...")
                chunks_txt.append("\n".join(lines[a - 1 : b]))
            body = "\n".join(chunks_txt) + "\n"
            return body, merged, estimate_tokens(body)

        body, ranges, tok_est = _render_ranges(selected_syms)
        expanded_reason: Optional[str] = None

        # Engine Law #5 cohesion guard: slices < 256t auto-expand to enclosing class, then full file!
        if tok_est < min_slice_tokens:
            class_map = {s.name: s for s in rec.symbols if s.kind == "class"}
            expanded_syms = list(selected_syms)
            enclosing_added = False
            for s in list(selected_syms):
                if s.enclosing_class and s.enclosing_class in class_map:
                    cls_sym = class_map[s.enclosing_class]
                    if all(x.qualname != cls_sym.qualname for x in expanded_syms):
                        expanded_syms.append(cls_sym)
                        enclosing_added = True
            if enclosing_added:
                body, ranges, tok_est = _render_ranges(expanded_syms)
                selected_syms = expanded_syms
                expanded_reason = "law5_enclosing_class"

        if tok_est < min_slice_tokens:
            # Include remaining top-level symbols sequentially until >= min_slice_tokens or full file
            expanded_syms = list(selected_syms)
            for sym in rec.symbols:
                if sym.enclosing_class is not None:
                    continue
                if any(x.qualname == sym.qualname for x in expanded_syms):
                    continue
                expanded_syms.append(sym)
                body, ranges, tok_est = _render_ranges(expanded_syms)
                if tok_est >= min_slice_tokens:
                    selected_syms = expanded_syms
                    expanded_reason = expanded_reason or "law5_sibling_expansion"
                    break

        if tok_est < min_slice_tokens or tok_est >= int(full_tokens * 0.80):
            return {
                "brick_id": rel_path,
                "rel_path": rel_path,
                "mode": "full_file",
                "text": content,
                "est_tokens": full_tokens,
                "symbols": [s.qualname for s in selected_syms],
                "line_ranges": [(1, len(lines))],
                "expanded_reason": "law5_full_file" if tok_est < min_slice_tokens else "slice_near_full",
            }

        primary = selected_syms[0]
        sym_tag = (
            f"{primary.enclosing_class}.{primary.name}"
            if primary.enclosing_class
            else primary.name
        )
        return {
            "brick_id": f"{rel_path}::{sym_tag}",
            "rel_path": rel_path,
            "mode": "surgical_slice",
            "text": body,
            "est_tokens": tok_est,
            "symbols": [s.qualname for s in selected_syms],
            "line_ranges": ranges,
            "expanded_reason": expanded_reason,
        }


class ASTQuickLinker:
    """AST-aware working-set curator enforcing Laws #1, #3, #5, #8, #9, and #10 on `KVOSRuntime`."""

    def __init__(
        self,
        workspace_root: str | Path,
        index: ASTSymbolIndex,
        *,
        runtime: Any,
        large_file_tokens: int = LARGE_FILE_SLICE_THRESHOLD_TOKENS,
        min_slice_tokens: int = MIN_SLICE_COHESION_TOKENS,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.index = index
        self.runtime = runtime
        self.large_file_tokens = int(large_file_tokens)
        self.min_slice_tokens = int(min_slice_tokens)

    def build_warm_t0(
        self,
        mounted_pairs: Sequence[tuple[str, str]],
        *,
        min_tokens: int = WARM_MANIFOLD_MIN_TOKENS,
    ) -> str:
        """Build a warm Law #1/#9 `T0` (>= 512t strictly in-domain balanced AST index)."""
        repo_name = self.workspace_root.name or "workspace"
        if len(mounted_pairs) >= 2:
            t0 = build_balanced_brick0(mounted_pairs, repo=repo_name, min_tokens=min_tokens)
            if estimate_tokens(t0) >= min_tokens:
                return t0
            return ensure_warm_manifold_floor(t0, mounted_pairs, min_tokens=min_tokens)

        # Single-file or empty workspace: combine in-domain AST header with canonical domain primer (Law #1 >= 512t)
        files_listing = [p for p, _ in mounted_pairs] or sorted(self.index.files.keys())[:100]
        primer = recommend_canonical_primer_for_files(files_listing)
        parts = [
            f"### IMMUTABLE WORKSPACE T0 ANCHOR ({shown_name(repo_name)})",
            primer.text.strip(),
        ]
        if files_listing:
            parts.append("## Workspace Files\n" + "\n".join(f"- {shown_name(f)}" for f in files_listing[:64]))
        t0_text = "\n\n".join(parts) + "\n"
        if mounted_pairs and estimate_tokens(t0_text) < min_tokens:
            t0_text = ensure_warm_manifold_floor(t0_text, mounted_pairs, min_tokens=min_tokens)
        return t0_text

    def sync_working_set(
        self,
        query: str,
        budget_tokens: int = 16384,
        *,
        open_tabs: Sequence[str] = (),
        top_k: int = 6,
        pinned: Sequence[str] = (),
        rebuild_t0: bool = False,
    ) -> dict[str, Any]:
        """Synchronize the live KV working set for `query` within `budget_tokens`.

        - Reloads `RAM_WARM` hits at 0 prefill
        - Mounts top-K BM25+PPR hits plus 1-hop callees/imports
        - Uses surgical AST slicing for large files (`> 1500t`) with Law #5 (`>= 256t`) cohesion guard
        - Auto-yoinks stale/cold bricks to `RAM_WARM`
        - Reorders active mounted bricks via Law #8 Open-Tab Last
        - Builds/ensures warm Law #1/#9 `T0` (`>= 512t`) and emits Law #3 Rich Join-Table tail
        """
        eff_budget = max(512, int(budget_tokens))
        pinned_set = set(pinned) | set(getattr(self.runtime, "_pinned", ()))

        # Build live residency map for StudioMemSearchIndex
        residency_map: dict[str, str] = {}
        for lid in getattr(self.runtime, "_mounted", ()):
            residency_map[lid.split("::", 1)[0]] = "VRAM_ACTIVE"
        for lid in getattr(self.runtime, "_ram_warm", ()):
            base = lid.split("::", 1)[0]
            residency_map.setdefault(base, "RAM_WARM")

        cuts = self.runtime.tools.cuts.look()  # before any text is read: what is cut out meanwhile is newer
        sync_stats = self.index.sync(residency_by_file=residency_map)
        search_res = self.index.search(query, top_k=max(top_k, 8), hops=1)

        # Candidate selection: pinned + open_tabs + top-K hits + 1-hop callees/imports
        ordered_candidates: list[str] = []
        seen_cands: set[str] = set()

        def _add_cand(rel: str) -> None:
            if rel in self.index.files and rel not in seen_cands:
                seen_cands.add(rel)
                ordered_candidates.append(rel)

        for p in pinned_set:
            _add_cand(p.split("::", 1)[0])
        for tab in open_tabs:
            _add_cand(str(tab))

        hit_paths = [str(h["path"]) for h in search_res.get("hits", [])[:top_k]]
        for hp in hit_paths:
            _add_cand(hp)
        # Add 1-hop callees and imports of the top hits
        for hp in hit_paths[:3]:
            for nbr in self.index.get_1hop_neighbors(hp):
                _add_cand(nbr)

        if not ordered_candidates:
            for rel in sorted(self.index.files.keys())[:top_k]:
                _add_cand(rel)

        # Budget-fit + surgical slicing for large files
        selected_items: list[dict[str, Any]] = []
        used_tokens = 0
        surgical_slices: list[dict[str, Any]] = []
        left_out: list[dict[str, Any]] = []

        for rel in ordered_candidates:
            full_path = self.workspace_root / rel
            if not full_path.is_file():
                continue
            text = self.index.left_of(full_path, lambda: full_path.read_text(encoding="utf-8", errors="replace"))
            if text is None:
                continue
            sl = self.index.extract_surgical_slice(
                rel,
                text,
                query,
                large_file_tokens=self.large_file_tokens,
                min_slice_tokens=self.min_slice_tokens,
            )
            toks = int(sl["est_tokens"])
            is_pinned = rel in pinned_set or sl["brick_id"] in pinned_set
            if selected_items and not is_pinned and (used_tokens + toks > eff_budget):
                left_out.append({"path": rel, "est_tokens": toks})
                continue
            selected_items.append(sl)
            used_tokens += toks
            if sl["mode"] == "surgical_slice":
                surgical_slices.append({
                    "brick_id": sl["brick_id"],
                    "rel_path": rel,
                    "est_tokens": toks,
                    "symbols": sl["symbols"],
                    "line_ranges": sl["line_ranges"],
                    "expanded_reason": sl["expanded_reason"],
                })

        # Law #8: Earned-Signal "Open-Tab Last" ordering
        pairs_for_rank = [(item["brick_id"], item["text"]) for item in selected_items]
        ranked_pairs, hot_last = rank_files_by_prompt_overlap(
            query,
            pairs_for_rank,
            open_tabs=list(open_tabs),
        )
        item_by_id = {item["brick_id"]: item for item in selected_items}
        ordered_items = [item_by_id[bid] for bid, _ in ranked_pairs]
        target_ids = [item["brick_id"] for item in ordered_items]
        target_set = set(target_ids)

        # Law #1 / #9 / #10: Ensure warm >= 512t T0 anchor BEFORE extracting new bricks
        if rebuild_t0 or getattr(self.runtime, "_t0_handle", None) is None:
            t0_pairs = [(item["rel_path"], item["text"]) for item in ordered_items]
            t0_text = self.build_warm_t0(t0_pairs)
            self.runtime.ensure_t0_anchor(force_text=t0_text, files=[rel for rel, _ in t0_pairs] or list(self.index.files), cuts=cuts)

        # Auto-yoink stale/cold currently mounted bricks to RAM_WARM
        yoinked_to_ram: list[str] = []
        for mounted_id in list(getattr(self.runtime, "_mounted", ())):
            if mounted_id not in target_set and mounted_id not in pinned_set:
                self.runtime.yoink_brick(mounted_id, keep_in_ram=True)
                yoinked_to_ram.append(mounted_id)

        # Mount or reload each target item (0 prefill on RAM_WARM hits & clean VRAM hits!)
        reloaded_from_ram: list[str] = []
        reused_vram: list[str] = []
        extracted: list[str] = []
        not_loaded: list[str] = []

        for item in ordered_items:
            bid = item["brick_id"]
            text = item["text"]
            sha = _sha16(text)[:12]
            existing_sha = getattr(self.runtime, "_content_shas", {}).get(bid)
            in_ram = bid in getattr(self.runtime, "_ram_warm", set())
            in_vram = bid in getattr(self.runtime, "_mounted", [])
            has_handle = bid in getattr(self.runtime, "_handles", {})

            try:
                if in_ram and has_handle and (existing_sha == sha or existing_sha is None):
                    self.runtime.reload_brick(bid)
                    reloaded_from_ram.append(bid)
                elif in_vram and has_handle and (existing_sha == sha or existing_sha is None):
                    reused_vram.append(bid)
                else:
                    self.runtime.mount_file_text(bid, text)
                    extracted.append(bid)
            except FileNotLoaded as exc:
                not_loaded.append(str(exc))

        # Apply Law #8 exact ordering on runtime._mounted (preserving any pinned extras first, hot last!)
        pinned_extras = [m for m in self.runtime._mounted if m not in target_set]
        self.runtime._mounted = pinned_extras + [bid for bid in target_ids if bid in self.runtime._mounted]
        if hasattr(self.runtime, "_sync_bus_view"):
            self.runtime._sync_bus_view()

        # Law #3: Rich AST-Symbol + Cross-File Import Back Join-Table tail
        join_table = build_rich_join_table(
            [(item["brick_id"], item["text"]) for item in ordered_items],
            header_label="LIVE AST LINKAGE JOIN-TABLE",
        )
        if hasattr(self.runtime, "_last_join_table"):
            self.runtime._last_join_table = join_table

        t0_tokens = estimate_tokens(getattr(self.runtime, "_t0_text", ""))
        return {
            "ok": True,
            "query": query,
            "budget_tokens": eff_budget,
            "total_tokens": used_tokens,
            "mounted": list(self.runtime._mounted),
            "reloaded_from_ram": reloaded_from_ram,
            "reused_vram": reused_vram,
            "extracted": extracted,
            "not_loaded": not_loaded,
            "yoinked_to_ram": yoinked_to_ram,
            "surgical_slices": surgical_slices,
            "left_out": left_out,
            "hot_last": hot_last,
            "t0_tokens": t0_tokens,
            "join_table": join_table,
            "index_stats": sync_stats,
        }
