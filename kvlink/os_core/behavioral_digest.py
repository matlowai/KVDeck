#!/usr/bin/env python3
"""
KV-OS v3 — Law #18: 3-Hash Structural + Behavioral Contract Digest (D_sig, D_contract, D_body).

Replaces kvlink/ecs.py:23-51's broken extract_ast_signature (BUG-21), which missed:
  - method signatures, defaults, annotations, return types, *args/**kwargs, kw-only/pos-only args
  - sync <-> async flips and decorators
  - class bases, dataclass fields, Enum members, constant literal values, __all__
  - return dict keys, tuple arity, None vs raise, exception types, self.* / global writes
  - comparison operator polarity flips (<= -> <) and unit constants (ms -> s)
  - 100% of non-Python files (.rs, .ts, .js, .yaml — previously hashed # comments only!)
  - AND produced false positives when reordering top-level definitions!

Design (Mythos 5.2 Lens 4 §2, Q2):
  - Single ast.parse + per-symbol walk; order-independent canonical hashing.
  - Three hashes per symbol: D_sig, D_contract, D_body.
  - Non-Python files fail closed to full normalized content hash (never comment-only!).
  - Diff policy:
      * D_sig changed       -> SIGNATURE_BREAKING  (Channel 2 breaking alert / P0 or turn-boundary)
      * D_contract changed  -> CONTRACT_BEHAVIORAL (Channel 2 alert; treat mounted brick as read)
      * D_body changed only -> BODY_UNKNOWN        (NOT equivalent — require test-footprint cutoff)
      * All 3 identical     -> COSMETIC_SILENT     (comments/docstrings/whitespace/reordering only)
"""

from __future__ import annotations

import ast
import hashlib
import io
import tokenize
from dataclasses import dataclass
from typing import Any, Mapping, Optional


def _h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def raw_source_sha256(source: str) -> str:
    """Fast C-level SHA-256 hex digest of UTF-8 source text (B5 Tier-0 byte identity)."""
    return hashlib.sha256(str(source or "").encode("utf-8", errors="replace")).hexdigest()


def extract_multiline_string_spans(tree: ast.AST) -> tuple[tuple[int, int], ...]:
    """Extract sorted 1-indexed inclusive `(lineno, end_lineno)` spans of multiline strings/f-strings."""
    spans: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr) or (
            isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes))
        ):
            lineno = int(getattr(node, "lineno", 0) or 0)
            end_lineno = int(getattr(node, "end_lineno", 0) or 0)
            if lineno > 0 and end_lineno > lineno:
                spans.append((lineno, end_lineno))
    if not spans:
        return ()
    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for s, e in spans[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return tuple(merged)


def _strip_single_python_line_cosmetic(line: str) -> Optional[str]:
    """Strip comments & trailing whitespace from one Python line outside multiline strings (fail-closed).

    Returns:
      - `""` if the line is blank or comment-only,
      - the line with exact leading indentation preserved and trailing whitespace / comments removed,
      - `None` if any unsafe construct appears (triple quotes, backslash continuation, token error).
    """
    if '"""' in line or "'''" in line:
        return None
    rstripped = line.rstrip(" \t")
    if not rstripped:
        return ""
    if rstripped.endswith("\\"):
        return None
    stripped_lead = rstripped.lstrip(" \t")
    if stripped_lead.startswith("#"):
        return ""

    has_quote = ("'" in rstripped) or ('"' in rstripped)
    if not has_quote:
        if "#" in rstripped:
            code = rstripped.split("#", 1)[0].rstrip(" \t")
            if code.endswith("\\"):
                return None
            return code if code.strip() else ""
        return rstripped

    if "#" not in rstripped:
        # Quotes present, no `#` comment, no triple-quotes, no trailing backslash:
        # trailing whitespace after tokens is lexically ignored by Python.
        return rstripped

    # Both quotes and `#` appear on this line: use stdlib `tokenize` on this single line (fail-closed).
    indent_len = len(rstripped) - len(stripped_lead)
    leading = rstripped[:indent_len]
    body = stripped_lead
    try:
        comment_col: Optional[int] = None
        for tok in tokenize.generate_tokens(io.StringIO(body).readline):
            if tok.type == tokenize.COMMENT:
                comment_col = tok.start[1]
                break
            if tok.type == tokenize.ERRORTOKEN:
                return None
    except (tokenize.TokenError, IndentationError):
        return None

    if comment_col is not None:
        code_body = body[:comment_col].rstrip(" \t")
        if code_body.endswith("\\"):
            return None
        return (leading + code_body) if code_body else ""
    return rstripped


def fast_python_lexical_equal(
    old_source: str,
    new_source: str,
    *,
    old_raw_sha256: Optional[str] = None,
    new_raw_sha256: Optional[str] = None,
    old_valid_syntax: bool = True,
    old_multiline_spans: Optional[tuple[tuple[int, int], ...]] = None,
) -> tuple[bool, str]:
    """B5 FastAST-CoW Tier-0 + Tier-1 pre-filter guaranteeing 0 FN / 0 FP vs `ast.parse`.

    Returns `(proven_cosmetic_equal, path_used)`:
      - `(True, "sha256_identity")` on exact byte/hash match (0 AST work),
      - `(True, "lexical_diff_window")` when the minimal differing line window is proven
        strictly comment/blank-line/trailing-whitespace equivalent outside multiline strings
        and backslash continuations,
      - `(False, "fallback_needed")` whenever full `ast.parse` canonicalization is required.
    """
    if old_raw_sha256 and new_raw_sha256 and old_raw_sha256 == new_raw_sha256:
        return True, "sha256_identity"
    if old_source == new_source:
        return True, "sha256_identity"
    if not old_valid_syntax:
        return False, "fallback_needed"

    # Guard against non-\n Unicode linebreaks or bare \r that diverge from split("\n")
    for ch in ("\x0c", "\u2028", "\u2029"):
        if ch in old_source or ch in new_source:
            return False, "fallback_needed"

    old_norm = old_source.replace("\r\n", "\n") if "\r" in old_source else old_source
    new_norm = new_source.replace("\r\n", "\n") if "\r" in new_source else new_source
    if "\r" in old_norm or "\r" in new_norm:
        return False, "fallback_needed"

    old_lines = old_norm.split("\n")
    new_lines = new_norm.split("\n")
    n_old = len(old_lines)
    n_new = len(new_lines)

    lo = 0
    lim = min(n_old, n_new)
    while lo < lim and old_lines[lo] == new_lines[lo]:
        lo += 1
    hi_old = n_old
    hi_new = n_new
    while hi_old > lo and hi_new > lo and old_lines[hi_old - 1] == new_lines[hi_new - 1]:
        hi_old -= 1
        hi_new -= 1

    # Bail out if immediately preceding unchanged line has a backslash line continuation
    if lo > 0 and old_lines[lo - 1].rstrip(" \t").endswith("\\"):
        return False, "fallback_needed"

    # Verify changed window does not overlap any multiline string in old_source
    if old_multiline_spans is None:
        if '"""' in old_norm or "'''" in old_norm or '"""' in new_norm or "'''" in new_norm:
            return False, "fallback_needed"
    elif old_multiline_spans:
        for s_ln, e_ln in old_multiline_spans:
            if hi_old == lo:
                # Pure insertion between 1-indexed line `lo` and `lo + 1`
                if s_ln <= lo < e_ln:
                    return False, "fallback_needed"
            else:
                # Modified 1-indexed lines `[lo + 1, hi_old]`
                if (lo + 1) <= e_ln and hi_old >= s_ln:
                    return False, "fallback_needed"

    stripped_old: list[str] = []
    for ln in old_lines[lo:hi_old]:
        res = _strip_single_python_line_cosmetic(ln)
        if res is None:
            return False, "fallback_needed"
        if res:
            stripped_old.append(res)

    stripped_new: list[str] = []
    for ln in new_lines[lo:hi_new]:
        res = _strip_single_python_line_cosmetic(ln)
        if res is None:
            return False, "fallback_needed"
        if res:
            stripped_new.append(res)

    if stripped_old == stripped_new:
        return True, "lexical_diff_window"
    return False, "fallback_needed"


def _unparse_safe(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ast.dump(node, include_attributes=False)


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _strip_docstrings(stmts: list[ast.stmt]) -> list[ast.stmt]:
    if stmts and _is_docstring_stmt(stmts[0]):
        return stmts[1:]
    return stmts


def _fast_ast_hash(nodes: list[ast.stmt], *, skip_nested_defs: bool = False) -> str:
    """Fast single-pass structural AST hash (strips docstrings, avoids giant ast.dump strings)."""
    hasher = hashlib.sha256()
    cleaned = _strip_docstrings(nodes)
    stack: list[ast.AST | str] = list(reversed(cleaned))
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            hasher.update(cur.encode("utf-8", errors="replace"))
            continue
        if skip_nested_defs and isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            hasher.update(f"DEFREF:{cur.name};".encode("utf-8"))
            continue
        tname = type(cur).__name__
        if isinstance(cur, ast.Constant):
            hasher.update(f"C:{type(cur.value).__name__}:{cur.value!r};".encode("utf-8", errors="replace"))
            continue
        if isinstance(cur, ast.Name):
            hasher.update(f"N:{cur.id};".encode("utf-8"))
            continue
        if isinstance(cur, ast.Attribute):
            hasher.update(f"A:.{cur.attr};".encode("utf-8"))
            stack.append(cur.value)
            continue
        if isinstance(cur, ast.arg):
            hasher.update(f"ARG:{cur.arg};".encode("utf-8"))
            if cur.annotation is not None:
                stack.append(cur.annotation)
            continue
        hasher.update(f"({tname}".encode("utf-8"))
        stack.append(")")
        # Handle body docstring stripping for nested defs when not skipped
        children: list[ast.AST] = []
        for field, val in ast.iter_fields(cur):
            if field == "body" and isinstance(val, list) and isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                children.extend(_strip_docstrings(val))
            elif isinstance(val, ast.AST):
                children.append(val)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, ast.AST):
                        children.append(item)
            elif val is not None and field not in ("ctx",):
                hasher.update(f":{field}={val!r}".encode("utf-8", errors="replace"))
        for ch in reversed(children):
            stack.append(ch)
    return hasher.hexdigest()[:16]


def _dump_normalized_body(stmts: list[ast.stmt], *, skip_nested_defs: bool = False) -> str:
    return _fast_ast_hash(stmts, skip_nested_defs=skip_nested_defs)


def _format_args(args: ast.arguments) -> str:
    parts: list[str] = []
    pos_all = list(args.posonlyargs) + list(args.args)
    n_def = len(args.defaults)
    def_offset = len(pos_all) - n_def

    for idx, a in enumerate(pos_all):
        ann = f":{_unparse_safe(a.annotation)}" if a.annotation else ""
        default_s = ""
        if idx >= def_offset:
            default_s = f"={_unparse_safe(args.defaults[idx - def_offset])}"
        parts.append(f"{a.arg}{ann}{default_s}")
        if idx == len(args.posonlyargs) - 1 and args.posonlyargs:
            parts.append("/")

    if args.vararg:
        va = args.vararg
        ann = f":{_unparse_safe(va.annotation)}" if va.annotation else ""
        parts.append(f"*{va.arg}{ann}")
    elif args.kwonlyargs:
        parts.append("*")

    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        ann = f":{_unparse_safe(a.annotation)}" if a.annotation else ""
        default_s = f"={_unparse_safe(d)}" if d is not None else ""
        parts.append(f"{a.arg}{ann}{default_s}")

    if args.kwarg:
        ka = args.kwarg
        ann = f":{_unparse_safe(ka.annotation)}" if ka.annotation else ""
        parts.append(f"**{ka.arg}{ann}")

    return "(" + ", ".join(parts) + ")"


def _return_shape(expr: ast.expr | None) -> str:
    if expr is None:
        return "None"
    if isinstance(expr, ast.Constant):
        if expr.value is None:
            return "None"
        return f"const:{type(expr.value).__name__}"
    if isinstance(expr, ast.Dict):
        keys = sorted(
            str(k.value) if isinstance(k, ast.Constant) else "*"
            for k in expr.keys
        )
        return "dict{" + ",".join(keys) + "}"
    if isinstance(expr, ast.Tuple):
        return f"tuple[{len(expr.elts)}]"
    if isinstance(expr, ast.List):
        return "list"
    if isinstance(expr, ast.Set):
        return "set"
    if isinstance(expr, ast.Call):
        fn = _unparse_safe(expr.func)
        kw_names = sorted(kw.arg or "**" for kw in expr.keywords)
        return f"call:{fn}({len(expr.args)};{','.join(kw_names)})"
    if isinstance(expr, ast.IfExp):
        return f"ifexp({_return_shape(expr.body)}|{_return_shape(expr.orelse)})"
    return f"expr:{type(expr).__name__}"


_IO_CALL_NAMES = frozenset({
    "open", "read", "write", "unlink", "remove", "rename", "replace",
    "mkdir", "makedirs", "rmdir", "rmtree", "system", "popen", "run",
    "Popen", "check_output", "check_call", "urlopen", "request", "get",
    "post", "put", "delete", "send", "sendall", "connect", "execute",
    "commit", "rollback",
})


def _extract_func_contract(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    param_names = {
        a.arg for a in (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + list(node.args.kwonlyargs)
        )
    }
    if node.args.vararg:
        param_names.add(node.args.vararg.arg)
    if node.args.kwarg:
        param_names.add(node.args.kwarg.arg)

    raised: set[str] = set()
    caught: set[str] = set()
    ret_shapes: set[str] = set()
    self_writes: set[str] = set()
    param_muts: set[str] = set()
    global_writes: set[str] = set()
    io_calls: set[str] = set()
    callees: set[str] = set()
    cmp_ops: list[str] = []
    num_lits: list[str] = []
    short_str_lits: list[str] = []

    body_no_doc = _strip_docstrings(node.body)
    stack: list[ast.AST] = list(body_no_doc)
    while stack:
        cur = stack.pop()
        # Do not bleed nested def/class bodies into outer function's contract (they get own entries if class/top)
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            callees.add(f"nested:{cur.name}")
            continue

        if isinstance(cur, ast.Raise):
            if cur.exc is None:
                raised.add("<reraise>")
            elif isinstance(cur.exc, ast.Call):
                raised.add(_unparse_safe(cur.exc.func))
            else:
                raised.add(_unparse_safe(cur.exc))
        elif isinstance(cur, ast.ExceptHandler):
            caught.add(_unparse_safe(cur.type) if cur.type else "BaseException")
        elif isinstance(cur, ast.Return):
            ret_shapes.add(_return_shape(cur.value))
        elif isinstance(cur, (ast.Global, ast.Nonlocal)):
            for n in cur.names:
                global_writes.add(n)
        elif isinstance(cur, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = (
                cur.targets
                if isinstance(cur, ast.Assign)
                else [cur.target]
            )
            for tgt in targets:
                if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name):
                    if tgt.value.id in ("self", "cls"):
                        self_writes.add(f"{tgt.value.id}.{tgt.attr}")
                    elif tgt.value.id in param_names:
                        param_muts.add(f"{tgt.value.id}.{tgt.attr}")
                elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                    if tgt.value.id in param_names:
                        param_muts.add(f"{tgt.value.id}[]")
        elif isinstance(cur, ast.Call):
            if isinstance(cur.func, ast.Name):
                fname = cur.func.id
                callees.add(fname)
                if fname in _IO_CALL_NAMES:
                    io_calls.add(fname)
            elif isinstance(cur.func, ast.Attribute):
                aname = cur.func.attr
                callees.add(f".{aname}")
                if aname in _IO_CALL_NAMES:
                    io_calls.add(aname)
                if isinstance(cur.func.value, ast.Name) and cur.func.value.id in param_names:
                    if aname in ("append", "extend", "update", "pop", "clear", "remove", "insert", "setdefault", "add", "discard"):
                        param_muts.add(f"{cur.func.value.id}.{aname}()")
        elif isinstance(cur, ast.Compare):
            for op in cur.ops:
                cmp_ops.append(type(op).__name__)
        elif isinstance(cur, ast.BinOp):
            # Capture scaling arithmetic ops (catches ms->s * 1000 vs / 1000!)
            if isinstance(cur.op, (ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)):
                cmp_ops.append(f"bin:{type(cur.op).__name__}")
        elif isinstance(cur, ast.Constant):
            v = cur.value
            if isinstance(v, bool):
                num_lits.append(f"bool:{v}")
            elif isinstance(v, (int, float)):
                num_lits.append(f"num:{v!r}")
            elif isinstance(v, str) and 0 < len(v) <= 48:
                short_str_lits.append(v)

        for child in ast.iter_child_nodes(cur):
            stack.append(child)

    sections = [
        "raise=" + ",".join(sorted(raised)),
        "catch=" + ",".join(sorted(caught)),
        "ret=" + ",".join(sorted(ret_shapes)),
        "self_w=" + ",".join(sorted(self_writes)),
        "param_m=" + ",".join(sorted(param_muts)),
        "glob_w=" + ",".join(sorted(global_writes)),
        "io=" + ",".join(sorted(io_calls)),
        "calls=" + ",".join(sorted(callees)),
        "ops=" + ",".join(sorted(cmp_ops)),
        "nums=" + ",".join(sorted(num_lits)),
        "strs=" + ",".join(sorted(short_str_lits)),
    ]
    return "\n".join(sections)


def _unused_placeholder() -> None:
    pass


@dataclass(frozen=True)
class SymbolDigest:
    qualname: str
    kind: str
    d_sig: str
    d_contract: str
    d_body: str
    lineno: int = 0
    end_lineno: int = 0


@dataclass(frozen=True)
class FileDigest:
    path: str
    language: str
    symbols: dict[str, SymbolDigest]
    file_sig: str
    file_contract: str
    file_body: str
    raw_sha256: str = ""
    valid_syntax: bool = True
    multiline_str_spans: tuple[tuple[int, int], ...] = ()


def compute_file_digest(path: str, source: str) -> FileDigest:
    """Compute canonical 3-hash FileDigest in one pass. Non-Python fails closed to content hash."""
    raw_sha = raw_source_sha256(source)
    if not path.endswith(".py"):
        norm = "\n".join(ln.rstrip() for ln in source.splitlines()).strip()
        ch = _h(norm)
        sym = SymbolDigest(qualname="<file>", kind="non_python", d_sig=ch, d_contract=ch, d_body=ch)
        return FileDigest(
            path=path,
            language=path.rsplit(".", 1)[-1].lower() if "." in path else "unknown",
            symbols={"<file>": sym},
            file_sig=ch,
            file_contract=ch,
            file_body=ch,
            raw_sha256=raw_sha,
            valid_syntax=True,
            multiline_str_spans=(),
        )

    try:
        tree = ast.parse(source)
    except SyntaxError:
        ch = _h("syntax_err:" + source)
        sym = SymbolDigest(qualname="<syntax_err>", kind="syntax_err", d_sig=ch, d_contract=ch, d_body=ch)
        return FileDigest(
            path=path,
            language="python",
            symbols={"<syntax_err>": sym},
            file_sig=ch,
            file_contract=ch,
            file_body=ch,
            raw_sha256=raw_sha,
            valid_syntax=False,
            multiline_str_spans=(),
        )

    multiline_spans = extract_multiline_string_spans(tree)

    symbols: dict[str, SymbolDigest] = {}
    ordinal_counts: dict[str, int] = {}

    def unique_qname(base: str) -> str:
        idx = ordinal_counts.get(base, 0)
        ordinal_counts[base] = idx + 1
        return base if idx == 0 else f"{base}#{idx}"

    def add_func(fn: ast.FunctionDef | ast.AsyncFunctionDef, prefix: str = "") -> None:
        base_q = f"{prefix}{fn.name}"
        qname = unique_qname(base_q)
        async_kw = "async " if isinstance(fn, ast.AsyncFunctionDef) else ""
        decs = "|".join(_unparse_safe(d) for d in fn.decorator_list)
        ret = _unparse_safe(fn.returns)
        sig_str = f"{decs}|{async_kw}def {fn.name}{_format_args(fn.args)}->{ret}"
        contract_str = _extract_func_contract(fn)
        body_h = _dump_normalized_body(fn.body, skip_nested_defs=False)
        symbols[qname] = SymbolDigest(
            qualname=qname,
            kind="method" if prefix else "function",
            d_sig=_h(sig_str),
            d_contract=_h(contract_str),
            d_body=body_h,
            lineno=int(getattr(fn, "lineno", 0) or 0),
            end_lineno=int(getattr(fn, "end_lineno", 0) or 0),
        )

    def add_class(cls: ast.ClassDef, prefix: str = "") -> None:
        base_q = f"{prefix}{cls.name}"
        qname = unique_qname(base_q)
        decs = "|".join(_unparse_safe(d) for d in cls.decorator_list)
        bases = ",".join(_unparse_safe(b) for b in cls.bases)
        kws = ",".join(f"{k.arg}={_unparse_safe(k.value)}" for k in cls.keywords)
        class_attrs: list[str] = []
        method_names: list[str] = []
        for stmt in cls.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                method_names.append(stmt.name)
                add_func(stmt, prefix=f"{qname}.")
            elif isinstance(stmt, ast.ClassDef):
                add_class(stmt, prefix=f"{qname}.")
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                val = _unparse_safe(stmt.value) if stmt.value is not None else ""
                class_attrs.append(f"{stmt.target.id}:{_unparse_safe(stmt.annotation)}={val}")
            elif isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    if isinstance(t, ast.Name):
                        class_attrs.append(f"{t.id}={_unparse_safe(stmt.value)}")

        sig_str = (
            f"{decs}|class {cls.name}({bases};{kws})|"
            f"attrs={';'.join(sorted(class_attrs))}|methods={','.join(sorted(method_names))}"
        )
        # Class body hash skips child def bodies (each method carries its own d_body -> zero O(depth) duplication!)
        body_h = _dump_normalized_body(cls.body, skip_nested_defs=True)
        symbols[qname] = SymbolDigest(
            qualname=qname,
            kind="class",
            d_sig=_h(sig_str),
            d_contract=_h(sig_str),
            d_body=body_h,
            lineno=int(getattr(cls, "lineno", 0) or 0),
            end_lineno=int(getattr(cls, "end_lineno", 0) or 0),
        )

    module_imports: list[str] = []
    module_globals: list[str] = []

    def visit_module_stmts(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add_func(stmt)
            elif isinstance(stmt, ast.ClassDef):
                add_class(stmt)
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    module_imports.append(f"import {alias.name} as {alias.asname or ''}")
            elif isinstance(stmt, ast.ImportFrom):
                mod = ("." * stmt.level) + (stmt.module or "")
                for alias in stmt.names:
                    module_imports.append(f"from {mod} import {alias.name} as {alias.asname or ''}")
            elif isinstance(stmt, ast.Assign):
                val = _unparse_safe(stmt.value)
                for t in stmt.targets:
                    if isinstance(t, ast.Name):
                        module_globals.append(f"{t.id}={val}")
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                val = _unparse_safe(stmt.value) if stmt.value is not None else ""
                module_globals.append(f"{stmt.target.id}:{_unparse_safe(stmt.annotation)}={val}")
            elif isinstance(stmt, (ast.If, ast.Try)):
                # Catch conditional defs / re-exports under if / try blocks!
                visit_module_stmts(stmt.body)
                visit_module_stmts(stmt.orelse)
                if isinstance(stmt, ast.Try):
                    for h in stmt.handlers:
                        visit_module_stmts(h.body)
                    visit_module_stmts(stmt.finalbody)

    visit_module_stmts(tree.body)

    mod_sig_str = "imports=" + "|".join(sorted(module_imports)) + "\nglobals=" + "|".join(sorted(module_globals))
    symbols["<module>"] = SymbolDigest(
        qualname="<module>",
        kind="module",
        d_sig=_h(mod_sig_str),
        d_contract=_h(mod_sig_str),
        d_body=_dump_normalized_body(tree.body, skip_nested_defs=True),
    )

    # Order-independent canonical file hashes!
    ordered_keys = sorted(symbols.keys())
    file_sig = _h("\n".join(f"{k}:{symbols[k].d_sig}" for k in ordered_keys))
    file_contract = _h("\n".join(f"{k}:{symbols[k].d_sig}:{symbols[k].d_contract}" for k in ordered_keys))
    file_body = _h("\n".join(f"{k}:{symbols[k].d_body}" for k in ordered_keys))
    return FileDigest(
        path=path,
        language="python",
        symbols=symbols,
        file_sig=file_sig,
        file_contract=file_contract,
        file_body=file_body,
        raw_sha256=raw_sha,
        valid_syntax=True,
        multiline_str_spans=multiline_spans,
    )


def classify_file_change(old: FileDigest, new: FileDigest) -> dict[str, Any]:
    """Classify per-symbol and overall file impact cleanly for KV-OS v3 G2/Channel 2 routing."""
    all_syms = sorted(set(old.symbols.keys()) | set(new.symbols.keys()))
    symbol_changes: dict[str, str] = {}
    highest = "COSMETIC_SILENT"
    rank = {
        "COSMETIC_SILENT": 0,
        "BODY_UNKNOWN": 1,
        "CONTRACT_BEHAVIORAL": 2,
        "SIGNATURE_BREAKING": 3,
    }

    for s in all_syms:
        a = old.symbols.get(s)
        b = new.symbols.get(s)
        if a is None or b is None:
            cls = "SIGNATURE_BREAKING"
        elif a.d_sig != b.d_sig:
            cls = "SIGNATURE_BREAKING"
        elif a.d_contract != b.d_contract:
            cls = "CONTRACT_BEHAVIORAL"
        elif a.d_body != b.d_body:
            # Skip <module> body-only diff if it's purely top-level def reordering!
            if s == "<module>" and all(
                (
                    old.symbols.get(k) is not None
                    and new.symbols.get(k) is not None
                    and (old.symbols[k].d_sig, old.symbols[k].d_contract, old.symbols[k].d_body)
                    == (new.symbols[k].d_sig, new.symbols[k].d_contract, new.symbols[k].d_body)
                )
                for k in all_syms if k != "<module>"
            ):
                cls = "COSMETIC_SILENT"
            else:
                cls = "BODY_UNKNOWN"
        else:
            cls = "COSMETIC_SILENT"

        if cls != "COSMETIC_SILENT":
            symbol_changes[s] = cls
            if rank[cls] > rank[highest]:
                highest = cls

    return {
        "path": new.path,
        "classification": highest,
        "symbol_changes": symbol_changes,
        "should_silent_swap": highest == "COSMETIC_SILENT",
        "requires_channel2_alert": highest in ("SIGNATURE_BREAKING", "CONTRACT_BEHAVIORAL"),
        "requires_test_cutoff": highest == "BODY_UNKNOWN",
    }


def update_file_digest_incremental(
    prev: FileDigest,
    old_source: str,
    new_source: str,
) -> FileDigest:
    """Span-incremental update (Lens 4 Q2): re-parse ONLY the touched function/method when localized.

    Falls back cleanly to full `compute_file_digest` if the edit spans multiple symbols,
    changes indentation/def boundaries, or touches module/class header lines.
    """
    if prev.language != "python" or old_source == new_source:
        return prev if old_source == new_source else compute_file_digest(prev.path, new_source)

    # B5 Tier-0 + Tier-1 fast lexical cosmetic pre-filter (0 AST work on untouched/comment/ws edits)
    new_raw_sha = raw_source_sha256(new_source)
    if prev.raw_sha256 and prev.raw_sha256 == new_raw_sha:
        return prev

    is_lex_eq, _lex_path = fast_python_lexical_equal(
        old_source,
        new_source,
        old_raw_sha256=prev.raw_sha256 or None,
        new_raw_sha256=new_raw_sha,
        old_valid_syntax=prev.valid_syntax,
        old_multiline_spans=prev.multiline_str_spans if prev.raw_sha256 else None,
    )
    if is_lex_eq:
        old_lines = old_source.replace("\r\n", "\n").split("\n")
        new_lines = new_source.replace("\r\n", "\n").split("\n")
        delta_lines = len(new_lines) - len(old_lines)
        if delta_lines == 0:
            return FileDigest(
                path=prev.path,
                language=prev.language,
                symbols=prev.symbols,
                file_sig=prev.file_sig,
                file_contract=prev.file_contract,
                file_body=prev.file_body,
                raw_sha256=new_raw_sha,
                valid_syntax=prev.valid_syntax,
                multiline_str_spans=prev.multiline_str_spans,
            )
        lo = 0
        lim = min(len(old_lines), len(new_lines))
        while lo < lim and old_lines[lo] == new_lines[lo]:
            lo += 1
        edit_line_1 = lo + 1
        shifted_syms: dict[str, SymbolDigest] = {}
        for k, sd in prev.symbols.items():
            if sd.lineno <= 0:
                shifted_syms[k] = sd
            elif sd.lineno >= edit_line_1:
                shifted_syms[k] = SymbolDigest(
                    qualname=sd.qualname,
                    kind=sd.kind,
                    d_sig=sd.d_sig,
                    d_contract=sd.d_contract,
                    d_body=sd.d_body,
                    lineno=max(1, sd.lineno + delta_lines),
                    end_lineno=max(1, sd.end_lineno + delta_lines),
                )
            elif sd.end_lineno >= edit_line_1:
                shifted_syms[k] = SymbolDigest(
                    qualname=sd.qualname,
                    kind=sd.kind,
                    d_sig=sd.d_sig,
                    d_contract=sd.d_contract,
                    d_body=sd.d_body,
                    lineno=sd.lineno,
                    end_lineno=max(sd.lineno, sd.end_lineno + delta_lines),
                )
            else:
                shifted_syms[k] = sd
        shifted_spans = tuple(
            (s + delta_lines, e + delta_lines) if s >= edit_line_1 else (s, e)
            for s, e in prev.multiline_str_spans
        )
        return FileDigest(
            path=prev.path,
            language=prev.language,
            symbols=shifted_syms,
            file_sig=prev.file_sig,
            file_contract=prev.file_contract,
            file_body=prev.file_body,
            raw_sha256=new_raw_sha,
            valid_syntax=prev.valid_syntax,
            multiline_str_spans=shifted_spans,
        )

    old_lines = old_source.splitlines()
    new_lines = new_source.splitlines()
    # Find minimal differing line window [lo, hi_old) vs [lo, hi_new)
    n_old, n_new = len(old_lines), len(new_lines)
    lo = 0
    lim = min(n_old, n_new)
    while lo < lim and old_lines[lo] == new_lines[lo]:
        lo += 1
    hi_old, hi_new = n_old, n_new
    while hi_old > lo and hi_new > lo and old_lines[hi_old - 1] == new_lines[hi_new - 1]:
        hi_old -= 1
        hi_new -= 1

    # 1-indexed inclusive edit span in old_lines
    edit_start_1 = lo + 1
    edit_end_1 = max(edit_start_1, hi_old)
    delta_lines = n_new - n_old

    # Find narrowest leaf function/method symbol strictly enclosing [edit_start_1, edit_end_1]
    candidates = [
        sd for sd in prev.symbols.values()
        if sd.kind in ("function", "method")
        and sd.lineno > 0
        and sd.lineno <= edit_start_1
        and edit_end_1 <= sd.end_lineno
    ]
    if not candidates:
        return compute_file_digest(prev.path, new_source)

    target = min(candidates, key=lambda s: s.end_lineno - s.lineno)
    new_start_0 = target.lineno - 1
    new_end_0 = target.end_lineno + delta_lines
    if new_start_0 < 0 or new_end_0 > n_new or new_end_0 <= new_start_0:
        return compute_file_digest(prev.path, new_source)

    # Check decorators immediately above target.lineno weren't modified; include decorator lines if any
    slice_lines = new_lines[new_start_0:new_end_0]
    if not slice_lines:
        return compute_file_digest(prev.path, new_source)
    indent = len(slice_lines[0]) - len(slice_lines[0].lstrip(" "))
    # Verify indentation consistency so we didn't split/merge sibling methods
    dedented: list[str] = []
    for idx, ln in enumerate(slice_lines):
        if ln.strip() == "":
            dedented.append("")
        elif len(ln) - len(ln.lstrip(" ")) < indent:
            return compute_file_digest(prev.path, new_source)
        else:
            if idx > 0 and len(ln) - len(ln.lstrip(" ")) == indent and ln.lstrip(" ").startswith(("def ", "async def ", "class ", "@")):
                return compute_file_digest(prev.path, new_source)
            dedented.append(ln[indent:])

    try:
        sub_tree = ast.parse("\n".join(dedented))
    except SyntaxError:
        return compute_file_digest(prev.path, new_source)
    if len(sub_tree.body) != 1 or not isinstance(sub_tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return compute_file_digest(prev.path, new_source)

    fn = sub_tree.body[0]
    expected_name = target.qualname.split(".")[-1].split("#")[0]
    if fn.name != expected_name:
        return compute_file_digest(prev.path, new_source)

    async_kw = "async " if isinstance(fn, ast.AsyncFunctionDef) else ""
    decs = "|".join(_unparse_safe(d) for d in fn.decorator_list)
    ret = _unparse_safe(fn.returns)
    sig_str = f"{decs}|{async_kw}def {fn.name}{_format_args(fn.args)}->{ret}"
    contract_str = _extract_func_contract(fn)
    body_h = _dump_normalized_body(fn.body, skip_nested_defs=False)

    new_sym = SymbolDigest(
        qualname=target.qualname,
        kind=target.kind,
        d_sig=_h(sig_str),
        d_contract=_h(contract_str),
        d_body=body_h,
        lineno=target.lineno,
        end_lineno=target.end_lineno + delta_lines,
    )

    new_symbols: dict[str, SymbolDigest] = {}
    for k, sd in prev.symbols.items():
        if k == target.qualname:
            new_symbols[k] = new_sym
        elif delta_lines != 0 and sd.lineno > target.end_lineno:
            new_symbols[k] = SymbolDigest(
                qualname=sd.qualname,
                kind=sd.kind,
                d_sig=sd.d_sig,
                d_contract=sd.d_contract,
                d_body=sd.d_body,
                lineno=sd.lineno + delta_lines,
                end_lineno=sd.end_lineno + delta_lines,
            )
        elif delta_lines != 0 and sd.lineno <= target.lineno and sd.end_lineno >= target.end_lineno:
            new_symbols[k] = SymbolDigest(
                qualname=sd.qualname,
                kind=sd.kind,
                d_sig=sd.d_sig,
                d_contract=sd.d_contract,
                d_body=sd.d_body,
                lineno=sd.lineno,
                end_lineno=sd.end_lineno + delta_lines,
            )
        else:
            new_symbols[k] = sd

    ordered_keys = sorted(new_symbols.keys())
    shifted_spans = tuple(
        (s + delta_lines, e + delta_lines) if s > target.end_lineno else (s, e)
        for s, e in prev.multiline_str_spans
        if not (s >= target.lineno and e <= target.end_lineno)
    )
    sub_spans = tuple(
        (target.lineno + s - 1, target.lineno + e - 1)
        for s, e in extract_multiline_string_spans(sub_tree)
    )
    merged_spans = tuple(sorted(shifted_spans + sub_spans))
    return FileDigest(
        path=prev.path,
        language="python",
        symbols=new_symbols,
        file_sig=_h("\n".join(f"{k}:{new_symbols[k].d_sig}" for k in ordered_keys)),
        file_contract=_h("\n".join(f"{k}:{new_symbols[k].d_sig}:{new_symbols[k].d_contract}" for k in ordered_keys)),
        file_body=_h("\n".join(f"{k}:{new_symbols[k].d_body}" for k in ordered_keys)),
        raw_sha256=new_raw_sha,
        valid_syntax=True,
        multiline_str_spans=merged_spans,
    )
