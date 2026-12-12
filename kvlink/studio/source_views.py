"""Offline source views for checkpoint research. No file writes or cache publication.

The caller supplies the full digest from a trusted workspace revision. A view is
valid for that snapshot only. Re-resolve at each use under the reader's policy,
and check the parent again under the publication lock before committing edits.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import io
import re
import tokenize

from .guardrails import GuardrailsEngine


class ViewConflict(ValueError):
    """The requested source identity or declaration could not be established."""


@dataclass(frozen=True)
class SourceView:
    path: str
    qualified_name: str
    source_sha256: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    body: bytes

    @property
    def span_sha256(self) -> str:
        return hashlib.sha256(self.body).hexdigest()


_DECL = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _declaration(scope: ast.AST, name: str) -> ast.AST:
    """Require a unique declaration in this lexical scope, even inside branches."""
    pending = list(ast.iter_child_nodes(scope))
    matches = []
    while pending:
        node = pending.pop()
        if isinstance(node, _DECL):
            if node.name == name:
                matches.append(node)
        else:
            pending.extend(ast.iter_child_nodes(node))
    if len(matches) != 1:
        raise ViewConflict("missing or ambiguous declaration")
    return matches[0]


def _first_line(text: str, declaration: ast.AST) -> int:
    if not declaration.decorator_list:
        return declaration.lineno
    # AST positions for @(...), including a line break after the opening
    # parenthesis, can point inside the expression. Find the statement marker.
    markers = []
    at_start = True
    reader = io.StringIO(text.removeprefix("\ufeff"), newline=None)
    for token in tokenize.generate_tokens(reader.readline):
        if token.start[0] >= declaration.lineno:
            break
        if token.type in (tokenize.INDENT, tokenize.DEDENT, tokenize.NL, tokenize.COMMENT):
            continue
        if at_start and token.string == "@" and token.start[1] == declaration.col_offset:
            markers.append(token.start[0])
        at_start = token.type == tokenize.NEWLINE
    if len(markers) < len(declaration.decorator_list):
        raise ViewConflict("unavailable decorator bounds")
    return markers[-len(declaration.decorator_list)]


def resolve_python_view(
    guard: GuardrailsEngine, path: str, qualified_name: str, *, expected_sha256: str
) -> SourceView:
    """Resolve a lexical declaration in current authorized bytes.

    Line bounds are inclusive and one-based. Byte bounds are zero-based and
    half-open, including leading indentation, decorators and the last line ending.
    This does not resolve dynamic bindings, imports or code dependencies.
    """
    text, canonical, _, clipped = guard.safe_read_text(path, actor="agent")
    if canonical != path or not canonical.endswith((".py", ".pyi")):
        raise ViewConflict("expected a canonical Python source path")
    # safe_read_text replaces invalid UTF-8. Require an exact round trip to the
    # digest of the original bytes, never a short hash from a tool preview.
    data = text.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    if clipped or digest != expected_sha256:
        raise ViewConflict("source revision mismatch")
    parts = qualified_name.split(".")
    if not all(part.isidentifier() for part in parts):
        raise ViewConflict("invalid qualified name")
    try:
        scope = ast.parse(text.removeprefix("\ufeff"), filename=canonical)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ViewConflict("cannot resolve a declaration in this revision") from exc
    for part in parts:
        scope = _declaration(scope, part)

    # Use physical Python newlines. str.splitlines() also splits characters
    # like U+2028 inside literals, which would silently shift later offsets.
    starts = [0, *(m.end() for m in re.finditer(rb"\r\n?|\n", data))]
    first = _first_line(text, scope)
    last = scope.end_lineno
    if last is None or not 1 <= first <= last <= len(starts):
        raise ViewConflict("unavailable declaration bounds")
    start = starts[first - 1]
    end = starts[last] if last < len(starts) else len(data)
    return SourceView(canonical, qualified_name, digest, first, last, start, end, data[start:end])
