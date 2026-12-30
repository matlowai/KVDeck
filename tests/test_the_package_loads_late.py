"""`import kvlink` loads none of its parts, and each name is there when it is used."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import kvlink

ROOT = Path(__file__).resolve().parents[1]


def python(code: str) -> str:
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def test_nothing_is_loaded_before_it_is_used() -> None:
    assert python("import sys, kvlink; print([m for m in sys.modules if m.startswith('kvlink.')])") == "[]"


def test_every_name_and_every_part_is_there() -> None:
    assert python("import kvlink; print([n for n in kvlink.__all__ if getattr(kvlink, n, None) is None])") == "[]"
    assert python("import kvlink; print(kvlink.client.KVLinkDaemonClient is kvlink.KVLinkDaemonClient, hasattr(kvlink, 'no_such_name'))") == "True False"


def test_what_an_editor_reads_is_what_is_loaded() -> None:
    tree = ast.parse(Path(kvlink.__file__).read_text(encoding="utf-8"))
    read = {a.name: node.module for part in tree.body if isinstance(part, ast.If) for node in part.body if isinstance(node, ast.ImportFrom) for a in node.names}
    assert read == kvlink._HOME
