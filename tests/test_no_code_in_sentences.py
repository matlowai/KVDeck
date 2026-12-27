"""A string of several lines with one `f` missing shows the person `{shown_name(name)}` in place of a file name."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "kvlink"
CALL = re.compile(r"\{[A-Za-z_][\w.]*\([^{}\n]*\)[^{}\n]*\}|\{[A-Z][A-Z_]{2,}\}")


def left_over(path: Path) -> list[str]:
    """Parts without `f` of a string that has parts with it: Python joins them, and only the first are filled in."""
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.JoinedStr):
            out += [f"{path.name}:{node.lineno} {m.group()}" for part in node.values if isinstance(part, ast.Constant) for m in CALL.finditer(str(part.value))]
    return out


def test_no_sentence_shows_its_own_code() -> None:
    assert not [found for path in sorted(ROOT.rglob("*.py")) for found in left_over(path)]


@pytest.mark.parametrize("text, wrong", [('f"{n} is out, " "with /forget {shown(n)}. {STAYS}"', 2), ('f"{n} is out, " f"with /forget {shown(n)}. {STAYS}"', 0), ('f"a {{shown}} b {n}"', 0)])
def test_the_check_sees_a_missing_f(tmp_path: Path, text: str, wrong: int) -> None:
    (tmp_path / "x.py").write_text(f"n = STAYS = 'x'\nshown = str\ny = {text}\n")
    assert len(left_over(tmp_path / "x.py")) == wrong
