"""Compiled file patterns are remembered. A changed rule must still count at once, and every pattern must match as before."""
from __future__ import annotations

from pathlib import Path

import pytest

from kvlink.studio.guardrails import GuardrailsEngine, _compile_glob, glob_match


@pytest.mark.parametrize("pattern", ["secrets/**", "**/*.env", "*.py", "a?c/[!x]*.md", "[", "docs/**/x.txt", "./k/*", " spaced/** "])
def test_a_remembered_pattern_matches_like_a_fresh_one(pattern: str) -> None:
    fresh = _compile_glob.__wrapped__
    for path in ("secrets/a/b", "secrets", ".env", "x/y.env", "a.py", "abc/q.md", "abc/x.md", "docs/x.txt", "docs/a/x.txt", "k/z", "[", "spaced/a"):
        assert bool(_compile_glob(pattern).match(path)) == bool(fresh(pattern).match(path))


def test_a_changed_rule_counts_at_once(tmp_path: Path) -> None:
    (tmp_path / "plans").mkdir()
    (tmp_path / "plans" / "a.md").write_text("x", encoding="utf-8")
    g = GuardrailsEngine(tmp_path, audit_path=tmp_path / "audit.jsonl")
    assert g.evaluate_path_mode("plans/a.md")[0] != "deny" and glob_match("plans/a.md", "plans/**")
    rules = list(g._policy.get("rules") or [])
    g._policy["rules"] = [*rules, {"pattern": "plans/**", "mode": "deny"}]
    assert g.evaluate_path_mode("plans/a.md")[0] == "deny"
    g._policy["rules"] = [*rules, {"pattern": "plans/b*", "mode": "deny"}]
    assert g.evaluate_path_mode("plans/a.md")[0] != "deny"
