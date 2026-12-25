"""The page shows how much it does not show, and sends the whole answer to be challenged."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("what", ["files", "challenge"])
def test_the_page(what: str) -> None:
    done = subprocess.run(["node", str(ROOT / "tests" / "test_limits_page.mjs"), str(ROOT), what], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr[-1500:]


def test_every_conversation_and_every_file_can_be_reached() -> None:
    read = lambda name: (ROOT / "studio_v2" / name).read_text(encoding="utf-8")  # noqa: E731
    assert ".slice(0, 14)" not in read("modules/layout_modes.js")
    assert "ensureFolder(projectName).threads.push(item);" in read("modules/layout_modes.js")  # the one list of all conversations
    assert "const files = state.files || [];" in read("modules/arena_compare.js")
