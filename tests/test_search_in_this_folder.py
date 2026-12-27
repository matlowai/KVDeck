"""The coding agent names the folder of a search as people do: `.`, `./src`, or by its whole path. It searched for a folder of that name and said "0 matches"."""
from __future__ import annotations

import pytest

from kvlink.studio.coding_tools import CodingToolbox

from test_mailbox import k  # noqa: F401


@pytest.mark.parametrize("where, finds", [("", 2), (".", 2), ("./", 2), ("./src", 1), ("src/", 1), ("src/../src", 1), ("ROOT", 2), ("ROOT/src", 1), ("src/a.py", 1), ("nowhere", 0)])
def test_where_it_looks(k, where: str, finds: int) -> None:  # noqa: F811
    (k.workspace_root / "src").mkdir()
    (k.workspace_root / "src" / "a.py").write_text("needle = 1\n")
    (k.workspace_root / "b.py").write_text("needle = 2\n")
    where = where.replace("ROOT", str(k.workspace_root))
    box = CodingToolbox(k)
    found = box.execute("grep_code", {"pattern": "needle", "subdir": where})
    listed = box.execute("list_files", {"pattern": "*.py", "subdir": where})
    assert len(found["files"]) == finds and len(set(listed["files"]) & {"src/a.py", "b.py"}) == finds
    assert ("no file to search under 'nowhere'" in found["raw_text"]) == (where == "nowhere")
