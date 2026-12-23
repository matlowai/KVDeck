"""mem.search reads a file again after every edit, also after one that keeps its size and its time."""
from __future__ import annotations

import os

import pytest

from test_hidden_from_models import k  # noqa: F401  (k is the fixture)


@pytest.mark.parametrize("how", ["in place", "another file in its place"])
def test_an_edit_that_keeps_size_and_time(k, how: str) -> None:
    f = k.workspace_root / "price.py"
    f.write_text("GIFT_WRAP = 55\n")
    os.utime(f, ns=(10**18, 10**18))

    def first() -> str:
        return k.mem_search_query("GIFT_WRAP", view=k.model_view())["hits"][0]["snippet"]

    assert "55" in first()
    if how == "in place":
        f.write_text("GIFT_WRAP = 77\n")
        os.utime(f, ns=(10**18, 10**18))
    else:
        new = k.workspace_root / "price.tmp"
        new.write_text("GIFT_WRAP = 77\n")
        os.utime(new, ns=(10**18, 10**18))
        os.replace(new, f)
    assert f.stat().st_mtime_ns == 10**18 and f.stat().st_size == 15
    assert "77" in first()


def test_an_unchanged_file_is_not_read_again(k) -> None:
    k.mem_search_query("one", view=k.model_view())
    assert k.mem_search_query("one", view=k.model_view())["sync"]["reindexed"] == 0
