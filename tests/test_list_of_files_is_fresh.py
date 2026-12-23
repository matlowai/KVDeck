"""The list of files gives the hash of what stands in a file now."""
from __future__ import annotations

import os
import time

import pytest

from kvlink.studio.kernel import StudioKernel, _content_hash
from test_files_changed_elsewhere import k  # noqa: F401


def listed(k: StudioKernel) -> str:
    return next(f["content_hash"] for f in k.list_files() if f["path"] == "a.md")


@pytest.mark.parametrize("wait", [0.0, 0.08])
def test_an_edit_that_keeps_size_and_time(k: StudioKernel, wait: float) -> None:
    f = k.workspace_root / "a.md"
    time.sleep(wait)
    assert listed(k) == _content_hash("The birch grows.\n")
    st = f.stat()
    time.sleep(wait / 4)
    f.write_text("The larch grows.\n")
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert f.stat().st_size == st.st_size and listed(k) == _content_hash("The larch grows.\n")
