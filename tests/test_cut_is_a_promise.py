"""After a cut the model server drops the bricks with the old text, or the person is told. CPU only."""
from __future__ import annotations

import pytest

from kvlink.studio.kernel import StudioKernel

from test_forget_is_a_promise import held, notices
from test_forgotten_text import SECRET, k, text_of  # noqa: F401


def cut_all(k: StudioKernel) -> str:
    """Every line with the secret is the same, so one cut takes all of them."""
    whole = (k.workspace_root / "ash.md").read_text(encoding="utf-8")
    mark = f"{SECRET} opens the door. "
    i = whole.index(mark)
    res = k.cut_from_editor("ash.md", i, i + len(mark), mark)
    assert res["ok"], res
    return res["notice"]


def test_nothing_is_left(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    said = notices(k, monkeypatch)
    assert held(k) and "still holds" not in cut_all(k)
    assert not held(k) and not k._not_forgotten and not said


@pytest.mark.parametrize("how", ["no answer", "in use"])
def test_what_is_left_is_told_and_goes_later(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    said, post, broken, reader = notices(k, monkeypatch), k.adapter._post, [True], type("Lane", (), {})()
    if how == "in use":
        k.adapter._readers[reader] = set(held(k))
    else:
        monkeypatch.setattr(k.adapter, "_post", lambda path, body, timeout=0: (503, {}) if broken and path == "/v1/kv/evict" else post(path, body, timeout))
    assert "model server still holds" in cut_all(k) and held(k)
    broken.clear()
    k.adapter.release_reader(reader)
    k.sync_kv()
    assert not held(k) and not k._not_forgotten and said == ["The old text of ash.md is forgotten on the model server too."]
