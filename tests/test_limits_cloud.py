"""An answer that comes in one piece may take as long from OpenRouter as from Claude. No network."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


def test_an_answer_of_openrouter_may_think_longer_than_a_minute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    from kvlink.studio import cloud_providers as cp

    waits: list[float] = []

    def open_here(req: Any, timeout: float) -> Any:
        waits.append(timeout)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}]}).encode())

    monkeypatch.setattr(cp, "open_here", open_here)
    m = _manager(cp, tmp_path)
    assert m.execute_cloud_chat(provider="openrouter", model="a/b", messages=[{"role": "user", "content": "Hi"}])["content"] == "Hi"
    assert waits == [600]


def _manager(cp: Any, folder: Path) -> Any:
    m = cp.CloudProviderManager(config_dir=folder, store_mode="file")
    m.update_config({"enable_cloud_models": True, "provider": "openrouter", "api_key": "KEY-MINE"})
    return m
