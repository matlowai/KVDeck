"""What is forgotten leaves the SSD as well, if the model server keeps stored files there. CPU only: a pretended server that writes real files."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio import adapters
from kvlink.studio.kernel import StudioKernel

from test_forgotten_text import SECRET, k  # noqa: F401


@pytest.fixture
def disk(k: StudioKernel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    """As our Flare does it: `offload` writes a file, `evict` removes it only with `delete_files`."""
    folder, post = tmp_path / "ssd", k.adapter._post
    folder.mkdir()

    def answer(path: str, body: dict[str, Any], timeout: float = 0) -> Any:
        if path == "/v1/kv/offload":
            for h in body["brick_ids"]:
                (folder / h).write_text(k.server.held[h])
            return 200, {"ok": True, "offloaded": body["brick_ids"]}
        if path == "/v1/kv/evict" and body.get("delete_files"):
            for h in body["brick_ids"]:
                (folder / h).unlink(missing_ok=True)
        return post(path, body, timeout)

    monkeypatch.setattr(k.adapter, "_post", answer)
    return folder


def with_the_secret(disk: Path) -> list[str]:
    return [p.name for p in disk.iterdir() if SECRET in p.read_text()]


def test_a_forgotten_file_leaves_the_ssd(k: StudioKernel, disk: Path) -> None:  # noqa: F811
    assert k.adapter.offload_bricks([*k.server.held], target="nvme")["ok"]
    assert with_the_secret(disk)
    others = {p.name for p in disk.iterdir()} - {*with_the_secret(disk)}
    assert k.forget_brick(k.ids["ash"])["ok"]
    k.sync_kv()
    assert not with_the_secret(disk) and others & {p.name for p in disk.iterdir()} == others


def test_every_place_asks_for_it() -> None:
    """A new place that drops a stored file has to ask as well."""
    text = Path(adapters.__file__).read_text(encoding="utf-8")
    places = re.findall(r'_post(?:_once)?\(\s*"/v1/kv/evict".*', text)
    assert len(places) >= 4 and all("**ALSO_ON_DISK" in p for p in places)
