"""A Forget that did not fully work says so, and what is left is tried again. CPU only, with a pretended model server."""
from __future__ import annotations

from pathlib import Path

import pytest

from kvlink.studio.kernel import StudioKernel

from test_forgotten_text import SECRET, k  # noqa: F401


def held(k: StudioKernel) -> list[str]:
    return [h for h, text in k.server.held.items() if SECRET in text]


def notices(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    said, real = [], k.emit
    monkeypatch.setattr(k, "emit", lambda name, data=None, **kw: (said.append(data["text"]) if name == "notice" else None, real(name, data, **kw))[1])
    return said


def test_all_is_done(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    said = notices(k, monkeypatch)
    assert held(k)
    res = k.forget_brick(k.ids["ash"])
    assert res["ok"] and res["left"] == [] and "error" not in res and "its record on this computer" in res["stays"]
    assert not held(k) and not k._not_forgotten and not said
    k.sync_kv()
    assert k.forget_brick(k.ids["ash"]) == {"ok": False, "error": "That brick is not here"}


@pytest.mark.parametrize("how", ["error", "refused"])
def test_the_server_does_not_drop_it(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    said, post, broken = notices(k, monkeypatch), k.adapter._post, [True]

    def answer(path, body, timeout=0):
        if path == "/v1/kv/evict" and broken:
            if how == "error":
                raise OSError("gone")
            return 503, {"ok": False}
        return post(path, body, timeout)

    monkeypatch.setattr(k.adapter, "_post", answer)
    res = k.forget_brick(k.ids["ash"])
    assert not res["ok"] and "model server" in res["error"] and res["forgotten"] and said == [res["error"]]
    assert set(held(k)) and set(held(k)) <= set(k._not_forgotten)
    again = k.forget_brick(k.ids["ash"])  # it is not in the deck any more, but can be tried again
    assert not again["ok"] and held(k)
    broken.clear()
    k.sync_kv()
    assert not held(k) and not k._not_forgotten and said[-1].endswith("is forgotten on the model server too.")
    k.sync_kv()
    assert len(said) == 3


def test_a_request_still_uses_it(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    """A long answer runs in a lane of its own. Its bricks stay until it ends."""
    said, ad = notices(k, monkeypatch), k.adapter
    reader = type("Lane", (), {})()
    with ad._reader_lock:
        ad._readers[reader] = set(held(k))
    res = k.forget_brick(k.ids["ash"])
    assert res["ok"] and "soon" in res and held(k) and set(held(k)) <= set(k._not_forgotten)
    ad.release_reader(reader)
    k.sync_kv()
    assert not held(k) and not k._not_forgotten and not said  # it went as promised, so there is nothing to tell


def test_the_file_is_loaded_again_before_the_rest_is_gone(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    post, broken = k.adapter._post, [True]
    monkeypatch.setattr(k.adapter, "_post", lambda path, body, timeout=0: (503, {}) if broken and path == "/v1/kv/evict" else post(path, body, timeout))
    assert not k.forget_brick(k.ids["ash"])["ok"]
    k.mount_file("ash.md")
    broken.clear()
    assert k.forget_brick(k.ids["ash"])["ok"]
    k.sync_kv()
    assert not held(k) and not k._not_forgotten


@pytest.mark.parametrize("what", ["vault", "fronts", "threads"])
def test_the_disk_does_not_take_it(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, what: str) -> None:
    def no(*a, **kw):
        raise OSError(28, "No space left on device")

    if what == "vault":
        monkeypatch.setattr(k, "vault_path", k.state_dir / "a.jsonl" / "vault.json")
    elif what == "fronts":
        monkeypatch.setattr(k._fronts, "_write", no)
    else:
        monkeypatch.setattr(k.time_machine, "save_thread", no)
        k.threads[k.active_thread_id]["mounted_brick_ids"] = [k.ids["ash"]]
    (k.state_dir / "a.jsonl").touch()
    res = k.forget_brick(k.ids["ash"])
    assert not res["ok"] and len(res["left"]) == 1 and res["left"][0] in res["error"]
    assert not held(k)


def test_a_text_that_cannot_be_deleted(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    real = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda p, missing_ok=False: (_ for _ in ()).throw(PermissionError(13, "no")) if p.suffix == ".txt" else real(p, missing_ok=missing_ok))
    res = k.forget_brick(k.ids["ash"])
    assert not res["ok"] and "state folder" in res["left"][0]
