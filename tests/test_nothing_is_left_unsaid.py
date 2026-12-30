"""What could not be done or read is said, and is tried again. An error in one place takes nothing from another. CPU only, no network."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import time
from pathlib import Path

import pytest

from kvlink.studio import cloud_lists, forget_left, mem_search, undo_kept
from kvlink.studio import brick_fronts as bf
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.cloud_models import OPENROUTER, CloudRefusal
from kvlink.studio.cloud_providers import TieredSecretStore as SecretStore
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel
from test_agent_writes import k as plain  # noqa: F401
from test_forgotten_text import SECRET, k  # noqa: F401
from test_undo_forgets import OLD, again, on_disk, write

FULL = OSError(28, "No space left on device")


def no(*a, **kw):
    raise FULL


# --- the search ---


@pytest.fixture()
def index(tmp_path: Path):
    (tmp_path / "old.py").write_text("import other\nash_tree = 1\n")
    (tmp_path / "other.py").write_text("birch_tree = 2\n")
    found = mem_search.StudioMemSearchIndex(":memory:")
    yield found
    found.close()


def look(index, root: Path, read=lambda rel, path: path.read_text()) -> tuple[list[str], int]:
    index.sync_from_workspace(root, ["old.py", "other.py"], read=read)
    edges = index._conn.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0]
    return [h["path"] for h in index.search("ash_tree")["hits"] if "ash_tree" in h["snippet"]], edges


def test_the_old_text_of_a_file_that_cannot_be_read_is_not_found(index, tmp_path: Path) -> None:
    assert look(index, tmp_path) == (["old.py"], 1)
    (tmp_path / "old.py").write_text("import other\nash_tree = 'now something else'\n")

    def read(rel: str, path: Path) -> str:
        if rel == "old.py":
            raise PermissionError(13, "no")
        return path.read_text()

    assert look(index, tmp_path, read) == ([], 0) and index.unread == {"old.py"}
    assert look(index, tmp_path) == (["old.py"], 1) and index.unread == set()  # with the next good reading


def test_nor_one_that_cannot_even_be_looked_at(index, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    look(index, tmp_path)
    real = os.stat
    monkeypatch.setattr(mem_search.os, "stat", lambda p, *a, **kw: no() if str(p).endswith("old.py") else real(p, *a, **kw))
    assert look(index, tmp_path) == ([], 0) and index.unread == {"old.py"}
    monkeypatch.undo()
    assert look(index, tmp_path) == (["old.py"], 1) and index.unread == set()  # its time and size are the same
    (tmp_path / "old.py").unlink()
    assert look(index, tmp_path) == ([], 0) and index.unread == set()  # it is gone, so there is nothing to say


# --- Forget ---


def forget(k: StudioKernel, name: str) -> dict:
    k.mount_file(name)
    return k.forget_brick(next(b["id"] for b in k.active_bricks if b.get("file") == name))


def test_forget_leaves_damaged_stores_alone_and_says_so(plain) -> None:  # noqa: F811
    k = plain
    write(k, "plan.md", OLD)
    aside = [next(k.state_dir.glob("undo_*.db")).with_suffix(".damaged7"), k.shelf._path.with_suffix(".damaged8")]
    for p in aside:
        p.write_bytes(b"perhaps the only copy of an essay")
    res = forget(k, "plan.md")
    assert not res["ok"] and [p.exists() for p in aside] == [True, True]
    assert "2 damaged files of Undo" in res["error"] and "Empty it" in res["error"] and "tried again" not in res["error"]
    assert k.agent_runs.kept()["size"] > 0 and k.shelf.empty() and not any(p.exists() for p in aside)
    write(k, "app.md", "x\n")
    assert forget(k, "app.md")["ok"]


def test_a_second_damaged_list_does_not_replace_the_first(tmp_path: Path) -> None:
    path = tmp_path / "undo_x.db"
    for text in (b"one", b"two"):
        path.write_bytes(text * 5000)
        undo_kept.UndoKept._open(path).close()
    assert sorted(p.read_bytes()[:3] for p in tmp_path.glob("undo_x.damaged*")) == [b"one", b"two"]


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("what", ["undo", "shelf", "audit", "vault", "fronts", "record"])
def test_what_forget_could_not_write_is_tried_again(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, what: str, restart: bool) -> None:  # noqa: F811
    k.write_file("ash.md", f"{SECRET} is gone\n" * 5, actor="human")
    broken = {
        "undo": (type(k.undo_kept), "_fit"), "shelf": (type(k.shelf), "_writing"), "audit": (forget_left, "clean_audit"), "vault": (StudioKernel, "_save_persisted_vault"),
        "fronts": (bf.FrontStore, "save"), "record": (type(k.record), "forget_files"),
    }[what]
    with monkeypatch.context() as m:
        m.setattr(*broken, no if what in ("undo", "shelf") else lambda *a, **kw: False)
        if what == "audit":
            m.setattr("kvlink.studio.kernel.clean_audit", lambda *a, **kw: False)
        res = k.forget_brick(k.ids["ash"])
        assert not res["ok"] and len(res["left"]) == 1 and "tried again with every question" in res["error"]
        said = k.time_machine.get_meta(forget_left.KEY)
        assert SECRET not in said and list(json.loads(said)[k.ids["ash"]]["what"]) == [what]
        k.read_changed_files()  # as with every question
        assert k.forget_left.left and not k.forget_brick(k.ids["ash"])["ok"]
        if restart:
            k.close()
    if restart:
        k = StudioKernel(k.workspace_root, adapter=k.adapter, state_dir=k.state_dir, guardrails=k.guardrails)
    else:
        k.read_changed_files()
    try:
        assert not k.forget_left.left and k.time_machine.get_meta(forget_left.KEY) is None and k.standing_notices() == []
        texts = [p.name for p in k.state_dir.rglob("*") if p.is_file() and SECRET.encode() in p.read_bytes()]
        assert [t for t in texts if not t.startswith(("timemachine", "session_tree"))] == [] and SECRET not in repr(k.undo_stack) + repr(k.vault_bricks)
    finally:
        k.close()


@pytest.mark.parametrize("server", ["refused", "still used by a request"])
def test_what_the_model_server_still_holds_goes_after_a_restart(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, server: str) -> None:  # noqa: F811
    held = lambda: [h for h, text in k.server.held.items() if SECRET in text]  # noqa: E731
    ad, post = k.adapter, k.adapter._post
    answers = {name: getattr(ad, name) for name in ("health", "stream_completion", "list_engine_bricks")}
    lane = type("Lane", (), {})()  # the adapter holds it only weakly
    if server == "refused":
        monkeypatch.setattr(ad, "_post", lambda path, body, timeout=0: (503, {}) if path == "/v1/kv/evict" else post(path, body, timeout))
    else:
        with ad._reader_lock:
            ad._readers[lane] = set(held())
    res = k.forget_brick(k.ids["ash"])
    assert held() and res["ok"] is (server != "refused")
    monkeypatch.setattr(k, "evict_mounted_bricks", lambda: None)  # it was killed
    k.close()
    new = HeliosAdapter(base_url=ad.base_url)
    for name, answer in {"_post": post, **answers}.items():
        monkeypatch.setattr(new, name, answer)
    again = StudioKernel(k.workspace_root, adapter=new, state_dir=k.state_dir, guardrails=k.guardrails)
    try:
        assert [("still holds the text of ash.md" in line) for line in again.standing_notices()] == [True] * (server == "refused")
        again.mount_file("birch.md")
        again.sync_kv(skip_mount=True)
        assert not held() and not again._not_forgotten and again.standing_notices() == []
        assert again.time_machine.get_meta(forget_left.SERVER) is None
    finally:
        again.close()


def test_after_a_restart_the_person_hears_what_is_still_left(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(type(k.record), "forget_files", lambda *a: False)
    k.forget_brick(k.ids["ash"])
    k.close()
    k = StudioKernel(k.workspace_root, adapter=k.adapter, state_dir=k.state_dir, guardrails=k.guardrails)
    line, = k.standing_notices()
    assert line.startswith("ash.md is not fully forgotten yet") and "record of needed files" in line
    k.write_file("ash.md", "new\n", actor="human")  # the person works on with the file; none of that goes
    k.write_file("ash.md", "newer\n", actor="human")
    k.read_changed_files()
    assert k.undo_event()["ok"] and (k.workspace_root / "ash.md").read_text() == "new\n"
    k.close()


# --- saving ---


def test_a_text_of_a_front_is_written_when_there_is_room_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = bf.FrontStore(tmp_path / "fronts_x.json")
    texts: dict[str, str] = {}
    slot0, one = (bf.piece_of({"id": i}, f"text of {i}", texts) for i in ("t0", "a"))
    rec = bf.make_front(slot0, [one], "body", texts)[1]
    with monkeypatch.context() as m:
        m.setattr(bf.FrontStore, "_write", staticmethod(no))
        store.publish({"b": rec}, texts, {"b": bf.sha("body")})
    store.publish({"b": rec}, texts, {"b": bf.sha("body")})
    store.save()
    store.close()
    later = bf.FrontStore(tmp_path / "fronts_x.json")
    assert [later.text(p["sha"]) for p in (slot0, one)] == ["text of t0", "text of a"] and "b" in later.recs
    later.close()


def test_a_deck_that_could_not_be_written_down_is_said(plain, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    k = plain
    write(k, "plan.md", OLD)
    with monkeypatch.context() as m:
        m.setattr(k.time_machine, "set_meta", no)
        k.mount_file("plan.md")
        line, = k.standing_notices()
        assert "could not be written down" in line and any(b.get("file") == "plan.md" for b in k.active_bricks)
    k.sync_kv()
    k._note_deck()
    assert k.standing_notices() == [] and "plan.md" in k.time_machine.get_meta("deck")


@pytest.mark.skipif(os.name != "posix", reason="needs rights of files")
def test_nobody_else_can_read_a_file_while_it_is_saved(plain, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    k, seen = plain, []
    write(k, "plan.md", OLD)
    (k.workspace_root / "plan.md").chmod(0o600)
    real = StudioKernel._write_beside.__func__ if hasattr(StudioKernel._write_beside, "__func__") else StudioKernel._write_beside

    def beside(tmp: Path, data: bytes, place: Path) -> None:
        real(tmp, data, place)
        seen.append((place.name, stat.S_IMODE(tmp.stat().st_mode)))

    monkeypatch.setattr(StudioKernel, "_write_beside", staticmethod(beside))
    old = os.umask(0o022)
    try:
        k.write_file("plan.md", "mine\n", actor="human")
        k.write_file("new.md", "for all\n", actor="human")
        (k.workspace_root / "app.py").chmod(0o755)
        k.write_file("app.py", "x = 9\n", actor="human")
    finally:
        os.umask(old)
    assert dict(seen) == {"plan.md": 0o600, "new.md": 0o644, "app.py": 0o600}
    assert [stat.S_IMODE((k.workspace_root / f).stat().st_mode) for f in ("plan.md", "new.md", "app.py")] == [0o600, 0o644, 0o755]


def test_a_new_list_of_models_counts_also_on_a_full_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cloud_lists, "ask", lambda *a: {"at": time.time(), "models": [{"id": names[0]}], "left_out": []})
    lists, at, names = cloud_lists.Lists(tmp_path / "lists.json"), ("openai", "https://x", "a key of mine"), ["old"]
    lists.now(*at)
    names[:] = ["new"]
    with monkeypatch.context() as m:
        m.setattr("kvlink.studio.cloud_providers._atomic_write_0600", no)
        assert lists.now(*at, again=True)["models"] == [{"id": "new"}] == lists.kept(*at)["models"]  # both ways that the menu asks
    assert lists.now("anthropic", *at[1:], again=True)["models"] and cloud_lists.Lists(lists.file).kept(*at)["models"] == [{"id": "new"}]


# --- commands ---


@pytest.mark.skipif(os.name != "posix", reason="needs bash")
@pytest.mark.parametrize("watched", [True, False])
def test_a_command_that_runs_out_of_time_gives_what_it_said(plain, watched: bool) -> None:  # noqa: F811
    box = CodingToolbox(plain, auto_approve_commands=True, on_command_chunk=(lambda *a: None) if watched else None)
    res = box.execute("run_command", {"command": "echo begun; echo odd >&2; echo made > made.txt; sleep 30; echo never", "timeout": 1})
    assert "Ended by KVDeck after 1 s" in res["raw_text"] and res["raw_text"].count("begun\n") == 1 + ("begun" in res["raw_text"].split("\n")[0]) * 0
    assert "odd" in res["raw_text"] and "made.txt" in str(res["mutated_paths"]) and not res["ok"]


@pytest.mark.skipif(os.name != "posix", reason="needs bash")
def test_also_when_something_that_it_started_lives_on(plain) -> None:  # noqa: F811
    box = CodingToolbox(plain, auto_approve_commands=True)
    res = box.execute("run_command", {"command": "echo begun; setsid sleep 12 & sleep 30", "timeout": 1})
    assert "Ended by KVDeck after 1 s" in res["raw_text"] and "\nbegun" in res["raw_text"]


# --- services ---


def refusal(service: str, code: int, said: dict) -> str:
    import io
    import urllib.error

    exc = urllib.error.HTTPError("https://openrouter.ai/api/v1/chat/completions", code, "Not Found", {}, io.BytesIO(b""))
    return str(CloudRefusal(service, "maker/model", exc, json.dumps(said).encode(), address="https://openrouter.ai/api", key="k" * 20))


def test_a_model_that_openrouter_does_not_have_is_no_crash() -> None:
    said = refusal(OPENROUTER, 404, {"error": {"message": "No endpoints found", "type": "not_found_error"}})
    assert "OpenRouter refused the request (HTTP 404): No endpoints found" in said


def test_the_mac_s_key_store_gets_the_key_where_nobody_sees_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def run(cmd, **how):
        calls.append((cmd, how.get("input") or ""))
        return subprocess.CompletedProcess(cmd, 0, stdout="se\"cret 1\n" if "find-generic-password" in cmd else "", stderr="")

    monkeypatch.setattr("kvlink.studio.cloud_providers.sys.platform", "darwin")
    store = SecretStore.__new__(SecretStore)
    store._runner = run
    assert store._keyring_store("openrouter", 'se"cret 1')
    assert all("cret" not in " ".join(cmd) for cmd, _ in calls) and 'se"cret 1'.encode().hex() in calls[0][1]
    assert not store._keyring_store("openrouter", "another")  # what it gives back is not what it got: then the file is used
