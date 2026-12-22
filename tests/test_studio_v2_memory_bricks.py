"""Memory bricks on the v2 page: rearranging, swapping, taking out, and what the model is told about it.

CPU only, no model and no weights. These run the real kernel and server routes.
"""
from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

FILES = {
    "tea.md": "# Tea room\n\nThe blue pot holds SECRET-TEA cups.\n\n" + "The kettle is by the window. " * 40,
    "ferry.md": "# Ferry\n\nThe last boat leaves at SECRET-FERRY.\n\n" + "Bring a coat for the crossing. " * 40,
    "stock.py": 'def count(x):\n    """SECRET-DOC"""\n    return x\n' * 30,
    "unused.md": "# Never added\n\nSECRET-UNUSED is written here.\n",
}


class BrickAdapter(OpenAIFallbackAdapter):
    """Real bookkeeping without a server; declares that it keeps bricks and records what is joined."""

    name = "fake_native"
    supports_kv_bricks = True

    def __init__(self) -> None:
        super().__init__(base_url="http://127.0.0.1:9")
        self.read: list[str] = []
        self.joined: list[list[str]] = []

    def extract_brick(self, brick_id, body_text, *a, **k):
        out = super().extract_brick(brick_id, body_text, *a, **k)
        if not out.get("cached"):
            self.read.append(brick_id)
        return out

    def mount_bus(self, brick_ids, *a, **k):
        self.joined.append(list(brick_ids))
        return super().mount_bus(brick_ids, *a, **k)


@pytest.fixture()
def k(tmp_path: Path) -> StudioKernel:
    ws = tmp_path / "ws"
    ws.mkdir()
    for name, text in FILES.items():
        (ws / name).write_text(text, encoding="utf-8")
    st = tmp_path / "state"
    return StudioKernel(ws, adapter=BrickAdapter(), guardrails=GuardrailsEngine(ws, audit_path=st / "a.jsonl"), state_dir=st)


def add(k: StudioKernel, *names: str) -> list[str]:
    return [k.mount_file(n)["brick"]["id"] for n in names]


def order(k: StudioKernel) -> list[str]:
    return [b["file"] for b in k.get_state()["activeBricks"] if b.get("file")]


def line(k: StudioKernel, label: str) -> str:
    tail = k.compose_chat_context("hi", enable_tools=False)["user_tail"]
    return next((ln for ln in tail.splitlines() if ln.startswith(label)), "")


# --- Rearranging ----------------------------------------------------------------------------------


def test_reorder_changes_the_bus_and_reads_nothing_again(k: StudioKernel) -> None:
    tea, ferry, stock = add(k, "tea.md", "ferry.md", "stock.py")
    k.adapter.read.clear()
    res = k.reorder_bricks([stock, tea, ferry])
    assert res["ok"] and res["changed"]
    assert order(k) == ["stock.py", "tea.md", "ferry.md"]
    assert k.adapter.read == []
    assert k.last_bus_mutation["recompiled_count"] == 0
    joined = [m["id"] for m in res["sync"]["brick_meta"]]
    assert joined[-3:] == [stock, tea, ferry] and len(k.adapter.joined[-1]) == 4
    tail = k.compose_chat_context("hi", enable_tools=False)["user_tail"]
    assert tail.endswith("(3)\n1 (first): stock.py\n2: tea.md\n3 (last): ferry.md\n\n### USER REQUEST\nhi")
    assert k.undo_event()["ok"] and order(k) == ["tea.md", "ferry.md", "stock.py"]


def test_reorder_moves_only_the_named_bricks_and_refuses_unknown_ones(k: StudioKernel) -> None:
    tea, ferry, stock = add(k, "tea.md", "ferry.md", "stock.py")
    k.reorder_bricks([stock, tea])
    assert order(k) == ["stock.py", "ferry.md", "tea.md"]
    rev = k.bus_revision
    assert k.reorder_bricks([stock, ferry, tea])["changed"] is False
    with pytest.raises(ValueError):
        k.reorder_bricks([tea, "nope"])
    assert k.bus_revision == rev


def test_a_brick_that_is_always_last_stays_last(k: StudioKernel) -> None:
    tea, ferry = add(k, "tea.md", "ferry.md")
    hot = k.mount_file("stock.py", tier="T2")["brick"]["id"]
    assert k.reorder_bricks([hot, ferry, tea])["order"][-3:] == [ferry, tea, hot]


# --- Swap, take out, put back ---------------------------------------------------------------------


def test_swap_keeps_the_place_and_is_one_undo(k: StudioKernel) -> None:
    tea, ferry = add(k, "tea.md", "ferry.md")
    undos = len(k.undo_stack)
    assert k.swap_brick(tea, path="stock.py")["ok"]
    assert order(k) == ["stock.py", "ferry.md"]
    assert [b["file"] for b in k.get_state()["vaultBricks"]] == ["tea.md"]
    assert len(k.undo_stack) == undos + 1
    k.undo_event()
    assert order(k) == ["tea.md", "ferry.md"] and not k.vault_bricks


def test_a_failed_swap_leaves_everything_as_it_was(k: StudioKernel) -> None:
    tea, ferry = add(k, "tea.md", "ferry.md")
    undos = len(k.undo_stack)
    with pytest.raises(FileNotFoundError):
        k.swap_brick(tea, path="gone.md")
    with pytest.raises(ValueError):
        k.swap_brick(tea, path="ferry.md")
    assert order(k) == ["tea.md", "ferry.md"] and not k.vault_bricks and len(k.undo_stack) == undos


def test_undoing_put_back_does_not_lose_the_brick(k: StudioKernel) -> None:
    tea, _ = add(k, "tea.md", "ferry.md")
    k.evict_brick(tea)
    assert k.mount_entity(tea, tier="T1")["brick"]["tier"] == "T1"
    k.undo_event()
    assert tea in k.vault_bricks and order(k) == ["ferry.md"]


# --- What the model is told -----------------------------------------------------------------------


def test_the_automatic_map_never_holds_file_text(k: StudioKernel) -> None:
    tea, _, _ = add(k, "tea.md", "ferry.md", "stock.py")
    k.evict_brick(tea)
    prompt = k.compose_chat_context("hi", enable_tools=False)
    names = prompt["brick0_text"]
    assert "unused.md" in names and "count" in names  # names of files and functions stay
    assert "SECRET" not in names and "kettle" not in names
    assert "MOUNTED" not in names and "does not mean the file is mounted" in names
    assert len(names) >= 4 * 512


def test_the_model_is_told_what_was_taken_out(k: StudioKernel) -> None:
    tea, _, _ = add(k, "tea.md", "ferry.md", "stock.py")
    assert line(k, "TAKEN_OUT") == ""
    k.evict_brick(tea)
    assert line(k, "TAKEN_OUT").endswith(": tea.md")
    assert "tea.md" not in line(k, "1 (first)") + line(k, "2 (last)") + line(k, "VRAM_ACTIVE")
    k.mount_entity(tea, tier="T1")
    assert line(k, "TAKEN_OUT") == ""


def test_the_page_shows_the_mounted_map_after_changing_everything(k: StudioKernel) -> None:
    for b in add(k, "tea.md", "ferry.md"):
        k.get_state()
        k.evict_brick(b)
    add(k, "stock.py", "ferry.md", "tea.md")
    assert {b["residency"] for b in k.get_state()["activeBricks"]} == {"VRAM_ACTIVE"}


def test_a_part_of_a_file_stays_a_part_when_its_conversation_is_opened_again(k: StudioKernel) -> None:
    k.mount_subdoc("tea.md", start_char=0, end_char=60)
    first = k.create_thread()["id"]
    k.create_thread()
    k.select_thread(first)
    assert [b["kind"] for b in k.active_bricks if b.get("file")] == ["subdoc"]


def test_the_switch_that_sends_lookalikes_as_text_is_off(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    sheet = "The {0} sheet. " + " ".join(f"Rule {i} asks you to keep corner number {i} tidy." for i in range(60))
    for name in ("blue", "green"):
        (k.workspace_root / f"{name}.md").write_text(sheet.format(name), encoding="utf-8")
    ferry, _, green = add(k, "ferry.md", "blue.md", "green.md")
    where = lambda: {b["file"]: (b["residency"], b["lookalike"]) for b in k.active_bricks if b.get("file")}
    assert set(where().values()) == {("VRAM_ACTIVE", False)}
    monkeypatch.setattr("kvlink.studio.kernel.LOOKALIKES_AS_TEXT", True)
    k.sync_kv()
    assert where() == {"ferry.md": ("VRAM_ACTIVE", False), "blue.md": ("TEXT_ONLY", True), "green.md": ("TEXT_ONLY", True)}
    prompt = k.compose_chat_context("hi", enable_tools=False, gpu_ids={ferry})["user_tail"]
    assert "The blue sheet." in prompt and "The green sheet." in prompt
    k.evict_brick(green)
    assert where()["blue.md"] == ("VRAM_ACTIVE", False)


def test_bricks_survive_a_change_of_model_server(k: StudioKernel) -> None:
    tea, ferry = add(k, "tea.md", "ferry.md")
    k.vault_bricks["old"] = {"id": "old", "kind": "file", "residency": "RAM_WARM", "helios_brick_id": "h", "last_mount_source": "ram_reload"}
    k.reconfigure_adapter(adapter_type="openai", base_url="http://127.0.0.1:9")
    assert order(k) == ["tea.md", "ferry.md"]
    assert {b["residency"] for b in (*k.active_bricks, *k.vault_bricks.values())} == {"TEXT_ONLY"}
    assert not any("helios_brick_id" in b for b in (*k.active_bricks, *k.vault_bricks.values()))


# --- Routes ---------------------------------------------------------------------------------------


@pytest.fixture()
def http(k: StudioKernel, tmp_path: Path):
    from kvlink.studio.server import create_server

    srv = create_server(port=0, workspace=k.workspace_root, adapter_override=BrickAdapter(), state_dir=tmp_path / "http",
                        audit_path=tmp_path / "http" / "a.jsonl", chimera_mode="loopback_echo")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    page = urllib.request.urlopen(base + "/v2/").read().decode()
    token = json.loads(re.search(r'__STUDIO_HUMAN_TOKEN__ = ("[^"]*")', page).group(1))

    def call(path, body=None, tok=token):
        head = {"Content-Type": "application/json", **({"X-Studio-Human-Token": tok} if tok else {})}
        req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=head)
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    yield call
    srv.shutdown()
    srv.server_close()


def test_routes_the_page_uses(http) -> None:
    ids = [http("/api/studio/kv/mount", {"path": f})[1]["brick"]["id"] for f in ("tea.md", "ferry.md")]
    st, res = http("/api/studio/kv/reorder", {"brick_ids": ids[::-1]})
    assert st == 200 and res["order"][-2:] == ids[::-1]
    assert http("/api/studio/kv/reorder", {"brick_ids": ["x"]})[0] == 400
    assert http("/api/studio/kv/reorder", {})[0] == 400
    assert http("/api/studio/kv/swap", {"brick_id": ids[0], "path": "stock.py"})[0] == 200
    assert http("/api/studio/kv/swap", {"brick_id": ids[1], "path": "gone.md"})[0] == 404
    st, res = http(f"/api/studio/kv/brick_text?brick_id={ids[1]}")
    assert st == 200 and res["text"] == FILES["ferry.md"]
    assert http(f"/api/studio/kv/brick_text?brick_id={ids[0]}")[0] == 404
    st, res = http("/api/studio/kv/forget", {"brick_id": ids[0]})
    assert st == 200 and res["forgotten"] and http("/api/studio/kv/forget", {"brick_id": ids[0]})[0] == 404
    for path, body in (("/api/studio/kv/forget", {"brick_id": ids[1]}), ("/api/studio/kv/reorder", {"brick_ids": ids}), ("/api/studio/kv/swap", {"brick_id": ids[1], "path": "tea.md"}), (f"/api/studio/kv/brick_text?brick_id={ids[1]}", None)):
        assert http(path, body, tok="")[0] == 403


# --- Hot swap -------------------------------------------------------------------------------------


def test_hot_swap_leaves_unset_page_numbers_out(monkeypatch: pytest.MonkeyPatch) -> None:
    from kvlink.studio.adapters import HeliosAdapter

    ad, sent = HeliosAdapter(base_url="http://127.0.0.1:9"), []
    monkeypatch.setattr(ad, "_post", lambda path, body, timeout=0: (sent.append(body), (200, {"results": []}))[1])
    ad.hotswap_slot({"agent_ids": ["slot-1"], "inject_text": "Answer now."})
    assert "page_start" not in sent[0] and "page_end" not in sent[0] and sent[0]["inject_text"] == "Answer now."
