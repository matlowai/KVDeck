"""Where the text of a file may still be found after it was forgotten, hidden or edited: nowhere, or only where we say.

CPU only. The real kernel and the real client run against a pretended server.
"""
from __future__ import annotations

import gc
import sys
import types
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

SECRET = "SWORD" + "FISH-77"


class Server:
    """Holds bricks by handle and counts tokens as words."""

    def __init__(self) -> None:
        self.held: dict[str, str] = {}

    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if path == "/tokenize":
            text = body["prompt"] if "prompt" in body else " ".join(m["content"] for m in body["messages"])
            return 200, {"tokens": text.replace("\n", " \n ").split(" ")}
        if path == "/v1/kv/extract":
            self.held[body["brick_id"]] = (body.get("primer_text") or "") + body["body_text"]
            return 200, {"n_tokens": 640, "n_pages": 10, "extract_ms": 1.0}
        if path == "/v1/kv/evict":
            for h in body.get("brick_ids") or []:
                self.held.pop(h, None)
        return 200, {"ok": True, "total_tokens": 1, "total_pages": 1, "checkpoint_id": "c"}


def text_of(name: str, secret: bool = False) -> str:
    """The secret stands at the start and in every part, so that previews of a file hold it as well."""
    line = f"{SECRET} opens the door. " if secret else ""
    return "".join(f"{line}Part {i} of {name}: the {name} grows by the river.\n\n" for i in range(40))


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StudioKernel]:
    ws, st, server = tmp_path / "ws", tmp_path / "state", Server()
    ws.mkdir()
    for n in ("ash", "birch", "cedar"):
        (ws / f"{n}.md").write_text(text_of(n, n == "ash"), encoding="utf-8")
    ad = HeliosAdapter(base_url="http://127.0.0.1:9")
    monkeypatch.setattr(ad, "_post", server.post)
    monkeypatch.setattr(ad, "list_engine_bricks", lambda: {"status": 200, "data": {"bricks": [{"brick_id": h} for h in server.held]}})
    monkeypatch.setattr(ad, "health", lambda *a, **kw: {"ok": True, "live": True, "model_id": "m"})

    def answer(model_id, messages, checkpoint_id=None, tail_only=False, max_tokens=0, brick_ids=None, compose_mode=None, **kw):
        yield {"type": "content", "delta": "Yes."}
        yield {"type": "done", "finish_reason": "stop"}

    monkeypatch.setattr(ad, "stream_completion", answer)
    kernel = StudioKernel(ws, adapter=ad, guardrails=GuardrailsEngine(ws, audit_path=st / "a.jsonl"), state_dir=st)
    kernel.server = server  # type: ignore[attr-defined]
    ids = {n: kernel.mount_file(f"{n}.md")["brick"]["id"] for n in ("ash", "birch", "cedar")}
    kernel.reorder_bricks([ids["cedar"], ids["ash"], ids["birch"]])
    kernel.evict_brick(ids["ash"])
    kernel.mount_entity(ids["ash"], tier="T1")
    list(kernel.stream_chat("hi", enable_tools=False, context_mode="kv_os", allow_native_bricks=True))
    kernel.sync_kv(skip_mount=True)
    kernel._persist_thread_context(kernel.active_thread_id)
    kernel.ids = ids  # type: ignore[attr-defined]
    assert places(kernel)
    yield kernel
    kernel.close()


def places(k: StudioKernel) -> set[str]:
    """Attributes of the kernel and all it reaches, module variables, caches of functions, and files that hold the secret."""
    out: set[str] = set()
    modules = {n: vars(m) for n, m in list(sys.modules.items()) if n.startswith("kvlink")}
    seen: set[int] = set()
    todo: list[tuple[Any, str]] = [(k, "kernel"), *((v, f"{m}.{n}") for m, d in modules.items() for n, v in list(d.items()))]
    while todo:
        o, path = todo.pop()
        if isinstance(o, (str, bytes)):
            if (SECRET if isinstance(o, str) else SECRET.encode()) in o:
                out.add(path)
            continue
        if id(o) in seen or isinstance(o, (int, float, types.ModuleType, types.FrameType)) or o is None:
            continue
        seen.add(id(o))
        if isinstance(o, dict):
            todo += [(x, f"{path}{{key}}") for x in list(o)] + [(v, f"{path}[{str(n)[:24]}]") for n, v in list(o.items())]
        elif isinstance(o, type) or isinstance(o, types.FunctionType):
            if str(getattr(o, "__module__", "")).startswith("kvlink"):
                todo += [(v, f"{path}.{n}") for n, v in list(vars(o).items())]
        else:
            todo += [(v, f"{path}.{n}") for n, v in list(getattr(o, "__dict__", {}).items())]
            todo += [(v, f"{path}()") for v in gc.get_referents(o) if not isinstance(v, (type, types.ModuleType))]
    out |= {
        f"disk {p.relative_to(k.state_dir)}" for p in k.state_dir.rglob("*") if p.is_file() and SECRET.encode() in p.read_bytes()
    }
    return out


def kinds(k: StudioKernel) -> set[str]:
    """The same, by the name of the thing that holds it."""
    names = {
        "content_blobs of the time machine": "disk timemachine",
        "saved fronts": "disk fronts",
        "fronts": "[_fronts]",
        "undo": "[undo_stack]",
        "last result": "[_last_sync_fast_res]",
        "mounted brick": "[active_bricks]",
        "model server": "[server]",
        "page counter": "[_page_fits]",
    }
    return {next((n for n, part in names.items() if part in p), p) for p in places(k)}


def test_what_still_holds_a_forgotten_file(k: StudioKernel) -> None:
    """The recorded history keeps a copy of every file that was mounted when a question was asked, and the last join result
    keeps the first 140 characters of each page until the next join. Nothing else."""
    k.forget_brick(k.ids["ash"])  # type: ignore[attr-defined]
    assert kinds(k) <= {"content_blobs of the time machine", "last result"}


def test_what_still_holds_a_hidden_file(k: StudioKernel) -> None:
    """A hidden file stays mounted for the person at the page and stays in the undo list. No brick on the server holds it."""
    (k.workspace_root / "ash.md").write_text(f"---\ntags: [spoiler_locked]\nspoiler_locked: true\n---\n{text_of('ash', True)}", encoding="utf-8")
    k.sync_kv()
    k.sync_kv(skip_mount=True)
    assert kinds(k) == {"mounted brick", "undo", "fronts", "saved fronts", "content_blobs of the time machine"}


def test_what_still_holds_a_line_that_was_edited_out(k: StudioKernel) -> None:
    """Bricks behind the file keep the front they were compiled behind, and undo brings the old text back. Whoever edits a
    password out has to forget the file as well."""
    k.write_file("ash.md", text_of("ash"), actor="human")
    k.sync_kv()
    k.sync_kv(skip_mount=True)
    assert kinds(k) == {"model server", "undo", "fronts", "saved fronts", "content_blobs of the time machine"}
    k.forget_brick(k.ids["ash"])  # type: ignore[attr-defined]
    assert kinds(k) <= {"undo", "content_blobs of the time machine", "last result"}


def test_the_page_counter_never_keeps_a_text(k: StudioKernel) -> None:
    """So there is nothing to clear, and no text that is being counted during a forget can come back into it."""
    fits = k.adapter._page_fits
    assert len(fits) >= 4 and all(set(v) <= set("\n# x") for v in fits.values())
    text = text_of("ash", True)
    once = k.adapter.whole_pages(text)
    assert once.startswith(text) and k.adapter.whole_pages(text) == once
