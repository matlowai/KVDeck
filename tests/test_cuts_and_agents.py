"""What was cut out of a file stays out of what agents find, read and send; and no agent writes over it.

CPU only. The real kernel, the tools of a coding run and the search index, with a pretended model.
"""
from __future__ import annotations

import ast
import json
import random
from pathlib import Path

import pytest

import kvlink.studio
from kvlink.studio import cuts
from kvlink.studio.agent_policy import KVOSPolicy
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.guardrails import AccessDeniedByGuardrail
from kvlink.studio.kernel import StudioKernel, _content_hash

from test_cuts import LOST, FILE, GAP, REST, SECRET, brick, cut, k, no_graphics_card, on_disk, studio  # noqa: F401

CODE = (
    "import os\nimport json\n\n\ndef first(x):\n    return x + 1\n\n\ndef hunter_two_very_long(y):\n    return y * 7919\n\n\n"
    + "".join(f"def plain_{i}(z):\n    return z - {i}\n\n\n" for i in range(12))
)
HIDDEN = "def hunter_two_very_long(y):\n    return y * 7919\n"


@pytest.fixture()
def box(k: StudioKernel) -> CodingToolbox:
    on_disk(k, CODE, "code.py")
    k.mount_file("code.py")
    return CodingToolbox(k, mode="kv_os", auto_approve_writes=True)


def tool(k: StudioKernel, name: str, **args) -> dict:
    return k._execute_core_tool(name, args, actor="agent", view=k.resolve_view(None, actor="agent"), call_id="c", tier=0)


# --- Finding ----------------------------------------------------------------------------------------


def test_search_does_not_find_it(k: StudioKernel) -> None:
    assert "hunter2" in json.dumps(k.mem_search_query("hunter2")["hits"])
    ids = cut(k)["cut_ids"]
    for f in k.state_dir.glob("mem_search_*"):  # gone from the file of the index at once, before anybody searches again
        assert b"hunter2" not in f.read_bytes(), f.name
    for q in ("hunter2", "PASSWORD", "last line of the block"):
        found = json.dumps(k.mem_search_query(q)["hits"])
        assert "hunter2" not in found
    assert "last line of the block" in found
    on_disk(k, LOST)  # in doubt: nothing of the file is found, all others are
    assert "a.md" not in json.dumps(k.mem_search_query("last line of the block")["hits"])
    assert "birch" in json.dumps(k.mem_search_query("birch hill")["hits"]) and "hunter3" not in json.dumps(k.mem_search_query("hunter3")["hits"])
    on_disk(k, FILE)
    k.put_cut_back(ids)
    assert "hunter2" in json.dumps(k.mem_search_query("hunter2")["hits"])


def test_the_graph_has_no_names_from_it(k: StudioKernel, box: CodingToolbox) -> None:
    on_disk(k, "---\nsynopsis: the hidden synopsis\n---\n# visible head\n\n## hidden head line\n" + REST, "s.md")
    k.mount_file("s.md")
    for word in ("the hidden synopsis", "## hidden head line"):
        cut(k, word, "s.md")
    text = json.dumps({e.id: e.to_dict() for e in k.graph.entities.values()}) + (k.graph.graph_path.read_text() if k.graph.graph_path.exists() else "")
    assert "hidden" not in text and "visible head" in text
    k.write_file("s.md", (k.workspace_root / "s.md").read_text() + "more\n", actor="human")
    assert "hidden" not in json.dumps({e.id: e.to_dict() for e in k.graph.entities.values()})
    cut(k, HIDDEN, "code.py")
    ent = next(e for e in k.graph.entities.values() if e.uri == "file://code.py")
    assert ent.meta["imports"] == ["os", "json"] and "hunter" not in json.dumps(ent.to_dict())  # the rest of the names stays


# --- Reading ----------------------------------------------------------------------------------------


def test_an_agent_reads_the_file_with_a_gap_and_the_person_the_whole(k: StudioKernel) -> None:
    cut(k)
    want = FILE.replace(SECRET, GAP)
    assert tool(k, "read_workspace_file", path="a.md")["result"]["content"] == want
    assert k.read_file("a.md", actor="agent")["content_hash"] == _content_hash(want)
    assert k.read_file("a.md")["content"] == FILE
    listed = next(f for f in k.list_files(actor="agent") if f["path"] == "a.md")
    assert listed["content_hash"] == _content_hash(want)  # not that of the whole file: it would tell whether a guess is right
    on_disk(k, LOST)
    assert tool(k, "read_workspace_file", path="a.md") == {"ok": False, "status": "completed", "tool_name": "read_workspace_file", "error": k.CUT_WAITS}
    assert next(f for f in k.list_files(actor="agent") if f["path"] == "a.md")["content_hash"] is None


def test_reading_and_grep_of_a_coding_run(k: StudioKernel, box: CodingToolbox) -> None:
    cut(k)
    cut(k, HIDDEN, "code.py")
    for path in ("a.md", "code.py"):
        assert "hunter" not in json.dumps(box.read_file(path=path))
    assert "plain_3" in box.read_file(path="code.py")["raw_text"]
    assert box.grep_code(pattern="hunter")["match_count"] == 0 and box.grep_code(pattern="last line of")["match_count"] == 1
    on_disk(k, LOST)
    assert box.read_file(path="a.md")["error"] == k.CUT_WAITS
    res = box.grep_code(pattern="hunter|birch")
    assert "hunter" not in res["raw_text"].split("(not searched")[0] and "not searched" in res["raw_text"] and "a.md" in res["raw_text"] and "birch" in res["raw_text"]


def test_a_command_that_changes_the_file(k: StudioKernel, box: CodingToolbox) -> None:
    """The notice after a command shows signatures and a hash of what changed."""
    cut(k, HIDDEN, "code.py")
    box.read_file(path="code.py")
    before = box._snapshot_stat()
    on_disk(k, CODE.replace("return z - 11", "return z - 12"), "code.py")
    res = box._sync_external_mutations(before, box._snapshot_stat())
    assert res["changed"] and "hunter" not in json.dumps(res) and res["changed"][0]["hash"] != cuts.hashlib.sha256(CODE.encode()).hexdigest()[:16]


def test_the_names_a_coding_run_slices_large_files_by(k: StudioKernel, box: CodingToolbox) -> None:
    index = KVOSPolicy(k, [])._ast_index
    names = lambda: {s.name for s in index.files["code.py"].symbols}
    index.sync()
    assert "hunter_two_very_long" in names()
    cut(k, HIDDEN, "code.py")  # the file on disk is the same, so nothing but the cut tells that it has to be read again
    index.sync()
    assert "hunter_two_very_long" not in names() | set(index.symbol_to_files) and "plain_3" in names()
    assert "code.py" not in [h["path"] for h in index.mem_search.search("hunter_two_very_long")["hits"]]
    text = k.text_for_model("code.py")[0]
    sl = index.extract_surgical_slice("code.py", text, "plain_7", large_file_tokens=50, min_slice_tokens=10)
    assert "def plain_7(z):\n    return z - 7" in sl["text"] and sl["text"] != text  # line numbers count in the text after the cut
    on_disk(k, "".join(f"value_{i} = 'quite another file {i}'\n" for i in range(200)), "code.py")
    index.sync()
    assert "code.py" not in index.files


# --- Writing ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("ends", ["\n", "\r\n"])
def test_an_edit_away_from_the_cut(k: StudioKernel, box: CodingToolbox, ends: str) -> None:
    on_disk(k, FILE.replace("\n", ends))
    k.mount_file("a.md")
    cut(k)
    res = box.edit_file(path="a.md", old_text="number 30 grows by the river.\nThe ash number 31", new_text="number 30 GROWS by the river.\nThe ash number 31")
    want = FILE.replace("number 30 grows", "number 30 GROWS").replace("\n", ends)
    assert res["ok"] and (k.workspace_root / "a.md").read_bytes().decode() == want
    assert "GROWS" in res["diff"] and "hunter" not in json.dumps(res)
    assert brick(k)["content"] == want.replace(SECRET, GAP) and not k.cut_waiting


@pytest.mark.parametrize("old, new", [
    (GAP, "x"), ("intro line of the file", "intro"), ("last line of the block", "last"), ("file\n" + GAP + "\nlast", "file\nlast"),
    ("number 40 grows by the river.", "number 40\n" + FILE[FILE.index(SECRET) + len(SECRET) :][:40]),  # the words beside the cut once more
    ("number 40 grows by the river.", GAP),
])
def test_an_edit_near_the_cut_is_refused(k: StudioKernel, box: CodingToolbox, old: str, new: str) -> None:
    cut(k)
    res = box.edit_file(path="a.md", old_text=old, new_text=new)
    assert not res["ok"] and res["error"].startswith(k.CUT_NEAR) and "hunter" not in json.dumps(res)
    assert (k.workspace_root / "a.md").read_text() == FILE


def test_no_agent_writes_the_whole_file(k: StudioKernel, box: CodingToolbox, monkeypatch: pytest.MonkeyPatch) -> None:
    cut(k)
    seen = tool(k, "read_workspace_file", path="a.md")["result"]["content"]
    assert box.write_file(path="a.md", content=seen)["error"] == k.CUT_WHOLE
    real = k.guardrails.check_file_access
    monkeypatch.setattr(k.guardrails, "check_file_access", lambda path, op="read", actor="agent", **kw: real(path, op="read", actor=actor))  # may write
    for act in (lambda: k.write_file("a.md", seen, actor="agent"), lambda: k.commit_files([{"path": "a.md", "content": seen}], actor="agent"),
                lambda: k.split_file("a.md", 700, actor="agent")):
        with pytest.raises(AccessDeniedByGuardrail, match="only replace passages"):
            act()
    assert (k.workspace_root / "a.md").read_text() == FILE
    assert k.write_file("b.md", "other\n", actor="agent")["ok"] is not False and k.write_file("a.md", FILE + "more\n", actor="human")


def test_in_doubt_nothing_is_changed(k: StudioKernel, box: CodingToolbox) -> None:
    cut(k)
    now = LOST
    on_disk(k, now)
    assert box.edit_file(path="a.md", old_text="number 30 grows", new_text="x")["error"] == k.CUT_WAITS
    assert box.write_file(path="a.md", content="x")["error"] == k.CUT_WHOLE and (k.workspace_root / "a.md").read_text() == now


def test_a_guess_is_not_answered(k: StudioKernel, box: CodingToolbox) -> None:
    """An agent that writes a guess elsewhere learns the same from a right and a wrong one: the edit is done."""
    cut(k)
    a = box.edit_file(path="b.md", old_text="# other", new_text="# " + SECRET)
    b = box.edit_file(path="b.md", old_text="# " + SECRET, new_text="# PASSWORD = hunter9-very-long")
    assert a["ok"] and b["ok"]


def test_random_edits_by_an_agent_never_touch_the_cut(k: StudioKernel, box: CodingToolbox) -> None:
    rnd, done, refused = random.Random(4), 0, 0
    cut(k)
    cut(k, "The ash number 30 grows")
    for _ in range(150):
        seen = k.text_for_model("a.md")[0]
        i = rnd.randrange(len(seen) - 30)
        old = seen[i : i + rnd.randint(3, 60)]
        res = box.edit_file(path="a.md", old_text=old, new_text=rnd.choice(["", "new words", old + "!", "a\nb\n", old.upper()]))
        whole = (k.workspace_root / "a.md").read_text()
        assert SECRET in whole and "The ash number 30 grows" in whole and k.text_for_model("a.md")[0].count("EXCISED") == 2
        done += res["ok"]
        refused += str(res.get("error")).startswith(k.CUT_NEAR)
        if len(whole) < 1200:
            k.write_file("a.md", whole + REST[:1500], actor="human")
            if k.cut_waiting or brick(k).get("content", "").count("EXCISED") != 2:  # what was added has the same line once more
                break
    assert done > 15 and refused > 5


# --- Sending ----------------------------------------------------------------------------------------


def cut_now(k: StudioKernel) -> None:
    at = FILE.index(SECRET)
    assert k.cut_from_editor("a.md", at, at + len(SECRET), SECRET)["ok"]


def test_nothing_leaves_after_a_cut_while_it_was_put_together(k: StudioKernel) -> None:
    since = k.texts_so_far()
    assert list(k.send_to_model(k.adapter, k.model_view(), [], since=since, messages=[{"role": "user", "content": "x"}]))
    n = len(k.adapter.asked)
    cut_now(k)
    with pytest.raises(RuntimeError, match="Nothing was sent"):
        list(k.send_to_model(k.adapter, k.model_view(), [], since=since, messages=[{"role": "user", "content": FILE}]))
    k.forget_brick(brick(k, "b.md")["id"])
    assert len(k.adapter.asked) == n and k.texts_so_far() != since


@pytest.mark.parametrize("way", ["scout", "helper", "swarm", "coding run", "compare"])
def test_a_cut_while_a_request_is_put_together(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, way: str) -> None:
    """The cut comes in the last moment before the request leaves."""
    real_send, cut_done = StudioKernel.send_to_model, []

    def late(self, *a, **kw):
        if not cut_done:
            cut_done.append(1)
            cut_now(self)
        return real_send(self, *a, **kw)

    monkeypatch.setattr(StudioKernel, "send_to_model", late)
    if way == "scout":
        k.evict_brick(brick(k)["id"])
        k.run_blindspot_scout(task="hunter2 houses river", scout_paths=["a.md"])
    elif way == "helper":
        k.run_transient_subagent(task="look", paths=["a.md"])
    elif way == "swarm":
        k.run_swarm_fanout("What is in a.md?", [{"id": "one", "label": "One", "brick_ids": [brick(k)["id"]]}])
    elif way == "coding run":
        try:
            list(k.run_coding_agent_turn("look at a.md", max_rounds=1, context_mode="kv_os"))
        except RuntimeError as e:
            assert "Nothing was sent" in str(e)
    else:
        list(k.arena.stream_turn("look", mount_files=["a.md"]))
    assert cut_done and not any("hunter2" in a for a in k.adapter.asked)


def test_every_request_leaves_through_the_one_function() -> None:
    """Other places that call a model send no file of the workspace; each has its reason here."""
    known = {
        "kernel.py:send_to_model",
        "agent_gateway.py", "tutorial_runtime.py",  # texts of their own: what another program sends, and the lessons
        "first_place.py",  # only what the person has typed, never a file
        "adapters.py", "llama_adapter.py",  # the adapters themselves
    }
    root, new = Path(kvlink.studio.__file__).parent, []
    for p in sorted(root.rglob("*.py")):
        for f in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for c in ast.walk(f):
                    if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "stream_completion" and not {p.name, f"{p.name}:{f.name}"} & known:
                        new.append(f"{p.name}:{f.name}")
    assert not new, f"use kernel.send_to_model: {sorted(set(new))}"


def test_the_notice_names_what_is_still_open(k: StudioKernel) -> None:
    res = cut(k)
    assert len(res["notice"]) <= 100
    notice = res["more"]
    assert "search" not in notice and "Commands that a coding run" in notice and "MCP server" in notice
