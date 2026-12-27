"""An answer goes on when its page has gone, every page can read and stop it, and the question is kept from the moment it is sent.

A small server on this computer speaks as the model. No network, no key, no GPU.
"""
from __future__ import annotations

import http.client
import json
import subprocess
import sys
import time

import pytest

from kvlink.studio import going_on
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.kernel import StudioKernel
from test_stop_answer import HOLD, Model, Question, Studio, in_words, model, studio, studios, until  # noqa: F401


def get(s: Studio, path: str):
    c = http.client.HTTPConnection(s.address, timeout=30)
    c.request("GET", path, headers=s.headers)
    return c.getresponse()


def state(s: Studio) -> dict:
    return json.loads(get(s, "/api/studio/state").read())


def close(q: Question) -> None:
    """The page is loaded again, or its tab is closed."""
    q.reply.fp.raw._sock.shutdown(2)


class Reader(Question):
    """Another page that reads a running answer."""

    def __init__(self, s: Studio, answer: str) -> None:
        import threading

        self.events, self.id, self.reply = [], answer, get(s, f"/api/studio/answers/follow?id={answer}")
        assert self.reply.status == 200
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()


def words(n: int) -> list:
    return [("text", f"w{i} ") for i in range(n)]


@pytest.mark.parametrize("before", [[("think", "hm ")], [("text", "One. ")]], ids=["thinking", "writing"])
def test_the_page_goes_and_the_answer_ends_whole(studio: Studio, model: Model, before: list) -> None:  # noqa: F811
    model.scripts, model.pace = [[*before, *words(30), ("end",)]], 0.02
    q = studio.ask("First?")
    until(lambda: any(n in ("think", "content") for n, _ in q.events))
    close(q)
    until(lambda: "t" in studio.kernel.threads and studio.turns(), 15)
    turn, = studio.turns()
    assert turn["assistant"].endswith("w29 ") and "stopped" not in turn["receipt"] and not model.gone.is_set()
    until(lambda: state(studio)["running"] == [])


def test_a_page_that_comes_later_reads_all_of_it_and_can_stop_it(studio: Studio, model: Model) -> None:  # noqa: F811
    model.scripts = [[("think", "hm "), ("text", "One. "), ("text", "Two."), HOLD]]
    q = studio.ask("First?")
    until(lambda: q.text() == "One. Two.")
    close(q)
    now, = state(studio)["running"]
    assert (now["question"], now["thread_id"], now["id"]) == ("First?", "t", q.id)
    second, third = Reader(studio, now["id"]), Reader(studio, now["id"])
    until(lambda: second.text() == third.text() == "One. Two.")
    assert [n for n, _ in second.events if n in ("think", "content")] == ["think", "content"]  # what is past comes in one piece
    assert studio.stop(second)["ok"]
    assert second.end()["persisted"] and third.end()["persisted"] and studio.turns()[0]["receipt"]["stopped"] == {"files": []}
    assert get(studio, f"/api/studio/answers/follow?id={now['id']}").status == 404


def test_an_agent_reads_no_running_answer(studio: Studio, model: Model) -> None:  # noqa: F811
    model.scripts = [[HOLD]]
    q = studio.ask("Mine?")
    assert model.holding.wait(10)
    own, studio.headers = studio.headers, {k: v for k, v in studio.headers.items() if "Token" not in k}
    assert get(studio, f"/api/studio/answers/follow?id={q.id}").status in (401, 403) and "running" not in state(studio)
    studio.headers = own
    studio.stop(q)


def test_incognito_ends_with_its_page(studio: Studio, model: Model, capfd) -> None:  # noqa: F811
    model.scripts, model.pace = [[*words(200), ("end",)]], 0.02
    q = studio.ask("First?", ephemeral=True)
    until(lambda: q.text())
    assert state(studio)["running"] == []
    close(q)
    assert model.gone.wait(5) and "t" not in studio.kernel.threads
    time.sleep(0.3)
    assert "Traceback" not in capfd.readouterr().err  # its end is no error


def test_a_sleeping_page_does_not_hold_the_answer(studio: Studio, model: Model, monkeypatch) -> None:  # noqa: F811
    """A phone that sleeps keeps its line open and takes nothing."""
    monkeypatch.setattr(going_on, "PAGE_S", 0.3)
    model.scripts = [[("text", "x" * 400_000) for _ in range(30)] + [("end",)]]
    c = http.client.HTTPConnection(studio.address, timeout=30)
    c.request("POST", "/api/studio/chat", json.dumps({"message": "First?", "thread_id": "t", "context_mode": "legacy"}), studio.headers)
    c.getresponse()  # and nothing more is read
    until(lambda: "t" in studio.kernel.threads and studio.turns(), 20)
    assert len(studio.turns()[0]["assistant"]) == 12_000_000
    c.close()


def test_a_question_without_a_model_server_is_kept_once(studio: Studio, model: Model) -> None:  # noqa: F811
    model.http.shutdown()
    model.http.server_close()
    for _ in range(2):
        q = studio.ask("Is anybody there?")
        q.end()
        assert "offline" in dict(q.events)["error"]["error"]
    tid = next(t for t, thr in studio.kernel.threads.items() if thr["turns"])
    turn, = studio.turns(tid)
    assert (turn["user"], turn["assistant"]) == ("Is anybody there?", "") and "offline" in turn["receipt"]["stopped"]["error"]


def test_what_waits_for_a_yes_goes_on_waiting(studio: Studio, model: Model) -> None:  # noqa: F811
    model.scripts = [[("call", "run_command", {"command": "echo hello > made.txt"})], [("text", "Made."), ("end",)]]
    studio.kernel.update_studio_config({"agent_commands": "ask"})
    tid = studio.kernel.active_thread_id
    q = Question(studio, "/api/studio/agent/run", {"message": "Make it.", "thread_id": tid, "context_mode": "legacy", "interactive_approvals": True})
    until(lambda: state(studio)["pendingApprovals"], 20)
    close(q)
    time.sleep(0.3)
    waits, = state(studio)["pendingApprovals"]
    now, = state(studio)["running"]
    assert now["kind"] == "coding_agent" and not (studio.workspace / "made.txt").exists()
    page = Reader(studio, now["id"])
    studio.kernel.pending_approvals[waits["id"]]["status"] = "approved"
    studio.kernel.pending_approvals[waits["id"]]["_event"].set()
    page.end(30)
    assert (studio.workspace / "made.txt").read_text() == "hello\n" and studio.turns(now["thread_id"])[-1]["assistant"] == "Made."


def test_kvdeck_is_closed(studio: Studio, model: Model) -> None:  # noqa: F811
    model.scripts = [[("text", "One."), HOLD]]
    q = studio.ask("First?")
    until(lambda: q.text() == "One.")
    t0 = time.monotonic()
    studio.http.shutdown()
    assert time.monotonic() - t0 < 4 and model.gone.wait(2)
    turn, = studio.turns()
    assert turn["assistant"] == "One." and turn["receipt"]["stopped"] == {"files": [], "ended": True}


def test_kvdeck_is_killed(studio: Studio, model: Model, monkeypatch) -> None:  # noqa: F811
    """The question was on the disk. The next KVDeck takes it in, with what had been written, and only if the first one has really ended."""
    monkeypatch.setattr(going_on, "NOTE_S", 0.0)
    model.scripts = [[("text", "One."), HOLD]]
    q = studio.ask("First?")
    until(lambda: q.text() == "One.")
    note, = studio.kernel.state_dir.glob("running_*/*.json")
    assert note.stat().st_mode & 0o077 == 0
    kept = json.loads(note.read_text())
    assert kept["question"] == "First?" and kept["text"] == "One."

    def again() -> StudioKernel:
        return StudioKernel(workspace_root=studio.workspace, adapter=OpenAIFallbackAdapter(base_url=model.url), state_dir=studio.kernel.state_dir)

    def turns(k: StudioKernel) -> list:
        going_on.Lines(k)
        out = [t for thr in k.threads.values() for t in thr["turns"]]
        k.time_machine.close()
        return out

    live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        kept["by"] = {"pid": live.pid, "started": going_on._started(live.pid)}
        note.write_text(json.dumps(kept))
        assert turns(again()) == [] and note.exists()  # another KVDeck answers it now
    finally:
        live.kill()
        live.wait()
    turn, = turns(again())
    assert (turn["user"], turn["assistant"]) == ("First?", "One.") and turn["receipt"]["stopped"] == {"files": [], "ended": True} and not note.exists()
    studio.stop(q)


def test_a_file_hidden_later_takes_the_broken_answer_along(studio: Studio, model: Model) -> None:  # noqa: F811
    """What was written before it broke off may quote a loaded file. It is left out for models when that file is hidden, as with any other answer."""
    from kvlink.studio import old_answers

    k = studio.kernel
    k.mount_file("words.py")
    tid = k.active_thread_id
    k._rests_on_now.pop(tid, None)
    lines = studio.http.lines
    turn = lines._turn({"question": "What is A?", "kind": "chat", "behind": lines._behind(tid)}, "A is 1.", {"ended": True})
    lines._put(tid, turn, "What is A?")
    turn = k.threads[tid]["turns"][-1]
    assert old_answers.rests_on(k, [turn])[0] == (frozenset({"words.py"}), True)


def test_what_the_model_reads_of_it() -> None:
    from kvlink.studio.stopping import as_told

    def said(text: str, **why) -> str:
        return as_told([{"user": "q", "assistant": text, "receipt": {"stopped": {"files": [], **why}}}])[0]["assistant"]

    assert said("", error="offline") == "[No answer came to this.]" and "The person did not stop it" in said("One.", ended=True)
    assert "The person stopped" in said("One.")


# --- the page ---

PAGE = """
  const kept = {}, seen = [], doc = { hidden: false, title: "KVDeck Studio", addEventListener(_n, f) { doc.look = f; } };
  const store = { getItem: (k) => kept[k] ?? null, setItem: (k, v) => { kept[k] = v; }, removeItem: (k) => { delete kept[k]; } };
  const { createComeBack } = await import("./studio_v2/modules/come_back.js");
  const page = (state) => createComeBack({ state, doc, store, join: (a) => seen.push("join " + a.id), land: () => seen.push("land"), putBack: (q) => seen.push("back " + q) });
  const at = (running = []) => ({ studioState: { activeThreadId: "t", running }, chatStreaming: false, ephemeralMode: false });
"""


def in_the_page(program: str):
    import shutil

    if not shutil.which("node"):
        pytest.skip("node is not installed")
    from test_page_first_round import node

    return node(PAGE + program + "\nconsole.log(JSON.stringify(seen));")


def test_loaded_again_while_it_runs_and_after_it() -> None:
    one = '{ id: "a1", thread_id: "t", question: "Q" }'
    assert in_the_page(f"""
      const first = page(at()); first.asks("Q"); first.named("a1", "Q");
      page(at([{one}])).look({{ changed: true }});                       // it still runs
      const other = page(at([{one}])); other.look(); other.look();        // once, however often the state is read
      page(at([{{ id: "a2", thread_id: "u", question: "Q" }}])).look();   // of another conversation: nothing yet
      page(at()).look({{ changed: true }}); page(at()).look({{ changed: true }}); // it has ended: once at the answer
    """) == ["join a1", "join a1", "land"]


def test_a_question_that_never_arrived_is_in_the_box_again() -> None:
    assert in_the_page("""
      page(at()).asks("Q"); page(at()).look({ changed: true }); page(at()).look({ changed: true });
      const private_ = { ...at(), ephemeralMode: true }; page(private_).asks("Secret"); page(private_).named("a", "Secret"); seen.push(Object.keys(kept).length);
    """) == ["back Q", 0]


def test_the_line_was_cut_and_the_answer_goes_on() -> None:
    assert in_the_page("""
      const state = at([{ id: "a1", thread_id: "t", question: "Q" }]), p = page(state);
      p.named("a1", "Q"); state.chatStreaming = true; p.look(); state.chatStreaming = false; p.look(); p.cut("a1");
      state.ephemeralMode = true; p.look(); state.ephemeralMode = false; p.look();
    """) == ["join a1"]


def test_the_tab_says_that_the_answer_is_ready() -> None:
    assert in_the_page("""
      const p = page(at()); p.named("a1", "Q"); doc.hidden = true; p.ended(false); seen.push(doc.title);
      p.ended(); p.ended(); seen.push(doc.title); doc.hidden = false; doc.look(); seen.push(doc.title); doc.look();
    """) == ["KVDeck Studio", "● Answer ready · KVDeck Studio", "land", "KVDeck Studio"]


def test_a_line_that_is_cut_is_no_whole_answer() -> None:
    assert in_the_page("""
      globalThis.document = { cookie: "" }; globalThis.window = globalThis; globalThis.location = { origin: "http://x", search: "", href: "http://x/" };
      const { api } = await import("./studio_v2/modules/api_client.js");
      const send = (text) => ({ body: new Response(text).body });
      const got = []; const handlers = { onEvent: (n) => got.push(n) };
      await api.readAnswer(send('event: content\\ndata: {"delta":"a"}\\n\\nevent: done\\ndata: {"ok":true}\\n\\n'), handlers, false);
      await api.readAnswer(send('event: content\\ndata: {"delta":"a"}\\n\\n'), handlers, false).catch((e) => seen.push(e.name));
      seen.push(...got);
    """) == ["TypeError", "content", "done", "content"]


def test_what_was_taken_in_is_there_after_the_next_start_too(studio: Studio, model: Model) -> None:  # noqa: F811
    """The note is gone after the first one, so the answer has to stand with the others."""
    lines = studio.http.lines
    tid = studio.kernel.create_thread(title="A talk", select=False)["id"]
    folder = lines._folder
    folder.mkdir(parents=True, exist_ok=True)
    ended = subprocess.Popen([sys.executable, "-c", ""])
    ended.wait()
    events = [{"tool": "edit_file", "ok": True, "arguments": {"path": "words.py"}, "mutated_paths": ["words.py"]}, {"tool": "run_command", "ok": True, "arguments": {"command": "make\nmake test"}}]
    (folder / "ans_x.json").write_text(json.dumps({"id": "ans_x", "thread_id": tid, "question": "First?", "kind": "coding_agent", "since": 1.7e9, "text": "One.", "behind": ["words.py"],
                                                   "done": {"run": "run_x", "tool_events": events}, "at": {"tool": "run_command", "command": "sleep 9"}, "by": {"pid": ended.pid, "started": "1"}}))
    for _ in range(3):
        k = StudioKernel(workspace_root=studio.workspace, adapter=OpenAIFallbackAdapter(base_url=model.url), state_dir=studio.kernel.state_dir)
        going_on.Lines(k)
        turn, = k.threads[tid]["turns"]
        k.time_machine.close()
        assert (turn["user"], turn["assistant"], turn["receipt"]["run"], len(turn["receipt"]["tool_events"])) == ("First?", "One.", "run_x", 2)
        assert turn["receipt"]["stopped"]["done"].startswith("Until then it had changed words.py and run 1 command: `make ...`. Next came `sleep 9`. Whether it ran")
    assert not list(folder.glob("*.json"))


def test_the_note_of_a_running_answer_says_what_was_done(studio: Studio, model: Model) -> None:  # noqa: F811
    model.scripts = [[("text", "First."), ("call", "write_file", {"path": "new.py", "content": "N = 1\n"})], [("text", "Second."), HOLD]]
    q = Question(studio, "/api/studio/agent/run", {"message": "Make it.", "thread_id": studio.kernel.active_thread_id, "context_mode": "legacy", "interactive_approvals": True})
    until(lambda: (studio.workspace / "new.py").exists() and model.holding.is_set(), 20)
    note, = studio.http.lines._folder.glob("*.json")
    until(lambda: json.loads(note.read_text())["done"].get("tool_events"), 10)
    said = json.loads(note.read_text())
    event, = said["done"]["tool_events"]
    assert event["mutated_paths"] == ["new.py"] and "raw_text" not in event and said["done"]["run"].startswith("run_") and said["text"] == "First."
    until(lambda: "Second" in studio.http.lines._running[q.id].text(), 10)  # the model has sent it, KVDeck still has to read it
    assert studio.http.lines._running[q.id].text() == "First.\n\nSecond."
    studio.stop(q)


def test_a_question_that_nobody_answered_is_there_after_a_restart(studio: Studio, model: Model) -> None:  # noqa: F811
    model.http.shutdown()
    model.http.server_close()
    for _ in range(2):
        studio.ask("Is anybody there?").end()
    k = StudioKernel(workspace_root=studio.workspace, adapter=OpenAIFallbackAdapter(base_url=model.url), state_dir=studio.kernel.state_dir)
    assert [t["user"] for thr in k.threads.values() for t in thr["turns"]] == ["Is anybody there?"]
    k.time_machine.close()


def test_the_page_sees_what_the_window_has_held_meanwhile(studio: Studio, model: Model) -> None:  # noqa: F811
    k = StudioKernel(workspace_root=studio.workspace, adapter=OpenAIFallbackAdapter(base_url=model.url), state_dir=studio.kernel.state_dir)
    model.scripts = [[("text", "One."), ("end",)]]
    tid = k.create_thread(title="From the window", select=False)["id"]
    for _ in k.run_coding_agent_turn("First?", thread_id=tid):
        pass
    there = {t["id"]: t for t in state(studio)["threads"]}
    assert there[tid]["turns"][0]["user"] == "First?" and state(studio)["activeThreadId"] != tid
    k.close()
