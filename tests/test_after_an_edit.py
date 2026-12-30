"""A question right after an edit, before the files behind the edited one are compiled again: the due files as text, and the note in
front of the edited file. One setting, `after_edit`: "text" when nobody has chosen, "note", "off".

CPU only. The real kernel and the real adapter speak over HTTP to a pretended server that keeps, for every page, its tokens and
the text it was read behind, so a test can ask what the model had in front of it. Every test runs with `READ_FRONTS` off and on.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio import after_edit
from kvlink.studio import agent_policy as ap
from kvlink.studio import brick_fronts as bf
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.config_registry import CONFIG_FIELDS
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from test_brick_fronts import PageServer, deny

NAMES = ["ash", "birch", "cedar", "elm"]
OLD, NEW = "from store import read_all", "from store.fast import read_all"


def text_of(name: str, line: str = OLD, more: str = "") -> str:
    """Files that are not alike but share one line, some way down."""
    head = "".join(f"{name} opens with sentence {i} of its own.\n" for i in range(24))
    return f"{head}{line}\n" + "".join(f"Then {name} goes on, part {i}.\n" for i in range(60)) + more


class Server(PageServer):
    """Extract, mount and chat as Flare does them: a page is (its tokens, all tokens read before it)."""

    knows = False  # `test_store_behind.Engine` can store files behind stored pieces

    def __init__(self) -> None:
        super().__init__()
        self.bricks: dict[str, list[tuple[tuple[str, ...], tuple[str, ...]]]] = {}
        self.said: list[str] = []  # the text behind the bricks, per question
        self.prompts: list[tuple[tuple[str, ...], str]] = []
        self.tail_read: list[int] = []  # tokens of it that the server did not have
        self.meanwhile: list[Any] = []  # done once while a brick is compiled
        self.read: list[tuple[str, int]] = []  # brick, tokens of its body
        self.asked_over: list[tuple[str, list]] = []  # how the bricks were named, and the pages the answer stood on
        self.calls: list[str] = []
        self.no: set[str] = set()  # routes that fail

    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        self.calls.append(path)
        if path in self.no:
            return 500, {"error": "broken"}
        if path == "/v1/kv/extract":
            if self.meanwhile:
                self.meanwhile.pop()()
            chat = self.ids(f"<system>\n{body['chat_prefix_system']}\n<user>\n")
            front = body["primer_tokens"] if "primer_tokens" in body else self.ids(body.get("primer_text") or "")
            own = body["body_tokens"] if "body_tokens" in body else self.ids(body["body_text"])
            front, own = (chat + front, own) if front else ([], chat + own)
            assert len(front) % 64 == 0 and len(own) % 64 == 0, "not on whole pages"
            self.held[body["brick_id"]] = ("", "")
            self.bricks[body["brick_id"]] = [(tuple(own[i : i + 64]), (*front, *own[:i])) for i in range(0, len(own), 64)]
            self.read.append((body["brick_id"], len(own)))
            return 200, {"n_tokens": len(own), "n_pages": len(own) // 64, "orig_pos_offset": len(front), "extract_ms": 1.0}
        if path == "/v1/kv/evict":
            for h in body.get("brick_ids") or []:
                self.held.pop(h, None)
                self.bricks.pop(h, None)
            return 200, {"evicted": 1}
        if path == "/v1/kv/mount":
            pages = [p for b in body["brick_ids"] for p in self.bricks[b]]
            return 200, {"checkpoint_id": "view", "total_tokens": 64 * len(pages), "n_pages": len(pages)}
        return super().post(path, body)

    def held_now(self) -> tuple[int, dict]:
        """The answer of /v1/kv/bricks."""
        return 200, {"bricks": [{"brick_id": h, "tier": "vram", "n_tokens": 64 * len(p), "n_pages": len(p)} for h, p in list(self.bricks.items())]}

    def chat(self, body: dict) -> tuple[int, int]:
        """(tokens of the prompt, of these from the cache): a prompt is read again from the first place where it differs from an earlier one."""
        ids, said = tuple(body.get("kvlink_brick_ids") or ()), "".join(str(m["content"]) for m in body["messages"])
        self.asked_over.append(("bricks", [p for b in ids for p in self.bricks[b]]))
        self.said.append(said)
        kept = max((len(os.path.commonprefix([said, old])) for i, old in self.prompts if i == ids), default=0)
        self.prompts.append((ids, said))
        n = len(self.ids(said))
        self.tail_read.append(n - min(n, len(self.ids(said[:kept]))))
        return n, n - self.tail_read[-1]


@pytest.fixture(params=["behind text", "behind pieces"])
def server(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[Server]:
    """The second one can store files behind stored pieces. See `as_the_server_can`."""
    from test_store_behind import Engine

    yield from serve(Engine() if request.param == "behind pieces" else Server(), monkeypatch)


def serve(s: Server, monkeypatch: pytest.MonkeyPatch) -> Iterator[Server]:
    monkeypatch.setattr("kvlink.host_memory.room_above_floor", lambda need: True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def answer(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                return self.answer(200, {"data": [{"id": "qwen4", "flare": {"core_parameters": {"steering_scale": 0.0}}}]})
            if self.path == "/v1/kv/bricks":
                return self.answer(*s.held_now())
            return self.answer(404, {})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/v1/chat/completions":
                return self.answer(*s.post(self.path, body))
            total, cached = s.chat(body)
            self.send_response(200)
            self.end_headers()
            for d, end in (({"content": "Done."}, None), ({}, "stop")):
                self.wfile.write(f"data: {json.dumps({'choices': [{'index': 0, 'delta': d, 'finish_reason': end}]})}\n\n".encode())
            usage = {"prompt_tokens": total, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": cached}}
            self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
    s.url = f"http://127.0.0.1:{srv.server_address[1]}"
    yield s
    srv.shutdown()
    srv.server_close()


@pytest.fixture(params=["fronts as today", "read fronts"])
def k(request: pytest.FixtureRequest, tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch) -> Iterator[StudioKernel]:
    monkeypatch.setattr(bf, "READ_FRONTS", request.param == "read fronts")
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1e6)  # the real one has tests of its own
    ws = tmp_path / "ws"
    ws.mkdir()
    for n in NAMES:
        (ws / f"{n}.md").write_text(text_of(n), encoding="utf-8")
    kernel = StudioKernel(ws, adapter=HeliosAdapter(server.url), guardrails=GuardrailsEngine(ws, audit_path=tmp_path / "a.jsonl"), state_dir=tmp_path / "state")
    as_the_server_can(kernel, server)
    for n in NAMES:
        kernel.mount_file(f"{n}.md")
    ask(kernel)  # the first question names the model, and bricks are kept by model
    quiet(kernel)
    server.read.clear()
    yield kernel
    kernel.close()


def as_the_server_can(k: StudioKernel, server: Server) -> StudioKernel:
    """With the setting `store_behind` off for the server that reads text in front, and on, as shipped, for the other."""
    if server.knows:
        assert k.config_store.get(bf.STORE_BEHIND) == "on"
    else:
        k.update_studio_config({bf.STORE_BEHIND: "off"})
    return k


def setting(k: StudioKernel, how: str) -> None:
    k.update_studio_config({"after_edit": how})


def slow(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    """The setting "note" and a server so slow that any text would take too long."""
    setting(k, "note")
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1.0)


def quiet(k: StudioKernel) -> None:
    if asked := getattr(k.adapter, "_behind_asked", None):
        asked.join(20)  # whether the server can store behind pieces: nobody waits for that but a test
    for _ in range(50):
        if k._front_timer is None:
            return
        k._front_timer.cancel()
        k._refresh_when_idle()
    raise AssertionError("never at rest")


def edit(k: StudioKernel, name: str = "ash", line: str = NEW, more: str = "") -> None:
    (k.workspace_root / f"{name}.md").write_text(text_of(name, line, more), encoding="utf-8")


def ask(k: StudioKernel) -> str:
    return "".join(d.get("delta", "") for n, d in events_of(k) if n == "content")


def events_of(k: StudioKernel) -> list:
    events = list(k.stream_chat("Which files hold the old line?", enable_tools=False, context_mode="kv_os", allow_native_bricks=True))
    assert not [e for e in events if e[0] == "error"], events
    return events


def told(events: list) -> dict:
    """What the page shows under the answer."""
    return next(d for n, d in events if n == "done")["turn"]["receipt"].get("after_edit") or {}


def as_text(server: Server) -> list[str]:
    return [n for n in NAMES if f"### FILE: {n}.md" in server.said[-1]]


def as_pieces(server: Server) -> list[str]:
    text = "".join("".join(own) for own, _ in server.asked_over[-1][1])
    return [n for n in NAMES if f"### FILE: {n}.md" in text]


def brick(k: StudioKernel, name: str) -> str:
    return next(b["id"] for b in k.active_bricks if b.get("file") == f"{name}.md")


def front_of(k: StudioKernel, name: str) -> str:
    return "".join(k._fronts.text(p["sha"]) or "" for p in k._fronts.recs[brick(k, name)]["files"])


# --- off -------------------------------------------------------------------------------------------


def test_all_go_when_nobody_has_chosen_and_it_is_quick(k: StudioKernel, server: Server) -> None:
    field = next(f for f in CONFIG_FIELDS if f.key == "after_edit")
    assert field.default == "some" and field.choices == ("text", "some", "note", "off")
    edit(k)
    events = events_of(k)
    assert as_pieces(server) == ["ash"] and as_text(server) == NAMES[1:] and k.adapter.measures
    assert told(events)["steps"][0]["how"] == "text" and "went along as plain text" in told(events)["note"]


def test_switched_off_everything_goes_as_stored(k: StudioKernel, server: Server) -> None:
    setting(k, "off")
    k.update_studio_config({"asked_file": "off"})  # it needs the speed of the server too
    edit(k)
    events = events_of(k)
    assert as_pieces(server) == NAMES and not as_text(server) and not told(events) and not k.adapter.measures
    setting(k, "text")
    ask(k)
    assert k.adapter.measures
    assert front_of(k, "ash") == "" and len(server.read) == 1


# --- due files as text -----------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["text", "note"])
def test_due_files_go_as_text_until_they_are_compiled_again(k: StudioKernel, server: Server, how: str) -> None:
    setting(k, how)
    edit(k)
    events = events_of(k)
    assert as_pieces(server) == ["ash"] and as_text(server) == NAMES[1:] and len(server.read) == 1
    assert OLD not in "".join("".join(own) for own, _ in server.asked_over[-1][1]), "nothing joined remembers the old line of ash"
    note = told(events)["note"]
    assert "ash.md has changed, and 3 loaded files were stored before that. So they went along as plain text" in note
    assert "note:" not in json.dumps(k._fronts.recs), "text and no note"
    quiet(k)
    assert len(server.read) == 4, "each due file is compiled once, as without the setting"
    events = events_of(k)
    assert as_pieces(server) == NAMES and not as_text(server) and not told(events)


def test_only_the_files_behind_the_edited_one(k: StudioKernel, server: Server) -> None:
    setting(k, "text")
    edit(k, "cedar")
    ask(k)
    assert as_text(server) == ["elm"] and as_pieces(server) == NAMES[:3]


def test_a_new_line_alone_makes_nothing_due(k: StudioKernel, server: Server) -> None:
    setting(k, "text")
    edit(k, line=OLD, more="One more line of the ash.\n")
    ask(k)
    assert not as_text(server)


def test_too_slow_with_text_alone_goes_as_stored_and_says_so(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    slow(k, monkeypatch)
    setting(k, "text")
    edit(k)
    note = told(events_of(k))["note"]
    assert as_pieces(server) == NAMES and front_of(k, "ash") == "" and "may mix up old and new lines" in note


def test_the_limit_is_seconds_at_the_speed_of_this_server(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    setting(k, "text")
    due = sum(int(b["tokens"]) for b in k.active_bricks if b.get("file") in [f"{n}.md" for n in NAMES[1:]])
    speed = {"now": due / 1.05}
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: speed["now"])
    edit(k)
    ask(k)
    assert not as_text(server)
    speed["now"] = due * 5
    ask(k)
    assert not as_text(server), "reckoned once: no file goes back and forth because the speed was measured a little differently"
    edit(k, line="from store.new import read_all")
    ask(k)
    assert not as_text(server), "the same files behind the same edit are still the same"
    quiet(k)
    edit(k, line="from store.last import read_all")
    ask(k)
    assert as_text(server) == NAMES[1:]


def test_an_answer_that_waited_for_others_says_nothing_about_the_speed(server: Server) -> None:
    ad = HeliosAdapter(server.url)
    ask_it = lambda q: list(ad.stream_completion("qwen4", [{"role": "user", "content": q * 50}]))  # noqa: E731
    with ad._running("another"):
        ask_it("one ")
        assert not ad._read_speeds
        first = ad.stream_completion("qwen4", [{"role": "user", "content": "two " * 50}])
    list(first)
    assert len(ad._read_speeds) == 1, "it was sent when the other one had ended"
    ask_it("three ")
    assert len(ad._read_speeds) == 2 and not ad._beside_others


def test_an_unknown_speed_sends_no_text(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    setting(k, "text")
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 0.0)
    edit(k)
    ask(k)
    assert not as_text(server)


def test_no_text_on_a_full_card(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    setting(k, "text")
    real = k._get_engine_metrics
    monkeypatch.setattr(k, "_get_engine_metrics", lambda: {**real(), "flare_free_kv_pages": 100, "flare_kv_page_tokens": 64})
    edit(k)
    ask(k)
    assert not as_text(server)


@pytest.mark.parametrize("what", ["hidden", "forgotten", "taken out"])
@pytest.mark.parametrize("when", ["before the question", "while the edited file is stored"])
def test_a_file_that_goes_between_edit_and_question_does_not_go_along(k: StudioKernel, server: Server, what: str, when: str) -> None:
    setting(k, "text")
    edit(k)
    do = {"hidden": lambda: deny(k, "cedar"), "forgotten": lambda: k.forget_brick(brick(k, "cedar")), "taken out": lambda: k.evict_brick(brick(k, "cedar"))}[what]
    if when.startswith("before"):
        do()
    else:
        side = threading.Thread(target=do)  # as another window does it: what waits for the question waits there
        server.meanwhile.append(lambda: (side.start(), side.join(0.5)))
    ask(k)
    if not when.startswith("before"):
        side.join(30)
        assert not server.meanwhile and not side.is_alive()
    assert "cedar.md" not in "".join(as_text(server)) and "cedar" not in as_pieces(server) + as_text(server)
    if what != "taken out":
        assert "cedar goes on" not in server.said[-1]


def test_hidden_after_the_text_was_put_together(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    setting(k, "text")
    edit(k)
    real, done = k.compose_chat_context, []

    def compose(*a: Any, **kw: Any) -> dict:
        out = real(*a, **kw)
        if not done:
            assert "cedar goes on" in out["user_tail"]
            done.append(deny(k, "cedar"))
        return out

    monkeypatch.setattr(k, "compose_chat_context", compose)
    ask(k)
    assert done and all("cedar goes on" not in said for said in server.said[-1:]) and "cedar" not in as_text(server)


def test_several_edits_in_a_row(k: StudioKernel, server: Server) -> None:
    setting(k, "text")
    edit(k)
    edit(k, "birch")
    ask(k)
    assert as_text(server) == ["birch", "cedar", "elm"] and as_pieces(server) == ["ash"]
    assert "from store.fast" in server.said[-1].split("### FILE: birch.md")[1].split("### FILE:")[0], "the present text"
    edit(k, line="from store.third import read_all")
    ask(k)
    # behind pieces: birch, which was edited itself, is not sent a second time. It is stored before its turn
    early = ["birch"] if server.knows and bf.READ_FRONTS else []
    assert as_text(server) == [n for n in ("birch", "cedar", "elm") if n not in early] and as_pieces(server) == ["ash", *early]
    quiet(k)
    ask(k)
    assert not as_text(server) and as_pieces(server) == NAMES


@pytest.mark.parametrize("how", ["text", "note"])
def test_undo_ends_it_at_once(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    if how == "note":
        slow(k, monkeypatch)
    setting(k, how)
    edit(k)
    ask(k)
    assert as_text(server) == (NAMES[1:] if how == "text" else [])
    edit(k, line=OLD)
    events = events_of(k)
    assert not as_text(server) and as_pieces(server) == NAMES and not told(events)
    quiet(k)
    assert "note:" not in json.dumps([k._fronts.recs, k._fronts.older])


def test_the_next_question_does_not_read_the_text_again(k: StudioKernel, server: Server) -> None:
    setting(k, "text")
    edit(k)
    ask(k)
    first = server.tail_read[-1]
    ask(k)
    assert as_text(server) == NAMES[1:] and server.tail_read[-1] < first / 5, server.tail_read


def test_conversations_side_by_side(k: StudioKernel, server: Server) -> None:
    setting(k, "text")
    edit(k)
    tids = [k.new_thread(f"t{i}")["id"] if hasattr(k, "new_thread") else f"t{i}" for i in range(4)]
    before, out = len(server.said), []
    ts = [threading.Thread(target=lambda t=t: out.append(list(k.stream_chat("Which?", thread_id=t, enable_tools=False, context_mode="kv_os", allow_native_bricks=True)))) for t in tids]
    [t.start() for t in ts], [t.join(60) for t in ts]
    assert len(out) == 4 and not [e for events in out for e in events if e[0] == "error"]
    for said, (_, pages) in zip(server.said[before:], server.asked_over[-4:]):
        assert all(f"### FILE: {n}.md" in said for n in NAMES[1:]) and OLD not in "".join("".join(own) for own, _ in pages)
    assert all(told(events)["steps"][0]["how"] == "text" for events in out) and len(server.read) == 1


def test_an_agent_that_edits_in_every_step_pays_the_limit_once(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    """20 steps of one answer, an edit before each. The text of due files is paid until a second is spent, then they go as stored."""
    setting(k, "text")
    due = sum(int(b["tokens"]) for b in k.active_bricks if b.get("file") in [f"{n}.md" for n in NAMES[1:]])
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: due / 0.3)
    asker, sent = after_edit.Asker(), []
    for step in range(20):
        edit(k, line=f"from store.v{step} import read_all")
        k.read_changed_files()
        sent.append(bool(k.sync_kv(for_question=True, skip_mount=True, asker=asker).get("as_text_ids")))
    assert sent == [True] * 3 + [False] * 17 and asker.spent == pytest.approx(0.9)


def test_steps_without_an_edit_pay_nothing_more(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    setting(k, "text")
    due = sum(int(b["tokens"]) for b in k.active_bricks if b.get("file") in [f"{n}.md" for n in NAMES[1:]])
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: due / 0.6)
    edit(k)
    k.read_changed_files()
    asker = after_edit.Asker()
    assert all(k.sync_kv(for_question=True, skip_mount=True, asker=asker).get("as_text_ids") for _ in range(20)) and asker.spent == pytest.approx(0.6)


def run_of(k: StudioKernel, steps: int, room: int = 10**9) -> tuple[Any, list]:
    """The requests of a run of the coding agent: after the first one its steps stand behind the opening message."""
    policy = ap.KVOSPolicy(k, [], n_ctx=1_000_000, output_floor=65_536)
    policy._freeze_h_bus_mid_turn, policy._text_room = True, lambda joined=0: room
    policy.start_request("work")
    out = []
    for step in range(steps):
        out.append(policy.compose())
        policy.session_tail += [{"role": "assistant", "content": f"step {step}"}, {"role": "user", "content": "went well"}]
    return policy, out


def test_a_run_of_20_steps_reads_the_text_once(k: StudioKernel, server: Server) -> None:
    setting(k, "text")
    run_of(k, 1)  # its own copies are there before the edit
    edit(k)
    k.read_changed_files()
    policy, sent = run_of(k, 20)
    opening = sent[0].messages[1]["content"]
    assert all(f"{n} goes on" in opening for n in NAMES[1:]) and "ash goes on" not in opening
    assert {r.messages[1]["content"] for r in sent} == {opening} and {tuple(r.brick_ids) for r in sent} == {tuple(sent[0].brick_ids)}, "the same beginning in every step"
    assert all("birch goes on" not in str(r.messages[2:]) for r in sent) and len(policy.after_edit_told) == 1


def test_an_edit_during_a_run_leaves_its_opening_message_alone(k: StudioKernel, server: Server) -> None:
    """Somebody else edits: the files behind it are due now, but the message says that they are joined, and it stays."""
    setting(k, "text")
    policy, sent = run_of(k, 2)
    edit(k)
    k.read_changed_files()
    policy.session_tail += [{"role": "assistant", "content": "more"}, {"role": "user", "content": "yes"}]
    after = policy.compose()
    assert after.messages[1] == sent[0].messages[1] and len(after.brick_ids) == len(sent[0].brick_ids)
    policy._opening_user_text = None  # as at a checkpoint: the message is written anew
    assert "birch goes on" in policy.compose().messages[1]["content"]


def test_no_text_for_an_agent_without_room_for_all_of_it(k: StudioKernel, server: Server) -> None:
    setting(k, "text")
    edit(k)
    k.read_changed_files()
    _, sent = run_of(k, 1, room=5_000)
    assert len(sent[0].brick_ids) == 1 + len(NAMES) and "goes on" not in sent[0].messages[1]["content"]


# --- how fast the server reads ---------------------------------------------------------------------


def test_the_speed_comes_from_answers_and_from_the_servers_own_count(monkeypatch: pytest.MonkeyPatch) -> None:
    ad = HeliosAdapter("http://127.0.0.1:9")
    assert ad.reading_speed() == 0.0 and not ad.measures
    ad.measures = True
    clock, count = [100.0], [5_000.0]
    monkeypatch.setattr("kvlink.studio.adapters.time.perf_counter", lambda: clock[0])
    monkeypatch.setattr(ad, "metrics", lambda: {"flare_prefill_tokens_total": count[0]})

    def post(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        clock[0] += 0.5
        count[0] += read[0]
        return 200, {"n_tokens": 4096, "n_pages": 64}

    monkeypatch.setattr(ad, "_post", post)
    read = [10_000.0]
    ad.extract_brick("a", "x" * 1_900, "s", model_id="m")
    assert ad.reading_speed() == 0.0, "too short to say anything"
    ad.extract_brick("b", "x" * 9_000, "s", model_id="m")
    assert ad.reading_speed() == 20_000.0, "what the server has read, not the size of the file"
    read[0] = 0.0
    ad._measured_at = -math.inf
    ad.extract_brick("c", "x" * 9_001, "s", model_id="m")
    assert ad.reading_speed() == 20_000.0, "all of it was in the cache: that says nothing"
    for _ in range(16):
        ad._note_reading(1_000, 0.5)
    assert ad.reading_speed() == 2_000.0, "a server that is busy now"


def test_a_project_of_short_files_has_a_speed_too(monkeypatch: pytest.MonkeyPatch) -> None:
    ad = HeliosAdapter("http://127.0.0.1:9")
    ad.measures = True
    clock, count, looked, now = [100.0], [0.0], [0], [1_000.0]
    monkeypatch.setattr("kvlink.studio.adapters.time.perf_counter", lambda: clock[0])
    monkeypatch.setattr("kvlink.studio.adapters.time.monotonic", lambda: now[0])

    def metrics() -> dict:
        looked[0] += 1
        return {"flare_prefill_tokens_total": count[0]}

    def post(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        tokens = len(body["body_text"]) / 4
        clock[0] += 0.05 + tokens / 40_000  # what every request takes, and the reading
        count[0] += tokens
        return 200, {"n_tokens": int(tokens), "n_pages": 1}

    monkeypatch.setattr(ad, "metrics", metrics)
    monkeypatch.setattr(ad, "_post", post)
    for i, n in enumerate((3_000, 2_500, 5_000, 4_000)):  # loaded one after the other
        ad.extract_brick(f"b{i}", "x" * n, "s", model_id="m")
    assert looked[0] == 4, "asked twice for the first and for the one that was longer"
    assert ad.reading_speed() == pytest.approx(1_250 / (0.05 + 1_250 / 40_000))
    ad.extract_brick("d", "x" * 2_300, "s", model_id="m")
    assert looked[0] == 4, "not for a shorter one"
    now[0] += 61
    ad.extract_brick("later", "x" * 2_400, "s", model_id="m")
    assert looked[0] == 6, "after a minute a shorter one is good enough"


def test_a_project_that_is_opened_again_does_not_look_slow(monkeypatch: pytest.MonkeyPatch) -> None:
    """The server has nearly all of the first and longest file and reads a few tokens of it: 60 a second, seen on a real one."""
    ad = HeliosAdapter("http://127.0.0.1:9")
    ad.measures = True
    clock, count, new = [100.0], [0.0], [1.0]
    monkeypatch.setattr("kvlink.studio.adapters.time.perf_counter", lambda: clock[0])
    monkeypatch.setattr(ad, "metrics", lambda: {"flare_prefill_tokens_total": count[0]})

    def post(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        clock[0] += 0.02 + new[0] / 40_000
        count[0] += new[0]
        return 200, {"n_tokens": 2048, "n_pages": 32}

    monkeypatch.setattr(ad, "_post", post)
    ad.extract_brick("a", "x" * 7_900, "s", model_id="m")
    assert ad.reading_speed() == 0.0, "that says nothing"
    new[0] = 1_000.0
    ad.extract_brick("b", "x" * 4_000, "s", model_id="m")
    assert ad.reading_speed() == pytest.approx(1_000 / 0.045), "the next one is asked, though it is shorter"


def test_an_answer_counts_without_what_was_in_the_cache(k: StudioKernel, server: Server) -> None:
    k.adapter._read_speeds.clear()
    noted: list[tuple[float, float]] = []
    k.adapter._note_reading = lambda tokens, seconds: noted.append((tokens, seconds))
    ask(k)
    assert noted and noted[-1][0] == server.tail_read[-1] and 0 < noted[-1][1] < 60


# --- both together ---------------------------------------------------------------------------------


def test_text_first_and_a_note_when_it_grows_too_long(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    setting(k, "note")
    size = {n: next(int(b["tokens"]) for b in k.active_bricks if b.get("file") == f"{n}.md") for n in NAMES}
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1.5 * size["elm"])
    edit(k, "cedar")
    ask(k)
    assert as_text(server) == ["elm"] and "note:" not in json.dumps(k._fronts.recs)
    edit(k)
    events = events_of(k)
    assert not as_text(server) and "birch.md" in front_of(k, "ash"), "three files would take two seconds"
    assert "say which other files still have the old lines" in told(events)["note"]


def test_switched_off_with_a_note_there_the_note_still_goes(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    slow(k, monkeypatch)
    edit(k)
    ask(k)
    setting(k, "off")
    edit(k, "cedar")
    ask(k)
    assert "cedar.md" not in front_of(k, "ash"), "it would say something untrue"
    quiet(k)
    assert "note:" not in json.dumps([k._fronts.recs, k._fronts.older])


def test_a_new_file_never_stands_behind_a_note(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    slow(k, monkeypatch)
    edit(k)
    ask(k)
    (k.workspace_root / "yew.md").write_text(text_of("yew", "nothing shared"))
    k.mount_file("yew.md")
    ask(k)
    assert "note:" not in json.dumps(k._fronts.recs[brick(k, "yew")])


@pytest.mark.parametrize("info, said", [
    ({"how": "text", "files": 1, "changed": ["a.py"], "tokens": 1234, "seconds": 0.1}, "a.py has changed, and 1 loaded file was stored before that. So it went along as plain text this time, about 1,234 tokens. KVDeck stores it again when nothing else happens."),
    ({"how": "note", "files": 200, "changed": ["a.py", "b.py", "c.py", "d.py"], "tokens": 1, "seconds": 21.4}, "a.py, b.py, c.py and 1 more have changed, and 200 loaded files were stored before that. As plain text they would have taken about 21 seconds. So a few lines"),
    ({"how": "some", "files": 9, "as_text": 3, "changed": ["a.py"], "tokens": 2345, "seconds": 4.06}, "a.py has changed, and 9 loaded files were stored before that. As plain text they would have taken about 4.1 seconds. So only the 3 of them that still have a removed line went along as plain text this time, about 2,345 tokens, and the others as stored. About those the answer may mix up old and new lines. KVDeck stores them again"),
    ({"how": "some", "files": 2, "as_text": 1, "changed": ["a.py"], "tokens": 10, "seconds": None}, "a.py has changed, and 2 loaded files were stored before that. So only the one of them that still has a removed line went along"),
    ({"how": "stored", "files": 2, "changed": ["a.py"], "tokens": 1, "seconds": None}, "a.py has changed, and 2 loaded files were stored before that. So they went along as stored, and the answer may mix up"),
])
def test_the_words(info: dict, said: str) -> None:
    assert after_edit.words(info).startswith(said)


# --- the note --------------------------------------------------------------------------------------


def test_the_edited_file_reads_who_still_has_the_old_line(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    slow(k, monkeypatch)
    edit(k)
    ask(k)
    note = front_of(k, "ash")
    assert [line for line in note.split("\n") if line and not line.startswith("# x")] == [w for n in NAMES[1:] for w in (f"### FILE: {n}.md", OLD)]
    assert len(server.read) == 1, "no brick more is compiled"
    ask(k)
    assert len(server.read) == 1, "and none for the next question"


def test_the_note_goes_when_the_others_are_compiled_again(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    edit(k)
    ask(k)
    quiet(k)
    want = {n: front_of(k, n) for n in NAMES}
    slow(k, monkeypatch)
    edit(k, line=OLD)
    ask(k)
    quiet(k)
    edit(k)
    ask(k)
    assert "note:" in json.dumps(k._fronts.recs[brick(k, "ash")])
    server.read.clear()
    quiet(k)
    if server.knows and bf.READ_FRONTS:  # while ash had its note nothing was stored behind its piece, so now it comes after most of them
        behind = {n: {p["id"] for p in k._fronts.recs[brick(k, n)]["files"]} for n in NAMES}
        assert all((brick(k, a) in behind[b]) != (brick(k, b) in behind[a]) for a in NAMES for b in NAMES if a < b), "of every two one has read the other"
        assert not k._front_waiting
    else:
        assert {n: front_of(k, n) for n in NAMES} == want, "after the quiet time everything stands as without the note"
    assert "note:" not in json.dumps([k._fronts.recs, k._fronts.older, k._fronts.threads])
    assert len(server.read) == len(NAMES), "each other file once, and the edited one last"
    assert "ash" in server.read[-1][0] or brick(k, "ash") in server.read[-1][0]


def test_no_note_when_a_file_in_front_has_the_line(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    slow(k, monkeypatch)
    edit(k, "cedar")
    ask(k)
    assert "note:" not in json.dumps(k._fronts.recs[brick(k, "cedar")])


def test_no_note_when_nobody_has_the_line_or_lines_only_come(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    slow(k, monkeypatch)
    edit(k, line=OLD, more="One more line of the ash.\n")
    ask(k)
    assert front_of(k, "ash") == ""
    edit(k, line=OLD)  # that line goes, and no other file has it
    ask(k)
    assert front_of(k, "ash") == ""


def test_a_note_is_never_longer_than_the_file(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    slow(k, monkeypatch)
    many = "".join(f"shared setting number {i} of all of them\n" for i in range(400))
    for n in NAMES:
        edit(k, n, OLD, many)
    ask(k)
    quiet(k)
    edit(k)  # loses 401 lines that three others have
    ask(k)
    note, own = front_of(k, "ash"), text_of("ash", NEW)
    assert len(note) <= len(own) + 200, (len(note), len(own))


def test_a_hidden_file_is_not_quoted(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    slow(k, monkeypatch)
    edit(k)
    ask(k)
    assert "cedar.md" in front_of(k, "ash")
    deny(k, "cedar")
    ask(k)
    asked = "".join(t for _, before in server.asked_over[-1][1] for t in before[-2000:]) + "".join(t for own, _ in server.asked_over[-1][1] for t in own)
    assert "cedar.md" not in asked, "a brick behind a line of a hidden file is still joined"


def test_forget_takes_the_quoted_line_along(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    slow(k, monkeypatch)
    edit(k)
    ask(k)
    k.forget_brick(brick(k, "cedar"))
    s = k._fronts
    kept = [*s._texts.values(), *(p.read_text() for p in s._dir.iterdir())]
    assert not [t for t in kept if "### FILE: cedar.md" in t]


def test_a_line_deleted_in_the_quoted_file_leaves_the_note(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    slow(k, monkeypatch)
    edit(k)
    ask(k)
    for n in NAMES[1:]:
        edit(k, n)
    ask(k)
    quiet(k)
    assert not any(OLD in t for t in k._fronts._texts.values())


def test_a_note_counts_neither_as_a_file_that_left_nor_as_one_that_changed(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    slow(k, monkeypatch)
    edit(k)
    ask(k)
    assert len(k._fronts.recs[brick(k, "ash")]["files"]) == 3 and brick(k, "ash") not in k._stale_fronts() + k._behind_old_lines()


@pytest.mark.parametrize("how", ["edited", "taken out"])
def test_a_note_that_is_not_true_any_more_is_made_anew_for_the_next_question(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    slow(k, monkeypatch)
    edit(k)
    ask(k)
    assert "cedar.md" in front_of(k, "ash")
    if how == "edited":
        edit(k, "cedar")
    else:
        k.evict_brick(brick(k, "cedar"))
    ask(k)
    assert "cedar.md" not in front_of(k, "ash") and "birch.md" in front_of(k, "ash") and "elm.md" in front_of(k, "ash")
    if server.knows and bf.READ_FRONTS and how == "edited":
        ask(k)  # cedar went as text with the last one, and is stored now, before its turn
    server.read.clear()
    ask(k)
    assert not server.read, "once, not with every question"


def test_a_note_stays_while_the_quoted_file_still_has_the_line(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    slow(k, monkeypatch)
    edit(k)
    ask(k)
    before = front_of(k, "ash")
    edit(k, "cedar", OLD, more="one line more\n")
    ask(k)
    assert front_of(k, "ash") == before


def test_a_second_edit_of_the_same_file_is_in_the_note(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    second = "wait_seconds = 30\n"
    for n in NAMES:
        edit(k, n, OLD, second)
    ask(k)
    quiet(k)
    slow(k, monkeypatch)
    edit(k, more=second)
    ask(k)
    assert OLD in front_of(k, "ash") and second not in front_of(k, "ash")
    edit(k)
    ask(k)
    assert OLD in front_of(k, "ash") and second in front_of(k, "ash")
