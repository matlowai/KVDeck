"""Questions that come at the same moment: what they share is read once, and nobody waits for longer than that is worth.

CPU only. The real kernel and the real client run against a pretended Flare over real connections. It keeps its reading at the places that
a request marks, from the moment it has read past them, and looks for them only when a request comes in, as the real one does.
"""
from __future__ import annotations

import contextlib
import json
import select
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import pytest

from kvlink import kept_start
from kvlink.studio import at_once, stopping
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import CallerView, GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

from test_hidden_from_models import page, rule
from test_os_brick_fronts import Engine

FILES = ("one.md", "two.md", "src/x.md", "three.md")
LONG = 20.0  # seconds after which a test gives up; nothing here takes that long


def until(true: Callable[[], Any], what: str) -> None:
    """A clock with a reason: the program under test tells no test what it is waiting for."""
    end = time.monotonic() + LONG
    while not true():
        assert time.monotonic() < end, what
        time.sleep(0.002)


class Flare(Engine):
    def __init__(self) -> None:
        super().__init__()
        self.lock = threading.Lock()
        self.kept: set[tuple[Any, ...]] = set()  # (bricks, the tokens up to a place)
        self.keeps = True
        self.came: list[str] = []
        self.read: dict[str, int] = {}  # question -> tokens that were read for it behind the files
        self.held_up: dict[str, threading.Event] = {}  # questions that are read when the event is set
        self.quiet: set[str] = set()  # of those: an empty line comes meanwhile
        self.busy: set[str] = set()  # refused as long as they stand here
        self.left: list[str] = []  # the client has gone before the first word
        self.joins: Optional[Callable[[str, dict], int]] = None  # answers when the files of a question are joined, with the status
        self.arena: dict[str, int] = {}
        self.numbers = ""
        flare = self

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
                    rows = [{"brick_id": h, "tier": "ram" if h in flare.parked else "vram", "vram_bytes": 1, "n_tokens": 1, "n_pages": 1} for h in list(flare.held)]
                    return self.answer(200, {"bricks": rows, "arena": flare.arena})
                if self.path == "/metrics" and flare.numbers:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(flare.numbers.encode())
                    return None
                return self.answer(404, {"error": "unknown"})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path != "/v1/chat/completions":
                    with flare.lock:
                        said = flare.post(self.path, body)
                    return self.answer(*said)
                with contextlib.suppress(OSError):
                    self.chat(body)

            def chat(self, body: dict) -> None:
                text = "\n".join(str(m["content"]) for m in body["messages"] if m["role"] == "user")
                question = next((q for q in flare.names if q in text), "?")
                ids, root = flare.ids(text), tuple(body.get("kvlink_brick_ids") or ())
                with flare.lock:
                    flare.came.append(question)
                    flare.chats.append(body)
                code = 200 if flare.joins is None else flare.joins(question, body)
                with flare.lock:
                    if question in flare.busy or code == 503:
                        return self.answer(503, {"error": {"code": "capacity_exhausted", "message": "capacity_exhausted"}})
                    if gone := [i for i in root if i not in flare.held or i in flare.parked]:
                        return self.answer(400, {"error": f"unknown brick_id {gone[0]}"})
                    found = max((len(k[1]) for k in flare.kept if k[0] == root and k[1] == tuple(ids[: len(k[1])])), default=0)
                    flare.read[question] = len(ids) - found
                self.send_response(200)
                self.end_headers()
                while (gate := flare.held_up.get(question)) and not gate.wait(0.01):
                    if question in flare.quiet:
                        self.wfile.write(b":\n\n")
                        self.wfile.flush()
                    if select.select([self.connection], [], [], 0)[0]:  # Flare sees at once, too, that the client has gone
                        flare.left.append(question)
                        return
                if flare.keeps:
                    with flare.lock:
                        flare.kept |= {(root, tuple(ids[:n])) for n in body.get("message_boundaries") or ()}
                self.say({"choices": [{"index": 0, "delta": {"content": f"Heard {question}."}}]})
                self.say({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                self.say({"choices": [], "usage": {"prompt_tokens": 1000 + len(ids), "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 1000 + found}}})
                self.wfile.write(b"data: [DONE]\n\n")

            def say(self, event: dict) -> None:
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.flush()

        self.names: tuple[str, ...] = tuple(f"Q{i:02d}" for i in range(40))
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True).start()

    def hold(self, question: str) -> threading.Event:
        self.held_up[question] = threading.Event()
        return self.held_up[question]


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StudioKernel]:
    monkeypatch.setattr(kept_start, "WORTH_KEEPING", 20)  # the projects here are small
    monkeypatch.setattr("kvlink.host_memory.room_above_floor", lambda need: True)
    monkeypatch.setattr("kvlink.studio.adapters.BUSY_PAUSES", (0.05, 0.05, 0.05))
    monkeypatch.setattr(at_once, "SILENT_S", 10 * LONG)  # else a question that waits for no good reason goes on before a test gives up
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    for name in FILES:
        (ws / name).write_text(page(f"SECRET{name[:-3].upper()}", "drafts" if name == "two.md" else ""))
    flare = Flare()
    made = StudioKernel(ws, adapter=HeliosAdapter(f"http://127.0.0.1:{flare.http.server_port}"), state_dir=tmp_path / "state",
                        guardrails=GuardrailsEngine(ws, audit_path=tmp_path / "a.jsonl", floor_path=tmp_path / "none.json"))
    made.flare = flare  # type: ignore[attr-defined]
    for name in FILES:
        made.mount_file(name)
    made.sync_kv()
    yield made
    for gate in flare.held_up.values():
        gate.set()
    made.close()
    flare.http.shutdown()
    flare.http.server_close()


class Asked(threading.Thread):
    """One question in a thread of its own, as each agent has one."""

    def __init__(self, k: StudioKernel, name: str, **how: Any) -> None:
        super().__init__(daemon=True)
        self.k, self.q, self.how, self.events, self.error = k, name, how, [], None
        self.line = stopping.Answer(name)
        self.start()

    def run(self) -> None:
        try:
            with stopping.belongs_to(self.line):
                for event in self.k.stream_chat(self.q, thread_id=f"t{self.q}", as_it_is=True, ephemeral=True, **self.how):
                    self.events.append(event)
        except BaseException as e:  # noqa: BLE001  the test looks at it
            self.error = e

    @property
    def right(self) -> bool:
        self.join(LONG)
        said = "".join(str(p.get("delta") or "") for e, p in self.events if e == "content")
        return not self.is_alive() and self.error is None and said == f"Heard {self.q}."


def waiting(k: StudioKernel) -> int:
    """So many wait for the first word of another question."""
    readers = {id(r): r for r in list(k.adapter.one_reads._reading.values())}
    return sum(bool(e._cond._waiters) for r in readers.values() for e in list(r.waiting))  # type: ignore[attr-defined]


def first_and_others(k: StudioKernel, n: int = 7) -> tuple[threading.Event, Asked, list[Asked]]:
    gate = k.flare.hold("Q00")
    first = Asked(k, "Q00")
    until(lambda: k.flare.came == ["Q00"], "the first has not left")
    others = [Asked(k, f"Q{i:02d}") for i in range(1, n + 1)]
    until(lambda: waiting(k) == n, "they do not wait")
    return gate, first, others


def shared(k: StudioKernel) -> int:
    """Tokens in front of the question, which are the same for all."""
    return k.flare.chats[0]["message_boundaries"][-1]


def test_the_first_one_reads_and_the_others_go_on_from_there(k: StudioKernel) -> None:
    gate, first, others = first_and_others(k)
    assert k.flare.came == ["Q00"]
    gate.set()
    assert first.right and all(o.right for o in others)
    assert k.flare.read["Q00"] > shared(k) > 100
    assert all(k.flare.read[o.q] < 20 for o in others), k.flare.read
    assert sorted(k.flare.came) == [f"Q{i:02d}" for i in range(8)], "each was sent once"
    assert not k.adapter.one_reads._reading


def test_the_text_that_is_sent_is_the_one_of_a_question_asked_alone(k: StudioKernel) -> None:
    gate, first, others = first_and_others(k, 3)
    gate.set()
    assert first.right and all(o.right for o in others)
    texts = {c["messages"][-1]["content"].replace(q, "") for c, q in zip(k.flare.chats, k.flare.came)}
    assert len(texts) == 1
    assert len({(tuple(c["kvlink_brick_ids"]), tuple(c["message_boundaries"])) for c in k.flare.chats}) == 1


def test_nobody_waits_for_an_answer_that_has_begun_or_for_what_was_read_before(k: StudioKernel) -> None:
    assert Asked(k, "Q00").right
    k.flare.hold("Q01")
    second = Asked(k, "Q01")
    until(lambda: "Q01" in k.flare.came, "the second has not left")
    assert Asked(k, "Q02").right, "the tables are read; only the question itself is"
    assert second.is_alive()


def test_when_the_first_is_refused_the_others_go_at_once_and_all_together(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("kvlink.studio.adapters.BUSY_PAUSES", (3.0,))  # so long the first one waits before it asks again
    k.flare.busy.add("Q00")
    monkey, tried = k.adapter._open_stream, threading.Event()
    k.flare.hold("Q01")

    def slow(req: Any, timeout_s: float) -> Any:
        if b"Q00" in req.data:  # on its way: the others come meanwhile
            tried.wait(LONG)
        return monkey(req, timeout_s)

    k.adapter._open_stream = slow  # type: ignore[method-assign]
    first = Asked(k, "Q00")
    until(lambda: k.adapter.one_reads._reading, "the first does not read")
    others = [Asked(k, f"Q{i:02d}") for i in range(1, 5)]
    until(lambda: waiting(k) == 4, "they do not wait")
    tried.set()
    until(lambda: len(set(k.flare.came)) == 5, "they wait for one that has no place, or for each other in turn")
    assert k.flare.came.count("Q00") == 1, "they waited until the first one had asked again"
    k.flare.busy.clear()
    k.flare.held_up["Q01"].set()
    assert first.right and all(o.right for o in others)


def test_nobody_waits_behind_one_that_the_server_leaves_standing(k: StudioKernel) -> None:
    gate, first, others = first_and_others(k, 3)
    k.flare.quiet.add("Q00")  # Flare writes an empty line when nothing has come for 15 seconds
    assert all(o.right for o in others)
    assert first.is_alive() and "Q00" not in k.flare.left
    gate.set()
    assert first.right


def test_nobody_waits_long_behind_a_server_that_says_nothing_at_all(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(at_once, "SILENT_S", 1.0)  # an older Flare writes no empty line
    gate, first, others = first_and_others(k, 3)
    assert all(o.right for o in others)
    assert first.is_alive()
    gate.set()
    assert first.right


def test_stop_reaches_one_that_waits_and_it_counts_as_no_running_answer(k: StudioKernel) -> None:
    gate, first, (one, other) = first_and_others(k, 2)
    assert len(k.adapter.own_answers()) == 1 and len(k._needed_now) == 1, "only the first is at the server and needs files on the card"
    began = time.monotonic()
    one.line.stop()
    one.join(LONG)
    assert not one.is_alive() and time.monotonic() - began < LONG / 4 and one.error is None
    assert first.is_alive() and other.is_alive() and "Q01" not in k.flare.read
    gate.set()
    assert first.right and other.right
    assert not k._needed_now and not k._asking


@pytest.mark.parametrize("who", ["one that waits", "two that wait", "the first"])
def test_stop_ends_the_waiting_of_nobody_else_and_the_beginning_is_shared_again(k: StudioKernel, who: str) -> None:
    gate, first, waits = first_and_others(k, 5)
    ahead = next(iter(k.adapter.one_reads._reading.values()))
    ends = [first] if who == "the first" else waits[: 1 + (who == "two that wait")]
    [threading.Thread(target=a.line.stop).start() for a in ends]  # at the same time
    for a in ends:
        a.join(LONG)
        assert not a.is_alive()
    if who == "the first":  # then one of the others reads, and the rest wait for that one
        rest = waits
    else:
        rest = [a for a in waits if a not in ends]
        assert not ahead.over.is_set(), "the Stop of one ended the waiting of all"
        assert waiting(k) == len(rest)
        gate.set()
        assert first.right
    assert all(a.right for a in rest)
    assert sum(k.flare.read[a.q] >= 20 for a in rest) == (who == "the first"), k.flare.read
    assert not k.adapter.one_reads._reading, "a reading that is over stands here for ever"
    k.flare.kept.clear()  # the server had to drop it, and here it is forgotten too
    k.adapter.one_reads._read.clear()
    gate = k.flare.hold("Q10")
    eight = [Asked(k, "Q10")]
    until(lambda: "Q10" in k.flare.came, "the next one has not left")
    eight += [Asked(k, f"Q{i}") for i in range(11, 18)]
    until(lambda: waiting(k) == 7, "the next eight share nothing")
    gate.set()
    assert all(a.right for a in eight)
    assert all(k.flare.read[a.q] < 20 for a in eight[1:]), k.flare.read


def test_a_question_needs_its_files_again_when_it_goes_on(k: StudioKernel) -> None:
    gate, first, (one,) = first_and_others(k, 1)
    k.flare.hold("Q01")
    gate.set()
    assert first.right
    until(lambda: "Q01" in k.flare.came, "it does not go on")
    assert len(k._needed_now) == 1, "its files could leave the card while it is answered"
    k.flare.held_up["Q01"].set()
    assert one.right


def test_when_the_first_is_stopped_one_goes_ahead_and_the_rest_wait_for_it(k: StudioKernel) -> None:
    gate, first, others = first_and_others(k, 5)
    for o in others:
        k.flare.hold(o.q)
    first.line.stop()
    first.join(LONG)
    until(lambda: len(k.flare.came) == 2 and waiting(k) == 4, f"one ahead and four behind it: {k.flare.came}")
    for o in others:
        k.flare.held_up[o.q].set()
    assert all(o.right for o in others)
    assert sorted(k.flare.read[o.q] < 20 for o in others) == [False, True, True, True, True]


def test_others_with_other_files_or_other_tables_do_not_wait(k: StudioKernel) -> None:
    gate = k.flare.hold("Q00")
    first = Asked(k, "Q00")
    until(lambda: k.flare.came, "the first has not left")
    fewer = Asked(k, "Q01", view=CallerView(extra_deny_tags=("drafts",)))
    assert fewer.right and "SECRETTWO" not in json.dumps(k.flare.chats[-1]["messages"])
    assert Asked(k, "Q02", enable_tools=False).right, "its tables are others: no list of tools"
    assert first.is_alive()
    gate.set()
    assert first.right


def test_two_shared_parts_at_once(k: StudioKernel) -> None:
    gates = [k.flare.hold("Q00"), k.flare.hold("Q10")]
    firsts = [Asked(k, "Q00")]
    until(lambda: "Q00" in k.flare.came, "the first has not left")
    firsts.append(Asked(k, "Q10", enable_tools=False))
    until(lambda: "Q10" in k.flare.came, "the other one waits")
    ones, twos = [Asked(k, f"Q0{i}") for i in (1, 2, 3)], [Asked(k, f"Q1{i}", enable_tools=False) for i in (1, 2, 3)]
    until(lambda: waiting(k) == 6, "they do not wait")
    gates[1].set()
    assert all(o.right for o in twos) and all(o.is_alive() for o in ones)
    gates[0].set()
    assert all(o.right for o in (*firsts, *ones))
    assert all(k.flare.read[o.q] < 20 for o in (*ones, *twos))


def test_an_edit_in_between_makes_a_new_first_one(k: StudioKernel) -> None:
    gate, first, others = first_and_others(k, 2)
    (k.workspace_root / "src/x.md").write_text(page("AFTERWARDS"))
    later = Asked(k, "Q05")
    assert later.right, "it waits for a reading of the old text"
    assert first.is_alive()
    gate.set()
    assert first.right and all(o.right for o in others)


def test_a_server_that_keeps_nothing_is_waited_for_once(k: StudioKernel) -> None:
    k.flare.keeps = False
    gate, first, others = first_and_others(k, 3)
    gate.set()
    assert first.right and all(o.right for o in others)
    assert not k.adapter.one_reads.helps
    k.write_file("src/x.md", page("OTHER"), actor="human")
    k.flare.hold("Q10")
    again = Asked(k, "Q10")
    until(lambda: "Q10" in k.flare.came, "it has not left")
    assert Asked(k, "Q11").right, "it waits for a server that keeps nothing"
    k.flare.held_up["Q10"].set()
    assert again.right
    k.flare.keeps = True
    assert Asked(k, "Q12").right and Asked(k, "Q13").right
    assert k.adapter.one_reads.helps, "it is seen to keep something again"


def test_a_file_hidden_while_the_question_waits_is_not_sent(k: StudioKernel) -> None:
    gate, first, (one,) = first_and_others(k, 1)
    rule(k, locked_paths=["src/x.md"])
    gate.set()
    first.join(LONG)
    assert one.right, one.error
    sent = [c for c in k.flare.chats if "Q01" in c["messages"][-1]["content"]]
    assert len(sent) == 1 and "src/x.md" not in sent[0]["messages"][-1]["content"]
    assert not any("X-TEXT" in k.flare.held[i][1] for i in sent[0]["kvlink_brick_ids"] if i in k.flare.held)


def test_a_file_that_left_the_card_while_the_question_waited_comes_back(k: StudioKernel) -> None:
    gate, first, (one,) = first_and_others(k, 1)
    with k.flare.lock:
        k.flare.held.pop(next(h for h, (_, text) in k.flare.held.items() if "THREE-TEXT" in text))
    gate.set()
    assert one.right, one.error


def test_one_that_holds_the_lock_of_the_card_waits_for_nobody() -> None:
    reads = at_once.OneReads(lambda text, places: [])
    request = {"messages": [{"role": "user", "content": "table\n" * 2000 + "question"}], "brick_ids": ["a"], "kept_at": [12000]}
    with reads.ask(request) as first:
        assert first.shared == 0
        assert not reads.ask(request, may_wait=False, seconds_left=lambda: 0.01).waited


@pytest.mark.parametrize("behind, waits", [(100, True), (11_000, True), (30_000, False)])
def test_nobody_waits_for_a_very_long_conversation_behind_the_same_table(behind: int, waits: bool) -> None:
    reads = at_once.OneReads(lambda text, places: [])
    ask = lambda rest, **how: reads.ask({"messages": [{"role": "user", "content": "table\n" * 2000 + "x" * rest}], "brick_ids": ["a"], "kept_at": [12000]}, **how)  # noqa: E731
    with ask(behind):
        assert ask(500, seconds_left=lambda: 0.01).waited is waits


def test_what_is_remembered_does_not_grow_and_is_no_text() -> None:
    reads = at_once.OneReads(lambda text, places: [])
    for i in range(500):
        with reads.ask({"messages": [{"role": "user", "content": f"SECRET {i}\n" * 2000 + "q"}], "brick_ids": [str(i)], "kept_at": [len(f"SECRET {i}\n")  * 2000]}) as one:
            list(one.watch(iter([{"type": "ttft"}, {"type": "done"}])))
        assert not one.text and not reads._reading
    assert len(reads._read) == reads.LAST and "SECRET" not in repr(vars(reads))


# --- putting questions together ---


def test_the_one_that_came_first_goes_first_and_keeps_its_place() -> None:
    line, order = at_once.OwnWork(), []
    came = [line.number() for _ in range(4)]
    now = line.begin(came[3])

    def one(number: int) -> None:
        for part in ("a", "b"):
            with line.turn(number):
                order.append((number, part))

    threads = []
    for n in (came[2], came[0], came[1]):
        threads.append(threading.Thread(target=one, args=(n,), daemon=True))
        threads[-1].start()
        until(lambda: len(line._line) == len(threads) + 1, "it does not wait")
    line.over(now)
    for t in threads:
        t.join(LONG)
    assert order[0] == (0, "a") and [o for o in order if o[1] == "a"] == [(0, "a"), (1, "a"), (2, "a")]
    assert not line._line and line._at_it is None


def test_questions_are_put_together_one_at_a_time(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    at_it, most, order, gate, lock = [0], [0], [], threading.Event(), threading.Lock()
    compose = k.compose_chat_context

    def slow(message: str, *a: Any, **kw: Any) -> Any:
        with lock:
            at_it[0] += 1
            most[0] = max(most[0], at_it[0])
            order.append(message)
        gate.wait(LONG)
        try:
            return compose(message, *a, **kw)
        finally:
            with lock:
                at_it[0] -= 1

    monkeypatch.setattr(k, "compose_chat_context", slow)
    asked = []
    for i in range(5):
        asked.append(Asked(k, f"Q{i:02d}"))
        until(lambda: order and len(k._own_work._line) == i + 1, "it does not stand in the line")
    gate.set()
    assert all(a.right for a in asked)
    assert sorted(order) == [f"Q{i:02d}" for i in range(5)] and most == [1]
    assert not k._own_work._line


@pytest.mark.parametrize("how", ["error", "stopped", "left"])
def test_the_line_goes_on_when_one_ends_before_its_time(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    gate, compose = threading.Event(), k.compose_chat_context

    def one_fails(message: str, *a: Any, **kw: Any) -> Any:
        if message == "Q00":
            gate.wait(LONG)
            if how == "error":
                raise RuntimeError("no")
        return compose(message, *a, **kw)

    monkeypatch.setattr(k, "compose_chat_context", one_fails)
    if how == "left":  # nobody reads its events any more, and another thread clears it away
        gate.set()
        stream = k.stream_chat("Q00", thread_id="tQ00", as_it_is=True, ephemeral=True)
        next(stream)
        thread = threading.Thread(target=stream.close)
        thread.start()
        thread.join(LONG)
        assert Asked(k, "Q01").right
        return
    first = Asked(k, "Q00")
    until(lambda: len(k._own_work._line) == 1, "the first is not at it")
    second, third = Asked(k, "Q01"), None
    until(lambda: len(k._own_work._line) == 2, "the second does not wait")
    third = Asked(k, "Q02")
    until(lambda: len(k._own_work._line) == 3, "the third does not wait")
    if how == "stopped":
        second.line.stop()  # it waits in the line
        second.join(LONG)
        assert not second.is_alive() and second.error is None and "Q01" not in k.flare.came
    gate.set()
    first.join(LONG)
    assert third.right and (how == "stopped" or second.right and isinstance(first.error, RuntimeError))
    assert not k._own_work._line


def test_a_repair_before_the_question_holds_up_nobody(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    once, seen = k._sync_kv_once, []
    monkeypatch.setattr(k, "_sync_kv_once", lambda *a, **kw: {**once(*a, **kw), "waiting_ids": ["x"]})
    monkeypatch.setattr(k, "_rest_left", lambda i: 0)
    monkeypatch.setattr(k, "_repair_front", lambda *a, **kw: (seen.append(k._own_work._at_it), None))
    k._asked_in_a_row = 100
    assert Asked(k, "Q00").right
    assert seen == [None], "eight questions would each wait up to two seconds, one after the other"


def test_a_question_to_a_cloud_service_does_not_stand_in_the_line(k: StudioKernel) -> None:
    turn = k._own_work.begin(k._own_work.number())
    try:
        done = threading.Event()
        threading.Thread(target=lambda: (list(k.stream_chat("Q00", thread_id="x", as_it_is=True, ephemeral=True, context_mode="legacy")), done.set()), daemon=True).start()
        until(lambda: len(k._own_work._line) >= 2 or done.is_set(), "nothing happens")
        k._own_work.over(turn)
        assert done.wait(LONG)
    finally:
        k._own_work.over(turn)


# --- the coding agent ---


class Agent(threading.Thread):
    def __init__(self, k: StudioKernel, name: str, timeout_s: float = LONG) -> None:
        super().__init__(daemon=True)
        self.k, self.q, self.timeout_s, self.events = k, name, timeout_s, []
        self.line = stopping.Answer(name)
        self.start()

    def run(self) -> None:
        with stopping.belongs_to(self.line), contextlib.suppress(stopping.Stopped):  # as the page's own thread for a run
            for event in self.k.run_coding_agent_turn(self.q, thread_id=f"t{self.q}", context_mode="kv_os", max_rounds=1, timeout_s=self.timeout_s):
                self.events.append(event)


def test_agents_share_a_reading_too(k: StudioKernel) -> None:
    gate = k.flare.hold("Q00")
    first = Agent(k, "Q00")
    until(lambda: k.flare.came, "the first has not left")
    others = [Agent(k, f"Q0{i}") for i in (1, 2, 3)]
    until(lambda: waiting(k) == 3, "they do not wait")
    assert len(k._needed_now) == 1, "the files of one that waits may leave a full card"
    gate.set()
    for a in (first, *others):
        a.join(LONG)
        assert not a.is_alive()
    assert all(k.flare.read[a.q] < k.flare.read["Q00"] / 2 for a in others), k.flare.read


def test_an_agent_too_does_not_wait_long_behind_a_server_that_says_nothing_at_all(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = k.flare.hold("Q00")
    first = Agent(k, "Q00")
    until(lambda: k.flare.came, "the first has not left")
    monkeypatch.setattr(at_once, "SILENT_S", 1.0)
    second = Agent(k, "Q01", timeout_s=10 * LONG)
    second.join(LONG)
    assert not second.is_alive() and "Q01" in k.flare.came and first.is_alive()
    gate.set()
    first.join(LONG)


def test_the_time_of_an_agent_runs_while_it_waits_for_another_one(k: StudioKernel) -> None:
    gate = k.flare.hold("Q00")
    first = Agent(k, "Q00")
    until(lambda: k.flare.came, "the first has not left")
    began = time.monotonic()
    second = Agent(k, "Q01", timeout_s=1.0)
    until(lambda: waiting(k) == 1, "it does not wait")
    second.join(LONG)
    assert not second.is_alive() and time.monotonic() - began < 5
    assert any(e == "timeout" for e, _ in second.events) and "Q01" not in k.flare.came, "nothing is sent when its time is over"
    third = Agent(k, "Q02")
    until(lambda: waiting(k) == 1, "it does not wait")
    third.line.stop()
    third.join(LONG)
    assert not third.is_alive() and "Q02" not in k.flare.came and first.is_alive()
    gate.set()
    first.join(LONG)
