"""Pi works with text: its requests join no stored files, the daemon compiles none, and nothing that was sent once changes later."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Mapping

import pytest

from kvlink.os_core import kvdeckd
from kvlink.os_core.kvdeckd import build_daemon_from_args, build_kvdeckd_arg_parser
from test_os_brick_fronts import serve, source  # noqa: F401


def what_the_engine_reads(body: Mapping[str, Any], stored: Mapping[str, str]) -> dict[str, Any]:
    """A request as our Flare fork takes it (helios: protocol/decode.rs, request.rs, runtime/kvlink.rs). `stored`: number -> text.

    It ignores fields that it does not know. With stored files it either leaves out the system message and the tools
    (`kvlink_tail_only`), or takes the beginning of the text for what is stored and does not read it.
    """
    def text(m: Mapping[str, Any]) -> str:
        c = m.get("content")
        c = c if isinstance(c, str) else "".join(p.get("text", "") for p in c or [])
        return f"<{m['role']}>{c}{json.dumps(m['tool_calls']) if m.get('tool_calls') else ''}\n"

    messages, ids = list(body["messages"]), list(body.get("kvlink_brick_ids") or [])
    whole = json.dumps(body.get("tools") or []) + "".join(map(text, messages))
    before = "".join(stored[i] for i in ids)
    if ids and body.get("kvlink_tail_only"):
        while messages and messages[0]["role"] == "system":
            messages.pop(0)
        whole = "".join(map(text, messages))
    elif ids:
        assert len(whole) >= len(before), "prompt is shorter than mounted kvlink checkpoint"
        whole = whole[len(before):]
    return {"stored": ids, "text": before + whole}


def test_the_pretended_engine_is_as_strict_as_the_real_one() -> None:
    pi = {"messages": [{"role": "system", "content": "You are pi."}, {"role": "user", "content": "hi" * 40}], "tools": ["read"]}
    stored = {"b": "FILE" * 10}
    for fields, joined, whole in (
        ({"brick_ids": ["b"], "compose_mode": "naive_last"}, [], True), ({"kvlink_brick_ids": ["b"]}, ["b"], False),
        ({"kvlink_brick_ids": ["b"], "kvlink_tail_only": True}, ["b"], False),
    ):
        seen = what_the_engine_reads({**pi, **fields}, stored)
        assert seen["stored"] == joined and ("You are pi." in seen["text"] and "read" in seen["text"]) == whole


@pytest.fixture
def new_daemon(tmp_path: Path, serve: Any, monkeypatch: Any) -> Any:  # noqa: F811
    """Each call ends the one before, as `kvdeck pi` does when Pi ends."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    ws.mkdir()
    for name, size in (("alpha.py", 7), ("beta.py", 17)):
        (ws / name).write_text(source(name, size))
    engine, url = serve()
    running: list[Any] = []

    def end() -> None:
        while running:
            d = running.pop()
            d.stop()
            d.runtime.close()

    def new(*args: str) -> Any:
        end()
        d: Any = build_daemon_from_args(build_kvdeckd_arg_parser().parse_args(["--workspace", str(ws), "--port", "0", "--backend", url, *args]))[1]
        d.engine = engine
        d.start()
        running.append(d)
        return d
    yield new
    end()


@pytest.fixture
def daemon(new_daemon: Any) -> Any:
    return new_daemon()


class Pi:
    """Its conversation, and what the extension does with it before each request."""

    def __init__(self, d: Any) -> None:
        self.d, self.ws, self.clock = d, d.runtime.workspace_root, 0
        self.messages: list[dict] = [{"role": "system", "content": "", "sections": {"preamble": "You are pi.", "tools": "read, edit", "cwd": "/ws"}}]
        self.sent: list[str] = []

    def add(self, role: str, text: str) -> None:
        self.clock += 1
        self.messages.append({"role": role, "content": [{"type": "text", "text": text}], "timestamp": self.clock})

    def request(self) -> str:
        """The text of the next request. The engine reads anew what comes after the first difference to the one before."""
        out = json.loads(json.dumps(self.messages))
        got = self.d.handle_prepare_turn({"messages": out})
        assert set(got["flare_extra_body"]) == {"max_tokens"}
        out[0]["sections"].update(got["kvdeck_sections"])
        for add in got["added"]:
            out[add["index"]]["content"].append({"type": "text", "text": "\n\n" + add["text"]})
        text = "".join(out[0]["sections"].values()) + "".join(f"<{m['role']}>" + "".join(p["text"] for p in m["content"]) for m in out[1:])
        self.sent.append(text)
        return text

    def read(self, name: str) -> None:
        self.d.handle_tool_before({"tool_name": "read", "input": {"path": name}})
        self.add("assistant", f"read {name}")
        self.add("toolResult", (self.ws / name).read_text())

    def edit(self, name: str, old: str, new: str) -> str:
        (self.ws / name).write_text((self.ws / name).read_text().replace(old, new))
        got = self.d.handle_tool_after({"tool_name": "edit", "input": {"path": name}})
        self.add("assistant", f"edit {name}")
        self.add("toolResult", f"Replaced.\n\n{got['declarative_notice'] or ''}")
        return str(got["declarative_notice"])


@pytest.fixture
def pi(daemon: Any) -> Pi:
    p = Pi(daemon)
    p.add("user", "What is hidden_size?")
    return p


def grows(sent: list[str]) -> bool:
    return all(b.startswith(a) for a, b in zip(sent, sent[1:]))


def test_nothing_is_compiled_and_the_files_are_still_known(pi: Pi) -> None:
    rt = pi.d.runtime
    pi.read("alpha.py")
    pi.request()
    assert "from rev 1" in pi.edit("alpha.py", "class Config:", "class Config(Base):")
    assert rt._mounted == ["alpha.py"] and pi.d.get_status()["joins_stored_files"] is False
    assert not [p for p, _ in pi.d.engine.requests if p.startswith("/v1/kv/") and p != "/v1/kv/bricks"]
    pi.d.handle_beam_save({"label": "one"})
    pi.edit("alpha.py", "hidden_size = 7", "hidden_size = 8")
    assert pi.d.handle_beam_restore({"pattern": "one"})["restored_files"] == ["alpha.py"]
    assert "hidden_size = 7" in (pi.ws / "alpha.py").read_text()


@pytest.mark.parametrize("tier", ["auto", "kv_native", "hybrid"])
def test_the_switch(tmp_path: Path, serve: Any, monkeypatch: Any, tier: str) -> None:  # noqa: F811
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for on in (False, True):
        monkeypatch.setattr(kvdeckd, "JOIN_STORED_FILES", on)
        engine, url = serve()
        (tmp_path / "ws").mkdir(exist_ok=True)
        (tmp_path / "ws/a.py").write_text("x = 1\n")
        rt, d = build_daemon_from_args(build_kvdeckd_arg_parser().parse_args(["--workspace", str(tmp_path / "ws"), "--port", "0", "--backend", url, "--tier", tier]))
        d.handle_tool_before({"tool_name": "read", "input": {"path": "a.py"}})
        assert bool(engine.extracts) == on and ("brick_ids" in d._prepare_flare_proxy_payload({"messages": []})) == on
        rt.close()


def test_every_request_begins_with_the_one_before(pi: Pi) -> None:
    pi.request()
    pi.read("alpha.py")
    pi.request()
    for i in range(3):
        notice = pi.edit("alpha.py", f"hidden_size = {7 + i}", f"hidden_size = {8 + i}")
        pi.d.runtime._pending_notices.append(f"a note from elsewhere {i}")
        text = pi.request()
        assert text.count(f"a note from elsewhere {i}") == 1 and "NEW L3 EVENTS" in text and text.count(notice.strip()) <= 1
    pi.d.runtime.record_scar(attempt="tried x", obstruction="wall", pivot="door")
    pi.add("assistant", "It is 10.")
    pi.add("user", "And in beta.py?")
    assert "tried x" in pi.request()
    pi.read("beta.py")
    pi.request()
    assert grows(pi.sent) and pi.sent[-1].count("tried x") <= 2 and "no longer holds" in pi.sent[-1]


def test_the_characters_that_are_read_anew(pi: Pi) -> None:
    pi.request()
    pi.read("alpha.py")
    pi.request()
    pi.edit("alpha.py", "class Config:", "class Config(Base):")
    pi.request()
    pi.read("alpha.py")
    pi.request()
    anew = sum(len(b) - len(os.path.commonprefix([a, b])) for a, b in zip(["", *pi.sent], pi.sent))
    assert anew == len(pi.sent[-1])


def test_asked_again_for_the_same_message_it_says_the_same(pi: Pi) -> None:
    pi.d.runtime._pending_notices.append("a note")
    assert pi.request() == pi.request()  # Pi tries again after an error
    pi.d.runtime._pending_notices.append("a later note")
    assert "a later note" in pi.request() and grows(pi.sent)


def test_two_events_for_the_same_message_are_each_told_once(pi: Pi) -> None:
    for n in ("one", "two", "three", "four"):
        pi.d.runtime.record_scar(attempt=f"tried {n}", obstruction="wall", pivot="door")
        pi.request()
    assert grows(pi.sent) and pi.sent[-1].count("Attempt: tried two") == pi.sent[-1].count("Attempt: tried three") == 1


def test_notices_wait_for_a_message_that_they_can_be_appended_to(pi: Pi) -> None:
    pi.add("assistant", "Hm.")
    pi.d.runtime._pending_notices.append("a note")
    assert "a note" not in pi.request()
    pi.add("user", "Go on")
    assert "a note" in pi.request() and grows(pi.sent)


def test_two_messages_with_the_same_words(pi: Pi) -> None:
    pi.d.runtime._pending_notices.append("a note")
    pi.request()
    pi.add("assistant", "7")
    pi.add("user", "What is hidden_size?")
    assert pi.request().count("a note") == 1


def test_pi_compacts_the_conversation(pi: Pi) -> None:
    pi.read("alpha.py")
    pi.request()
    pi.edit("alpha.py", "class Config:", "class Config(Base):")
    pi.d.runtime._pending_notices.append("a note")
    pi.request()
    del pi.messages[1:]
    pi.messages.append({"role": "compactionSummary", "summary": "Short.", "content": [{"type": "text", "text": "Short."}], "timestamp": 99})
    pi.add("user", "Go on")
    pi.sent = []
    text = pi.request()
    assert text.index("SIGNATURE_BREAKING") < text.index("Short.") and "NEW L3 EVENTS" not in text and "a note" not in text
    pi.edit("alpha.py", "class Config(Base):", "class Config(Other):")
    pi.request()
    pi.read("beta.py")
    pi.request()
    assert grows(pi.sent)


def test_another_daemon_goes_on_with_the_conversation(pi: Pi, new_daemon: Any) -> None:
    """`pi -c`: Pi's own file has nothing of what was appended to its requests."""
    pi.read("alpha.py")
    pi.request()
    pi.edit("alpha.py", "class Config:", "class Config(Base):")
    pi.d.runtime._pending_notices.append("beta.py is not loaded any more.")
    pi.request()
    pi.add("assistant", "Done.")
    pi.d.runtime._pending_notices.append("nobody has heard this yet")
    pi.d = new_daemon()
    pi.add("user", "Go on")
    text = pi.request()
    assert "no longer holds" not in text and text.count("SIGNATURE_BREAKING") == 1  # this daemon does not know, and says nothing
    assert text.count("beta.py is not loaded any more.") == text.count("nobody has heard this yet") == 1 and grows(pi.sent)
    pi.d = new_daemon()
    pi.add("assistant", "Done.")
    pi.add("user", "And now?")
    assert pi.request().count("nobody has heard this yet") == 1 and grows(pi.sent)
    for old, new, times in (("(Base)", "(Other)", 2), ("(Other)", "(Third)", 3)):  # its numbers begin anew, so the words may be the same
        pi.edit("alpha.py", f"class Config{old}:", f"class Config{new}:")
        pi.request()
        assert pi.request().count("SIGNATURE_BREAKING") >= times and grows(pi.sent)


@pytest.mark.parametrize("why", ["another conversation", "damaged", "no session"])
def test_what_another_daemon_does_not_say(pi: Pi, new_daemon: Any, why: str) -> None:
    more = ["--no-session"] if why == "no session" else []
    if more:
        pi.d = new_daemon(*more)
    pi.d.runtime._pending_notices.append("a note")
    assert "a note" in pi.request()
    pi.d.runtime._pending_notices.append("a later note")
    pi.d = new_daemon(*more)
    folder = pi.d.runtime.talk_place.folder / "pi_told"
    if why == "no session":
        assert not folder.exists()
    elif why == "damaged":
        for f in folder.iterdir():
            f.write_text('{"began": 3}')
    else:
        pi.messages.pop()
        pi.add("user", "What is hidden_size?")  # the same words at another time
    assert "a note" not in pi.request() and "a later note" not in pi.request()


def test_a_conversation_without_anything_to_say_leaves_no_file(pi: Pi, new_daemon: Any) -> None:
    pi.request()
    pi.read("alpha.py")
    pi.request()
    pi.d = new_daemon()
    assert not (pi.d.runtime.talk_place.folder / "pi_told").exists()


@pytest.mark.parametrize("cut", ["the middle", "another branch"])
def test_events_of_messages_that_are_gone_are_told_again(pi: Pi, cut: str) -> None:
    pi.read("alpha.py")
    pi.request()
    pi.edit("alpha.py", "class Config:", "class Config(Base):")
    pi.request()
    del pi.messages[2 if cut == "the middle" else -2:]
    pi.add("user", "Go on")
    pi.sent = []
    assert pi.request().count("SIGNATURE_BREAKING") == 1
    pi.read("beta.py")
    pi.request()
    assert grows(pi.sent)


def test_another_soul_is_in_the_system_prompt_at_once(pi: Pi) -> None:
    pi.request()
    pi.d.handle_soul({"soul": "exploratory_architect"})
    assert "ACTIVE SOUL (exploratory_architect)" in pi.request()


def test_a_question_for_the_fields_only_uses_up_no_notice(pi: Pi) -> None:
    pi.d.runtime._pending_notices.append("a note")
    assert set(pi.d.handle_prepare_turn({"fields_only": True})["flare_extra_body"]) == {"max_tokens"}
    assert "a note" in pi.request()


def test_a_plain_system_prompt_stays_too(pi: Pi) -> None:
    messages: list[dict] = [{"role": "system", "content": "You are pi."}, {"role": "user", "content": "Well?"}]
    first = pi.d.handle_prepare_turn({"messages": messages, "system_prompt": "You are pi."})["messages"]
    pi.read("alpha.py")
    pi.edit("alpha.py", "class Config:", "class Config(Base):")
    messages += [{"role": "assistant", "content": "Hm."}, {"role": "user", "content": "And?"}]
    then = pi.d.handle_prepare_turn({"messages": messages, "system_prompt": "You are pi."})["messages"]
    assert then[:2] == first and "SIGNATURE_BREAKING" in then[-1]["content"]


@pytest.mark.skipif(not (shutil.which("pi") or os.environ.get("KVDECK_TEST_PI")), reason="Pi is not installed")
def test_pi_itself(tmp_path: Path, daemon: Any) -> None:
    """The real program with our extension, offline, in a home of its own. The engine is pretended."""
    engine, ws = daemon.engine, daemon.runtime.workspace_root
    engine.script = [
        [("read", {"path": "alpha.py"})], [("edit", {"path": "alpha.py", "edits": [{"oldText": "class Config:", "newText": "class Config(Base):"}]})],
        [("read", {"path": "alpha.py"})], None,
    ]
    env = {k: v for k, v in os.environ.items() if not k.endswith(("_KEY", "_TOKEN"))}
    env.update(KVDECKD_URL=daemon.url, PI_OFFLINE="1", PI_CODING_AGENT_DIR=str(tmp_path / "agent"))
    ext = Path(__file__).resolve().parents[1] / "pi_extension"
    for args in (["What is it?"], ["-c", "And now?"]):
        subprocess.run(
            [os.environ.get("KVDECK_TEST_PI") or "pi", "--offline", "--no-mcp", "-e", str(ext), "--model", "kvdeck-flare/qwen4-35b-a3b", "-p", *args],
            cwd=ws, env=env, stdin=subprocess.DEVNULL, check=True, capture_output=True, timeout=120,
        )
    texts = [what_the_engine_reads(body, {}) for body in engine.chats]
    assert len(texts) == 5 and grows([t["text"] for t in texts])
    assert all("operating inside pi" in t["text"] or "inside pi" in t["text"] for t in texts) and '"name": "edit"' in texts[-1]["text"]
    assert "NEW L3 EVENTS" in texts[-1]["text"]
