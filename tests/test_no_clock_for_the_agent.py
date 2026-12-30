"""A run of the coding agent has no clock of its own, and nothing stands still for ever without one: a command, a silent server, a question that nobody
answers, a model that goes in circles. Whoever wants a limit sets one. A comparison keeps its own.

A pretended model; no network, no GPU; the clock is moved, not waited for.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from kvlink.studio import agent_policy, coding_ab, last_step, round_notes
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.agent_policy import SILENT_S, CodingAgentRunner
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.config_registry import FIELD_BY_KEY

from test_cuts import no_graphics_card, studio  # noqa: F401
from test_second_try import call, model, run, turn
from test_stop_answer import model as server, run_agent, studios, until  # noqa: F401


@pytest.fixture()
def k(tmp_path: Path):
    kernel = studio(tmp_path, {"a.txt": "a\n"})
    yield kernel
    kernel.close()


@pytest.fixture()
def clock(monkeypatch: pytest.MonkeyPatch):
    """The agent's clock, to be put forward."""
    ahead = [0.0]
    real = time.perf_counter
    shown = SimpleNamespace(**{n: getattr(time, n) for n in dir(time) if not n.startswith("_")})
    shown.perf_counter = lambda: real() + ahead[0]
    monkeypatch.setattr(agent_policy, "time", shown)
    from kvlink.studio import coding_tools

    monkeypatch.setattr(coding_tools, "time", shown)
    return ahead


def after(ahead: list[float], seconds: float, answer: str):
    def say() -> str:
        ahead[0] += seconds
        return answer

    return say


def told(sent: list[list[dict]], at: int = -1) -> str:
    return "\n".join(str(m.get("content") or "") for m in sent[at])


def test_a_long_run_goes_on_and_hears_nothing_of_time(k, clock) -> None:
    sent = model(k, after(clock, 5_000, run("echo 1")), after(clock, 90_000, run("echo real-$((40+2))")), "Done.")
    done = turn(k)[1]
    assert done["ok"] and not done["timed_out"] and done["timeout_s"] is None and done["final_text"] == "Done."
    assert "real-42" in told(sent) and "remaining in this turn" not in told(sent) and "time for this request" not in told(sent)


def test_the_setting_is_a_limit_and_then_the_note_comes(k, clock) -> None:
    k.update_studio_config({"agent_minutes": 10})
    sent = model(k, after(clock, 500, run("echo 1")), "I sum up.")
    done = turn(k)[1]
    assert "remaining in this turn" in told(sent) and done["timeout_s"] == 600 and done["ok"]
    model(k, after(clock, 700, run("echo 1")), "never read")
    events, done = turn(k)
    assert done["timed_out"] and any(e == "timeout" and p["timeout_s"] == 600 for e, p in events)
    k.update_studio_config({"agent_minutes": 0})
    model(k, after(clock, 700, run("echo 1")), "Done.")
    assert turn(k)[1]["ok"]


def test_who_names_a_time_gets_it(k, clock) -> None:
    model(k, after(clock, 50, run("echo 1")), "never read")
    assert turn(k, timeout_s=40)[1]["timed_out"]


def test_none_as_shipped_and_no_highest() -> None:
    field = FIELD_BY_KEY["agent_minutes"]
    assert field.validate(1.5) == 1.5 and "Empty or 0: no limit." in field.description and "not with its older agent" in field.description
    with pytest.raises(ValueError):
        field.validate(10**400)
    assert field.default == 0 and field.validate(100_000) == 100_000 and field.group == "agent"
    with pytest.raises(ValueError):
        field.validate(-1)


def test_a_command_ends_by_its_own_time_and_the_agent_goes_on(k) -> None:
    sent = model(k, call("run_command", command="echo begun; sleep 600", timeout=8), "It hung.")
    done = turn(k)[1]
    assert "Ended by KVDeck after 8 s, the time that you gave" in told(sent) and "begun" in told(sent) and done["ok"] and done["wall_s"] < 120


def test_a_time_that_no_system_can_wait_for(k) -> None:
    assert CodingToolbox(k, auto_approve_commands=True).run_command(command="echo 1", timeout=10**15)["ok"]


def test_stop_ends_a_command_without_end(k) -> None:
    model(k, call("run_command", command="touch began; sleep 600", timeout=86_400), "never read")

    def stop() -> None:
        while not (k.workspace_root / "began").exists():
            time.sleep(0.05)
        k.abort_coding_agent()

    threading.Thread(target=stop, daemon=True).start()
    done = turn(k)[1]
    assert done["aborted"] and done["wall_s"] < 60


@pytest.mark.parametrize("limit, most", [(None, SILENT_S), (60.0, 60.0), (100_000.0, SILENT_S)])
def test_a_silent_server_is_not_waited_for_without_end(k, limit, most: float) -> None:
    asked: list[float] = []

    def stream(timeout_s: float = 0.0, **kwargs):
        asked.append(timeout_s)
        yield {"type": "content", "delta": "Done."}
        yield {"type": "done", "finish_reason": "stop"}

    k.adapter.stream_completion = stream
    list(CodingAgentRunner(k, timeout_s=limit).run("Look"))
    assert most - 5 < asked[0] <= most


def test_a_question_that_nobody_answers_does_not_hold_the_run(k, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    assert inspect.signature(type(k).request_tool_approval_blocking).parameters["timeout_s"].default == 900.0
    waited: list[float] = []
    monkeypatch.setattr("kvlink.studio.stopping.wait", lambda event, seconds: waited.append(seconds) or False)
    k.update_studio_config({"agent_commands": "ask"})
    sent = model(k, run("touch x"), "I could not run it.")
    done = turn(k, auto_approve_commands=False, interactive_approvals=True)[1]
    assert 900.0 in waited and "Nobody answered" in told(sent) and done["ok"]


def silent_but_there(seconds: float):
    """A model server that keeps the line open with empty lines and never says a word."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_) -> None: ...

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"data": [{"id": "m"}]}')

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            end = time.monotonic() + seconds
            try:
                while time.monotonic() < end:
                    self.wfile.write(b": keep\n\n")
                    self.wfile.flush()
                    time.sleep(0.1)
            except OSError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.mark.parametrize("kind", ["OpenAIFallbackAdapter", "HeliosAdapter", "LlamaCppAdapter"])
def test_the_limit_ends_a_run_at_a_server_that_only_keeps_the_line_open(tmp_path: Path, kind: str) -> None:
    from kvlink.studio import adapters, llama_adapter

    server = silent_but_there(90)
    k = studio(tmp_path, {"a.txt": "a\n"})
    try:
        k.adapter = getattr(adapters, kind, None) and getattr(adapters, kind)(base_url=f"http://127.0.0.1:{server.server_port}") or getattr(llama_adapter, kind)(base_url=f"http://127.0.0.1:{server.server_port}")
        done = turn(k, timeout_s=3)[1]
        assert done["timed_out"] and done["wall_s"] < 45
    finally:
        k.close()
        server.shutdown()


def test_a_question_waits_as_long_with_a_limit_and_that_time_does_not_count(k, clock, monkeypatch: pytest.MonkeyPatch) -> None:
    waited: list[float] = []

    def nobody(event, seconds: float) -> bool:
        waited.append(seconds)
        clock[0] += seconds
        return False

    monkeypatch.setattr("kvlink.studio.stopping.wait", nobody)
    k.update_studio_config({"agent_commands": "ask", "agent_minutes": 1})
    model(k, run("touch x"), "I could not run it.")
    done = turn(k, auto_approve_commands=False, interactive_approvals=True)[1]
    assert 900.0 in waited and done["ok"] and not done["timed_out"]


def test_the_time_a_question_waited_does_not_count_for_what_follows_either(k) -> None:
    runner = CodingAgentRunner(k, timeout_s=60)  # a second try, and what the person wrote meanwhile, go by this
    runner.toolbox.waited_s = 900.0
    assert not runner.time_is_up(time.perf_counter() - 930) and runner.time_is_up(time.perf_counter() - 961)
    assert not CodingAgentRunner(k).time_is_up(time.perf_counter() - 10**6)


def test_who_cuts_at_the_end_of_the_time_goes_with_the_request(k) -> None:
    model(k, run("echo 1"), "Done.")
    assert turn(k, timeout_s=5_000)[1]["ok"]
    until(lambda: not [t for t in threading.enumerate() if t.name == "end-of-time"], 60)


def test_the_first_ctrl_c_ends_a_single_question_at_a_server_that_only_keeps_the_line_open(tmp_path: Path) -> None:
    from kvlink.os_core.studio_agent import StudioAgent

    server = silent_but_there(90)
    seed = studio(tmp_path, {"a.txt": "a\n"})
    agent = StudioAgent(seed.workspace_root, OpenAIFallbackAdapter(base_url=f"http://127.0.0.1:{server.server_port}"), keep=False)
    pressed: list[float] = []

    def press() -> None:
        until(lambda: (runner := agent.kernel._active_coding_runners.get(agent.tid)) is not None and runner._answer._sockets, 60)
        pressed.append(time.monotonic())
        os.kill(os.getpid(), signal.SIGINT)

    before = signal.signal(signal.SIGINT, signal.default_int_handler)  # a runner in the background passes on that it is ignored
    try:
        threading.Thread(target=press, daemon=True).start()
        with pytest.raises(KeyboardInterrupt):
            list(agent.run_agent_loop("Look", max_tokens=65_536))
        assert time.monotonic() - pressed[0] < 45
        assert agent.kernel.threads[agent.tid]["turns"][-1]["receipt"]["stopped"] == {"files": []}
    finally:
        signal.signal(signal.SIGINT, before)
        agent.close()
        seed.close()
        server.shutdown()


# --- KVDeck is closed ---


def test_closing_during_a_pause_ends_the_run_and_keeps_it(studios, server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(round_notes.Circles, "pause", staticmethod(lambda told, took_s: 300.0))
    s = studios(OpenAIFallbackAdapter(base_url=server.url))
    server.scripts = [[("text", "I look once more. "), ("call", "run_command", {"command": "cat words.py"}), ("end",)]] * 9
    q = run_agent(s, "Look", auto_approve_commands=True)
    until(lambda: [1 for e, d in q.events if d.get("action") == "in_circles"], 60)
    s.http.shutdown()
    q.end(60)
    (kept,) = next(iter(s.kernel.threads.values()))["turns"]
    assert kept["assistant"].endswith("I look once more.") and kept["receipt"]["stopped"] == {"files": [], "ended": True}, "the page then says that KVDeck was closed"


def test_closing_while_the_model_writes_does_not_blame_the_server(studios, server) -> None:  # noqa: F811
    s = studios(OpenAIFallbackAdapter(base_url=server.url))
    server.scripts = [[("text", "I look."), ("hold",)]]
    q = run_agent(s, "Look")
    assert server.holding.wait(60)
    until(lambda: "token" in [e for e, _ in q.events], 60)
    s.http.shutdown()
    q.end(60)
    (kept,) = next(iter(s.kernel.threads.values()))["turns"]
    assert kept["assistant"] == "I look." and kept["receipt"]["stopped"]["ended"]


def test_closing_during_a_long_look_at_a_terminal_too(studios, server) -> None:  # noqa: F811
    s = studios(OpenAIFallbackAdapter(base_url=server.url))
    look = [("call", "terminal", {"wait": 600}), ("end",)]
    server.scripts = [[("text", "I start it. "), ("call", "terminal", {"type": "sleep 1000", "wait": 0}), ("end",)], look, look, look]
    q = run_agent(s, "Look", auto_approve_commands=True)
    until(lambda: [1 for e, d in q.events if e == "tool_call" and d["arguments"].get("wait") == 600], 60)
    s.http.shutdown()
    q.end(60)
    (kept,) = next(iter(s.kernel.threads.values()))["turns"]
    assert kept["assistant"] == "I start it." and kept["receipt"]["stopped"]["ended"]
    s.kernel.close()


# --- the ways by which a person starts a run ---


def test_the_address_of_the_page_names_no_time(studios, server) -> None:  # noqa: F811
    s = studios(OpenAIFallbackAdapter(base_url=server.url))
    server.scripts = [[("text", "One."), ("end",)]] * 3
    assert run_agent(s, "First?").end()["timeout_s"] is None
    s.kernel.update_studio_config({"agent_minutes": 1.5})
    assert run_agent(s, "And now?").end()["timeout_s"] == 90


def test_the_agent_in_the_terminal_names_no_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvlink.os_core.studio_agent import StudioAgent

    seed = studio(tmp_path, {"a.txt": "a\n"})
    agent = StudioAgent(seed.workspace_root, seed.adapter, keep=False)
    seen: list[object] = []
    real = agent.kernel.run_coding_agent_turn

    def run_turn(prompt, **how):
        seen.append(how.get("timeout_s"))
        yield from real(prompt, **how)

    monkeypatch.setattr(agent.kernel, "run_coding_agent_turn", run_turn)
    try:
        model(agent.kernel, "Done.")
        list(agent.run_agent_loop("Look", max_tokens=65_536))
    finally:
        agent.close()
        seed.close()
    assert seen == [None]


# --- going in circles ---


@pytest.fixture()
def rests(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """How long KVDeck would have waited between two rounds, without waiting."""
    out: list[float] = []
    monkeypatch.setattr(CodingAgentRunner, "_rest", lambda self, seconds, until: out.append(seconds))
    return out


def circle(events) -> list[dict]:
    return [d for e, d in events if e == "context_relief" and d.get("action") == "in_circles"]


@pytest.mark.parametrize("same", [call("read_file", path="a.txt"), run("cat a.txt"), call("terminal", terminal="no such one"), run("(exit 1)")])  # a command takes another time each time
def test_who_repeats_itself_is_told_and_waits_longer_and_longer_but_goes_on(k, rests, same: str) -> None:
    sent = model(k, *[same] * 31, "Done.")
    events, done = turn(k)
    assert done["ok"] and done["final_text"] == "Done." and len(sent) == 32
    assert round_notes.IN_CIRCLES in told(sent, 3) and round_notes.IN_CIRCLES not in told(sent, 2) and told(sent).count(round_notes.IN_CIRCLES) == 1
    assert not any(rests[:20]) and rests[21] < rests[24] < rests[26] <= round_notes.LONGEST_PAUSE_S and len(rests) == 29
    line = circle(events)
    assert len(line) == 29 and [d["first"] for d in line] == [True] + [False] * 28 and "waits" not in line[12]["honest_label"] and "Stop ends it" in line[-1]["honest_label"] and "waits" in line[-1]["honest_label"]


def test_a_matched_trial_hears_nothing_and_does_not_wait(k, rests) -> None:
    """Both sides of it get the same words, and none of KVDeck's own."""
    sent = model(k, *[call("read_file", path="a.txt")] * 6, "Done.")
    events = list(CodingAgentRunner(k, trial_id="t", auto_approve_commands=True).run("Look"))
    assert len(sent) == 7 and round_notes.IN_CIRCLES not in told(sent) and not circle(events) and not rests


def test_two_in_turn_are_a_circle_too(k, rests) -> None:
    sent = model(k, *[run("cat a.txt"), run("echo 1")] * 4, "Done.")
    turn(k)
    assert round_notes.IN_CIRCLES in told(sent)


def test_a_command_that_repairs_one_place_each_time(k, rests) -> None:
    (k.workspace_root / "calc.py").write_text("bad\n" * 9)
    sent = model(k, *[run("sed -i '0,/bad/s//good/' calc.py")] * 9, "Done.")
    events, done = turn(k)
    assert (k.workspace_root / "calc.py").read_text() == "good\n" * 9 and done["ok"] and not circle(events) and not rests


def test_the_whole_result_counts(k, rests) -> None:
    count = k.workspace_root.parent / "count.py"  # outside of the project, so no file of it changes
    count.write_text("import pathlib\np = pathlib.Path(__file__).with_name('n')\nn = int(p.read_text()) if p.exists() else 90\np.write_text(str(n - 1))\nprint('the same words ' * 400, 'ERRORS LEFT', n, 'and more ' * 800)\n")
    sent = model(k, *[run(f"{sys.executable} {count}")] * 6, "Done.")
    events, done = turn(k)
    assert not circle(events) and len(sent) == 7
    out = "x" * 5_000
    circles = round_notes.Circles()
    assert [circles.after_round([("run_command", {}, out + str(n))], False, 0.0) for n in range(6)] == [0] * 6
    assert [circles.after_round([("run_command", {}, out)], False, 0.0) for _ in range(5)] == [0, 0, 1, 2, 3]


def test_the_word_is_forgotten_when_something_new_came(k, rests) -> None:
    sent = model(k, *[run("cat a.txt")] * 4, run("echo new"), *[run("cat a.txt")] * 2, "Done.")
    events, done = turn(k)
    assert told(sent).count(round_notes.IN_CIRCLES) == 2 and rests[-1] == 0 and done["ok"]
    assert "" in [d["honest_label"] for d in circle(events)], "the line on the page goes away"


def test_who_sleeps_in_the_command_does_not_wait_twice() -> None:
    assert [round_notes.Circles.pause(n, 0.0) for n in range(20, 30)] == [0, 1, 2, 4, 8, 16, 32, 60, 60, 60]
    assert round_notes.Circles.pause(28, 60.0) == 0 and round_notes.Circles.pause(28, 45.0) == 15 and round_notes.Circles.pause(5_000, 0.0) == 60


def test_ten_runs_that_were_asked_for_do_not_wait(k, rests) -> None:
    """"Run the tests ten times, are they flaky?" took a minute longer with a real model when the pauses began after the third round."""
    model(k, *[run("(echo 1 failed; exit 1)")] * 10, "Not flaky.")
    assert turn(k)[1]["final_text"] == "Not flaky." and len(rests) == 8 and not any(rests)


def test_only_after_three_days_without_anything_new_it_ends(k, rests, monkeypatch: pytest.MonkeyPatch) -> None:
    ahead, real = [0.0], time.time
    monkeypatch.setattr(agent_policy.time, "time", lambda: real() + ahead[0])

    def later(hours: float):
        def say() -> str:
            ahead[0] += hours * 3600
            return run("cat a.txt")
        return say

    sent = model(k, *[later(0)] * 4, later(70), later(3), "never asked for")
    done = turn(k)[1]
    assert len(sent) == 6 and not done["ok"] and done["failure_reason"] == last_step.SAME and "three days" in done["final_text"] and "go on" in done["final_text"]


def test_stop_a_message_and_the_limit_end_the_pause(k) -> None:
    runner = CodingAgentRunner(k)
    began = time.perf_counter()
    runner._rest(600.0, time.perf_counter() + 0.2)
    runner.mailbox.put("Do something else")
    runner._rest(600.0, None)
    runner.mailbox.take()
    threading.Timer(0.3, runner.abort).start()
    runner._rest(600.0, None)
    assert time.perf_counter() - began < 60


# --- the terminal ---


def test_a_look_waits_for_news_and_an_ended_terminal_says_so(k) -> None:
    from kvlink.studio import agent_shell

    box = CodingAgentRunner(k, auto_approve_commands=True).toolbox
    said = agent_shell.use(box, type="echo real-$((40+1)); until [ -e go ]; do sleep 0.1; done; echo real-$((40+2))", wait=1)["raw_text"]
    while "real-41" not in said:
        said += agent_shell.use(box, wait=10)["raw_text"]
    agent_shell.use(box, wait=0)
    began = time.perf_counter()
    assert "nothing new" in agent_shell.use(box, wait=2)["raw_text"] and time.perf_counter() - began >= 1.9
    threading.Timer(0.5, (k.workspace_root / "go").touch).start()
    assert "real-42" in agent_shell.use(box, wait=60)["raw_text"]
    agent_shell.use(box, type="exit", wait=30)
    began = time.perf_counter()
    while "nothing more will come: this terminal has ended" not in (said := agent_shell.use(box, wait=30)["raw_text"]) and "If you had one, it has ended" not in said:
        assert time.perf_counter() - began < 60, said  # its last words come first, and it is on the list for a moment longer


def looks(box: CodingToolbox, line: str, wait: float) -> list[tuple[str, float]]:
    """What each look brings, with its seconds, until nothing runs any more."""
    from kvlink.studio import agent_shell

    out, said = [], agent_shell.use(box, type=line, wait=0.5)
    while said["state"] == "busy":
        began = time.perf_counter()
        said = agent_shell.use(box, wait=wait)
        out.append((said["raw_text"], time.perf_counter() - began))
    return out


def test_a_build_that_prints_is_waited_for_in_one_look(k) -> None:
    box = CodingAgentRunner(k, auto_approve_commands=True).toolbox
    seen = looks(box, "sleep 2; for i in $(seq 30); do echo line-$i; sleep 0.1; done; echo real-$((40+2))", wait=300)
    assert len(seen) == 1 and "line-30" in seen[0][0] and "real-42" in seen[0][0] and seen[0][1] < 200


@pytest.mark.parametrize("line", ["sleep 2; echo real-$((40+2)); sleep 1000", "sleep 2; read -p real-$((40+2)) answer"])
def test_who_waits_for_a_server_or_a_question_does_not_wait_to_the_end(k, line: str) -> None:
    """Both say something and then nothing. So the look comes back when it has been silent for a tenth of the time."""
    from kvlink.studio import agent_shell

    box = CodingAgentRunner(k, auto_approve_commands=True).toolbox
    agent_shell.use(box, type=line, wait=0.5)
    began = time.perf_counter()
    said = agent_shell.use(box, wait=60)
    assert "real-42" in said["raw_text"] and said["state"] == "busy" and time.perf_counter() - began < 50


def test_stop_and_the_limit_end_a_look(k) -> None:
    from kvlink.studio import agent_shell

    box = CodingAgentRunner(k, auto_approve_commands=True).toolbox
    agent_shell.use(box, type="sleep 1000", wait=1)
    began = time.perf_counter()
    box.turn_s, box.turn_deadline = 0.0, time.perf_counter() + 1
    agent_shell.use(box, wait=100)
    assert 0.5 < time.perf_counter() - began < 80
    box.turn_deadline, began = None, time.perf_counter()
    threading.Timer(0.5, box.stop).start()
    agent_shell.use(box, wait=100)
    assert time.perf_counter() - began < 80


# --- the comparison ---


@pytest.mark.parametrize("minutes, named, seconds", [(0, None, coding_ab.MATCHED_TIMEOUT_S), (5, None, 300.0), (5, 45, 45.0)])
def test_both_sides_of_a_comparison_have_the_same_clock(k, minutes: int, named, seconds: float) -> None:
    k.update_studio_config({"agent_minutes": minutes})
    coord = coding_ab.CodingABCoordinator(k)
    try:
        for side in ("left", "right"):
            with patch.object(coord, f"_run_{side}_lane", return_value=iter([("done", {"ok": True})])) as lane:
                list(coord.run_ab_turn("Look", target=side, timeout_s=named))
            assert lane.call_args.kwargs["timeout_s"] == seconds
    finally:
        coord.close()


def test_the_pages_send_no_time_of_their_own() -> None:
    root = Path(__file__).resolve().parents[1]
    said = subprocess.run(["node", "--input-type=module", "-e", (
        f"import {{ serializeAbRun }} from '{root}/studio_v2/modules/sdk_serializers.js';"
        "console.log(serializeAbRun({prompt: 'x'}).timeout_s, serializeAbRun({prompt: 'x', timeoutS: 45}).timeout_s)")], capture_output=True, text=True)
    if said.returncode:
        pytest.skip("no node here, or one that cannot load the page's modules")
    assert said.stdout.split() == ["null", "45"]
    assert "timeoutS = 900" not in (root / "studio" / "studio-sdk.js").read_text()


def test_the_row_on_the_settings_page() -> None:
    if shutil.which("node") is None:
        pytest.skip("no node here")
    root = Path(__file__).resolve().parents[1]
    said = subprocess.run(["node", str(root / "tests" / "agent_limit_row.mjs"), str(root)], capture_output=True, text=True, timeout=60)
    assert said.returncode == 0, said.stderr


def test_the_line_about_a_circle_has_a_place_of_its_own_and_goes() -> None:
    if shutil.which("node") is None:
        pytest.skip("no node here")
    root = Path(__file__).resolve().parents[1]
    page = """const [{ agentEvent }, { circleLine }] = await Promise.all(process.argv.slice(1).map((f) => import(f)));
      const come = (action, honest_label) => agentEvent("context_relief", { action, honest_label });
      console.log(JSON.stringify([come("in_circles", "It repeats."), come("left_out", "Left out."), come("in_circles", ""),
        circleLine({ streaming: true, circle: "It repeats." }), circleLine({ streaming: false, circle: "It repeats." }), circleLine({ streaming: true })]));"""
    files = [(root / "studio_v2/modules" / f).as_uri() for f in ("api_client.js", "live_answer.js")]
    said = subprocess.run(["node", "--input-type=module", "-e", page, *files], capture_output=True, text=True, timeout=60)
    assert said.returncode == 0, said.stderr
    assert json.loads(said.stdout) == [[["circle", {"text": "It repeats."}]], [["card_full", {"text": "Left out."}]], [["circle", {"text": ""}]], "It repeats.", "", ""]
    app = (root / "studio_v2" / "app.js").read_text()
    assert 'evName === "circle"' in app and "assistantTurn.circle = payload.text" in app and "${cardLine}${circle}" in app


def test_the_page_says_when_nothing_comes() -> None:
    if shutil.which("node") is None:
        pytest.skip("no node here")
    root = Path(__file__).resolve().parents[1]
    page = """const { heard, waitLine } = await import(process.argv[1]);
      const t = { streaming: true, doing: "think" }, out = [];
      heard(t, false, 1000); out.push(waitLine(t, 60000), waitLine(t, 200000));
      out.push(waitLine(t, 200000, 1));                 // a question is open
      heard(t, true, 1000); out.push(waitLine(t, 900000)); // a command runs
      heard(t, false, 900000); out.push(waitLine(t, 901000));
      console.log(JSON.stringify(out));"""
    said = subprocess.run(["node", "--input-type=module", "-e", page, (root / "studio_v2/modules/live_answer.js").as_uri()], capture_output=True, text=True, timeout=60)
    assert said.returncode == 0, said.stderr
    first, quiet, asks, runs, again = json.loads(said.stdout)
    assert first == again == "" and runs == "This step is running · 14 min 59 s" and "Nothing has come from the model server since" in quiet and "3 min 19 s" in quiet and "Stop ends it" in quiet and "question" in asks
    assert "heardAt: Date.now(), runs: false" in (root / "studio_v2" / "app.js").read_text(), "from the question on"
    assert 'onHeard: (name) => heard(assistantTurn, name === "tool_call")' in (root / "studio_v2" / "app.js").read_text()
