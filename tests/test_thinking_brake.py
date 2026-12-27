"""Thinking that repeats itself for ever is ended by the server, and the person is told.

Real kernel, real `kvdeck chat`, and a pretended model server that sends what our Flare sends: nobody asked, it repeats itself up to the
limit and never answers; asked with `nudge_close_think`, it ends the thinking and answers. The last chunk says that it did.
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.os_core import cli
from kvlink.studio import first_place
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.config_registry import RuntimeConfigStore, workspace_config_path
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.talk_place import TalkPlace

ROOT = Path(__file__).resolve().parents[1]
LINE = "The model repeated itself, so its thinking was ended after 24,576 tokens; the answer rests on what it had until then."
CALL = '<tool_call>{"name": "read_file", "arguments": {"path": "calc.py"}}</tool_call>'
CIRCLE = "So it is a sum. "


class Flare:
    def __init__(self) -> None:
        self.asked: list[dict[str, Any]] = []
        self.circles = True
        self.at = 24_576
        self.learned = False  # the rule that also reports at once, in the middle of the thinking
        self.says: list[str] = []
        me = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def answer(self, code: int, text: str) -> None:
                self.send_response(code)
                self.send_header("Content-Length", str(len(text.encode())))
                self.end_headers()
                self.wfile.write(text.encode())

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    return self.answer(200, '{"data": [{"id": "qwen4", "owned_by": "local", "flare": {"core_parameters": {}}}]}')
                self.answer(404, "{}")

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path != "/v1/chat/completions":
                    return self.answer(200, '{"ok": true, "n_tokens": 64, "n_pages": 1, "extract_ms": 1.0, "checkpoint_id": "c", "total_tokens": 64, "total_pages": 1}')
                me.asked.append(body)
                if body.get("loop_breaker_mode", "off") not in ("off", "soft_nudge", "nudge_close_think"):
                    return self.answer(400, '{"error": {"message": "loop_breaker_mode must be \\"off\\", \\"soft_nudge\\", or \\"nudge_close_think\\""}}')
                self.answer(200, "".join(f"data: {json.dumps(r)}\n\n" for r in me.rows(body)) + "data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def rows(self, body: dict[str, Any]) -> Iterator[dict[str, Any]]:
        def delta(**words: str) -> dict[str, Any]:
            return {"choices": [{"index": 0, "delta": words, "finish_reason": None}]}

        def figures(mode: str, triggered: bool, tokens: int) -> dict[str, Any]:
            source = ("learned_micro_mlp" if self.learned else "deterministic_ngram") if triggered else None
            return {"p_loop": 0.97, "peak_p_loop": 0.97, "consec_hits": 12, "triggered": triggered, "source": source, "mode": mode, "profile": "python",
                    "reasoning_tokens": tokens, "phase1_nov8_2k": 0.8, "phase1_h20_2k": None, "wait_governor_applied": 0, "wait_governor_spared_high_conf": 0}

        mode, wants_figures = body.get("loop_breaker_mode", "off"), body.get("include_loop_telemetry")
        ends = self.circles and mode == "nudge_close_think"
        for _ in range(6 if self.circles else 1):
            yield delta(reasoning_content=CIRCLE)
        if wants_figures:
            yield {"choices": [], "kvlink_loop": figures(mode, ends and self.learned, self.at if ends and self.learned else 12_288)}
        if self.circles and not ends:
            yield {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
            last: dict[str, Any] = {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 262_144}}
        else:
            if ends:
                yield delta(reasoning_content="\nI am repeating myself; stopping reasoning to give the final answer now.\n")
            yield delta(content=self.says.pop(0) if self.says else "It adds.")
            yield {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            last = {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 24_700}}
        if wants_figures:
            last["kvlink_loop"] = figures("off" if ends else mode, ends, self.at if self.circles else 5)  # it fires once, and is off from then on
        yield last

    def modes(self) -> set[Any]:
        got, self.asked = {b.get("loop_breaker_mode") for b in self.asked}, []
        return got


@pytest.fixture()
def flare() -> Iterator[Flare]:
    made = Flare()
    yield made
    made.server.shutdown()
    made.server.server_close()


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in ("KVDECK_CHAT_AGENT", "KVDECK_TALKS", "KVDECK_SIDECAR_URL", "KVLINK_STATE_DIR", "XDG_STATE_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(name, raising=False)
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    return folder


def studio(ws: Path, flare: Flare) -> StudioKernel:
    return StudioKernel(ws, adapter=HeliosAdapter(base_url=flare.url), guardrails=GuardrailsEngine(ws))


def terminal(ws: Path, flare: Flare, *words: str) -> str:
    out = io.StringIO()
    assert cli.main(["chat", "--workspace", str(ws), "--backend", flare.url, "-p", *words], stdin=io.StringIO(""), stdout=out) == 0
    return out.getvalue()


def chat(k: StudioKernel, **options: Any) -> list[tuple[str, dict[str, Any]]]:
    return list(k.stream_chat("What does calc.py do?", **{"enable_tools": False, **options}))


def kept(k: StudioKernel) -> dict[str, Any]:
    return k.threads[k.active_thread_id]["turns"][-1]


def every_way(k: StudioKernel, ws: Path, flare: Flare, monkeypatch: pytest.MonkeyPatch) -> dict[str, set[Any]]:
    """What the server is asked for, by whom."""
    got: dict[str, set[Any]] = {}
    chat(k)
    got["chat"] = flare.modes()
    list(k.run_coding_agent_turn("What does calc.py do?", max_rounds=2))
    got["coding agent"] = flare.modes()
    k.mount_file("calc.py")
    lanes = [{"id": f"lane{i}", "label": f"lane{i}", "brick_ids": [b["id"] for b in k.active_bricks]} for i in range(2)]
    k.run_swarm_fanout("What does calc.py do?", lanes)
    got["lanes"] = flare.modes()
    first_place.ask(k.adapter, "qwen4", [{"role": "user", "content": "WORK or TALK?"}])
    got["small question"] = flare.modes()
    k.close()
    terminal(ws, flare, "What does calc.py do?")
    got["terminal"] = flare.modes()
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "old")
    terminal(ws, flare, "What does calc.py do?")
    got["older agent"] = flare.modes()
    return got


# --- who asks for it ---


def test_it_is_on_for_everybody_who_asks(ws: Path, flare: Flare, monkeypatch: pytest.MonkeyPatch) -> None:
    got = every_way(studio(ws, flare), ws, flare, monkeypatch)
    assert got == dict.fromkeys(got, {"nudge_close_think"}) and len(got) == 6


def test_off_is_off_for_everybody(ws: Path, flare: Flare, monkeypatch: pytest.MonkeyPatch) -> None:
    flare.circles = False
    k = studio(ws, flare)
    k.update_studio_config({"loop_breaker_mode": "off"})
    got = every_way(k, ws, flare, monkeypatch)
    assert got == dict.fromkeys(got, {"off"}) and len(got) == 6


# --- what the person is told ---


@pytest.mark.parametrize("learned", [False, True])
def test_the_chat_says_it_once_and_keeps_it(ws: Path, flare: Flare, learned: bool) -> None:
    flare.learned = learned
    k = studio(ws, flare)
    events = chat(k)
    assert [p["text"] for e, p in events if e == "repeated"] == [LINE]
    assert events[-1][1]["receipt"]["repeated"] == LINE and not events[-1][1]["receipt"]["cutoff"]
    assert kept(k)["assistant"] == "It adds."
    tid = k.active_thread_id
    k.close()
    again = studio(ws, flare)
    assert again.threads[tid]["turns"][-1]["receipt"]["repeated"] == LINE
    again.close()


@pytest.mark.parametrize("mode, circles", [("nudge", False), ("monitor", True), ("off", True)])
def test_nothing_is_said_if_nothing_was_ended(ws: Path, flare: Flare, mode: str, circles: bool) -> None:
    flare.circles = circles
    k = studio(ws, flare)
    k.set_loop_breaker_mode(mode)
    events = chat(k)
    assert "repeated" not in {e for e, _ in events} and "repeated" not in events[-1][1]["receipt"]
    assert bool(kept(k)["receipt"]["cutoff"]) == circles
    k.close()


def test_the_coding_agent_says_it_at_the_step_and_keeps_it(ws: Path, flare: Flare) -> None:
    flare.says = [CALL, "It adds."]
    k = studio(ws, flare)
    said = []
    for name, payload in k.run_coding_agent_turn("What does calc.py do?"):
        said.append((name, payload))
        if name == "tool_call":
            flare.circles = False  # only the first step went round in circles
    told = [(p["round"], p["text"], p["honest_label"]) for e, p in said if e == "context_relief" and p.get("action") == "repeated"]
    assert told == [(1, LINE, LINE)] and said[-1][1]["repeated"] == LINE
    assert kept(k)["receipt"]["repeated"] == LINE and kept(k)["assistant"] == "It adds."
    k.close()


def test_the_terminal_says_it(ws: Path, flare: Flare, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    out = terminal(ws, flare, "What does calc.py do?")
    assert "It adds." in out and (out + capsys.readouterr().err).count(LINE) == 1
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "old")
    out = terminal(ws, flare, "What does calc.py do?")
    assert "It adds." in out and (out + capsys.readouterr().err).count(LINE) == 1
    session = TalkPlace(ws).folder / "session.jsonl"
    assert "[thinking ended, it repeated itself] What does calc.py do?" in session.read_text()


# --- settings from before ---


def files(ws: Path) -> tuple[Path, Path]:
    config = workspace_config_path(ws)
    config.parent.mkdir(parents=True, exist_ok=True)
    return config, config.with_name(config.name.replace("config_", "runtime_"))


@pytest.mark.parametrize("saved, now", [("monitor", "nudge"), ("off", "off")])
def test_a_former_default_is_no_choice(ws: Path, flare: Flare, saved: str, now: str) -> None:
    config, runtime = files(ws)
    config.write_text(json.dumps({"loop_breaker_mode": saved, "second_reader": "on"}))
    runtime.write_text(json.dumps({"dpo_scale": 0.2, "loop_detector_profile": "auto", "loop_breaker_mode": saved, "context_mode": "kv_os"}))
    k = studio(ws, flare)
    assert (k.runtime_params["loop_breaker_mode"], k.adapter.loop_breaker_mode, k.config_store.get("loop_breaker_mode")) == (now, now, now)
    assert k.runtime_params["dpo_scale"] == 0.2 and k.config_store.get("second_reader") == "on"
    k.close()


def test_figures_only_can_still_be_chosen_and_stays(ws: Path, flare: Flare) -> None:
    k = studio(ws, flare)
    k.set_loop_breaker_mode("monitor")
    k.close()
    assert RuntimeConfigStore(files(ws)[0]).get("loop_breaker_mode") == "monitor"  # as `kvdeck chat` reads it
    again = studio(ws, flare)
    assert (again.runtime_params["loop_breaker_mode"], again.config_store.get("loop_breaker_mode")) == ("monitor", "monitor")
    again.close()


def test_off_from_the_older_page_counts_in_the_terminal(ws: Path, flare: Flare) -> None:
    """The older page wrote it into a file that only Studio read."""
    config, runtime = files(ws)
    runtime.write_text(json.dumps({"loop_breaker_mode": "off"}))
    studio(ws, flare).close()
    assert RuntimeConfigStore(config).get("loop_breaker_mode") == "off"
    k = studio(ws, flare)
    k.set_loop_breaker_mode("nudge")
    assert RuntimeConfigStore(config).get("loop_breaker_mode") == "nudge"
    k.close()


# --- the page ---


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_page_shows_it_as_a_step_of_the_agent() -> None:
    script = """const { agentEvent } = await import(process.argv[1]);
      console.log(JSON.stringify(agentEvent("context_relief", { action: "repeated", text: "It did.", honest_label: "It did." })));"""
    ran = subprocess.run(["node", "--input-type=module", "-e", script, (ROOT / "studio_v2/modules/api_client.js").as_uri()], capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr[-1500:]
    assert json.loads(ran.stdout) == [["step", {"text": "It did."}]]


def test_the_page_has_the_line_and_the_setting() -> None:
    app = (ROOT / "studio_v2/app.js").read_text()
    assert 'evName === "repeated"' in app and "t.receipt?.repeated || t.repeated" in app and "${repeatedLine}" in app
    modal = (ROOT / "studio_v2/modules/settings_modal.js").read_text()
    assert 'renderChoiceRow(host.querySelector("#set-loop-breaker-mode-row"), "loop_breaker_mode")' in modal and 'id="set-loop-breaker-mode-row"' in modal
    field = next(f for f in RuntimeConfigStore().snapshot()["schema"] if f["key"] == "loop_breaker_mode")
    assert field["default"] == "nudge" and field["label"] == "End thinking that repeats itself" and all(f"{c}: " in field["description"] for c in field["choices"])
