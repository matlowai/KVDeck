""""Unload X and load Y?" on the page: the question under its model, what is being done, and what came of it."""
from __future__ import annotations

import json
from typing import Any

from kvlink.studio.pipeline_topology import build_pipeline_topology
from test_load_in_studio import Studio, ports, studio  # noqa: F401
from test_loading import pid_of, place  # noqa: F401
from test_page_first_round import needs_node, node
from test_starts import until

ROWS = [
    {"id": "a", "model_id": "org/One", "backend_url": "http://127.0.0.1:1", "state": "runs", "ours": True, "stores": True},
    {"id": "b", "model_id": "org/Two", "backend_url": "http://127.0.0.1:2", "state": "off", "can_load": True, "seen": True},
    {"id": "c", "model_id": "org/Three", "backend_url": "http://127.0.0.1:3", "state": "off"},
]
QUESTION = {"row": "b", "token": "t", "title": "Unload One and load Two?", "lines": ["Your 3 loaded files are read again."], "yes": "Unload One, load Two", "no": "Keep One", "beside": "",
            "command": "llama-server -m '<x>.gguf'", "confirmed": False}


def menu(load: dict[str, Any], rows: list[dict[str, Any]] = ROWS) -> str:
    topology = {"brain": {"available_backbones": rows, "active": {"id": "a"}}}
    return node(f"""
      const {{ whoSectionHtml }} = await import("./studio_v2/modules/who_answers.js");
      const state = {{ topology: {json.dumps(topology)}, load: {json.dumps(load)}, studioState: {{ activeThreadId: "t", threads: [{{ id: "t" }}] }}, cloudProviders: {{}}, chatTurns: [] }};
      console.log(JSON.stringify(whoSectionHtml(state, "x")));""")


def line(now: dict[str, Any]) -> str:
    return node(f"""
      const {{ progressHtml }} = await import("./studio_v2/modules/load_model.js");
      console.log(JSON.stringify(progressHtml({{ load: {{ now: {json.dumps(now)} }} }})));""")


@needs_node
def test_the_question_stands_under_its_model() -> None:
    plain = menu({})
    assert plain.count("Can be loaded") == 1 and "load-box" not in plain and plain.count('data-load="unload"') == 1  # only what KVDeck has started is unloaded
    asked = menu({"asked": QUESTION})
    first, rest = asked.split('data-local-model="b"')
    under, after = rest.split('data-local-model="c"')
    assert "load-box" not in first + after and "Unload One and load Two?" in under and "Your 3 loaded files are read again." in under
    assert "llama-server -m &#39;&lt;x&gt;.gguf&#39;" in under or "llama-server -m '&lt;x&gt;.gguf'" in under
    assert "has not started it with this command before" in under and "<details>" not in under  # in full, not folded
    assert under.index('data-load="yes"') < under.index('data-load="no"') < under.index('data-load="forget"') and "beside" not in under
    known = menu({"asked": {**QUESTION, "confirmed": True, "beside": "Load Two beside it"}})
    assert "<details><summary>How it is started" in known and "before:" not in known and 'data-load-value="beside"' in known


@needs_node
def test_why_a_question_cannot_be_asked_stands_there_too() -> None:
    said = menu({"refused": {"row": "b", "text": "One runs.\nEnd it there."}})
    assert "<div>One runs.</div><div>End it there.</div>" in said and 'data-load="yes"' not in said


@needs_node
def test_with_no_model_running_the_menu_names_a_way() -> None:
    off = [{**r, "state": "off", "ours": False} for r in ROWS]
    assert "Choose one that can be loaded" in menu({}, off) and "Ollama" not in menu({}, off)
    assert "Ollama" in menu({}, [off[2]])
    assert "No local model runs" not in menu({}, [{**off[1], "state": "loads"}])


@needs_node
def test_the_buttons_fit_what_is_being_done() -> None:
    loads = line({"phase": "loads", "model": "org/Two", "old": "org/One", "seconds": 14.2, "line": "layer <7>", "can_cancel": True, "questions_wait": True})
    assert "Two is being loaded" in loads and ">14 s<" in loads and "layer &lt;7&gt;" in loads and 'data-load="cancel" data-load-value="loads"' in loads
    assert "is answered after that" in loads and "End it now" not in loads
    ends = line({"phase": "ends", "model": "org/Two", "old": "org/One", "ends": "org/One", "seconds": 131, "can_cancel": False, "questions_wait": True})
    assert "One is being unloaded" in ends and "2 min 11 s" in ends and 'data-load="end"' in ends and "Cancel" not in ends
    assert "is answered after that" not in line({"phase": "ends", "model": "", "old": "org/One", "ends": "org/One", "questions_wait": True})  # nobody is there after that
    waits = line({"phase": "waits_for_work", "model": "org/Two", "waits_for": "the coding agent is working", "can_cancel": True})
    assert "the coding agent is working" in waits and "Stop it now" in waits
    assert "One is being loaded again" in line({"phase": "back", "model": "org/Two", "old": "org/One"})
    said = line({"said": "Two was not loaded.\nOne answers again.", "ok": False})
    assert "<div>One answers again.</div>" in said and "Got it" in said and "Ask again" not in said
    assert line({}) == ""


@needs_node
def test_the_page_follows_from_the_yes_to_the_end() -> None:
    """`server` answers in this order; no clock and no page are needed."""
    got = node(r"""
      const { createLoadModel } = await import("./studio_v2/modules/load_model.js");
      async function round(news, presses = true) {
        const sent = [], out = { models: 0, loaded: 0, timers: 0 };
        const answers = [];
        const send = async (body) => { sent.push(body); return answers.shift() || { question: {}, state: {} }; };
        const state = {};
        const m = createLoadModel({ state, send, render() {}, models() { out.models += 1; }, loaded() { out.loaded += 1; }, stop() {},
          doc: { querySelectorAll: () => [], visibilityState: "visible" }, every: () => { out.timers += 1; return 1; }, never: () => { out.timers -= 1; } });
        if (presses) {
          answers.push({ question: { token: "T", title: "?", lines: ["a"] }, state: {} });
          await m.ask("b");
          const handlers = [];
          const doc = { addEventListener: (_, f) => handlers.push(f), querySelectorAll: () => [] };
          const pressed = createLoadModel({ state, send, render() {}, models() { out.models += 1; }, loaded() { out.loaded += 1; }, stop() {}, doc, every: () => { out.timers += 1; return 1; }, never: () => { out.timers -= 1; } });
          pressed.wire();
          answers.push({ question: {}, state: { phase: "checks", model: "Two" } });
          const btn = { dataset: { load: "yes", loadValue: "" } };
          handlers[0]({ target: { closest: () => btn } });
          await new Promise((r) => setTimeout(r, 20));
          out.running = [state.asked, out.timers];
          answers.push({ question: { token: "T2", title: "?", lines: ["b"] }, state: {} });
          await pressed.take(news);
          await new Promise((r) => setTimeout(r, 20));
        } else {
          m.take({ phase: "loads" });
          await m.take(news);
        }
        return { ...out, sent, asked: state.load.asked, said: state.load.now.said };
      }
      console.log(JSON.stringify([
        await round({ said: "Two answers.", ok: true, model: "Two" }),
        await round({ said: "", ok: false, again: "b", unload: false, why: "Somebody new uses it." }),
        await round({ said: "", ok: false, again: "b", unload: false, why: "Somebody new uses it." }, false)]));""")
    done, again, other = got
    assert done["sent"][:2] == [{"ask": "b", "unload": False}, {"yes": "T", "beside": False}] and done["running"][1] == 1 and done["timers"] == 0
    assert done["loaded"] == 1 and done["models"] == 1 and done["said"] == "Two answers." and done["asked"] is None
    assert again["asked"]["token"] == "T2" and again["asked"]["lines"] == ["Somebody new uses it.", "b"] and again["loaded"] == 0
    assert other["asked"] is None and {"ask": "b", "unload": False} not in other["sent"]  # another window does not ask, or the token of the first would be worth nothing


@needs_node
def test_a_question_without_an_answer_names_what_can_be_loaded() -> None:
    said = node("""
      const { troubleOf } = await import("./studio_v2/modules/trouble.js");
      console.log(JSON.stringify([troubleOf("Connection refused", { server: "S", loadable: ["Two", "Three"] }).text, troubleOf("Connection refused", { server: "S" }).text]));""")
    assert "KVDeck can load Two or Three: choose it under the model's name" in said[0] and "Start one" in said[1]


def test_the_server_tells_how_far_it_is(studio: Studio, ports: dict[str, int], monkeypatch: Any) -> None:  # noqa: F811
    studio.go("one")
    work = studio.kernel.local_work.begin("the coding agent is working")
    studio.post({"yes": studio.ask_for("two")["token"]})
    until(lambda: studio.post({})[1]["state"].get("phase") == "waits_for_work")
    now = studio.post({})[1]["state"]
    assert now["waits_for"] == "the coding agent is working" and now["can_cancel"] and not now["questions_wait"] and 0 <= now["seconds"] < 30
    work.over()
    until(lambda: studio.post({})[1]["state"].get("phase") == "loads")
    now = studio.post({})[1]["state"]
    assert now["questions_wait"]
    rows = {b["model_id"]: b for b in build_pipeline_topology(studio.kernel, None)["brain"]["available_backbones"]}
    assert rows["one"]["state"] == "off" and rows["one"]["can_load"]
    assert studio.kernel.loader.wait(60) and studio.post({})[1]["state"]["ok"] and pid_of(ports["two"])
    studio.said()
    studio.post({"seen": True})
    assert any(e[1].get("reason") == "loading" for e in studio.said())  # another window lets go of it too
