"""One list of the local models for page and terminal, and changing between them: at once, but never in the middle of a piece of work.

Imitated servers on this computer, as in `test_another_local_model`. No model, no card.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from kvlink.studio import local_work, servers
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.pipeline_topology import build_pipeline_topology
from test_another_local_model import INKLING, MOUNT, MUSE, QUESTION, QWEN, ask, chat, home, nobody, studio, to, ws  # noqa: F401


@pytest.fixture(autouse=True)
def own_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("KVLINK_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("KVDECK_BACKEND_URL", raising=False)


@pytest.fixture
def ports(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    def look(*homes: Any) -> None:
        monkeypatch.setattr(servers, "ports_here", lambda: [h.port for h in homes])
        monkeypatch.setattr("kvlink.os_core.backend_discovery.STANDARD_LOCAL_BACKEND_PROBES", tuple((h.port, "x", "") for h in homes))

    return look


def named_servers(*entries: dict[str, Any]) -> None:
    file = servers.settings_file()
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"servers": list(entries)}))


def menu(k: Any) -> list[dict[str, Any]]:
    return build_pipeline_topology(k, None, custom_backbones=k._custom_backbones, boot_backbone=k._boot_backbone,
                                   active_backbone_id=k._active_backbone_id)["brain"]["available_backbones"]


def until(true: Callable[[], Any], seconds: float = 20.0) -> None:
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "it did not come"
        time.sleep(0.02)


# --- the list ---


def test_the_list_says_what_runs_and_whether_files_are_stored(home: Any, ports: Any, nobody: str) -> None:
    a, b = home("flare", QWEN), home("text", "llama3.2:latest", "gemma4:27b", "nomic-embed-text:latest")
    ports(a, b)
    named_servers({"name": "Desk", "address": nobody, "model": INKLING}, {"name": "Cellar", "address": "http://192.168.99.99:8000", "model": MUSE})
    known = servers.Known()
    assert [r["state"] for r in known.rows()[0]] == ["not_asked"] * 2  # nobody is asked by the list itself
    known.look()
    rows = known.rows()[0]
    assert [(r["model_id"], r["state"], r["stores"], r["context_window"]) for r in rows] == [
        (INKLING, "off", None, None), (MUSE, "not_asked", None, None), (QWEN, "runs", True, 262_144),
        ("llama3.2:latest", "runs", False, 262_144), ("gemma4:27b", "runs", False, 262_144)]


def test_a_named_server_that_can_store_files_is_used_that_way(home: Any, studio: Any, ports: Any) -> None:
    a, b = home("flare", QWEN), home("flare", INKLING)
    ports()
    named_servers({"name": "Second card", "address": b.url, "id": "second"})
    k = studio(a)
    k.look_for_servers()
    assert [(r["model_id"], r["adapter"], r["name"]) for r in menu(k) if r["id"] == "second"] == [(INKLING, "helios", "Second card")]
    k.select_backend({"backbone_id": "second"})
    assert isinstance(k.adapter, HeliosAdapter) and ask(k) == f"I am {INKLING}." and len(b.engine.held) == 4


def test_the_person_may_say_that_files_go_as_text(home: Any, studio: Any, ports: Any) -> None:
    b = home("flare", INKLING)
    ports()
    named_servers({"address": b.url, "id": "plain", "adapter": "openai"})
    k = studio(home("flare", QWEN))
    k.select_backend({"backbone_id": "plain"})
    assert not isinstance(k.adapter, HeliosAdapter) and not b.engine.held


def test_two_models_of_one_server_are_two_and_the_chosen_one_answers(home: Any, studio: Any, ports: Any) -> None:
    b = home("text", "llama3.2", "gemma4:27b")
    ports(b)
    k = studio(home("flare", QWEN))
    k.look_for_servers()
    two = [r for r in menu(k) if r["backend_url"] == b.url]
    assert [r["model_id"] for r in two] == ["llama3.2", "gemma4:27b"]
    k.select_backend({"backbone_id": two[1]["id"]})
    ask(k)
    assert b.engine.chats[-1]["model"] == "gemma4:27b"
    assert k._active_backbone_id == two[1]["id"] and sum(r["backend_url"] == b.url for r in menu(k)) == 2


def test_a_model_that_the_server_does_not_have_is_not_chosen(home: Any, studio: Any) -> None:
    k = studio(home("flare", QWEN))
    with pytest.raises(ValueError, match="does not have gemma. It has: llama3.2. Nothing was changed"):
        to(k, home("text", "llama3.2"), model_id="gemma")
    assert ask(k) == f"I am {QWEN}."


def test_a_part_of_a_name_counts_from_the_beginning_of_a_word() -> None:
    rows = [{"model_id": m} for m in ("hf.co/maker/Llama-3.2-3B:latest", "deepseek-r1:14b", "gemma4:27b")]
    assert [[r["model_id"] for r in servers.find(rows, typed)] for typed in ("llama", "b", "r1", "27", "2")] == [
        ["hf.co/maker/Llama-3.2-3B:latest"], [], ["deepseek-r1:14b"], ["gemma4:27b"], ["deepseek-r1:14b"]]  # the last one is a number


# --- the click ---


def test_the_click_returns_at_once_and_the_files_are_read_afterwards(home: Any, studio: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = home("flare", QWEN), home("flare", INKLING)
    k, told = studio(a), []
    monkeypatch.setattr(k, "emit", lambda name, payload, *_, **__: told.append(payload.get("text", "")))
    to(k, b)
    assert not b.engine.held
    until(lambda: len(k._not_stored()) == 0 and len(b.engine.held) >= 4)
    until(lambda: any(t.startswith("The model has read your 3 files, in ") for t in told))
    n = len(b.engine.extracts)
    assert ask(k) == f"I am {INKLING}." and len(b.engine.extracts) == n and not b.engine.refused


def test_every_text_is_read_once_after_a_change(home: Any, studio: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two servers count tokens differently, so the comment that fills a file up to whole pages differs. A front from the first one would
    make the second one read everything before a file again, for every file."""
    a, b = home("flare", QWEN), home("flare", INKLING)

    def whole_pages(self: Any, text: str, system_prompt: Any = None) -> str:
        self.fits_pages = True
        return text + "\n#" + " x" * (3 if self.base_url == a.url else 5) + "\n"

    monkeypatch.setattr(HeliosAdapter, "whole_pages", whole_pages)
    read: list[tuple[str, str]] = []
    real = b.engine.post
    monkeypatch.setattr(b.engine, "post", lambda path, body: (read.append((body.get("primer_text") or "", body["body_text"])) if body.get("body_text") else None, real(path, body))[1])
    k = studio(a)
    ask(k)
    to(k, b)
    ask(k)
    assert len(read) == 4 and all(text.strip() in front for (_, text), (front, _) in zip(read, read[1:]))


def test_a_question_goes_before_the_reading(home: Any, studio: Any) -> None:
    a, b = home("flare", QWEN), home("flare", INKLING)
    k = studio(a)
    to(k, b)
    assert ask(k) == f"I am {INKLING}." and len(b.engine.held) == 4 and not b.engine.refused


def test_the_other_kvdecks_hear_that_the_server_was_left(home: Any, studio: Any) -> None:
    a, b = home("flare", QWEN), home("text", MUSE)
    one, two = studio(a), studio(a)
    to(one, b)
    two.close()
    assert not a.engine.held


def test_how_fast_a_server_reads_is_not_forgotten(home: Any, studio: Any) -> None:
    a, b = home("flare", QWEN), home("flare", INKLING)
    k = studio(a)
    k.adapter._note_reading(20_000, 1.0)
    speed = k.adapter.reading_speed()
    to(k, b)
    assert k.adapter.reading_speed() != speed
    to(k, a)
    assert k.adapter.reading_speed() == speed >= 20_000


# --- in the middle of something ---


def test_a_change_waits_for_work_in_several_steps_and_then_happens_by_itself(home: Any, studio: Any) -> None:
    a, b = home("flare", QWEN), home("flare", INKLING)
    k = studio(a)
    work = k.local_work.begin("the coding agent is working")
    said = to(k, b)
    assert said["waiting"] and said["waits_for"] == "the coding agent is working" and k.adapter.base_url == a.url
    change = build_pipeline_topology(k, None)["brain"]["change"]
    assert (change["model_id"], change["waits_for"]) == (INKLING, "the coding agent is working")
    with pytest.raises(local_work.AtWork):  # every other door too
        k.reconfigure_adapter(adapter_type="helios", base_url=b.url)
    work.over()
    until(lambda: k.adapter.base_url == b.url)
    assert build_pipeline_topology(k, None)["brain"]["change"] is None


def test_the_person_can_keep_the_model_or_stop_the_work(home: Any, studio: Any) -> None:
    a, b = home("flare", QWEN), home("flare", INKLING)
    k = studio(a)
    work = k.local_work.begin("the coding agent is working")
    to(k, b)
    k.give_up_change()
    work.over()
    time.sleep(0.2)
    assert k.adapter.base_url == a.url
    work = k.local_work.begin("the coding agent is working", lambda: work.over())
    to(k, b)
    k.local_work.stop()
    until(lambda: k.adapter.base_url == b.url)


def test_an_answer_with_tools_is_work_until_its_end_and_one_without_only_until_it_is_asked(home: Any, studio: Any) -> None:
    k = studio(home("flare", QWEN))
    for tools in (True, False):
        answer = k.stream_chat([{"role": "user", "content": QUESTION}], enable_tools=tools)
        while next(answer)[0] != "content":
            pass
        assert bool(k.local_work.now()) is tools
        answer.close()
        assert not k.local_work.now()


def test_an_answer_that_nobody_reads_any_more_holds_nothing_up(home: Any, studio: Any) -> None:
    k = studio(home("flare", QWEN))
    work = k.local_work.begin("an answer is being written")
    assert k.local_work.now()
    del work
    assert not k.local_work.now()


def test_many_answers_and_many_changes_no_answer_gets_names_of_another_server(home: Any, studio: Any) -> None:
    a, b = home("flare", QWEN), home("flare", INKLING)
    k, broken, end = studio(a), [], time.monotonic() + 4

    def questions(tools: bool) -> None:
        while time.monotonic() < end:
            got = list(k.stream_chat([{"role": "user", "content": QUESTION}], enable_tools=tools, ephemeral=True))
            said = "".join(d.get("delta", "") for kind, d in got if kind == "content")
            if said not in (f"I am {QWEN}.", f"I am {INKLING}."):
                broken.append([g for g in got if g[0] == "error"] or got[-1:])

    asking = [threading.Thread(target=questions, args=(bool(i % 2),)) for i in range(4)]
    for t in asking:
        t.start()
    while time.monotonic() < end:
        to(k, b)
        time.sleep(0.05)
        to(k, a)
        time.sleep(0.05)
    for t in asking:
        t.join(60)
    assert not broken and not a.engine.refused and not b.engine.refused


# --- remembered ---


def test_the_choice_is_remembered_for_the_project_and_only_on_this_computer(home: Any, studio: Any, ws: Path) -> None:
    a, b = home("flare", QWEN), home("flare", INKLING)
    k = studio(a)
    to(k, b)
    assert servers.remembered(ws, k.state_dir) == ({"address": b.url, "adapter": "helios", "model": INKLING}, "")
    assert servers.remembered(ws.parent, k.state_dir) == ({}, "")
    servers.remember(ws, "http://192.168.99.99:8000", "openai", MUSE, k.state_dir)
    assert servers.remembered(ws, k.state_dir) == ({}, "")


def test_a_remembered_server_that_is_off_is_not_waited_for(ws: Path, nobody: str) -> None:
    servers.remember(ws, nobody, "helios", INKLING)
    since = time.monotonic()
    chosen, said = servers.remembered(ws)
    assert not chosen and "Inkling-2-Mini, which you chose last, does not answer" in said and time.monotonic() - since < 2.5


# --- the terminal ---


def test_model_alone_prints_the_list_and_a_number_or_a_part_of_the_name_chooses(home: Any, ports: Any, ws: Path) -> None:
    a, b, c = home("flare", QWEN), home("flare", INKLING), home("text", "llama3.2", "gemma4:27b")
    ports(a, b, c)
    code, out = chat(ws, a, "/model", "/model 2", QUESTION, "/model gemma", QUESTION, "/model 9", "/model look")
    assert code == 0
    assert f"> 1  {QWEN}  (http://127.0.0.1:{a.port}): runs, files are stored, takes 262,144 tokens" in out
    assert f"  4  gemma4:27b  (http://127.0.0.1:{c.port}): runs, files go along as text" in out
    assert f"{INKLING} answers from now on." in out and f"I am {INKLING}." in out
    assert "gemma4:27b answers from now on." in out and c.engine.chats[-1]["model"] == "gemma4:27b"
    assert "There is no number 9 in the list. Nothing was changed." in out
    assert not any(word in out for word in ("kv_native", "text_api", ".kvcore", "Tier"))


def test_a_name_that_fits_several_is_asked_back(home: Any, ports: Any, ws: Path) -> None:
    a, b, c = home("flare", QWEN), home("text", "llama3.2"), home("text", "llama3.3")
    ports(a, b, c)
    _, out = chat(ws, a, "/model llama", QUESTION)
    assert "llama fits several: 2 (llama3.2, " in out and f"I am {QWEN}." in out


def test_the_first_question_after_a_change_is_not_refused(home: Any, ports: Any, ws: Path) -> None:
    a, b, c = home("flare", QWEN), home("flare", INKLING), home("text", "llama3.2")
    ports(a, b, c)
    code, out = chat(ws, a, *MOUNT, QUESTION, "/model 2", QUESTION, "/model 3", QUESTION, "/model 1", QUESTION)
    assert code == 0 and not a.engine.refused and not b.engine.refused
    assert [len(x.engine.chats[-1]["kvlink_brick_ids"]) >= 4 for x in (a, b)] == [True, True]
    assert not a.engine.held and not b.engine.held  # nothing is left when the chat has ended


def test_the_model_named_at_the_start_is_found_on_this_computer(home: Any, ports: Any, ws: Path) -> None:
    from kvlink.os_core.cli import _server_here

    a, b = home("flare", QWEN), home("text", "llama3.2", "gemma4:27b")
    ports(a, b)
    servers.remember(ws, a.url, "helios", QWEN)
    assert (_server_here("", ws).url, _server_here("gemma", ws).url, _server_here("gemma", ws).default_model) == (a.url, b.url, "gemma4:27b")


def test_the_terminal_begins_with_what_was_chosen_last(home: Any, ports: Any, ws: Path) -> None:
    from kvlink.os_core.cli import _server_here

    a, b = home("flare", QWEN), home("flare", INKLING)
    ports(a, b)
    chat(ws, a, f"/model {INKLING}")
    assert _server_here("", ws).url == b.url


# --- the page ---


def test_the_page_shows_one_list(home: Any, studio: Any, ports: Any, nobody: str) -> None:
    a, b = home("flare", QWEN), home("text", "llama3.2")
    ports(b)
    named_servers({"name": "Desk", "address": nobody, "model": INKLING})
    k = studio(a)
    k.look_for_servers()
    work = k.local_work.begin("an answer is being written")
    to(k, b)
    topology = build_pipeline_topology(k, None, custom_backbones=k._custom_backbones, boot_backbone=k._boot_backbone)
    work.over()
    script = '''
import { whoSectionHtml, isMixed } from "./studio_v2/modules/who_answers.js";
const st = (choice) => ({ topology: TOPOLOGY, studioState: { activeThreadId: "t", threads: [{ id: "t", answer_with: choice }] }, cloudProviders: {}, chatTurns: [] });
const two = { ...st(""), chatTurns: [{ receipt: { model_id: "a" } }, { receipt: { model_id: "b" } }] };
console.log(JSON.stringify({ here: whoSectionHtml(st(""), "x"), cloud: whoSectionHtml(st("anthropic:c"), "x"), mixed: [isMixed(st("")), isMixed(two)] }));
'''.replace("TOPOLOGY", json.dumps(topology))
    run = subprocess.run(["node", "--input-type=module", "-e", script], cwd=Path(__file__).parents[1], capture_output=True, text=True, check=True)
    said = json.loads(run.stdout)
    assert said["here"].count("data-local-model") == 3 and "Local model servers" not in said["here"]
    for words in ("Runs, files are stored, takes 262,144 tokens", "Runs, files go along as text", "Off", "llama3.2 answers as soon as this has ended: an answer is being written", "Stop it now", f"Keep {QWEN}"):
        assert words in said["here"], words
    assert said["here"].count(">Answers<") == 1 and ">Answers<" not in said["cloud"].split("Not connected")[1]
    assert said["mixed"] == [False, True]
