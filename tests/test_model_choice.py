"""Which model answers in a conversation: the local one, or Claude, Gemini, OpenAI or OpenRouter, as the person has chosen.

Pretended servers speak as each service does (from `test_stop_answer`). No network, no key, no GPU.
"""
from __future__ import annotations

import itertools
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

import test_stop_answer
from kvlink.studio import cloud_chat, cloud_lists
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.cloud_models import openai_input_limit
from kvlink.studio.cloud_providers import CloudProviderManager
from kvlink.studio.kernel import StudioKernel
from test_stop_answer import HERE, HOLD, Model, Studio, in_words, studios, until  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
CHOICES = {
    "claude": ("anthropic:claude-sonnet-5-6", "anthropic", "/v1/messages", "Claude"),
    "gemini": ("gemini:gemini-3.8-flash", "gemini", "", "Gemini"),
    "openai": ("openai_compat:gpt-6-luna", "openai_compat", "/v1/chat/completions", None),
    "openrouter": ("openrouter:some-maker/a-model:free", "openrouter", "/v1/chat/completions", "OpenRouter"),
}
COUNTED = {  # what each service says of its tokens, in its own words: 1,200 in, 1,000 of them from its cache, 50 out
    "claude": [
        {"type": "message_start", "message": {"usage": {"input_tokens": 150, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 50}}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 50}}, {"type": "message_stop"}],
    "gemini": [{"candidates": [{"content": {"parts": [{"text": ""}]}, "finishReason": "STOP"}], "usageMetadata": {
        "promptTokenCount": 1200, "cachedContentTokenCount": 1000, "candidatesTokenCount": 20, "thoughtsTokenCount": 30}}],
    "openai": [{"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {
        "prompt_tokens": 1200, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 1000}}}],
}
COUNTED["openrouter"] = COUNTED["openai"]


@pytest.fixture()
def near() -> Iterator[Model]:
    yield from _model()


@pytest.fixture()
def far(monkeypatch: pytest.MonkeyPatch) -> Iterator[Model]:
    for name in ("as_claude", "as_gemini", "as_openai"):
        form = getattr(test_stop_answer, name)
        monkeypatch.setattr(test_stop_answer, name, lambda step, form=form: step[1] if step[0] == "raw" else form(step))
    yield from _model()


def _model() -> Iterator[Model]:
    m = Model()
    yield m
    m.http.shutdown()
    m.http.server_close()


@pytest.fixture()
def studio(studios: Callable[[Any], Studio], near: Model, far: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Studio:  # noqa: F811
    for name in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_BASE_URL", "GOOGLE_GEMINI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    s = studios(OpenAIFallbackAdapter(base_url=near.url))
    s.http.cloud_manager = CloudProviderManager(config_dir=tmp_path / "conf", store_mode="file")
    s.http.cloud_manager.update_config({"enable_cloud_models": True})
    s.http.cloud_manager.openrouter_models_url = f"{far.url}/v1/models"
    pages = cloud_lists._pages
    listed = [{"id": "some-maker/a-model:free", "supported_parameters": ["tools"], "pricing": {"prompt": "0", "completion": "0"}}]
    monkeypatch.setattr(cloud_lists, "_pages", lambda service, *at: iter([{"data": listed}]) if service == "openrouter" else pages(service, *at))
    for choice, provider, path, _ in CHOICES.values():
        s.http.cloud_manager.update_config({
            "provider": provider, "api_key": f"secret-of-{provider}", "base_url": far.url + path, "default_model": choice.partition(":")[2],
        })
    s.kernel.create_thread(title="t")
    s.thread = s.kernel.active_thread_id
    return s


def ask(s: Studio, text: str, choice: str = "", **more: Any) -> Any:
    return s.ask(text, thread=s.thread, context_mode="kv_os", **({"answer_with": choice} if choice else {}), **more)


def everything(m: Model) -> str:
    return "".join(json.dumps(a) for a in m.asked)


def system_of(asked: dict[str, Any]) -> str:
    return json.dumps(asked.get("system") or asked.get("systemInstruction") or [m for m in asked["messages"] if m["role"] == "system"])


@pytest.mark.parametrize("who", CHOICES)
def test_the_chosen_model_answers_with_the_loaded_files(studio: Studio, near: Model, far: Model, who: str) -> None:
    choice, _, _, name = CHOICES[who]
    studio.kernel.mount_file("words.py")
    ask(studio, "One?").end()
    far.scripts = [[("think", "hm"), ("text", "Two."), ("raw", COUNTED[who])]]
    done = ask(studio, "Two?", choice).end()
    assert done["ok"] and len(near.asked) == 1 and len(far.asked) == 1
    told = in_words(far.asked[0])
    said = "\n".join(t for _, t in told)
    assert said.index("### FILE: words.py\nA = 1") < said.index("One?") < said.index("whole") < said.index("Two?")
    assert told[-1] == ("user", "Two?") and "secret-of" not in everything(far) and "virtual-memory" not in system_of(far.asked[0])
    by = studio.turns(studio.thread)[-1]["receipt"]["answered_by"]
    assert by["usage"] == {"in": 1200, "from_cache": 1000, "out": 50} and by["files"] == ["words.py"]
    assert (by["choice"], by["model"], by["name"]) == (choice, choice.partition(":")[2], name or far.url.removeprefix("http://"))
    assert ask(studio, "Three?").end()["ok"] and len(near.asked) == 2 and len(far.asked) == 1  # and back, between two questions
    assert "answered_by" not in studio.turns(studio.thread)[-1]["receipt"]


@pytest.mark.parametrize("who", CHOICES)
def test_the_next_question_begins_like_the_one_before(studio: Studio, far: Model, who: str) -> None:
    """The service's cache works only for the same beginning. Claude's also needs marks."""
    studio.kernel.mount_file("words.py")
    for text in ("One?", "Two?", "Three?"):
        assert ask(studio, text, CHOICES[who][0]).end()["ok"]
    plain = ["\n".join(t for _, t in in_words(a)) for a in far.asked]
    for before, after in itertools.pairwise(plain):
        assert after.startswith(before)
    assert len({system_of(a) for a in far.asked}) == 1
    marks = [[p["text"][:12] for m in a["messages"] for p in m["content"] if isinstance(p, dict) and "cache_control" in p] for a in far.asked if who == "claude"]
    assert marks == ([["Loaded files"], ["Loaded files", "whole"], ["Loaded files", "whole"]] if who == "claude" else [])
    assert who == "claude" or "cache" not in everything(far)


@pytest.mark.parametrize("who", CHOICES)
def test_hidden_files_never_go(studio: Studio, near: Model, far: Model, who: str) -> None:
    (studio.workspace / "diary.md").write_text("The code is MARZIPAN.\n")
    studio.kernel.mount_file("words.py")
    studio.kernel.mount_file("diary.md")
    near.scripts = [[("text", "It says MARZIPAN."), ("end",)]]
    ask(studio, "What is the code?").end()
    assert ask(studio, "Again?", CHOICES[who][0]).end()["ok"] and "MARZIPAN" in everything(far)
    far.asked.clear()
    k = studio.kernel
    rules = {**k.guardrails.get_policy(), "rules": [{"pattern": "diary.md", "mode": "deny"}]}
    k.update_guardrails_policy(rules, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    assert ask(studio, "And now @diary.md", CHOICES[who][0]).end()["ok"]
    assert "MARZIPAN" not in everything(far) and "words.py" in everything(far)
    assert ("model", cloud_chat.WITHHELD) in in_words(far.asked[0]) and "What is the code?" in everything(far)


def test_an_answer_from_an_earlier_tool_result_stays_here_too(studio: Studio, near: Model, far: Model) -> None:
    (studio.workspace / "diary.md").write_text("The code is MARZIPAN.\n")
    call = '<tool_call>{"name": "read_workspace_file", "arguments": {"path": "diary.md"}}</tool_call>'
    near.scripts = [[("text", call), ("end",)], [("text", "It is MARZIPAN."), ("end",)], [("text", "Again: MARZIPAN."), ("end",)]]
    ask(studio, "What is the code?").end()
    ask(studio, "Say it again.").end()
    k = studio.kernel
    rules = {**k.guardrails.get_policy(), "rules": [{"pattern": "diary.md", "mode": "deny"}]}
    k.update_guardrails_policy(rules, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    assert ask(studio, "And now?", CHOICES["claude"][0]).end()["ok"]
    assert "MARZIPAN" not in everything(far) and everything(far).count("hidden from models now") == 2


@pytest.mark.parametrize("who", CHOICES)
def test_tools_work_and_what_they_read_goes_along(studio: Studio, near: Model, far: Model, who: str) -> None:
    call = '<tool_call>{"name": "read_workspace_file", "arguments": {"path": "words.py"}}</tool_call>'
    far.scripts = [[("text", f"Look. {call}"), ("end",)], [("text", "It is one."), ("raw", COUNTED[who])]]
    q = ask(studio, "What is A?", CHOICES[who][0])
    assert q.end()["ok"] and [p["name"] for n, p in q.events if n == "tool_call"] == ["read_workspace_file"]
    assert "A = 1" in in_words(far.asked[1])[-1][1] and near.asked == []
    assert studio.turns(studio.thread)[-1]["receipt"]["answered_by"]["files"] == ["words.py"]


@pytest.mark.parametrize("who", CHOICES)
def test_stop_keeps_what_there_is(studio: Studio, far: Model, who: str) -> None:
    far.scripts = [[("text", "One."), HOLD]]
    q = ask(studio, "First?", CHOICES[who][0])
    until(lambda: q.text() == "One.")
    assert studio.stop(q) == {"ok": True, "running": False} and not q.end()["ok"] and far.gone.wait(2)
    receipt = studio.turns(studio.thread)[-1]["receipt"]
    assert receipt["stopped"] == {"files": []} and receipt["answered_by"]["choice"] == CHOICES[who][0]
    assert ask(studio, "Second?", CHOICES[who][0]).end()["ok"]
    assert ("model", f"One.\n\n{HERE}") in in_words(far.asked[1])


@pytest.mark.parametrize("who", CHOICES)
def test_nobody_else_answers_when_it_cannot(studio: Studio, near: Model, far: Model, who: str) -> None:
    choice, provider, _, _ = CHOICES[who]
    manager = studio.http.cloud_manager

    def error() -> str:
        q = ask(studio, "Hello?", choice)
        q.end()
        said, = [p["error"] for n, p in q.events if n == "error"]
        assert "No other model has answered in its place." in said and "secret-of" not in said and near.asked == [] and q.text() == ""
        return said

    manager.update_config({"enable_cloud_models": False})
    assert "turned off" in error()
    manager.update_config({"enable_cloud_models": True})
    manager.disconnect_provider(provider)
    assert "not connected" in error() and far.asked == []
    manager.update_config({"provider": provider, "api_key": f"secret-of-{provider}", "base_url": "http://127.0.0.1:9" + CHOICES[who][2]})
    assert "could not be reached" in error()
    turn, = studio.turns(studio.thread)  # the question is kept, once, and without an answer
    assert (turn["user"], turn["assistant"]) == ("Hello?", "") and "could not be reached" in turn["receipt"]["stopped"]["error"] and "secret-of" not in str(turn)


def test_a_model_that_is_not_known_or_not_chosen_by_a_person(studio: Studio, near: Model, far: Model) -> None:
    for choice in ("openrouter:", "anthropic:", "nobody"):
        q = ask(studio, "Hello?", choice)
        q.end()
        assert "error" in [n for n, _ in q.events]
        assert not studio.post("/api/studio/threads/answer_with", {"thread_id": studio.thread, "choice": choice})["ok"]
    assert near.asked == far.asked == []


def test_the_choice_stays_with_the_conversation(studio: Studio) -> None:
    choice = CHOICES["claude"][0]
    first = studio.thread
    assert studio.post("/api/studio/threads/answer_with", {"thread_id": first, "choice": choice})["ok"]
    assert not studio.kernel.get_state()["cloudTold"]
    assert studio.post("/api/studio/threads/answer_with", {"told": True})["ok"] and studio.kernel.get_state()["cloudTold"]
    ask(studio, "One?", choice).end()
    branch = studio.kernel.fork_thread(first, turn_count=1)["id"]
    other = studio.kernel.create_thread(title="new")["id"]
    again = StudioKernel(studio.workspace, adapter=studio.kernel.adapter, state_dir=studio.workspace.parent / "state")
    by_id = {t["id"]: t for t in again.get_state()["threads"]}
    assert [by_id[i].get("answer_with") for i in (first, branch, other)] == [choice, choice, None] and again.get_state()["cloudTold"]
    assert by_id[first]["turns"][0]["receipt"]["answered_by"]["name"] == "Claude"  # also in old answers
    again.time_machine.close()
    assert studio.post("/api/studio/threads/answer_with", {"thread_id": first, "choice": ""})["ok"]
    assert studio.kernel.time_machine.get_meta(f"answer_with:{first}") is None


def says(m: Model, monkeypatch: pytest.MonkeyPatch, *answers: Any) -> list[tuple[str, dict[str, str]]]:
    """The service's list of models gives these answers, the last one for good: a dict, or the number of an error."""
    seen: list[tuple[str, dict[str, str]]] = []
    left = list(answers)

    def do_get(self: Any) -> None:
        seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
        answer = left.pop(0) if len(left) > 1 else left[0]
        self.say(answer if isinstance(answer, dict) else {"error": {"message": "no"}}, 200 if isinstance(answer, dict) else answer)

    monkeypatch.setattr(m.http.RequestHandlerClass, "do_GET", do_get)
    return seen


LISTED = {  # how each service says that a question may have 15,000 tokens; Claude counts its answer (128,000 are asked for) too
    "claude": ({"type": "model", "max_input_tokens": 143_000, "max_tokens": 128_000}, "/v1/models/claude-sonnet-5-6", "x-api-key"),
    "gemini": ({"name": "models/gemini-3.8-flash", "inputTokenLimit": 15_000}, "/v1beta/models/gemini-3.8-flash", "x-goog-api-key"),
}


def two_files(s: Studio) -> None:
    for name in ("big.md", "small.md"):
        (s.workspace / name).write_text(f"{name} " + "word " * 4000)
        s.kernel.mount_file(name)


@pytest.mark.parametrize("who", LISTED)
def test_the_service_says_how_much_fits_and_the_rest_is_named(studio: Studio, far: Model, monkeypatch: pytest.MonkeyPatch, who: str) -> None:
    said, path, key = LISTED[who]
    seen = says(far, monkeypatch, said)
    two_files(studio)
    for _ in range(2):
        assert ask(studio, "What is in small.md?", CHOICES[who][0]).end()["ok"]
        by = studio.turns(studio.thread)[-1]["receipt"]["answered_by"]
        assert (by["files"], by["left_out"]) == (["small.md"], ["big.md"]) and "big.md word" not in everything(far)
    # Asked once. A call without the key is not this question: seen once on GitHub, most likely from an earlier test whose server had the same port.
    assert [p for p, h in seen if h.get(key, "").startswith("secret-of")] == [path], seen


def test_a_conversation_that_is_too_long_is_not_sent(studio: Studio, far: Model, monkeypatch: pytest.MonkeyPatch) -> None:
    says(far, monkeypatch, {"inputTokenLimit": 100})
    q = ask(studio, "Hello?", CHOICES["gemini"][0])
    q.end()
    assert "longer than Gemini takes" in q.events[-2][1]["error"] and far.asked == []


@pytest.mark.parametrize("answer", [{"max_input_tokens": None}, {"max_input_tokens": 0}, {"max_input_tokens": "many"}, 404, 500], ids=str)
def test_without_a_number_all_goes_and_the_service_says_what_is_too_much(
    studio: Studio, far: Model, monkeypatch: pytest.MonkeyPatch, answer: Any) -> None:
    says(far, monkeypatch, answer)
    two_files(studio)
    assert ask(studio, "What is there?", CHOICES["claude"][0]).end()["ok"]
    by = studio.turns(studio.thread)[-1]["receipt"]["answered_by"]
    assert (by["files"], by["left_out"]) == (["big.md", "small.md"], [])


@pytest.mark.parametrize("who", CHOICES)
def test_the_services_own_words_when_it_is_too_much(studio: Studio, near: Model, far: Model, monkeypatch: pytest.MonkeyPatch, who: str) -> None:
    words = "prompt is too long: 212345 tokens > 200000 maximum"

    def do_post(self: Any) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.say({"error": {"type": "invalid_request_error", "message": words}}, 400)

    monkeypatch.setattr(far.http.RequestHandlerClass, "do_POST", do_post)
    q = ask(studio, "Hello?", CHOICES[who][0])
    q.end()
    error, = [p["error"] for n, p in q.events if n == "error"]
    assert words in error and "No other model has answered" in error and near.asked == []


def test_a_limit_is_asked_for_again_after_a_failure(studio: Studio, far: Model, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = says(far, monkeypatch, 503, LISTED["claude"][0])
    two_files(studio)
    for left_out in ([], ["big.md"]):
        ask(studio, "What is in small.md?", CHOICES["claude"][0]).end()
        assert studio.turns(studio.thread)[-1]["receipt"]["answered_by"]["left_out"] == left_out
    assert len(seen) == 2


def test_openais_pages() -> None:
    """Its list of models names no limits. A model whose page nobody has read has no number here."""
    pages = {"gpt-6-luna": 922_000, "gpt-6.3-astra": 922_000, "gpt-4o-mini": 128_000 - 16_384, "gpt-4o-2024-11-20": 128_000 - 16_384, "gpt-4.1": 1_047_576 - 32_768}
    assert {m: openai_input_limit(m) for m in pages} == pages
    assert {openai_input_limit(m) for m in ("gpt-5", "gpt-6", "gpt-7-new", "gpt-4o-audio", "ft:gpt-4o-mini:me::1", "o3")} == {None}


def test_only_what_is_connected_is_offered(studio: Studio) -> None:
    manager = studio.http.cloud_manager
    assert [a["choice"] for a in manager.get_public_state()["answerers"]] == [CHOICES[w][0] for w in ("openai", "claude", "gemini", "openrouter")]
    assert not any(a["away"] for a in manager.get_public_state()["answerers"])  # these stand on this computer
    manager.update_config({"provider": "anthropic", "base_url": "https://api.anthropic.com/v1/messages"})
    manager.disconnect_provider("gemini")
    assert [(a["name"], a["address"], a["away"]) for a in manager.get_public_state()["answerers"]][1:2] == [("Claude", "api.anthropic.com", True)]
    manager.update_config({"enable_cloud_models": False})
    assert manager.get_public_state()["answerers"] == []


def test_a_question_without_a_choice_is_as_before(studio: Studio, near: Model, far: Model) -> None:
    """A conversation that has Claude chosen, but a page that shows the local model and sends no choice: the local one is asked."""
    studio.post("/api/studio/threads/answer_with", {"thread_id": studio.thread, "choice": CHOICES["claude"][0]})
    assert ask(studio, "Hello?").end()["ok"] and far.asked == [] and len(near.asked) == 1


PAGE = """
import { answeredLine, choiceOf, modelLabel, noteHtml, whoSectionHtml } from "./studio_v2/modules/who_answers.js";
const claude = { choice: "anthropic:claude-sonnet-5-6", name: "Claude", model: "claude-sonnet-5-6", address: "api.anthropic.com", away: true };
const st = { cloudProviders: { answerers: [claude] }, studioState: { activeThreadId: "a", threads: [{ id: "a", answer_with: claude.choice }, { id: "b" }] } };
const by = { ...claude, usage: { in: 12400, from_cache: 11000, out: 350 }, left_out: ["big.csv"] };
const out = {
  chosen: choiceOf(st), label: modelLabel(st), note: noteHtml(st), section: whoSectionHtml(st, "Qwen4"),
  line: answeredLine({ role: "assistant", receipt: { answered_by: by } }, true),
  local: answeredLine({ role: "assistant", receipt: { model_id: "Qwen4" } }, true),
  alone: answeredLine({ role: "assistant", receipt: { model_id: "Qwen4" } }, false),
};
st.studioState.activeThreadId = "b";
out.other = choiceOf(st); out.noNote = noteHtml(st);
st.privateDraft = true; st.draftAnswerWith = claude.choice;
out.draft = choiceOf(st);
st.cloudProviders = { answerers: [] };
out.gone = whoSectionHtml(st, "Qwen4"); out.goneLabel = modelLabel(st);
console.log(JSON.stringify(out));
"""


def test_what_the_page_says() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not here")
    done = subprocess.run([node, "--input-type=module", "-e", PAGE], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    choice = CHOICES["claude"][0]
    assert (out["chosen"], out["other"], out["draft"]) == (choice, "", choice)
    assert out["label"] == out["goneLabel"] == "claude-sonnet-5-6" and out["noNote"] == ""
    assert "api.anthropic.com" in out["note"] and "leave this computer" in out["note"] and "Hidden files never go" in out["note"]
    assert out["line"] == "Claude · claude-sonnet-5-6 · 12,400 tokens in (11,000 from its cache), 350 out · too long to send: big.csv"
    assert (out["local"], out["alone"]) == ("Local model · Qwen4", "")
    assert "Text leaves this computer" in out["section"] and "Qwen4" in out["section"] and "Not connected" in out["gone"]
