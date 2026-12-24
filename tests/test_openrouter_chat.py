"""OpenRouter in the menu of who answers: what its list says decides, and where the list says nothing KVDeck says nothing.

The rules that hold for every service (hidden files, Stop, errors) are tested for it in `test_model_choice`. Pretended servers with the
fields that https://openrouter.ai/docs/guides/overview/models describes; no network, no account."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio import cloud_chat, cloud_lists
from kvlink.studio.cloud_lists import is_free
from kvlink.studio.cloud_providers import CloudProviderManager

ROOT = Path(__file__).resolve().parents[1]
KEY = "sk-or-v1-not-a-real-key-0001"
ZERO, PAID = {"prompt": "0", "completion": "0"}, {"prompt": "0.0000005", "completion": "0.0000015"}


def model(name: str, created: int, pricing: Any = PAID, **more: Any) -> dict[str, Any]:
    return {"id": name, "name": f"Maker: {name}", "created": created, "description": "long words", "context_length": 131072, "pricing": pricing,
            "top_provider": {"context_length": 131072, "max_completion_tokens": 8192}, "supported_parameters": ["tools", "temperature"],
            "expiration_date": None, **more}


MODELS = [
    model("a/older", 100), model("a/newer", 900, ends=None, expiration_date="2027-02-01"), model("b/gift", 500, ZERO, supported_parameters=["temperature"]),
    model("b/named:free", 400), {"id": "c/silent", "name": "Silent", "created": 300}, model("openrouter/any", 200, {"prompt": "-1", "completion": "-1"}),
]


class Far(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.asked: list[tuple[str, Any, dict[str, str]]] = []
        self.models, self.refusal, self.to, self.lines = list(MODELS), None, "", []
        self.url = f"http://127.0.0.1:{self.server_address[1]}"
        threading.Thread(target=self.serve_forever, args=(0.02,), daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    server: Far

    def log_message(self, *_: Any) -> None:
        pass

    def do_GET(self) -> None:
        self.answer(None)

    def do_POST(self) -> None:
        self.answer(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

    def answer(self, body: Any) -> None:
        s = self.server
        s.asked.append((self.path, body, {k.lower(): v for k, v in self.headers.items()}))
        status, out = s.refusal or (200, {"data": s.models} if self.path.endswith("/models") else {"key": KEY})
        text = json.dumps(out).encode()
        if s.lines and self.path.endswith("/completions"):
            text = "".join(line if line.startswith(":") else f"data: {line}\n\n" for line in s.lines).encode()
        self.send_response(307 if s.to else status)
        if s.to:
            self.send_header("Location", s.to + self.path)
        self.send_header("Content-Length", str(len(text)))
        self.end_headers()
        self.wfile.write(text)


@pytest.fixture()
def far(monkeypatch: pytest.MonkeyPatch) -> Iterator[Far]:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    s = Far()
    yield s
    s.shutdown()
    s.server_close()


def manager(far: Far, folder: Path, key: str = KEY) -> CloudProviderManager:
    m = CloudProviderManager(config_dir=folder, store_mode="file", openrouter_models_url=f"{far.url}/api/v1/models", openrouter_keys_url=f"{far.url}/api/v1/auth/keys")
    m.update_config({"enable_cloud_models": True, "provider": "openrouter", "base_url": f"{far.url}/api/v1/chat/completions", **({"api_key": key} if key else {})})
    return m


def shown(state: dict[str, Any]) -> dict[str, Any]:
    return next(a for a in state["answerers"] if a["choice"].startswith("openrouter:"))


def sent(far: Far, m: CloudProviderManager, name: str, **more: Any) -> dict[str, Any]:
    far.lines = [json.dumps({"choices": [{"delta": {"content": "Yes."}, "finish_reason": "stop"}]}), "[DONE]"]
    list(m.answerer(f"openrouter:{name}").stream_completion(name, [{"role": "user", "content": "Hi"}], **more))
    return next(body for path, body, _ in reversed(far.asked) if path.endswith("/completions"))


@pytest.mark.parametrize("pricing, free", [
    (ZERO, True), ({"prompt": "0.0", "completion": 0, "request": "0", "image": "0.01"}, True), (PAID, False), ({"prompt": "0"}, False), ({}, False), (None, False),
    ({"prompt": "-1", "completion": "-1"}, False), ({**ZERO, "request": "0.01"}, False), ({**ZERO, "overrides": [{"prompt": "1"}]}, False), ({"prompt": "", "completion": "x"}, False),
], ids=str)
def test_free_is_told_from_the_prices(pricing: Any, free: bool) -> None:
    assert is_free(pricing) is free


def test_the_menu_gets_what_the_list_says_and_no_more(far: Far, tmp_path: Path) -> None:
    m = manager(far, tmp_path)
    assert far.asked == [] and shown(m.get_public_state())["models"] == []  # nobody is asked by looking
    a = shown(m.ask_for_models())
    assert [x["model"] for x in a["models"]] == ["a/newer", "b/gift", "b/named:free", "c/silent", "openrouter/any", "a/older"]
    of = {x["model"]: x for x in a["models"]}
    assert [n for n, x in of.items() if x["free"]] == ["b/gift"]  # `b/named:free` has a price
    assert of["a/newer"]["ends"] == "2027-02-01" and of["a/newer"]["tools"] and of["b/gift"]["tools"] is False
    assert not {"tools", "window", "price"} & of["c/silent"].keys()
    (path, _, headers), = far.asked
    assert path == "/api/v1/models" and "authorization" not in headers and KEY not in str(headers)
    m.ask_for_models()
    assert len(far.asked) == 1 and KEY not in (tmp_path / "cloud_models.json").read_text() and KEY not in json.dumps(m.get_public_state())


def test_the_limits_and_settings_of_a_question_come_from_the_list(far: Far, tmp_path: Path) -> None:
    far.models += [model("qwen/qwen4-35b-a3b", 60), model("d/wide", 50, top_provider={"max_completion_tokens": None}, context_length=400_000), model("d/vast", 40, top_provider={"max_completion_tokens": 100_000}, context_length=1_000_000)]
    m = manager(far, tmp_path)
    body = sent(far, m, "a/newer")
    assert body["max_tokens"] == 8192
    tuned = sent(far, m, "qwen/qwen4-35b-a3b")  # KVDeck has settings of its own for this one, but only `temperature` is listed
    assert "temperature" in tuned and not {"top_k", "min_p", "repetition_penalty", "top_p", "presence_penalty", "dpo_scale"} & tuned.keys()
    assert sent(far, m, "d/vast")["max_tokens"] == 100_000
    assert 200_000 < sent(far, m, "d/wide")["max_tokens"] <= 262_144  # no most is listed: as much as KVDeck always asks for, if the context has the room
    for silent in ("c/silent", "not/in-the-list"):
        assert not {"max_tokens", "temperature"} & sent(far, m, silent).keys()
    last = far.asked[-1][2]
    assert last["authorization"] == f"Bearer {KEY}" and "referer" not in last


def test_what_fits_and_whether_it_has_tools(far: Far, tmp_path: Path) -> None:
    m = manager(far, tmp_path)
    for name, room, tools in (("a/newer", 131072 * 3 // 4, True), ("b/gift", 131072 * 3 // 4, False), ("c/silent", None, False), ("not/listed", None, False)):
        adapter = m.answerer(f"openrouter:{name}")
        assert (cloud_chat._room(adapter), adapter.takes_tools) == (room, tools)


def test_marked_last_used_and_the_switch_stay(far: Far, tmp_path: Path) -> None:
    m = manager(far, tmp_path)
    for name in ("a/older", "b/gift", "a/older"):
        m.answerer(f"openrouter:{name}")
    m.answerer("openrouter:a/newer", asks=False)  # chosen, but not asked yet
    m.update_config({"provider": "openrouter", "mark": "c/silent"})
    m.update_config({"provider": "openrouter", "mark": "b/gift"})
    m.update_config({"provider": "openrouter", "mark": "c/silent", "marked": False})
    m.update_config({"provider": "openrouter", "free_only": True})
    a = shown(manager(far, tmp_path, key="").get_public_state())
    assert (a["last_used"], a["marked"], a["free_only"]) == (["a/older", "b/gift"], ["b/gift"], True)


def test_no_model_is_preset_and_a_saved_name_goes_on(far: Far, tmp_path: Path) -> None:
    m = manager(far, tmp_path)
    assert m.get_public_state()["providers"]["openrouter"]["default_model"] == ""
    with pytest.raises(ValueError, match="No OpenRouter model is chosen, so nothing was sent"):
        m.execute_cloud_chat(provider="openrouter", model=None, messages=[{"role": "user", "content": "Hi"}])
    assert far.asked == []
    old = {"enable_cloud_models": True, "executor_model": "openrouter:old/name:free", "providers": {"openrouter": {"base_url": f"{far.url}/api/v1/chat/completions", "default_model": "old/name:free"}}}
    (tmp_path / "cloud_settings.json").write_text(json.dumps(old))
    state = manager(far, tmp_path, key="").get_public_state()
    assert state["executor_model"] == "openrouter:old/name:free" and shown(state)["choice"] == "openrouter:old/name:free"
    assert sent(far, manager(far, tmp_path, key=""), "old/name:free")["model"] == "old/name:free"


@pytest.mark.parametrize("code, message, more, want", [
    (401, "User not found.", {}, "connect OpenRouter again"), (402, "Insufficient credits", {}, "https://openrouter.ai/settings/credits"),
    (429, "Rate limit exceeded: free-models-per-day", {}, "https://openrouter.ai/docs/api/reference/limits"),
    (404, "No endpoints found matching your data policy", {}, "matching your data policy"),
    (502, "Provider returned error", {"metadata": {"provider_name": "Some Host", "raw": f"overloaded {KEY}"}}, "Some Host: overloaded"),
], ids=str)
def test_a_refusal_in_plain_words(far: Far, tmp_path: Path, code: int, message: str, more: Any, want: str) -> None:
    m = manager(far, tmp_path)
    m.ask_for_models()
    far.refusal = (code, {"error": {"code": code, "message": message, **more}})
    adapter = m.answerer("openrouter:a/newer")
    with pytest.raises(OSError) as caught:
        list(adapter.stream_completion("a/newer", [{"role": "user", "content": "Hi"}]))
    said = cloud_chat.in_words(adapter, caught.value)
    assert message.rstrip(".") in said and want in said and KEY not in said and "{" not in said and "No other model has answered" in said


def test_an_error_in_the_middle_and_the_lines_that_only_say_wait(far: Far, tmp_path: Path) -> None:
    m = manager(far, tmp_path)
    adapter = m.answerer("openrouter:a/newer")
    far.lines = [": OPENROUTER PROCESSING\n\n", json.dumps({"choices": [{"delta": {"reasoning": "hm"}}]}), json.dumps({"choices": [{"delta": {"content": "Half"}}]}),
                 json.dumps({"error": {"code": 502, "message": "Provider disconnected"}, "choices": [{"delta": {"content": ""}, "finish_reason": "error"}]})]
    seen = []
    with pytest.raises(Exception, match="broke off: Provider disconnected"):
        for ev in adapter.stream_completion("a/newer", [{"role": "user", "content": "Hi"}]):
            seen.append((ev["type"], ev.get("delta")))
    assert ("think", "hm") in seen and ("content", "Half") in seen


def test_the_sign_in_and_the_list_do_not_go_elsewhere(far: Far, tmp_path: Path) -> None:
    m, other = manager(far, tmp_path, key=""), Far()
    far.to = other.url
    state = m.start_openrouter_pkce("http://localhost:8770")["state"]
    with pytest.raises(RuntimeError) as caught:
        m.complete_openrouter_pkce(code="the-code-0001", state=state)
    verifier = far.asked[0][1]["code_verifier"]
    assert not m.get_public_state()["providers"]["openrouter"]["connected"]
    assert "gave no key" in str(caught.value) and "the-code-0001" not in str(caught.value) and verifier not in str(caught.value)
    with pytest.raises(RuntimeError):
        m.get_openrouter_models()
    with pytest.raises(OSError):
        manager(far, tmp_path).answerer("openrouter:a/newer")._open(__import__("urllib.request").request.Request(f"{far.url}/x", headers={"Authorization": KEY}), 5)
    assert other.asked == []
    far.to = ""
    state = m.start_openrouter_pkce("http://localhost:8770")["state"]
    assert m.complete_openrouter_pkce(code="the-code-0002", state=state)["connected"] and KEY not in json.dumps(m.get_public_state())
    with pytest.raises(ValueError, match="localhost"):
        m.start_openrouter_pkce("http://192.168.1.20:8770")
    other.shutdown()
    other.server_close()


def test_without_a_connection_the_last_list_stays(far: Far, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = manager(far, tmp_path)
    m.ask_for_models()
    monkeypatch.setattr(cloud_lists, "OLD_AFTER_S", 0)
    m.openrouter_models_url = m.openrouter_models_url  # the same address, but nobody is there any more
    far.shutdown()
    far.server_close()
    a, browsed = shown(m.ask_for_models()), m.get_openrouter_models()
    assert len(a["models"]) == 6 and "could not be reached" in a["trouble"] and browsed["trouble"] == a["trouble"] and browsed["filtered_count"] == 6
    with pytest.raises(RuntimeError, match="could not be reached"):
        m.get_openrouter_models(refresh=True)


PAGE = """
import { noteHtml, whoSectionHtml } from "./studio_v2/modules/who_answers.js";
import { openRouterAccountHtml, renderOpenRouterCatalogHtml } from "./studio_v2/modules/openrouter_catalog_ui.js";
const cloud = JSON.parse(process.argv[1]), st = (choice, a = {}) => ({ cloudProviders: { ...cloud, answerers: cloud.answerers.map((x) => ({ ...x, away: true, ...a })) },
  studioState: { threads: [{ id: "t", answer_with: choice }], activeThreadId: "t" }, chatTurns: [] });
const out = { fresh: whoSectionHtml(st(""), "Q"), used: whoSectionHtml(st("", { marked: ["b/gift", "gone/model"], last_used: ["a/older", "b/gift"] }), "Q"), note: noteHtml(st("openrouter:a/newer")) };
out.here = openRouterAccountHtml({}, { hostname: "localhost", protocol: "http:" });
out.phone = openRouterAccountHtml({ connected: true }, { hostname: "192.168.1.20", protocol: "http:" });
out.many = renderOpenRouterCatalogHtml({ models: Array.from({ length: 400 }, (_, i) => ({ id: `m/${i}`, name: `<b>${i}`, is_free: i === 1 })), totalCount: 400 });
console.log(JSON.stringify(out));
"""


def test_the_page(far: Far, tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not here")
    done = subprocess.run([node, "--input-type=module", "-e", PAGE, json.dumps(manager(far, tmp_path).ask_for_models())], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    before = lambda html: html.split('data-who="openrouter"')[1].split('class="who-rest"')[0]  # noqa: E731
    assert "data-answer-with" not in before(out["fresh"]) and "Choose from 6 models" in out["fresh"] and "Text leaves this computer" in out["fresh"]
    assert "$0.5 in, $1.5 out per 1M tokens" in out["fresh"] and "No fixed price" in out["fresh"] and "cannot open files itself" in out["fresh"]
    assert [before(out["used"]).count(f'data-answer-with="openrouter:{m}"') for m in ("b/gift", "gone/model", "a/older", "a/newer")] == [1, 1, 1, 0]
    assert "Not in the list of OpenRouter (any more)" in out["used"] and "More (4)" in out["used"]
    assert "openrouter.ai/docs/guides/privacy/provider-logging" in before(out["used"]) and "whoever runs the model" in out["note"]
    assert "btn-openrouter-pkce" in out["here"] and "btn-openrouter-pkce" not in out["phone"] and "works only in a browser on the computer" in out["phone"]
    assert all('id="cloud-or-key"' in out[k] for k in ("here", "phone"))
    assert out["many"].count("data-or-model-row") == 400 and "<b>" not in out["many"] and "settings/privacy" in out["many"]
