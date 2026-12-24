"""The models of a connected account, as the service itself lists them. Pretended servers with the fields and the paging that the makers'
pages describe; no network, no real key."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio import cloud_lists, cloud_models
from kvlink.studio.adapters import create_adapter_from_spec
from kvlink.studio.cloud_providers import CloudProviderManager

ROOT = Path(__file__).resolve().parents[1]
KEYS = {"anthropic": "sk-ant-not-a-key-1", "gemini": "AIzaNotAKeyNotAKey1", "openai_compat": "sk-not-a-key-12345"}
CLAUDE, OPENAI_NEW = cloud_models.CLAUDE_DEFAULT_MODEL, cloud_models.OPENAI_DEFAULT_MODEL


def claude(name: str, line: Any, day: str, **more: Any) -> dict[str, Any]:
    return {"type": "model", "id": name, "display_name": name.replace("-", " ").title(), "line": line, "created_at": f"{day}T00:00:00Z",
            "lifecycle": "active", "retires_at": None, **more}


def google(name: str, *ways: str) -> dict[str, Any]:
    return {"name": f"models/{name}", "displayName": name.title(), "supportedGenerationMethods": list(ways or ("generateContent", "countTokens"))}


def openai(name: str, created: int, ends: Any = None) -> dict[str, Any]:
    return {"id": name, "object": "model", "created": created, "owned_by": "openai", "shutdown_date": ends}


CLAUDES = [
    claude("claude-opus-5-6", "opus", "2026-12-21"), claude("claude-sonnet-5-6", "sonnet", "2026-12-21"), claude("claude-new-thing", None, "2026-12-01"),
    claude("claude-opus-5-5", "opus", "2026-09-21"), claude("claude-haiku-4-5-20251001", "haiku", "2025-10-15"),
    claude("claude-opus-4-5-20251101", "opus", "2025-11-24", lifecycle="deprecated", retires_at="2027-01-22T00:00:00Z"),
    claude("claude-old", "old", "2024-01-01", lifecycle="retired"), claude("claude-undated", "odd", "1970-01-01"),
]
GOOGLES = [
    google("gemini-2.5-pro"), google("gemini-3.6-flash"), google("gemini-3.8-flash"), google("gemini-3.8-flash-tts"), google("gemini-3.1-flash-image"),
    google("gemini-embedding-2", "embedContent"), google("gemini-4-live", "bidiGenerateContent"), google("gemini-robotics-er-2-preview"),
    google("gemini-helium"), google("gemini-flash-latest"), google("gemma-4-31b-it"), google("gemini-4-neon"),
]
OPENAIS = [
    openai("gpt-6.3-astra", 900), openai("gpt-image-2.6-flare", 890), openai("gpt-6.2-sol", 880), openai("gpt-6.2-cyber", 870), openai("gpt-6.1-sol", 860),
    openai("gpt-5.5-pro", 850), openai("chat-latest", 845), openai("gpt-6-luna", 840), openai("gpt-5.4-mini-2026-03-17", 830), openai("gpt-5.4-mini", 829),
    openai("gpt-5.3-codex", 820), openai("gpt-5.1", 700, "2027-04-01"), openai("ft:gpt-6-luna:image-shop::1", 690), openai("text-embedding-3-small", 100), openai("whisper-1", 90),
]


class Service(ThreadingHTTPServer):
    """All three makers at one address. `page`: how many models it gives at once; `status`: a refusal instead."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.asked: list[tuple[str, dict[str, str], dict[str, str]]] = []
        self.lists = {"claude": list(CLAUDES), "gemini": list(GOOGLES), "openai": list(OPENAIS)}
        self.page, self.status, self.endless = 1000, 200, False
        self.url = f"http://127.0.0.1:{self.server_address[1]}"
        threading.Thread(target=self.serve_forever, args=(0.02,), daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    server: Service

    def log_message(self, *_: Any) -> None:
        pass

    def do_GET(self) -> None:
        path, _, query = self.path.partition("?")
        asked, headers = dict(urllib.parse.parse_qsl(query)), {k.lower(): v for k, v in self.headers.items()}
        self.server.asked.append((path, asked, headers))
        if self.server.status != 200:
            key = headers.get("x-api-key") or headers.get("x-goog-api-key") or headers.get("authorization")
            return self.say({"error": {"type": "authentication_error", "message": f"invalid key {key}"}}, self.server.status)
        who = "gemini" if path == "/v1beta/models" else "claude" if "x-api-key" in headers else "openai"
        models, name = self.server.lists[who], (lambda m: m.get("id") or m["name"])
        after = asked.get({"gemini": "pageToken", "claude": "after_id", "openai": "after"}[who])
        start = next((i + 1 for i, m in enumerate(models) if name(m) == after), 0) if after else 0
        page = models[start:start + self.server.page]
        more = start + self.server.page < len(models) or self.server.endless
        if who == "gemini":
            return self.say({"models": page, **({"nextPageToken": name(page[-1])} if more else {})})
        self.say({"object": "list", "data": page, "has_more": more, "first_id": name(page[0]) if page else None, "last_id": name(page[-1]) if page else None})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.asked.append((self.path, body, {}))
        self.say({"content": [{"type": "text", "text": "Four."}], "stop_reason": "end_turn", "choices": [{"message": {"content": "Four."}, "finish_reason": "stop"}]})

    def say(self, what: Any, status: int = 200) -> None:
        body = json.dumps(what).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Service]:
    s = Service()
    for name in ("claude", "gemini", "openai"):
        monkeypatch.setitem(cloud_models.OFFICIAL_ADDRESSES, {"claude": "anthropic"}.get(name, name), s.url)
    for name in (*cloud_models.ADDRESS_VARIABLES.values(), *cloud_models.KEY_VARIABLES.values(), "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cloud_lists, "kept_file", lambda: tmp_path / "terminal.json")
    yield s
    s.shutdown()
    s.server_close()


def manager(tmp_path: Path, *providers: str, **more: Any) -> CloudProviderManager:
    m = CloudProviderManager(config_dir=tmp_path / "conf", store_mode="file")
    m.update_config({"enable_cloud_models": True})
    for p in providers or KEYS:
        m.update_config({"provider": p, "api_key": KEYS[p], **more})
    return m


def of(state: dict[str, Any], provider: str) -> dict[str, Any]:
    return next(a for a in state["answerers"] if a["choice"].startswith(f"{provider}:"))


def names(a: dict[str, Any], *, first: bool | None = None) -> list[str]:
    return [m["model"] for m in a["models"] if first is None or m["first"] == first]


def test_each_service_is_asked_in_its_own_way_and_only_chat_models_stay(service: Service, tmp_path: Path) -> None:
    state = manager(tmp_path).ask_for_models()
    at = {path if path != "/v1/models" else ("claude" if "x-api-key" in h else "openai"): (q, h) for path, q, h in service.asked}
    assert at["claude"][0] == {"limit": "1000"} and at["claude"][1]["x-api-key"] == KEYS["anthropic"] and at["claude"][1]["anthropic-version"]
    assert at["/v1beta/models"][0] == {"pageSize": "1000"} and at["/v1beta/models"][1]["x-goog-api-key"] == KEYS["gemini"]
    assert at["openai"][0] == {} and at["openai"][1]["authorization"] == f"Bearer {KEYS['openai_compat']}"
    claude_, gemini, openai_ = (of(state, p) for p in ("anthropic", "gemini", "openai_compat"))
    # The newest of each line, by the service's own field and day; a model that ends is never the first of its line.
    assert names(claude_, first=True) == ["claude-opus-5-6", "claude-sonnet-5-6", "claude-new-thing", "claude-haiku-4-5-20251001", "claude-undated"]
    assert names(claude_, first=False) == ["claude-opus-5-5", "claude-opus-4-5-20251101"]  # and the retired one is not there
    assert [(m["name"], m["ends"]) for m in claude_["models"][-1:]] == [("Claude Opus 4 5 20251101", "2027-01-22")]
    assert names(gemini, first=True) == ["gemini-helium", "gemini-4-neon", "gemini-3.8-flash", "gemma-4-31b-it"]
    assert names(gemini, first=False) == ["gemini-3.6-flash", "gemini-2.5-pro", "gemini-flash-latest"]
    assert names(openai_, first=True) == ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6-luna", "gpt-5.4-mini", "ft:gpt-6-luna:image-shop::1"]
    assert names(openai_, first=False) == ["gpt-6.1-sol", "chat-latest", "gpt-5.4-mini-2026-03-17", "gpt-5.1"]
    assert openai_["left_out"] == ["gpt-image-2.6-flare", "gpt-6.2-cyber", "gpt-5.5-pro", "gpt-5.3-codex", "text-embedding-3-small", "whisper-1"]
    assert not any(set(m) - {"choice", "model", "name", "also", "first", "rank", "ends", "ending"} for a in state["answerers"] for m in a["models"])


@pytest.mark.parametrize("page", [1, 2, 5])
def test_every_page_is_read(service: Service, tmp_path: Path, page: int) -> None:
    whole = manager(tmp_path / "a").ask_for_models()
    service.page = page
    parts = manager(tmp_path / "b").ask_for_models()
    assert [sorted(names(a)) for a in parts["answerers"]] == [sorted(names(a)) for a in whole["answerers"]]


def test_a_list_without_an_end_is_a_trouble_and_not_a_loop(service: Service, tmp_path: Path) -> None:
    service.endless = True
    assert "did not come to an end" in of(manager(tmp_path, "openai_compat").ask_for_models(), "openai_compat")["trouble"]


def test_it_is_kept_and_asked_for_again_when_it_is_old(service: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = manager(tmp_path, "anthropic")
    m.ask_for_models()
    m.ask_for_models()
    again = CloudProviderManager(config_dir=tmp_path / "conf", store_mode="file")  # after a restart, without asking
    assert len(names(of(again.get_public_state(), "anthropic"))) == 7 and len(service.asked) == 1
    now = cloud_lists.time.time()
    monkeypatch.setattr(cloud_lists.time, "time", lambda: now + cloud_lists.OLD_AFTER_S + 1)
    service.lists["claude"].insert(0, claude("claude-fable-6", "fable", "2026-12-24"))
    assert names(of(again.ask_for_models(), "anthropic"))[0] == "claude-fable-6" and len(service.asked) == 2


def test_another_key_or_address_does_not_see_the_kept_list(service: Service, tmp_path: Path) -> None:
    m = manager(tmp_path, "anthropic")
    m.ask_for_models()
    m.update_config({"provider": "anthropic", "api_key": "sk-ant-another-one"})
    assert of(m.get_public_state(), "anthropic")["asked_at"] == 0
    m.ask_for_models()
    assert [h["x-api-key"] for _, _, h in service.asked] == [KEYS["anthropic"], "sk-ant-another-one"]


def test_when_it_cannot_be_read_the_old_names_stand_there_and_it_is_said(service: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service.status = 401
    m = manager(tmp_path)
    state = m.ask_for_models()
    for provider, known in (("anthropic", CLAUDE), ("gemini", cloud_models.GEMINI_DEFAULT_MODEL), ("openai_compat", OPENAI_NEW)):
        a = of(state, provider)
        assert names(a) == [known] and "HTTP 401: invalid key" in a["trouble"] and a["asked_at"] == 0
    assert not any(k in json.dumps(state) for k in KEYS.values())
    service.status = 200
    assert not any(a["trouble"] for a in m.ask_for_models()["answerers"])  # the next opening asks again
    service.shutdown()
    service.server_close()
    now = cloud_lists.time.time()
    monkeypatch.setattr(cloud_lists.time, "time", lambda: now + 2 * cloud_lists.OLD_AFTER_S)
    a = of(m.ask_for_models(), "anthropic")
    assert "could not be reached" in a["trouble"] and len(names(a)) == 7 and a["asked_at"]  # the last list stays


def test_no_key_stands_in_the_kept_file(service: Service, tmp_path: Path) -> None:
    manager(tmp_path).ask_for_models()
    kept = tmp_path / "conf" / "cloud_models.json"
    assert not any(k in kept.read_text() for k in KEYS.values()) and kept.stat().st_mode & 0o77 == 0


def test_nobody_is_asked_without_an_account_or_with_cloud_models_off(service: Service, tmp_path: Path) -> None:
    m = CloudProviderManager(config_dir=tmp_path / "conf", store_mode="file")
    m.ask_for_models()
    m.update_config({"enable_cloud_models": True})
    assert m.ask_for_models()["answerers"] == []
    m.update_config({"provider": "anthropic", "api_key": KEYS["anthropic"]})
    m.get_public_state()  # the page is only opened
    m.update_config({"enable_cloud_models": False})
    m.ask_for_models()
    assert service.asked == []


def test_a_name_that_is_gone_and_the_one_that_the_maker_names(service: Service, tmp_path: Path) -> None:
    state = manager(tmp_path).ask_for_models()
    gone = of(state, "anthropic")["gone"]
    assert gone["claude-sonnet-4-5"] == "claude-sonnet-5-6"
    assert "claude-opus-4-1" not in gone  # its successor is not in this list either, so none is named
    assert "claude-opus-4-5-20251101" not in gone  # still listed
    assert of(state, "gemini")["gone"]["gemini-3.7-flash"] == "gemini-3.8-flash"


def test_a_server_of_ones_own_is_shown_as_it_lists(service: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(cloud_models.OFFICIAL_ADDRESSES, "openai", "https://api.openai.com")
    service.lists["openai"] = [{"id": "my/image-talker"}, {"id": "gpt-6-luna"}]
    m = manager(tmp_path, "openai_compat", base_url=f"{service.url}/v1/chat/completions")
    assert of(m.get_public_state(), "openai_compat")["models"] == []  # KVDeck knows no names there
    assert names(of(m.ask_for_models(), "openai_compat"), first=True) == ["my/image-talker", "gpt-6-luna"]


@pytest.mark.parametrize("spec,want", [("anthropic", "claude-opus-5-6"), ("gemini", "gemini-helium"), ("openai/", "gpt-6.3-astra")])
def test_the_terminal_takes_the_first_of_the_list_and_says_so(service: Service, spec: str, want: str) -> None:
    adapter = create_adapter_from_spec(spec, api_key="sk-not-a-key-12345")
    assert adapter.default_model == want and f"No model was named, so {want} answers" in adapter.preset_said
    named = create_adapter_from_spec(f"{spec.strip('/')}/of-mine", api_key="sk-not-a-key-12345")
    assert (named.default_model, named.preset_said, len(service.asked)) == ("of-mine", "", 1)
    service.status = 500
    other = create_adapter_from_spec(spec, api_key="sk-not-a-key-other")
    assert other.default_model in cloud_models.DEFAULT_MODELS.values() and "a name that KVDeck knew before" in other.preset_said


def test_studio_without_a_saved_name_does_the_same(service: Service, tmp_path: Path) -> None:
    m = manager(tmp_path)
    assert {p: c["default_model"] for p, c in m.get_public_state()["providers"].items() if p in KEYS} == dict.fromkeys(KEYS, "")
    said = m.execute_cloud_chat(provider="openai_compat", model=None, messages=[{"role": "user", "content": "2+2"}])
    assert said["model"] == "gpt-6.3-astra" and "gpt-6.3-astra answers" in said["notice"]
    m.update_config({"provider": "openai_compat", "default_model": "gpt-5.1"})
    assert m.execute_cloud_chat(provider="openai_compat", model=None, messages=[{"role": "user", "content": "2+2"}])["notice"] == ""
    m.update_config({"provider": "openai_compat", "default_model": ""})
    assert m.get_public_state()["providers"]["openai_compat"]["default_model"] == ""


PAGE = """
import { modelField, whoSectionHtml } from "./studio_v2/modules/who_answers.js";
const state = JSON.parse(process.argv[1]);
const st = (choice, more = {}) => ({ cloudProviders: state, studioState: { activeThreadId: "a", threads: [{ id: "a", answer_with: choice }] }, ...more });
const out = { fresh: whoSectionHtml(st(""), "Q"), deep: whoSectionHtml(st("openai_compat:gpt-6.1-sol"), "Q"), gone: whoSectionHtml(st("anthropic:claude-sonnet-4-5"), "Q"),
  dated: whoSectionHtml(st("anthropic:claude-haiku-4-5"), "Q"), field: modelField(state, "gemini") };
state.answerers = state.answerers.slice(0, 1); out.one = whoSectionHtml(st(""), "Q");
console.log(JSON.stringify(out));
"""


def test_the_menu(service: Service, tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not here")
    state = manager(tmp_path).ask_for_models()
    done = subprocess.run([node, "--input-type=module", "-e", PAGE, json.dumps(state)], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    at_once = lambda html, pid: html.split(f'data-who="{pid}"')[1].split("who-rest")[0].count("data-answer-with")  # noqa: E731
    assert at_once(out["fresh"], "openai_compat") == 3 and at_once(out["one"], "openai_compat") == 5
    assert out["fresh"].count("is-active") == 1  # the local model: nobody has chosen another
    assert at_once(out["deep"], "openai_compat") == 4 and out["deep"].index("gpt-6.1-sol") < out["deep"].index("gpt-6.3-astra")
    assert "Not in the list of Claude (any more). Named in its place: claude-sonnet-5-6" in out["gone"]
    assert "any more" not in out["dated"]  # the same model under its other name
    assert "Ends January 22, 2027" in out["fresh"] and "Claude Opus 5 6" in out["fresh"] and "gemini-helium" in out["field"]
