"""How loaded files are joined is a setting of the workspace: every place follows it, and without it nothing changes.

Read from the requests that a pretended model server gets.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core import kvdeckd
from kvlink.os_core import KVDeckDaemon, KVOSRuntime
from kvlink.studio.adapters import COMPOSE_MODES, HeliosAdapter, select_compose_mode_for_k
from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.config_registry import RuntimeConfigStore, workspace_config_path
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.mcp_server import KVDeckMemoryMCPServer
from test_os_brick_fronts import serve, source, typed  # noqa: F401

DECAY, ORTHO = COMPOSE_MODES
ASK = [{"role": "user", "content": "What is hidden_size?"}]


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("KVLINK_STATE_DIR", str(tmp_path / "state"))
    return tmp_path / "state"


def folder(tmp_path: Path, bricks: int, name: str = "ws") -> Path:
    """A project of so many files that they make `bricks` bricks with the opening text."""
    ws = tmp_path / name
    ws.mkdir()
    for i in range(bricks - 1):
        (ws / f"f{i:02}.py").write_text(source(f"f{i:02}.py", i))
    return ws


def names(ws: Path) -> list[str]:
    return sorted(p.name for p in ws.glob("f*.py"))


def choose(ws: Path, mode: str | None) -> None:
    if mode is not None:
        RuntimeConfigStore(workspace_config_path(ws)).update({"compose_mode": mode})


def studio(ws: Path, url: str) -> StudioKernel:
    adapter = HeliosAdapter(base_url=url)
    adapter.health()
    return StudioKernel(ws, adapter=adapter)


# --- the places. Each gives back the mode and the number of bricks of its last question, and the mode it tells the user. ---


def last(engine: Any) -> tuple[str, int]:
    assert not engine.refused
    return engine.chats[-1]["kvlink_compose_mode"], len(engine.chats[-1]["kvlink_brick_ids"])


def at_chat(ws: Path, url: str, engine: Any) -> tuple[str, int, str]:
    rt = KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True)
    for n in names(ws):
        assert rt.handle_slash_command(f"/mount {n}")["ok"]
    said = [e["compose_mode"] for e in rt.run_turn("What is hidden_size?") if e.get("type") == "done"]
    rt.close()
    return *last(engine), said[0]


def at_daemon(ws: Path, url: str, engine: Any) -> tuple[str, int, str]:
    rt = KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True)
    daemon = KVDeckDaemon(rt, port=0, backend_url=url)
    mounted = daemon.handle_mount({"paths": names(ws)})
    assert mounted["ok"]
    body = daemon._prepare_flare_proxy_payload({"messages": ASK})
    assert daemon._prepare_flare_proxy_payload({"messages": ASK, "compose_mode": "naive_zero"})["compose_mode"] == "naive_zero"
    rt.close()
    return body["compose_mode"], len(body["brick_ids"]), daemon.get_status()["compose_mode"]


def at_studio(ws: Path, url: str, engine: Any) -> tuple[str, int, str]:
    k = studio(ws, url)
    for n in names(ws):
        k.mount_file(n)
    done = [p for e, p in k.stream_chat(ASK, enable_tools=False, context_mode="kv_os", allow_native_bricks=True) if e == "done"]
    k.close()
    return *last(engine), done[-1].get("receipt", done[-1])["compose_mode"]


def agent(k: StudioKernel, engine: Any) -> tuple[str, int, str]:
    for n in names(k.workspace_root):
        k.mount_file(n)
    said = [p["compose_mode"] for e, p in CodingAgentRunner(k, mode="kv_os", max_rounds=1).run("Check") if e == "mount"]
    return *last(engine), said[-1]


def at_agent(ws: Path, url: str, engine: Any) -> tuple[str, int, str]:
    k = studio(ws, url)
    try:
        return agent(k, engine)
    finally:
        k.close()


def at_copy_for_a_comparison(ws: Path, url: str, engine: Any) -> tuple[str, int, str]:
    k = studio(ws, url)
    try:
        return agent(k.coding_ab._get_kernel_for_dir(Path(k.coding_ab.clone_dir_a_to_b()["dir_b"])), engine)
    finally:
        k.close()


CHATS = [at_chat, at_daemon, at_studio]
AGENTS = [at_agent, at_copy_for_a_comparison]


@pytest.fixture(autouse=True)
def the_daemon_joins(monkeypatch: Any) -> None:
    """Pi's requests join no stored files today. Its mode has to be right when that is switched on."""
    monkeypatch.setattr(kvdeckd, "JOIN_STORED_FILES", True)


@pytest.mark.parametrize("setting", [None, DECAY, ORTHO])
@pytest.mark.parametrize("bricks", [3, 7, 8, 17, 33, 34])
@pytest.mark.parametrize("place", [*CHATS, *AGENTS])
def test_every_place(tmp_path: Path, serve: Any, place: Any, bricks: int, setting: str | None) -> None:
    ws = folder(tmp_path, bricks)
    choose(ws, setting)
    engine, url = serve()
    sent, count, said = place(ws, url, engine)
    assert count == bricks if place in CHATS else count >= 3  # the agent packs small files together
    before = ORTHO if place in CHATS and 8 <= bricks <= 33 else DECAY  # above it the server would work on the processor for seconds
    assert sent == said == (setting or before)


@pytest.mark.parametrize("setting", [DECAY, ORTHO])
def test_two_bricks_keep_the_exact_state(tmp_path: Path, serve: Any, setting: str) -> None:
    ws = folder(tmp_path, 2)
    choose(ws, setting)
    for place in (at_chat, at_studio):
        assert place(ws, *reversed(serve()))[0] == "naive_last"


def test_a_change_counts_from_the_next_question_and_only_in_its_workspace(tmp_path: Path, serve: Any) -> None:
    one, two = (folder(tmp_path, 9, n) for n in ("one", "two"))
    engine, url = serve()
    kernels = [studio(ws, url) for ws in (one, two)]
    runtimes = [KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True) for ws in (one, two)]
    daemon = KVDeckDaemon(runtimes[0], port=0, backend_url=url)
    for ws, k, rt in zip((one, two), kernels, runtimes):
        for n in names(ws):
            k.mount_file(n)
            rt.handle_slash_command(f"/mount {n}")

    def modes() -> list[str]:
        out = []
        for k in kernels:
            list(k.stream_chat(ASK, enable_tools=False, context_mode="kv_os", allow_native_bricks=True))
            out.append(last(engine)[0])
        for rt in runtimes:
            list(rt.run_turn("What is hidden_size?"))
            out.append(last(engine)[0])
        assert daemon.get_status()["compose_mode"] == daemon._prepare_flare_proxy_payload({"messages": ASK})["compose_mode"] == out[2]
        return out

    assert modes() == [ORTHO] * 4
    kernels[0].update_studio_config({"compose_mode": DECAY})
    assert modes() == [DECAY, ORTHO, DECAY, ORTHO]
    assert DECAY in runtimes[1].handle_slash_command(f"/bus join {DECAY}")["output"]
    kernels[1].update_studio_config({"swarm_max_workers": 3})  # saving something else keeps what the chat has set
    assert modes() == [DECAY] * 4
    kernels[0].update_studio_config({"compose_mode": "auto"})
    assert modes() == [ORTHO, DECAY, ORTHO, DECAY]
    for x in (*kernels, *runtimes):
        x.close()


@pytest.mark.parametrize("setting", [None, DECAY, ORTHO])
def test_routing_over_mcp_and_a_request_with_its_own_mode(tmp_path: Path, serve: Any, setting: str | None) -> None:
    ws = folder(tmp_path, 3)
    choose(ws, setting)
    k = studio(ws, serve()[1])
    server = KVDeckMemoryMCPServer(k)
    text = source("f00.py")
    route = lambda **a: server.call_tool("kvdeck_classify_and_route", {"text_or_path": text, **a})["compose_mode"]  # noqa: E731
    assert route() == route(compose_mode="auto") == (setting or DECAY)
    assert route(compose_mode=ORTHO) == ORTHO and route(compose_mode="naive_zero") == "naive_zero"
    assert k._join_apart(["a"] * 4) == (setting or "naive_last") and k._join_apart(["a"]) == "naive_last"  # scouts, helpers, lanes
    k.close()


def test_a_mode_given_to_the_chat_wins(tmp_path: Path, serve: Any) -> None:
    ws = folder(tmp_path, 9)
    choose(ws, DECAY)
    engine, url = serve()
    rt = KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True, compose_mode=ORTHO)
    for n in names(ws):
        rt.handle_slash_command(f"/mount {n}")
    list(rt.run_turn("What is hidden_size?"))
    assert last(engine)[0] == ORTHO
    rt.close()


def test_the_typed_command(tmp_path: Path, serve: Any) -> None:
    ws = folder(tmp_path, 3)
    engine, url = serve()
    out = typed(ws, url, *[f"/mount {n}" for n in names(ws)], "/bus join", f"/bus join {ORTHO}")
    assert "joined with: auto (now " in out and f"joined with: {ORTHO}" in out
    assert last(engine) == (ORTHO, 3)


def test_an_unknown_mode_is_auto_and_says_so_once(tmp_path: Path, capfd: Any) -> None:
    store = RuntimeConfigStore(path := workspace_config_path(tmp_path))
    res = store.update({"compose_mode": "tomorrows_mode"})
    assert res["values"]["compose_mode"] == "auto" and "'tomorrows_mode' is not known" in store.snapshot()["compose_notice"]
    path.write_text(json.dumps({"workspace_compose_mode": "tomorrows_mode"}))
    capfd.readouterr()
    again = RuntimeConfigStore(path)
    assert [again.compose_setting() for _ in range(3)] == ["auto"] * 3
    out, err = capfd.readouterr()
    assert not out and len(err.splitlines()) == 1 and "auto is used" in err


def test_a_file_of_an_older_studio(tmp_path: Path) -> None:
    """It wrote its default, which nothing followed, beside every other setting. Only the other value was somebody's choice."""
    path = tmp_path / "config.json"
    for old, now in ((ORTHO, "auto"), (DECAY, DECAY)):
        path.write_text(json.dumps({"compose_mode": old, "swarm_max_workers": 3}))
        store = RuntimeConfigStore(path)
        assert (store.compose_setting(), store.get("swarm_max_workers")) == (now, 3)
        store.update({"swarm_max_workers": 4})
        assert RuntimeConfigStore(path).compose_setting() == now


def test_a_third_mode_is_one_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(COMPOSE_MODES, "third", "a new way")
    choose(tmp_path, "third")
    assert select_compose_mode_for_k(9, setting=RuntimeConfigStore(workspace_config_path(tmp_path)).compose_setting()) == "third"


def test_only_the_rule_has_an_upper_end() -> None:
    assert [select_compose_mode_for_k(k) for k in (8, 33, 34, 95)] == [ORTHO, ORTHO, DECAY, DECAY]
    assert select_compose_mode_for_k(95, setting=ORTHO) == select_compose_mode_for_k(95, requested=ORTHO) == ORTHO  # who chose it gets it
    assert select_compose_mode_for_k(34, k_threshold=2) == select_compose_mode_for_k(34, k_threshold=None) == DECAY


def test_no_setting_writes_no_file(tmp_path: Path, state: Path) -> None:
    KVOSRuntime(folder(tmp_path, 3), HeliosAdapter(base_url="http://127.0.0.1:9"), offline=True).close()
    assert [p.name for p in state.iterdir()] == ["chat"] and not list(state.rglob("*config*"))  # the talk's own record, no setting


def test_the_select_in_both_studios(tmp_path: Path) -> None:
    """Names and text come from the server; what is picked is saved; a refusal puts the old value back."""
    store = RuntimeConfigStore(tmp_path / "c.json")
    store.update({"compose_mode": DECAY})
    script = """
      import { readFileSync } from "node:fs";
      const [v1, v2, snap] = process.argv.slice(1);
      const config = JSON.parse(readFileSync(snap));
      const field = config.schema.find((f) => f.key === "compose_mode");
      const { renderKeystoneAndComposePanelHtml } = await import(v1);
      const picked = (html) => [...html.matchAll(/<option value="([^"]*)"( ?selected)?/g)].map((m) => (m[2] ? "*" : "") + m[1]);
      const out = { v1: picked(renderKeystoneAndComposePanelHtml(config.values, {}, field)) };

      const heard = {}, sent = [];
      const select = { addEventListener: (_, f) => (heard.change = f), focus() {} };
      const row = { hidden: true, innerHTML: "", querySelector: () => select };
      const host = { innerHTML: "", querySelector: (q) => (q === "#set-compose-mode-row" ? row : null) };
      globalThis.document = {
        getElementById: (id) => (id === "settings-pane-memory" ? host : null),
        querySelector: () => null, querySelectorAll: () => [],
        createElement: () => ({ classList: { add() {}, remove() {} }, setAttribute() {}, append() {}, appendChild() {}, remove() {}, style: {} }),
        body: { appendChild() {}, append() {} },
      };
      let refuse = false;
      globalThis.fetch = async (path, init = {}) => {
        if (init.method === "POST") {
          sent.push([path, JSON.parse(init.body)]);
          Object.assign(config.values, JSON.parse(init.body));
        }
        return { ok: !refuse, status: refuse ? 500 : 200, headers: { get: () => null }, text: async () => JSON.stringify(refuse ? { error: "no" } : config) };
      };
      const wait = () => new Promise((r) => setTimeout(r, 20));
      const { createSettingsModalController } = await import(v2);
      createSettingsModalController({ state: {} }).open("memory");
      await wait();
      out.v2 = picked(row.innerHTML);
      out.shown = !row.hidden && row.innerHTML.includes("too close to call");
      await heard.change({ target: { value: "auto" } });
      out.after = picked(row.innerHTML);
      out.sent = sent.slice();
      refuse = true;
      const target = { value: "decay_blend" };
      await heard.change({ target });
      out.back = target.value;
      console.log(JSON.stringify(out));
    """
    (tmp_path / "snap.json").write_text(json.dumps(store.snapshot()))
    root = Path(__file__).resolve().parents[1]
    urls = [(root / p).as_uri() for p in ("studio/config_reflection_ui.js", "studio_v2/modules/settings_modal.js")]
    run = subprocess.run([shutil.which("node") or "node", "--input-type=module", "-e", script, *urls, str(tmp_path / "snap.json")], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout.splitlines()[-1])
    assert out["v1"] == out["v2"] == ["auto", f"*{DECAY}", ORTHO] and out["shown"]
    assert out["sent"] == [["/api/studio/config", {"compose_mode": "auto"}]] and out["after"] == ["*auto", DECAY, ORTHO] and out["back"] == "auto"
