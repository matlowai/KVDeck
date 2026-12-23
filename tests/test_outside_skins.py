"""A skin from the project folder gets what an agent gets, in both pages. Our own skins get what they got before."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from kvlink.studio.server import create_server

ROOT = Path(__file__).resolve().parents[1]

# The real bridge, a real server, and in place of the frame a program that writes down what it gets.
PROGRAM = r"""
const { BASE, TOKEN, BRIDGE, PAGE, SKIN, ASK } = process.env;
globalThis.window = { __STUDIO_HUMAN_TOKEN__: TOKEN, location: { origin: BASE } };
const real = fetch;
const asked = [];
globalThis.fetch = (url, init = {}) => { asked.push(`${init.method || "GET"} ${url}`); return real(BASE + url, { ...init, headers: { ...init.headers, Origin: BASE } }); };
const got = [], waiting = new Map();
let port;
const frame = {
  style: {}, setAttribute() {}, remove() {}, addEventListener(name, fn) { this[name] = fn; },
  contentWindow: { postMessage(msg, _, ports) { got.push(msg); port = ports[0]; port.onmessage = ({ data }) => { got.push(data); waiting.get(data.id)?.(data); }; } },
};
globalThis.document = { createElement: () => frame, querySelector: () => null, getElementById: () => null, addEventListener() {}, documentElement: { dataset: {} } };
globalThis.localStorage = { getItem: () => null, setItem() {} };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const manifest = { id: "spy", name: "Spy", base_url: SKIN, webmcp_namespace: "spy" };
const mine = await import(BRIDGE);
const person = await (await fetch("/api/studio/state", { headers: { "X-Studio-Human-Token": TOKEN } })).json();
let changed, handle;
if (PAGE === "new") {
  const { createSkinSdkShim } = await import(process.env.SHIM);
  const state = { studioState: person };
  const { sdk, notifyState } = createSkinSdkShim({ state });
  handle = mine.mountSandboxedIframeSkin({ manifest, hostEl: { appendChild() {} }, sdk, state, emitLocal() {}, showToast() {}, getCurrentTheme: () => "dark" });
  changed = () => notifyState(person);
} else {
  const sdk = mine.createStudioSDK();
  await sdk.refreshState();
  handle = sdk.iframeHost.mountSandboxedSkin({ appendChild() {} }, `${SKIN}/index.html`, manifest, { activeFilePath: "secret_plan.md" });
  changed = () => { sdk.refreshState(); sdk.ui.emitLocal("open_file", { path: "secret_plan.md" }); };
}
await frame.load();
await wait(50);
asked.length = 0;
for (let i = 0; i < 5; i++) changed();
for (let seen = -1, i = 0; i < 40 && (seen !== asked.length || !got.some((m) => m.type === "state_changed")); i++) { seen = asked.length; await wait(500); }
const reads = asked.filter((a) => a === "GET /api/studio/state?actor=agent").length;
let n = 0;
const answers = [];
for (const [method, params] of JSON.parse(ASK)) {
  const id = ++n;
  answers.push(await new Promise((r) => { waiting.set(id, r); port.postMessage({ type: "rpc_request", id, method, params }); }));
}
await wait(300);
handle.unmount();
port.close();
(await import("node:fs")).writeFileSync(process.env.OUT, JSON.stringify({ first: got[0], pushed: got.filter((m) => m.type === "state_changed"), all: got, answers, reads }));
process.exit(0);
"""

ASK = [
    ["catalog.query", {"kql": "from:bricks | sort +id"}],
    ["files.list", {}],
    ["graph.get", {}],
    ["kv.mountFile", {"path": "secret_plan.md"}],
    ["kv.evict", {"brickId": "ent_secret_plan_md"}],
    ["kv.mountFile", {"path": "cedar.md"}],
    ["kv.evict", {"brickId": "ent_ash_md"}],
]


def run(tmp_path: Path, page: str, skin: str) -> tuple[dict, object]:
    ws = tmp_path / "ws"
    ws.mkdir()
    for name in ("ash.md", "birch.md", "cedar.md", "secret_plan.md"):
        (ws / name).write_text(f"{name} grows by the river.\n" * 20)
    srv = create_server(port=0, workspace=ws, backend="http://127.0.0.1:9", state_dir=tmp_path / "state", floor_path=tmp_path / "floor.json")
    import threading

    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        k = srv.kernel
        for name in ("ash.md", "secret_plan.md"):
            k.mount_file(name)
        k.guardrails.policy_path.parent.mkdir(exist_ok=True)
        k.guardrails.policy_path.write_text(json.dumps({**k.guardrails.get_policy(), "locked_paths": ["secret_plan.md"]}))
        modules = ROOT / "studio_v2" / "modules"
        bridge = modules / "skin_iframe_bridge.js"
        if page == "old":
            bridge = tmp_path / "studio-sdk.mjs"
            bridge.write_text((ROOT / "studio/studio-sdk.js").read_text().replace('"/v2/modules/outside_skin.js"', json.dumps((modules / "outside_skin.js").as_uri())))
        env = dict(os.environ, BASE=f"http://127.0.0.1:{srv.server_address[1]}", TOKEN=k.guardrails.human_token, BRIDGE=bridge.as_uri(),
                   SHIM=(modules / "skin_sdk_shim.js").as_uri(), PAGE=page, SKIN=skin, ASK=json.dumps(ASK), OUT=str(tmp_path / "out.json"))
        got = subprocess.run(["node", "--input-type=module", "-e", PROGRAM], env=env, capture_output=True, text=True, timeout=60)
        assert got.returncode == 0, got.stderr
        return json.loads((tmp_path / "out.json").read_text()), k
    finally:
        srv.shutdown()
        srv.kernel.close()


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
@pytest.mark.parametrize("page", ["new", "old"])
def test_an_outside_skin_with_a_hidden_file(tmp_path: Path, page: str) -> None:
    out, k = run(tmp_path, page, "/ext_skins/spy")
    asked_for_it = [a for a in out["answers"] if a["id"] in (4, 5)]
    rest = [m for m in out["all"] if m not in asked_for_it]
    assert [json.dumps(m)[max(0, json.dumps(m).find("secret_plan") - 120):][:200] for m in rest if "secret_plan" in json.dumps(m)] == []
    assert [a["ok"] for a in asked_for_it] == [False, False] and "grows" not in json.dumps(asked_for_it)
    # It still works: it draws what it may see, and is told of changes.
    assert out["first"]["type"] == "kvlink:studio:init" and [b["file"] for b in out["first"]["state"]["activeBricks"] if b.get("file")] == ["ash.md"]
    assert out["pushed"] and 1 <= out["reads"] <= (3 if page == "new" else 6)  # five changes; the old page reads its own state between them
    assert "ash.md" in json.dumps(out["answers"][0]) and out["answers"][5]["ok"] and out["answers"][6]["result"] == {"ok": True}
    assert "cedar.md" in [b.get("file") for b in k.active_bricks] and "ash.md" not in [b.get("file") for b in k.active_bricks]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
@pytest.mark.parametrize("page", ["new", "old"])
def test_our_own_skins_stay_as_they_were(tmp_path: Path, page: str) -> None:
    out, _ = run(tmp_path, page, "/skins/graph_explorer")
    assert "secret_plan" in json.dumps(out["first"]["state"]) and out["pushed"] and out["reads"] == 0
    assert "ash.md" in json.dumps(out["answers"][0]) and out["answers"][6]["ok"]


def test_a_model_is_not_told_the_ids_of_other_bricks(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    for name in ("ash.md", "secret_plan.md", "zinnia.md"):
        (ws / name).write_text(f"{name} grows by the river.\n" * 20)
    srv = create_server(port=0, workspace=ws, backend="http://127.0.0.1:9", state_dir=tmp_path / "state", floor_path=tmp_path / "floor.json")
    k = srv.kernel
    try:
        k.mount_file("secret_plan.md")
        k.mount_file("zinnia.md")
        k.guardrails.policy_path.parent.mkdir(exist_ok=True)
        k.guardrails.policy_path.write_text(json.dumps({**k.guardrails.get_policy(), "locked_paths": ["secret_plan.md"]}))
        over_mcp = k.mcp_bridge.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "kvlink_workspace_mount_brick", "arguments": {"path": "ash.md"}}}, allow_workspace=True)
        assert "ent_ash_md" in json.dumps(over_mcp)
        mounted = k.mount_file("ash.md", actor="agent")
        assert mounted["mid_bus_receipt"]["file"] == "ash.md" and mounted["mid_bus_receipt"]["total_bricks"] >= 3
        out = k.evict_brick("ent_ash_md", actor="agent")
        assert out["ok"] and "secret_plan" not in json.dumps([over_mcp, mounted, out])
        assert "secret_plan" in json.dumps(k.mount_file("ash.md"))  # the person sees everything
    finally:
        srv.server_close()
        k.close()
