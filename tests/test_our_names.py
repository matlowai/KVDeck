"""KVDeck is made in one lab, and nobody else should meet that lab's machines, people or addresses: not in a question, a label or a message."""
from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from kvlink.chimera.prosody_dsp import DEFAULT_PERSONA_PRESETS
from kvlink.studio import servers
from kvlink.studio.agent_policy import VALID_CONTEXT_MODES
from kvlink.studio.cockpit_contract import APPROVED_RENDER_TEMPLATES, COCKPIT_TOOL_NAMES
from kvlink.studio.cockpit_ops import CockpitOperationError, check_lane, is_card_lane
from kvlink.studio.config_registry import CONFIG_PRESETS
from kvlink.studio.memory_core import SOUL_PRESETS
from kvlink.studio.mission_control_plugin import build_default_mission_control_registry
from kvlink.studio.pipeline_topology import DEFAULT_MOUTH_CATALOG, DEFAULT_PLATOEAR_ADAPTERS
from test_stop_answer import SERVICES, Model, Studio, model, studios  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
OURS = re.compile(r"blackforge|box0|dylan|10\.77\.|\bigor\b|_igor|igor_|/mnt/", re.I)
# Names inside the code: fields of a request, file names of ears, old names that are still understood. Nobody is shown them.
INSIDE = re.compile(
    r"(_catalog_)?igor_audio_url|igor|build_igor_(direct_audio|recording)_request|BACKEND_KIND_SGLANG_IGOR|blackforge_|_moss_to_igor"
    r"|platoear_v(5|61_omni)_moss_to_igor(_bridge\.safetensors)?|--chimera-igor-audio-url|chimera_igor_audio_url|KVDECK_CHIMERA_IGOR_AUDIO_URL")


def keeps_files(model: Model) -> None:  # noqa: F811
    """The pretended server also takes files, as a local one does: they are part of the question."""
    handler = model.http.RequestHandlerClass
    chat = handler.do_POST

    def do_POST(self: Any) -> None:
        if not self.path.startswith("/v1/kv/"):
            return chat(self)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        model.raw.append((self.path, [], json.dumps(body)))
        self.say({"ok": True, "brick_id": body.get("brick_id"), "n_tokens": 64, "n_pages": 1, "total_tokens": 64, "total_pages": 1})

    know = handler.do_GET
    handler.do_GET = lambda self: self.say({"error": "no such route"}, 404) if self.path.startswith("/v1/kv/") else know(self)  # type: ignore[method-assign]
    handler.do_POST = do_POST


def ours(text: str) -> list[str]:
    return [text[max(0, m.start() - 40):m.end() + 40] for m in OURS.finditer(text)]


@pytest.mark.parametrize("mode", [None, *VALID_CONTEXT_MODES])
@pytest.mark.parametrize("service", SERVICES)
def test_the_first_question(service: str, mode: Any, studios: Any, model: Model, monkeypatch: Any, tmp_path: Path) -> None:  # noqa: F811
    monkeypatch.setattr(servers, "settings_file", lambda: tmp_path / "no.json")
    model.scripts = [[("text", "One."), ("end",)]]
    keeps_files(model)
    s: Studio = studios(SERVICES[service](model.url))
    (work_list := s.kernel.workspace_root / ".lab_ops" / "mission_control_v1.json").parent.mkdir(exist_ok=True)
    work_list.write_text("{}")  # without one the chat is told of one of these tools only
    s.kernel.mount_file("words.py")
    assert s.ask("What is A?", thread=s.kernel.active_thread_id, context_mode=mode).end()["ok"]
    sent = json.dumps([[path, headers, body] for path, headers, body in model.raw], default=str)
    assert "What is A?" in sent and all(name in sent for name in COCKPIT_TOOL_NAMES)  # the whole question, with all tools of the page
    assert ours(sent.replace(str(tmp_path), "")) == []


def test_every_shipped_label() -> None:
    ears = [{k: v for k, v in e.items() if k not in ("adapter_id", "checkpoint", "checkpoint_path")} for e in DEFAULT_PLATOEAR_ADAPTERS]
    for shipped in (CONFIG_PRESETS, SOUL_PRESETS, DEFAULT_PERSONA_PRESETS, APPROVED_RENDER_TEMPLATES, DEFAULT_MOUTH_CATALOG, ears):
        assert shipped and ours(repr(shipped)) == []


def test_every_text_in_the_code() -> None:
    """All strings of the Python code but its descriptions, and the page without its comments."""
    found = []
    for path in sorted((ROOT / "kvlink").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        described = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                     and n.body and isinstance(n.body[0], ast.Expr)}
        found += [f"{path.name}:{n.lineno}: {n.value[:80]}" for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                  and id(n) not in described and OURS.search(n.value) and not INSIDE.fullmatch(n.value)]
    for folder in ("studio", "studio_v2"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.suffix in (".js", ".html", ".css", ".json", ".md", ".ts"):
                text = path.read_text(encoding="utf-8", errors="replace")
                found += [f"{path.name}:{i}: {line.strip()[:80]}" for i, line in enumerate(text.splitlines(), 1)
                          if OURS.search(line.replace("igor_audio_url", "")) and not re.match(r"\s*(//|\*|/\*)", line)]
    assert found == []


# --- the lanes of a work queue come from the queue ---

ADD = {"action": "add_render", "title": "A film", "template": APPROVED_RENDER_TEMPLATES[0], "provenance": "live_render"}


def queue_of(tmp_path: Path, *items: dict[str, Any], **more: Any) -> Any:
    lab = tmp_path / ".lab_ops"
    lab.mkdir()
    (lab / "work_queue.json").write_text(json.dumps({"generation": 1, "items": list(items), **more}))
    (lab / "mission_control_v1.json").write_text(json.dumps({"generation": 1, "ready_frontier": [i for i in items if i["status"] == "queued"]}))
    return build_default_mission_control_registry(tmp_path)


def test_the_lanes_are_those_of_the_queue(tmp_path: Path) -> None:
    items = [{"id": "a", "title": "A", "lane": "attic:0", "status": "queued"}, {"id": "b", "title": "B", "lane": "attic:1", "status": "done"},
             {"id": "c", "title": "C", "lane": "human_anna", "status": "queued"}]
    reg = queue_of(tmp_path, *items, paused_lanes={"cpu": {"paused": True}})
    assert reg.snapshot()["lanes"] == ["attic:0", "attic:1", "cpu", "human_anna"]  # also one that has nothing to do now
    with pytest.raises(CockpitOperationError, match="There is no lane 'cellar:0' here. The lanes are: attic:0, attic:1, cpu, human_anna."):
        reg.queue_action({**ADD, "lane": "cellar:0"})
    assert reg.queue_action({**ADD, "lane": "attic:1"})["ok"]
    assert reg.queue_action({"action": "pause_new_dispatch", "lane": "person"})["ok"]  # the queue's own name for it is used
    kept = json.loads((tmp_path / ".lab_ops" / "work_queue.json").read_text())
    assert kept["paused_lanes"]["human_anna"]["paused"] and "person" not in kept["paused_lanes"] and kept["items"][:3] == items


def test_a_queue_without_lanes_takes_any_name(tmp_path: Path) -> None:
    reg = queue_of(tmp_path)
    assert reg.snapshot()["lanes"] == []
    assert reg.queue_action({**ADD, "lane": "my card"})["ok"]


def test_lanes_for_a_card_and_for_a_person() -> None:
    assert [is_card_lane(x) for x in ("attic:0", "any_attic", "cpu", "person", "human_anna")] == [True, True, False, False, False]
    assert check_lane("person", ["person", "human_anna"]) == "person" and check_lane("person", []) == "person"


def test_proposals_check_the_lane_too(studios: Any, model: Model, tmp_path: Path) -> None:  # noqa: F811
    from kvlink.studio.cockpit_actions import CockpitActions

    actions = CockpitActions(studios(SERVICES["openai"](model.url)).kernel, queue_of(tmp_path, {"id": "a", "title": "A", "lane": "attic:0", "status": "queued"},
                                                                                      {"id": "c", "title": "C", "lane": "human_anna", "status": "queued"}))
    assert actions.prepare("cockpit.reprioritize_item", {**ADD, "lane": "attic:0"})["ok"]
    for lane, said in (("cellar:0", "There is no lane 'cellar:0'"), ("person", "Select a GPU lane"), ("human_anna", "Select a GPU lane")):
        with pytest.raises(CockpitOperationError, match=said):
            actions.prepare("cockpit.reprioritize_item", {**ADD, "lane": lane})


PAGE = """
import { renderLanes } from "./studio_v2/modules/cockpit_console.js";
import { createCockpitTools } from "./studio_v2/modules/cockpit_tools.js";
const [snap, manifest] = JSON.parse(process.argv[1]);
globalThis.fetch = async () => new Response(JSON.stringify(manifest), { headers: { "Content-Type": "application/json" } });
const tools = createCockpitTools({ cockpit: { snapshot: async () => snap, setManifest() {} }, normalize: (x) => x });
const ask = (lane) => tools.execute("cockpit.list_queue", { lane });
console.log(JSON.stringify({ render: renderLanes(snap), none: renderLanes({ lanes: [] }), wrong: await ask("cellar:0"), right: await ask("attic:0"), person: await ask("person") }));
"""


def test_the_page(tmp_path: Path) -> None:
    from kvlink.studio.cockpit_contract import get_cockpit_manifest

    node = shutil.which("node")
    if not node:
        pytest.skip("node is not here")
    snap = queue_of(tmp_path, {"id": "a", "title": "A", "lane": "attic:0", "status": "queued"}, {"id": "c", "title": "C", "lane": "human_anna", "status": "queued"}).snapshot()
    done = subprocess.run([node, "--input-type=module", "-e", PAGE, json.dumps([snap, get_cockpit_manifest(capabilities={"bound_approvals": True})])], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    assert out["render"] == ["attic:0"] and out["none"] == []
    assert out["wrong"]["error"] == 'There is no lane "cellar:0" here. The lanes are: attic:0, human_anna.'
    assert [out[k]["data"]["total"] for k in ("right", "person")] == [1, 1] and out["person"]["data"]["items"][0]["lane"] == "human_anna"
