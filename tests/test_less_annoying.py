"""What a real user would trip over in ordinary work. Hidden files stay hidden all the same."""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import CallerView, StudioKernel
from kvlink.studio.mcp_server import KVDeckMemoryMCPServer
from kvlink.studio.server import create_server
from test_brick_fronts import FrontAdapter
from test_hidden_from_models import TextOnly
from test_studio_v2_notices import PROGRAM, ROOT

FILES = {"a.md": "The birch grows.\n", "b.md": "The ash grows.\n", "own.md": "The rowan grows.\n", "tagged.md": "---\ntags: [private]\n---\nThe elm grows.\n",
         ".env.example": "MODE=\n", ".env": "MODE=secret\n", "tests/data/cert.pem": "CERT\n", "calc/secrets/store.py": "X = 1\n"}


@pytest.fixture
def make(tmp_path: Path):
    made = []

    def kernel(adapter=None, rules=None) -> StudioKernel:
        ws = tmp_path / "ws"
        for name, text in FILES.items():
            (ws / name).parent.mkdir(parents=True, exist_ok=True)
            (ws / name).write_text(text)
        if rules is not None:
            write(ws, rules)
        k = StudioKernel(ws, adapter=adapter or TextOnly(), state_dir=tmp_path / "state",
                         guardrails=GuardrailsEngine(ws, audit_path=tmp_path / "a.jsonl", floor_path=tmp_path / "none.json"))
        made.append(k)
        return k
    yield kernel
    for k in made:
        k.close()


def write(ws: Path, rules) -> None:
    (ws / ".kvstudio").mkdir(exist_ok=True)
    (ws / ".kvstudio/guardrails.json").write_text(rules if isinstance(rules, str) else json.dumps(rules))


def asked(k: StudioKernel) -> str:
    done = list(k.stream_chat("What grows?", enable_tools=False))
    assert not [p for n, p in done if n == "error"], done
    return json.dumps(k.compose_chat_context("What grows?")["messages"])


def events(k: StudioKernel, **about) -> list[str]:
    return [e["payload"].get("text", "") for e in k.event_journal.replay_after(0, principal="human")["events"] if about.items() <= e["payload"].items()]


@pytest.mark.parametrize("git", [True, False])
def test_the_copy_for_lane_b_has_what_git_has(make, git: bool) -> None:
    k = make(rules={"locked_paths": ["own.md"]})
    if git:
        (k.workspace_root / ".gitignore").write_text("/.env\n")
        for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=a", "-c", "user.email=a@b", "commit", "-qm", "x"]):
            subprocess.run(["git", *args], cwd=k.workspace_root, check=True, capture_output=True)
    k.coding_ab.clone_dir_a_to_b()
    copy = Path(k.coding_ab._session["dir_b"])
    there = {p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file() and ".git" not in p.relative_to(copy).parts}
    assert {"a.md", "b.md"} <= there and not {".env", "own.md", "tagged.md"} & there
    assert (there >= {"tests/data/cert.pem", "calc/secrets/store.py"}) is git and ".env.example" in there
    assert not k.coding_ab._get_kernel_for_dir(copy).model_may_see("tests/data/cert.pem")


def test_the_usual_state_folder_gets_its_rights_quietly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("KVLINK_STATE_DIR", raising=False)
    home = tmp_path / ".local/state/kvlink"
    home.mkdir(parents=True)
    home.chmod(0o775)
    (tmp_path / "ws").mkdir()
    k = StudioKernel(tmp_path / "ws", adapter=TextOnly())
    assert stat.S_IMODE(home.stat().st_mode) == 0o700 and k.standing_notices() == [] and "Other users" not in capsys.readouterr().out
    k.close()


def test_another_state_folder_is_left_as_it_is_and_said_at_the_start_only(tmp_path: Path, capsys) -> None:
    (tmp_path / "ws").mkdir()
    (tmp_path / "s").mkdir()
    (tmp_path / "s").chmod(0o755)
    k = StudioKernel(tmp_path / "ws", adapter=TextOnly(), state_dir=tmp_path / "s", guardrails=GuardrailsEngine(tmp_path / "ws", audit_path=tmp_path / "a.jsonl", floor_path=tmp_path / "n"))
    assert stat.S_IMODE((tmp_path / "s").stat().st_mode) == 0o755 and k.standing_notices() == [] and "Other users" in capsys.readouterr().out
    k.close()


def test_a_slip_in_the_rules_keeps_those_from_before(make) -> None:
    k = make(rules={"locked_paths": ["own.md"]})
    for f in ("a.md", "own.md"):
        k.mount_file(f)
    write(k.workspace_root, '{"locked_paths": ["own.md"],,}')
    text = asked(k)
    assert "birch" in text and "rowan" not in text
    assert len(k.standing_notices()) == 1 and "those from before go on" in k.standing_notices()[0]


def test_rules_that_were_never_read_let_a_question_without_files_through(make) -> None:
    k = make(rules="{,}")
    k.mount_file("a.md")
    text = asked(k)
    assert "What grows?" in text and "birch" not in text and "models see no files" in k.standing_notices()[0]


def test_a_misspelt_key_is_a_notice_and_no_more(make) -> None:
    k = make(rules={"locked_path": ["own.md"], "deny_tags": ["private"]})
    k.mount_file("a.md")
    assert "birch" in asked(k)
    assert "'locked_path'" in k.standing_notices()[0] and "'locked_paths'" in k.standing_notices()[0]
    assert not k.model_may_see("tagged.md")


class Page:
    def __init__(self, k: StudioKernel, tmp_path: Path) -> None:
        self.server = create_server(port=0, workspace=k.workspace_root, adapter_override=k.adapter, state_dir=tmp_path / "state2", floor_path=tmp_path / "none.json")
        self.k = self.server.kernel
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def call(self, path: str, body=None, human: bool = True, method=None):
        head = {"Content-Type": "application/json", **({"X-Studio-Human-Token": self.k.guardrails.human_token} if human else {})}
        req = urllib.request.Request(f"http://127.0.0.1:{self.server.server_address[1]}{path}", None if body is None else json.dumps(body).encode(), head, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())


@pytest.fixture
def page(make, tmp_path: Path):
    p = Page(make(rules={"locked_paths": ["own.md", "b.md"]}), tmp_path)
    yield p
    p.server.shutdown()
    p.server.server_close()
    p.k.close()


@pytest.mark.parametrize("how", ["one lock less", "no file"])
def test_a_lock_that_was_taken_away_by_hand_waits_for_one_click(page: Page, how: str) -> None:
    k = page.k
    assert page.call("/api/studio/state")[1]["notice_buttons"] == []
    if how == "no file":
        (k.workspace_root / ".kvstudio/guardrails.json").unlink()
    else:
        write(k.workspace_root, {"locked_paths": ["b.md"]})
    (one,) = page.call("/api/studio/state")[1]["notice_buttons"]
    assert "own.md" in one["text"] and ("b.md" in one["text"]) is (how == "no file")
    assert page.call("/api/studio/state", human=False)[1].get("notice_buttons") in ([], None)
    assert not k.model_may_see("own.md")
    assert page.call(one["call"], {}, human=False, method="PUT")[0] == 403 and not k.model_may_see("own.md")
    assert page.call(one["call"], {}, method="PUT")[0] == 200
    assert k.model_may_see("own.md") and k.model_may_see("b.md") is (how == "no file")
    assert page.call("/api/studio/state")[1]["notice_buttons"] == []


def test_a_lock_that_is_put_back_needs_no_click(page: Page) -> None:
    write(page.k.workspace_root, {"locked_paths": ["b.md"]})
    assert page.k.notice_buttons()
    write(page.k.workspace_root, {"locked_paths": ["b.md", "own.md", "a.md"]})
    assert page.k.notice_buttons() == [] and not page.k.model_may_see("a.md")
    write(page.k.workspace_root, {"locked_paths": ["b.md", "own.md"]})
    assert "a.md" in page.k.notice_buttons()[0]["text"]


def test_loading_says_when_the_model_does_not_get_the_file(make) -> None:
    k = make(rules={"locked_paths": ["own.md"]})
    assert "notice" not in k.mount_file("a.md")
    (k.workspace_root / "conf.yml").write_text("---\nprivate: true\n---\nx: 1\n")
    for name in ("own.md", "conf.yml"):
        text = k.mount_file(name)["notice"]
        assert name in text and "does not get it" in text and len(text) < 120
    assert len(events(k, quiet=True)) == 2


def test_a_tag_that_the_agent_wrote_does_not_stop_it(make) -> None:
    k = make(rules={"default_file_mode": "rw"})
    view = k.model_view()
    assert k.hidden_since(view, ["a.md"]) == []
    k.write_file("a.md", "---\nprivate: true\n---\nThe birch grows.\n", actor="agent", approval_granted=True)
    assert not k.model_may_see("a.md") and k.hidden_since(view, ["a.md"]) == []
    (k.workspace_root / "a.md").write_text("---\nprivate: true\n---\nThe birch grows. Mine.\n")  # now the person has written
    assert k.hidden_since(view, ["a.md"]) == ["a.md"]


def test_a_lock_of_the_person_counts_over_the_agents_tag(make) -> None:
    k = make(rules={"default_file_mode": "rw"})
    k.write_file("a.md", "---\nprivate: true\n---\nThe birch grows.\n", actor="agent", approval_granted=True)
    write(k.workspace_root, {"default_file_mode": "rw", "locked_paths": ["a.md"]})
    assert k.hidden_since(k.model_view(), ["a.md"]) == ["a.md"]


@pytest.mark.parametrize("path", ["/api/studio/scout/run", "/api/studio/subagent/run"])
def test_a_name_of_the_callers_own_means_the_open_conversation(page: Page, path: str) -> None:
    body = {"task": "look", "scout_paths": ["a.md"], "paths": ["a.md"]}
    assert page.call(path, {**body, "thread_id": "my-script"})[0] == 200
    code, answer = page.call(path, {**body, "thread_id": "thr_00000000"})  # one that was deleted
    assert code == 409 and "does not exist any more" in answer["error"]


@pytest.mark.parametrize("answer", ["busy", "silent"])
def test_forget_while_the_server_is_busy_is_no_failure(make, answer: str) -> None:
    class Slow(FrontAdapter):
        def evict_brick(self, *a, **kw):
            if answer == "silent":
                raise TimeoutError("no answer")
            return {"ok": True, "deferred": True}

    k = make(Slow())
    k.mount_file("a.md")
    k.sync_kv()
    got = k.forget_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "a.md"))
    if answer == "busy":
        assert got["ok"] and "soon" in got and "error" not in got and events(k, level="warning") == [] and k.standing_notices() == []
    else:
        assert not got["ok"] and "not fully forgotten" in got["error"] and events(k, level="warning")


def test_an_agent_may_save_a_core_in_the_project(make, tmp_path: Path) -> None:
    k = make(rules={"locked_paths": ["mine"]})
    m = KVDeckMemoryMCPServer(k)
    assert m._place_for_cores(str(k.workspace_root / "cores")) == str(k.workspace_root / "cores")
    assert m._place_for_cores("x") == str((k.state_dir / "cores/x").resolve())
    for bad in (tmp_path / "elsewhere", k.workspace_root / "mine", k.workspace_root / ".git", k.workspace_root / ".kvstudio", k.workspace_root / "../x", k.workspace_root):
        with pytest.raises(ValueError):
            m._place_for_cores(str(bad))


def test_events_keep_steps_and_checkpoints(make) -> None:
    k = make(rules={"locked_paths": ["own.md"]})
    got = k.event_for_agents("timeline_span_start", {"checkpoint_id": "ck_1", "label": "<think> R2 (streaming…)"})
    assert got == {"checkpoint_id": "ck_1", "label": "<think> R2 (streaming…)"}
    assert k.event_for_agents("x", {"label": "Reply R1 (streaming…) own.md"})["label"] == "[redacted]"


def node(program: str, module: str):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    done = subprocess.run(["node", "--input-type=module", "-e", program], env={**os.environ, "MODULE": str(ROOT / "studio_v2/modules" / module)}, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_button_of_a_notice() -> None:
    program = PROGRAM[:PROGRAM.index("const out = [];")] + """
let clicks = 0;
const b = { text: "looser", button: "Use it", run: () => { clicks++; return Promise.resolve(); } };
n.setStanding([], [b]);
const row = () => doc.getElementById("studio-notices")?.kids[0];
const out = [row().kids.map((x) => x.textContent)];
row().kids[2].onclick(); out.push(clicks);
n.setStanding([], []); out.push(seen());
n.setStanding(["damaged"], [b]); close(0); out.push(seen());
n.setStanding(["damaged"], [b]); out.push(seen(), clicks);
console.log(JSON.stringify(out));
"""
    assert node(program, "notices.js") == [["looser", "Close", "Use it"], 1, [], ["damaged"], ["damaged"], 1]


def test_a_skin_of_the_project_folder_hears_of_visible_files_only() -> None:
    program = """
const { outsideSkin } = await import(process.env.MODULE);
const asked = [];
const o = outsideSkin(async (p) => { asked.push(p); if (p.includes("hidden")) throw new Error("404"); return {}; }, () => {});
console.log(JSON.stringify([await o.visiblePath("a b.md"), await o.visiblePath("hidden.md"), await o.visiblePath(null), asked]));
"""
    assert node(program, "outside_skin.js") == ["a b.md", None, None, ["/api/studio/file?path=a%20b.md&actor=agent", "/api/studio/file?path=hidden.md&actor=agent"]]
