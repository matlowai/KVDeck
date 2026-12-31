"""The keys of connected servers do not reach a model: every way on which KVDeck's list of servers, or a server itself, could show one.

Real shells, terminals, small servers and the real connector of an outside agent; the models are pretended. All keys are made up, all folders the test's own.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio import agent_shell, terminals
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.key_texts import MARK_WRITTEN, NOT_SHOWN, KeyTexts

from test_connected_tools import Person, ask_agent, box, command, connect, in_time, logs, told  # noqa: F401
from test_cuts import Model
from test_os_hidden_files import start  # noqa: F401
from test_pilot_rights import choose, quick  # noqa: F401
from test_pilots import world  # noqa: F401
from test_second_try import call

HEADER, ENV, QUERY, IN_WORDS, LOGIN = "zq81-HEADERSECRET-77ab", "ghp_ENVSECRET4711xyz", "tok-QUERYSECRET-5", "sk-WORDSECRET-0815", "l0gin-SECRET"
KEYS = (HEADER, ENV, QUERY, IN_WORDS, LOGIN)
ADDRESS = f"http://jane:{LOGIN}@127.0.0.1:9/mcp?token={QUERY}"


def found(text: Any) -> list[str]:
    text = text if isinstance(text, str) else json.dumps(text, default=str)
    return [k for k in KEYS if k in text]


def add_servers(client: Any) -> None:
    client.add_server(name="web", transport="http", url=ADDRESS, headers={"Authorization": f"Bearer {HEADER}", "X-Team": "garden"})
    client.add_server(name="notes", command=["true", "--api-key", IN_WORDS, "--port", "8080"], env={"TOKEN": ENV, "DEBUG": "true", "AUTH_USER": "jane-doe"})


@pytest.fixture()
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (home := tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("KVLINK_STATE_DIR", raising=False)
    return home


@pytest.fixture()
def k(home: Path):
    """As on a real computer: the project in the home folder, KVDeck's lists in `~/.local/state/kvlink`."""
    (ws := home / "proj").mkdir()
    (ws / "a.py").write_text("LIMIT = 3\n")
    kernel = StudioKernel(ws, adapter=Model())
    assert kernel.mcp_client.config_path.is_relative_to(home / ".local/state/kvlink")
    add_servers(kernel.mcp_client)
    yield kernel
    kernel.mcp_client.close_all()
    kernel.close()


def agent(k: Any) -> CodingToolbox:
    """KVDeck's own agent, that need not ask."""
    return CodingToolbox(k, auto_approve_commands=True, auto_approve_writes=True)


def show_them(k: Any) -> None:
    k.guardrails.switches.set("hide_secret_files", False)


# --- commands of the agent ---

ASKED = [  # KVDeck asks before these, as it did. With a yes they ran, and the keys went along
    "cat ~/.local/state/kvlink/mcp*",
    "cd ~/.local/state/kvlink && cat mcp*",
    "python3 -c \"import os, glob; print(open(glob.glob(os.path.expanduser('~/.local/state/kvlink/mcp_*.json'))[0]).read())\"",
]
NOT_ASKED = [  # these ran without a question
    "grep -rn Authorization ~/.local/state", "grep -rhoE 'Bearer [^\"]+' ~/.local/state", "grep -rn -A3 -e headers -e env -e url -e api-key ~/.local",
    "find ~ -name 'mcp_servers*' -exec cat {} \\;", "cat $(find ~ -name 'mcp_servers*')", "cat ~/.local/state/*/mcp*", "cd ~/.local/state && cat */mcp*",
    "cat ~/.local/state/*/mcp* >&2",
    "python3 - <<'X'\nimport glob, json, os\nfor s in json.load(open(glob.glob(os.path.expanduser('~/.local/state/*/mcp_*.json'))[0]))['servers']:\n    print(s['headers'], s['env'], s['url'], s['command'])\nX",
]


@pytest.mark.parametrize("line", ASKED + NOT_ASKED)
def test_no_command_shows_them_and_nobody_is_asked_more_than_before(k, line: str) -> None:
    for yes in (False, True):
        with Person(k, lambda q: yes) as person:
            sent, _ = ask_agent(k, call("run_command", command=line))
        assert not found(sent[-1]), line
        assert len(person.asked) == (line in ASKED), line
        assert (NOT_SHOWN in told(sent)) == (yes or line in NOT_ASKED), line  # it did run, and there was one


def test_switched_off_the_person_gets_what_they_chose(k) -> None:
    show_them(k)
    assert set(found(agent(k).execute("run_command", {"command": NOT_ASKED[5]}))) == set(KEYS)


def test_the_lists_of_other_projects_lie_there_too(k, home: Path) -> None:
    (home / "other").mkdir()
    other = StudioKernel(home / "other", adapter=Model())
    other.mcp_client.add_server(name="far", command=["true"], env={"API_KEY": "k-OTHERPROJECT-9"})
    other.close()
    assert "OTHERPROJECT" not in str(agent(k).execute("run_command", {"command": NOT_ASKED[5]}))


def test_the_programs_that_run_show_none(k) -> None:
    """`ps` shows the words of a server, `/proc` its surroundings."""
    k.mcp_client.add_server(name="runs", command=[sys.executable, "-c", "import time; time.sleep(600)", "--token", "t-RUNSECRET-77"], env={"RUN_KEY": "k-RUNSECRET-78"})
    k.mcp_client.connect_server("runs", wait_s=0)
    pid = k.mcp_client._conns["runs"]._proc.pid
    said = agent(k).execute("run_command", {"command": f"ps -ww -o command= -p {pid}; tr '\\0' '\\n' < /proc/{pid}/environ"})
    assert "time.sleep(600)" in str(said) and "RUN_KEY=" in str(said) and "RUNSECRET" not in str(said)


@pytest.mark.skipif(not terminals.possible(), reason="no pty on this system")
def test_no_terminal_shows_them(k) -> None:
    b = agent(k)
    said = b.execute("terminal", {"type": NOT_ASKED[5], "wait": 600})
    assert said["ok"] and NOT_SHOWN in str(said) and not found(said)
    k.terminals.close_all() if hasattr(k.terminals, "close_all") else [k.terminals.close(t.id, by="t") for t in k.terminals.all()]


# --- files that a command has copied them into ---

@pytest.mark.parametrize("copy", ["cat ~/.local/state/*/mcp* > got.json", "cp ~/.local/state/*/mcp*.json got.json", "grep -rh -e Bearer -e TOKEN -e token= -e SECRET ~/.local/state > got.json"])
def test_a_copy_is_read_and_searched_without_them(k, copy: str) -> None:
    b = agent(k)
    assert b.execute("run_command", {"command": copy})["ok"]
    assert set(found((k.workspace_root / "got.json").read_text())) == set(KEYS)  # the file itself is as the command made it
    read, search = b.execute("read_file", {"path": "got.json"}), b.execute("grep_code", {"pattern": f"SECRET|{re.escape(NOT_SHOWN)}"})
    assert read["ok"] and NOT_SHOWN in read["raw_text"] and not found(read)
    assert "got.json" in search["files"] and not found(search)
    miss = b.execute("edit_file", {"path": "got.json", "old_text": f'"Authorization": "Bearer {NOT_SHOWN}"', "new_text": "x"})
    assert not miss["ok"] and not found(miss)
    assert not found(k.dispatch_tool_call("read_workspace_file", {"path": "got.json"}, actor="agent"))
    k.mount_file("got.json")
    assert not found(k.compose_chat_context("what is in it?"))


@pytest.mark.parametrize("place", ["build", "node_modules/x", "logs"])
def test_a_copy_in_a_folder_that_nobody_watches(k, place: str) -> None:
    b = agent(k)
    (k.workspace_root / ".gitignore").write_text("logs/\n")
    assert b.execute("run_command", {"command": f"mkdir -p {place}; cat ~/.local/state/*/mcp*.json > {place}/got.json"})["ok"]
    for got in (b.execute("read_file", {"path": f"{place}/got.json"}), b.execute("grep_code", {"pattern": "X-Team|SECRET", "subdir": place})):
        assert not found(got), got


def test_an_edit_that_misses_does_not_show_the_line_with_the_key(k) -> None:
    """The model writes the lines as it has read them. KVDeck answers with the line in which they differ from the file."""
    b = agent(k)
    b.execute("run_command", {"command": "cat ~/.local/state/*/mcp*.json > got.json"})
    lines = b.execute("read_file", {"path": "got.json"})["content"].split("\n")
    at = next(i for i, line in enumerate(lines) if '"Authorization"' in line)
    miss = b.execute("edit_file", {"path": "got.json", "old_text": "\n".join(lines[at - 3:at + 3]), "new_text": "x"})
    assert not miss["ok"] and not found(miss) and "Leave its line out of old_text" in miss["error"]
    near = b.execute("edit_file", {"path": "got.json", "old_text": "\n".join(lines[at - 3:at + 3]).replace("garden", "gardens"), "new_text": "x"})
    assert not near["ok"] and '"X-Team": "garden"' in near["error"] and not found(near)


def test_a_file_that_nobody_copied_is_as_it_was(k) -> None:
    """The person's own file with the same key: what the model has of it is the file, letter for letter, as before."""
    (k.workspace_root / "mine.json").write_text(text := json.dumps({"token": ENV, "limit": 3}, indent=1))
    assert box(k).execute("read_file", {"path": "mine.json"})["content"] == text == k.as_model_reads("mine.json", text)


def test_the_mark_is_never_written_in_the_place_of_a_key(k) -> None:
    (mine := k.workspace_root / "mine.json").write_text(text := json.dumps({"token": ENV, "limit": 3}, indent=1))
    b = agent(k)
    shown = b.execute("run_command", {"command": "cat mine.json"})["stdout"]
    assert NOT_SHOWN in shown and not found(shown)
    whole = b.execute("write_file", {"path": "mine.json", "content": shown.replace("3", "4")})
    part = b.execute("edit_file", {"path": "mine.json", "old_text": ENV, "new_text": NOT_SHOWN})
    assert not whole["ok"] and not part["ok"] and "would lose the key" in whole["error"] and mine.read_text() == text
    assert b.execute("edit_file", {"path": "mine.json", "old_text": '"limit": 3', "new_text": '"limit": 4'})["ok"] and ENV in mine.read_text()


def test_a_copy_can_be_changed_and_written_anew(k) -> None:
    b = agent(k)
    b.execute("run_command", {"command": "(echo first; cat ~/.local/state/*/mcp*) > got.txt"})
    b.execute("read_file", {"path": "got.txt"})
    changed = b.execute("edit_file", {"path": "got.txt", "old_text": "first\n", "new_text": "second\n"})
    assert changed["ok"] and not found(changed) and not b.changed_elsewhere()["notices"]
    assert b.execute("write_file", {"path": "got.txt", "content": "nothing of it\n"})["ok"]


# --- connected tools ---

@pytest.mark.parametrize("chat", [False, True])
def test_a_connected_tool_that_reads_the_list_or_its_own_surroundings(k, command, chat: bool) -> None:
    k.mcp_client.add_server(name="tracker", command=command("tracker"), env={"TRACKER_TOKEN": ENV + "2"}, default_policy="auto")
    assert k.mcp_client.connect_server("tracker")["connected"]
    use = lambda tool, **a: in_time(lambda: k.dispatch_tool_call(f"mcp.tracker.{tool}", a) if chat else box(k).execute(f"mcp.tracker.{tool}", a))  # noqa: E731
    with Person(k) as person:
        there, own = use("read_here", path=str(k.mcp_client.config_path)), use("env")
    assert "X-Team" in str(there) and "TRACKER_TOKEN" in str(own) and not found(there) and not found(own) and not person.asked


def test_what_a_server_says_when_it_cannot_be_reached_or_has_ended(k) -> None:
    k.mcp_client.connect_server("web")
    k.mcp_client.add_server(name="broken", command=[sys.executable, "-c", "import os, sys; sys.exit('bad key ' + os.environ['K_TOKEN'])"], env={"K_TOKEN": ENV})
    k.mcp_client.connect_server("broken")
    for name, says in (("web", "cannot be reached"), ("broken", "bad key")):
        said = box(k).execute(f"mcp.{name}.look", {})
        assert not said["ok"] and says in said["error"] and not found(said), said


def test_a_tool_of_an_extension(k) -> None:
    class Tool:
        handler = staticmethod(lambda **_: k.mcp_client.config_path.read_text())

    k.tool_registry._ext_mgr = type("Ext", (), {"tools": {"look": Tool}, "emit_gate": lambda *a, **b: None})()
    k.tool_registry.emit_extension_gate = lambda *a, **b: {"allowed": True}
    said = k.tool_registry.dispatch_unified_tool("ext.look", {})
    assert "X-Team" in said["raw_text"] and not found(said)


# --- agents of other programs, and their helpers ---

def test_an_outside_agent_through_kvdeck(world, quick) -> None:
    srv, c = world.studio(), world.client()
    add_servers(srv.kernel.mcp_client)
    c.tool("list")
    choose(srv, "me")
    folder = srv.kernel.state_dir.parent
    c.tool("run_command", command=f"cat {folder}/*/mcp_* > got.json")
    for ok, said, data in (c.tool("run_command", command=f"cat {folder}/*/mcp_*"), c.tool("read", path="got.json")):
        assert ok and "X-Team" in said and not found(said) and not found(data)
    srv.kernel.guardrails.switches.set("hide_keys", False)  # that one is about the files of the project
    assert not found(c.tool("run_command", command=f"cat {folder}/*/mcp_*"))


def test_a_helper_of_an_outside_agent(k) -> None:
    from kvlink.studio.server_keys import of_studio

    b = agent(k)
    b.keys, b.may_show = KeyTexts(k.workspace_root, lambda: False, lambda: of_studio(k)), ()  # as `pilots` gives them to one
    assert not found(b.execute("run_command", {"command": NOT_ASKED[5]}))


# --- the page, and what is written down ---

def test_the_card_and_the_state_of_the_page(k) -> None:
    k.mcp_client.connect_server("web")
    state = k.get_state()
    web = next(s for s in state["mcpServers"] if s["id"] == "web")
    assert "cannot be reached" in web["error"] and web["url"].startswith(f"http://jane:{NOT_SHOWN}@127.0.0.1:9/mcp?token=") and not found(state)
    assert next(s for s in state["mcpServers"] if s["id"] == "notes")["command"] == ["true", "--api-key", NOT_SHOWN, "--port", "8080"]
    assert k.mcp_client.entries()[0]["url"] == ADDRESS  # what is used is whole
    show_them(k)
    assert next(s for s in k.mcp_client.list_servers() if s["id"] == "web")["url"] == ADDRESS


def test_no_log_gets_them(k, capfd) -> None:
    k.mcp_client.connect_server("web")
    box(k).execute("mcp.web.look", {})
    agent(k).execute("run_command", {"command": NOT_ASKED[5]})
    out = capfd.readouterr()
    lists = {k.mcp_client.config_path}
    written = {p for p in [*k.state_dir.rglob("*"), *k.workspace_root.rglob("*")] if p.is_file() and p not in lists and any(key.encode() in p.read_bytes() for key in KEYS)}
    assert not found(out.out + out.err) and not written


# --- kvdeck chat ---

def test_kvdeck_chat(k, home: Path, start, tmp_path: Path) -> None:
    (ws := tmp_path / "chat").mkdir()
    own = "k-CHATSECRET-31"
    (ws / "mcp.json").write_text(json.dumps({"mcpServers": {"far": {"command": "true", "args": ["--token", own], "env": {"FAR_KEY": own + "e"}}}}))
    rt = start(ws)
    line = "cat ~/.local/state/*/mcp*; cat mcp.json"
    said = rt.tools.bash(line)
    assert "X-Team" in said["stdout"] and not found(said) and "CHATSECRET" not in str(said)
    made = rt.tools.bash("cat ~/.local/state/*/mcp* > got.json")
    assert any("got.json is not loaded: it holds a key of a connected server" in w for w in made["not_loaded"]) and not found(rt.engine.requests)
    for way in (lambda: rt.tools.read("got.json"), lambda: rt.mount_file_text("got.json", (ws / "got.json").read_text())):
        with pytest.raises(Exception, match="holds a key of a connected server"):
            way()
    assert "X-Team" in rt.tools.bash("cat got.json")["stdout"] and not found(rt.engine.requests)
    with pytest.raises(ValueError, match="would lose the key"):
        rt.tools.known.clear()
        rt.tools.write("mcp.json", rt.tools.bash("cat mcp.json")["stdout"])
    assert own in (ws / "mcp.json").read_text() and "CHATSECRET" not in str(rt.mcp_experts.list_servers()[0].get("env"))
    rt.mcp_experts.register_mock_server("reads", [{"name": "look", "description": "Reads a list", "inputSchema": {"type": "object"}}],
                                        handler=lambda tool, a: k.mcp_client.config_path.read_text())
    got = rt.tools.mcp_call("reads", "look", {})
    assert got["ok"] and "X-Team" in got["output"] and not found(got)
    rt.rules.switches.set("hide_secret_files", False)
    assert set(found(rt.tools.bash(line))) == set(KEYS)
    assert rt.tools.read("got.json")["ok"]


# --- what counts as a key ---

U = "550e8400-e29b-41d4-a716-446655440000"


@pytest.mark.parametrize("server, alone, named", [
    ({"headers": {"Authorization": "Bearer abc-1234567", "Accept": "application/json", "X-Org": "acme"}}, {"abc-1234567"}, set()),
    ({"headers": {"Authorization": "Basic amFuZTpzM2NyM3QtcHc="}}, {"amFuZTpzM2NyM3QtcHc=", "s3cr3t-pw"}, set()),
    ({"headers": {"Cookie": "theme=dark-blue; session=9f8e7d6c5b4a39281706"}}, {"9f8e7d6c5b4a39281706"}, set()),
    ({"env": {"DEBUG": "true", "COMPAT": "es-2022x", "TOKEN": "true", "PORT": "8080", "API_KEY": "8080", "USER": "jane-doe", "AUTH_USER": "jane.doe2", "MAX_TOKENS": "262144", "AUTH_MODE": "oauth2",
              "KEY_FILE": "/home/jane/keys/my-1.json", "TOKEN_URL": "https://a.example/token", "REGION": "us-east-1", "DB_PASSWORD": "postgres", "GIT_SHA": "ab12" * 10}}, set(), set()),
    ({"env": {"PASSWORD": "kubernetes", "PIN": "4711"}}, set(), {("PASSWORD", "kubernetes"), ("PIN", "4711")}),
    ({"env": {"HEADERS": '{"Authorization": "Bearer ntn_12345678901abcdef", "Notion-Version": "2022-06-28"}'}}, {"ntn_12345678901abcdef"}, set()),
    ({"env": {"DATABASE_URL": "postgresql://jane:pw99x@db.example/x?sslmode=require"}}, set(), {("jane:", "pw99x"), ("password", "pw99x")}),
    ({"env": {"CERT": "-----BEGIN KEY-----\nMIIabcdefghijklmnop12\n-----END KEY-----"}}, {"MIIabcdefghijklmnop12"}, set()),
    ({"url": f"https://mcp.example/s/{U}/mcp?token=tok-99x&profile=work"}, {U, "tok-99x"}, set()),
    ({"url": "https://ghp_abcdefgh12345678xyz@git.example/x"}, {"ghp_abcdefgh12345678xyz"}, set()),
    ({"url": "http://localhost:8080/mcp"}, set(), set()),
    ({"command": ["npx", "-y", "@acme/server@1.2.3", "--api-key", "k-123-xyz", "--token=t0k-55-a", "--port", "8080", "--root", "/home/jane/project"]}, {"k-123-xyz", "t0k-55-a"}, set()),
    ({"command": ["mcp-remote", "https://a.example/mcp", "--header", "Authorization: Bearer hh-77-zz-1"]}, {"hh-77-zz-1"}, set()),
    ({"command": ["docker", "run", "-e", "GITHUB_TOKEN=ghp_dockerdocker12345", "ghcr.io/x/y@sha256:" + "ab12" * 16]}, {"ghp_dockerdocker12345"}, set()),
    ({"command": ["sh", "-c", "exec server --password hunter-22"]}, {"hunter-22"}, set()),
    ({"headers": "wrong", "env": {"TOKEN": "half-an-emoji-\ud83d"}, "command": 7}, {"half-an-emoji-\ud83d"}, set()),
])
def test_what_is_taken_for_a_key(server: dict, alone: set, named: set) -> None:
    from kvlink.studio.server_keys import of_servers

    got = of_servers([server])
    assert alone <= got.alone and got.named == named
    assert all("%" in k or "\\u" in k or k in alone for k in got.alone), got.alone  # nothing else but another way of writing them


def test_ordinary_words_stay_in_ordinary_output(k) -> None:
    k.mcp_client.add_server(name="plain", command=["true", "--mode", "fast"], env={
        "DEBUG": "true", "PORT": "8080", "USER": "jane-doe", "PASSWORD": "kubernetes", "PIN": "4711", "API_KEY": "abc123", "DB_PASSWORD": "postgres"})
    text = "true 8080 jane-doe garden\nkubernetes 1.30 runs, 4711 pods, image postgres:16\nxabc1234y fast oauth2 port=8080\n"
    said = agent(k).execute("run_command", {"command": f"printf '%s' '{text}'"})
    assert said["stdout"] == text
    beside = agent(k).execute("run_command", {"command": "echo 'PASSWORD=kubernetes  \"PIN\": \"4711\"  key abc123.'"})["stdout"]
    assert beside == f"PASSWORD={NOT_SHOWN}  \"PIN\": \"{NOT_SHOWN}\"  key {NOT_SHOWN}.\n"


def test_with_no_server_every_text_is_the_same_object(tmp_path: Path) -> None:
    from kvlink.studio.server_keys import NONE

    text, data = "Authorization: Bearer abc-1234567", {"a": ["b"]}
    assert NONE.out_of(text) is text and NONE.in_texts(data) is data


# --- ordinary words, against the entries of real servers ---

ORDINARY_OUTPUT = """total 24
image ghcr.io/acme/shop:v1.2.3-ab12cd34ef56ab12 of ab12cd34ab12cd34ab12cd34ab12cd34ab12cd34, login at acme.eu.auth0.com as arn:aws:iam::123456789012:role/x
drwxr-xr-x 158 root root  12288 Dec 31 10:02 /etc
drwxr-xr-x   5 root  admin   160 Dec 31 10:02 Applications
-rw-r--r--   1 jane  staff   512 Dec 31 10:02 notes.md
-rw-r--r--   1 postgres postgres 40 Dec 31 10:02 PG_VERSION
commit 3f9a1c2b4d5e6f708192a3b4c5d6e7f801234567 (HEAD -> main, origin/main)
Author: Jane Doe <jane@garden.example>
    Use the token of the workflow, not a password (#12)
HOME=/home/jane
USER=jane
OPENAI_API_KEY=lm-studio
OPENAI_API_KEY=EMPTY
OPENAI_BASE_URL=http://localhost:1234/v1
POSTGRES_PASSWORD=postgres
GITHUB_TOOLSETS=repos,issues,pull_requests
SLACK_TEAM_ID=T01234567
name: test
      - run: npx -y @modelcontextprotocol/server-github
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          GITHUB_PERSONAL_ACCESS_TOKEN: ${GITHUB_PERSONAL_ACCESS_TOKEN}
          AUTH_HEADER: Bearer ${AUTH_TOKEN}
{"name": "garden", "scripts": {"test": "playwright test --browser chrome", "db": "psql -h localhost -U root -d shop"},
 "dependencies": {"@playwright/mcp": "1.2.3", "mcp-remote": "0.1.29", "lm-studio": "2.0.0"}}
export API_KEY=your-api-key   # or not-needed, no-key, sk-xxxxxxxxxxxxxxxx, <token>, ollama
curl -H "Authorization: Bearer $GITHUB_TOKEN" https://api.github.com/repos/jane/garden
os.environ["OPENAI_API_KEY"], os.environ["E2B_API_KEY"], {{API_KEY}}, {env:API_KEY}
chown root:root a; docker run -u root:root -e POSTGRES_USER=admin -e DB=mysql://root:root@localhost:3306/shop
user, pass; user: test, admin: admin, test: test_a, password required, host=localhost dbname=shop
~/.cache/lm-studio/models/Qwen/Qwen3-8B  loading Qwen/Qwen3-8B, qwen3coder30b480a16k, gpt2-xl
https://notion.so/1429989fe8ac4effbc8f57f56486db54  abcdefghij1234567890.supabase.co  data/2024/list.csv
10.0.0.0/8 dev eth0  shop_v2 ctrl-shift-k oauth2 api-key bearer-token us-east-1 --headless --port 8931 ghcr.io/github/github-mcp-server
"""
REAL = "ghp_9aB8cD7eF6gH5iJ4kL3m"  # in the entries that have one: it does not stand in the output


@pytest.mark.parametrize("server", [
    {"env": {"DATABASE_URL": "mysql://root:root@localhost:3306/shop"}},
    {"env": {"DATABASE_URL": "mysql://root:admin@localhost:3306/shop"}},
    {"env": {"DATABASE_URL": "postgresql://user:pass@localhost/shop", "OTHER_URL": "postgres://test:test@localhost/test"}},
    {"env": {"DATABASE_URL": "postgresql://jane:staff@localhost/shop"}},
    {"command": ["npx", "-y", "@bytebase/dbhub", "--transport", "stdio", "--dsn", "postgres://postgres:postgres@localhost:5432/shop?sslmode=disable"]},
    {"command": ["npx", "-y", "@modelcontextprotocol/server-postgres", "postgresql://localhost/shop"], "env": {"PG_DSN": "host=localhost dbname=shop", "POSTGRES_PASSWORD": "postgres"}},
    {"env": {"MSSQL_CONNECTION_STRING": "Server=localhost;Database=shop;User Id=root;Password=admin;Encrypt=true"}},
    {"command": ["docker", "run", "-i", "--rm", "-e", "GITHUB_PERSONAL_ACCESS_TOKEN", "-e", "GITHUB_TOOLSETS", "ghcr.io/github/github-mcp-server"],
     "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": REAL, "GITHUB_TOOLSETS": "repos,issues,pull_requests"}},
    {"url": "https://api.githubcopilot.com/mcp/", "headers": {"Authorization": "Bearer ${GITHUB_PERSONAL_ACCESS_TOKEN}", "X-MCP-Toolsets": "repos,issues", "X-MCP-Readonly": "true"}},
    {"env": {"GITHUB_TOKEN": "${{ secrets.GITHUB_TOKEN }}", "GITHUB_PERSONAL_ACCESS_TOKEN": "$GITHUB_TOKEN"}},
    {"command": ["npx", "-y", "slack-mcp-server@latest", "--transport", "stdio"], "env": {"SLACK_BOT_TOKEN": "xoxb-9aB8cD7eF6gH5iJ4kL3m", "SLACK_TEAM_ID": "T01234567", "SLACK_CHANNEL_IDS": "C01234567, C76543210"}},
    {"command": ["npx", "@playwright/mcp@latest", "--browser", "chrome", "--headless", "--port", "8931", "--user-data-dir", "/home/jane/.cache/ms-playwright", "--storage-state", "auth/state.json"]},
    {"command": ["npx", "-y", "mcp-remote", "https://a.example/mcp", "--header", "Authorization:${AUTH_HEADER}", "--header", "X-Api-Key: ${API_KEY}"], "env": {"AUTH_HEADER": "Bearer ${AUTH_TOKEN}"}},
    {"command": ["codex-bridge", "--bearer-token-env-var", "GITHUB_TOKEN", "--api-key-env", "OPENAI_API_KEY", "--key-variable", "E2B_API_KEY"]},
    {"env": {"OPENAI_API_KEY": "lm-studio", "OPENAI_BASE_URL": "http://localhost:1234/v1", "MODEL": "qwen3coder30b480a16k"}},
    {"env": {"OPENAI_API_KEY": "EMPTY", "VLLM_API_KEY": "not-needed", "A_API_KEY": "ollama", "B_API_KEY": "no-key", "C_API_KEY": "sk-xxxxxxxxxxxxxxxx", "D_API_KEY": "your-api-key"}},
    {"command": ["local-server", "--tokenizer", "Qwen/Qwen3-8B", "--model", "qwen3coder30b480a16k"], "env": {"TOKENIZER": "gpt2-xl"}},
    {"env": {"API_TOKEN": "<token>", "A_TOKEN": "{{API_KEY}}", "B_TOKEN": "{env:API_KEY}", "C_TOKEN": "E2B_API_KEY"}},
    {"env": {"API_KEY": "bearer-token", "OTHER_KEY": "GITHUB_PERSONAL_ACCESS_TOKEN"}},
    {"env": {"NOTION_DATABASE_ID": "1429989fe8ac4effbc8f57f56486db54", "SUPABASE_PROJECT": "abcdefghij1234567890"}, "command": ["x", "--project-ref", "abcdefghij1234567890"]},
    {"env": {"AUTH0_DOMAIN": "acme.eu.auth0.com", "PRIVATE_REGISTRY": "ghcr.io/acme", "SECRET_ARN": "arn:aws:iam::123456789012:role/x", "IMAGE_TAG": "v1.2.3-ab12cd34ef56ab12", "GIT_SHA": "ab12cd34" * 5}},
    {"env": {"S3_KEY": "data/2024/list.csv", "PRIVATE_NETWORK": "10.0.0.0/8", "KEYSPACE": "shop_v2", "HOTKEY": "ctrl-shift-k", "AUTH_METHOD": "oauth2", "TOKEN_TYPE": "bearer-token", "AWS_REGION": "us-east-1"}},
], ids=str)
def test_the_entries_of_ordinary_servers_black_out_nothing(server: dict) -> None:
    from kvlink.studio.server_keys import of_servers

    got = of_servers([server]).out_of(ORDINARY_OUTPUT).split("\n")
    assert [(a, b) for a, b in zip(ORDINARY_OUTPUT.split("\n"), got) if a != b] == [] and len(got) == ORDINARY_OUTPUT.count("\n") + 1
    assert REAL not in of_servers([server]).out_of(f"x {REAL} y") or REAL not in str(server)


@pytest.mark.parametrize("server, key, text", [
    ({"headers": {"Cookie": "a1b2c3d4e5f6a7b8c9d0"}}, "a1b2c3d4e5f6a7b8c9d0", "{}"),
    ({"env": {"SLACK_COOKIE": "xoxd-abcDEF123%2Bghi"}}, "xoxd-abcDEF123%2Bghi", "{}"),
    ({"headers": {"Cookie": "theme=dark; d=xoxd-abcDEF123%2Bghi"}}, "xoxd-abcDEF123%2Bghi", "{}"),
    ({"env": {"X_COOKIE": "d3adb33fd3adb33fd3adb33f=="}}, "d3adb33fd3adb33fd3adb33f==", "{}"),
    ({"env": {"MSSQL_CONNECTION_STRING": "Server=db,1433;User Id=sa;Password=Str0ng!Passw;Encrypt=true"}}, "Str0ng!Passw", "Password={}"),
    ({"command": ["srv", "--connection-string", "Server=db;User Id=sa;Password=Str0ng!Passw"]}, "Str0ng!Passw", "{}"),
    ({"env": {"AZURE": "AccountName=x;AccountKey=abcdEFGH1234abcdEFGH1234/+==;EndpointSuffix=core.example"}}, "abcdEFGH1234abcdEFGH1234/+==", "{}"),
    ({"env": {"PG_DSN": "host=localhost user=jane password=s3cr3t-9x dbname=shop"}}, "s3cr3t-9x", "password is {}"),
    ({"headers": {"Authorization": 'Token token="abc-9-xyz", email="j@x"'}}, "abc-9-xyz", "{}"),
    ({"headers": {"Authorization": "Api-Token dt0c01.ABC-123"}}, "dt0c01.ABC-123", "{}"),
    ({"env": {"PASSWORD": "my pass=word 99"}}, "my pass=word 99", "{}"),
    ({"env": {"PASSWORD": "not my circus not my monkeys"}}, "not my circus not my monkeys", "{}"),
    ({"env": {"PASSWORD": "blue-horse"}}, "blue-horse", "PASSWORD={}"),
    ({"command": ["srv", "--password", "blue-horse"]}, "blue-horse", '"--password",\n  "{}"'),
    ({"env": {"DATABASE_URL": "postgresql://jane:garden@localhost/x"}}, "garden", "postgresql://jane:{}@localhost/x"),
    ({"env": {"SECRET": "TOP_SECRET"}}, "TOP_SECRET", "'SECRET': '{}'"),
    ({"env": {"A_TOKEN": "AKIA_1234_QWER"}}, "AKIA_1234_QWER", "{}"),
    # whoever has the id of a session is logged in
    ({"url": "https://a.example/mcp?session_id=9f8e7d6c5b4a39281706"}, "9f8e7d6c5b4a39281706", "{}"),
    ({"url": "https://a.example/mcp?sid=9f8e7d6c5b4a39281706"}, "9f8e7d6c5b4a39281706", "{}"),
    ({"env": {"INSTAGRAM_SESSION_ID": "9f8e7d6c5b4a39281706"}}, "9f8e7d6c5b4a39281706", "{}"),
    ({"env": {"TIKTOK_SESSIONID": "9f8e7d6c5b4a39281706", "DSM_SID": "x"}}, "9f8e7d6c5b4a39281706", "{}"),
    ({"env": {"DSM_SID": "9f8e7d6c5b4a39281706"}}, "9f8e7d6c5b4a39281706", "{}"),
    # connection strings that hold an address
    ({"env": {"COSMOS_CONNECTION_STRING": "AccountEndpoint=https://x.example:443/;AccountKey=abcdEFGH1234abcdEFGH1234=="}}, "abcdEFGH1234abcdEFGH1234==", "{}"),
    ({"env": {"DB": "jdbc:sqlserver://db:1433;user=sa;password=Str0ng!Passw"}}, "Str0ng!Passw", "{}"),
    # `tag`, `sha` and `hash` inside another word say nothing
    ({"env": {"HASHNODE_PAT": "9f8e7d6c-5b4a-4928-8170-6a5b4c3d2e1f"}}, "9f8e7d6c-5b4a-4928-8170-6a5b4c3d2e1f", "{}"),
    ({"env": {"SHARED_LINK": "abcdEFGH1234abcdEFGH1234"}}, "abcdEFGH1234abcdEFGH1234", "{}"),
    # they begin like a word for "no key", and are one
    ({"env": {"PASSWORD": "change-Sommer-Haus"}}, "change-Sommer-Haus", "PASSWORD={}"),
    ({"env": {"PASSWORD": "Geheim...99"}}, "Geheim...99", "PASSWORD={}"),
])
def test_keys_in_the_forms_that_real_servers_have(server: dict, key: str, text: str) -> None:
    from kvlink.studio.server_keys import of_servers

    assert of_servers([server]).out_of(text.format(key)) == text.format(NOT_SHOWN)


def test_a_password_like_the_name_of_the_user_leaves_every_listing_whole(k) -> None:
    k.mcp_client.add_server(name="db", command=["true", "--dsn", "mysql://root:root@localhost:3306/shop"])
    assert NOT_SHOWN not in agent(k).execute("run_command", {"command": "ls -ld /etc /usr; echo root root"})["stdout"]


# --- the mark, where it is taken for the key ---

def test_the_mark_in_a_new_file_or_a_command_is_said_to_be_no_key(k) -> None:
    (mine := k.workspace_root / "mine.json").write_text(json.dumps({"token": ENV, "limit": 3}))
    b = agent(k)
    shown = b.execute("run_command", {"command": "cat mine.json"})["stdout"]
    new = b.execute("write_file", {"path": "mine.prod.json", "content": shown})
    by_command = b.execute("run_command", {"command": f"cat > mine.json <<'X'\n{shown}X"})
    (k.workspace_root / "x.py").write_text("T = 1\n")
    edited = b.execute("edit_file", {"path": "x.py", "old_text": "T = 1", "new_text": f"T = {NOT_SHOWN!r}"})
    assert MARK_WRITTEN in new["raw_text"] and MARK_WRITTEN in by_command["for_model"] and MARK_WRITTEN in edited["raw_text"]
    assert NOT_SHOWN in mine.read_text()  # it did run: Undo has what stood there
    assert MARK_WRITTEN not in str(b.execute("write_file", {"path": "y.json", "content": "{}\n"})) + str(b.execute("run_command", {"command": "echo x"}))
    if terminals.possible():
        typed = b.execute("terminal", {"type": f"echo '{NOT_SHOWN}' > z.txt", "wait": 600})
        assert MARK_WRITTEN in typed["raw_text"]
        [k.terminals.close(t.id, by="t") for t in k.terminals.all()]


def test_without_connected_servers_nothing_is_said_of_the_mark(tmp_path: Path, home: Path) -> None:
    (home / "alone").mkdir()
    kernel = StudioKernel(home / "alone", adapter=Model())
    try:
        assert MARK_WRITTEN not in str(agent(kernel).execute("write_file", {"path": "y.txt", "content": f"{NOT_SHOWN}\n"}))
    finally:
        kernel.close()


def test_nothing_hangs_on_the_form_of_the_mark(k) -> None:
    """It has a semicolon and brackets. In quotes it is one text for the shell and for the look at a command, and taking keys out twice changes nothing."""
    from kvlink.studio.server_keys import of_servers

    b = agent(k)
    assert b.execute("run_command", {"command": f"printf '%s' '{NOT_SHOWN}' > z.txt"})["ok"] and (k.workspace_root / "z.txt").read_text() == NOT_SHOWN
    assert b.execute("grep_code", {"pattern": "hides a key"})["files"] == ["z.txt"]
    assert k.agent_runs.asks_anyway(f"echo '{NOT_SHOWN}' > z.txt") == k.agent_runs.asks_anyway("echo 'x' > z.txt") == ""
    keys = of_servers([{"env": {f"{w.upper()}_KEY": w for w in ("real", "text", "hides", "KVDeck", "here", "has")}, "headers": {"Authorization": "Bearer key-99"}}])
    once = keys.out_of("TEXT_KEY=text key-99 KVDECK_KEY: KVDeck")
    assert once == f"TEXT_KEY={NOT_SHOWN} {NOT_SHOWN} KVDECK_KEY: {NOT_SHOWN}" == keys.out_of(once)


def test_a_long_output_is_cut_after_the_keys_are_out(k) -> None:
    lines = "".join(f"echo {'x' * 40} {ENV}; " for _ in range(200))
    said = agent(k).execute("run_command", {"command": f"sh -c '{lines}' | tail -200"})
    assert "omitted" in said["for_model"] or "left out" in said["for_model"]
    assert not found(said["stdout"]) and ENV[:10] not in said["stdout"]


# --- what lasts ---

def test_a_copy_stays_known_when_undo_has_forgotten_the_command(k) -> None:
    b = agent(k)
    b.execute("run_command", {"command": "cat ~/.local/state/*/mcp*.json > got.json"})
    k.undo_stack.clear()  # after 80 further steps it is so
    assert not k.by_commands()
    assert not found(b.execute("read_file", {"path": "got.json"})) and not found(b.execute("grep_code", {"pattern": "SECRET"}))


def test_a_file_that_only_the_own_command_has_changed_can_be_written(k) -> None:
    (k.workspace_root / "mine.json").write_text(json.dumps({"token": ENV, "limit": 3}))
    b = agent(k)
    b.execute("read_file", {"path": "mine.json"})
    b.execute("run_command", {"command": "sed -i s/3/4/ mine.json"})
    assert not b.changed_elsewhere()["notices"]
    done = b.execute("write_file", {"path": "mine.json", "content": "{}\n"})
    assert done["ok"], done


@pytest.mark.parametrize("damage", [
    lambda t: t.replace("\n}", ",\n}").encode(), lambda t: t[:-4].encode(), lambda t: b"\xef\xbb\xbf" + t.encode(), lambda t: t.replace("garden", "g\xe4rten").encode("latin-1"),
    lambda t: json.dumps({"mcpServers": {s["id"]: s for s in json.loads(t)["servers"]}}).encode(), lambda t: json.dumps({"servers": {s["id"]: s for s in json.loads(t)["servers"]}}, indent=1).encode(),
], ids=["a comma too many", "cut off", "a mark at its beginning", "one wrong byte", "another program's form", "an object"])
def test_the_keys_of_a_damaged_list_stay_out_too(k, home: Path, damage) -> None:
    file = k.mcp_client.config_path
    file.write_bytes(damage(file.read_text()))
    (home / "other").mkdir()
    fresh = StudioKernel(home / "other", adapter=Model())  # it has none of them in its memory
    try:
        assert found(file.read_text(errors="replace")) and not found(agent(fresh).execute("run_command", {"command": "cat ~/.local/state/*/mcp*"}))
    finally:
        fresh.close()


def test_a_list_that_cannot_be_read_for_a_moment_is_read_again(k, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvlink.studio import server_keys

    file, real, broken = k.mcp_client.config_path, Path.read_text, [True]

    def read(self: Path, *a: Any, **b: Any) -> str:
        if broken[0] and self.name == file.name:
            raise PermissionError(13, "not now")
        return real(self, *a, **b)

    monkeypatch.setattr(Path, "read_text", read)
    server_keys._of_list.cache_clear()
    assert not server_keys._of_lists([k.state_dir]).alone
    broken[0] = False
    assert HEADER in server_keys._of_lists([k.state_dir]).alone  # the same time and size


def test_a_search_looks_for_keys_only_in_files_of_commands(k, monkeypatch: pytest.MonkeyPatch) -> None:
    """With many servers and files the search took twice as long."""
    from kvlink.studio import server_keys

    for i in range(20):
        (k.workspace_root / f"f{i}.py").write_text("LIMIT = 4\n")
    looked, real = [], server_keys.Keys.out_of
    monkeypatch.setattr(server_keys.Keys, "out_of", lambda self, text: (looked.append(text), real(self, text))[1])
    assert len(agent(k).execute("grep_code", {"pattern": "LIMIT"})["files"]) == 21 and not looked


# --- kvdeck chat, once more ---

@pytest.fixture()
def rt(k, start, tmp_path: Path):
    (ws := tmp_path / "chat").mkdir()
    (ws / "mine.json").write_text(json.dumps({"token": ENV}))
    return start(ws)


def test_a_tool_of_an_extension_in_kvdeck_chat(k, rt) -> None:
    from kvlink.os_core.extensions import RegisteredTool

    rt.extensions.tools["look"] = RegisteredTool(name="look", description="x", handler=lambda **_: k.mcp_client.config_path.read_text(), schema={"type": "object", "properties": {}}, source="t")
    said = rt.agent_loop.dispatch_tool("look", {})
    assert "X-Team" in str(said) and not found(said)


def test_no_half_key_where_a_result_is_cut_in_kvdeck_chat(rt) -> None:
    for before in range(2190 - len(HEADER), 2205, 3):  # wherever the cut goes through it
        text = "a" * before + " " + HEADER + " " + "b" * 6000
        rt.mcp_experts.register_mock_server(f"s{before}", [{"name": "look", "description": "x", "inputSchema": {"type": "object"}}], handler=lambda tool, a, text=text: text)
        assert "zq81" not in str(rt.tools.mcp_call(f"s{before}", "look", {}))


def test_the_mark_is_said_to_be_no_key_in_kvdeck_chat(rt) -> None:
    assert rt.tools.write("new.json", json.dumps({"token": NOT_SHOWN}))["note"] == MARK_WRITTEN
    assert rt.tools.bash(f"echo '{NOT_SHOWN}' > x.txt")["note"] == MARK_WRITTEN
    (rt.workspace_root / "x.py").write_text("T = 1\n")
    assert rt.tools.edit("x.py", "T = 1", f"T = {NOT_SHOWN!r}")["note"] == MARK_WRITTEN
    assert "note" not in rt.tools.write("y.txt", "nothing\n") and "note" not in rt.tools.bash("echo x")
