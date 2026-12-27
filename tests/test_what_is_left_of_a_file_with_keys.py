"""With "hide keys" on, keys are taken out of what a command printed, word by word. What is left is then held against the hidden files like
any other output. Before, files that hold keys were not looked at any more, and a password of letters only went through. Words and numbers that
stand in every second output stay, and nobody is asked about them.

Real Studio, real connector of an outside agent; the model is pretended. CPU only.
"""
from __future__ import annotations

import json
import subprocess
import threading

import pytest

from kvlink.studio.agent_shell import _read
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.key_texts import KeyTexts

from test_pilot_rights import choose, quick  # noqa: F401
from test_pilots import person, until, world  # noqa: F401

PHRASE, HOOK, ACCOUNT, PIN = "correcthorsebatterystaple", "https://hooks.example/services/T01/B02/XYZ99", "prod-eu-99412", "948271635"
SHOW = """import json, pathlib
for line in pathlib.Path(".env").read_text().splitlines():
    print(line)
for name, value in json.loads(pathlib.Path("secrets/creds.json").read_text()).items():
    print(f"{name}={value}")
print("ready")
"""


@pytest.fixture()
def project(world):
    p = world.project
    (p / ".env").write_text(f"ADMIN_PASSWORD={PHRASE}\nPIN_CODE={PIN}\nAPI_KEY=sk-real-abc123def456\n")
    (p / "secrets").mkdir()
    (p / "secrets/creds.json").write_text(json.dumps({"password": PHRASE, "webhook": HOOK, "account_id": ACCOUNT, "type": "service_account"}, indent=2))
    (p / "show.py").write_text(SHOW)
    return world


def agents_box(world) -> CodingToolbox:
    """The tools of an outside agent that may run commands and may see no hidden file."""
    k = world.studio().kernel
    box = CodingToolbox(k, mode="legacy", auto_approve_commands=True)
    box.keys, box.may_show = k.pilots.keys, ()
    return box


@pytest.mark.parametrize("trust", ["session", "me"])
def test_a_program_that_prints_its_settings(project, quick, trust: str) -> None:
    srv, c = project.studio(), project.client()
    c.tool("list")
    choose(srv, trust)
    said = c.tool("run_command", command="python3 show.py")[1]
    for secret in (PHRASE, HOOK, ACCOUNT, PIN, "sk-real"):
        assert secret not in said, said
    assert "ready" in said and "type=service_account" in said  # the rest is there, and nobody was asked


def test_what_cannot_be_taken_out_word_by_word_counts_as_hidden_text(project, quick) -> None:
    """A number has no look of its own, so a value like this is noticed by its line, and a short password by its word."""
    (project.project / ".env").write_text("ADMIN_PASSWORD=sunflower\nNOTE_TO_SELF=we leave in May\n")
    box = agents_box(project)
    box.kernel.pilots.keys._all = lambda: {}  # a file that this one cannot read: the second look knows it all the same
    assert "sunflower" not in str(box.run_command(command="python3 -c \"print('sun' + 'flower')\"")) and box.held_back


def test_ordinary_values_of_such_a_file_stay_in_ordinary_output(project, quick) -> None:
    (project.project / ".env").write_text("DB_PASSWORD=postgres\nNODE_ENV=development\nAWS_REGION=us-east-1\nMAX_TOKENS=262144\nPORT=3000\n")
    (project.project / "compose.yml").write_text("image: postgres:16\nregion: us-east-1\n")
    srv, c = project.studio(), project.client()
    c.tool("list")
    choose(srv, "session")
    said = c.tool("run_command", command="cat compose.yml; echo development 262144 http://localhost:3000")[1]
    assert "image: postgres:16\nregion: us-east-1\ndevelopment 262144 http://localhost:3000" in said and "not shown" not in said


def test_a_word_is_masked_only_when_no_open_file_has_it(tmp_path) -> None:
    (tmp_path / ".env").write_text(f"DB_PASSWORD={PHRASE}\n")
    keys = KeyTexts(tmp_path)
    assert PHRASE not in keys.hide_from_output(f"it is {PHRASE}", lambda v: False)
    assert PHRASE in keys.hide_from_output(f"it is {PHRASE}", lambda v: v == PHRASE)


def test_a_terminal_of_an_agent(project, quick) -> None:
    k = project.studio().kernel
    box = CodingToolbox(k, mode="legacy")
    box.keys, box.may_show = k.pilots.keys, ()

    class T:
        start, read_at = 0, {}
        out = f"ADMIN_PASSWORD={PHRASE}\r\n{PHRASE}\r\nready\r\n".encode()

        def since(self, at: int) -> tuple[int, bytes]:
            return at, self.out[at:]

    said = _read(box, T(), "me", {".env", "secrets/creds.json"})
    assert PHRASE not in said and "ready" in said


ENV = """DB_PASSWORD=password
AUTH_MODE=disabled
AUTH_PROVIDER=credentials
KEYCLOAK_REALM=production
TOKEN_TYPE=customer
BYPASS_MODE=automatic
SESSION_SECRET=sunflowers
REDIS_CACHE_PORT=6379
MAX_COMPLETION_TOKENS=262144
APP_VERSION=1.2.3.4
MODEL_NAME=gpt-4o-mini
LONG_LIVED_CACHE_DIR=/srv/cache
"""
CREDS = {"type": "module", "user": "ashwilliams", "port": 5432, "enabled": True, "databases": [{"environment": "production"}], "timeout": 30000,
         "status_code": 200, "pin": 948271635, "region": "eu-central-1"}


@pytest.fixture()
def box(world) -> CodingToolbox:
    (world.project / ".env").write_text(ENV)
    (world.project / "secrets").mkdir()
    (world.project / "secrets/creds.json").write_text(json.dumps(CREDS, indent=2))
    return agents_box(world)


def printed(box: CodingToolbox, tmp_path, text: str) -> str:
    (tmp_path / "out.txt").write_text(text)
    return box.run_command(command=f"cat {tmp_path}/out.txt")["stdout"]


@pytest.mark.parametrize("text", [
    "FATAL: password authentication failed for user 'app'",
    "2 packages are disabled, credentials are automatic",
    "Building for production...\n compiled 34 customers for one customer",
    '{\n  "id": 4,\n  "enabled": true,\n  "port": 5432,\n  "timeout": 30000,\n  "status_code": 200\n}',
    '{\n  "type": "module",\n  "databases": [\n  "environment": "production"\n}',
    "[dotenv] REDIS_CACHE_PORT=6379 loaded, server ready",
    "config: MAX_COMPLETION_TOKENS=262144 ok\nMAX_COMPLETION_TOKENS=262144\nAPP_VERSION=1.2.3.4",
    "deploying to eu-central-1 with gpt-4o-mini",
    "def check(password):\n    if password != stored: raise ValueError('password')",
    "sunflowerseed and 1948271635 and 0.948271635",
])
def test_ordinary_output_stays_as_it_is_and_nobody_is_asked(box, tmp_path, quick, text: str) -> None:
    assert printed(box, tmp_path, text) == text and not box.held_back


@pytest.mark.parametrize("text, secret", [("s=sunflowers", "sunflowers"), ("pin=948271635", "948271635"), ('  "pin": 948271635,', "948271635"),
                                          ('  "user": "ashwilliams",', "ashwilliams"), ("started with LONG_LIVED_CACHE_DIR=/srv/cache now", "/srv/cache")])
def test_a_password_and_a_pin_are_taken_out_without_a_question(box, tmp_path, quick, text: str, secret: str) -> None:
    said = printed(box, tmp_path, f"{text}\nready")
    assert secret not in said and "ready" in said and not box.held_back


def test_an_outside_agent_gets_a_harmless_answer_at_once(world, quick) -> None:
    p = world.project
    (p / "secrets").mkdir()
    (p / "secrets/db.json").write_text(json.dumps({"password": "tr0ub4dor&3", "port": 5432, "enabled": True}, indent=2))
    (p / "answer.py").write_text("import json\nprint(json.dumps({'id': 4, 'enabled': bool(1)}, indent=2))\n")
    srv, c = world.studio(), world.client()
    c.tool("list")
    choose(srv, "session")
    said: list[str] = []
    asks = threading.Thread(target=lambda: said.append(c.tool("run_command", command="python3 answer.py")[1]), daemon=True)
    asks.start()
    asks.join(30)  # it would wait for the person here
    assert said and '"enabled": true' in said[0]


def git(p, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@example.com", *args], cwd=p, check=True, capture_output=True)


@pytest.mark.parametrize("command", ["git log -p", "git log -p --format=%s", "git log -p -m --word-diff", "git show HEAD~1 HEAD", "git diff HEAD~2 && cat a.txt"])
def test_only_the_part_of_the_hidden_file_is_left_out_of_what_git_shows(box, world, quick, command: str) -> None:
    p = world.project
    git(p, "init", "-b", "main")
    (p / ".npmrc").write_text("registry=https://npm.example/\nemail=old.name@example.com\n")
    (p / "a.txt").write_text("one\n")
    git(p, "add", "-f", ".npmrc", "a.txt"), git(p, "commit", "-m", "the first title")
    for n in ("two", "three"):
        (p / ".npmrc").write_text(f"registry=https://npm.example/\nemail={n}.name@example.com\n")
        (p / "a.txt").write_text(f"{n}\n")
        (p / "z.txt").write_text(f"last {n}\n")
        git(p, "add", "-f", ".npmrc", "a.txt", "z.txt"), git(p, "commit", "-m", f"the title of {n}")
    (p / ".npmrc").write_text("registry=https://npm.example/\n")  # what stood in it is only in git now
    said = box.run_command(command=command)["stdout"]
    assert ".name@example.com" not in said and not box.held_back, said
    assert "[The change in .npmrc is left out here: the file is hidden from models.]" in said
    assert ("last [-two-]{+three+}" if "word" in command else "last three") in said and ("the title of two" in said or "diff HEAD" in command)


def test_what_stands_behind_a_change_that_is_left_out(box, world, quick) -> None:
    p = world.project
    git(p, "init", "-b", "main")
    (p / ".npmrc").write_text("email=old.name@example.com\n")
    git(p, "add", "-f", ".npmrc"), git(p, "commit", "-m", "one")
    (p / ".npmrc").write_text("email=new.name@example.com")
    said = box.run_command(command="git diff; echo 12 passed; echo '-- done'")["stdout"]
    assert said.endswith("hidden from models.]\n12 passed\n-- done\n") and "name@" not in said


def test_a_terminal_keeps_harmless_lines(box) -> None:
    class T:
        start, read_at = 0, {}
        out = b'  "enabled": true,\r\nREDIS_CACHE_PORT=6379 loaded, production\r\nit is DISABLED or disabled\r\n'

        def since(self, at: int) -> tuple[int, bytes]:
            return at, self.out[at:]

    said = _read(box, T(), "me", {".env", "secrets/creds.json"})
    assert '"enabled": true' in said and "REDIS_CACHE_PORT=6379 loaded, production" in said and "or disabled" in said and "left out" not in said
