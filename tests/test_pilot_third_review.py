"""What a third independent review and two others found in the rights of outside agents (December 25, 2026), one part for each finding.

Real Studio, real connector; the model is pretended. CPU only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kvlink.studio.agent_runs import Texts
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.key_texts import SETTING
from kvlink.studio.pilot_rights import Rights
from kvlink.studio.runs_later import runs_later

from test_pilot_rights import choose, quick, shown  # noqa: F401
from test_pilots import ROOT, world  # noqa: F401

NOTE = "---\ntags: [private]\n---\nThe door opens with a brass bell.\n"


def node(script: str):
    out = subprocess.run(["node", "--input-type=module", "-e", script], text=True, capture_output=True, timeout=60, env={**os.environ, "ROOT": str(ROOT), "TZ": "UTC"})
    assert out.returncode == 0, out.stderr[-800:]
    return json.loads(out.stdout)


# ---------------------------------------------------------------- "Delete for good"


def test_a_deleted_conversation_is_known_by_more_than_its_title(world, quick) -> None:
    srv = world.studio()
    k, c = srv.kernel, world.client()
    c.tool("list")
    choose(srv, "session")
    long = "  \n" + "How do I plant a hedge? " * 40
    asked = {"novel": ["My novel\n begins", "And then?"], "tax": ["The tax for 2025"], "long": [long], "empty": []}
    tids = {}
    for name, questions in asked.items():
        tids[name] = k.create_thread(title="New Chat", select=True)["id"]
        for q in questions:
            for _ in k.stream_chat(q, tids[name]):
                pass
        assert c.tool("delete_conversation", conversation=tids[name])[0]
    rows = {r["id"]: r for r in shown(srv)["pilots"]["aside"]}
    of = lambda name: (rows[tids[name]]["first"], rows[tids[name]]["answers"])  # noqa: E731
    assert of("novel") == ("My novel begins", 2) and of("tax") == ("The tax for 2025", 1) and of("empty") == ("", 0)
    assert of("long")[0].startswith("How do I plant a hedge? How") and of("long")[0].endswith("\u2026") and len(of("long")[0]) < 200
    assert all(r["title"] == "New Chat" and r["at"] and r["by"] == "Claude Code" for r in rows.values())


def test_the_row_shows_question_answers_and_time() -> None:
    a, b, c = node("""
      const { agentsSettingsHtml } = await import(process.env.ROOT + "/studio_v2/modules/agents_line.js");
      const row = (t) => agentsSettingsHtml({ pilots: { here: [], aside: [{ id: "t1", title: "New Chat", by: "Claude Code", at: 1766650000, ...t }] } }).split('<p class="agents-settings-every">')[1];
      console.log(JSON.stringify([row({ first: "My <b> novel", answers: 2 }), row({ first: "x", answers: 1 }), row({ first: "", answers: 0 })]));
    """)
    assert "\u201cNew Chat\u201d, begins with \u201cMy &lt;b&gt; novel\u201d, 2 answers, deleted by Claude Code on" in a and ":06" in a  # the time, not only the day
    assert "\u201cx\u201d, 1 answer, deleted" in b and "\u201cNew Chat\u201d, no answers, deleted" in c


def test_delete_for_good_asks_once_more() -> None:
    said = node("""
      const { createAgentsLine } = await import(process.env.ROOT + "/studio_v2/modules/agents_line.js");
      const on = {}, sent = [];
      const host = { dataset: {}, isConnected: true, classList: { contains: () => true, toggle() {} }, contains: () => false, querySelector: () => null, querySelectorAll: () => [],
        addEventListener: (k, f) => (on[k] = f), innerHTML: "" };
      let aside = ["t1", "t2", "t3"].map((id) => ({ id, title: "New Chat" }));
      const state = { studioState: { pilots: { here: [], aside } } };
      const line = createAgentsLine({ state, onOpenThread() {}, doc: { getElementById: () => host, activeElement: null }, say() {}, send: async (b) => {
        sent.push(`${b.do} ${b.agent}`);
        aside = aside.filter((x) => x.id !== b.agent);
        return { here: [], aside };
      } });
      const press = async (what, agent, detail = 1) => {
        on.click({ isTrusted: true, detail, target: { closest: (s) => (s === "[data-agent-do]" ? { dataset: { agentDo: what, agent } } : null) } });
        await new Promise((r) => setTimeout(r, 5));
        return [[...sent], [...host.innerHTML.matchAll(/data-agent-do="delete_for_good" data-agent="(\\w+)">([^<]+)</g)].map((m) => `${m[1]} ${m[2]}`)];
      };
      line.renderSettings(host);
      const out = [];
      out.push(await press("delete_for_good", "t1"));
      out.push(await press("delete_for_good", "t1", 2)); // the second half of a double click
      out.push(await press("delete_for_good", "t2")); // another one: the first is not asked about any more
      out.push(await press("delete_for_good", "t2"));
      out.push(await press("delete_for_good", "t3"));
      line.renderSettings(host); // Settings opened again
      out.push(await press("bring_back", "t1"));
      out.push(await press("delete_for_good", "t3"));
      console.log(JSON.stringify(out));
    """)
    ask, yes = "Delete for good", "Really delete?"
    assert said[0] == [[], [f"t1 {yes}", f"t2 {ask}", f"t3 {ask}"]] == said[1]
    assert said[2] == [[], [f"t1 {ask}", f"t2 {yes}", f"t3 {ask}"]]
    assert said[3] == [["delete_for_good t2"], [f"t1 {ask}", f"t3 {ask}"]]  # the row that moves up asks for itself
    assert said[4][1] == [f"t1 {ask}", f"t3 {yes}"]
    assert said[5] == [["delete_for_good t2", "bring_back t1"], [f"t3 {ask}"]]
    assert said[6][0] == said[5][0]


# ---------------------------------------------------------------- what a command says


@pytest.fixture()
def why(world):
    """Asks KVDeck why a yes for the session does not cover a command, in a project with hidden files."""
    p = world.project
    (p / "docs/old plans").mkdir(parents=True)
    (p / "notes.md").write_text(NOTE)
    (p / "docs/diary.md").write_text(NOTE)
    (p / "docs/plain.md").write_text("Nothing private.\n")
    (p / "docs/old plans/one.md").write_text(NOTE)
    k = world.studio().kernel
    return k.agent_runs.asks_anyway


@pytest.mark.parametrize("command", [
    'rclone sync ./site "gdrive:My Drive/site" -P', "rclone copy photos 'gdrive:My Drive/photos'", "rclone copy photos gdrive:My\\ Drive/photos", "rclone copy a gdrive:x > up.log",
    "rclone copy a gdrive:x -v 2> err.txt", "rclone copy a gdrive:x", "rclone copy a gdrive:x --exclude '*.tmp' --progress", "rclone copy -P a gdrive:x", "rclone --config c.conf move a gdrive:x",
    "rclone copy one:x two:y", "rclone copy a gdrive:x 2>&1 | tail -3", "rsync -avz ./dist/ me@host:/var/www/ --delete", "scp a.md host:x > /dev/null", "scp -i key.pem a.md host:x", "scp -r site 'host:My Site' > log",
])
def test_a_copy_to_far_away_is_asked_about(why, command) -> None:
    assert "sends work to others" in why(command)


@pytest.mark.parametrize("command", [
    "rclone copy gdrive:x ./b", "rclone copy 'gdrive:My Drive/x' ./b > down.log", "rclone copy -P --transfers 4 gdrive:x ./b", "rclone copy a b", "rclone lsd gdrive:", "rsync -a src/ backup/ --delete",
    "rsync -avz -e ssh host:/x ./y", "rsync -avz -e 'ssh -p 22' host:/x ./y --delete", "scp -i ~/.ssh/key host:x .", "scp -P 22 host:x . > /dev/null", ".venv/bin/pip install rclone",
])
def test_a_copy_from_there_or_at_home_is_not(why, command) -> None:
    assert why(command) == ""


@pytest.mark.parametrize("command, named", [
    ("cd docs && rm diary.md", "docs/diary.md"), ("cd docs && rm ../notes.md", "notes.md"), ("cd docs; rm *.md", "docs/diary.md"), ("cd ./docs/ && sed -i s/a/b/ diary.md", "docs/diary.md"),
    ("cd 'docs/old plans' && rm one.md", "docs/old plans/one.md"), ("cd docs && cd 'old plans' && rm one.md", "docs/old plans/one.md"), ("cd docs/old\\ plans && rm one.md", "docs/old plans/one.md"),
    ("cd docs && rm -rf .", "docs/"), ("(cd docs && ls) && rm notes.md", "notes.md"), ("(cd docs && rm diary.md)", "docs/diary.md"), ("cd docs || exit 1; rm diary.md", "docs/diary.md"),
    ("cd docs || rm notes.md", "notes.md"), ("cd nowhere; rm notes.md", "notes.md"), ("cd $D && rm notes.md", "notes.md"), ("cd docs && cd - && rm notes.md", "notes.md"), ("cd docs & rm notes.md", "notes.md"),
])
def test_names_after_cd_are_read_from_there(why, command, named) -> None:
    assert named in why(command)


@pytest.mark.parametrize("command", [
    "cd docs && cat plain.md", "cd docs && rm notes.md", "cd docs && npm test", "cd docs && ls", "(cd docs && cat plain.md) && ls", "cd /tmp && rm -f notes.md", "cd docs && grep -c a plain.md > /dev/null",
])
def test_names_after_cd_cause_no_other_question(why, command) -> None:
    assert why(command) == ""


def test_many_cd_in_one_command_take_no_time(why) -> None:
    began = time.monotonic()
    assert "notes.md" in why('cd "$A"; ls; ' * 60 + "rm notes.md") and why("aws s3 cp x s3://b" + " > a" * 60 + "\necho hi | sh")
    assert time.monotonic() - began < 5  # with a list that doubles each time it would never end


def test_a_search_after_cd_names_what_lies_there(world, why) -> None:
    named = why.__self__.hidden_named
    assert named("cd docs && cat diary.md") == ["docs/diary.md"] and named("cd 'docs/old plans' && grep -rh door .") == ["docs/old plans/one.md"]
    assert named("cd docs && grep -rh door") == ["docs/diary.md", "docs/old plans/one.md"] and "notes.md" in named("cd .. && grep -rh door .")


def test_git_clean_takes_hidden_files_that_git_does_not_know(world, why) -> None:
    p = world.project
    git = lambda *a: subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@example.invalid", *a], cwd=p, check=True, capture_output=True)  # noqa: E731
    git("init", "-q")
    for command in ("git clean -fd", "git clean -f", "git clean -d --force", "git clean -fdx", "git add a.md && git clean -fdq"):
        assert "It deletes" in why(command), command
    for command in ("git clean -n", "git clean -nfd", "git clean -fd --dry-run"):
        assert why(command) == "", command
    (p / ".gitignore").write_text("notes.md\n.env\n")
    git("add", "docs")
    git("commit", "-qm", "one")
    assert why("git clean -fd") == ""  # Git keeps the one because it is ignored, and the other because it knows it
    (p / "docs/new.md").write_text(NOTE)
    assert "docs/new.md" in why("git clean -fd") and "docs/new.md" in why("cd docs && git clean -fd") and why("cd 'docs/old plans' && git clean -fd") == ""
    assert "It deletes" in why("git clean -fdx")


@pytest.mark.parametrize("command", [
    "python3 -c 'print(2 * 3)'", 'node -e "console.log(2 * 3)"', "awk '{ s += $1 * 2 } END { print s }' data.txt", "sqlite3 app.db 'select * from users'", 'psql -c "select count(*) from users"',
    "python3 -c 'print(2*3, 2 ** 8)'", "python3 -c '\nprint(2 * 3)\nprint(4 * 5)\n'", "expr 2 \\* 3", "awk '{ print $1 * 2 }' data.txt # don't ask",
])
def test_a_star_that_calculates_names_no_file(why, command) -> None:
    assert why(command) == ""


@pytest.mark.parametrize("command", [
    "cat *", "rm *.md", "python3 x.py '*.md'", "python3 x.py \"./*\"", "python3 x.py 'n*'", "bash -c 'cat *'", "find . -maxdepth 1 -name '*' -delete", "git rm -r '*'", 'echo "$(cat *)"',
    "python3 -c \"import os; os.system('cat *')\"", "python3 -c \"import glob; print(glob.glob('*'))\"", "echo hi # don't\ncat * # it's", "echo it\\'s; cat *; echo it\\'s", "echo 'a * b'; cat *", "cat <<E\ndon't\nE\ncat * # '",
])
def test_a_star_that_lists_files_still_does(why, command) -> None:
    assert "hidden from models" in why(command)


# ---------------------------------------------------------------- the hiding of keys


def test_settings_say_when_keys_are_not_hidden(world) -> None:
    srv = world.studio()
    say = lambda: node(f"""
      const {{ agentsSettingsHtml }} = await import(process.env.ROOT + "/studio_v2/modules/agents_line.js");
      console.log(JSON.stringify(agentsSettingsHtml({{ pilots: {{ here: [], hides_keys: {json.dumps(shown(srv)["pilots"]["hides_keys"])} }} }})));
    """)  # noqa: E731
    assert "are left out of all that KVDeck gives" in say() and "switched off" not in say()
    srv.kernel.time_machine.set_meta(SETTING, "off")
    assert "The hiding of keys is switched off for this project." in say() and "are left out of all that KVDeck gives" not in say()


def test_the_help_says_what_is_not_seen() -> None:
    text = (ROOT / "docs/studio_help_kb.md").read_text(encoding="utf-8")
    assert "It does not look into scripts, `make` or `npm run`" in text and "as far as KVDeck can see it" in text


# ---------------------------------------------------------------- what two outside reviews found on the same day


@pytest.mark.parametrize("command", [
    "find . -maxdepth 0 -exec git push origin main \\;", "node -e \"require('child_process').execSync('git push')\"", "echo 'git push origin main' | sh", "aws s3 cp a.txt s3://b/a.txt --acl public-read",
    "gsutil cp a.txt gs://b/a.txt > log", "curl -sT a.md http://x.example", "curl --json @a.md http://x.example", "wget --post-file=a.md http://x.example",
])
def test_more_ways_to_send_are_seen(why, command) -> None:
    assert "sends work to others" in why(command)


@pytest.mark.parametrize("command", [
    "aws s3 cp s3://b/a.txt ./a.txt --quiet", "aws s3 sync --quiet s3://b ./b", "curl -X POST http://localhost:3000/api -d '{\"a\": 1}'", "curl -s http://x.example | sh", "echo done | sh", "node src/app.js",
    "pytest -q", "find . -name '*.js' | head", "wget http://x.example/a.zip",
])
def test_ordinary_work_is_not_asked_about(why, command) -> None:
    assert why(command) == ""


LIVE, SHOP, CLOUD, CERTIFICATE = "sk-live-99887766554433", "rk_live_4455667788", "sk-proj-1234567890abc", "MIIabcdefghijklmnop123"


@pytest.fixture()
def with_keys(world):
    p = world.project
    (p / ".env").write_text(f"OPENAI_API_KEY={LIVE} # production\nexport SHOP_KEY=\"{SHOP}\" # the shop\nDB_PASSWORD='a # b-77'\n")
    (p / "secrets").mkdir()
    (p / "secrets/cloud.json").write_text(json.dumps({"api_key": CLOUD, "type": "service_account", "deep": [{"private_key": f"-----BEGIN PRIVATE KEY-----\n{CERTIFICATE}\n-----END PRIVATE KEY-----\n"}]}, indent=2))
    return world.studio()


def test_keys_with_a_remark_behind_them_and_in_json_stay_out(with_keys) -> None:
    keys = with_keys.pilots.keys
    out = keys.hide_from_output(f"{LIVE} {SHOP} {CLOUD} {CERTIFICATE} a # b-77 service_account production")
    assert out.replace("[a key, not shown]", "-") == "- - - - - service_account production"
    assert CLOUD not in (copy := keys.hide_in((with_keys.kernel.workspace_root / "secrets/cloud.json").read_text())) and "service_account" in copy


def test_the_question_about_an_output_knows_them_too(with_keys) -> None:
    runs = with_keys.kernel.agent_runs
    for key in (LIVE, SHOP):
        assert runs.shows_hidden(f"it is {key}", [".env"], Texts(with_keys.kernel.workspace_root), None) == [".env"]
    for key in (CLOUD, CERTIFICATE):
        assert runs.shows_hidden(f"it is {key}", ["secrets/cloud.json"], Texts(with_keys.kernel.workspace_root), None) == ["secrets/cloud.json"]
    assert runs.shows_hidden("production service_account", [".env", "secrets/cloud.json"], Texts(with_keys.kernel.workspace_root), None) == []


def test_what_is_left_out_is_no_preview_either(with_keys) -> None:
    k, seen = with_keys.kernel, []
    (k.workspace_root / "notes.md").write_text(NOTE)
    box = CodingToolbox(k, mode="legacy", auto_approve_commands=True, on_command_chunk=lambda stream, text: seen.append((stream, text)))
    box.keys, box.may_show = with_keys.pilots.keys, ()
    box.run_command(command="cat notes.md")
    assert "left the output out" in "".join(t for _, t in seen) and "brass bell" not in str(seen)
    seen.clear()
    box.run_command(command="echo one; echo two; cut -d= -f2 .env | cut -c1-22 | head -1; echo no >&2")
    assert ("stdout", "one\n") in seen and ("stdout", "two\n") in seen and ("stderr", "no\n") in seen and LIVE not in str(seen)


def test_direnv_runs_when_a_folder_is_entered() -> None:
    assert runs_later([".envrc"]) and runs_later(["app/.envrc"]) and not runs_later([".env.example"]) and not runs_later(["docs/envrc.md"])


def test_a_damaged_store_of_rights_is_kept(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    rights = Rights(tmp_path / "project")
    rights.who_is("a", "key")
    rights.choose("a", "A", "me")
    store = rights._file()
    damaged = store.read_text()[:-9]
    store.write_text(damaged)
    assert rights.of("a") == "asks"
    rights.choose("a", "A", "me")
    assert rights.of("a") == "me" and [f.read_text() for f in store.parent.glob("act_as_me.damaged-*.json")] == [damaged]
    rights.choose("a", "A", "asks")
    assert rights.of("a") == "asks" and len(list(store.parent.glob("act_as_me.damaged-*.json"))) == 1


def test_a_store_that_cannot_be_read_is_not_written_over(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    rights = Rights(tmp_path / "project")
    rights.who_is("a", "key")
    rights.choose("a", "A", "me")
    store, real = rights._file(), Path.read_bytes
    before = store.read_text()

    def no(self):
        if self == store:
            raise PermissionError(13, "no")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", no)
    rights.who_is("b", "key b")
    with pytest.raises(PermissionError):
        rights.choose("b", "B", "me")
    assert store.read_text() == before


@pytest.mark.skipif(os.name == "nt", reason="there is no lock between two programs on Windows")
def test_one_studio_takes_back_while_another_gives(tmp_path) -> None:
    """Two programs with one store: neither undoes what the other has done."""
    script = """
import sys
from pathlib import Path
from kvlink.studio.pilot_rights import Rights
me = sys.argv[1]
rights = Rights(Path(sys.argv[2]) / me)
for i in range(60):
    who = f"{me}{i}"
    rights.who_is(who, who)
    rights.choose(who, who, "me")
    if i % 2:
        rights.choose(who, who, "asks")
"""
    env = {**os.environ, "HOME": str(tmp_path), "PYTHONPATH": str(ROOT)}
    both = [subprocess.Popen([sys.executable, "-c", script, name, str(tmp_path)], env=env) for name in ("a", "b")]
    assert [p.wait(120) for p in both] == [0, 0]
    rows = json.loads(next(tmp_path.rglob("act_as_me.json")).read_text())
    assert {r["who"] for r in rows.values()} == {f"{name}{i}" for name in "ab" for i in range(0, 60, 2)}
