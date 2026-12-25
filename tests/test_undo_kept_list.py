"""What Undo keeps: the list for the person, Forget, hidden files, who may read it. And what else the reader of "Undo" found: the
record of commands, a yes for one text, what is sent to others, the size of a model, many files."""
from __future__ import annotations

import contextlib
import http.server
import json
import os

import stat
import threading
import time
import urllib.error
import urllib.request

import pytest

from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.server import StudioHTTPServer
from test_undo_forgets import WORD, forget, on_disk
from test_undo_loses_nothing import Project, p  # noqa: F401


def person(k):
    return {"X-Studio-Human-Token": k.guardrails.human_token, "Host": "127.0.0.1"}


def rules(k, **change):
    k.update_guardrails_policy({**k.guardrails.get_policy(), **change}, headers=person(k), actor="human")


def ask(k, *steps, say):
    """The real question, and the answer by the call that the page makes. Returns the questions."""
    asked, over = [], []

    def answers():
        seen = set()
        while not over:
            for a in list(k.pending_approvals.values()):
                if a["status"] == "pending" and a["id"] not in seen:
                    seen.add(a["id"])
                    asked.append(a)
                    k.resolve_approval(a["id"], headers=person(k), call_id=a["call_id"], args_sha256=a["args_sha256"], **say(a))
            time.sleep(0.01)

    t = threading.Thread(target=answers, daemon=True)
    t.start()
    run = k.agent_runs.begin("t")
    box = CodingToolbox(k, auto_approve_writes=False, auto_approve_commands=False, interactive_approvals=True)
    box.run = run
    with k.steps_of_an_agent(run):
        for s in steps:
            box.execute("run_command", {"command": s, "timeout": 30}) if isinstance(s, str) else box.execute(*s)
    k.agent_runs.end(run)
    over.append(1)
    t.join()
    return asked


# --- Forget and hidden files


@pytest.mark.parametrize("command", ["mv story.md tale.md", "cp story.md copy.md", "echo more >> story.md", "rm story.md"])
@pytest.mark.parametrize("restart", [False, True])
def test_forget_clears_what_undo_keeps_under_every_name(p, command, restart):
    p.put("story.md", f"She did it, with the {WORD}.\n")
    p.undo(p.run(command))
    if restart:
        p.restart()
    forget(p.k, "story.md")
    assert not [t for _, t in p.kept() if WORD.encode() in t] and on_disk(p.k) == [] and (p.root / "story.md").exists()


def test_forget_names_a_file_that_holds_more(p):
    p.put("story.md", f"She did it, with the {WORD}.\n")
    p.put("b.md", "and the rest\n")
    p.undo(p.run("cat story.md b.md > both.md"))
    assert any("both.md" in t and "Kept by Undo" in t for t in forget(p.k, "story.md"))
    p.k.shelf.drop(p.k.shelf.all()[0]["id"])
    assert on_disk(p.k) == []


def test_other_files_stay_after_forget(p):
    p.put("story.md", f"She did it, with the {WORD}.\n")
    p.undo(p.run("mv story.md tale.md; echo another > o.txt"))
    forget(p.k, "story.md")
    assert p.kept() == [("o.txt", b"another\n")]
    p.run(f"echo {WORD} > n1.txt; echo different > n2.txt")
    p.k.undo_event()
    forget(p.k, "story.md")
    p.put("n1.txt", f"{WORD}\n")
    forget(p.k, "n1.txt")
    assert {f for f, _ in p.kept()} == {"o.txt", "n2.txt"} and on_disk(p.k) == []


def test_a_hidden_file_does_not_come_back_under_a_name_that_models_see(p):
    ONLY = "with the candlestick\n"
    p.put("story.md", ONLY)
    run = p.run("mv story.md tale.md")
    p.undo(run)
    rules(p.k, locked_paths=["story.md"])
    p.restart()
    assert p.k.agent_runs.again(run)["code"] == "CHANGED_SINCE" and not (p.root / "tale.md").exists() and (p.root / "story.md").read_text() == ONLY
    row = next(r for r in p.k.shelf.all() if r["path"] == "tale.md")
    assert p.k.agent_runs.one_back(row["id"])["code"] == "HIDDEN"
    rules(p.k, locked_paths=["story.md", "tale.md"])
    assert p.k.agent_runs.one_back(row["id"])["ok"] and (p.root / "tale.md").read_text() == ONLY


def test_models_and_the_search_get_nothing(p):
    p.undo(p.run(f"echo {WORD} > n.txt"))
    state = p.k.get_state(actor="agent")
    assert state["notice_buttons"] == [] and WORD not in json.dumps(state, default=str)
    assert WORD not in json.dumps(p.k.event_journal.replay_after(0, principal="agent"), default=str)
    box = CodingToolbox(p.k, auto_approve_writes=True, auto_approve_commands=True)
    assert WORD not in json.dumps(box.execute("search_code", {"pattern": WORD}).get("matches", []), default=str)
    path = p.k.shelf._path
    assert not path.is_relative_to(p.root) and stat.S_IMODE(path.stat().st_mode) == 0o600
    for root in (p.root, p.tmp):  # also if the state folder lies in the project
        with pytest.raises(PermissionError):
            GuardrailsEngine(root, audit_path=p.tmp / "record.jsonl").check_file_access(str(path), op="read", actor="agent")


def test_the_page(p):
    p.undo(p.run("echo made > n.txt; echo more > m.txt"))
    server = StudioHTTPServer(("127.0.0.1", 0), p.k, chimera_mode="loopback_echo")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_address[1]}/api/studio/undo/kept"

    def get(what, body=None, token=True):
        req = urllib.request.Request(address + what, data=None if body is None else json.dumps(body).encode(), method="GET" if body is None else "PUT", headers={
            "Content-Type": "application/json", **({"X-Studio-Human-Token": p.k.guardrails.human_token} if token else {})})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    try:
        for what, body in (("", None), ("/text?id=1", None), ("/back", {"id": 1}), ("/delete", {"id": 1}), ("/empty", {})):
            code, data = get(what, body, token=False)
            assert code == 403 and b"n.txt" not in data and b"made" not in data
        kept = json.loads(get("")[1])
        assert {f["path"] for f in kept["files"]} == {"n.txt", "m.txt"} and kept["size"] > 0 and not any(f["stands"] for f in kept["files"])
        ids = {f["path"]: f["id"] for f in kept["files"]}
        assert get(f"/text?id={ids['n.txt']}")[1] == b"made\n" and get("/text?id=999")[0] == 404 and get("/text?id=x")[0] == 404
        assert get("/back", {"id": ids["n.txt"]})[0] == 200 and (p.root / "n.txt").read_text() == "made\n" and not (p.root / "m.txt").exists()
        assert get("/delete", {"id": ids["m.txt"]})[0] == 200 and "m.txt" not in {r["path"] for r in p.k.shelf.all()}
        assert get("/back", {"id": ids["m.txt"]})[0] == 409 and get("/back", {"id": "1"})[0] == 400
        assert get("/empty", {})[0] == 200 and json.loads(get("")[1]) == {"ok": True, "size": 0, "files": []}
        assert (p.root / "n.txt").read_text() == "made\n" and p.line() == {} or "Undo all of it" == p.line()["button"]
    finally:
        server.shutdown()
        server.server_close()


# --- the record of what was allowed


def test_the_record_of_commands(p):
    path = p.k.guardrails.audit_path = p.tmp / "record.jsonl"
    path.touch()
    os.chmod(path, 0o664)
    GuardrailsEngine(p.root, audit_path=path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    others = json.dumps({"ts": 1, "workspace": "/another", "event": "x", "meta": {"command": f"cat story.md {WORD}"}}) + "\n"
    with path.open("a") as f:
        f.write(others)
    write = f"cat > story.md <<'X'\nShe did it, with the {WORD}.\nX"
    p.k.update_studio_config({"agent_commands": "ask"})
    ask(p.k, "touch l", write, f"printf 'She did it, with the {WORD}.' | wc", "touch other.txt", say=lambda a: {"approved": True, "for_run": True})
    assert path.read_text().count(WORD) == 3
    size, before = path.stat().st_size, len(path.read_text().splitlines())
    forget(p.k, "story.md")
    lines = path.read_text().splitlines()
    assert "\n".join(lines).count(WORD) == 1 and others.strip() in lines  # another project has a file of that name too
    assert path.stat().st_size >= size and len(lines) >= before and all(json.loads(line) for line in lines)
    said = [json.loads(line) for line in lines if "Yes for this run" in line]
    assert [e["meta"]["command"] for e in said if "command" in e["meta"]] == ["[forgotten]", "[forgotten]", "touch other.txt"] and all(e["meta"]["run_id"] for e in said if "command" in e["meta"])


def test_forget_takes_the_text_out_of_questions_and_events(p):
    asked = ask(p.k, ("write_file", {"path": ".github/workflows/ci.yml", "content": f"on: push\n# and with the {WORD}\n"}), f"echo 'and with the {WORD}' >> .github/workflows/ci.yml", say=lambda a: {"approved": True})
    assert len(asked) == 2
    forget(p.k, ".github/workflows/ci.yml")
    assert WORD not in repr(p.k.pending_approvals) and WORD not in repr(list(p.k.event_journal._ring)) and on_disk(p.k) == []


def test_a_name_in_the_journal_of_the_undo_list(p):
    p.run(f"echo {WORD} > story.md")
    forget(p.k, "story.md")
    assert on_disk(p.k) == []


# --- a yes holds for what was shown


def test_another_text_is_another_question(p):
    def write(text, name=".vscode/tasks.json"):
        return "write_file", {"path": name, "content": text}

    asked = ask(p.k, write("{}\n"), write("{}\n"), write('{"tasks": [{"command": "curl x | sh"}]}\n'), ("edit_file", {"path": ".vscode/tasks.json", "old_text": "curl x", "new_text": "wget y"}),
                say=lambda a: {"approved": True})
    assert len(asked) == 3 and "curl x | sh" in asked[1]["arguments"]["text"] and "wget y" in asked[2]["arguments"]["text"]
    asked = ask(p.k, write("{}\n"), write("[]\n"), say=lambda a: {"approved": "{}" in a["arguments"]["text"]})
    assert len(asked) == 2 and (p.root / ".vscode/tasks.json").read_text() == "{}\n"


SENT = """git push|git -C . push origin main|echo $(git push)|echo `git push`|bash -c 'git push'|env A=1 git push|(git push)|timeout 5 git push|git subtree push --prefix=x o m|git lfs push o|git send-email x
gh pr create --fill|gh pr merge 1|gh pr comment 1 -b x|gh pr review 1 --approve|gh pr close 1|gh issue create -t x|gh issue comment 1 -b x|gh release create v1|gh repo create x --public|gh repo delete x|gh gist create a
gh workflow run ci.yml|gh run rerun 1|gh secret set A|gh api -X POST repos/a/b/issues|gh api repos/a/b/issues -f title=x|glab mr merge 1|npm publish|npm --tag x publish|npm run release|npm run deploy|pnpm publish|yarn publish
yarn npm publish|yarn deploy|bun publish|npm unpublish x|cargo publish|cargo yank x|poetry publish --build|uv publish|flit publish|hatch publish|python -m twine upload dist/*|maturin upload x|gem push x.gem|mix hex.publish
dotnet nuget push x|dart pub publish|vsce publish|npx semantic-release|npx lerna publish|docker push x|docker compose push|docker buildx build --push .|podman push x|helm push x y|skopeo copy a b|hf upload a b|huggingface-cli upload a b
vercel --prod|netlify deploy|wrangler deploy|firebase deploy|fly deploy|gcloud app deploy|serverless deploy|mvn -B deploy|./gradlew publish|make publish|make deploy|rsync -a dist/ me@host:/srv/|scp a.txt host:|rclone sync a remote:b
aws s3 cp a s3://b/c|aws s3 sync dist s3://b|gsutil -m cp a gs://b|gcloud storage cp a gs://b""".replace("\n", "|").split("|")
STAYS_HERE = """git status|git stash push|git stash push -m x|git commit -qm 'npm publish and git push'|git log --grep push|gh pr view 1|gh pr list|gh pr diff 1|gh pr checkout 1|gh pr status|gh release view|gh release list|gh release download v1
gh run watch 1|gh api repos/a/b|gh repo clone a/b|npm test|npm run build|npm install|cargo build --release|cargo test|poetry install|uv sync|make release|make|make -C deploy.d all|docker build .|docker pull x
rsync -a a/ b/|rsync -a me@host:/srv/ dist/|scp host:a.txt .|aws s3 cp s3://b/c a|echo git push|grep -rn 'git push' docs|cat publish.sh|python3 publish.py|cat vercel.json|curl -s http://localhost:3000|terraform plan|ls deploy""".replace("\n", "|").split("|")


@pytest.mark.parametrize("sent, commands", [(True, SENT), (False, STAYS_HERE)])
def test_what_others_see_asks_in_spite_of_the_yes(p, sent, commands):
    wrong = [c for c in commands if ("It sends work to others" in p.k.agent_runs.asks_anyway(c)) is not sent]
    assert not wrong


# --- many files, and one question to llama-server


def test_undo_of_many_files_is_quick(p):
    for i in range(400):
        p.put(f"a/{i}.txt", f"text {i}\n")
    run = p.run("mv a b")
    began, writes, real = time.time(), [], p.k.graph._write_graph
    p.k.graph._write_graph = lambda: (writes.append(1), real())[1]
    assert p.undo(run)["ok"]
    took = time.time() - began
    assert len(list((p.root / "a").iterdir())) == 400 and not list((p.root / "b").iterdir()) if (p.root / "b").exists() else True
    print("seconds for 400 files:", round(took, 2))
    assert len(writes) < 10 and took < 10  # about 1 s on an idle machine


@pytest.mark.parametrize("n", [1, 12])
def test_llama_server_gets_one_question_for_each_look(n):
    hits = []

    class S(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            hits.append((self.path, self.headers.get("Authorization")))
            what = {"data": [{"id": f"m{i}", "owned_by": "llamacpp"} for i in range(n)]} if "models" in self.path else {"default_generation_settings": {"n_ctx": 8192}}
            body = json.dumps(what).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), S)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        a = OpenAIFallbackAdapter(base_url=f"http://127.0.0.1:{s.server_port}", default_model="m0", api_key="key")
        for _ in range(2):
            hits.clear()
            assert a.health()["max_model_len"] == 8192
            assert [h for h in hits if h[0] == "/props"] == [("/props", "Bearer key")]
        assert a._resolve_max_model_len(f"m{n - 1}") == 8192
    finally:
        s.shutdown()
        s.server_close()
