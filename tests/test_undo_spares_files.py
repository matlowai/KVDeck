"""Undo of a run never deletes or writes over what the run did not make, and never the only copy of anything.

Random orders of commands and edits against a full copy of the folder taken before the run. After Undo every file is as before, or
untouched and named. A text from before the run that was still there when Undo was pressed is there afterwards. More orders:
UNDO_ORDERS=2000 pytest tests/test_undo_spares_files.py
"""
from __future__ import annotations

import os
import random
import re
import shutil
import stat
import subprocess
import zlib
from pathlib import Path

import pytest

from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel
from test_second_try import studio

SEEN = [f"{d}{n}" for d in ("", "a/", "a/b/", "c/") for n in ("one.txt", "two.md", "three.py")] + ["src/dist/code.txt", "src/dist/in/deep.py"]  # Git has the last two
BUILT = ["build/kept.txt", "src/dist/out.o"]  # nobody looks at these: Git leaves them out
HIDDEN = [".env", "a/.env.local", "c/secrets/key.txt", "plan.md"]
OUTSIDE = ["shared.txt", "photo.bin"]
NEW = ["n1", "n2.txt", "a/n3.txt", "new/n4", "a/ONE.txt", "Two.md", "c/n5"]
FOLDERS = ["a", "a/b", "c", "new", "d2", "build", "src", "src/dist"]

COMMANDS = """
echo TEXT > SEEN|echo TEXT > NEW|echo TEXT >> SEEN|echo TEXT >> NEW|sed -i s/of/OF/ SEEN SEEN|: > SEEN
rm -f SEEN|rm -f SEEN NEW|rm -rf FOLDER|git rm -qf SEEN|rm -f HIDDEN
mv SEEN NEW|mv SEEN SEEN|mv NEW NEW|mv NEW SEEN|mv FOLDER FOLDER|git mv SEEN NEW|mv SEEN x && mv SEEN y && mv x SEEN
cp SEEN NEW|cp -p SEEN NEW|cp -p SEEN SEEN|cp -rp FOLDER FOLDER|cat SEEN SEEN > NEW|cp SEEN NEW && rm -f SEEN
ln -s "$PWD/SEEN" NEW|rm -f SEEN && ln -s "$PWD/SEEN" SEEN|ln -s "$PWD/FOLDER" NEW|mv FOLDER e && ln -s e FOLDER|ln SEEN NEW|ln -sfn "$PWD/SEEN" SEEN
gzip -f SEEN|gzip -c SEEN > NEW|tar cf NEW FOLDER|tar cf NEW FOLDER && rm -r FOLDER|gzip -c HIDDEN > NEW && rm HIDDEN
mv HIDDEN NEW|mv HIDDEN SEEN|cp HIDDEN NEW|cp HIDDEN SEEN|cat HIDDEN >> SEEN|ln HIDDEN NEW|echo TEXT > HIDDEN|echo TEXT >> HIDDEN|mv SEEN HIDDEN|cp SEEN HIDDEN
mv ../out/OUTSIDE NEW|mv ../out/OUTSIDE SEEN|cp ../out/OUTSIDE NEW|cp -p ../out/OUTSIDE NEW|mv SEEN ../out/|mv SEEN build/|mv build/kept.txt NEW|mv build/kept.txt SEEN|mv src/dist/out.o NEW|echo TEXT > src/dist/new.o|git add -f src/dist/out.o|git add -f src/dist/out.o && echo TEXT >> src/dist/out.o
rm -f SEEN && mkdir SEEN && echo TEXT > SEEN/in.txt|rm -rf FOLDER && echo TEXT > FOLDER|mkdir -p new/deep|mkfifo NEW|chmod +x SEEN|chmod 600 SEEN|touch SEEN|touch NEW
git stash -q|git stash -qu|git stash pop -q|git checkout -q -- .|git checkout -q other|git add -A|git commit -qam x|git clean -fdq
""".strip().replace("\n", "|").split("|")


def content(n: str) -> str:
    return f"the text of {n}\n" + "".join(random.Random(n).choices("abcdefgh ", k=40)) + "\n"


def setup(root: Path) -> None:
    for name in SEEN + HIDDEN + BUILT:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content(name))
    (root.parent / "out").mkdir(exist_ok=True)
    for name in OUTSIDE:
        (root.parent / "out" / name).write_text(content(name))
    os.chmod(root / "a/three.py", 0o755)
    os.symlink("a/one.txt", root / "link.txt")
    (root / ".gitignore").write_text(".env*\nbuild/\n*.o\n.kv*\n")
    git = "git -c user.name=a -c user.email=a@b"
    subprocess.run(f"git init -q . && git config user.name a && git config user.email a@b && git add -A && {git} commit -qm one && git checkout -qb other && "
                   f"echo other > a/one.txt && ln -s one.txt a/link2 && git rm -q c/two.md && git add -A && {git} commit -qm two && git checkout -q -", shell=True, cwd=root, check=True)
    for place in (root, root.parent / "out"):  # they were there long before the run
        for at, folders, files in os.walk(place):
            for f in files:
                if ".git" not in Path(at).parts:
                    os.utime(os.path.join(at, f), (1_700_000_000, 1_700_000_000), follow_symlinks=False)


def look(root: Path) -> dict[str, tuple]:
    out = {}
    for at, folders, files in os.walk(root):
        folders[:] = [d for d in folders if d != ".git" and not d.startswith(".kv")]
        for n in (*files, *folders):
            p = Path(at) / n
            rel, st = p.relative_to(root).as_posix(), p.lstat()
            if stat.S_ISLNK(st.st_mode):
                out[rel] = ("link", os.readlink(p))
            elif stat.S_ISREG(st.st_mode):
                out[rel] = ("file", p.read_bytes(), stat.S_IMODE(st.st_mode))
            elif not stat.S_ISDIR(st.st_mode):
                out[rel] = ("other",)
    return out


def texts(*places: dict[str, tuple]) -> str:
    """All that can still be read, also what is packed."""
    out = []
    for one in places:
        for what in one.values():
            if what[0] == "file":
                data = what[1]
                for _ in range(3):
                    if data[:2] != b"\x1f\x8b":
                        break
                    data = zlib.decompressobj(31).decompress(data)
                out.append(data.decode("utf-8", "replace"))
    return "\0".join(out)


def there(text: str) -> set[str]:
    return {n for n in [*SEEN, *HIDDEN, *OUTSIDE, *BUILT] if content(n).split("\n")[1] in text}


class Play:
    def __init__(self, tmp: Path, seed: int) -> None:
        self.rnd, self.tmp = random.Random(seed), tmp
        self.k = studio(tmp, {})
        self.root = self.k.workspace_root
        setup(self.root)
        self.k.guardrails.update_policy({**self.k.guardrails.get_policy(), "locked_paths": ["plan.md"]}, {"X-Studio-Human-Token": self.k.guardrails.human_token, "Host": "127.0.0.1"})
        self.before, self.steps, self.said, self.mine, self.wrote_over = look(self.root), [], [], set(), set()

    def now(self) -> tuple[dict, dict]:
        return look(self.root), look(self.tmp / "out")

    def command(self) -> str:
        lists = {"SEEN": SEEN, "NEW": NEW, "HIDDEN": HIDDEN, "OUTSIDE": OUTSIDE, "FOLDER": FOLDERS}
        return re.sub("SEEN|NEW|HIDDEN|OUTSIDE|FOLDER", lambda m: self.rnd.choice(lists[m[0]]), self.rnd.choice(COMMANDS)).replace("TEXT", f"made {self.rnd.random()}")

    def run(self, length: int) -> str:
        run = self.k.agent_runs.begin("t")
        box = CodingToolbox(self.k, auto_approve_writes=True, auto_approve_commands=True)
        box.run = run
        with self.k.steps_of_an_agent(run):
            for _ in range(length):
                if self.rnd.random() < 0.3:
                    name = self.rnd.choice(SEEN + NEW)
                    self.said.append(f"write {name}")
                    box.execute("write_file", {"path": name, "content": f"by the tool {self.rnd.random()}\n"})
                else:
                    self.said.append(self.command())
                    did = box.execute("run_command", {"command": "mkdir -p new; " * self.rnd.randint(0, 1) + self.said[-1], "timeout": 20})
                    assert "exit_code" in did, (did, self.said)  # it ran, and both pictures were taken
                self.steps.append(look(self.root))
        self.k.agent_runs.end(run)
        return run.id

    def restart(self) -> None:
        self.k.close()
        self.k = StudioKernel(self.root, adapter=self.k.adapter, state_dir=self.k.state_dir, guardrails=self.k.guardrails)


def not_looked_at(f: str) -> bool:
    return f not in SEEN and bool({"build", "dist"} & {*Path(f).parts})


def as_before_or_named(p: Play, now: dict, named: set[str]) -> None:
    after = look(p.root)
    for f in {*p.before, *now, *after}:
        if after.get(f) != p.before.get(f) and not not_looked_at(f):  # that folder is not looked at, so what a command did there is not named
            assert after.get(f) == now.get(f), (f, "is neither as before nor untouched", p.said)
            assert f in named or f in p.mine or any(n.endswith("/") and f.startswith(n) for n in named) or any(str(Path(f)).startswith(n + "/") for n in named), (f, "is not named", named, p.said)


@pytest.mark.parametrize("part", range(4))
def test_random_orders(tmp_path, part):
    orders = int(os.environ.get("UNDO_ORDERS", 24)) // 4
    done = 0
    first = part * 1_000_000 + int(os.environ.get("UNDO_FROM", 0))
    for seed in range(first, first + orders):
        tmp = tmp_path / str(seed)
        tmp.mkdir()
        p = Play(tmp, seed)
        try:
            run = p.run(p.rnd.randint(1, 7))
            if p.rnd.random() < 0.3:  # the person works on
                f = p.rnd.choice([f for f, w in look(p.root).items() if w[0] == "file"])
                p.said.append(f"the person writes {f}")
                was = look(p.root)
                (p.root / f).write_text("mine\n")
                p.mine = {n for n, w in look(p.root).items() if w != was[n]}  # also under a second name of the same file
                p.wrote_over = there(texts({f: was[f]}))
            if p.rnd.random() < 0.2:  # and hides a file
                f = p.rnd.choice(SEEN + NEW)
                p.said.append(f"the person hides {f}")
                rules = p.k.guardrails.get_policy()
                p.k.update_guardrails_policy({**rules, "locked_paths": [*rules["locked_paths"], f]}, headers={"X-Studio-Human-Token": p.k.guardrails.human_token}, actor="human")
            if p.rnd.random() < 0.5:
                p.said.append("restart")
                p.restart()
            now, out = p.now()
            line = next((n["text"] for n in p.k.agent_runs.notices()), "")
            single = p.rnd.random() < 0.3
            if single:
                p.said.append("step by step")
                for _ in range(40):
                    if not p.k.undo_event()["ok"] and p.k._next_undo(None)[0] is None:
                        break
                after = look(p.root)
                for f in {*after, *now, *p.before}:
                    assert after.get(f) in [now.get(f), p.before.get(f), *(s.get(f) for s in p.steps)], (f, p.said)
            else:
                named = {*p.k.agent_runs._left(run)}
                res = p.k.agent_runs.undo(run)
                named |= {*res.get("stays", ())}
                if res["ok"]:
                    as_before_or_named(p, now, named)
                else:
                    assert look(p.root) == now, p.said
                    assert res["error"] and (line or p.mine or "restart" in p.said or all(not_looked_at(f) for f in {*now, *p.before} if now.get(f) != p.before.get(f))), (res, p.said)
            lost = there(texts(now, out)) - there(texts(*p.now())) - p.wrote_over
            if single and "git" in str(p.said):  # git had brought a text back, and the step before that is back now
                lost -= {*SEEN}
            assert not lost, (seed, lost, p.said)
            if not single and res["ok"]:
                done += 1
                after = look(p.root)
                again = p.k.agent_runs.again(run)
                assert again["ok"] and (look(p.root) == now or "hidden from models now" in str(again.get("text"))), p.said  # hidden meanwhile: its text does not come back under another name
                assert p.k.agent_runs.undo(run)["ok"] and look(p.root) == after, p.said
        except Exception as e:
            raise AssertionError((seed, p.said)) from e
        finally:
            p.k.close()
            shutil.rmtree(tmp, ignore_errors=True)
    assert done > orders // 4 or orders < 6  # the test tries something
