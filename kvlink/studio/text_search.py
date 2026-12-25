"""Search for a text in all files of the project, for the person's editor.

The search runs in a process of its own: a pattern such as `(a+)+$` can take for ever in Python's `re`, and nothing else in KVDeck would
move meanwhile. It is ended when nobody waits for its answer any more. (The agent's search is `grep_code`.)
"""
import fnmatch
import json
import re
import select
import socket
import subprocess
import sys
import threading

MOST = 20_000  # places in one answer, as in VS Code: the page has to hold them all
AROUND = 40, 200  # characters before a place, and in the whole piece of a longer line. A row shows about sixty


def pattern(query, case=False, word=False, regex=False):
    text = query if regex else re.escape(query)
    return re.compile(rf"(?<!\w)(?:{text})(?!\w)" if word else text, 0 if case else re.IGNORECASE)


def chosen(path, where):
    """Does the field "only in" name this file? Folders and patterns, with commas between them; "!" leaves out."""
    yes, only = False, False
    for one in filter(None, (w.strip() for w in where.split(","))):
        out, one = one.startswith("!"), one.lstrip("!").strip("/")
        name = path.rpartition("/")[2]
        hit = f"/{one}/" in f"/{path}/" or any(fnmatch.fnmatch(p, g) for p in (path, name) for g in (one, one.replace("**/", "")))
        if out and hit:
            return False
        only, yes = only or not out, yes or (hit and not out)
    return yes or not only


def units(text):
    """Its length as a page counts it."""
    return len(text) if text.isascii() else len(text.encode("utf-16-le", "surrogatepass")) // 2


def look(root, paths, query, case, word, regex, most=MOST):
    rx = pattern(query, case, word, regex)
    files, found = [], 0
    for path in paths:
        try:
            with open(f"{root}/{path}", "rb") as f:
                raw = f.read(4096)
                if b"\0" in raw:
                    continue
                raw += f.read()
        except OSError:
            continue
        text = raw.decode("utf-8", errors="replace")
        if not regex and not rx.search(text):
            continue
        hits = []
        for n, line in enumerate(re.split(r"\r\n?|\n", text), start=1):
            for m in rx.finditer(line):
                a, b = m.span()
                if a == b:
                    continue
                start = max(0, a - AROUND[0]) if len(line) > AROUND[1] else len(line) - len(line.lstrip())
                start = min(start, a)
                hits.append([n, units(line[:a]) + 1, units(line[a:b]), line[start:max(b, start + AROUND[1])], units(line[start:a])])
                found += 1
                if found >= most:
                    return {"files": [*files, {"path": path, "hits": hits}], "more": True}
        if hits:
            files.append({"path": path, "hits": hits})
    return {"files": files, "more": False}


def search(kernel, view, *, query, where="", case=False, word=False, regex=False, waits_at=None):
    """`waits_at`: the socket at which somebody waits for the answer. Closed: the search ends, and the answer is None."""
    pattern(query, case, word, regex)  # re.error says what is wrong with it
    rest = []
    names = [f["path"] for f in kernel.list_files(view=view, include_hashes=False, include_ignored=False, rest=rest)]
    others = [r for r in rest if not r.endswith("/")]
    ignored = kernel._git_ignored_paths() if others else ()
    paths = sorted(p for p in {*names, *(r for r in others if r not in ignored)} if chosen(p, where))
    ask = json.dumps({"root": str(kernel.workspace_root), "paths": paths, "query": query, "case": case, "word": word, "regex": regex})
    proc = subprocess.Popen([sys.executable, "-I", "-S", __file__], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    done, end = socket.socketpair()
    said = []

    def run():
        said.extend(proc.communicate(ask.encode()))
        end.close()

    threading.Thread(target=run, daemon=True).start()
    wait = [done, waits_at] if waits_at else [done]
    try:
        while done not in (ready := select.select(wait, [], [])[0]):
            if waits_at in ready and waits_at.recv(1, socket.MSG_PEEK):
                wait = [done]  # it says something more, so it is still there
            else:
                proc.kill()
                return None
    except OSError:
        proc.kill()
        return None
    finally:
        done.close()
    if proc.returncode:
        raise RuntimeError((said[1].decode(errors="replace").strip().splitlines() or ["The search ended without an answer"])[-1])
    return {**json.loads(said[0]), "looked_at": len(paths)}


if __name__ == "__main__":
    json.dump(look(**json.load(sys.stdin)), sys.stdout)
