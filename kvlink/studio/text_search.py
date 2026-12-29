"""Search for a text in all files of the project, for the person's editor.

The search runs in a process of its own: a pattern such as `(a+)+$` can take for ever in Python's `re`, and nothing else in KVDeck would
move meanwhile. It is ended when nobody waits for its answer any more. (The agent's search is `grep_code`.)
"""
import base64
import fnmatch
import hashlib
import json
import os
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


SIGNS = {r"\n": "\n", r"\t": "\t", "\\\\": "\\", "$$": "$"}


def put_in(match, text, regex):
    """What stands in the place of this match. In a pattern as in VS Code: $1 is the first group, $& or $0 all that was found, $$ a dollar, \\n a new
    line, \\t a tab. Plain text stays as it is, whatever is in it."""
    if not regex:
        return text

    def sign(m):
        what = m[1]
        if what in SIGNS:
            return SIGNS[what]
        if what == "$&":
            return match[0]
        for n in (what[1:], what[1:2]):  # $12 is the first group and a 2 where there are not so many
            if int(n) <= match.re.groups:
                return (match[int(n)] or "") + what[1 + len(n):]
        return what

    return re.sub(r"(\\[nt\\]|\$[$&]|\$\d\d?)", sign, text)


def matches(rx, line):
    return [m for m in rx.finditer(line) if m.end() > m.start()]


def stays(root, path, raw):
    """Why nothing is replaced in this file, or nothing."""
    whole = os.path.join(root, path)
    if os.path.realpath(whole) != os.path.realpath(root) + os.sep + path.replace("/", os.sep):
        return "is a link"
    if not os.access(whole, os.W_OK):
        return "is read-only"
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return "is not UTF-8 text"
    return ""


def replaced(root, files, query, case, word, regex, put):
    """The new texts. `files`: {path: {mark, hits: how many places the person has seen, skip: which of them stay}}. A file whose text has another
    mark is named, and nothing is worked out for it: the places would be others."""
    rx, done, left = pattern(query, case, word, regex), {}, {}
    for path, want in files.items():
        try:
            with open(f"{root}/{path}", "rb") as f:
                raw = f.read()
        except OSError:
            left[path] = "cannot be read"
            continue
        if hashlib.sha256(raw).hexdigest() != want["mark"]:
            left[path] = "has changed since"
            continue
        if why := stays(root, path, raw):
            left[path] = why
            continue
        parts, skip, n, count = re.split(r"(\r\n?|\n)", raw.decode("utf-8")), {*want.get("skip", ())}, 0, 0
        end = parts[1] if len(parts) > 1 else "\n"
        for i in range(0, len(parts), 2):
            line, out, at = parts[i], [], 0
            for m in matches(rx, line):
                if n < want["hits"] and n not in skip:
                    out += [line[at:m.start()], put_in(m, put, regex).replace("\n", end)]
                    at, count = m.end(), count + 1
                n += 1
            if out:
                parts[i] = "".join([*out, line[at:]])
        if count:
            done[path] = {"n": count, "text": base64.b64encode("".join(parts).encode("utf-8")).decode()}
    return {"done": done, "left": left}


def look(root, paths, query, case, word, regex, put=None, most=MOST):
    """`put`: for a preview, each place gets what would stand there, and each file why it stays as it is."""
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
        file = {"path": path, "hits": hits, **({} if put is None else {"mark": hashlib.sha256(raw).hexdigest(), "stays": stays(root, path, raw)})}
        for n, line in enumerate(re.split(r"\r\n?|\n", text), start=1):
            for m in matches(rx, line):
                a, b = m.span()
                start = max(0, a - AROUND[0]) if len(line) > AROUND[1] else len(line) - len(line.lstrip())
                start = min(start, a)
                hits.append([n, units(line[:a]) + 1, units(line[a:b]), line[start:max(b, start + AROUND[1])], units(line[start:a]), *([] if put is None else [put_in(m, put, regex)[:AROUND[1]]])])
                found += 1
                if found >= most:
                    return {"files": [*files, file], "more": True}
        if hits:
            files.append(file)
    return {"files": files, "more": False}


def search(kernel, view, *, query, where="", case=False, word=False, regex=False, put=None, waits_at=None):
    """`waits_at`: the socket at which somebody waits for the answer. Closed: the search ends, and the answer is None."""
    pattern(query, case, word, regex)  # re.error says what is wrong with it
    rest = []
    names = [f["path"] for f in kernel.list_files(view=view, include_hashes=False, include_ignored=False, rest=rest)]
    others = [r for r in rest if not r.endswith("/")]
    ignored = kernel._git_ignored_paths() if others else ()
    paths = sorted(p for p in {*names, *(r for r in others if r not in ignored)} if chosen(p, where))
    found = apart({"root": str(kernel.workspace_root), "paths": paths, "query": query, "case": case, "word": word, "regex": regex, "put": put}, waits_at)
    return found and {**found, "looked_at": len(paths)}


def apart(ask, waits_at=None):
    """`look` or `replaced` in a process of its own."""
    ask = json.dumps(ask)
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
    return json.loads(said[0])


if __name__ == "__main__":
    asked = json.load(sys.stdin)
    json.dump((replaced if "files" in asked else look)(**asked), sys.stdout)
