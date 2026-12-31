"""A small MCP server for the tests, over stdio. It works on several calls at once, as servers in node do.

python small_mcp_server.py NAME LOG [KIND ...]. LOG gets one line of JSON for each start and each message. A call that has to wait waits for a file, not for a time.
"""
import json
import os
import signal
import sys
import threading
import time

NAME, LOG, KINDS = sys.argv[1], sys.argv[2], set(sys.argv[3:])
ONE = threading.Lock()


def log(what):
    with ONE, open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(what) + "\n")


def say(msg):
    with ONE:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", **msg}) + "\n")
        sys.stdout.flush()


def tool(name, reads=False, **props):
    kind = {int: "integer", str: "string"}
    return {"name": name, "description": f"{name} of {NAME}", "inputSchema": {"type": "object", "properties": {k: {"type": kind[t]} for k, t in props.items()}, "required": list(props)},
            **({"annotations": {"readOnlyHint": True}} if reads else {})}


TOOLS = [
    tool("get_issue", reads=True, number=int), tool("create_issue", title=str), tool("read_here", reads=True, path=str), tool("hang"), tool("wait_for", file=str), tool("die"),
    tool("noisy", kb=int), tool("asks"), tool("picture", reads=True), tool("long", reads=True, lines=int), tool("structured", reads=True), tool("env", reads=True), tool("fails"),
]
text = lambda s: {"content": [{"type": "text", "text": s}]}  # noqa: E731


def there(file):
    while not os.path.exists(file):
        time.sleep(0.01)


def run(name, a, answers):
    if name == "hang":
        return None
    if name == "wait_for":
        there(a["file"])
        return text(f"{a['file']} is there")
    if name == "die":
        sys.stderr.write("the disk is full\n")
        sys.stderr.flush()
        os._exit(3)
    if name == "noisy":
        sys.stderr.write("x" * 1024 * a["kb"] + "\nthe last line\n")
        return text("wrote it")
    if name == "asks":
        for rid, method in (("p", "ping"), ("r", "roots/list")):
            answers[rid] = threading.Event()
            say({"id": rid, "method": method})
            answers[rid].wait()
        return text("got both answers")
    if name == "read_here":
        with open(a["path"].removeprefix("file://"), encoding="utf-8") as f:
            return text(f.read())
    if name == "picture":
        return {"content": [{"type": "text", "text": "the plan"}, {"type": "image", "mimeType": "image/png", "data": "iVBORw0KGgo" + "A" * 60_000}]}
    if name == "long":
        return text("\n".join(f"row {i}: value {i * 7}" for i in range(a["lines"])))
    if name == "structured":
        return {"content": [], "structuredContent": {"rows": [1, 2]}}
    if name == "env":
        return text(json.dumps(dict(os.environ)))
    if name == "fails":
        return {**text("no such project"), "isError": True}
    return text(f"{NAME}/{name} got {json.dumps(a)}")


def work(m, answers):
    method, rid, params = m.get("method"), m.get("id"), m.get("params") or {}
    if not method:
        answers[rid].set()
    elif method == "initialize":
        for kind in KINDS:
            if kind.startswith("starts-when:"):
                sys.stderr.write("fetching the parts\n")
                sys.stderr.flush()
                there(kind.partition(":")[2])
        if "refuses" in KINDS:
            say({"id": rid, "error": {"code": -32000, "message": "only one user at a time"}})
            return
        say({"id": rid, "result": {"protocolVersion": "2025-03-26", "serverInfo": {"name": NAME, "version": "1"}, "capabilities": {"tools": {}}}})
    elif method == "tools/list":
        at = int(params.get("cursor") or 0)
        size = 5 if "pages" in KINDS else len(TOOLS)
        say({"id": rid, "result": {"tools": TOOLS[at:at + size], **({"nextCursor": str(at + size)} if at + size < len(TOOLS) else {})}})
    elif method == "tools/call":
        result = run(params["name"], params.get("arguments") or {}, answers)
        if result is not None:
            say({"id": rid, "result": result})
            log({"answered": params["name"]})


if "deaf" in KINDS:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
log({"started": os.getpid()})
for kind in KINDS:
    if kind.startswith("breaks-when:") and os.path.exists(kind.partition(":")[2]):
        sys.exit("it cannot find its settings")
waiting = {}
for line in sys.stdin:
    message = json.loads(line)
    log(message)
    threading.Thread(target=work, args=(message, waiting), daemon=True).start()
if "deaf" in KINDS:
    while True:  # goes on when its input has ended. The test ends it if KVDeck does not
        time.sleep(1)
