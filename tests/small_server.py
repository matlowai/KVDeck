"""A small model server that is a real program, for the tests of loading and unloading. No model, no card.

It is copied under the name of a real one (`llama-server`). First it "loads": it answers 503 or not at all, then it has its model.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--model", default="small")
ap.add_argument("--loads", type=float, default=0.0, help="seconds, answering 503")
ap.add_argument("--silent", type=float, default=0.0, help="seconds without listening")
ap.add_argument("--fails", default="", help="end with this sentence instead of loading")
ap.add_argument("--fails-if", default="", help="... only if this file is there")
ap.add_argument("--stays", action="store_true", help="do not end when told to")
ap.add_argument("--child", action="store_true", help="start a program with a session of its own")
ap.add_argument("--says", default="", help="write what of the environment and of the words can be seen into this file")
ap.add_argument("--api-key", default="")
ap.add_argument("--dangerously-approve-key", default="", help=argparse.SUPPRESS)
a = ap.parse_args()

if a.says:
    with open(a.says, "w", encoding="utf-8") as f:
        json.dump({"env": dict(os.environ), "words": sys.argv, "folder": os.getcwd(), "keyboard": sys.stdin.isatty(), "first_to_go": open("/proc/self/oom_score_adj").read().strip()}, f)
if a.child:
    subprocess.Popen(["sleep", "300"], start_new_session=True)
if a.stays:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if a.fails and (not a.fails_if or os.path.exists(a.fails_if)):
    print("unattended first use requires --dangerously-approve-key F0" if a.fails == "NOT_APPROVED" else a.fails, file=sys.stderr, flush=True)
    sys.exit(3)
time.sleep(a.silent)
began = time.monotonic()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_: Any) -> None:
        pass

    def say(self, code: int, answer: dict[str, Any]) -> None:
        raw = json.dumps(answer).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if a.api_key and self.headers.get("Authorization") != f"Bearer {a.api_key}":
            return self.say(401, {"error": "a key is wanted"})
        if time.monotonic() - began < a.loads:
            return self.say(503, {"error": {"message": "Loading model"}})
        if self.path == "/v1/models":
            return self.say(200, {"data": [{"id": a.model, "max_model_len": 32768}]})
        if self.path == "/health":
            return self.say(200, {"status": "ok"})
        self.say(404, {})

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.say(200, {"choices": [{"message": {"role": "assistant", "content": f"I am {a.model}."}, "finish_reason": "stop"}], "usage": {}})


server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
print(f"{a.model} listens, api_key=abc123", flush=True)
threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
threading.Event().wait()
