"""As `small_server.py`, for a server that can store files: the imitated Flare of the other tests as a real program, `flare run MODEL --port N`."""
import argparse
import os
import sys
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("run", choices=["run"])  # asked for anything else (`models inspect`) it ends with an error, and KVDeck goes on
ap.add_argument("model")
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--silent", type=float, default=0.0, help="seconds without listening")
ap.add_argument("--fails-if", default="", help="end instead of loading if this file is there")
a = ap.parse_args()
time.sleep(a.silent)
if a.fails_if and os.path.exists(a.fails_if):
    sys.exit("no room on the card")

sys.path[:0] = os.environ["SMALL_FLARE_PATH"].split(os.pathsep)
from test_another_local_model import Home  # noqa: E402

Home("flare", a.model, port=a.port)
print(f"{a.model} at {a.port}", flush=True)
threading.Event().wait()
