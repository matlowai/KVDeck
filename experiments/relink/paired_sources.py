"""Reproduce the two-history byte oracle on isolated, synthetic files.

Run with python3 -IB paired_sources.py RUN_NAME. Always create a fresh private
directory. This is a single-writer fixture and does not implement a cache or
a multi-writer commit protocol. The reader executes only the fixed fixture.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

DECK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DECK))
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.source_views import ViewConflict, resolve_python_view

BASE = DECK / "tmp" / "relink"
MODULE = b'''class Preview:
    def locate(self, x):
        return divmod(x, 88)


class Store:
    def locate(self, x):
        return divmod(x, WIDTH)
'''
CALLER = b'''import json, sys
from src.store import Store

def export(x, order):
    section, local = Store().locate(x)
    return [local, section] if order == "local_first" else [section, local]

print(json.dumps([export(int(x), sys.argv[1]) for x in sys.argv[2:]]))
'''
POINTS = (-49, -48, -47, -33, -32, -25, -24, -23, -17, -16, -1, 0, 1, 23, 24, 25, 31, 32, 47, 48)
ORDER = "local_first"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def oracle(width):
    # Compute expected offsets independently of the source's divmod call.
    return [[x - (x // width) * width, x // width] for x in POINTS]


def read_consumer(folder):
    # Isolated interpreter, fixed imports, no bytecode cache across revisions.
    cmd = [sys.executable, "-IB", "-c",
           "import sys,runpy;sys.path.insert(0,'.');runpy.run_path('export.py',run_name='__main__')",
           ORDER, *map(str, POINTS)]
    return json.loads(subprocess.check_output(cmd, cwd=folder, timeout=5))


def trial(root, old):
    folder = root / str(old)
    folder.mkdir()
    (folder / "src").mkdir()
    source, caller = folder / "src/store.py", folder / "export.py"
    before = MODULE.replace(b"WIDTH", str(old).encode())
    target = MODULE.replace(b"WIDTH", b"24")
    source.write_bytes(before)
    caller.write_bytes(CALLER)
    guard = GuardrailsEngine(folder, floor_path=root / "floor.json", audit_path=root / "guard.jsonl")

    def view(data):
        return resolve_python_view(guard, "src/store.py", "Store.locate", expected_sha256=sha(data))

    def replace(parent, expected, replacement):
        # No path, offsets or code supplied by a model. Test files here have one writer.
        guard.check_file_access("src/store.py", op="edit", actor="agent")
        span = view(parent)
        current = source.read_bytes()
        if sha(current) != span.source_sha256 or current[span.start_byte:span.end_byte] != span.body:
            raise ViewConflict("parent changed after lookup")
        if span.body.count(expected) != 1:
            raise ViewConflict("ambiguous or absent edit")
        data = current[:span.start_byte] + span.body.replace(expected, replacement) + current[span.end_byte:]
        stage = source.with_name("pending")
        with stage.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stage, source)
        return data

    assert read_consumer(folder) == oracle(old)
    assert oracle(old)[0] != oracle(24)[0]
    pinned = view(before)
    term = str(old).encode()
    updated = replace(before, term, b"24")
    assert updated == target
    current = view(target)
    assert current.body != pinned.body
    assert pinned.body == before[pinned.start_byte:pinned.end_byte]
    try:
        replace(before, term, b"99")
    except ViewConflict:
        stale_rejected = True
    else:
        raise AssertionError("stale write accepted")
    assert source.read_bytes() == target
    results = read_consumer(folder)
    assert results == oracle(24)
    # A second, independent source change and both reversals use fresh identities.
    follow = replace(target, b"24", b"40")
    assert read_consumer(folder) == oracle(40)
    assert replace(follow, b"40", b"24") == target
    assert view(target) == current
    assert replace(target, b"24", term) == before
    assert read_consumer(folder) == oracle(old)
    assert caller.read_bytes() == CALLER and source.read_bytes() == before
    return dict(old_width=old, old_hash=sha(before), final_width=24,
                target_hash=current.source_sha256, span_hash=current.span_sha256,
                old_at_minus_49=oracle(old)[0][::-1], target_at_minus_49=results[0][::-1],
                stale_write_rejected=stale_rejected, caller_hash=sha(CALLER),
                follow_up_width=40, restored=True, coordinates=len(POINTS))


def main():
    if not __debug__ or len(sys.argv) != 2 or not re.fullmatch(r"[a-zA-Z0-9_-]+", sys.argv[1]):
        raise SystemExit("Use python3 -IB paired_sources.py NEW_RUN_NAME with assertions enabled")
    root = BASE / "runs" / sys.argv[1]
    root.mkdir(parents=True, exist_ok=False)
    trials = [trial(root, v) for v in (16, 32)]
    assert trials[0]["old_hash"] != trials[1]["old_hash"]
    for key in ("target_hash", "span_hash", "caller_hash", "target_at_minus_49"):
        assert trials[0][key] == trials[1][key]
    report = dict(scope="offline bytes and independent Python consumer only",
                  order_supplied_to_consumer=ORDER, inference_calls=0, kv_delivery="unmeasured",
                  fixture_sha256=sha(Path(__file__).read_bytes()),
                  resolver_sha256=sha((DECK / "kvlink/studio/source_views.py").read_bytes()),
                  histories=trials)
    (root / "receipt.json").write_text(json.dumps(report, indent=2)+"\n")
    print(root / "receipt.json")


if __name__ == "__main__":
    main()
