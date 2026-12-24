"""What importing a module costs, measured against a few standard modules on the same machine at the same moment."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
YARDSTICK = "argparse, dataclasses, json, logging, pathlib, subprocess"


def import_ratio(module: str, tries: int = 7) -> float:
    """Best processor time of `import module` over the best of the yardstick, each in a fresh Python, taking turns.

    Waiting for other programs does not count, so a busy machine changes little.
    Bytecode goes to a folder of its own, so only the first try pays for compiling and the best one never does.
    Fails when the module brings torch with it.
    """
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8", PYTHONPYCACHEPREFIX=cache)
        env.pop("PYTHONDONTWRITEBYTECODE", None)

        def seconds(names: str) -> float:
            code = (
                "import sys, time\n"
                "t0 = time.process_time()\n"
                f"import {names}\n"
                "dt = time.process_time() - t0\n"
                "assert 'torch' not in sys.modules, 'torch must never be imported at start'\n"
                "print(dt)\n"
            )
            done = subprocess.run(
                [sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=True
            )
            return float(done.stdout)

        turns = [(seconds(YARDSTICK), seconds(module)) for _ in range(tries)]
    return min(m for _, m in turns) / min(y for y, _ in turns)
