"""Automated verification suite for KVDeck Course interactive `.ipynb` notebooks.

Pure-stdlib `unittest.TestCase` (also `pytest`-compatible) that auto-discovers every
`docs/course/notebooks/M0*.ipynb` file on disk and enforces the Course Blueprint Gap #5
contract:
  1. Valid nbformat v4 JSON schema with non-empty markdown and code cells (plus clean
     Python syntax across every code cell).
  2. Matching `docs/course/modules/M0X_*.md` lesson file for every `M0X_*.ipynb`.
  3. Isolated sequential execution of every code cell in default
     `KVDECK_COURSE_SCALE=cpu_fast`, `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=8`:
       - Zero exceptions & all `check_gate()` assertions pass,
       - Per-notebook cell execution runtime < 10.0s (target < 5.0s),
       - Zero `torch` import (`"torch" not in sys.modules`) verified in a clean subprocess.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
NUMPY_IMPORT_RE = re.compile(r"^\s*(?:import\s+numpy\b|from\s+numpy\b)", re.MULTILINE)

REPO_ROOT = Path(__file__).resolve().parents[1]
COURSE_DIR = REPO_ROOT / "docs" / "course"
NOTEBOOKS_DIR = COURSE_DIR / "notebooks"
MODULES_DIR = COURSE_DIR / "modules"

MAX_NOTEBOOK_SECONDS = 10.0
MODULE_PREFIX_RE = re.compile(r"^(M\d{2})_")

_SUBPROCESS_RUNNER = r"""
import json
import sys
import time
from pathlib import Path

nb_path = Path(sys.argv[1])
nb = json.loads(nb_path.read_text(encoding="utf-8"))
ns = {"__name__": "__main__", "__file__": str(nb_path)}

t0 = time.perf_counter()
code_cell_idx = 0
for raw_idx, cell in enumerate(nb.get("cells", [])):
    if cell.get("cell_type") != "code":
        continue
    code_cell_idx += 1
    src = cell.get("source", "")
    if isinstance(src, list):
        src = "".join(src)
    if not src.strip():
        continue
    code_obj = compile(src, f"{nb_path.name}#cell_{raw_idx}_code_{code_cell_idx}", "exec")
    exec(code_obj, ns, ns)
elapsed = time.perf_counter() - t0

torch_loaded = "torch" in sys.modules
print(
    f"__KVDECK_NB_RESULT__="
    + json.dumps({
        "notebook": nb_path.name,
        "code_cells_executed": code_cell_idx,
        "elapsed_s": round(elapsed, 4),
        "torch_loaded": torch_loaded,
    })
)
if torch_loaded:
    raise AssertionError(
        f"Forbidden `torch` import detected in default cpu_fast run of {nb_path.name}"
    )
"""


def discover_course_notebooks() -> list[Path]:
    """Return sorted list of all `docs/course/notebooks/M[0-9][0-9]_*.ipynb` files on disk."""
    if not NOTEBOOKS_DIR.is_dir():
        return []
    return sorted(NOTEBOOKS_DIR.glob("M[0-9][0-9]_*.ipynb"))


def _cell_source_text(cell: dict) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(str(line) for line in src)
    return str(src)


def _notebook_requires_numpy(nb_path: Path) -> bool:
    """Return True if any code cell in the notebook imports numpy directly."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb.get("cells", []):
        if isinstance(cell, dict) and cell.get("cell_type") == "code":
            if NUMPY_IMPORT_RE.search(_cell_source_text(cell)):
                return True
    return False


class TestCourseNotebooks(unittest.TestCase):
    """End-to-end schema, pairing, execution, latency, and zero-torch checks."""

    def test_discover_at_least_one_course_notebook(self) -> None:
        notebooks = discover_course_notebooks()
        self.assertGreater(
            len(notebooks),
            0,
            f"Expected at least one M0*.ipynb under {NOTEBOOKS_DIR}",
        )

    def test_nbformat_v4_schema_cells_syntax_and_hygiene(self) -> None:
        notebooks = discover_course_notebooks()
        self.assertGreater(len(notebooks), 0)
        for nb_path in notebooks:
            with self.subTest(notebook=nb_path.name):
                raw = nb_path.read_text(encoding="utf-8")
                nb = json.loads(raw)
                self.assertIsInstance(nb, dict)
                self.assertEqual(nb.get("nbformat"), 4, f"{nb_path.name} must be nbformat v4")
                cells = nb.get("cells")
                self.assertIsInstance(cells, list, f"{nb_path.name} missing 'cells' list")

                md_cells = [
                    c for c in cells
                    if isinstance(c, dict)
                    and c.get("cell_type") == "markdown"
                    and _cell_source_text(c).strip()
                ]
                code_cells = [
                    c for c in cells
                    if isinstance(c, dict)
                    and c.get("cell_type") == "code"
                    and _cell_source_text(c).strip()
                ]
                self.assertGreater(len(md_cells), 0, f"{nb_path.name} must have non-empty markdown cells")
                self.assertGreater(len(code_cells), 0, f"{nb_path.name} must have non-empty code cells")

                for idx, cell in enumerate(code_cells, start=1):
                    src = _cell_source_text(cell)
                    compile(src, f"{nb_path.name}#code_cell_{idx}", "exec")

    def test_every_notebook_has_matching_module_lesson(self) -> None:
        notebooks = discover_course_notebooks()
        self.assertGreater(len(notebooks), 0)
        self.assertTrue(MODULES_DIR.is_dir(), f"Missing course modules directory: {MODULES_DIR}")
        for nb_path in notebooks:
            with self.subTest(notebook=nb_path.name):
                m = MODULE_PREFIX_RE.match(nb_path.stem)
                self.assertIsNotNone(
                    m,
                    f"Notebook filename must start with M0X_ prefix: {nb_path.name}",
                )
                prefix = m.group(1)
                exact_md = MODULES_DIR / f"{nb_path.stem}.md"
                if exact_md.is_file():
                    matched_md = exact_md
                else:
                    candidates = sorted(MODULES_DIR.glob(f"{prefix}_*.md"))
                    self.assertGreater(
                        len(candidates),
                        0,
                        f"Missing matching lesson docs/course/modules/{prefix}_*.md for {nb_path.name}",
                    )
                    matched_md = candidates[0]
                text = matched_md.read_text(encoding="utf-8").strip()
                self.assertGreater(
                    len(text),
                    200,
                    f"Lesson file {matched_md.name} appears unexpectedly empty",
                )

    def test_execute_all_notebooks_isolated_cpu_fast_zero_torch(self) -> None:
        notebooks = discover_course_notebooks()
        self.assertGreater(len(notebooks), 0)

        base_env = os.environ.copy()
        base_env["CUDA_VISIBLE_DEVICES"] = ""
        base_env["OMP_NUM_THREADS"] = "8"
        base_env["OPENBLAS_NUM_THREADS"] = "8"
        base_env["MKL_NUM_THREADS"] = "8"
        base_env["KVDECK_COURSE_SCALE"] = "cpu_fast"
        existing_py = base_env.get("PYTHONPATH", "")
        py_parts = [str(REPO_ROOT), str(NOTEBOOKS_DIR)]
        if existing_py:
            py_parts.append(existing_py)
        base_env["PYTHONPATH"] = os.pathsep.join(py_parts)

        for nb_path in notebooks:
            with self.subTest(notebook=nb_path.name):
                if not HAS_NUMPY and _notebook_requires_numpy(nb_path):
                    self.skipTest(f"numpy required to execute {nb_path.name}")
                proc = subprocess.run(
                    [sys.executable, "-c", _SUBPROCESS_RUNNER, str(nb_path)],
                    cwd=str(NOTEBOOKS_DIR),
                    env=base_env,
                    capture_output=True,
                    text=True,
                    timeout=MAX_NOTEBOOK_SECONDS + 15.0,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Notebook {nb_path.name} failed (rc={proc.returncode}):\n"
                    f"--- STDOUT ---\n{proc.stdout}\n"
                    f"--- STDERR ---\n{proc.stderr}",
                )

                result_payload = None
                for line in proc.stdout.splitlines():
                    if line.startswith("__KVDECK_NB_RESULT__="):
                        result_payload = json.loads(line.split("=", 1)[1])
                        break
                self.assertIsNotNone(
                    result_payload,
                    f"Missing runner telemetry marker for {nb_path.name}:\n{proc.stdout}",
                )
                assert result_payload is not None
                self.assertFalse(
                    result_payload["torch_loaded"],
                    f"{nb_path.name} imported torch during default cpu_fast execution",
                )
                self.assertLess(
                    result_payload["elapsed_s"],
                    MAX_NOTEBOOK_SECONDS,
                    f"{nb_path.name} exceeded {MAX_NOTEBOOK_SECONDS:.1f}s budget "
                    f"(took {result_payload['elapsed_s']:.3f}s)",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
