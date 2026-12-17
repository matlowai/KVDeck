"""Shared lightweight helpers for KVDeck Course interactive .ipynb notebooks.

Zero heavy dependencies (pure stdlib + optional NumPy; NEVER imports torch).
All notebooks use deterministic seeds and execute in <5s on CPU so automated
tests (`tests/test_course_notebooks.py`) can verify every cell end-to-end.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Iterable, Sequence

# Ensure `/mnt/work/AI/KVLink` (repo root) is importable from any notebook cwd.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - pure-stdlib fallback supported
    np = None  # type: ignore


def make_rng(seed: int = 42):
    """Return a deterministic NumPy Generator if available, else random.Random."""
    if np is not None:
        return np.random.default_rng(seed)
    return random.Random(seed)


def print_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    """Render a compact ASCII table inside notebook stdout."""
    str_rows = [[str(cell) for cell in row] for row in rows]
    widths = [len(str(h)) for h in headers]
    for r in str_rows:
        for i, cell in enumerate(r):
            if i < len(widths):
                widths[i] = max(widths[i], len(cell))
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    sep = "-+-".join("-" * w for w in widths)
    print(fmt.format(*[str(h) for h in headers]))
    print(sep)
    for r in str_rows:
        print(fmt.format(*r))


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def check_gate(name: str, condition: bool, detail: str = "") -> None:
    """Assert a notebook verification gate with crisp pass/fail telemetry."""
    status = "PASS" if condition else "FAIL"
    suffix = f" ({detail})" if detail else ""
    print(f"[{status}] {name}{suffix}")
    if not condition:
        raise AssertionError(f"Notebook gate failed: {name}{suffix}")


def get_scale_config(scale: str = "cpu_fast") -> dict:
    """Return notebook compute-scale settings for CPU fast, CPU deep, or CUDA chonk.

    - ``"cpu_fast"`` (default / CI): fast deterministic CPU sizes (<5s, zero torch import).
    - ``"cpu_deep"``: larger permutation sweeps & higher dimensions (~30-120s CPU).
    - ``"cuda_chonk"``: lazy-imports torch CUDA (falls back to cpu_deep if no GPU) for
      full production-scale tensor sweeps (e.g., 128x128 GDN states, 10k-brick matrices).
    """
    valid = {"cpu_fast", "cpu_deep", "cuda_chonk"}
    if scale not in valid:
        raise ValueError(f"scale must be one of {sorted(valid)}, got {scale!r}")
    use_cuda = False
    torch_mod = None
    if scale == "cuda_chonk":
        try:
            import torch as _torch  # lazy import ONLY when user flips SCALE="cuda_chonk"
            if _torch.cuda.is_available():
                use_cuda = True
                torch_mod = _torch
        except ImportError:
            pass
    return {
        "scale": scale,
        "use_cuda": use_cuda,
        "device": "cuda" if use_cuda else "cpu",
        "torch": torch_mod,
        "dim_mult": 1 if scale == "cpu_fast" else (2 if scale == "cpu_deep" else 4),
        "n_mult": 1 if scale == "cpu_fast" else (4 if scale == "cpu_deep" else 16),
    }
