"""Offline byte visibility checks and generation bounds for closed calls."""
import json
import os
from collections import Counter
from pathlib import Path
from runpy import run_path

prior = run_path(str(Path(__file__).resolve().parents[1] / "study04" / "study04.py"))
require = prior["require"]


def rejected_floor(calls, applied, total, peak):
    """Minimum rejected generation given an exact total and observed maximum."""
    require(all(type(n) is int for n in (calls, applied, total, peak)))
    require(0 <= applied <= calls and 0 <= peak <= total <= calls * peak)
    return max(0, total - applied * peak)


def starts(body, needle):
    return {i for i in range(len(body)) if body.startswith(needle, i)}


def measure(source, rendered, spans, search, current):
    """Synthetic single file. Spans give source start, render start and byte length."""
    require(type(current) is bool and type(source) is type(rendered) is bytes)
    require(search is None or (type(search) is bytes and search.strip()))
    if not current or search is None:
        return (None,) * 4
    runs = []
    origin = [None] * len(rendered)
    separate = set()
    end = 0
    for left, offset, size in spans:
        require(all(type(n) is int for n in (left, offset, size)))
        require(size > 0 and 0 <= left <= len(source) - size
                and end <= offset <= len(rendered) - size)
        chunk = source[left:left + size]
        require(chunk == rendered[offset:offset + size])
        origin[offset:offset + size] = range(left, left + size)
        separate.update(left + i for i in starts(chunk, search))
        if runs and runs[-1][1] == left and end == offset:
            runs[-1] = (runs[-1][0], left + size)
        else:
            runs.append((left, left + size))
        end = offset + size

    merged = {a + i for a, b in runs for i in starts(source[a:b], search)}
    # Independent direction: scan rendered hits and check each byte's origin.
    checked = set()
    pos = rendered.find(search)
    while pos >= 0:
        first = origin[pos]
        if first is not None and all(origin[pos+j] == first+j for j in range(len(search))):
            checked.add(first)
        pos = rendered.find(search, pos + 1)
    require(separate <= merged == checked)
    return len(separate), len(starts(source, search)), len(merged), len(checked)


def audit(frozen, rows):
    """Frozen study04 cells include strict, raw, wrapped, current, separate, full.
    Each new cell repeats these fields and appends merged and independent counts.
    """
    require(type(frozen) is dict and frozen and type(rows) is dict and frozen.keys() == rows.keys())
    pairs = {}
    counts = Counter()
    for slot, baseline in frozen.items():
        pair = rows[slot]
        require(all(isinstance(p, (list, tuple)) and len(p) == 2 for p in (baseline, pair)))
        outcomes = []
        for arm, old, new in zip(("text", "mounted"), baseline, pair):
            require(isinstance(old, (list, tuple)) and len(old) == 6 and type(old[0]) is bool)
            require(isinstance(new, (list, tuple)) and len(new) == 8)
            require(all(type(a) is type(b) and a == b for a, b in zip(old, new)))
            strict, raw, wrapped, current, separate, full, merged, checked = new
            kind = prior["classify"](raw, wrapped, current, separate, full)
            if full is None:
                require(merged is checked is None)
            else:
                require(type(merged) is type(checked) is int and separate <= merged == checked <= full)
            if strict:
                outcomes.append("applied")
                continue
            if kind == "omitted" and merged == 1:
                kind = "boundary"
            counts[arm, kind] += 1
            outcomes.append(kind)
        pairs[slot] = tuple(outcomes)
    return dict(pairs=pairs, breakdown=counts, rejected=sum(counts.values()),
                boundary=sum(counts[a, "boundary"] for a in ("text", "mounted")))


def from_ledger():
    path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=prior["unique"])
    require(type(data) is dict and all(data.get(k) is True for k in (
        "closed_matched_verified", "frozen_searches_and_revisions_verified",
        "render_and_spans_verified", "independent_check_verified")))
    return audit(data.get("frozen"), data.get("rows"))
