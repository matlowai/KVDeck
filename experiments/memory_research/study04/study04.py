"""Offline single-search coverage diagnostic. No patch execution or rescoring."""
import json
import os
from collections import Counter
from pathlib import Path
from runpy import run_path

prior = run_path(str(Path(__file__).resolve().parents[1] / "study03" / "study03.py"))
unique = prior["unique"]


def require(ok):
    if not ok:
        raise ValueError("invalid or incomplete coverage evidence")


def hits(source, windows, search):
    """Count distinct starts contained in at least one rendered half-open span."""
    require(type(source) is str and type(search) is str and search.strip())
    require(isinstance(windows, (list, tuple)))
    starts = set()
    for span in windows:
        require(isinstance(span, (list, tuple)) and len(span) == 2)
        left, right = span
        require(type(left) is type(right) is int and 0 <= left < right <= len(source))
        starts.update(i for i in range(left, right - len(search) + 1)
                      if source.startswith(search, i))
    return len(starts), sum(
        source.startswith(search, i) for i in range(len(source)))


def classify(raw, wrapped, current, selected, full):
    require(all(type(x) is bool for x in (raw, wrapped, current)))
    require(not (raw and wrapped))
    if not (raw or wrapped) or not current:
        require(selected is None and full is None)
        return "undecodable" if not (raw or wrapped) else "stale"
    require(type(selected) is type(full) is int and 0 <= selected <= full)
    if full > 1:
        return "ambiguous"
    if not full:
        return "absent"
    return "visible" if selected else "omitted"


def probe(body, source, windows, current):
    """Synthetic JSON only. wrapped means decoded only after removing one fence."""
    require(type(body) is str and type(current) is bool)
    wrapped = body.startswith("```json\n") and body.endswith("\n```")
    try:
        edit = json.loads(body[8:-4] if wrapped else body, object_pairs_hook=unique)
        require(type(edit) is dict and set(edit) == {"search", "replace"})
        require(all(type(v) is str for v in edit.values()) and edit["search"].strip())
    except ValueError:
        return False, False, current, None, None
    counts = hits(source, windows, edit["search"]) if current else (None, None)
    return not wrapped, wrapped, current, *counts


def audit(frozen, rows):
    """Maps keyed by anonymous pair slot. Each value is ordered text then mounted.

    Frozen values are strict booleans. Each diagnostic cell repeats the strict
    bit followed by the five fields from probe. Never infer strict from hits.
    """
    require(type(frozen) is dict and frozen and type(rows) is dict and rows.keys() == frozen.keys())
    counts = Counter()
    paired = {}
    for slot, expected in frozen.items():
        pair = rows[slot]
        require(all(isinstance(x, (list, tuple)) and len(x) == 2 for x in (expected, pair)))
        outcomes = []
        for arm, strict, cell in zip(("text", "mounted"), expected, pair):
            require(type(strict) is bool and isinstance(cell, (list, tuple))
                    and len(cell) == 6 and cell[0] is strict)
            kind = classify(*cell[1:])
            if strict:
                outcomes.append("applied")
                continue
            mode = "raw" if cell[1] else "wrapper" if cell[2] else "neither"
            counts[arm, mode, kind] += 1
            outcomes.append(kind)
        paired[slot] = tuple(outcomes)
    return dict(pairs=paired, rejected=sum(counts.values()), breakdown=counts,
                omitted=sum(n for (_, _, kind), n in counts.items() if kind == "omitted"))


def from_ledger():
    """Optional sanitized paired counts only. Independent verification is external."""
    path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    require(type(data) is dict and data.get("closed_matched_verified") is True)
    return audit(data.get("frozen"), data.get("rows"))
