"""Offline behavioral receipt check and synthetic file-header diagnostic."""
import ast
import json
import os
from collections import Counter
from pathlib import Path
from runpy import run_path

prior = run_path(str(Path(__file__).resolve().parents[1] / "study04" / "study04.py"))
require, hits = prior["require"], prior["hits"]


def audit(frozen, rows):
    """Frozen cells contain revision, candidate, suite, text parse, mounted
    parse and mounted tree match. Rows repeat the cell followed by original,
    reference and candidate results in regression, neighbor order.
    """
    require(type(frozen) is dict and len(frozen) == 26 and type(rows) is dict
            and rows.keys() <= frozen.keys())
    counts = Counter()
    for slot, cell in frozen.items():
        require(type(slot) is str and slot.strip() and type(cell) is list
                and len(cell) == 6 and all(type(x) is str and x.strip() for x in cell[:3])
                and cell[3] is False and cell[4] is True and type(cell[5]) is bool)
        if cell[5]:
            require(slot not in rows)
            counts["excluded"] += 1
            continue
        row = rows.get(slot)
        if row is None:
            counts["missing"] += 1
            continue
        require(type(row) is list and len(row) == 7 and row[0] == cell
                and all(type(x) is type(y) for x, y in zip(row[0], cell)))
        require(all(x in ("pass", "fail", "timeout", None) for x in row[1:]))
        if "timeout" in row:
            label = "timeout"
        elif None in row:
            label = "missing"
        elif row[1:5] != ["fail", "pass", "pass", "pass"]:
            label = "invalid"
        elif row[5:] == ["pass", "pass"]:
            label = "recovered"
        else:
            label = "failed"
        counts[label] += 1
    require(counts["excluded"] == 4)
    known = counts["recovered"] + counts["failed"]
    return dict(counts=dict(counts), unknown=22-known,
                prediction=True if counts["recovered"] else False if known == 22 else None)


def from_ledger():
    path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=prior["unique"])
    require(type(data) is dict and all(data.get(key) is True for key in (
        "original_cohort_verified", "strict_scores_verified", "isolation_approved",
        "blind_independent_tests", "revision_and_artifact_bindings_verified")))
    return audit(data.get("frozen"), data.get("rows"))


def diagnostic(body, selected, current, windows):
    """Synthetic line protocol. Compare complete pinned and current file maps.
    Windows are character offsets. Only the missing file line may be inferred.
    """
    require(type(body) is str and type(selected) is dict and selected
            and type(current) is dict and type(windows) is dict
            and windows.keys() == selected.keys())
    require(all(type(k) is str and k.isidentifier() and type(v) is str
                for k, v in selected.items()))
    lines = body.split("\n")
    header = lines[0].startswith("FILE ")
    target = lines.pop(0)[5:] if header else None

    def result(status):
        return ("format" if not header else status, status)

    markers = ("<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE")
    if (lines[0] != markers[0] or lines[-1] != markers[2]
            or any(lines.count(m) != 1 for m in markers)
            or any(line.startswith("FILE ") for line in lines)
            or (header and target not in selected)):
        return result("format")
    split = lines.index(markers[1])
    old, new = "\n".join(lines[1:split]), "\n".join(lines[split+1:-1])
    if not old.strip() or old == new:
        return result("invalid")
    if selected != current:
        return result("stale")
    files = [target] if header else selected
    matches = {k: hits(selected[k], windows[k], old) for k in files}
    total = sum(full for visible, full in matches.values())
    if total != 1:
        return result("ambiguous" if total else "absent")
    key = next(k for k in files if matches[k][1])
    if not matches[key][0]:
        return result("hidden")
    try:
        ast.parse(selected[key].replace(old, new, 1))
    except (SyntaxError, ValueError, UnicodeError):
        return result("syntax")
    return result("parsed")
