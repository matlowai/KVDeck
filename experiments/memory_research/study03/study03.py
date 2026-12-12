"""Paired structural bounds and a synthetic single-edit scoring diagnostic."""
import ast
import json
import os
from pathlib import Path


def bounds(pairs, text, mounted):
    """Inclusive ranges given nested counts of applied, parsed and matching edits."""
    if type(pairs) is not int or pairs <= 0:
        raise ValueError("closed pairs required")
    for counts in (text, mounted):
        if (not isinstance(counts, (list, tuple)) or len(counts) != 3
                or any(type(n) is not int for n in counts)
                or not pairs >= counts[0] >= counts[1] >= counts[2] >= 0):
            raise ValueError("invalid structural funnel")
    result = {}
    for stage, c, d in zip(("applied", "parsed", "reference"), text, mounted):
        low, high = max(0, c + d - pairs), min(c, d)
        result[stage] = dict(both=(low, high), neither=(pairs-c-d+low, pairs-c-d+high),
                             text_only=(c-high, c-low), mounted_only=(d-high, d-low))
    return result


def from_ledger():
    """Optional closed aggregate with an independent matching attestation."""
    path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if data.get("closed_matched") is not True:
        raise ValueError("pairing unverified")
    return bounds(data["pairs"], data["text"], data["mounted"])


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate field")
    return dict(items)


def tree(source):
    return ast.dump(ast.parse(source))


def score(response, source, selected, current, reference):
    """Compare raw JSON with stripping exactly one outer JSON fence. Never execute."""
    if not all(type(s) is str and s for s in
               (response, source, selected, current, reference)):
        raise ValueError("missing evidence")
    expected = tree(reference)

    def check(body):
        try:
            edit = json.loads(body, object_pairs_hook=unique)
        except ValueError:
            return "format"
        if (type(edit) is not dict or set(edit) != {"search", "replace"}
                or any(type(s) is not str for s in edit.values())
                or not edit["search"].strip()):
            return "format"
        if selected != current:
            return "stale"
        old, new = edit["search"], edit["replace"]
        start = source.find(old)
        if start < 0:
            return "absent"
        if start != source.rfind(old):
            return "ambiguous"
        if old == new:
            return "unchanged"
        try:
            actual = tree(source.replace(old, new, 1))
        except (SyntaxError, ValueError, UnicodeError):
            return "syntax"
        return "reference" if actual == expected else "different"

    strict = check(response)
    if response.startswith("```json\n") and response.endswith("\n```"):
        response = response[8:-4]
    return dict(strict=strict, diagnostic=check(response))
