"""Residual format bounds and a synthetic prompt-boundary diagnostic."""
from pathlib import Path
from runpy import run_path

previous = run_path(str(Path(__file__).resolve().parents[1] / "study07" / "study07.py"))
diagnostic = previous["diagnostic"]
OPEN = "<<<<<<< SEARCH"


def allocations(text, mounted, markers, envelopes, unmatched, gap):
    """Yield text counts by class and required net marker gain.

    Credit every text envelope, no mounted envelopes and no unmatched
    searches. A negative required gain means envelopes alone could suffice.
    """
    counts = text, mounted, markers, envelopes, unmatched, gap
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("invalid residual count")
    if text + mounted != markers + envelopes + unmatched:
        raise ValueError("unreconciled rejections")
    for m in range(markers + 1):
        for e in range(envelopes + 1):
            u = text - m - e
            if 0 <= u <= unmatched:
                yield m, e, u, gap - e


def boundary(prompt, answer, pinned, current, spans):
    """Synthetic only. Return header-control status and diagnostic status.

    Test a single repeated opening line at a rendered prompt boundary.
    Never infer a missing search or discard a second proposed edit.
    """
    if type(prompt) is not str or type(answer) is not str:
        raise ValueError("missing rendering")
    control = diagnostic(answer, pinned, current, spans)[1]
    if control != "format":
        return control, control
    lines = answer.split("\n")
    if OPEN not in lines:
        return control, "no opening"
    if lines.count(OPEN) == 1:
        return control, "other format"
    if lines[:2] != [OPEN, OPEN] or lines.count(OPEN) != 2:
        return control, "multiple"
    if prompt.split("\n")[-1] != OPEN:
        return control, "unconfirmed boundary"
    candidate = "\n".join(lines[1:])
    return control, diagnostic(candidate, pinned, current, spans)[1]


if __name__ == "__main__":
    cases = list(allocations(32-11, 5-1, 13, 8, 4, 68-54))
    print("Feasible allocations", len(cases))
    for name, values in zip(("markers", "envelopes", "unmatched",
                             "required net marker gain"), zip(*cases)):
        print(name, min(values), max(values))
