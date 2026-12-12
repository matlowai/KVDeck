"""Offline overlap review and synthetic causal replay."""
from itertools import takewhile
from pathlib import Path
import re
from runpy import run_path
from typing import NamedTuple


def review():
    prior = run_path(str(Path(__file__).resolve().parents[1] / "study15" / "study15.py"))
    # Published follow-up. No provenance flags inferred from these cells.
    both, text, mounted, neither = 2, 0, 1, 24
    prior["require"]((both + text + mounted + neither, both + text,
                      both + mounted) == (27, 2, 3))
    prior["require"](52082 > prior["RATE"] and 52082 <= 2 * prior["RATE"])
    return dict(published_gains=text, required=2, ledger=prior["from_ledger"]())


class Root(NamedTuple):
    revision: int
    source: bytes
    states: tuple
    caller: tuple
    neighbor: bytes


def tokenize(source):
    source.decode("utf8")
    return tuple(re.findall(rb"[0-9]+|[^0-9]", source))


def extend(prefix, tokens):
    # Each synthetic state carries its exact causal history.
    states = list(prefix)
    history = states[-1] if states else ()
    for token in tokens:
        history += (token,)
        states.append(history)
    return tuple(states)


def dependent(states):
    match = re.fullmatch(rb"rate=([0-9]+);end", b"".join(states[-1]))
    if not match:
        raise ValueError("invalid setting")
    return states[-1], 2 * int(match[1])


def canonical(source, revision=0):
    states = extend((), tokenize(source))
    return Root(revision, source, states, dependent(states), b"constant")


def edit(root, expected, start, old, replacement):
    if type(expected) is not int or expected != root.revision:
        raise ValueError("stale parent")
    end = start + len(old)
    if not 0 <= start <= end <= len(root.source) or root.source[start:end] != old:
        raise ValueError("span mismatch")
    left, right = root.source[:start], root.source[end:]
    left.decode("utf8")
    right.decode("utf8")
    replacement.decode("utf8")
    source = left + replacement + right
    if source == root.source:
        return root, 0
    tokens = tokenize(source)
    previous = root.states[-1]
    keep = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1],
                                    zip(previous, tokens)))
    states = extend(root.states[:keep], tokens[keep:])
    return (Root(expected + 1, source, states, dependent(states), root.neighbor),
            len(tokens) - keep)


def experiment():
    initial = canonical(b"rate=1;end")
    root = initial
    local_errors = stale_reads = work = full = 0
    for start, old, new, target, answer in (
        (6, b"", b"2", b"rate=12;end", 24),
        (5, b"1", b"3", b"rate=32;end", 64),
        (6, b"2", b"", b"rate=3;end", 6),
        (5, b"3", b"3", b"rate=3;end", 6),
        (5, b"3", b"1", b"rate=1;end", 2),
    ):
        before = root
        root, cost = edit(before, before.revision, start, old, new)
        reference = canonical(target, before.revision + (target != before.source))
        if root != reference or root.caller[1] != answer or initial.caller[1] != 2:
            raise AssertionError("replay divergence")
        # Optimistically repair the number state, retaining all suffix states.
        local = list(before.states)
        local[5] = reference.states[5]
        local_errors += tuple(local) != reference.states
        stale_reads += before.caller[1] != answer
        work += cost
        full += len(reference.states) if target != before.source else 0
    return dict(local_errors=local_errors, stale_reads=stale_reads,
                replay=work, rebuild=full, revision=root.revision)


if __name__ == "__main__":
    print(review())
    print(experiment())
