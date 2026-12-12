"""Single-file, serial UTF-8 replacement experiment."""
from collections import Counter
from itertools import product
import json
from typing import NamedTuple


class Edit(NamedTuple):
    start: int
    end: int
    old: bytes
    new: bytes


class Source(NamedTuple):
    revision: int
    data: bytes


def check(data, edit):
    a, b, old, new = edit
    if not 0 <= a < b <= len(data) or data[a:b] != old:
        raise ValueError("range or source mismatch")
    # On valid UTF-8 input, a nonempty decodable slice has aligned ends.
    old.decode()
    new.decode()


def apply(source, revision, edits, *, sequential=False):
    """Return a new immutable snapshot or raise before publication."""
    if type(revision) is not int or revision != source.revision:
        raise ValueError("revision mismatch")
    data = source.data
    data.decode()
    batch = tuple(edits)
    for edit in batch:
        if (type(edit) is not Edit or type(edit.start) is not int
                or type(edit.end) is not int or type(edit.old) is not bytes
                or type(edit.new) is not bytes):
            raise ValueError("invalid edit type")
    if not sequential:
        batch = sorted(batch, key=lambda e: e.start)
        end = 0
        for edit in batch:
            check(data, edit)
            if edit.start < end:
                raise ValueError("overlap")
            end = edit.end
        batch.reverse()
    for edit in batch:
        if sequential:
            check(data, edit)
        data = data[:edit.start] + edit.new + data[edit.end:]
    return Source(source.revision + (data != source.data), data)


def oracle(data, edits):
    """Reconstruct valid fixtures left to right using character slices."""
    text = data.decode()
    parts = []
    cursor = 0
    for edit in sorted(edits, key=lambda e: e.end):
        start = len(data[:edit.start].decode())
        parts.extend((text[cursor:start], edit.new.decode()))
        cursor = start + len(edit.old.decode())
    parts.append(text[cursor:])
    return ''.join(parts).encode()


def reader(source):
    setting, left, target, right = source.data.decode().split('|')
    return setting, target, left, right


def fixture(token, growth, repeated, reverse):
    word = token.encode()
    short = b'a'
    long = short + b'x' * (len(word) + 1)
    before, after = (short, long) if growth else (long, short)
    left, right = (word, word) if repeated else (b'L', b'R')
    data = b'|'.join((before, left, word, right))
    start = len(before) + len(left) + 2
    edits = (Edit(0, len(before), before, after),
             Edit(start, start + len(word), word, b'!'))
    expected = after.decode(), '!', left.decode(), right.decode()
    return Source(1, data), edits[::-1] if reverse else edits, expected


def invalid():
    source = Source(1, 'ab|é'.encode())
    first = Edit(0, 2, b'ab', b'z')
    last = Edit(3, 5, source.data[3:], b'y')
    yield source, 0, (first, last)
    for bad in (Edit(1, 2, b'b', b'c'),
                Edit(3, 4, source.data[3:4], b'c'),
                Edit(4, 5, source.data[4:], b'c'),
                last._replace(old=b'zz'), last._replace(new=b'\xff'),
                last._replace(end=6)):
        yield source, 1, (first, bad)


def experiment():
    counts = Counter()
    for args in product(('t', 'é', 'e\u0301', '🌱'), (True, False),
                        (True, False), (True, False)):
        source, edits, values = fixture(*args)
        expected = oracle(source.data, edits)
        for mode in ('pinned', 'sequential'):
            try:
                result = apply(source, 1, edits, sequential=mode == 'sequential')
            except ValueError:
                counts[mode + '_refused'] += 1
                continue
            exact = result.data == expected
            seen = reader(result) == values
            counts[mode + ('_correct' if exact and seen else '_silent')] += 1
            counts[mode + '_reader_errors'] += int(not seen)
    for source, revision, edits in invalid():
        current = source
        try:
            current = apply(source, revision, edits)
        except ValueError:
            counts['rejected'] += 1
        counts['mutations'] += int(current != source)
    return dict(counts)


if __name__ == '__main__':
    print(json.dumps(experiment(), sort_keys=True))
