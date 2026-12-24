"""Which file a name in another file means, kept up to date while files come, change and go.

A save must not cost more in a project with more files. So for every file it is kept which names it asked for. When a file
comes, goes or gets another name, only the files that asked for one of its names are looked at again. The answers are the ones
that a look at everything gives: with several files under one key the one that came last counts, or none (`only`).
"""
from __future__ import annotations

import functools
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

PROSE = {".md", ".markdown", ".mdx", ".txt"}


class Entities(dict):
    """The entities of a graph by id. It notes which were put in or taken out. Whoever changes one in place says so (`touch`)."""

    def __init__(self) -> None:
        super().__init__()
        self.place: dict[str, int] = {}  # the order in which they came
        self.touched: dict[str, bool] = {}  # id -> whether it was taken out in the meantime
        self._next = 0
        self._uri: dict[str, str] = {}
        self._at: dict[str, dict[str, None]] = {}  # address -> the ids that have it

    def __setitem__(self, eid: str, ent: Any) -> None:
        super().__setitem__(eid, ent)
        if eid not in self.place:
            self.place[eid] = self._next = self._next + 1
        self.touch(eid)

    def __delitem__(self, eid: str) -> None:
        super().__delitem__(eid)
        del self.place[eid]
        self._moved(eid, None)
        self.touched[eid] = True

    def pop(self, eid: str, *default: Any) -> Any:
        if eid not in self:
            return super().pop(eid, *default)
        ent = self[eid]
        del self[eid]
        return ent

    def touch(self, eid: str) -> None:
        self.touched.setdefault(eid, False)
        if eid in self:
            self._moved(eid, getattr(self[eid], "uri", None))

    def _moved(self, eid: str, uri: Optional[str]) -> None:
        before = self._uri.pop(eid, None)
        if before is not None and before != uri:
            self._at[before].pop(eid)
            if not self._at[before]:
                del self._at[before]
        if uri is not None:
            self._uri[eid] = uri
            self._at.setdefault(uri, {})[eid] = None

    def at(self, uri: str) -> list[Any]:
        """Those with this address, in the order in which they came. Asked for every file, so without a look at all entities."""
        ids = self._at.get(uri, ())
        return [self[i] for i in (sorted(ids, key=self.place.__getitem__) if len(ids) > 1 else ids)]

    def _not_so(self, *a: Any, **k: Any) -> Any:
        raise TypeError("Put entities in and take them out one by one")

    clear = popitem = update = setdefault = __ior__ = _not_so  # type: ignore[assignment]


class Asking:
    """What the file that is looked at now asks for."""

    def __init__(self) -> None:
        self.keys: set[tuple[Any, ...]] = set()
        self.disk = False  # the answer depends on what is on disk, so nobody tells us when it changes


class Table:
    """Key -> file. Looks like a dict to whoever asks."""

    def __init__(self, name: str, asking: Asking, place: dict[str, int], only: bool = False) -> None:
        self._name, self._asking, self._place, self._only = name, asking, place, only
        self._of: dict[Any, set[str]] = {}

    def add(self, key: Any, eid: str) -> tuple[Any, ...]:
        self._of.setdefault(key, set()).add(eid)
        return (self._name, key)

    def drop(self, key: Any, eid: str) -> None:
        there = self._of.get(key)
        if there is not None:
            there.discard(eid)
            if not there:
                del self._of[key]

    def __contains__(self, key: Any) -> bool:
        self._asking.keys.add((self._name, key))
        return key in self._of

    def get(self, key: Any) -> Optional[str]:
        self._asking.keys.add((self._name, key))
        there = self._of.get(key)
        if not there or (self._only and len(there) > 1):
            return None
        return max(there, key=self._place.__getitem__) if len(there) > 1 else next(iter(there))

    __getitem__ = get


@functools.lru_cache(maxsize=8192)
def words_of(name: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[^\W_]+(?:['\u2019][^\W_]+)*", unicodedata.normalize("NFC", name).lower()))


class NamedSheets:
    """Which sheet of a person or place a name in a scene means. No answer is better than a wrong one."""

    def __init__(self, root: Path, folders: tuple[str, ...], asking: Asking) -> None:
        self._root, self._folders, self._asking = root, folders, asking
        self._paths: dict[str, str] = {}
        self._names: dict[str, set[tuple[str, ...]]] = {}  # sheet -> what it is called: file, title, first heading
        self._before: dict[str, set[tuple[str, ...]]] = {}  # sheet -> file names that it had before
        self._called: dict[tuple[str, ...], set[str]] = {}
        self._first: dict[str, set[str]] = {}
        self._once: dict[tuple[str, ...], set[str]] = {}

    def _tables(self, eid: str) -> list[tuple[dict[Any, set[str]], Any]]:
        names, before = self._names.get(eid, ()), self._before.get(eid, ())
        return [(self._called, w) for w in names] + [(self._first, w[0]) for w in names] + [(self._once, w) for w in before]

    def _asked_as(self, eid: str) -> set[tuple[Any, ...]]:
        return {("sheets", self._folders, w[0]) for w in (*self._names.get(eid, ()), *self._before.get(eid, ()))}

    def add(self, eid: str, rel: str, ent: Any) -> set[tuple[Any, ...]]:
        """Returns the names under which somebody may have asked for it."""
        if not rel.lower().startswith(self._folders) or Path(rel).suffix.lower() not in PROSE:
            return set()
        called = [Path(rel).stem]
        if ent.title and ent.title != Path(rel).name:
            called.append(ent.title)
        for heading in (ent.meta.get("headings") or [])[:1]:
            called.append(re.split(r"[:;,(|]|\s[-\u2013\u2014]\s", str(heading).lstrip("# "))[0])  # "Mara Vance (pilot)"
        self._paths[eid] = rel
        self._names[eid] = {w for w in map(words_of, called) if w}
        self._before[eid] = {w for w in (words_of(Path(old).stem) for old in ent.also) if w}
        for table, key in self._tables(eid):
            table.setdefault(key, set()).add(eid)
        return self._asked_as(eid)

    def drop(self, eid: str) -> set[tuple[Any, ...]]:
        if eid not in self._paths:
            return set()
        asked_as = self._asked_as(eid)
        for table, key in self._tables(eid):
            if key in table:
                table[key].discard(eid)
                if not table[key]:
                    del table[key]
        del self._paths[eid], self._names[eid], self._before[eid]
        return asked_as

    def __contains__(self, eid: str) -> bool:
        return eid in self._paths

    def _only(self, found: Iterable[str]) -> Optional[str]:
        found = list(found)
        if len(found) > 1:  # a sheet renamed outside Studio is still in the graph under its old name
            self._asking.disk = True
            found = [e for e in found if (self._root / self._paths[e]).is_file()]
        return found[0] if len(found) == 1 else None

    def find(self, name: str) -> Optional[str]:
        asked = words_of(name)
        if not asked:
            return None
        self._asking.keys.add(("sheets", self._folders, asked[0]))
        if asked in self._called:
            return self._only(self._called[asked])
        # "Mara Vance" may mean the sheet mara.md, but not if another sheet begins with Mara or this one is of Mara Stone
        one = self._only(self._first.get(asked[0], ()))
        if one and all(n[: len(asked)] == asked[: len(n)] for n in self._names[one] if n[0] == asked[0]):
            return one
        return self._only(self._once.get(asked, ()))


class LinkTables:
    """The files of a graph under all their names, and what each of them says. `work_out` does one file: (links, names that fit
    no file)."""

    def __init__(self, entities: Entities, root: Path, sheet_folders: Iterable[tuple[str, ...]], work_out: Callable[["LinkTables", Any], tuple[list, list]]) -> None:
        self._entities, self._work_out = entities, work_out
        self._asking = Asking()

        def table(name: str, only: bool = False) -> Table:
            return Table(name, self._asking, entities.place, only)

        self.path, self.path_low = table("path"), table("path_low")
        self.name_dir, self.stem_dir = table("name_dir"), table("stem_dir")
        self.one_name, self.one_stem, self.before = table("one_name", True), table("one_stem", True), table("before", True)
        self.sheets = {f: NamedSheets(root, f, self._asking) for f in sheet_folders}
        self.said: dict[str, list[tuple[str, str, str]]] = {}
        self.nobody: dict[str, list[tuple[str, str]]] = {}
        self.looked = 0  # how many files were worked out, for the tests
        self._keys: dict[str, list[tuple[Table, Any]]] = {}
        self._asked: dict[str, set[tuple[Any, ...]]] = {}
        self._askers: dict[tuple[Any, ...], set[str]] = {}
        self._stale: set[str] = set()
        self._on_disk: set[str] = set()  # files whose answer depends on the disk
        self.entries = SeenEntries(entities)
        entities.touched.update(dict.fromkeys(entities, False))

    def is_file(self, eid: str) -> bool:
        return eid in self._keys

    def _keys_of(self, ent: Any) -> list[tuple[Table, Any]]:
        rel = ent.uri[7:].lstrip("/")
        p = Path(rel)
        no_ext = p.with_suffix("").as_posix()
        parent = "" if p.parent.as_posix() in ("", ".") else p.parent.as_posix()
        keys = [(self.path, rel), (self.path, no_ext), (self.path_low, rel.lower()), (self.path_low, no_ext.lower())]
        if p.name == "__init__.py" and parent:
            keys += [(self.path, parent), (self.path_low, parent.lower())]
        for table, one, name in ((self.name_dir, self.one_name, p.name), (self.stem_dir, self.one_stem, p.stem)):
            keys += [(table, (parent, name)), (table, (parent.lower(), name.lower())), (one, name), (one, name.lower())]
        for old in map(Path, ent.also):
            keys += [(self.before, n.lower()) for n in (old.as_posix(), old.with_suffix("").as_posix(), old.name, old.stem)]
        return list(dict.fromkeys(keys))

    def refresh(self) -> None:
        """Takes in what was put in, changed or taken out since the last time."""
        touched = dict(self._entities.touched)
        self._entities.touched.clear()
        for eid, went in touched.items():
            ent = self._entities.get(eid)
            self.entries.put(eid, ent)
            old = self._keys.pop(eid, [])
            new = self._keys_of(ent) if ent is not None and ent.uri.startswith("file://") else []
            hit: set[tuple[Any, ...]] = set()
            for named in self.sheets.values():
                hit |= named.drop(eid)
            if went or old != new:
                for table, key in old:
                    table.drop(key, eid)
                    hit.add((table._name, key))
                hit.update(table.add(key, eid) for table, key in new)
            if new:
                self._keys[eid] = new
                rel = ent.uri[7:].lstrip("/")
                for named in self.sheets.values():
                    hit |= named.add(eid, rel, ent)
            self._stale.add(eid)
            for key in hit:
                self._stale |= self._askers.get(key, set())

    def look_again(self) -> set[str]:
        """Works out what may be different now. Returns the files that were looked at."""
        self.refresh()
        stale, self._stale = self._stale | self._on_disk, set()
        for eid in stale:
            for key in self._asked.pop(eid, ()):
                self._askers[key].discard(eid)
                if not self._askers[key]:
                    del self._askers[key]
            self._on_disk.discard(eid)
            self.said.pop(eid, None)
            self.nobody.pop(eid, None)
            if eid not in self._keys:
                continue
            self.looked += 1
            self._asking.keys, self._asking.disk = set(), False
            said, nobody = self._work_out(self, self._entities[eid])
            if said:
                self.said[eid] = said
            if nobody:
                self.nobody[eid] = nobody
            self._asked[eid] = self._asking.keys
            for key in self._asking.keys:
                self._askers.setdefault(key, set()).add(eid)
            if self._asking.disk:
                self._on_disk.add(eid)
        return stale


class SeenEntries:
    """Entities by their uri, and files by what renames.py knows them again by."""

    def __init__(self, entities: Entities) -> None:
        self._entities = entities
        self._of: dict[tuple[str, Any], set[str]] = {}
        self._keys: dict[str, list[tuple[str, Any]]] = {}

    def put(self, eid: str, ent: Any) -> None:
        new = []
        if ent is not None:
            seen = ent.seen or {}
            new = [("uri", ent.uri)] + ([("number", seen["entry"][1]), ("size", seen["size"]), ("mark", seen.get("mark"))] if seen else [])
            new += [("before", p) for p in ent.also]
        old = self._keys.pop(eid, [])
        if old != new:
            for key in old:
                self._of[key].discard(eid)
                if not self._of[key]:
                    del self._of[key]
            for key in new:
                self._of.setdefault(key, set()).add(eid)
        if new:
            self._keys[eid] = new

    def under(self, keys: Iterable[tuple[str, Any]]) -> list[Any]:
        """In the order in which they came."""
        found = {eid for key in keys for eid in self._of.get(key, ())}
        return [self._entities[eid] for eid in sorted(found, key=self._entities.place.__getitem__)]
