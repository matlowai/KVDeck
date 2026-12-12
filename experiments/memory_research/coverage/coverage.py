"""Serialized offline reader decisions over trusted revision manifests."""
import json
import os
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import NamedTuple

_path = Path(__file__).resolve().parents[1] / "transport" / "transport.py"
_spec = spec_from_file_location("transport", _path)
transport = module_from_spec(_spec)
_spec.loader.exec_module(transport)
count = transport.capture.count


def require(ok):
    if not ok:
        raise ValueError("invalid reader evidence")


def label(value):
    require(isinstance(value, str) and value.strip())
    return value


def changed(base, current):
    """This replay supports additions and edits only."""
    require(base.keys() <= current.keys())
    return {p for p, revision in current.items() if label(revision) != base.get(p)}


class Ref(NamedTuple):
    owner: str
    generation: int
    path: str
    revision: str


class Decision(NamedTuple):
    ref: Ref
    source: str
    promotion: int


class Resolver:
    """One fixed owner snapshot. Only deferred residency changes during reads."""

    def __init__(self, owner, generation, current, dirty=()):
        self._scope = label(owner), count(generation)
        self._current = {label(k): label(v) for k, v in current.items()}
        self._dirty = frozenset(dirty)
        require(self._dirty <= self._current.keys())
        self._packs = {}
        self._pending = {}

    def _check(self, ref):
        require(isinstance(ref, Ref))
        require((label(ref.owner), count(ref.generation)) == self._scope)
        require(self._current.get(label(ref.path)) == label(ref.revision))

    def register(self, members, deferred_cost=None):
        """Validate an entire pack before installing any of its members."""
        pack = tuple(members)
        require(pack)
        for ref in pack:
            self._check(ref)
            require(ref.path not in self._dirty and ref.path not in self._packs)
        require(len({ref.path for ref in pack}) == len(pack))
        if deferred_cost is not None:
            require(count(deferred_cost) > 0)
            self._pending[pack] = deferred_cost
        for ref in pack:
            self._packs[ref.path] = pack

    def resolve(self, request, fallback=None):
        self._check(request)
        if request.path in self._dirty:
            return Decision(request, "overlay", 0)
        pack = self._packs.get(request.path)
        if pack is None:
            self._check(fallback)
            require(fallback == request)
            return Decision(fallback, "fallback", 0)
        cost = self._pending.pop(pack, 0)
        return Decision(request, "promotion" if cost else "registered", cost)


def rejected(call, *args):
    try:
        call(*args)
    except ValueError:
        return
    raise ValueError("negative control accepted")


def replay(data):
    lane = data["kvdeck"]
    rows = [r for r in lane["requests"] if r["kind"] == "extract"]
    initial = [r["revisions"] for r in rows if r["phase"] == "prepare"]
    published = [r for r in rows if r["phase"] == "publication"]
    require(len(rows) == 16 and len(initial) == len(published) == 8)
    base = {p: v for pack in initial for p, v in pack.items()}
    require(len(base) == sum(map(len, initial)) == 20)
    current = base.copy()
    writes = reads = 0
    order = []
    for event in lane["tools"]:
        path = event["path"]
        if path is None:
            continue
        require(event["ok"] is True)
        if event["tool"] == "read_file":
            if path not in current:
                require(path.startswith("tests/"))
                base[path] = current[path] = label(event["before"])
                order.append(path)
            reads += 1
        require(current.get(path) == event["before"])
        if event["tool"] != "read_file":
            require(event["tool"] in ("write_file", "edit_file"))
            current[path] = label(event["after"])
            writes += 1
    dirty = changed(base, current)
    require(not changed(current, current.copy()))
    require((writes, reads, len(dirty)) == (32, 15, 6))
    scope = ("fixture", 1)
    refs = {p: Ref(*scope, p, rev) for p, rev in current.items()}
    overlay = Resolver(*scope, current, dirty)
    for p in dirty:
        require(overlay.resolve(refs[p]).source == "overlay")
        if p in base:
            rejected(overlay.resolve, Ref(*scope, p, base[p]), refs[p])

    # Shared paths identify replaced packs in this fixed history.
    replaced = {p for row in published for p in row["revisions"]}
    retained = [pack for pack in initial if pack and replaced.isdisjoint(pack)]
    lost = current.keys() - replaced - {p for pack in retained for p in pack}
    require(lost == {"src/mathx.js", "src/mesher.js"} ==
            set(data["absent_from_latest_blocks"]))
    require(dirty <= replaced)
    reader = data["synthetic_reader"]
    require(len(order) == 5 and order * 2 == reader["test_order_twice"])
    neighbor = data["controls"]["neighbor"]
    require(neighbor == "src/harbor.js" and neighbor not in dirty)
    require(any(lost <= pack.keys() and neighbor in pack for pack in initial))
    require(any(neighbor in r["revisions"] for r in published))

    for defer in (False, True):
        resolver = Resolver(*scope, current)
        immediate = pending = 0
        for pack in retained:
            resolver.register(refs[p] for p in pack)
        for row in published:
            pack = row["revisions"]
            cost = count(row["logical"])
            require(row["primer"] == 2048 and row["sentinel"] == 1
                    and cost == count(row["body"]) + 2049)
            delay = defer and dirty.isdisjoint(pack)
            resolver.register((Ref(*scope, p, v) for p, v in pack.items()),
                              cost if delay else None)
            if delay:
                pending += cost
            else:
                immediate += cost
        require(immediate + pending == 56392)
        require(pending == (18435 if defer else 0))
        for p in lost:
            ref = refs[p]
            rejected(resolver.resolve, ref)
            rejected(resolver.resolve, ref, ref._replace(revision="obsolete"))
            require(resolver.resolve(ref, ref).source == "fallback")
        for p in current.keys() - lost - set(order):
            require(resolver.resolve(refs[p]).source == "registered")
        world = refs["src/world.js"]
        rejected(resolver.resolve, world._replace(revision=base[world.path]), world)
        rejected(resolver.resolve, world._replace(owner="foreign"))
        rejected(resolver.resolve, world._replace(generation=0))
        charges = [resolver.resolve(refs[p]).promotion for p in order * 2]
        policy = "dirty_then_promote" if defer else "touched"
        require(charges == reader["policies"][policy]["charges"])
        require(sum(charges) == pending and charges[5:] == [0] * 5)
        require(charges == ([7169, 0, 5505, 5761, 0] + [0]*5 if defer else [0]*10))
        # Re-submit identical revisions after promotion.
        require(all(resolver.resolve(refs[p]).source == "registered"
                    for p in current.keys() - lost))
    return dict(writes=writes, reads=reads, dirty=len(dirty), paths=len(current),
                fallback_required=len(lost), deferred_logical=pending,
                promotion_charges=charges, historical_generation=None)


if __name__ == "__main__":
    ledger = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
    print(json.dumps(replay(json.loads(ledger.read_text(), object_pairs_hook=transport._unique))))
