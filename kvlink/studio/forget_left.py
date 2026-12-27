"""What a Forget could not do yet: a disk was full, a file locked, a second try still running, the model server did not answer. It is
tried again with every question, also after a restart, until it is done.

Written down are the names of the file, the places that are left, the names of bricks on the server and hashes of notes, never a text. So one thing is weaker in the second attempt: a
command in the record of what was allowed that holds old lines of the file, but not its name, is found only if the file still has them.
"""
from __future__ import annotations

import contextlib
import copy
import json
import time
from typing import TYPE_CHECKING, Any, Collection, Mapping, Optional

from kvlink.shown_name import shown_name
from kvlink.studio import second_try
from kvlink.studio.forget_words import clean_audit
from kvlink.studio.named_sets import alone
from kvlink.studio.servers import place

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel

KEY, SERVER = "forget_left", "forget_left_by_server"
UNNAMED = "forget_left_on_server"  # as older versions wrote it, without saying which server
NOWHERE = "?"
GIVE_UP = "Do not try again"


def server_of(kernel: StudioKernel) -> Optional[str]:
    """The model server that keeps what this kernel stores. None: the model in use keeps nothing, so it cannot say that something is gone."""
    if not kernel._adapter_holds_kv():
        return None
    address = str(getattr(kernel.adapter, "base_url", "") or "")
    return place(address) if address else NOWHERE


class ForgetLeft:
    def __init__(self, kernel: StudioKernel) -> None:
        self.kernel = kernel
        self.left: dict[str, dict[str, Any]] = {}  # brick -> title, names of the file, files of the brick, when, conversations, what (key -> words)
        self._said: dict[str, dict[str, Any]] = {KEY: {}, SERVER: {}}  # what of ours is on the disk. Another KVDeck of this project writes there too
        self.away: dict[str, dict[str, str]] = {}  # other servers -> what is still to be deleted there: handle -> brick
        self._server: Optional[str] = None  # to which `kernel._not_forgotten` belongs
        self._tell: set[str] = set()  # from before a restart: nobody has said it since
        if kernel.auto_persist:
            with contextlib.suppress(Exception):  # there is none, or it is damaged
                self._said[KEY] = json.loads(kernel.time_machine.get_meta(KEY) or "{}")
                self.left = {i: r for i, r in self._said[KEY].items() if _is_row(r)}
            with contextlib.suppress(Exception):
                self._said[SERVER] = json.loads(kernel.time_machine.get_meta(SERVER) or "{}")
                older = json.loads(kernel.time_machine.get_meta(UNNAMED) or "{}")
                for name, (brick_id, title, told) in {**{f"{NOWHERE} {h}": row for h, row in older.items()}, **self._said[SERVER]}.items():  # `_finish_forgetting` goes on with them
                    server, _, handle = name.partition(" ")
                    self.away.setdefault(server, {})[handle], kernel._forgotten_titles[str(brick_id)] = str(brick_id), str(title)
                    kernel._told_not_forgotten |= {str(brick_id)} if told else set()
                self.here()
                self.write()
                if older:
                    kernel.time_machine.set_meta(UNNAMED, None)
        if self.left:
            self._tell = set(self.left)
            self._take_out_again()
            self.again()

    def here(self) -> None:
        """What is to be deleted belongs to the server that has it, and only that one is asked. Another one may have a piece of the same name.
        Of what an older version has written nobody knows the server: the first one that stores something is taken for it."""
        k = self.kernel
        if (now := server_of(k)) == self._server and not (now and NOWHERE in self.away):
            return
        with k._lock:
            if k._not_forgotten:
                self.away.setdefault(self._server or NOWHERE, {}).update(k._not_forgotten)
            self._server = now
            k._not_forgotten = {} if now is None else {**self.away.pop(NOWHERE, {}), **self.away.pop(now, {})}

    def away_from(self, brick_id: str) -> list[str]:
        """Other servers that still have this one."""
        return sorted("not known which" if server == NOWHERE else server for server, there in self.away.items() if brick_id in there.values())

    def note(self, brick_id: str, title: str, names: Collection[str], files: Collection[str], threads: Collection[str], what: Mapping[str, str],
             at: Optional[float] = None, notes: Optional[dict[str, Any]] = None) -> None:
        """`notes`: the line about the notes that go with it, if it could not be written. `what`: of the places in `_do` those that are left. Empty: nothing is, also of an earlier Forget."""
        self.left.pop(brick_id, None)
        if what:
            self.left[brick_id] = {
                "title": title, "names": sorted(names), "files": sorted(files), "at": at or time.time(), "threads": sorted(threads), "what": dict(what),
                **({"notes": notes} if notes else {}),
            }
        self.write()

    def again(self) -> None:
        for brick_id, row in list(self.left.items()):
            before = row["at"] if brick_id.startswith("elsewhere:") else None
            for place in list(row["what"]):
                with contextlib.suppress(Exception):
                    if self._do(place, row, before):
                        del row["what"][place]
            if not row["what"]:
                self.left.pop(brick_id, None)
                self.kernel.emit("notice", {"text": f"What was left of {row['title']} is forgotten now too.", "brick_id": brick_id})
        self.write()

    def notices(self) -> list[dict[str, Any]]:
        """For the person: what another server has. One click ends it, for a server that does not come back."""
        k = self.kernel
        with k._lock:
            away = {server: sorted({k._forgotten_titles.get(i, i) for i in there.values()}) for server, there in self.away.items()}
        return [
            {"text": f"The text of {', '.join(map(shown_name, titles))} may still be on {'a model server' if server == NOWHERE else f'the model server at {server}'}, which KVDeck does not use now. "
                     f"It is deleted there when KVDeck uses that server again. If you do not use it any more: “{GIVE_UP}”.",
             "button": GIVE_UP, "call": "/api/studio/kv/forget/give_up", "body": {"server": server}}
            for server, titles in sorted(away.items())
        ]

    def give_up(self, server: str) -> bool:
        """The person says that this server does not count any more: nothing is deleted there, and nothing said about it."""
        with self.kernel._lock:
            there = self.away.pop(server, None)
        self.write()
        return there is not None

    def lines(self) -> list[str]:
        """For the person, after a restart: what the disk still has. Before it the answer to the Forget has said that."""
        return [
            f"{row['title']} is not fully forgotten yet. Its text may still be in: {'; '.join(row['what'].values())}. Studio tries again with every question."
            for i, row in self.left.items() if i in self._tell
        ]

    def _do(self, place: str, row: Mapping[str, Any], before: Optional[float]) -> bool:
        k, names = self.kernel, set(row["names"])
        if place == "undo":
            return k.undo_kept.keep_all()
        if place == "shelf":
            return k.shelf.forget(names, before=row["at"])
        if place == "second":
            return not second_try.forget_texts(k, names, before)
        if place == "audit":
            now = [d for f in names if (d := second_try._on_disk(k, f))]
            return clean_audit(k.guardrails.audit_path, str(k.workspace_root), names, now, before=row["at"])
        if place == "threads":
            for tid in row["threads"]:
                if tid in k.threads:
                    k.time_machine.save_thread(copy.deepcopy(k.threads[tid]))
            return True
        if place == "vault":
            return k._save_persisted_vault()
        if place == "talks":
            return not k.forgotten_since.write(row["names"], row["at"], row.get("notes"))
        if place == "record":
            return k.record.forget_files(row["files"])
        return k._fronts.tidy()  # "fronts"

    def _take_out_again(self) -> None:
        """What was read in from the disk at the start still has it, where the disk could not be written then."""
        k = self.kernel
        for brick_id, row in self.left.items():
            with contextlib.suppress(Exception), k._lock:
                if "undo" in row["what"]:
                    k.undo_kept.forget(row["names"], before=row["at"])
                if "vault" in row["what"]:
                    k.vault_bricks.pop(brick_id, None)
                if "fronts" in row["what"]:
                    k._fronts.forget(brick_id, row["files"])
                if "threads" in row["what"]:
                    refs = {brick_id, *row["files"]}
                    for thr in k.threads.values():
                        thr["mounted_brick_ids"] = [i for i in thr.get("mounted_brick_ids") or [] if i not in refs]
                        thr["hot_brick_id"] = None if thr.get("hot_brick_id") in refs else thr.get("hot_brick_id")

    def write(self) -> None:
        k = self.kernel
        with k._lock:
            servers = [(self._server or NOWHERE, k._not_forgotten), *self.away.items()]
            owed = {f"{server} {h}": [i, k._forgotten_titles.get(i, i), i in k._told_not_forgotten] for server, there in servers for h, i in there.items()}
            left = copy.deepcopy(self.left)
        for key, what in ((KEY, left), (SERVER, owed)):
            if what != self._said[key] and k.auto_persist:
                with contextlib.suppress(Exception), alone(k.state_dir / f"forget_left_{k.state_name}.json"):  # the disk is full; the next question tries again
                    others = {i: row for i, row in json.loads(k.time_machine.get_meta(key) or "{}").items() if i not in self._said[key]}
                    k.time_machine.set_meta(key, json.dumps({**others, **what}, ensure_ascii=False) if others or what else None)
                    self._said[key] = what


def _is_row(row: Any) -> bool:
    return (
        isinstance(row, dict) and isinstance(row.get("title"), str) and type(row.get("at")) in (int, float)
        and all(isinstance(row.get(key), list) and all(isinstance(x, str) for x in row[key]) for key in ("names", "files", "threads"))
        and isinstance(row.get("what"), dict) and all(isinstance(words, str) for words in row["what"].values())
    )
