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

from kvlink.studio import second_try
from kvlink.studio.forget_words import clean_audit

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel

KEY, SERVER = "forget_left", "forget_left_on_server"


class ForgetLeft:
    def __init__(self, kernel: StudioKernel) -> None:
        self.kernel = kernel
        self.left: dict[str, dict[str, Any]] = {}  # brick -> title, names of the file, files of the brick, when, conversations, what (key -> words)
        self._said: dict[str, Optional[str]] = {}
        self._tell: set[str] = set()  # from before a restart: nobody has said it since
        if kernel.auto_persist:
            with contextlib.suppress(Exception):  # there is none, or it is damaged
                self._said = {key: kernel.time_machine.get_meta(key) for key in (KEY, SERVER)}
                self.left = {i: r for i, r in json.loads(self._said[KEY] or "{}").items() if _is_row(r)}
                for handle, (brick_id, title, told) in json.loads(self._said[SERVER] or "{}").items():  # `_finish_forgetting` goes on with them
                    kernel._not_forgotten[str(handle)], kernel._forgotten_titles[str(brick_id)] = str(brick_id), str(title)
                    kernel._told_not_forgotten |= {str(brick_id)} if told else set()
        if self.left:
            self._tell = set(self.left)
            self._take_out_again()
            self.again()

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
            for place in list(row["what"]):
                with contextlib.suppress(Exception):
                    if self._do(place, row):
                        del row["what"][place]
            if not row["what"]:
                self.left.pop(brick_id, None)
                self.kernel.emit("notice", {"text": f"What was left of {row['title']} is forgotten now too.", "brick_id": brick_id})
        self.write()

    def lines(self) -> list[str]:
        """For the person, after a restart. Before it the answer to the Forget has said it."""
        return [
            f"{row['title']} is not fully forgotten yet. Its text may still be in: {'; '.join(row['what'].values())}. Studio tries again with every question."
            for i, row in self.left.items() if i in self._tell
        ]

    def _do(self, place: str, row: Mapping[str, Any]) -> bool:
        k, names = self.kernel, set(row["names"])
        if place == "undo":
            return k.undo_kept.keep_all()
        if place == "shelf":
            return k.shelf.forget(names, before=row["at"])
        if place == "second":
            return not second_try.forget_texts(k, names)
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
            server = {h: [i, k._forgotten_titles.get(i, i), i in k._told_not_forgotten] for h, i in k._not_forgotten.items()}
        for key, what in ((KEY, self.left), (SERVER, server)):
            said = json.dumps(what, ensure_ascii=False) if what else None
            if said != self._said.get(key) and k.auto_persist:
                with contextlib.suppress(Exception):  # the disk is full; the next question tries again
                    k.time_machine.set_meta(key, said)
                    self._said[key] = said


def _is_row(row: Any) -> bool:
    return (
        isinstance(row, dict) and isinstance(row.get("title"), str) and type(row.get("at")) in (int, float)
        and all(isinstance(row.get(key), list) and all(isinstance(x, str) for x in row[key]) for key in ("names", "files", "threads"))
        and isinstance(row.get("what"), dict) and all(isinstance(words, str) for words in row["what"].values())
    )
