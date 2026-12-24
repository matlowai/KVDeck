"""A loaded file that is saved is compiled right away, so that it is ready before the question about it is typed.

The disk is always right and the store on the model server follows it. `OnSave` sleeps on file notifications for the
folders of loaded files. What to read, what a model may see and which text stands in front are the kernel's own rules,
the same as for a question (`StudioKernel.read_changed_files`, `compile_ahead`). Nothing is joined here: the finished
brick waits on the server, and the next question finds it. Without file notifications (macOS, Windows, folders of another
computer) nothing runs, and the question reads and compiles as before.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import select
import struct
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Collection, Iterable, Optional

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel


class Notices:
    """File notifications for a few folders: inotify, or fanotify when this account has no inotify handles left.

    The usual limit is 128 per account and code editors use many. `fd` is -1 when neither can be had.
    """

    # written, closed, moved out, moved in, created, deleted: both systems use the same numbers
    MASK = 0x2 | 0x8 | 0x40 | 0x80 | 0x100 | 0x200
    LOST, FOLDER = 0x4000, 0x40000000  # too many at once to list; this one is about a folder

    def __init__(self) -> None:
        self.fd, self._fan, self._wd = -1, False, {}
        if not sys.platform.startswith("linux"):
            return
        with contextlib.suppress(OSError, AttributeError):
            self._libc = ctypes.CDLL(None, use_errno=True)
            self.fd = self._libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
            if self.fd < 0:
                self.fd = self._libc.fanotify_init(0x1 | 0x2 | 0x400 | 0x800, os.O_RDONLY)  # no wait, name each file
                self._fan = self.fd >= 0

    def _mark(self, how: int, folder: str) -> int:
        return self._libc.fanotify_mark(self.fd, how | 0x8, ctypes.c_uint64(self.MASK | self.FOLDER | 0x08000000), -100, os.fsencode(folder))

    def add(self, folder: str) -> bool:
        if self.fd < 0:
            return False
        if self._fan:
            return self._mark(0x1, folder) == 0
        wd = self._libc.inotify_add_watch(self.fd, os.fsencode(folder), self.MASK)
        if wd >= 0:
            self._wd[folder] = wd
        return wd >= 0

    def drop(self, folder: str) -> None:
        if self._fan:
            self._mark(0x2, folder)
        elif folder in self._wd:
            self._libc.inotify_rm_watch(self.fd, self._wd.pop(folder))

    def read(self) -> list[tuple[int, str]]:
        """Everything that has arrived, as (what happened, file name). Never waits."""
        out: list[tuple[int, str]] = []
        with contextlib.suppress(BlockingIOError):
            while self.fd >= 0:
                data, at = os.read(self.fd, 65536), 0
                while at < len(data):
                    if self._fan:  # a 24-byte head, then a record: 12 bytes, a handle that tells its size, the name
                        size, _, _, head, what = struct.unpack_from("IBBHQ", data, at)
                        name = b""
                        if size > head + 20:
                            name = data[at + head + 20 + struct.unpack_from("I", data, at + head + 12)[0]:at + size]
                        at += size
                    else:
                        _, what, _, size = struct.unpack_from("iIII", data, at)
                        name = data[at + 16:at + 16 + size]
                        at += 16 + size
                    out.append((what, os.fsdecode(name.split(b"\0")[0])))
        return out

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


class NotNow(Exception):
    """No compile ahead of the question at this moment. Never shown to anybody."""


class OnSave:
    """Watches the folders of the loaded files of one kernel and has saved files compiled, one at a time."""

    REST_S = 0.3  # editors write in steps, and a formatter often saves a second time. A compile takes about three times as long
    GROWS = 4     # after every compile that no question has used, the same file rests so many times longer
    MOST_BESIDE = 3  # requests running on the server: beside eight people a compile took 6 seconds instead of one

    def __init__(self, kernel: StudioKernel) -> None:
        self._k = kernel
        self._lock = threading.Lock()
        self._bell: Optional[int] = None
        self._thread: Optional[threading.Thread] = None
        self._files: frozenset[str] = frozenset()
        self._unasked: dict[str, int] = {}  # file -> compiles since the last question
        self._ready: dict[str, str] = {}    # brick -> its handle on the server that no question has used yet
        self.waits = False  # something is still to be done, and whoever was in the way should ring
        self.counts = {"compiled": 0, "used": 0, "wasted": 0}

    # ---------------------------------------------------------------- called by the kernel

    def follow(self, files: Collection[str]) -> None:
        """These files are loaded now. Watch their folders; without any, stop."""
        files = frozenset(files)
        with self._lock:
            same, self._files = files == self._files, files
            if files and self._bell is None:
                if same:
                    return  # no notifications here: asked once for these files is enough
                notices = Notices()
                if notices.fd < 0:
                    return
                hear, self._bell = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
                self._thread = threading.Thread(target=self._run, args=(hear, notices), name="kvdeck-on-save", daemon=True)
                self._thread.start()
            elif not files:
                self._stop()
            elif not same:
                self._ring()

    def ring(self) -> None:
        """Whatever was in the way may be over."""
        if self.waits:
            with self._lock:
                self._ring()

    def close(self) -> None:
        with self._lock:
            self._files = frozenset()
            thread = self._thread
            self._stop()
        if thread and thread is not threading.current_thread():
            thread.join(2.0)  # it may be waiting for the server; what comes back then is let go

    def _ring(self) -> None:
        if self._bell is not None:
            with contextlib.suppress(OSError):  # full: it is rung already
                os.write(self._bell, b"!")

    def _stop(self) -> None:
        if self._bell is not None:
            os.close(self._bell)  # the thread sees the pipe end
            self._bell = self._thread = None

    # ---------------------------------------------------------------- the count

    def compiled(self, brick_id: str, handle: str, files: Iterable[str]) -> Optional[str]:
        """Note a finished brick. Returns the one it replaces, which nobody has asked about."""
        with self._lock:
            old = self._ready.get(brick_id)
            self._ready[brick_id] = handle
            self.counts["compiled"] += 1
            self.counts["wasted"] += old is not None
            for f in files:
                self._unasked[f] = self._unasked.get(f, 0) + 1
        return old

    def nobody_needs_it(self) -> None:
        """A brick was finished, and its file has another text by now or has left."""
        with self._lock:
            self.counts["compiled"] += 1
            self.counts["wasted"] += 1

    def asked(self, handles: Collection[str]) -> None:
        """A question goes out with these bricks."""
        with self._lock:
            used = sum(h in handles for h in self._ready.values())
            self.counts["used"] += used
            self.counts["wasted"] += len(self._ready) - used
            self._ready.clear()
            self._unasked.clear()

    # ---------------------------------------------------------------- the thread

    def _run(self, hear: int, notices: Notices) -> None:
        watched: dict[str, tuple[int, int]] = {}  # folder -> which folder that was
        due: dict[str, float] = {}  # file -> when it has rested
        late: set[str] = set()  # rested, but something was in the way
        owed = False  # texts were read, and not all of them are compiled
        try:
            while True:
                with self._lock:
                    names: dict[str, list[str]] = {}
                    folders: dict[str, list[str]] = {}
                    for f in self._files:
                        folder, name = os.path.split(os.path.join(self._k.workspace_root, f))
                        names.setdefault(name, []).append(f)
                        folders.setdefault(folder, []).append(f)
                changed = self._follow(notices, watched, folders)
                now = time.monotonic()
                until = max(0.0, min(due.values()) - now) if due else None
                if not changed and until != 0.0:
                    heard = select.select([hear, notices.fd], [], [], until)[0]
                    if hear in heard:
                        if not os.read(hear, 4096):
                            return
                        self.waits = False
                for what, name in notices.read():
                    if what & notices.LOST:
                        changed += [f for fs in folders.values() for f in fs]
                    changed += names.get(name, ())
                now = time.monotonic()
                with self._lock:
                    due.update((f, now + self.REST_S * self.GROWS ** self._unasked.get(f, 0)) for f in changed)
                    due = {f: at for f, at in due.items() if f in self._files}
                    late = late & self._files - set(changed)
                rested = {f for f, at in due.items() if at <= now}
                if not rested and (self.waits or not (late or owed)):
                    continue
                late |= rested
                due = {f: at for f, at in due.items() if f not in rested}
                self.waits = True  # first, so that whoever is in the way and ends just now rings
                try:
                    if self._k.in_the_way():
                        continue
                    if late:
                        was = self._k.bus_revision
                        late -= set(self._k.read_saved_files(sorted(late)))
                        owed |= self._k.bus_revision != was  # else it was saved as it was, or in Studio, which compiles at once
                    if owed:
                        self._k.compile_ahead()
                    owed, self.waits = False, bool(late)
                except NotNow:
                    pass  # until somebody rings or the next file is saved; else the question does it
                except Exception:  # the server is away, or an odd file: the question will tell
                    owed = self.waits = False
                    late.clear()
        except (OSError, ValueError):
            return
        finally:
            self.waits = False
            notices.close()
            os.close(hear)

    @staticmethod
    def _follow(notices: Notices, watched: dict[str, tuple[int, int]], folders: dict[str, list[str]]) -> list[str]:
        """Bring the watches up to date. Returns the files that may have changed just before their folder was watched."""
        fresh: list[str] = []
        for folder, files in folders.items():
            try:
                st = os.stat(folder)
            except OSError:
                watched.pop(folder, None)
                continue
            if watched.get(folder) != (st.st_dev, st.st_ino) and notices.add(folder):
                watched[folder] = (st.st_dev, st.st_ino)
                fresh += files
        for folder in set(watched) - set(folders):
            del watched[folder]
            notices.drop(folder)
        return fresh
