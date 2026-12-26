"""A loaded file that is saved while `kvdeck chat` waits for the next line is read and compiled then, not only with the next question.

The watching, the rests and the counting are Studio's (`OnSave`), and so is the setting `compile_on_save`. This is the small
part of a kernel that `OnSave` asks for. What is read is what the next question would read (`DiskLook`), and with the
setting on "all" the quiet repair goes on with the files behind it (`QuietRepair`). One file at a time: a line that is typed
meanwhile waits for that one at most.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Collection

from kvlink.studio.on_save import OnSave

if TYPE_CHECKING:
    from .runtime import KVOSRuntime


class SavedFiles:
    def __init__(self, runtime: "KVOSRuntime") -> None:
        self._rt = runtime
        self.workspace_root = runtime.workspace_root
        self.bus_revision = 0  # goes up when a file was taken over
        self.on_save = OnSave(self)

    def follow(self) -> None:
        """The person has the word again. What is loaded now is watched from here on, and something may have been in the way."""
        rt = self._rt
        how = rt._workspace_config.on_disk("compile_on_save") if rt._mounted else "off"  # Studio can change it meanwhile
        on = how != "off" and rt.capability().native_kv_bricks
        # a part of a file is left to the question: its place in the new text has to be looked for
        parts = {lid.partition("::")[0] for lid in rt._mounted if "::" in lid} if on else set()
        self.on_save.follow({lid for lid in rt._mounted if lid not in parts and "::" not in lid} if on else (), how == "all")
        self.on_save.ring()

    # What `OnSave` asks of a kernel

    def in_the_way(self) -> bool:
        return self._rt.repairs.busy

    def read_saved_files(self, names: Collection[str]) -> list[str]:
        done = []
        for name in names:
            with self._rt.repairs.free_moment():
                if self._rt.disk.take_saved(name):
                    self.bus_revision += 1
                    self.on_save.compiled(name, self._rt._handles.get(name, ""), [name])
            done.append(name)
        return done

    def look_after_git(self) -> None:
        while True:
            with self._rt.repairs.free_moment():
                if not self._rt.disk.take_moved():
                    return
                self.bus_revision += 1

    def compile_ahead(self) -> None:
        """`read_saved_files` has done it."""

    def join_ahead(self) -> None:
        self._rt.repairs.begin()
