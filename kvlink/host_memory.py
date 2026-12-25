"""How much RAM KVDeck leaves free on this computer.

The floor is 16 % of the total memory and at most 14 GiB. When the total cannot be read, it is 14 GiB.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

MEMINFO_PATH = "/proc/meminfo"  # read at every call, so a test can put a pretended file here
RAM_FLOOR_CAP_GIB = 14.0
RAM_FLOOR_SHARE = 0.16
LIMIT_SPARE = 2 << 30  # bytes that a program with a memory limit of its own keeps for its work
PROC, CGROUPS = Path("/proc"), Path("/sys/fs/cgroup")


def total_ram_gib(meminfo_path: Optional[str] = None, line_start: str = "MemTotal:") -> Optional[float]:
    try:
        with open(meminfo_path or MEMINFO_PATH, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith(line_start):
                    gib = float(line.split()[1]) / (1024.0 * 1024.0)
                    return gib if gib > 0 else None
    except (OSError, ValueError, IndexError):
        return None
    return None


def ram_floor_gib(meminfo_path: Optional[str] = None) -> float:
    total = total_ram_gib(meminfo_path)
    if total is None:
        return RAM_FLOOR_CAP_GIB
    return round(min(RAM_FLOOR_CAP_GIB, RAM_FLOOR_SHARE * total), 1)


def room_above_floor(need_bytes: int) -> bool:
    """Whether so much more can be used here and the floor stays free. Not if the free memory cannot be read."""
    free = total_ram_gib(line_start="MemAvailable:")
    return free is not None and free - need_bytes / 2**30 >= ram_floor_gib()


def _number(path: Path) -> Optional[int]:
    try:
        return int(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # not there, or "max"
        return None


def limit_room(pid: int) -> Optional[int]:
    """Bytes that this program may still take before a limit set for it (Linux, cgroup v2). None: no limit, or it cannot be read.

    Also under the soft limit: beyond it the system slows the program down so much that it seems to hang.
    """
    try:
        lines = (PROC / str(pid) / "cgroup").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    own = next((ln[3:].strip().lstrip("/") for ln in lines if ln.startswith("0::")), None)
    if own is None or ".." in own.split("/"):
        return None
    room = None
    place = CGROUPS / own
    while True:
        limits = [n for name in ("memory.max", "memory.high") if (n := _number(place / name)) is not None]
        if limits and (used := _number(place / "memory.current")) is not None:
            try:
                stat = dict(ln.split() for ln in (place / "memory.stat").read_text(encoding="utf-8").splitlines())
            except (OSError, ValueError):
                stat = {}
            left = max(0, min(limits) - used + int(stat.get("inactive_file") or 0))  # read files are given back at once
            room = left if room is None else min(room, left)
        if place == CGROUPS:
            return room
        place = place.parent


def pid_at_port(port: int) -> Optional[int]:
    """The program of this user that listens at this port here (Linux). None: nobody, or somebody else's."""
    sockets = set()
    for name in ("tcp", "tcp6"):
        try:
            rows = (PROC / "net" / name).read_text(encoding="utf-8").splitlines()[1:]
        except OSError:
            continue
        for row in map(str.split, rows):
            if len(row) > 9 and row[3] == "0A" and int(row[1].rpartition(":")[2], 16) == port:
                sockets.add(f"socket:[{row[9]}]")
    if not sockets:
        return None
    for program in PROC.iterdir():
        if program.name.isdigit():
            try:
                if any(os.readlink(f) in sockets for f in (program / "fd").iterdir()):
                    return int(program.name)
            except OSError:  # another user's, or it has just ended
                continue
    return None


def ram_yellow_gib(floor_gib: float) -> float:
    """The watchdog warns below this: 18 GiB where the floor is 14."""
    return floor_gib * 18.0 / 14.0


def ram_red_gib(floor_gib: float) -> float:
    """The watchdog calls it critical below this: 14.5 GiB where the floor is 14."""
    return floor_gib * 14.5 / 14.0
