"""How much RAM KVDeck leaves free on this computer.

The floor is 16 % of the total memory and at most 14 GiB. When the total cannot be read, it is 14 GiB.
"""
from __future__ import annotations

from typing import Optional

MEMINFO_PATH = "/proc/meminfo"  # read at every call, so a test can put a pretended file here
RAM_FLOOR_CAP_GIB = 14.0
RAM_FLOOR_SHARE = 0.16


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


def ram_yellow_gib(floor_gib: float) -> float:
    """The watchdog warns below this: 18 GiB where the floor is 14."""
    return floor_gib * 18.0 / 14.0


def ram_red_gib(floor_gib: float) -> float:
    """The watchdog calls it critical below this: 14.5 GiB where the floor is 14."""
    return floor_gib * 14.5 / 14.0
