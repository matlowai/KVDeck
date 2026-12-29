"""What the model server says of each stored file that it has moved, or could not move, between card, host memory and SSD.

Our Flare says it since December 27, 2026, also beside an error. An older one, and every other server, does not. Then there is
nothing to read here, and whoever asked goes on as before.
"""
from __future__ import annotations

from typing import Any, Collection, Mapping, NamedTuple, Optional, Sequence

TIERS = ("vram", "ram", "nvme")
ANEW = None  # in place of a tier: the server does not have it any more, or not in a form that it can use. It has to be stored again


class Moved(NamedTuple):
    where: dict[str, Optional[str]]  # handle -> where the file lies now, or `ANEW`
    refused: set[str]  # these can go later: there was no room, or the SSD has had enough for today

    def named(self, handles: Collection[str]) -> dict[str, Optional[str]]:
        return {h: tier for h, tier in self.where.items() if h in handles}


def read(path: str, answer: Any) -> Optional[Moved]:
    """What an answer of `path` says, with status 200 or not. None: this server does not say it.

    An older Flare has `results` for an offload too, and calls files moved that it has deleted again. So what counts there is
    `displaced`. A file that could not be moved away is as good on the card as before; one that could not be brought back is not usable.
    """
    if not isinstance(answer, dict) or not isinstance(answer.get("results" if path.endswith("/reload") else "displaced"), list):
        return None
    where: dict[str, Optional[str]] = {}
    refused: set[str] = set()
    for row in answer.get("results") or ():
        if not isinstance(row, Mapping) or not isinstance(h := row.get("brick_id"), str):
            continue
        tier, status = row.get("tier"), row.get("status")
        if status == "unknown" or status == "error" and (path.endswith("/reload") or row.get("reason") == "unknown brick_id"):
            tier = ANEW
        elif tier not in TIERS:
            continue
        where[h] = tier
        (refused.add if status == "refused" else refused.discard)(h)
    for row in answer.get("displaced") or ():
        if isinstance(row, Mapping) and isinstance(h := row.get("brick_id"), str):
            where[h] = ANEW if row.get("deleted") else "nvme"
    if isinstance(answer.get("displaced"), list):  # names of other projects and of hidden files can be among them, and agents read answers
        answer["displaced"] = len(answer["displaced"])
    return Moved(where, refused)


def stayed_text(files: int, refused: int, target: str) -> str:
    """For the person who has asked to move files away: so many of them are where they were, `refused` of them for want of room."""
    if refused < files:
        why = "The model server could not do it"
    elif target == "nvme":
        why = "The model server has written as much to the SSD today as it may"
    else:
        why = "There is no room for more in the computer's memory"
    return f"{f'{files} files were' if files > 1 else '1 file was'} not moved. {why}. {'They stay' if files > 1 else 'It stays'} on the card, as before."


def elsewhere_text(files: int, tier: str) -> str:
    """The same for files that somebody had moved to the other place before. The server moves a file only from the card."""
    there, target = ("in the computer's memory", "the SSD") if tier == "ram" else ("on the SSD", "the computer's memory")
    return f"{f'{files} files are' if files > 1 else '1 file is'} {there} and {'stay' if files > 1 else 'stays'} there. The model server moves a file to {target} only from the card."


def still_to_try(refused: Sequence[str], left: Sequence[Sequence[str]], there: Mapping[str, Mapping[str, Any]]) -> list[list[str]]:
    """What to ask for next when the server has moved nothing of `refused` and has not said why. `left`: the batches behind it, `there`: its list.

    Of several files perhaps single ones have room, and then the other batches come. If a single one has none, only smaller ones are worth a try;
    if nobody knows how large it is, nothing is: a server that refuses everything would be asked for each file."""
    if len(refused) > 1:
        return [*([h] for h in refused), *map(list, left)]

    def size(h: str) -> int:
        return int((there.get(h) or {}).get("vram_bytes") or 0)

    most = size(refused[0]) if refused else 0
    return [part for one in left if (part := [h for h in one if 0 < size(h) < most])]


def not_back_text(anew: int, refused: int) -> str:
    """The same for files that should have come back to the card."""
    said = []
    if anew:
        said.append(f"{f'{anew} files' if anew > 1 else '1 file'} could not be brought back to the card. The model server reads {'them' if anew > 1 else 'it'} again when you load {'them' if anew > 1 else 'it'}.")
    if refused:
        said.append(f"There is no room on the card now for {f'{refused} files' if refused > 1 else '1 file'}. {'They stay where they are' if refused > 1 else 'It stays where it is'}.")
    return " ".join(said)
