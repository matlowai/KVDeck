"""Look at it again: on request the model reads an answer, or a written text, once more and hands in a second version.

What was measured, and all of it: 48 drafts for 16 creative tasks, one local model (Qwen4-35B), blind readings by Claude. The second
version was preferred with a share of 0.73 (0.5 would be a draw). Code, facts and other models were not tried, and no person has
judged. So the first version always stays, and nothing happens unless somebody asks for it.

The two calls and their words are those of that test, without the order that belonged to its tasks only.
"""
from __future__ import annotations

import re
from typing import Any, Collection, Iterator, Mapping, Optional

from kvlink.studio import cut_answers, old_answers, stopping

LOOK = (
    "Below are a task and a finished draft for it. Read the draft again against the task. Note in a few lines what is "
    "really weak in it, at most three things, each with its place in the draft. If nothing is, say so."
)
HAND_IN = (
    "Below are a task, a finished draft for it and your notes on what is weak in the draft. Hand in the better "
    "version. Change only what is weak and leave the rest as it stands; if nothing is weak, hand in the draft as "
    "it is. What the task asks for, with every wish and twist in it, goes before everything else. Hand in the "
    "whole work and nothing beside it: it does not say or show that there was a draft or notes, or what you "
    "changed in the draft. What the task itself wants explained stays in."
)
NO_TASK = "Write this text. Nothing else is written down about it, so take what it is after from the text itself."
# An opening line that only announces the new version. It was cut before the texts were compared, so it is cut here too.
_LEAD = re.compile(
    r"\A\s*\W*(here('s| is| are)\b[^\n]*(:|version|draft)\W*|(the )?(revised|improved|better|reworked|updated|"
    r"final|new)( and \w+)? (version|draft|answer)\W*)\n", re.I,
)


def _work(task: str, draft: str) -> str:
    return f"Task: {task}\n\nDraft:\n{draft}"


def _all_usage(receipts: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Who gave the second version, as `answered_by` of an answer: the numbers of both calls together."""
    last = receipts[-1]
    if not (by := last.get("answered_by")):
        return {"model_id": last.get("model_id")}
    counted = [r["answered_by"]["usage"] for r in receipts if r["answered_by"].get("usage")]
    return {"answered_by": {**by, **({"usage": {k: sum(u[k] for u in counted) for k in counted[0]}} if counted else {})}}


def look_again(
    kernel: Any, *, thread_id: str, turn_id: str = "", task: str = "", draft: str = "", behind: Collection[str] = (), answerer: Any = None, **asked: Any,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """`turn_id`: an answer of the conversation, which then keeps both versions. Else a text that nobody keeps here. `behind`: the files
    that such a text rests on, if a model wrote it.

    Events: `look` {step: 1, 2}, `think` and `content` (the second version as it is written), `done` {ok, text, turn, nothing, stopped}.
    """
    turn, before = None, []
    if turn_id:
        with kernel._lock:
            turns = list((kernel.threads.get(thread_id) or {}).get("turns") or [])
        at = next((i for i, t in enumerate(turns) if t.get("id") == turn_id), None)
        if at is None:
            raise KeyError("This answer is not in the conversation any more")
        turn, before = turns[at], turns[:at]
        if (turn.get("receipt") or {}).get("second_look"):
            raise ValueError("This answer has two versions already")
        task, draft = str(turn.get("user") or ""), str(turn.get("assistant") or "")
        behind = old_answers.rests_on(kernel, turns[: at + 1])[-1][0]
    if not draft.strip():
        raise ValueError("There is no text to look at")
    view = kernel._effective_chat_view(thread_id, view=asked.get("view"))
    if old_answers.hidden_now(kernel, behind, view):
        raise ValueError("This answer was given with a file that is hidden from models now, so no model gets it to read again")
    work = _work(task.strip() or NO_TASK, draft)
    receipts, texts, files = [], [], set()  # `files`: those that were loaded for one of the two calls
    for step in (1, 2):
        yield "look", {"step": step}
        if (turn or behind) and (why := cut_answers.refuses(kernel, "\n\n".join([draft, *texts]), task, behind, float((turn or {}).get("timestamp") or (turn or {}).get("ts") or 0.0))):
            raise ValueError(why)  # also between the two calls. A text that no model has written is the person's own
        message = f"{LOOK}\n\n{work}" if step == 1 else f"{HAND_IN}\n\n{work}\n\nYour notes:\n{texts[0]}"
        end: Mapping[str, Any] = {}
        for name, payload in kernel.stream_chat(
            message, thread_id=thread_id, enable_tools=False, ephemeral=True, history=before, as_it_is=True, behind=behind,
            **({"answerer": answerer} if answerer is not None else {}), **asked,
        ):
            if name in ("think", "error", "card_full") or name == "content" and step == 2:
                yield name, payload
            elif name == "done":
                end = payload
        said = str((end.get("turn") or {}).get("assistant") or "")
        if not end.get("ok") or not said.strip() or (end.get("receipt") or {}).get("cutoff"):
            yield "done", {"ok": False, "stopped": stopping.stopped()}
            return
        receipts.append(end["receipt"])
        behind = {*behind, *end["receipt"]["behind"]}  # the notes of the first call go along in the second
        files |= set((end["receipt"].get("answered_by") or {"files": kernel.loaded_files(view)})["files"])
        texts.append(said)
    second = _LEAD.sub("", texts[1], count=1).strip()
    if second == draft.strip():
        yield "done", {"ok": True, "nothing": True}
        return
    look = {"texts": [draft, second], "shown": 1, "notes": texts[0].strip(), "receipt": _all_usage(receipts), "files": sorted(files), "behind": sorted(behind)}
    yield "done", {"ok": True, "look": look, "turn": keep(kernel, thread_id, turn_id, look) if turn else None}


def keep(kernel: Any, thread_id: str, turn_id: str, look: Mapping[str, Any]) -> dict[str, Any]:
    """Both versions stay with the answer. The one that is shown is the one that the model reads in the next question."""
    with kernel._lock:
        turn = next((t for t in (kernel.threads.get(thread_id) or {}).get("turns") or [] if t.get("id") == turn_id), None)
        if turn is None:
            raise KeyError("This answer is not in the conversation any more")
        turn["assistant"] = look["texts"][look["shown"]]
        turn["receipt"] = {**(turn.get("receipt") or {}), "second_look": dict(look)}
        kernel.time_machine.set_answer(turn_id, turn["assistant"], turn["receipt"])
        kernel.__dict__.get("_files_behind_turns", {}).pop(turn_id, None)
    kernel.emit("state_sync", {"reason": "second_look", "thread_id": thread_id})
    return dict(turn)


def choose(kernel: Any, thread_id: str, turn_id: str, shown: int) -> dict[str, Any]:
    with kernel._lock:
        turn: Optional[Mapping[str, Any]] = next((t for t in (kernel.threads.get(thread_id) or {}).get("turns") or [] if t.get("id") == turn_id), None)
        look = ((turn or {}).get("receipt") or {}).get("second_look")
    if not look or shown not in (0, 1):
        raise KeyError("There are no two versions of this answer")
    return keep(kernel, thread_id, turn_id, {**look, "shown": shown})
