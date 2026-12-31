"""The coding agent takes its own last answer back, with KVDeck's Undo and not by hand.

"Take your change back" was done by writing the old text again. In 48 tries with a real model (December 28, 2026) nothing of the person was lost,
but in nine something was left over: a test, a blank line, a new file. The person's Undo knows the bytes. So the agent may use it too, for one
thing only: what its newest earlier answer in this conversation has changed and still stands.

What holds here:
- It goes through `AgentRuns.undo`: a file that somebody changed since stays as it is, and the person can bring everything back.
- It writes files, so each one is asked about as `write_file` would be (`CodingToolbox._check_write_access`), before the first is written.
- Never the running answer: "take that back", typed while it works, means what it did just now, and this tool would hit the answer before. So once
  the running answer has changed a file itself, the tool refuses. Never another conversation, and once for each answer.
- Only if that answer is also the last one that did anything. After a commit, or when the person has pressed Undo themselves, "undo that" may mean
  something else, so nothing is written, and the agent hears what lies between (`_look_back`).
"""
from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

from kvlink.shown_name import shown_name
from kvlink.studio import stopping, undo_marks
from kvlink.studio.agent_runs import _as_text, _files_of, IN_GIT
from kvlink.studio.guardrails import AccessDeniedByGuardrail
from kvlink.studio.told_of_undo import BEYOND, BY_AGENT, TOOK

if TYPE_CHECKING:
    from kvlink.studio.coding_tools import CodingToolbox

TOOL = "undo_last_answer"
SPEC = {
    "name": TOOL,
    "description": "Take back every file change of your last answer that changed something, exactly and at once: each file is again byte for byte as before that answer, with what the person had "
                   "there, and files that it made are gone. For a person who wants that whole change gone (\"take it back\", \"undo that\", \"I do not want it after all\"): call it first, "
                   "instead of edit_file or git. Not when they want the change done differently, or only a part of it gone.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}
_ONLY_OWN = "take out only what is your own. Not with `git checkout`, `git restore` or `git stash`: they also take lines of the person that no commit has."
_TOO_LATE = "In this answer you have already changed"  # such a call was about the running answer itself, and took nothing of an earlier one back
_BY_HAND = f"If there is something to take back all the same, do it with edit_file, and {_ONLY_OWN}"


def _no(why: str) -> dict[str, Any]:
    text = f"Nothing was taken back. {why}"
    return {"ok": False, "tool": TOOL, "error": text, "raw_text": text, "mutated_paths": []}


def _asked(turn: Mapping[str, Any], most: int = 80) -> str:
    words = " ".join(str(turn.get("user") or "").split())
    return f"“{words[:most].rstrip()}{'…' if len(words) > most else ''}”"


def _names(files: Any) -> str:
    return ", ".join(map(shown_name, sorted(files)))


def _look_back(box: CodingToolbox) -> tuple[Optional[Mapping[str, Any]], list[str]]:
    """The newest earlier answer of this conversation whose changes stand, and what lies between: answers after it that did something which this
    tool cannot take back. "Undo that" then means one of those, or nobody knows. Answers that only talked or read lie in nobody's way, nor do
    commands that left nothing but files that Git ignores: to run the tests before a change is taken back is everyday work."""
    k, own = box.kernel, box.run.id if box.run is not None else ""
    runs, between = k.agent_runs, []
    made: Optional[Mapping[str, Any]] = None
    with k._lock:
        turns = list((k.threads.get(str(box.thread_id)) or {}).get("turns") or ())
    for turn in reversed(turns):
        receipt, asked = turn.get("receipt") or {}, _asked(turn)
        run = str(receipt.get("run") or "")
        if not run or run == own:
            continue
        noted = (runs.told._turn(run) or {}).get("receipt") or {}  # in a branch, the note stands in the other copy of this answer
        if receipt.get(BY_AGENT) or noted.get(BY_AGENT):  # it was taken back by this tool, as far as that went. What stayed of it must not stand in the way for ever
            if made is None and not between and (rest := _could_go_now(box, run)):  # but a no, or nobody there to ask, is no word about an older answer
                between.append(f"of your answer to {asked}, which you have taken back, {_names(rest)} stayed")
            continue
        if made is None and not between and (receipt.get("stopped") or {}).get("ended") and _took(runs, receipt):
            between.append(f"KVDeck was ended in the middle of your answer to {asked}, and that one had already taken back the change of an earlier one")
            continue
        with k._lock:
            steps = [e for e in k.undo_stack if e.get("run") == run and (e.get("lost") or _files_of(e)) and not e["revert"].get("late")]
            stands = [e for e in steps if not e["reverted"]]
            files = runs._changes(run)[0]
            since = {f for f, (was, mark, _) in files.items() if mark != undo_marks.mark(was)}
            commands = {f for e in stands for f in e["revert"].get("command") or ()}
        events = [e for e in receipt.get("tool_events") or () if e.get("ok")]
        if counts := runs.files_that_count(run):
            if any(e.get("tool") == TOOL and _TOO_LATE not in str(e.get("raw_text")) for e in receipt.get("tool_events") or ()):  # it finished by hand what the tool had left, or did something new besides
                between.append(f"your answer to {asked} took something back and changed files by hand too")
                continue
            if made is None and not between and all(files[f][0] is None and f in commands for f in counts):
                made = turn  # only new files, and from commands: a report of the tests, or what was asked for. It is meant if there is nothing else
                between.append(f"your answer to {asked} made {_names(f for f in counts if box._may_see(f)) or 'hidden files'} with a command")
                continue
            if not between and (names := _of_a_lost_answer(box, stands)):
                between.append(f"an answer that is not in this conversation any more changed {names}")
            return turn, between
        if late := runs.late_files(run):
            between.append(f"while a program of your answer to {asked} ran on, {_names(f for f in late if box._may_see(f)) or 'hidden files'} changed, by that program or by the person")
        elif any(e.get("run_kept") for e in stands):
            between.append(f"the person has looked at what your answer to {asked} changed, and keeps it")
        elif any(e.get("lost") for e in stands) or not steps and any(e.get("mutated_paths") and e.get("tool") != TOOL for e in events):
            between.append(f"your answer to {asked} changed files, and KVDeck does not have what was there before")
        elif steps and not stands:
            between.append(f"the person has already taken back what your answer to {asked} changed")
        elif "git" in (beyond := receipt.get(BEYOND) or runs.beyond_undo(run)):
            between.append(f"your answer to {asked} changed something in Git itself, such as a commit, a branch or the stash")
        elif beyond:
            between.append(f"your answer to {asked} did something that Undo does not reach")
        elif since - runs._aside(since):
            between.append(f"what your answer to {asked} changed is as it was before already")
    return (made, []) if made is not None and len(between) == 1 else (None, between)


def _could_go_now(box: CodingToolbox, run: str) -> list[str]:
    """What stayed of an answer that was taken back, and is still as that answer left it: only a yes was missing."""
    k = box.kernel
    counts = k.agent_runs.files_that_count(run)
    with k._lock:
        files, broken = k.agent_runs._changes(run)
        return sorted(f for f in counts & files.keys() - {*broken} if files[f][1] == undo_marks.mark_now(k, f) and not k.has_cut(f) and box._may_see(f))


def _took(runs: Any, receipt: Mapping[str, Any]) -> bool:
    """Whether this answer took back an earlier one, and nobody has brought that back."""
    undo = str(receipt.get(TOOK) or "")
    return bool(undo) and bool(((runs.told._turn(undo.partition(" ")[0]) or {}).get("receipt") or {}).get(BY_AGENT))


def _of_a_lost_answer(box: CodingToolbox, stands: Sequence[Mapping[str, Any]]) -> str:
    """The files of an answer after these steps that no conversation has any more: the person took it out with /rewind, and its changes stand."""
    k = box.kernel
    with k._lock:
        known = {(t.get("receipt") or {}).get("run") for thread in k.threads.values() for t in thread.get("turns") or ()} | {*k.agent_runs._now}
        at = max(i for i, e in enumerate(k.undo_stack) if e["id"] == stands[-1]["id"])
        lost = dict.fromkeys(str(e["run"]) for e in k.undo_stack[at + 1:] if e.get("run") and not e.get("who") and e["run"] not in known and not e["reverted"] and _files_of(e))
    files = {f for run in lost for f in k.agent_runs.files_that_count(run)}
    return (_names(f for f in files if box._may_see(f)) or "hidden files") if files else ""


def _older(box: CodingToolbox) -> str:
    """The change that stands besides, in words. Empty: there is none."""
    turn, _ = _look_back(box)
    if turn is None:
        return ""
    files = [f for f in box.kernel.agent_runs.files_that_count(str(turn["receipt"]["run"])) if box._may_see(f)]
    return f"what your answer to {_asked(turn)} changed{f' ({_names(files)})' if files else ''}"


def _changed_by_itself(box: CodingToolbox) -> list[str]:
    """What the running answer has changed. Not what only its commands made: a test run leaves files behind."""
    k = box.kernel
    with k._lock:
        steps = k.agent_runs._steps(box.run.id)
        commands = {f for e in steps for f in e["revert"].get("command") or ()}
        return sorted(f for f, (was, _, _) in k.agent_runs._changes(box.run.id)[0].items()
                      if not (was is None and f in commands) and undo_marks.mark(was) != undo_marks.mark_now(k, f) and box._may_see(f))


def _question(was: Optional[bytes], now: Optional[bytes], asked: str) -> str:
    """What a yes would do to this file. No text of it: the question can go to an agent that may not see all of it."""
    head = f"Take back what the answer to {asked} did: "
    if was is None:
        return f"{head}this file goes. That answer made it."
    if now is None:
        return f"{head}this file comes back as it was before that answer."
    if was == now:
        return f"{head}its text stays, and only its rights are then as before that answer."
    old, new = _as_text(was), _as_text(now)
    if old is None or new is None:
        return f"{head}this file is then as it was before that answer."
    a, b = Counter(old.splitlines(keepends=True)), Counter(new.splitlines(keepends=True))
    if a == b:
        return f"{head}its lines go back into their earlier order. This file is then as it was before that answer."
    return f"{head}{(b - a).total()} lines go and {(a - b).total()} come back. This file is then as it was before that answer."


def take_back(box: CodingToolbox) -> dict[str, Any]:
    k, run = box.kernel, box.run
    runs = k.agent_runs
    if run is None:
        return _no("This can only be used while an answer in a conversation is being made.")
    if run.took_back:
        text = "This was done already in this answer, and only once is possible. Nothing more was changed now."
        if older := _older(box):
            text += f" Still there is {older}. If the person has asked for that to go too, take it back by hand now, and {_ONLY_OWN}"
        return {"ok": True, "tool": TOOL, "summary": "It was taken back already.", "raw_text": text, "mutated_paths": []}
    if own := _changed_by_itself(box):
        return _no(f"{_TOO_LATE} {_names(own)}, and this tool only takes back a whole earlier answer, before anything else is changed. "
                   f"Take back by hand what the person wants gone, and {_ONLY_OWN}")
    turn, between = _look_back(box)
    if between:  # to name the answer behind it is all that is safe: written is nothing before the person has said which one they mean
        older = f" The change before that is {what}." if (what := _older(box)) else ""
        return _no(f"It is not clear which answer is meant: {', and '.join(between)}.{older} If the request says clearly what is to go, take that back by hand, and "
                   f"{_ONLY_OWN} Else ask the person.")
    if turn is None:
        return _no(f"KVDeck knows of no change of an earlier answer in this conversation that still stands. {_BY_HAND}")
    its, asked = str(turn["receipt"]["run"]), _asked(turn)
    if IN_GIT in run.not_back and (head := next((e["head"] for e in reversed(runs._steps(its)) if e.get("head")), "")) and head != runs._head():
        return _no(f"In this answer you have already changed what Git has, such as with a commit, and this tool only takes back a whole earlier answer, before anything else is changed. "
                   f"Take back what the person means, and {_ONLY_OWN} Else ask the person.")
    with k._lock:
        if its in runs._now:
            return _no("That answer is still being ended. Try it once more in a moment.")
        files = runs._changes(its)[0]
        moves = [pair for e in runs._steps(its) for pair in (e["revert"].get("moved") or {}).items()]
        kept = {f for e in runs._steps(its) for f in e.get("run_kept") or ()} - files.keys()
        now = {f: undo_marks.mark_now(k, f) for f in files}
        rights = runs._rights(files)
        writes = {f for f, (was, mark, mode) in files.items() if now[f] == mark and (mark != undo_marks.mark(was) or mode is not None and rights.get(f, mode) != mode)}  # else nothing of it is changed

    # Who may not write a file does not write it here either. All are asked about before the first is written.
    stays: dict[str, str] = {}  # file -> why. "": it is hidden, and is only counted
    by_yes: set[str] = set()
    for f, (was, mark, _) in sorted(files.items()):
        if not box._may_see(f):
            stays[f] = ""
        elif k.has_cut(f):
            stays[f] = "the person has cut a passage out of it for you, so only they can take this back, with Undo"
        elif f in writes:
            place = k.workspace_root / f
            try:
                by_yes.update([f] if box._check_write_access(f, _question(was, place.read_bytes() if mark else None, asked), tool_name=TOOL)[2] else [])
            except AccessDeniedByGuardrail as no:
                stays[f] = no.reason if box._may_see(f) else ""
            except (OSError, PermissionError) as no:
                stays[f] = str(no)
    with k._lock:
        for f, mark in list(box.must_stand.items()):  # the yes of the agent above was for what stood there then
            if f in files:
                del box.must_stand[f]
                if undo_marks.mark_now(k, f) != mark:
                    stays.setdefault(f, "it was changed after the question, and the yes was not for that")
    for f in sorted(files.keys() - stays.keys()):  # a question can stand for a long time, and a rule can have come meanwhile
        try:
            k.guardrails.check_file_access(f, op="read", actor="agent", audit=False)
            if f not in by_yes and f in writes:
                k.guardrails.check_file_access(f, op="write", actor=box.actor, audit=False)
            if not box._may_see(f):
                stays[f] = ""
        except PermissionError as no:
            stays[f] = str(getattr(no, "reason", no)) if box._may_see(f) else ""
    for pair in (*moves, *moves[::-1]):  # a moved file is one change under two names
        if {*pair} & stays.keys():
            for f in {*pair} & files.keys() - stays.keys():
                stays[f] = "it was moved, and its other name stays"
    if box._stopped or stopping.stopped() or runs.is_over(run):
        return _no("The person has stopped this answer.")
    res = runs.undo(its, only=files.keys() - stays.keys() if stays else None, doer=run) if files.keys() - stays.keys() else {"ok": False}

    half = [f for f in files if box._may_see(f) and undo_marks.mark_now(k, f) != now[f]] if res.get("half") else []
    stays = {**{f: why.replace("or by you", "or by the person") for f, why in res.get("why_stays", {}).items() if f in files}, **stays}
    kept |= files.keys() - stays.keys() - {*res["back"]} if res["ok"] else set()  # the person has kept it while a question stood
    said = [f"- {shown_name(f)} stays as it is: {why}." for f, why in sorted(stays.items()) if why and box._may_see(f)]
    said += ["  What is still yours in a file that changed since, take out by hand. Leave every other line: the person may have written it."] if any("changed since" in why for why in stays.values()) else []
    said += [f"- {_names(kept)}: the person has looked at this and keeps it, so it stays."] if (kept := {f for f in kept if box._may_see(f)}) else []
    said += [f"- {hidden} more {'file' if hidden == 1 else 'files'} of that answer {'is' if hidden == 1 else 'are'} hidden from you and {'stays' if hidden == 1 else 'stay'}.{'' if any(map(runs._closed, unseen)) else ' The person can take that back with Undo.'}"] if (
        hidden := len(unseen := [f for f, why in stays.items() if not why or not box._may_see(f)])) else []
    if half:  # nothing here may say that all is as it was
        _knows_it(box, half)
        text = "\n".join([f"Only a part of what your answer to {asked} had changed was taken back. {res['error']}", *said, "Tell the person that, with these names, and read a file again before you change it."])
        return {"ok": False, "tool": TOOL, "error": text, "raw_text": text, "mutated_paths": half, "named": sorted({*half, *stays, *kept}),
                "refreshed_files": [f for f in half if files[f][0] is not None and now[f]], "created_files": [f for f in half if not now[f]], "deleted_files": [f for f in half if files[f][0] is None]}
    if not res["ok"]:
        why = str(res.get("error") or "") if "why_stays" not in res else ""  # else each file says it for itself
        return _no("\n".join([*filter(None, [why]), f"Of your answer to {asked}:", *said]) if said else str(res.get("error") or _BY_HAND))

    left = [f for f in runs._left(its) if f not in files]
    said += [f"- {_names(late)}: changed while a program ran on after its step, by that program or by the person, so that stays. The person can take it back too."] if (
        late := [f for f in runs.late_files(its) if f not in stays and box._may_see(f)]) else []
    said += ["- What that answer did in Git itself, such as a commit or a branch, stays."] if IN_GIT in left else []
    said += [f"- {_names(others)}: KVDeck cannot take this back."] if (others := [f for f in left if f != IN_GIT and box._may_see(f)]) else []
    back = [f for f in res["back"] if box._may_see(f)]
    gone, there = [f for f in back if files[f][0] is None], [f for f in back if files[f][0] is not None]
    changed = [f for f in back if f not in res["already"]]
    _knows_it(box, changed)
    text = [f"Taken back: what your answer to {asked} had changed{', but not all of it' if said else ''}."]
    text += [f"As before that answer, byte for byte, with all that the person had there: {_names(there)}."] if there else []
    text += [f"Gone, because that answer had made {'it' if len(gone) == 1 else 'them'}: {_names(gone)}."] if gone else []
    text += ["Not taken back:", *said] if said else ["Nothing of it is left to do by hand."]
    text += [f"Not touched: {older}."] if (older := _older(box)) else []
    text += ["What you have read of these files before is out of date: read one again before you change it. Tell the person what was taken back. They can bring it back."]
    was_there = {f for f in changed if now[f]}
    return {
        "ok": True, "tool": TOOL, "summary": f"Took back the change of an earlier answer: {_names(back)}", "raw_text": "\n".join(text), "mutated_paths": changed, "named": sorted({*back, *stays, *kept}),
        "refreshed_files": [f for f in there if f in was_there], "created_files": [f for f in there if f in changed and f not in was_there], "deleted_files": [f for f in gone if f in changed],
    }


def _knows_it(box: CodingToolbox, files: Any) -> None:
    """It is the agent's own doing, so nobody has to tell it that a file changed. But the text that it has is not the one that stands there now."""
    for f in files:
        state = box._state_of(f)
        box._stood[f] = state[:2] if state else None
        box.file_digests.pop(f, None)
        if state is None:
            box._knows[f] = ""
    box.mutated_paths_since_last_test.update(files)
