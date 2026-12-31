"""How an agent uses the terminals of the code view (`terminals.py`), in which the person sees everything as it happens.

What it types is judged like a command of `run_command`, by the same rules and with the same questions, but from the folder in which the shell
stands now, and with the variables that it has set there. It has terminals of its own; one of the person asks once. Words are read, not
scripts, and what a program does with the words typed into it is not looked at, as with `python3 -c`.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import time
from typing import TYPE_CHECKING, Any, Mapping, Optional

from kvlink.studio import ordinary_harm, server_keys, stopping
from kvlink.studio.key_texts import not_keys, says_nothing
from kvlink.studio.terminals import NoTerminal, Terminal

if TYPE_CHECKING:
    from kvlink.studio.coding_tools import CodingToolbox

COMMAND = "term.run_command"
USE = "term.use_terminal"  # may the agent type in a terminal of the person?
KEYS = {"ctrl+c": "\x03", "ctrl+d": "\x04", "enter": "\r", "esc": "\x1b", "tab": "\t", "space": " ", "up": "\x1b[A", "down": "\x1b[B", "right": "\x1b[C", "left": "\x1b[D"}
SPEC = {
    "name": "terminal",
    "description": "Use a terminal that the person sees and that goes on after this call: for servers, watchers and programs that ask something. It starts in the project's folder. For all that ends "
                   "by itself use run_command: only there Undo knows everything that was changed. Without type and key it reads what came since the last time.",
    "parameters": {
        "type": "object",
        "properties": {
            "type": {"type": "string", "description": "A line to type. Enter is added."},
            "key": {"type": "string", "description": "Instead: one key for the program that runs, such as ctrl+c, enter, up, or a letter."},
            "terminal": {"type": "string", "description": "Its name. Give it to answer a program that runs there. Left out: a free one of your own, for a new line."},
            "wait": {"type": "integer", "description": "Seconds to wait until it is done. A look ends before that when something new has come and then nothing more for a tenth of this time. 10 if left out."},
            "close": {"type": "boolean", "description": "End this terminal of yours."},
        },
        "required": [],
    },
}
UNPAGED = {"GIT_PAGER": "cat", "PAGER": "cat"}  # nobody turns pages in the agent's own shell, and Git takes the program for it from the settings of the project
_SIGNS = re.compile(r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|[PX^_][^\x1b]*\x1b\\|\[[0-?]*[ -/]*[@-~]|[ -/]*[0-~])|[\x00-\x08\x0b\x0c\x0e-\x1a\x1c-\x1f\x7f]")
_VALUE = r"([A-Za-z_]\w*)=((?:\"[^\"]*\"|'[^']*'|\$\([^)]*\)|\$(?!\()|[^\s;&|\"'$])*)"
_SET = re.compile(rf"(?:^|[;&|\n]\s*)(?:export\s+|declare\s+(?:-\w+\s+)*)?({_VALUE}(?:[ \t]+{_VALUE})*)[ \t]*(?=$|[;&|\n#])")  # not `A=1 make`: that holds for `make` only
_GOES = re.compile(r"[;&|\n(]\s*(?:cd|pushd|popd)\b")
_AN_OLD_LINE = re.compile(r"(?:^|[^\\'\w])!(?:!|-?\d|\?|[A-Za-z])|^\s*\^")  # `!!`, `!rm`, `^old^new`: a line that nobody has read now
_A_SHELL = re.compile(r"(?:\S*/)?-?(?:ba|z|da|k|tc|c)?sh(?:\s|$)")
_WAITING_SHELL = re.compile(_A_SHELL.pattern.replace(r"(?:\s|$)", r"(?:\s+--?\w+)*"))  # not `bash deploy.sh`
_ALIAS = re.compile(r"(?:^|[;&|\n]\s*)alias\s+[^\s=]+=(\"[^\"]*\"|'[^']*'|\S+)")
_AN_AGENT = re.compile(r"(?:^|[;&|\n(]\s*)(?:(?:env|nohup|exec|command|time|setsid|npx|uvx|timeout\s+\S+|(?:\S*/)?(?:ba|z)?sh\s+-c|-\S+|\w+=\S*)\s+['\"]?)*(?:\S*/)?(?:claude|codex|gemini|agy|aider|opencode|pi|kvdeck|kvlink)(?:\s|$)")


class No(ValueError):
    """Said to the agent."""


def as_meant(args: Mapping[str, Any]) -> dict[str, Any]:
    """`command` instead of `type`, as `run_command` has it: our model wrote that in 46 of 607 calls. Without a line it was told of the person's
    terminal, and then wanted to use that one."""
    if not isinstance(args.get("command"), str) or args.get("type") or args.get("key"):
        return dict(args)
    return {**{k: v for k, v in args.items() if k != "command"}, "type": args["command"]}


def plain(text: str) -> str:
    """What a person would see of this output: without colours, and of a line that was written over only the last state."""
    out = []
    for line in _SIGNS.sub("", re.sub(r"[^\x08\n]\x08", "", text)).replace("\r\n", "\n").split("\n"):
        out.append(next((p for p in reversed(line.split("\r")) if p), ""))
    return "\n".join(out)


def folder_of(t: Terminal) -> Optional[str]:
    """Where the program in front stands now. None: that cannot be read here."""
    front = t.in_front()
    try:
        return os.readlink(f"/proc/{front}/cwd")
    except OSError:
        pass
    try:  # macOS
        said = subprocess.run(["lsof", "-a", "-p", str(front), "-d", "cwd", "-Fn"], capture_output=True, text=True, timeout=5).stdout
        return next((ln[1:] for ln in said.splitlines() if ln.startswith("n/")), None)
    except (OSError, subprocess.SubprocessError):
        return None


def judged(kernel: Any, t: Optional[Terminal], text: str) -> str:
    """The line as the rules have to see it: with the folder in which it runs, and with what was set and begun before it."""
    if t is None:
        return text
    text, front = t.half + text, t.runs()
    if front and not _A_SHELL.match(front):
        text = re.sub(r"^\s*[:\\]?\s*!", "", text)  # `:!rm x` in vim, `!rm x` in less: a command of the shell all the same
    text += "".join(f"; {m[1].strip(chr(34) + chr(39))}" for m in _ALIAS.finditer(text))  # what the new word will do
    here, root = folder_of(t), str(kernel.workspace_root)
    sets = "".join(f"{k}={v}; " for k, v in t.sets.items() if re.search(rf"\$\{{?{k}\b", text))
    if here is None or front and t.moves:
        here = "/"  # not known, or it is another one when this line comes to the shell: judged as if it were outside of the project, so what deletes or writes asks
    if os.path.realpath(here) == os.path.realpath(root):
        return sets + text
    inside = os.path.relpath(here, os.path.realpath(root))
    return f"{sets}cd {shlex.quote(here if inside.startswith('..') else inside)} && {text}"


def _state(t: Terminal) -> str:
    """"prompt": the shell waits for a line. "password": somebody is asked for one. "busy": else."""
    import termios

    try:
        mode = termios.tcgetattr(t.fd)[3]
    except (OSError, termios.error, ValueError):
        raise NoTerminal("This terminal has ended") from None
    if mode & termios.ICANON and not mode & termios.ECHO:
        return "password"
    return "prompt" if t.in_front() == t.proc.pid and not mode & termios.ICANON else "busy"


def works(t: Terminal) -> bool:
    """Something still runs there, if only a loop of the shell itself: between two of its commands no program is in front."""
    try:
        return t.ended is None and (_state(t) != "prompt" or bool(t.goes_on()))
    except NoTerminal:
        return False


def find(kernel: Any, me: str, name: str, line: str) -> Optional[Terminal]:
    """`me`: the id of the agent. Without a name, or with one that does not exist: for a line one of its own that is free, else the one that it used last. None: there is none."""
    ts = [t for t in kernel.terminals.all() if not t.closed]  # an answer that begins right behind another one would get the terminal of that
    if name:
        called = name.strip().lower()
        found = next((t for t in ts if called in (t.name.lower(), t.id)), None)
        if found is None and called.isdigit():  # "1" for "Terminal 1", as our model wrote it: its answer to a program there went to a new terminal
            found = next((t for t in ts if t.name.lower() == f"terminal {called}"), None)
        if found is not None:
            return found
        if not line:  # a key or a look needs the very terminal that was meant
            own, theirs = [t.name for t in ts if t.owner == me], [t.name for t in ts if t.owner != me]
            yours = f"Yours: {', '.join(own)}." if own else "You have none yet. Type a line and leave `terminal` out, then you get one."
            raise No(f"There is no terminal called {name}. {yours}" + (f" Not yours: {', '.join(theirs)}." if theirs else ""))
        # a line for a terminal with a name of its own choice: it wants one for itself, not the person's. The answer says how it is called.
    own = [t for t in ts if t.owner == me]
    return next((t for t in own if not t.runs() and not t.person_line), None) if line else max(own, key=lambda t: t.typed_at, default=None)


def meant(kernel: Any, me: str, name: str, line: str, key: str) -> tuple[Optional[Terminal], str]:
    """Which terminal, and what would be done there, in the words that a person says yes to. They are kept: of a program only its name (`mysql -psecret`)."""
    t = find(kernel, me, name, line)
    return t, judged(kernel, t, line) if line else f"the key {key}, for {t.runs().split(' ')[0] or 'the shell'}" if key and t is not None else ""


def why_ask(kernel: Any, me: str, t: Optional[Terminal], line: str, sees: str) -> str:
    """Why no yes for a whole run or session covers this. Empty if one does."""
    if t is not None and t.owner != me and me not in t.allowed:
        return f"{t.name} is {f'the terminal of {t.by}' if t.by else 'yours, with your logins and what stands in it'}. The yes holds for this terminal, in this conversation."
    if not line:
        return ""
    if t is not None and not t.by and _AN_AGENT.search(line):
        return "It starts another agent, and in your terminal that one acts as you."
    return kernel.agent_runs.asks_anyway(sees)


def _wait(box: CodingToolbox, t: Terminal, seconds: float, since: Optional[int] = None) -> str:
    """Until the shell waits for a line again, somebody is asked for a password, or the time is over. `since`: the place at which a line was typed."""
    now = time.monotonic()
    end = now + seconds
    if (left := box.time_for_commands()) is not None:
        end = min(end, now + left)
    quiet = 0
    while t.ended is None and not _stopped(box) and time.monotonic() < end:
        state = _state(t)
        # The shell is through with the line when its next prompt stands there: something after the last end of a line. A person can have a
        # prompt without any text; then two seconds without a program in front have to do.
        quiet = quiet + 1 if state == "prompt" else 0
        if state == "password" or state == "prompt" and (_prompt_stands(t, since) or quiet > 40):
            return state
        time.sleep(0.05)  # no system tells when the program in front changes
    return "ended" if t.ended is not None else _state(t)


def _until_news(box: CodingToolbox, t: Terminal, me: str, seconds: float) -> str:
    """For a look: until nothing runs any more or the time is over. A server that is ready and a program that asks something do not end, and nothing
    tells them for certain from a build. But they fall silent: news, and then nothing for a tenth of the time. So a build that pauses costs at most
    ten looks in that time, and who waits long for a server loses a tenth of it."""
    now = time.monotonic()
    end, heard, last = now + seconds, now, t.seen_to.get(me, 0)
    if (left := box.time_for_commands()) is not None:
        end = min(end, now + left)
    while t.ended is None and works(t) and not _stopped(box) and (now := time.monotonic()) < end:
        if (at := t.start + len(t.out)) > last:
            heard, last = now, at
        if last > t.seen_to.get(me, 0) and now - heard >= seconds / 10:
            break
        time.sleep(0.05)  # as in `_wait`
    return "ended" if t.ended is not None else _state(t)


def _stopped(box: CodingToolbox) -> bool:
    return box._stopped or box._end_now or stopping.stopped()  # the last: KVDeck is being closed


def _ask(box: CodingToolbox, tool: str, arguments: dict[str, Any]) -> bool:
    if not box.interactive_approvals:
        raise No("This needs the yes of a person, and nobody can be asked here.")
    return box._request_approval(tool, arguments)


def _stands(k: Any, t: Terminal, line: str) -> tuple[str, int]:
    """What a yes, or the rules, are asked about: the line with its folder, and the program that gets it."""
    return line and judged(k, t, line), t.in_front()


def _stands_still(k: Any, t: Terminal, line: str, was: tuple[str, int]) -> bool:
    """In the moment of typing. That the program before a line has ended is no change: the line was judged as one for the shell."""
    return _stands(k, t, line) in (was, (was[0], t.proc.pid) if line else was)


def _started_by_it(t: Terminal, front: int, there: dict[int, int], since: int) -> bool:
    """Is it a program of the line typed at `since` that has the keyboard? Not one that was `there` before (`fg`), or that the person has started since."""
    now = t.in_front()
    if front in t.sent_to or t.sent_to - {now} or now != front and now in there:
        return False
    return now != front or not _prompt_stands(t, since)


def _prompt_stands(t: Terminal, since: Optional[int]) -> bool:
    end = t.start + len(t.out)
    said = bytes(t.out[max(0, (since or 0) - t.start):]) if end - (since or 0) < 4096 else bytes(t.out[-4096:])
    before, line, after = said.rpartition(b"\n")
    return bool((line or since is None) and plain(after.decode("utf-8", "replace")).strip())


def _read(box: CodingToolbox, t: Terminal, me: str, hidden: set[str]) -> str:
    """What came since this agent read last, from the start of its line on, without keys and without lines of hidden files."""
    from kvlink.studio.coding_tools import stored_keys, without_keys

    at, data = t.read_at.get(me, 0), b""
    place = first = t.since(at)[0]
    while more := t.since(place)[1]:
        data, place = data + more, place + len(more)
    t.read_at[me] = first + data.rfind(b"\n") + 1
    text = server_keys.of_studio(box.kernel).out_of(without_keys(plain(data.decode("utf-8", "replace")), stored_keys()))
    as_person = box.auto_approve_commands and box.may_show is None  # as with a command: it sees what the person sees
    if box.keys is not None:
        box.keys.look()
        text = box.keys.hide_from_output(text, may_have=None if as_person else ())
    if as_person:
        hidden = set()
    runs = box.kernel.agent_runs
    others = not_keys(hidden, box.keys is not None and box.keys.on())

    def holds() -> list[str]:
        return [*runs.shows_hidden(text, others, box._texts, box.run), *runs.shows_hidden(text, hidden - others, box._texts, box.run, keys_out=True)]

    for name in holds():
        try:
            lines = {ln.strip() for ln in (box.kernel.workspace_root / name).read_text(errors="replace").splitlines()} - {""}
            lines = lines if name in others else {ln for ln in lines if not says_nothing(ln)}
            lines |= {ln.partition("=")[2].strip(" '\"") for ln in lines}
        except OSError:
            lines = set()
        out = [line for line in text.split("\n") if not any(ln in line for ln in lines if len(ln) >= 8) and line.strip() not in lines - {""}]
        text = "\n".join([*out, f"[{text.count(chr(10)) + 1 - len(out)} lines left out: they stand in a file that is hidden from models]"])
    if holds():
        text = "[KVDeck left this out: it holds text of a file that is hidden from models.]"
    return ("[Older output is not kept any more.]\n" if first > at else "") + text.strip("\n")


def use(box: CodingToolbox, *, type: str = "", key: str = "", terminal: str = "", wait: Any = 10, close: bool = False, as_judged: Optional[str] = None) -> dict[str, Any]:
    """`as_judged`: what the yes was given for, if somebody else has asked already."""
    try:
        return _use(box, str(type or "").rstrip("\r\n"), str(key or "").strip(), str(terminal or ""), max(0.0, float(wait)), bool(close), as_judged)
    except (No, NoTerminal) as e:
        return {"ok": False, "tool": "terminal", "error": str(e), "raw_text": str(e), "mutated_paths": []}


def _use(box: CodingToolbox, line: str, key: str, name: str, wait: float, close: bool, as_judged: Optional[str]) -> dict[str, Any]:
    from kvlink.studio.coding_tools import _scrubbed_shell_env, format_head_tail

    k, box._end_now = box.kernel, False
    who = getattr(k._doing, "by", "") or "KVDeck"
    me = getattr(k._doing, "who", "") or (f"{who} {box.run.thread_id}" if box.run is not None else who)  # one conversation of KVDeck's own agent does not have the yes of another
    if box.log is not None and box.log.second:
        raise No("A second try has no terminals.")
    if line and key:
        raise No("Either type a line or press a key.")
    t, sees = meant(k, me, name, line, key)
    if close:
        if t is None or t.owner != me:
            raise No("You can only end a terminal of your own.")
        if t.person_line or t.person_was_here and t.goes_on():
            raise No(f"The person uses {t.name} too, so it stays. A program of yours there you can end with ctrl+c.")
        k.terminals.close(t.id, by=who)
        return _said(t, "ended", "It is ended.")
    if t is None and not line:
        raise No("No terminal of yours is open. If you had one, it has ended. Type a line, then you get one.")
    if t is None:
        t = k.terminals.open(by=who, owner=me, env={**_scrubbed_shell_env(k.workspace_root), **UNPAGED}, cols=120, rows=30)
        ordinary_harm.started(t.proc.pid)
        k.emit("state_sync", {"reason": "agent_terminal", "name": t.name, "by": who})
        t.run = box.run.id if box.run is not None and not box.run.on_right_of else ""
        _wait(box, t, 5)
    if t.owner != me and me not in t.allowed and (as_judged is not None or not box.auto_approve_commands):  # who acts as the person leaves no yes behind
        if as_judged is None and not _ask(box, USE, {"terminal": t.name, "agent": who, "command": sees or "Only read what stands there."}):
            raise No(f"The person did not allow you to use {t.name}. Use one of your own: leave `terminal` out.")
        t.allowed.add(me)
    before = None
    if line or key:
        if k.guardrails.get_webmcp_tier(COMMAND) == "deny" and not box.auto_approve_commands:
            raise No("Commands are not allowed here (the rules of the project).")
        sign, stood = ("\r", _type_line(box, t, line, wait, as_judged)) if line else _press(box, t, me, key, sees, as_judged)
        box.stashes.before(line, folder_of(t))
        before = box.look_before(line) if sign != "\x03" else None  # Enter or a letter can be the yes to a program that writes
        there = t.behind() if line or t.owner != me else {}
        theirs = {p.group for p in t._known.values()} if t.owner != me else None  # what runs in the person's terminal before the line
        if _stopped(box):
            raise No("It was stopped.")
        if not _stands_still(k, t, line, stood):  # the look at a large project takes a while
            raise No(f"{t.name} has changed in this moment. Try it again.")
        ahead, front, since = t.runs(), t.in_front(), t.start + len(t.out)
        t.sent_to = set()
        if sign == "\x03" and _is_a_program(ahead):
            t.person_line = ""  # what was typed ahead goes with the program, as when the person presses it
        t.write((line + sign).encode("utf-8", "surrogatepass"), if_free=True)
        whole = t.half + line
        t.half = f"{whole}\n" if line and ordinary_harm.waits(whole) else ""
        if line:
            t.moves = bool(ahead and t.moves or _GOES.search(f"\n{line}" if ahead else line))
            t.sets.update({one[1]: one[2] for m in _SET.finditer(line) for one in re.finditer(_VALUE, m[1])})
        if t.owner == me and box.run is not None and not box.run.on_right_of:
            t.run = box.run.id  # it goes with the run that used it last
        t.typed_by, t.typed_at = who, time.time()
        k.terminals.changed()
        k.guardrails.record_audit("terminal_type", who, t.name, "allow", (line or f"key {key}")[:2000])
    changed: list[str] = []
    rescan: dict[str, Any] = {}
    state = ""
    try:
        state = _wait(box, t, wait, since if line else None) if line or key else _until_news(box, t, me, wait)
        if line and _stopped(box) and (not ahead or _WAITING_SHELL.fullmatch(ahead)) and _started_by_it(t, front, there, since):
            t.write(b"\x03")
    finally:
        ran_on = k.agent_runs.ran_on
        if before is not None:  # once. What changes later can be of the person, who may work there meanwhile (`ran_on`)
            now, rescan = box.look_after(line or f"key {key}", before, by="terminal", used=[t])
            ran_on.step_ended(box, line or f"key {key}", now, t, t in box._left_running[0] or bool(line) and state == "prompt" and not _prompt_stands(t, since),
                              theirs, since if line else None)
            changed = [c["path"] for c in rescan["changed"]] + list(rescan["deleted"])
        else:  # it only looks, or has ended a program
            was = box._left_running[1]
            now = box.picture_after(used=[t])
            ran_on.step_begins(box, now)
            ran_on.step_ended(box, "", now, t, False)
            if was is not None:
                late = box._meanwhile(was, now, box._loaded_texts())
                rescan = {"meanwhile": late["changed"], "notices": late["notices"]}
    hidden = {*(before.snap.hidden if before is not None else now.hidden)} - k.agent_runs.read_by_yes(box.run) - box.given.get(t.id, set())
    t.seen_to[me] = t.start + len(t.out)
    text = _read(box, t, me, hidden)
    nothing = "(nothing new)" if t.ended is None else "(Nothing new, and nothing more will come: this terminal has ended. Type a line without `terminal` to get another one.)"
    text = format_head_tail(text, max_chars=3200) if text else nothing
    if in_stash := rescan.get("in_stash"):
        text += f"\n[{in_stash}]"
    text += box.mark_in(line)
    result = _said(t, state, text, ran=bool(line and not ahead))
    return {**result, "mutated_paths": changed, **({"rescan": rescan} if rescan else {})}


def _said(t: Terminal, state: str, text: str, ran: bool = False) -> dict[str, Any]:
    now = {"prompt": "it waits for a line", "password": "somebody is asked for a password. Leave that to the person", "ended": "it has ended"}.get(state) or f"`{t.runs() or 'a command'}` still runs"
    if t.half:
        now = "the shell waits for the rest of the line"
    elif state == "prompt" and t.person_line:  # on the screen the two run into one another: seen with a real model, it took its own line for lost and ran it a second time
        now = f"{'your line was run and has ended' if ran else 'no program runs'}. The person is typing a line there now, which can stand in the middle of the output"
    return {"ok": True, "tool": "terminal", "terminal": t.name, "state": state, "raw_text": f"[{t.name}: {now}]\n{text}", "summary": f"{t.name}: {now}", "mutated_paths": []}


def _type_line(box: CodingToolbox, t: Terminal, line: str, wait: float, as_judged: Optional[str]) -> tuple[str, int]:
    """Everything that has to hold before this line may be typed, and for what (`_stands`)."""
    k = box.kernel
    if re.search(r"[\x00-\x09\x0b-\x1f\x7f]", line):  # a Tab at a prompt completes to something that nobody has read
        raise No("A line holds no Tabs and no control signs. Use `key` for keys.")
    _free(t)
    if t.in_front() == t.proc.pid and _state(t) != "prompt" and _wait(box, t, wait) != "prompt":
        raise No(f"{t.name} is still busy.")
    if (t.in_front() == t.proc.pid or _A_SHELL.match(t.runs())) and _AN_OLD_LINE.search(re.sub(r"'[^']*'", "", line)):
        raise No("Write the command out: with ! the shell would run an old line that nobody has read now.")
    while True:
        stood = sees, _ = _stands(k, t, line)
        if as_judged is not None and sees != as_judged:
            raise No("The folder of the terminal has changed since the question. Try it again.")
        box.given.pop(t.id, None)
        if as_judged is None and not box.auto_approve_commands and k.guardrails.get_webmcp_tier(COMMAND) == "confirm":
            asks = {"command": sees, "terminal": t.name}
            if not t.by and _AN_AGENT.search(line) or not box.interactive_approvals or not k.agent_runs.covers(box.run, sees, own_shell=True):
                named = k.agent_runs.hidden_by_name(sees)
                if not _ask(box, COMMAND, asks):
                    raise No("The person did not allow this line." if k.was_answered(COMMAND, asks) else "Nobody answered the question whether this may be typed. It was not typed.")
                if box.may_show is None and not (box.run is not None and box.run.on_right_of):  # else somebody else than the person can have said yes
                    box.given[t.id] = named
        _free(t)
        if _stands_still(k, t, line, stood):
            return stood  # else the shell stands somewhere else after the yes, and it is judged anew


def _is_a_program(runs: str) -> bool:
    return bool(runs) and not _A_SHELL.match(runs)


def _free(t: Terminal) -> None:
    if t.person_line:
        raise No(f"The person is typing in {t.name}.")
    if _state(t) == "password":
        raise No(f"{t.name} asks for a password. Leave that to the person.")


def _press(box: CodingToolbox, t: Terminal, me: str, key: str, sees: str, as_judged: Optional[str]) -> tuple[str, tuple[str, int]]:
    """The signs of this key, if it may be pressed now, and for what (`_stands`)."""
    sign = KEYS.get(key.lower().replace("^", "ctrl+")) or (key if len(key) == 1 and key.isprintable() else "")
    if not sign:
        raise No(f"There is no key {key}. There are: {', '.join(KEYS)}, or one letter.")
    if sign != "\x03" or not _is_a_program(t.runs()):  # a letter typed into a server by mistake must not keep it from being ended
        _free(t)
    stood = _stands(box.kernel, t, "")
    if stood[1] == t.proc.pid and sign != "\x03":
        raise No("No program runs there. Type a line instead.")  # up and Enter would run a line that nobody has read now
    if _A_SHELL.match(t.runs()) and sign not in ("\x03", "\x04"):  # the same in a shell inside the shell. It has the person's old lines too
        raise No("A shell runs there. Type a line instead, or ctrl+d to leave it.")
    if as_judged is not None and sees != as_judged:
        raise No("Another program runs there since the question. Try it again.")
    if box.auto_approve_commands or sign == "\x03" and t.owner == me:
        return sign, stood
    if not (box.run is not None and box.kernel.agent_runs.is_open(box.run)) and not _ask(box, COMMAND, {"command": sees, "terminal": t.name}):
        raise No("The person did not allow this key.")
    return sign, stood
