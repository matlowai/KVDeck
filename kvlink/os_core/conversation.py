"""The conversation in `kvdeck chat`: each question goes out with the questions and answers before it.

They are read from the session tree, so a fork has those of its branch and a session that is opened again goes on. They stay whole while
the model has room for them; then the oldest leave, and the model and the person are told.
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Mapping

from kvlink.studio import after_edit, asked_file
from kvlink.join_table import estimate_tokens
from kvlink.studio import stopping
from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, MIN_THINKING_MAX_TOKENS
from kvlink.studio.conversation import as_messages, in_words
from kvlink.studio.old_answers import WITHHELD
from kvlink.untagged_calls import without_made_up

from .agent_loop import without_calls

if TYPE_CHECKING:
    from .runtime import KVOSRuntime
    from .session_tree import SessionNode

NO_ANSWER = "[There was no answer.]"  # some servers take no empty message and no two questions in a row
HEAD = 8  # tokens around a message


def _how_many(n: int) -> str:
    return "first question and its answer" if n == 1 else f"first {n} questions and their answers"


class Conversation:
    def __init__(self, runtime: "KVOSRuntime", *, anew: bool = False) -> None:
        self._rt = runtime
        self.anew = anew  # the next question begins a conversation, whatever the session file holds
        self.turns: list[dict[str, str]] = []  # what goes along with the question that is being answered
        self.gone = 0  # so many older ones had no room
        self.tokens = 0  # of all this
        self.answer = 0  # tokens that are kept free for the answer
        self._from = ""  # the node that comes first since others had to leave
        self._told = 0
        self.behind: set[str] = set()  # the files that the answers which go along rest on
        self.found: set[str] = set()  # files whose text the tools have given to the answer that is being made
        self._own_doing: set[str] = set()  # of these, hidden by a text that the model itself has written
        self.new_there: set[str] = set()  # of both, names whose file got another name, where a new one stands: these texts are of the new one
        self._begins: str | None = None  # the first question of the talk whose yeses are known, "" for one that begins
        self._told_cut = ""  # the last line about sentences that are left out
        self._left_out = 0  # so many answers rest on a file that is hidden now
        self._repeated = False  # thinking of the open question was ended because it repeated itself
        self._asked: list[str] | None = None  # the open question, and what the person has added to it
        self.kept_as: dict[str, str] = {}  # a question whose files stand in it as text, and how it is kept

    @property
    def question(self) -> str:
        """What the person has asked, without what is sent around it."""
        return (self._asked or [""])[0]

    def _nodes(self) -> list["SessionNode"]:
        return [] if self.anew else [n for n in self._rt.session_tree.branch_path() if n.kind == "turn" and n.user_text]

    def at_start(self) -> str:
        """For the first screen."""
        if n := len(self._nodes()):
            return f"This conversation goes on: {n} question{'s' * (n > 1)} so far. /new begins a new one."
        self.anew, anew = False, self.anew
        before, self.anew = self._nodes(), anew
        return "New conversation. kvdeck chat -c goes on with the last one." if before else ""

    # What goes along

    def begin_anew(self) -> None:
        self.anew, self._begins = True, None
        self._rt.take_notes_of({})  # what was noted belongs to the conversation before; /switch brings it back
        self._rt.tools.other_talk()

    def goes_on(self) -> None:
        """/switch: with the yeses of the talk that it goes to."""
        self.anew, self._begins = False, None

    def new_question(self, text: str, max_tokens: int = DEFAULT_THINKING_MAX_TOKENS) -> None:
        """`text`: all that is sent as the question. Called once for a question, not for each round of tools."""
        self.turns, self.tokens, self.gone, self.behind = [], 0, 0, set()
        self.found, self._own_doing, self.new_there = set(), set(), set()
        self._rt.tools.new_answer()
        asked = self.question or text
        self._rt.asker = after_edit.Asker(along=asked_file.Along(self.kept_as.get(asked, asked)))
        nodes = self._nodes()
        begins = nodes[0].node_id if nodes else ""
        if nodes and begins != self._begins and self._begins != "":  # `kvdeck chat -c` or /switch: what this talk had been given is known again
            kept = nodes[-1].kv_manifest or {}
            self._rt.tools.other_talk(kept.get("given") or (), kept.get("by_yes") or ())
        self._begins = begins
        window = self._rt.context_window_tokens
        half, least = window // 2, MIN_THINKING_MAX_TOKENS + 1024
        self.answer = min(max_tokens, least if half < least <= window * 3 // 4 else half)
        if not nodes:
            self._from, self._told = "", 0
            return
        # An eighth stays for what tools find. And an eighth is for the conversation, however much the files take.
        room = max(window - self.answer - window // 8 - self._beside(text), window // 8)
        hidden = self._behind_hidden(nodes)
        turns = [{"user": n.user_text, "assistant": WITHHELD if n.node_id in hidden else without_made_up(without_calls(n.assistant_text)) or NO_ANSWER} for n in nodes]
        turns = self._without_what_was_cut_out(turns, nodes)
        sizes = [estimate_tokens(t["user"]) + estimate_tokens(t["assistant"]) + 2 * HEAD for t in turns]
        # When some have to leave, a quarter of the room is made free at once. Else one would leave with every question, and
        # the server would read all the others anew each time.
        enough = room * 3 // 4
        first = 0 if sum(sizes) <= enough else next((i for i, n in enumerate(nodes) if n.node_id == self._from), 0)
        if sum(sizes[first:]) > room:
            while first < len(sizes) - 1 and sum(sizes[first:]) > enough:
                first += 1
            if sizes[first] > room:
                first = len(sizes)
        self._from = nodes[first].node_id if 0 < first < len(nodes) else ""
        self.turns, self.gone, self.tokens = turns[first:], first, sum(sizes[first:])
        if first > self._told:
            self._rt.room.tell(f"This model has no room for the whole conversation: it does not see the {_how_many(first)} any more.")
        self._told = first

    def _behind_hidden(self, nodes: list["SessionNode"]) -> set[str]:
        """Answers that were given with a file loaded that is hidden from models now. They are left out, as in the studio
        (`old_answers`): such an answer may repeat what stands in the file. What the person wrote always stays."""
        kept = {n.node_id: n.kv_manifest or {} for n in nodes}  # `behind`: also what the answers before it rested on
        files = {i: {*(lid.partition("::")[0] for lid in m.get("mounted_bricks") or ()), *(m.get("behind") or ())} for i, m in kept.items()}
        given: dict[str, bool] = {}  # hidden files that the person has loaded all the same, by the last answer that rests on each
        emptied = self._rt.emptied
        for i, m in kept.items():
            self._rt.was = {**(m.get("was") or {}), **self._rt.was}
            emptied.update({f: max(n, emptied.get(f, 0)) for f, n in (m.get("emptied") or {}).items()})
            self._rt.renamed.update({k: v for k, v in (m.get("renamed") or {}).items() if k not in self._rt.renamed})
            self._rt.disk._seen.update({k: v for k, v in (m.get("seen") or {}).items() if k not in self._rt.disk._seen})
            given.update(dict.fromkeys(files[i], False) | dict.fromkeys(m.get("named_by_person") or (), True))
        self._rt.tools.named.update(f for f, yes in given.items() if yes)
        self._rt.disk.follow_what_was_told(set().union(*files.values()))
        hidden = {f for f in set().union(*files.values()) if not self._rt.may_tell_of(f)}
        for f, n in {(f, n) for m in kept.values() for f, n in (m.get("new_there") or {}).items()}:
            if n == emptied.get(f, 0) and not os.path.lexists(self._rt.workspace_root / f):
                emptied[f] = n + 1  # that new one is gone too, into a hidden folder perhaps. What stands there next is a third one
        new = {i: {f for f, n in (m.get("new_there") or {}).items() if n == emptied.get(f, 0) and self._own_name_counts(f)} for i, m in kept.items()}
        out = {i for i, of in files.items() if of & hidden - new[i]}
        if len(out) > self._left_out:
            what = "An earlier answer is left out for the model: it was" if len(out) == 1 else f"{len(out)} earlier answers are left out for the model: they were"
            self._rt.room.tell(f"{what} given with a file that is hidden from models now.")
        self._left_out = len(out)
        self.behind = set().union(*(of for i, of in files.items() if i not in out))
        along = [i for i in files if i not in out]  # a name is of the new one only if nothing that goes along rests on the old one
        self.new_there = set().union(*(new[i] for i in along)) - set().union(*(files[i] - new[i] for i in along))
        return out

    def _own_name_counts(self, name: str) -> bool:
        """The file that stood there has another name now, a hidden one perhaps, and a new one stands in its place that models may see."""
        return name in self._rt.renamed and os.path.lexists(self._rt.workspace_root / name) and self._rt.tools.may_refresh(name)

    def _without_what_was_cut_out(self, turns: list[dict[str, str]], nodes: list["SessionNode"]) -> list[dict[str, str]]:
        """What repeats a passage that the person has cut out of a file in Studio, as there (`cut_answers`)."""
        from kvlink.studio import cut_answers  # it loads a lot

        files = [{*(lid.partition("::")[0] for lid in (n.kv_manifest or {}).get("mounted_bricks") or ()), *((n.kv_manifest or {}).get("behind") or ())} for n in nodes]
        left, line = cut_answers.leave_out(self._rt, [{**t, "timestamp": n.timestamp} for t, n in zip(turns, nodes)], files, self._rt.may_tell_of)
        if line and line != self._told_cut:
            self._rt.room.tell(line)
        self._told_cut = line
        return [{"user": t["user"], "assistant": t["assistant"]} for t in left]

    def rests_on(self, tool: str, result: Mapping[str, Any]) -> None:
        """A tool has given this to the answer that is being made."""
        before = set(self.found)
        try:
            self._rests_on(tool, result)
        finally:  # what it had read before the file got its other name is of the old one
            self.new_there |= {f for f in self.found - before if self._own_name_counts(f) and f not in self.behind - self.new_there}

    def of_new_ones(self, behind: Iterable[str]) -> list[str]:
        """Those of these names under which this answer had only the new file, also if the person has loaded it."""
        loaded = {b for lid in self._rt._mounted if lid not in self._rt.disk._kept and self._own_name_counts(b := lid.partition("::")[0])}
        return sorted((self.new_there | loaded - (self.behind | self.found)).intersection(behind))

    def _rests_on(self, tool: str, result: Mapping[str, Any]) -> None:
        self.found |= self._rt.tools.just_named | self._rt.tools.just_shown
        self._own_doing |= self.found.intersection(result.get("deleted_files") or ())  # by its command, or moved, into a hidden folder perhaps
        if result.get("ok") is False:
            return
        rows = [result] if tool in ("read", "write", "edit") else result.get("hits") or () if tool == "mem.search" else ()
        files = {str(r["path"]).partition("::")[0] for r in rows if isinstance(r, Mapping) and r.get("path")}
        self.found |= files
        if tool in ("write", "edit"):  # a tag in what it writes can hide the file. Nobody has taken anything away from the model then
            self._own_doing |= {f for f in files if not self._rt.tools.may_refresh(f)}

    def hidden_by_now(self) -> set[str]:
        """Right before a request: files that are hidden from models by now, and whose text is behind the earlier answers or in what the
        tools have given to this one."""
        new = {f for f in self.new_there if self._own_name_counts(f)}
        return {f for f in (self.behind | self.found) - self._own_doing - new if not self._rt.may_tell_of(f)} | self._rt.tools.printed_and_hidden_now()

    def _beside(self, text: str) -> int:
        """Tokens of everything else that is sent."""
        if self._rt.capability().native_kv_bricks:
            return self._rt.estimate_context_tokens(text)
        return sum(estimate_tokens(str(m["content"])) for m in self._rt.build_two_plane_prompt(text).messages)

    def _missing(self) -> str:
        return f"[The {_how_many(self.gone)} are not shown: this model has no room for them.]\n\n" if self.gone else ""

    def in_front(self) -> str:
        """For a server that holds the files: right behind them, so that it finds the same text there with the next question."""
        if not self.turns and not self.gone:
            return ""
        return f"### CONVERSATION SO FAR\n{self._missing()}{in_words(self.turns)}\n\n"

    def among(self, messages: list[dict[str, Any]], *, marked: bool = False) -> list[dict[str, Any]]:
        """For a server that takes messages: behind the instructions, which stay the same, and before the question.
        `marked`: for Claude, which keeps only what is marked. Without it every question pays for the whole conversation again."""
        if not self.turns and not self.gone:
            return messages
        *instructions, question = messages
        said = [*as_messages(self.turns), question]
        if marked and len(said) > 1:
            said[-2] = {**said[-2], "cache": True}  # as in `cloud_chat`; the third mark at most, and four are allowed
        said[0] = {**said[0], "content": f"{self._missing()}{said[0]['content']}"}
        return [*instructions, *said]

    # What is kept

    def keep(self, *, user_text: str, **turn: Any) -> "SessionNode":
        """The turn goes into the session tree, with what the person has added while it ran."""
        tree = self._rt.session_tree
        if self.anew:  # only now: a chat that is closed without a question leaves the last conversation in its place
            self.anew = False
            tree.switch_to(tree.branch_path()[0].node_id)
        added, self._asked = (self._asked or [""])[1:], None
        if self._repeated:
            turn["turn_summary"], self._repeated = f"[thinking ended, it repeated itself] {turn.get('turn_summary', '')}", False
        node = tree.append_node(kind="turn", user_text="\n\n".join([self.kept_as.pop(user_text, user_text), *added]), **turn)
        self._rt.room.tell(self.not_kept())
        self._rt.cut_answers.compare([(node.assistant_text, "\n".join(n.user_text for n in tree.branch_path()))])
        return node

    def not_kept(self) -> str:
        """For the person: why `-c` will not find all of it."""
        tree = self._rt.session_tree
        return f"This conversation cannot be written to {tree.path} ({tree.not_kept}). It goes on, but -c will not find what is missing there." if tree.not_kept else ""

    def asks(self, question: str) -> None:
        self._asked, self._repeated = [question], False

    def watched(self, events: Iterator[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        """Passes on the events of a turn. If the person stops it, what was written until then is kept as its answer."""
        said, files = [""], set()
        try:
            for ev in events:
                kind = ev.get("type")
                if kind in ("round_start", "follow_up_started"):
                    said = [*said, ""] if kind == "round_start" else [""]
                elif kind == "content":
                    said[-1] += str(ev.get("delta") or "")
                elif kind == "repeated":
                    self._repeated = True
                elif kind == "steer_applied" and self._asked:
                    self._asked.append(str(ev.get("message") or ""))
                elif kind == "tool_result":
                    files |= _changed(ev)
                yield ev
        except KeyboardInterrupt:
            self._rt.abort()
            raise
        finally:
            events.close()  # type: ignore[attr-defined]
            if self._asked and self._rt.is_aborted():
                self._keep_stopped(self._asked[0], "\n\n".join(filter(None, (without_calls(s) for s in said))), files)

    def _keep_stopped(self, question: str, said: str, files: set[str]) -> None:
        turn = {"user": question, "assistant": said, "receipt": {"stopped": stopping.mark(sorted(files))}}
        self.keep(
            user_text=question,
            assistant_text=stopping.as_told([turn])[0]["assistant"],
            turn_summary=f"[stopped] {question[:48]}",
            kv_manifest=self._rt.kv_manifest(),
        )


def _changed(result: Mapping[str, Any]) -> set[str]:
    res = result.get("result") or {}
    return {str(res["path"])} if result.get("tool") in ("write", "edit") and res.get("ok") and res.get("path") else set()
