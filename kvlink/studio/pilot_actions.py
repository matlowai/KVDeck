"""What an agent can do in the running Studio, and the one place that decides whether it may.

`ACTIONS` is the only list. `kvdeck mcp` and the tools that the page offers to a browser agent (`studio_v2/modules/webmcp.js`)
are both made from it, and both go through `may`. What the actions do is in `pilots.py`.

`kind`: `reads`; `undoable` and `lasting` change something; `costs` spends time of the card, or money.
`who`: `agent` may do it alone; `asks` waits for a yes of the person; `person` only while an agent acts as the person.
`own`: who may do it with something of the agent's own, such as its conversation.
On neither surface, not even for an agent that acts as the person: more rights for an agent, and the text of keys.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Mapping, NamedTuple, Optional

YES, ASK, NO = "yes", "ask", "no"
NOT_THERE = "There is no such file in the project."


@dataclasses.dataclass(frozen=True)
class Party:
    """Somebody who acts, or for whom it is done."""

    name: str
    kind: str = "pilot"  # person, pilot, helper, page agent
    id: str = ""
    may: Optional[frozenset[str]] = None  # the only actions it may take; None is all
    trust: str = "asks"  # what the person has chosen for this agent: "asks", "session" (yes to what asks), "me" (acts as the person)
    above: Optional[Party] = None  # the agent that started this helper: the helper's questions go to it, not to the person
    task: str = ""  # what the helper was told to do
    allowed: frozenset[str] = frozenset()  # what the agent above has said yes to, for this run

    def chain(self) -> str:
        """For the record: who acts, for whom, up to the person."""
        return f"{self.name}, for {self.above.chain()}" if self.above else f"{self.name}, as you" if self.trust == "me" else self.name


PERSON = Party("the person", "person")  # one person uses a Studio today; with several, each has a Party of their own


class Verdict(NamedTuple):
    decision: str
    why: str = ""
    to: Optional[Party] = None  # who has to say yes, if the decision is `ask`


def may(kernel: Any, person: Party, agent: Party, action: str, target: str = "", view: Any = None, own: bool = False) -> Verdict:
    """Everybody has to agree: the person's own rights, the agent's pass, the table, and the rules of the project.

    A helper never gets more than the agent above it has. What it may not do alone it can ask of that agent.
    `target`: the path of a file, for actions on one. `view`: what the agent may see, if that is less than a model in the open conversation.
    `own`: it is about something of the agent's own.
    """
    row = next((a for a in ACTIONS if a["name"] == action), None)
    if row is None:
        return Verdict(NO, f"There is no tool {action!r}. The tools are: {', '.join(a['name'] for a in ACTIONS)}.")
    if agent.above is not None:
        up = may(kernel, person, agent.above, action, target, view)
        alone = action in agent.allowed or row["who"] == "agent" and (agent.may is None or action in agent.may)
        if up.decision == NO or up.decision == YES and alone:
            return up
        return Verdict(ASK, f"`{action}` waits for {agent.above.name}.", agent.above)
    if person.may is not None and action not in person.may:
        return Verdict(NO, f"{person.name} may not use `{action}` here.")
    if agent.may is not None and action not in agent.may:
        return Verdict(NO, f"This agent was given no right to `{action}`.")
    if agent.trust == "me":
        return Verdict(YES)
    names = (action, *(old for old, new in OLD_NAMES.items() if new == action))
    if any(kernel.guardrails.get_webmcp_tier(n) == "deny" for n in names):
        return Verdict(NO, f"The person has switched off `{action}` for agents.")
    if target and not kernel.model_may_see(target, view):  # the same words as for a file that is not there
        return Verdict(NO, NOT_THERE)
    who = row.get("own", row["who"]) if own else row["who"]
    if who == "person":
        return Verdict(NO, f"Only {person.name} does this.")
    if who == "asks" and agent.trust != "session":
        return Verdict(ASK, f"`{action}` waits for {person.name}.", person)
    return Verdict(YES)


@dataclasses.dataclass(frozen=True)
class Request:
    """What a check gets to see: the bare action, and not the helper's own arguments for it."""

    agent: Party
    action: str
    target: str
    to: Party
    task: str  # what the helper was told to do
    person_said: str = ""  # the person's own words, where KVDeck knows them


def check(request: Request) -> tuple[str, str]:
    """The place for a look at a question before somebody decides it: (fine, look or stop; one sentence with the rule it rests on). None yet."""
    return "fine", ""


def look(why: str, where: str = "page") -> dict[str, Any]:
    """For the data of a result: a look at the screen is worth it now. `where`: the id of an element of the page. It never replaces the text."""
    return {"look": {"why": why, "where": where}}


_ID = {"type": "string", "description": "The id that KVDeck gave you for a question, a helper or something that waits for a yes. Without it: the latest."}
_WAIT = {"type": "boolean", "description": "false: if it needs a yes of the person, do not wait for it, and fetch the outcome later with `result`."}
_TALK = {"type": "string", "description": "A conversation: its id or title as `conversations` shows it, or `open` for the one the person has open. Without it: your own."}
_START = {"type": "integer", "description": "Where to go on in a long text: the number that the call before gave you."}
_PATH = {"type": "string", "description": "Path of a file in the project, as `list` or `search` shows it."}

ACTIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "ask",
        "description": "Ask the local model in KVDeck a question. It has all loaded files in front of it (see `list`), and the questions you asked "
                       "before. It has no tools. The answer can take minutes.",
        "arguments": {
            "question": {"type": "string", "description": "The question, with everything the model must know besides the loaded files."},
            "wait": {"type": "boolean", "description": "false: do not wait, and fetch the answer later with `result`."},
        },
        "needs": ["question"], "kind": "costs", "who": "agent",
    },
    {
        "name": "result",
        "description": "The answer to a question you asked, the outcome of something that waited for a yes, or the work of a helper. Waits until "
                       "it is there, or until the helper has a question for you. Also goes on in a long text.",
        "arguments": {"id": _ID, "start": _START}, "needs": [], "kind": "reads", "who": "agent",
    },
    {
        "name": "list",
        "description": "What is loaded in KVDeck now and who loaded it. With `name`, also the files of the project that have it in their path.",
        "arguments": {"name": {"type": "string", "description": "A part of the path, or * for all files."}, "start": _START}, "needs": [], "kind": "reads", "who": "agent",
    },
    {
        "name": "read",
        "description": "The text of one file of the project, as models in KVDeck see it. Does not load it.",
        "arguments": {"path": _PATH, "start": _START}, "needs": ["path"], "kind": "reads", "who": "agent",
    },
    {
        "name": "search",
        "description": "Find places in the files of the project by words or names. Gives paths, lines and a few words of each place.",
        "arguments": {"query": {"type": "string", "description": "Words or names to look for."}}, "needs": ["query"], "kind": "reads", "who": "agent",
    },
    {
        "name": "load",
        "description": "Load a file, so that the local model has it in front of it in every question, yours and the person's.",
        "arguments": {"path": _PATH}, "needs": ["path"], "kind": "undoable", "who": "agent",
    },
    {
        "name": "unload",
        "description": "Let go of a file that you loaded. It stays loaded if the person or another agent uses it too.",
        "arguments": {"path": _PATH}, "needs": ["path"], "kind": "undoable", "who": "agent",
    },
    {
        "name": "kvlink_kb_search",
        "description": "Search the help of KVDeck.",
        "arguments": {"query": {"type": "string", "description": "Words to look for."}, "top_k": {"type": "integer", "description": "How many places, 1 to 20."}},
        "needs": ["query"], "kind": "reads", "who": "agent",
    },
    {
        "name": "kvlink_describe_view",
        "description": "What is open in KVDeck now: project, conversation, workspace, number of loaded files.",
        "arguments": {}, "needs": [], "kind": "reads", "who": "agent",
    },
    {
        "name": "kvlink_switch_workspace",
        "description": "Open one of the workspaces on the page in front of the person.",
        "arguments": {"workspace": {"type": "string", "enum": ["chronicler", "code_ide", "graph_explorer", "spatial_lens"]}},
        "needs": ["workspace"], "kind": "undoable", "who": "agent",
    },
    {
        "name": "which_place",
        "description": "Where a request belongs in KVDeck: with the coding agent, which writes files and runs commands in the project, or in the chat, which "
                       "only answers. The local model says it in one word. It only says so and opens nothing: the page does the same with what the person types.",
        "arguments": {"request": {"type": "string", "description": "The request, in the words of the person."}},
        "needs": ["request"], "kind": "costs", "who": "agent",
    },
    {
        "name": "stop",
        "description": "Stop something of yours: a question, a helper, or something that still waits for a yes.",
        "arguments": {"id": _ID}, "needs": [], "kind": "undoable", "who": "agent",
    },
    {
        "name": "load_part",
        "description": "Load only some lines of a long file, so that the local model has them in front of it.",
        "arguments": {"path": _PATH, "from": {"type": "integer", "description": "First line, counted from 1."}, "to": {"type": "integer", "description": "Last line."}},
        "needs": ["path", "from", "to"], "kind": "undoable", "who": "agent",
    },
    {
        "name": "pin",
        "description": "Keep a loaded file loaded, also when the card is full. `on` false: do not keep it any more.",
        "arguments": {"path": _PATH, "on": {"type": "boolean", "description": "true if left out."}, "wait": _WAIT},
        "needs": ["path"], "kind": "undoable", "who": "asks", "own": "agent",
    },
    {
        "name": "write",
        "description": "Write a whole file of the project. The person can take it back with Undo in KVDeck.",
        "arguments": {"path": _PATH, "text": {"type": "string", "description": "The whole new text of the file. May be empty."}, "wait": _WAIT},
        "needs": ["path", "text"], "kind": "undoable", "who": "asks",
    },
    {
        "name": "edit",
        "description": "Change one place in a file of the project. The person can take it back with Undo in KVDeck.",
        "arguments": {
            "path": _PATH, "old": {"type": "string", "description": "The text that stands there now, exactly, and long enough to be found only once."},
            "new": {"type": "string", "description": "What shall stand there instead. May be empty."}, "wait": _WAIT,
        },
        "needs": ["path", "old", "new"], "kind": "undoable", "who": "asks",
    },
    {
        "name": "run_command",
        "description": "Run a command in the project's folder. KVDeck notes which files it changes, so that Undo reaches most of it.",
        "arguments": {
            "command": {"type": "string", "description": "The command, as in a terminal."},
            "seconds": {"type": "integer", "description": "How long it may take. 60 if left out."}, "wait": _WAIT,
        },
        "needs": ["command"], "kind": "lasting", "who": "asks",
    },
    {
        "name": "terminal",
        "description": "Use a terminal that the person sees in KVDeck and that goes on after this call: for servers, watchers and programs that ask something. It starts in the project's folder. "
                       "For all that ends by itself take `run_command`: only there Undo knows everything that was changed. Without `type` and `key` it reads what came since the last time.",
        "arguments": {
            "type": {"type": "string", "description": "A line to type. Enter is added."},
            "key": {"type": "string", "description": "Instead: one key for the program that runs there, such as ctrl+c, enter, up, or a letter."},
            "terminal": {"type": "string", "description": "Its name. Give it to answer a program that runs there. Left out: a free one of your own, for a new line."},
            "seconds": {"type": "integer", "description": "How long to wait until it is done. 10 if left out. The program goes on after that."},
            "close": {"type": "boolean", "description": "End this terminal of yours."}, "wait": _WAIT,
        },
        "needs": [], "kind": "lasting", "who": "asks", "own": "agent",
    },
    {
        "name": "steps",
        "description": "What Undo in KVDeck can take back now, the latest first, with ids.",
        "arguments": {}, "needs": [], "kind": "reads", "who": "agent",
    },
    {
        "name": "undo",
        "description": "Take back one step: the latest, or the one with this id from `steps`.",
        "arguments": {"id": {"type": "string", "description": "An id from `steps`."}, "wait": _WAIT}, "needs": [], "kind": "undoable", "who": "asks",
    },
    {
        "name": "conversations",
        "description": "The conversations in KVDeck, with ids: your own, and the person's as far as you may see them.",
        "arguments": {}, "needs": [], "kind": "reads", "who": "agent",
    },
    {
        "name": "read_conversation",
        "description": "The text of a conversation. One of the person's needs their yes, once for all its pages.",
        "arguments": {"conversation": _TALK, "start": _START, "wait": _WAIT}, "needs": [], "kind": "reads", "who": "asks", "own": "agent",
    },
    {
        "name": "new_conversation",
        "description": "Begin a new conversation of your own: the local model no longer has your earlier questions in front of it.",
        "arguments": {"title": {"type": "string", "description": "Your name if left out."}}, "needs": [], "kind": "undoable", "who": "agent",
    },
    {
        "name": "open_conversation",
        "description": "Open a conversation on the page in front of the person. The files that belong to it are loaded with it.",
        "arguments": {"conversation": _TALK, "wait": _WAIT}, "needs": [], "kind": "undoable", "who": "asks",
    },
    {
        "name": "rename_conversation",
        "description": "Give a conversation another title.",
        "arguments": {"conversation": _TALK, "title": {"type": "string", "description": "The new title."}, "wait": _WAIT},
        "needs": ["title"], "kind": "undoable", "who": "asks", "own": "agent",
    },
    {
        "name": "rewind_conversation",
        "description": "Take the last questions and their answers out of a conversation. Undo brings them back.",
        "arguments": {"conversation": _TALK, "answers": {"type": "integer", "description": "How many. 1 if left out."}, "wait": _WAIT},
        "needs": [], "kind": "undoable", "who": "asks", "own": "agent",
    },
    {
        "name": "delete_conversation",
        "description": "Delete a conversation. The person can bring it back with Undo in KVDeck.",
        "arguments": {"conversation": {**_TALK, "description": "Its id or title as `conversations` shows it."}, "wait": _WAIT},
        "needs": ["conversation"], "kind": "undoable", "who": "asks",
    },
    {
        "name": "ask_account",
        "description": "Ask a model of a service that the person has connected, such as Gemini. The question, your earlier ones and the loaded files "
                       "leave this computer for it, and it can cost money. Without `model` it says which there are.",
        "arguments": {
            "question": {"type": "string", "description": "The question."}, "model": {"type": "string", "description": "As it is listed: service:model."}, "wait": _WAIT,
        },
        "needs": ["question"], "kind": "costs", "who": "asks",
    },
    {
        "name": "start_helper",
        "description": "Give a task to a helper: the local model with tools, in a conversation of its own. It reads the project; before it writes or runs "
                       "a command it asks you, and you hear of that by `result`.",
        "arguments": {"task": {"type": "string", "description": "What to do, with everything the helper must know."}},
        "needs": ["task"], "kind": "costs", "who": "agent",
    },
    {
        "name": "tell_helper",
        "description": "Write to a helper of yours that is at work. It reads it before its next step.",
        "arguments": {"id": {"type": "string", "description": "The id of the helper."}, "text": {"type": "string", "description": "What it shall know."}},
        "needs": ["id", "text"], "kind": "costs", "who": "agent",
    },
    {
        "name": "answer_helper",
        "description": "Answer a question of a helper of yours. You can say yes only to what you may do yourself; anything else goes on to the person.",
        "arguments": {
            "id": {"type": "string", "description": "The id of the question."},
            "say": {"type": "string", "enum": ["yes", "yes to all of this kind", "no", "ask the person"]},
        },
        "needs": ["id", "say"], "kind": "undoable", "who": "agent",
    },
    {
        "name": "answer_question",
        "description": "Answer a question that waits for the person in KVDeck. Without `id` it lists them.",
        "arguments": {"id": {"type": "string", "description": "The id of the question."}, "say": {"type": "string", "enum": ["yes", "no"]}},
        "needs": [], "kind": "lasting", "who": "person",
    },
)
# What the page called these before. A rule of the person about an old name holds for the new one.
OLD_NAMES = {"kvlink_list_bricks": "list", "kvlink_propose_mount": "load"}


def tools() -> list[dict[str, Any]]:
    """The table as MCP and the page want it."""
    return [
        {
            "name": a["name"], "description": a["description"],
            "inputSchema": {"type": "object", "properties": a["arguments"], "required": a["needs"]},
            "annotations": {"readOnlyHint": a["kind"] == "reads", "destructiveHint": a["kind"] == "lasting", "openWorldHint": False},
        }
        for a in ACTIONS
    ]


MAY_BE_EMPTY = (("edit", "new"), ("write", "text"))


def wrong(name: str, arguments: Any) -> str:
    """What is wrong with the arguments of a known action, in words that help to repair them. Empty if they are in order."""
    action = next(a for a in ACTIONS if a["name"] == name)
    if not isinstance(arguments, Mapping):
        return "The arguments must be a JSON object."
    takes, kinds = action["arguments"], {"string": str, "integer": int, "boolean": bool}
    for key in action["needs"]:
        if not str(arguments.get(key) if arguments.get(key) is not None else "").strip() and ((name, key) not in MAY_BE_EMPTY or arguments.get(key) is None):
            return f"`{name}` needs `{key}`."
    for key, value in arguments.items():
        if key not in takes:
            return f"`{name}` does not know `{key}`. It takes: {', '.join(takes) or 'nothing'}."
        kind = takes[key]["type"]
        if value is not None and (not isinstance(value, kinds[kind]) or kind == "integer" and (isinstance(value, bool) or value < 0)):
            return f"`{key}` must be {'a number from 0 on' if kind == 'integer' else 'true or false' if kind == 'boolean' else 'text'}."
        if value is not None and value not in takes[key].get("enum", [value]):
            return f"`{key}` must be one of: {', '.join(takes[key]['enum'])}."
    return ""
