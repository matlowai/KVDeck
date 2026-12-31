"""After an answer the model server reads the beginning of the next question, while nobody waits.

Behind the stored files every question brings the agent's rules, its tools and the table of files: about 1,900 tokens, and an AGENTS.md on
top. They are the same for the next question, but a file that the answer has read or changed stands in front of them, so they were read
anew: 0.08 seconds of waiting, 0.25 with a long AGENTS.md (Qwen4-35B-A3B, December 29, 2026). Now that happens while nobody waits.

What is sent is the next question without its question. Nothing of the reply is used, and the connection is closed at its first word: then
the server has read it and keeps the place (`kept_start`). A question gets the same text as without this; if the guess was wrong, the
server reads as much as before. Once for an answer, so a card without questions comes to rest.

A server that runs for some hours is full of kept places. For each new one it lets go of the one that is worth least, and one that nobody
has used yet is worth a quarter: after a single request of somebody else the place was gone (20 of 20). So a second request with another
end follows at once. It reads a few words and makes the place a used one; then it was there also after four others (24 of 24).

**What the model thought before** (`thoughts`) goes along with the next question too, and that can be ten times as much. If it is worth it
(`kept_start.WORTH_KEEPING`, both for the thinking and for what of the text was not read ahead yet), the server reads up to the end of the
conversation: for the coding agent, and for the chat if somebody uses it in this project. The chat has its own stored copies of the files, so
these are stored first, but only into room that nobody needs. This comes last in the quiet time: a file that is stored again, or a sum-up
that takes the place of thinking, would make it useless. And it begins only when the server answers nobody.

Before it KVDeck looks at the disk as before a question (`_look`): it can come minutes after the answer, and a file that was moved, hidden,
deleted or changed since must not go along. And it is only for the server that gave the answer: a change of server ends it.

The person can switch all of this off (`SETTING`), as it costs some seconds of work after an answer. Then nothing else changes.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import inspect
import threading
import time
import urllib.parse
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, NamedTuple, Optional, Sequence

from kvlink import kept_start
from kvlink.join_table import estimate_tokens
from kvlink.studio import brick_fronts as bf, old_answers, other_name, stopping, thoughts
from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, CloudAdapter, HeliosAdapter, OpenAIFallbackAdapter, OpenRouterAdapter, takes_kept_at
from kvlink.studio.card_pages import state_pages
from kvlink.studio.on_save import NoRoom, NotNow
from kvlink.studio.second_reader import SecondReader

if TYPE_CHECKING:
    from kvlink.studio.agent_policy import CodingAgentRunner
    from kvlink.studio.kernel import StudioKernel

SETTING = "read_ahead"

ENDS = ("### ACTIVE USER REQUEST\n", "### PRIOR CONTEXT\n")  # as the text may go on. They have to differ: the same request twice finds its own end, not the place

LETS_GO_S = 2.0  # so long the server may take to see that a connection was closed. It tells nobody, so it is looked at

# A llama.cpp server with one place lets everybody else wait until it has read the whole text, and does not say that somebody waits. So it gets the text
# in pieces, and after each piece it is whoever waits whose turn it is. As long as its own batch (`--batch-size`, 2,048 tokens): that one it finishes
# also when the connection is closed, so with less nobody would wait shorter. In letters, four for a token.
PIECE = 4 * 2_048

LOOKS_S = 1.0  # so often it is looked whether the person has switched it off in another KVDeck of the project, as long as one request can last. The settings are a file, and nobody tells this one of it

COMPARISON = "thr_arena_"  # how the conversations of a comparison begin (`arena`)


class Begins(NamedTuple):
    """The next question, as far as it does not depend on what is asked."""

    tokens: int  # with the files
    send: Callable[..., Iterator[dict[str, Any]]]  # with this end, on this line (`SecondReader`), or None. A third one: only so many letters of it, for `PIECE`
    text: str  # what stands behind the files
    stays: int  # so many letters of it stand there in all later questions of this conversation too
    places: int  # that the server is to keep in it
    behind: Sequence[str]  # the model and the stored files in front of it


class _Once:
    """A line that asks once: a request that nobody waits for does not queue at a busy server. `stopping.Answer` ends it."""

    connect = staticmethod(stopping.urlopen)


def costs_nothing(adapter: Any) -> bool:
    """Whether a request more is only a second of the person's own server."""
    return not isinstance(adapter, (CloudAdapter, OpenRouterAdapter)) and other_name.of_their_own(urllib.parse.urlsplit(str(getattr(adapter, "base_url", ""))).hostname or "localhost")


class ReadAhead:
    def __init__(self, kernel: StudioKernel) -> None:
        self._k = kernel
        self._lock = threading.Lock()
        self._thread_id: Optional[str] = None  # the conversation whose next question is read ahead
        self._next: Optional[Callable[[], CodingAgentRunner]] = None  # makes the run of its next question. None: the chat has answered last
        self._reads: Optional[SecondReader] = None
        self._line: Optional[stopping.Answer] = None  # of what is read with old thinking
        self._questions = 0
        self._read: dict[str, tuple[Sequence[str], int, str]] = {}  # "agent" and "chat" -> behind what, how many letters, their hash
        self.later = False  # it waits for the rest of the quiet work
        self._at_it = self._again = False  # one thread at a time. `_again`: another round of the quiet time has ended meanwhile
        self.agent_only = False  # a terminal
        self._only_chat: Any = None  # the agent's text is read, and some files for the chat are stored: after which question, and for which deck
        self._pieces: dict[str, tuple[int, int]] = {}  # of `_in_pieces`, for the round that goes on: which text -> so many letters (0: it is no use), tokens of the last piece
        self._did = False  # it was read once since the last answer, and some files still rest
        self._for: Any = None  # the server that gave the answer. No other one gets anything

    def answered(self, thread_id: str, next_run: Optional[Callable[[], CodingAgentRunner]] = None, by_person: bool = True) -> None:
        """An answer is over. `next_run`: makes the run that the next question to the coding agent would have. None: it was the chat's.
        `by_person`: not a helper of another program, whose conversation mostly ends with its answer."""
        k = self._k
        if not self._wanted():
            return
        whole = (
            by_person and thoughts.chosen(k) != thoughts.OFF and isinstance(k.adapter, (HeliosAdapter, OpenAIFallbackAdapter)) and costs_nothing(k.adapter)
            and not thread_id.startswith(COMPARISON) and self._thought_enough(thread_id)
        )
        with self._lock:
            if next_run is None and not whole:
                return
            self._thread_id, self._next, self.later, self._did, self._for = thread_id, next_run, whole, False, k.adapter
            self._pieces = {}
        self.ring()

    def _wanted(self) -> bool:
        return self._k.config_store.get(SETTING) != "off"

    def _thought_enough(self, thread_id: str) -> bool:
        """Whether the model has thought so much in this conversation that it can be worth it. If not, all is as without old thinking."""
        noted, tokens = [t for t in self._turns(thread_id) if (t.get("receipt") or {}).get(thoughts.NOTE)], 0
        texts = self._k.time_machine.thinking_of([str(t["id"]) for t in noted]) if noted else {}
        for t in reversed(noted):
            tokens += estimate_tokens("\n\n".join(thoughts.pieces(t["receipt"][thoughts.NOTE], texts.get(str(t["id"]), ""), thoughts.FULL)))
            if tokens >= kept_start.WORTH_KEEPING:
                return True
        return False

    def _earlier(self, runner: CodingAgentRunner, thread_id: str) -> Sequence[Mapping[str, Any]]:
        """The earlier answers as `run_coding_agent_turn` hands them to the next run."""
        k = self._k
        return stopping.as_told(k.earlier_for_agent(runner, self._turns(thread_id), "")[0], old_answers.may_name(k, k.model_view(thread_id)))

    def _turns(self, thread_id: str) -> list[dict[str, Any]]:
        with self._k._lock:
            return list((self._k.threads.get(thread_id) or {}).get("turns") or ())

    def ring(self) -> None:
        """What it has waited for may be over. If files are due, their round comes here at its end; to start that anew would try again what the server has just refused."""
        if self.later and self._k.quiet_work_due() is None:
            self._k._arm_front_refresh()

    def stop(self) -> None:
        """A question comes, or this ends. The connection is cut at once, and the server lets go of it."""
        with self._lock:
            self._thread_id = self._next = None
            reads, self._reads, line, self.later = self._reads, None, self._line, False
            self._questions += 1
        if reads is not None:
            reads.end()
        if line is not None:
            line.stop()

    def go(self) -> None:
        """The files of the last answer are stored, and it is quiet."""
        with self._lock:
            thread_id, next_run, questions, whole = self._thread_id, self._next, self._questions, self.later
            if thread_id is None:
                return
            if self._for is not self._k.adapter or not self._wanted():
                self._thread_id, self._next, self.later = None, None, False
                return
            if not whole:
                self._thread_id = self._next = None
            elif self._at_it:
                self._again = True
                return
            else:
                self._at_it, self._again = True, False
        if not whole:
            if next_run is not None:
                self._rules(next_run(), questions)
            return
        try:
            self._with_thinking(thread_id, next_run, questions)
        finally:
            with self._lock:
                self._at_it, again = False, self._again
            if again:
                self.ring()

    def _with_thinking(self, thread_id: str, next_run: Optional[Callable[[], CodingAgentRunner]], questions: int) -> None:
        k = self._k
        runner = next_run() if next_run is not None else None
        if runner is not None and thoughts.tokens(self._earlier(runner, thread_id)) < kept_start.WORTH_KEEPING:  # so little is left of it: then as without it
            self._over(questions)
            self._rules(runner, questions)
            return
        if k.thought_sums.working() or self._files_first():
            return  # both ring when they are done
        cut_short = k.in_the_way() or not self._nobody_is_answered(k.adapter)
        if not cut_short:
            try:
                self._look()
            except NotNow:
                cut_short = True
        if not cut_short:
            if self._files_first():
                return
            due, once_more = k.quiet_work_due(), False
            try:
                cut_short = self._whole(thread_id, runner, self._earlier(runner, thread_id) if runner is not None else (), questions)
                once_more = cut_short or due is not None  # files that rest are stored later, and their new place is another beginning
                self._did = not cut_short
            finally:
                if not once_more:
                    self._over(questions)
        if cut_short and questions == self._questions:
            k._arm_front_refresh(bf.IDLE_SECONDS)  # a timer, because the server tells nobody when it is free

    def _over(self, questions: int) -> None:
        with self._lock:
            if questions == self._questions:
                self._thread_id, self._next, self.later = None, None, False

    def _files_first(self) -> bool:
        """Whether files are to be stored again before it. For some that rest for minutes it does not wait, and then it looks once more when none is left."""
        due = self._k.quiet_work_due()
        return due is not None and (due <= bf.OLD_LINES_SECONDS or self._did)

    def _look(self) -> None:
        """As before a question: a loaded file that was moved, hidden or deleted since the answer leaves the deck, and one that was changed gets its new text.
        The person hears of it with the next question. Raises NotNow if a question comes."""
        from kvlink.studio.kernel import _files_of  # late: it imports this file

        self._k.look_after_git()
        with self._k._lock:
            names = {f for b in self._k.active_bricks for f in _files_of(b)}
        self._k.read_saved_files(names)

    def may_store(self, brick_id: str, said: Mapping[str, Any]) -> None:
        """Before each file that is stored for the next question. Raises NotNow if somebody has asked the server for something meanwhile (`said`: its
        figures), or if the file on the disk is not the one any more that was looked at."""
        from kvlink.studio.kernel import _files_of, _stamp

        k = self._k
        with k._lock:
            seen = {n: k._looked_at.get(n) for b in k.active_bricks if b["id"] == brick_id for n in _files_of(b)}
        try:
            same = all(look is None or look[0] == _stamp((k.workspace_root / name).stat()) for name, look in seen.items())
        except OSError:
            same = False
        if not same or _answers_somebody(said):
            raise NotNow

    # --- the agent's rules, its tools and the table of files

    def _rules(self, runner: CodingAgentRunner, questions: int) -> None:
        adapter, deck = self._k.adapter, self._k.bus_revision
        if adapter is not self._for or not isinstance(adapter, HeliosAdapter) or not adapter.supports_brick_ids or not takes_kept_at(adapter):
            return
        try:
            self._look()
        except NotNow:
            return
        if self._k.bus_revision != deck:
            return  # a file is another one now. For so little nothing is stored, and the question reads it itself
        begins = runner.next_question()
        if begins is None or not self._has_room(adapter, begins):
            return  # nothing to read, or the card is full, or somebody waits for a place

        def to_the_first_word(line: SecondReader) -> Iterator[dict[str, Any]]:
            for end in ENDS:
                with contextlib.closing(begins.send(line, end)) as events:  # type: ignore[type-var]
                    for event in events:
                        if event.get("type") in ("ttft", "done"):
                            break
                        yield event

        with self._lock, self._k._lock:
            if questions == self._questions and self._k.adapter is adapter and not self._k.in_the_way():  # else a question has come meanwhile, or another server
                self._reads = SecondReader(to_the_first_word)

    def _has_room(self, adapter: HeliosAdapter, begins: Begins) -> bool:
        said = self._k._get_engine_metrics()
        states = 1 + begins.places + len(ENDS)  # the server keeps one at the end of the files, one at each place and one at each end of what is sent
        return adapter.has_room_for(begins.tokens + states * state_pages(said) * int(said.get("flare_kv_page_tokens") or 64))

    # --- up to the end of the conversation, with what the model thought

    @staticmethod
    def _nobody_is_answered(adapter: Any) -> bool:
        """Others would wait longer while so much is read. Flare says it, and llama.cpp. The others are not asked."""
        if isinstance(adapter, HeliosAdapter):
            return not _answers_somebody(adapter.metrics())
        return not any(p.at_work for p in adapter.places() or ())

    def _is_free_again(self, adapter: Any) -> bool:
        """After a request of our own that was just closed. False: somebody else has the server now."""
        until = time.monotonic() + LETS_GO_S
        while not self._nobody_is_answered(adapter):
            if time.monotonic() > until:
                return False
            stopping.check()
            stopping.sleep(0.1)
        return True

    def _whole(self, thread_id: str, runner: Optional[CodingAgentRunner], earlier: Sequence[Mapping[str, Any]], questions: int) -> bool:
        """True: somebody was in the way, so it is still to do, or a part of it."""
        k, adapter, line = self._k, self._k.adapter, stopping.Answer(thread_id)
        with self._lock, k._lock:
            if questions != self._questions or adapter is not self._for or isinstance(adapter, HeliosAdapter) and k._not_stored():
                return False
            if k.in_the_way():
                return True
            self._line = line
        threading.Thread(target=self._ends_if_switched_off, args=(line,), name="kvdeck-read-ahead-off", daemon=True).start()
        try:
            with stopping.belongs_to(line):
                if runner is not None:
                    left, self._only_chat = self._only_chat, None
                    if left != self._deck(questions):  # else a join for the agent would take off what is ready for the chat
                        if self._up_to_the_question("agent", adapter, runner.next_question(earlier), line):
                            return True
                    # A server that keeps one text only would have to read the agent's anew
                    keeps_both = k.kept.on() and not k.kept.few() if isinstance(adapter, HeliosAdapter) else adapter.keeps_other_prompts
                    if not keeps_both or not self._uses_the_chat():
                        return False
                    if not self._is_free_again(adapter):
                        return True
                    self._look()  # some seconds have gone by, and now files are stored
                    if isinstance(adapter, HeliosAdapter) and k._not_stored():
                        return False
                ready = False  # some files for the chat are, and the others wait
                try:
                    return self._up_to_the_question("chat", adapter, next_in_chat(k, thread_id), line)
                except NotNow as e:
                    ready = not isinstance(e, NoRoom)
                    raise
                finally:
                    if runner is not None and isinstance(adapter, HeliosAdapter) and not line.stopped:  # what is stored from now on is for the agent again
                        if ready:  # a join would take them off
                            k.stores_for_agent_again()
                            self._only_chat = self._deck(questions)
                        else:
                            with nothing_leaves(k):
                                runner.next_question()
        except NoRoom:
            return False  # the question makes room
        except NotNow:
            return True
        finally:
            line.over.set()
            with self._lock:
                self._line = None

    def _ends_if_switched_off(self, line: stopping.Answer) -> None:
        while not line.over.wait(LOOKS_S):
            if not self._wanted():
                return self.stop()

    def _deck(self, questions: int) -> Any:
        with self._k._lock:
            return questions, self._k.bus_revision, dict(self._k._active_helios_ids)

    def _uses_the_chat(self) -> bool:
        """Nothing is stored for the one of the two that the person does not use. A comparison is no use of it, nor is a question of an agent from outside."""
        with self._k._lock:
            return not self.agent_only and any(
                turn.get("kind") == "chat" and not str((turn.get("receipt") or {}).get("session_id") or "").startswith("pilot:")
                for key, thread in self._k.threads.items() if not key.startswith(COMPARISON) for turn in thread.get("turns") or ()
            )

    def _up_to_the_question(self, who: str, adapter: Any, begins: Optional[Begins], line: stopping.Answer) -> bool:
        """True: somebody else needed the server, and not all is read."""
        if begins is None:
            return False
        behind, letters, was = self._read.get(who, ((), 0, ""))
        there = letters if behind == begins.behind and _hash(begins.text[:letters]) == was else 0
        flare = isinstance(adapter, HeliosAdapter)
        if estimate_tokens(begins.text[there:]) < kept_start.WORTH_KEEPING or flare and not self._has_room(adapter, begins):
            return False
        if not flare and len(adapter.places() or ()) == 1:
            if (left := self._in_pieces(adapter, begins, line)) is not None:
                return left
        for end in ENDS if flare else ENDS[:1]:
            if line.stopped or self._k.adapter is not adapter:
                return False
            _to_the_first_word(begins.send(_Once() if flare else None, end))
        if not line.stopped:
            self._read[who] = begins.behind, begins.stays, _hash(begins.text[: begins.stays])
        return False

    def _in_pieces(self, adapter: Any, begins: Begins, line: stopping.Answer) -> Optional[bool]:
        """All but the last piece. None: that one is left. Else it ends here, and True: somebody else needed the place."""
        text = _hash(begins.text)
        upto, before = self._pieces.get(text, (PIECE, 0))  # `before`: tokens that the piece before had
        while upto and not line.stopped and self._k.adapter is adapter:
            now: list[Any] = []
            if _to_the_first_word(begins.send(None, ENDS[0], upto), lambda: now.extend(adapter.places() or ())):
                return None
            if not now or not now[0].tokens or now[0].found is None or now[0].found < before // 2:
                self._pieces[text] = 0, 0
                return False  # it reads all of it anew for each piece, as may be with some models, or it does not say whether it does. The question reads it once
            before = now[0].tokens
            upto += PIECE
            self._pieces[text] = upto, before  # else a place that is slow to be free again would get the first piece again and again, without end
            if not self._is_free_again(adapter):
                return True
        return False


def _answers_somebody(said: Mapping[str, Any]) -> bool:
    return bool(said.get("flare_active_requests") or said.get("flare_pending_requests"))


def _to_the_first_word(events: Iterator[dict[str, Any]], then: Callable[[], Any] = lambda: None) -> bool:
    """`then` is called there, before the connection is closed. True: nothing was asked, because the piece that was wanted (`PIECE`) would have been all of it."""
    with contextlib.closing(events) as asked:  # type: ignore[type-var]
        for event in asked:
            if event.get("type") == "all_of_it":
                return True
            if event.get("type") in ("ttft", "done"):
                then()
                break
    return False


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


@contextlib.contextmanager
def nothing_leaves(k: StudioKernel) -> Iterator[None]:
    """What this thread has stored takes only room that is free. If there is none it fails."""
    k._doing.repair = k._doing.takes_no_room = True
    try:
        yield
    finally:
        k._doing.repair = k._doing.takes_no_room = False


def next_in_chat(k: StudioKernel, thread_id: str) -> Optional[Begins]:
    """The next question of the chat in this conversation, as `stream_chat` puts it together. The files are stored for the chat if there is room that
    nobody needs. None if there is not, or if there is too little old thinking."""
    from kvlink.studio.kernel import STUDIO_SYS_PROMPT  # late: it imports this file

    adapter, since, view = k.adapter, k.texts_so_far(), k.model_view(thread_id)
    if view.horizon_rank is not None or view.strip_summaries:
        return None
    health = adapter.health()
    model = str(health.get("model_id") or getattr(adapter, "default_model", None) or "")
    reader = thoughts.for_model(k, adapter, model, as_text=True) if model else None
    flare = isinstance(adapter, HeliosAdapter)
    if reader is None or flare and not (takes_kept_at(adapter) and copies_fit(k, STUDIO_SYS_PROMPT)):
        return None
    along = thoughts.Along(reader, copy.copy(k._thinking_of.get(thread_id, (None, 0))[0]) or thoughts.Room(), k._window(adapter, health))
    with nothing_leaves(k), k._chat_scope(thread_id):
        joined = k.sync_kv(model_id=model, view=view, skip_mount="brick_ids" in inspect.signature(adapter.stream_completion).parameters, picture=False, system_prompt=STUDIO_SYS_PROMPT)
    ids, along.files = {m["id"] for m in joined.get("brick_meta") or []}, int(joined.get("total_tokens") or 0)
    with k._chat_scope(thread_id):
        files = k.loaded_files(view)
        made = k.compose_chat_context("", thread_id=thread_id, view=view, gpu_ids=ids, context_mode="kv_os", thinks=along)
    text, places, bricks = kept_start.one_message(made["messages"]), made["kept_at"], list(joined.get("helios_brick_ids") or ())
    if text is None or not places or along.tokens < kept_start.WORTH_KEEPING or flare and not bricks:
        return None
    same = text[: places[-1]]
    kwargs: dict[str, Any] = {"model_id": model, "max_tokens": getattr(k, "default_max_tokens", DEFAULT_THINKING_MAX_TOKENS)}
    if flare:
        kwargs.update(brick_ids=bricks, compose_mode=str(joined.get("compose_mode") or "naive_last"), tail_only=True, kept_at=places)
    elif joined.get("checkpoint_id"):  # it puts the files in front
        kwargs.update(checkpoint_id=joined["checkpoint_id"], tail_only=True)

    def send(line: Any, end: str, upto: Optional[int] = None) -> Iterator[dict[str, Any]]:
        kwargs["messages"] = [{"role": "user", "content": same + end}]
        return k.send_to_model(adapter, view, files | set(made["behind"]), ids, since=since, **({} if line is None else {"line": line}), **({} if upto is None else {"upto": upto}), **kwargs)

    return Begins(along.files + estimate_tokens(same), send, same, places[-2] if len(places) > 1 else places[-1], len(places), (model, *bricks))


def copies_fit(k: StudioKernel, front: str) -> bool:
    """Whether the files are stored behind this opening text, or all of them could be, beside a long answer and one copy of all that is loaded."""
    from kvlink.studio.kernel import _content_hash

    opening, files = _content_hash(front), k._files_on_card()
    with k._lock:
        body = {i: m.body for i, h in k._active_helios_ids.items() if (m := k.kept.made.get(h))}
        there = {str(m.brick["id"]) for h in (*k._active_helios_ids.values(), *k._spares) if (m := k.kept.made.get(h)) and m.opening == opening and m.body == body.get(str(m.brick["id"]))}
    if all(str(b["id"]) in there for b in files):
        return True
    room = k.card(k.adapter.metrics())
    return room.known and room.short(k.kept.for_all(room) + room.for_bricks({**b, "residency": "TEXT_ONLY"} for b in files)) <= 0
