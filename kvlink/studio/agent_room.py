"""How much the coding agent may hold, worked out from the context that the connected server says it has.

One rule for every server, from 32,000 tokens up to a million: the context less the answer and a reserve is what a request may
hold. A part of it is kept for the talk, the rest may be files. A server that does not say its context is not asked here; then
the fixed numbers in `agent_policy` hold.
"""
from __future__ import annotations

from dataclasses import dataclass

from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, MIN_THINKING_MAX_TOKENS

TALK = 180_224  # tokens kept for the talk beside the files, where the context is large enough; it may take more if the files leave it
FEW_CHARS = 12_000  # so much of a file, and COMMAND_MAX_CHARS of a command, always arrives


def sure(tokens: int) -> int:
    """An estimate made safe. Numbered lines have a third more tokens than `estimate_tokens` says (400 files, Qwen4 tokenizer: 1.33)."""
    return -(-int(tokens) * 4 // 3)


def as_file(tokens: int) -> int:
    """The same for the text of files without line numbers (the same 400 files: 1.08 together)."""
    return -(-int(tokens) * 7 // 6)


@dataclass(frozen=True)
class Room:
    context: int  # what the server says, or less if somebody chose less
    answer: int  # stays free for the answer, thinking included. Beside it a reserve for the list of tools and for estimates
    prompt: int  # the most that a request may hold. Beyond it the talk is folded
    files: int  # the most that loaded files may take of it

    @classmethod
    def of(cls, context: int, *, thinking: bool = True) -> "Room":
        context = int(context)
        if context >= DEFAULT_THINKING_MAX_TOKENS + MIN_THINKING_MAX_TOKENS:
            answer = DEFAULT_THINKING_MAX_TOKENS
        elif thinking and context >= MIN_THINKING_MAX_TOKENS * 5 // 4:  # a thinking model never gets less than its floor
            answer = max(MIN_THINKING_MAX_TOKENS, context - 2 * MIN_THINKING_MAX_TOKENS)
        else:
            answer = context // 4
        prompt = max(1, context - answer - max(4_096, context // 32))
        return cls(context, answer, prompt, prompt - min(TALK, prompt // 3))

    def talk(self, files: int) -> int:
        """Tokens for the talk beside so many tokens of files."""
        return max(0, self.prompt - files)

    def after_fold(self, files: int) -> int:
        """So much of the talk stays word for word when it is folded: half its room, so that the next fold is far away."""
        return self.talk(files) // 2

    def read_chars(self, files: int, added: int = 0) -> int:
        """Characters that one more thing read may have. `added`: tokens that came into the talk since the last request."""
        return max(FEW_CHARS, 3 * (self.after_fold(files) - added))

    def output_chars(self, files: int, least: int) -> int:
        """Characters for the output of a command or a search: a log is seldom worth more than a small part of the talk."""
        return max(least, 3 * self.talk(files) // 32)
