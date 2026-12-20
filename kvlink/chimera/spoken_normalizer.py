"""Deterministic `<say>` spoken-text normalizer for Chimera streaming TTS.

Pure Python stdlib (zero network, zero ML dependencies). Turns raw engineering
identifiers (`ci/pr_812_policy.yaml`, `cap-rk12-r125`, `aee0630`, `snake_case`,
`key=value`, markdown/backticks/brackets, control tags) into smooth, natural
spoken English so streaming TTS never stutters mid-token or speaks markup aloud,
while preserving verbatim operational text in Studio UI and `.kvcore/` memory.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

PROFILE_PREFIX_MAP: Dict[str, str] = {
    "cap": "profile cap",
    "track": "track",
    "tier": "tier",
    "coh": "cohort",
    "slot": "slot",
    "sync": "sync",
    "tag": "tag",
    "grp": "group",
    "win": "window",
    "pool": "pool",
    "hz": "hertz",
    "qcap": "quota cap",
    "lease": "lease",
    "realm": "realm",
    "ep": "endpoint",
    "mig": "migration",
    "acl": "A C L",
    "set": "settlement",
    "ring": "ring",
    "bkt": "bucket",
    "br": "branch",
    "cur": "cursor",
}

SPELL_ACRONYMS: Dict[str, str] = {
    "pr": "P R",
    "ci": "C I",
    "dc": "D C",
    "iam": "I A M",
    "gw": "G W",
    "ch": "C H",
    "tx": "T X",
    "fw": "F W",
    "ckpt": "checkpoint",
    "cidr": "C I D R",
    "tls": "T L S",
    "http": "H T T P",
    "utc": "U T C",
    "yaml": "YAML",
    "json": "JSON",
    "kv": "K V",
    "kvb": "K V B",
    "lru": "L R U",
    "abi": "A B I",
    "wsola": "W S O L A",
    "psola": "P S O L A",
    "ttfa": "T T F A",
    "rvq": "R V Q",
    "vtl": "V T L",
    "pcm": "P C M",
    "vad": "V A D",
}

_FILE_EXT_RE = re.compile(
    r"(?P<the>\bthe\s+)?"
    r"(?P<path>(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.(?:yaml|yml|json|toml|ini|conf|cfg|py|sh|md|txt|log|sql|csv)"
    r"|\b[A-Za-z][A-Za-z0-9_-]*\.(?:yaml|yml|json|toml|ini|conf|cfg|py|sh|md|txt|log|sql|csv))\b",
    re.IGNORECASE,
)

_STRUCTURED_CODE_RE = re.compile(
    r"\b(?P<prefix>[a-z]{2,6})-(?P<mid>[a-z]{1,4})(?P<num>\d{1,4})-r(?P<rev>\d+)\b",
    re.IGNORECASE,
)

_COMMIT_WITH_WORD_RE = re.compile(r"\b(commit)\s+([0-9a-f]{7,40})\b", re.IGNORECASE)
_STANDALONE_HEX7_RE = re.compile(r"\b(?=[0-9a-f]{7}\b)(?=.*\d)(?=.*[a-f])[0-9a-f]{7}\b")
_KEY_EQ_VAL_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)=([A-Za-z0-9_./:-]+)\b")
_RESOURCE_ID_RE = re.compile(r"\b([A-Za-z]{1,12})-([A-Za-z]{0,6}\d+)\b")
_SNAKE_CASE_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b")
_MILLISECONDS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*ms\b")

_THINK_BLOCK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
_OPEN_THINK_RE = re.compile(r"<think>([\s\S]*)$", re.IGNORECASE)
_MUSE_SELF_BLOCK_RE = re.compile(
    r"(?:<\|start\|>\s*(?:assistant\s+)?)?(?:to=self|thought)<\|message\|>([\s\S]*?)(?:<\|eom\|>|<\|eot\|>|<\|end\|>|(?=<\|start\|>))",
    re.IGNORECASE,
)
_MUSE_OPEN_SELF_RE = re.compile(
    r"(?:<\|start\|>\s*(?:assistant\s+)?)?(?:to=self|thought)<\|message\|>([\s\S]*)$",
    re.IGNORECASE,
)
_MUSE_USER_HEADER_RE = re.compile(
    r"(?:<\|start\|>\s*(?:assistant\s+)?)?(?:to=user|assistant)<\|message\|>",
    re.IGNORECASE,
)
_MUSE_SPECIAL_TOKEN_RE = re.compile(
    r"<\|(?:begin_of_text|start|message|eom|eot|end|patch)\|>",
    re.IGNORECASE,
)
_SAY_BLOCK_RE = re.compile(r"<say>([\s\S]*?)</say>", re.IGNORECASE)
_CONTROL_TAG_RE = re.compile(
    r"</?(?:say|hear|see|act|WAIT|YIELD_SPEAK|BARGE_IN|SIGKV)[^>]*>",
    re.IGNORECASE,
)
_BRACKET_CONTROL_RE = re.compile(
    r"\[(?:urgent|calm|whisper|sarcastic|wait|yield|barge[_ -]?in|sigkv|(?:beat|pause)\s*[: ]\s*\d+(?:\.\d+)?\s*(?:ms|s))\]",
    re.IGNORECASE,
)


def _spell_hex(hex_str: str) -> str:
    """Spell a git commit hash cleanly, pronouncing `0` as `zero`."""
    return " ".join("zero" if ch == "0" else ch for ch in hex_str.upper())


def _speak_digits_preserving_leading_zero(num_str: str) -> str:
    """Speak `03` as `zero 3`, `12` as `12`, `812` as `812`."""
    if len(num_str) > 1 and num_str.startswith("0"):
        return " ".join("zero" if c == "0" else c for c in num_str)
    return num_str


def _spell_code_letters(letters: str) -> str:
    """Spell short code prefixes like `rk` -> `R K`, `pr` -> `P R`."""
    return " ".join(letters.upper())


def _normalize_file_path(match: re.Match[str]) -> str:
    raw_path = match.group("path")
    basename = raw_path.rsplit("/", 1)[-1]
    stem = basename.rsplit(".", 1)[0]
    raw_parts = [p for p in re.split(r"[_-]+", stem) if p]
    spoken_parts: List[str] = []
    for p in raw_parts:
        low = p.lower()
        if low == "pr":
            spoken_parts.append("PR")
        elif low in SPELL_ACRONYMS:
            spoken_parts.append(SPELL_ACRONYMS[low])
        elif p.isdigit():
            spoken_parts.append(_speak_digits_preserving_leading_zero(p))
        else:
            spoken_parts.append(p)
    return f"the {' '.join(spoken_parts)} file"


def _normalize_structured_code(match: re.Match[str]) -> str:
    prefix = match.group("prefix").lower()
    mid = match.group("mid")
    num = match.group("num")
    rev = match.group("rev")

    spoken_prefix = PROFILE_PREFIX_MAP.get(prefix, prefix)
    spoken_mid = _spell_code_letters(mid)
    spoken_num = _speak_digits_preserving_leading_zero(num)
    return f"{spoken_prefix} {spoken_mid} {spoken_num} revision {rev}"


def _normalize_resource_id(match: re.Match[str]) -> str:
    head = match.group(1)
    tail = match.group(2)
    low = head.lower()
    if low == "pr":
        spoken_head = "PR"
    elif low in SPELL_ACRONYMS:
        spoken_head = SPELL_ACRONYMS[low]
    elif len(head) == 1:
        spoken_head = head.upper()
    else:
        spoken_head = head

    m_alpha_num = re.fullmatch(r"([A-Za-z]+)(\d+)", tail)
    if m_alpha_num:
        spoken_tail = (
            f"{m_alpha_num.group(1)} "
            f"{_speak_digits_preserving_leading_zero(m_alpha_num.group(2))}"
        )
    else:
        spoken_tail = _speak_digits_preserving_leading_zero(tail)
    return f"{spoken_head} {spoken_tail}"


def _normalize_snake_case(match: re.Match[str]) -> str:
    parts = match.group(0).split("_")
    out: List[str] = []
    for idx, p in enumerate(parts):
        low = p.lower()
        if idx == len(parts) - 1 and low == "ms":
            out.append("milliseconds")
        elif low in SPELL_ACRONYMS:
            out.append(SPELL_ACRONYMS[low])
        elif p.isdigit():
            out.append(_speak_digits_preserving_leading_zero(p))
        else:
            out.append(p)
    return " ".join(out)


def _normalize_milliseconds(match: re.Match[str]) -> str:
    num = match.group(1)
    unit = "millisecond" if num == "1" else "milliseconds"
    return f"{num} {unit}"


def split_think_and_say(raw_text: str) -> Tuple[str, str]:
    """Split raw Brain output into ``(think_text, say_text)`` cleanly.

    Preserves internal `<think>...</think>` AND Muse-Glimmer
    (`to=self<|message|>...<|eom|>` / `<|start|>thought<|message|>...<|eot|>`)
    reasoning for Studio display and audit while extracting only the speakable
    `<say>` / `to=user<|message|>` / visible reply for TTS.
    """
    src = str(raw_text or "")
    think_parts: List[str] = []

    # 1. Extract standard `<think>...</think>` blocks
    for m in _THINK_BLOCK_RE.finditer(src):
        if m.group(1).strip():
            think_parts.append(m.group(1).strip())
    remainder = _THINK_BLOCK_RE.sub(" ", src)

    # 2. Extract Muse-Glimmer `to=self<|message|>...<|eom|>` and `<|start|>thought<|message|>...<|eot|>` blocks
    for m in _MUSE_SELF_BLOCK_RE.finditer(remainder):
        if m.group(1).strip():
            think_parts.append(m.group(1).strip())
    remainder = _MUSE_SELF_BLOCK_RE.sub(" ", remainder)

    # 3. Handle unclosed `<think>...` or unclosed Muse-Glimmer `to=self<|message|>...`
    open_match = _OPEN_THINK_RE.search(remainder)
    if open_match:
        tail_think = open_match.group(1).strip()
        if tail_think:
            think_parts.append(tail_think)
        remainder = _OPEN_THINK_RE.sub(" ", remainder)

    open_muse = _MUSE_OPEN_SELF_RE.search(remainder)
    if open_muse:
        tail_think = open_muse.group(1).strip()
        if tail_think:
            think_parts.append(tail_think)
        remainder = _MUSE_OPEN_SELF_RE.sub(" ", remainder)

    # 4. Strip Muse-Glimmer `to=user<|message|>` header & special control tokens from spoken output
    remainder = _MUSE_USER_HEADER_RE.sub(" ", remainder)
    remainder = _MUSE_SPECIAL_TOKEN_RE.sub(" ", remainder)

    say_matches = [m.group(1).strip() for m in _SAY_BLOCK_RE.finditer(remainder) if m.group(1).strip()]
    if say_matches:
        visible = " ".join(say_matches)
    else:
        visible = _CONTROL_TAG_RE.sub(" ", remainder)

    think_text = "\n\n".join(think_parts).strip()
    say_text = re.sub(r"\s{2,}", " ", visible).strip()
    return think_text, say_text


_THINK_START_MARKERS: Tuple[str, ...] = (
    "<think>",
    "<|start|>assistant to=self<|message|>",
    "<|start|>to=self<|message|>",
    "<|start|>thought<|message|>",
    "assistant to=self<|message|>",
    "to=self<|message|>",
    "thought<|message|>",
)
_ANSWER_START_MARKERS: Tuple[str, ...] = (
    "<|start|>assistant to=user<|message|>",
    "<|start|>to=user<|message|>",
    "<|start|>assistant<|message|>",
    "assistant to=user<|message|>",
    "to=user<|message|>",
    "<say>",
)
_THINK_END_MARKERS: Tuple[str, ...] = (
    "</think>",
    "<|eom|>",
    "<|eot|>",
    "<|end|>",
)
_ANSWER_STRIP_MARKERS: Tuple[str, ...] = (
    "<|eot|>",
    "<|eom|>",
    "<|end|>",
    "</think>",
    "<|start|>assistant to=user<|message|>",
    "<|start|>to=user<|message|>",
    "<|start|>assistant<|message|>",
    "assistant to=user<|message|>",
    "to=user<|message|>",
    "<say>",
    "</say>",
)


def _longest_marker_prefix_tail(buf: str, markers: Tuple[str, ...]) -> int:
    """Return length of the longest suffix of `buf` that is a strict prefix of any marker."""
    if not buf:
        return 0
    low = buf.lower()
    best = 0
    for marker in markers:
        mlen = len(marker)
        max_k = min(len(low), mlen - 1)
        for k in range(max_k, best, -1):
            if marker.startswith(low[-k:]):
                best = k
                break
    return best


class StreamingThoughtAnswerParser:
    """Incremental SSE parser separating thinking and spoken answer deltas in real time.

    Supports:
      - Standard `<think>...</think>` + optional `<say>...</say>`
      - Muse-Glimmer native `to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>`
      - Muse-Glimmer `<|start|>thought<|message|>...<|eot|><|start|>assistant to=user<|message|>...<|eot|>`
      - Plain unformatted answers
    Handles arbitrary chunk splits right across delimiter boundaries.
    """

    def __init__(self, *, initial_state: str = "init") -> None:
        state = str(initial_state or "init").strip().lower()
        if state not in ("init", "think", "between", "answer"):
            raise ValueError(f"Unsupported initial_state={initial_state!r}")
        self._state: str = state  # "init" | "think" | "between" | "answer"
        self._direct_answer_mode: bool = state == "answer"
        self._buf: str = ""
        self._has_emitted_think: bool = False
        self._has_emitted_answer: bool = False

    def feed(self, chunk: str) -> Tuple[str, str]:
        """Feed incremental raw text chunk; returns `(think_delta, answer_delta)`."""
        if not chunk:
            return "", ""
        self._buf += str(chunk)
        return self._drain(final=False)

    def finish(self) -> Tuple[str, str]:
        """Flush any buffered text at end-of-stream."""
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> Tuple[str, str]:
        think_out: List[str] = []
        ans_out: List[str] = []

        while self._buf:
            if self._state in ("init", "between"):
                stripped = self._buf.lstrip()
                if not stripped:
                    if final:
                        self._buf = ""
                    break
                low = stripped.lower()

                matched_think = next((m for m in _THINK_START_MARKERS if low.startswith(m)), None)
                if matched_think is not None:
                    self._buf = stripped[len(matched_think) :]
                    if self._has_emitted_think:
                        think_out.append("\n")
                    self._state = "think"
                    continue

                matched_ans = next((m for m in _ANSWER_START_MARKERS if low.startswith(m)), None)
                if matched_ans is not None:
                    self._buf = stripped[len(matched_ans) :]
                    self._state = "answer"
                    continue

                # Skip stray end tokens between sections
                matched_end = next((m for m in _THINK_END_MARKERS if low.startswith(m)), None)
                if matched_end is not None:
                    self._buf = stripped[len(matched_end) :]
                    continue

                # If `stripped` is a prefix of any known start marker and not final, wait for more chunks
                all_start = _THINK_START_MARKERS + _ANSWER_START_MARKERS + _THINK_END_MARKERS
                if not final and any(m.startswith(low) for m in all_start):
                    self._buf = stripped
                    break

                # Plain answer text (no leading delimiter)
                self._buf = stripped if self._state == "between" else self._buf
                self._state = "answer"
                continue

            if self._state == "think":
                low = self._buf.lower()
                # Check for earliest think-end marker
                hit_pos = -1
                hit_len = 0
                for marker in _THINK_END_MARKERS:
                    idx = low.find(marker)
                    if idx != -1 and (hit_pos == -1 or idx < hit_pos):
                        hit_pos = idx
                        hit_len = len(marker)
                # Also guard against `<|start|>assistant to=user<|message|>` directly without `<|eom|>`
                for marker in _ANSWER_START_MARKERS:
                    if marker == "<say>":
                        continue
                    idx = low.find(marker)
                    if idx != -1 and (hit_pos == -1 or idx < hit_pos):
                        hit_pos = idx
                        hit_len = 0  # Leave answer marker in buffer for "between" state to consume

                if hit_pos != -1:
                    if hit_pos > 0:
                        think_out.append(self._buf[:hit_pos])
                        self._has_emitted_think = True
                    self._buf = self._buf[hit_pos + hit_len :]
                    self._state = "between"
                    continue

                if final:
                    if self._buf:
                        think_out.append(self._buf)
                        self._has_emitted_think = True
                    self._buf = ""
                    break

                hold = _longest_marker_prefix_tail(
                    self._buf,
                    _THINK_END_MARKERS + tuple(m for m in _ANSWER_START_MARKERS if m != "<say>"),
                )
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    think_out.append(self._buf[:emit_len])
                    self._has_emitted_think = True
                    self._buf = self._buf[emit_len:]
                break

            if self._state == "answer":
                low = self._buf.lower()
                # Check for mid-stream transition back to thinking OR answer-strip markers
                hit_pos = -1
                hit_len = 0
                hit_kind = ""

                for marker in _THINK_START_MARKERS:
                    if marker in ("to=self<|message|>", "thought<|message|>", "assistant to=self<|message|>"):
                        # Only match explicit `<think>` or `<|start|>...` mid-answer
                        continue
                    idx = low.find(marker)
                    if idx != -1 and (hit_pos == -1 or idx < hit_pos):
                        hit_pos = idx
                        hit_len = len(marker)
                        hit_kind = "think"

                strip_markers = (
                    tuple(m for m in _ANSWER_STRIP_MARKERS if m.startswith("<"))
                    if self._direct_answer_mode
                    else _ANSWER_STRIP_MARKERS
                )
                for marker in strip_markers:
                    idx = low.find(marker)
                    if idx != -1 and (hit_pos == -1 or idx < hit_pos):
                        hit_pos = idx
                        hit_len = len(marker)
                        hit_kind = "strip"

                if hit_pos != -1:
                    if hit_pos > 0:
                        ans_out.append(self._buf[:hit_pos])
                        self._has_emitted_answer = True
                    self._buf = self._buf[hit_pos + hit_len :]
                    if hit_kind == "think":
                        if self._has_emitted_think:
                            think_out.append("\n")
                        self._state = "think"
                    continue

                if final:
                    if self._buf:
                        cleaned = _MUSE_SPECIAL_TOKEN_RE.sub("", self._buf)
                        cleaned = _CONTROL_TAG_RE.sub("", cleaned)
                        if cleaned:
                            ans_out.append(cleaned)
                            self._has_emitted_answer = True
                    self._buf = ""
                    break

                answer_watch = (
                    "<think>",
                    "<|start|>assistant to=self<|message|>",
                    "<|start|>to=self<|message|>",
                    "<|start|>thought<|message|>",
                ) + strip_markers
                hold = _longest_marker_prefix_tail(self._buf, answer_watch)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    ans_out.append(self._buf[:emit_len])
                    self._has_emitted_answer = True
                    self._buf = self._buf[emit_len:]
                break

        return "".join(think_out), "".join(ans_out)


_SENTENCE_BOUNDARY_RE = re.compile(r"(?:[.!?](?:\s+|\n)|\n)")


class SentenceStreamChunker:
    """Flushes complete spoken sentences once `>= min_chars` for low-latency streaming TTS."""

    def __init__(self, *, min_chars: int = 24) -> None:
        self.min_chars = max(1, int(min_chars))
        self._buf: str = ""

    def push(self, delta: str) -> List[str]:
        if not delta:
            return []
        self._buf += str(delta)
        ready: List[str] = []
        while self._buf:
            cut_idx: int = -1
            for m in _SENTENCE_BOUNDARY_RE.finditer(self._buf):
                end_pos = m.end()
                cand = self._buf[:end_pos].strip()
                if len(cand) >= self.min_chars:
                    cut_idx = end_pos
                    break
            if cut_idx == -1:
                break
            sent = self._buf[:cut_idx].strip()
            self._buf = self._buf[cut_idx:].lstrip()
            if sent:
                ready.append(sent)
        return ready

    def flush(self) -> List[str]:
        rem = self._buf.strip()
        self._buf = ""
        return [rem] if rem else []


def normalize_for_speech(text: str) -> str:
    """Convert raw operational/technical `<say>` text into natural spoken English.

    Guarantees:
      - Pure deterministic Python (zero network / ML dependencies)
      - Strips `<think>` blocks, control markup (`[urgent]`, `<say>`, `<WAIT>`),
        markdown (`**`, `*`, `` ` ``, links, stage directions, square brackets)
      - Expands file paths (`ci/pr_812_policy.yaml` -> `the PR 812 policy file`)
      - Expands structured codes (`cap-rk12-r125` -> `profile cap R K 12 revision 125`)
      - Expands git hashes (`aee0630` -> `commit A E E zero 6 3 zero`)
      - Expands `snake_case` and `key=value` bindings
      - Removes bare ASCII hyphens that trigger mid-word pauses in streaming TTS
    """
    _think, visible = split_think_and_say(text)
    s = visible.strip()
    if not s:
        return ""

    # 1. Strip control tags, fenced code markers, markdown links, backticks, emphasis, brackets
    s = _CONTROL_TAG_RE.sub(" ", s)
    s = _BRACKET_CONTROL_RE.sub(" ", s)
    s = re.sub(r"```[a-zA-Z0-9_-]*\n?([\s\S]*?)```", r" \1 ", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"__([^_]+)__", r"\1", s)
    s = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", s)
    s = re.sub(r"^\s*#{1,6}\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*\([a-zA-Z\s-]{2,24}\)\s*", "", s)
    s = s.replace("[", "").replace("]", "")

    # 2. Expand `key=value` bindings before splitting identifiers
    s = _KEY_EQ_VAL_RE.sub(lambda m: f"{m.group(1)}, {m.group(2)},", s)

    # 3. Expand file paths with known extensions
    s = _FILE_EXT_RE.sub(_normalize_file_path, s)

    # 4. Expand structured profile/config codes (`cap-rk12-r125`, `track-pr812-r125`, etc.)
    s = _STRUCTURED_CODE_RE.sub(_normalize_structured_code, s)

    # 5. Expand explicit `commit <hex>` and standalone 7-char git commit hashes
    s = _COMMIT_WITH_WORD_RE.sub(lambda m: f"commit {_spell_hex(m.group(2))}", s)
    s = _STANDALONE_HEX7_RE.sub(lambda m: f"commit {_spell_hex(m.group(0))}", s)

    # 6. Expand hyphenated resource IDs (`PR-812`, `rack-12`, `build-501`, `arc-71`)
    s = _RESOURCE_ID_RE.sub(_normalize_resource_id, s)

    # 7. Expand `snake_case` identifiers (`merge_queue_track` -> `merge queue track`)
    s = _SNAKE_CASE_RE.sub(_normalize_snake_case, s)

    # 8. Replace em-dashes and en-dashes with clean short comma pauses
    s = re.sub(r"\s*[\u2014\u2013]\s*", ", ", s)

    # 9. Replace remaining word-internal hyphens (`steady-state`, `sign-off`, `on-call`)
    s = re.sub(r"(?<=[A-Za-z0-9])-(?=[A-Za-z0-9])", " ", s)

    # 9b. Expand millisecond durations (`400ms` -> `400 milliseconds`, `1ms` -> `1 millisecond`)
    s = _MILLISECONDS_RE.sub(_normalize_milliseconds, s)

    # 10. Deduplicate accidental adjacent repeated labels
    s = re.sub(
        r"\b(tier|track|slot|tag|pool|lease|realm|ring|branch|profile|commit)\s+\1\b",
        r"\1",
        s,
        flags=re.IGNORECASE,
    )

    # 11. Clean up redundant punctuation & whitespace
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r",\s*([.;:!?])", r"\1", s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def normalize_say_stream_chunks(text: str, *, max_clause_chars: int = 160) -> List[str]:
    """Normalize `<say>` text and split cleanly into streaming TTS clauses."""
    spoken = normalize_for_speech(text)
    if not spoken:
        return []
    limit = max(32, int(max_clause_chars))
    sentences = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+", spoken) if seg.strip()]
    chunks: List[str] = []
    for sent in sentences:
        if len(sent) <= limit:
            chunks.append(sent)
            continue
        clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+", sent) if c.strip()]
        buf = ""
        for clause in clauses:
            cand = f"{buf} {clause}".strip() if buf else clause
            if len(cand) <= limit:
                buf = cand
            else:
                if buf:
                    chunks.append(buf)
                buf = clause
        if buf:
            chunks.append(buf)
    return chunks


__all__ = [
    "PROFILE_PREFIX_MAP",
    "SPELL_ACRONYMS",
    "StreamingThoughtAnswerParser",
    "SentenceStreamChunker",
    "split_think_and_say",
    "normalize_for_speech",
    "normalize_say_stream_chunks",
]
