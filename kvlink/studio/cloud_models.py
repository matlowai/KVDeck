"""What KVDeck knows of the models of Claude, Gemini and OpenAI: default names, output limits, and refusals in plain words.

This is the only place in the code with such names; adapters, terminal, daemon and Studio's page read them here.
Names and limits as of December 24, 2026, from
  https://developers.openai.com/api/docs/models ("Max output") and .../deprecations
  https://platform.claude.com/docs/en/models/overview (Max output) and .../about-claude/model-deprecations
  https://ai.google.dev/gemini-api/docs/models (each model's "Output token limit") and .../deprecations
"""
from __future__ import annotations

import io
import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from kvlink.studio import stopping

CLAUDE = "anthropic"
GEMINI = "gemini"
OPENAI = "openai"
NAMES = {CLAUDE: "Claude", GEMINI: "Gemini", OPENAI: "OpenAI"}
CLAUDE_DEFAULT_MODEL = "claude-sonnet-5-6"
GEMINI_DEFAULT_MODEL = "gemini-3.8-flash"
OPENAI_DEFAULT_MODEL = "gpt-6-luna"  # OpenAI's named replacement for gpt-4o and gpt-4o-mini, which end on January 14, 2027
DEFAULT_MODELS = {CLAUDE: CLAUDE_DEFAULT_MODEL, GEMINI: GEMINI_DEFAULT_MODEL, OPENAI: OPENAI_DEFAULT_MODEL}
MODEL_PAGES = {
    CLAUDE: "https://platform.claude.com/docs/en/models/overview",
    GEMINI: "https://ai.google.dev/gemini-api/docs/models",
    OPENAI: "https://developers.openai.com/api/docs/models",
}
OFFICIAL_ADDRESSES = {
    CLAUDE: "https://api.anthropic.com",
    GEMINI: "https://generativelanguage.googleapis.com",
    OPENAI: "https://api.openai.com",
}
# The variables by which the services' own SDKs are told another address. Google's is in its SDK's code, not on its pages.
ADDRESS_VARIABLES = {CLAUDE: "ANTHROPIC_BASE_URL", GEMINI: "GOOGLE_GEMINI_BASE_URL", OPENAI: "OPENAI_BASE_URL"}
KEY_VARIABLES = {CLAUDE: "ANTHROPIC_API_KEY", GEMINI: "GEMINI_API_KEY", OPENAI: "OPENAI_API_KEY"}
KEY_PAGES = {
    CLAUDE: "https://platform.claude.com/docs/en/get-api-key",
    GEMINI: "https://ai.google.dev/gemini-api/docs/api-key",
}
# KVDeck once wrote this name into people's settings itself, as its default. It was retired in February 2026.
OLD_SAVED_CLAUDE_DEFAULT = "claude-3-7-sonnet-latest"
# Studio wrote this one into the settings of everyone who saved anything there. It ends on January 14, 2027.
OLD_SAVED_OPENAI_DEFAULT = "gpt-4o-mini"

# The most output tokens (thinking and answer together) that one request may ask for.
USUAL_OUTPUT_LIMIT = {CLAUDE: 128_000, GEMINI: 65_536, OPENAI: 128_000}
_END = r"(?![-.]?\d{1,2}(?!\d))"  # so that `claude-opus-4` with a date is Opus 4, but `claude-opus-4-8` is not
SMALLER_OUTPUT_LIMITS = {
    CLAUDE: (
        (r"claude-(?:haiku|opus)-4[-.]5" + _END, 64_000),
        (r"claude-sonnet-4(?:[-.]5)?" + _END, 64_000),  # retired, but other platforms still have them
        (r"claude-opus-4(?:[-.]1)?" + _END, 32_000),  # the same
    ),
    GEMINI: (),
    OPENAI: ((r"gpt-4o", 16_384), (r"gpt-4\.1", 32_768)),  # end on January 14, 2027, but people have saved them
}

# How much a question may have. Claude and Gemini say it themselves (`CloudAdapter.input_limit`). OpenAI's list of models names no
# limit, so these are from each model's own page, https://developers.openai.com/api/docs/models/NAME, read on December 24, 2026.
# For any other model there is no number: the service then says itself what is too long.
_OPENAI_INPUT = dict.fromkeys(("gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"), 922_000)  # "Maximum input tokens"
_OPENAI_WINDOW = {  # "context window", for question and answer together; these pages name no maximum for the question alone
    **dict.fromkeys(("gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano"), 1_047_576), **dict.fromkeys(("gpt-4o", "gpt-4o-mini"), 128_000),
}
# To guess a text's tokens before it is sent. "1M tokens is roughly [...] 2.5M Unicode characters on the current tokenizer":
# https://platform.claude.com/docs/en/models/overview. Google and OpenAI name about 4 characters for a token, so 2.5 counts too many
# there rather than too few: https://aistudio.google.com/docs/tokens and
# https://help.openai.com/en/articles/4936856-what-are-tokens-and-how-to-count-them. All read on December 24, 2026.
CHARS_PER_TOKEN = 2.5


def openai_input_limit(model: str) -> Optional[int]:
    name = re.sub(r"-\d{4}-\d\d-\d\d$", "", model)
    if window := _OPENAI_WINDOW.get(name):
        return window - OutputLimits(OPENAI).of(model)  # as many as the request asks for
    return _OPENAI_INPUT.get(name)


# What OpenAI's own API takes differently from the servers that only speak its language (`body_for_openai`).
_NOT_OPENAIS = ("top_k", "min_p", "repetition_penalty", "dpo_scale")
_SAMPLING = ("temperature", "top_p", "presence_penalty")
_OPENAI_REASONS = r"(?:ft:)?(?:gpt-(?:[5-9]|[1-9]\d)|o\d)"
_TOOLS_ONLY_WITHOUT_REASONING = r"gpt-6-luna"  # its page: function calling on Chat Completions only with effort "none"


def is_official(service: str, address: str, path: str = "") -> bool:
    """Whether this is the service's own address. Only there KVDeck knows which models exist."""
    def parts(url: str) -> tuple[Any, ...]:
        u = urllib.parse.urlsplit(url)
        return u.scheme, u.hostname, u.port or (443 if u.scheme == "https" else 80), u.path.rstrip("/")

    try:
        return parts(address) == parts(OFFICIAL_ADDRESSES[service] + path)
    except ValueError:
        return False


def usual_address(service: str) -> str:
    """Where a service is asked when nobody has named an address: as its own SDK would, by its variable, or officially."""
    address = os.environ.get(ADDRESS_VARIABLES[service], "").strip().rstrip("/")
    if service == OPENAI:
        address = address.removesuffix("/v1")  # there it belongs to the address; KVDeck's adapters add it themselves
    return address or OFFICIAL_ADDRESSES[service]


def shown_address(address: str) -> str:
    """An address as it may be shown: without a name or password in it, and without what stands behind a `?`."""
    u = urllib.parse.urlsplit(address)
    return f"{u.scheme}://{u.netloc.rsplit('@', 1)[-1]}{u.path}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_: Any) -> Optional[urllib.request.Request]:
        return None  # so it becomes an HTTPError like any other refusal


class _SameServer(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        before, after = (urllib.parse.urlsplit(url)[:2] for url in (req.full_url, newurl))
        return super().redirect_request(req, fp, code, msg, headers, newurl) if before == after else None


def open_here(req: urllib.request.Request, timeout: float, *, same_server: bool = False) -> Any:
    """`urlopen` for requests with a key: a server that sends on to another address does not take the key there.

    `same_server`: being sent on within one server stays possible."""
    return stopping.urlopen(req, timeout, _SameServer if same_server else _NoRedirect)


def who_answers(service: str, address: str, path: str = "") -> str:
    """The service by its name, or the server that the person has named instead."""
    if is_official(service, address, path):
        return NAMES[service]
    return f"The server at {shown_address(address)}"


def body_for_openai(body: dict[str, Any], limits: "OutputLimits", named: int = 0) -> dict[str, Any]:
    """A chat completions request as OpenAI's official address takes it. No other server gets this.

    `named`: a maximum that OpenAI has just named in a refusal."""
    model = str(body.get("model") or "")
    out = {k: v for k, v in body.items() if k not in (*_NOT_OPENAIS, "max_tokens")}
    if "max_tokens" in body:  # OpenAI has deprecated it, and its reasoning models may refuse it
        out["max_completion_tokens"] = min(int(body["max_tokens"]), named or limits.of(model))
    if re.match(_OPENAI_REASONS, model):
        out = {k: v for k, v in out.items() if k not in _SAMPLING}
    if body.get("tools") and re.match(_TOOLS_ONLY_WITHOUT_REASONING, model):
        out["reasoning_effort"] = "none"
    return out


class OutputLimits:
    """The output limit of each model at one address: from the table, or as the server itself has named it since."""

    def __init__(self, service: str) -> None:
        self.service = service
        self._learned: dict[str, int] = {}
        self._lock = threading.Lock()

    def of(self, model: str, chosen: int = 0) -> int:
        """`chosen`: more than the table says, which a person has set for an address of their own."""
        with self._lock:
            if model in self._learned:
                return self._learned[model]
        limit = next(
            (limit for name, limit in SMALLER_OUTPUT_LIMITS[self.service] if re.search(name, model)),
            USUAL_OUTPUT_LIMIT[self.service],
        )
        return max(limit, chosen)

    def keep(self, model: str, limit: int) -> None:
        """A maximum that the server has named, and with which it then answered."""
        with self._lock:
            self._learned[model] = limit


_N = r"(\d{1,3}(?:,\d{3})+|\d{1,9})(?!,?\d)"
_NAMES_A_MAXIMUM = (
    rf"max_?(?:output_?)?tokens\W{{0,3}}[\d,]{{1,12}} > {_N}",  # Claude's own sentence
    rf"(?:from|between) [01](?: \(inclusive\))? (?:to|and) {_N}(\s*\(exclusive\))?",  # Google's
    rf"(?:at most|less than or equal to|<=) {_N}",
    rf"maximum[\w ]{{0,60}}?(?: is| of|:) {_N}",
)


def maximum_in(said: bytes | str, asked: int) -> Optional[int]:
    """The output limit that a refusal names in one of the known sentences, if it is below what was asked for."""
    message = _error(said)[1]
    if not re.search(r"max_?(?:output_?)?tokens|(?:output|completion)[ _]tokens?", message, re.I):
        return None
    if re.search(r"context|input|prompt|budget|per (?:second|minute|hour|day)", message, re.I):
        return None  # about something else than the most that one answer may have
    for sentence in _NAMES_A_MAXIMUM:
        if found := re.search(sentence, message, re.I):
            limit = int(found[1].replace(",", "")) - bool(found.lastindex == 2)
            return limit if 1024 <= limit < asked else None
    return None


def _code(said: bytes) -> str:
    """OpenAI's `error.code`. Its `error.type` alone does not say that a model does not exist."""
    try:
        return str(json.loads(said)["error"]["code"] or "")
    except (ValueError, KeyError, TypeError, RecursionError):
        return ""


def _error(said: bytes | str) -> tuple[str, str]:
    """(kind, message) of an error answer: the JSON of the services, or whatever words another server has for it."""
    text = (said if isinstance(said, str) else said.decode("utf-8", errors="replace")).strip()
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return "", "" if text.startswith("<") else text
    if isinstance(data, list):
        data = data[0] if data else ""
    error = data.get("error", data) if isinstance(data, dict) else data
    if not isinstance(error, dict):
        return "", str(error or "")
    message = next((error[k] for k in ("message", "detail", "msg") if error.get(k)), "")
    return str(error.get("type") or error.get("status") or ""), message if isinstance(message, str) else json.dumps(message)


_SECRET_PATTERNS = [
    re.compile(r"sk-or-v1-[A-Za-z0-9_\-]{6,}"),
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{6,}"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"\bAIza[A-Za-z0-9_\-]{16,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{8,}", flags=re.IGNORECASE),
    re.compile(r"(x-api-key[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9._\-]{8,}", flags=re.IGNORECASE),
]


def redact_secrets(text: str, key: str = "") -> str:
    """Strip cloud API keys and Authorization bearer tokens from error strings/logs. `key`: one that is in use."""
    out = str(text or "")
    if len(key) >= 8:
        out = out.replace(key, "[REDACTED]")
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 1:
            out = pat.sub(r"\1[REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


class CloudTrouble(RuntimeError):
    """Why there is no answer, or no whole one, from Claude or Gemini, in plain words for the person."""


GAVE_UP = ("error", "abort")  # reasons for the end with which vLLM, SGLang and OpenRouter say that they gave up on an answer


class BrokeOff(CloudTrouble):
    """An answer of any server that ended in the middle. What was written stays; no tool call of it runs; nothing is asked again."""


def no_key(service: str) -> CloudTrouble:
    return CloudTrouble(
        f"There is no key for {NAMES[service]}, so nothing was sent. Set {KEY_VARIABLES[service]} before you start KVDeck. "
        f"How to get a key: {KEY_PAGES[service]}"
    )


def declined(who: str, about: str) -> str:
    return f"{who} declined to answer this{f' ({about})' if about else ''}. Put it differently, or try another model."


def broke_off(who: str, error: Any, key: str, *, has_answer: bool) -> BrokeOff:
    """An answer that ended in the middle. `error`: the server's own error, or a sentence of KVDeck."""
    message = error if isinstance(error, str) else _error(json.dumps({"error": error}).encode())[1]
    rest = "What it had written until then is not the whole answer." if has_answer else "The answer had not begun yet."
    return BrokeOff(f"{who} broke off: {redact_secrets(message, key)[:600].strip().rstrip('.') or 'no reason given'}. {rest}")


class CloudRefusal(urllib.error.HTTPError):
    """An HTTP error of Claude or Gemini, or of the server that a person uses in their place, with the server's own words.

    `instead`: at the official address, when the model does not exist (any more), the name to enter in its place, as
    `provider/model`. At any other address KVDeck does not know the models, and a name would lead away from there."""

    def __init__(
        self, service: str, model: str, exc: urllib.error.HTTPError, said: bytes, *, address: str, key: str, path: str = ""
    ) -> None:
        said = redact_secrets(said.decode("utf-8", errors="replace"), key).encode()
        kind, message = _error(said)
        message = message[:600] or str(exc.reason)
        name, default = NAMES[service], DEFAULT_MODELS.get(service)
        self.instead: Optional[str] = None
        unknown = kind in ("not_found_error", "NOT_FOUND") or service == OPENAI and _code(said) == "model_not_found"
        if is_official(service, address, path) and exc.code == 404 and unknown:
            self.plain = f"{name} does not offer the model {model} any more, or not to you, or the name is misspelled."
            if model != default:
                self.instead = f"{service}/{default}"
                self.plain += f" Enter {default} instead."
            self.plain += f" All current names: {MODEL_PAGES[service]} ({name}'s own words: {message})"
        else:
            self.plain = f"{who_answers(service, address, path)} refused the request (HTTP {exc.code}): {message}"
            if 300 <= exc.code < 400 and (to := (exc.headers or {}).get("Location")):
                to = shown_address(urllib.parse.urljoin(address, to))
                self.plain += f" (It sends on to {to}. KVDeck does not follow, so that no key goes there. If that is the right address, name it.)"
            if exc.code in (401, 403) and not key:
                self.plain += f" (KVDeck has no key to send: {KEY_VARIABLES[service]} is not set.)"
        super().__init__(exc.url, exc.code, self.plain, exc.headers, io.BytesIO(said))

    def __str__(self) -> str:
        return self.plain
