"""Which models a connected account can use, as Claude, Gemini or OpenAI itself lists them.

The list is kept, also over a restart, and asked for again when it is needed and an hour old: it is only asked for when somebody opens
the menu or needs a name, so a new model is there the same day, and a morning's work with the menu makes a few requests, not hundreds.
Nothing but the key goes there. How each service lists, read on December 24, 2026:
  Claude   https://platform.claude.com/docs/en/api/models/list: newest first, pages by `after_id`; `display_name`, `line`, `created_at`,
           `lifecycle`, `retires_at`
  Gemini   https://aistudio.google.com/api-reference/models for the fields; pages by `pageToken` (googleapis, model_service.proto).
           There is no date, and the order is not described
  OpenAI   https://developers.openai.com/api/reference/resources/models/methods/list: newest first, pages by `after`; `created` and
           `shutdown_date`, but no display name, no line, and nothing about what a model can do
  OpenRouter  https://openrouter.ai/docs/guides/overview/models: `created`, `context_length`, `top_provider.max_completion_tokens`,
           `supported_parameters`, `pricing`, `expiration_date`. Only models that answer in text, all of them at once, and it is asked
           without the key, which its pages do not need for this
"""
from __future__ import annotations

import datetime
import hashlib
import http.client
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

from kvlink.studio.cloud_models import (
    CLAUDE, DEFAULT_MODELS, GEMINI, NAMES, NO_CHAT, OPENAI, OPENROUTER, SUCCESSORS, _error, is_official, open_here, redact_secrets, who_answers,
)

OLD_AFTER_S = 3600
ONE_PAGE_S, ALL_PAGES_S = 10.0, 30.0  # for a service that hangs, or a server that sends page after page for ever


def kept_file() -> Path:
    return Path.home() / ".config" / "kvdeck" / "cloud_models.json"


def _pages(service: str, address: str, key: str) -> Iterator[Mapping[str, Any]]:
    path, headers, asked = {
        CLAUDE: ("/v1/models", {"x-api-key": key, "anthropic-version": "2026-10-21"}, {"limit": "1000"}),
        GEMINI: ("/v1beta/models", {"x-goog-api-key": key}, {"pageSize": "1000"}),
        OPENAI: ("/v1/models", {"Authorization": f"Bearer {key}"}, {}),
        OPENROUTER: ("/v1/models", {}, {}),
    }[service]
    until, seen = time.monotonic() + ALL_PAGES_S, set()
    while True:
        query = f"?{urllib.parse.urlencode(asked)}" if asked else ""
        with open_here(urllib.request.Request(f"{address.rstrip('/')}{path}{query}", headers={"Accept": "application/json", **headers}), ONE_PAGE_S) as resp:
            page = json.loads(resp.read())
        if not isinstance(page, dict) or not isinstance(page.get("models" if service == GEMINI else "data"), list):
            if page != {}:  # Google leaves an empty list out
                raise ValueError("the answer is not a list of models")
        yield page
        if service == GEMINI:
            word, after = "pageToken", page.get("nextPageToken")
        else:
            word, after = "after_id" if service == CLAUDE else "after", (page.get("last_id") or "nothing") if page.get("has_more") else None
        if not after:
            return
        if after in ("nothing", *seen) or time.monotonic() > until:
            raise ValueError("the list did not come to an end")
        seen.add(after)
        asked[word] = str(after)


def _day(when: Any) -> str:
    return found[0] if (found := re.match(r"\d{4}-\d\d-\d\d", str(when or ""))) else ""


def _claudes(m: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    if m.get("lifecycle") == "retired":
        return None
    day = _day(m.get("created_at"))
    return {"id": m["id"], "name": m.get("display_name"), "line": m.get("line"), "since": "" if day < "1980" else str(m["created_at"]),  # "may be [...] an epoch value"
            "ends": _day(m.get("retires_at")), "ending": m.get("lifecycle") == "deprecated"}


def _googles(m: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    if "generateContent" not in (m.get("supportedGenerationMethods") or ["generateContent"]):
        return None
    return {"id": str(m["name"]).removeprefix("models/"), "name": m.get("displayName")}


def _openais(m: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    since = datetime.datetime.fromtimestamp(int(m.get("created") or 0), datetime.timezone.utc).isoformat() if m.get("created") else ""
    return {"id": m["id"], "since": since, "ends": _day(m.get("shutdown_date")), "ending": bool(m.get("shutdown_date"))}


_OF_OPENROUTER = ("id", "name", "created", "context_length", "top_provider", "supported_parameters", "pricing", "expiration_date")
_COSTS = ("prompt", "completion", "request", "internal_reasoning", "input_cache_read", "input_cache_write")  # what a question in text can cost


def is_free(pricing: Any) -> bool:
    """Whether a model costs nothing by OpenRouter's own prices: "An explicit value of "0" means that price is free." Its name says nothing."""
    if not isinstance(pricing, dict) or pricing.get("overrides"):  # other prices at certain hours or lengths
        return False
    try:
        return all(float(pricing[k]) == 0 for k in _COSTS if k in ("prompt", "completion") or pricing.get(k) is not None)
    except (KeyError, TypeError, ValueError):
        return False


def openrouters_limits(m: Mapping[str, Any]) -> tuple[int, int]:
    """(context, most output) in tokens as OpenRouter lists them for a model. 0: it does not say."""
    top = m.get("top_provider")
    window, most = m.get("context_length"), top.get("max_completion_tokens") if isinstance(top, dict) else None
    return tuple(int(n) if isinstance(n, (int, float)) and n > 0 else 0 for n in (window, most))  # type: ignore[return-value]


def takes(m: Mapping[str, Any], parameter: str) -> bool:
    """Whether OpenRouter lists this parameter for the model, such as `tools`."""
    return parameter in (m.get("supported_parameters") or ())


_SNAPSHOT = re.compile(r"-(?:\d{4}-\d\d-\d\d|\d\d-\d{4}|\d{8}|\d{3,4})$")
_FAMILY = re.compile(r"(gpt|o|gemini|gemma)-?(\d+(?:\.\d+)?)o?(?:-(.+))?$")


def undated(name: str) -> str:
    """`claude-haiku-4-5-20251001` without its date, which is the same model's other name."""
    return _SNAPSHOT.sub("", name)


def _by_name(name: str) -> tuple[str, Optional[float]]:
    """(line, version) as the name has them: `gemini-9.1-flash` is version 9.1 of the line `gemini-flash`."""
    found = _FAMILY.match(undated(name))
    if not found:
        return name, None
    rest = (found[3] or "").replace("-preview", "").removesuffix("preview").strip("-")
    return f"{found[1]}-{rest}".rstrip("-"), float(found[2])


def in_order(service: str, models: list[dict[str, Any]], *, official: bool = True) -> list[dict[str, Any]]:
    """The newest of each line first (`first`), then the others, each part from new to old. `rank` counts all of them from new to old.

    Claude names the line and the day, OpenAI only the day, Google neither: there the rest is read from the name. A Gemini model whose name
    has no version stands before those that have one, because nothing says how old it is and a new one must not be hidden. A model that
    ends, a dated copy of a listed one and a name that moves (`-latest`) are never the first of a line."""
    if service == OPENAI and not official:  # any server that speaks its language: nobody knows its names
        return [{**m, "first": True, "rank": rank} for rank, m in enumerate(models)]
    listed = {m["id"] for m in models}
    if service == GEMINI:
        version = {m["id"]: _by_name(m["id"])[1] for m in models}
        models = sorted(models, key=lambda m: (m["id"].endswith("-latest"), not m["id"].startswith("gemini"), -(version[m["id"]] or 1e9)))
    else:
        models = sorted(models, key=lambda m: m.get("since") or "", reverse=True)
    lines, first, others = set(), [], []
    for rank, m in enumerate(models):
        m = {**m, "rank": rank}
        line = (m.get("line") or m["id"]) if service == CLAUDE else _by_name(m["id"])[0]
        plain = undated(m["id"])
        passing = m.get("ending") or m["id"] in SUCCESSORS[service] or m["id"].endswith("-latest") or plain != m["id"] and plain in listed
        if passing or line in lines:
            others.append(m)
        else:
            lines.add(line)
            first.append({**m, "first": True})
    return first + others


def ask(service: str, address: str, key: str) -> dict[str, Any]:
    """The list as the service gives it now. `left_out`: its models that cannot answer in a chat."""
    if service == OPENROUTER:  # as it is, without the long descriptions; the newest first
        found = {m["id"]: {k: m[k] for k in _OF_OPENROUTER if m.get(k) is not None}
                 for page in _pages(service, address, key) for m in page["data"] if isinstance(m, dict) and m.get("id") and isinstance(m["id"], str)}
        return {"at": time.time(), "left_out": [], "models": sorted(found.values(), key=lambda m: -float(m.get("created") or 0))}
    official, read = is_official(service, address), {CLAUDE: _claudes, GEMINI: _googles, OPENAI: _openais}[service]
    models, left_out = {}, []
    for page in _pages(service, address, key):
        for m in page.get("models" if service == GEMINI else "data") or ():
            if not isinstance(m, dict) or not (m.get("id") or m.get("name")):
                continue
            one = read(m)
            # The name of a fine-tuned model has its base in front, and behind it words of the person's own.
            base = one and (one["id"].split(":")[1] if one["id"].startswith("ft:") and ":" in one["id"][3:] else one["id"])
            if one is None or (official or service != OPENAI) and re.search(NO_CHAT[service], base):
                left_out.append(str(m.get("id") or m["name"]).removeprefix("models/"))
            else:
                models[one["id"]] = {k: v if isinstance(v, bool) else str(v) for k, v in one.items() if v}
    return {"at": time.time(), "left_out": left_out, "models": in_order(service, list(models.values()), official=official)}


def _in_words(service: str, address: str, key: str, exc: Exception) -> str:
    who = who_answers(service, address)
    if isinstance(exc, urllib.error.HTTPError):
        try:
            said = _error(exc.read())[1]
        except (OSError, http.client.HTTPException):
            said = ""
        why = f"{who} answered HTTP {exc.code}{f': {said[:300]}' if said else ''}"
    elif isinstance(exc, OSError):
        reason = re.sub(r"^\[Errno -?[0-9]+\] ", "", str(getattr(exc, "reason", exc)))
        why = f"{who} could not be reached: {reason}"
    else:
        why = f"{who}: {exc}"
    return redact_secrets(why, key).strip().rstrip(".")


class Lists:
    """The lists that are kept, one for each service, and only for the account and the address that they came from."""

    def __init__(self, file: Optional[Path] = None) -> None:
        self.file = file or kept_file()
        self._lock = threading.Lock()
        self._asking = {service: threading.Lock() for service in NAMES}
        self._trouble: dict[str, tuple[str, str]] = {}
        self._unwritten: dict[str, Any] = {}  # lists that the disk did not take; the next one that it takes brings them along

    @staticmethod
    def _account(service: str, address: str, key: str) -> str:
        """Tells one key from another without being one."""
        return hashlib.sha256(f"{service}\n{address}\n{key}".encode()).hexdigest()[:16]

    def _read(self) -> dict[str, Any]:
        try:
            kept = json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            kept = {}
        return {**({s: v for s, v in kept.items() if isinstance(v, dict) and isinstance(v.get("models"), list)} if isinstance(kept, dict) else {}), **self._unwritten}

    def kept(self, service: str, address: str, key: str) -> dict[str, Any]:
        """What is known without asking: `models` may be empty, `trouble` says why the last asking has failed."""
        account = self._account(service, address, key)
        with self._lock:
            found, trouble = self._read().get(service) or {}, self._trouble.get(service, ("", ""))
        if found.get("account") != account:
            found = {}
        models = [m for m in found.get("models") or () if isinstance(m, dict) and isinstance(m.get("id"), str)]
        return {"models": models, "at": float(found.get("at") or 0), "left_out": list(found.get("left_out") or ()),
                "trouble": trouble[1] if trouble[0] == account else ""}

    def now(self, service: str, address: str, key: str, *, again: bool = False) -> dict[str, Any]:
        """The kept list, or a new one if that is old or `again` is wanted. It never raises: `trouble` says why a list could not be read."""
        with self._asking[service]:  # two pages that ask at once get one answer
            kept, account = self.kept(service, address, key), self._account(service, address, key)
            if not again and kept["models"] and 0 <= time.time() - kept["at"] < OLD_AFTER_S:
                return kept
            try:
                new = {"account": account, **ask(service, address, key)}
            except (http.client.HTTPException, OSError, TypeError, ValueError, KeyError, RecursionError) as exc:
                with self._lock:
                    self._trouble[service] = (account, _in_words(service, address, key, exc))
            else:
                with self._lock:
                    self._trouble.pop(service, None)
                    self._unwritten[service] = new
                    self._write(self._read())
            return self.kept(service, address, key)

    def _write(self, lists: Mapping[str, Any]) -> None:
        from kvlink.studio.cloud_providers import _atomic_write_0600

        try:
            _atomic_write_0600(self.file, (json.dumps(lists, indent=1) + "\n").encode())
            self._unwritten.clear()
        except OSError:
            pass  # after a restart it is asked for again


def successor(service: str, model: str, listed: Any) -> str:
    """The model that the maker's page names in place of one that is gone, if the service has it. Empty: nobody names one."""
    seen = set()
    while model in SUCCESSORS[service] and model not in seen:
        seen.add(model)
        model = SUCCESSORS[service][model]
        if model in listed:
            return model
    return ""


def kept_first(service: str, address: str, key: str) -> str:
    """The first model of the kept list. Nobody is asked."""
    return next((m["id"] for m in Lists().kept(service, address, key)["models"]), "")


def preset(service: str, address: str, key: str, lists: Optional[Lists] = None) -> tuple[str, str]:
    """(model, sentence) where a name is needed and the person has named none: the first one of the menu, which is the newest model that has
    no announced end. The sentence says which one it is and why. If the list cannot be read, the name that KVDeck knew before."""
    known = DEFAULT_MODELS[service] if is_official(service, address) or service != OPENAI else ""
    if not key:
        return known, ""  # there will be no answer either, and that will be said
    found = (lists or Lists()).now(service, address, key)
    who = who_answers(service, address).replace("The server", "the server")
    if found["models"]:
        model = found["models"][0]["id"]
        by_age = is_official(service, address) or service != OPENAI
        return model, f"No model was named, so {model} answers: the {'newest' if by_age else 'first'} one, as far as the list of models of {who} tells."
    if not known:
        return "", ""
    why = found["trouble"] or f"{who} lists no model that can chat"
    return known, f"No model was named, and the list of models of {who} could not be read ({why}). {known} is asked, a name that KVDeck knew before."
