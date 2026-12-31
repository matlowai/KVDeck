"""The keys that the person has given KVDeck for connected MCP servers, to keep them out of what a model reads: of commands, terminals, connected
tools, and files that a command of the model has written. They stand in KVDeck's lists of servers: in headers, in the surroundings of a program (`env`),
in its words (`--api-key abc`) and in an address (`https://user:key@host`, `?token=abc`, `/s/abc/mcp`).

No question comes with it, and it hangs on the switch `hide_secret_files`. A value is taken out wherever it stands if it looks like a key, or is called one
and is no ordinary word. An ordinary word (`API_KEY=kubernetes`) goes only where it stands behind its name: alone it stands in many texts. What says
nothing stays: `true`, `8080`, the name of a user, a place on the disk, a model. By text, as with all keys: a program that cuts or disguises one is not noticed.
"""
from __future__ import annotations

import base64
import contextlib
import functools
import json
import os
import re
import shlex
import urllib.parse
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, NamedTuple

from kvlink.studio.cuts import state_folder
from kvlink.studio.key_texts import _CALLED_SECRET, _LIKE_A_KEY, _ORDINARY, _PIN, _PLAIN, _USUAL, NOT_SHOWN, between
from kvlink.switches import state_home

# Called like a key, and yet only something about one, or its place: `TOKEN_LIMIT`, `AUTH_USER`, `KEY_FILE`, `KEYCLOAK_REALM`. Only if the value does not look like a key.
_ABOUT = re.compile(r"(?:mode|type|backend|provider|strategy|algorithm|alg|store|storage|manager|driver|policy|path|file|dir|user|username|name|email|login|enabled|limit|tokens|size|count|ttl|"
                    r"timeout|expiry|prefix|header|scopes?|realm|audience|issuer|region|zone|model|version|host|port|url|uri|endpoint|ids?|network|cidr|domain|server|registry|arn|env|env[_-]?var|variable)$|"
                    r"keycloak|keyboard|keyword|keyspace|keymap|hotkey|shortcut|monkey|tokenizer|passenger|bypass|compass", re.I)
_NAMES_A_KEY = re.compile(r"(?:key|token|secret|pass|password|passphrase|passwd|pwd|pw|auth|authorization|credentials?|cookie|(?<![a-z])pat)$", re.I)  # `HASHNODE_PAT`, and not `COMPAT`
_NO_WORD = _USUAL | {"true", "false", "null", "none", "yes", "no", "on", "off", "bearer", "basic", "token", "oauth", "default", "admin", "root", "user", "pass", "guest", "test", "demo", "example"}
_KIND = re.compile(r"(?:oauth|sha|md|aes|rsa|hs|rs|es|base|utf-?|v)[\d.]+", re.I)  # `oauth2`, `sha256`
_SCHEME = re.compile(r"(?:bearer|basic|token|digest|negotiate|jwt|oauth|key|api-?key)\s+(\S+)", re.I)
_NAMES_A_HEADER, _TWO_WORDS = re.compile(r"authorization$", re.I), re.compile(r"[A-Za-z][\w-]*\s+(\S+)")  # `Api-Token abc`
_PART = re.compile(r"[A-Za-z][\w .-]*=.*")
_LOGIN = re.compile(r"://([^\s:/@]+):([^\s/@]{3,})@")
_A_VERSION = re.compile(r"(?<![a-z])(?:ref|rev|revision|commit|sha\d*|hash|digest|tag|image|version)(?![a-z])", re.I)  # `GIT_SHA`, and not `INSTAGRAM_...` or `SHARED_...`
_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)
_ONE_WORD = re.compile(r"[\w.=+~-]{16,}")
_PAIR = re.compile(r"(?s)(?:--?)?([A-Za-z_][\w.-]*)(?:=|:\s*)(.+)")
_A_PLACE = re.compile(r"(?:~|\.{0,2})/|[A-Za-z]:[\\/]")
# What stands in the place of a key: `${AUTH_HEADER}`, `$TOKEN`, `{env:TOKEN}`, `<token>`, `sk-xxxxxxxx`, `***`, and what local model servers are given that ask for none.
_A_STAND_IN = re.compile(r"\$?\{\{?[^{}]*\}?\}|\$[A-Z][A-Z0-9_]*|%\w+%|<[^<>]*>|[A-Za-z_-]*?(?:x{4,}|X{4,}|\*{3,}|\.{3,})[A-Za-z_.*-]*")
_NO_KEY_ASKED = re.compile(r"(?:(?:sk-)?(?:your|no|not|none|dummy|fake|example|placeholder|change|replace|insert|enter|empty|unused|ollama|lm|lmstudio|vllm|localai|llama|sglang)"
                           r"(?:[-_][a-z]+){0,3})")
# `blue-horse`, `dev-key`, and the name of a variable, `E2B_API_KEY`: like one word, only behind its name
_WORDS = re.compile(r"(?=.{1,19}$)[a-z]+(?:[-_][a-z]+){1,3}|[A-Z]+(?:_[A-Z]+)+|[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*_(?:KEY|TOKEN|SECRET|PASSWORD|PAT|HEADER)")
_A_FILE = re.compile(r"(?:[\w-]+/)+[\w-]+\.\w{1,5}")  # `data/2024/list.csv`
# What says which of many it is, and not that somebody may enter: only where the name does not speak of a key
_WHICH = re.compile(r"(?:ids?|name|model|project|team|org|organi[sz]ation|workspace|account|channel|instance|cluster|namespace|bucket|database|db|table|collection|index|dataset|url|uri|host)$", re.I)
_A_SESSION = re.compile(r"sess|(?:^|[_-])sid$", re.I)  # `INSTAGRAM_SESSION_ID`, `?session_id=`: whoever has it is logged in
_SHORT = 12  # signs. A shorter one can stand by chance inside another word


def _before(name: str) -> str:
    """The pattern of what stands before a value: `PASSWORD=`, `"password": "`, or `--password `, also as a list of words. `jane:` of an address stands as it is."""
    if name.endswith(":"):
        return rf"(?<![A-Za-z0-9]){re.escape(name)}"
    scheme = r"(?:(?:bearer|basic|token)\s+)?"
    return rf"(?:(?<![A-Za-z0-9]){re.escape(name)}[\"'\\]*\s{{0,4}}[:=]\s{{0,4}}|--?{re.escape(name)}[\"'\\]*,?\s{{1,12}})[\"'\\]*{scheme}"


class Keys(NamedTuple):
    alone: frozenset[str] = frozenset()  # taken out wherever they stand
    named: frozenset[tuple[str, str]] = frozenset()  # name and value: only where one stands behind the other

    def and_(self, more: "Keys") -> "Keys":
        return Keys(self.alone | more.alone, self.named | more.named)

    def out_of(self, text: str) -> str:
        for key in sorted((k for k in self.alone if k in text), key=len, reverse=True):  # one can stand in another
            text = text.replace(key, NOT_SHOWN) if len(key) >= _SHORT else re.sub(between(key), NOT_SHOWN, text)
        for name, value in self.named:
            if value in text:
                text = re.sub(rf"(?i:{_before(name)}){re.escape(value)}(?![A-Za-z0-9])", lambda m: m[0][:-len(value)] + NOT_SHOWN, text)
        return text

    def in_texts(self, value: Any) -> Any:
        """All texts in an answer without them."""
        if not self.alone and not self.named:
            return value
        if isinstance(value, str):
            return self.out_of(value)
        if isinstance(value, dict):
            return {k: self.in_texts(v) for k, v in value.items()}
        return [self.in_texts(v) for v in value] if isinstance(value, (list, tuple)) else value


NONE = Keys()


def _is_a_place(value: str) -> bool:
    """A path. A key in base64 can begin with `/` too, so one that looks like a key is a path only if its folder is there."""
    if not _A_PLACE.match(value):
        return False
    folder = os.path.dirname(os.path.expanduser(value))
    return not _LIKE_A_KEY.search(value) and bool(_ORDINARY.fullmatch(value) or "\\" in value) or len(folder) > 1 and os.path.isdir(folder)


def _in_address(address: str) -> Iterator[tuple[str, str]]:
    """What stands in an address, with its name."""
    with contextlib.suppress(ValueError):
        parts = urllib.parse.urlsplit(address)
        user, colon, word = parts.netloc.rpartition("@")[0].partition(":")
        yield from (("password", word),) if colon else (("path", user),)  # `https://TOKEN@host`
        for query in (parts.query, parts.fragment):
            yield from (tuple(p.split("=", 1)) for p in query.split("&") if "=" in p)
        yield from (("path", p) for p in parts.path.split("/"))


def _parts(value: str) -> list[str]:
    """`Server=db;User Id=sa;Password=abc`, `host=db password=abc`, `Token token="abc", email="x"`: each for itself. Empty: it is not made of such."""
    parts = [p.strip() for p in value.split(";" if ";" in value else "," if "," in value else None) if p.strip()]
    return parts if len(parts) > 1 and all(map(_PART.fullmatch, parts)) else []


def _in_words(words: Iterable[str]) -> Iterator[tuple[str, str]]:
    """What stands in the words of a command: `--token abc`, `--token=abc`, `-e TOKEN=abc`, `--header "Authorization: Bearer abc"`, `sh -c "TOKEN=abc server"`."""
    before = ""
    for word in map(str, words):
        if _parts(word):
            yield before or "path", word
        elif "://" not in word.split("=", 1)[0] and (pair := _PAIR.fullmatch(word)) and not re.search(r"\s", pair[1]):
            yield pair[1], pair[2]
        elif not word.startswith("-"):
            yield before or "path", word
        if re.search(r"\s", word) and not word.lstrip().startswith(("{", "[")):
            with contextlib.suppress(ValueError):
                if len(parts := shlex.split(word)) > 1:
                    yield from _in_words(parts)
        before = word.lstrip("-") if re.fullmatch(r"--?[A-Za-z][\w.-]*", word) else ""


def _in_data(data: Any, name: str = "") -> Iterator[tuple[str, str]]:
    for key, value in data.items() if isinstance(data, dict) else ((name, v) for v in data):
        if isinstance(value, (dict, list)):
            yield from _in_data(value, str(key))
        elif isinstance(value, str):
            yield str(key), value


def _judge(name: str, value: str, alone: set[str], named: set[tuple[str, str]]) -> None:
    """Puts it into `alone` or `named`, if it is a key. `name` "path": it has none."""
    value = value.strip()
    if value[:1] in ("{", "["):  # `OPENAPI_MCP_HEADERS={"Authorization": "Bearer ..."}`
        with contextlib.suppress(ValueError, RecursionError):
            for pair in _in_data(json.loads(value)):
                _judge(*pair, alone, named)
            return
    if len(lines := value.splitlines()) > 1:  # a certificate: a search shows single lines of it
        alone.update(line.strip() for line in lines if len(line.strip()) >= 16 and not line.startswith("-----") and " " not in line.strip())
        return
    if "://" in value:
        for part in filter(_PART.fullmatch, map(str.strip, value.split(";") if ";" in value else ())):  # `Endpoint=sb://host/;SharedAccessKey=abc`, `jdbc:sqlserver://host;password=abc`
            _judge(part.partition("=")[0].strip(), part.partition("=")[2].strip(" \"'"), alone, named)
        for pair in _in_address(value):
            _judge(*pair, alone, named)
        if of := _LOGIN.search(value):  # `user:postpass@`: a short word or an ordinary one only behind its user
            named.update([(f"{of[1]}:", of[2])] if of[2].lower() not in {*_NO_WORD, of[1].lower()} else [])  # `chown root:root`
        return
    if "cookie" in name.lower():
        for part in value.split(";"):
            if not (of := part.strip().partition("="))[2].strip("="):  # the value alone
                _judge("token", part, alone, named)
            else:
                _judge("token" if re.search(r"sess|sid|token|auth", of[0], re.I) or len(of[2]) >= 16 else "path", of[2], alone, named)
        return
    if parts := _parts(value):
        for its_name, _, its in (p.partition("=") for p in parts):
            _judge(its_name.strip(), its.strip(" \"'"), alone, named)
        return
    if of := _SCHEME.fullmatch(value) or _NAMES_A_HEADER.search(name) and _TWO_WORDS.fullmatch(value):  # programs print the key without the word before it too
        if value.lower().startswith("basic "):
            with contextlib.suppress(ValueError):
                _judge("password", base64.b64decode(of[1], validate=True).decode().partition(":")[2], alone, named)
        value = of[1]
    if not value or _A_STAND_IN.fullmatch(value) or _NO_KEY_ASKED.fullmatch(value.lower() if value.isupper() else value) or _is_a_place(value) or _A_FILE.fullmatch(value):
        return
    looks = bool(_LIKE_A_KEY.search(value) or _UUID.fullmatch(value)) and not _WORDS.fullmatch(value)
    if name == "path":
        if looks and (_UUID.fullmatch(value) or _ONE_WORD.fullmatch(urllib.parse.unquote(value))):
            alone.add(value)
    elif value.isdigit() and len(value) < 10:
        named.update([(name, value)] if len(value) >= 4 and _PIN.search(name) and not _ABOUT.search(name) else [])
    elif not _CALLED_SECRET.search(name) and not _NAMES_A_KEY.search(name):
        if _LIKE_A_KEY.search(value) and not re.search(r"\s", value) and not _A_PLACE.match(value) and "@" not in value and not _A_VERSION.search(name) and (_A_SESSION.search(name) or not _WHICH.search(name)):
            alone.add(value)
    elif looks or not _ABOUT.search(name):
        if value.isdigit():
            alone.update([value] if _NAMES_A_KEY.search(name) else [])
        elif looks or value.isalpha() and len(value) >= 20 or len(value) >= 6 and not _PLAIN.fullmatch(value) and not _KIND.fullmatch(value) and not _WORDS.fullmatch(value):
            alone.add(value)
        elif _NAMES_A_KEY.search(name) and len(value) >= 3 and value.lower() not in _NO_WORD and not _KIND.fullmatch(value) and (value.isalpha() or not _PLAIN.fullmatch(value)):
            named.add((name, value))


def of_servers(servers: Iterable[Mapping[str, Any]]) -> Keys:
    alone: set[str] = set()
    named: set[tuple[str, str]] = set()
    for server in servers:
        with contextlib.suppress(TypeError, AttributeError, ValueError):  # a file that somebody has written by hand
            set_by_name = [pair for of in ("headers", "env") if isinstance(server.get(of), dict) for pair in server[of].items()]
            for name, value in (*set_by_name, ("path", server.get("url") or ""), *_in_words(words if isinstance(words := server.get("command"), (list, tuple)) else ())):
                _judge(str(name), str(value), alone, named)
    as_written = {w for k in alone for w in (k, urllib.parse.unquote(k), urllib.parse.quote(k, safe="", errors="replace"), json.dumps(k)[1:-1], json.dumps(k, ensure_ascii=False)[1:-1])}
    return Keys(frozenset(as_written), frozenset(named))


@functools.lru_cache(maxsize=4096)  # lists: one for each project. With more, each output would have them read anew
def _of_list(path: str, changed_ns: int, size: int) -> Keys:
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")  # one that cannot be read just now is not kept as empty
    with contextlib.suppress(ValueError, TypeError, KeyError, RecursionError):
        if isinstance(servers := json.loads(text)["servers"], list):
            return of_servers(s for s in servers if isinstance(s, dict))
    # Damaged, perhaps by a comma too many: KVDeck does not know these servers either, but their keys stand there.
    pairs = re.findall(r'"([^"\\\n]*)"\s*:\s*"((?:[^"\\\n]|\\.)*)"', text)
    return of_servers([{"env": {name: value}} for name, value in pairs] + [{"command": re.findall(r'"([^"\\\n]*)"', text)}])


def _of_lists(folders: Iterable[Path]) -> Keys:
    """Of all projects: their lists lie in one folder, and a command that searches it finds all."""
    found = NONE
    for folder in {os.path.realpath(f) for f in folders}:
        with contextlib.suppress(OSError), os.scandir(folder) as there:
            for file in there:
                if file.name.startswith("mcp_servers_"):  # also one that is just being written
                    with contextlib.suppress(OSError):
                        found = found.and_(_of_list(file.path, (st := file.stat()).st_mtime_ns, st.st_size))
    return found


def of_studio(kernel: Any) -> Keys:
    if not kernel.guardrails.switches.on("hide_secret_files"):
        return NONE
    return _of_lists([Path(kernel.state_dir), state_folder(kernel.guardrails.audit_path), state_home()]).and_(of_servers(kernel.mcp_client.entries()))


def of_chat(rules: Any, registry: Any) -> Keys:
    """For `kvdeck chat`: the lists of the studio, and the servers of its own (`.kv_os/mcp.json`, `mcp.json`)."""
    if not rules.switches.on("hide_secret_files"):
        return NONE
    return _of_lists([state_folder(rules.audit_path), state_home()]).and_(of_servers(registry.entries() if registry is not None else ()))
