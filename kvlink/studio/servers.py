"""The local models that a person can choose, one list for the page and for the terminal: those of the servers in the person's own
settings file, and those that run on this computer. For each what is known: whether it runs, whether files are stored there or go
along as text, and how much it takes.

`~/.config/kvdeck/servers.json` is written by the person, never by KVDeck, for example:

    {"servers": [{"name": "Big card", "address": "http://192.168.1.20:8000", "model": "org/a-model"}],
     "sidecar": {"address": "http://192.168.1.20:8001"}}

`model`: without it the server is asked for its first one when it is chosen. `adapter`: `openai` (the usual one), `helios` or `llama_cpp`.
`start`: the command that starts the server, if KVDeck shall be able to load the model, and `folder` if it must run in one (`starts.py`).
`id`: a name of your own for scripts. `audio_address`: where the model hears speech directly, if it can. `sidecar`: a second model for small jobs beside the conversation.
A server that the person adds on the page stands in KVDeck's own `starts.json` beside it.
KVDeck contacts an address on another computer only when the person adds or chooses the server or presses Look again, never by itself.
A server on this computer is also asked when the list is opened. Only the list of its models is asked for.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Collection, Mapping, Optional

from kvlink.studio import starts

if TYPE_CHECKING:  # that module comes to this one through the kernel
    from kvlink.os_core.backend_discovery import AtHome

ADAPTERS = ("openai", "helios", "llama_cpp")
RUNS, OFF, NOT_ASKED, LOADS = "runs", "off", "not_asked", "loads"
NO_CHAT = re.compile(r"embed|rerank", re.I)  # models that write no answers, which Ollama and LM Studio list with the others


def settings_file() -> Path:
    return Path.home() / ".config" / "kvdeck" / "servers.json"


def _entry(address: str, model: str, adapter: str, *, name: str = "", audio: str = "", **more: Any) -> dict[str, Any]:
    from kvlink.studio import pipeline_topology as pt

    size = pt.infer_hidden_size_for_model(model)
    family = pt._infer_backbone_family(model, "", size)
    return {
        "id": f"server_{hashlib.sha256(f'{address} {model}'.encode()).hexdigest()[:10]}",
        "label": f"{name} ({pt._display_host_port(address)})" if name else pt._format_active_backbone_label(model, address, adapter),
        "adapter": adapter, "backend_url": address, "model_id": model, "context_window": None, "hidden_size": size,
        "target_backbone_family": family, "kv_native_supported": adapter != "openai", "direct_audio_protocol": pt._protocol_for_family(family, size),
        "direct_audio_url": audio or address, "builtin": False, "name": name, "state": NOT_ASKED, "stores": None, **{k: v for k, v in more.items() if v},
    }


def named() -> dict[str, Any]:
    """`servers` and `sidecar` ({} if there is none) of the settings file; `trouble`: what in it cannot be used, in plain words."""
    from kvlink.studio.pipeline_topology import validate_lan_url

    out: dict[str, Any] = {"servers": [], "sidecar": {}, "trouble": ""}
    file, trouble = settings_file(), []
    try:
        said = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return out
    except (OSError, ValueError) as exc:
        return {**out, "trouble": f"{file} cannot be read: {exc}"}
    if not isinstance(said, dict):
        return {**out, "trouble": f'{file} must be {{"servers": [...]}}'}
    listed = said.get("servers") or []
    for i, s in enumerate(listed if isinstance(listed, list) else [listed], 1):
        try:
            if not isinstance(s, Mapping):
                raise ValueError("it must have an address")
            said_so = bool(s.get("adapter"))
            if (adapter := str(s.get("adapter") or "openai")) not in ADAPTERS:
                raise ValueError(f"adapter {adapter!r} is not one of {', '.join(ADAPTERS)}")
            address = validate_lan_url(str(s.get("address") or ""), field_name="address")
            audio = validate_lan_url(str(s.get("audio_address") or ""), allow_empty=True, field_name="audio_address")
            start = None
            if s.get("start"):
                try:
                    if not here(address):
                        raise starts.NoStart("KVDeck can only start servers on this computer")
                    start = starts.from_words(s["start"], s.get("folder"))
                except starts.NoStart as exc:  # the server itself can be chosen all the same
                    trouble.append(f"server {i}: {exc}")
            out["servers"].append(_entry(address, str(s.get("model") or "").strip(), adapter, name=str(s.get("name") or "").strip(), audio=audio,
                                         id=str(s.get("id") or ""), adapter_named=said_so, start=start))
        except ValueError as exc:
            trouble.append(f"server {i}: {exc}")
    if side := said.get("sidecar"):
        try:
            side = side if isinstance(side, Mapping) else {"address": side}
            out["sidecar"] = {"address": validate_lan_url(str(side.get("address") or ""), field_name="address"), "model": str(side.get("model") or "").strip()}
        except ValueError as exc:
            trouble.append(f"sidecar: {exc}")
    return {**out, "trouble": f"{file}, {'; '.join(trouble)}" if trouble else ""}


def ports_here() -> list[int]:
    """The usual ports of model servers, as the terminal and the set-up page look at them."""
    from kvlink.os_core.backend_discovery import STANDARD_LOCAL_BACKEND_PROBES
    from kvlink.studio.hardware import LOCAL_BACKEND_PROBES

    return list(dict.fromkeys([*(int(p["port"]) for p in LOCAL_BACKEND_PROBES), *(port for port, _, _ in STANDARD_LOCAL_BACKEND_PROBES)]))


def place(address: str) -> str:
    """One name for an address, however it is written."""
    from kvlink.studio.pipeline_topology import _canonical_host_port

    host, port = _canonical_host_port(address)
    return f"{host}:{port}"


def here(address: str) -> bool:
    from kvlink.os_core.backend_discovery import classify_url_network_scope

    return classify_url_network_scope(address)[0] == "loopback"


def address_of(typed: str) -> str:
    """The address of a server as people write it: without `http://`, or with the end that belongs to a client (`/v1`)."""
    from urllib.parse import urlsplit

    from kvlink.os_core.backend_discovery import normalize_backend_url
    from kvlink.studio.pipeline_topology import validate_lan_url

    text = normalize_backend_url(typed)
    try:
        parts = urlsplit(text)
        good = parts.scheme in ("http", "https") and parts.hostname and not re.search(r"\s", text) and (parts.port is None or parts.port > 0)
    except ValueError:
        good = False
    if not good:
        raise ValueError("This is not an address. It looks like 127.0.0.1:8000 or http://192.168.1.20:8000.")
    if parts.username is not None or parts.query or parts.fragment:
        raise ValueError("Write only the computer and the port, for example http://192.168.1.20:8000, without a name, a password or a key.")
    address = f"{parts.scheme}://{parts.netloc}{re.sub(r'(/v1)?(/(models|chat/completions|completions))?/*$', '', parts.path)}"
    try:
        return validate_lan_url(address, field_name="address")
    except ValueError:
        raise ValueError(f"{parts.hostname} is not on this computer or in your own network, and KVDeck asks model servers only there. "
                         "A service on the internet is connected as a cloud account.") from None


class Known:
    """What the servers have said when they were asked last. Nobody is asked but in `look`, `ask` and `add`."""

    def __init__(self) -> None:
        self._said: dict[str, tuple[str, AtHome]] = {}  # place -> address and answer
        self.starts = starts.Starts(settings_file().with_name("starts.json"))
        self._start: dict[str, starts.Start] = {}

    def ask(self, address: str, *, timeout_s: float = 2.5) -> AtHome:
        from kvlink.os_core.backend_discovery import model_at_home

        self._said[place(address)] = address, (said := model_at_home(address, timeout_s=timeout_s))
        self._see(address, said)
        return said

    def ended(self, address: str) -> None:
        """KVDeck has ended the server there itself: nobody has to be asked to know that."""
        from kvlink.os_core.backend_discovery import AtHome

        self._said[place(address)] = address, AtHome(False)

    def add(self, typed: str) -> list[str]:
        """The person names a server. It is asked now, and kept if it has a model to chat with. The names of its models."""
        from kvlink.os_core.backend_discovery import model_at_home

        address = address_of(typed)
        said = model_at_home(address)
        port = "" if re.search(r":\d+(/|$)", address) else " Most model servers need their port in the address, for example :8000."
        if not said.answers:
            way = "Start it and add it again." if here(address) else "Does it run, and does it let other computers in?"
            raise ValueError(f"No model server answers at {address}, so it was not added. {way}{port}")
        if not (models := [m for m in said.names if not NO_CHAT.search(m)]):
            raise ValueError(f"Something answers at {address}, but it names no model to chat with, so it was not added.{port}")
        same = next((a for a, *_ in self.starts.added() if place(a) == place(address)), address)
        self._said[place(address)] = same, said
        self._see(same, said)
        always = {place(s["backend_url"]) for s in named()["servers"]} | {place(f"http://127.0.0.1:{p}") for p in ports_here()}
        if place(address) not in always:  # those are in the list anyway
            try:
                self.starts.add(same, said.stores or "openai", models)
            except OSError as exc:
                raise ValueError(f"{address} is in the list until KVDeck ends. It could not be kept: {exc}") from None
        return models

    def _see(self, address: str, said: AtHome) -> None:
        """While a server runs, KVDeck can see how it is started. Of a server that was added it keeps the names, for when it is off."""
        models = [m for m in said.names if not NO_CHAT.search(m)]
        if added := next((a for a, *_ in self.starts.added() if place(a) == place(address)), "") if models else "":
            with contextlib.suppress(OSError):
                self.starts.add(added, said.stores or "openai", models)
        if said.names and (said.stores or len(said.names) == 1) and here(address):
            self.starts.notice(address, said.names[0], said.stores or "openai")

    def look(self, in_use: str = "", *, others: bool = False) -> None:
        """Asks the usual ports of this computer, the servers on this computer that the person has named, and the one in use. `others`: also those on other computers."""
        from kvlink.os_core.backend_discovery import model_at_home

        listed = [*(s["backend_url"] for s in named()["servers"]), *(address for address, *_ in (*self.starts.added(), *self.starts.seen()))]
        asked = {place(a): a for a in (*(f"http://127.0.0.1:{p}" for p in ports_here()), *filter(None, [in_use]), *(a for a in listed if others or here(a)))}
        with ThreadPoolExecutor(len(asked) or 1) as pool:
            answers = dict(zip(asked, pool.map(lambda a: model_at_home(a, timeout_s=1.0 if here(a) else 2.5), asked.values())))
        meant = {place(a) for a in (*listed, in_use) if a}
        for at, said in answers.items():
            if said.names or at in meant:
                self._said[at] = asked[at], said
                self._see(asked[at], said)
            else:  # nothing, or something else that stands at such a port
                self._said.pop(at, None)

    def state(self, address: str) -> str:
        _, said = self._said.get(place(address), ("", None))
        return NOT_ASKED if said is None else RUNS if said.answers else OFF

    def filled(self, row: dict[str, Any]) -> dict[str, Any]:
        """The row with what its server has said."""
        from kvlink.os_core.backend_discovery import fitting

        _, said = self._said.get(place(row["backend_url"]), ("", None))
        if said is None:
            return row
        row["state"] = RUNS if said.answers else OFF
        if said.names:
            fits = fitting(said.names, row["model_id"])
            if row.get("start") and row["model_id"] and not fits:  # another one is loaded there now, and this one can be loaded instead
                row["state"] = OFF
                return row
            model = fits[0] if len(fits) == 1 else said.names[0] if said.stores or not row["model_id"] else ""
            if model and model != row["model_id"]:  # the server's own name for it
                row = {**_entry(row["backend_url"], model, row["adapter"], name=row.get("name", ""), audio=row["direct_audio_url"]),
                       **{k: row[k] for k in ("id", "adapter_named", "state", "start") if k in row}}
            if not model:
                row["missing"] = True  # it runs, but does not have this one
            row["context_window"] = said.windows.get(model)
            if not row.get("adapter_named"):
                row["adapter"] = said.stores or "openai"
            row["stores"] = row["kv_native_supported"] = row["adapter"] != "openai"
        return row

    def rows(self) -> tuple[list[dict[str, Any]], str]:
        """All models, the servers of the settings file first; and what is wrong with that file. Those with `can_load` can be loaded when they are off."""
        from kvlink.os_core.backend_discovery import fitting
        from kvlink.studio import loading

        file = named()
        out = [self.filled(s) for s in file["servers"]]
        first = {place(s["backend_url"]): s for s in reversed(out)}  # the first entry of each address
        for at, (address, said) in list(self._said.items()):
            own = first.get(at, {})
            taken = {s["model_id"] for s in out if place(s["backend_url"]) == at}
            for model in said.names[:1] if said.stores else said.names:
                if model not in taken and not NO_CHAT.search(model):
                    out.append(self.filled(_entry(own.get("backend_url") or address, model, own.get("adapter") or said.stores or "openai",
                                                  name=own.get("name", ""), adapter_named=own.get("adapter_named"))))
        in_file = {place(s["backend_url"]) for s in file["servers"]}
        for address, adapter, models in self.starts.added():
            if place(address) in in_file:
                continue
            if not any(place(s["backend_url"]) == place(address) for s in out):
                out.extend(self.filled(_entry(address, m, adapter)) for m in (models[:1] if adapter != "openai" else models) or [""])
            for s in out:
                if place(s["backend_url"]) == place(address):
                    s["added"] = True
        for address, model, adapter, start in self.starts.seen():
            same = [s for s in out if place(s["backend_url"]) == place(address) and fitting([model], s["model_id"])]
            if not same:
                out.append(_entry(address, model, adapter, state=OFF if place(address) in self._said else NOT_ASKED, start=start, seen=True))
            for s in same:
                s.setdefault("start", start)
        order = {at: i for i, at in enumerate(dict.fromkeys(place(s["backend_url"]) for s in out))}
        ours = {(place(r.address), r.start.key): r for r in loading.running()}
        ids = [s["id"] for s in out]
        by_id: dict[str, starts.Start] = {}
        for s in out:  # the rows go to the page and to agents: they say that there is a command, not which
            start = s.pop("start", None)
            if ids.count(s["id"]) > 1:  # one model at one address, started in two ways
                s["id"] += "_" + hashlib.sha256(f"{s['name']} {start.key if start else ''}".encode()).hexdigest()[:6]
            if start:
                by_id[s["id"]] = start
                s["can_load"] = True
                at = place(s["backend_url"])
                if (at, start.key) in ours and not (at in self._said and self._said[at][1].names):  # nothing, or `503 Loading model`
                    s["state"] = LOADS
        self._start = by_id  # in one step: others ask for a command meanwhile
        for s in out:
            if s["state"] in (RUNS, LOADS) and any(place(s["backend_url"]) == at for at, _ in ours):
                s["ours"] = True  # KVDeck has started it, so it can end it
        return sorted(out, key=lambda s: order[place(s["backend_url"])]), file["trouble"]

    def can_be_loaded(self) -> list[str]:
        """The names of the models that are off and that KVDeck can load."""
        return [str(r["model_id"] or r["name"]).rsplit("/", 1)[-1] for r in self.rows()[0] if r.get("can_load") and r["state"] in (OFF, NOT_ASKED)]

    def forget(self, row_id: str) -> None:
        """The person takes a model off the list that KVDeck has only seen, or a server that was added on the page. What stands in their own file stays."""
        if row := next((r for r in self.rows()[0] if r["id"] == row_id), None):
            if row.get("added"):
                for address in [a for a, *_ in self.starts.added() if place(a) == place(row["backend_url"])]:
                    self.starts.take_off(address)
                self._said.pop(place(row["backend_url"]), None)
            if row.get("seen") or row.get("added"):
                self.starts.forget(row["backend_url"], row["model_id"])

    def start_of(self, row_id: str) -> Optional[starts.Start]:
        """The command for a row of the list that was made last."""
        return self._start.get(row_id)


def find(rows: Collection[Mapping[str, Any]], typed: str) -> list[Mapping[str, Any]]:
    """The rows that a person means: by the number in the list, by the model or by the name that the settings file gives the server."""
    from kvlink.os_core.backend_discovery import fitting

    typed, rows = typed.strip(), list(rows)
    if typed.isdigit() and 0 < int(typed) <= len(rows):
        return [rows[int(typed) - 1]]
    fits = set(fitting([r["model_id"] for r in rows if r["model_id"]], typed))
    return [r for r in rows if r["model_id"] in fits] or [r for r in rows if typed and typed.lower() == str(r.get("name") or "").lower()]


def about(row: Mapping[str, Any]) -> str:
    """What the list says of one, in plain words. The page says the same (`who_answers.js`)."""
    if row["state"] == LOADS:
        return "is being loaded"
    if row["state"] == OFF:
        return "can be loaded" if row.get("can_load") else "off"
    size = f"takes {row['context_window']:,} tokens" if row.get("context_window") else ""
    files = {True: "files are stored", False: "files go along as text"}.get(row.get("stores"), "")
    runs = "not asked yet" if row["state"] == NOT_ASKED else "runs, but does not have this model" if row.get("missing") else "runs"
    return ", ".join(filter(None, [runs, files, size]))


# --- the choice, remembered for each project ---


def _memory(workspace: Path, folder: Optional[Path]) -> Path:
    from kvlink.studio.cuts import project_name

    usual = Path(os.environ.get("KVLINK_STATE_DIR") or Path.home() / ".local" / "state" / "kvlink")
    return (folder or usual) / f"local_model_{project_name(Path(workspace).resolve(strict=False), folder or usual)}.json"


def remember(workspace: Path, address: str, adapter: str, model: str, folder: Optional[Path] = None) -> None:
    """Page and terminal begin with it next time. Only a server on this computer: at another address somebody else may answer by then,
    and the text of the files would go there with the start. So a choice elsewhere only ends what was remembered."""
    file = _memory(workspace, folder)
    try:
        if here(address):
            file.parent.mkdir(parents=True, exist_ok=True)
            half = file.with_suffix(f".{os.getpid()}.new")
            half.write_text(json.dumps({"address": address, "adapter": adapter, "model": model}), encoding="utf-8")
            half.replace(file)
        else:
            file.unlink(missing_ok=True)
    except OSError:
        pass  # then the next start takes the usual address


def remembered(workspace: Path, folder: Optional[Path] = None) -> tuple[dict[str, str], str]:
    """The server that was chosen last in this project, if it answers; else {} and one line for the person."""
    from kvlink.os_core.backend_discovery import model_at_home

    try:
        kept = json.loads(_memory(workspace, folder).read_text(encoding="utf-8"))
        address, adapter, model = str(kept["address"]), str(kept["adapter"]), str(kept["model"])
    except (OSError, ValueError, KeyError, TypeError):
        return {}, ""
    if not here(address) or adapter not in ADAPTERS:
        return {}, ""
    short = model.rsplit("/", 1)[-1]
    there = model_at_home(address, model, timeout_s=1.0)
    if not there.answers:
        return {}, f"{short}, which you chose last, does not answer at {address}. KVDeck asks at the usual address now."
    if there.names and not there.name:
        return {}, f"{short}, which you chose last, is not at {address} any more. KVDeck asks at the usual address now."
    return {"address": address, "adapter": adapter if adapter == "openai" else there.stores or "openai", "model": there.name or model}, ""
