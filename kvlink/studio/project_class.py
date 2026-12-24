"""What kind of project this is: `.kvstudio/class.json` says which fields in the head of a file make links, and which checks
to run over them. It is data only. It cannot run anything, and it cannot show what the person hides: that is up to Guardrails.

    {"links":  [{"field": "pays", "kind": "pays", "folders": ["promises"]},
                {"field": "characters", "kind": "appears_in", "folders": ["characters"], "from": "target"}],
     "order":  "chapter",
     "checks": [{"name": "Nobody has this name", "form": "unknown", "field": "characters"},
                {"name": "No viewpoint", "form": "missing", "field": "pov", "in": ["scenes"]},
                {"name": "Never paid", "form": "alone", "kind": "pays", "in": ["promises"]},
                {"name": "Paid too early", "form": "early", "kind": "pays"}]}

A link goes from the file that has the field to the file that is named there, or the other way round with `"from": "target"`.
With `folders` a name is looked for among the sheets in these folders ("Ada Lee" is ada_lee.md), without them it is a path.
The forms: `unknown`, a name that fits no file; `missing`, a field that is not there; `alone`, a file that has no link of a
kind (`other`: with a file in one of these folders); `early`, a file that stands before one that it needs. With `say` a check
tells the person in the project's own words what it found; `{name}` and `{file}` stand for the name and the other file.

Without the file, or without `links` in it, the links are the ones that Studio always made.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

FORMS = {"unknown": "field", "missing": "field", "alone": "kind", "early": "kind"}
LARGEST = 256_000


def _within(rel: str, folders: tuple[str, ...]) -> bool:
    return rel.lower().startswith(folders)


@dataclass(frozen=True)
class LinkRule:
    field: str
    kind: str
    folders: tuple[str, ...] = ()
    from_target: bool = False
    lists_only: bool = False

    def names(self, value: Any) -> list[str]:
        if isinstance(value, (list, tuple)):
            found = [str(v).strip() for v in value]
        elif self.lists_only or value is None or isinstance(value, (bool, dict)):
            found = []
        else:
            found = [str(value).strip()] if self.folders else [v.strip() for v in str(value).split(",")]
        return [v for v in found if v]


@dataclass(frozen=True)
class Check:
    name: str
    form: str
    about: str  # a field or a kind
    folders: tuple[str, ...] = ()
    other: tuple[str, ...] = ()
    say: str = ""  # the finding in the project's own words, for the person

    def in_words(self, text: str, name: str = "", file: str = "") -> str:
        return re.sub(r"\{(name|file)\}", lambda m: {"name": name, "file": file}[m[1]], self.say) or text

    def covers(self, rel: str) -> bool:
        return not self.folders or _within(rel, self.folders)

    def fits_other(self, rel: str) -> bool:
        return not self.other or _within(rel, self.other)


SHEETS = ("lore/", "characters/", "cast/", "locations/", "places/", "world/")
ALWAYS = (
    LinkRule("pov", "appears_in", SHEETS, from_target=True),
    LinkRule("characters", "appears_in", SHEETS, from_target=True, lists_only=True),
    LinkRule("location", "appears_in", SHEETS, from_target=True),
    LinkRule("depends_on", "depends_on"),
)


@dataclass(frozen=True)
class Rules:
    links: tuple[LinkRule, ...] = ALWAYS
    order: str = ""
    checks: tuple[Check, ...] = ()
    mark: str = ""  # of the text of the file; "" without one
    damage: str = ""  # why the file is not used
    kinds: Mapping[str, bool] = field(default_factory=dict)  # kind: from the target?

    def __post_init__(self) -> None:
        object.__setattr__(self, "kinds", {"imports": False, **{r.kind: r.from_target for r in self.links}})

    @property
    def fields(self) -> set[str]:
        return {r.field for r in self.links} | {c.about for c in self.checks if FORMS[c.form] == "field"} | ({self.order} - {""})


def read_rules(text: str) -> Rules:
    """Raises ValueError with a sentence for the person."""
    def items(name: str) -> list[Mapping[str, Any]]:
        got = raw.get(name, [])
        if not isinstance(got, list) or len(got) > 100 or not all(isinstance(g, dict) for g in got):
            raise ValueError(f'"{name}" has to be a list of at most 100 entries in braces')
        return got

    def word(entry: Mapping[str, Any], key: str) -> str:
        got = entry.get(key)
        if not isinstance(got, str) or not re.fullmatch(r"[a-z][a-z0-9_ -]{0,39}", got):
            raise ValueError(f'"{key}" has to be a name in small letters: {json.dumps(entry)[:120]}')
        return got

    def folders(entry: Mapping[str, Any], key: str) -> tuple[str, ...]:
        got = entry.get(key, [])
        if not isinstance(got, list) or not all(isinstance(g, str) and g.strip("/ ") for g in got):
            raise ValueError(f'"{key}" has to be a list of folders: {json.dumps(entry)[:120]}')
        return tuple(g.strip("/ ").lower() + "/" for g in got)

    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("it has to be one entry in braces")
    links = []
    for entry in items("links"):
        if entry.get("from", "file") not in ("file", "target"):
            raise ValueError(f'"from" is "file" or "target": {json.dumps(entry)[:120]}')
        rule = LinkRule(word(entry, "field"), word(entry, "kind"), folders(entry, "folders"), entry.get("from") == "target")
        if rule.kind in ("contains", "imports"):
            raise ValueError(f'the kind "{rule.kind}" is made by Studio itself')
        if any(r.kind == rule.kind and r.from_target != rule.from_target for r in links):
            raise ValueError(f'links of the kind "{rule.kind}" have to go one way')
        links.append(rule)
    rules = Rules(tuple(links) if "links" in raw else ALWAYS)
    checks = []
    for entry in items("checks"):
        form, name = entry.get("form"), str(entry.get("name") or "").strip()[:80]
        if not name or form not in FORMS:
            raise ValueError(f'a check has a "name" and a "form" out of {", ".join(FORMS)}: {json.dumps(entry)[:120]}')
        check = Check(name, form, word(entry, FORMS[form]), folders(entry, "in"), folders(entry, "other"),
                      " ".join(str(entry.get("say") or "").split())[:160])
        if form == "unknown" and check.about not in {r.field for r in rules.links}:
            raise ValueError(f'"{name}" asks for names in "{check.about}", but no link is made from that field')
        if FORMS[form] == "kind" and check.about not in rules.kinds:
            raise ValueError(f'"{name}" asks for links of the kind "{check.about}", but nothing makes them')
        if form in ("missing", "alone") and not check.folders:
            raise ValueError(f'"{name}" has to say with "in" which folders it is for')
        if form == "early" and "order" not in raw:
            raise ValueError(f'"{name}" needs "order", the field with the number of a file')
        checks.append(check)
    return Rules(rules.links, word(raw, "order") if "order" in raw else "", tuple(checks))


class ProjectClass:
    """The rules of the project as they are now. The file is read again when it has changed."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._stamp: Optional[tuple[int, ...]] = None
        self._rules = Rules()

    def now(self) -> Rules:
        try:
            st = self._path.stat()
        except OSError:
            if self._stamp:
                self._stamp, self._rules = None, Rules()
            return self._rules
        stamp = (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)
        if stamp != self._stamp:
            try:
                if st.st_size > LARGEST:
                    raise ValueError("it is too large")
                text = self._path.read_text(encoding="utf-8")
                rules = read_rules(text)
                self._rules = Rules(rules.links, rules.order, rules.checks, hashlib.sha256(text.encode()).hexdigest()[:12])
            except (OSError, ValueError, RecursionError) as e:  # the links stay as they were
                last = self._rules
                self._rules = Rules(last.links, last.order, last.checks, last.mark, f".kvstudio/class.json is not used: {e}"[:400])
            self._stamp = stamp
        return self._rules
