"""Layer 2: Domain-Agnostic Knowledge Graph, DomainIndexers, Context Lenses & Ephemeral T3 Lifecycle.

Key design invariants:
  - Entities are domain-agnostic (no hardcoded KV tier — tier assignment lives on the Context Lens!).
  - Lenses are decoupled from skins (`skin` is an optional UI hint, never a coupling boundary).
  - Edges support `order` metadata (e.g. `contains` edges for chapter/scene ordering).
  - Structured JSON curator rules (NEVER `eval()`).
  - Pluggable `DomainIndexer` seam (`CodeDomainIndexer` + `MarkdownProseIndexer` preserving
    `#` Markdown headings and YAML frontmatter `pov`/`characters`/`synopsis`/`tags`).
  - Ephemeral `T3` tool bricks support BOTH per-turn TTL auto-eviction AND same-tool+args
    supersession with a compact 1-line tombstone.
"""
from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import json
import math
import os
import re
import threading
import time
import unicodedata
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Protocol, Sequence, runtime_checkable

from kvlink.paths import without_dot_slash
from kvlink.join_table import parse_file_ast
from kvlink.studio import renames
from kvlink.studio.project_class import SHEETS, Check, ProjectClass


# ---------------------------------------------------------------------------
# DomainIndexer Seam (Code vs. Markdown Prose)
# ---------------------------------------------------------------------------

@runtime_checkable
class DomainIndexer(Protocol):
    name: str
    def supports(self, rel_path: str) -> bool: ...
    def index_document(self, rel_path: str, content: str) -> dict[str, Any]: ...
    def build_anchor_lines(self, rel_path: str, content: str, max_lines: int = 16) -> list[str]: ...


class CodeDomainIndexer:
    """AST-based indexer for Python, JS/TS, Rust, C/CUDA source files."""

    name: str = "code"
    CODE_EXTS = {".py", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".rs", ".c", ".cpp", ".h", ".hpp", ".cu", ".cuh"}

    def supports(self, rel_path: str) -> bool:
        return Path(rel_path).suffix.lower() in self.CODE_EXTS

    def index_document(self, rel_path: str, content: str) -> dict[str, Any]:
        classes, funcs, imports = parse_file_ast(content, file_id=rel_path)
        ext = Path(rel_path).suffix.lower()
        imp_list = list(imports)
        if not imp_list and ext in {".js", ".mjs", ".ts", ".tsx", ".jsx"}:
            for m in re.finditer(
                r"""(?:import\s+(?:[^'"]+?\s+from\s+)?|require\s*\(\s*)['"]([^'"]+)['"]""",
                content,
            ):
                spec = m.group(1).strip()
                if spec and spec not in imp_list:
                    imp_list.append(spec)
        elif not imp_list and ext == ".rs":
            for m in re.finditer(r"^\s*use\s+(?:crate::)?([A-Za-z0-9_:]+)", content, re.M):
                spec = m.group(1).replace("::", ".").strip(".")
                if spec and spec not in imp_list:
                    imp_list.append(spec)
        return {
            "indexer": self.name,
            "classes": [c[0] for c in classes],
            "functions": [f[0] for f in funcs],
            "imports": imp_list,
            "tags": [],
            "meta": {
                "language": ext.lstrip(".") or "text",
                "imports": imp_list,
                "classes": [c[0] for c in classes][:24],
                "functions": [f[0] for f in funcs][:32],
            },
        }

    def build_anchor_lines(
        self,
        rel_path: str,
        content: str,
        max_lines: int = 16,
        strip_summaries: bool = False,
    ) -> list[str]:
        classes, funcs, imports = parse_file_ast(content, file_id=rel_path)
        out = [f"## {rel_path}"]
        if imports:
            out.append("  imports: " + "; ".join(imports[:6]))
        for cname, cdoc, meths in classes[:6]:
            doc_str = f" # {cdoc}" if (cdoc and not strip_summaries) else ""
            out.append(f"  class {cname}{doc_str}")
            for m in meths[:4]:
                out.append(f"    - def {m}")
        for fsig, fdoc in funcs[:8]:
            doc_str = f" # {fdoc}" if (fdoc and not strip_summaries) else ""
            out.append(f"  - def {fsig}{doc_str}")
        return out[:max_lines]


class MarkdownProseIndexer:
    """Prose/Manuscript indexer that parses YAML frontmatter & PRESERVES `#` Markdown headings."""

    name: str = "markdown_prose"
    MD_EXTS = {".md", ".markdown", ".mdx", ".txt"}
    HEAD_KEYS = (
        "pov", "characters", "location", "synopsis", "status", "chapter", "act", "order_rank", "revealed_at_rank", "rank",
        "sequence", "story_time",
    )

    def supports(self, rel_path: str) -> bool:
        return Path(rel_path).suffix.lower() in self.MD_EXTS

    @staticmethod
    def parse_frontmatter(content: str) -> tuple[dict[str, Any], str]:
        """Lightweight stdlib-only YAML frontmatter parser (key: val & inline/block lists)."""
        if not content.startswith("---"):
            return {}, content
        lines = content.splitlines()
        if not lines or lines[0].strip() != "---":
            return {}, content
        end_idx = None
        for i in range(1, len(lines)):
            if lines[i].strip() in ("---", "..."):
                end_idx = i
                break
        if end_idx is None:
            return {}, content

        fm_lines = lines[1:end_idx]
        body = "\n".join(lines[end_idx + 1 :])
        meta: dict[str, Any] = {}
        cur_list_key: Optional[str] = None
        for ln in fm_lines:
            stripped = ln.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("- ") and cur_list_key:
                meta.setdefault(cur_list_key, []).append(stripped[2:].strip().strip("'\""))
                continue
            cur_list_key = None
            if ":" in stripped:
                k, v = stripped.split(":", 1)
                key = k.strip().lower()
                val = v.strip()
                if not val:
                    meta[key] = []
                    cur_list_key = key
                elif val.startswith("[") and val.endswith("]"):
                    items = [x.strip().strip("'\"") for x in val[1:-1].split(",") if x.strip()]
                    meta[key] = items
                elif val.lower() in ("true", "false"):
                    meta[key] = val.lower() == "true"
                else:
                    meta[key] = val.strip("'\"")
        return meta, body

    def index_document(self, rel_path: str, content: str) -> dict[str, Any]:
        fm, body = self.parse_frontmatter(content)
        headings = [ln.strip() for ln in body.splitlines() if re.match(r"^#{1,6}\s+\S", ln.strip())]
        words = len(re.findall(r"\b\w+\b", body))
        tags = list(fm.get("tags") or []) if isinstance(fm.get("tags"), list) else []
        if fm.get("spoiler_locked") is True and "spoiler_locked" not in tags:
            tags.append("spoiler_locked")
        if fm.get("pov"):
            pov_tag = f"pov:{str(fm['pov']).lower().replace(' ', '_')}"
            if pov_tag not in tags:
                tags.append(pov_tag)
        meta: dict[str, Any] = {
            "word_count": words,
            "headings": headings[:24],
        }
        for k in self.HEAD_KEYS:
            if k in fm:
                meta[k] = fm[k]
        if "depends_on" in fm:
            raw_deps = fm.get("depends_on")
            if isinstance(raw_deps, list):
                deps = [str(x).strip() for x in raw_deps if str(x).strip()]
            elif isinstance(raw_deps, str):
                deps = [x.strip() for x in raw_deps.split(",") if x.strip()]
            else:
                deps = []
            meta["depends_on"] = deps
        return {
            "indexer": self.name,
            "headings": headings,
            "frontmatter": fm,
            "tags": tags,
            "meta": meta,
        }

    def build_anchor_lines(
        self,
        rel_path: str,
        content: str,
        max_lines: int = 16,
        strip_summaries: bool = False,
    ) -> list[str]:
        """Preserve Markdown `#` headings & frontmatter metadata in Brick-0 (never strip `#`!).
        When `strip_summaries=True` (capped / blind views), omits `Synopsis:` / `Summary:` lines.
        """
        idx = self.index_document(rel_path, content)
        fm = idx["frontmatter"]
        out = [f"## {rel_path}"]
        meta_bits: list[str] = []
        if fm.get("pov"):
            meta_bits.append(f"POV: {fm['pov']}")
        if fm.get("characters"):
            chars = fm["characters"]
            meta_bits.append("Characters: " + (", ".join(chars) if isinstance(chars, list) else str(chars)))
        if not strip_summaries and fm.get("synopsis"):
            meta_bits.append(f"Synopsis: {fm['synopsis']}")
        if meta_bits:
            out.append("  " + " | ".join(meta_bits))
        for h in idx["headings"][: max_lines - len(out)]:
            out.append(f"  {h}")
        if len(out) < max_lines:
            _, body = self.parse_frontmatter(content)
            for ln in body.splitlines():
                s = ln.strip()
                if s and not s.startswith("#"):
                    out.append(f"  | {s[:100]}")
                    if len(out) >= max_lines:
                        break
        return out[:max_lines]


class IndexerRegistry:
    """Dispatches documents to the matching DomainIndexer."""

    def __init__(self, indexers: Optional[Sequence[DomainIndexer]] = None) -> None:
        self._indexers: list[DomainIndexer] = list(indexers) if indexers else [
            MarkdownProseIndexer(),
            CodeDomainIndexer(),
        ]

    def register(self, indexer: DomainIndexer) -> None:
        self._indexers.insert(0, indexer)

    def pick(self, rel_path: str) -> DomainIndexer:
        for idx in self._indexers:
            if idx.supports(rel_path):
                return idx
        return CodeDomainIndexer()

    def index_document(self, rel_path: str, content: str) -> dict[str, Any]:
        return self.pick(rel_path).index_document(rel_path, content)

    def build_anchor_lines(
        self,
        rel_path: str,
        content: str,
        max_lines: int = 16,
        strip_summaries: bool = False,
    ) -> list[str]:
        idx = self.pick(rel_path)
        try:
            return idx.build_anchor_lines(rel_path, content, max_lines=max_lines, strip_summaries=strip_summaries)  # type: ignore[call-arg]
        except TypeError:
            return idx.build_anchor_lines(rel_path, content, max_lines=max_lines)


# ---------------------------------------------------------------------------
# Layer 2 Data Models
# ---------------------------------------------------------------------------

@dataclass
class Entity:
    id: str
    kind: str = "file"
    title: str = ""
    uri: str = ""
    tags: list[str] = field(default_factory=list)
    pinned: bool = False
    meta: dict[str, Any] = field(default_factory=dict)
    # Optional inline/ephemeral fields
    content: Optional[str] = None
    ttl_turns: Optional[int] = None
    age_turns: int = 0
    tool_name: Optional[str] = None
    args_key: Optional[str] = None
    tombstone: Optional[str] = None
    created_at: float = field(default_factory=lambda: round(time.time(), 3))
    updated_at: float = field(default_factory=lambda: round(time.time(), 3))
    also: list[str] = field(default_factory=list)  # paths that this file had before
    seen: Optional[dict[str, Any]] = None  # to know the file again under another path, see renames.py

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for key in ("also", "seen"):
            if not d[key]:
                del d[key]
        if not d["title"]:
            d["title"] = self.id
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Entity":
        return cls(
            id=str(data["id"]),
            kind=str(data.get("kind") or "file"),
            title=str(data.get("title") or data["id"]),
            uri=str(data.get("uri") or ""),
            tags=list(data.get("tags") or []),
            pinned=bool(data.get("pinned", False)),
            meta=dict(data.get("meta") or {}),
            content=data.get("content"),
            ttl_turns=data.get("ttl_turns"),
            age_turns=int(data.get("age_turns", 0)),
            tool_name=data.get("tool_name"),
            args_key=data.get("args_key"),
            tombstone=data.get("tombstone"),
            created_at=float(data.get("created_at") or round(time.time(), 3)),
            updated_at=float(data.get("updated_at") or round(time.time(), 3)),
            also=[str(p) for p in data.get("also") or []],
            seen=data.get("seen") if isinstance(data.get("seen"), dict) else None,
        )


@dataclass
class Edge:
    from_id: str
    to_id: str
    rel: str
    order: Optional[int] = None
    # "rule": read from the text of a file, and gone when the text no longer says it. "person": stays until a person takes
    # it out. "": from a graph file written before this was noted
    made_by: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"from": self.from_id, "to": self.to_id, "rel": self.rel}
        if self.order is not None:
            d["order"] = self.order
        if self.made_by:
            d["made_by"] = self.made_by
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Edge":
        raw_ord = data.get("order")
        return cls(
            from_id=str(data.get("from") or data.get("from_id") or ""),
            to_id=str(data.get("to") or data.get("to_id") or ""),
            rel=str(data.get("rel") or "links"),
            order=int(raw_ord) if raw_ord is not None else None,
            made_by=str(data.get("made_by") or ""),
        )


@dataclass
class ContextLens:
    """Context Lens — owns KV tier assignment (`anchor_ids`, `mounted_ids`, `hot_id`, `tier_overrides`).
    Decoupled from UI skins (`recommended_skin` is optional metadata only).
    """

    id: str
    name: str
    anchor_ids: list[str] = field(default_factory=list)
    mounted_ids: list[str] = field(default_factory=list)
    hot_id: Optional[str] = None
    tier_overrides: dict[str, str] = field(default_factory=dict)
    recommended_skin: Optional[str] = None
    auto_mount_neighbors: dict[str, Any] = field(
        default_factory=lambda: {
            "enabled": True,
            "rels": ["imports", "appears_in", "set_in", "contains"],
            "max_hops": 1,
            "token_budget": 24576,
        }
    )
    extra_deny_tags: list[str] = field(default_factory=list)
    # Structured JSON predicates only — NEVER string expressions for eval()
    curator_rules: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {"kind": "tool_output", "min_age_turns": 2, "pinned": False, "action": "page_to_vault"}
        ]
    )

    def tier_for(self, entity_id: str) -> str:
        if entity_id in self.tier_overrides:
            return self.tier_overrides[entity_id]
        if entity_id in self.anchor_ids:
            return "T0"
        if self.hot_id == entity_id:
            return "T2"
        if entity_id in self.mounted_ids:
            return "T1"
        return "T4"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ContextLens":
        amn = dict(
            data.get("auto_mount_neighbors")
            or {"enabled": True, "rels": ["imports", "appears_in", "set_in", "contains"], "max_hops": 1, "token_budget": 24576}
        )
        rules = data.get("curator_rules")
        if not isinstance(rules, list):
            rules = [{"kind": "tool_output", "min_age_turns": 2, "pinned": False, "action": "page_to_vault"}]
        return cls(
            id=str(data["id"]),
            name=str(data.get("name") or data["id"]),
            anchor_ids=list(data.get("anchor_ids") or []),
            mounted_ids=list(data.get("mounted_ids") or []),
            hot_id=data.get("hot_id"),
            tier_overrides=dict(data.get("tier_overrides") or {}),
            recommended_skin=data.get("recommended_skin") or data.get("skin"),
            auto_mount_neighbors=amn,
            extra_deny_tags=list(data.get("extra_deny_tags") or []),
            curator_rules=rules,
        )


def slugify_id(prefix: str, text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]+", "_", text).strip("_").lower()[:40]
    return f"{prefix}_{clean or 'item'}"


def make_book_manuscript_lens(
    anchor_ids: Optional[Sequence[str]] = None,
    mounted_ids: Optional[Sequence[str]] = None,
    hot_id: Optional[str] = None,
) -> ContextLens:
    """Create the recommended `book_manuscript` ContextLens for Chronicler workflows."""
    return ContextLens(
        id="book_manuscript",
        name="Book Manuscript (Spoiler-Safe)",
        recommended_skin="chronicler",
        anchor_ids=list(anchor_ids or []),
        mounted_ids=list(mounted_ids or []),
        hot_id=hot_id,
        auto_mount_neighbors={
            "enabled": True,
            "rels": ["appears_in", "located_in", "set_in", "contains"],
            "max_hops": 1,
            "token_budget": 24576,
        },
        extra_deny_tags=["spoiler_locked"],
    )


@functools.lru_cache(maxsize=8192)  # a save looks at every name in the project
def _words(name: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[^\W_]+(?:['\u2019][^\W_]+)*", unicodedata.normalize("NFC", name).lower()))


class NamedSheets:
    """Which sheet of a person or place a name in a scene means. No answer is better than a wrong one."""

    def __init__(self, root: Path, folders: tuple[str, ...] = SHEETS) -> None:
        self._root = root
        self._folders = folders
        self._paths: dict[str, str] = {}
        self._names: dict[str, set[tuple[str, ...]]] = {}  # sheet -> what it is called: file, title, first heading
        self._called: dict[tuple[str, ...], set[str]] = {}
        self._first: dict[str, set[str]] = {}
        self._once: dict[tuple[str, ...], set[str]] = {}  # file names that a sheet had before

    def add(self, eid: str, rel: str, ent: "Entity") -> None:
        if not rel.lower().startswith(self._folders) or Path(rel).suffix.lower() not in MarkdownProseIndexer.MD_EXTS:
            return
        called = [Path(rel).stem]
        if ent.title and ent.title != Path(rel).name:
            called.append(ent.title)
        for heading in (ent.meta.get("headings") or [])[:1]:
            called.append(re.split(r"[:;,(|]|\s[-\u2013\u2014]\s", str(heading).lstrip("# "))[0])  # "Mara Vance (pilot)"
        self._paths[eid] = rel
        self._names[eid] = {w for w in map(_words, called) if w}
        for words in self._names[eid]:
            self._called.setdefault(words, set()).add(eid)
            self._first.setdefault(words[0], set()).add(eid)
        for old in ent.also:
            self._once.setdefault(_words(Path(old).stem), set()).add(eid)

    def __contains__(self, eid: str) -> bool:
        return eid in self._paths

    def _only(self, found: Iterable[str]) -> Optional[str]:
        found = list(found)
        if len(found) > 1:  # a sheet renamed outside Studio is still in the graph under its old name
            found = [e for e in found if (self._root / self._paths[e]).is_file()]
        return found[0] if len(found) == 1 else None

    def find(self, name: str) -> Optional[str]:
        asked = _words(name)
        if not asked:
            return None
        if asked in self._called:
            return self._only(self._called[asked])
        # "Mara Vance" may mean the sheet mara.md, but not if another sheet begins with Mara or this one is of Mara Stone
        one = self._only(self._first.get(asked[0], ()))
        if one and all(n[: len(asked)] == asked[: len(n)] for n in self._names[one] if n[0] == asked[0]):
            return one
        return self._only(self._once.get(asked, ()))


def _still_there(value: Any, shown: str) -> Any:
    """The parts of a value that stand in this text. Numbers and yes/no say nothing about a passage."""
    if isinstance(value, str):
        return value if value in shown else ""
    if isinstance(value, (list, tuple)):
        return [v for v in value if not isinstance(v, (str, dict, list)) or _still_there(v, shown)]
    if isinstance(value, dict):
        return {k: v for k, v in value.items() if _still_there(str(k), shown) and (not isinstance(v, str) or v in shown)}
    return value


class StudioGraph:
    """Persistent Layer 2 Entity/Edge graph, Context Lenses, and Ephemeral T3 manager."""

    def __init__(
        self,
        workspace_root: Path | str,
        auto_persist: bool = True,
        indexers: Optional[IndexerRegistry] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve(strict=False)
        self.kvstudio_dir = self.workspace_root / ".kvstudio"
        self.graph_path = self.kvstudio_dir / "graph.json"
        self.lenses_dir = self.kvstudio_dir / "lenses"
        self.auto_persist = auto_persist
        self.indexers = indexers or IndexerRegistry()
        self._lock = threading.RLock()
        self._waits = threading.local()  # see saving_can_wait
        self.project_class = ProjectClass(self.kvstudio_dir / "class.json")
        self._links_later: Optional[set[str]] = None  # see many_files
        self._nobody: list[tuple[str, str, str]] = []  # file, field and a name in it that fits no file
        self.entities: dict[str, Entity] = {}
        self.edges: list[Edge] = []
        self.lenses: dict[str, ContextLens] = {}
        self._active_t3_ids: set[str] = set()
        self._load()
        self._ensure_default_lens()

    def _load(self) -> None:
        with self._lock:
            if self.graph_path.exists():
                try:
                    raw = json.loads(self.graph_path.read_text(encoding="utf-8"))
                    for eid, edata in (raw.get("entities") or {}).items():
                        d = dict(edata)
                        d.setdefault("id", eid)
                        ent = Entity.from_dict(d)
                        self.entities[ent.id] = ent
                        if ent.kind == "tool_output" and not ent.tombstone and ent.ttl_turns is not None:
                            if ent.age_turns < ent.ttl_turns:
                                self._active_t3_ids.add(ent.id)
                    for edge_d in raw.get("edges") or []:
                        e = Edge.from_dict(edge_d)
                        if e.from_id and e.to_id:
                            self.edges.append(e)
                except Exception:
                    pass

            if self.lenses_dir.exists():
                for lp in sorted(self.lenses_dir.glob("*.json")):
                    try:
                        ldata = json.loads(lp.read_text(encoding="utf-8"))
                        ldata.setdefault("id", lp.stem)
                        lens = ContextLens.from_dict(ldata)
                        self.lenses[lens.id] = lens
                    except Exception:
                        pass

    def _ensure_default_lens(self) -> None:
        with self._lock:
            if "code_default" not in self.lenses:
                self.lenses["code_default"] = ContextLens(
                    id="code_default",
                    name="Code Workbench",
                    recommended_skin="code_ide",
                    anchor_ids=[],
                    mounted_ids=[],
                    hot_id=None,
                    auto_mount_neighbors={
                        "enabled": True,
                        "rels": ["imports", "contains"],
                        "max_hops": 1,
                        "token_budget": 24576,
                    },
                    extra_deny_tags=[],
                )

    @contextlib.contextmanager
    def saving_can_wait(self) -> Iterator[list[str]]:
        """In here a graph that cannot be written is no error for this thread. The list has what went wrong."""
        failed: list[str] = []
        self._waits.failed = failed
        try:
            yield failed
        finally:
            self._waits.failed = None

    @contextlib.contextmanager
    def many_files(self) -> Iterator[None]:
        """Files that are read in here get their links together, and the graph is written once, at the end."""
        with self._lock:
            self._links_later = set()
        try:
            yield
        finally:
            with self._lock:
                changed, self._links_later = self._links_later, None
                if self._sync_derived_file_edges_locked(changed) or changed:
                    if self.auto_persist:
                        self.save_graph()

    def save_graph(self) -> None:
        if self._links_later is not None:
            return
        try:
            self._write_graph()
        except OSError as e:
            failed = getattr(self._waits, "failed", None)
            if failed is None:
                raise
            failed.append(e.strerror or type(e).__name__)

    def _write_graph(self) -> None:
        with self._lock:
            self.kvstudio_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "entities": {eid: ent.to_dict() for eid, ent in self.entities.items()},
                "edges": [e.to_dict() for e in self.edges],
            }
            tmp = self.graph_path.with_suffix(f".json.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")  # another window may write too
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, self.graph_path)

    def save_lens(self, lens: ContextLens | dict[str, Any]) -> dict[str, Any]:
        obj = lens if isinstance(lens, ContextLens) else ContextLens.from_dict(lens)
        with self._lock:
            self.lenses[obj.id] = obj
            if self.auto_persist:
                self.lenses_dir.mkdir(parents=True, exist_ok=True)
                safe_stem = re.sub(r"[^a-zA-Z0-9_.-]+", "_", obj.id)
                fp = self.lenses_dir / f"{safe_stem}.json"
                tmp = fp.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(obj.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                os.replace(tmp, fp)
            return obj.to_dict()

    def get_lens(self, lens_id: str) -> Optional[ContextLens]:
        with self._lock:
            lens = self.lenses.get(lens_id)
            return copy.deepcopy(lens) if lens else None

    def list_lenses(self) -> list[dict[str, Any]]:
        with self._lock:
            return [l.to_dict() for l in self.lenses.values()]

    def ensure_book_manuscript_lens(self) -> dict[str, Any]:
        """Create and persist the optional `book_manuscript` lens if absent, returning its dict."""
        with self._lock:
            existing = self.lenses.get("book_manuscript")
            if existing:
                return existing.to_dict()
        return self.save_lens(make_book_manuscript_lens())

    # ------------------------------------------------------------------
    # Entity & Edge CRUD (including ordered `contains` edges)
    # ------------------------------------------------------------------

    def upsert_entity(self, data: dict[str, Any] | Entity) -> dict[str, Any]:
        ent = data if isinstance(data, Entity) else Entity.from_dict(data)
        now = round(time.time(), 3)
        with self._lock:
            prev = self.entities.get(ent.id)
            if prev:
                ent.created_at = prev.created_at
                if prev.uri == ent.uri:
                    ent.also, ent.seen = prev.also, prev.seen
            ent.updated_at = now
            self.entities[ent.id] = ent
            if ent.uri.startswith("file://"):
                self._sync_derived_file_edges_locked()
            if self.auto_persist:
                self.save_graph()
            return ent.to_dict()

    def _resolve_import_targets_locked(
        self,
        src_rel: str,
        raw_imports: Sequence[str],
        path_to_eid: dict[str, str],
        stem_dir_to_eid: dict[tuple[str, str], str],
        unique_stem_to_eid: dict[str, Optional[str]],
    ) -> list[str]:
        """Resolve parsed import specs to existing workspace file entity IDs."""
        src_parent = Path(src_rel).parent.as_posix()
        if src_parent == ".":
            src_parent = ""
        targets: list[str] = []
        seen: set[str] = set()

        def _try_key(cand: str) -> Optional[str]:
            norm = cand.strip("/").replace("\\", "/")
            if not norm:
                return None
            if norm in path_to_eid:
                return path_to_eid[norm]
            # Strip common extension if provided
            p = Path(norm)
            no_ext = p.with_suffix("").as_posix() if p.suffix else norm
            if no_ext in path_to_eid:
                return path_to_eid[no_ext]
            return None

        for raw in raw_imports:
            spec = str(raw or "").strip()
            if not spec:
                continue
            mod = spec
            names: list[str] = []
            if "(" in spec and spec.endswith(")"):
                mod, rest = spec.split("(", 1)
                mod = mod.strip()
                names = [n.strip() for n in rest[:-1].split(",") if n.strip()]

            candidates: list[str] = []
            if mod.startswith(".") and ("/" in mod or mod.startswith("./") or mod.startswith("../")):
                # JS/TS relative path
                joined = os.path.normpath(os.path.join(src_parent, mod)).replace("\\", "/")
                if not joined.startswith(".."):
                    candidates.append(joined)
            elif mod:
                mod_clean = mod.lstrip(".")
                mod_slash = mod_clean.replace(".", "/")
                candidates.append(mod_slash)
                if src_parent:
                    candidates.append(f"{src_parent}/{mod_slash}")
                for nm in names:
                    candidates.append(f"{mod_slash}/{nm}")
                    if src_parent:
                        candidates.append(f"{src_parent}/{mod_slash}/{nm}")
            else:
                for nm in names:
                    if src_parent:
                        candidates.append(f"{src_parent}/{nm}")
                    candidates.append(nm)

            matched_any = False
            for cand in candidates:
                tid = _try_key(cand)
                if tid and tid not in seen:
                    seen.add(tid)
                    targets.append(tid)
                    matched_any = True

            if not matched_any and mod:
                leaf = mod.lstrip(".").split(".")[-1]
                tid = stem_dir_to_eid.get((src_parent, leaf)) or unique_stem_to_eid.get(leaf)
                if tid and tid not in seen:
                    seen.add(tid)
                    targets.append(tid)
        return targets

    def _value_of(self, ent: Entity, field: str) -> Any:
        """What the head of the file says there."""
        return ent.meta[field] if field in ent.meta else (ent.meta.get("fields") or {}).get(field)

    def _sync_derived_file_edges_locked(self, changed: Iterable[str] = ()) -> bool:
        """Synchronize `imports` edges for code, and the links that the fields in the head of a file make (project_class.py).

        A link made by a rule goes when no text says it any more. A link made by a person stays. For a link from an older
        graph file nobody knows who made it: it goes when the file that should say it is read again and does not.
        """
        if self._links_later is not None:
            self._links_later.update(changed)
            return False
        changed = set(changed)
        rules = self.project_class.now()
        path_to_eid: dict[str, str] = {}
        path_low_to_eid: dict[str, str] = {}
        name_dir_to_eid: dict[tuple[str, str], str] = {}
        name_counts: dict[str, list[str]] = {}
        stem_dir_to_eid: dict[tuple[str, str], str] = {}
        stem_counts: dict[str, list[str]] = {}
        file_eids: set[str] = set()
        sheets = {r.folders: NamedSheets(self.workspace_root, r.folders) for r in rules.links if r.folders}
        once: dict[str, set[str]] = {}  # paths and names that files had before

        for eid, ent in self.entities.items():
            if not ent.uri.startswith("file://"):
                continue
            file_eids.add(eid)
            rel = ent.uri[7:].lstrip("/")
            p = Path(rel)
            no_ext = p.with_suffix("").as_posix()
            path_to_eid[rel] = eid
            path_to_eid[no_ext] = eid
            path_low_to_eid[rel.lower()] = eid
            path_low_to_eid[no_ext.lower()] = eid
            if p.name == "__init__.py" and p.parent.as_posix() not in ("", "."):
                path_to_eid[p.parent.as_posix()] = eid
                path_low_to_eid[p.parent.as_posix().lower()] = eid
            parent_str = "" if p.parent.as_posix() in ("", ".") else p.parent.as_posix()
            name_dir_to_eid[(parent_str, p.name)] = eid
            name_dir_to_eid[(parent_str.lower(), p.name.lower())] = eid
            name_counts.setdefault(p.name, []).append(eid)
            name_counts.setdefault(p.name.lower(), []).append(eid)
            stem_dir_to_eid[(parent_str, p.stem)] = eid
            stem_dir_to_eid[(parent_str.lower(), p.stem.lower())] = eid
            stem_counts.setdefault(p.stem, []).append(eid)
            stem_counts.setdefault(p.stem.lower(), []).append(eid)

            for named in sheets.values():
                named.add(eid, rel, ent)
            for old in map(Path, ent.also):
                for name in (old.as_posix(), old.with_suffix("").as_posix(), old.name, old.stem):
                    once.setdefault(name.lower(), set()).add(eid)

        unique_stem_to_eid: dict[str, Optional[str]] = {
            st: (eids[0] if len(set(eids)) == 1 else None) for st, eids in stem_counts.items()
        }
        unique_name_to_eid: dict[str, Optional[str]] = {
            nm: (eids[0] if len(set(eids)) == 1 else None) for nm, eids in name_counts.items()
        }

        def _resolve_dep_target(src_rel: str, raw_ref: str) -> Optional[str]:
            ref = str(raw_ref or "").strip()
            if not ref:
                return None
            if ref.startswith("file://"):
                ref = ref[7:]
            ref = without_dot_slash(ref).strip("/").replace("\\", "/")
            if not ref:
                return None
            # Direct entity ID match (file:// entities only)
            if ref in file_eids:
                return ref
            src_parent = Path(src_rel).parent.as_posix()
            if src_parent == ".":
                src_parent = ""
            # Exact relative path or path without extension
            if ref in path_to_eid:
                return path_to_eid[ref]
            ref_low = ref.lower()
            if ref_low in path_low_to_eid:
                return path_low_to_eid[ref_low]
            rp = Path(ref)
            ref_no_ext = rp.with_suffix("").as_posix() if rp.suffix else ref
            if ref_no_ext in path_to_eid:
                return path_to_eid[ref_no_ext]
            if ref_no_ext.lower() in path_low_to_eid:
                return path_low_to_eid[ref_no_ext.lower()]
            # Relative to source parent directory
            if src_parent:
                joined = f"{src_parent}/{ref}"
                if joined in path_to_eid:
                    return path_to_eid[joined]
                if joined.lower() in path_low_to_eid:
                    return path_low_to_eid[joined.lower()]
            # Filename match (same directory preferred, then unique filename)
            tid = (
                name_dir_to_eid.get((src_parent, rp.name))
                or name_dir_to_eid.get((src_parent.lower(), rp.name.lower()))
                or unique_name_to_eid.get(rp.name)
                or unique_name_to_eid.get(rp.name.lower())
            )
            if tid:
                return tid
            # Filename stem match (same directory preferred, then unique stem)
            tid = (
                stem_dir_to_eid.get((src_parent, rp.stem))
                or stem_dir_to_eid.get((src_parent.lower(), rp.stem.lower()))
                or unique_stem_to_eid.get(rp.stem)
                or unique_stem_to_eid.get(rp.stem.lower())
            )
            return tid

        said: list[tuple[str, str, str]] = []  # what the texts say now
        read: set[str] = set()  # the files whose text is known
        nobody: list[tuple[str, str, str]] = []

        for eid, ent in self.entities.items():
            if not ent.uri.startswith("file://"):
                continue
            rel = ent.uri[7:].lstrip("/")

            # 1. Code `imports` edges
            raw_imports = ent.meta.get("imports")
            if eid in changed or isinstance(raw_imports, list) or "word_count" in ent.meta:
                read.add(eid)
            if isinstance(raw_imports, list):
                said += [
                    (eid, tid, "imports")
                    for tid in self._resolve_import_targets_locked(
                        rel, raw_imports, path_to_eid, stem_dir_to_eid, unique_stem_to_eid
                    )
                    if tid != eid
                ]

            # 2. What the head says
            for rule in rules.links:
                for name in rule.names(self._value_of(ent, rule.field)):
                    if rule.folders:
                        tid = sheets[rule.folders].find(name)
                    else:
                        tid = _resolve_dep_target(rel, name)
                        if tid is None and len(before := once.get(without_dot_slash(name).lower(), ())) == 1:
                            tid = next(iter(before))
                    if tid is None:
                        nobody.append((eid, rule.field, name))
                    elif tid != eid:
                        said.append((tid, eid, rule.kind) if rule.from_target else (eid, tid, rule.kind))

        self._nobody = nobody
        wanted = set(said)
        its_sheets: dict[str, list[NamedSheets]] = {}
        for rule in rules.links:
            if rule.from_target and rule.folders:
                its_sheets.setdefault(rule.kind, []).append(sheets[rule.folders])
        mutated = False
        kept: list[Edge] = []
        have: set[tuple[str, str, str]] = set()
        for e in self.edges:
            key = (e.from_id, e.to_id, e.rel)
            if e.rel != "contains" and e.made_by == "rule" and e.rel not in rules.kinds and not rules.damage:
                mutated = True  # no rule makes this kind any more
                continue
            if e.rel in rules.kinds and e.made_by != "person":
                says_it = e.to_id if rules.kinds[e.rel] else e.from_id
                if key in wanted:
                    mutated = mutated or e.made_by != "rule"
                    e.made_by = "rule"
                elif (says_it in read) if e.made_by == "rule" else (
                    says_it in changed and (e.rel not in its_sheets or any(e.from_id in named for named in its_sheets[e.rel]))
                ):
                    mutated = True
                    continue
            kept.append(e)
            have.add(key)
        for a, b, rel in said:
            if (a, b, rel) in have or (rules.kinds[rel] and (b, a, rel) in have):
                continue
            kept.append(Edge(from_id=a, to_id=b, rel=rel, made_by="rule"))
            have.add((a, b, rel))
            mutated = True
        self.edges = kept
        return mutated

    def ensure_file_entity(
        self,
        rel_posix: str,
        content: Optional[str] = None,
        meta: Optional[dict[str, Any]] = None,
        shown: Optional[str] = None,
    ) -> dict[str, Any]:
        """`shown`: what is left of `content` after cuts. Names and headings that do not stand in it are not kept."""
        uri = f"file://{rel_posix}"
        rules = self.project_class.now()
        indexed = self.indexers.index_document(rel_posix, content) if content is not None else {}
        seen = renames.seen_now(self.workspace_root / rel_posix, content if shown is None else None) if indexed else None
        if seen and rules.mark:
            seen["rules"] = rules.mark
        head = indexed.get("frontmatter") or {}
        meta_now = indexed.get("meta") or {}
        more = {k: head[k] for k in sorted(rules.fields) if k in head and k not in meta_now}
        if more:
            indexed["meta"] = {**meta_now, "fields": more if shown is None else {k: _still_there(v, shown) for k, v in more.items()}}
        if indexed and shown is not None:
            indexed = {**indexed, "meta": {k: _still_there(v, shown) for k, v in (indexed.get("meta") or {}).items()}}
        with self._lock:
            for ent in self.entities.values():
                if ent.uri == uri:
                    changed = False
                    if indexed:
                        ent.seen = seen
                        idx_meta = indexed.get("meta") or {}
                        if indexed.get("indexer") == "markdown_prose":  # what the head no longer says
                            for k in (*MarkdownProseIndexer.HEAD_KEYS, "depends_on"):
                                ent.meta.pop(k, None)
                            if not rules.damage:
                                ent.meta.pop("fields", None)
                        ent.meta.update(idx_meta)
                        indexed_tags = list(indexed.get("tags") or [])
                        for tg in indexed_tags:
                            if tg not in ent.tags:
                                ent.tags.append(tg)
                        # If frontmatter was edited to remove spoiler_locked, reflect that on entity tags
                        # (Layer 1 Guardrails remains sole deny authority)
                        if indexed.get("indexer") == "markdown_prose" and "spoiler_locked" not in indexed_tags:
                            ent.tags = [t for t in ent.tags if t != "spoiler_locked"]
                        ent.updated_at = round(time.time(), 3)
                        changed = True
                    if self._sync_derived_file_edges_locked([ent.id] if indexed else ()):
                        changed = True
                    if changed and self.auto_persist:
                        self.save_graph()
                    return ent.to_dict()

            eid = slugify_id("ent", rel_posix)
            base_id = eid
            n = 2
            while eid in self.entities and self.entities[eid].uri != uri:
                eid = f"{base_id}_{n}"
                n += 1
            p = Path(rel_posix)
            merged_meta = {"path": rel_posix, "ext": p.suffix.lower(), **(indexed.get("meta") or {}), **(meta or {})}
            ent = Entity(
                id=eid,
                kind="file",
                title=p.name,
                uri=uri,
                tags=list(indexed.get("tags") or []),
                pinned=False,
                meta=merged_meta,
                seen=seen,
            )
            self.entities[eid] = ent
            self._sync_derived_file_edges_locked([eid] if indexed else ())
            if self.auto_persist:
                self.save_graph()
            return ent.to_dict()

    def renamed_to(
        self, there: Mapping[str, os.stat_result], look: Callable[[str], Optional[str]], texts: Mapping[str, str] = {},
    ) -> dict[str, str]:
        """Which files of the graph have one of these paths now: {old path: new path}. A path that the graph has is not new.
        `texts`: of files that were read already."""
        new, known = dict(there), []
        uris = {f"file://{p}" for p in there}
        numbers, sizes = {st.st_ino for st in there.values()}, {st.st_size for st in there.values()}
        marks = {p: renames.text_mark(t) for p, t in texts.items()}
        all_marks = set(marks.values()) if len(marks) == len(there) else None
        with self._lock:  # every file that is new to Studio comes through here, so this only picks out what can fit
            for e in self.entities.values():
                if e.uri in uris:
                    new.pop(e.uri[7:], None)
                elif (s := e.seen) and (
                    s["entry"][1] in numbers or (s.get("mark") in all_marks if all_marks is not None else s["size"] in sizes)
                ):
                    known.append(e)
        if not new or not known:
            return {}

        def text_and_names(path: str) -> Optional[tuple[str, dict[str, Any]]]:
            text = texts[path] if path in texts else look(path)
            return None if text is None else (text, self.indexers.index_document(path, text).get("meta") or {})

        return renames.find(
            ((e.uri[7:], e.seen, e.meta) for e in known), new,
            lambda p: p not in there and not os.path.lexists(self.workspace_root / p), text_and_names,
            marks,
        )

    def not_read(self, there: Mapping[str, os.stat_result]) -> list[str]:
        """Which of these files the graph does not have as they are now, for the rules of today."""
        mark = self.project_class.now().mark
        with self._lock:
            seen = {e.uri[7:]: e.seen or {} for e in self.entities.values() if e.kind == "file" and e.uri.startswith("file://")}
        return [
            p for p, st in there.items()
            if (s := seen.get(p, {})).get("at") != st.st_ctime_ns or s.get("size") != st.st_size or s.get("rules", "") != mark
        ]

    def findings(self) -> list[dict[str, Any]]:
        """What the checks of the project find in the graph as it is. `text` is for the person and may name other files; `note`
        and `quote` say only what stands in the file itself."""
        with self._lock:
            self._sync_derived_file_edges_locked()
            rules = self.project_class.now()
            files = {eid: (e.uri[7:], e) for eid, e in self.entities.items() if e.kind == "file" and e.uri.startswith("file://")}
            out: list[dict[str, Any]] = []

            def found(check: Check, eid: str, text: str, note: str, quote: str = "", *what: Any) -> None:
                key = json.dumps([check.form, check.about, check.other, quote, what], ensure_ascii=False)
                out.append({
                    "check": check.name, "form": check.form, "path": files[eid][0], "text": text, "note": note, "quote": quote,
                    "mark": hashlib.sha256(f"{eid} {check.name} {key}".encode()).hexdigest()[:16],
                })

            def number(eid: str) -> Optional[float]:
                try:
                    n = float(str(self._value_of(files[eid][1], rules.order)).strip())
                except ValueError:
                    return None
                return n if math.isfinite(n) else None

            for check in rules.checks:
                covered = [eid for eid, (rel, _) in files.items() if check.covers(rel)]
                if check.form == "unknown":
                    for eid, name in dict.fromkeys((e, n) for e, f, n in self._nobody if f == check.about):
                        if eid in files and check.covers(files[eid][0]):
                            said = f'"{name}" fits no file, or more than one'
                            found(check, eid, said, said, name)
                elif check.form == "missing":
                    for eid in covered:
                        ent = files[eid][1]
                        value = self._value_of(ent, check.about)
                        cut = value is not None and "mark" not in (ent.seen or {})  # it is there, and a cut hides it
                        if "word_count" in ent.meta and value in (None, "", []) and not cut:
                            found(check, eid, f'No "{check.about}" in its head', f'No "{check.about}" in its head')
                elif check.form == "alone":
                    linked: set[str] = set()
                    for e in self.edges:
                        if e.rel == check.about and e.from_id in files and e.to_id in files:
                            if check.fits_other(files[e.to_id][0]):
                                linked.add(e.from_id)
                            if check.fits_other(files[e.from_id][0]):
                                linked.add(e.to_id)
                    with_whom = f" with a file in {' or '.join(check.other)}" if check.other else ""
                    for eid in covered:
                        if eid not in linked:
                            found(check, eid, f'No link "{check.about}"{with_whom}', f'No link "{check.about}"{with_whom}')
                else:
                    for e in self.edges:
                        a, b = (e.to_id, e.from_id) if rules.kinds.get(e.rel) else (e.from_id, e.to_id)  # a needs b
                        if e.rel != check.about or a not in files or b not in files or not check.covers(files[a][0]):
                            continue
                        x, y = number(a), number(b)
                        if x is not None and y is not None and x < y:
                            found(check, a, f"Stands at {x:g}, but needs {files[b][0]}, which stands at {y:g}",
                                  f'Stands before what it needs ("{check.about}")', "", x, y, b)
            return sorted(out, key=lambda f: (f["check"], f["path"], f["quote"]))

    def move_file(self, old: str, new: str) -> Optional[str]:
        """The file `old` is `new` from now on. Its id stays, and with it links, order and load lists. Returns the id."""
        with self._lock:
            ent = next((e for e in self.entities.values() if e.kind == "file" and e.uri == f"file://{old}"), None)
            if ent is None or any(e.uri == f"file://{new}" for e in self.entities.values()):
                return None
            for e in self.entities.values():
                if e.uri == f"file://{old}":  # the file, and parts of it
                    e.uri = f"file://{new}"
                    if e.title.startswith(Path(old).name):
                        e.title = Path(new).name + e.title[len(Path(old).name) :]
            ent.also = [*(p for p in ent.also if p not in (old, new)), old]
            ent.meta.update(path=new, ext=Path(new).suffix.lower())
            self._sync_derived_file_edges_locked()
            if self.auto_persist:
                self.save_graph()
            return ent.id

    def path_now(self, rel_posix: str) -> Optional[str]:
        """Where the file is that had this path before."""
        with self._lock:
            now = [e.uri[7:] for e in self.entities.values() if rel_posix in e.also]
        return now[0] if len(now) == 1 else None

    def get_entity(self, entity_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            ent = self.entities.get(entity_id)
            return ent.to_dict() if ent else None

    def remove_entity(self, entity_id: str) -> bool:
        with self._lock:
            if entity_id not in self.entities:
                return False
            self.entities.pop(entity_id, None)
            self._active_t3_ids.discard(entity_id)
            self.edges = [e for e in self.edges if e.from_id != entity_id and e.to_id != entity_id]
            if self.auto_persist:
                self.save_graph()
            return True

    def add_edge(
        self, from_id: str, to_id: str, rel: str, order: Optional[int] = None, made_by: str = "person"
    ) -> dict[str, Any]:
        edge = Edge(from_id=from_id, to_id=to_id, rel=rel, order=order, made_by=made_by)
        with self._lock:
            for existing in self.edges:
                if existing.from_id == edge.from_id and existing.to_id == edge.to_id and existing.rel == edge.rel:
                    theirs = made_by == "person" != existing.made_by  # the person says it too, so it stays
                    if theirs:
                        existing.made_by = "person"
                    if order is not None:
                        existing.order = order
                    if theirs or order is not None:
                        if self.auto_persist:
                            self.save_graph()
                    return existing.to_dict()
            self.edges.append(edge)
            if self.auto_persist:
                self.save_graph()
            return edge.to_dict()

    def get_ordered_children(self, parent_id: str, rel: str = "contains") -> list[str]:
        with self._lock:
            matching = [e for e in self.edges if e.from_id == parent_id and e.rel == rel]
        matching.sort(key=lambda e: (e.order is None, e.order if e.order is not None else 0, e.to_id))
        return [e.to_id for e in matching]

    def reorder_contains(
        self,
        parent_id: str,
        ordered_child_ids: Sequence[str],
        rel: str = "contains",
        visible_ids: Optional[Iterable[str]] = None,
    ) -> dict[str, Any]:
        """Atomically reorder `contains(order)` edges under `parent_id` and persist to `.kvstudio/graph.json`.

        When `visible_ids` is provided (capped / agent view), splices ONLY the reordered visible
        children back into the exact index slots previously occupied by visible children, leaving
        every hidden/denied child pinned at its exact original slot and returning ONLY visible IDs.
        """
        pid = str(parent_id or "").strip()
        if not pid:
            raise ValueError("parent_id is required")

        vis_set: Optional[set[str]] = (
            {str(v).strip() for v in visible_ids if str(v).strip()}
            if visible_ids is not None
            else None
        )

        cleaned_order: list[str] = []
        seen: set[str] = set()
        for raw_cid in ordered_child_ids:
            cid = str(raw_cid or "").strip()
            if not cid or cid in seen:
                continue
            if vis_set is not None and cid not in vis_set:
                continue
            cleaned_order.append(cid)
            seen.add(cid)

        with self._lock:
            previous_edges = [e.to_dict() for e in self.edges if e.from_id == pid and e.rel == rel]
            previous_order = self.get_ordered_children(pid, rel=rel)

            if vis_set is not None:
                vis_indices = [i for i, cid in enumerate(previous_order) if cid in vis_set]
                prev_visible_order = [previous_order[i] for i in vis_indices]
                # Preserve any visible children not explicitly listed in their prior relative order
                for old_cid in prev_visible_order:
                    if old_cid not in seen:
                        cleaned_order.append(old_cid)
                        seen.add(old_cid)

                merged_order = list(previous_order)
                for slot_idx, new_cid in zip(vis_indices, cleaned_order):
                    merged_order[slot_idx] = new_cid
                if len(cleaned_order) > len(vis_indices):
                    merged_order.extend(cleaned_order[len(vis_indices) :])

                other_edges = [e for e in self.edges if not (e.from_id == pid and e.rel == rel)]
                new_edges = [
                    Edge(from_id=pid, to_id=cid, rel=rel, order=idx)
                    for idx, cid in enumerate(merged_order, start=1)
                ]
                self.edges = other_edges + new_edges
                if self.auto_persist:
                    self.save_graph()

                # Return ONLY visible IDs & contiguously numbered visible edges (never leak hidden IDs!)
                visible_new_edges = [
                    {"from": pid, "to": cid, "rel": rel, "order": idx}
                    for idx, cid in enumerate(cleaned_order, start=1)
                ]
                return {
                    "ok": True,
                    "parent_id": pid,
                    "rel": rel,
                    "previous_order": prev_visible_order,
                    "previous_edges": previous_edges,
                    "ordered_child_ids": cleaned_order,
                    "edges": visible_new_edges,
                }

            # Uncapped reorder: keep any existing children not explicitly listed appended in prior relative order
            for old_cid in previous_order:
                if old_cid not in seen:
                    cleaned_order.append(old_cid)
                    seen.add(old_cid)

            other_edges = [e for e in self.edges if not (e.from_id == pid and e.rel == rel)]
            new_edges = [
                Edge(from_id=pid, to_id=cid, rel=rel, order=idx)
                for idx, cid in enumerate(cleaned_order, start=1)
            ]
            self.edges = other_edges + new_edges
            if self.auto_persist:
                self.save_graph()
            return {
                "ok": True,
                "parent_id": pid,
                "rel": rel,
                "previous_order": previous_order,
                "previous_edges": previous_edges,
                "ordered_child_ids": cleaned_order,
                "edges": [e.to_dict() for e in new_edges],
            }

    def restore_contains_edges(
        self,
        parent_id: str,
        edges_data: Sequence[dict[str, Any]],
        rel: str = "contains",
    ) -> dict[str, Any]:
        """Restore exact prior `(parent_id, rel)` edges for undo."""
        pid = str(parent_id or "").strip()
        with self._lock:
            other_edges = [e for e in self.edges if not (e.from_id == pid and e.rel == rel)]
            restored = [Edge.from_dict(d) for d in edges_data if d.get("from") or d.get("from_id")]
            self.edges = other_edges + restored
            if self.auto_persist:
                self.save_graph()
            return {
                "ok": True,
                "parent_id": pid,
                "rel": rel,
                "ordered_child_ids": self.get_ordered_children(pid, rel=rel),
            }

    def remove_edge(self, from_id: str, to_id: str, rel: Optional[str] = None) -> int:
        with self._lock:
            before = len(self.edges)
            self.edges = [
                e for e in self.edges
                if not (e.from_id == from_id and e.to_id == to_id and (rel is None or e.rel == rel))
            ]
            removed = before - len(self.edges)
            if removed and self.auto_persist:
                self.save_graph()
            return removed

    def get_neighbors(
        self,
        seed_ids: Sequence[str],
        rels: Optional[Iterable[str]] = None,
        max_hops: int = 1,
    ) -> list[str]:
        rel_set = set(rels) if rels else None
        visited = set(seed_ids)
        frontier = list(seed_ids)
        discovered: list[str] = []

        with self._lock:
            edges_snap = sorted(
                self.edges,
                key=lambda e: (e.order is None, e.order if e.order is not None else 0),
            )
            entities_keys = set(self.entities.keys())

        for _ in range(max(0, max_hops)):
            next_frontier: list[str] = []
            for src in frontier:
                for e in edges_snap:
                    if rel_set is not None and e.rel not in rel_set:
                        continue
                    nxt = None
                    if e.from_id == src:
                        nxt = e.to_id
                    elif e.to_id == src and e.rel in ("appears_in", "located_in", "set_in", "mentions"):
                        nxt = e.from_id
                    if nxt and nxt not in visited and nxt in entities_keys:
                        visited.add(nxt)
                        discovered.append(nxt)
                        next_frontier.append(nxt)
            frontier = next_frontier
            if not frontier:
                break
        return discovered

    def compute_auto_mount_neighbors(
        self,
        lens: ContextLens,
        token_estimator: Callable[[dict[str, Any]], int],
        is_allowed: Optional[Callable[[dict[str, Any]], bool]] = None,
    ) -> list[str]:
        cfg = lens.auto_mount_neighbors or {}
        if not cfg.get("enabled", False):
            return []
        seeds: list[str] = []
        if lens.hot_id:
            seeds.append(lens.hot_id)
        for mid in lens.mounted_ids:
            if mid not in seeds:
                seeds.append(mid)
        if not seeds:
            return []

        rels = cfg.get("rels") or ["imports", "appears_in", "set_in", "contains"]
        max_hops = int(cfg.get("max_hops", 1))
        budget = int(cfg.get("token_budget", 24576))

        candidates = self.get_neighbors(seeds, rels=rels, max_hops=max_hops)
        already = set(lens.anchor_ids) | set(lens.mounted_ids) | ({lens.hot_id} if lens.hot_id else set())

        selected: list[str] = []
        used = 0
        for cid in candidates:
            if cid in already:
                continue
            ent = self.get_entity(cid)
            if not ent:
                continue
            if is_allowed is not None and not is_allowed(ent):
                continue
            est = max(64, int(token_estimator(ent)))
            if used + est <= budget:
                selected.append(cid)
                used += est
        return selected

    # ------------------------------------------------------------------
    # Ephemeral T3 Tool Brick TTL Tracking & Same-Tool+Args Superseding
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_args_key(tool_name: str, arguments: Optional[dict[str, Any]]) -> str:
        if arguments is None:
            return tool_name
        canon = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return f"{tool_name}::{hashlib.sha256(canon.encode('utf-8')).hexdigest()[:12]}"

    def register_tool_brick(
        self,
        tool_name: str,
        title: str,
        content: str,
        ttl_turns: int = 2,
        arguments: Optional[dict[str, Any]] = None,
        meta: Optional[dict[str, Any]] = None,
    ) -> tuple[dict[str, Any], list[dict[str, str]]]:
        """Register an ephemeral T3 tool output brick and supersede older unpinned runs.

        Returns `(new_entity_dict, superseded_list)` where each superseded item contains
        `{"id": old_id, "tombstone": "1-line tombstone"}`.
        """
        ts_ms = int(time.time() * 1000)
        eid = f"t3_{re.sub(r'[^a-zA-Z0-9_]+', '_', tool_name).lower()[:24]}_{ts_ms % 1000000}"
        akey = self._compute_args_key(tool_name, arguments)
        superseded: list[dict[str, str]] = []

        with self._lock:
            while eid in self.entities:
                eid += "x"

            # Same-tool (+ matching args if provided) supersession with 1-line tombstone
            for old_id in list(self._active_t3_ids):
                old_ent = self.entities.get(old_id)
                if not old_ent or old_ent.pinned:
                    continue
                same_call = (
                    (arguments is not None and old_ent.args_key == akey)
                    or (arguments is None and old_ent.tool_name == tool_name)
                )
                if same_call:
                    tomb = f"[SUPERSEDED] {old_ent.title} ({old_id}) replaced by {eid}"
                    old_ent.tombstone = tomb
                    old_ent.updated_at = round(time.time(), 3)
                    self._active_t3_ids.discard(old_id)
                    superseded.append({"id": old_id, "tombstone": tomb})
                    self.edges.append(Edge(from_id=eid, to_id=old_id, rel="supersedes"))

            new_ent = Entity(
                id=eid,
                kind="tool_output",
                title=title or f"Tool: {tool_name}",
                uri=f"tool://{tool_name}/{eid}",
                tags=["ephemeral", f"tool:{tool_name}"],
                pinned=False,
                meta={"tool_name": tool_name, **(meta or {})},
                content=content,
                ttl_turns=max(1, int(ttl_turns)),
                age_turns=0,
                tool_name=tool_name,
                args_key=akey,
            )
            self.entities[eid] = new_ent
            self._active_t3_ids.add(eid)
            if self.auto_persist:
                self.save_graph()
            return new_ent.to_dict(), superseded

    def advance_turn_ttl(self) -> list[str]:
        """Increment `age_turns` on active unpinned T3 bricks; return expired IDs paged to T4 Vault."""
        expired_ids: list[str] = []
        now = round(time.time(), 3)
        with self._lock:
            changed = False
            for eid in list(self._active_t3_ids):
                ent = self.entities.get(eid)
                if not ent or ent.pinned:
                    continue
                ent.age_turns += 1
                ttl = int(ent.ttl_turns if ent.ttl_turns is not None else 2)
                changed = True
                if ent.age_turns >= ttl:
                    ent.tombstone = f"[TTL_EXPIRED] {ent.title} paged to T4 Vault after {ent.age_turns} turn(s)"
                    ent.updated_at = now
                    self._active_t3_ids.discard(eid)
                    expired_ids.append(eid)
            if changed and self.auto_persist:
                self.save_graph()
        return expired_ids

    def set_entity_pinned(self, entity_id: str, pinned: bool = True) -> Optional[dict[str, Any]]:
        with self._lock:
            ent = self.entities.get(entity_id)
            if not ent:
                return None
            ent.pinned = bool(pinned)
            if pinned:
                ent.ttl_turns = None
                self._active_t3_ids.discard(entity_id)
            ent.updated_at = round(time.time(), 3)
            if self.auto_persist:
                self.save_graph()
            return ent.to_dict()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "version": 1,
                "entities": {eid: ent.to_dict() for eid, ent in self.entities.items()},
                "edges": [e.to_dict() for e in self.edges],
                "lenses": [l.to_dict() for l in self.lenses.values()],
            }
