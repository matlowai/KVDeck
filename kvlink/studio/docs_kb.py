"""Agentic Companion Knowledge Base (`docs_kb`) & `canon:docs_md:v1` `.kvb3` Pin Support.

Zero-VRAM, pure-stdlib SQLite FTS5 index over `docs/studio_help_kb.md` stored
strictly outside the workspace in `<state_dir>/docs_kb.db`:
  - Indexes every Markdown section with slug, heading, line range, and full prose.
  - Exposes `search(query, top_k=6)`, `list_sections()`, `get_section(slug)`,
    `get_webmcp_guide()`, `get_llms_txt()`, `build_7layer_instruction_stack(...)`,
    and `build_kvb3_pin_payload()` (`canon:docs_md:v1`, read-only, `0 B` SSD wear).
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Optional

from kvlink.studio.adapters import MIN_THINKING_MAX_TOKENS

CANON_DOCS_PRIMER_ID: str = "canon:docs_md:v1"
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(text: str) -> str:
    return _SLUG_RE.sub("-", str(text or "").lower()).strip("-") or "section"


def _default_repo_docs_dir() -> Path:
    repo_docs = Path(__file__).resolve().parents[2] / "docs"
    if (repo_docs / "studio_help_kb.md").exists():
        return repo_docs
    pkg_docs = Path(__file__).resolve().parents[1] / "_docs_assets"
    if (pkg_docs / "studio_help_kb.md").exists():
        return pkg_docs
    try:
        import importlib.resources as _ilr

        res = _ilr.files("kvlink").joinpath("_docs_assets")
        res_path = Path(str(res))
        if (res_path / "studio_help_kb.md").exists():
            return res_path
    except Exception:
        pass
    return repo_docs


def _parse_markdown_sections(text: str) -> list[dict[str, Any]]:
    lines = text.splitlines()
    sections: list[dict[str, Any]] = []
    cur_heading = "Overview"
    cur_level = 1
    cur_start = 1
    cur_buf: list[str] = []

    def _flush(end_line: int) -> None:
        body = "\n".join(cur_buf).strip()
        if not body:
            return
        sections.append(
            {
                "slug": _slugify(cur_heading),
                "heading": cur_heading,
                "level": cur_level,
                "line_start": cur_start,
                "line_end": end_line,
                "body": body,
            }
        )

    for idx, ln in enumerate(lines, start=1):
        m = _HEADING_RE.match(ln)
        if m:
            _flush(idx - 1)
            cur_level = len(m.group(1))
            cur_heading = m.group(2).strip()
            cur_start = idx
            cur_buf = [ln]
        else:
            cur_buf.append(ln)
    _flush(len(lines))

    # Ensure unique slugs
    seen: dict[str, int] = {}
    for sec in sections:
        base = sec["slug"]
        if base in seen:
            seen[base] += 1
            sec["slug"] = f"{base}-{seen[base]}"
        else:
            seen[base] = 1
    return sections


class CompanionKBIndex:
    """SQLite FTS5 Companion KB index (`scope="docs_kb"`, `0 MiB` GPU VRAM)."""

    scope: str = "docs_kb"

    def __init__(
        self,
        *,
        db_path: Path,
        docs_dir: Optional[Path] = None,
    ) -> None:
        self.db_path = Path(db_path).resolve()
        self.docs_dir = Path(docs_dir).resolve() if docs_dir else _default_repo_docs_dir()
        self.kb_path = self.docs_dir / "studio_help_kb.md"
        self.llms_txt_path = self.docs_dir / "llms.txt"
        self.llms_full_path = self.docs_dir / "llms-full.txt"
        self._lock = threading.RLock()
        self._indexed_sha: Optional[str] = None
        self._sections: list[dict[str, Any]] = []
        self._conn = self._open_db()
        self.ensure_indexed()

    def _open_db(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kb_sections (
                slug TEXT PRIMARY KEY,
                heading TEXT NOT NULL,
                level INTEGER NOT NULL,
                line_start INTEGER NOT NULL,
                line_end INTEGER NOT NULL,
                body TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS kb_fts USING fts5(
                slug UNINDEXED,
                heading,
                body,
                tokenize='porter unicode61'
            )
            """
        )
        conn.commit()
        return conn

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def _read_kb_text(self) -> str:
        if self.kb_path.exists():
            return self.kb_path.read_text(encoding="utf-8", errors="replace")
        return "# KVDeck Studio Companion KB\n\nCompanion documentation file not found."

    def ensure_indexed(self, force: bool = False) -> dict[str, Any]:
        with self._lock:
            text = self._read_kb_text()
            sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if not force and self._indexed_sha == sha and self._sections:
                return {"ok": True, "scope": self.scope, "sha256": sha, "sections": len(self._sections), "reindexed": False}

            secs = _parse_markdown_sections(text)
            cur = self._conn.cursor()
            cur.execute("DELETE FROM kb_sections")
            cur.execute("DELETE FROM kb_fts")
            for s in secs:
                cur.execute(
                    "INSERT INTO kb_sections (slug, heading, level, line_start, line_end, body) VALUES (?, ?, ?, ?, ?, ?)",
                    (s["slug"], s["heading"], s["level"], s["line_start"], s["line_end"], s["body"]),
                )
                cur.execute(
                    "INSERT INTO kb_fts (slug, heading, body) VALUES (?, ?, ?)",
                    (s["slug"], s["heading"], s["body"]),
                )
            self._conn.commit()
            self._indexed_sha = sha
            self._sections = secs
            return {"ok": True, "scope": self.scope, "sha256": sha, "sections": len(secs), "reindexed": True}

    def list_sections(self) -> list[dict[str, Any]]:
        self.ensure_indexed()
        return [
            {
                "slug": s["slug"],
                "heading": s["heading"],
                "level": s["level"],
                "line_start": s["line_start"],
                "line_end": s["line_end"],
            }
            for s in self._sections
        ]

    def get_section(self, slug: str) -> Optional[dict[str, Any]]:
        self.ensure_indexed()
        want = _slugify(slug)
        for s in self._sections:
            if s["slug"] == want or want in s["slug"]:
                return dict(s)
        return None

    def get_full_markdown(self) -> dict[str, Any]:
        self.ensure_indexed()
        text = self._read_kb_text()
        return {
            "ok": True,
            "scope": self.scope,
            "primer_id": CANON_DOCS_PRIMER_ID,
            "sha256": self._indexed_sha,
            "bytes": len(text.encode("utf-8")),
            "sections": len(self._sections),
            "markdown": text,
        }

    def get_llms_txt(self, full: bool = False) -> str:
        target = self.llms_full_path if full else self.llms_txt_path
        if target.exists():
            return target.read_text(encoding="utf-8", errors="replace")
        return self._read_kb_text()

    def search(self, query: str, *, top_k: int = 6) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.ensure_indexed()
        raw_q = str(query or "").strip()
        k = max(1, min(20, int(top_k or 6)))
        tokens = [t for t in re.findall(r"[A-Za-z0-9_+#.-]{2,}", raw_q) if t.lower() not in ("the", "and", "for", "with")]

        hits: list[dict[str, Any]] = []
        with self._lock:
            if tokens:
                fts_expr = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in tokens[:10])
                try:
                    rows = self._conn.execute(
                        """
                        SELECT s.slug, s.heading, s.line_start, s.line_end, s.body,
                               bm25(kb_fts, 0.0, 3.0, 1.0) AS rank_score
                        FROM kb_fts
                        JOIN kb_sections s ON s.slug = kb_fts.slug
                        WHERE kb_fts MATCH ?
                        ORDER BY rank_score ASC
                        LIMIT ?
                        """,
                        (fts_expr, k),
                    ).fetchall()
                    for r in rows:
                        hits.append(
                            {
                                "slug": r["slug"],
                                "heading": r["heading"],
                                "line_start": r["line_start"],
                                "line_end": r["line_end"],
                                "score": round(-float(r["rank_score"]), 4),
                                "snippet": str(r["body"])[:420].strip(),
                            }
                        )
                except sqlite3.OperationalError:
                    hits = []

            # Substring fallback if punctuation-heavy query (e.g. "chrome://flags/#enable-webmcp-testing")
            if not hits and raw_q:
                low = raw_q.lower()
                for s in self._sections:
                    hay = f"{s['heading']}\n{s['body']}".lower()
                    if low in hay:
                        hits.append(
                            {
                                "slug": s["slug"],
                                "heading": s["heading"],
                                "line_start": s["line_start"],
                                "line_end": s["line_end"],
                                "score": 1.0,
                                "snippet": str(s["body"])[:420].strip(),
                            }
                        )
                hits = hits[:k]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "scope": self.scope,
            "primer_id": CANON_DOCS_PRIMER_ID,
            "query": raw_q,
            "hits": hits,
            "total_sections": len(self._sections),
            "elapsed_ms": elapsed_ms,
        }

    def get_webmcp_guide(self) -> dict[str, Any]:
        sec = self.get_section("3-enabling-native-browser-webmcp") or self.get_section("webmcp")
        return {
            "ok": True,
            "flag_url": "chrome://flags/#enable-webmcp-testing",
            "api_surface": "document.modelContext ?? navigator.modelContext",
            "requires_secure_context": True,
            "loopback_qualifies": True,
            "section": sec,
        }

    def build_kvb3_pin_payload(self) -> dict[str, Any]:
        """Return 1-click read-only `canon:docs_md:v1` `.kvb3` pin specification (`0 B` SSD wear)."""
        self.ensure_indexed()
        text = self._read_kb_text()
        est_tokens = max(1, len(text) // 4)
        return {
            "ok": True,
            "brick_id": "kb_studio_help_v1",
            "title": "KVDeck Studio Companion KB (Read-Only)",
            "scope": self.scope,
            "primer_id": CANON_DOCS_PRIMER_ID,
            "read_only": True,
            "ssd_wear_bytes": 0,
            "mount_latency_target_ms": 50,
            "content_sha256": self._indexed_sha,
            "estimated_tokens": est_tokens,
            "sections": len(self._sections),
            "source_doc": "docs/studio_help_kb.md",
            "text": text,
        }

    def build_7layer_instruction_stack(self, state_snapshot: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        """Build the 7-layer scoped instruction stack + touch-following context (ported from comfyui-snap)."""
        st = dict(state_snapshot or {})
        bricks = st.get("activeBricks") or []
        skin_id = st.get("skinId") or "code_ide"
        lens = st.get("activeLens") or {}
        layers = [
            {
                "layer": 1,
                "name": "global_standing_orders",
                "summary": f"Hard >={MIN_THINKING_MAX_TOKENS} thinking output floor; zero silent fallbacks; local-first privacy.",
            },
            {
                "layer": 2,
                "name": "kernel_guardrails_floor",
                "summary": "Layer-1 Guardrails enforced server-side with uniform 404 noninterference for denied/spoiler paths.",
            },
            {
                "layer": 3,
                "name": "active_workspace_lens",
                "summary": f"Lens '{lens.get('id', 'code_default')}' (horizon={st.get('horizonRank')}).",
            },
            {
                "layer": 4,
                "name": "active_skin_contract",
                "summary": f"Active skin '{skin_id}' with strict WebMCP namespace isolation.",
            },
            {
                "layer": 5,
                "name": "mounted_brick_provenance",
                "summary": f"{len(bricks)} mounted KV brick(s), busRevision={st.get('busRevision', 1)}.",
            },
            {
                "layer": 6,
                "name": "companion_kb",
                "summary": f"Indexed Companion KB ({len(self._sections)} sections, primer={CANON_DOCS_PRIMER_ID}, sha={(self._indexed_sha or '')[:12]}).",
            },
            {
                "layer": 7,
                "name": "touch_following_focus",
                "summary": f"Workspace '{st.get('workspace_name', 'workspace')}', activeThread={st.get('activeThreadId')}.",
            },
        ]
        return {"ok": True, "layers": layers, "count": len(layers)}
