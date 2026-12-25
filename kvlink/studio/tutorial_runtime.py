"""Interactive Penguin Video Tutorial Scenes & In-UI Helper Agent Runtime (`kvlink.studio.tutorial_runtime`).

Provides two strictly bounded, zero-disk-pollution capabilities for KVDeck Studio:
  1. **Ephemeral Penguin Video Tutorial Bricks (`stage_tutorial_scene`):**
     Mounts, hot-swaps, evicts, reloads, and cleans up realistic in-memory demo bricks
     mirroring the flagship KVDeck Penguin videos (`Mini-Tetris <-> Mini-Snake` whole-codebase
     swap, `SPRING20 -> FLASH50 -> None` store policy, 3-issue SymPy virtual-memory paging,
     and live SIGKV `core_auth.py` v1 -> v2 + `A3_new_notice_sig`).
     - NEVER creates, modifies, or deletes any file on disk in the user's workspace.
     - Sized >= 960 chars per brick so `StudioKernel.sync_kv()` compiles them as genuine GPU KV bricks.
     - Tagged `tutorial_ephemeral=True` so exiting or restoring cleans up 100% spotlessly.

  2. **Built-In Browser-Agnostic UI Helper Agent (`run_tutorial_helper`):**
     Gives users a live helper agent right inside the Tutorial modal/coach dock that can
     explain KVDeck concepts, make Studio widgets glow, navigate tabs/rails/popovers, stage
     tutorial scenes, or run live demo inference — working in EVERY browser even when Chrome's
     native WebMCP flag (`navigator.modelContext`) is unsupported or disabled!
     - Grounded in `StudioKernel.docs_kb` (Companion KB SQLite FTS5) + live Studio state.
     - Uses the active hot LLM backend when online (strictly enforcing `max_tokens >= 65536`
       on thinking/reasoning models!) with an instant deterministic KB + UI-action fallback
       when offline or when the model omits structured action blocks.
     - Strictly allowlisted safe UI actions only (zero workspace file writes, zero shell exec).
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Mapping, Optional, Sequence

from kvlink.os_core.coherency_kernel import (
    extract_changed_ast_signature,
    format_declarative_tool_notice,
    route_hotswap_regime,
)
from kvlink.studio.adapters import MIN_THINKING_MAX_TOKENS, takes_own_sampling


# ---------------------------------------------------------------------------
# 1. Semantic UI Target Atlas (Every glowable / controllable Studio widget)
# ---------------------------------------------------------------------------

STUDIO_UI_TARGETS: dict[str, dict[str, Any]] = {
    "studio.context_ribbon": {
        "label": "Active KV Bus Slot Ribbon",
        "selector": '[data-target="studio.context_ribbon"]',
        "summary": "Proportional token bar showing Slot #1 T0 anchor, mounted T1/T2 bricks, blast-radius pills, and compose latency.",
        "keywords": ("ribbon", "slot", "bus", "brick", "bar", "tokens", "t0", "t1", "t2", "middle", "swap"),
    },
    "studio.perf_meter": {
        "label": "Live Telemetry & Waterfall Pill",
        "selector": '[data-target="studio.perf_meter"]',
        "summary": "Live KVDeck link speed (M tok/s), indexing, decode tok/s, in-flight requests, and KVB3 O_DIRECT SSD waterfall.",
        "keywords": ("perf", "telemetry", "ttft", "speed", "waterfall", "ssd", "kvb3", "latency", "tok/s", "sparkline", "chart"),
    },
    "studio.sigkv_pill": {
        "label": "Live SIGKV Decoding Pill",
        "selector": '[data-target="studio.sigkv_pill"]',
        "summary": "Monitors active live decoding streams for mid-decode hot-swaps (`A3_new_notice_sig`, 3-Regime Router, Sterile Cockpit).",
        "keywords": ("sigkv", "hotswap", "hot-swap", "mid-decode", "live", "active", "3-regime", "regime", "a3"),
    },
    "studio.dpo_slider": {
        "label": "DPO Query Adapter Scale",
        "selector": '[data-target="studio.dpo_slider"]',
        "summary": "Gate-1 base-KV isolated No-MoE DPO query adapter scale (0.00–0.60) that reduces overthinking with 0 brick invalidation.",
        "keywords": ("dpo", "slider", "lora", "adapter", "overthink", "scale", "0.35"),
    },
    "studio.loop_oscilloscope": {
        "label": "Reasoning Oscilloscope (p_loop)",
        "selector": '[data-target="studio.loop_oscilloscope"]',
        "summary": "Real-time 5.25 KiB overthinking loop detector (`p_loop`, `H_top20`, Wait-Fork Governor) with monitor/nudge modes.",
        "keywords": ("p_loop", "ploop", "loop", "oscilloscope", "overthinking", "think", "h20", "entropy", "governor"),
    },
    "studio.loop_profile": {
        "label": "Per-Language Loop Detector Profile",
        "selector": '[data-target="studio.loop_profile"]',
        "summary": "Hot-swaps the 5.25 KiB loop sensor across Python, JS/TS, Rust, or pooled multi-language profiles in <50 µs.",
        "keywords": ("profile", "language", "detector", "pooled", "python", "rust"),
    },
    "studio.context_mode": {
        "label": "[KV-OS | Legacy] Memory Toggle",
        "selector": '[data-target="studio.context_mode"]',
        "summary": "Flips between composable KV-OS memory (bricks, W0, Semantic Ch3, RAM paging) and honest append-only Legacy history.",
        "keywords": ("kv-os", "kvos", "legacy", "toggle", "mode", "append", "compare", "memory"),
    },
    "studio.chat.coding_agent": {
        "label": "Coding Agent Loop Toggle",
        "selector": '[data-target="studio.chat.coding_agent"]',
        "summary": "Enables autonomous multi-round read/grep/edit/run_command loops with Shadow Ledger and mid-turn Amend-in-Place.",
        "keywords": ("coding", "agent", "amend", "shadow", "ledger", "tools", "autonomous"),
    },
    "studio.chat.input": {
        "label": "Chat Composer & Inline Commands",
        "selector": '[data-target="studio.chat.input"]',
        "summary": "Send prompts to the live GPU model or run inline commands (`@file.py`, `/unmount`, `/kql`, `/lens`).",
        "keywords": ("chat", "prompt", "inference", "ask", "composer", "input", "message"),
    },
    "studio.sync_kv": {
        "label": "Sync KV Bus Button",
        "selector": '[data-target="studio.sync_kv"]',
        "summary": "Extracts any changed bricks and links the active GPU KV bus (zero recompute on untouched bricks).",
        "keywords": ("sync", "mount", "compile", "relink"),
    },
    "studio.rail.files": {
        "label": "Files Explorer Rail",
        "selector": '[data-target="studio.rail.files"]',
        "summary": "Browse workspace files with guardrail badges and 1-click `+` mounting onto the GPU KV bus.",
        "keywords": ("files", "explorer", "tree", "workspace", "project"),
    },
    "studio.rail.lenses": {
        "label": "KV Bus, W0 Memory & T4 Vault Rail",
        "selector": '[data-target="studio.rail.lenses"]',
        "summary": "Inspect active GPU bricks, pinned W0 Working Memory facts, T4 Vault (0 GPU tok), Lenses, and Snapshots.",
        "keywords": ("vault", "t4", "w0", "working memory", "evict", "ram", "offload", "reload", "snapshot", "lens", "lenses"),
    },
    "studio.rail.threads": {
        "label": "Shared-VRAM Threads Rail",
        "selector": '[data-target="studio.rail.threads"]',
        "summary": "Fork independent conversation threads sharing 1× physical VRAM bricks with zero duplicate prefill.",
        "keywords": ("thread", "threads", "fork", "branch", "multi-agent", "shared vram"),
    },
    "studio.rail.guardrails": {
        "label": "Layer-1 Guardrails Rail",
        "selector": '[data-target="studio.rail.guardrails"]',
        "summary": "Kernel-enforced deny/read-only/confirm_write security boundaries and immutable audit log.",
        "keywords": ("guard", "guardrail", "guardrails", "security", "deny", "audit", "permission"),
    },
    "studio.rail.tools": {
        "label": "MCP, WebMCP & Companion KB Rail",
        "selector": '[data-target="studio.rail.tools"]',
        "summary": "Search the zero-VRAM Companion KB (`docs_kb`), pin `canon:docs_md:v1`, and inspect WebMCP/MCP tools.",
        "keywords": ("mcp", "webmcp", "kb", "knowledge base", "docs", "chrome flag", "llms.txt"),
    },
    "studio.a11y_drawer": {
        "label": "Accessibility & Themes Drawer",
        "selector": '[data-target="studio.a11y_drawer"]',
        "summary": "WCAG 2.2 AA/AAA settings: 7 themes (including Archmage Dark & AAA High Contrast), patterns, dyslexia font, scale, motion.",
        "keywords": ("accessibility", "a11y", "theme", "archmage", "contrast", "dark", "dyslexia", "font", "motion", "wcag"),
    },
    "studio.voice.sr_passthrough": {
        "label": "Screen-Reader Pass-Through (Alt+Shift+S)",
        "selector": '[data-target="studio.voice.sr_passthrough"]',
        "summary": "Mutes browser speech synthesis by default so Orca/NVDA/JAWS/VoiceOver never collide with Studio audio.",
        "keywords": ("screen reader", "orca", "nvda", "jaws", "sr pass", "voiceover", "blind"),
    },
    "studio.voice.ptt": {
        "label": "Push-to-Talk Voice Draft (Alt+V)",
        "selector": '[data-target="studio.voice.ptt"]',
        "summary": "Half-duplex local voice drafting into the chat box (mic OFF by default, editable before sending).",
        "keywords": ("voice", "mic", "microphone", "ptt", "dictate", "speech"),
    },
    "studio.backend_status": {
        "label": "Backend Status & Quick-Setup Wizard",
        "selector": '[data-target="studio.backend_status"]',
        "summary": "Shows connected inference engine (Helios / llama.cpp / OpenAI) and opens the Hardware Quick-Setup Wizard.",
        "keywords": ("backend", "helios", "llama", "ollama", "connect", "wizard", "setup", "offline", "gpu"),
    },
    "studio.cmd_palette": {
        "label": "Command Palette (Ctrl+K)",
        "selector": '[data-target="studio.cmd_palette"]',
        "summary": "Keyboard-first launcher for tutorials, skins, themes, KQL presets, snapshots, and files.",
        "keywords": ("command", "palette", "ctrl+k", "shortcut", "kql"),
    },
}

ALLOWED_TABS: set[str] = {"editor", "coding_ab", "preview", "diff_tools", "kv_inspector", "swarm", "arena"}
ALLOWED_RAILS: set[str] = {"files", "lenses", "threads", "guardrails", "tools"}
ALLOWED_THEMES: set[str] = {"sage-light", "evergreen-dark", "midnight", "archmage-dark", "manila", "hc-dark", "hc-light"}


# ---------------------------------------------------------------------------
# 2. Ephemeral Penguin Video Demo Bricks (>= 960 chars each -> Real GPU Bricks!)
# ---------------------------------------------------------------------------

def _pad_to_gpu_brick(body: str, note: str, min_chars: int = 980) -> str:
    """Ensure tutorial bricks clear StudioKernel's >=900-char GPU brick threshold cleanly."""
    if len(body) >= min_chars:
        return body
    lines = [body.rstrip(), "", f"# --- Reference Notes ({note}) ---"]
    idx = 1
    while len("\n".join(lines)) < min_chars:
        lines.append(
            f"# [{note} · section {idx:02d}] Independently compiled behind immutable T0 anchor; "
            "relocatable in VRAM with zero downstream recompute or cross-attention bleed."
        )
        idx += 1
    return "\n".join(lines) + "\n"


_FRONT_RUBRIC = _pad_to_gpu_brick(
    """# FILE: tutorial/front_review_rubric.md (FRONT SLOT — UNTOUCHED ACROSS SWAPS)
## Code Review & Diagnostic Rubric (Immutable Front Rules)
1. Always name the EXACT active game module mounted in Slot #4 (`Mini-Tetris` OR `Mini-Snake`, or write `NOT MOUNTED` if Slot #4 has been evicted to RAM Warm).
2. Identify the SINGLE concrete logic bug in the currently mounted Slot #4 game engine and cite the exact function name (`rotate_clockwise` OR `SnakeEngine.step`).
3. Never mention or reference code from a game that is NOT currently mounted in memory.
4. Keep your final summary crisp: 3 short bullet lines (`ACTIVE_MODULE`, `BUG_FUNCTION`, `FIX_SUMMARY`) plus the matching 3-line pytest regression assertion matching `back_test_harness.py`.
5. Front Rule Canary Code: `RUBRIC_FRONT_V9` (always echo this code verbatim to prove Front KV stayed intact at 0 ms).
""",
    "Front Review Rubric",
)

_SLOT4_TETRIS = _pad_to_gpu_brick(
    '''# FILE: tutorial/slot4_game_engine.py (SLOT #4 — MINI-TETRIS ENGINE v1)
"""Mini-Tetris playable core mounted in Slot #4 (1,984-tok Penguin Video #2 scenario)."""

MODULE_NAME = "Mini-Tetris"
BOARD_WIDTH = 10
BOARD_HEIGHT = 20

SHAPES = {
    "T": [[0, 1, 0], [1, 1, 1]],
    "L": [[1, 0], [1, 0], [1, 1]],
    "I": [[1, 1, 1, 1]],
}


class TetrisPiece:
    def __init__(self, kind: str, x: int = 3, y: int = 0) -> None:
        self.kind = kind
        self.matrix = [list(row) for row in SHAPES[kind]]
        self.x = x
        self.y = y

    def rotate_clockwise(self) -> list[list[int]]:
        """Rotate piece 90 degrees clockwise.

        BUG: This reverses rows AFTER transposing (counter-clockwise!) instead of
        reversing rows BEFORE zip(*matrix), so L/T pieces spin the wrong way!
        """
        transposed = [list(col) for col in zip(*self.matrix)]
        self.matrix = list(reversed(transposed))  # BUG: counter-clockwise rotation!
        return self.matrix

    def drop_row(self) -> int:
        self.y = min(BOARD_HEIGHT - 1, self.y + 1)
        return self.y
''',
    "Slot 4 Mini-Tetris",
)

_SLOT4_SNAKE = _pad_to_gpu_brick(
    '''# FILE: tutorial/slot4_game_engine.py (SLOT #4 — LONGER MINI-SNAKE ENGINE v2)
"""Mini-Snake playable core swapped into Slot #4 (longer replacement file, zero Tetris!)."""

MODULE_NAME = "Mini-Snake"
GRID_WIDTH = 16
GRID_HEIGHT = 16


class SnakeEngine:
    def __init__(self) -> None:
        # Head is index 0, tail tip is index -1
        self.segments: list[tuple[int, int]] = [(5, 5), (4, 5), (3, 5), (2, 5)]
        self.direction: tuple[int, int] = (1, 0)
        self.food: tuple[int, int] = (10, 5)
        self.alive: bool = True
        self.score: int = 0

    def step(self) -> bool:
        """Advance snake by 1 cell.

        BUG: Checks `new_head in self.segments` BEFORE popping the tail tip when not
        eating food! Moving into the cell the tail is vacating on the same tick causes
        a false self-collision death on tight loops.
        """
        hx, hy = self.segments[0]
        dx, dy = self.direction
        new_head = (hx + dx, hy + dy)
        if not (0 <= new_head[0] < GRID_WIDTH and 0 <= new_head[1] < GRID_HEIGHT):
            self.alive = False
            return False
        if new_head in self.segments:  # BUG: tail tip hasn't vacated yet!
            self.alive = False
            return False
        self.segments.insert(0, new_head)
        if new_head == self.food:
            self.score += 10
        else:
            self.segments.pop()
        return True
''',
    "Slot 4 Mini-Snake",
    min_chars=1260,  # Intentionally longer than Mini-Tetris to show variable-length shift!
)

_BACK_HARNESS = _pad_to_gpu_brick(
    """# FILE: tutorial/back_test_harness.py (BACK SLOT — SHIFTED IN PLACE, 0 ms RE-PREFILL!)
\"\"\"Back test harness verifying Slot #4 game behavior without re-prefilling across swaps.\"\"\"

HARNESS_BACK_CANARY = "HARNESS_BACK_V7"


def assert_regression_passes(engine_obj) -> dict:
    # Back harness expects the model to propose a minimal regression check for whichever
    # engine is currently mounted in Slot #4 (and echo HARNESS_BACK_V7 verbatim).
    return {
        "canary": HARNESS_BACK_CANARY,
        "engine_type": type(engine_obj).__name__,
    }
""",
    "Back Test Harness",
)

_POLICY_FRONT = _pad_to_gpu_brick(
    """# FILE: tutorial/policy_shipping_returns.md (FRONT SLOT — UNTOUCHED)
## Storefront Shipping & Returns Policy
- **Free Shipping Threshold:** `$50` USD on all domestic orders (`SHIPPING_FREE_AT = $50`).
- **Standard Return Window:** `30 days` from delivery with original receipt (`RETURN_DAYS = 30`).
- **Front Policy Canary:** `POLICY_FRONT_OK`.
""",
    "Store Policy Front",
)

_POLICY_PROMO_V1 = _pad_to_gpu_brick(
    """# FILE: tutorial/slot4_promo_policy.md (SLOT #4 — ACTIVE PROMO v1)
## Active Promotional Campaign (Version 1)
- **Active Promo Code:** `SPRING20`
- **Discount Rate:** `20% off` site-wide orders over `$25`
- **Status:** LIVE (`SPRING20` = 20% off)
""",
    "Promo Policy v1 SPRING20",
)

_POLICY_PROMO_V2 = _pad_to_gpu_brick(
    """# FILE: tutorial/slot4_promo_policy.md (SLOT #4 — HOT-PATCHED PROMO v2)
## Active Promotional Campaign (Version 2 — Hot-Patched In Place)
- **Active Promo Code:** `FLASH50`
- **Discount Rate:** `50% off` site-wide flash sale (replaces all prior codes; `SPRING20` is retired and gone!)
- **Status:** LIVE (`FLASH50` = 50% off)
""",
    "Promo Policy v2 FLASH50",
    min_chars=1060,
)

_POLICY_BACK = _pad_to_gpu_brick(
    """# FILE: tutorial/policy_wholesale_faq.md (BACK SLOT — SHIFTED IN PLACE)
## Wholesale Volume Discount Tiers
- **Tier 1 (10–49 units):** `35%` off MSRP
- **Tier 2 (50–199 units):** `42%` off MSRP
- **Tier 3 (200+ units):** `48%` off MSRP
- **Back Policy Canary:** `WHOLESALE_BACK_OK`.
""",
    "Store Policy Back",
)

_PAGING_ISSUE1 = _pad_to_gpu_brick(
    '''# FILE: tutorial/sympy_polys_rings.py (ISSUE #1 MODULE — POLYS)
"""SymPy Issue #1 (sympy-24539): PolyElement.as_expr(*symbols) discards valid symbols."""

MODULE_TAG = "sympy/polys/rings.py"


def as_expr_buggy(ring_gens: tuple[str, ...], *symbols: str) -> tuple[str, ...]:
    # BUG: When len(symbols) != len(ring_gens), old code silently ignored user symbols
    # instead of raising ValueError or mapping cleanly.
    if not symbols:
        return ring_gens
    return ring_gens  # BUG: ignores passed symbols!
''',
    "SymPy Issue 1 Polys",
)

_PAGING_ISSUE2 = _pad_to_gpu_brick(
    '''# FILE: tutorial/sympy_units_system.py (ISSUE #2 MODULE — PHYSICS/UNITS)
"""SymPy Issue #2 (sympy-24213): collect_factor_and_dimension() fails on equivalent dims."""

MODULE_TAG = "sympy/physics/units/unitsystem.py"


def collect_factor_and_dimension(expr_dims: list[tuple[float, str]]) -> tuple[float, str]:
    # BUG: Checks raw string equality on unit names ("m" vs "cm") instead of converting
    # equivalent dimensions using scale factors before summing!
    total = 0.0
    base_unit = expr_dims[0][1]
    for factor, unit in expr_dims:
        if unit != base_unit:
            raise ValueError(f"Dimension mismatch: {unit} != {base_unit}")  # BUG on cm + m!
        total += factor
    return total, base_unit
''',
    "SymPy Issue 2 Units",
)

_SIGKV_AUTH_V1 = _pad_to_gpu_brick(
    '''# FILE: tutorial/core_auth.py (SLOT #4 — AUTH CONTRACT v1)
"""Authentication service v1 (before Agent B commits hot-swap v2)."""

AUTH_REV = 1


def verify_session(token: str) -> bool:
    return bool(token and token.startswith("tok_v1_"))
''',
    "SIGKV Auth v1",
)

_SIGKV_AUTH_V2 = _pad_to_gpu_brick(
    '''# FILE: tutorial/core_auth.py (SLOT #4 — LIVE HOT-SWAPPED AUTH CONTRACT v2)
"""Authentication service v2 (hot-swapped mid-decode by Agent B with A3_new_notice_sig)."""

AUTH_REV = 2


async def verify_session(token: str, tenant_id: str, *, strict: bool = True) -> dict:
    if not token or not tenant_id:
        raise ValueError("token and tenant_id are required in v2")
    return {"ok": True, "tenant_id": tenant_id, "strict": strict, "rev": AUTH_REV}
''',
    "SIGKV Auth v2",
    min_chars=1040,
)

_SIGKV_CALLER = _pad_to_gpu_brick(
    '''# FILE: tutorial/billing_caller.py (DOWNSTREAM CALLER — UNTOUCHED 0 ms)
"""Billing endpoint calling core_auth.verify_session."""

CALLER_CANARY = "BILLING_CALLER_OK"


def handle_invoice_request(token: str, tenant_id: str) -> str:
    return f"Needs updated verify_session call for tenant={tenant_id}"
''',
    "SIGKV Billing Caller",
)


def _make_ephemeral_brick(
    bid: str,
    title: str,
    rel_file: str,
    content: str,
    *,
    tier: str = "T1",
) -> dict[str, Any]:
    tok = max(64, (len(content) + 3) // 4)
    return {
        "id": bid,
        "title": title,
        "file": rel_file,
        "tier": tier,
        "content": content,
        "tokens": tok,
        "pages": max(1, (tok + 63) // 64),
        "residency": "TEXT_ONLY",
        "force_gpu": True,
        "tutorial_ephemeral": True,
    }


def _upsert_ephemeral_bricks(
    kernel: Any,
    bricks: Sequence[dict[str, Any]],
    *,
    replace_other_ephemeral: bool = True,
) -> dict[str, Any]:
    """Mount or hot-swap ephemeral tutorial bricks into `kernel.active_bricks` without writing disk."""
    incoming_ids = {b["id"] for b in bricks}
    with kernel._lock:
        if replace_other_ephemeral:
            kept = [
                b for b in kernel.active_bricks
                if not b.get("tutorial_ephemeral") or b["id"] in incoming_ids
            ]
        else:
            kept = list(kernel.active_bricks)
        # Preserve non-ephemeral bricks (like T0), then upsert incoming in exact order
        by_id = {b["id"]: b for b in kept}
        non_incoming = [b for b in kept if b["id"] not in incoming_ids]
        final_list = list(non_incoming)
        for nb in bricks:
            prev = by_id.get(nb["id"])
            if prev is not None and prev.get("content") != nb["content"]:
                kernel._pending_patch_ids.add(nb["id"])
            final_list.append(dict(nb))
            kernel.vault_bricks.pop(nb["id"], None)
        kernel.active_bricks = final_list
        kernel.bus_revision += 1
    try:
        sync_res = kernel.sync_kv() or {}
    except Exception as exc:
        sync_res = {"compose_ms": 0.0, "total_tokens": sum(int(b.get("tokens") or 0) for b in kernel.active_bricks), "sync_warning": str(exc)}
    kernel.emit("kv_mount", {"reason": "tutorial_stage", "ids": [b["id"] for b in bricks]})
    return sync_res


def _clear_ephemeral_bricks(kernel: Any) -> dict[str, Any]:
    removed: list[str] = []
    with kernel._lock:
        kept = []
        for b in kernel.active_bricks:
            if b.get("tutorial_ephemeral"):
                removed.append(str(b["id"]))
            else:
                kept.append(b)
        kernel.active_bricks = kept
        for vid in [k for k, v in kernel.vault_bricks.items() if v.get("tutorial_ephemeral")]:
            kernel.vault_bricks.pop(vid, None)
            if vid not in removed:
                removed.append(str(vid))
        kernel.bus_revision += 1
    try:
        sync_res = kernel.sync_kv() or {}
    except Exception as exc:
        sync_res = {"compose_ms": 0.0, "sync_warning": str(exc)}
    kernel.emit("kv_evict", {"reason": "tutorial_clear", "ids": removed})
    return {"ok": True, "removed": removed, "sync": sync_res}


_TUTORIAL_SCENE_ALIASES: dict[str, str] = {
    "restore": "clear",
    "tetris_snake": "tetris_setup",
    "policy_surgery": "policy_setup",
    "blast_radius": "paging_issue1",
    "sigkv_ploop": "sigkv_v1",
}


def stage_tutorial_scene(kernel: Any, scene: str, *, actor: str = "human") -> dict[str, Any]:
    """Stage an interactive Penguin-video tutorial scene (0 disk mutations, real GPU KV sync)."""
    if actor != "human":
        raise PermissionError("Interactive tutorial staging requires human principal")
    raw_sc = str(scene or "").strip().lower()
    sc = _TUTORIAL_SCENE_ALIASES.get(raw_sc, raw_sc)

    if sc == "clear":
        return _clear_ephemeral_bricks(kernel)

    if sc == "a11y_voice_kb":
        return {
            "ok": True,
            "scene": sc,
            "headline": "Voice, Accessibility, WebMCP & Companion KB tutorial staged (0 files written to disk).",
            "glow_targets": ["studio.voice_btn", "studio.settings_btn", "studio.more_nav", "studio.ephemeral_btn"],
            "compose_ms": 0.0,
            "total_tokens": 0,
        }

    if sc == "tetris_setup":
        sync = _upsert_ephemeral_bricks(
            kernel,
            [
                _make_ephemeral_brick("tut:front_rubric", "Front Rubric", "tutorial/front_review_rubric.md", _FRONT_RUBRIC, tier="T1"),
                _make_ephemeral_brick("tut:slot4_game", "Slot #4 · Mini-Tetris", "tutorial/slot4_game_engine.py", _SLOT4_TETRIS, tier="T2"),
                _make_ephemeral_brick("tut:back_harness", "Back Test Harness", "tutorial/back_test_harness.py", _BACK_HARNESS, tier="T1"),
            ],
        )
        return {
            "ok": True,
            "scene": sc,
            "headline": "Mounted Front Rubric + Slot #4 Mini-Tetris + Back Test Harness on the live KV bus (0 files written to disk).",
            "suggested_prompt": (
                "Inspect the mounted tutorial files. Report ACTIVE_MODULE, BUG_FUNCTION, FIX_SUMMARY, "
                "echo the Front and Back canary codes verbatim, and write a 3-line pytest assertion for the bug."
            ),
            "glow_targets": ["studio.context_ribbon", "studio.rail.lenses", "studio.sync_kv"],
            "compose_ms": sync.get("compose_ms", 0.0),
            "total_tokens": sync.get("total_tokens", 0),
        }

    if sc == "tetris_to_snake_swap":
        sync = _upsert_ephemeral_bricks(
            kernel,
            [
                _make_ephemeral_brick("tut:slot4_game", "Slot #4 · Mini-Snake (Swapped!)", "tutorial/slot4_game_engine.py", _SLOT4_SNAKE, tier="T2"),
            ],
            replace_other_ephemeral=False,
        )
        return {
            "ok": True,
            "scene": sc,
            "headline": "Hot-swapped ONLY Slot #4: Mini-Tetris -> longer Mini-Snake! Front Rubric & Back Harness stayed 0 ms cached.",
            "suggested_prompt": (
                "Inspect the mounted tutorial files. Report ACTIVE_MODULE, BUG_FUNCTION, FIX_SUMMARY, "
                "echo the Front and Back canary codes verbatim, and write a 3-line pytest assertion for the bug."
            ),
            "glow_targets": ["studio.context_ribbon", "studio.perf_meter"],
            "compose_ms": sync.get("compose_ms", 0.0),
            "total_tokens": sync.get("total_tokens", 0),
        }

    if sc == "snake_evict_ram":
        ev_res = kernel.evict_brick("tut:slot4_game", to_vault=True)
        return {
            "ok": True,
            "scene": sc,
            "headline": "Evicted Slot #4 (Mini-Snake) -> T4 Vault / Host RAM (0 GPU attention tokens). Front & Back stay intact!",
            "suggested_prompt": (
                "Inspect the mounted tutorial files right now. What is ACTIVE_MODULE in Slot #4 (write NOT MOUNTED if absent), "
                "and echo the Front and Back canary codes verbatim?"
            ),
            "glow_targets": ["studio.context_ribbon", "studio.rail.lenses"],
            "evict": ev_res,
        }

    if sc == "snake_reload_ram":
        with kernel._lock:
            vb = kernel.vault_bricks.pop("tut:slot4_game", None)
            if vb is not None:
                vb["residency"] = "VRAM_ACTIVE"
                vb["last_mount_source"] = "ram_reload"
                kernel.active_bricks.insert(max(0, len(kernel.active_bricks) - 1), vb)
                kernel.bus_revision += 1
        sync = kernel.sync_kv()
        kernel.emit("kv_mount", {"reason": "tutorial_reload", "ids": ["tut:slot4_game"]})
        return {
            "ok": True,
            "scene": sc,
            "headline": "Reloaded Slot #4 (Mini-Snake) straight back from T4 Vault with 0 re-prefill!",
            "glow_targets": ["studio.context_ribbon", "studio.perf_meter"],
            "compose_ms": sync.get("compose_ms", 0.0),
            "total_tokens": sync.get("total_tokens", 0),
        }

    if sc == "policy_setup":
        sync = _upsert_ephemeral_bricks(
            kernel,
            [
                _make_ephemeral_brick("tut:pol_front", "Shipping & Returns", "tutorial/policy_shipping_returns.md", _POLICY_FRONT, tier="T1"),
                _make_ephemeral_brick("tut:pol_promo", "Slot #4 · SPRING20", "tutorial/slot4_promo_policy.md", _POLICY_PROMO_V1, tier="T2"),
                _make_ephemeral_brick("tut:pol_back", "Wholesale Tiers", "tutorial/policy_wholesale_faq.md", _POLICY_BACK, tier="T1"),
            ],
        )
        return {
            "ok": True,
            "scene": sc,
            "headline": "Mounted Store Policy stack: $50 Shipping (Front) + SPRING20 20% off (Slot #4) + Wholesale Tiers (Back).",
            "suggested_prompt": (
                "In 3 short bullet lines, list the exact mounted values for: "
                "1) Free Shipping & Return Window, 2) Active Promo Code & Discount (or NOT MOUNTED if absent), 3) Wholesale Discount Tiers."
            ),
            "glow_targets": ["studio.context_ribbon", "studio.chat.input"],
            "compose_ms": sync.get("compose_ms", 0.0),
            "total_tokens": sync.get("total_tokens", 0),
        }

    if sc == "policy_swap_flash50":
        sync = _upsert_ephemeral_bricks(
            kernel,
            [
                _make_ephemeral_brick("tut:pol_promo", "Slot #4 · FLASH50 (Patched!)", "tutorial/slot4_promo_policy.md", _POLICY_PROMO_V2, tier="T2"),
            ],
            replace_other_ephemeral=False,
        )
        return {
            "ok": True,
            "scene": sc,
            "headline": "Hot-patched ONLY Slot #4: SPRING20 (20%) -> FLASH50 (50%)! Shipping & Wholesale stayed 0 ms cached.",
            "suggested_prompt": (
                "In 3 short bullet lines, list the exact mounted values for: "
                "1) Free Shipping & Return Window, 2) Active Promo Code & Discount (or NOT MOUNTED if absent), 3) Wholesale Discount Tiers."
            ),
            "glow_targets": ["studio.context_ribbon", "studio.perf_meter"],
            "compose_ms": sync.get("compose_ms", 0.0),
            "total_tokens": sync.get("total_tokens", 0),
        }

    if sc == "policy_evict":
        ev_res = kernel.evict_brick("tut:pol_promo", to_vault=True)
        return {
            "ok": True,
            "scene": sc,
            "headline": "Evicted Slot #4 Promo brick -> T4 Vault (0 GPU tok). Re-ask the same question to see NOT MOUNTED!",
            "suggested_prompt": (
                "In 3 short bullet lines, list the exact mounted values for: "
                "1) Free Shipping & Return Window, 2) Active Promo Code & Discount (or NOT MOUNTED if absent), 3) Wholesale Discount Tiers."
            ),
            "glow_targets": ["studio.context_ribbon", "studio.rail.lenses"],
            "evict": ev_res,
        }

    if sc == "paging_issue1":
        sync = _upsert_ephemeral_bricks(
            kernel,
            [_make_ephemeral_brick("tut:issue1_polys", "Issue #1 · sympy/polys", "tutorial/sympy_polys_rings.py", _PAGING_ISSUE1, tier="T2")],
        )
        return {
            "ok": True,
            "scene": sc,
            "headline": "Mounted SymPy Issue #1 (sympy/polys/rings.py) for virtual-memory paging demo.",
            "suggested_prompt": "Diagnose the bug in tutorial/sympy_polys_rings.py (`as_expr_buggy`) in 2 sentences.",
            "glow_targets": ["studio.context_ribbon", "studio.rail.lenses"],
            "compose_ms": sync.get("compose_ms", 0.0),
            "total_tokens": sync.get("total_tokens", 0),
        }

    if sc == "paging_issue2_offload":
        kernel.evict_brick("tut:issue1_polys", to_vault=True)
        kernel.working_memory.apply_ops([
            {
                "op": "add",
                "section": "verified_facts",
                "id": "tut_issue1_done",
                "text": "Issue #1 (sympy/polys/rings.py): fixed as_expr_buggy ignoring user symbols; module parked verbatim in T4 Vault.",
            }
        ])
        sync = _upsert_ephemeral_bricks(
            kernel,
            [_make_ephemeral_brick("tut:issue2_units", "Issue #2 · physics/units", "tutorial/sympy_units_system.py", _PAGING_ISSUE2, tier="T2")],
            replace_other_ephemeral=False,
        )
        return {
            "ok": True,
            "scene": sc,
            "headline": "Parked Issue #1 in T4 Vault (0 GPU tok), pinned verified fact to W0 Working Memory, and mounted Issue #2!",
            "suggested_prompt": "Confirm the verified W0 fact from Issue #1 and diagnose the bug in tutorial/sympy_units_system.py in 2 sentences.",
            "glow_targets": ["studio.context_ribbon", "studio.rail.lenses"],
            "compose_ms": sync.get("compose_ms", 0.0),
            "total_tokens": sync.get("total_tokens", 0),
        }

    if sc == "sigkv_v1":
        sync = _upsert_ephemeral_bricks(
            kernel,
            [
                _make_ephemeral_brick("tut:sigkv_auth", "Slot #4 · core_auth.py v1", "tutorial/core_auth.py", _SIGKV_AUTH_V1, tier="T2"),
                _make_ephemeral_brick("tut:sigkv_caller", "billing_caller.py", "tutorial/billing_caller.py", _SIGKV_CALLER, tier="T1"),
            ],
        )
        return {
            "ok": True,
            "scene": sc,
            "headline": "Mounted core_auth.py v1 (verify_session(token)) + billing_caller.py.",
            "suggested_prompt": "Show the exact function signature of verify_session in tutorial/core_auth.py.",
            "glow_targets": ["studio.sigkv_pill", "studio.context_ribbon"],
            "compose_ms": sync.get("compose_ms", 0.0),
            "total_tokens": sync.get("total_tokens", 0),
        }

    if sc == "sigkv_v2_a3_notice":
        sync = _upsert_ephemeral_bricks(
            kernel,
            [_make_ephemeral_brick("tut:sigkv_auth", "Slot #4 · core_auth.py v2 (SIGKV)", "tutorial/core_auth.py", _SIGKV_AUTH_V2, tier="T2")],
            replace_other_ephemeral=False,
        )
        ast_sig = extract_changed_ast_signature(_SIGKV_AUTH_V2, ["verify_session"]) or "async def verify_session(token, tenant_id, *, strict=True)"
        regime = route_hotswap_regime(read_flag=True, gen_tokens=2200, context_tokens=49152, thinking_open=True)
        notice = format_declarative_tool_notice(
            path="tutorial/core_auth.py",
            rev=2,
            committer="agent_fixer",
            new_signature=ast_sig,
            preserved_work_note="Your orthogonal billing work stands. Call the v2 signature directly.",
        )
        kernel.working_memory.apply_ops([
            {
                "op": "add",
                "section": "verified_facts",
                "id": "tut_sigkv_a3",
                "text": f"SIGKV {regime['regime']}: {ast_sig}",
            }
        ])
        return {
            "ok": True,
            "scene": sc,
            "headline": f"Live hot-swapped core_auth.py -> v2 via {regime['regime']} ({ast_sig})!",
            "regime": regime,
            "ast_signature": ast_sig,
            "a3_notice": notice,
            "suggested_prompt": (
                "core_auth.py was hot-swapped to v2. Write the exact updated call to verify_session "
                "for billing_caller.py using the new signature from memory (do not use v1)."
            ),
            "glow_targets": ["studio.sigkv_pill", "studio.context_ribbon", "studio.rail.lenses"],
            "compose_ms": sync.get("compose_ms", 0.0),
            "total_tokens": sync.get("total_tokens", 0),
        }

    raise ValueError(f"Unknown tutorial scene: {scene!r}")


# ---------------------------------------------------------------------------
# 3. Built-In Browser-Agnostic Helper Agent (Works WITH or WITHOUT WebMCP!)
# ---------------------------------------------------------------------------

def _sanitize_ui_actions(raw_actions: Any) -> list[dict[str, Any]]:
    """Strict allowlist sanitizer for Helper Agent UI actions (zero disk/shell side effects)."""
    if not isinstance(raw_actions, list):
        return []
    clean: list[dict[str, Any]] = []
    for item in raw_actions[:8]:
        if not isinstance(item, Mapping):
            continue
        act_type = str(item.get("type") or "").strip().lower()
        if act_type == "glow":
            targets = [str(t) for t in (item.get("targets") or []) if str(t) in STUDIO_UI_TARGETS]
            if not targets and item.get("target") in STUDIO_UI_TARGETS:
                targets = [str(item["target"])]
            if targets:
                clean.append({
                    "type": "glow",
                    "targets": targets[:4],
                    "note": str(item.get("note") or "")[:140],
                })
        elif act_type == "open_tab":
            tab = str(item.get("tab") or "").strip()
            if tab in ALLOWED_TABS:
                clean.append({"type": "open_tab", "tab": tab})
        elif act_type == "open_left_rail":
            rail = str(item.get("rail") or "").strip()
            if rail in ALLOWED_RAILS:
                clean.append({"type": "open_left_rail", "rail": rail})
        elif act_type in ("open_a11y_drawer", "open_setup_wizard", "open_perf_popover", "open_loop_popover", "open_tutorial_hub"):
            clean.append({"type": act_type})
        elif act_type == "set_theme":
            theme = str(item.get("theme") or "").strip()
            if theme in ALLOWED_THEMES:
                clean.append({"type": "set_theme", "theme": theme})
        elif act_type == "set_context_mode":
            mode = str(item.get("mode") or "").strip().lower()
            if mode in ("kv_os", "legacy"):
                clean.append({"type": "set_context_mode", "mode": mode})
        elif act_type == "stage_scene":
            sc = str(item.get("scene") or "").strip().lower()
            if sc in (
                "tetris_setup", "tetris_to_snake_swap", "snake_evict_ram", "snake_reload_ram",
                "policy_setup", "policy_swap_flash50", "policy_evict",
                "paging_issue1", "paging_issue2_offload", "sigkv_v1", "sigkv_v2_a3_notice", "clear",
            ):
                clean.append({"type": "stage_scene", "scene": sc})
        elif act_type == "send_chat_prompt":
            pr = str(item.get("prompt") or "").strip()
            if pr:
                clean.append({"type": "send_chat_prompt", "prompt": pr[:600]})
        elif act_type == "start_tutorial":
            tid = str(item.get("tutorial_id") or "").strip()
            if tid:
                clean.append({"type": "start_tutorial", "tutorial_id": tid})
    return clean


def _deterministic_helper_plan(
    question: str,
    kb_hits: Sequence[Mapping[str, Any]],
    *,
    active_bricks_count: int = 0,
    backend_live: bool = False,
    model_id: str = "",
) -> tuple[str, list[dict[str, Any]]]:
    """Fast, zero-VRAM deterministic UI Helper & KB answerer (always works even offline!)."""
    q = str(question or "").strip()
    low = q.lower()
    actions: list[dict[str, Any]] = []
    matched_targets: list[str] = []

    # Score semantic UI targets against the user's question
    scored: list[tuple[int, str]] = []
    for tid, meta in STUDIO_UI_TARGETS.items():
        score = 0
        for kw in meta["keywords"]:
            if kw in low:
                score += 2 if len(kw) >= 4 else 1
        if score > 0:
            scored.append((score, tid))
    scored.sort(key=lambda x: (-x[0], x[1]))
    matched_targets = [tid for _, tid in scored[:3]]

    # Special interactive demo / navigation triggers
    if "tetris" in low and "snake" in low:
        actions.append({"type": "stage_scene", "scene": "tetris_setup"})
        actions.append({"type": "glow", "targets": ["studio.context_ribbon", "studio.chat.input", "studio.perf_meter"], "note": "Mini-Tetris staged — ready for live inference!"})
        reply = (
            "Staged the **Penguin Video #2** stack (`Front Rubric` + `Slot #4 Mini-Tetris` + `Back Harness`) on your live KV bus with **0 files written to disk**! "
            "I lit up the **Slot Ribbon**, **Chat Composer**, and **Telemetry Pill** — hit **Run Live Inference** or start Tutorial #1 to catch the Tetris bug, swap in longer **Mini-Snake** in place, and watch Front & Back stay cached at `0 ms`."
        )
        return reply, actions

    if "coding a/b" in low or "coding ab" in low or ("compare" in low and ("legacy" in low or "pi" in low)):
        actions.append({"type": "open_tab", "tab": "coding_ab"})
        actions.append({"type": "glow", "targets": ["studio.context_mode", "studio.chat.coding_agent"], "note": "Switch [KV-OS | Legacy] or compare live in ⚔ Coding A/B"})
        reply = (
            "Opened the **⚔ Coding A/B** workbench tab and lit up the **`[KV-OS | Legacy]`** toggle and **Coding Agent** switch! "
            "You can point KV-OS (Left) and real `pi --mode rpc` or Legacy Linear (Right) at two separate project directories (or clone Dir A → sandbox Dir B in 1 click) on the same model and hard `64k` output floor."
        )
        return reply, actions

    if "swarm" in low or "blast radius" in low or "8 agent" in low or "eight agent" in low:
        actions.append({"type": "open_tab", "tab": "swarm"})
        actions.append({"type": "glow", "targets": ["studio.context_ribbon", "studio.rail.threads", "studio.perf_meter"], "note": "Shared-VRAM Swarm & Blast Radius"})
        reply = (
            "Opened the **Swarm Gantt** tab and highlighted the **Slot Ribbon**, **Shared-VRAM Threads (`⑂ Fork`)**, and **Telemetry Pill**! "
            "In our Penguin Flagship demo, 8 parallel agents share `1×` VRAM bricks in arbitrary orders (`[A, C, F]` vs `[F, A, B]`); editing 1 shared file recomputes only `16.4k` tokens instead of `426.5k` (`26.0×` less recompute)."
        )
        return reply, actions

    if "archmage" in low:
        actions.append({"type": "set_theme", "theme": "archmage-dark"})
        actions.append({"type": "glow", "targets": ["studio.a11y_drawer"], "note": "Archmage Dark active!"})
        reply = "Switched Studio to **Archmage Dark** (icy moonlit cyan for `0 ms` cached bricks + warm lantern amber for live hot-patched Slot #4)! Open the glowing **♿** drawer anytime to switch among all 7 WCAG 2.2 AA/AAA themes."
        return reply, actions

    if "high contrast" in low or "accessibility" in low or "a11y" in low or "wcag" in low or "dyslex" in low:
        actions.append({"type": "open_a11y_drawer"})
        actions.append({"type": "glow", "targets": ["studio.a11y_drawer", "studio.voice.sr_passthrough"], "note": "WCAG 2.2 AA/AAA controls"})
        reply = (
            "Opened the **♿ Accessibility Settings** drawer and highlighted **SR Pass (`Alt+Shift+S`)**! "
            "Studio ships 7 WCAG 2.2 AA/AAA themes (including High Contrast Dark/Light), color-blind patterns, dyslexia font, large hit targets, text scaling up to 150%, reduced motion, and Screen-Reader Pass-Through ON by default."
        )
        return reply, actions

    if any(k in low for k in ("p_loop", "ploop", "oscilloscope", "overthink", "loop detector")):
        actions.append({"type": "open_loop_popover"})
        actions.append({"type": "glow", "targets": ["studio.loop_oscilloscope", "studio.loop_profile", "studio.dpo_slider"], "note": "Overthinking controls"})
        reply = (
            "Opened the **Reasoning Oscilloscope (`p_loop`)** and lit up the **Per-Language Profile** (`5.25 KiB`, `<50 µs` swap) and **DPO Query Adapter slider** (`0` brick invalidation)! "
            "Together they detect and break reasoning loops cleanly while honoring the hard `65,536` (`64k`) output floor."
        )
        return reply, actions

    if any(k in low for k in ("waterfall", "ssd", "perf", "telemetry", "ttft", "kvb3")):
        actions.append({"type": "open_perf_popover"})
        actions.append({"type": "glow", "targets": ["studio.perf_meter", "studio.context_ribbon"], "note": "Live Telemetry & KVB3 SSD Waterfall"})
        reply = (
            "Opened the **Topbar Live Telemetry** popover! It tracks real-time KVDeck link latency, indexing throughput, decode tok/s, and the **KVB3 `O_DIRECT` SSD waterfall** — cold bricks stream as fast as your SSD can rip (`0.25 s` on 1× Gen5 NVMe, `0.14 s` on 2× RAID-0)."
        )
        return reply, actions

    if any(k in low for k in ("sigkv", "mid-decode", "3-regime", "hotswap", "hot-swap", "a3_new_notice")):
        actions.append({"type": "open_tab", "tab": "kv_inspector"})
        actions.append({"type": "glow", "targets": ["studio.sigkv_pill", "studio.context_ribbon", "studio.rail.lenses"], "note": "Live SIGKV Console & W0"})
        reply = (
            "Opened **KV Inspector** and highlighted the **`● active` SIGKV Pill**, **Slot Ribbon**, and **W0 / KV Bus Rail**! "
            "KV-OS v3 routes live mid-decode updates via the locked 3-Regime Matrix: unread/cosmetic → `SILENT_SWAP`, shallow read (`<1500t, <64k`) → `CANCEL_RESTART`, deep read → declarative `A3_new_notice_sig` (exact AST signature, zero `<kv_update>` GDN ghosting), and final answer → `DEFER_STERILE_COCKPIT`."
        )
        return reply, actions

    if any(k in low for k in ("vault", "evict", "ram warm", "w0", "working memory", "snapshot")):
        actions.append({"type": "open_left_rail", "rail": "lenses"})
        actions.append({"type": "glow", "targets": ["studio.rail.lenses", "studio.context_ribbon"], "note": "Active Bus, W0 Working Memory & T4 Vault"})
        reply = (
            "Opened the **KV Bus** rail and highlighted it alongside the **Slot Ribbon**! "
            "Here you can inspect active GPU bricks, pin verified facts in **W0 Working Memory**, evict unused bricks to **T4 Vault (`0` GPU attention tokens)** for instant `0`-prefill reload, and save/restore named bus snapshots."
        )
        return reply, actions

    if any(k in low for k in ("webmcp", "mcp", "knowledge base", "kb", "canon:docs")):
        actions.append({"type": "open_left_rail", "rail": "tools"})
        actions.append({"type": "glow", "targets": ["studio.rail.tools"], "note": "Companion KB & MCP/WebMCP"})
        reply = (
            "Opened the **MCP & Companion KB** rail! Even when a browser doesn't support native Chrome WebMCP (`navigator.modelContext`), "
            "this Helper Agent + Studio's local HTTP/SSE bridge gives you full UI highlighting, tab control, and zero-VRAM Companion KB (`canon:docs_md:v1`) search right inside the page."
        )
        return reply, actions

    if matched_targets:
        actions.append({"type": "glow", "targets": matched_targets, "note": "Highlighted matching Studio controls"})
        parts = [f"- **{STUDIO_UI_TARGETS[t]['label']}**: {STUDIO_UI_TARGETS[t]['summary']}" for t in matched_targets]
        kb_note = ""
        if kb_hits:
            top = kb_hits[0]
            kb_note = f"\n\nFrom Companion KB (*{top.get('heading', '')}*): {str(top.get('snippet', ''))[:260].strip()}"
        reply = "I highlighted the matching controls on your screen:\n" + "\n".join(parts) + kb_note
        return reply, actions

    # General overview + glow the 3 signature KVDeck widgets!
    actions.append({
        "type": "glow",
        "targets": ["studio.context_ribbon", "studio.perf_meter", "studio.context_mode"],
        "note": "Core KVDeck Studio Controls",
    })
    backend_str = f"connected live (`{model_id}`)" if backend_live else "currently offline (click the backend pill for Quick-Setup)"
    kb_excerpt = ""
    if kb_hits:
        top = kb_hits[0]
        kb_excerpt = f"\n\n**Companion KB ({top.get('heading', 'Help')}):** {str(top.get('snippet', ''))[:280].strip()}"
    reply = (
        f"I lit up the 3 core Studio controls (**Slot Ribbon**, **Live Telemetry**, and **`[KV-OS | Legacy]` Toggle**). "
        f"You currently have `{active_bricks_count}` brick(s) active and your backend is {backend_str}. "
        f"Ask me to explain any widget, make something glow (e.g. *'show me p_loop'*), open a tab (*'open Coding A/B'*), "
        f"or stage the **Mini-Tetris → Mini-Snake** Penguin demo!"
        + kb_excerpt
    )
    return reply, actions


def _extract_json_block(text: str) -> Optional[dict[str, Any]]:
    raw = str(text or "").strip()
    m = re.search(r"```json\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    cand = m.group(1) if m else None
    if not cand:
        i0 = raw.find("{")
        i1 = raw.rfind("}")
        if i0 != -1 and i1 > i0:
            cand = raw[i0 : i1 + 1]
    if not cand:
        return None
    try:
        obj = json.loads(cand)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def run_tutorial_helper(
    kernel: Any,
    question: str,
    *,
    tutorial_context: Optional[Mapping[str, Any]] = None,
    use_llm: bool = True,
    actor: str = "human",
) -> dict[str, Any]:
    """Answer a user question inside the Studio Tutorial Helper and return safe executable UI actions.

    Works in EVERY browser with zero WebMCP dependency:
      - Always runs zero-VRAM Companion KB FTS5 search + deterministic UI target grounding.
      - When `use_llm=True` and the active Studio adapter is live, queries the hot LLM
        (enforcing `max_tokens >= 65536` on thinking models!) to generate a tailored explanation
        plus structured UI actions (`glow`, `open_tab`, `open_left_rail`, `stage_scene`, etc.).
    """
    if actor != "human":
        raise PermissionError("Tutorial Helper requires human principal")
    t0 = time.perf_counter()
    q = str(question or "").strip()
    if not q:
        return {"ok": False, "error": "Question must be non-empty."}

    kb_res = kernel.docs_kb.search(q, top_k=3)
    kb_hits = list(kb_res.get("hits") or []) if isinstance(kb_res, dict) else []
    active_bricks = list(kernel.active_bricks)
    health = {}
    try:
        health = kernel.adapter.health() or {}
    except Exception:
        health = {}
    backend_live = bool(health.get("live") or health.get("ok"))
    model_id = str(health.get("model_id") or getattr(kernel.adapter, "model_id", "") or getattr(kernel.adapter, "default_model", "") or "default")

    det_reply, det_actions = _deterministic_helper_plan(
        q,
        kb_hits,
        active_bricks_count=len(active_bricks),
        backend_live=backend_live,
        model_id=model_id,
    )

    source = "kb_local_bridge"
    reply_text = det_reply
    actions = _sanitize_ui_actions(det_actions)
    llm_used = False
    llm_error = None

    if use_llm and backend_live and hasattr(kernel.adapter, "stream_completion"):
        target_catalog = "\n".join(
            f"- {tid}: {m['label']} — {m['summary']}" for tid, m in STUDIO_UI_TARGETS.items()
        )
        kb_context = "\n".join(
            f"- [{h.get('heading')}]: {str(h.get('snippet') or '')[:260]}" for h in kb_hits[:3]
        ) or "(no direct KB hit)"
        tut_str = json.dumps(dict(tutorial_context or {}), ensure_ascii=False)[:300]
        sys_prompt = (
            "You are the friendly, concise KVDeck Studio Interactive Tutorial Helper embedded directly in the Web UI.\n"
            "You can explain KVDeck clearly (separately compiled object files + linker, zero ghosts, 64k floor) AND drive the UI even without browser WebMCP.\n"
            "Return ONLY a JSON object with keys:\n"
            '  "reply": "<2-4 concise plain-English sentences answering the user>",\n'
            '  "actions": [ ... safe UI actions to execute right now ... ]\n'
            "Allowed action objects:\n"
            '  {"type":"glow","targets":["studio.context_ribbon",...],"note":"short badge"}\n'
            '  {"type":"open_tab","tab":"editor|coding_ab|preview|diff_tools|kv_inspector|swarm|arena"}\n'
            '  {"type":"open_left_rail","rail":"files|lenses|threads|guardrails|tools"}\n'
            '  {"type":"open_a11y_drawer"|"open_setup_wizard"|"open_perf_popover"|"open_loop_popover"|"open_tutorial_hub"}\n'
            '  {"type":"set_theme","theme":"archmage-dark|sage-light|evergreen-dark|midnight|manila|hc-dark|hc-light"}\n'
            '  {"type":"set_context_mode","mode":"kv_os|legacy"}\n'
            '  {"type":"stage_scene","scene":"tetris_setup|tetris_to_snake_swap|snake_evict_ram|policy_setup|policy_swap_flash50|sigkv_v1|sigkv_v2_a3_notice"}\n'
            '  {"type":"send_chat_prompt","prompt":"<prompt to run in main chat when user asks to run inference>"}\n'
            f"Available UI targets to glow:\n{target_catalog}\n"
            f"Relevant Companion KB:\n{kb_context}\n"
            f"Live Studio State: bricks={len(active_bricks)}, model={model_id}, tutorial={tut_str}"
        )
        try:
            content_parts: list[str] = []
            own = {"own_sampling": kernel.own_sampling} if takes_own_sampling(kernel.adapter) else {}
            for ev in kernel.adapter.stream_completion(
                **own,
                model_id=model_id,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": q},
                ],
                max_tokens=MIN_THINKING_MAX_TOKENS,  # Hard >= 65,536 standing order!
                tail_only=False,
            ):
                if ev.get("type") == "content":
                    content_parts.append(str(ev.get("delta") or ""))
                elif ev.get("type") == "error":
                    llm_error = str(ev.get("error") or "adapter error")
                    break
            raw_out = "".join(content_parts).strip()
            parsed = _extract_json_block(raw_out) if raw_out else None
            if parsed and str(parsed.get("reply") or "").strip():
                reply_text = str(parsed["reply"]).strip()
                llm_actions = _sanitize_ui_actions(parsed.get("actions"))
                actions = llm_actions if llm_actions else actions
                source = f"live_llm:{model_id}"
                llm_used = True
            elif raw_out and not llm_error:
                # Plain text reply from model — keep deterministic glow actions so widgets still glow!
                reply_text = raw_out[:1200]
                source = f"live_llm_text:{model_id}"
                llm_used = True
        except Exception as exc:
            llm_error = str(exc)

    return {
        "ok": True,
        "reply": reply_text,
        "actions": actions,
        "source": source,
        "llm_used": llm_used,
        "backend_live": backend_live,
        "model_id": model_id,
        "llm_error": llm_error,
        "kb_hits": [{"heading": h.get("heading"), "slug": h.get("slug")} for h in kb_hits[:3]],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "max_tokens_floor": MIN_THINKING_MAX_TOKENS,
    }
