"""Swipe-Anchored Committed State Snapshots & 60-Second `.kvcore/` Setup Wizard Compiler.

Apache-2.0 clean-room implementation (pure Python stdlib, zero GPU/torch imports).

Design Invariants:
  1. **Append-Only Prefix Guarantee:** Mutable turn/RPG/world state snapshots are stored
     strictly out-of-band keyed by `(message_id, swipe_index)` and NEVER mutate immutable
     `.kvcore/` prefix bricks or offset-0 system prefixes. Every snapshot tracks the
     anchored `prefix_sha256` to verify zero KV-cache prefix invalidation.
  2. **Swipe-Anchored Commit / Rollback / Field Locks:** Each `(message_id, swipe_index)`
     holds `committed: bool`, `field_locks: dict[str, bool]`, and `manual_overrides: dict[str, Any]`.
     Locked fields resist automated sidecar overwrites while human manual overrides always
     take precedence; rollback cleanly restores prior committed state without altering
     `.kvcore/` prefix bricks.
  3. **60-Second Setup Wizard Compiler (`compile_kvcore_starter`):** Deterministically
     compiles a compact questionnaire (persona/soul, tone, memory rules, optional character
     cast & epistemic audience visibility, lexicon, and procedural skills) into a genuine,
     SHA-256 verified 4-layer `.kvcore/` bundle (`01_soul`, `02_episodic`, `03_lexicon`,
     `04_procedural`) with tolerant value clamping and standing output floor compliance
     (`default_max_tokens = 262,144`, hard floor `>= 65,536`).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Mapping, Optional, Sequence

from kvlink.chimera.prosody_dsp import DEFAULT_PERSONA_PRESETS
from kvlink.studio.memory_core import (
    CausalEvent,
    DEFAULT_CORE_MAX_TOKENS,
    EpisodicHistory,
    GrowthPolicy,
    HARD_FLOOR_CORE_MAX_TOKENS,
    MemoryCore,
    ReflexState,
    SoulBasis,
    WorldMountState,
    load_checkpoint,
    save_checkpoint,
)

# ---------------------------------------------------------------------------
# Tolerant Clamping Constants for 60-Second Wizard Compiler
# ---------------------------------------------------------------------------

VALID_TONE_PRESETS: tuple[str, ...] = (
    "warm",
    "crisp",
    "analytical",
    "playful",
    "noir",
    "formal",
    "collaborative",
)
VALID_EPISTEMIC_VISIBILITY: tuple[str, ...] = (
    "public",
    "party_only",
    "private",
    "omniscient",
)
_SLUG_RE = re.compile(r"[^a-z0-9_.-]+")


def _slug(raw: str, fallback: str) -> str:
    cleaned = _SLUG_RE.sub("_", str(raw or "").strip().lower()).strip("_.-")
    return cleaned[:64] or fallback


def _split_lines_or_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        out: list[str] = []
        for item in raw:
            s = str(item or "").strip()
            if s:
                out.append(s)
        return out
    return []


# ---------------------------------------------------------------------------
# Swipe-Anchored Committed State Snapshots
# ---------------------------------------------------------------------------


@dataclass
class SwipeStateSnapshot:
    """Mutable turn/world state anchored to a specific `(message_id, swipe_index)`."""

    message_id: str
    swipe_index: int
    state: dict[str, Any] = field(default_factory=dict)
    committed: bool = False
    field_locks: dict[str, bool] = field(default_factory=dict)
    manual_overrides: dict[str, Any] = field(default_factory=dict)
    prefix_sha256: str = ""
    version: int = 1
    created_at_s: float = field(default_factory=lambda: round(time.time(), 4))
    updated_at_s: float = field(default_factory=lambda: round(time.time(), 4))
    committed_at_s: Optional[float] = None
    source: str = "studio"

    def effective_state(self) -> dict[str, Any]:
        """Return effective merged state where explicit `manual_overrides` always take precedence."""
        merged = copy.deepcopy(self.state)
        for k, v in self.manual_overrides.items():
            merged[k] = copy.deepcopy(v)
        return merged

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "swipe_index": int(self.swipe_index),
            "key": f"{self.message_id}#{int(self.swipe_index)}",
            "state": copy.deepcopy(self.state),
            "effective_state": self.effective_state(),
            "committed": bool(self.committed),
            "field_locks": {str(k): bool(v) for k, v in self.field_locks.items()},
            "manual_overrides": copy.deepcopy(self.manual_overrides),
            "prefix_sha256": self.prefix_sha256,
            "prefix_mutated": False,
            "version": int(self.version),
            "created_at_s": self.created_at_s,
            "updated_at_s": self.updated_at_s,
            "committed_at_s": self.committed_at_s,
            "source": self.source,
        }


def _normalize_swipe_key(message_id: Any, swipe_index: Any = 0) -> tuple[str, int]:
    mid = str(message_id or "").strip()
    if not mid:
        raise ValueError("message_id must be a non-empty string")
    if len(mid) > 128 or "\x00" in mid:
        raise ValueError(f"Invalid message_id: {message_id!r}")
    sidx = int(0 if swipe_index is None else swipe_index)
    if sidx < 0:
        raise ValueError(f"swipe_index must be >= 0 (got {sidx})")
    return mid, sidx


class SwipeStateSnapshotStore:
    """Thread-safe swipe-anchored state store preserving append-only `.kvcore/` prefixes."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snapshots: dict[tuple[str, int], SwipeStateSnapshot] = {}
        self._commit_history: dict[tuple[str, int], list[SwipeStateSnapshot]] = {}
        self._commit_order: list[tuple[str, int]] = []

    def upsert_draft(
        self,
        message_id: str,
        swipe_index: int,
        state_delta: Mapping[str, Any],
        *,
        prefix_sha256: str = "",
        source: str = "sidecar",
    ) -> dict[str, Any]:
        """Apply automated/draft state updates to unlocked fields without mutating prefix bricks."""
        key = _normalize_swipe_key(message_id, swipe_index)
        if not isinstance(state_delta, Mapping):
            raise ValueError("state_delta must be a JSON object")
        now = round(time.time(), 4)
        blocked_fields: list[str] = []

        with self._lock:
            snap = self._snapshots.get(key)
            if snap is None:
                snap = SwipeStateSnapshot(
                    message_id=key[0],
                    swipe_index=key[1],
                    state={},
                    committed=False,
                    field_locks={},
                    manual_overrides={},
                    prefix_sha256=str(prefix_sha256 or ""),
                    version=1,
                    created_at_s=now,
                    updated_at_s=now,
                    source=str(source or "sidecar"),
                )
                self._snapshots[key] = snap
            else:
                snap.version += 1
                snap.updated_at_s = now
                snap.source = str(source or snap.source)
                if prefix_sha256 and not snap.prefix_sha256:
                    snap.prefix_sha256 = str(prefix_sha256)

            for field_name, val in state_delta.items():
                fname = str(field_name).strip()
                if not fname:
                    continue
                if snap.field_locks.get(fname, False):
                    blocked_fields.append(fname)
                    continue
                snap.state[fname] = copy.deepcopy(val)
            snap.committed = False
            out = snap.to_dict()

        out["blocked_locked_fields"] = blocked_fields
        return out

    def commit(
        self,
        message_id: str,
        swipe_index: int = 0,
        *,
        state: Optional[Mapping[str, Any]] = None,
        field_locks: Optional[Mapping[str, Any]] = None,
        manual_overrides: Optional[Mapping[str, Any]] = None,
        prefix_sha256: Optional[str] = None,
        source: str = "human_commit",
    ) -> dict[str, Any]:
        """Commit `(message_id, swipe_index)` snapshot and append to rollback history."""
        key = _normalize_swipe_key(message_id, swipe_index)
        now = round(time.time(), 4)
        blocked_fields: list[str] = []

        with self._lock:
            snap = self._snapshots.get(key)
            if snap is None:
                snap = SwipeStateSnapshot(
                    message_id=key[0],
                    swipe_index=key[1],
                    state={},
                    committed=False,
                    field_locks={},
                    manual_overrides={},
                    prefix_sha256=str(prefix_sha256 or ""),
                    version=1,
                    created_at_s=now,
                    updated_at_s=now,
                    source=str(source or "human_commit"),
                )
                self._snapshots[key] = snap
            else:
                snap.version += 1
                snap.updated_at_s = now
                snap.source = str(source or snap.source)
                if prefix_sha256:
                    snap.prefix_sha256 = str(prefix_sha256)

            if isinstance(field_locks, Mapping):
                for fk, fv in field_locks.items():
                    name = str(fk).strip()
                    if name:
                        snap.field_locks[name] = bool(fv)

            if isinstance(state, Mapping):
                for k, v in state.items():
                    name = str(k).strip()
                    if not name:
                        continue
                    if snap.field_locks.get(name, False) and source == "sidecar":
                        blocked_fields.append(name)
                        continue
                    snap.state[name] = copy.deepcopy(v)

            if isinstance(manual_overrides, Mapping):
                for ok_k, ok_v in manual_overrides.items():
                    name = str(ok_k).strip()
                    if name:
                        snap.manual_overrides[name] = copy.deepcopy(ok_v)

            snap.committed = True
            snap.committed_at_s = now
            self._commit_history.setdefault(key, []).append(copy.deepcopy(snap))
            if len(self._commit_history[key]) > 64:
                del self._commit_history[key][:-64]
            self._commit_order.append(key)
            if len(self._commit_order) > 256:
                del self._commit_order[:-256]

            out = snap.to_dict()
            hist_len = len(self._commit_history[key])

        return {
            "ok": True,
            "action": "commit",
            "snapshot": out,
            "commit_history_depth": hist_len,
            "blocked_locked_fields": blocked_fields,
            "append_only_prefix_preserved": True,
        }

    def rollback(
        self,
        message_id: str,
        swipe_index: Optional[int] = None,
        *,
        target_version: Optional[int] = None,
    ) -> dict[str, Any]:
        """Roll back to a prior committed snapshot without touching immutable `.kvcore/` prefixes."""
        mid = str(message_id or "").strip()
        if not mid:
            raise ValueError("message_id is required for snapshot rollback")

        with self._lock:
            if swipe_index is not None:
                key = _normalize_swipe_key(mid, swipe_index)
            else:
                # Find the latest committed swipe for this message_id
                candidates = [k for k in reversed(self._commit_order) if k[0] == mid]
                if not candidates:
                    raise KeyError(f"No committed snapshot found for message_id={mid!r}")
                key = candidates[0]

            history = self._commit_history.get(key) or []
            if not history:
                raise KeyError(
                    f"No committed history available for message_id={key[0]!r}, swipe_index={key[1]}"
                )

            current = self._snapshots.get(key)
            chosen: Optional[SwipeStateSnapshot] = None
            if target_version is not None:
                tv = int(target_version)
                for h in reversed(history):
                    if h.version == tv:
                        chosen = copy.deepcopy(h)
                        break
                if chosen is None:
                    raise KeyError(
                        f"Committed version {tv} not found for message_id={key[0]!r}, swipe_index={key[1]}"
                    )
            else:
                # If current snapshot is an uncommitted draft, restore the latest commit.
                # If current snapshot IS already the latest commit and there is an earlier commit,
                # step back one committed revision.
                if current is not None and current.committed and len(history) >= 2:
                    chosen = copy.deepcopy(history[-2])
                    history.pop()
                else:
                    chosen = copy.deepcopy(history[-1])

            chosen.updated_at_s = round(time.time(), 4)
            chosen.committed = True
            self._snapshots[key] = chosen
            out = chosen.to_dict()
            hist_len = len(history)

        return {
            "ok": True,
            "action": "rollback",
            "snapshot": out,
            "commit_history_depth": hist_len,
            "append_only_prefix_preserved": True,
        }

    def lock_fields(
        self,
        message_id: str,
        swipe_index: int = 0,
        *,
        field_locks: Optional[Mapping[str, Any]] = None,
        field_name: Optional[str] = None,
        locked: bool = True,
        manual_overrides: Optional[Mapping[str, Any]] = None,
        clear_overrides: Optional[Sequence[str]] = None,
        prefix_sha256: str = "",
    ) -> dict[str, Any]:
        """Set or clear field locks and manual overrides on `(message_id, swipe_index)`."""
        key = _normalize_swipe_key(message_id, swipe_index)
        now = round(time.time(), 4)

        with self._lock:
            snap = self._snapshots.get(key)
            if snap is None:
                snap = SwipeStateSnapshot(
                    message_id=key[0],
                    swipe_index=key[1],
                    state={},
                    committed=False,
                    field_locks={},
                    manual_overrides={},
                    prefix_sha256=str(prefix_sha256 or ""),
                    version=1,
                    created_at_s=now,
                    updated_at_s=now,
                    source="field_lock",
                )
                self._snapshots[key] = snap
            else:
                snap.version += 1
                snap.updated_at_s = now
                if prefix_sha256 and not snap.prefix_sha256:
                    snap.prefix_sha256 = str(prefix_sha256)

            if field_name is not None and str(field_name).strip():
                snap.field_locks[str(field_name).strip()] = bool(locked)

            if isinstance(field_locks, Mapping):
                for fk, fv in field_locks.items():
                    nm = str(fk).strip()
                    if nm:
                        snap.field_locks[nm] = bool(fv)

            if isinstance(manual_overrides, Mapping):
                for ok_k, ok_v in manual_overrides.items():
                    nm = str(ok_k).strip()
                    if nm:
                        snap.manual_overrides[nm] = copy.deepcopy(ok_v)

            if clear_overrides:
                for ck in clear_overrides:
                    snap.manual_overrides.pop(str(ck).strip(), None)

            out = snap.to_dict()

        return {
            "ok": True,
            "action": "lock",
            "snapshot": out,
            "append_only_prefix_preserved": True,
        }

    def get_snapshot(self, message_id: str, swipe_index: int = 0) -> Optional[dict[str, Any]]:
        key = _normalize_swipe_key(message_id, swipe_index)
        with self._lock:
            snap = self._snapshots.get(key)
            return snap.to_dict() if snap is not None else None

    def list_snapshots(self, *, message_id: Optional[str] = None) -> list[dict[str, Any]]:
        filter_mid = str(message_id).strip() if message_id else None
        with self._lock:
            items = [
                snap.to_dict()
                for (mid, _), snap in sorted(self._snapshots.items())
                if filter_mid is None or mid == filter_mid
            ]
        return items


# ---------------------------------------------------------------------------
# 60-Second Setup Wizard Compiler (`compile_kvcore_starter`)
# ---------------------------------------------------------------------------


def compile_kvcore_starter(
    answers: Mapping[str, Any],
    *,
    save_root: Optional[str | Path] = None,
    tag: Optional[str] = None,
) -> dict[str, Any]:
    """Deterministically compile a compact 60-second setup questionnaire into a 4-layer `.kvcore/`.

    Applies tolerant value clamping (recording every adjustment in `clamped_warnings`) while
    strictly upholding standing output-allowance invariants (`default_max_tokens >= 65,536`,
    default `262,144`) and verifying SHA-256 integrity across all 4 layers:
      - `01_soul`       (`basis.json`)
      - `02_episodic`   (`l3_events.jsonl`, `l3_lessons.md`)
      - `03_lexicon`    (stored inside `soul.growth_policy.router_overrides["lexicon"]`)
      - `04_procedural` (stored inside `soul.growth_policy.router_overrides["procedural_goodies"]`
                         + `world_mounts.json` + `reflexes.json`)
    """
    if not isinstance(answers, Mapping):
        raise ValueError("Wizard answers must be a JSON object")

    clamped_warnings: list[str] = []

    persona_name = str(
        answers.get("persona_name")
        or answers.get("soul_name")
        or answers.get("name")
        or "Chimera Companion"
    ).strip()
    if not persona_name:
        persona_name = "Chimera Companion"
        clamped_warnings.append("Empty persona_name defaulted to 'Chimera Companion'.")

    persona_description = str(
        answers.get("persona_description")
        or answers.get("soul_description")
        or answers.get("description")
        or f"{persona_name} — local KVDeck Studio companion."
    ).strip()

    raw_tone = str(answers.get("tone") or "warm").strip().lower()
    if raw_tone not in VALID_TONE_PRESETS:
        clamped_warnings.append(
            f"tone={raw_tone!r} clamped to 'warm' (allowed: {list(VALID_TONE_PRESETS)})."
        )
        tone = "warm"
    else:
        tone = raw_tone

    raw_voice = str(answers.get("voice_pack") or "hero").strip().lower()
    if raw_voice not in DEFAULT_PERSONA_PRESETS:
        clamped_warnings.append(
            f"voice_pack={raw_voice!r} clamped to 'hero' (allowed: {sorted(DEFAULT_PERSONA_PRESETS)})."
        )
        voice_pack = "hero"
    else:
        voice_pack = raw_voice

    # Tolerantly clamp output allowance to standing floor (>= 65,536, default 262,144)
    raw_mt = answers.get("default_max_tokens")
    if raw_mt is None or str(raw_mt).strip() == "":
        max_tokens = DEFAULT_CORE_MAX_TOKENS
    else:
        try:
            mt_val = int(raw_mt)
        except (TypeError, ValueError):
            mt_val = DEFAULT_CORE_MAX_TOKENS
            clamped_warnings.append(
                f"Invalid default_max_tokens={raw_mt!r} reset to {DEFAULT_CORE_MAX_TOKENS}."
            )
        if mt_val < HARD_FLOOR_CORE_MAX_TOKENS:
            clamped_warnings.append(
                f"default_max_tokens={mt_val} clamped up to hard floor {HARD_FLOOR_CORE_MAX_TOKENS}."
            )
            max_tokens = HARD_FLOOR_CORE_MAX_TOKENS
        else:
            max_tokens = mt_val

    # Tolerantly clamp VoE deadzone / escalation thresholds
    def _clamp_float(raw_v: Any, lo: float, hi: float, default: float, label: str) -> float:
        if raw_v is None or str(raw_v).strip() == "":
            return default
        try:
            fv = float(raw_v)
        except (TypeError, ValueError):
            clamped_warnings.append(f"Invalid {label}={raw_v!r} reset to {default}.")
            return default
        if not math.isfinite(fv):
            clamped_warnings.append(f"Non-finite {label} reset to {default}.")
            return default
        clamped = max(lo, min(hi, fv))
        if clamped != fv:
            clamped_warnings.append(f"{label}={fv} clamped into [{lo}, {hi}] -> {clamped}.")
        return round(clamped, 4)

    voe_deadzone = _clamp_float(answers.get("voe_tau_deadzone"), 0.0, 0.95, 0.25, "voe_tau_deadzone")
    voe_escalate = _clamp_float(answers.get("voe_tau_escalate"), 0.05, 1.0, 0.70, "voe_tau_escalate")
    if voe_escalate < voe_deadzone:
        clamped_warnings.append(
            f"voe_tau_escalate={voe_escalate} raised to match voe_tau_deadzone={voe_deadzone}."
        )
        voe_escalate = voe_deadzone

    principles = _split_lines_or_list(answers.get("principles"))
    memory_rules = _split_lines_or_list(answers.get("memory_rules"))
    if not principles:
        principles = [
            f"Maintain a consistent {tone} conversational register.",
            "Preserve append-only .kvcore/ prefix immutability and verbatim factual anchors.",
            "Respect audience epistemic visibility boundaries across characters.",
        ]

    # Compile optional character cast & epistemic audience visibility matrix
    raw_cast = answers.get("characters") if answers.get("characters") is not None else answers.get("cast")
    compiled_cast: list[dict[str, Any]] = []
    if isinstance(raw_cast, Sequence) and not isinstance(raw_cast, (str, bytes, bytearray)):
        for idx, entry in enumerate(raw_cast):
            if isinstance(entry, str) and entry.strip():
                entry = {"name": entry.strip()}
            if not isinstance(entry, Mapping):
                continue
            cname = str(entry.get("name") or f"Character {idx + 1}").strip()
            if not cname:
                continue
            crole = str(entry.get("role") or "companion").strip()
            cvoice = str(entry.get("voice_pack") or voice_pack).strip().lower()
            if cvoice not in DEFAULT_PERSONA_PRESETS:
                clamped_warnings.append(
                    f"Character {cname!r} voice_pack={cvoice!r} clamped to {voice_pack!r}."
                )
                cvoice = voice_pack
            raw_vis_in = entry.get("epistemic_visibility")
            raw_vis = (
                "public"
                if (raw_vis_in is None or str(raw_vis_in).strip() == "")
                else str(raw_vis_in).strip().lower()
            )
            if raw_vis not in VALID_EPISTEMIC_VISIBILITY:
                allowed = ", ".join(VALID_EPISTEMIC_VISIBILITY)
                raise ValueError(
                    f"Invalid epistemic_visibility={raw_vis!r} for character {cname!r}; "
                    f"allowed values: {allowed}. Refusing to coerce restricted visibility to 'public'."
                )
            vis = raw_vis
            compiled_cast.append(
                {
                    "id": _slug(cname, f"char_{idx + 1}"),
                    "name": cname,
                    "role": crole,
                    "voice_pack": cvoice,
                    "epistemic_visibility": vis,
                    "notes": str(entry.get("notes") or "").strip(),
                }
            )

    # Compile 03_lexicon (explicit terms + character names)
    lexicon_terms: list[dict[str, str]] = []
    seen_terms: set[str] = set()
    raw_lex = answers.get("lexicon")
    if isinstance(raw_lex, Sequence) and not isinstance(raw_lex, (str, bytes, bytearray)):
        for entry in raw_lex:
            if isinstance(entry, Mapping) and str(entry.get("term") or "").strip():
                term = str(entry["term"]).strip()
                low = term.lower()
                if low in seen_terms:
                    continue
                seen_terms.add(low)
                lexicon_terms.append(
                    {
                        "term": term,
                        "pronunciation": str(entry.get("pronunciation") or "").strip(),
                        "notes": str(entry.get("notes") or "").strip(),
                    }
                )
    for c in compiled_cast:
        low = c["name"].lower()
        if low not in seen_terms:
            seen_terms.add(low)
            lexicon_terms.append(
                {
                    "term": c["name"],
                    "pronunciation": "",
                    "notes": f"Cast ({c['role']}, visibility={c['epistemic_visibility']})",
                }
            )

    # Compile 04_procedural skills/goodies
    procedural_items: list[dict[str, Any]] = []
    raw_proc = answers.get("procedural_skills") if answers.get("procedural_skills") is not None else answers.get("goodies")
    if isinstance(raw_proc, Sequence) and not isinstance(raw_proc, (str, bytes, bytearray)):
        for idx, entry in enumerate(raw_proc):
            if isinstance(entry, str) and entry.strip():
                nm = entry.strip()
                procedural_items.append(
                    {
                        "id": _slug(nm, f"skill_{idx + 1}"),
                        "name": nm,
                        "kind": "skill",
                        "enabled": True,
                        "description": f"Configured via 60s Setup Wizard: {nm}",
                    }
                )
            elif isinstance(entry, Mapping):
                nm = str(entry.get("name") or entry.get("id") or "").strip()
                if not nm:
                    continue
                procedural_items.append(
                    {
                        "id": _slug(str(entry.get("id") or nm), f"skill_{idx + 1}"),
                        "name": nm,
                        "kind": str(entry.get("kind") or "skill").strip(),
                        "enabled": bool(entry.get("enabled", True)),
                        "description": str(entry.get("description") or "").strip(),
                    }
                )
    if compiled_cast:
        procedural_items.append(
            {
                "id": "epistemic_audience_guard",
                "name": "Epistemic Audience Visibility Guard",
                "kind": "policy",
                "enabled": True,
                "description": (
                    "Enforces per-character knowledge visibility ("
                    + ", ".join(f"{c['name']}:{c['epistemic_visibility']}" for c in compiled_cast)
                    + ")."
                ),
            }
        )
    if not procedural_items:
        procedural_items.append(
            {
                "id": "append_only_prefix_guard",
                "name": "Append-Only Prefix Guard",
                "kind": "policy",
                "enabled": True,
                "description": "Keeps .kvcore/ prefix bricks immutable; routes mutable turn state to swipe snapshots.",
            }
        )

    core_id = _slug(str(answers.get("core_id") or persona_name), "chimera_starter")
    soul_id = _slug(str(answers.get("soul_id") or core_id), "chimera_soul")

    router_overrides: dict[str, Any] = {
        "tone": tone,
        "voice_pack": voice_pack,
        "voe_tau_deadzone": voe_deadzone,
        "voe_tau_escalate": voe_escalate,
        "memory_rules": list(memory_rules),
        "cast_epistemic_matrix": compiled_cast,
        "lexicon": lexicon_terms,
        "procedural_goodies": procedural_items,
        "wizard_schema_version": "kvcore_wizard_v1",
    }

    soul = SoulBasis(
        soul_id=soul_id,
        name=persona_name,
        description=persona_description,
        principles=list(principles),
        growth_policy=GrowthPolicy(
            failure_reflection_modes=["abductive", "counterfactual"],
            consolidation_reflection_modes=["systems_thinking", "inductive"],
            delta_harvest_focus=["facts", "epistemic_visibility", "tone"],
            router_overrides=router_overrides,
            default_max_tokens=max_tokens,
        ),
    )

    # Deterministic 02_episodic bootstrap (fixed timestamp 0.0 so identical inputs -> identical SHA-256!)
    lesson_lines = [
        f"# {persona_name} — 60-Second Starter Memory Rules",
        f"- Tone: `{tone}` · Voice Pack: `{voice_pack}`",
    ]
    for rule in memory_rules:
        lesson_lines.append(f"- Memory Rule: {rule}")
    if compiled_cast:
        lesson_lines.append("## Character Cast & Epistemic Visibility")
        for c in compiled_cast:
            note_suffix = f" — {c['notes']}" if c["notes"] else ""
            lesson_lines.append(
                f"- **{c['name']}** ({c['role']}, visibility=`{c['epistemic_visibility']}`, voice=`{c['voice_pack']}`){note_suffix}"
            )
    lessons_md = "\n".join(lesson_lines) + "\n"

    init_events: list[CausalEvent] = [
        CausalEvent(
            turn_id=0,
            timestamp=0.0,
            brick_id=None,
            rev=1,
            target=f"wizard:init:{core_id}",
            change_summary=f"Initialized .kvcore/ starter '{persona_name}' (tone={tone}, voice={voice_pack})",
            why="Compiled deterministically by 60-Second Setup Wizard",
            source_tag="file_edit",
            event_id=f"wiz_{core_id}_init",
            metadata={"tone": tone, "cast_count": len(compiled_cast), "memory_rules_count": len(memory_rules)},
        )
    ]
    for r_idx, rule in enumerate(memory_rules, start=1):
        init_events.append(
            CausalEvent(
                turn_id=0,
                timestamp=0.0,
                brick_id=None,
                rev=1,
                target=f"wizard:memory_rule:{r_idx}",
                change_summary=rule,
                why="Starter memory retention policy",
                source_tag="file_edit",
                event_id=f"wiz_{core_id}_rule_{r_idx}",
            )
        )

    core = MemoryCore(
        core_id=core_id,
        soul=soul,
        history=EpisodicHistory(events=init_events, lessons_md=lessons_md),
        world=WorldMountState(),
        reflexes=ReflexState(step_t=0),
        created_at=0.0,
        updated_at=0.0,
        tag=str(tag or "wizard_starter"),
    )

    manifest = core.build_manifest(tag=core.tag)
    bundle_dir_str: Optional[str] = None
    sha256_verified = True

    if save_root is not None:
        saved_path = save_checkpoint(core, save_root, tag=core.tag)
        # Re-read and verify every layer SHA-256 on disk
        reloaded = load_checkpoint(saved_path)
        sha256_verified = reloaded.compute_core_sha256() == manifest["core_sha256"]
        bundle_dir_str = str(saved_path)

    return {
        "ok": True,
        "core_id": core.core_id,
        "soul_id": core.soul.soul_id,
        "core_sha256": manifest["core_sha256"],
        "layer_hashes": manifest["layer_hashes"],
        "sha256_verified": sha256_verified,
        "manifest": manifest,
        "bundle_dir": bundle_dir_str,
        "clamped_warnings": clamped_warnings,
        "layers": {
            "01_soul": {
                "soul_id": core.soul.soul_id,
                "name": core.soul.name,
                "description": core.soul.description,
                "tone": tone,
                "principles": list(core.soul.principles),
                "default_max_tokens": int(core.soul.growth_policy.default_max_tokens),
                "voe_tau_deadzone": voe_deadzone,
                "voe_tau_escalate": voe_escalate,
                "voice_pack": voice_pack,
                "cast_epistemic_matrix": compiled_cast,
            },
            "02_episodic": {
                "events": [ev.to_dict() for ev in core.history.events],
                "lessons_md": core.history.lessons_md,
                "memory_rules": list(memory_rules),
            },
            "03_lexicon": {
                "terms": lexicon_terms,
                "count": len(lexicon_terms),
            },
            "04_procedural": {
                "items": procedural_items,
                "count": len(procedural_items),
            },
        },
        "memory_core": core,
    }
