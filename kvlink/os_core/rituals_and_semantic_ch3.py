#!/usr/bin/env python3
"""
KV-OS v3 — High-Upside Multi-Agent Rituals & Semantic Channel 3 Keyer (Lenses 2 + 3 + 5).

Drops cleanly into `@comms`'s Dogfoodable KV-OS Coding Agent & Wave 2 harness:
  1. **Backbrief (*Auftragstaktik*, Lens 2 Unlock #1):**
     Parses a concise pre-flight touch-set declaration (`WRITE`, `READ`, `RISK`) from a
     124 ms epoch-base fork BEFORE builders spend decode tokens, diffs it against live
     `KernelChannel2Board` overlays, and computes recall against actual edited symbols
     (Lens 2 Kill-Bar: >= 80% recall on S3!).
  2. **Review by the Amnesiac Twin (Lens 2 Unlock #2):**
     Builds a zero-sunk-cost review prompt mounted at epoch base (same repo pages, ZERO
     author `<think>`!) containing ONLY the diff + 1-paragraph rationale, forcing an
     explicit `PREDICT_TEST: PASS | FAIL` + concise objection list, plus a running
     calibration tracker checking whether objections precede real test failures better
     than random!
  3. **Semantic Channel 3 Probe Keyer (Solving Wave 0 H3's `1.0%` Raw-String Ceiling!):**
     Normalizes `pytest` / `unittest` / `cargo test` / `go test` / `python` / `make`
     commands into canonical semantic keys `(runner, canonical_target, fail_signature)` so
     Channel 3 (`[tried]` / `[refuted]`) matches semantically equivalent probes even when
     agents pass different flags (`-q`, `-vv`, `-k`, `cd /app && ...`).
  4. **Re-Org as a ~200t `CODEOWNERS` / Topology Brick (Lens 2 Unlock #3):**
     Renders canonical `<= 200t` topology bricks for hot-swapping swarm roles at turn
     boundaries (`4_EXPLORERS` -> `SURGEON_PREEMPT` -> `ARCHITECT_PLUS_IMPL` -> `PEER_SUBSYSTEM`).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

TopologyMode = Literal[
    "4_EXPLORERS",
    "SURGEON_PREEMPT",
    "ARCHITECT_PLUS_IMPL",
    "PEER_SUBSYSTEM",
]


# ---------------------------------------------------------------------------
# 1. Backbrief (*Auftragstaktik*, Lens 2 Unlock #1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BackbriefPlan:
    agent_id: str
    write_targets: tuple[str, ...]  # e.g. ("core/auth_engine.py::verify_session_token",)
    read_deps: tuple[str, ...]      # e.g. ("core/tenant_registry.py::check_scope",)
    risks: tuple[str, ...] = ()


def parse_backbrief(agent_id: str, text: str) -> BackbriefPlan:
    """Parse structured `WRITE:` / `READ:` / `RISK:` lines from a pre-flight Backbrief."""
    writes: list[str] = []
    reads: list[str] = []
    risks: list[str] = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        low = ln.lower()
        if low.startswith("write:"):
            items = [x.strip(" `") for x in ln.split(":", 1)[1].split(",") if x.strip(" `")]
            writes.extend(items)
        elif low.startswith("read:"):
            items = [x.strip(" `") for x in ln.split(":", 1)[1].split(",") if x.strip(" `")]
            reads.extend(items)
        elif low.startswith("risk:"):
            r = ln.split(":", 1)[1].strip()
            if r:
                risks.append(r)
    return BackbriefPlan(
        agent_id=agent_id,
        write_targets=tuple(sorted(set(writes))),
        read_deps=tuple(sorted(set(reads))),
        risks=tuple(risks),
    )


def detect_preflight_conflicts(
    incoming: BackbriefPlan,
    active_claims: list[dict[str, Any]],
) -> dict[str, Any]:
    """Diff a Backbrief against active Channel 2 kernel claims BEFORE real decode starts."""
    write_write: list[dict[str, str]] = []
    read_write: list[dict[str, str]] = []

    def _matches(a: str, b: str) -> bool:
        if a == b:
            return True
        fa, fb = a.split("::")[0], b.split("::")[0]
        # File-level claim intersects symbol-level claim on same file
        return (a == fa or b == fb) and fa == fb

    for claim in active_claims:
        owner = str(claim.get("owner") or "")
        sym = str(claim.get("symbol") or "")
        if not sym or owner == incoming.agent_id:
            continue
        for wt in incoming.write_targets:
            if _matches(wt, sym):
                write_write.append({"target": wt, "active_symbol": sym, "owner": owner, "tier": str(claim.get("tier") or "")})
        for rd in incoming.read_deps:
            if _matches(rd, sym):
                read_write.append({"dependency": rd, "active_symbol": sym, "owner": owner, "sig_changed": str(bool(claim.get("sig_changed")))})

    return {
        "has_write_conflict": bool(write_write),
        "has_read_hazard": bool(read_write),
        "write_write_conflicts": write_write,
        "read_write_hazards": read_write,
        "recommended_action": (
            "DEFER_OR_PAIR_WITH_OWNER"
            if write_write
            else ("SUBSCRIBE_CONTRACT_DIGEST" if read_write else "PROCEED_CLEAR")
        ),
    }


def evaluate_backbrief_recall(plan: BackbriefPlan, actual_touched: set[str]) -> float:
    """Lens 2 Kill-Bar metric: recall of actually touched symbols (pass >= 0.80)."""
    if not actual_touched:
        return 1.0
    declared = set(plan.write_targets)
    hit = sum(
        1 for act in actual_touched
        if act in declared or act.split("::")[0] in declared
    )
    return round(hit / len(actual_touched), 4)


# ---------------------------------------------------------------------------
# 2. Review by the Amnesiac Twin (Lens 2 Unlock #2)
# ---------------------------------------------------------------------------

def build_amnesiac_twin_prompt(
    *,
    diff_text: str,
    rationale_one_para: str,
    test_command: str,
) -> str:
    """Prompt mounted on the author's epoch-base VRAM fork (ZERO sunk-cost `<think>`!)."""
    return (
        "### PRE-COMMIT REVIEW (AMNESIAC TWIN — ZERO PRIOR REASONING)\n"
        "The full repository at base epoch is already mounted in your context above.\n"
        "You have NOT seen the author's reasoning trace. Inspect ONLY the diff and rationale below, "
        "cross-check against the mounted codebase above, and predict whether the scoped test will PASS or FAIL.\n\n"
        f"**Author Rationale:** {rationale_one_para.strip()}\n"
        f"**Scoped Test Command:** `{test_command.strip()}`\n"
        f"**Candidate Diff:**\n```diff\n{diff_text.strip()}\n```\n\n"
        "Respond strictly with:\n"
        "PREDICT_TEST: PASS or FAIL\n"
        "OBJECTION: <none, or 1 concise line naming the exact symbol/invariant that breaks>\n"
    )


def parse_amnesiac_verdict(response_text: str) -> dict[str, Any]:
    m_pred = re.search(r"PREDICT_TEST\s*:\s*(PASS|FAIL)", response_text, flags=re.IGNORECASE)
    m_obj = re.search(r"OBJECTION\s*:\s*(.+)", response_text, flags=re.IGNORECASE)
    pred = m_pred.group(1).upper() if m_pred else "UNKNOWN"
    obj = m_obj.group(1).strip() if m_obj else ""
    has_obj = bool(obj) and obj.lower() not in ("none", "n/a", "no", "none.")
    return {"predicted": pred, "has_objection": has_obj, "objection": obj}


@dataclass
class AmnesiacCalibrationTracker:
    """Tracks Lens 2 Kill-Bar: objections/FAIL predictions must precede real failures > passes."""

    flagged_then_failed: int = 0
    flagged_then_passed: int = 0
    clear_then_failed: int = 0
    clear_then_passed: int = 0

    def record(self, twin_verdict: dict[str, Any], actual_test_passed: bool) -> None:
        flagged = (twin_verdict.get("predicted") == "FAIL") or bool(twin_verdict.get("has_objection"))
        if flagged and not actual_test_passed:
            self.flagged_then_failed += 1
        elif flagged and actual_test_passed:
            self.flagged_then_passed += 1
        elif (not flagged) and not actual_test_passed:
            self.clear_then_failed += 1
        else:
            self.clear_then_passed += 1

    def summary(self) -> dict[str, Any]:
        tot_flagged = self.flagged_then_failed + self.flagged_then_passed
        tot_clear = self.clear_then_failed + self.clear_then_passed
        p_fail_given_flag = self.flagged_then_failed / max(1, tot_flagged)
        p_fail_given_clear = self.clear_then_failed / max(1, tot_clear)
        return {
            "flagged_then_failed": self.flagged_then_failed,
            "flagged_then_passed": self.flagged_then_passed,
            "clear_then_failed": self.clear_then_failed,
            "clear_then_passed": self.clear_then_passed,
            "p_fail_given_flag": round(p_fail_given_flag, 3),
            "p_fail_given_clear": round(p_fail_given_clear, 3),
            "kill_bar_passed": p_fail_given_flag > p_fail_given_clear and self.flagged_then_failed > self.flagged_then_passed,
        }


# ---------------------------------------------------------------------------
# 3. Semantic Channel 3 Probe Keyer & Harbor Overlap Auditor
# ---------------------------------------------------------------------------

_PYTEST_PATH_RE = re.compile(r"([A-Za-z0-9_./-]+\.py(?:::[A-Za-z0-9_:.]+)?)")
_GENERIC_PATH_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:py|rs|c|cpp|h|go|ts|js|sh|cob|cbl|tex|proto|toml|yaml|yml|json))")
_CD_PREFIX_RE = re.compile(r"^\s*cd\s+\S+\s*&&\s*")


def semantic_probe_key(raw_cmd: str) -> tuple[str, str]:
    """Normalize a raw bash command into `(runner, canonical_target)` for Semantic Channel 3!

    Examples:
      `cd /app && pytest -q -x tests/test_auth.py::test_exp` -> `("pytest", "tests/test_auth.py::test_exp")`
      `python3 -m pytest tests/test_auth.py::test_exp -vv`   -> `("pytest", "tests/test_auth.py::test_exp")`
    """
    cmd = re.sub(r"\s+", " ", raw_cmd.strip())
    # Strip leading `cd <dir> &&` wrappers repeatedly
    while _CD_PREFIX_RE.match(cmd):
        cmd = _CD_PREFIX_RE.sub("", cmd, count=1)

    low = cmd.lower()
    if "pytest" in low:
        runner = "pytest"
        m = _PYTEST_PATH_RE.search(cmd)
        target = m.group(1) if m else "<pytest_all>"
        m_k = re.search(r"-k\s+['\"]?([^'\"\s]+)['\"]?", cmd)
        if m_k:
            target = f"{target}[k={m_k.group(1)}]"
        return runner, target
    if "cargo test" in low or "cargo build" in low or "cargo check" in low:
        runner = "cargo_" + ("test" if "cargo test" in low else ("build" if "cargo build" in low else "check"))
        m = re.search(r"cargo\s+(?:test|build|check)\s+([A-Za-z0-9_:-]+)", cmd)
        return runner, (m.group(1) if m and not m.group(1).startswith("-") else "<workspace>")
    if "go test" in low:
        m = re.search(r"go\s+test\s+([A-Za-z0-9_./-]+)", cmd)
        return "go_test", (m.group(1) if m and not m.group(1).startswith("-") else "./...")
    if re.search(r"\b(?:make|cmake|ctest|gcc|g\+\+|clang|cobc|cython|protoc)\b", low):
        m_tool = re.search(r"\b(make|cmake|ctest|gcc|g\+\+|clang|cobc|cython|protoc)\b", low)
        runner = m_tool.group(1) if m_tool else "build"
        m_f = _GENERIC_PATH_RE.search(cmd)
        return runner, (m_f.group(1) if m_f else runner)
    if re.search(r"\bpython3?\b", low):
        m = _PYTEST_PATH_RE.search(cmd)
        if m:
            return "python", m.group(1)
        if "-c" in cmd:
            return "python_inline", "<inline>"
        return "python", "<python>"
    m_f = _GENERIC_PATH_RE.search(cmd)
    head_bin = cmd.split()[0] if cmd.split() else "shell"
    return head_bin, (m_f.group(1) if m_f else head_bin)


def audit_harbor_semantic_probe_overlap(harbor_jobs_root: Path) -> dict[str, Any]:
    """Re-measure Channel 3 ceiling using semantic `(runner, target)` keys vs Wave 0 raw strings."""
    all_tr = sorted(harbor_jobs_root.glob("**/agent/transcript.jsonl"))
    within_total = 0
    within_sem_dups = 0
    within_test_build_total = 0
    within_test_build_dups = 0
    task_arm_keys: dict[str, list[set[str]]] = defaultdict(list)

    test_build_runners = {"pytest", "cargo_test", "cargo_build", "cargo_check", "go_test", "make", "cmake", "ctest", "gcc", "g++", "clang", "cobc", "cython", "protoc"}

    for tp in all_tr:
        seen_sem: set[str] = set()
        seen_tb: set[str] = set()
        for ln in tp.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if r.get("tool") != "bash":
                continue
            cmd = str((r.get("call") or {}).get("command") or "")
            if not cmd.strip():
                continue
            runner, target = semantic_probe_key(cmd)
            skey = f"{runner}:{target}"
            within_total += 1
            if skey in seen_sem:
                within_sem_dups += 1
            seen_sem.add(skey)
            if runner in test_build_runners:
                within_test_build_total += 1
                if skey in seen_tb:
                    within_test_build_dups += 1
                seen_tb.add(skey)

        if not seen_sem:
            continue
        rel = tp.relative_to(harbor_jobs_root)
        task_key = rel.parts[1] if len(rel.parts) > 2 else rel.parts[0]
        if "__" in task_key:
            task_key = task_key.rsplit("__", 1)[0]
        elif len(rel.parts) > 2 and "__" in rel.parts[2]:
            task_key = rel.parts[2].rsplit("__", 1)[0]
        task_arm_keys[task_key].append(seen_sem)

    cross_unique = 0
    cross_shared = 0
    jaccards: list[float] = []
    for _tk, arm_sets in task_arm_keys.items():
        if len(arm_sets) < 2:
            continue
        freq = Counter(k for s in arm_sets for k in s)
        cross_unique += len(freq)
        cross_shared += sum(1 for _, c in freq.items() if c >= 2)
        for i in range(len(arm_sets)):
            for j in range(i + 1, len(arm_sets)):
                u = len(arm_sets[i] | arm_sets[j])
                if u > 0:
                    jaccards.append(len(arm_sets[i] & arm_sets[j]) / u)

    return {
        "transcripts": len(all_tr),
        "within_total_bash": within_total,
        "within_semantic_dups": within_sem_dups,
        "within_semantic_dup_pct": round(100.0 * within_sem_dups / max(1, within_total), 2),
        "within_test_build_total": within_test_build_total,
        "within_test_build_dups": within_test_build_dups,
        "within_test_build_dup_pct": round(100.0 * within_test_build_dups / max(1, within_test_build_total), 2),
        "cross_arm_unique_sem_keys": cross_unique,
        "cross_arm_shared_sem_keys": cross_shared,
        "cross_arm_shared_sem_pct": round(100.0 * cross_shared / max(1, cross_unique), 2),
        "cross_arm_mean_sem_jaccard": round(sum(jaccards) / max(1, len(jaccards)), 3),
    }


# ---------------------------------------------------------------------------
# 4. Re-Org as a ~200t `CODEOWNERS` / Topology Brick (Lens 2 Unlock #3)
# ---------------------------------------------------------------------------

def render_topology_brick(
    mode: TopologyMode,
    *,
    codeowners: dict[str, str],
    surgeon_id: str | None = None,
    architect_id: str | None = None,
) -> str:
    """Canonical <=200t Zone-0/Zone-1 ownership & topology brick for instant turn-boundary hot-reorg."""
    rules = {
        "4_EXPLORERS": "Isolation=G5 (no live code sharing); share ONLY tool-verified [tried]/[refuted] observations; execution decides (never vote).",
        "SURGEON_PREEMPT": f"Surgeon={surgeon_id or 'agent_surgeon'} holds exclusive preemption & is NEVER interrupted; peers pause edits on broken symbols until green Ring-1 land.",
        "ARCHITECT_PLUS_IMPL": f"Architect={architect_id or 'agent_arch'} freezes G2 interface stubs per wave; implementers work isolated in Ring 2 against frozen stubs.",
        "PEER_SUBSYSTEM": "Disjoint symbols (3A): G2 + kernel Channel 2 status; overlapping lines (3B): CODEOWNER holds pen, non-owner submits suggested diff at turn boundary.",
    }[mode]
    owners_lines = [f"  {sym} -> {owner}" for sym, owner in sorted(codeowners.items())]
    return (
        f"### SWARM TOPOLOGY & CODEOWNERS ({mode})\n"
        f"Policy: {rules}\n"
        "Owners:\n"
        + ("\n".join(owners_lines) if owners_lines else "  (earliest kernel-observed overlay owns symbol)")
        + "\n"
    )
