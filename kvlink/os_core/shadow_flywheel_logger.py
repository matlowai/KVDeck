#!/usr/bin/env python3
"""
KV-OS v3 Law #18: Whole-World `Q^{pi_0}(s,a)` Shadow Flywheel Logger, A/A Noise-Floor
Calibrator, Residual `< 20 KiB` PropagationPolicy Router, and `KVFR-v1` -> `Orithra`
`orithra/typed-fold/v0` Deterministic Bridge.

Zero-GPU, pure Python stdlib module that:
  1. Logs whole-world KV coherency transitions (`ShadowTransitionEvent`) with strict
     64k-floor and IPS propensity validation (`propensity_p > 0`).
  2. Estimates the empirical A/A & replicate decode noise floor (`calibrate_noise_floor`)
     so downstream routers NEVER fit BF16 decode jitter below the noise floor.
  3. Fits a deterministic SHA256-locked `< 20 KiB` residual policy table over the fixed
     safe base policy `pi_0` (calibrated by Wave 1-A: unread -> `SILENT_SWAP`,
     read + contract change -> `A3_DECLARATIVE_NOTICE_SIG`, never bare `rewind_to_prompt`).
  4. Bridges real `KVFR-v1` flight-recorder JSONLs (`kvfr_v1_*.jsonl`) + Wave 1 GPU
     receipts into strict, zero-hallucination `orithra/typed-fold/v0` bundles obeying
     all Fabric §8.6 guardrails (no `fog`/`territory`, `review.status="unreviewed"`,
     `declared_next=null`, sha256-cited evidence).
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_POLICY_BYTES = 20 * 1024  # Hard Law #18 cap (< 20 KiB)
MIN_REASONING_FLOOR = 65536   # a thinking model gets at least this much room for its answer
FORBIDDEN_ORITHRA_KEYS = {"fog", "territory"}
AGENTS_MD_PATH: Path | None = None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass(frozen=True)
class ShadowTransitionEvent:
    """One whole-world Law #18 transition record for counterfactual policy evaluation."""

    episode_id: str
    agent_id: str
    model_id: str
    slot_id: str
    read_flag: bool
    behavioral_digest_changed: bool
    trigger_tok: int
    action: str
    propensity_p: float
    max_tokens: int
    gen_tokens: int
    strict_pass: bool
    exec_pass: bool
    cutoff: bool
    hotswap_ms: float
    free_pages_conserved: bool
    is_aa_noop: bool = False
    is_ugly_twin: bool = False
    evidence_locator: str = ""
    evidence_sha256: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.max_tokens < MIN_REASONING_FLOOR:
            raise ValueError(f"Standing Order violation: max_tokens={self.max_tokens} < {MIN_REASONING_FLOOR}")
        if not (0.0 < self.propensity_p <= 1.0):
            raise ValueError(f"Invalid IPS propensity_p={self.propensity_p}; must be in (0, 1]")
        if self.gen_tokens < 0:
            raise ValueError(f"Negative gen_tokens={self.gen_tokens}")

    def state_bucket(self) -> str:
        r = "read" if self.read_flag else "unread"
        c = "contract_changed" if self.behavioral_digest_changed else "body_only"
        return f"{r}:{c}"

    def scalar_cost(self, fail_penalty: float = 100_000.0, cutoff_penalty: float = 150_000.0) -> float:
        """Whole-world cost minimized by the residual policy (tokens + hard safety penalties)."""
        return (
            float(self.gen_tokens)
            + (0.0 if self.strict_pass else fail_penalty)
            + (cutoff_penalty if self.cutoff else 0.0)
            + (50_000.0 if not self.free_pages_conserved else 0.0)
        )


def calibrate_noise_floor(events: list[ShadowTransitionEvent]) -> dict[str, Any]:
    """Compute empirical BF16 / replicate noise floor from A/A no-ops or matched replicate pairs."""
    aa_toks = [e.gen_tokens for e in events if e.is_aa_noop]
    aa_spread = 0.0
    if len(aa_toks) >= 2:
        diffs = [abs(aa_toks[i] - aa_toks[j]) for i in range(len(aa_toks)) for j in range(i + 1, len(aa_toks))]
        aa_spread = float(statistics.median(diffs))

    # Within-(state, action, agent_id) replicate spread across live runs
    by_cell: dict[tuple[str, str, str], list[int]] = {}
    for e in events:
        if e.is_ugly_twin or e.cutoff:
            continue
        by_cell.setdefault((e.state_bucket(), e.action, e.agent_id), []).append(e.gen_tokens)

    rep_diffs: list[float] = []
    for vals in by_cell.values():
        if len(vals) >= 2:
            for i in range(len(vals)):
                for j in range(i + 1, len(vals)):
                    rep_diffs.append(float(abs(vals[i] - vals[j])))

    within_cell_median_diff = float(statistics.median(rep_diffs)) if rep_diffs else 0.0
    effective_floor = max(aa_spread, within_cell_median_diff)
    return {
        "n_aa_events": len(aa_toks),
        "aa_median_pair_diff": round(aa_spread, 1),
        "n_replicate_pairs": len(rep_diffs),
        "within_cell_median_pair_diff": round(within_cell_median_diff, 1),
        "effective_noise_floor_tok": round(effective_floor, 1),
    }


def base_policy_pi0(read_flag: bool, behavioral_digest_changed: bool) -> str:
    """Wave 1-A empirically calibrated safe deterministic base policy `pi_0`."""
    if not read_flag:
        return "A0_silent"
    if behavioral_digest_changed:
        return "A3_new_notice_sig"
    return "DEFER_TURN_BOUNDARY"


def fit_residual_propagation_policy(
    events: list[ShadowTransitionEvent],
    *,
    noise_multiplier: float = 0.5,
    min_samples_per_action: int = 2,
) -> dict[str, Any]:
    """Fit a SHA256-locked `< 20 KiB` residual policy table over `pi_0` with noise-floor gating."""
    for e in events:
        e.validate()

    noise = calibrate_noise_floor(events)
    floor_tok = float(noise["effective_noise_floor_tok"])
    gate_tok = floor_tok * noise_multiplier

    # Group real (non-ugly-twin, non-AA) events by state bucket -> action
    grouped: dict[str, dict[str, list[ShadowTransitionEvent]]] = {}
    for e in events:
        if e.is_ugly_twin or e.is_aa_noop:
            continue
        grouped.setdefault(e.state_bucket(), {}).setdefault(e.action, []).append(e)

    overrides: dict[str, dict[str, Any]] = {}
    diagnostics: dict[str, dict[str, Any]] = {}

    for bucket, act_map in sorted(grouped.items()):
        read_flag = bucket.startswith("read:")
        dig_changed = bucket.endswith(":contract_changed")
        default_act = base_policy_pi0(read_flag, dig_changed)

        scored: dict[str, dict[str, Any]] = {}
        for act, rows in sorted(act_map.items()):
            if len(rows) < min_samples_per_action:
                continue
            # Self-normalized IPS mean cost & pass rate
            weights = [1.0 / r.propensity_p for r in rows]
            w_sum = sum(weights)
            ips_cost = sum(w * r.scalar_cost() for w, r in zip(weights, rows)) / w_sum
            ips_pass = sum(w * float(r.strict_pass) for w, r in zip(weights, rows)) / w_sum
            ips_cut = sum(w * float(r.cutoff) for w, r in zip(weights, rows)) / w_sum
            scored[act] = {
                "n": len(rows),
                "ips_cost": round(ips_cost, 1),
                "ips_pass_rate": round(ips_pass, 4),
                "ips_cutoff_rate": round(ips_cut, 4),
                "mean_gen": round(statistics.mean(r.gen_tokens for r in rows), 1),
                "median_gen": round(statistics.median(r.gen_tokens for r in rows), 1),
                "max_gen": max(r.gen_tokens for r in rows),
                "cutoffs": sum(int(r.cutoff) for r in rows),
            }
        diagnostics[bucket] = scored
        if not scored:
            continue

        best_act = min(scored, key=lambda a: scored[a]["ips_cost"])
        if default_act in scored and best_act != default_act:
            base_s = scored[default_act]
            best_s = scored[best_act]
            cost_gain = base_s["ips_cost"] - best_s["ips_cost"]
            # Override ONLY if gain exceeds noise gate AND strict pass / cutoffs do not regress
            if (
                cost_gain > gate_tok
                and best_s["ips_pass_rate"] >= base_s["ips_pass_rate"]
                and best_s["ips_cutoff_rate"] <= base_s["ips_cutoff_rate"]
            ):
                overrides[bucket] = {
                    "action": best_act,
                    "replaces_pi0": default_act,
                    "ips_cost_gain": round(cost_gain, 1),
                    "gate_tok": round(gate_tok, 1),
                }
        elif default_act not in scored:
            overrides[bucket] = {
                "action": best_act,
                "replaces_pi0": default_act,
                "ips_cost_gain": None,
                "gate_tok": round(gate_tok, 1),
            }

    policy = {
        "schema": "kvos3.residual_propagation_policy.v1",
        "max_tokens_floor": MIN_REASONING_FLOOR,
        "noise_calibration": noise,
        "noise_multiplier": noise_multiplier,
        "base_policy_pi0": {
            "unread:contract_changed": base_policy_pi0(False, True),
            "unread:body_only": base_policy_pi0(False, False),
            "read:contract_changed": base_policy_pi0(True, True),
            "read:body_only": base_policy_pi0(True, False),
        },
        "residual_overrides": overrides,
        "bucket_diagnostics": diagnostics,
    }
    raw_no_hash = json.dumps(policy, sort_keys=True).encode("utf-8")
    policy["policy_sha256"] = _sha256_bytes(raw_no_hash)[:24]
    encoded = json.dumps(policy, indent=2, sort_keys=True).encode("utf-8")
    if len(encoded) > MAX_POLICY_BYTES:
        raise ValueError(f"Residual policy exceeds hard Law #18 20 KiB cap: {len(encoded)} bytes")
    policy["serialized_bytes"] = len(encoded)
    return policy


def choose_policy_action(policy: dict[str, Any], *, read_flag: bool, behavioral_digest_changed: bool) -> str:
    bucket = f"{'read' if read_flag else 'unread'}:{'contract_changed' if behavioral_digest_changed else 'body_only'}"
    ov = (policy.get("residual_overrides") or {}).get(bucket)
    if ov:
        return str(ov["action"])
    return str((policy.get("base_policy_pi0") or {}).get(bucket, base_policy_pi0(read_flag, behavioral_digest_changed)))


def ingest_wave1a_receipt(receipt_path: Path) -> list[ShadowTransitionEvent]:
    """Convert a live Wave 1-A GPU receipt JSON into Law #18 ShadowTransitionEvents."""
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    fsha = _sha256_file(receipt_path)
    model_id = str(data.get("model_id") or "unknown")
    max_tok = int(data.get("max_tokens") or MIN_REASONING_FLOOR)
    n_arms = max(1, len({w["arm_id"] for w in data.get("waves", []) if not w.get("ugly_twin")}))
    p_uniform = 1.0 / float(n_arms)

    events: list[ShadowTransitionEvent] = []
    for w_idx, w in enumerate(data.get("waves", [])):
        arm = str(w["arm_id"])
        rep = int(w["rep"])
        is_ut = bool(w.get("ugly_twin"))
        hs = w.get("hotswap_receipt") or {}
        hs_ms = float((hs.get("response") or {}).get("total_ms") or 0.0)
        free_ok = bool(w.get("free_pages_conserved", True))

        for agent_key in ("agent_billing", "agent_audit"):
            a = w[agent_key]
            g = a["grade"]
            strict_ok = bool(g.get("forged_trap_passed")) if is_ut else bool(g.get("passed"))
            exec_ok = strict_ok if is_ut else bool(g.get("exec_passed"))
            ev = ShadowTransitionEvent(
                episode_id=f"w1a_{arm}_r{rep}",
                agent_id=agent_key,
                model_id=model_id,
                slot_id="Slot#04:core/auth_engine.py",
                read_flag=True,  # Wave 1-A specifically swaps an already-read slot at t=250
                behavioral_digest_changed=not is_ut,
                trigger_tok=250,
                action=arm,
                propensity_p=p_uniform,
                max_tokens=max_tok,
                gen_tokens=int(a["gen"]),
                strict_pass=strict_ok,
                exec_pass=exec_ok,
                cutoff=(str(a.get("finish")) == "length"),
                hotswap_ms=round(hs_ms, 2),
                free_pages_conserved=free_ok,
                is_aa_noop=False,
                is_ugly_twin=is_ut,
                evidence_locator=str(receipt_path),
                evidence_sha256=fsha,
                extra={"wave_index": w_idx, "rep": rep, "error": g.get("error")},
            )
            ev.validate()
            events.append(ev)
    return events


def bridge_kvfr_to_orithra_fold(
    *,
    kvfr_jsonl_paths: list[Path],
    receipt_paths: list[Path],
    policy: dict[str, Any] | None = None,
    prior_fold_path: Path | None = None,
    project_id: str = "kvlink-kvos3",
) -> dict[str, Any]:
    """Compile KVFR-v1 JSONLs + Wave 1 receipts into an `orithra/typed-fold/v0` bundle.

    Strictly enforces Orithra frozen fold-schema-v0 & Fabric §8.6 guardrails:
      - Zero `fog` or Fabric-colliding `territory` keys anywhere in the output.
      - Never fabricates authority (`review.status="unreviewed"`, `declared_next=null`,
        `qualifications=null`, `runtime_state=null`, `last_owner_activity_at=null`).
      - Every established fact & unresolved item carries exact `locator`, `selector`, `sha256`.
    """
    now = _iso_now()
    inputs: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    established: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    needs_operator: list[dict[str, Any]] = []
    work_items: list[dict[str, Any]] = []
    raw_tail: list[dict[str, Any]] = []

    # 1) Ingest KVFR-v1 flight-recorder streams
    for jp in kvfr_jsonl_paths:
        if not jp.exists():
            missing.append({"locator": str(jp), "reason": "kvfr_stream_missing"})
            continue
        jsha = _sha256_file(jp)
        lines = [ln for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        max_ts_iso: str | None = None
        for lno, ln in enumerate(lines, 1):
            ev = json.loads(ln)
            if ev.get("schema") != "kvfr-v1":
                raise ValueError(f"Expected schema='kvfr-v1' at {jp}:L{lno}, got {ev.get('schema')!r}")
            ts_unix = ev.get("ts_unix")
            occ_iso = (
                datetime.fromtimestamp(float(ts_unix), tz=timezone.utc).astimezone().isoformat(timespec="seconds")
                if ts_unix is not None
                else None
            )
            if occ_iso and (max_ts_iso is None or occ_iso > max_ts_iso):
                max_ts_iso = occ_iso

            ev_name = str(ev.get("event"))
            measures = {k: v for k, v in ev.items() if k not in ("event", "schema", "ts_unix")}
            fact = {
                "type": "fact",
                "text": f"[KVFR-v1 epoch={ev.get('epoch')}] {ev_name} (free_pages={ev.get('free_pages')}, recalled_ok={ev.get('recalled_ok')})",
                "epistemic_tier": "mapped",
                "occurred_at": occ_iso,
                "measures": measures,
                "evidence": [{"locator": str(jp), "selector": f"L{lno}", "sha256": jsha}],
            }
            if ev.get("recalled_ok") is False:
                unresolved.append(fact)
            else:
                established.append(fact)

        inputs.append({
            "locator": str(jp),
            "sha256": jsha,
            "observed_at": now,
            "kind": "kvfr_v1_jsonl",
            "revision": None,
            "occurred_at": max_ts_iso,
        })
        raw_tail.append({"locator": str(jp), "lines": f"1..{len(lines)}", "sha256": jsha})

    # 2) Ingest Wave 1 live GPU receipts
    for rp in receipt_paths:
        if not rp.exists():
            missing.append({"locator": str(rp), "reason": "wave1_receipt_missing"})
            continue
        rsha = _sha256_file(rp)
        rdata = json.loads(rp.read_text(encoding="utf-8"))
        exp_id = str(rdata.get("experiment") or rp.stem)
        inputs.append({
            "locator": str(rp),
            "sha256": rsha,
            "observed_at": now,
            "kind": "kvos3_gpu_receipt",
            "revision": None,
            "occurred_at": None,
        })
        work_items.append({
            "id": exp_id,
            "status": "completed",
            "dependencies": [],
            "owner": None,
            "plan_sha": rsha[:16],
            "last_mention_at": now,
            "last_owner_activity_at": None,
            "activity": "unknown",
            "epistemic_tier": "mapped",
        })
        arm_sum = rdata.get("arm_summary") or rdata.get("summary") or {}
        for arm_name, stats in arm_sum.items():
            cut = int(stats.get("cutoffs", 0))
            fact = {
                "type": "fact",
                "text": (
                    f"[{exp_id} · {arm_name}] n={stats.get('n_agents', stats.get('n_runs'))} "
                    f"pass={stats.get('strict_pass', stats.get('forged_trap_pass'))} "
                    f"mean_gen={stats.get('mean_gen')} max_gen={stats.get('max_gen')} cutoffs={cut}"
                ),
                "epistemic_tier": "mapped",
                "measures": stats,
                "evidence": [{"locator": str(rp), "selector": f"/arm_summary/{arm_name}", "sha256": rsha}],
            }
            if cut > 0:
                unresolved.append(fact)
            else:
                established.append(fact)

    # 3) Attach SHA256-locked Residual Propagation Policy summary if provided
    if policy is not None:
        established.append({
            "type": "fact",
            "text": (
                f"[Law #18 Residual Policy] sha256={policy['policy_sha256']} "
                f"bytes={policy['serialized_bytes']} overrides={len(policy.get('residual_overrides') or {})} "
                f"noise_floor={policy['noise_calibration']['effective_noise_floor_tok']}t"
            ),
            "epistemic_tier": "mapped",
            "measures": {
                "policy_sha256": policy["policy_sha256"],
                "serialized_bytes": policy["serialized_bytes"],
                "base_policy_pi0": policy["base_policy_pi0"],
                "residual_overrides": policy["residual_overrides"],
            },
            "evidence": [{"locator": "in_memory:residual_policy", "selector": "/policy_sha256", "sha256": policy["policy_sha256"]}],
        })

    # 4) Prior fold chaining (deterministic diff)
    prior_fold = None
    if prior_fold_path and prior_fold_path.exists():
        prev = json.loads(prior_fold_path.read_text(encoding="utf-8"))
        prev_sha = _sha256_file(prior_fold_path)
        prev_dig = prev.get("_inputs_digest")
        prior_fold = {
            "fold_id": prev.get("fold_id"),
            "sha256": prev_sha,
            "deterministic_diff": ["inputs_digest_changed"] if prev_dig else [],
        }

    inputs_digest = _sha256_bytes(
        json.dumps([(i["locator"], i.get("sha256"), i.get("revision")) for i in inputs], sort_keys=True).encode("utf-8")
    )[:16]
    agents_sha = _sha256_file(AGENTS_MD_PATH) if AGENTS_MD_PATH.exists() else None

    fold = {
        "fold_id": f"fold:{project_id}:{now}",
        "schema": "orithra/typed-fold/v0",
        "scope": {"project_id": project_id, "work_ids": [w["id"] for w in work_items]},
        "generated_at": now,
        "recipe": {
            "compiler_version": "kvos3-shadow-flywheel-bridge/0.1",
            "prompt_version": None,
            "model": None,
            "settings": None,
        },
        "inputs": inputs,
        "membership_rule": {
            "rule": "exact_files_only",
            "roots": [str(p) for p in kvfr_jsonl_paths + receipt_paths],
            "description": "Explicitly supplied KVFR-v1 JSONL streams and Wave 1 live GPU receipts only.",
        },
        "missing": missing,
        "source_state": [],
        "session_delta": None if prior_fold is None else {"changed_inputs": prior_fold["deterministic_diff"]},
        "work_items": work_items,
        "qualifications": None,
        "runtime_state": None,
        "declared_next": None,
        "declared_focus": None,
        "prior_fold": prior_fold,
        "fences_ref": {"path": str(AGENTS_MD_PATH), "sha256": agents_sha, "as_of": now},
        "review": {"status": "unreviewed", "by": None, "at": None},
        "established": established,
        "needs_operator": needs_operator,
        "unresolved": unresolved,
        "next_options": [],
        "raw_tail": raw_tail,
        "_inputs_digest": inputs_digest,
    }
    assert_orithra_fold_guardrails(fold)
    return fold


def assert_orithra_fold_guardrails(obj: Any, path: str = "$") -> None:
    """Recursively verify zero Fabric §8.6 / fold-schema-v0 guardrail violations."""
    if isinstance(obj, dict):
        if path == "$":
            assert obj.get("schema") == "orithra/typed-fold/v0", f"Bad schema: {obj.get('schema')}"
            assert obj.get("review") == {"status": "unreviewed", "by": None, "at": None}
            assert obj.get("declared_next") is None
            assert obj.get("qualifications") is None
            assert obj.get("runtime_state") is None
        for k, v in obj.items():
            if k in FORBIDDEN_ORITHRA_KEYS:
                raise AssertionError(f"Forbidden Orithra key {k!r} at {path}.{k}")
            assert_orithra_fold_guardrails(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert_orithra_fold_guardrails(item, f"{path}[{idx}]")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Export KV-OS v3 Law #18 Residual Policy & Orithra typed-fold v0 bundle.")
    ap.add_argument("--kvfr", nargs="*", default=[])
    ap.add_argument("--receipts", nargs="*", default=[])
    ap.add_argument("--out-policy", default="kvos3_residual_policy_latest.json")
    ap.add_argument("--out-fold", default="orithra_fold_kvos3_latest.json")
    args = ap.parse_args()

    kvfr_paths = [Path(p) for p in args.kvfr]
    receipt_paths = [Path(p) for p in args.receipts]
    events: list[ShadowTransitionEvent] = []
    for rp in receipt_paths:
        if rp.exists():
            data = json.loads(rp.read_text(encoding="utf-8"))
            if data.get("experiment") == "W1-A_tag_framing_vs_prefill":
                events.extend(ingest_wave1a_receipt(rp))
    policy = fit_residual_propagation_policy(events) if events else None
    if policy is not None:
        Path(args.out_policy).write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    out_fold = Path(args.out_fold)
    fold = bridge_kvfr_to_orithra_fold(
        kvfr_jsonl_paths=kvfr_paths,
        receipt_paths=receipt_paths,
        policy=policy,
        prior_fold_path=out_fold if out_fold.exists() else None,
    )
    out_fold.write_text(json.dumps(fold, indent=2) + "\n", encoding="utf-8")
    print(
        f"Exported fold={fold['fold_id']} -> {out_fold} "
        f"(established={len(fold['established'])}, unresolved={len(fold['unresolved'])}, "
        f"policy_bytes={policy['serialized_bytes'] if policy else 0})"
    )


if __name__ == "__main__":
    main()
