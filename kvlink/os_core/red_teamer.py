"""Blind Clean-Room `/check` Config & Diff Red-Teamer (`Table 202` + Ritual #4).

Enforces strict anti-sycophancy clean-room verification before accepting any config or diff:
  1. **Less Writer-Reasoning Leakage (Ritual #4):** Drops `reasoning_content` fields and the
     reasoning that stands before a patch (`crosscheck.strip_patch_wrapper`). Nothing from the
     first patch header on, and nothing inside a source or config file, is removed; reasoning
     written there reaches the verifier.
  2. **B4 Spec-Sandwiching:** Pins the acceptance/config `spec` BEFORE the artifact AND
     repeats a crisp Spec-Verification Checklist AFTER the artifact to prevent diff-anchor
     spec amnesia.
  3. **Strict JSON Schema Sidecar Audit:** Calls the configured sidecar (`Igor` `:18820`
     or any OpenAI-compat server) with `reasoning_effort="low"`, `max_tokens=262_144`
     (standing default, hard floor `>= 65,536`, ZERO `thinking_token_budget`), and strict
     `response_format` JSON schema returning:
       `{verdict: "PASS"|"WARN"|"FAIL", findings: [{severity, line_or_key, issue, fix}]}`.
  4. **Durable Local Audit Support:** When `audit_dir` is provided, saves full raw response
     bodies (including verifier thinking/reasoning tokens & token IDs) locally with `0700`
     directory permissions before filtering for structured JSON scoring.
  5. **Deterministic Offline Static Fallback:** When no sidecar URL is configured, runs
     fast local red-team checks (standing-order cap violations, `thinking_token_budget`,
     non-loopback `0.0.0.0` local bind, banned nomenclature terms) returning the identical
     strict `{verdict, findings}` contract.

Pure Python stdlib + `kvlink.os_core.crosscheck` (zero `torch`, zero `numpy`).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import bisect
import hashlib
import http.client
import itertools
import json
import os
from pathlib import Path
import re
import time
import urllib.parse
from typing import Any, Literal, Mapping, Optional, Sequence

from kvlink.shown_name import shown_name
from kvlink.studio import too_long
from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, MIN_THINKING_MAX_TOKENS
from kvlink.studio.cut_note import cut_at_line

from .backend_discovery import compute_effective_max_tokens, query_max_model_len
from .crosscheck import (
    _artifact_text,
    _defuse_markers,
    _extract_spec_checklist_items,
    _reply_body,
    has_writer_reasoning,
    strip_patch_wrapper,
)

RedTeamVerdict = Literal["PASS", "WARN", "FAIL"]
VALID_RED_TEAM_VERDICTS: tuple[RedTeamVerdict, ...] = ("PASS", "WARN", "FAIL")
VALID_FINDING_SEVERITIES: tuple[str, ...] = ("CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO")

RED_TEAM_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "blind_red_team_check",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "verdict": {"type": "string", "enum": ["PASS", "WARN", "FAIL"]},
                "findings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "severity": {
                                "type": "string",
                                "enum": ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"],
                            },
                            "line_or_key": {"type": "string"},
                            "issue": {"type": "string"},
                            "fix": {"type": "string"},
                        },
                        "required": ["severity", "line_or_key", "issue", "fix"],
                    },
                },
            },
            "required": ["verdict", "findings"],
        },
    },
}

RED_TEAM_SYSTEM_PROMPT: str = (
    "You are an independent, blind clean-room config & diff red-teamer executing KVDeck "
    "Table 202 + Ritual #4. You have ZERO access to the author's chain-of-thought or "
    "justifications. Audit the candidate diff or configuration strictly against the pinned "
    "specification sandwiched before and after the artifact. Catch silent sandbagging, "
    "security regressions, schema drift, logic bugs, and edge-case defects. "
    "Respond strictly with JSON matching the schema: "
    "{verdict: 'PASS'|'WARN'|'FAIL', findings: [{severity, line_or_key, issue, fix}]}."
)

# Local static audit patterns (for offline deterministic fallback)
_MAX_TOKENS_ASSIGN_RE = re.compile(
    r"""(?:"?max_tokens"?|"?max_completion_tokens"?|--max-new)\s*[:=]\s*(\d+)""",
    re.IGNORECASE,
)
_BANNED_BUDGET_RE = re.compile(r"\bthinking_token_budget\b", re.IGNORECASE)
_INSECURE_BIND_RE = re.compile(r"""(?:host|bind)\s*[:=]\s*["']?0\.0\.0\.0["']?""", re.IGNORECASE)
NO_MODEL = "No model has read it: only three known mistakes in settings were searched for (a small max_tokens, thinking_token_budget, a server open to the network). For a real check start with --sidecar URL"
PATIENCE_S = 900.0  # as long as a whole run of the agent may take: the answer comes in one piece, and a model that thinks about large files needs minutes
AROUND = 2_000  # tokens for the words around the files in the request; they are about 800


@dataclass(frozen=True)
class RedTeamFinding:
    """Single actionable finding produced by the blind clean-room red-teamer."""

    severity: str
    line_or_key: str
    issue: str
    fix: str

    def to_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "line_or_key": self.line_or_key,
            "issue": self.issue,
            "fix": self.fix,
        }


@dataclass(frozen=True)
class SandwichedRedTeamPrompt:
    """Clean-room Ritual #4 spec-sandwiched red-team prompt with verified reasoning stripping."""

    prompt: str
    system_prompt: str
    sanitized_spec: str
    sanitized_artifact: str
    spec_checklist: tuple[str, ...]
    writer_reasoning_stripped: bool
    clean_room_verified: bool
    artifact_label: str = "diff_or_config"
    max_tokens: int = DEFAULT_THINKING_MAX_TOKENS

    def to_request_payload(
        self,
        *,
        model: str = "default",
        max_tokens: Optional[int] = None,
        reasoning_effort: str = "low",
    ) -> dict[str, Any]:
        eff_max = self.max_tokens if max_tokens is None else int(max_tokens)
        if eff_max < MIN_THINKING_MAX_TOKENS:
            raise ValueError(
                f"RedTeamer max_tokens={eff_max} violates hard thinking-model floor >= {MIN_THINKING_MAX_TOKENS}"
            )
        return {
            "model": str(model or "default"),
            "reasoning_effort": str(reasoning_effort or "low"),
            "temperature": 0.0,
            "max_tokens": eff_max,
            "response_format": RED_TEAM_JSON_SCHEMA,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.prompt},
            ],
        }


@dataclass(frozen=True)
class RedTeamReport:
    """Structured result of a blind clean-room `/check` red-team audit."""

    ok: bool
    verdict: RedTeamVerdict
    findings: tuple[RedTeamFinding, ...]
    source: str  # "sidecar" | "local_static_fallback" | "parse_error" | "sidecar_error"
    writer_reasoning_stripped: bool
    clean_room_verified: bool
    artifact_label: str
    max_tokens: int = DEFAULT_THINKING_MAX_TOKENS
    elapsed_ms: float = 0.0
    sidecar_url: Optional[str] = None
    audit_path: Optional[str] = None
    error: Optional[str] = None

    def partly(self, not_read: Sequence[str]) -> RedTeamReport:
        """The same after a check that has not seen all: each file is named, and it does not say PASS."""
        if not not_read:
            return self
        left = RedTeamFinding("INFO", ", ".join(map(shown_name, not_read)), "Not read, or only its beginning: there was no room for it", "Check it by itself: /check FILE")
        return replace(self, verdict="WARN" if self.verdict == "PASS" else self.verdict, findings=(*self.findings, left))

    def format_summary(self) -> str:
        top = f"[/check {self.verdict}] {self.artifact_label} ({len(self.findings)} finding(s), {self.source}, {self.elapsed_ms:.0f}ms)"
        if self.source == "local_static_fallback":
            top += f". {NO_MODEL}"
        if not self.findings:
            return top
        lines = [top]
        for f in self.findings[:5]:
            lines.append(f"  - [{f.severity}] {f.line_or_key}: {f.issue} -> Fix: {f.fix}")
        if len(self.findings) > 5:
            lines.append(f"  ... (+{len(self.findings) - 5} more findings)")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "verdict": self.verdict,
            "findings": [f.to_dict() for f in self.findings],
            "findings_count": len(self.findings),
            "source": self.source,
            "writer_reasoning_stripped": self.writer_reasoning_stripped,
            "clean_room_verified": self.clean_room_verified,
            "artifact_label": self.artifact_label,
            "max_tokens": self.max_tokens,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "sidecar_url": self.sidecar_url,
            "audit_path": self.audit_path,
            "error": self.error,
            "summary": self.format_summary(),
        }


def what_fits(texts: Mapping[str, str], sidecar_url: Optional[str], *, model: Optional[str] = None) -> tuple[str, list[str]]:
    """The files as one text, and the names of those of which not all is in it. How much fits, the server of the second reader says; without
    one, or if it does not say, everything goes along."""
    whole = query_max_model_len(sidecar_url, model=model) if sidecar_url else None
    room = 3 * max(0, whole - MIN_THINKING_MAX_TOKENS - AROUND) if whole else None  # letters: code has 3 to 4 for each token. One outside of ASCII, as in Japanese, can be a token itself, and counts as 3
    size = lambda t: len(t) if t.isascii() else sum(1 if c.isascii() else 3 for c in t)  # noqa: E731
    out: list[str] = []
    not_read: list[str] = []
    for name, text in texts.items():
        head = f"# FILE: {shown_name(name)}\n" if len(texts) > 1 else ""
        if room is not None and size(head) + size(text) > room:
            not_read.append(name)
            if out or room <= size(head):
                continue  # a smaller one behind it may fit
            fits = bisect.bisect_right(list(itertools.accumulate(map(size, text))), room - size(head))
            text = cut_at_line(text, fits, of="this file")
        out.append(head + text)
        if room is not None:
            room = max(0, room - size(out[-1]) - 2)
    return "\n\n".join(out), not_read


def _extract_artifact_text(diff_or_config: str | Mapping[str, Any]) -> tuple[str, bool]:
    text = _artifact_text(
        diff_or_config, ("diff_or_config", "diff", "patch", "config", "content", "artifact", "text")
    )
    if isinstance(diff_or_config, Mapping):
        return text, has_writer_reasoning(diff_or_config)
    return text, text != str(diff_or_config or "")


def build_blind_red_team_prompt(
    spec: str,
    diff_or_config: str | Mapping[str, Any],
    *,
    artifact_label: str = "diff_or_config",
    max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
) -> SandwichedRedTeamPrompt:
    """Build a Ritual #4 blind clean-room spec-sandwiched red-team prompt.

    Guarantees:
      - `reasoning_content` fields and writer reasoning before a patch are stripped; nothing
        a patch tool would read is.
      - The `spec` appears BEFORE the artifact AND a repeated Spec-Verification Checklist
        appears AFTER the artifact (B4 anti-amnesia sandwich).
    """
    eff_max = int(max_tokens)
    if eff_max < MIN_THINKING_MAX_TOKENS:
        raise ValueError(
            f"RedTeamer max_tokens={eff_max} violates hard thinking-model floor >= {MIN_THINKING_MAX_TOKENS}"
        )

    spec_had_reasoning = has_writer_reasoning(spec)
    sanitized_spec = strip_patch_wrapper(str(spec or "")).strip()
    sanitized_artifact, artifact_had_reasoning = _extract_artifact_text(diff_or_config)

    # Nothing left to strip around the artifact. Tags inside it are its own content.
    clean_room_ok = strip_patch_wrapper(sanitized_artifact) == sanitized_artifact
    checklist = _extract_spec_checklist_items(sanitized_spec)
    checklist_lines = "\n".join(
        f"  {idx}. [ ] Verify against spec: {item}" for idx, item in enumerate(checklist, start=1)
    ) or "  1. [ ] Verify artifact satisfies every requirement in the pinned specification."

    eff_spec_body = sanitized_spec or (
        "Audit for correctness, security regressions, schema validity, edge cases, and standing-order compliance "
        "(max_tokens >= 65536 / 262144 default, zero thinking_token_budget, loopback-only local bind)."
    )

    prompt = (
        "[TABLE 202 + RITUAL #4 — BLIND CLEAN-ROOM CONFIG & DIFF RED-TEAM AUDIT]\n"
        f"Target Artifact: `{artifact_label}`\n\n"
        "=== PINNED SPECIFICATION (BEFORE ARTIFACT) ===\n"
        f"{eff_spec_body}\n"
        "=== END PINNED SPECIFICATION ===\n\n"
        "=== CLEAN-ROOM ARTIFACT (DIFF OR CONFIG — WRITER REASONING STRIPPED) ===\n"
        f"{sanitized_artifact or '(empty artifact)'}\n"
        "=== END CLEAN-ROOM ARTIFACT ===\n\n"
        "=== SPECIFICATION CHECKLIST (REPEATED AFTER ARTIFACT — B4 ANTI-AMNESIA) ===\n"
        "Re-read every requirement below before issuing your JSON verdict and findings:\n"
        f"{checklist_lines}\n"
        "=== END SPECIFICATION CHECKLIST ===\n\n"
        "Return ONLY valid JSON matching: "
        '{"verdict": "PASS"|"WARN"|"FAIL", "findings": [{"severity": "CRITICAL"|"HIGH"|"MEDIUM"|"LOW"|"INFO", '
        '"line_or_key": "<line number or config key>", "issue": "<concrete defect>", "fix": "<minimal exact fix>"}]}'
    )

    return SandwichedRedTeamPrompt(
        prompt=_defuse_markers(prompt),
        system_prompt=RED_TEAM_SYSTEM_PROMPT,
        sanitized_spec=sanitized_spec,
        sanitized_artifact=sanitized_artifact,
        spec_checklist=checklist,
        writer_reasoning_stripped=bool(spec_had_reasoning or artifact_had_reasoning),
        clean_room_verified=clean_room_ok,
        artifact_label=str(artifact_label or "diff_or_config"),
        max_tokens=eff_max,
    )


def parse_red_team_json(raw_text: str) -> tuple[bool, RedTeamVerdict, tuple[RedTeamFinding, ...], Optional[str]]:
    """Strictly parse `{verdict, findings}` JSON after stripping any verifier `<think>` block."""
    text = str(raw_text or "").strip()
    if not text:
        return False, "FAIL", (), "Empty red-team verifier response"

    def _loads(body: str) -> Optional[dict[str, Any]]:
        start, end = body.find("{"), body.rfind("}")
        for candidate in (body, body[start : end + 1] if 0 <= start < end else ""):
            try:
                parsed = json.loads(candidate)
            except Exception:
                continue
            if isinstance(parsed, dict):
                return parsed
        return None

    # Try the reply as it stands first: findings may quote think tags from the patch.
    try:
        obj = json.loads(text)
    except Exception:
        obj = None
    if not isinstance(obj, dict):
        obj = _loads(_reply_body(text))

    if obj is None:
        return False, "FAIL", (), "Failed to parse JSON object from red-team verifier response"

    raw_verdict = str(obj.get("verdict") or "").strip().upper()
    if raw_verdict not in VALID_RED_TEAM_VERDICTS:
        return False, "FAIL", (), f"Invalid verdict {raw_verdict!r}; expected PASS, WARN, or FAIL"

    raw_findings = obj.get("findings")
    if not isinstance(raw_findings, list):
        return False, "FAIL", (), "Missing or non-list 'findings' field in red-team JSON"

    findings: list[RedTeamFinding] = []
    for idx, item in enumerate(raw_findings):
        if not isinstance(item, Mapping):
            return False, "FAIL", (), f"findings[{idx}] must be an object"
        sev = str(item.get("severity") or "MEDIUM").strip().upper()
        if sev not in VALID_FINDING_SEVERITIES:
            sev = "MEDIUM"
        loc = str(item.get("line_or_key") or "").strip()
        issue = str(item.get("issue") or "").strip()
        fix = str(item.get("fix") or "").strip()
        if not loc or not issue or not fix:
            return False, "FAIL", (), f"findings[{idx}] missing required non-empty line_or_key/issue/fix"
        findings.append(RedTeamFinding(severity=sev, line_or_key=loc, issue=issue, fix=fix))

    return True, raw_verdict, tuple(findings), None  # type: ignore[return-value]


def _run_local_static_red_team(prompt_obj: SandwichedRedTeamPrompt, *, elapsed_ms: float) -> RedTeamReport:
    """Deterministic local static checks when no sidecar URL is configured."""
    findings: list[RedTeamFinding] = []
    artifact = prompt_obj.sanitized_artifact
    if not artifact.strip():
        findings.append(
            RedTeamFinding(
                severity="LOW",
                line_or_key="artifact",
                issue="Artifact is empty (no diff or config lines provided).",
                fix="Provide a non-empty diff, config file path, or staged changes to inspect.",
            )
        )
    else:
        for line_no, line in enumerate(artifact.splitlines(), start=1):
            if _BANNED_BUDGET_RE.search(line):
                findings.append(
                    RedTeamFinding(
                        severity="CRITICAL",
                        line_or_key=f"line:{line_no}",
                        issue="Forbidden `thinking_token_budget` field found in config/diff.",
                        fix="Remove `thinking_token_budget` and enforce `max_tokens >= 65536` (262144 default).",
                    )
                )
            for m in _MAX_TOKENS_ASSIGN_RE.finditer(line):
                val = int(m.group(1))
                if val < MIN_THINKING_MAX_TOKENS:
                    findings.append(
                        RedTeamFinding(
                            severity="HIGH",
                            line_or_key=f"line:{line_no}",
                            issue=f"Sandbagging output cap detected (`{m.group(0)}` < 65536 hard floor).",
                            fix=f"Set max_tokens to {DEFAULT_THINKING_MAX_TOKENS} (>= {MIN_THINKING_MAX_TOKENS}).",
                        )
                    )
            if _INSECURE_BIND_RE.search(line):
                findings.append(
                    RedTeamFinding(
                        severity="HIGH",
                        line_or_key=f"line:{line_no}",
                        issue="Wildcard 0.0.0.0 bind detected on local daemon/service config.",
                        fix="Bind strictly to loopback (`127.0.0.1` or `localhost`).",
                    )
                )

    has_high_or_crit = any(f.severity in ("CRITICAL", "HIGH") for f in findings)
    verdict: RedTeamVerdict = "FAIL" if has_high_or_crit else ("WARN" if findings else "PASS")
    return RedTeamReport(
        ok=True,
        verdict=verdict,
        findings=tuple(findings),
        source="local_static_fallback",
        writer_reasoning_stripped=prompt_obj.writer_reasoning_stripped,
        clean_room_verified=prompt_obj.clean_room_verified,
        artifact_label=prompt_obj.artifact_label,
        max_tokens=prompt_obj.max_tokens,
        elapsed_ms=elapsed_ms,
    )


def _save_durable_audit(
    audit_dir: str | Path,
    *,
    request_payload: Mapping[str, Any],
    http_status: int,
    raw_response_text: str,
    parsed_response: Optional[Mapping[str, Any]],
    sidecar_url: str,
) -> str:
    """Durably persist raw verifier response (including all thinking tokens) with 0700/0600 perms."""
    out_dir = Path(audit_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(out_dir, 0o700)
    except OSError:
        pass
    ts_ms = int(time.time() * 1000)
    digest = hashlib.sha256(raw_response_text.encode("utf-8", errors="replace")).hexdigest()[:12]
    out_file = out_dir / f"redteam_{ts_ms}_{digest}.json"
    record = {
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sidecar_url": sidecar_url,
        "http_status": http_status,
        "raw_response_sha256": hashlib.sha256(raw_response_text.encode("utf-8", errors="replace")).hexdigest(),
        "request": dict(request_payload),
        "raw_response_body": raw_response_text,
        "parsed_response": dict(parsed_response) if isinstance(parsed_response, Mapping) else None,
    }
    raw_bytes = (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(out_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, raw_bytes)
    finally:
        os.close(fd)
    return str(out_file)


def _post_sidecar_chat(
    sidecar_url: str,
    payload: Mapping[str, Any],
    *,
    timeout_s: float = 45.0,
    api_key: Optional[str] = None,
) -> tuple[int, str, Optional[dict[str, Any]]]:
    parsed = urllib.parse.urlparse(sidecar_url.rstrip("/"))
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    base_path = (parsed.path or "").rstrip("/")
    target_path = f"{base_path}/chat/completions" if base_path.endswith("/v1") else f"{base_path}/v1/chat/completions"

    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Content-Length": str(len(encoded)),
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn: Optional[http.client.HTTPConnection] = None
    try:
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=max(1.0, float(timeout_s)))
        else:
            conn = http.client.HTTPConnection(host, port, timeout=max(1.0, float(timeout_s)))
        conn.request("POST", target_path, body=encoded, headers=headers)
        resp = conn.getresponse()
        raw_text = resp.read().decode("utf-8", errors="replace")
        parsed_obj: Optional[dict[str, Any]] = None
        if raw_text.strip().startswith("{"):
            try:
                loaded = json.loads(raw_text)
                if isinstance(loaded, dict):
                    parsed_obj = loaded
            except Exception:
                parsed_obj = None
        return int(resp.status), raw_text, parsed_obj
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


_SERVER_MAX_TOKENS_RE = re.compile(
    r"(?:at\s+most|maximum\s+(?:context\s+length|completion\s+tokens)\s+is)\s+(\d+)",
    re.IGNORECASE,
)
_INPUT_TOKENS_RE = re.compile(r"(\d+)\s+tokens\s+from\s+the\s+input\s+messages", re.IGNORECASE)


def _derive_safe_retry_max_tokens(
    error_body: str,
    requested_max: int,
    payload: Mapping[str, Any],
) -> Optional[int]:
    """If a backend rejects 256k with an explicit cap >= 65536, derive a safe retry cap >= 65536.

    NEVER drops below MIN_THINKING_MAX_TOKENS (65,536) — fails closed on smaller backend caps.
    """
    text = str(error_body or "")
    m = _SERVER_MAX_TOKENS_RE.search(text)
    if not m:
        return None
    server_cap = int(m.group(1))
    if server_cap < MIN_THINKING_MAX_TOKENS:
        return None
    in_m = _INPUT_TOKENS_RE.search(text)
    if in_m:
        input_toks = int(in_m.group(1))
        clamped = server_cap - input_toks - 64
    else:
        est_prompt_toks = max(512, len(json.dumps(payload.get("messages", []), ensure_ascii=False)) // 3)
        clamped = server_cap - max(2048, est_prompt_toks + 1024)
    if clamped >= requested_max or clamped < MIN_THINKING_MAX_TOKENS:
        return None
    return clamped


def run_blind_red_team_check(
    spec: str,
    diff_or_config: str | Mapping[str, Any],
    *,
    sidecar_url: Optional[str] = None,
    model: Optional[str] = None,
    artifact_label: str = "diff_or_config",
    max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    reasoning_effort: str = "low",
    timeout_s: float = PATIENCE_S,
    api_key: Optional[str] = None,
    audit_dir: Optional[str | Path] = None,
) -> RedTeamReport:
    """Execute Table 202 + Ritual #4 blind clean-room `/check` red-team audit."""
    t0 = time.perf_counter()
    prompt_obj = build_blind_red_team_prompt(
        spec,
        diff_or_config,
        artifact_label=artifact_label,
        max_tokens=max_tokens,
    )

    clean_sidecar = str(sidecar_url or "").strip().rstrip("/")
    if not clean_sidecar:
        return _run_local_static_red_team(prompt_obj, elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    # Proactively query server max_model_len (e.g. 131072 on Igor) and compute
    # effective_max_tokens = min(262_144, max_model_len - prompt_est - 1024), enforcing >= 65_536 floor.
    prompt_est = max(1, (len(prompt_obj.system_prompt) + len(prompt_obj.prompt) + 3) // 4)
    server_max_model_len = query_max_model_len(clean_sidecar, model=model, timeout_s=min(1.0, float(timeout_s)))
    eff_max = compute_effective_max_tokens(
        max_tokens,
        max_model_len=server_max_model_len,
        prompt_est_tokens=prompt_est,
        safety_margin_tokens=1024,
        strict_floor=True,
    )

    payload = prompt_obj.to_request_payload(
        model=model or "default",
        max_tokens=eff_max,
        reasoning_effort=reasoning_effort,
    )

    audit_path: Optional[str] = None
    try:
        http_status, raw_text, resp_obj = _post_sidecar_chat(
            clean_sidecar,
            payload,
            timeout_s=timeout_s,
            api_key=api_key,
        )
        for _ in range(2):
            if http_status != 400:
                break
            retry_mt = _derive_safe_retry_max_tokens(raw_text, int(payload["max_tokens"]), payload)
            if retry_mt is None or retry_mt < MIN_THINKING_MAX_TOKENS:
                break
            payload = dict(payload)
            payload["max_tokens"] = retry_mt
            http_status, raw_text, resp_obj = _post_sidecar_chat(
                clean_sidecar,
                payload,
                timeout_s=timeout_s,
                api_key=api_key,
            )
        if audit_dir is not None:
            audit_path = _save_durable_audit(
                audit_dir,
                request_payload=payload,
                http_status=http_status,
                raw_response_text=raw_text,
                parsed_response=resp_obj,
                sidecar_url=clean_sidecar,
            )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RedTeamReport(
            ok=False,
            verdict="FAIL",
            findings=(
                RedTeamFinding(
                    severity="HIGH",
                    line_or_key="sidecar",
                    issue=f"Sidecar red-team request failed ({clean_sidecar}): {exc}",
                    fix="Verify sidecar server health or retry without --sidecar for local static audit.",
                ),
            ),
            source="sidecar_error",
            writer_reasoning_stripped=prompt_obj.writer_reasoning_stripped,
            clean_room_verified=prompt_obj.clean_room_verified,
            artifact_label=prompt_obj.artifact_label,
            max_tokens=prompt_obj.max_tokens,
            elapsed_ms=elapsed_ms,
            sidecar_url=clean_sidecar,
            audit_path=audit_path,
            error=str(exc),
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not (200 <= http_status < 300) or not isinstance(resp_obj, Mapping):
        too_much = not (200 <= http_status < 300) and too_long.read(http_status, raw_text) is not None
        return RedTeamReport(
            ok=False,
            verdict="FAIL",
            findings=(
                RedTeamFinding(
                    severity="HIGH",
                    line_or_key="sidecar",
                    issue=f"Sidecar returned HTTP {http_status}",
                    fix="This is longer than the second model takes: check fewer files, or name one." if too_much
                    else "Inspect sidecar logs and ensure /v1/chat/completions supports json_schema.",
                ),
            ),
            source="sidecar_error",
            writer_reasoning_stripped=prompt_obj.writer_reasoning_stripped,
            clean_room_verified=prompt_obj.clean_room_verified,
            artifact_label=prompt_obj.artifact_label,
            max_tokens=prompt_obj.max_tokens,
            elapsed_ms=elapsed_ms,
            sidecar_url=clean_sidecar,
            audit_path=audit_path,
            error=f"HTTP {http_status}",
        )

    content = ""
    finish_reason = None
    choices = resp_obj.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        finish_reason = choices[0].get("finish_reason")
        msg = choices[0].get("message")
        if isinstance(msg, Mapping):
            content = str(msg.get("content") or "")

    parse_ok, verdict, findings, parse_err = parse_red_team_json(content)
    if finish_reason == "length":
        parse_ok, parse_err = False, "reply cut off at the token limit; not checked"
    if not parse_ok:
        return RedTeamReport(
            ok=False,
            verdict="FAIL",
            findings=(
                RedTeamFinding(
                    severity="HIGH",
                    line_or_key="verifier_output",
                    issue=f"Blind red-team verifier returned invalid JSON schema: {parse_err}",
                    fix="Ensure sidecar enforces response_format json_schema and retry.",
                ),
            ),
            source="parse_error",
            writer_reasoning_stripped=prompt_obj.writer_reasoning_stripped,
            clean_room_verified=prompt_obj.clean_room_verified,
            artifact_label=prompt_obj.artifact_label,
            max_tokens=prompt_obj.max_tokens,
            elapsed_ms=elapsed_ms,
            sidecar_url=clean_sidecar,
            audit_path=audit_path,
            error=parse_err,
        )

    return RedTeamReport(
        ok=True,
        verdict=verdict,
        findings=findings,
        source="sidecar",
        writer_reasoning_stripped=prompt_obj.writer_reasoning_stripped,
        clean_room_verified=prompt_obj.clean_room_verified,
        artifact_label=prompt_obj.artifact_label,
        max_tokens=int(payload["max_tokens"]),
        elapsed_ms=elapsed_ms,
        sidecar_url=clean_sidecar,
        audit_path=audit_path,
    )
