"""Table 191 Fail-Closed Invalid-Brick Unmount Guard (Security & Co-Activation Safety Law).

Empirical basis (Table 191 — Simultaneous 4-Organ Co-Activation Gate):
  Zero-filling or wrong-key decoding a `4k` QSA `.kvb` brick leaves `K = 0` tokens
  in the attention prefix, creating a silent uniform `exp(0) = 1` softmax attention
  sink that bleeds into simultaneous Vision (`PlatoKey-VL` / ViT) and Direct Neural
  Audio (`PlatoEar`) organs.

Mandatory Runtime Invariant:
  Whenever a `.kvb` / `.kvb3` brick fails schema/integrity validation, `Keyed-2R` key
  verification, or payload decoding, the runtime MUST fail closed and UNMOUNT cleanly:
    - `seq_len == 0` (NEVER leave a zeroed placeholder span mounted)
    - Remove from active mounted bricks (`brick_id not in active_bricks`)
    - Clear any staged KV handle AND any staged 30-layer GDN recurrent handle
    - NEVER zero-fill QSA (`zero_fill_qsa_fallback == False` always)

Standing Rules:
  - Pure Python stdlib + `kvlink.kvb_format` (zero eager `torch` or `numpy` imports).
  - Constant-time HMAC comparison (`hmac.compare_digest`) for `Keyed-2R` verification.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Optional, Sequence

from kvlink.kvb_format import (
    KvbFormatError,
    KvbIdentity,
    KvbIdentityError,
    KvbSectionKind,
    read_kvb3,
)

_QSA_SECTION_KINDS = frozenset(
    (int(KvbSectionKind.ATTN_K), int(KvbSectionKind.ATTN_V), int(KvbSectionKind.ATTN_KV_GROUP))
)

TABLE191_POLICY_ID = "table191_fail_closed_unmount"

REASON_MISSING_ARTIFACT = "MISSING_ARTIFACT"
REASON_CORRUPT_SCHEMA = "CORRUPT_SCHEMA"
REASON_INTEGRITY_MISMATCH = "INTEGRITY_MISMATCH"
REASON_KEYED_2R_MISSING_KEY = "KEYED_2R_MISSING_KEY"
REASON_KEYED_2R_KEY_MISMATCH = "KEYED_2R_KEY_MISMATCH"
REASON_ZERO_FILLED_QSA_FORBIDDEN = "ZERO_FILLED_QSA_FORBIDDEN"
REASON_DECODE_FAILED = "DECODE_FAILED"
REASON_BACKEND_REJECTED = "BACKEND_REJECTED"


def _coerce_bytes(val: bytes | bytearray | memoryview | str) -> bytes:
    if isinstance(val, (bytes, bytearray)):
        return bytes(val)
    if isinstance(val, memoryview):
        return val.tobytes()
    return str(val).encode("utf-8")


def compute_keyed_2r_mac(
    payload_digest: bytes | str,
    key: bytes | str,
    *,
    brick_id: str = "",
) -> str:
    """Compute a deterministic HMAC-SHA256 `Keyed-2R` verification tag for a `.kvb` brick."""
    key_bytes = _coerce_bytes(key)
    if not key_bytes:
        raise ValueError("Keyed-2R key must be non-empty")
    digest_bytes = _coerce_bytes(payload_digest)
    msg = f"kvdeck:keyed2r:v1:{str(brick_id).strip()}:".encode("utf-8") + digest_bytes
    return hmac.new(key_bytes, msg, hashlib.sha256).hexdigest()


def verify_keyed_2r_key(
    payload_digest: bytes | str,
    *,
    expected_mac: str,
    provided_key: bytes | str | None,
    brick_id: str = "",
) -> tuple[bool, str]:
    """Verify a `Keyed-2R` brick key in constant time (never accepts missing or wrong keys)."""
    exp = str(expected_mac or "").strip().lower()
    if not exp:
        return False, REASON_CORRUPT_SCHEMA
    if provided_key is None:
        return False, REASON_KEYED_2R_MISSING_KEY
    key_bytes = _coerce_bytes(provided_key)
    if not key_bytes:
        return False, REASON_KEYED_2R_MISSING_KEY
    actual = compute_keyed_2r_mac(payload_digest, key_bytes, brick_id=brick_id)
    if not hmac.compare_digest(actual, exp):
        return False, REASON_KEYED_2R_KEY_MISMATCH
    return True, "OK"


def is_zero_filled_qsa_payload(payload: Any) -> bool:
    """Return True if a QSA payload buffer or sequence is empty or all-zero (Table 191 sink hazard)."""
    if payload is None:
        return True
    if isinstance(payload, (bytes, bytearray, memoryview)):
        raw = bytes(payload)
        if not raw:
            return True
        return not any(raw)
    if isinstance(payload, Mapping):
        # Support structured dict payloads such as {"k": ..., "v": ...} or {"qsa_k": ..., "qsa_v": ...}
        qsa_fields = [
            payload[k]
            for k in ("qsa_k", "qsa_v", "k", "v", "qsa", "payload")
            if k in payload and payload[k] is not None
        ]
        if not qsa_fields:
            return False
        return any(is_zero_filled_qsa_payload(item) for item in qsa_fields)
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
        if len(payload) == 0:
            return True
        has_nonzero = False
        for item in payload:
            if isinstance(item, (list, tuple, bytes, bytearray, memoryview)):
                if not is_zero_filled_qsa_payload(item):
                    has_nonzero = True
                    break
            else:
                try:
                    if float(item) != 0.0:
                        has_nonzero = True
                        break
                except (TypeError, ValueError):
                    has_nonzero = True
                    break
        return not has_nonzero
    return False


@dataclass(frozen=True)
class BrickMountVerificationResult:
    """Structured receipt from a fail-closed `.kvb` verification & mount operation."""

    ok: bool
    brick_id: str
    seq_len: int
    unmounted: bool
    zero_fill_qsa_fallback: bool = False
    staged_kv_handle_cleared: bool = False
    staged_gdn_handle_cleared: bool = False
    keyed_2r_verified: bool = False
    payload_sha256: Optional[str] = None
    reason_code: Optional[str] = None
    error: Optional[str] = None
    policy: str = TABLE191_POLICY_ID
    timestamp_s: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.zero_fill_qsa_fallback:
            raise ValueError("Table 191 invariant violation: zero_fill_qsa_fallback must NEVER be True")
        if not self.ok and self.seq_len != 0:
            raise ValueError(
                f"Table 191 invariant violation: failed/unmounted brick must have seq_len==0, got {self.seq_len}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "brick_id": self.brick_id,
            "seq_len": int(self.seq_len),
            "unmounted": bool(self.unmounted),
            "zero_fill_qsa_fallback": False,
            "staged_kv_handle_cleared": bool(self.staged_kv_handle_cleared),
            "staged_gdn_handle_cleared": bool(self.staged_gdn_handle_cleared),
            "keyed_2r_verified": bool(self.keyed_2r_verified),
            "payload_sha256": self.payload_sha256,
            "reason_code": self.reason_code,
            "error": self.error,
            "policy": self.policy,
            "timestamp_s": round(float(self.timestamp_s), 4),
        }


class FailClosedBrickMountGuard:
    """Enforces the Table 191 Fail-Closed Invalid-Brick Unmount Rule across Studio & Chimera.

    Tracks active mounted `.kvb` bricks alongside any staged KV and 30-layer GDN
    handles. Any schema/integrity error, `Keyed-2R` key mismatch, decode failure,
    or zero-filled QSA buffer triggers an atomic unmount (`seq_len = 0`), removing
    the brick from active mounts and clearing every staged KV/GDN handle.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_bricks: dict[str, dict[str, Any]] = {}
        self._staged_kv_handles: dict[str, Any] = {}
        self._staged_gdn_handles: dict[str, Any] = {}
        self._unmount_audit_log: list[dict[str, Any]] = []

    @property
    def active_brick_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._active_bricks.keys())

    @property
    def total_mounted_seq_len(self) -> int:
        with self._lock:
            return sum(int(entry.get("seq_len", 0)) for entry in self._active_bricks.values())

    def get_active_brick(self, brick_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            entry = self._active_bricks.get(str(brick_id))
            return dict(entry) if entry is not None else None

    def has_staged_handles(self, brick_id: str) -> bool:
        with self._lock:
            bid = str(brick_id)
            return bid in self._staged_kv_handles or bid in self._staged_gdn_handles

    def stage_handles(
        self,
        brick_id: str,
        *,
        kv_handle: Any = None,
        gdn_handle: Any = None,
    ) -> None:
        """Record staged KV and/or 30-layer GDN handles so fail-closed teardown clears both."""
        bid = str(brick_id or "").strip()
        if not bid:
            raise ValueError("brick_id must be non-empty")
        with self._lock:
            if kv_handle is not None:
                self._staged_kv_handles[bid] = kv_handle
            if gdn_handle is not None:
                self._staged_gdn_handles[bid] = gdn_handle

    def force_unmount(
        self,
        brick_id: str,
        *,
        reason_code: str,
        error: str,
        evict_fn: Optional[Callable[[str], Any]] = None,
    ) -> BrickMountVerificationResult:
        """Fail-closed unmount: remove active mount, set seq_len=0, clear staged KV & GDN handles."""
        bid = str(brick_id or "").strip()
        with self._lock:
            self._active_bricks.pop(bid, None)
            self._staged_kv_handles.pop(bid, None)
            self._staged_gdn_handles.pop(bid, None)
            if evict_fn is not None:
                try:
                    evict_fn(bid)
                except Exception:
                    pass
            receipt = BrickMountVerificationResult(
                ok=False,
                brick_id=bid,
                seq_len=0,
                unmounted=True,
                zero_fill_qsa_fallback=False,
                staged_kv_handle_cleared=True,
                staged_gdn_handle_cleared=True,
                keyed_2r_verified=False,
                payload_sha256=None,
                reason_code=str(reason_code),
                error=str(error),
            )
            self._unmount_audit_log.append(receipt.to_dict())
            if len(self._unmount_audit_log) > 128:
                del self._unmount_audit_log[:-128]
            return receipt

    def unmount(
        self,
        brick_id: str,
        *,
        reason: str = "explicit_unmount",
        evict_fn: Optional[Callable[[str], Any]] = None,
    ) -> dict[str, Any]:
        """Explicitly unmount a brick cleanly (`seq_len = 0`) and clear staged KV/GDN handles."""
        bid = str(brick_id or "").strip()
        with self._lock:
            was_mounted = bid in self._active_bricks
            self._active_bricks.pop(bid, None)
            had_kv = self._staged_kv_handles.pop(bid, None) is not None
            had_gdn = self._staged_gdn_handles.pop(bid, None) is not None
            if evict_fn is not None:
                try:
                    evict_fn(bid)
                except Exception:
                    pass
            return {
                "ok": True,
                "brick_id": bid,
                "was_mounted": was_mounted,
                "unmounted": True,
                "seq_len": 0,
                "zero_fill_qsa_fallback": False,
                "staged_kv_handle_cleared": True,
                "staged_gdn_handle_cleared": True,
                "had_staged_kv_handle": had_kv,
                "had_staged_gdn_handle": had_gdn,
                "reason": str(reason),
                "total_mounted_seq_len": self.total_mounted_seq_len,
            }

    def verify_and_mount(
        self,
        brick_id: str,
        *,
        kvb_path: str | Path | None = None,
        qsa_payload: Any = None,
        seq_len: Optional[int] = None,
        expected_identity: Optional[KvbIdentity] = None,
        require_identity: bool = False,
        keyed_2r_expected_mac: Optional[str] = None,
        keyed_2r_key: bytes | str | None = None,
        require_keyed_2r: bool = False,
        staged_kv_handle: Any = None,
        staged_gdn_handle: Any = None,
        decode_fn: Optional[Callable[[dict[str, Any]], Any]] = None,
        evict_fn: Optional[Callable[[str], Any]] = None,
    ) -> BrickMountVerificationResult:
        """Verify `.kvb` schema/integrity + `Keyed-2R` key + decode; unmount cleanly on ANY failure."""
        bid = str(brick_id or "").strip()
        if not bid:
            return self.force_unmount(
                "<empty>",
                reason_code=REASON_CORRUPT_SCHEMA,
                error="brick_id must be non-empty",
                evict_fn=evict_fn,
            )

        if staged_kv_handle is not None or staged_gdn_handle is not None:
            self.stage_handles(bid, kv_handle=staged_kv_handle, gdn_handle=staged_gdn_handle)

        eff_seq_len = 0
        payload_digest = ""
        brick_format = "kvb3"
        decoded_obj: Any = None

        # 1. Container schema & section CRC/hash verification
        if kvb_path is not None:
            kp = Path(kvb_path)
            if not kp.is_file():
                return self.force_unmount(
                    bid,
                    reason_code=REASON_MISSING_ARTIFACT,
                    error=f"KVB artifact not found: {kp}",
                    evict_fn=evict_fn,
                )
            try:
                brick = read_kvb3(
                    kp,
                    expected_identity=expected_identity,
                    verify_sections=True,
                    require_identity=require_identity,
                )
            except KvbIdentityError as exc:
                return self.force_unmount(
                    bid,
                    reason_code=REASON_INTEGRITY_MISMATCH,
                    error=f"KVB3 identity verification failed: {exc}",
                    evict_fn=evict_fn,
                )
            except (KvbFormatError, OSError, ValueError) as exc:
                return self.force_unmount(
                    bid,
                    reason_code=REASON_CORRUPT_SCHEMA,
                    error=f"KVB3 schema/integrity verification failed: {exc}",
                    evict_fn=evict_fn,
                )

            eff_seq_len = int(brick.superblock.n_tokens)
            if eff_seq_len <= 0:
                return self.force_unmount(
                    bid,
                    reason_code=REASON_CORRUPT_SCHEMA,
                    error=f"KVB3 brick {bid!r} declares non-positive n_tokens={eff_seq_len}",
                    evict_fn=evict_fn,
                )
            if not brick.sections:
                return self.force_unmount(
                    bid,
                    reason_code=REASON_CORRUPT_SCHEMA,
                    error=f"KVB3 brick {bid!r} contains zero sections",
                    evict_fn=evict_fn,
                )
            # Table 191 guard: reject zero-filled QSA KV sections (K=0 creates a uniform softmax sink!)
            qsa_sections = [
                sec for sec in brick.sections if int(sec.kind) in _QSA_SECTION_KINDS
            ]
            for sec in qsa_sections:
                if is_zero_filled_qsa_payload(sec.payload):
                    return self.force_unmount(
                        bid,
                        reason_code=REASON_ZERO_FILLED_QSA_FORBIDDEN,
                        error=(
                            f"Table 191 fail-closed unmount: KVB3 brick {bid!r} contains zero-filled "
                            f"QSA section (kind={sec.kind}, layer={sec.layer})"
                        ),
                        evict_fn=evict_fn,
                    )
            payload_digest = brick.superblock.payload_hash.hex()
            decoded_obj = brick
        elif qsa_payload is not None:
            brick_format = "kvb_memory"
            eff_seq_len = int(seq_len or 0)
            if eff_seq_len <= 0:
                return self.force_unmount(
                    bid,
                    reason_code=REASON_CORRUPT_SCHEMA,
                    error=f"Brick {bid!r} requires positive seq_len > 0, got {eff_seq_len}",
                    evict_fn=evict_fn,
                )
            if is_zero_filled_qsa_payload(qsa_payload):
                return self.force_unmount(
                    bid,
                    reason_code=REASON_ZERO_FILLED_QSA_FORBIDDEN,
                    error=(
                        f"Table 191 fail-closed unmount: brick {bid!r} QSA payload is zero-filled "
                        "(zero-filled QSA fallback is strictly forbidden)"
                    ),
                    evict_fn=evict_fn,
                )
            if isinstance(qsa_payload, (bytes, bytearray, memoryview)):
                payload_digest = hashlib.sha256(bytes(qsa_payload)).hexdigest()
            else:
                payload_digest = hashlib.sha256(repr(qsa_payload).encode("utf-8")).hexdigest()
            decoded_obj = qsa_payload
        else:
            return self.force_unmount(
                bid,
                reason_code=REASON_CORRUPT_SCHEMA,
                error=f"Brick {bid!r} provided neither kvb_path nor qsa_payload",
                evict_fn=evict_fn,
            )

        # 2. Keyed-2R key verification (fail-closed -> unmount, NEVER wrong-key decode or zero-fill!)
        keyed_2r_verified = False
        if require_keyed_2r or keyed_2r_expected_mac is not None:
            if not keyed_2r_expected_mac:
                return self.force_unmount(
                    bid,
                    reason_code=REASON_CORRUPT_SCHEMA,
                    error=f"Brick {bid!r} requires Keyed-2R verification but expected MAC is missing",
                    evict_fn=evict_fn,
                )
            key_ok, key_reason = verify_keyed_2r_key(
                payload_digest,
                expected_mac=keyed_2r_expected_mac,
                provided_key=keyed_2r_key,
                brick_id=bid,
            )
            if not key_ok:
                return self.force_unmount(
                    bid,
                    reason_code=key_reason,
                    error=f"Table 191 fail-closed unmount: Keyed-2R key verification failed ({key_reason}) for brick {bid!r}",
                    evict_fn=evict_fn,
                )
            keyed_2r_verified = True

        # 3. Optional decode hook (fail-closed on exception, ok=False, or zero-filled decoded QSA)
        if decode_fn is not None:
            try:
                dec = decode_fn(
                    {
                        "brick_id": bid,
                        "seq_len": eff_seq_len,
                        "payload_sha256": payload_digest,
                        "brick": decoded_obj,
                        "keyed_2r_verified": keyed_2r_verified,
                    }
                )
            except Exception as exc:
                return self.force_unmount(
                    bid,
                    reason_code=REASON_DECODE_FAILED,
                    error=f"Table 191 fail-closed unmount: brick {bid!r} decode failed: {exc}",
                    evict_fn=evict_fn,
                )
            if dec is None:
                return self.force_unmount(
                    bid,
                    reason_code=REASON_DECODE_FAILED,
                    error=f"Table 191 fail-closed unmount: brick {bid!r} decode returned None",
                    evict_fn=evict_fn,
                )
            if isinstance(dec, Mapping):
                if dec.get("ok") is False:
                    return self.force_unmount(
                        bid,
                        reason_code=REASON_DECODE_FAILED,
                        error=str(dec.get("error") or f"Brick {bid!r} decode rejected"),
                        evict_fn=evict_fn,
                    )
                if dec.get("zero_filled") or is_zero_filled_qsa_payload(dec):
                    return self.force_unmount(
                        bid,
                        reason_code=REASON_ZERO_FILLED_QSA_FORBIDDEN,
                        error=f"Table 191 fail-closed unmount: brick {bid!r} decoded to zero-filled QSA",
                        evict_fn=evict_fn,
                    )
            elif is_zero_filled_qsa_payload(dec):
                return self.force_unmount(
                    bid,
                    reason_code=REASON_ZERO_FILLED_QSA_FORBIDDEN,
                    error=f"Table 191 fail-closed unmount: brick {bid!r} decoded to zero-filled QSA",
                    evict_fn=evict_fn,
                )

        # 4. Commit active mount cleanly
        with self._lock:
            self._active_bricks[bid] = {
                "brick_id": bid,
                "seq_len": eff_seq_len,
                "format": brick_format,
                "kvb_path": str(kvb_path) if kvb_path is not None else None,
                "payload_sha256": payload_digest,
                "keyed_2r_verified": keyed_2r_verified,
                "mounted_at_s": round(time.time(), 4),
            }
            return BrickMountVerificationResult(
                ok=True,
                brick_id=bid,
                seq_len=eff_seq_len,
                unmounted=False,
                zero_fill_qsa_fallback=False,
                staged_kv_handle_cleared=False,
                staged_gdn_handle_cleared=False,
                keyed_2r_verified=keyed_2r_verified,
                payload_sha256=payload_digest,
                reason_code=None,
                error=None,
            )

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "policy": TABLE191_POLICY_ID,
                "zero_fill_qsa_allowed": False,
                "active_brick_ids": list(self._active_bricks.keys()),
                "active_brick_count": len(self._active_bricks),
                "total_mounted_seq_len": self.total_mounted_seq_len,
                "staged_kv_handles_count": len(self._staged_kv_handles),
                "staged_gdn_handles_count": len(self._staged_gdn_handles),
                "unmount_count": len(self._unmount_audit_log),
                "last_unmount": dict(self._unmount_audit_log[-1]) if self._unmount_audit_log else None,
            }


__all__ = [
    "TABLE191_POLICY_ID",
    "REASON_MISSING_ARTIFACT",
    "REASON_CORRUPT_SCHEMA",
    "REASON_INTEGRITY_MISMATCH",
    "REASON_KEYED_2R_MISSING_KEY",
    "REASON_KEYED_2R_KEY_MISMATCH",
    "REASON_ZERO_FILLED_QSA_FORBIDDEN",
    "REASON_DECODE_FAILED",
    "REASON_BACKEND_REJECTED",
    "compute_keyed_2r_mac",
    "verify_keyed_2r_key",
    "is_zero_filled_qsa_payload",
    "BrickMountVerificationResult",
    "FailClosedBrickMountGuard",
]
