# Clean-Room Engineering, License Firewalls & Software Attribution

> **License:** `KVDeck` (`matlowai/KVDeck`) is released under **Apache-2.0**. All code, schemas, prompts, tests, and open organ checkpoints in this repository are authored independently under Apache-2.0 with strict license-firewall hygiene.

---

## 1. Strict One-Way Clean-Room Policy

When studying external open-source ecosystems with incompatible copyleft, source-available, or non-commercial licenses (**AGPL-3.0**, **FSL-1.1**, **CC-BY-NC**), `KVDeck` enforces a strict **one-way clean-room firewall**:

1. **Zero copied code, schemas, prompts, CSS, or assets:** No source files, serialized prompt templates, database schemas, or binary assets from copyleft or non-commercial projects are copied, translated, or vendored into `KVDeck`.
2. **Concepts & failure-mode lessons only:** Only high-level architectural ideas and empirical failure-mode observations are studied and re-designed from first principles on top of `KVDeck`'s `.kvcore/` and KV-as-RAM primitives.
3. **Permissive dependency hygiene:** Core Tier-0 `KVDeck` (`kvdeck chat`, `kvlink.studio`, `kvlink.os_core`, `kvlink.chimera`) runs on pure Python stdlib with zero third-party runtime dependencies.

---

## 2. External Software Reference Attributions & Firewalls

| External Project | License | Firewall / Attribution Scope |
|---|---|---|
| **`Pasta-Devs/Marinara-Engine`** | **AGPL-3.0** *(strict clean-room firewall — zero code copied)* | Conceptual inspiration for: (1) 3-stage batched JSON sidecar orchestration (`pre` / `parallel` / `post`) with bounded turn lookback, (2) swipe-anchored committed state snapshots separating mutable turn state from immutable prefix memory, (3) 60-second setup-questionnaire compilation into structured world/persona profiles, and (4) explicit epistemic audience isolation (re-architected in `KVDeck` as per-character `.kvb` memory decks and `CallerView` guardrails). |
| **`SillyTavern/SillyTavern`** | **AGPL-3.0** *(strict clean-room firewall — zero code copied)* | Empirical failure-mode analysis of sliding-depth prompt injections, offset-0 lorebook splicing, and retroactive `minDepth` regex rewrites that invalidate LLM prefix KV caches — motivating `KVDeck`'s append-only immutable `.kvcore/` prefix assembly. |
| **`badlogic/pi-mono` (`pi-coding-agent`)** | **MIT** *(reference attribution & interop)* | Conceptual and workflow reference for lightweight terminal coding agent ergonomics, RPC side-by-side comparison interoperability (`pi_extension/`, `coding_ab.py` optional `pi_cli` lane), and progressive tool UX. `KVDeck`'s `kvdeck chat` and `kvlink.os_core` are independent Python stdlib implementations under Apache-2.0. |
| **Mid-Stream Phase-Switched Decoding** *(community discussion, `Robot1me`)* | Concept | Conceptual inspiration for switching `T=0.0` grammar-constrained state decoding to `T=1.0` prose decoding on the same live KV / recurrent state without re-prefill. |
| **Non-Commercial & Source-Available Ecosystems (`CC-BY-NC`, `FSL-1.1`)** | **CC-BY-NC / FSL-1.1** *(strict clean-room firewall)* | Excluded from `KVDeck` dependencies, training/shipping weights, and runtime assets. All shipped `MATLOWAI/*` organs (`PlatoEar (MOSS-0.6B → Qwen4-35B)`, `PlatoKey (Qwen4-35B → MiniMax-H3)`, `Duplex-JEPA`, `SteerSpeech`) and `KVDeck` code remain cleanly Apache-2.0. |

---

## 3. Related Scientific Provenance

For the timestamped independent scientific convergence timeline (`Project Chimera` / `PlatoEar (MOSS-0.6B → Qwen4-35B)` alongside `Skydive Duo` `arXiv:2612.27098`), see [`docs/CONVERGENCE_AND_ATTRIBUTION.md`](CONVERGENCE_AND_ATTRIBUTION.md).
