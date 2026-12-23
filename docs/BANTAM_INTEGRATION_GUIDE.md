# KVLink × BantamFactory Integration Guide (`v0.4-bantam-alpha`)

> **One-page progressive adoption kit for multi-agent swarm orchestrators.**
> Pure-Python CPU control plane (zero eager `torch` imports) with a loopback HTTP/MCP daemon boundary (`kvdeckd`), designed so BantamFactory adopts KVLink in **3 incremental steps** without rewriting its scheduler or coupling to Python internals.

---

## Step 1 — Any OpenAI-Compatible Backend Today (0 Custom Engine Needed)

Drop directly into BantamFactory's existing swarm loop (works with OpenAI, Anthropic, vLLM, llama.cpp, SGLang, or Flare):

1. **Sub-ms Cosmetic vs. Semantic Edit Gating (`FastASTCoWGuard` + 3-Hash `behavioral_digest`):**
   - `0.59 ms` CPU, `100%` cosmetic skip (`9.96×` faster than live prefix-cache invalidation).
   - 3-hash per-symbol digest (`D_sig`, `D_contract`, `D_body`) classifies edits into `COSMETIC_SILENT`, `BODY_UNKNOWN`, `CONTRACT_BEHAVIORAL`, or `SIGNATURE_BREAKING`.
2. **Clean-Room Verification (`kvlink/os_core/crosscheck.py` + `bwrap` execution grounding):**
   - Hard-strips writer `<think>`, `reasoning_content`, and narrative justifications before verifier admission (cures `+9.26 pp` sycophancy).
   - Step-0 Post-Diff Spec Sandwich (`100%` anti-amnesia) + `bwrap`-sandboxed `pytest` execution grounding (`max_tokens=262_144` standing default; `65_536` hard floor for thinking models).
3. **Zero-Bleed Swarm Memory & `<0.5 ms` Triage (`.kvcore/` + `B10` + `decide_batch()`):**
   - `100%` current-truth recall / `0%` stale bleed verified through **`PI Depth 50`** via hard cascading tombstones + verbatim temporal-anchor pinning (`ISO` timestamps, git SHAs, paths/line ranges, ports/thresholds).
   - `0.44 ms` vectorized `HippocampalIndex.decide_batch()` System-1 triage (`256d` FP16 MRL + VoE margin dead-zone) and `AutoRouterV2` `l3_plus_hippo_micro_brick` prose rescue.

```python
from kvlink.os_core.behavioral_digest import classify_file_change, compute_file_digest
from kvlink.os_core.crosscheck import build_sandwiched_crosscheck_prompt, parse_crosscheck_rubric
from kvlink.studio import (
    AutoRouterV2, FastASTCoWGuard, HippocampalIndex, create_core,
)

# 1) FastAST-CoW diff gate (skip cache bust on cosmetic edits; alert on contract/signature breaks)
guard = FastASTCoWGuard()
guard.seed("app/auth.py", old_src)
cow = guard.check_edit("app/auth.py", new_src)  # cosmetic=True -> silent swap (0 cache invalidation)
impact = classify_file_change(compute_file_digest("app/auth.py", old_src),
                              compute_file_digest("app/auth.py", new_src))

# 2) Clean-room verifier prompt (strips writer <think>/rationale + pins Post-Diff Spec Sandwich)
xc = build_sandwiched_crosscheck_prompt(
    issue_spec="Reject tokens with ttl <= 0 and preserve verify_session() return keys.",
    candidate_diff=writer_response_dict,        # <think> & reasoning_content hard-stripped!
    repo_name="bantam-worker",
    affected_symbols=list(impact["symbol_changes"]),
)
req_payload = xc.to_request_payload(model="your-verifier-model")  # enforces max_tokens=262_144
# Execute verifier + bwrap pytest -> rubric = parse_crosscheck_rubric(verifier_text)

# 3) Hard-tombstone .kvcore/ update + 0.44 ms decide_batch() next-swarm triage
core, idx = create_core("bantam_swarm"), HippocampalIndex()
core.supersede_event(
    target="app/auth.py",
    change_summary="2026-12-17 commit 51a641d: enforce ttl > 0 on :8188 in app/auth.py:42",
    brick_id="auth_rev_2",
    surprise_kind="verified_edit",              # grounded-surprise firewall
    hippocampal_index=idx,
    stale_file_path="app/auth.py",              # methylates prior brick + cascades tombstones
)
idx.register_brick("auth_rev_2", file_paths=["app/auth.py"], sigreg_embedding=brick_vec_256d)
triage = idx.decide_batch(next_query_vecs_256d, mode="rank", matryoshka_dim=256, margin_floor=0.047)
# Or let AutoRouterV2 rescue prose abstentions automatically into `l3_plus_hippo_micro_brick`:
router = AutoRouterV2(hippocampal_index=idx, hippo_margin_floor=0.047, hippo_matryoshka_dim=256)
route = router.route_document_and_query(doc_text, query=task_q, hippo_query_vector=q_vec_256d)
```

---

## Step 2 — Private `Qwen4` / Flare Lab Physical VRAM Sharing (Zero Python Coupling)

Point BantamFactory's worker pool at **`kvdeckd`** (`127.0.0.1:18740`) over plain HTTP/JSON or MCP (`KVDeckMemoryMCPServer`) — the swarm stays 100% decoupled from KVLink internals:

- **Zero-Duplicate Physical `.kvb` Sharing:** C8 swarms mount one physical copy of shared repo bricks in VRAM (`0` leaks verified under `1.704×` LRU oversubscription).
- **Unified Recurrent Composition (`jepa_gdn_ortho_sym_norm`):** Composes `K=4` and `K=8` bricks up to **`4.52M` hierarchical views** inside a `16,384`-page cap, guarded by `recommend_hive_scout_width()` (`K=8 → K=4` automatic step-down on disjoint corpora).
- **`A9-Prod` Keystone Attention + GDN Damping:** Relevance-gated `Keystone-AutoBoost` (`mode="gated_autoboost"`, `psi_target=0.80`, `tau_gate=0.05`, `b_cap=5.0`) + `gdn_damping_gamma=0.50` + `assert_bos_in_rest_slice()` BOS-in-`R` sink guard (plus optional Bayram `head_exempt_mask` and `PRISM-V` `v_scale_k`).

```bash
# Start loopback daemon fronting Flare/Qwen4 (never exposes a LAN socket)
kvdeckd --workspace /path/to/repo --port 18740 \
  --backend http://127.0.0.1:18091 --model qwen4-35b-a3b
# (or: kvdeckd ...; --backend-url is accepted as an alias)
```

```python
from kvlink.keystone_kvb import KeystoneKVBConfig, assert_bos_in_rest_slice

# A9-Prod config passed over HTTP via POST /v1/kvdeck/mount (and transparent Flare proxy):
#   POST http://127.0.0.1:18740/v1/kvdeck/prepare_turn   -> Two-plane prompt
#   POST http://127.0.0.1:18740/v1/kvdeck/tool_before    -> FastAST-CoW & pytest memoizer check
#   POST http://127.0.0.1:18740/v1/kvdeck/tool_after     -> Methylation / tombstone sync
#   POST http://127.0.0.1:18740/v1/kvdeck/mount          -> Files to watch (text; no .kvb is joined yet)
#   POST http://127.0.0.1:18740/v1/kvdeck/flare/v1/chat/completions  -> OpenAI-compatible proxy
a9_cfg = KeystoneKVBConfig(
    mode="gated_autoboost", psi_target=0.80, eps_carry=0.05,
    tau_gate=0.05, b_cap=5.0, gdn_damping_gamma=0.50, anchor_slice_name="issue_spec",
)
assert_bos_in_rest_slice(k_spans=(53, 512), r_spans=(0, 53), primer_len=53)  # BOS stays in R!
```

---

## Step 3 — Executable Learning Loop (Grounded Consolidation Only)

Turn swarm failures and verified wins into persistent, non-bloating `.kvcore/` memory across runs:

- **`Obstruction→Pivot` Scars:** Record concise dead-end → pivot lessons after rollbacks/failures (`-26.3% / -21.4%` thinking tokens on subsequent attempts, `p < 0.03`).
- **`STC-SHY-30R` Grounded-Surprise Firewall:** Routine exploratory turns stay `provisional` (expire on `sweep_decayed_tags()`). Consolidation fires **strictly** on grounded outcomes (`pytest_flip`, `crosscheck_reject`, `semantic_ast_break`, `obstruction_pivot_scar`, `do_not_revert`, `verified_edit`) — ungrounded LLM self-ratings raise `ValueError`.
- **`REALM` Post-Retrieval Reconsolidation + SHY Sleep:** `reconsolidate_on_recall()` refreshes verified memories with bounded diminishing-returns salience (`apply_homeostatic_sleep_downscaling()` maintains mean salience `1.0`, bounded Gini, `100%` verbatim anchor survival) while refusing methylated bricks and tombstoned events.

```python
from kvlink.studio import (
    capture_tagged_events_on_surprise, reconsolidate_on_recall,
    save_checkpoint, sweep_decayed_tags, tag_provisional_event,
)

# Tag provisional worker attempt -> capture ONLY after bwrap pytest / clean-room verdict!
tag_provisional_event(
    core, turn_id=1, event_id="ev_fix_1", brick_id="auth_rev_2",
    event_target="app/auth.py",
    change_summary="2026-12-17 commit 51a641d: guard ttl<=0 in app/auth.py:42",
    dead_ends_rejected=["Obstruction: silent ttl=0 clamp -> Pivot: raise ValueError"],
    ttl_wraps=3,
)
capture_tagged_events_on_surprise(core, "ev_fix_1", surprise_kind="pytest_flip")  # grounded only!
reconsolidate_on_recall(core, "ev_fix_1", surprise_kind="verified_edit", hippocampal_index=idx)
idx.apply_homeostatic_sleep_downscaling()
sweep_decayed_tags(core, wraps_elapsed=1)
save_checkpoint(core, ".kvcore/bantam_swarm", tag="post_wave_1")
```

---

## Today vs. Next (Contract Stability Guarantee)

| Capability | Status | Contract / Seam |
| --- | --- | --- |
| Step 1 (`FastASTCoWGuard`, `crosscheck.py`, `.kvcore/` B10, `decide_batch()`, `AutoRouterV2` MRL rescue) | **Live today** (any OpenAI-compatible backend, CPU-only) | Python API + `kvdeckd` HTTP/MCP |
| Step 2a (C8 shared `.kvb`, `jepa_gdn_ortho_sym_norm`, `A9-Prod` Keystone + `γ_gdn=0.50`, hierarchical **`4.52M`** views) | **Live today** on Flare / `Qwen4` through Studio's kernel and the Python adapters. **Not yet through `kvdeckd`**, which works with text and joins no stored files | `kvlink.studio` adapters + `.kvb` |
| Step 2b (Flat single-pass **`5M` Lightning-5M** paging: `5.96 GiB` VRAM, `+0.64%` dual-stream ITL) | **Next** (drops in beneath the exact same `kvdeckd` / `.kvb` seam) | **Zero breaking changes** to BantamFactory |
| Step 3 (`Obstruction→Pivot` scars, `STC-SHY-30R` firewall, `REALM` reconsolidation) | **Live today** | `.kvcore/` bundle + `kvdeckd` |

Run the self-contained 3-step E2E smoke test anytime on CPU (`CUDA_VISIBLE_DEVICES=""`):
```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 pytest tests/test_bantam_integration_smoke.py -v
```
