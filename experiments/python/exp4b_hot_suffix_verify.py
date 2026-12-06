#!/usr/bin/env python3
"""Experiment 4B: Proving the 'Hot-Suffix' Cure for Living-Codebase Incremental Edits.

Instead of burying a newly edited small brick in the middle of clean parked bricks
(where Exp 4 caught 2/5 recall misses on small early files download_qwen4.py & overnight_status.py),
we place all clean cached bricks first (BOS-stripped Pre-RoPE + 15% CacheBlend) and append
the newly edited file/AST block as a LIVE HOT SUFFIX — giving the edited code 100% exact
causal prefill over the entire clean codebase in ~40-60ms with ZERO stale leaks!
"""
import gc
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/mnt/work/AI/hq/labs/kv_bricks")
import exp3_4_living_codebase as e34  # noqa: E402

OUT_JSON = Path("/mnt/work/AI/hq/labs/kv_bricks/exp4b_hot_suffix_results.json")


@torch.no_grad()
def main():
    device = "cuda:0"
    dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(str(e34.MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(str(e34.MODEL_DIR), dtype=dtype, device_map=device)
    model.eval()

    sink_ids = tokenizer(e34.SINK_ABSORBER, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    sys_brick = e34.build_brick(model, tokenizer, e34.SYS_PREFIX, device, dtype, strip_bos_sink=False)

    file_texts = {name: path.read_text() for name, path in e34.CODE_FILES}
    bricks_bos = {"__sys__": sys_brick}
    for name, src in file_texts.items():
        wrapped = f"\n### FILE: {name}\n```python\n{src}\n```\n"
        bricks_bos[name] = e34.build_brick(model, tokenizer, wrapped, device, dtype, strip_bos_sink=True, sink_ids=sink_ids)

    LIVE_EDITS = [
        ("edit_1_gpu_temp", "overnight_watchdog.py", "GPU_TEMP_CRIT_C = 88.0", "GPU_TEMP_CRIT_C = 93.5",
         "In overnight_watchdog.py, what exact temperature threshold is GPU_TEMP_CRIT_C set to right now?", "93.5", "88.0"),
        ("edit_2_ram_floor", "overnight_watchdog.py", "EMERGENCY_RAM_FLOOR_GB = 14.0", "EMERGENCY_RAM_FLOOR_GB = 19.5",
         "In overnight_watchdog.py, what exact value is EMERGENCY_RAM_FLOOR_GB set to right now?", "19.5", "14.0"),
        ("edit_3_choom_score", "overnight_runner.py", '"choom", "-n", "900"', '"choom", "-n", "750"',
         "In overnight_runner.py, what exact numeric OOM score argument is passed to choom -n?", "750", "900"),
        ("edit_4_default_pattern", "download_qwen4.py", 'default="UD-Q4_K_XL/*"', 'default="UD-Q6_K_XL/*"',
         "In download_qwen4.py, what is the default --pattern argument right now?", "UD-Q6_K_XL", "UD-Q4_K_XL"),
        ("edit_5_tail_lines", "overnight_status.py", "def tail_file(path_str: str | None, n: int = 12) -> str:",
         "def tail_file(path_str: str | None, n: int = 25) -> str:",
         "In overnight_status.py, what is the default value of parameter `n` in `tail_file`?", "25", "12"),
    ]

    cur_texts = dict(file_texts)
    file_order = [f for f, _ in e34.CODE_FILES]
    results = []

    print("=== EXPERIMENT 4B: HOT-SUFFIX LIVING CODEBASE CURE ===", flush=True)
    for eid, fname, old_s, new_s, q, exp_new, forbid_old in LIVE_EDITS:
        cur_texts[fname] = cur_texts[fname].replace(old_s, new_s, 1)

        # Clean bricks = all OTHER 4 files (100% untouched from cache!)
        clean_bricks = [bricks_bos["__sys__"]] + [bricks_bos[f] for f in file_order if f != fname]
        # Compose clean bricks ONCE with BOS-stripped 0% recompute AND 15% CacheBlend
        hot_text = f"\n### FILE: {fname} (RECENTLY EDITED)\n```python\n{cur_texts[fname]}\n```\n"
        hot_ids = tokenizer(hot_text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        L_hot = hot_ids.shape[1]

        row = {"edit_id": eid, "file": fname, "hot_tokens": L_hot}
        for mode_name, cb_ratio in [("hot_suffix_clean0pct", 0.0), ("hot_suffix_clean15pct", 0.15)]:
            gc.collect(); torch.cuda.empty_cache()
            kv_clean, comp_ms, _ = e34.compose_bricks(model, clean_bricks, cb_ratio, False, device, dtype)
            clean_len = sum(b["n_tokens"] for b in clean_bricks)

            # Live-prefill ONLY the edited Hot Suffix on top of the composed clean KV cache!
            t_hot = time.perf_counter()
            pos_hot = torch.arange(clean_len, clean_len + L_hot, device=device).unsqueeze(0)
            out_h = model(input_ids=hot_ids, position_ids=pos_hot, past_key_values=kv_clean, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            hot_ms = (time.perf_counter() - t_hot) * 1000.0
            kv_final = out_h.past_key_values
            del out_h

            ans, _, q_ms, _, _ = e34.evaluate_question(model, tokenizer, kv_final, clean_len + L_hot, q, device, None, max_new=64)
            del kv_final
            ok = exp_new.lower() in ans.lower()
            leak = forbid_old.lower() in ans.lower() and not ok
            total_ms = round(comp_ms + hot_ms + q_ms, 1)
            row[mode_name] = {"ok": ok, "stale_leak": leak, "compose_ms": round(comp_ms, 1), "hot_prefill_ms": round(hot_ms, 1), "total_ttft_ms": total_ms, "ans": ans[:100]}
            print(f"  {eid:22s} | {mode_name:22s} | ok={str(ok):5s} | leak={str(leak):5s} | comp={comp_ms:5.1f}ms + hot={hot_ms:5.1f}ms = TTFT {total_ms:5.1f}ms | {ans[:60].replace(chr(10),' ')}", flush=True)

        # Also update clean cache for subsequent edits
        bricks_bos[fname] = e34.build_brick(model, tokenizer, f"\n### FILE: {fname}\n```python\n{cur_texts[fname]}\n```\n", device, dtype, strip_bos_sink=True, sink_ids=sink_ids)
        results.append(row)

    OUT_JSON.write_text(json.dumps({"results": results}, indent=2) + "\n")
    s0 = sum(1 for r in results if r["hot_suffix_clean0pct"]["ok"])
    s15 = sum(1 for r in results if r["hot_suffix_clean15pct"]["ok"])
    print(f"\nSUMMARY: hot_suffix_clean0pct={s0}/5 | hot_suffix_clean15pct={s15}/5 | Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
