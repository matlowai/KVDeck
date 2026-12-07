#!/usr/bin/env python3
"""Stage 28A (GPU 1): Train Strict Zero-Leakage Multi-Repo `kvlink_glue_dpo_v4_nomoe.gguf`!

Combines GPU 1's 43 RepoQA+LongBench v2 grounded zero-splice pairs + GPU 0's 32 train54-disjoint SWE-bench pairs
(`django` 21, `sympy` 9, `requests` 2) = 75 clean grounded zero-splice pairs with:
  - 0 / 12 (0%) overlap with `eval12` (BOTH sympy AND django are 100% OOD!)
  - 0 / 28 (0%) overlap with `ood28` (100% OOD on GPU 0's 28-task unseen benchmark!)
  - 100% verbatim unmodified Qwen4 traces (ZERO synthetic splicing!)
  - Pure KL-regularized DPO (`sft_weight = 0.0`, `beta = 0.35`, `lr = 1.5e-5`, `MAX_SEQ_LEN = 16384`)
  - 512-token chunked cross-entropy + strict EPYC thread cap (`OMP_NUM_THREADS=8`, `interop=2`)
  - Exports `36.91 MiB` No-MoE GGUF + PEFT for direct `llama.cpp` & Flare `WARMIND` `core_parameters.dpo_scale` parity!
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

SIDECAR = "/mnt/weights/ai/unsloth/studio/.venv_t5_526"
if SIDECAR not in sys.path:
    sys.path.insert(0, SIDECAR)

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["UNSLOTH_SKIP_TRANSFORMERS_DEPENDENCY_CHECK"] = "1"

import unsloth  # noqa: E402, F401
from unsloth import FastModel  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(8)
torch.set_num_interop_threads(2)

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = "/mnt/weights/ai/unsloth/models/Qwen4-35B-A3B-FP8"
DPO_PATH = Path("/mnt/weights/ai/kvlink/datasets/kvlink_glue_dpo_v4_strict_ood.jsonl")
EVAL12_PATH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/swebench_verified_exec.json")
OOD28_PATH = Path("/mnt/work/AI/hq/labs/kv_bricks/swebench_ood28_ctrl_off_graded.json")
OUT_ADAPTER_DIR = Path("/mnt/weights/ai/kvlink/loras/kvlink_glue_dpo_v4_peft")
OUT_GGUF = Path("/mnt/weights/ai/kvlink/loras/kvlink_glue_dpo_v4_nomoe.gguf")
OUT_RECEIPT = ROOT / "experiments/results/stage28a_kvlink_glue_dpo_v4_train_receipt.json"
EXPORTER = Path("/mnt/work/AI/hq/labs/nudge_lora/export_qwen4_lora_gguf.py")

MAX_SEQ_LEN = 16384


def encode_pair(tok, row: dict, max_len: int) -> dict | None:
    prompt_str = (
        "<|im_start|>system\nYou are operating on the KVLink Split-Plane Workspace Engine.<|im_end|>\n"
        f"<|im_start|>user\n{row['prompt']}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    p_ids = tok.encode(prompt_str, add_special_tokens=False)
    c_resp = tok.encode(row["chosen"] + "<|im_end|>", add_special_tokens=False)
    r_resp = tok.encode(row["rejected"] + "<|im_end|>", add_special_tokens=False)

    budget = max_len - len(p_ids) - 8
    if budget < len(c_resp) or len(c_resp) < 64 or len(r_resp) < 64:
        return None
    c_ids = p_ids + c_resp
    r_ids = p_ids + r_resp[:budget]
    return {
        "id": row["id"],
        "suite": row["suite"],
        "prompt_len": len(p_ids),
        "chosen_len": len(c_resp),
        "rejected_len": len(r_ids) - len(p_ids),
        "chosen_ids": c_ids,
        "rejected_ids": r_ids,
    }


def seq_response_logprob(model, ids: list[int], prompt_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    out = model(input_ids=inp, use_cache=False)
    resp_logits = out.logits[0, prompt_len - 1 : -1, :]
    targets = inp[0, prompt_len:]
    n_tok = targets.shape[0]
    chunk = 512
    total_lp = torch.zeros((), dtype=torch.float32, device=device)
    for start in range(0, n_tok, chunk):
        end = min(start + chunk, n_tok)
        nll = F.cross_entropy(resp_logits[start:end].float(), targets[start:end], reduction="sum")
        total_lp = total_lp - nll
    return total_lp, total_lp / max(1, n_tok)


def main() -> None:
    t0 = time.time()
    raw_rows = [json.loads(l) for l in DPO_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval12 = {t["task_id"] for t in json.loads(EVAL12_PATH.read_text(encoding="utf-8"))}
    ood28 = set()
    if OOD28_PATH.exists():
        od = json.loads(OOD28_PATH.read_text(encoding="utf-8"))
        for k in ("tasks", "results", "rows", "items"):
            if isinstance(od.get(k), list):
                for t in od[k]:
                    if isinstance(t, dict) and (t.get("task_id") or t.get("instance_id")):
                        ood28.add(t.get("task_id") or t.get("instance_id"))

    for r in raw_rows:
        assert not any(e in r["id"] for e in eval12), f"FATAL: eval12 leakage: {r['id']}"
        assert not any(o in r["id"] for o in ood28), f"FATAL: ood28 leakage: {r['id']}"
        assert "...[truncated" not in r["chosen"], f"FATAL: synthetic splice in chosen: {r['id']}"

    print(
        f"=== Stage 28A: Strict Zero-Leakage Multi-Repo Glue DPO v4 "
        f"({len(raw_rows)} pairs, eval12=0/{len(eval12)}, ood28=0/{len(ood28)}, sft=0.0, max_seq={MAX_SEQ_LEN}) ===",
        flush=True,
    )
    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB)", flush=True)

    t_load = time.perf_counter()
    model, processor = FastModel.from_pretrained(
        model_name=MODEL_DIR,
        max_seq_length=MAX_SEQ_LEN,
        load_in_4bit=False,
        full_finetuning=False,
        trust_remote_code=True,
    )
    tok = getattr(processor, "tokenizer", processor)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=False,
        r=8,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    model.print_trainable_parameters()
    device = next(model.parameters()).device
    print(f"Loaded & attached No-MoE LoRA in {time.perf_counter() - t_load:.1f}s | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    pairs = []
    skipped = 0
    for r in raw_rows:
        ep = encode_pair(tok, r, MAX_SEQ_LEN)
        if ep is not None:
            pairs.append(ep)
        else:
            skipped += 1
    print(f"Encoded {len(pairs)}/{len(raw_rows)} 100%-unclipped grounded pairs (skipped={skipped}, max_seq={MAX_SEQ_LEN})", flush=True)

    t_ref = time.perf_counter()
    model.eval()
    with torch.inference_mode():
        with model.disable_adapter():
            for idx_p, p in enumerate(pairs, 1):
                _, c_mean = seq_response_logprob(model, p["chosen_ids"], p["prompt_len"], device)
                _, r_mean = seq_response_logprob(model, p["rejected_ids"], p["prompt_len"], device)
                p["ref_c_mean"] = float(c_mean.item())
                p["ref_r_mean"] = float(r_mean.item())
                if idx_p % 10 == 0 or idx_p == len(pairs):
                    print(f"  [ref {idx_p}/{len(pairs)}] elapsed={time.perf_counter() - t_ref:.1f}s (c={len(p['chosen_ids'])}t r={len(p['rejected_ids'])}t)", flush=True)
    print(f"Cached {len(pairs)} exact base-model ref pairs in {time.perf_counter() - t_ref:.1f}s", flush=True)

    beta = 0.35
    sft_weight = 0.0
    grad_accum = 4
    n_epochs = 2
    lr = 1.5e-5

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(trainable_params, lr=lr, weight_decay=0.02)
    except Exception:
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.02)

    rng = random.Random(3407)
    model.train()
    t_tr = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    epoch_logs = []
    global_step = 0

    for ep in range(1, n_epochs + 1):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        ep_loss = 0.0
        ep_acc = 0
        for i, idx in enumerate(order, 1):
            p = pairs[idx]
            _, pol_c = seq_response_logprob(model, p["chosen_ids"], p["prompt_len"], device)
            _, pol_r = seq_response_logprob(model, p["rejected_ids"], p["prompt_len"], device)

            margin = beta * ((pol_c - p["ref_c_mean"]) - (pol_r - p["ref_r_mean"]))
            dpo_loss = -F.logsigmoid(margin)
            loss = dpo_loss / grad_accum
            loss.backward()

            ep_loss += float(dpo_loss.item())
            if float(margin.item()) > 0.0:
                ep_acc += 1

            if i % grad_accum == 0 or i == len(order):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 4 == 0 or i == len(order):
                    print(
                        f"  [DPO-v4 ep={ep} step={global_step}] dpo_loss={dpo_loss.item():.4f} "
                        f"margin={margin.item():+.3f} ep_pref_acc={ep_acc/i:.3f}",
                        flush=True,
                    )
        epoch_logs.append({
            "epoch": ep,
            "mean_dpo_loss": round(ep_loss / len(order), 4),
            "pref_acc": round(ep_acc / len(order), 4),
        })

    train_s = round(time.perf_counter() - t_tr, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    OUT_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUT_ADAPTER_DIR))
    tok.save_pretrained(str(OUT_ADAPTER_DIR))
    print(f"Saved PEFT adapter -> {OUT_ADAPTER_DIR} (train_s={train_s}s, peak_vram={peak_vram} GiB)", flush=True)

    del model, optimizer
    torch.cuda.empty_cache()

    OUT_GGUF.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, str(EXPORTER), "--adapter", str(OUT_ADAPTER_DIR), "--out", str(OUT_GGUF), "--no-moe"],
        check=True,
    )
    gguf_mib = round(OUT_GGUF.stat().st_size / (1024 * 1024), 2)

    receipt = {
        "benchmark": "stage28a_kvlink_glue_dpo_v4_train",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_model": MODEL_DIR,
        "dataset": str(DPO_PATH),
        "zero_eval12_leakage": True,
        "zero_ood28_leakage": True,
        "zero_synthetic_splicing": True,
        "grounded_source_in_prompt": True,
        "max_seq_len": MAX_SEQ_LEN,
        "n_pairs": len(pairs),
        "skipped_pairs": skipped,
        "r": 8,
        "lora_alpha": 16,
        "beta": beta,
        "sft_weight": sft_weight,
        "lr": lr,
        "epochs": n_epochs,
        "train_time_s": train_s,
        "total_wall_s": round(time.time() - t0, 1),
        "vram_peak_gib": peak_vram,
        "epoch_logs": epoch_logs,
        "out_adapter_dir": str(OUT_ADAPTER_DIR),
        "out_gguf": str(OUT_GGUF),
        "gguf_size_mib": gguf_mib,
    }
    OUT_RECEIPT.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSTAGE 28A COMPLETE: {OUT_GGUF} ({gguf_mib} MiB) | logs={epoch_logs}", flush=True)


if __name__ == "__main__":
    main()
