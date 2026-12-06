#!/usr/bin/env python3
"""Stage 17A (GPU 1): Train Zero-Leakage OOD KVLink-Native Glue-Calibration No-MoE DPO LoRA!

Trains a tiny `~37 MiB` attention+GDN-only (`No-MoE`, r=8, alpha=16) DPO LoRA on top of
`Qwen4-35B-A3B-FP8` strictly on our 41 zero-leakage non-SWE-bench KVLink pairs
(`/mnt/weights/ai/kvlink/datasets/kvlink_glue_dpo_v1_no_swebench.jsonl` — 37 RepoQA + 4 LongBench v2,
mean_chosen=2,540 tok vs mean_rejected=6,271 tok = 2.47x shorter!), then exports directly to
`/mnt/weights/ai/kvlink/loras/kvlink_glue_dpo_v1_nomoe.gguf` via `export_qwen4_lora_gguf.py --no-moe`.

Zero SWE-bench data touches training -> Stage 17B SWE-bench evaluation is 100% held-out OOD!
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

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("UNSLOTH_SKIP_TRANSFORMERS_DEPENDENCY_CHECK", "1")

import unsloth  # noqa: E402, F401
from unsloth import FastModel  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = "/mnt/weights/ai/unsloth/models/Qwen4-35B-A3B-FP8"
DPO_PATH = Path("/mnt/weights/ai/kvlink/datasets/kvlink_glue_dpo_v1_no_swebench.jsonl")
OUT_ADAPTER_DIR = Path("/mnt/weights/ai/kvlink/loras/kvlink_glue_dpo_v1_peft")
OUT_GGUF = Path("/mnt/weights/ai/kvlink/loras/kvlink_glue_dpo_v1_nomoe.gguf")
OUT_RECEIPT = ROOT / "experiments/results/stage17a_kvlink_glue_dpo_v1_train_receipt.json"
EXPORTER = Path("/mnt/work/AI/hq/labs/nudge_lora/export_qwen4_lora_gguf.py")

MAX_SEQ_LEN = 4096


def encode_pair(tok, row: dict, max_len: int) -> dict | None:
    prompt_str = (
        "<|im_start|>system\nYou are operating on the KVLink Split-Plane Workspace Engine.<|im_end|>\n"
        f"<|im_start|>user\n{row['prompt']}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    p_ids = tok.encode(prompt_str, add_special_tokens=False)
    c_resp = tok.encode(row["chosen"] + "<|im_end|>", add_special_tokens=False)
    r_resp = tok.encode(row["rejected"] + "<|im_end|>", add_special_tokens=False)

    # Cap response length symmetrically so every pair fits inside MAX_SEQ_LEN cleanly
    budget = max_len - len(p_ids) - 8
    if budget < 256:
        return None
    c_ids = p_ids + c_resp[:budget]
    r_ids = p_ids + r_resp[:budget]
    if len(p_ids) >= len(c_ids) or len(p_ids) >= len(r_ids):
        return None
    return {
        "id": row["id"],
        "suite": row["suite"],
        "prompt_len": len(p_ids),
        "chosen_ids": c_ids,
        "rejected_ids": r_ids,
    }


def seq_response_logprob(model, ids: list[int], prompt_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    out = model(input_ids=inp, use_cache=False)
    logits = out.logits[0, prompt_len - 1 : -1, :].float()
    targets = inp[0, prompt_len:]
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return tok_lp.sum(), tok_lp.mean()


def main() -> None:
    t0 = time.time()
    raw_rows = [json.loads(l) for l in DPO_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert all(r["suite"] != "swebench" for r in raw_rows), "FATAL: SWE-bench leakage in OOD training set!"
    print(f"=== Stage 17A: KVLink-Native Glue-Calibration No-MoE DPO LoRA ({len(raw_rows)} zero-leakage OOD pairs) ===", flush=True)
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
    for r in raw_rows:
        ep = encode_pair(tok, r, MAX_SEQ_LEN)
        if ep is not None:
            pairs.append(ep)
    print(f"Encoded {len(pairs)}/{len(raw_rows)} valid OOD DPO pairs (<= {MAX_SEQ_LEN} tok)", flush=True)

    # Cache exact base-model reference log-probs via model.disable_adapter() (0 extra VRAM!)
    t_ref = time.perf_counter()
    model.eval()
    with torch.inference_mode():
        with model.disable_adapter():
            for p in pairs:
                _, c_mean = seq_response_logprob(model, p["chosen_ids"], p["prompt_len"], device)
                _, r_mean = seq_response_logprob(model, p["rejected_ids"], p["prompt_len"], device)
                p["ref_c_mean"] = float(c_mean.item())
                p["ref_r_mean"] = float(r_mean.item())
    print(f"Cached {len(pairs)} exact base-model ref pairs in {time.perf_counter() - t_ref:.1f}s", flush=True)

    # Exact Length-Normalized DPO + light SFT anchor on chosen concise KVLink traces
    beta = 0.25
    sft_weight = 0.10
    grad_accum = 4
    n_epochs = 2
    lr = 2.5e-5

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
            sft_loss = -pol_c
            loss = (dpo_loss + sft_weight * sft_loss) / grad_accum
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
                        f"  [DPO ep={ep} step={global_step}] dpo_loss={dpo_loss.item():.4f} "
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

    # Free GPU memory before running lossless GGUF export
    del model, optimizer
    torch.cuda.empty_cache()

    OUT_GGUF.parent.mkdir(parents=True, exist_ok=True)
    exp_cmd = [
        sys.executable, str(EXPORTER),
        "--adapter-dir", str(OUT_ADAPTER_DIR),
        "--out", str(OUT_GGUF),
        "--dtype", "f16",
        "--no-moe",
    ]
    exp_proc = subprocess.run(exp_cmd, capture_output=True, text=True, check=True)
    print(exp_proc.stdout, flush=True)

    receipt = {
        "benchmark": "stage17a_kvlink_glue_dpo_v1_train",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_model": MODEL_DIR,
        "dataset": str(DPO_PATH),
        "zero_swebench_leakage": True,
        "n_pairs": len(pairs),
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
        "gguf_size_mib": round(OUT_GGUF.stat().st_size / (1024**2), 2),
    }
    OUT_RECEIPT.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"STAGE 17A COMPLETE: {OUT_GGUF} ({receipt['gguf_size_mib']} MiB) | logs={epoch_logs}", flush=True)


if __name__ == "__main__":
    main()
