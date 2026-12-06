#!/usr/bin/env python3
"""Byte-exact .kvb diff between sequential compile_brick vs clean set_primer."""
import hashlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvlink.client import HARD_MIN_MAX_NEW, KVLinkDaemonClient
from kvlink.systems import NEUTRAL_WARM_FLOOR_PAD
from experiments.python.exp10_multibranch_fork_proof import make_policy_module

PRIMER = (
    "<|im_start|>system\nYou are a code assistant.<|im_end|>\n<|im_start|>user\n"
    + NEUTRAL_WARM_FLOOR_PAD + "\n" + NEUTRAL_WARM_FLOOR_PAD + "\n"
)
DISK_TXT = "\n=== FILE: policy_engine.py ===\n" + make_policy_module("WATCHED_SAVED_505", 96, True, "watched", "Disk") + "\n"
BR_A_TXT = "\n=== FILE: policy_engine.py (BRANCH A) ===\n" + make_policy_module("HYPERION_A_701", 128, True, "throughput_burst", "A") + "\n"
BR_B_TXT = "\n=== FILE: policy_engine.py (BRANCH B) ===\n" + make_policy_module("AEGIS_B_909", 16, False, "strict_isolation", "B") + "\n"
Q = '\n### QUERY\nReturn ONLY JSON from policy_engine.py: {"branch_codename": "<str>", "max_batch_slots": <int>}\n<|im_end|>\n<|im_start|>assistant\n<think>\n'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]

c = KVLinkDaemonClient(n_ctx=131072, writer_ctx=32768, gpu_id=1)
try:
    p1 = c.set_primer(PRIMER, keep_b0=True)
    r_disk = c.compile_brick("disk", DISK_TXT)
    r_a1   = c.compile_brick("a1", BR_A_TXT)
    r_b1   = c.compile_brick("b1", BR_B_TXT)
    c.save_brick("a1", "/tmp/kvlink_diag_a1.kvb")
    c.save_brick("b1", "/tmp/kvlink_diag_b1.kvb")

    p2 = c.set_primer(PRIMER, keep_b0=True)
    r_ac = c.compile_brick("ac", BR_A_TXT)
    c.save_brick("ac", "/tmp/kvlink_diag_ac.kvb")

    p3 = c.set_primer(PRIMER, keep_b0=True)
    r_bc = c.compile_brick("bc", BR_B_TXT)
    c.save_brick("bc", "/tmp/kvlink_diag_bc.kvb")

    print(f"PRIMER_HASHES: p1={p1['writer_hash']} p2={p2['writer_hash']} p3={p3['writer_hash']}")
    print(f"K_HASHES:      a1={r_a1['brick_kv_hash']} ac={r_ac['brick_kv_hash']} eq={r_a1['brick_kv_hash']==r_ac['brick_kv_hash']}")
    print(f"K_HASHES:      b1={r_b1['brick_kv_hash']} bc={r_bc['brick_kv_hash']} eq={r_b1['brick_kv_hash']==r_bc['brick_kv_hash']}")
    print(f"KVB_SHA256:    a1={sha('/tmp/kvlink_diag_a1.kvb')} ac={sha('/tmp/kvlink_diag_ac.kvb')} eq={sha('/tmp/kvlink_diag_a1.kvb')==sha('/tmp/kvlink_diag_ac.kvb')}")
    print(f"KVB_SHA256:    b1={sha('/tmp/kvlink_diag_b1.kvb')} bc={sha('/tmp/kvlink_diag_bc.kvb')} eq={sha('/tmp/kvlink_diag_b1.kvb')==sha('/tmp/kvlink_diag_bc.kvb')}")

    # Test calling a1 vs ac and b1 vs bc with official Qwen4 sampling!
    for label, bid in [("a1", "a1"), ("ac", "ac"), ("b1", "b1"), ("bc", "bc")]:
        res = c.link_and_step([bid], "", Q, include_b0=True, use_seq_cp_pool=False, max_new=HARD_MIN_MAX_NEW, temp=1.0, top_p=0.95, top_k=20, seed=42)
        print(f"[{label}] gen={res['gen_tokens']:4d} ans={res['final_ans']!r}", flush=True)
finally:
    c.close()
