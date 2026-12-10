# Cross-Tokenizer Two-Sided BPE Seam Legality Audit (GitHub Issue #2)

**Status:** Complete across 5 production tokenizers (`22,000` seam-remainder test cases per strategy: `400` distinct `20×20` boundary pairs — half built-in multi-language templates, half `80`-char SWE-bench Verified slices — × `11` remainders × `5` tokenizers spanning `3` distinct merge tables) + zero-GPU CI coverage (`tests/test_bpe_seam_audit.py`)  
**Implementation:** [`kvlink/bpe_seam.py`](../kvlink/bpe_seam.py) · **Audit CLI:** [`experiments/python/audit_bpe_seams_multitokenizer.py`](../experiments/python/audit_bpe_seams_multitokenizer.py) · **JSON Receipt:** [`experiments/results/issue2_multitokenizer_bpe_seam_audit.json`](../experiments/results/issue2_multitokenizer_bpe_seam_audit.json)

---

## 1. Why Brick Boundary Padding Is Not Inert Whitespace

When modular KV caches align independently compiled file bricks to fixed GPU page sizes (`page_tokens = 64` for `Qwen4` / `Olmicro` / `Llama-3`; `page_tokens = 128` for `Inkling 2 Mini` / `Gemma 4`), naive implementations pad remainders with repeated single-newline tokens (`[198] * r`), repeated space tokens (`[220] * r`), or repeated tab tokens (`[197] * r`).

**The Mechanistic Failure Mode (Two-Sided BPE Seam Poison):**
Every modern byte-level BPE code tokenizer (`Qwen4`, `Inkling 2 Mini`, `Qwen3`, `Llama-3`, `Olmicro`) contains merged multi-whitespace tokens (`"\n\n"`, `"\n\n\n"`, `"\n\n\n\n"`, `"  "`, `"   "`, `"    "`, `"        "`, `"\t\t"`). Consequently:
- A raw text stream can **never** emit `[198, 198]` (two separate single-newline tokens) or `[220, 220]` (two separate space tokens) — the tokenizer always merges them into a single token ID.
- Injecting unmerged `[198, 198]` tokens at a brick boundary feeds out-of-distribution (OOD) bigrams directly into recurrent Gated DeltaNet layers and width-4 causal short-convolutions (`sconv W=4`).
- Empirically:
  - On **`Qwen4-35B-A3B`** (`30k`-token `django-17087`), `7` unmerged `[198]` pad tokens caused a **`47×` KL spike (`0.0042 → 0.1987`)** and **`16.8×` reasoning bloat (`182t → 3,061t`)**, cured `10.3×` (`298t`) by `BpeValidPagePadder`.
  - On **`Inkling 2 Mini`** (`40` local SWA-1024 + `48` `sconv W=4` layers), a left-only pad ending in token `198` (`"\n"`) immediately before a downstream brick starting with `198` (`"\n### FILE:"`) recreated an unmerged `[198, 198]` right-seam shock inside `sconv W=4`, cured by two-sided `pad_with_next_token` (`hyperflare-inference/tree/feat/arch3-inkling2-arch-profile @ 72381527`).

### Two-Sided Seam Legality Invariant

For a brick ending with context tokens $u$, alignment pad $v$ (`len(v) == rem`), and downstream brick beginning with tokens $w$:

$$\mathrm{encode\_ordinary}\big(\mathrm{decode}(u \mathbin{\Vert} v \mathbin{\Vert} w)\big) \;=\; u \mathbin{\Vert} v \mathbin{\Vert} w$$

together with zero adjacent unmerged single-newline pairs `[nl, nl]` inside $v$ or across either seam $(u_{-1}, v_0)$ or $(v_{-1}, w_0)$.

---

## 2. Five-Tokenizer Live Audit Results (`22,000` Seam Cases / Strategy)

Evaluated across `20` left boundaries (10 multi-language code/Markdown endings + 10 real SWE-bench Verified Python file tails) × `20` right boundaries (10 multi-language starts + 10 real SWE-bench file headers) × `11` page-alignment remainders `rem ∈ {1, 2, 3, 4, 7, 15, 31, 63, 64, 95, 127}` (covering both `64`-token and `128`-token page grids) = **`4,400` cases per strategy per tokenizer** (`22,000` total across 5 production tokenizers):

| Production Tokenizer | Vocab Size | `nl` / `sp` / `tab` IDs | Raw Unpadded Illegal Seam | Naive `[nl]*r` Valid (`[nl,nl]`%) | Naive `[" "]*r` Valid | Naive `["\t"]*r` Valid | Left-Only `BpeValid` (`[nl,nl]`%) | **Two-Sided `BpeValidPagePadder` (`[nl,nl]`%)** |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** (`248k` BPE) | `248,077` | `198 / 220 / 197` | `18.0%` | `1.2%` (`93.5%`) | **`0.0%`** | `10.64%` | `80.5%` (`9.1%`) | **`100.0%` (`0.0%`)** |
| **`Inkling 2 Mini`** (`200k` TMLv0 BPE) | `200,058` | `198 / 220 / 197` | `17.0%` | `1.2%` (`93.5%`) | **`0.0%`** | `15.45%` | `80.9%` (`9.1%`) | **`100.0%` (`0.0%`)** |
| **`Qwen3`** (`152k` BPE) | `151,669` | `198 / 220 / 197` | `19.5%` | `0.4%` (`93.0%`) | **`0.0%`** | `10.64%` | `79.5%` (`0.05%`) | **`100.0%` (`0.0%`)** |
| **`Meta-Llama-3-8B`** (`128k` BPE) | `128,256` | `198 / 220 / 197` | `19.5%` | `0.4%` (`93.0%`) | **`0.0%`** | `10.64%` | `79.5%` (`0.05%`) | **`100.0%` (`0.0%`)** |
| **`Olmicro 2.7B`** (`100k` BPE) | `100,278` | `198 / 220 / 197` | `19.5%` | `0.4%` (`93.0%`) | **`0.0%`** | `10.64%` | `79.5%` (`0.05%`) | **`100.0%` (`0.0%`)** |

### Key Findings

1. **Universal `cl100k` Whitespace-Merge Hazard (`3` Effective Merge Tables Across `5` Tokenizers):** All 5 production tokenizers (`100k` to `248k` vocab; note `Qwen3`, `Llama-3`, and `Olmicro` produce identical counts on these probes because they share the same `cl100k`-derived whitespace merges) share identical single-token merges across `14` of `20` probed whitespace/comment primitives (`'\n'`, `'\n\n'`, `'\n\n\n'`, `'\n\n\n\n'`, `' '`, `'  '`, `'   '`, `'    '`, `'        '`, `'\t'`, `'\t\t'`, `' #'`, `' -'`, `' .'`).
2. **Naive Space Padding Is `0.0%` Legal Everywhere (`0 / 22,000`):** Padding with `[220] * r` fails round-trip tokenization on 100% of multi-token remainders and even on `rem=1` whenever the left or right boundary touches whitespace.
3. **Naive Newline Padding Fails `98.8%–99.6%` of Cases:** Repeating `[198] * r` injects illegal unmerged `[198, 198]` bigrams on **`93.0%–93.5%`** of seams across every single tokenizer.
4. **Even Raw Unpadded Brick Concatenation Has `17.0%–19.5%` Illegal Seams:** Splicing brick $A$'s tail directly onto brick $B$'s head without checking cross-seam merges corrupts nearly 1 in 5 code boundaries (`1.5%–2.0%` direct `[198, 198]` collisions plus whitespace/indentation merges).
5. **Left-Only Padding Misses ~20% of Right Seams (`9.1%` `[198, 198]` Leakage on Qwen4 & Inkling 2):** Because left-only padding prefers ending on `"\n"` (`198`), concatenating a downstream brick beginning with `"\n### FILE:"` creates an illegal right-seam `[198, 198]` pair on `9.1%` of boundaries in `Qwen4` (`248k`) and `Inkling 2 Mini` (`200k`), and triggers punctuation-newline merges (`"#\n"`, `"-\n"`, `";\n"`) on ~20% of boundaries across all 5 tokenizers.
6. **Two-Sided `BpeValidPagePadder` Achieves `100.0%` (`22,000 / 22,000`) Full 3-Way Legality:** Checking `encode(decode(u + v + w)) == u + v + w` with non-merging comment/separator templates (`"# - ... ~"`, `"~"`, `"|"`, `"^"`, `"@"`) eliminates **100%** of left merges, right merges, and unmerged `[198, 198]` bigrams across all 5 tokenizers — including the notorious `rem = 1` edge case where standard punctuation (`#`, `;`, `-`, `.`) merges with a trailing newline!
7. **SentencePiece / Gemma Extensibility:** `tests/test_bpe_seam_audit.py` verifies the exact same `100.0%` two-sided guarantee on SentencePiece-style aggressive whitespace/prefix merges (`sim-sentencepiece-gemma-like`), and any local or Hugging Face Gemma 4 (`262k`) tokenizer can be audited directly with the CLI below.

---

## 3. Reproducing or Auditing Any New Tokenizer

```bash
# Run zero-dependency CI unit tests (0.6s, no GPU or weights required)
python3 -m unittest discover -s tests -p test_bpe_seam_audit.py -v

# Audit any local tokenizer.json or Hugging Face model repo (pass --swebench-json for the full 4,400 cases/tokenizer; omitting it runs the 1,100-case built-in multi-language matrix)
python3 experiments/python/audit_bpe_seams_multitokenizer.py \
  --tokenizer "MyModel=path/to/tokenizer.json" \
  --swebench-json path/to/swebench_tasks.json \
  --out-json experiments/results/my_tokenizer_seam_audit.json
```
