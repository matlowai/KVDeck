# Five coding problems on two inference engines

**KVDeck passed all five problems on this small test. The stock versions of Flare and Basalt each passed four.** All three solved allocation, editing, dependencies and routing. The two baseline answers to the job selection question chose the wrong winner when jobs tied. This is one distinct difference. It is not evidence of broad superiority.

We gave each setup the same five [function specifications](../quality5/questions.py), one greedy attempt each, seed 42 and the same [621 hidden checks](../quality5/cases.py). A correct answer inside one unambiguous Markdown code box counts as a behavioral pass. The answer inside that box stays unchanged. The judge ran code in an isolated process. Cases within one problem are related and count toward one all-or-nothing problem score.

| Setup | Problems solved | Checks passed | Plain Python as returned | Average generated tokens | Longest response | Responses reaching the output limit |
|---|---:|---:|---:|---:|---:|---:|
| Stock Flare 0.7.4 | 4/5 | 614/621 | 5/5 | 21,911.0 | 66,319 | 0 |
| Basalt 0.7.3, automatic answer space | 4/5 | 614/621 | 5/5 | 26,497.8 | 52,644 | 0 |
| Basalt 0.7.3, matched reasoning limit | 4/5 | 614/621 | 5/5 | 27,244.2 | 56,376 | 0 |
| Custom Flare text, original judge | 3/5 | 371/621 | 3/5 | 24,301.4 | 66,327 | 0 |
| Custom Flare with KVDeck | 5/5 | 621/621 | 2/5 | 17,574.6 | 53,169 | 0 |

The [judge review](../quality5/REVIEW.md) found that the evaluator blocked a valid list-sorting construct in the custom text answer. The separate compatibility check recovered that problem for 4/5 and 496/621. Three KVDeck replies needed a code box removed. The two Flare text configurations received identical requests. The mounted setup instead received the same specification as a prepared prefix. The custom build loaded the KVLink LoRA at scale 0.35. The official Flare binary had no adapter.

## Why Basalt has two rows

Basalt reserved a quarter of the 69,632 output allowance for the final answer by default. It reported an effective thinking limit of 52,208 and hit that limit on the text-editing task. We kept that run and repeated every task with the automatic reserve disabled and an explicit 65,536 thinking budget, as on Flare. The maximum total output remained 69,632. The editing answer grew from 52,644 to 56,376 tokens. Its score stayed at 125/125. Both jobs answers passed all 124 cases under a deliberately reversed final tie rule, which confirmed the same seven failures. This diagnostic did not change the scored rule.

We used [Basalt 0.7.3](https://github.com/jesdga95/basalt/releases/tag/v0.7.3) for Linux x64 with the [publisher's current NVFP4 model](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/fde27ca96fb02865c677d689a453ae23e826ddfb), one slot, a 262,144-token context and int8 KV. Both downloads matched published SHA-256 digests. The [Flare comparison](../repairs/STOCK_074.md) identifies the other release and weights. Basalt and Flare are separate deployments with different model exports, quantization and runtime behavior. Prompt lengths matched the text baseline on all five tasks. Length does not prove identical tokens. This check does not establish engine-only attribution, Basalt integration inside KVDeck or a speed advantage.
