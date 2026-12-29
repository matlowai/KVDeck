# Engines: what works where

*December 27, 2026.* KVDeck needs a model server. To store files as pieces of KV cache and to join them, that server must be able to cut its cache at the borders of a file, put pieces together in any order, and drop one. Ordinary servers offer a prefix cache, and that is not enough: it only holds the beginning of a text. You cannot take a file out of the middle.

"Text only" below means: KVDeck runs, sends the loaded files along as plain text, and leaves reuse to the server's own prefix cache. The page, the coding agent, Undo, search and the rules for hidden files are the same. The speed that the front page talks about is not there.

| Engine | Files stored and joined | Last tested by us |
|---|---|---|
| [Flare, our fork](#flare) | **Yes** | December 28, 2026, real model, RTX PRO 6000 Blackwell and Max-Q. Version: `950dfe51`. Most speed tests on our pages used `1e61ea8d`. KVDeck's setting “Read only what has changed” needs it |
| [PyTorch](#pytorch) | Yes | early December, small models. On December 25, 2026 only whether it runs, with `transformers` 5.19 |
| [llama.cpp, our patch](#llamacpp) | Yes, tested with the old rule only | early December, real models, RTX PRO 6000 Blackwell. Version: the patch fits release `b13642` |
| [vLLM](#vllm) | Not public | December 23, small model with random weights, RTX 5090. Version: 0.36.0rc1, unpatched |
| [SGLang](#sglang) | No | used here with Muse Glimmer 1.5 30B, no test results |
| [Ollama](#ollama) | No | not tested |
| [llama.cpp as it is](#a-small-try-without-a-card) | No | December 25, 2026, tiny model, processor. Version: `b13642` |
| [Claude, Gemini](#services) | No | imitated services only |

## Flare

**Use our fork: [matlowai/hyperflare-inference](https://github.com/matlowai/hyperflare-inference), branch `main`.** [Its page](https://github.com/matlowai/hyperflare-inference#run-kvdeck-on-this-fork) has the build, the start and the limits it still has. NVIDIA's own Flare, and its binary releases, lack the `/v1/kv/*` routes, so KVDeck cannot store files there. KVDeck also calls this server *Helios*.

**Tested.** RTX PRO 6000 Blackwell (96 GB, the 450 W card and the Max-Q card), Linux, `WARMIND-Qwen4-35B-A3B-DUO` revision `v2`. On December 25, 2026, 26 of 26 features of KVDeck passed with the real model, each tried once, and 10 of 10 tries of the coding agent. The quality and speed tests of December 22 to 24 used the same model and older builds of the fork. Each page in the [journey](journey/README.md) names its own.

**Small test only.** Inkling 2 Mini: on December 22 stored files gave the same right values as plain text (96 of 96, one run), asked at the engine and not through KVDeck. [Details](journey/other-models.md).

**Not tested.** RTX 5090 and other cards with the same kind of chip (SM120). The author of the model ran his `v3-tp1` revision on an RTX 5090 under Linux with NVIDIA's Flare. We know of nobody who has stored files on that card. By his count its 32 GB leave room for about 184,000 tokens, and each stored file takes its model state on top. On a DGX Spark (SM121) and on cards older than Blackwell the kernels that join files do not run.

**Needs.** About 23 GB on the card for the model. A lookup table of 20.5 GB, in memory with `--embedding-table-storage ram`, or mostly on disk with `--embedding-table-storage hybrid --embedding-table-cache-size 4G`. Then new text is read somewhat more slowly, because its rows come from the disk: with a server from December 28, 2026 on ([`ec4032aa`](https://github.com/matlowai/hyperflare-inference/commit/ec4032aa)), 40 files of 59,456 tokens took 7.8 seconds to store right after a start, and 3.8 with their rows in memory. With an older server it was 36.6 seconds for the same files, and up to 105 with a busy disk, because it read one row at a time where the system lets a program lock only 8 MiB of memory. In Docker, which forbids `io_uring` by default, it still does. The build takes 18 minutes of processor time (1 minute 47 seconds with 128 threads) and 1.5 GB of disk.

**Update to our build of December 28, 2026 or newer** ([`b859a9ba`](https://github.com/matlowai/hyperflare-inference/commit/b859a9ba)). Older ones take an example of a tool call that the model only quotes for a real one. KVDeck stops most of these itself since the same day, and with the newer server the coding agent runs none that is quoted as plain text. What is still open stands in [CHANGES](CHANGES.md).

**A card of 32 GB, as far as we can tell.** We have not run Flare on one. We limited the server on our 96 GB card to 29.5 GiB (December 26, 2026). What fills the card there is not the text of the files: every stored file also keeps a model state of 71 MiB, as much as 6,800 tokens. Few large files fit better than many small ones. More files can be loaded; KVDeck then moves the longest unused ones to the computer's memory and says so.

**`--kv-cache-extend`: leave it `off`.** With it those states lie in the computer's memory. In a small check the answers were the same (token for token in 4 of 4, the stored files equal byte for byte in 6 of 6), and 48 questions over 45 files took 14 seconds in the one run with it, against 33 to 48 in three without. With 80 files in the computer's memory 104 of 106 answers were right, and 103 with all on the card (December 27, two runs each). But two things speak against it. Until December 26, 2026 the server could end by itself: a page that a stored file shared with another text was moved and then given to somebody else. That happened in 2 of 2 runs, at the first question after an edit; it is repaired in our Flare since commit b3e165be. And with more files than the card holds it is slow at times: with 130 files, storing one took up to 110 seconds on December 26 and 158 on December 27, instead of about one, because the server read all the text in front again, and a question then waited up to 148 seconds for its first word. With 80 files, the first word right after five new files came after 15 seconds in the middle instead of 4. Flare's own default, `auto`, does nothing while the card has room for one full conversation, so on such a card it is as good as off.

## PyTorch

`--adapter transformers` loads a Hugging Face model inside KVDeck itself. Files are stored and joined in PyTorch, one request at a time.

```bash
python3 -m venv ~/kvdeck
. ~/kvdeck/bin/activate
pip install \
  "kvlink[transformers] @ git+https://github.com/matlowai/KVDeck.git"
kvlink-studio --workspace . \
  --adapter transformers \
  --model Qwen/Qwen2.5-0.5B-Instruct
```

Then open `http://127.0.0.1:8770/v2/`. The packages are about 3.2 GB, this model about 1 GB. It is good for seeing files stored, not for answers. `Qwen/Qwen2.5-3B-Instruct` is the next larger one (6.2 GB).

**Tested** in early December with small models and the old rule for storing files. On December 25, 2026 we tried only that it still runs: Qwen2.5-0.5B on the processor stored a file and gave an answer, a wrong one. This model also got 5 of 10 such questions wrong with the file as plain text (in llama.cpp), so it says nothing about quality.

There are adapters for Qwen2.5 and Llama 3, Olmicro, Inkling 2, Qwen4, Qwen3.5 and Gemma 4. They were tried in early December with the old rule for storing files. Which rules hold on which model: [engine laws](ENGINE_LAWS_STATUS.md).

## llama.cpp

Our patch adds storing and joining to llama.cpp, and [`backends/llama_cpp/`](../backends/llama_cpp/) holds a server that uses it.

**Tested** in early December with Qwen4-35B-A3B and Qwen3.8-27B on an RTX PRO 6000 Blackwell: [15 of 15 checks](LLAMA_CPP_FLARE_PARITY_PLAN.md), and the coding benchmarks in the [record of December](EARLY_DECEMBER.md#external-codebench-suites).

**Behind.** On December 22 we [changed how files are stored](journey/how-a-perfect-law-fell.md). KVDeck uses the new rule with this server too, but no full model has been asked with it. There are unit tests, and one try with a tiny model (below). Its speed was never compared fairly either: older tables put it beside Flare with other weights, and Flare wrote with draft tokens.

**To build it** you patch llama.cpp yourself: [steps](../backends/llama_cpp/README.md#build). On December 25 the build worked for the processor. With the same tiny model a file was stored and joined, and an answer came back, again a wrong one. The large model was not run.

## vLLM

**Today: text only.** Start vLLM as usual and give KVDeck its address.

**In the works, not public:** a connector that stores and joins files in an unpatched vLLM, through vLLM's own plug-in interface. On December 23 it went through our test kit on an RTX 5090 with a small Qwen4 with random weights: 21 checks passed, 3 could not be checked, 1 failed. The failing check compared answers under load, and this vLLM changes its answers under load without our pieces just as often. The corrected check passed. The real Qwen4 has not been run on it.

**A sign that it can work:** in our comparison with [CacheBlend](journey/cacheblend.md) we carried stored files with vLLM 0.11.0 and LMCache 0.3.10 on Qwen3-8B. 508 of 560 questions were right, with plain text 529. That was a test script, not KVDeck.

## SGLang

Text only. KVDeck recognises an SGLang server and talks to it. We run Muse Glimmer 1.5 30B that way. Nobody has built storing and joining for it. A small [add-on](../backends/sglang_igor_overlay/README.md) in this repository concerns audio, not files.

## Ollama

Text only, and we have not tested it. Ollama has no way to store a piece of cache and join it, so it would have to be changed for that. We are not working on it.

## Others

Any server that speaks OpenAI's chat format works as text. We have read the code of [Basalt](https://github.com/jesdga95/basalt), which also runs Qwen4-35B-A3B: a small patch looks possible there. Nothing is built.

If you want to add an engine, start with the [contract between KVDeck and an engine](CROSS_BACKEND_CONTRACT.md).

## Services

OpenAI, Claude, Gemini and OpenRouter, with your own key: text only. You choose them in Studio's menu of who answers, or in the terminal with `--model`, for example `--model anthropic/NAME`. Claude and Gemini have been tested against imitated services, not yet with a real account. Your loaded files leave your computer when you use a service. Files that you hide do not.

## Draft tokens (MTP) for Qwen 4

Qwen4-35B-A3B can write several tokens at a time, and most servers need to be told. From the servers' own pages, December 24, 2026:

- [vLLM](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B): `--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'`
- [SGLang](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B): `--speculative-algorithm NEXTN` with 3 steps and 4 draft tokens, or DFlash2
- llama.cpp, after [Unsloth](https://unsloth.ai/docs/models/qwen4): `--spec-type draft-mtp --spec-draft-n-max 2`
- Flare uses the ones in its model file unless you start it with `--mtp-draft-tokens 0`

## A small try without a card

This shows that KVDeck runs and talks to a server. It stores no files, and the model is tiny. Linux x86-64, about 0.5 GB of downloads. Checked on December 25 and 26, 2026. You need `curl`, and on a very small system the package `libgomp1`.

```bash
# terminal 1: llama.cpp's own server,
# in a folder of its own, not in your project
mkdir -p ~/llama && cd ~/llama
V=b13642
F=llama-$V-bin-ubuntu-x64.tar.gz
curl -LO \
  https://github.com/ggml-org/llama.cpp/releases/download/$V/$F
tar xzf $F
./llama-$V/llama-server --port 8080 \
  -hf bartowski/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M

# terminal 2, with KVDeck installed (README, step 3)
. ~/kvdeck/bin/activate
echo "The code word is MARIGOLD." > notes.txt
kvdeck chat --backend http://127.0.0.1:8080 \
  --no-tools -p @notes.txt \
  "What is the code word?"
```

`--no-tools` stops the model from reading, editing or running anything by itself: KVDeck runs no tool, whatever the model tries.
