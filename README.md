# KVDeck

**KVDeck keeps the files of your project loaded in a model's KV cache, each as a piece of its own.** Edit a file, and that file is read again. In a large project you do not wait until everything behind it has been read too. Files can come and go.

An ordinary prompt cache (prefix cache) is one long strip. A change near the start costs a new reading of all that follows. KVDeck stores each file as a piece and joins the pieces for every question. A piece can be replaced, moved, parked in the computer's memory and brought back. Several agents in the same project can use the same pieces.

It does this for a chat and a coding agent, in the browser and in the terminal.

*Storing files needs a big card: we use one with 96 GB. [With a smaller card or none](#without-such-a-card) you can still try KVDeck, without the speed.*

**How fast.** Six public repositories, files loaded beforehand and not changed since. Seconds from the question to the first word you see:

| Loaded | Read anew | Prompt cache | KVDeck |
|---|---:|---:|---:|
| 60,000 tokens | 2.62 | **0.15** | 0.35 |
| 150,000 tokens | 6.74 | **0.17** | 0.50 |
| 150,000, eight questions at once | 52.6 | **0.77** | 1.25 |

*Asked through KVDeck itself, without the browser, on our Flare server with Qwen4-35B-A3B and an RTX PRO 6000 Max-Q, December 26, 2026. Middle values, one seed. The prompt cache had read exactly these files before. In the slowest repository KVDeck needed 0.65 seconds with 150,000 tokens. [The whole test](docs/journey/real-codebases.md#prepared-files-through-the-whole-program).*

**If the same files stay unchanged and in the same order, an ordinary prompt cache is the better choice. KVDeck is for files that come, go and change.** Loading 150,000 tokens takes 11.5 seconds. In this test that paid after two questions against reading anew, and never against the cache.

**When a file does change:** eight agents share a project of about 150,000 tokens. Seconds until all eight have begun to answer / until all are done:

| What happened | KVDeck | Prompt cache, one asks first, the others wait for its first word | Prompt cache, nobody waits |
|---|---:|---:|---:|
| A file near the beginning is edited | **3.3 / 10.0** | 8.8 / 13.5 | 52.1 / 57.1 |
| The same, the agents come over ten seconds | **1.4 / 6.8** | 7.4 / 12.4 | 36.5 / 40.8 |
| The last file is edited | 2.8 / 11.7 | **1.9 / 8.3** | not asked |
| Nothing has changed | 1.2 / 6.7 | **0.6** / 6.7 | as one first |
| The agents ask again | 2.0 / 7.6 | **1.3 / 6.4** | as one first |

*Bold: sooner than every other way in the row, by bars that were set before the test. Mean of six public projects, through KVDeck itself, Qwen4-35B-A3B, RTX PRO 6000 Max-Q, December 26, 2026, before the change of December 27. In the second row it is the longest of the eight waits. Right answers were level. [The test, also with 60,000 tokens](docs/journey/real-codebases.md#eight-agents-through-the-whole-program).*

**So in this test the earlier in the project the edited file stood, the more KVDeck gained. When only the last file changed, or none, the prompt cache was sooner.**

**Are the answers as good?** As far as we can see, yes or nearly. On [real work](docs/journey/real-codebases.md#real-work-december-28-2026), 78 real commits done again by the coding agent and 380 questions about 38 real projects, 428 of 458 were right with KVDeck and 433 with everything as text (-1.1 points, 95% range -2.8 to +0.6). With prepared files (the first table) 178 of 180 were right with KVDeck, 176 with the prompt cache, 177 read anew. With eight agents it was 559 of 576, and 552 with the prompt cache. Asked at the model server itself, with 102,000 to 767,000 tokens loaded, 226 of 240 with stored files and [227 with plain text](docs/journey/real-codebases.md#large-projects-and-large-files). On seven whole projects with edits and swapped files it was 996 of 1,080, and 1,008 with plain text. [How we tested](docs/journey/real-codebases.md), and [where it goes wrong](#what-can-go-wrong). Since December 27 the server reads less again after an edit. In our test of that at the engine, with large projects, 689 of 768 answers were right, 696 the way before and 689 as plain text. That may be chance or a small loss, and you can [switch it off](docs/STUDIO.md#settings-worth-knowing).

**Compared with CacheBlend, we are level.** In our first test it looked worse: 413 of 560 right, against our 508 and 529 with plain text. The cause was a mask in LMCache 0.3.10 that let tokens being read again see the text after them. Others had reported it before us. With our repair CacheBlend gets 508 too (Qwen3-8B, one run). When every file is stored alone and joined later, the repaired one got 263. Our pieces are stored behind their neighbours instead. On Qwen4-35B-A3B they can then be put in a new order without reading anything again: 92.1% right, as with plain text. On Qwen3-8B a new order cost 12 points. A file that leaves or changes can make a repair necessary. [The comparison](docs/journey/cacheblend.md).

## Which engine

Storing and joining files needs an engine that can do it. Most cannot. With them KVDeck still works, but the files go along as plain text and you get none of the above.

| Engine | Files stored and joined | State |
|---|---|---|
| [**Flare, our fork**](https://github.com/matlowai/hyperflare-inference#run-kvdeck-on-this-fork) | **Yes** | The one we use and test every day. RTX PRO 6000 Blackwell, Linux, Qwen4-35B-A3B |
| [PyTorch](docs/ENGINES.md#pytorch) | Yes, slowly | For trying it out with small models, also without a card |
| [llama.cpp, with our patch](docs/ENGINES.md#llamacpp) | Yes, but behind | Last tested with a full model in early December, before we changed how files are stored |
| [vLLM](docs/ENGINES.md#vllm) | Not yet | Text only today. A connector for unpatched vLLM is in the works and not public |
| [SGLang](docs/ENGINES.md#sglang) | No | Text only |
| [Ollama](docs/ENGINES.md#ollama) | No | Text only, and not tested. It would have to be changed |
| [NVIDIA's own Flare](docs/ENGINES.md#flare) | No | It lacks the routes that our fork adds |
| [Claude, Gemini, OpenAI, OpenRouter](docs/ENGINES.md#services) | No | Text only |

What was tested, with which version, on which card and when: [docs/ENGINES.md](docs/ENGINES.md).

## Start it

You need Linux, an RTX PRO 6000 Blackwell (96 GB), 45 GB of disk for the model, Rust 1.88 or newer and Python 3.11 or newer. Take Rust from [rustup.rs](https://rustup.rs), as below. With the `cargo` packages of Ubuntu 24.04 the build stopped with an error. The model also keeps a table of 20.5 GB in the computer's memory. An RTX 5090 has the same kind of chip and less memory. [We have not tested it](docs/ENGINES.md#flare).

**1. Build the engine.** About 18 minutes of processor time, shared among your cores. No CUDA toolkit needed.

```bash
sudo apt update
sudo apt install git curl build-essential \
  cmake ninja-build nasm pkg-config \
  protobuf-compiler \
  libssl-dev liburing-dev python3-venv
# Rust, if you do not have it yet
curl --proto '=https' --tlsv1.2 -sSf \
  https://sh.rustup.rs | sh -s -- -y
. "$HOME/.cargo/env"
git clone \
  https://github.com/matlowai/hyperflare-inference
cd hyperflare-inference
cargo build --release --locked \
  --manifest-path flare-cli/Cargo.toml \
  --bin flare
```

**2. Start it.** The first start downloads the model (44 GB) and asks you to approve its publisher, `jcartu`.

```bash
./flare-cli/target/release/flare run \
  jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202 \
  --revision v2 --gpus 0 --port 8010 \
  --max-concurrency 8 \
  --mtp-draft-tokens 7 \
  --scheduler-policy throughput \
  --embedding-table-storage ram
```

**3. Start KVDeck** in a second terminal, in the folder of your project.

```bash
python3 -m venv ~/kvdeck
. ~/kvdeck/bin/activate
pip install \
  "git+https://github.com/matlowai/KVDeck.git"
kvlink-studio --workspace .
```

Open `http://127.0.0.1:8770/v2/`, load a few files and ask. In the terminal, with the same `. ~/kvdeck/bin/activate` before it, it is

```bash
kvdeck chat \
  --backend http://127.0.0.1:8010
```

Ask, or say what you want changed: the coding agent finds the files by itself, changes them and runs commands in the folder. `/diff` shows what it changed, `/undo` takes it back, and `/load src/app.py` puts a file in front of the model from the start.

**A second model.** One card seldom has room for two. Choose another model in the menu at the model's name, or with `/model` in the terminal, and KVDeck asks "Unload X and load Y?". After your yes it ends the one server, starts the other and reads your loaded files again. If the new one does not start, the old one comes back. If both fit, both stay.

KVDeck can start most model servers that it has once seen running on this computer. Or write one into `~/.config/kvdeck/servers.json`, here the same model for llama.cpp:

```json
{"servers": [{
  "address": "http://127.0.0.1:8011",
  "model": "Qwen4-35B-A3B-GGUF",
  "start": "llama-server -m /path/to/model.gguf -a Qwen4-35B-A3B-GGUF --port 8011 -ngl 99 -c 262144 -np 4 --kv-unified --jinja"
}]}
```

A server that already runs, on this computer or in your network, needs no file: "Add a server…" in the menu at the model's name takes its address.

With llama.cpp's own server your files go along as plain text. A server that you have started yourself is not ended by KVDeck: it says so, and goes on when you have ended it.

*Tried on December 27, 2026, on one card, three times from our engine to llama.cpp and back, with 11 files of 37,000 tokens loaded. From the yes until the new model was there: 25 to 27 seconds to llama.cpp, 11 seconds to our engine. Then the files were read again, and the first answers took up to 28 seconds more. All 188 questions about the files were answered right.*

Your own agents can use the page that is open. For Claude Code:

```bash
claude mcp add --scope user kvdeck -- \
  ~/kvdeck/bin/kvdeck mcp
```

Codex, agy and Pi: [course, module 7](docs/course/modules/M07_agentic_memory_and_kvcores.md).

*What we checked on December 26, 2026: step 1 and the installation of step 3 on a fresh Ubuntu 24.04. The day before, step 3 in the terminal against our own server, which runs a build of the same code with the same model. Step 2 has not been run in exactly this form, because our server starts from a local copy of the model.*

The model is a community build of Qwen4-35B-A3B. It carries a switch that makes it refuse less. The switch is off unless a request turns it on, and KVDeck does not.

## What can go wrong

- **The card fills up.** Each stored file also has a copy of the model's running state. A file of 1,400 tokens takes about 90 MB with it and 15 MB without. A Flare server from December 28, 2026 on keeps that state on the card only for the first piece and the last four, and the others in the computer's memory. When the card is full, KVDeck moves files to the computer's memory or leaves them out, and says which files an answer was made without.
- **Projects full of near twins** are the worst case. With eight people at once and half the files changed before every question, KVDeck was slower than the prompt cache: 17.5 seconds to the first token against 8.6 (27 questions, one seed). In the worst of our look-alike sets it was right 334 of 360 times, plain text 340.
- **Files loaded at different times** have not read each other. With questions about real settings we saw no loss (20 of 700 answers took another file's value, plain text 20). Where every file had a line of the same name, the model mixed them up in 48 of 1,392 answers, with plain text in 5. KVDeck sends the text of the file that you name along, and then it was 11 of 1,709 against 4.
- **Right after an edit** the first token can come later than with a prompt cache, because the changed file is read when you ask, and files stored after it go along as plain text while that is quick. Where they are too many, as in most large decks, only those go that still have a removed line. About the others, or when even these are too many, the answer can mix up old and new lines; KVDeck then says so. [Times for everyday work](docs/journey/real-codebases.md#everyday-work-timed-fairly).
- **Old text stays on your disk.** Undo works after a restart, so the text from before an edit is kept, also after you close KVDeck. The files stored behind an edited one can hold traces of the old text until they are stored again, shortly after the next answer. A file that you only take out can leave traces too, also in files that you load later. "Forget" removes a file's text from Undo and from the engine, but not from recorded chats. If another KVDeck of yours still has it, the text can come back to the engine with that one's next question, and Forget says so. [What stays where](docs/STUDIO.md#what-stays-on-your-disk).
- **Hidden files are hidden from the model's file tools and searches.** Of what a command prints, a search loses the lines of hidden files, and for other output with their text you are asked. Changed text and short lines are not noticed, and Pi's own commands are not checked. If a project holds secrets, work on a copy.
- **What is hidden without your doing is your choice:** files with passwords, keys in what your other agents get, files that Git ignores, and which kinds of files are listed. Four switches on the Settings page, or `/settings` in the terminal, for one project or for all. Only you turn them. A project's folder can only ask for more to be hidden.
- **One model.** Nearly all our tests used Qwen4-35B-A3B. With others we have [small tests only](docs/journey/other-models.md). The main fault, files that were stored without their neighbours, was the same in all four others that we tried.

It is alpha software. Commands and file formats change.

## Without such a card

Install KVDeck first, with the first three commands of step 3 above. You do not need steps 1 and 2.

**See files being stored, slowly.** KVDeck can run a small model by itself, in [PyTorch](docs/ENGINES.md#pytorch), on the processor too. That is about 4 GB of downloads with the smallest model. Files are stored and joined there as well. It is slow and answers one question at a time. On December 25, 2026 it stored a file with a tiny model and answered, but tiny models often answer wrong. The quality tests are from early December.

**Use KVDeck with the server you have.** Files go along as text. You get the page, the agent, Undo, search and the rules for hidden files, but nothing on this page about speed applies.

```bash
kvlink-studio --workspace . \
  --backend http://127.0.0.1:8080
```

KVDeck asks the server what it can do and prints one line if files go as text. If you have no server at all, there is a [try on the processor](docs/ENGINES.md#a-small-try-without-a-card) with a tiny model. It shows that the parts fit together, and nothing more.

**Notebooks.** [Nine of them](examples/README.md) run in Google Colab. They are from early December and use an older way of storing files.

## Read more

- [Our journey](docs/journey/README.md): how it works, in five minutes, and how our best rule turned out to be wrong. More: [inside a stored file](docs/journey/inside-a-brick.md) · [the echo chain](docs/journey/echo-chain.md), work in progress
- [How to test memory pieces](docs/journey/how-to-test-memory-bricks.md): 15 rules for anybody who reuses a KV cache
- [What did not work](docs/journey/what-did-not-work.md) · [Earlier work by others](docs/journey/kv-cache-as-ram.md#earlier-work-by-others)
- [Studio](docs/STUDIO.md) · [Terminal and Pi](docs/QUICKSTART_PI_AND_CHIMERA.md) · [What changed lately](docs/CHANGES.md)
- [Course](docs/course/README.md): 14 lessons on KV caches, no card needed
- [What is where in this repository](docs/ARCHITECTURE.md#what-is-where-in-this-repository) · [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md)
- [The record of December](docs/EARLY_DECEMBER.md): the older numbers, videos and benchmark tables that used to stand here · [All scores](docs/SCOREBOARD.md) · [Website with the videos](https://matlowai.github.io/KVDeck/)
- [Voice, audio and video](docs/CHIMERA.md): a research project beside this one

**Words.** In the code and the older pages a stored file is a **brick** or *KVBrick*, and *Helios* is the server inside Flare. Commands and the Python package are still called `kvlink`, KVDeck's first name. It was changed because [KVLink](https://arxiv.org/abs/2502.16002) (Yang et al., NeurIPS 2025) is another project.

## License

Code: [Apache 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), as you like. Texts and figures in `docs/`: CC BY 4.0. See [NOTICE](NOTICE). The voice in the launch video follows speaker p302 of the CSTR VCTK Corpus (CC BY 4.0).

To cite KVDeck, use [CITATION.cff](CITATION.cff) or the button "Cite this repository" on GitHub.
