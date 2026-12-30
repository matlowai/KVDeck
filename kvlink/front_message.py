"""What stands in front of every stored file: for the chat this alone, for the coding agent also the list of its tools (`agent_policy.front_with_tools`)."""

# It is part of what the files are stored behind: with another text all of them are stored once more, for everybody. Its wording decides
# how long a model thinks before an open answer. In the Studio the one before, with a warning never to fabricate, made it 2.4 times as
# long, with no more right answers (December 26, 2026, Qwen4-35B-A3B, 441 pairs). In a small screen the same words with and without "say
# so if something is not in them" gave the same picture. `kvdeck chat` had no warning but told the model that it was KV-OS and where VRAM
# and RAM are told apart: 3 times as long, with as many right answers (196 pairs). Measure before changing it.
FRONT_MESSAGE = "You are a helpful assistant for questions about the user's project. Answer from the files below."
