# The echo chain (experimental)

**Work in progress. KVDeck does not use this yet.** This is version 10 of December 22, 2026, and it may still change. What it can and cannot do so far: [the echo chain page](../../docs/journey/echo-chain.md).

A memory brick is a file that a model has read once and stored. If it was read alone, the model later mixes it up with other bricks. KVDeck therefore reads each new file behind all files already loaded (since December 26, 2026 also behind some that have left). This script makes a much shorter text to put in front instead: the title of each earlier file, and the lines that look like the new file's own.

- `echo_front.py`: plain Python, no model, no other packages.
- `test_echo_front.py`: its tests. Run `python -m pytest experiments/echo_chain`.

```python
from echo_front import echo

front = echo(slot0, [text_of_a, text_of_b], text_of_c)
# Compile text_of_c behind `front`, for example with POST /v1/kv/extract of our Flare fork, then drop the front.
```

`slot0` is your fixed opening text. It has to end on a whole page of 64 tokens. Give `whole_pages=` a function that fills a text up to a whole page, or the engine glues its own filler to the next title.

**Is it better than what KVDeck does today?** Not on ordinary files. On 24 sets that it had never seen, asked three times, it got 95.2%, KVDeck's rule of December 22 94.1%, that rule with exact repairs 96.1%, normal reading 96.3%. It helps with near twins and rule sheets.

**After an edit:** compile the file at its old place with `echo(slot0, files_before, new_text, later=files_after)`. The file then sees how the others write the lines that changed.

**Near twins:** files with seven of ten equal lines stand in front whole, up to three. Keep `by_reference({name: text, ...}, body)` with each brick. After a file is edited or taken out, or when two sets of bricks are joined, `repairs(...)` names the bricks to compile again, mostly one. If you cannot compile again, use `twins=0`; the model then thinks much longer about near twins, and sometimes without end.

**Careful:** a front holds lines of other files. If you hide or delete a file, compile every brick again whose front was made with it. `left_in_front` tells you which lines came from where.
