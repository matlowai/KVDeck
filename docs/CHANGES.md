# What changed for people who use KVDeck

The short list, newest first. For everything else there is the [commit log](https://github.com/matlowai/KVDeck/commits/main). No version numbers here: the package has said `0.5.1` since early December, and nothing has been released since. Update with `pip install -U --force-reinstall "git+https://github.com/matlowai/KVDeck.git"`.

## December 26, 2026

- **A new file in a large project is stored in a second or two, not half a minute.** As soon as a file had left, the model server read all loaded text again for the next new file, and often once more for another one. KVDeck now stores a new file behind the text that the server read last. Three new files after five had left took 1.6 instead of 34.9 seconds with 400,000 tokens loaded, and 1.1 instead of 11.3 with 150,000 (the middle of 28 rounds each). Facts asked by name were right as often as before: 96.9 against 97.0 of 100, in 14 projects with one model. Now and then all is still read once. A new file can now remember something of files that had left before it came; hide or forget such a file, and what was stored behind it is stored again at once. This holds for Studio, its coding agent and `kvdeck chat`. [How it was found, and what was not tested](journey/how-a-perfect-law-fell.md#one-new-file-and-everything-was-read-again).
- **Forget has a button.** It stands under `⋯` beside a loaded file, in both versions of the page, and `kvdeck chat` has `/forget FILE`. It takes a file's text out for good, and says beforehand what goes and what stays. It now also names another KVDeck of yours that has taken the file out but still has others stored behind it. Until now Forget was only a call of Studio's server. [What stays where](STUDIO.md#what-stays-on-your-disk).
- **A question right after an edit or a commit mixes up old and new lines less often.** The files stored after the changed one still remember its old line until KVDeck has a quiet moment. Now they go along as plain text until then, as long as KVDeck expects that to take the server a second at most for this question; with several questions at once it can take longer. Lists of which files hold the old or the new line were right 429 of 440 times, and 351 without it. Above that second nothing has changed, and in large decks that is the usual case. The answer says what went along, also to an agent that asks through KVDeck. The setting is "Questions right after a change". [Numbers and limits](journey/how-a-perfect-law-fell.md#right-after-a-commit).

## December 24 and 25, 2026

- **The coding agent writes in the whole project** without asking for ordinary files. Afterwards one line says what was changed, with "Undo all of it". Since December 25 it runs its commands without asking too. It still asks before a command whose words show that it sends something away, deletes outside of the project or the like, and before it writes files that start by themselves (git hooks, `.vscode`, CI). To be asked before every command, set "Commands of the coding agent" to `ask`.
- **Undo goes on after a restart.** The steps, and every text that Undo took away or wrote over, are kept on your disk. That means the old text of a file stays there too, also after you close KVDeck. See [what stays on your disk](STUDIO.md#what-stays-on-your-disk).
- **After a restart the loaded files are there again**, read anew if they have changed.
- **A full card:** KVDeck moves files out by itself, says so, and says which files an answer was made without.
- **A Stop button** that really ends the answer on the server.
- **You choose who answers**: your own servers, or OpenAI, Claude, Gemini and OpenRouter with your key. Claude and Gemini have been tried against imitated services only.
- **Models with less room than 65,536 tokens** can run and get the room they have.
- **`kvdeck chat` sends the conversation along** and answers from the files as they are on the disk now.
- **Studio v2 fits a phone** (`/v2/`).

## December 23, 2026

- **`kvdeck chat` no longer mixes up similar files.** Until then it stored every file on its own, and files of the same kind could hide each other. Studio did not have this fault. Now each file is stored behind the files already loaded, as in Studio. Asked through the chat on Qwen4 with [our Flare fork](https://github.com/matlowai/hyperflare-inference): of 60 questions on real settings files the old chat had 25 right, the new one 59, normal reading 58 (one run). [More numbers](journey/real-codebases.md#the-terminal-chat).
- **Cutting a passage out of a loaded file holds.** Models do not get the passage when the file is loaded again, edited, restored from a saved set, or when you switch conversations. If the cut lines are edited, the changed lines stay out too, and Memory Lab says so with a button to take the cut back. The cut goes along when the file or its folder is renamed or copied. Cuts belong to the project folder: if you rename that folder, make them again. A cut hides the passage and its changed lines, not the same thing said elsewhere, and a command that a coding run starts can still print it. For something that a model must never see, take it out of the file or block the whole file with a deny rule. `kvdeck chat` and `kvdeckd` keep cuts and deny rules too.
- **A line you delete leaves the stored beginnings of other files too.** Files are stored one behind the other, so the old text of an edited file used to stay in the store of the files behind it. Now those files are stored again quietly right after the next answer, one at a time. If you close KVDeck before that, the old text stays in the state folder until you open it again.
- **Lines that nobody changed stay exactly as they were**, with their Windows line ends and bytes that are not UTF-8. This holds for Studio and for the terminal program.
- **Pi:** KVDeck works with text there and says so.

## December 22, 2026: please update if your copy is older

- **Studio's chat sent every message to the model as one line.** Line breaks and indentation were lost, so questions about pasted code, tracebacks or YAML got poor answers. In a small test with pasted code (24 questions, Qwen4), 3 were right before the repair and 21 after it.
- **The rule for storing files changed.** Files that were all stored behind the same opening text could hide each other. [How it was found](journey/how-a-perfect-law-fell.md), with the repairs for [quoting after a file leaves](journey/how-a-perfect-law-fell.md#when-a-file-leaves) and for [files that never met](journey/how-a-perfect-law-fell.md#files-that-never-met).
- **Forget** now also holds when it is pressed while another file is still being read. If you may have done that before (not with Flare as the server), load the file once more and press Forget again.
- **Edits:** when a file and a part of it were loaded, or a file was taken out, changed and put back, the model could still get the old text.
- **A second cut from an editor could hit the wrong place** and still say ok. Now nothing is cut unless the marked text stands there. If you cut more than one passage out of a file with an older version, load the file again and make the cuts once more.
