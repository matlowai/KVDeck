"""An old answer in the conversation says that its files have changed or were put away since. No network, no GPU."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kvlink.studio import cloud_chat, old_answers
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.kernel import StudioKernel

LONG = "# a line of the file\n" * 80
SINCE = "Since this answer"  # of a file that is gone
OLD = "This answer is old:"  # of a file that has changed
CURRENT = " changed after it. Where a changed file is loaded, that text is the current one."
GONE = " is no longer in front of you. The answer was given from the text of that time."


class Model(OpenAIFallbackAdapter):
    def __init__(self) -> None:
        super().__init__(base_url="http://127.0.0.1:1", default_model="m")
        self.answers, self.asked = [], []

    def health(self) -> dict[str, Any]:
        return {"live": True, "model_id": "m"}

    def stream_completion(self, model_id, messages, checkpoint_id=None, tail_only=False, max_tokens=262144, **_):
        self.asked.append(str(messages[-1]["content"]))
        yield {"type": "content", "delta": self.answers.pop(0)}
        yield {"type": "done", "completion_tokens": 9, "finish_reason": "stop"}


@pytest.fixture
def studio(tmp_path: Path):
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    for name in ("globals", "utils", "shelves"):
        (ws / "src" / f"{name}.py").write_text(f'{LONG}{name.upper()} = "old-{name}"\n', encoding="utf-8")
    model = Model()
    kernels = []

    def start() -> StudioKernel:
        kernels.append(StudioKernel(workspace_root=ws, adapter=model, state_dir=tmp_path / "state"))
        return kernels[-1]

    def ask(kernel: StudioKernel, question: str, *answers: str) -> str:
        """The conversation as the model reads it with this question."""
        model.answers = list(answers)
        list(kernel.stream_chat(question, thread_id="t", context_mode="kv_os", auto_page_turns=False))
        return model.asked[-1].partition("### ACTIVE CONVERSATION TAIL")[2].partition("### USER REQUEST")[0]

    yield ws, start, ask
    for kernel in kernels:
        kernel.time_machine.close()


def test_nothing_is_said_while_the_files_are_as_they_were(studio) -> None:
    ws, start, ask = studio
    kernel = start()
    for name in ("globals", "utils"):
        kernel.mount_file(f"src/{name}.py")
    ask(kernel, "What is GLOBALS in src/globals.py?", "old-globals")
    first = ask(kernel, "And UTILS?", "old-utils")
    assert "old-globals" in first and SINCE not in first and OLD not in first
    assert ask(kernel, "Thanks.", "Good.").startswith(first.rstrip().rpartition("### MOUNTED NOW")[0].rstrip())


def test_a_changed_file_is_named_at_the_answer_that_is_about_it(studio) -> None:
    ws, start, ask = studio
    kernel = start()
    for name in ("globals", "utils"):
        kernel.mount_file(f"src/{name}.py")
    ask(kernel, "What is GLOBALS in src/globals.py?", "old-globals")
    ask(kernel, "What is UTILS in src/utils.py?", "old-utils")
    (ws / "src/globals.py").write_text(f'{LONG}GLOBALS = "new-one"\n', encoding="utf-8")
    told = ask(kernel, "What is GLOBALS in src/globals.py?", "new-one")
    assert f"Assistant: old-globals\n[{OLD} src/globals.py{CURRENT}]" in told
    assert told.count(OLD) == 1 and OLD not in str(kernel.threads["t"]["turns"])
    # The answer that was given from the new text has no note, also after a restart.
    kernel = start()
    for name in ("globals", "utils"):
        kernel.mount_file(f"src/{name}.py")
    told = ask(kernel, "Once more?", "new-one")
    assert "Assistant: new-one\n" in told and "new-one\n[" not in told and told.count(OLD) == 1


def test_a_file_that_was_put_away_is_named_also_if_the_answer_does_not_name_it(studio) -> None:
    ws, start, ask = studio
    kernel = start()
    for name in ("globals", "shelves"):
        kernel.mount_file(f"src/{name}.py")
    ask(kernel, "How many jars does shelf 777 hold?", "9695")
    kernel.evict_brick("src/shelves.py", actor="human")
    told = ask(kernel, "Write a story.", "Once.")
    assert f"Assistant: 9695\n[{SINCE}, src/shelves.py{GONE}]" in told
    kernel.mount_file("src/shelves.py")
    assert "9695\n[" not in ask(kernel, "Go on.", "And then.")


def test_a_renamed_file_is_the_same_file(studio) -> None:
    ws, start, ask = studio
    kernel = start()
    kernel.mount_file("src/globals.py")
    ask(kernel, "What is GLOBALS?", "old-globals")
    (ws / "src/globals.py").rename(ws / "src/state.py")
    told = ask(kernel, "And now?", "old-globals")
    assert SINCE not in told and OLD not in told


def test_a_file_read_with_a_tool_is_named_when_its_text_has_gone(studio) -> None:
    ws, start, ask = studio
    kernel = start()
    ask(kernel, "How many jars?", '<tool_call>{"name": "read_workspace_file", "arguments": {"path": "src/shelves.py"}}</tool_call>', "9695")
    assert SINCE not in ask(kernel, "Thanks.", "Good.")  # it is still there
    for _ in range(3):
        told = ask(kernel, "And?", "Nothing.")
    assert "9695\n[Since this answer, src/shelves.py is no longer in front of you." in told


def test_a_file_that_is_hidden_now_is_not_named(studio) -> None:
    ws, start, ask = studio
    kernel = start()
    for name in ("globals", "shelves"):
        kernel.mount_file(f"src/{name}.py")
    ask(kernel, "How many jars?", "9695")
    policy = kernel.guardrails.get_policy()
    hidden = {**policy, "rules": [*policy["rules"], {"pattern": "src/shelves.py", "mode": "deny"}]}
    kernel.update_guardrails_policy(hidden, headers={"X-Studio-Human-Token": kernel.guardrails.human_token}, actor="human")
    told = ask(kernel, "Go on.", "Yes.")
    assert old_answers.WITHHELD in told and "9695" not in told and "shelves" not in told and "How many jars?" in told


def test_a_cloud_service_reads_it_too(studio) -> None:
    ws, start, ask = studio
    kernel = start()
    kernel.mount_file("src/globals.py")
    ask(kernel, "What is GLOBALS?", "old-globals")
    before, _ = cloud_chat._so_far(kernel, "t", kernel._effective_chat_view("t"))
    assert before[1]["content"] == "old-globals"
    (ws / "src/globals.py").write_text(f'{LONG}GLOBALS = "new-one"\n', encoding="utf-8")
    kernel.read_changed_files()
    after, _ = cloud_chat._so_far(kernel, "t", kernel._effective_chat_view("t"))
    assert after[1]["content"] == f"old-globals\n[{OLD} src/globals.py{CURRENT}]"


def test_one_note_says_both_of_a_changed_and_of_a_file_that_is_gone(studio) -> None:
    ws, start, ask = studio
    kernel = start()
    for name in ("globals", "shelves"):
        kernel.mount_file(f"src/{name}.py")
    ask(kernel, "How many jars?", "9695")
    (ws / "src/globals.py").write_text(f'{LONG}GLOBALS = "new-one"\n', encoding="utf-8")
    kernel.evict_brick("src/shelves.py", actor="human")
    told = ask(kernel, "Go on.", "Yes.")
    assert f"9695\n[{OLD} src/globals.py{CURRENT} {SINCE}, src/shelves.py{GONE}]" in told


def test_the_note_does_not_say_that_a_file_is_in_front_of_the_model(studio) -> None:
    """A loaded file can wait outside a full card, or find no room: then none of its text goes along. The change is a real one (Sphinx, 6f4fcc7b70)."""
    ws, start, ask = studio
    (ws / "src/version.py").write_text(f"{LONG}_in_development = False\n", encoding="utf-8")
    kernel = start()
    kernel.mount_file("src/version.py")
    ask(kernel, "What is _in_development?", "False")
    brick = next(b for b in kernel.active_bricks if b.get("file") == "src/version.py")
    kernel.active_bricks.remove(brick)
    kernel.vault_bricks[brick["id"]] = {**brick, "tier": "T4", "aside": True}
    (ws / "src/version.py").write_text(f"{LONG}_in_development = True\n", encoding="utf-8")
    kernel.read_changed_files()
    told = old_answers.as_told(kernel, kernel.threads["t"]["turns"], kernel._effective_chat_view("t"), "t")[0]["assistant"]
    assert told == f"False\n[{OLD} src/version.py{CURRENT}]" and "in front of you" not in told


def test_many_files_take_few_words() -> None:
    then = tuple((f"id{i}", f"f{i}.py", "a") for i in range(9))
    changed, gone = old_answers.note(then, {f"id{i}": (f"f{i}.py", "b") for i in range(9)}, set(), "How many?")
    assert len(changed) == 9 and gone == [] and old_answers._named(changed) == "f0.py, f1.py, f2.py and 6 more"
