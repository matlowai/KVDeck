"""Sampling settings by model family and kind of task, each from the maker's own page. The one place for them.

Never add a number from memory: Qwen 3.5, Qwen 3.8 and Qwen 4 differ, and thinking off has numbers of its own.
A model that is not listed gets nothing from KVDeck; its server then uses the model's own `generation_config.json`
(vLLM, SGLang), the values in the GGUF file (llama.cpp) or those of the core (Flare).
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Mapping, Optional

THINKING, CODING, DIRECT = "thinking", "coding", "direct"  # `direct`: thinking is switched off

_QWEN_THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
_QWEN_DIRECT = {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0}
_MUSE = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}

# (words in the model's name, settings by task). All pages read on 2026-12-24.
_FAMILIES: tuple[tuple[str, dict[str, dict[str, Any]]], ...] = (
    # huggingface.co/Qwen/Qwen4-35B-A3B, "Best Practices"; one set for all thinking work, coding too
    (r"qwen[-_ ]?4(?!\d|\.\d|b)", {THINKING: _QWEN_THINKING, DIRECT: _QWEN_DIRECT}),
    # huggingface.co/Qwen/Qwen3.8-27B, "Best Practices"
    (r"qwen[-_ ]?3[._]8", {THINKING: _QWEN_THINKING, DIRECT: _QWEN_DIRECT}),
    # huggingface.co/Qwen/Qwen3.5-35B-A3B, "Best Practices": "precise coding tasks" have their own set
    (r"qwen[-_ ]?3[._]5", {
        THINKING: {**_QWEN_THINKING, "presence_penalty": 1.5},
        CODING: {**_QWEN_THINKING, "temperature": 0.6},
        DIRECT: _QWEN_DIRECT,
    }),
    # huggingface.co/meta-models/Muse-Glimmer-1.5-30B, "Sampling Parameters", and its generation_config.json
    (r"muse[-_ ]?glimmer", {THINKING: _MUSE, DIRECT: _MUSE}),
)


OWN_KEYS = ("temperature", "top_p", "top_k")  # what a person can set for a model


def sampling_for(model: str, task: str = THINKING, own: Optional[Callable[[str], Mapping[str, Any]]] = None) -> dict[str, Any]:
    """The settings to send for this model and task: what the person has set for this model, else the maker's numbers.

    Empty when neither is there: the server then uses its own.
    """
    maker: dict[str, Any] = {}
    for words, by_task in _FAMILIES:
        if re.search(words, str(model or ""), re.IGNORECASE):
            maker = dict(by_task.get(task) or by_task[THINKING])
            break
    return {**maker, **(own(str(model or "")) if own else {})}


def leaves_out_earlier_thinking(model: str) -> bool:
    """Whether the maker wants the thinking before the last question left out: Qwen 3 and Qwen 3.5, "No Thinking Content in History"
    (huggingface.co/Qwen/Qwen3.5-35B-A3B and Qwen/Qwen3-32B, read on 2026-12-30). Their template does that by itself where the thinking stands in its
    field. Qwen 3.8 and Qwen 4 want all of it (their cards, "Disable Preserved Thinking" and "Thinking Control")."""
    return bool(re.search(r"qwen[-_ ]?3(?:[._]5)?(?![\d._])", str(model or ""), re.IGNORECASE))


def least_thinking(model: str) -> dict[str, Any]:
    """What a request says so that this model thinks as little as it can, for a small question of KVDeck's own."""
    if re.search(r"muse[-_ ]?glimmer", str(model or ""), re.IGNORECASE):
        return {"reasoning_effort": "low"}  # its template has no "off", and "low" is the least of the four that it knows
    if re.search(r"qwen", str(model or ""), re.IGNORECASE):
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "low"}  # each server and template takes what it knows


def own_value(key: str, value: Any) -> Any:
    """A value of the person's, as it will be sent. Refused only where it cannot mean anything; how much a model takes its
    server says itself."""
    if key not in OWN_KEYS:
        raise ValueError(f"{key!r} is not a setting of a model that can be set here")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be a number, 0 or more")
    if key == "top_k":
        if value != int(value):
            raise ValueError("top_k must be a whole number")
        return int(value)
    if key == "top_p" and value > 1:
        raise ValueError("top_p is a share and cannot be above 1")
    return float(value)


def claude_takes(
    version: Optional[tuple[int, int]], values: Mapping[str, Any], *, thinking: bool = False, api_version: str = "2023-06-01",
) -> tuple[dict[str, Any], dict[str, str]]:
    """What of `values` goes to a Claude model, and for each that does not one sentence why.

    From Claude 4.7 on, and on API version 2026-10-21 for every model, a request with any of them is refused. A name
    without a version number is treated like a new model. With thinking switched on, older models take only a high top_p.
    """
    why: dict[str, str] = {}
    for key, value in values.items():
        if key not in OWN_KEYS:
            why[key] = f"Claude takes no {key}, so it is left out."
        elif version is None or version > (4, 6) or api_version >= "2026-10-21":
            why[key] = f"This Claude model takes no {key}, so it is left out."
        elif thinking and not (key == "top_p" and value >= 0.95):
            why[key] = f"Claude takes no such {key} while it thinks, so it is left out."
    if version and version >= (4, 5) and "temperature" in values and "top_p" in values and not {"temperature", "top_p"} & set(why):
        why["top_p"] = "This Claude model takes temperature or top_p, not both, so top_p is left out."
    return {k: v for k, v in values.items() if k not in why}, why
