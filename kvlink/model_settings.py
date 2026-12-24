"""Sampling settings by model family and kind of task, each from the maker's own page. The one place for them.

Never add a number from memory: Qwen 3.5, Qwen 3.8 and Qwen 4 differ, and thinking off has numbers of its own.
A model that is not listed gets nothing from KVDeck; its server then uses the model's own `generation_config.json`
(vLLM, SGLang), the values in the GGUF file (llama.cpp) or those of the core (Flare).
"""
from __future__ import annotations

import re
from typing import Any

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


def sampling_for(model: str, task: str = THINKING) -> dict[str, Any]:
    """The settings to send for this model and task; empty when its maker's numbers are not known here."""
    for words, by_task in _FAMILIES:
        if re.search(words, str(model or ""), re.IGNORECASE):
            return dict(by_task.get(task) or by_task[THINKING])
    return {}
