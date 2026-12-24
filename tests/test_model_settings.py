"""Each model gets the settings its maker recommends for the task, and no model gets another one's."""
import pytest

from kvlink.chimera.chimerad import build_voice_greeting_llm_request
from kvlink.model_settings import CODING, DIRECT, sampling_for
from kvlink.studio.adapters import HeliosAdapter, OpenAIFallbackAdapter

ASK = [{"role": "user", "content": "hello"}]
TOOLS = [{"type": "function", "function": {"name": "edit", "parameters": {"type": "object"}}}]
FIELDS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")


def sent(adapter, model, tools=None):
    body = adapter(base_url="http://127.0.0.1:9").build_completion_payload(model, ASK, tools=tools)
    return {k: body[k] for k in FIELDS if k in body}


@pytest.mark.parametrize("adapter", [HeliosAdapter, OpenAIFallbackAdapter])
def test_settings_by_family_and_task(adapter):
    qwen4 = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
    assert sent(adapter, "WARMIND-Qwen4-35B-A3B-DUO") == sent(adapter, "Qwen/Qwen3.8-27B") == qwen4
    assert sent(adapter, "Qwen/Qwen4-35B-A3B", TOOLS) == qwen4
    assert sent(adapter, "Qwen/Qwen3.5-35B-A3B") == {**qwen4, "presence_penalty": 1.5}
    assert sent(adapter, "Qwen/Qwen3.5-35B-A3B", TOOLS) == {**qwen4, "temperature": 0.6}
    assert sent(adapter, "meta-models/Muse-Glimmer-1.5-30B") == {"temperature": 1.0, "top_p": 0.95, "top_k": 64}


@pytest.mark.parametrize("model", ["Llama-3.3-70B-Instruct", "Mistral-Medium-5", "Inkling-2-Small", "Qwen3-4B", "gpt-4.1", "auto"])
def test_an_unknown_model_keeps_the_settings_of_its_server(model):
    assert sampling_for(model) == {}


def test_thinking_off_has_its_own_numbers():
    off = {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0}
    assert sampling_for("qwen4", DIRECT) == off
    assert sampling_for("qwen4", CODING) == sampling_for("qwen4")  # its maker names one set for all thinking work
    _, body = build_voice_greeting_llm_request(target_base_url="http://127.0.0.1:9", brain_model="Qwen4-35B", voice_reasoning_effort="off")
    assert {k: body[k] for k in FIELDS} == off and body["chat_template_kwargs"] == {"enable_thinking": False}


def test_the_table_cannot_be_changed_by_a_caller():
    sampling_for("qwen4")["temperature"] = 0.0
    assert sampling_for("qwen4")["temperature"] == 1.0
