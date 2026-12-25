"""Temperature, top_p and top_k: the person's value goes out where one is set, else the maker's, per model.

CPU only. Requests are built and not sent, or go to a pretended server on 127.0.0.1.
"""
import json
from types import SimpleNamespace

import pytest

from kvlink.model_settings import sampling_for
from kvlink.os_core.backend_bridge import BackendBridge
from kvlink.studio.adapters import AnthropicAdapter, GeminiAdapter, HeliosAdapter, OpenAIFallbackAdapter, OpenRouterAdapter
from kvlink.studio.config_registry import RuntimeConfigStore
from kvlink.studio.llama_adapter import LlamaCppAdapter

ASK = [{"role": "user", "content": "hello"}]
QWEN, MUSE, NOBODY = "Qwen/Qwen4-35B-A3B", "meta-models/Muse-Glimmer-1.5-30B", "Llama-3.3-70B-Instruct"


def three(body):
    return {k: body[k] for k in ("temperature", "top_p", "top_k") if k in body}


@pytest.mark.parametrize("adapter", [HeliosAdapter, OpenAIFallbackAdapter, LlamaCppAdapter])
def test_a_value_of_the_person_goes_out_as_it_is_and_only_for_that_model(adapter, tmp_path):
    store = RuntimeConfigStore(tmp_path / "config.json")
    store.set_own_sampling(QWEN, {"temperature": 0})
    store.set_own_sampling(NOBODY, {"top_k": 7})
    a = adapter(base_url="http://127.0.0.1:9")
    sent = lambda model: three(a.build_completion_payload(model, ASK, own_sampling=store.own_sampling))
    assert sent(QWEN) == {"temperature": 0.0, "top_p": 0.95, "top_k": 20}
    assert sent(MUSE) == {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    assert sent(NOBODY) == {"top_k": 7}
    store.set_own_sampling(QWEN, {"temperature": None})
    assert sent(QWEN) == three(sampling_for(QWEN))


def test_saving_another_setting_sets_nothing_of_a_model(tmp_path):
    store = RuntimeConfigStore(tmp_path / "config.json")
    store.update({"second_try": "on"})
    assert store.own_sampling(QWEN) == {} and store.sampling_never_sent() == {}
    assert json.loads((tmp_path / "config.json").read_text())["sampling_by_model"] == {}


def test_what_was_stored_and_never_sent_is_offered_and_not_used(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"temperature": 0.0, "top_p": 0.95, "top_k": 20}))
    store = RuntimeConfigStore(tmp_path / "config.json")
    assert store.sampling_never_sent() == {"temperature": 0.0} and store.own_sampling(QWEN) == {}
    store.update({"second_try": "on"})  # and it stays on offer after the file has been written anew
    again = RuntimeConfigStore(tmp_path / "config.json")
    assert again.sampling_never_sent() == {"temperature": 0.0}
    again.set_own_sampling(QWEN, {"temperature": 0.0})
    assert again.sampling_never_sent() == {} and again.own_sampling(QWEN) == {"temperature": 0.0}


def test_two_open_programs_see_each_others_values(tmp_path):
    studio, chat = RuntimeConfigStore(tmp_path / "c.json"), RuntimeConfigStore(tmp_path / "c.json")
    studio.set_own_sampling(QWEN, {"temperature": 0.2})
    assert chat.own_sampling(QWEN) == {"temperature": 0.2}


@pytest.mark.parametrize("values", [{"temperature": -1}, {"top_p": 1.5}, {"top_k": 1.5}, {"temperature": float("nan")}, {"seed": 1}])
def test_what_cannot_mean_anything_is_refused(values, tmp_path):
    with pytest.raises(ValueError):
        RuntimeConfigStore(tmp_path / "c.json").set_own_sampling(QWEN, values)


def test_no_limit_of_our_own(tmp_path):
    store = RuntimeConfigStore(tmp_path / "c.json")
    store.set_own_sampling(QWEN, {"temperature": 3.5, "top_k": 5000})
    assert store.own_sampling(QWEN) == {"temperature": 3.5, "top_k": 5000}


OWN = {"temperature": 0.0, "top_p": 0.5, "top_k": 7}


def test_what_a_service_does_not_take_is_left_out_with_a_sentence():
    own = lambda _: OWN
    claude = AnthropicAdapter(api_key="k")
    for model, sent in (("claude-opus-5-6", {}), ("claude-sonnet-4-6", {"temperature": 0.0, "top_k": 7})):
        assert three(claude.build_messages_payload(model, ASK, own_sampling=own)) == sent
        assert set(claude.sampling_taken(model, OWN)[1]) == set(OWN) - set(sent)
    assert three(claude.build_messages_payload("claude-sonnet-4-6", ASK)) == {}
    gemini = GeminiAdapter(api_key="k").build_generate_payload("gemini-3-pro", ASK, own_sampling=own)["generationConfig"]
    assert (gemini["temperature"], gemini["topP"], gemini["topK"]) == (0.0, 0.5, 7)
    openai = OpenAIFallbackAdapter(base_url="https://api.openai.com", api_key="k")
    assert openai.sampling_taken("gpt-4.1", OWN)[0] == {"temperature": 0.0, "top_p": 0.5}
    assert openai.sampling_taken("gpt-6", OWN)[0] == {} and "gpt-6" in openai.sampling_taken("gpt-6", OWN)[1]["temperature"]
    router = OpenRouterAdapter("https://openrouter.ai/api", "k", "x")
    router.listed = {"supported_parameters": ["temperature"]}
    assert router.sampling_taken("x", OWN)[0] == {"temperature": 0.0}


def test_the_terminal_hands_them_to_the_request(tmp_path):
    seen = {}

    class Adapter:
        name = "pretended"

        def stream_completion(self, model_id, messages, own_sampling=None, **kw):
            seen.update(own_sampling(model_id))
            yield {"type": "done"}

    bridge = BackendBridge(Adapter())
    bridge.own_sampling = lambda model: {"temperature": 0.0}
    bridge.resolve_model_id = lambda target=None: QWEN
    list(bridge.stream_completion(messages=ASK))
    assert seen == {"temperature": 0.0}


def test_the_page_says_whose_each_value_is_and_takes_it_back(tmp_path):
    from kvlink.studio.kernel import StudioKernel

    adapter = HeliosAdapter(base_url="http://127.0.0.1:9")
    adapter.health = lambda: {"live": True, "model_id": QWEN}
    (tmp_path / "ws").mkdir()
    k = StudioKernel(tmp_path / "ws", adapter=adapter, state_dir=tmp_path / "state")
    rows = lambda snap: {r["key"]: (r["value"], r["source"]) for r in snap["sampling"]["rows"]}
    assert rows(k.get_studio_config()) == {"temperature": (1.0, "maker"), "top_p": (0.95, "maker"), "top_k": (20, "maker")}
    assert rows(k.update_studio_config({"temperature": 0}))["temperature"] == (0.0, "yours")
    k.update_studio_config({"top_k": 3, "sampling_model": NOBODY})
    other = k.sampling_view(SimpleNamespace(answers_as={"model": NOBODY}))
    assert [r["source"] for r in other["rows"]] == ["server", "server", "yours"] and other["other_models"] == {QWEN: {"temperature": 0.0}}
    assert rows(k.update_studio_config({"temperature": None}))["temperature"] == (1.0, "maker")


def test_a_server_that_raises_a_temperature_of_0_is_noted():
    from kvlink.studio.adapters import note_raised_zero

    adapter = HeliosAdapter(base_url="http://127.0.0.1:9")
    note_raised_zero(adapter, SimpleNamespace(headers={"x-flare-sampling-clamped": "1"}), {"model": QWEN, "temperature": 1.0})
    assert adapter.raised_zero == set()
    note_raised_zero(adapter, SimpleNamespace(headers={"x-flare-sampling-clamped": "1"}), {"model": QWEN, "temperature": 0.0})
    assert adapter.raised_zero == {QWEN}
