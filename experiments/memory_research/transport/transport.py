"""Offline single-choice Studio line streams. Times are integer clock ticks."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path


def _prior(name):
    path = Path(__file__).resolve().parents[1] / name / (name + ".py")
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


capture = _prior("capture")
phases = _prior("phases")


def _check(ok):
    if not ok:
        raise ValueError("invalid or incomplete stream")


def _unique(pairs):
    result = dict(pairs)
    _check(len(result) == len(pairs))
    return result


def record(arm, key, evidence, start, lines, phase="chat"):
    """Consume (arrival, bytes) pairs. Use a private join key for phase rows."""
    previous = capture.count(start)
    _check(phase in ("chat", "follow-up"))
    _check(isinstance(key, str) and key.strip())
    _check(isinstance(evidence["revisions"], list) and all(evidence["revisions"]))
    _check(isinstance(evidence["template"], str) and evidence["template"].strip())
    identity = capture.digest(evidence)
    first = finish = usage = end = None
    for tick, raw in lines:
        _check(capture.count(tick) >= previous)
        previous = tick
        line = raw.strip()
        if not line or line.startswith(b":"):
            continue
        _check(end is None and line.startswith(b"data:"))
        body = line[5:].strip()
        if body == b"[DONE]":
            end = tick
            continue
        _check(usage is None)
        try:
            event = json.loads(body.decode(), object_pairs_hook=_unique)
        except ValueError:
            raise ValueError("invalid event") from None
        _check(isinstance(event, dict) and "error" not in event)
        choices = event.get("choices", [])
        _check(isinstance(choices, list) and len(choices) <= 1)
        if choices:
            choice = choices[0]
            _check(finish is None and isinstance(choice, dict))
            _check(choice.get("index", 0) == 0)
            delta = choice.get("delta", {})
            _check(isinstance(delta, dict))
            for field in ("reasoning_content", "reasoning", "content"):
                value = delta.get(field)
                _check(value is None or isinstance(value, str))
                if value and first is None:
                    first = tick
            calls = delta.get("tool_calls")
            if calls is not None:
                _check(isinstance(calls, list) and all(isinstance(x, dict) for x in calls))
                if calls and first is None:
                    first = tick
            finish = choice.get("finish_reason")
            _check(finish in (None, "stop", "length", "tool_calls", "content_filter"))
        if event.get("usage") is not None:
            usage = event["usage"]
            _check(finish and isinstance(usage, dict))
            _check({"prompt_tokens", "completion_tokens"} <= usage.keys())
            details = usage.get("prompt_tokens_details")
            _check(details is None or isinstance(details, dict))

    _check(end is not None and end > start and usage is not None)
    _check(capture.digest(evidence) == identity)
    row = capture.capture(arm, capture.digest(key), evidence, usage)
    if "total_tokens" in usage:
        _check(capture.count(usage["total_tokens"]) == row["logical"] + row["generated"])
    _check(len(evidence["tokens"]) == len(evidence["positions"]) == row["logical"])
    return dict(row, phase=phase, start=start, end=end, elapsed=end-start,
                ttft=None if first is None else first-start,
                finish_reason=finish, cutoff=finish == "length")


def reconcile_pair(c, d, intervals):
    """Intervals use the pseudonymous request keys returned by record."""
    if (not capture.matched(c, d) or c["phase"] != d["phase"]
            or c["finish_reason"] != d["finish_reason"]
            or c["finish_reason"] not in ("stop", "tool_calls")):
        raise ValueError("incomparable pair")
    return phases.journal([c, d], intervals)
