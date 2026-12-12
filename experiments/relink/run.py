"""Replay a frozen case list against a dedicated, already-running Helios fork."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import urllib.request
import uuid


def digest(tape):
    return hashlib.sha256(str(tape).encode("ascii")).hexdigest()


def answer(case, index):
    x = case["operand"]
    k = case["params"][min(index, 2)]
    if case["family"] == "section":
        return abs(x // k)
    if case["family"] == "offset":
        return x % k
    if case["family"] == "origin":
        return abs(x + k)
    raise ValueError("unknown operation")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def request(port, route, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{route}", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=45) as response:
        if route == "metrics":
            return response.read().decode()
        return json.load(response)


def counts(api):
    names = ("requests_admitted_total", "requests_completed_total", "requests_failed_total",
             "requests_cancelled_total", "prefill_tokens_total", "generated_tokens_total",
             "active_requests", "pending_requests")
    result = {line.split()[0][6:]: int(float(line.split()[1]))
              for line in api("metrics").splitlines()
              if line.startswith("flare_") and line.split()[0][6:] in names}
    require(result["active_requests"] == result["pending_requests"] == 0, "server occupied")
    return result


def letter_case(case):
    """Change one decision ID. Keep the whitespace and all other IDs fixed."""
    label = {5: "A", 8: "B"}[case["label"]]
    tape = case["tape"].copy()
    require(tape[7] == 15 + case["label"], "unexpected marker")
    tape[7] = {"A": 32, "B": 33}[label]
    work = case["work"].replace("export label: " + str(case["label"]), "export label: " + label, 1)
    return dict(case, tape=tape, work=work, label=label)


def grammar(case):
    def literal(tokens):
        return " ".join(f"<[{t}]>" for t in tokens)
    rule = "start: " + literal(case["tape"]) + " /[0-9]/"
    if case["middle"]:
        suffix = " /[A-J]/" if isinstance(case["label"], str) else " /[0-9]/"
        rule += " " + literal(case["middle"]) + suffix
    return rule


def complete(api, model, keys, case, condition, timeout=35):
    name, index, action, trigger = condition
    agent = "reader_" + uuid.uuid4().hex
    params = {"steering_scale": 0.0}
    tape, middle = case["tape"], case["middle"]
    candidates = [answer(case, n) + 15 for n in range(3)]
    require(len(set(candidates)) == 3 and all(15 <= i <= 24 for i in candidates),
            "answer labels must distinguish three revisions")
    payload = dict(model=model, prompt=case["prompt"], temperature=0.0, seed=42,
                   max_tokens=69632, core_parameters=params, stream=False, logprobs=0,
                   logprob_token_ids=list(range(15, 25)), return_tokens_as_token_ids=True,
                   grammar=grammar(case), kvlink_agent_id=agent, kvlink_brick_ids=[keys[index]],
                   kvlink_tail_only=True, kvlink_compose_mode="naive_last")
    before = counts(api)
    event = {}
    started = time.monotonic()
    # Only one inference request runs. The controller polls that request.
    with ThreadPoolExecutor(max_workers=1) as client:
        pending = client.submit(api, "v1/completions", payload)
        while action and not pending.done():
            require(time.monotonic() - started < timeout, "swap trigger timeout")
            live = [r for r in api("v1/kv/active")["active"] if r["agent_id"] == agent]
            if live and live[0]["generated_tokens"] >= trigger:
                swap = dict(agent_ids=[agent], core_parameters=params)
                if action == "change":
                    swap.update(page_start=0, page_end=4, replacement_brick_id=keys[2])
                event, = api("v1/kv/hotswap", swap)["results"]
                require(event["agent_id"] == agent and event["status"] == "hotswapped",
                        "swap target or acknowledgement mismatch")
                require(event["injected_tokens"] == event["excised_pages"] == 0 and
                        event["paused_at_consumed_tokens"] == event["new_consumed_tokens"],
                        "intervention modified the cursor")
                break
            time.sleep(.003)
        response = pending.result()
    after = counts(api)
    diff = {k: after[k] - before[k] for k in before}
    require(diff["requests_completed_total"] == 1 and
            not diff["requests_failed_total"] and not diff["requests_cancelled_total"],
            "unreconciled completion")
    require(bool(event) == bool(action), "missed intervention")
    if event:
        require(trigger <= event["paused_at_generated_tokens"] <= len(tape),
                "answer may have been sampled before intervention")
    choice, = response["choices"]
    lp = choice["logprobs"]
    ids = [int(t.split(":")[1]) for t in lp["tokens"]]
    free = len(tape)
    require(ids[:free] == tape and len(ids) == free + 1 + len(middle) + int(bool(middle))
            and ids[free+1:free+1+len(middle)] == middle, "forced tokens differ")
    expected_text = case["work"] + str(ids[free] - 15)
    if middle:
        label = chr(ids[-1] - 32 + ord("A")) if isinstance(case["label"], str) else str(ids[-1] - 15)
        expected_text += case["separator"] + label
    require(choice["text"] == expected_text, "text disagrees with token IDs")
    scores = [lp["top_logprobs"][free][f"token_id:{i}"] for i in candidates]
    require(all(math.isfinite(x) and -9999 < x <= 0 for x in scores), "missing probability")
    all_digits = [lp["top_logprobs"][free][f"token_id:{i}"] for i in range(15, 25)]
    require(all(math.isfinite(x) and -9999 < x <= 0 for x in all_digits), "missing digit probability")
    return dict(name=name, digit_logp=all_digits, answer=ids[free], recall=ids[-1] if middle else None,
                logp=scores, emitted=len(ids), forced_sha256=digest(ids[:free]),
                middle_sha256=digest(ids[free+1:free+1+len(middle)]),
                completion=response["usage"]["completion_tokens"], engine=diff["generated_tokens_total"],
                fresh=diff["prefill_tokens_total"], finish=choice["finish_reason"],
                cursor=event.get("paused_at_consumed_tokens"),
                generated_at_swap=event.get("paused_at_generated_tokens"), swap_ms=event.get("hotswap_ms"))


def run(study, out, port, guard=lambda: None):
    api = lambda route, body=None: request(port, route, body)
    fixture = "transfer" if study == "letters" else study
    config = json.loads((Path(__file__).parent / (fixture + ".json")).read_bytes())
    if study == "letters":
        config["cases"] = [letter_case(c) for c in config["cases"]]
    model, = api("v1/models")["data"]
    require(model["id"] == "WARMIND-Qwen4-35B-A3B-DUO" and model["max_model_len"] >= 70000,
            "unexpected model or capacity")
    require(not api("v1/kv/bricks")["bricks"], "use a dedicated server with an empty registry")
    out.mkdir(exist_ok=False)
    reports = []
    for number, case in enumerate(config["cases"]):
        guard()
        keys = []
        rows = []
        builds = []
        try:
            for i, block in enumerate(case["blocks"]):
                keys.append("revision_" + uuid.uuid4().hex)
                reply = api("v1/kv/extract", dict(brick_id=keys[-1], body_tokens=block["ids"],
                            core_parameters={"steering_scale": 0.0}))
                require(reply["n_tokens"] == len(block["ids"]) == 256 and
                        reply["n_pages"] == 4 and reply["orig_pos_offset"] == 0, "wrong geometry")
                builds.append(reply["extract_ms"])
            for condition in case["rows"]:
                guard()
                if condition[1] == 3 and len(keys) == 3:
                    # A fresh handle for the target, without any previous chat.
                    keys.append("independent_" + uuid.uuid4().hex)
                    reply = api("v1/kv/extract", dict(brick_id=keys[-1], body_tokens=case["blocks"][2]["ids"],
                                core_parameters={"steering_scale": 0.0}))
                    require(reply["n_pages"] == 4 and reply["orig_pos_offset"] == 0, "reader geometry")
                    builds.append(reply["extract_ms"])
                row = complete(api, model["id"], keys, case, condition)
                rows.append(row)
                print(number, row["name"], row["answer"]-15, row["recall"], row["cursor"], flush=True)
                with (out / "events.jsonl").open("a") as stream:
                    stream.write(json.dumps([number, row], allow_nan=False) + "\n")
            reports.append(dict(rows=rows, extract_ms=builds))
        finally:
            present = {b["brick_id"] for b in api("v1/kv/bricks")["bricks"]}
            owned = sorted(present.intersection(keys))
            if owned:
                api("v1/kv/evict", dict(brick_ids=owned, delete_files=False))
            require(not api("v1/kv/bricks")["bricks"], "unexpected registry contents at release")
    (out / "results.json").write_text(json.dumps(reports, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("pilot", "transfer", "letters"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    run(args.study, args.out, args.port)
