"""Private matched-context capture primitives. No raw text in receipts."""
from hashlib import sha256
import json


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError('invalid counter')
    return value


def capture(arm, request_id, evidence, usage):
    if arm not in ('C','D') or not isinstance(request_id,str) or not request_id.strip():
        raise ValueError('invalid identity')
    required = {'messages','revisions','tools','template','positions','tokens','sampling'}
    if set(evidence)!=required or not all(evidence.values()):
        raise ValueError('missing or unexpected evidence')
    logical = count(usage['prompt_tokens'])
    generated = count(usage['completion_tokens'])
    details = usage.get('prompt_tokens_details') or {}
    cached = details.get('cached_tokens')
    if cached is not None and count(cached)>logical:
        raise ValueError('cache exceeds logical')
    return dict(arm=arm, request_id=request_id, evidence=digest(evidence), logical=logical,
                generated=generated, cached=cached, fresh=None if cached is None else logical-cached)


def matched(c,d):
    return (c['arm']=='C' and d['arm']=='D' and c['request_id']!=d['request_id']
            and c['evidence']==d['evidence'] and c['logical']==d['logical']
            and c['fresh'] is not None and d['fresh'] is not None)
