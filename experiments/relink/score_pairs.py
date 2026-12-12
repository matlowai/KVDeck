"""Paired three-answer diagnostic for synthetic width edits.

Keep the three fixed labels in the same order in both histories. Log scores
are sums over all answer tokens including the delimiter. Conditional metrics
describe this small set only. No retained or hidden reasoning is required.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


WIDTHS = (16, 32, 24)
LABELS = tuple(divmod(-49, width) for width in WIDTHS)


@dataclass(frozen=True)
class Probe:
    old_width: int
    # Digest of the shared ordered target IDs including forced tape and probe.
    # Do not include the old history or storage allocation in this identity.
    target: str
    # Model, adapter, tokenizer, precision, sampler, positions and template.
    config: str
    # Bind scores to exact signed answers, independently of dictionary order.
    log_scores: dict[tuple[int, int], float]

    def scores(self):
        if set(self.log_scores) != set(LABELS):
            raise ValueError("three expected signed answers required")
        scores = [self.log_scores[label] for label in LABELS]
        if not all(math.isfinite(x) and x <= 0 for x in scores):
            raise ValueError("invalid sequence log probability")
        if math.fsum(math.exp(x) for x in scores) > 1 + 1e-6:
            raise ValueError("mutually exclusive answer probabilities exceed one")
        return scores


def _score_history(old, fresh, candidate, floor):
    if any(row.old_width != old.old_width for row in (fresh, candidate)):
        raise ValueError("mixed control histories")
    index = WIDTHS.index(old.old_width)
    vectors = [row.scores() for row in (old, fresh, candidate)]
    before, reference, actual = [v[2] - v[index] for v in vectors]
    gap = reference - before
    informative = (
        vectors[0][index] > max(v for j, v in enumerate(vectors[0]) if j != index) + floor
        and vectors[1][2] > max(vectors[1][:2]) + floor
    )
    scores = vectors[-1]
    peak = max(scores)
    weights = [math.exp(x - peak) for x in scores]
    mass = math.fsum(weights)
    return {
        "old_margin": before, "fresh_margin": reference, "candidate_margin": actual,
        "recovery": (actual - before) / gap if informative else None,
        "informative": informative,
        "current_beats_both": scores[2] > max(scores[:2]) + floor,
        "log_candidate_set_mass": peak + math.log(mass),
        "conditional_distribution": [v / mass for v in weights],
    }


def score_pair(left, right, *, margin_floor):
    """Each argument is (old, freshly linked, candidate) for one old width.

    Use only for equal-target forced tapes. Never apply the history distance
    to a chronological comparison whose two visible texts may legitimately differ.
    """
    if len(left) != 3 or len(right) != 3:
        raise ValueError("each history requires three observations")
    if (left[0].old_width, right[0].old_width) != WIDTHS[:2]:
        raise ValueError("the pair must start from 16 and 32 respectively")
    if not math.isfinite(margin_floor) or margin_floor < 0:
        raise ValueError("invalid calibrated margin floor")
    identities = {(r.target, r.config) for group in (left, right) for r in group}
    if len(identities) != 1 or not all(next(iter(identities))):
        raise ValueError("target or runtime configuration mismatch")
    a, b = [_score_history(*group, margin_floor) for group in (left, right)]
    def distance(x, y):
        return 0.5 * math.fsum(abs(p - q) for p, q in zip(
            x["conditional_distribution"], y["conditional_distribution"]))
    controls = [_score_history(g[0], g[1], g[1], margin_floor) for g in (left, right)]
    return {"from_16": a, "from_32": b, "candidate_conditional_tv": distance(a, b),
            "fresh_conditional_tv": distance(*controls)}
