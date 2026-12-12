"""Offline arithmetic, recall, matched-word and null-control checks for the synthetic panels."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

MASK = (1 << 64) - 1
PAIRS = [(62515, 665733), (127738, 543114), (106038, 402010), (165987, 431257)]


def philox_word(seed, stop, decision):
    """Philox4x32-10 first word, using the fork's continuation key and logical counter."""
    if stop:
        seed ^= (stop * 0x9E3779B97F4A7C15) & MASK
        seed = ((seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        seed = ((seed ^ (seed >> 27)) * 0x94D049BB133111EB) & MASK
        seed ^= seed >> 31
    lo, hi = seed & 0xFFFFFFFF, seed >> 32
    a, b, c, d = decision - stop, 0, 0, 0
    for _ in range(10):
        x, y = 0xD2511F53 * a, 0xCD9E8D57 * c
        a, b = (y >> 32) ^ b ^ lo, y & 0xFFFFFFFF
        c, d = (x >> 32) ^ d ^ hi, x & 0xFFFFFFFF
        lo = (lo + 0x9E3779B9) & 0xFFFFFFFF
        hi = (hi + 0xBB67AE85) & 0xFFFFFFFF
    return a


def probabilities(scores, filtered=False):
    assert len(scores) == 10 and all(math.isfinite(s) and s <= 0 for s in scores)
    weights = [math.exp((s - max(scores)) / (0.7 if filtered else 1)) for s in scores]
    if filtered:
        cumulative = 0
        for threshold in sorted(weights, reverse=True):
            cumulative += threshold
            if cumulative >= 0.95 * sum(weights):
                break
        weights = [w if w >= threshold else 0 for w in weights]
    return [w / sum(weights) for w in weights]


def predict(scores, word):
    weights = probabilities(scores, filtered=True)
    u = (word + 0.5) / 2**32
    return next(i for i in range(10) if sum(weights[:i+1]) >= u)


def summarize(data, name):
    counts = Counter()
    groups = defaultdict(dict)
    misses = Counter()
    magnitude = {}
    for row in data[name]:
        i, rep, mode, level, arm, seed, stop, answer, recall, digits, labels = row
        case = data['cases'][i]
        alphabet, target = case['alphabet'], case['marker']
        assert answer in range(10) and recall in alphabet and target in alphabet
        assert level in (-1, 0, 1, 2) and mode in ('3', '5', 'free')
        assert (mode == 'free') == (level == -1)
        assert seed == PAIRS[level][int(bool(stop))]
        assert bool(stop) == (arm in ('pause', 'same') or arm.startswith('change'))
        key = (i, rep, mode, level)
        assert arm not in groups[key]
        groups[key][arm] = row
        counts['rows'] += 1
        counts['late'] += int(stop not in (0, 140))
        p = probabilities(digits)
        probabilities(labels)
        if mode == 'free':
            counts['arithmetic_open'] += 1
            counts['arithmetic_predicted'] += int(predict(digits, philox_word(seed, stop, 143)) == answer)
        else:
            assert answer == int(mode)
        counts['recall_predicted'] += int(alphabet[predict(labels, philox_word(seed, stop, 152))] == recall)
        if target != recall:
            misses[f'{target}>{recall}'] += 1
        if case['study'] == 'magnitude' and arm.startswith('change'):
            old = (5, 6, 8)[int(arm[-1])]
            magnitude[f'{rep}/{old}/{target}'] = [round(p[3], 6), answer, recall]
    levels = defaultdict(Counter)
    triplets = defaultdict(dict)
    changes = Counter()
    sparse = Counter()
    for (i, rep, mode, level), group in groups.items():
        case = data['cases'][i]
        expected = {'fresh', 'pause', 'same', 'change1'}
        if mode == 'free':
            expected.add('change0')
        if case['study'] == 'magnitude':
            expected.update(['old0', 'old1', 'old2', 'change2'])
        if set(group) != expected or any(r[6] not in (0, 140) for r in group.values()):
            counts['excluded_sets'] += 1
            continue
        slot = 143 if mode == 'free' else 152
        assert len({philox_word(r[5], r[6], slot) for r in group.values()}) == 1
        counts['complete_sets'] += 1
        a, b = group['pause'], group['same']
        counts['identical_controls'] += int(a[7:] == b[7:])
        if mode == 'free':
            if case['study'] == 'magnitude':
                for j in range(3):
                    old = group[f'old{j}']
                    r = group[f'change{j}']
                    changes['n'] += 1
                    changes['arithmetic'] += int(r[7] == 3)
                    changes['recall'] += int(r[8] == case['marker'])
                    changes['joint'] += int(r[7] == 3 and r[8] == case['marker'])
                    controls = [old, group['fresh'], a, b]
                    passed = a[7:] == b[7:] and old[7] == case['answers'][j]
                    passed &= all(row[7] == 3 for row in controls[1:])
                    passed &= all(row[8] == case['marker'] for row in controls)
                    changes['local_controls'] += int(passed)
                    changes['controlled_joint'] += int(passed and r[7] == 3 and r[8] == case['marker'])
            continue
        for r in group.values():
            if a[7:] == b[7:]:
                triplets[i, mode, r[4]][level] = r
            if case['alphabet'] == 'ACEGIKMOQS':
                sparse['n'] += 1
                sparse['misses'] += int(r[8] != case['marker'])
            c = levels[level]
            c['n'] += 1
            scores = r[10]
            c['unique_top'] += int(scores.count(max(scores)) == 1 and
                                   case['alphabet'][scores.index(max(scores))] == case['marker'])
            c['wrong'] += int(r[8] != case['marker'])
            if r[8] != case['marker']:
                marker_score = scores[case['alphabet'].index(case['marker'])]
                rank = 'below' if marker_score < max(scores) else (
                    'top' if scores.count(max(scores)) == 1 else 'tied')
                c['wrong_when_' + rank] += 1
            c['forward'] += int(ord(r[8]) - ord(case['marker']) == 1)
            c['backward'] += int(ord(r[8]) - ord(case['marker']) == -1)
    pairs = Counter()
    for rows in triplets.values():
        if set(rows) != {0, 1, 2}:
            continue
        pairs['complete'] += 1
        pairs['same_scores'] += int(len({tuple(r[10]) for r in rows.values()}) == 1)
        pairs['low_high_flips'] += int(rows[0][8] != rows[2][8])
    return dict(counts=dict(counts), misses=dict(misses),
                fixed={k: dict(v) for k, v in levels.items()},
                triplets=dict(pairs), spaced=dict(sparse),
                changes=dict(changes), magnitude=magnitude)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable Python assertions')
    data = json.loads(Path(__file__).with_name('recall.json').read_bytes())
    for panel in ['recall01', 'recall02']:
        print(panel, json.dumps(summarize(data, panel), sort_keys=True, indent=2))
