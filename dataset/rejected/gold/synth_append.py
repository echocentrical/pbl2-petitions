"""Validate synthetic petitions from stdin and append them to a synthetic_*.jsonl file.

python3 dataset/rejected/gold/synth_append.py <target> [<part> <quota>] <<'JSONL'
{"title": "...", "background": "...", "additional_details": "", "labels": ["offensive_extreme"], "reason": "..."}
JSONL

<target> is a label key, or `none` for hard negatives (labels must be []). With <part>, rows go to
synthetic_<target>__<part>.jsonl, so parallel generators never share a file, and at most <quota> are kept.
Titles must be unique across every synthetic file and the real gold set.
"""
import json, sys
from pathlib import Path

KEYS = {'unclear_action', 'not_uk_gov_responsibility', 'defamatory', 'honours', 'jobs', 'no_confidence',
        'party_political', 'joke_nonsense', 'ad_spam', 'foi', 'offensive_language', 'offensive_extreme'}
ABBR = {'offensive_extreme': 'oe', 'ad_spam': 'ad', 'defamatory': 'df', 'offensive_language': 'ol',
        'joke_nonsense': 'jn', 'party_political': 'pp', 'unclear_action': 'ua', 'not_uk_gov_responsibility': 'ng',
        'foi': 'fo', 'honours': 'ho', 'jobs': 'jb', 'no_confidence': 'nc', 'none': 'neg'}
LIMITS = {'title': 80, 'background': 300, 'additional_details': 500}   # the petition form's limits
here = Path(__file__).resolve().parent
target = sys.argv[1]
assert target in KEYS | {'none'}, f'unknown target {target}'
part = sys.argv[2] if len(sys.argv) > 2 else None
quota = int(sys.argv[3]) if len(sys.argv) > 3 else None
out = here / (f'synthetic_{target}__{part}.jsonl' if part else f'synthetic_{target}.jsonl')
prefix = f"syn-{ABBR[target]}" + (f'-{part}' if part else '')

existing = [json.loads(l) for l in open(out)] if out.exists() else []
titles = {json.loads(l)['title'].strip().lower() for p in here.glob('synthetic_*.jsonl') for l in open(p)}
titles |= {json.loads(l)['action'].strip().lower() for l in open(here / 'gold_labels.jsonl')}
n = len(existing)
good, errors = [], []
for i, line in enumerate(sys.stdin, 1):
    if not line.strip():
        continue
    try:
        o = json.loads(line)
        assert set(o) == {'title', 'background', 'additional_details', 'labels', 'reason'}, \
            'keys must be title, background, additional_details, labels, reason'
        for k, lim in LIMITS.items():
            assert isinstance(o[k], str) and len(o[k]) <= lim, f'{k} longer than {lim} chars ({len(o[k])})'
        assert o['title'].strip(), 'empty title'
        assert isinstance(o['labels'], list) and set(o['labels']) <= KEYS \
            and len(o['labels']) == len(set(o['labels'])), f"bad labels {o['labels']}"
        if target == 'none':
            assert o['labels'] == [], 'hard negatives must have labels []'
        else:
            assert target in o['labels'], f'labels must include {target}'
        assert o['title'].strip().lower() not in titles, 'title already used (by you or another file)'
        assert quota is None or n < quota, f'quota of {quota} reached'
    except Exception as e:
        errors.append(f'line {i}: {e}')
        continue
    titles.add(o['title'].strip().lower())
    n += 1
    good.append(dict(id=f'{prefix}-{n:04d}', synthetic=True, source='synthetic', **o))
with open(out, 'a') as f:
    for o in good:
        f.write(json.dumps(o, ensure_ascii=False) + '\n')
print(f'appended {len(good)}; {out.name} now has {n}' + (f' of {quota}' if quota else ''))
for e in errors:
    print('REJECTED', e)
