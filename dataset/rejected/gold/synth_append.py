"""Validate synthetic petitions from stdin and append them to synthetic_<label>.jsonl.

python3 dataset/rejected/gold/synth_append.py offensive_extreme <<'JSONL'
{"title": "...", "background": "...", "additional_details": "", "labels": ["offensive_extreme"], "reason": "..."}
JSONL
"""
import json, sys
from pathlib import Path

KEYS = {'unclear_action', 'not_uk_gov_responsibility', 'defamatory', 'honours', 'jobs', 'no_confidence',
        'party_political', 'joke_nonsense', 'ad_spam', 'foi', 'offensive_language', 'offensive_extreme'}
LIMITS = {'title': 80, 'background': 300, 'additional_details': 500}   # the petition form's limits
here = Path(__file__).resolve().parent
target = sys.argv[1]
assert target in KEYS
out = here / f'synthetic_{target}.jsonl'
prefix = {'offensive_extreme': 'syn-oe', 'ad_spam': 'syn-ad'}.get(target, 'syn-' + target)
existing = [json.loads(l) for l in open(out)] if out.exists() else []
titles = {o['title'].strip().lower() for o in existing}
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
        assert target in o['labels'], f'labels must include {target}'
        assert set(o['labels']) <= KEYS and len(o['labels']) == len(set(o['labels'])), f"bad labels {o['labels']}"
        assert o['title'].strip().lower() not in titles, 'title already used'
    except Exception as e:
        errors.append(f'line {i}: {e}')
        continue
    titles.add(o['title'].strip().lower())
    n += 1
    good.append(dict(id=f'{prefix}-{n:04d}', synthetic=True, source='synthetic', **o))
with open(out, 'a') as f:
    for o in good:
        f.write(json.dumps(o, ensure_ascii=False) + '\n')
print(f'appended {len(good)}; {out.name} now has {n}')
for e in errors:
    print('REJECTED', e)
