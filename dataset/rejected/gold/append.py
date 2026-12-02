"""Validate label lines from stdin and append them to an annotator's output file.

python3 dataset/rejected/gold/append.py <chunk_no> <<'JSONL'
{"id": 1, "labels": [], "reason": ""}
JSONL
"""
import json, sys
from pathlib import Path

KEYS = {'unclear_action', 'not_uk_gov_responsibility', 'defamatory', 'honours', 'jobs', 'no_confidence',
        'party_political', 'joke_nonsense', 'ad_spam', 'foi', 'offensive_language', 'offensive_extreme'}
here = Path(__file__).resolve().parent
k = int(sys.argv[1])
want = {json.loads(l)['id'] for l in open(here / f'chunk_{k:02d}.jsonl')}
out = here / f'labels_{k:02d}.jsonl'
done = {json.loads(l)['id'] for l in open(out)} if out.exists() else set()
good, errors = [], []
for n, line in enumerate(sys.stdin, 1):
    if not line.strip():
        continue
    try:
        o = json.loads(line)
        assert set(o) == {'id', 'labels', 'reason'}, 'keys must be id, labels, reason'
        assert o['id'] in want, f"id {o['id']} is not in chunk {k:02d}"
        assert isinstance(o['labels'], list) and set(o['labels']) <= KEYS, f"unknown label in {o['labels']}"
        assert len(o['labels']) == len(set(o['labels'])), 'repeated label'
        assert isinstance(o['reason'], str)
    except Exception as e:
        errors.append(f'line {n}: {e}')
        continue
    if o['id'] not in done:
        done.add(o['id'])
        good.append(o)
with open(out, 'a') as f:
    for o in good:
        f.write(json.dumps(o, ensure_ascii=False) + '\n')
print(f'appended {len(good)}; chunk {k:02d} done {len(done)}/{len(want)}; remaining ids: {len(want - done)}')
for e in errors:
    print('REJECTED', e)
