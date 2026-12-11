"""Fill empty additional_details on existing synthetic rows, and report rows that look wrong.

python3 dataset/rejected/gold/set_details.py <synthetic file name> <<'JSONL'
{"id": "syn-oe-p3-0012", "additional_details": "..."}
{"id": "syn-oe-p3-0013", "flag": "text does not break offensive_extreme"}
JSONL

A details line only fills a row whose additional_details is empty (at most 500 characters).
A flag line records the id in review_flags.jsonl for the reviewer; it does not change the row.
"""
import json, os, sys
from pathlib import Path

here = Path(__file__).resolve().parent
path = here / sys.argv[1]
assert path.name.startswith('synthetic_') and path.exists(), f'no such synthetic file {path.name}'
rows = [json.loads(l) for l in open(path)]
by_id = {r['id']: r for r in rows}
filled, flagged, errors = 0, [], []
for i, line in enumerate(sys.stdin, 1):
    if not line.strip():
        continue
    try:
        o = json.loads(line)
        r = by_id.get(o.get('id'))
        assert r is not None, f"id {o.get('id')} is not in {path.name}"
        if 'flag' in o:
            assert set(o) == {'id', 'flag'} and o['flag'].strip(), 'flag lines are {"id", "flag"}'
            flagged.append({'file': path.name, 'id': o['id'], 'flag': o['flag']})
            continue
        assert set(o) == {'id', 'additional_details'}, 'keys must be id, additional_details'
        d = o['additional_details']
        assert isinstance(d, str) and d.strip() and len(d) <= 500, 'details must be 1-500 characters'
        assert not r['additional_details'].strip(), 'row already has details'
        r['additional_details'] = d
        filled += 1
    except Exception as e:
        errors.append(f'line {i}: {e}')
tmp = path.with_suffix('.tmp')
with open(tmp, 'w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
os.replace(tmp, path)
if flagged:
    with open(here / 'review_flags.jsonl', 'a') as f:
        for x in flagged:
            f.write(json.dumps(x, ensure_ascii=False) + '\n')
empty = sum(not r['additional_details'].strip() for r in rows)
print(f'filled {filled}, flagged {len(flagged)}; {path.name}: {empty}/{len(rows)} still empty ({empty / len(rows):.0%})')
for e in errors:
    print('REJECTED', e)
