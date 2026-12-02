"""Build the rejected-only dataset and a stratified gold sample for multi-label annotation.

python3 dataset/rejected/build.py   (from the repo root)
"""
import json, random, re, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / 'petitions_2015.01.01-2026.10.31.json'
SEED = 42
PER_AGENT = 450
OVERLAP_PER_CHUNK = 25          # items copied into the next chunk, for agreement
QUOTAS = {                      # gold-set size per original rejection code
    'duplicate': 950, 'irrelevant': 900, 'no-action': 900, 'honours': 350,
    'already-happening': 350, 'fake-name': 200, 'local': 250, 'operational': 30, 'foi': 27,
}

def ts(s):
    return s or ''

data = json.load(open(SRC))
by_id = {r['id']: r['attributes'] for r in data}

def open_at(a, when):
    """Was petition a open (published and not yet closed) at ISO time `when`?"""
    return bool(a['opened_at']) and a['opened_at'] <= when and (not a['closed_at'] or a['closed_at'] > when)

rows = []
for r in data:
    a = r['attributes']
    if a['state'] != 'rejected':
        continue
    rej = a['rejection'] or {}
    details = rej.get('details') or ''
    linked = sorted({int(x) for x in re.findall(r'petition\.parliament\.uk/(?:archived/)?petitions/(\d+)', details)} - {r['id']})
    found = [i for i in linked if i in by_id]
    rows.append({
        'id': r['id'],
        'type': r['type'],
        'parliament': (r.get('parliament') or {}).get('period', '2024-'),
        'action': a['action'] or '',
        'background': a['background'] or '',
        'additional_details': a['additional_details'] or '',
        'signature_count': a['signature_count'],
        'created_at': a['created_at'],
        'rejected_at': a['rejected_at'],
        'rejection_code': rej.get('code'),
        'rejection_details': details,
        'linked_petition_ids': linked,
        'linked_open_at_rejection': any(open_at(by_id[i], a['rejected_at']) for i in found) if found else None,
    })

rows.sort(key=lambda x: x['id'])
with open(ROOT / 'rejected_petitions.jsonl', 'w') as f:
    for x in rows:
        f.write(json.dumps(x, ensure_ascii=False) + '\n')
print('rejected rows', len(rows))

# Gold sample: stratified by code, spread over years, skipping exact-text repeats.
rng = random.Random(SEED)
seen_text = set()
gold = []
for code, n in QUOTAS.items():
    pool = [x for x in rows if x['rejection_code'] == code]
    rng.shuffle(pool)
    # round-robin across creation years so each year is represented
    by_year = collections.defaultdict(list)
    for x in pool:
        by_year[x['created_at'][:4]].append(x)
    picked = []
    while len(picked) < n and any(by_year.values()):
        for y in sorted(by_year):
            if by_year[y] and len(picked) < n:
                x = by_year[y].pop()
                key = (x['action'].strip().lower(), x['background'].strip().lower())
                if key in seen_text:
                    continue
                seen_text.add(key)
                picked.append(x)
    gold += picked
    print(f'gold {code:18}{len(picked):5} / pool {len(pool)}')
rng.shuffle(gold)
print('gold total', len(gold))

with open(ROOT / 'gold' / 'gold_sample.jsonl', 'w') as f:
    for x in gold:
        f.write(json.dumps(x, ensure_ascii=False) + '\n')

# Chunks for annotators: only the text the rubric is judged on, plus the item id.
# The original code is withheld so annotators judge the text, not the staff decision.
chunks = [gold[i:i + PER_AGENT] for i in range(0, len(gold), PER_AGENT)]
for k, chunk in enumerate(chunks):
    extra = chunks[(k + 1) % len(chunks)][:OVERLAP_PER_CHUNK] if len(chunks) > 1 else []
    items = chunk + extra
    rng.shuffle(items)
    with open(ROOT / 'gold' / f'chunk_{k:02d}.jsonl', 'w') as f:
        for x in items:
            f.write(json.dumps({'id': x['id'], 'title': x['action'], 'background': x['background'],
                                'additional_details': x['additional_details']}, ensure_ascii=False) + '\n')
    print(f'chunk_{k:02d}: {len(items)} items ({len(extra)} overlap)')
