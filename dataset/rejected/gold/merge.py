"""Merge annotator outputs into gold_labels.jsonl and report coverage, agreement and distributions.

python3 dataset/rejected/gold/merge.py
"""
import json, collections
from pathlib import Path
from vulgar import vulgar_terms

here = Path(__file__).resolve().parent
TEXT_LABELS = ['unclear_action', 'not_uk_gov_responsibility', 'defamatory', 'honours', 'jobs', 'no_confidence',
               'party_political', 'joke_nonsense', 'ad_spam', 'foi', 'offensive_language', 'offensive_extreme']
LABELS = ['duplicate'] + TEXT_LABELS
OVERRIDES = json.load(open(here / 'overrides.json'))
narrowed = collections.Counter()


def narrow_offensive_language(labs, *texts):
    """offensive_language means swearing, vulgar or crude words, or slurs (guide v3); plain insults do not count."""
    if 'offensive_language' in labs and not vulgar_terms(' '.join(t or '' for t in texts)):
        labs.discard('offensive_language')
        return 1
    return 0

gold = {json.loads(l)['id']: dict(json.loads(l), source='stratified') for l in open(here / 'gold_sample.jsonl')}
owner = {i: n // 450 for n, i in enumerate(gold)}   # build.py: chunk k = gold[450k:450k+450]
if (here / 'rare_sample.jsonl').exists():           # build_rare.py: targeted round, owner_chunk recorded
    for l in open(here / 'rare_sample.jsonl'):
        r = json.loads(l)
        gold[r['id']] = r
        owner[r['id']] = r['owner_chunk']
CHUNKS = sorted(int(p.stem.split('_')[1]) for p in here.glob('chunk_*.jsonl'))
votes = collections.defaultdict(list)           # id -> [(chunk, labels, reason)]
for k in CHUNKS:
    want = {json.loads(l)['id'] for l in open(here / f'chunk_{k:02d}.jsonl')}
    p = here / f'labels_{k:02d}.jsonl'
    got = [json.loads(l) for l in open(p)] if p.exists() else []
    missing = want - {o['id'] for o in got}
    print(f'chunk_{k:02d}: {len(got)}/{len(want)} labelled, {len(missing)} missing')
    for o in got:
        votes[o['id']].append((k, set(o['labels']), o['reason']))

# Agreement on items labelled by two annotators.
pairs = [v for v in votes.values() if len(v) >= 2]
print(f'\noverlap items: {len(pairs)}; exact label-set match: {sum(a[1] == b[1] for a, b, *_ in pairs)}')
print(f'{"label":28}{"both":>6}{"one":>6}{"neither":>9}{"agree":>8}')
for lab in TEXT_LABELS:
    both = sum(lab in a[1] and lab in b[1] for a, b, *_ in pairs)
    one = sum((lab in a[1]) != (lab in b[1]) for a, b, *_ in pairs)
    print(f'{lab:28}{both:6}{one:6}{len(pairs) - both - one:9}{(len(pairs) - one) / len(pairs):8.1%}')

# Gold file: the owning chunk's labels; overlap copy kept as a second opinion.
rows, missing = [], []
for i, g in gold.items():
    if i not in votes:
        missing.append(i)
        continue
    first = next((v for v in votes[i] if v[0] == owner[i]), votes[i][0])
    rest = [v for v in votes[i] if v is not first]
    labs = set(first[1])
    for lab, ids in OVERRIDES['remove'].items():
        if i in ids:
            labs.discard(lab)
    narrowed['real'] += narrow_offensive_language(labs, g['action'], g['background'], g['additional_details'])
    if g['rejection_code'] == 'duplicate':
        labs.add('duplicate')
    row = {k: g[k] for k in ('id', 'action', 'background', 'additional_details', 'created_at', 'parliament',
                             'rejection_code', 'rejection_details', 'linked_petition_ids', 'linked_open_at_rejection', 'source')}
    if 'retrieved_for' in g:
        row['retrieved_for'] = g['retrieved_for']
    row['synthetic'] = False
    row['labels'] = [l for l in LABELS if l in labs]
    row['label_vector'] = [int(l in labs) for l in LABELS]
    row['reason'] = first[2]
    if rest:
        row['second_opinion'] = sorted(rest[0][1])
    rows.append(row)
rows.sort(key=lambda r: r['id'])
# Synthetic petitions (synth_append.py): written to order, marked synthetic, never for evaluation.
FIX = json.load(open(here / 'synthetic_fixes.json')) if (here / 'synthetic_fixes.json').exists() else {}
dropped = collections.Counter()

def fixed_labels(o):
    """Apply synthetic_fixes.json to one synthetic row; None means drop it."""
    reason = o['reason'].strip().lower()
    if o['id'] in FIX.get('drop', []):
        dropped['listed'] += 1
        return None
    if o['labels'] and (reason in FIX.get('drop_positive_with_reason_in', [])
                        or any(w in reason for w in FIX.get('drop_positive_with_reason_containing', []))):
        dropped['placeholder reason'] += 1
        return None
    labs = set(o['labels'])
    for lab, ids in FIX.get('add', {}).items():
        if o['id'] in ids: labs.add(lab)
    for lab, ids in FIX.get('remove', {}).items():
        if o['id'] in ids: labs.discard(lab)
    for lab, titles in FIX.get('add_by_title', {}).items():
        if o['title'] in titles: labs.add(lab)
    for lab, titles in FIX.get('remove_by_title', {}).items():
        if o['title'] in titles: labs.discard(lab)
    narrowed['synthetic'] += narrow_offensive_language(labs, o['title'], o['background'], o['additional_details'])
    return labs

for path in sorted(here.glob('synthetic_*.jsonl')):
    for l in open(path):
        o = json.loads(l)
        labs = fixed_labels(o)
        if labs is None:
            continue
        o['labels'] = sorted(labs)
        rows.append({'id': o['id'], 'action': o['title'], 'background': o['background'],
                     'additional_details': o['additional_details'], 'created_at': None, 'parliament': None,
                     'rejection_code': None, 'rejection_details': None, 'linked_petition_ids': [],
                     'linked_open_at_rejection': None, 'source': 'synthetic', 'synthetic': True,
                     'labels': [x for x in LABELS if x in o['labels']],
                     'label_vector': [int(x in o['labels']) for x in LABELS], 'reason': o['reason']})
with open(here / 'gold_labels.jsonl', 'w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
(here / 'label_order.json').write_text(json.dumps(LABELS))
print(f'\ngold_labels.jsonl: {len(rows)} rows, {len(missing)} gold items unlabelled')

cnt = collections.Counter(l for r in rows for l in r['labels'])
print('\nlabel counts:', {l: cnt[l] for l in LABELS})
print('labels per item:', sorted(collections.Counter(len(r['labels']) for r in rows).items()))
print('no rubric violation at all:', sum(not r['labels'] for r in rows))
print('rows by source:', dict(collections.Counter(r['source'] for r in rows)), '| synthetic dropped:', dict(dropped))
print('offensive_language removed (no vulgar word):', dict(narrowed))
codes = [c for c, _ in collections.Counter(r['rejection_code'] for r in rows if r['rejection_code']).most_common()]
print('\noriginal code x label (count of items with that label)')
print(f'{"label":28}' + ''.join(f'{c[:9]:>10}' for c in codes))
for lab in LABELS:
    print(f'{lab:28}' + ''.join(f'{sum(r["rejection_code"] == c and lab in r["labels"] for r in rows):10}' for c in codes))
print(f'{"(n)":28}' + ''.join(f'{sum(r["rejection_code"] == c for r in rows):10}' for c in codes))
