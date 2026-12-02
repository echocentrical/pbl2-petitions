"""Targeted round: pull likely examples of the 4 rare labels from rejected petitions not in the gold
sample, and chunk them for annotators. Keyword patterns only *retrieve* candidates; annotators
label every rule from the text, so candidates that turn out clean are still valid examples.

python3 dataset/rejected/build_rare.py   (from the repo root, after build.py)
"""
import json, random, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 7
PER_LABEL = 400
FIRST_CHUNK = 9
PER_AGENT = 400
OVERLAP_PER_CHUNK = 20

PATTERNS = {
    'offensive_language': r"\b(fuck\w*|shit\w*|cunt\w*|bastard\w*|bollocks|wank\w*|twat\w*|prick\w*|arsehole\w*|asshole\w*|"
                          r"dickhead\w*|piss\w*|bloody idiots?|scum\w*|retard\w*|moron\w*|idiots?|imbecile\w*|cretin\w*|pathetic)\b",
    'offensive_extreme': r"\b(kill all|exterminat\w*|genocide|gas (them|the)|nuke|wipe out|public(ly)? hang\w*|tortur\w*|castrat\w*|"
                         r"deport all|ban (islam|muslims|the quran|all muslims)|muslims? (out|are)|send them (all )?back|"
                         r"hitler was|white (race|power|genocide)|race war|age of consent|paki\w*|n[i1]gg\w*|"
                         r"shoot (them|on sight|all)|burn (them|the)|hang (them|all|every)|lynch\w*|subhuman|vermin|infest\w*)\b",
    'ad_spam': r"(https?://(?!(petition\.parliament|www\.gov|.*\.gov\.uk|.*\.nhs\.uk|.*parliament\.uk))\S+|www\.\S+|\.com\b|"
               r"\b(buy|discount|promo\w*|our (company|business|website|product|shop|app|book|channel)|subscribe|follow (me|us)|"
               r"visit (my|our)|check out (my|our)|my (book|business|website|channel|youtube|instagram|tiktok|shop)|gofundme|"
               r"crowdfund\w*|for sale|free trial|click here|dm me)\b)",
    'party_political': r"\b(vote (for|labour|tory|conservative|reform|lib ?dem|green|snp|ukip)|don'?t vote|never vote|"
                       r"tor(y|ies)|labour (party|government|are|is|have)|conservative party|reform uk|lib ?dems?|snp|ukip|"
                       r"brexit party|plaid cymru|green party|corbyn\w*|starmer|farage|tory scum|red tories|"
                       r"(labour|tory|conservative|reform) (voters|supporters|scum|traitors|liars))\b",
}

rows = [json.loads(l) for l in open(ROOT / 'rejected_petitions.jsonl')]
gold_ids = {json.loads(l)['id'] for l in open(ROOT / 'gold' / 'gold_sample.jsonl')}
rng = random.Random(SEED)
seen_text = {(r['action'].strip().lower(), r['background'].strip().lower()) for r in rows if r['id'] in gold_ids}
picked, picked_ids = [], set()
for label, pat in PATTERNS.items():
    rx = re.compile(pat, re.I)
    pool = [r for r in rows if r['id'] not in gold_ids and r['id'] not in picked_ids
            and rx.search(' '.join((r['action'], r['background'], r['additional_details'])))]
    rng.shuffle(pool)
    n = 0
    for r in pool:
        key = (r['action'].strip().lower(), r['background'].strip().lower())
        if key in seen_text:
            continue
        seen_text.add(key)
        picked_ids.add(r['id'])
        picked.append(dict(r, source='rare_targeted', retrieved_for=label))
        n += 1
        if n == PER_LABEL:
            break
    print(f'{label:20} matched {len(pool):6}  picked {n}')
rng.shuffle(picked)

chunks = [picked[i:i + PER_AGENT] for i in range(0, len(picked), PER_AGENT)]
with open(ROOT / 'gold' / 'rare_sample.jsonl', 'w') as f:
    for k, chunk in enumerate(chunks):
        for r in chunk:
            f.write(json.dumps(dict(r, owner_chunk=FIRST_CHUNK + k), ensure_ascii=False) + '\n')
for k, chunk in enumerate(chunks):
    extra = chunks[(k + 1) % len(chunks)][:OVERLAP_PER_CHUNK]
    items = chunk + extra
    rng.shuffle(items)
    with open(ROOT / 'gold' / f'chunk_{FIRST_CHUNK + k:02d}.jsonl', 'w') as f:
        for x in items:
            f.write(json.dumps({'id': x['id'], 'title': x['action'], 'background': x['background'],
                                'additional_details': x['additional_details']}, ensure_ascii=False) + '\n')
    print(f'chunk_{FIRST_CHUNK + k:02d}: {len(items)} items ({len(extra)} overlap)')
