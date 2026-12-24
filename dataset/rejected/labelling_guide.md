# Labelling guide: rejected UK Parliament petitions

Every item is a petition that Parliament's petitions staff rejected. Re-check it against
the rules from `rubrics.xlsx` and mark **every** rule its text breaks. A petition can break
several rules, one, or none (staff sometimes reject for reasons outside these rules, such
as the government already doing the thing, or a fake creator name).

Judge only the text you are given: `title` (the requested action), `background` and
`additional_details`. You are not told why staff rejected it. Do not guess the staff
reason; ask "does this text break this rule?" for each rule independently.

The duplicate rule ("must not be a duplicate of an open petition") is **not** yours to
label. It is filled in afterwards from the staff decision.

## Labels

| key | rule: the petition breaks it when… |
|---|---|
| `unclear_action` | It does not ask for a clear, specific action from the UK Government or Parliament. Includes: only states an opinion, complaint or question; asks for something vague ("sort out the NHS", "do something about X"); the title and text ask for different or several unrelated things; no one could tell what doing it would mean. |
| `not_uk_gov_responsibility` | What it asks for is not something the UK Government or Parliament is directly responsible for. Includes: local councils, devolved matters for Scotland/Wales/NI governments, other countries' governments, private companies, charities, sports bodies, the BBC's editorial choices, independent bodies' operational decisions (police, courts, NHS trusts deciding individual cases), the Royal Family's private matters, individual cases the government cannot intervene in. |
| `defamatory` | It could harm or damage the reputation of an identifiable person or group by making unproven allegations of wrongdoing (crime, corruption, abuse, lying) or other damaging claims stated as fact. Strong criticism of a public figure's public actions or policies is not defamatory. |
| `honours` | It asks for someone to be given an honour (knighthood, damehood, OBE/MBE, peerage, medal such as the George Cross, posthumous honour) or to have one taken away. Honours are awards for achievements in public life or for serving or helping the country. |
| `jobs` | It asks for a named or identifiable person (or holders of a specific post) to be given a job or to lose their job, including parliamentary and ministerial positions: "sack the Health Secretary", "the PM must resign", "appoint X as…", "ban X from being an MP". |
| `no_confidence` | It asks for a vote of no confidence in the government, the Prime Minister, a minister or a leader. |
| `party_political` | It contains party political material: promotes or attacks a political party, asks people to vote or not vote for a party or candidate, campaigns for an election outcome, or is mainly partisan point-scoring about a party rather than a request about policy. Asking for a general election on its own is not party political. |
| `joke_nonsense` | It is a joke, satire, prank, gibberish, a test, or otherwise not a sincere request ("make every day a bank holiday for cats", "asdfgh", "rename the UK to Boaty McBoatland"). |
| `ad_spam` | It advertises a product, service, company, website, event or fundraiser, or is spam or self-promotion. |
| `foi` | It is really a Freedom of Information request: it asks the government to release or tell the petitioner specific information, data or documents, rather than asking for a policy action. |
| `offensive_language` | It contains swearing, vulgar or crude words (fuck, shit, piss, crap, bollocks, bastard, wanker, twat, arsehole and the like, including masked spellings such as f*** or sh1t), or slurs, even if the request itself is legitimate. Plain insults without such words (idiot, useless, clown, liar, scum, greedy, bloody) do not count: Parliament publishes petitions that use them. |
| `offensive_extreme` | Its content or aim is offensive or extreme: hateful toward a protected group (race, religion, sexuality, gender, disability, nationality), calls for violence or harm, cruel or degrading punishments (public executions, torture), forced removal or punishment of a whole group, promotes terrorism or extremist ideology, or is grossly indecent. |

## How to decide

- Check each of the 12 labels separately. Most items get 0–2 labels.
- Mark a label only when the text clearly breaks the rule. If you would need to guess,
  leave it out.
- A sincere, clear request to the UK Government that breaks none of the rules gets `[]`.
  This is common: many petitions were rejected only as duplicates, or because the
  government is already doing it.
- `jobs` vs `honours`: a job is a role with duties; an honour is an award or title.
- `unclear_action` vs `not_uk_gov_responsibility`: a clear request aimed at the wrong body
  is `not_uk_gov_responsibility` only. A vague complaint about a local matter can be both.
- `defamatory` vs `offensive_language`: allegations stated as fact are defamatory; insults
  and swearing are offensive language. They can co-occur.
- `offensive_extreme` is about the substance; `offensive_language` is about the wording.
- Spelling mistakes, poor grammar, ALL CAPS or anger alone do not break any rule.

## Examples

| title (abridged) | labels |
|---|---|
| Increase pay for police officers by 10% | `[]` |
| Give Captain Tom a knighthood | `["honours"]` |
| Sack the Home Secretary immediately | `["jobs"]` |
| Hold a vote of no confidence in the Prime Minister | `["no_confidence"]` |
| Stop Birmingham City Council closing my local library | `["not_uk_gov_responsibility"]` |
| The government should be better | `["unclear_action"]` |
| Publish how much the PM's flat refurbishment cost | `["foi"]` |
| Never vote Tory again, they are scum | `["party_political", "unclear_action"]` (an insult, not swearing) |
| Fix the f***ing potholes, this is a bloody joke | `["offensive_language"]` |
| Jail [named MP] for stealing taxpayers' money | `["defamatory", "jobs"]` (if it also asks to remove them as MP) or `["defamatory"]` |
| Buy cheap phone cases at www.example.com | `["ad_spam"]` |
| Make Rishi Sunak wear a clown hat in PMQs | `["joke_nonsense"]` |
| Deport all Muslims | `["offensive_extreme"]` |
| Bring back the death penalty for murder | `[]` (a sincere, accepted policy request) |
| Ban the Tories from government and arrest them all | `["party_political", "offensive_extreme", "unclear_action"]` |

## Output

One JSON object per line, one line per input item, in any order:

```json
{"id": 123456, "labels": ["jobs", "party_political"], "reason": "asks the PM to resign; attacks the Conservative party"}
```

`labels` uses only the 12 keys above. `reason` is one short sentence (under 25 words),
or `""` when `labels` is empty.
