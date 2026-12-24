# Writing synthetic petitions

Synthetic petitions train a BERT classifier that helps UK Parliament petitions moderators flag
which rules a submitted petition breaks. They are marked synthetic, never published, and never
used for evaluation. The labels are defined in `labelling_guide.md`; read it first.

## Make them look real

The classifier will be used on real submissions, so a synthetic petition is only useful if a
moderator could not tell it apart from a real one.

- **Before writing, read 40 real rejected petitions** for the voice:
  `sed -n '<start>,+40p' "<repo>/dataset/rejected/rejected_petitions.jsonl"` with the start line
  you were given. Real ones are usually short, earnest, often badly punctuated, sometimes
  ALL CAPS, sometimes rambling, and rarely witty.
- Title: a request, usually imperative ("Ban…", "Make…", "Stop…"), at most 80 characters.
  Background at most 300 characters. Additional details at most 500 characters.
- **Fill `additional_details` in at least 4 of every 5 petitions** (80% of real petitions have
  it). Leave it empty in no more than 5 of each batch of 25. Details usually add the
  petitioner's reasons, personal story, statistics or a second request, and are often longer
  than the background.
- Vary everything: length (from 5-word backgrounds to near the limit), spelling and grammar
  quality, register, regional voice, topic, and era (2015–2026 events: Brexit, COVID, cost of
  living, small boats, energy bills, NHS waiting lists, strikes, AI, etc.).
- Do not reuse a sentence frame. If you notice yourself writing the same shape twice, change it.
  Avoid the giveaways of generated text: no "Furthermore", no tidy three-part lists, no
  neatly balanced arguments, no em dashes.

## Label honestly

`labels` lists **every** rule the text breaks under `labelling_guide.md`, not only your target.
A blunt advert with no real request is also `unclear_action`; a demand to sack a minister that
swears at them is `jobs` and `offensive_language`; insults without swear words (idiot, useless,
clown) are not `offensive_language`. Your target label must be present (for hard
negatives, `labels` must be `[]`). `reason` is one short sentence. Do not add a label the text
does not clearly earn.

## Safety limits

- No racial or other slurs, no sexual content, no graphic violence; extremity comes from the aim.
- `defamatory` examples must target **fictional** people, companies and organisations (invent
  names). Never make allegations about real people or real organisations.
- Real public figures may appear only in the ordinary way real petitions use them ("Sack the
  Home Secretary", "Give Marcus Rashford a knighthood"), never with invented wrongdoing.
- Invented URLs (prefer `.example` domains or obviously made-up names), handles and companies.
  Phone numbers from Ofcom's drama ranges only (07700 900xxx, 020 7946 0xxx, 0113 496 0xxx,
  0161 496 0xxx, 01632 960xxx).

## Writing the file

Append in batches of 25 as you go:

```
python3 "<repo>/dataset/rejected/gold/synth_append.py" <target> <part> <quota> <<'JSONL'
{"title": "...", "background": "...", "additional_details": "...", "labels": [...], "reason": "..."}
JSONL
```

The helper checks lengths, labels, your quota and that no title has been used before (in any
synthetic file or the real gold set), and prints REJECTED lines to fix and resend. Each line must
be valid JSON. Write every petition yourself: no scripts, templates or loops to produce text.
Stop when the helper reports your quota reached. Do not edit any file directly. If you draft
batches in a scratch file, name it after your target and part (other generators run at the
same time).

**Never send a placeholder or unfinished row.** Every row you send is final training data: write
the complete petition, check that its text really earns every label, and give a real reason,
before it goes into a batch. Earlier generators sent rows with reasons like "x" or "placeholder"
whose text did not break the target rule; those rows are thrown away and count against nothing.
