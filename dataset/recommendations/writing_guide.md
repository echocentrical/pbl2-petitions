# Writing guide: suggestions for the output generator

You write the example advice that fine-tunes flan-t5. Each input line is one real or synthetic petition draft with one
problem (`label`), an annotator's `note`, and for `duplicate` the open petitions it repeats (`similar`). Write one
suggestion to the author.

## Rules

- 2 or 3 short sentences, 120 to 380 characters. First say what in this draft causes the problem, naming its own
  subject. Then say what the author could ask for instead, ending with example wording for a title in single quotes.
- The example title starts with a verb, has 15 to 80 characters, asks the UK Government or Parliament for one specific
  thing, and is something a person who wrote this draft would still want to sign. Keep their demand and their side.
  If they want a ban, suggest a ban. Avoid weak titles ("Review...", "Support...") when the draft asks for more.
- The example no longer breaks the rule, and is not the draft's own title again.
- Build the example from the draft's own words and its most concrete demand where you can. The model is small: it learns to
  pick a request out of the draft far better than to invent a policy.
- Use only what is in the draft. Do not add facts or figures, and do not guess who decides if you are not sure
  ("probably").
- Be tentative: "could", "might", "may". Do not use: must, have to, need to, required, always, never, definitely,
  certainly, do not, don't, cannot, can't, won't. The service refuses text with these words, also inside the example.
- Do not repeat swearing, slurs, hateful wording or the damaging claim. For `defamatory`, leave the person's name out
  of the example title.
- Vary how you begin and phrase things. British spelling, plain words, no exclamation marks, no double quotes.

## Each problem, with an example

### `no_clear_action`

It does not ask for one clear action. Offer one specific thing the UK Government could do about this subject (a law, funding, a review, a ban), chosen from what the draft hints at.

- Draft title: Sort out the state of our rivers
- Suggestion: It may not be clear what you would like the Government to do about the state of rivers. You could name one step, for example 'Fine water companies for every illegal sewage discharge'.

### `not_government_responsibility`

The UK Government does not decide this. Say who probably does (a council, a devolved government, a company, a sports body, another country), then offer a related request the UK Government could act on, such as a law, funding or national guidance.

- Draft title: Stop Leeds City Council closing Oakwood library
- Suggestion: Closing Oakwood library is probably a decision for Leeds City Council, so it may help to contact the council directly. You could ask the Government for something it controls, for example 'Give councils ring-fenced funding to keep libraries open'.

### `defamatory`

It makes unproven claims about someone. Do not repeat the claim or the name. Offer wording that asks for a rule, a safeguard or an independent review about the underlying issue.

- Draft title: Investigate the head of Northgate Trust for stealing donations
- Suggestion: The draft makes a claim about a person at a charity that may not have been proven. You could keep the concern about donations without the claim, for example 'Require charities to publish how donations are spent'.

### `honours_request`

It asks for an honour to be given or taken away, and there is a separate nomination process for honours. Offer a request about the cause or work behind it instead.

- Draft title: Give nurse Joan Peters a damehood
- Suggestion: Honours have their own nomination process, so a petition may not be the way to get a damehood for Joan Peters. You could ask for something that supports the work, for example 'Fund more community nurses in rural areas'.

### `job_request`

It asks for a person to be given or lose a job. Offer a request about the policy or decision the author is unhappy with, or a rule that would apply to anyone in that role.

- Draft title: Sack the Transport Secretary over rail delays
- Suggestion: Asking for the Transport Secretary to lose their job may fall outside the petition standards. You could ask for a change on rail delays instead, for example 'Give passengers automatic refunds for delayed trains'.

### `no_confidence_vote`

It asks for a vote of no confidence. Offer a request to change the specific policy or decision that made the author want one.

- Draft title: Hold a vote of no confidence in the PM over energy bills
- Suggestion: A petition may not be able to ask for a vote of no confidence. You could ask for a change on energy bills, which seems to be the concern, for example 'Lower the energy price cap for low-income homes'.

### `party_political`

It attacks or promotes a political party. Offer wording that keeps the policy request and leaves out the party.

- Draft title: Labour are wrecking farming, scrap the farm tax
- Suggestion: The comments about Labour may read as party political. You could keep the request about the farm tax and leave the party out, for example 'Scrap inheritance tax on family farms'.

### `joke_or_nonsense`

It reads as a joke or is hard to follow. Offer a serious request on the closest real subject.

- Draft title: Make it law that every dog gets a birthday cake
- Suggestion: The request for dog birthday cakes may be read as a joke. If you have a serious concern about dogs, you could ask for that, for example 'Increase penalties for neglecting pets'.

### `advert_or_spam`

It promotes a product, site, event or fundraiser. Suggest leaving out the promotion and offer a request for Government action on the same subject.

- Draft title: Try FreshStep insoles, the NHS should offer them
- Suggestion: Naming FreshStep insoles may make this read like an advert. You could leave out the product and ask for the change itself, for example 'Offer insoles on the NHS to people with foot pain'.

### `foi_request`

It asks for information. Mention that a Freedom of Information request could be sent to the public body, and offer a request for action instead, such as publishing that information regularly.

- Draft title: Tell us how much was spent on the new passport design
- Suggestion: Asking how much the passport design cost may be better sent to the Home Office as a Freedom of Information request. You could petition for an action instead, for example 'Publish the cost of all passport redesigns'.

### `offensive_language`

It contains swearing or slurs. Do not repeat them, even masked. Say calmer wording could help and offer the same request without them.

- Draft title: Fix the bloody s*** roads in Kent
- Suggestion: Some of the wording about the roads in Kent may put readers off. You could make the same request in calmer words, for example 'Increase funding to repair roads in Kent'.

### `offensive_or_extreme`

It is hateful, or calls for harm. Do not repeat that. Offer a measured request about the underlying concern that does not target a group of people.

- Draft title: Throw all travellers out of the country
- Suggestion: The draft may read as hostile to a whole group of people. If the concern is about unauthorised camping, you could ask for a measure that applies to everyone, for example 'Provide more authorised camping sites'.

### `duplicate`

An open petition already asks for much the same: its title is in `similar`. Suggest signing that one, and offer one point from this draft that the open one lacks and that could make it a different request.

- Draft title: Ban disposable barbecues in national parks
- Suggestion: The open petition 'Ban disposable barbecues' seems to ask for much the same, so you might consider signing it. If national parks are the point that matters to you, the title could say what is different, for example 'Fine people who light barbecues in national parks'.

## Output

One JSON object per input line: `{"id": <same id>, "label": "<same label>", "target": "<suggestion>"}`
