"""Suggestions for the labels the classifier raised.

A label is a rule the petition may be breaking (see src/classifier/labels.py). For each raised label the
fine-tuned flan-t5 model writes a sentence or two on how the petition might be improved. What it is given,
and what the fine-tuning examples must use as input, is prompt_for(label).

The model's text is used only if it reads as a suggestion and not as an order (is_gentle). Otherwise
the fixed wording in TEMPLATES is used for that label, so the website never shows something assertive.
TEMPLATES also make good first training targets for the fine-tune.
"""
import re

from src.classifier.labels import LABELS, RUBRIC

MIN_CHARS, MAX_CHARS = 20, 400

TEMPLATES = {
    "no_clear_action": (
        "It may help to say plainly, near the start, the specific action you would like the UK Government "
        "or Parliament to take, for example 'Change the law so that...' or 'Increase funding for...'."),
    "not_government_responsibility": (
        "This may be about something the UK Government is not directly responsible for, such as a decision "
        "made by a council, a devolved government or a private company. You might want to check who makes "
        "the decision, and consider whether the petition could ask the UK Government for something within "
        "its powers."),
    "defamatory": (
        "Some of the wording could be read as a damaging claim about a named person or organisation. You "
        "might consider describing the concern in neutral terms, or sticking to points you could back up "
        "with evidence."),
    "honours_request": (
        "The petition could be read as asking for someone to be given an honour, or to have one taken away, "
        "which sits outside the petition standards. You could consider focusing on the policy or issue "
        "behind your concern instead."),
    "job_request": (
        "The petition could be read as asking for someone to be given a job, or to lose theirs, which sits "
        "outside the petition standards. You might consider focusing on the policy or issue behind your "
        "concern rather than on one person's role."),
    "no_confidence_vote": (
        "The petition could be read as asking for a vote of no confidence, which sits outside the petition "
        "standards. You may wish to consider whether the concern behind it could be put as a request for a "
        "specific change in policy."),
    "party_political": (
        "Some of the wording may come across as supporting or criticising a political party. You might "
        "consider describing the issue and the change you would like in neutral terms, without reference to "
        "party politics."),
    "joke_or_nonsense": (
        "Parts of the petition may read as a joke or be hard to follow as a serious request. It could help "
        "to say, in plain and serious terms, what you would like to change and why it matters to you."),
    "advert_or_spam": (
        "The petition may read like an advert or a promotion. You might consider leaving out links or "
        "promotional wording and keeping to the change you would like the Government to make."),
    "foi_request": (
        "The petition may read as a request for information, much like a Freedom of Information request. You "
        "could consider asking instead for a specific action or change, and sending requests for "
        "information to the public body concerned."),
    "offensive_language": (
        "Some of the language may come across as offensive to some readers. You might consider rewording "
        "those parts in a calmer tone, which could also help more people take the petition seriously."),
    "offensive_or_extreme": (
        "Some of the content may come across as offensive or extreme. It could help to focus on the specific "
        "change you would like and to put it in measured terms."),
}

# Words that make a sentence an instruction or a certainty rather than a suggestion.
ASSERTIVE = re.compile(
    r"\b(must|mustn't|have to|has to|had to|need to|needs to|required|always|never|definitely|certainly"
    r"|do not|don't|cannot|can't|won't|is not allowed|are not allowed|will be rejected)\b", re.I)
# At least one of these marks a sentence as tentative.
HEDGE = re.compile(r"\b(may|might|could|perhaps|possibly|consider|worth|it can help|one option)\b", re.I)


def prompt_for(label: str) -> str:
    """The model's input for one label. Fine-tune on exactly this text."""
    return ("Suggest, gently and without being assertive, how a UK Parliament petition might be improved. "
            f"The petition may have this problem: {RUBRIC[label]}.")


def clean(text: str) -> str:
    text = " ".join(text.split())
    if text and text[-1] not in ".!?":
        text += "."
    return text


def is_gentle(text: str) -> bool:
    """True if the text reads as a tentative suggestion: a sensible length, no orders, at least one hedge."""
    return MIN_CHARS <= len(text) <= MAX_CHARS and not ASSERTIVE.search(text) and bool(HEDGE.search(text))


def suggest(labels: list[str], generate=None) -> list[dict]:
    """One suggestion per label, in the order given: {"label", "text", "source": "model" | "template"}.

    generate maps a list of prompts to a list of texts (the model). Without it every suggestion
    comes from TEMPLATES.
    """
    drafts = generate([prompt_for(label) for label in labels]) if generate and labels else [""] * len(labels)
    if len(drafts) != len(labels):
        raise RuntimeError(f"the model returned {len(drafts)} texts for {len(labels)} prompts")
    results = []
    for label, draft in zip(labels, drafts):
        text = clean(draft or "")
        if is_gentle(text):
            results.append({"label": label, "text": text, "source": "model"})
        else:
            results.append({"label": label, "text": TEMPLATES[label], "source": "template"})
    return results


if set(TEMPLATES) != set(LABELS):  # fail at start-up if labels.py and the wording have drifted apart
    raise RuntimeError(f"TEMPLATES and labels.py differ: {sorted(set(TEMPLATES) ^ set(LABELS))}")
