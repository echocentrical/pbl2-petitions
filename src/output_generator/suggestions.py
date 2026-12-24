"""Suggestions for the labels the classifier raised.

A label is a rule the petition may be breaking (see src/classifier/labels.py). For each raised label the
fine-tuned flan-t5 model writes a few sentences on how this draft might be improved. DUPLICATE is handled the
same way when the duplication checker flags an open petition. What the model is given, and what the
fine-tuning examples (scripts/build_generator_pairs.py) use as input, is prompt_for.

The model's text is used only if problem_with finds nothing wrong: it reads as a suggestion and not as an
order, it is about this draft, and it repeats no swearing. Otherwise the fixed wording in WORDING is used, so
the website never shows something assertive. "source" says which of the two a suggestion is.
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

# Not a classifier label: the suggestion written when the duplication checker flags an open petition.
DUPLICATE = "duplicate"
WORDING = {**TEMPLATES, DUPLICATE: (
    "An open petition seems to ask for much the same thing. You might consider adding your signature to it, or "
    "saying in the title what your petition asks for that the open one does not.")}
PROBLEMS = {**RUBRIC, DUPLICATE: "Asks for the same thing as a petition that is already open"}

# Words that make a sentence an instruction or a certainty rather than a suggestion.
ASSERTIVE = re.compile(
    r"\b(must|mustn't|have to|has to|had to|need to|needs to|required|always|never|definitely|certainly"
    r"|do not|don't|cannot|can't|won't|is not allowed|are not allowed|will be rejected)\b", re.I)
# At least one of these marks a sentence as tentative.
HEDGE = re.compile(r"\b(may|might|could|perhaps|possibly|consider|worth|it can help|one option)\b", re.I)


SWEARING = re.compile(r"\b(f+[u*]+c*k\w*|sh[i1*]t\w*|bastards?|wank\w*|twat\w*|arse\w*|bollocks|cunt\w*|crap)\b", re.I)
STOPWORDS = set("about after again also because been before being could does from government have into more much other "
                "over parliament petition should some such than that their them then there these they this those "
                "through very want were what when where which while will with would your".split())


def prompt_for(label: str, draft: dict, similar: list[str] = ()) -> str:
    """The model's input for one label. Fine-tune on exactly this text.

    draft has "title", "summary" and "details"; similar holds the titles of open petitions the duplication
    checker flagged. The draft's details come last, so a long draft loses only their end to truncation.
    label is a classifier label or DUPLICATE.
    """
    return "\n".join((
        "Suggest, gently and without being assertive, how this UK Parliament petition might be improved "
        "while keeping what its author wants.",
        f"Problem: {PROBLEMS[label]}.",
        f"Similar open petitions: {'; '.join(' '.join(title.split()) for title in similar) or 'none'}",
        f"Title: {' '.join(draft['title'].split())}",
        f"Background: {' '.join(draft['summary'].split())}",
        f"Details: {' '.join(draft['details'].split()) or 'none'}",
    ))


def clean(text: str) -> str:
    text = " ".join(text.split())
    if text and text[-1] not in ".!?":
        text += "."
    return text


def is_gentle(text: str) -> bool:
    """True if the text reads as a tentative suggestion: a sensible length, no orders, at least one hedge."""
    return MIN_CHARS <= len(text) <= MAX_CHARS and not ASSERTIVE.search(text) and bool(HEDGE.search(text))


def words(text: str) -> set[str]:
    """The words that say what a text is about."""
    return {word for word in re.findall(r"[a-z]{4,}", text.lower()) if word not in STOPWORDS}


def problem_with(text: str, draft: dict) -> str | None:
    """Why a text is not shown as a suggestion for this draft, or None."""
    if not is_gentle(text):
        return "not gentle"
    if SWEARING.search(text):
        return "swearing"
    if not words(text) & words(" ".join(draft.values())):
        return "not about this draft"
    return None


def suggest(labels: list[str], draft: dict, similar: list[str] = (), generate=None) -> list[dict]:
    """One suggestion per label, in the order given: {"label", "rule", "text", "source": "model" | "template"}.

    generate maps a list of prompts to a list of texts (the model). Without it every suggestion
    comes from WORDING.
    """
    prompts = [prompt_for(label, draft, similar) for label in labels]
    texts = generate(prompts) if generate and labels else [""] * len(labels)
    if len(texts) != len(labels):
        raise RuntimeError(f"the model returned {len(texts)} texts for {len(labels)} prompts")
    results = []
    for label, text in zip(labels, texts):
        text = clean(text or "")
        rule = PROBLEMS[label]
        if problem_with(text, draft) is None:
            results.append({"label": label, "rule": rule, "text": text, "source": "model"})
        else:
            results.append({"label": label, "rule": rule, "text": WORDING[label], "source": "template"})
    return results


if set(TEMPLATES) != set(LABELS):  # fail at start-up if labels.py and the wording have drifted apart
    raise RuntimeError(f"TEMPLATES and labels.py differ: {sorted(set(TEMPLATES) ^ set(LABELS))}")
