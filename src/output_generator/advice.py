"""Turn the scheduler's message into advice for the website.

Input (what the scheduler's combine() builds):
    {"id": ...,
     "draft": {"title", "summary", "details"},
     "classifier": {"scores": {label: probability}, "labels": [raised labels]},
     "duplication_checker": {"candidates": [{"petition_id", "action", "signatures", "score", "decision", ...}]}}

Output ("text" is the whole advice as plain text; the other fields are the same content in structured form):
    {"text": "...",
     "violations": [{"label", "rule", "score"}],          every raised label, most likely first
     "suggestions": [{"label", "rule", "text", "source"}],   source: "model" (written for this draft) or "template"
     "petitions": [{"id", "action", "signatures", "url"}]}

Only candidates the duplication checker marked same_requested_action are suggested, strongest first. When there
are any, the model sees their titles and the first suggestion, labelled "duplicate", is about them.
"""
from protocol import ServiceError, read_draft

from src.classifier.labels import LABELS, RUBRIC

from .suggestions import DUPLICATE, suggest

SAME_ACTION = "same_requested_action"  # the duplication checker's decision for a likely duplicate
DEFAULT_URL = "https://petition.parliament.uk/petitions/{id}"
MAX_ACTION_CHARS = 200


def _number(value) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def read_request(message) -> tuple[list[str], list[dict]]:
    """Check the message; return (raised labels, most likely first, and the likely duplicates, strongest first)."""
    if not isinstance(message, dict):
        raise ServiceError("expected a JSON object")

    classifier = message.get("classifier")
    if not isinstance(classifier, dict) or not isinstance(classifier.get("labels"), list):
        raise ServiceError("'classifier' must be an object with a 'labels' list")
    scores = classifier.get("scores", {})
    if not isinstance(scores, dict):
        raise ServiceError("'classifier.scores' must be an object")
    labels = []
    for label in classifier["labels"]:
        if label not in LABELS:
            raise ServiceError(f"unknown label {label!r}")
        if label not in labels:
            labels.append(label)
    labels.sort(key=lambda label: -_number(scores.get(label)))  # ties keep the classifier's order

    checker = message.get("duplication_checker")
    if not isinstance(checker, dict) or not isinstance(checker.get("candidates"), list):
        raise ServiceError("'duplication_checker' must be an object with a 'candidates' list")
    duplicates, seen = [], set()
    for item in checker["candidates"]:
        if not isinstance(item, dict):
            raise ServiceError("every candidate must be an object")
        if item.get("decision") != SAME_ACTION:
            continue
        petition_id, action = item.get("petition_id"), item.get("action")
        if type(petition_id) is not int or not isinstance(action, str) or not action.strip():
            raise ServiceError("a likely duplicate needs an integer 'petition_id' and a text 'action'")
        if petition_id not in seen:
            seen.add(petition_id)
            duplicates.append(item)
    duplicates.sort(key=lambda item: -_number(item.get("score")))
    return labels, duplicates


def petition_entry(item: dict, url: str) -> dict:
    action = " ".join(item["action"].split())
    if len(action) > MAX_ACTION_CHARS:
        action = action[:MAX_ACTION_CHARS - 3].rstrip() + "..."
    signatures = item.get("signatures")
    return {
        "id": item["petition_id"],
        "action": action,
        "signatures": signatures if type(signatures) is int and signatures >= 0 else None,
        "url": url.replace("{id}", str(item["petition_id"])),
    }


def compose_text(petitions: list[dict], suggestions: list[dict]) -> str:
    parts = []
    if petitions:
        if len(petitions) == 1:
            intro = ("A petition that is already open seems to ask for something very close to yours. You may "
                     "like to read it, and perhaps add your signature to it rather than start a new petition:")
        else:
            intro = (f"{len(petitions)} petitions that are already open seem to ask for something very close "
                     "to yours. You may like to read them, and perhaps add your signature to one of them "
                     "rather than start a new petition:")
        lines = [intro]
        for p in petitions:
            n = p["signatures"]
            count = f" ({n:,} signature{'' if n == 1 else 's'})" if n is not None else ""
            lines.append(f"- {p['action']}{count}\n  {p['url']}")
        parts.append("\n".join(lines))
    if suggestions:
        lines = ["Some ways your petition might be improved. These are only suggestions, and you know your "
                 "petition best:"]
        lines += [f"- {s['text']}" for s in suggestions]
        parts.append("\n".join(lines))
    if not parts:
        parts.append("This check did not find a similar open petition, or anything in the petition standards "
                     "that stood out. It is only a guide, so your petition may still be looked at more closely "
                     "when it is reviewed.")
    return "\n\n".join(parts)


def build_result(message, generate=None, *, max_petitions=3, max_suggestions=5, petition_url=DEFAULT_URL) -> dict:
    labels, duplicates = read_request(message)
    if not isinstance(message.get("draft"), dict):
        raise ServiceError("'draft' must be an object with a title, a summary and details")
    _, draft = read_draft({**message["draft"], "id": message.get("id")})
    scores = message["classifier"].get("scores", {})
    petitions = [petition_entry(item, petition_url) for item in duplicates[:max_petitions]]
    suggestions = suggest(([DUPLICATE] if petitions else []) + labels[:max_suggestions], draft,
                          [p["action"] for p in petitions], generate)
    return {"text": compose_text(petitions, suggestions),
            "violations": [{"label": label, "rule": RUBRIC[label], "score": _number(scores.get(label))}
                           for label in labels],
            "suggestions": suggestions, "petitions": petitions}
