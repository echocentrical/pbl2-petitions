"""The classifier's labels, one per petition rule.

A label is present when the petition BREAKS that rule, so a petition that
passes every rule gets no labels. Order matters: a label's position is its
class id in the model. Never reorder or insert in the middle once a real model
has been trained; only add new labels at the end (and retrain).
"""

RUBRIC = {
    "no_clear_action": "Does not ask for a clear, specific action from the UK government",
    "not_government_responsibility": "Is not about something the UK government is directly responsible for",
    "defamatory": "Is defamatory",
    "honours_request": "Asks for someone to be given an honour, or to have one taken away",
    "job_request": "Asks for someone to be given a job or to lose their job (including parliamentary positions)",
    "no_confidence_vote": "Asks for a vote of no confidence",
    "party_political": "Contains party political material",
    "joke_or_nonsense": "Is a joke or nonsense",
    "advert_or_spam": "Is an advert or spam",
    "foi_request": "Is a Freedom of Information request",
    "offensive_language": "Contains offensive language",
    "offensive_or_extreme": "Is offensive or extreme",
}

LABELS = list(RUBRIC)