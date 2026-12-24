"""Tests for src/output_generator (drop into tests/).

No model is needed: a fake generator stands in for flan-t5. The model itself is tested in
tests/test_generator_model.py.
"""
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import types
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from protocol import WireError, call, server
from src.classifier.labels import LABELS, RUBRIC
from src.output_generator import advice, suggestions
from src.output_generator.server import make_handler

ROOT = Path(__file__).resolve().parents[1]
URL = "https://example.test/p/{id}"
GENTLE = "It may help to say what you would like the Government to do about rail lines."
DRAFT = {"title": "Fund rail lines", "summary": "Fund new rail lines in the north.", "details": ""}


# ───────────────────────────── helpers ──────────────────────────────

def candidate(pid, score=0.95, decision=advice.SAME_ACTION, action="Fund new rail lines in the north",
              signatures=1234):
    return {"petition_id": pid, "action": action, "signatures": signatures, "score": score,
            "decision": decision, "explanation": f"cosine {score}"}


def message(labels=(), candidates=()):
    """What the scheduler's combine() sends: the classifier's and the duplication checker's results."""
    scores = {label: 0.9 if label in labels else 0.1 for label in LABELS}
    return {"id": "a" * 64, "draft": DRAFT, "classifier": {"scores": scores, "labels": list(labels)},
            "duplication_checker": {"candidates": list(candidates)}}


class FakeGenerator:
    def __init__(self, reply=lambda prompt: GENTLE):
        self.reply, self.calls = reply, []

    def generate(self, prompts):
        self.calls.append(list(prompts))
        return [self.reply(p) for p in prompts]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ───────────────────────────── wording ──────────────────────────────

@pytest.mark.parametrize("label", LABELS)
def test_every_label_has_wording_that_passes_its_own_check(label):
    assert suggestions.is_gentle(suggestions.TEMPLATES[label])


def test_wording_covers_exactly_the_labels():
    assert set(suggestions.TEMPLATES) == set(LABELS)


@pytest.mark.parametrize("label", LABELS)
def test_prompt_names_the_rule(label):
    assert RUBRIC[label] in suggestions.prompt_for(label, DRAFT)


@pytest.mark.parametrize("text", [GENTLE, "You might consider stating the specific change you would like to see."])
def test_gentle_text_passes(text):
    assert suggestions.is_gentle(text)


@pytest.mark.parametrize("text", [
    "You must state the specific change you want. It may help.",   # an order
    "State the specific change you want to the Government.",       # no hedge at all
    "It may help.",                                                 # too short to be useful
    "It may help " + "to say more " * 50,                           # too long
    "You may say it, but you definitely should do it properly.",    # a certainty
    "",
])
def test_ungentle_text_is_refused(text):
    assert not suggestions.is_gentle(text)


# ──────────────────────────── suggestions ───────────────────────────

def test_model_text_is_used_when_it_is_gentle():
    [one] = suggestions.suggest(["defamatory"], DRAFT, generate=FakeGenerator(lambda p: "  It might   help to\nsoften the rail wording  ").generate)
    assert one == {"label": "defamatory", "rule": RUBRIC["defamatory"],
                   "text": "It might help to soften the rail wording.", "source": "model"}


def test_unusable_model_text_falls_back_to_the_wording_for_that_label_only():
    replies = iter(["You must rewrite it.", "", GENTLE])
    result = suggestions.suggest(["defamatory", "joke_or_nonsense", "foi_request"], DRAFT,
                                 generate=FakeGenerator(lambda p: next(replies)).generate)
    assert [r["source"] for r in result] == ["template", "template", "model"]
    assert result[0]["text"] == suggestions.TEMPLATES["defamatory"]
    assert result[1]["text"] == suggestions.TEMPLATES["joke_or_nonsense"]


def test_prompts_go_to_the_model_in_one_batch_in_label_order():
    fake = FakeGenerator()
    suggestions.suggest(["foi_request", "defamatory"], DRAFT, ["Build railways"], fake.generate)
    assert fake.calls == [[suggestions.prompt_for(label, DRAFT, ["Build railways"])
                           for label in ("foi_request", "defamatory")]]


def test_the_model_sees_the_whole_draft_and_the_similar_petitions():
    draft = {"title": "Fix  the trains", "summary": "They are late.", "details": "Line 1.\nLine 2."}
    prompt = suggestions.prompt_for("defamatory", draft, ["Fund rail", "Run more trains"])
    for part in ("Title: Fix the trains", "Background: They are late.", "Details: Line 1. Line 2.",
                 "Similar open petitions: Fund rail; Run more trains"):
        assert part in prompt.splitlines()
    assert "Similar open petitions: none" in suggestions.prompt_for("defamatory", DRAFT)


@pytest.mark.parametrize("text, label, problem", [
    (GENTLE, "defamatory", None),
    ("You must fund the rail lines.", "defamatory", "not gentle"),
    ("The open petition 'Don't cut rail lines' may cover this. You could ask for 'Fund rail repairs'.", "duplicate", None),
    ("The open petition 'Fund rail lines' may cover this. You could ask for 'Never cut rail'.", "duplicate", "not gentle"),
    ("You could leave the word shite out of the rail request.", "offensive_language", "swearing"),
    ("You might consider asking for more hospital beds.", "defamatory", "not about this draft"),
    ("You could ask for 'Sack the rail minister at once'.", "job_request", "example has the same problem"),
    ("'Sack the rail minister' may be a job request. You could ask for 'Fund rail repairs'.", "job_request", None),
    ("You could ask for 'Fund the rail lines'.", "no_clear_action", "example repeats the title"),
    ("You could ask for 'Fund the rail lines'.", "offensive_language", None),  # the same request, reworded
])
def test_problem_with_says_why_a_text_is_not_shown(text, label, problem):
    assert suggestions.problem_with(text, DRAFT, label) == problem


@pytest.mark.parametrize("text, example", [
    ("The joke about 'the Great' may confuse. You could ask for 'Ban plastic bags in shops'.", "Ban plastic bags in shops"),
    ("Workers' pay is the point, for example 'Raise nurses' pay by 5%'.", "Raise nurses' pay by 5%"),
    ("You could ask for 'Fund women's refuges in Wales', which is clearer.", "Fund women's refuges in Wales"),
    ("The word 'daft' may put readers off.", None),
])
def test_the_example_is_read_past_other_quotes_and_apostrophes(text, example):
    assert suggestions.example_in(text) == example


def test_a_defamation_example_does_not_name_the_person():
    draft = {"title": "Jail him", "summary": "The Home Office let Joe Henry Bloggs and Liz Roe steal rail money. In Leeds too.", "details": ""}
    for example, problem in (("Investigate JO HENRY BLOGGS over rail money", "example names the person"),
                             ("Investigate LIZ ROE over rail money", "example names the person"),
                             ("Make the Home Office publish rail money in Leeds", None)):
        assert suggestions.problem_with(f"You could ask for '{example}'.", draft, "defamatory") == problem


def test_a_flagged_duplicate_reaches_the_model_and_gets_its_own_suggestion():
    fake = FakeGenerator()
    result = advice.build_result(message(["defamatory"], [candidate(5, action="Build northern rail")]), fake.generate)
    assert [s["label"] for s in result["suggestions"]] == [suggestions.DUPLICATE, "defamatory"]
    assert all("Similar open petitions: Build northern rail" in prompt for prompt in fake.calls[0])


def test_a_message_without_a_draft_is_refused():
    msg = message(["defamatory"])
    del msg["draft"]
    with pytest.raises(advice.ServiceError, match="'draft'"):
        advice.build_result(msg)


def test_without_a_model_the_wording_is_used():
    result = suggestions.suggest(["defamatory", "foi_request"], DRAFT)
    assert [r["source"] for r in result] == ["template", "template"]
    assert suggestions.suggest([], DRAFT) == []


def test_model_returning_the_wrong_number_of_texts_is_an_error():
    with pytest.raises(RuntimeError, match="1 texts for 2 prompts"):
        suggestions.suggest(["defamatory", "foi_request"], DRAFT, generate=lambda prompts: [GENTLE])


# ───────────────────────────── the request ──────────────────────────

@pytest.mark.parametrize("bad, expected", [
    ([], "expected a JSON object"),
    ({"duplication_checker": {"candidates": []}}, "'classifier'"),
    ({"classifier": {"labels": "defamatory"}, "duplication_checker": {"candidates": []}}, "'classifier'"),
    ({"classifier": {"labels": [], "scores": []}, "duplication_checker": {"candidates": []}}, "scores"),
    ({"classifier": {"labels": ["not_a_label"]}, "duplication_checker": {"candidates": []}}, "unknown label"),
    ({"classifier": {"labels": []}}, "'duplication_checker'"),
    ({"classifier": {"labels": []}, "duplication_checker": {}}, "'duplication_checker'"),
    ({"classifier": {"labels": []}, "duplication_checker": {"candidates": ["x"]}}, "candidate must be an object"),
    ({"classifier": {"labels": []}, "duplication_checker": {"candidates": [candidate("7")]}}, "petition_id"),
    ({"classifier": {"labels": []}, "duplication_checker": {"candidates": [candidate(7, action=" ")]}}, "action"),
])
def test_malformed_requests_are_refused(bad, expected):
    with pytest.raises(advice.ServiceError, match=re.escape(expected)):
        advice.read_request(bad)


def test_labels_come_most_likely_first_without_repeats():
    msg = message(["defamatory", "foi_request", "joke_or_nonsense", "defamatory"])
    msg["classifier"]["scores"].update(defamatory=0.6, foi_request=0.95, joke_or_nonsense=0.7)
    labels, _ = advice.read_request(msg)
    assert labels == ["foi_request", "joke_or_nonsense", "defamatory"]


def test_only_likely_duplicates_are_suggested_strongest_first_once_each():
    candidates = [candidate(1, 0.93), candidate(2, 0.99), candidate(3, 0.5, decision="below_threshold"),
                  candidate(2, 0.97), candidate(4, 0.95)]
    _, duplicates = advice.read_request(message(candidates=candidates))
    assert [d["petition_id"] for d in duplicates] == [2, 4, 1]


# ───────────────────────────── the advice ───────────────────────────

def test_petition_entry_is_tidy_and_linked():
    entry = advice.petition_entry(candidate(7, action="  Fund\nrail  \t lines ", signatures=5), URL)
    assert entry == {"id": 7, "action": "Fund rail lines", "signatures": 5, "url": "https://example.test/p/7"}
    assert advice.petition_entry(candidate(7, signatures=-3), URL)["signatures"] is None
    assert advice.petition_entry(candidate(7, signatures="12"), URL)["signatures"] is None
    long_entry = advice.petition_entry(candidate(7, action="word " * 100), URL)
    assert len(long_entry["action"]) == advice.MAX_ACTION_CHARS and long_entry["action"].endswith("...")


def test_text_with_duplicates_only():
    result = advice.build_result(message(candidates=[candidate(11, signatures=1234)]), petition_url=URL)
    assert [s["label"] for s in result["suggestions"]] == [suggestions.DUPLICATE] and result["violations"] == []
    assert "A petition that is already open" in result["text"]
    assert "- Fund new rail lines in the north (1,234 signatures)\n  https://example.test/p/11" in result["text"]


def test_text_with_several_duplicates_and_a_single_signature():
    result = advice.build_result(message(candidates=[candidate(1, 0.99, signatures=1), candidate(2, 0.98)]),
                                 petition_url=URL)
    assert "2 petitions that are already open" in result["text"]
    assert "(1 signature)" in result["text"] and "(1 signatures)" not in result["text"]
    assert [p["id"] for p in result["petitions"]] == [1, 2]


def test_text_with_suggestions_only():
    result = advice.build_result(message(["defamatory"]), petition_url=URL)
    assert result["petitions"] == []
    assert "These are only suggestions" in result["text"]
    assert f"- {suggestions.TEMPLATES['defamatory']}" in result["text"]
    assert "already open" not in result["text"]


def test_text_with_both_puts_the_petitions_first():
    result = advice.build_result(message(["defamatory"], [candidate(5)]), petition_url=URL)
    assert result["text"].index("already open") < result["text"].index("might be improved")


def test_text_when_nothing_was_found_is_still_something_to_show():
    text = advice.build_result(message())["text"]
    assert text.strip() and "did not find" in text and "only a guide" in text


def test_limits_on_petitions_and_suggestions():
    labels = ["defamatory", "foi_request", "joke_or_nonsense"]
    msg = message(labels, [candidate(i, 0.99 - i / 100) for i in range(1, 6)])
    msg["classifier"]["scores"].update(defamatory=0.99, foi_request=0.8, joke_or_nonsense=0.7)
    result = advice.build_result(msg, max_petitions=2, max_suggestions=2, petition_url=URL)
    assert [p["id"] for p in result["petitions"]] == [1, 2]
    assert [s["label"] for s in result["suggestions"]] == [suggestions.DUPLICATE, "defamatory", "foi_request"]
    assert [v["label"] for v in result["violations"]] == labels  # every raised label, not only those with advice


def test_the_wording_around_the_content_is_not_assertive():
    result = advice.build_result(message(LABELS, [candidate(1), candidate(2)]), petition_url=URL)
    assert not suggestions.ASSERTIVE.search(result["text"])
    assert len(result["suggestions"]) == advice.build_result.__kwdefaults__["max_suggestions"] + 1  # and the duplicate


# ───────────────────── over the wire, and with its neighbours ───────

@pytest.fixture
def generator_address():
    tcp = server(make_handler(petition_url=URL), "127.0.0.1", 0, "test generator")
    threading.Thread(target=tcp.serve_forever, args=(0.05,), daemon=True).start()
    yield tcp.server_address
    tcp.shutdown()
    tcp.server_close()


def test_round_trip_over_the_wire(generator_address):
    result = call(generator_address, message(["no_clear_action"], [candidate(42)]), timeout=5)
    assert isinstance(result["text"], str) and result["text"].strip()
    assert "https://example.test/p/42" in result["text"]
    assert result["suggestions"][1:] == [{"label": "no_clear_action", "rule": RUBRIC["no_clear_action"],
                                          "text": suggestions.TEMPLATES["no_clear_action"], "source": "template"}]
    assert result["petitions"][0]["id"] == 42


def test_bad_request_gets_an_error_reply_and_the_server_keeps_going(generator_address):
    with pytest.raises(WireError, match="unknown label"):
        call(generator_address, message(["nope"]), timeout=5)
    assert call(generator_address, message(), timeout=5)["text"]


def test_handler_uses_the_model_when_given_one():
    fake = FakeGenerator()
    result = make_handler(fake, petition_url=URL)(message(["defamatory", "foi_request"]))
    assert [s["source"] for s in result["suggestions"]] == ["model", "model"]
    assert len(fake.calls) == 1


def scheduler_module():
    spec = importlib.util.spec_from_file_location("scheduler_for_generator_tests",
                                                  ROOT / "src" / "scheduler" / "scheduler.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses needs the module registered
    spec.loader.exec_module(module)
    return module


def test_accepts_what_the_schedulers_combine_builds():
    job = types.SimpleNamespace(id="b" * 64, fields=DRAFT)
    classifier_result = {"scores": {label: 0.1 for label in LABELS} | {"foi_request": 0.8}, "labels": ["foi_request"]}
    checker_result = {"candidates": [candidate(9)]}
    combined = scheduler_module().combine(job, classifier_result, checker_result)
    result = make_handler(petition_url=URL)(combined)
    assert "https://example.test/p/9" in result["text"]
    assert suggestions.TEMPLATES["foi_request"] in result["text"]


def test_the_website_accepts_the_reply_and_shows_the_text(generator_address):
    path = ROOT / "src" / "website" / "server.py"
    if not path.exists():
        pytest.skip("no src/website/server.py")
    spec = importlib.util.spec_from_file_location("website_server_for_generator_tests", path)
    website = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(website)
    combine = scheduler_module().combine

    def advise(request):  # stands in for the scheduler: the real combine(), then the real generator
        job = types.SimpleNamespace(id=request["id"], fields={k: request[k] for k in DRAFT})
        classifier_result = {"scores": {"no_clear_action": 0.9, "defamatory": 0.7},
                             "labels": ["no_clear_action", "defamatory"]}
        checker_result = {"candidates": [candidate(123456)]}
        return call(generator_address, combine(job, classifier_result, checker_result), 5)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(website.Handler, similar=lambda title: [], advise=advise))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        draft = {"title": "Fund rail lines", "summary": "Fund new rail lines in the north.", "details": ""}
        request = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/api/advice",
                                         data=json.dumps(draft).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as response:
            status, body = response.status, json.load(response)
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert status == 200
    assert re.fullmatch(r"[0-9a-f]{64}", body["id"])
    assert "https://example.test/p/123456" in body["text"]
    assert suggestions.TEMPLATES["no_clear_action"] in body["text"]


# ─────────────────────────── the entry point ────────────────────────

def start_service(tmp_path, **settings):
    """Run `python -m src.output_generator.server` with its own config and a free port."""
    port = free_port()
    values = {"host": "127.0.0.1", "port": port, "use_model": "false", **settings}
    config = tmp_path / "t.config"
    config.write_text("[output_generator]\n" + "".join(f"{k} = {v}\n" for k, v in values.items()))
    proc = subprocess.Popen([sys.executable, "-m", "src.output_generator.server"], cwd=ROOT,
                            env={**os.environ, "APP_CONFIG": str(config)},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc, ("127.0.0.1", port)


def test_service_starts_and_answers_without_a_model(tmp_path):
    proc, address = start_service(tmp_path)
    try:
        deadline = time.time() + 30
        while True:
            assert proc.poll() is None, proc.stdout.read()
            try:
                socket.create_connection(address, timeout=0.5).close()
                break
            except OSError:
                assert time.time() < deadline, "service did not start"
                time.sleep(0.1)
        assert call(address, message(["defamatory"]), timeout=10)["text"]
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_missing_model_folder_stops_the_service_with_a_clear_message(tmp_path):
    proc, _ = start_service(tmp_path, use_model="true", model_dir="no_such_folder")
    output, _ = proc.communicate(timeout=30)
    assert proc.returncode != 0
    assert "model folder not found" in output and "use_model = false" in output
