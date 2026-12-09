import pytest

from src.classifier import config
from src.classifier.model import Classifier


@pytest.fixture(scope="module")
def classifier():
    return Classifier()


def test_returns_a_score_for_every_label(classifier):
    [result] = classifier.predict(["hello world"])
    assert set(result["scores"]) == set(classifier.id2label.values())


def test_scores_are_probabilities(classifier):
    [result] = classifier.predict(["hello world"])
    assert all(0.0 <= s <= 1.0 for s in result["scores"].values())


def test_labels_follow_the_threshold(classifier):
    [result] = classifier.predict(["hello world"])
    expected = [name for name, s in result["scores"].items() if s >= config.THRESHOLD]
    assert result["labels"] == expected


def test_one_result_per_text(classifier):
    assert len(classifier.predict(["a", "b", "c"])) == 3


def test_batching_does_not_change_scores(classifier):
    # Padding a short text next to a long one must not change its result.
    alone = classifier.predict(["short text"])[0]["scores"]
    batched = classifier.predict(["short text", "a much longer text " * 30])[0]["scores"]
    for label, score in alone.items():
        assert batched[label] == pytest.approx(score, abs=1e-3)


def test_very_long_text_is_truncated(classifier):
    [result] = classifier.predict(["word " * 5000])
    assert result["scores"]


def test_same_input_gives_same_output(classifier):
    assert classifier.predict(["hello world"]) == classifier.predict(["hello world"])