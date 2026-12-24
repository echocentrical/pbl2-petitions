"""The real flan-t5 model behind the output generator (drop into tests/).

Needs torch, transformers and the model folder (python -m scripts.train_generator); skipped otherwise.
Runs on the CPU, with device = cpu in tests/test.config.
"""
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from src.classifier.labels import LABELS  # noqa: E402
from src.output_generator import advice, config, suggestions  # noqa: E402

if not config.MODEL_DIR.is_dir():
    pytest.skip(f"no model folder at {config.MODEL_DIR}: run python -m scripts.train_generator",
                allow_module_level=True)

from src.output_generator.model import Generator  # noqa: E402


DRAFT = {"title": "Sort out the buses", "summary": "Buses in my town are always late.", "details": ""}


@pytest.fixture(scope="module")
def generator():
    return Generator()


def test_one_text_per_prompt(generator):
    prompts = [suggestions.prompt_for("defamatory", DRAFT), suggestions.prompt_for("foi_request", DRAFT)]
    texts = generator.generate(prompts)
    assert len(texts) == 2
    assert all(isinstance(t, str) for t in texts)


def test_same_prompt_gives_the_same_text(generator):
    prompt = suggestions.prompt_for("no_clear_action", DRAFT)
    assert generator.generate([prompt]) == generator.generate([prompt])


def test_advice_built_on_the_model_is_always_gentle(generator):
    # Whatever the model writes, a suggestion is either its text (passed the check) or the built-in wording.
    message = {"id": "a" * 64, "draft": DRAFT,
               "classifier": {"scores": {}, "labels": LABELS[:3]},
               "duplication_checker": {"candidates": []}}
    result = advice.build_result(message, generator.generate)
    assert [s["label"] for s in result["suggestions"]] == LABELS[:3]
    assert all(suggestions.is_gentle(s["text"]) for s in result["suggestions"])
    assert all(s["source"] in {"model", "template"} for s in result["suggestions"])
    assert result["text"].strip()
