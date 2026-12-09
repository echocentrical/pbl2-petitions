import json

from src.classifier import config
from src.classifier.labels import LABELS


def test_model_labels_match_labels_file():
    with open(config.MODEL_DIR / "config.json") as f:
        id2label = json.load(f)["id2label"]
    assert [id2label[str(i)] for i in range(len(id2label))] == LABELS