import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.device import pick_device

from . import config, deberta_cnn


class Classifier:
    def __init__(self):
        self.device = pick_device(config.DEVICE)
        if config.ARCHITECTURE == "deberta-cnn":
            model, labels = deberta_cnn.load(config.MODEL_DIR)
            self.id2label = dict(enumerate(labels))
        else:
            model = AutoModelForSequenceClassification.from_pretrained(config.MODEL_DIR)
            self.id2label = model.config.id2label
        self.model = model.to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(config.MODEL_DIR)

    def predict(self, texts: list[str]) -> list[dict]:
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.MAX_LENGTH,
        ).to(self.device)

        with torch.inference_mode():
            output = self.model(**inputs)
        logits = output if isinstance(output, torch.Tensor) else output.logits

        probs = torch.sigmoid(logits).cpu()  # independent score per label

        results = []
        for row in probs:
            scores = {self.id2label[i]: round(p.item(), 4) for i, p in enumerate(row)}
            results.append({
                "scores": scores,
                "labels": [name for name, s in scores.items() if s >= config.THRESHOLD],
            })
        return results