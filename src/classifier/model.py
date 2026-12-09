import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import config


def pick_device() -> torch.device:
    if config.DEVICE != "auto":
        return torch.device(config.DEVICE)
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")  # confirm the GPU is actually usable
            return torch.device("cuda")
        except RuntimeError:
            pass
    return torch.device("cpu")


class Classifier:
    def __init__(self):
        self.device = pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(config.MODEL_DIR)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(config.MODEL_DIR)
            .to(self.device)
            .eval()
        )
        self.id2label = self.model.config.id2label

    def predict(self, texts: list[str]) -> list[dict]:
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.MAX_LENGTH,
        ).to(self.device)

        with torch.inference_mode():
            logits = self.model(**inputs).logits

        probs = torch.sigmoid(logits).cpu()  # independent score per label

        results = []
        for row in probs:
            scores = {self.id2label[i]: round(p.item(), 4) for i, p in enumerate(row)}
            results.append({
                "scores": scores,
                "labels": [name for name, s in scores.items() if s >= config.THRESHOLD],
            })
        return results