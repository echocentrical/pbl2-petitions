import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.classifier.labels import LABELS

BASE = "bert-base-uncased"   # use the same base the real fine-tune will use
OUT = "model"  # the tests use it; the application does not (see [classifier] in app.config)

torch.manual_seed(0)  # makes the random head reproducible

tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSequenceClassification.from_pretrained(
    BASE,
    num_labels=len(LABELS),
    id2label=dict(enumerate(LABELS)),
    label2id={label: i for i, label in enumerate(LABELS)},
    problem_type="multi_label_classification",
)
model.save_pretrained(OUT)
tokenizer.save_pretrained(OUT)
print("saved to", OUT, "with", len(LABELS), "labels")