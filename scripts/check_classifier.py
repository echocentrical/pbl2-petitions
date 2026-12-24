"""Check an installed classifier checkpoint against the research results.

    python -m scripts.check_classifier [--petitions 400]

Loads the [classifier] model exactly as the service does and scores real petitions from the gold set at the
configured threshold. The cross-validation in research/classifier/ scored DeBERTa + CNN at micro F1 0.714 on
petitions it had not seen. A final model was probably trained on these same petitions, so it should do at least as
well here. That makes this a loading check and not an evaluation: a clearly lower score means the checkpoint is
wrong, or cnn_head.json does not describe how it was trained.
"""
import argparse
import json
import random
import sys
import time

from scripts.build_generator_pairs import GOLD, GOLD_TO_LABEL
from src.classifier import config
from src.classifier.labels import LABELS
from src.classifier.model import Classifier

CROSS_VALIDATION_MICRO_F1 = 0.714


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--petitions", type=int, default=400)
    args = parser.parse_args()
    rows = [r for r in map(json.loads, GOLD.open(encoding="utf-8")) if not r["synthetic"] and r["action"].strip()]
    rows = random.Random(0).sample(rows, min(args.petitions, len(rows)))
    classifier, counts, started = Classifier(), {label: [0, 0, 0] for label in LABELS}, time.time()
    for row in rows:
        text = "\n".join(part.strip() for part in (row["action"], row["background"], row["additional_details"])
                         if part and part.strip())  # what the scheduler sends
        found = set(classifier.predict([text])[0]["labels"])
        true = {GOLD_TO_LABEL[key] for key in row["labels"] if key != "duplicate"}
        for label in LABELS:
            counts[label][0] += label in found and label in true
            counts[label][1] += label in found and label not in true
            counts[label][2] += label not in found and label in true
    print(f"{len(rows)} real petitions, threshold {config.THRESHOLD}, {classifier.device}, "
          f"{(time.time() - started) / len(rows) * 1000:.0f} ms each\n{'label':32}{'tp':>5}{'fp':>5}{'fn':>5}")
    for label, (tp, fp, fn) in counts.items():
        print(f"{label:32}{tp:5}{fp:5}{fn:5}")
    tp, fp, fn = map(sum, zip(*counts.values()))
    micro = 2 * tp / max(1, 2 * tp + fp + fn)
    print(f"micro F1 {micro:.3f} (cross-validation: {CROSS_VALIDATION_MICRO_F1})")
    if micro < CROSS_VALIDATION_MICRO_F1 - 0.05:
        sys.exit("FAILED: well below the research result. Check cnn_head.json (activation, pooling, padding, label "
                 "order) and that this is the trained checkpoint.")
    print("OK: the checkpoint loads and predicts as the research results lead you to expect")


if __name__ == "__main__":
    main()
