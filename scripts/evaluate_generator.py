"""Measure the output generator on the held-out test petitions, which are all real and never seen in training.

    python -m scripts.evaluate_generator [--model google/flan-t5-base] [--json report.json] [--show 10]

Each test pair goes through suggestions.suggest, the code the service runs. Reported per run:

  fallback rate   how often the model's text was refused and the fixed wording shown instead, and why
  relevance       for each suggestion, is its own draft the closest of all test drafts (nomic-embed-text cosine)?
                  hit@1 and hit@5. The fixed wording is scored the same way: it is the same for every draft, so it
                  shows what advice that ignores the draft gets.
  example title   how often the suggestion gives example wording in quotes, and how much of it copies the title

It cannot tell whether advice is good. Read --show examples for that.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch

from src.output_generator import config, suggestions
from scripts.train_generator import load_pairs
from src.duplication_checker.checker import OllamaEmbedder


def relevance(texts, drafts, embedder):
    """Share of texts whose own draft is the closest, and among the five closest, of all drafts."""
    vectors = torch.tensor([list(v) for v in embedder.embed(texts) + embedder.embed(drafts)])
    vectors = torch.nn.functional.normalize(vectors, dim=1)
    scores = vectors[:len(texts)] @ vectors[len(texts):].T
    ranks = (scores > scores.diagonal().unsqueeze(1)).sum(dim=1)
    return {f"hit@{k}": round((ranks < k).float().mean().item(), 3) for k in (1, 5)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="model to test (default: [output_generator] model_dir)")
    parser.add_argument("--split", default="test", choices=("test", "validation"))
    parser.add_argument("--json", help="write the report and every suggestion here")
    parser.add_argument("--show", type=int, default=0, help="print this many suggestions")
    args = parser.parse_args()
    if args.model:
        config.MODEL_DIR = args.model
    from src.output_generator.model import Generator

    generator, rows = Generator(), load_pairs(args.split)
    raw = {}

    def generate(prompts):
        texts = generator.generate(prompts)
        raw.update(zip(prompts, texts))
        return texts

    results, started = [], time.time()
    for row in rows:
        [one] = suggestions.suggest([row["label"]], row["draft"], row["similar"], generate)
        text = suggestions.clean(raw[row["input"]])
        results.append({"id": row["id"], "label": row["label"], "title": row["draft"]["title"], **one,
                        "model_text": text, "refused": suggestions.problem_with(text, row["draft"], row["label"])})
    seconds = (time.time() - started) / len(rows)

    drafts = [f"{r['draft']['title']}. {r['draft']['summary']}" for r in rows]
    embedder = OllamaEmbedder("nomic-embed-text")
    examples = [(example, r["title"]) for r in results if (example := suggestions.example_in(r["text"]))]
    report = {
        "model": str(config.MODEL_DIR if args.model else Path(config.MODEL_DIR).name), "split": args.split,
        "pairs": len(rows), "seconds_per_suggestion": round(seconds, 2), "device": str(generator.device),
        "fallback_rate": round(sum(r["source"] == "template" for r in results) / len(results), 3),
        "refused": dict(Counter(r["refused"] for r in results if r["refused"])),
        "fallback_by_label": dict(Counter(r["label"] for r in results if r["source"] == "template")),
        "relevance": relevance([r["text"] for r in results], drafts, embedder),
        "relevance_fixed_wording": relevance([suggestions.WORDING[r["label"]] for r in results], drafts, embedder),
        "example_title_rate": round(len(examples) / len(results), 3),
        "example_equals_title": sum(a.lower().strip(" .!") == b.lower().strip(" .!") for a, b in examples),
        "distinct_texts": len({r["text"] for r in results}),
    }
    print(json.dumps(report, indent=2))
    for r in results[:args.show]:
        print(f"\n[{r['label']}, {r['source']}] {r['title']}\n  {r['text']}")
        if r["source"] == "template":
            print(f"  refused ({r['refused']}): {r['model_text']}")
    if args.json:
        Path(args.json).write_text(json.dumps({**report, "suggestions": results}, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
