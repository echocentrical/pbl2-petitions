"""Join the written suggestions with their petitions: the training data of the output generator (flan-t5).

    python -m scripts.build_generator_pairs          (writes dataset/recommendations/pairs.jsonl)
    python -m scripts.build_generator_pairs --todo 5 (petitions still without a suggestion, in 5 files for the writers)

Each pair is one petition and one problem it has. The input is suggestions.prompt_for, exactly what the running
service sends. The suggestions are in dataset/recommendations/targets.jsonl, written by Claude to writing_guide.md;
the writers also saw the annotator's reason from the gold set, which the model never does.

Petitions come from the gold set (dataset/rejected/gold/gold_labels.jsonl), real ones first, synthetic ones to top
up rare rules. Duplicate pairs use the open petition that staff linked. Splits are by petition: validation and test
hold only real petitions, and none of them appears in training. Test pairs have no written suggestion.
"""
import argparse
from collections import Counter
import json
import random

from src.output_generator.suggestions import DUPLICATE, clean, example_in, problem_with, prompt_for
from src.settings import PROJECT_ROOT

GOLD = PROJECT_ROOT / "dataset/rejected/gold/gold_labels.jsonl"
EXPORT = PROJECT_ROOT / "dataset/petitions_2015.01.01-2026.10.31.json"
OUT = PROJECT_ROOT / "dataset/recommendations"

# gold-set key -> classifier label (the same mapping as the BERT baseline's training_report.json)
GOLD_TO_LABEL = {
    "unclear_action": "no_clear_action", "not_uk_gov_responsibility": "not_government_responsibility",
    "defamatory": "defamatory", "honours": "honours_request", "jobs": "job_request",
    "no_confidence": "no_confidence_vote", "party_political": "party_political",
    "joke_nonsense": "joke_or_nonsense", "ad_spam": "advert_or_spam", "foi": "foi_request",
    "offensive_language": "offensive_language", "offensive_extreme": "offensive_or_extreme",
    "duplicate": DUPLICATE,
}

def check_target(text, draft, label):
    """Why a written suggestion is not a usable target, or None."""
    if problem := problem_with(text, draft, label):
        return problem
    example = example_in(text)
    if example is None:
        return "no example title"
    if len(example) > 80:
        return "example title too long"
    return None


def collect(per_label, held_out, seed):
    """[{id, split, label, draft, similar, reason, synthetic}], splits by petition."""
    rng = random.Random(seed)
    rows = [json.loads(line) for line in GOLD.open(encoding="utf-8")]
    linked = {pid for r in rows if r["linked_open_at_rejection"] for pid in r["linked_petition_ids"]}
    titles = open_titles(linked)
    pools, by_label = {}, {}
    for row in rows:
        row["draft"] = {"title": " ".join(row["action"].split()), "summary": " ".join((row["background"] or "").split()),
                        "details": " ".join((row["additional_details"] or "").split())}
        if not row["draft"]["title"] or not row["draft"]["summary"]:
            continue
        row["similar"] = [titles[p] for p in row["linked_petition_ids"] if p in titles][:3] \
            if row["linked_open_at_rejection"] else []
        for key in row["labels"]:
            if key == "duplicate" and not row["similar"]:
                continue
            by_label.setdefault(GOLD_TO_LABEL[key], []).append(row)
    split_of = {}
    for label, items in sorted(by_label.items(), key=lambda kv: sum(not r["synthetic"] for r in kv[1])):
        rng.shuffle(items)
        items.sort(key=lambda r: r["synthetic"])  # stable: shuffled real rows first, then shuffled synthetic
        real = [r for r in items if not r["synthetic"]]
        n = min(held_out, len(real) // 3)
        for split in ("test", "validation"):
            missing = n - sum(split_of.get(r["id"]) == split for r in real)
            for r in [r for r in real if r["id"] not in split_of][:max(0, missing)]:
                split_of[r["id"]] = split
        pools[label] = items
    pairs = []
    for label, items in pools.items():
        for split, limit in (("test", held_out), ("validation", held_out), ("train", per_label)):
            chosen = [r for r in items if split_of.get(r["id"], "train") == split][:limit]
            pairs += [{"id": r["id"], "split": split, "label": label, "draft": r["draft"], "similar": r["similar"],
                       "reason": r["reason"], "synthetic": r["synthetic"]} for r in chosen]
    rng.shuffle(pairs)  # so an unfinished run still covers every label
    return pairs


def open_titles(ids):
    data = json.loads(EXPORT.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else data.get("data") or data.get("petitions")
    found = {}
    for row in rows:
        pid = row.get("id", row.get("petition_id"))
        if pid in ids:
            attributes = row.get("attributes", row)
            found[pid] = " ".join(attributes["action"].split())
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-label", type=int, default=130, help="training pairs per problem")
    parser.add_argument("--held-out", type=int, default=10, help="validation pairs, and test pairs, per problem")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--todo", type=int, metavar="FILES", help="write the unwritten ones to todo_N.jsonl instead")
    args = parser.parse_args()
    pairs, targets = collect(args.per_label, args.held_out, args.seed), {}
    if (OUT / "targets.jsonl").exists():
        targets = {(str(t["id"]), t["label"]): clean(t["target"])
                   for t in map(json.loads, (OUT / "targets.jsonl").open(encoding="utf-8"))}

    unwritten, refused, usable = [], Counter(), []
    for pair in pairs:
        pair["target"] = targets.get((str(pair["id"]), pair["label"]))
        problem = None
        if pair["split"] != "test":
            problem = check_target(pair["target"], pair["draft"], pair["label"]) if pair["target"] else "not written"
        if problem:
            refused[problem] += 1
            unwritten.append({"id": pair["id"], "label": pair["label"], **pair["draft"], "similar": pair["similar"],
                              "note": pair["reason"], **({"refused": problem, "was": pair["target"]} if pair["target"] else {})})
        else:
            usable.append({**pair, "input": prompt_for(pair["label"], pair["draft"], pair["similar"])})
    if args.todo:
        for n in range(args.todo):
            with (OUT / f"todo_{n}.jsonl").open("w", encoding="utf-8") as f:
                f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in unwritten[n::args.todo])
    else:
        with (OUT / "pairs.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in usable)
    print(f"{dict(Counter(p['split'] for p in usable))}, left out: {dict(refused)}")


if __name__ == "__main__":
    main()
