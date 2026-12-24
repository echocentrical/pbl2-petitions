"""Send one request to a running service and print the reply (a manual check, not a test).

    python -m scripts.try_it classifier "text to classify"
    python -m scripts.try_it checker "title" "summary" ["details"]
    python -m scripts.try_it generator [label ...] [--petition ID] [--title T --summary S --details D]
    python -m scripts.try_it scheduler "title" "summary" ["details"]

Run it from the project root. Addresses and timeouts come from app.config. "scheduler" sends a draft through
the whole pipeline, exactly as the website does. "generator" builds its request from the labels you name (none
is fine) and, with --petition, one likely duplicate with that petition id.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import settings  # noqa: E402
from classifier.labels import LABELS  # noqa: E402
from protocol import WireError, call, new_id  # noqa: E402


def address(section):
    config = settings.section(section)
    return config["host"], config.getint("port")


def timeout(*keys):
    return sum(settings.section("timeouts").getfloat(key) for key in keys)


def draft_of(args):
    return {"title": args.title, "summary": args.summary, "details": args.details}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    one = commands.add_parser("classifier")
    one.add_argument("text")
    for name in ("checker", "scheduler"):
        two = commands.add_parser(name)
        two.add_argument("title")
        two.add_argument("summary")
        two.add_argument("details", nargs="?", default="")
    three = commands.add_parser("generator")
    three.add_argument("labels", nargs="*", choices=LABELS, metavar="label")
    three.add_argument("--petition", type=int, help="include a likely duplicate with this petition id")
    three.add_argument("--title", default="Sort out the buses")
    three.add_argument("--summary", default="Buses in my town are late every day and nobody does anything about it.")
    three.add_argument("--details", default="")
    args = parser.parse_args()

    if args.command == "classifier":
        where, wait = address("classifier"), timeout("ab")
        message = {"id": new_id({"text": args.text}), "text": args.text}
    elif args.command == "checker":
        where, wait = address("duplication_checker"), timeout("ab")
        message = {"id": new_id(draft_of(args)), **draft_of(args)}
    elif args.command == "scheduler":
        where, wait = address("scheduler"), timeout("ab", "c")
        message = {"id": new_id(draft_of(args)), **draft_of(args)}
    else:
        where, wait = address("output_generator"), timeout("c")
        candidates = []
        if args.petition:
            candidates = [{"petition_id": args.petition, "action": "Example: a petition that asks for the same thing",
                           "signatures": 1234, "score": 0.99, "decision": "same_requested_action"}]
        message = {"id": new_id({"labels": args.labels}), "draft": draft_of(args),
                   "classifier": {"scores": {label: 0.9 for label in args.labels}, "labels": args.labels},
                   "duplication_checker": {"candidates": candidates}}

    started = time.time()
    try:
        result = call(where, message, wait)
    except WireError as error:
        sys.exit(f"error after {time.time() - started:.1f}s: {error}")
    print(f"reply from {where[0]}:{where[1]} in {time.time() - started:.1f}s\n")
    if isinstance(result.get("text"), str):
        print(result["text"])
        sources = ", ".join(f"{s['label']}={s['source']}" for s in result.get("suggestions", []))
        if sources:
            print(f"\n(where each suggestion came from: {sources})")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()