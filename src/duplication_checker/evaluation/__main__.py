"""Run build-cases or evaluate-duplicates with Python's module entry point."""

import argparse
from pathlib import Path

from .cases import build_cases
from ..checker import GATE_THRESHOLD, RANKINGS
from .evaluate import POLICIES, evaluate


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m duplication_checker.evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-cases", help="Audit an export and build separate local inputs.")
    build.add_argument("--dataset", required=True, type=Path)
    build.add_argument("--output", required=True, type=Path)
    run = commands.add_parser("evaluate-duplicates", help="Rank a historical sample with the duplicate checker.")
    run.add_argument("--cases", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--time-policy", required=True, choices=POLICIES)
    run.add_argument("--ranking", choices=tuple(RANKINGS), default="strict",
                     help="strict (baseline BM25), bm25f, dense or hybrid (see README).")
    run.add_argument("--embed-model", default="nomic-embed-text",
                     help="Installed local Ollama embedding model for dense and hybrid rankings.")
    run.add_argument("--embedding-dir", type=Path, default=Path(".evaluation/embeddings"),
                     help="Content-addressed vector cache (gitignored).")
    run.add_argument("--mode", choices=("retrieval", "full", "gated"), default="retrieval",
                     help="gated: judge the top --shortlist, return at most --keep with P(same) >= --threshold.")
    run.add_argument("--judge", choices=("cosine", "ollama"), default="cosine",
                     help="Gated mode judge: embedding cosine (default) or the --model pointwise LLM judge.")
    run.add_argument("--threshold", type=float,
                     help="Gated mode threshold; defaults to 0.92 for cosine and 0.9 for ollama (dev-tuned).")
    run.add_argument("--shortlist", type=int, default=5, help="Gated mode candidates judged per draft.")
    run.add_argument("--keep", type=int, default=5, help="Gated mode maximum petitions returned.")
    run.add_argument("--cohort", choices=("reachable", "all", "controls"), default="reachable",
                     help="controls: published petitions never rejected, for the false-positive guard.")
    run.add_argument("--split", choices=("all", "dev", "test"), default="all",
                     help="Campaign-grouped dev/test split of the sampled population.")
    run.add_argument("--top-k", choices=(20, 50), type=int, default=20)
    run.add_argument("--limit", type=int, help="Maximum cases; defaults to 50 retrieval or 5 full.")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    run.add_argument("--model", help="Installed local Ollama model tag, required in full mode.")
    run.add_argument("--ollama-url", default="http://localhost:11434/api/generate")
    run.add_argument("--timeout", type=float, default=90, help="Timeout per Ollama request in seconds.")
    run.add_argument("--retry-provider-errors", action="store_true",
                     help="Retry unavailable, invalid or timed out pair responses on resume.")
    args = parser.parse_args(argv)

    try:
        if args.command == "build-cases":
            audit = build_cases(args.dataset, args.output)
            print(f"Audited {audit['counts']['records']} petitions from {audit['dataset_sha256']}")
            print(f"Audit written to {args.output / 'audit.json'}")
        else:
            if args.limit is None:
                args.limit = 50 if args.mode == "retrieval" else 5
            if args.limit < 1 or not 0 < args.timeout < float("inf"):
                parser.error("--limit and --timeout must be positive and finite")
            if args.cohort == "controls" and args.mode == "retrieval":
                parser.error("--cohort controls needs --mode full or gated")
            if args.threshold is None:
                args.threshold = GATE_THRESHOLD[args.judge]
            if (args.mode == "full" or args.mode == "gated" and args.judge == "ollama") and not args.model:
                parser.error("--model is required in full mode and with --judge ollama")
            if not 0 <= args.threshold <= 1 or not 1 <= args.shortlist <= 20 or not 1 <= args.keep <= args.shortlist:
                parser.error("--threshold must be in [0, 1], --shortlist in 1..20, --keep in 1..--shortlist")
            if args.cases.resolve() == args.output.resolve():
                parser.error("--cases and --output must be different directories")
            evaluate(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
