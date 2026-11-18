"""Run a checkpointed evaluation against the shared application checker."""

import hashlib
import json
import os
import tempfile
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import module1
from module1 import BM25Index, Candidate, DraftBundle, OllamaPairProvider, PairProviderError

from .corpus import FIELDS, HistoricalCorpus, iter_cases
from .labels import petition_url
from .metrics import fraction, summarize
from .report import render_report

POLICIES = ("created_at", "rejected_at")
PAIR_TOP_K = 20
PROVIDER_ERRORS = {"provider_unavailable", "invalid_response", "timeout"}


def json_hash(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hash():
    paths = sorted(Path(__file__).parent.glob("*.py")) + [Path(module1.__file__)]
    return json_hash([(path.name, file_hash(path)) for path in paths])


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path, content):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def stable_sample(ids, limit, seed):
    order = sorted(set(ids), key=lambda petition_id: (json_hash([seed, petition_id]), petition_id))
    return order[:limit]


def select_sample(directory, policy, cohort, limit, seed):
    all_ids = []
    reachable_ids = []
    for case in iter_cases(directory):
        all_ids.append(case["query_id"])
        if case["policies"][policy]["eligible_reference_ids"]:
            reachable_ids.append(case["query_id"])
    population = reachable_ids if cohort == "reachable" else all_ids
    ids = stable_sample(population, limit, seed)
    wanted = set(ids)
    cases = {case["query_id"]: case for case in iter_cases(directory)
             if case["query_id"] in wanted}
    return [cases[query_id] for query_id in ids], len(population), len(reachable_ids), len(all_ids)


def original_text(record):
    return {field: record[field] or "" for field in FIELDS}


class StrictPools:
    """Small LRU of indexes with statistics computed over each exact eligible ID set."""

    def __init__(self, corpus, cache_size=4):
        self.corpus = corpus
        self.cache_size = cache_size
        self.indexes = OrderedDict()
        self.lock = Lock()

    def select(self, t, query_id):
        documents = sorted(self.corpus.eligible_documents(t, query_id),
                           key=lambda doc: doc["id"])
        return {doc["id"]: Candidate(doc["id"], **original_text(doc)) for doc in documents}

    def rank(self, candidates, draft, limit):
        key = tuple(candidates)
        with self.lock:
            index = self.indexes.get(key)
            if index is None:
                index = BM25Index(candidates.values())
                self.indexes[key] = index
                if len(self.indexes) > self.cache_size:
                    self.indexes.popitem(last=False)
            else:
                self.indexes.move_to_end(key)
        return index.rank(draft, limit=limit)


def _compare(result, provider, draft, candidates, model_digest):
    if not candidates:
        result["pair_status"] = "empty_shortlist"
        return
    started = time.monotonic()
    try:
        if model_digest is None:
            raise PairProviderError("provider_unavailable", "No pinned local model was available when the run started")
        outputs = provider.compare(draft, candidates)
        result.update(pair_status="completed", pair_outputs=outputs)
    except PairProviderError as error:
        result.update(pair_status=error.status, pair_error=str(error))
    finally:
        result["timings_seconds"]["pair"] = time.monotonic() - started


def _outcome(result):
    if result["retrieval_status"] == "pool_error":
        return "historical_pool_error"
    expected = set(result["eligible_reference_ids"])
    if not expected:
        return "cited_target_unavailable"
    if not any(rank <= PAIR_TOP_K for rank in result["reference_ranks"].values()):
        return "retrieval_miss"
    if result["pair_status"] == "retrieval_only":
        return "reference_retrieved"
    if result["pair_status"] in PROVIDER_ERRORS:
        return result["pair_status"]
    if expected.intersection(result["final_returned_ids"]):
        return "reference_recovered"
    if expected.intersection(result["uncertain_ids"]):
        return "pair_uncertainty"
    return "pair_rejection"


def run_case(case, position, pools, manifest, provider, checkpoint, retry_errors):
    started = time.monotonic()
    config = manifest["configuration"]
    query_id = case["query_id"]
    policy = config["time_policy"]
    evidence = case["policies"][policy]
    t = evidence["t"]
    draft = DraftBundle(run_id=f"evaluation-{position}", **original_text(pools.corpus.documents[query_id]))
    candidates = pools.select(t, query_id)
    expected = set(evidence["eligible_reference_ids"])
    pool_time = time.monotonic() - started

    cache_key = json_hash({
        "run": manifest["fingerprint"],
        "as_of": t,
        "draft": vars(draft),
        "eligible_candidates": [vars(candidate) for candidate in candidates.values()],
    })
    if checkpoint.exists():
        old = read_json(checkpoint)
        if old["cache_key"] != cache_key:
            raise ValueError(f"Checkpoint context changed for petition {query_id}")
        if not retry_errors or old["pair_status"] not in PROVIDER_ERRORS:
            return old, True

    result = {
        "cache_key": cache_key,
        "query_id": query_id,
        "query_url": case["query_url"],
        "query_action": draft.action,
        "time_policy": policy,
        "t": t,
        "dataset_sha256": manifest["dataset_sha256"],
        "source_snapshot": manifest["source_snapshot"],
        "ranking": "strict",
        "reachability": evidence["cohort"],
        "eligible_corpus_size": len(candidates),
        "references": case["references"],
        "eligible_reference_ids": sorted(expected),
        "reference_eligibility": evidence["targets"],
        "retrieval_status": "completed",
        "ranked_candidates": [],
        "reference_ranks": {},
        "pair_status": "retrieval_only" if provider is None else "not_attempted",
        "pair_outputs": [],
        "final_returned_ids": [],
        "uncertain_ids": [],
        "unlinked_same_action_ids_for_review": [],
        "timings_seconds": {"pool_selection": pool_time},
    }
    absent_ids = expected.difference(candidates)
    if absent_ids:
        result.update(retrieval_status="pool_error", missing_from_pool_ids=sorted(absent_ids))
    else:
        rank_start = time.monotonic()
        ranked = pools.rank(candidates, draft, config["top_k"])
        result["timings_seconds"]["retrieval"] = time.monotonic() - rank_start
        result["ranked_candidates"] = [
            {"rank": rank, "petition_id": hit.petition_id, "url": petition_url(hit.petition_id),
             "action": candidates[hit.petition_id].action, "score": hit.score}
            for rank, hit in enumerate(ranked, 1)
        ]
        result["reference_ranks"] = {
            str(entry["petition_id"]): entry["rank"] for entry in result["ranked_candidates"]
            if entry["petition_id"] in expected
        }
        if provider:
            _compare(result, provider, draft,
                     [candidates[hit.petition_id] for hit in ranked[:PAIR_TOP_K]],
                     config["pair"]["model_digest"])
            linked_ids = {ref["target_id"] for ref in case["references"]}
            for pair in result["pair_outputs"]:
                candidate_id = pair["petition_id"]
                if pair["decision"] == "same_requested_action":
                    result["final_returned_ids"].append(candidate_id)
                    if candidate_id not in linked_ids:
                        result["unlinked_same_action_ids_for_review"].append(candidate_id)
                elif pair["decision"] == "uncertain":
                    result["uncertain_ids"].append(candidate_id)

    result["outcome"] = _outcome(result)
    write_json(checkpoint, result)
    return result, False


def evaluate(args):
    directory, output = args.cases, args.output
    audit = read_json(directory / "audit.json")
    cases, population_size, reachable, total = select_sample(
        directory, args.time_policy, args.cohort, args.limit, args.seed
    )
    provider = None
    pair_config = None
    if args.mode == "full":
        provider = OllamaPairProvider(args.model, url=args.ollama_url, timeout=args.timeout)
        pair_config = {"provider": "ollama", "model": provider.model, "url": provider.url,
                       "timeout_seconds": provider.timeout, "model_digest": provider.model_digest(),
                       "schema_version": module1.PAIR_SCHEMA_VERSION, "shortlist_size": PAIR_TOP_K}
    configuration = {
        "time_policy": args.time_policy, "ranking": args.ranking, "mode": args.mode,
        "top_k": args.top_k, "limit": args.limit, "seed": args.seed, "cohort": args.cohort,
        "pair": pair_config,
    }
    manifest = {
        "dataset_sha256": audit["dataset_sha256"],
        "source_snapshot": audit["dataset"],
        "corpus_sha256": file_hash(directory / "corpus.jsonl"),
        "labels_sha256": file_hash(directory / "labels.jsonl"),
        "artifacts_version": audit["version"],
        "parser_version": audit["parser_version"],
        "retriever_version": module1.RETRIEVER_VERSION,
        "tokenizer_version": module1.TOKENIZER_VERSION,
        "code_sha256": source_hash(),
        "configuration": configuration,
        "selected_ids": [case["query_id"] for case in cases],
        "sampling_population_size": population_size,
        "coverage": fraction(reachable, total),
    }
    manifest["fingerprint"] = json_hash(manifest)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if read_json(manifest_path) != manifest:
            raise ValueError("This output directory has a different run manifest. Use a new --output.")
    else:
        write_json(manifest_path, manifest)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    pools = StrictPools(HistoricalCorpus(directory))
    print(f"{args.time_policy} {args.mode}: {len(cases)} selected from {population_size}; "
          f"{reachable}/{total} snapshot cases reachable", flush=True)
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(run_case, case, position, pools, manifest, provider,
                            checkpoints / f"{case['query_id']}.json", args.retry_provider_errors)
            for position, case in enumerate(cases, 1)
        ]
        try:
            for future in as_completed(futures):
                result, resumed = future.result()
                query_id = result["query_id"]
                results[query_id] = result
                print(f"[{len(results)}/{len(cases)}] {query_id} "
                      f"{'resumed' if resumed else result['outcome']}", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    ordered = [results[case["query_id"]] for case in cases]
    summary = summarize(ordered, args.mode)
    summary["coverage"] = manifest["coverage"]
    write_json(output / "summary.json", summary)
    write_text(output / "results.jsonl",
               "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered))
    write_text(output / "report.html", render_report(manifest, audit, summary, ordered))
    print(f"Report written to {output / 'report.html'}", flush=True)
    return summary
