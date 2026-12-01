"""Run a checkpointed evaluation against the shared application checker,
compute reference-recovery metrics, and write a local HTML report."""

import hashlib
import json
import os
import tempfile
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import escape
from pathlib import Path
from statistics import median
from threading import Lock

from .. import checker
from .cases import FIELDS, HistoricalCorpus, has_text, iter_cases, parse_time, petition_url


def fraction(numerator, denominator):
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else None,
    }


def _latency(results, field):
    timings = [row["timings_seconds"][field] for row in results
               if field in row["timings_seconds"]]
    return {
        "mean_seconds": fraction(sum(timings), len(timings)),
        "median_seconds": median(timings) if timings else None,
        "max_seconds": max(timings) if timings else None,
    }


def summarize(results, mode):
    ranked = [row for row in results if row["retrieval_status"] == "completed"]
    reachable = [row for row in ranked if row["eligible_reference_ids"]]
    reference_count = sum(len(row["eligible_reference_ids"]) for row in reachable)
    metrics = {
        "sample": {
            "recorded": len(results),
            "ranked": len(ranked),
            "reference_recovery_denominator": len(reachable),
            "pool_errors": sum(row["retrieval_status"] == "pool_error" for row in results),
            "reachability": dict(Counter(row["reachability"] for row in results)),
            "outcomes": dict(Counter(row["outcome"] for row in results)),
        },
        "retrieval": {
            "mrr@20": fraction(
                sum(1 / min(ranks) for row in reachable if
                    (ranks := [rank for rank in row["reference_ranks"].values() if rank <= 20])),
                len(reachable),
            ),
            "ranking_latency": _latency(ranked, "retrieval"),
            "pool_selection_latency": _latency(results, "pool_selection"),
        },
    }
    for cutoff in (15, 20):
        hit_counts = [
            sum(rank <= cutoff for rank in row["reference_ranks"].values())
            for row in reachable
        ]
        metrics["retrieval"].update({
            f"hit@{cutoff}": fraction(sum(count > 0 for count in hit_counts), len(reachable)),
            f"micro_known_target_recall@{cutoff}": fraction(sum(hit_counts), reference_count),
            f"macro_known_target_recall@{cutoff}": fraction(
                sum(count / len(row["eligible_reference_ids"])
                    for count, row in zip(hit_counts, reachable)),
                len(reachable),
            ),
        })

    if mode in ("full", "gated"):
        attempts = [row for row in ranked if "pair" in row["timings_seconds"]]
        completed = [row for row in attempts if row["pair_status"] == "completed"]
        def reference_in_shortlist(row):
            return any(rank <= 20 for rank in row["reference_ranks"].values())

        retrieved = [row for row in completed
                     if row["eligible_reference_ids"] and reference_in_shortlist(row)]
        assessed = [
            row for row in reachable
            if row["pair_status"] == "completed" or not reference_in_shortlist(row)
        ] if completed else []

        def recovered(row, include_uncertain=False):
            returned = set(row["final_returned_ids"])
            if include_uncertain:
                returned.update(row["uncertain_ids"])
            return bool(returned.intersection(row["eligible_reference_ids"]))

        outcomes = Counter(row["pair_status"] for row in results)
        metrics["pair"] = {
            "statuses": dict(outcomes),
            "attempts": len(attempts),
            "completed": len(completed),
            "assessed_reachable_queries": len(assessed),
            "unassessed_reachable_queries": len(reachable) - len(assessed),
            "end_to_end_reference_recovery": fraction(sum(recovered(row) for row in assessed),
                                                     len(assessed)),
            "confirmed_recovery_share_of_reachable": fraction(
                sum(recovered(row) for row in assessed), len(reachable) if completed else 0),
            "conditional_pair_reference_recovery": fraction(
                sum(recovered(row) for row in retrieved), len(retrieved)),
            "end_to_end_including_uncertain": fraction(
                sum(recovered(row, include_uncertain=True) for row in assessed), len(assessed)),
            "conditional_including_uncertain": fraction(
                sum(recovered(row, include_uncertain=True) for row in retrieved), len(retrieved)),
            "uncertainty": fraction(sum(bool(row["uncertain_ids"]) for row in completed),
                                    len(completed)),
            "latency": _latency(attempts, "pair"),
            # Guard against flagging everything. For controls every return is uncited.
            "queries_with_same_action": fraction(
                sum(bool(row["final_returned_ids"]) for row in completed), len(completed)),
            "same_action_returns_per_query": fraction(
                sum(len(row["final_returned_ids"]) for row in completed), len(completed)),
            "uncited_share_of_same_action_returns": fraction(
                sum(len(row.get("unlinked_same_action_ids_for_review", [])) for row in completed),
                sum(len(row["final_returned_ids"]) for row in completed)),
            "queries_with_uncited_same_action": fraction(
                sum(bool(row.get("unlinked_same_action_ids_for_review", [])) for row in completed),
                len(completed)),
            **{status: fraction(outcomes[status], len(attempts))
               for status in ("provider_unavailable", "invalid_response", "timeout")},
        }
    return metrics


def _link(petition_id):
    if petition_id is None:
        return "Unsupported namespace"
    return f'<a href="{petition_url(petition_id)}">{petition_id}</a>'


def _format_metric(stat):
    num, den, val = stat["numerator"], stat["denominator"], stat["value"]
    display_num = f"{num:,}" if isinstance(num, int) else f"{num:.6f}".rstrip("0").rstrip(".")
    ratio = f"{display_num} / {den:,}"
    return ratio if val is None else f"{ratio} ({val:.4f})"


def _metric_rows(stats, parent=""):
    rows = []
    for key, value in stats.items():
        name = f"{parent} {key.replace('_', ' ')}".strip()
        if isinstance(value, dict) and "numerator" in value:
            rows.append(f"<tr><th>{escape(name)}</th><td>{_format_metric(value)}</td></tr>")
        elif isinstance(value, dict) and "mean_seconds" in value:
            rows.extend(_metric_rows(value, name))
        elif parent and isinstance(value, (float, int)):
            rows.append(f"<tr><th>{escape(name)}</th><td>{value:.3f}</td></tr>")
    return rows


def _sections(results):
    for row in results:
        targets = [
            f"<li>{_link(target['target_id'])} · "
            f"{escape(target['status'])} · {escape(target['reason'])}"
            f" · resolution {escape(target['resolution'])}"
            f" · dates {escape(target['date_status'])}</li>"
            for target in row["reference_eligibility"]
        ]
        pairs = {pair["petition_id"]: pair for pair in row["pair_outputs"]}
        candidates = []
        for entry in row["ranked_candidates"]:
            petition_id = entry["petition_id"]
            pair = pairs.get(petition_id)
            decision = "" if pair is None else f"{pair['decision']}. {pair['explanation']}"
            candidates.append(f"<tr><td>{entry['rank']}</td><td>{_link(petition_id)}</td>"
                              f"<td>{'Yes' if petition_id in row['eligible_reference_ids'] else ''}</td>"
                              f"<td>{escape(entry['action'])}</td><td>{escape(decision)}</td></tr>")
        review = ", ".join(_link(pid) for pid in row["unlinked_same_action_ids_for_review"]) or "None"
        error = f"<p>{escape(row['pair_error'])}</p>" if row.get("pair_error") else ""
        query_id = row["query_id"]
        yield f"""<details id="petition-{query_id}">
<summary>{query_id} · {escape(row['outcome'].replace('_', ' '))} · {escape(row['query_action'])}</summary>
<p>Query {_link(query_id)} · As of {escape(row['t'] or 'Unknown')}
· {row['eligible_corpus_size']:,} eligible candidates
· <a href="checkpoints/{query_id}.json">Case JSON</a></p>
<h3>Comment-linked targets</h3><ul>{''.join(targets) or '<li>None</li>'}</ul>
<p>Pair stage {escape(row['pair_status'].replace('_', ' '))}
· Unlinked same-action returns for review {review}</p>{error}
<table><thead><tr><th>Rank</th><th>Petition</th><th>Eligible reference</th>
<th>Requested action</th><th>Pair decision</th></tr></thead>
<tbody>{''.join(candidates)}</tbody></table></details>"""


def render_report(manifest, audit, summary, results):
    config = manifest["configuration"]
    policy = config["time_policy"]
    title = "Creation-time reconstruction" if policy == "created_at" else "Moderation-time reconstruction"
    coverage = _format_metric(summary["coverage"])
    attrition = "".join(
        f"<tr><th>{escape(key.replace('_', ' '))}</th><td>{count:,}</td></tr>"
        for key, count in sorted(audit["policies"][policy].items()) if not key.startswith("target:")
    )
    extraction = "".join(
        f"<tr><th>{escape(key.replace('_', ' '))}</th><td>{count:,}</td></tr>"
        for key, count in audit["counts"].items()
    )
    outcome_rows = "".join(
        f"<tr><th>{escape(key.replace('_', ' '))}</th><td>{count:,}</td></tr>"
        for key, count in sorted(summary["sample"]["outcomes"].items())
    )
    pair = config["pair"]
    if pair:
        pair_note = (f"Pair model {escape(pair['model'])} · "
                     f"local digest {escape(pair['model_digest'] or 'unavailable')}")
        pair_summary = summary["pair"]
        pair_stats = "".join(_metric_rows(pair_summary))
        pair_scope = (
            f"<p>Valid inference on {pair_summary['completed']} of {pair_summary['attempts']} "
            "attempts. End-to-end assessment includes confirmed retrieval misses and cases "
            f"with valid inference. Assessed reachable cases {pair_summary['assessed_reachable_queries']}. "
            f"Unassessed reachable cases {pair_summary['unassessed_reachable_queries']}.</p>"
        )
    else:
        pair_note = "Pair inference skipped in retrieval mode."
        pair_stats = pair_scope = ""
    mode = escape(config["mode"])
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Petition reference recovery</title>
<style>
body{{font:16px/1.55 system-ui,sans-serif;color:#182134;background:#f7f8fb;margin:0}}
main{{max-width:1100px;margin:auto;padding:2rem 1.25rem}}
table{{width:100%;border-collapse:collapse;background:white;margin:1rem 0}}
th,td{{text-align:left;vertical-align:top;border-bottom:1px solid #d9dfeb;padding:.55rem}}
a{{color:#214f9e}} code{{overflow-wrap:anywhere}} summary{{cursor:pointer;font-weight:600}}
details{{background:white;border:1px solid #d9dfeb;border-radius:.35rem;padding:.85rem;margin:.6rem 0}}
</style><main>
<h1>{title}</h1>
<p>Historical {escape(config['ranking'])} ranking · {mode} mode · {len(results):,} cases · seed {config['seed']}</p>
<p>Snapshot SHA-256 <code>{manifest['dataset_sha256']}</code></p>
<p>{pair_note}</p>
<p><a href="manifest.json">Run manifest</a> · <a href="summary.json">Metrics JSON</a>
· <a href="results.jsonl">Case results</a></p>
<h2>Export and reference extraction</h2><table>{extraction}</table>
<h2>Eligibility across all duplicate rejections</h2>
<p>Reference coverage {coverage}. The score denominators below come from the selected {escape(config['cohort'])} sample.</p>
<table>{attrition}</table>
<h2>Retrieval</h2>
<table>{''.join(_metric_rows(summary['retrieval']))}</table>
{f'<h2>Pair stage</h2>{pair_scope}<table>{pair_stats}</table>' if pair_stats else ''}
<h2>Case outcomes</h2>
<table>{outcome_rows}</table>
<h2>Petitions</h2>
{''.join(_sections(results))}
</main></html>
"""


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
    paths = sorted(Path(__file__).parent.glob("*.py")) + [Path(checker.__file__)]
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


def select_sample(directory, policy, cohort, limit, seed, split="all"):
    all_ids = []
    reachable_ids = []
    for case in iter_cases(directory):
        all_ids.append(case["query_id"])
        if case["policies"][policy]["eligible_reference_ids"]:
            reachable_ids.append(case["query_id"])
    if cohort == "controls":
        population = list(control_cases(directory, policy))
    else:
        population = reachable_ids if cohort == "reachable" else all_ids
    if split != "all":
        sides = split_sides(directory)
        population = [pid for pid in population if sides.get(pid, side_of(pid)) == split]
    ids = stable_sample(population, limit, seed)
    wanted = set(ids)
    source = control_cases(directory, policy).values() if cohort == "controls" else iter_cases(directory)
    cases = {case["query_id"]: case for case in source if case["query_id"] in wanted}
    return [cases[query_id] for query_id in ids], len(population), len(reachable_ids), len(all_ids)


SPLIT = {"version": "campaign-components-v1", "seed": 42, "test_fraction": 0.3}


def side_of(root):
    value = int(json_hash([SPLIT["version"], SPLIT["seed"], root])[:8], 16) / 2 ** 32
    return "test" if value < SPLIT["test_fraction"] else "dev"


def split_sides(directory):
    """Assign each campaign to dev or test as one unit.

    A campaign is a connected component over every duplicate rejection's query ID and
    every recognized cited ID (any wording classification). Queries citing the same
    target, or linked through shared targets, therefore fall on the same side. IDs
    outside every component (for example uncited controls) use their own ID as root.
    """
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for case in iter_cases(directory):
        query = find(case["query_id"])
        for reference in case["references"]:
            if reference["target_id"] is not None:
                target = find(reference["target_id"])
                if target != query:
                    parent[max(query, target)] = min(query, target)
                    query = min(query, target)
    return {node: side_of(find(node)) for node in list(parent)}


_CONTROLS = {}


def control_cases(directory, policy):
    """Published petitions never rejected, as drafts with no cited targets.

    Creation time uses created_at. Moderation time uses opened_at, the publication
    decision. Used only to count same-action returns where staff saw no duplicate.
    """
    key = (str(Path(directory).resolve()), policy)
    if key not in _CONTROLS:
        cases = {}
        with (Path(directory) / "corpus.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                doc = json.loads(line)
                t = parse_time(doc["created_at" if policy == "created_at" else "opened_at"])
                if not doc["opened_at"] or doc["rejected_at"] or t is None or not has_text(doc):
                    continue
                cases[doc["id"]] = {
                    "query_id": doc["id"], "query_url": petition_url(doc["id"]), "references": [],
                    "policies": {policy: {"t": t.isoformat(), "cohort": "control",
                                          "eligible_reference_ids": [], "targets": []}},
                }
        _CONTROLS[key] = cases
    return _CONTROLS[key]


def original_text(record):
    return {field: record[field] or "" for field in FIELDS}


class StrictPools:
    """Small LRU of indexes with statistics computed over each exact eligible ID set.

    `factory` builds the index for --ranking (checker.make_ranker); strict BM25 by default.
    """

    def __init__(self, corpus, cache_size=4, factory=None):
        self.corpus = corpus
        self.factory = factory or checker.BM25Index
        self.cache_size = cache_size
        self.indexes = OrderedDict()
        self.lock = Lock()

    def select(self, t, query_id):
        documents = sorted(self.corpus.eligible_documents(t, query_id),
                           key=lambda doc: doc["id"])
        return {doc["id"]: checker.Candidate(doc["id"], **original_text(doc))
                for doc in documents}

    def rank(self, candidates, draft, limit):
        key = tuple(candidates)
        with self.lock:
            index = self.indexes.get(key)
            if index is None:
                index = self.factory(candidates.values())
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
            raise checker.PairProviderError(
                "provider_unavailable", "No pinned local model was available when the run started"
            )
        outputs = provider.compare(draft, candidates)
        result.update(pair_status="completed", pair_outputs=outputs)
    except checker.PairProviderError as error:
        result.update(pair_status=error.status, pair_error=str(error))
    finally:
        result["timings_seconds"]["pair"] = time.monotonic() - started


def _gate(result, judge, draft, shortlist, gate):
    """Confidence gate: return at most `keep` shortlisted candidates with P(same) >= threshold."""
    if not shortlist:
        result["pair_status"] = "empty_shortlist"
        return
    started = time.monotonic()
    try:
        if gate["model_digest"] is None:
            raise checker.PairProviderError(
                "provider_unavailable", "No pinned local model was available when the run started")
        accepted, judged = checker.gate_candidates(judge, draft, shortlist, gate["threshold"], gate["keep"])
        keep = {row["petition_id"] for row in accepted}
        label = "cosine" if gate.get("provider") == "cosine" else "P(same)"
        outputs = []
        for row in sorted(judged, key=lambda row: (-row["p_same"], row["rank"])):
            decision = ("same_requested_action" if row["petition_id"] in keep else
                        "below_threshold" if label == "cosine" else
                        "related_but_different_action" if row["p_related"] >= row["p_different"] else "unrelated")
            outputs.append({"petition_id": row["petition_id"], "decision": decision,
                            "explanation": f"{label}={row['p_same']:.3f}", "p_same": row["p_same"]})
        result.update(pair_status="completed", pair_outputs=outputs)
    except checker.PairProviderError as error:
        result.update(pair_status=error.status, pair_error=str(error))
    finally:
        result["timings_seconds"]["pair"] = time.monotonic() - started


def _outcome(result):
    if result["retrieval_status"] == "pool_error":
        return "historical_pool_error"
    if result["reachability"] == "control":
        if result["pair_status"] != "completed":
            return result["pair_status"]
        return "control_flagged" if result["final_returned_ids"] else "control_clear"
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
    draft = checker.DraftBundle(
        run_id=f"evaluation-{position}", **original_text(pools.corpus.documents[query_id])
    )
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
        "ranking": config.get("ranking", "strict"),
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
        if provider and config.get("mode") == "gated":
            _gate(result, provider, draft,
                  [candidates[hit.petition_id] for hit in ranked[:config["pair"]["shortlist_size"]]],
                  config["pair"])
        elif provider:
            _compare(result, provider, draft,
                     [candidates[hit.petition_id] for hit in ranked[:PAIR_TOP_K]],
                     config["pair"]["model_digest"])
        if provider:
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
        directory, args.time_policy, args.cohort, args.limit, args.seed, args.split
    )
    provider = None
    pair_config = None
    if args.mode == "gated" and args.judge == "cosine":
        cache = checker.embedding_cache(args.embed_model, checker.EMBEDDING_PREFIX, args.embedding_dir)
        provider = checker.CosineJudge(cache)
        pair_config = {"provider": "cosine", "model": args.embed_model,
                       "model_digest": cache.embedder.model_digest(), "prefix": checker.EMBEDDING_PREFIX,
                       "schema_version": checker.CosineJudge.version, "shortlist_size": args.shortlist,
                       "threshold": args.threshold, "keep": args.keep}
    elif args.mode == "gated":
        provider = checker.OllamaSameActionJudge(args.model, url=args.ollama_url, timeout=args.timeout)
        pair_config = {"provider": "ollama", "model": provider.model, "url": provider.url,
                       "timeout_seconds": provider.timeout, "model_digest": provider.model_digest(),
                       "schema_version": checker.JUDGE_PROMPT_VERSION, "shortlist_size": args.shortlist,
                       "threshold": args.threshold, "keep": args.keep}
    elif args.mode == "full":
        provider = checker.OllamaPairProvider(args.model, url=args.ollama_url, timeout=args.timeout)
        pair_config = {"provider": "ollama", "model": provider.model, "url": provider.url,
                       "timeout_seconds": provider.timeout, "model_digest": provider.model_digest(),
                       "schema_version": checker.PAIR_SCHEMA_VERSION, "shortlist_size": PAIR_TOP_K}
    configuration = {
        "time_policy": args.time_policy, "ranking": args.ranking, "mode": args.mode,
        "top_k": args.top_k, "limit": args.limit, "seed": args.seed, "cohort": args.cohort,
        "split": args.split if args.split == "all" else dict(SPLIT, side=args.split),
        "embedding": None if args.ranking in ("strict", "bm25f") else {
            "model": args.embed_model, "model_digest": checker.OllamaEmbedder(args.embed_model).model_digest(),
            "prefix": checker.EMBEDDING_PREFIX},
        "pair": pair_config,
    }
    manifest = {
        "dataset_sha256": audit["dataset_sha256"],
        "source_snapshot": audit["dataset"],
        "corpus_sha256": file_hash(directory / "corpus.jsonl"),
        "labels_sha256": file_hash(directory / "labels.jsonl"),
        "artifacts_version": audit["version"],
        "parser_version": audit["parser_version"],
        "retriever_version": checker.RANKINGS[args.ranking],
        "tokenizer_version": checker.TOKENIZER_VERSION,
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
    pools = StrictPools(HistoricalCorpus(directory), factory=checker.make_ranker(
        args.ranking, args.embedding_dir, args.embed_model))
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
