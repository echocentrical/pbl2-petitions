"""Metrics for administrative reference recovery."""

from collections import Counter
from statistics import median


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

    if mode == "full":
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
            **{status: fraction(outcomes[status], len(attempts))
               for status in ("provider_unavailable", "invalid_response", "timeout")},
        }
    return metrics
