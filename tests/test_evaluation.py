"""Test the pipeline boundaries and metrics on small synthetic exports."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stdout
from io import StringIO

from historical_duplicates.__main__ import main
from historical_duplicates.corpus import HistoricalCorpus, build_cases, iter_cases
from historical_duplicates.evaluate import StrictPools, run_case, stable_sample
from historical_duplicates.metrics import summarize
from module1 import PairProviderError


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cases = self.root / "cases"
        draft_text = "Extend library opening hours"
        common = {"created_at": "2020-01-01T00:00:00Z",
                  "opened_at": "2020-01-02T00:00:00Z", "closed_at": "2020-07-01T00:00:00Z"}
        records = [
            {"id": pid, "attributes": dict(common, action=draft_text)}
            for pid in range(1, 22)
        ]
        records += [
            {"id": 99, "attributes": dict(common, action="Repaint parks")},
            {"id": 98, "attributes": dict(common, action=draft_text,
                                         opened_at="2020-03-01T00:00:00Z")},
            {"id": 100, "attributes": {
                "action": draft_text,
                "created_at": "2020-02-01T00:00:00Z",
                "rejected_at": "2020-02-02T00:00:00Z",
                "rejection": {"code": "duplicate", "details":
                              "Same action https://petition.parliament.uk/petitions/99 LABEL_CANARY"},
                "government_response": {"details": "RESPONSE_CANARY"},
            }},
        ]
        dataset = self.root / "export.json"
        dataset.write_text(json.dumps(records))
        build_cases(dataset, self.cases)

    def test_missed_target_never_reaches_pair_and_failures_are_resumable(self):
        case = next(iter_cases(self.cases))
        manifest = {
            "configuration": {"time_policy": "created_at", "top_k": 20,
                              "pair": {"model_digest": "synthetic"}},
            "fingerprint": "synthetic", "dataset_sha256": "synthetic", "source_snapshot": "synthetic",
        }
        pools = StrictPools(HistoricalCorpus(self.cases))
        stage_calls = []

        class Provider:
            def compare(self, draft, candidates):
                stage_calls.append((vars(draft), [candidate.petition_id for candidate in candidates]))
                if len(stage_calls) == 1:
                    raise PairProviderError("provider_unavailable", "offline")
                return [
                    {"petition_id": candidate.petition_id,
                     "decision": "same_requested_action" if candidate.petition_id == 1 else "unrelated",
                     "explanation": "Synthetic fixture"}
                    for candidate in candidates
                ]

        provider = Provider()
        checkpoint = self.root / "query.json"
        failed, resumed = run_case(case, 1, pools, manifest, provider, checkpoint, False)
        self.assertFalse(resumed)
        self.assertEqual(failed["pair_status"], "provider_unavailable")
        self.assertEqual(failed["eligible_reference_ids"], [99])
        self.assertIsNone(summarize([failed], "full")["pair"]["end_to_end_reference_recovery"]["value"])
        self.assertTrue(run_case(case, 1, pools, manifest, provider, checkpoint, False)[1])
        recovered, resumed = run_case(case, 1, pools, manifest, provider, checkpoint, True)
        self.assertFalse(resumed)
        self.assertEqual(recovered["pair_status"], "completed")
        self.assertEqual(recovered["outcome"], "retrieval_miss")
        self.assertEqual(recovered["unlinked_same_action_ids_for_review"], [1])
        draft, shortlist = stage_calls[0]
        self.assertEqual(set(draft), {"action", "background", "additional_details", "run_id"})
        self.assertNotIn("CANARY", json.dumps(draft))
        self.assertEqual(shortlist, list(range(1, 21)))
        self.assertEqual(stage_calls[0], stage_calls[1])
        with self.assertRaisesRegex(ValueError, "Checkpoint context changed"):
            run_case(case, 2, pools, manifest, provider, checkpoint, False)

    def test_cli_resume_and_manifest_invalidation(self):
        output = self.root / "results"
        args = [
            "evaluate-duplicates", "--cases", str(self.cases), "--output", str(output),
            "--time-policy", "created_at", "--limit", "1", "--seed", "42",
        ]
        stdout = StringIO()
        with redirect_stdout(stdout):
            main(args)
            main(args)
        self.assertIn("100 resumed", stdout.getvalue())
        self.assertIn('href="https://petition.parliament.uk/petitions/99"',
                      (output / "report.html").read_text())
        with self.assertRaises(SystemExit) as error:
            main(args + ["--seed", "43"])
        self.assertEqual(error.exception.code, 1)

    def test_stable_sample_ignores_input_order(self):
        ids = range(1, 101)
        chosen = stable_sample(ids, 5, 42)
        self.assertEqual(chosen, stable_sample(reversed(ids), 5, 42))
        self.assertNotEqual(chosen, stable_sample(ids, 5, 43))

    def test_reference_metrics_by_hand(self):
        def row(eligible, ranks, pair="completed", returned=(), uncertain=()):
            return {
                "eligible_reference_ids": eligible, "reference_ranks": ranks,
                "reachability": "reachable" if eligible else "unresolved",
                "outcome": "reference_recovered" if set(eligible).intersection(returned) else "other",
                "retrieval_status": "completed", "pair_status": pair,
                "timings_seconds": {"retrieval": .5, "pair": 2},
                "final_returned_ids": returned, "uncertain_ids": uncertain,
            }

        results = [
            row([1, 2], {"1": 2, "2": 18}, returned=[88], uncertain=[1]),
            row([3], {"3": 3}, "provider_unavailable"),
            row([4], {}, returned=[9]),
            row([], {}, returned=[22]),
            row([5], {"5": 1}, returned=[5]),
        ]
        summary = summarize(results, "full")
        metrics = summary["retrieval"]
        self.assertEqual(metrics["hit@15"]["value"], 3 / 4)
        self.assertEqual(metrics["hit@20"]["value"], 3 / 4)
        self.assertEqual(metrics["micro_known_target_recall@15"]["value"], 3 / 5)
        self.assertEqual(metrics["micro_known_target_recall@20"]["value"], 4 / 5)
        self.assertEqual(metrics["macro_known_target_recall@15"]["value"], 2.5 / 4)
        self.assertEqual(metrics["mrr@20"]["value"], (1 / 2 + 1 / 3 + 1) / 4)
        pair = summary["pair"]
        self.assertEqual(pair["end_to_end_reference_recovery"]["value"], 1 / 3)
        self.assertEqual(pair["conditional_pair_reference_recovery"]["value"], 1 / 2)
        self.assertEqual(pair["confirmed_recovery_share_of_reachable"]["value"], 1 / 4)
        self.assertEqual(pair["unassessed_reachable_queries"], 1)
        self.assertEqual(pair["end_to_end_including_uncertain"]["value"], 2 / 3)
        self.assertEqual(pair["uncertainty"]["value"], 1 / 4)
        self.assertEqual(pair["provider_unavailable"]["value"], 1 / 5)
